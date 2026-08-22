"""Contract tests for :mod:`vram_guard.core.trace_liveness.TraceLivenessTracker`.

RED tests: the module does not exist yet, so this file fails at import with
``ImportError``. These tests define the exact public API and the conservative
storage-liveness behavior the dispatch-based engine (a later task) must
satisfy. Do NOT implement the tracker here — only lock the contract.

The tracker is a ``torch.utils._python_dispatch.TorchDispatchMode``-based
storage-liveness engine. The contract it must satisfy:

- **Storage identity**: live entries are keyed by ``id(t.untyped_storage())``
  (meta tensors have no ``data_ptr()``). The tracker keeps strong references
  to every live tensor so storage ids are never recycled mid-forward.
- **Liveness semantics**: a storage is live from the op that produces it until
  its last consumer op completes. The peak is the maximum sum of live storage
  bytes at any op-output boundary, where the op's inputs are still counted as
  live (they are freed only after the op completes). This is what makes a
  sequential chain peak at two layers (320 B) rather than the cumulative sum
  of every output (328 B).
- **Per-layer attribution**: each live storage is attributed to the innermost
  module whose ``forward`` was executing when the producing op ran. Ops at the
  top level (no leaf module current) attribute to the root module.
- **Conservative non-negotiables (never under-predict)**:
  - autograd saved tensors are pinned through the forward/backward boundary;
  - model outputs (nested pytrees) are pinned until :meth:`finalize_forward`;
  - parameters, buffers, and registered external inputs are NOT counted as
    activation bytes;
  - view/transpose/expand aliases share one storage entry, counted once at the
    maximum bytes of the aliased storage;
  - in-place / custom / unsupported ops never silently lower the estimate:
    the affected storages are retained conservatively and a note is recorded
    in :attr:`conservative_notes`.
- **Invariants**:
  - ``sum(bytes for _, bytes in per_layer_live_at_peak()) ==
    get_activation_memory()`` (the peak snapshot);
  - ``per_layer_live_at_peak()`` preserves producer execution order (the
    reverse walk of :func:`vram_guard.core.backward_peak.compute_backward_peak`
    depends on it).

All models run on ``torch.device("meta")`` so byte totals are deterministic
and allocator-independent.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tests._fixtures import build_simple_model
from vram_guard.core._util import storage_key, tensor_bytes
from vram_guard.core.backward import _SdpaRecomputeMarker, estimate_saved_tensors_meta
from vram_guard.core.trace_liveness import TraceLivenessTracker

# ---------------------------------------------------------------------------
# Local models — residual / fan-out / alias / in-place / checkpoint scenarios
# ---------------------------------------------------------------------------


class _ViewModule(nn.Module):
    """Leaf module returning a view of its input (same underlying storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class _TransposeModule(nn.Module):
    """Leaf module returning a transposed view of its input (same storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(0, 1)


class _ExpandModule(nn.Module):
    """Leaf module returning an expanded view of its input (same storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1].expand(x.size(0), x.size(1))


class _SliceViewModule(nn.Module):
    """Leaf module returning a slice view of its input (same storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :50]


class _DiamondModel(nn.Module):
    """Fan-out: one shared linear feeds two branches (diamond topology)."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(10, 20)
        self.branch_a = nn.Linear(20, 5)
        self.branch_b = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.branch_a(h), self.branch_b(h)


class _ResidualShortcutModel(nn.Module):
    """Two stacked residual blocks; each block input feeds a shortcut ``+``.

    Mirrors the DETR/ResNet bottleneck. The old hook engine retained every
    block input to the end of the forward (2048 B); the true steady-state
    peak is 1536 B. This is the headline regression the dispatch engine must
    fix.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 64)
        self.b1_conv1 = nn.Linear(64, 64)
        self.b1_relu = nn.ReLU()
        self.b1_conv2 = nn.Linear(64, 64)
        self.b2_conv1 = nn.Linear(64, 64)
        self.b2_relu = nn.ReLU()
        self.b2_conv2 = nn.Linear(64, 64)
        self.head = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        r = self.b1_conv2(self.b1_relu(self.b1_conv1(h)))
        h = r + h
        r = self.b2_conv2(self.b2_relu(self.b2_conv1(h)))
        h = r + h
        return self.head(h)


class _InPlaceModel(nn.Module):
    """Linear followed by an in-place ReLU (mutates the linear output)."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 20)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.linear(x))


class _ResidualOutputModel(nn.Module):
    """Returns ``(x, h)``: the input passthrough and a computed tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 20)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.linear(x)
        return x, h


class _DictOutputModel(nn.Module):
    """Returns a dict of tensors (HF-style output)."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(10, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.head(x)}


class _BufferModel(nn.Module):
    """Linear whose output is added to a registered buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 20)
        self.register_buffer("running", torch.zeros(20))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.running


class _SharedModuleModel(nn.Module):
    """A single shared Linear invoked twice in one forward."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(20, 20)
        self.head = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.shared(x)
        h2 = self.shared(h1)
        return self.head(h2)


class _NoInitLinear(nn.Linear):
    """Linear whose ``reset_parameters`` is a no-op.

    Avoids torch's ``kaiming_uniform_`` warning ("Initializing zero-element
    tensors is a no-op") on the empty weight of a zero-output-size Linear.
    """

    def reset_parameters(self) -> None:
        pass


class _ZeroSizeModel(nn.Module):
    """Linear with zero output features (produces a zero-sized tensor)."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = _NoInitLinear(10, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _BoomModel(nn.Module):
    """Forward raises after producing a large activation."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 1000)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.linear(x)
        raise RuntimeError("boom")


class _CustomFn(torch.autograd.Function):
    """A custom autograd Function — an uncertain dispatch boundary."""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor) -> torch.Tensor:
        return x * 2

    @staticmethod
    def backward(ctx: object, *grad_outputs: torch.Tensor) -> torch.Tensor:
        return grad_outputs[0]


class _CustomOpModel(nn.Module):
    """Linear followed by a custom autograd Function."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 20)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _CustomFn.apply(self.linear(x))


class _SdpaAttentionModel(nn.Module):
    """One projection to stacked q/k/v, then a single SDPA call.

    Fixture dims B=2, H=2, N=8, D=16 (fp32): the attention matrix
    [2,2,8,8] is 256 elements = 1024 B — a unique byte value against the
    2048-B q/k/v views and the 6144-B qkv projection output, so any
    recompute-vs-saved delta of exactly 1024 B identifies the matrix.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 96)  # stacked q,k,v: B*N*H*D*3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Bn, Nn, _ = x.shape
        qkv = self.proj(x)  # (2,8,96) = 6144 B
        q, k, v = qkv.chunk(3, dim=-1)  # views of the qkv storage
        q = q.view(Bn, Nn, 2, 16).transpose(1, 2)  # (2,2,8,16) views
        k = k.view(Bn, Nn, 2, 16).transpose(1, 2)
        v = v.view(Bn, Nn, 2, 16).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v)  # (2,2,8,16) = 2048 B


class _ManualAttentionModel(nn.Module):
    """Same projection, but attention written as matmul + softmax (HF ViT style).

    The manual path never dispatches an SDPA op, so the [B,H,N,N] matrix is
    genuinely saved on GPU and must always be counted.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 96)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Bn, Nn, _ = x.shape
        qkv = self.proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(Bn, Nn, 2, 16).transpose(1, 2)
        k = k.view(Bn, Nn, 2, 16).transpose(1, 2)
        v = v.view(Bn, Nn, 2, 16).transpose(1, 2)
        qk = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(16)
        attn = torch.softmax(qk, dim=-1)
        return torch.matmul(attn, v)


class _SdpaSeq512Model(nn.Module):
    """One projection to stacked q/k/v, then a single SDPA call at seq=512.

    Fixture dims B=2, H=4, N=512, D=64 (fp32): the attention matrix
    [2,4,512,512] is 8,388,608 B and each q/k/out-sized storage
    [2,4,512,64] is 1,048,576 B — an order of magnitude apart, so the
    fusion assertions identify each by shape and byte count.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(256, 768)  # stacked q,k,v: B*N*H*D*3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Bn, Nn, _ = x.shape
        qkv = self.proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(Bn, Nn, 4, 64).transpose(1, 2)
        k = k.view(Bn, Nn, 4, 64).transpose(1, 2)
        v = v.view(Bn, Nn, 4, 64).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v)


# ---------------------------------------------------------------------------
# Lifecycle — construction, attach/detach, reset, finalize
# ---------------------------------------------------------------------------


def test_no_arg_construction_and_attach_detach() -> None:
    """No-arg construction; after detach a forward is no longer tracked."""
    tracker = TraceLivenessTracker()
    model = build_simple_model().to("meta")
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))
    assert tracker.get_activation_memory() == 320

    tracker.detach()
    model(torch.empty(2, 10, device="meta"))
    assert tracker.get_activation_memory() == 320  # unchanged


def test_reset_clears_state_keeps_hooks() -> None:
    """reset() zeroes the peak and per-layer map but hooks remain active."""
    tracker = TraceLivenessTracker()
    model = build_simple_model().to("meta")
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))
    assert tracker.get_activation_memory() == 320

    tracker.reset()
    assert tracker.get_activation_memory() == 0
    assert tracker.per_layer_memory() == {}

    model(torch.empty(2, 10, device="meta"))
    assert tracker.get_activation_memory() == 320
    tracker.detach()


def test_finalize_forward_clears_live_state_preserves_peak() -> None:
    """finalize_forward() drops the live set but keeps the accumulated peak."""
    tracker = TraceLivenessTracker()
    model = build_simple_model().to("meta")
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))
    assert tracker.get_activation_memory() == 320

    tracker.finalize_forward()
    assert tracker.get_activation_memory() == 320  # peak preserved

    # A new forward rebuilds live state from a clean slate: if stale live
    # entries survived finalize, the (4,10) run would report more than 640.
    model(torch.empty(4, 10, device="meta"))
    assert tracker.get_activation_memory() == 640
    tracker.detach()


# ---------------------------------------------------------------------------
# 1. Sequential chain — peak is two layers, not the cumulative sum
# ---------------------------------------------------------------------------


def test_sequential_chain_peak_is_two_layers_not_cumulative() -> None:
    """Linear->ReLU->Linear on (2,10): peak is the largest live set, not the sum.

    Linear0 (2,20)=160, ReLU (2,20)=160, Linear1 (2,1)=8. The peak is 320 —
    Linear0_out and ReLU_out coexist at ReLU's output boundary — NOT the
    cumulative sum of every output (328). A naive "sum all layer outputs"
    engine would report 328 and over-predict.
    """
    model = build_simple_model().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert tracker.get_activation_memory() == 320
    assert tracker.per_layer_live_at_peak() == [("0", 160), ("1", 160)]
    assert sum(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == tracker.get_activation_memory()
    tracker.detach()


# ---------------------------------------------------------------------------
# 2. Residual add — the 2048 -> 1536 headline regression
# ---------------------------------------------------------------------------


def test_two_block_residual_steady_state_peak_is_1536() -> None:
    """The old hook engine reported 2048 B; the true steady-state peak is 1536 B.

    Each block input feeds a conv module AND a residual ``+``. The dispatch
    engine must free each block input at its own residual add (its last
    consumer), not retain it to the end of the forward. The peak is reached
    when three 512-B storages coexist (e.g. b1_out + b2_conv2_out + add_out).
    """
    model = _ResidualShortcutModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert tracker.get_activation_memory() == 1536
    # The peak snapshot holds three 512-B storages (not the buggy 2048 with
    # the retained stem). Names of the non-module add outputs are not pinned;
    # the byte multiset locks the structure.
    assert sorted(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == [512, 512, 512]
    assert sum(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == tracker.get_activation_memory()
    tracker.detach()


# ---------------------------------------------------------------------------
# 3. Diamond fan-out — shared tensor live until BOTH consumers run
# ---------------------------------------------------------------------------


def test_diamond_fan_out_shared_tensor_live_until_both_consumers() -> None:
    """shared_out (160 B) stays live through branch_a AND branch_b.

    Peak = shared(160) + branch_a(40) + branch_b(40) = 240, not 200 (the
    buggy value where the shared output is freed after the first consumer).
    """
    model = _DiamondModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert tracker.get_activation_memory() == 240
    assert tracker.per_layer_live_at_peak() == [
        ("shared", 160),
        ("branch_a", 40),
        ("branch_b", 40),
    ]
    tracker.detach()


# ---------------------------------------------------------------------------
# 4. View / alias dedup — one storage entry, counted once at max bytes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("view_cls", [_ViewModule, _TransposeModule])
def test_view_alias_shares_one_storage_entry(view_cls: type[nn.Module]) -> None:
    """A view/transpose of a live tensor shares its storage key (counted once).

    The linear output (2,20)=160 and its view alias the same storage, so the
    peak is 160 B — not 320 B, which would double-count the shared storage.
    """
    model = nn.Sequential(nn.Linear(10, 20), view_cls()).to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert tracker.get_activation_memory() == 160
    tracker.detach()


def test_expand_aliases_storage_counted_once() -> None:
    """An expanded view shares the aliased storage and is counted once."""
    model = nn.Sequential(nn.Linear(10, 20), _ExpandModule()).to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    # linear (2,20)=160; the expand aliases the same storage -> counted once.
    assert tracker.get_activation_memory() == 160
    tracker.detach()


def test_view_does_not_shrink_live_storage_bytes() -> None:
    """A view output must not shrink its storage's live byte count.

    linear0 (2,1000)=8000 and the slice view (2,50)=400 alias one storage;
    the storage stays fully allocated while the view keeps it alive, so the
    peak is 8000 + 4000 = 12000 — not 8000 from shrinking the live entry to
    the view's size.
    """
    model = nn.Sequential(nn.Linear(2, 1000), _SliceViewModule(), nn.Linear(50, 500)).to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 2, device="meta"))

    assert tracker.get_activation_memory() == 8000 + 4000
    tracker.detach()


# ---------------------------------------------------------------------------
# 5. In-place mutation — the storage is not freed
# ---------------------------------------------------------------------------


def test_inplace_op_does_not_free_storage() -> None:
    """An in-place ReLU mutates the linear output's storage in place.

    The storage is neither freed nor double-counted: peak stays 160 B. The
    in-place path is an uncertain mutation, so the tracker must record a
    conservative note rather than silently assume the storage was freed.
    """
    model = _InPlaceModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert tracker.get_activation_memory() == 160
    assert tracker.used_conservative_fallback is True
    assert tracker.conservative_notes != ()
    tracker.detach()


# ---------------------------------------------------------------------------
# 6. Tuple / dict outputs — pinned live until finalize_forward
# ---------------------------------------------------------------------------


def test_tuple_outputs_pinned_until_finalize() -> None:
    """A model returning ``(x, residual)`` pins BOTH outputs until finalize.

    x (2,10)=80 is pinned via add_model_inputs; h (2,20)=160 is the linear
    output. Both are model outputs, so both stay live until
    finalize_forward(): peak = 240. finalize_forward() clears the live set
    but preserves the peak.
    """
    model = _ResidualOutputModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    x = torch.empty(2, 10, device="meta")
    tracker.add_model_inputs(x)
    model(x)

    assert tracker.get_activation_memory() == 240
    assert sum(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == tracker.get_activation_memory()

    tracker.finalize_forward()
    assert tracker.get_activation_memory() == 240  # peak preserved
    tracker.detach()


def test_dict_outputs_pinned_until_finalize() -> None:
    """A dict output (HF-style) is pinned until finalize_forward()."""
    model = _DictOutputModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    # head (2,3)=24; the dict output is pinned until finalize.
    assert tracker.get_activation_memory() == 24
    tracker.finalize_forward()
    assert tracker.get_activation_memory() == 24
    tracker.detach()


# ---------------------------------------------------------------------------
# 7. Input / parameter exclusion — params, buffers, excluded inputs
# ---------------------------------------------------------------------------


def test_parameters_not_counted_as_activation_bytes() -> None:
    """build_simple_model has 964 B of parameters; the peak is activations only.

    Linear0 (10*20+20) + Linear1 (20*1+1) = 241 elements = 964 B. The peak
    (320 B) must never include parameter bytes.
    """
    model = build_simple_model().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert sum(tensor_bytes(p) for p in model.parameters()) == 964
    assert tracker.get_activation_memory() == 320
    tracker.detach()


def test_buffers_not_counted_as_activation_bytes() -> None:
    """A buffer used in forward is always-resident static memory, not activation.

    linear (2,20)=160 and the add output (2,20)=160 coexist at the add's
    output boundary; the buffer (20 floats = 80 B) is excluded. Peak = 320,
    not 400.
    """
    model = _BufferModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    # The buffer is torch.zeros(20) fp32 = 80 B; it is excluded from the peak.
    assert tracker.get_activation_memory() == 320
    tracker.detach()


def test_external_inputs_excluded_from_saved_tensor_pinning() -> None:
    """Registered external inputs are excluded from the saved-tensor pin.

    Autograd saves the model's external input x (2,10)=80 for backward;
    register_external_inputs(x) makes the saved-tensor pin skip it, so the
    peak stays the program-live 320 B, not 400 B.
    """
    model = build_simple_model().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    x = torch.empty(2, 10, device="meta", requires_grad=True)
    tracker.register_external_inputs(x)
    with tracker.saved_tensors_context():
        model(x)

    assert tracker.get_activation_memory() == 320
    tracker.detach()


# ---------------------------------------------------------------------------
# 8. Zero-sized tensors — handled without error
# ---------------------------------------------------------------------------


def test_zero_sized_tensors_handled_without_error() -> None:
    """A Linear(10,0) output (2,0) is 0 bytes; the tracker must not crash."""
    model = _ZeroSizeModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert tracker.get_activation_memory() == 0
    assert sum(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == tracker.get_activation_memory()
    tracker.detach()


# ---------------------------------------------------------------------------
# 9. Shared module invoked multiple times — deterministic / reentrant
# ---------------------------------------------------------------------------


def test_shared_module_multiple_invocations_deterministic_attribution() -> None:
    """A shared Linear called twice attributes both outputs to "shared".

    h1 (2,20)=160 and h2 (2,20)=160 coexist at the second call's output
    boundary, both attributed to "shared": peak = 320 and
    per_layer_live_at_peak() == [("shared", 320)]. The attribution is
    deterministic across runs (reentrant module-context handling).
    """
    model = _SharedModuleModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 20, device="meta"))

    assert tracker.get_activation_memory() == 320
    assert tracker.per_layer_live_at_peak() == [("shared", 320)]
    assert tracker.per_layer_memory()["shared"] == 320
    assert tracker.per_layer_memory()["head"] == 40

    # Reentrant: a second run (after reset) yields the same attribution.
    tracker.reset()
    model(torch.empty(2, 20, device="meta"))
    assert tracker.per_layer_live_at_peak() == [("shared", 320)]
    assert tracker.get_activation_memory() == 320
    tracker.detach()


# ---------------------------------------------------------------------------
# 10. Saved-tensor union — pinned through the forward/backward boundary
# ---------------------------------------------------------------------------


def test_saved_tensors_pinned_through_forward_backward_boundary() -> None:
    """Autograd saved tensors are pinned into the live set (union semantics).

    build_simple_model on (2,10) with the saved-tensor context active:
    x (2,10)=80 saved by Linear0; linear0_out (2,20)=160 saved by ReLU and
    Linear1 (same storage, deduped); relu_out (2,20)=160 saved by Linear1;
    linear1_out (2,1)=8 is the final output. Parameter storages are excluded.
    Peak = 80 + 160 + 160 + 8 = 408.
    """
    model = build_simple_model().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    x = torch.empty(2, 10, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)

    assert tracker.get_activation_memory() == 408
    tracker.detach()


# ---------------------------------------------------------------------------
# 11. Forward exception — propagate, reset in finally, no stale state
# ---------------------------------------------------------------------------


def test_forward_exception_propagates_and_leaves_no_stale_state() -> None:
    """A forward that raises propagates the original exception and resets.

    The tracker must clear all accumulated state in a finally block: after
    the exception the peak is 0 and per-layer is empty, and a subsequent
    forward on a working model gives the exact expected peak (320).
    """
    model = _BoomModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    with pytest.raises(RuntimeError, match="boom"):
        model(torch.empty(2, 10, device="meta"))

    assert tracker.get_activation_memory() == 0
    assert tracker.per_layer_memory() == {}

    tracker.detach()
    working = build_simple_model().to("meta")
    tracker.attach(working)
    working(torch.empty(2, 10, device="meta"))
    assert tracker.get_activation_memory() == 320
    assert sum(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == tracker.get_activation_memory()
    tracker.detach()


# ---------------------------------------------------------------------------
# 12. Unsupported / uncertain operation — never silently lower the estimate
# ---------------------------------------------------------------------------


def test_uncertain_operation_retains_conservatively_and_notes() -> None:
    """A custom autograd Function is an uncertain dispatch boundary.

    The tracker must not silently lower the estimate: it retains the affected
    storages conservatively and records a note in conservative_notes. The
    peak is never below the true coexistence (the linear output, 160 B).
    """
    model = _CustomOpModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert tracker.used_conservative_fallback is True
    assert tracker.conservative_notes != ()
    assert tracker.get_activation_memory() >= 160
    tracker.detach()


# ---------------------------------------------------------------------------
# 13. Peak-snapshot invariant — sum(per_layer_live_at_peak()) == peak
# ---------------------------------------------------------------------------


def test_peak_snapshot_invariant_holds_across_topologies() -> None:
    """sum(per_layer_live_at_peak()) == get_activation_memory() for every topology.

    compute_backward_peak relies on this invariant; a tracker that breaks it
    (e.g. by snapshotting a stale live set) corrupts the backward simulation.
    """
    cases: list[tuple[nn.Module, tuple[int, ...]]] = [
        (build_simple_model().to("meta"), (2, 10)),
        (_DiamondModel().to("meta"), (2, 10)),
        (_ResidualShortcutModel().to("meta"), (2, 10)),
        (_SharedModuleModel().to("meta"), (2, 20)),
        (_InPlaceModel().to("meta"), (2, 10)),
    ]
    for model, shape in cases:
        tracker = TraceLivenessTracker()
        tracker.attach(model)
        model(torch.empty(*shape, device="meta"))
        assert sum(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == tracker.get_activation_memory()
        tracker.detach()


# ---------------------------------------------------------------------------
# 14. Execution-order invariant — producer execution order preserved
# ---------------------------------------------------------------------------


def test_per_layer_live_at_peak_preserves_execution_order() -> None:
    """Live-at-peak entries follow forward execution order, not name order.

    The diamond model executes shared -> branch_a -> branch_b; alphabetical
    sorting would order them branch_a, branch_b, shared and corrupt the
    reverse-execution walk of compute_backward_peak.
    """
    model = _DiamondModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert tracker.per_layer_live_at_peak() == [
        ("shared", 160),
        ("branch_a", 40),
        ("branch_b", 40),
    ]
    tracker.detach()


# ---------------------------------------------------------------------------
# Checkpoint API surface — mark_checkpointed / checkpointed_modules
# ---------------------------------------------------------------------------


def test_mark_checkpointed_and_checkpointed_modules() -> None:
    """mark_checkpointed records a module; checkpointed_modules reports it sorted."""
    model = build_simple_model().to("meta")
    assert isinstance(model, nn.Sequential)
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    assert tracker.checkpointed_modules == ()
    tracker.mark_checkpointed(model[1])  # the ReLU
    assert tracker.checkpointed_modules == ("1",)
    tracker.detach()


# ---------------------------------------------------------------------------
# 15. SDPA recompute accounting — attention matrix saved vs recomputed
# ---------------------------------------------------------------------------
#
# Real GPU flash/mem-efficient kernels recompute the [B,H,N,N] attention
# matrix in backward; the math path saves it. The tracker must model SDPA
# as recomputed by default (the no-GPU modern-GPU assumption), keep counting
# it when the math path applies or `no_flash_attn=True` is set, and never
# classify manual attention (matmul + softmax) as SDPA.
#
# Backends exercised (CPU):
# - meta: the SDPA kernel cannot be probed; the op decomposes into the math
#   primitives (bmm / _safe_softmax / ...) which save the matrix. The
#   contract is the modern-GPU default: recompute + forward pseudo-fusion.
# - real CPU: the default kernel is `_scaled_dot_product_flash_attention_for_cpu`
#   (recomputes the matrix); `sdpa_kernel(SDPBackend.MATH)` forces the math
#   decomposition, which gets the same device-independent treatment: the
#   prediction target is a modern GPU whose fused kernel recomputes the
#   matrix and never allocates the phantom intermediates.
#
# Saved set on the math path (both modules, fp32): x (1024 B) + the q/k/v
# bmm copies (2048 B each) + the attention matrix (1024 B) = 8192 B. Under
# recompute the matrix drops out: 7168 B. The matrix is exactly 1024 B, so
# every assertion below pins it by an exact byte count.


def test_sdpa_recompute_meta_default_excludes_attention_matrix() -> None:
    """SDPA on meta with the default (recompute) assumption: matrix NOT saved.

    On meta the kernel cannot be probed, so the no-GPU modern-GPU default
    assumes flash/mem-efficient eligibility: the [B,H,N,N] attention-
    probability output is modeled as recomputed, not saved. The math
    decomposition meta actually runs saves it (1024 B) — that is the DETR
    over-count this contract removes.

    Recompute saved set: x (1024) + q/k/v copies (2048 x 3) = 7168 B. The
    peak adds the qkv projection (6144) and the scaled q/k^T copies
    (2048 x 2) = 17408 B. The current tracker has no SDPA awareness and
    pins the matrix too: 18432 B (RED).
    """
    model = _SdpaAttentionModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    x = torch.empty(2, 8, 16, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)

    assert tracker.get_activation_memory() == 17408
    # Recompute only removes the matrix from the saved set; the peak never
    # drops below the true saved set (7168 B without the matrix).
    assert tracker.get_activation_memory() >= 7168
    tracker.detach()


def test_sdpa_math_path_forced_pseudo_fuses_like_meta() -> None:
    """Forcing the math path (real CPU) gets the same fused accounting as meta.

    The CPU default SDPA kernel is
    ``_scaled_dot_product_flash_attention_for_cpu`` (recomputes the matrix);
    ``sdpa_kernel(SDPBackend.MATH)`` forces the math decomposition — the
    same path meta runs.  The policy is device-independent: the prediction
    target is a modern GPU whose fused kernel recomputes the matrix and
    never allocates the phantom intermediates, so the math path is
    recompute-marked and pseudo-fused too: peak = 17408 B (saved 7168,
    matrix excluded).
    """
    model = _SdpaAttentionModel().to("cpu")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    x = torch.empty(2, 8, 16, device="cpu", requires_grad=True)
    with tracker.saved_tensors_context():
        with sdpa_kernel(SDPBackend.MATH):
            model(x)

    assert tracker.get_activation_memory() == 17408
    assert tracker.used_sdpa_recompute is True
    tracker.detach()


def test_manual_attention_always_counts_attention_matrix() -> None:
    """Manual attention (matmul + softmax) is never classified as SDPA.

    HF ViT-style attention saves the [B,H,N,N] matrix (1024 B) — it is
    genuinely saved on GPU. Peak = 16384 B: the saved set (8192 incl. the
    matrix) plus the qkv projection (6144) and the transient qk/attn
    matrices (1024 x 2) at the peak boundary. The recompute marker must
    stay False: no SDPA op ran.
    """
    model = _ManualAttentionModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    x = torch.empty(2, 8, 16, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)

    assert tracker.get_activation_memory() == 16384
    assert tracker.used_sdpa_recompute is False
    tracker.detach()


def test_sdpa_trace_records_recompute_marker_and_note() -> None:
    """The trace records an SDPA marker and a recompute note.

    When an SDPA op runs in recompute mode the tracker must surface
    ``used_sdpa_recompute`` and a note naming the assumption (the
    ``_scaled_dot_product_attention*`` op family), so reports can tell the
    user the matrix was modeled as recomputed rather than saved.
    """
    model = _SdpaAttentionModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    x = torch.empty(2, 8, 16, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)

    assert tracker.used_sdpa_recompute is True
    assert any("scaled_dot_product_attention" in note for note in tracker.sdpa_notes)
    tracker.detach()


def test_no_flash_attn_restores_full_counting() -> None:
    """no_flash_attn=True forces the conservative count-everything behavior.

    The flag restores the pre-fix numbers exactly: the matrix is saved
    again and the peak returns to 18432 B (the current tracker's value),
    with the recompute marker off.
    """
    model = _SdpaAttentionModel().to("meta")
    tracker = TraceLivenessTracker(no_flash_attn=True)
    tracker.attach(model)

    x = torch.empty(2, 8, 16, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)

    assert tracker.get_activation_memory() == 18432
    assert tracker.used_sdpa_recompute is False
    tracker.detach()


@pytest.mark.parametrize(
    ("model_cls", "device", "backend", "no_flash_attn", "min_saved"),
    [
        (_ManualAttentionModel, "meta", None, False, 8192),
        (_SdpaAttentionModel, "cpu", SDPBackend.MATH, False, 7168),
        (_SdpaAttentionModel, "meta", None, True, 8192),
    ],
)
def test_peak_never_below_true_saved_set_when_recompute_inapplicable(
    model_cls: type[nn.Module], device: str, backend: SDPBackend | None, no_flash_attn: bool, min_saved: int
) -> None:
    """Recompute-inapplicable paths never drop below the true saved set.

    The true saved set is 8192 B: x (1024) + q/k/v bmm copies (2048 x 3) +
    the [B,H,N,N] matrix (1024).  Manual attention and no_flash_attn=True
    keep the matrix counted — the peak must never fall below 8192 B.  The
    forced math path is recompute-marked (device-independent policy), which
    drops only the matrix from the saved set: floor 7168 B.
    """
    model = model_cls().to(device)
    tracker = TraceLivenessTracker(no_flash_attn=no_flash_attn)
    tracker.attach(model)

    x = torch.empty(2, 8, 16, device=device, requires_grad=True)
    with tracker.saved_tensors_context():
        if backend is not None:
            with sdpa_kernel(backend):
                model(x)
        else:
            model(x)

    assert tracker.get_activation_memory() >= min_saved
    tracker.detach()


# ---------------------------------------------------------------------------
# 16. Forward SDPA pseudo-fusion — no [B,H,N,N] storage survives the live set
# ---------------------------------------------------------------------------


def _run_seq512(no_flash_attn: bool) -> TraceLivenessTracker:
    model = _SdpaSeq512Model().to("meta")
    tracker = TraceLivenessTracker(no_flash_attn=no_flash_attn)
    tracker.attach(model)
    x = torch.empty(2, 512, 256, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)
    return tracker


def test_forward_pseudo_fusion_drops_attention_matrices_from_live_set() -> None:
    """The fused forward live set holds q/out-sized storages, never [N,N] ones.

    A real fused SDPA kernel keeps q/k/v projections + attn_output resident
    and never allocates the math decomposition's phantom [B,H,N,N]
    intermediates.  After the pseudo-fusion, neither the final live refs nor
    the peak snapshot may contain a [.., N, N] tensor with N >= 512, while
    the q/out-sized storages must be present.
    """
    tracker = _run_seq512(no_flash_attn=False)

    matrix_bytes = 2 * 4 * 512 * 512 * 4
    assert tracker.used_sdpa_recompute is True
    for tensor in tracker._live_refs.values():
        assert not (tensor.dim() >= 2 and tensor.shape[-1] >= 512 and tensor.shape[-1] == tensor.shape[-2])
    assert matrix_bytes not in tracker._peak_live_snapshot.values()
    assert any(tuple(t.shape) == (2, 4, 512, 64) for t in tracker._live_refs.values())
    tracker.detach()


def test_no_flash_attn_keeps_attention_matrices_in_live_set() -> None:
    """no_flash_attn=True restores per-op math counting: the matrix is live.

    Inverse of the fusion contract: with the escape hatch on, the [B,H,N,N]
    attention matrix storage is recorded per-op and shows up in the live
    set at its full 8,388,608 B.
    """
    tracker = _run_seq512(no_flash_attn=True)

    assert tracker.used_sdpa_recompute is False
    assert any(t.dim() >= 2 and t.shape[-1] >= 512 and t.shape[-1] == t.shape[-2] for t in tracker._live_refs.values())
    assert 2 * 4 * 512 * 512 * 4 in tracker._peak_live_snapshot.values()
    tracker.detach()


def test_fused_peak_below_math_counting_peak() -> None:
    """The fused forward peak is strictly below the per-op math peak."""
    fused = _run_seq512(no_flash_attn=False).get_activation_memory()
    math_counted = _run_seq512(no_flash_attn=True).get_activation_memory()

    assert fused < math_counted


class _SdpaSeq512DropoutModel(nn.Module):
    """_SdpaSeq512Model with attention dropout p=0.1 (train mode default).

    Dropout inserts an out-of-place mul producing a fresh [B,H,N,N] storage
    between the softmax and the attn@V matmul; the fusion window must still
    close on the matmul instead of degenerating to the end-of-forward flush.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(256, 768)  # stacked q,k,v: B*N*H*D*3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Bn, Nn, _ = x.shape
        qkv = self.proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(Bn, Nn, 4, 64).transpose(1, 2)
        k = k.view(Bn, Nn, 4, 64).transpose(1, 2)
        v = v.view(Bn, Nn, 4, 64).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)


def _run_seq512_dropout(no_flash_attn: bool) -> TraceLivenessTracker:
    model = _SdpaSeq512DropoutModel().to("meta")
    tracker = TraceLivenessTracker(no_flash_attn=no_flash_attn)
    tracker.attach(model)
    x = torch.empty(2, 512, 256, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)  # fresh module => train mode => dropout active
    return tracker


def test_attention_dropout_window_closes_and_fuses() -> None:
    """Attention dropout > 0 must not degenerate the fusion to the flush.

    With dropout p>0 the math path materializes dropped probs as a NEW
    [B,H,N,N] storage inside the window; the attn@V close check must see
    that storage, else the window stays open until forward end, aborts, and
    byte-matches the conservative per-op counting.
    """
    tracker = _run_seq512_dropout(no_flash_attn=False)

    assert not any("sdpa fusion aborted" in note for note in tracker.conservative_notes)
    assert tracker.used_sdpa_recompute is True
    for tensor in tracker._live_refs.values():
        assert not (tensor.dim() >= 2 and tensor.shape[-1] >= 512 and tensor.shape[-1] == tensor.shape[-2])
    fused = tracker.get_activation_memory()
    tracker.detach()

    math_counted = _run_seq512_dropout(no_flash_attn=True).get_activation_memory()
    assert fused < math_counted


class _CrossAttnDropoutModel(nn.Module):
    """Cross-attention SDPA: q seq=100 attends to k/v seq=625 (dropout 0.1).

    The score matrix [B,H,100,625] is rectangular; the fusion window must
    open on it exactly like a square one and close at the attn@V matmul.
    """

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(256, 256)
        self.kv_proj = nn.Linear(256, 512)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x_q).view(2, 100, 4, 64).transpose(1, 2)
        kv = self.kv_proj(x_kv).view(2, 625, 4, 128)
        k, v = kv.chunk(2, dim=-1)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)


def test_cross_attention_window_closes_and_fuses() -> None:
    """Rectangular cross-attention windows fuse like square ones.

    The decoder cross-attention shape [B,H,Nq,Nk] with Nq != Nk must open a
    window at ``_safe_softmax`` and close at attn@V; before the geometry
    generalization no window opened and the phantom [B,H,100,625] storages
    (dropout mask, dropped probs) stayed in the live set.
    """
    model = _CrossAttnDropoutModel().to("meta")
    tracker = TraceLivenessTracker(no_flash_attn=False)
    tracker.attach(model)

    x_q = torch.empty(2, 100, 256, device="meta", requires_grad=True)
    x_kv = torch.empty(2, 625, 256, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x_q, x_kv)

    assert not any("sdpa fusion aborted" in note for note in tracker.conservative_notes)
    assert tracker.used_sdpa_recompute is True
    for tensor in tracker._live_refs.values():
        assert not (tensor.dim() >= 2 and tensor.shape[-1] == 625 and tensor.shape[-2] == 100)
    fused = tracker.get_activation_memory()
    tracker.detach()

    conservative = TraceLivenessTracker(no_flash_attn=True)
    conservative.attach(model)
    with conservative.saved_tensors_context():
        model(x_q, x_kv)
    assert fused < conservative.get_activation_memory()
    conservative.detach()


def test_meta_saved_tensor_estimate_excludes_dropout_artifacts() -> None:
    """The meta estimator excludes SDPA dropout masks/dropped probs.

    With attention dropout p>0 the math decomposition saves the dropout mask
    (MulBackward) and the dropped probs (BmmBackward) — storages a fused
    kernel never keeps (RNG recomputation). Under ``no_flash_attn=False``
    every attention-geometry save must be excluded; under True they count.
    """
    model = _CrossAttnDropoutModel().to("meta")
    inputs = (torch.empty(2, 100, 256, device="meta"), torch.empty(2, 625, 256, device="meta"))
    marker = _SdpaRecomputeMarker(no_flash_attn=False)
    static = {storage_key(p) for p in model.parameters()}
    seen: set[int] = set()
    unmarked: list[tuple[tuple[int, ...], int]] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        key = storage_key(tensor)
        if key not in seen and key not in static:
            seen.add(key)
            if tensor.dim() >= 2 and tuple(tensor.shape[-2:]) == (100, 625) and key not in marker.recompute_storages:
                unmarked.append((tuple(tensor.shape), tensor.numel() * tensor.element_size()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), marker:
        model(*inputs)

    est_false = estimate_saved_tensors_meta(model, inputs, no_flash_attn=False)
    est_true = estimate_saved_tensors_meta(model, inputs, no_flash_attn=True)

    assert est_false.bytes_used < est_true.bytes_used
    assert unmarked == []


class _StandaloneSafeSoftmax(nn.Module):
    """Dispatches _safe_softmax with no preceding score-producing op."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten._safe_softmax(x, dim=-1)


class _ReturnsProbs(nn.Module):
    """Real score producer, then _safe_softmax whose result IS the output.

    The window opens but CLOSE never fires (no attn@V matmul), so the
    end-of-forward guard must abort-flush the suppressed records verbatim.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(x, x.transpose(-2, -1))
        return torch.ops.aten._safe_softmax(scores, dim=-1)


def test_standalone_safe_softmax_records_normally_without_crash() -> None:
    """A standalone _safe_softmax (no score producer) never opens a window."""
    model = _StandaloneSafeSoftmax().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)

    out = model(torch.empty(2, 4, 8, 8, device="meta"))

    assert tuple(out.shape) == (2, 4, 8, 8)
    assert tracker.get_activation_memory() == tensor_bytes(out)
    assert tracker.used_conservative_fallback is True  # uncertain-dispatch note
    tracker.detach()


def test_unclosed_window_aborts_flushes_verbatim_and_notes_fallback() -> None:
    """A window still open at forward end flushes verbatim + notes fallback.

    The aborted run must byte-match the no_flash_attn=True run: the
    conservative fallback can never under-predict.
    """
    model = _ReturnsProbs().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)
    model(torch.empty(2, 4, 8, 8, device="meta", requires_grad=True))
    aborted_peak = tracker.get_activation_memory()
    assert any("sdpa fusion aborted" in note for note in tracker.conservative_notes)
    tracker.detach()

    math_tracker = TraceLivenessTracker(no_flash_attn=True)
    math_tracker.attach(model)
    model(torch.empty(2, 4, 8, 8, device="meta", requires_grad=True))

    assert math_tracker.get_activation_memory() == aborted_peak
    math_tracker.detach()
