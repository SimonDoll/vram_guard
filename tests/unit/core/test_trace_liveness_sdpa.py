"""SDPA behavior tests for :mod:`vram_guard.core.trace_liveness.TraceLivenessTracker`.

Two sections:

- **SDPA recompute accounting** — the ``[B,H,N,N]`` attention matrix is
  modeled as recomputed by default (the modern-GPU assumption); the math path
  and ``no_flash_attn=True`` restore full counting; manual attention is never
  classified as SDPA.
- **Forward pseudo-fusion** — the fused forward live set holds q/out-sized
  storages and never the phantom ``[B,H,N,N]`` intermediates: the seq=512
  contract, the attention-dropout regression, rectangular cross-attention
  windows, and the conservative abort paths.

Core liveness contract tests live in ``test_trace_liveness.py``;
gradient-checkpointing scope handling in
``test_trace_liveness_checkpoint.py``.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from vram_guard.core._util import storage_key, tensor_bytes
from vram_guard.core.backward import _SdpaRecomputeMarker, estimate_saved_tensors
from vram_guard.core.trace_liveness import TraceLivenessTracker

# ---------------------------------------------------------------------------
# Local models — SDPA attention fixtures
# ---------------------------------------------------------------------------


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

    est_false = estimate_saved_tensors(model, inputs, mode="meta", no_flash_attn=False)
    est_true = estimate_saved_tensors(model, inputs, mode="meta", no_flash_attn=True)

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
