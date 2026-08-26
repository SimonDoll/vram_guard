"""Unit tests for backward-pass saved-tensor estimation."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint

from vram_guard.builder import build_model
from vram_guard.core.backward import SavedTensorEstimate, estimate_saved_tensors
from vram_guard.core.devices import init_meta_weights


def test_meta_mode_returns_positive_estimate() -> None:
    with init_meta_weights():
        model = build_model("tests._fixtures:build_simple_model")
        inputs = torch.empty(2, 10, dtype=torch.float32, device="meta")

    estimate = estimate_saved_tensors(model, inputs, mode="meta")

    assert isinstance(estimate, SavedTensorEstimate)
    assert estimate.bytes_used > 0


def test_cpu_mode_returns_positive_estimate() -> None:
    model = build_model("tests._fixtures:build_simple_model")
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu")

    assert isinstance(estimate, SavedTensorEstimate)
    assert estimate.bytes_used > 0


def test_cpu_mode_deduplicates_aliased_views() -> None:
    class AliasModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x * x
            z = x.view_as(x) * x
            return (y + z).sum()

    model = AliasModel()
    inputs = torch.randn(2, 10, requires_grad=True)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu")

    assert estimate.bytes_used > 0, "expected saved tensors from non-constant multiplication"
    assert estimate.bytes_used <= 2 * 10 * 4, "aliased views should share one storage"


def test_meta_mode_deduplicates_aliased_views() -> None:
    """The meta saved-tensor estimate must dedup aliased views by storage.

    The meta device has no usable ``data_ptr()``, so the naive estimate counted
    every aliased view independently (inflating the DETR-style over-prediction).
    Saved tensors must be deduplicated by storage identity — the same semantics
    the CPU path already enforces via ``data_ptr()`` — so the estimate reflects
    the real unique-storage resident footprint during the backward pass.
    """

    class AliasModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x * x
            z = x.view_as(x) * x
            return (y + z).sum()

    with init_meta_weights():
        model = AliasModel()
        inputs = torch.empty(2, 10, dtype=torch.float32, device="meta")

    estimate = estimate_saved_tensors(model, inputs, mode="meta")

    assert estimate.bytes_used > 0, "expected saved tensors from non-constant multiplication"
    # y (2x10), z is a view of x's storage but multiplied; the two products
    # each save their input. Aliased views of the same storage are counted once.
    assert estimate.bytes_used <= 2 * 10 * 4, "aliased views should share one storage"


def test_cpu_mode_matches_meta_mode_on_deep_sequential() -> None:
    """CPU and meta saved-tensor sums must agree on the same model.

    Both paths deduplicate saved tensors by storage identity
    (``id(t.untyped_storage())``); autograd's saved-tensor set is
    device-independent (decided by the formula graph's ``needs_input_grad``),
    so a deep model with 30 unique saved activations must produce identical
    byte totals on CPU and on the meta device.
    """
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(20, 20) for _ in range(30)])
    inputs = torch.randn(2, 20, dtype=torch.float32, requires_grad=True)

    cpu_estimate = estimate_saved_tensors(model, inputs, mode="cpu")
    meta_estimate = estimate_saved_tensors(model.to("meta"), inputs.to("meta"), mode="meta")

    # Each Linear saves its input (2,20)=160; the weights (20,20)=1600 each
    # are parameters — always-resident static memory counted by the breakdown,
    # so both estimators exclude them: 30 inputs = 4800 B of unique storages.
    assert meta_estimate.bytes_used == 30 * 160
    assert cpu_estimate.bytes_used == meta_estimate.bytes_used


def test_cpu_mode_populates_per_layer_residency() -> None:
    """The CPU estimate must attribute saved storages to their producing leaf.

    ``per_layer`` drives the profiler's backward-peak simulation
    (``compute_backward_peak`` walks the residency in forward order); an empty
    map made cpu mode fall back to the forward live set and silently drop the
    saved-tensor term from ``peak_estimate``. Each newly-deduplicated storage
    is attributed to the leaf module whose forward is executing when the
    saving op runs (the same consumer-side semantics as the meta estimator).
    Parameter storages (Linear weights) are excluded — they are always
    resident and counted by the breakdown — so Linear(10,20) contributes only
    its saved input (2,10)=80, ReLU saves its output (2,20)=160, and the final
    Linear contributes nothing new (its input was already saved by the ReLU
    and its weight is a parameter).
    """
    model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu")

    assert estimate.per_layer == {"0": 80, "1": 160}
    assert sum(estimate.per_layer.values()) == estimate.bytes_used


def test_meta_mode_with_non_tensor_inputs_raises() -> None:
    with init_meta_weights():
        model = build_model("tests._fixtures:build_simple_model")

    bad_inputs = ["not a tensor"]

    with pytest.raises(TypeError):
        estimate_saved_tensors(model, bad_inputs, mode="meta")


def test_cpu_mode_counts_saved_tensors_for_linear() -> None:
    model = nn.Linear(10, 5, bias=False)
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu")

    assert estimate.bytes_used >= 2 * 10 * 4, "Linear must save at least the input batch"


def test_cpu_mode_autocast_bf16_with_fp32_weights() -> None:
    """fp32 model + bf16 autocast forward must succeed (native-AMP semantics)."""
    model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
    inputs = torch.randn(2, 10, requires_grad=True)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu", autocast_dtype=torch.bfloat16)

    assert estimate.bytes_used > 0


def test_cpu_mode_accepts_dict_output() -> None:
    model = build_model("tests._fixtures:build_dict_output_model")
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu")

    assert estimate.bytes_used > 0


def test_cpu_mode_accepts_tuple_with_non_tensor_leaf() -> None:
    class TupleWithLabelModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(10, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, str]:
            return self.head(x), "label"

    model = TupleWithLabelModel()
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu")

    assert estimate.bytes_used > 0


def test_cpu_mode_non_tensor_output_returns_zero() -> None:
    class StringOutputModel(nn.Module):
        def forward(self, x: torch.Tensor) -> str:
            del x  # unused
            return "hello"

    model = StringOutputModel()
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu")

    assert estimate.bytes_used == 0


def test_cpu_mode_accepts_dict_inputs() -> None:
    model = build_model("tests._fixtures:build_dict_input_model")
    inputs = {
        "input_ids": torch.randint(0, 10, (2, 10), dtype=torch.int64),
        "attention_mask": torch.rand(2, 10, dtype=torch.float32, requires_grad=True),
    }

    estimate = estimate_saved_tensors(model, inputs, mode="cpu")

    assert estimate.bytes_used > 0


class _PlainCheckpointedTwin(nn.Module):
    """Architectural twin of the checkpointed fixture without checkpoint calls."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.block = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 20),
        )
        self.head = nn.Linear(20, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block(x)
        return self.head(x)


def test_meta_mode_checkpointed_model_excludes_segment_internals() -> None:
    """The saved-tensor estimate must not count a checkpointed segment's internals.

    The meta estimate re-runs the model's forward under
    ``saved_tensors_hooks``, so a real ``torch.utils.checkpoint`` call
    shadows its segment's internal saves (nested saved-tensor hooks replace
    the outer ones for the segment).  Only the boundary input, the segment
    output (saved by the downstream consumer), and the non-checkpointed
    layers' saves are counted — parameter storages (stem and head weights)
    are excluded as always-resident static memory: input (2,10)=80 + boundary
    (2,10)=80 + segment output saved by head (2,20)=160 = 320 B.
    Deterministic because meta tensors have no storage dedup.
    """
    with init_meta_weights():
        model = build_model("tests._fixtures:build_checkpointed_model")
        inputs = torch.empty(2, 10, dtype=torch.float32, device="meta")

    estimate = estimate_saved_tensors(model, inputs, mode="meta")

    assert estimate.bytes_used == 320


def test_meta_mode_plain_twin_counts_segment_internals() -> None:
    """Without checkpointing, the same architecture saves every internal.

    The plain twin calls the block directly, so the estimate additionally
    counts the segment's internal activations: block.0 saves its input
    (2,10)=80, ReLU saves its output (2,20)=160 — 480 B total vs 320 B with
    the checkpoint active. Parameter storages are excluded from both. The
    flowing activation through the Sequential aliases one storage, so dedup
    counts the (2,20) activation once rather than once per consumer.
    """
    with init_meta_weights():
        model = _PlainCheckpointedTwin()
        inputs = torch.empty(2, 10, dtype=torch.float32, device="meta")

    estimate = estimate_saved_tensors(model, inputs, mode="meta")

    assert estimate.bytes_used == 480


def test_meta_mode_disable_checkpointing_neutralizes_segment() -> None:
    """disable_checkpointing must account the checkpointed model as if un-checkpointed.

    Neutralizing torch.utils.checkpoint during the estimate's forward must
    produce the same total as the plain twin (480 B): every internal saved
    activation of the segment is counted (with aliased views deduplicated and
    parameter storages excluded).  This is what the --no-checkpoint-detection
    comparison relies on.
    """
    with init_meta_weights():
        model = build_model("tests._fixtures:build_checkpointed_model")
        inputs = torch.empty(2, 10, dtype=torch.float32, device="meta")

    estimate = estimate_saved_tensors(model, inputs, mode="meta", disable_checkpointing=True)

    assert estimate.bytes_used == 480


def test_cpu_mode_disable_checkpointing_neutralizes_segment() -> None:
    """CPU estimation must count checkpoint internals when disabled."""
    model = build_model("tests._fixtures:build_checkpointed_model")
    inputs = torch.randn(2, 10, dtype=torch.float32)

    estimate = estimate_saved_tensors(model, inputs, mode="cpu", disable_checkpointing=True)

    assert estimate.bytes_used == 480


class _KwargCheckpointModel(nn.Module):
    """A model whose checkpointed block takes a keyword argument."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def block(y: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
            return y * scale

        x = self.stem(x)
        return torch.utils.checkpoint.checkpoint(block, x, scale=2.0, use_reentrant=False)


class _KwargCheckpointTwin(nn.Module):
    """Architectural twin of _KwargCheckpointModel without the checkpoint call."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        return x * 2.0


def test_disable_checkpointing_forwards_function_kwargs() -> None:
    """The checkpoint noop must forward kwargs to the wrapped function.

    Pre-fix the noop called ``function(*args)`` and dropped ``**kwargs``, so
    ``block(x)`` was invoked without ``scale`` and raised a TypeError. With
    the fix the estimate must not raise and must match the plain twin.
    """
    with init_meta_weights():
        model = _KwargCheckpointModel()
        twin = _KwargCheckpointTwin()
        inputs = torch.empty(2, 10, dtype=torch.float32, device="meta")

    estimate = estimate_saved_tensors(model, inputs, mode="meta", disable_checkpointing=True)
    twin_estimate = estimate_saved_tensors(twin, inputs, mode="meta")

    assert estimate.bytes_used > 0
    assert estimate.bytes_used == twin_estimate.bytes_used


class _SequentialCheckpointModel(nn.Module):
    """A model that checkpoints a chain of modules via checkpoint_sequential."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.lin1 = nn.Linear(10, 20)
        self.lin2 = nn.Linear(20, 20)
        self.head = nn.Linear(20, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = torch.utils.checkpoint.checkpoint_sequential([self.lin1, self.lin2], 1, x)
        return self.head(x)


class _SequentialCheckpointTwin(nn.Module):
    """Architectural twin of _SequentialCheckpointModel without checkpointing."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.lin1 = nn.Linear(10, 20)
        self.lin2 = nn.Linear(20, 20)
        self.head = nn.Linear(20, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.lin2(self.lin1(x))
        return self.head(x)


def test_disable_checkpointing_applies_sequential_chain() -> None:
    """The checkpoint_sequential noop must apply every function in order.

    Pre-fix the noop called ``functions(input)`` on a list, raising a
    TypeError. With the fix the estimate must not raise and must match the
    plain un-checkpointed twin.
    """
    with init_meta_weights():
        model = _SequentialCheckpointModel()
        twin = _SequentialCheckpointTwin()
        inputs = torch.empty(2, 10, dtype=torch.float32, device="meta")

    estimate = estimate_saved_tensors(model, inputs, mode="meta", disable_checkpointing=True)
    twin_estimate = estimate_saved_tensors(twin, inputs, mode="meta")

    assert estimate.bytes_used > 0
    assert estimate.bytes_used == twin_estimate.bytes_used
