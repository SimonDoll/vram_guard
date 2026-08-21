"""Unit tests for :mod:`vram_guard.core.hooks.ActivationTracker`."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint

from tests._fixtures import (
    build_checkpointed_model,
    build_dict_input_model,
    build_multi_head_attention_model,
    build_multi_output_model,
    build_residual_model,
    build_simple_model,
    build_tuple_output_model,
)
from vram_guard.core import checkpointing
from vram_guard.core.checkpointing import GradientCheckpointingContext
from vram_guard.core.dag import build_consumer_graph
from vram_guard.core.hooks import ActivationTracker

# ------------------------------------------------------------------
#  Helpers
# ------------------------------------------------------------------


def _build_linear_relu() -> nn.Sequential:
    """Return ``Sequential(Linear(10, 20), ReLU())``."""
    return nn.Sequential(nn.Linear(10, 20), nn.ReLU())


class _NonTensorOutputModule(nn.Module):
    """A leaf module whose forward returns a plain ``int`` (no tensors)."""

    def forward(self, x: torch.Tensor) -> int:  # noqa: D401
        return x.shape[0]


class _MixedOutputModel(nn.Module):
    """Model with one tensor-producing layer and one non-tensor layer."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 5)
        self.non_tensor = _NonTensorOutputModule()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        return self.linear(x), self.non_tensor(x)


def _build_deep_sequential() -> nn.Sequential:
    """Return a 4-layer sequential model (Linear, ReLU, Linear, ReLU)."""
    return nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 10),
        nn.ReLU(),
    )


class _ResidualModel(nn.Module):
    """A small residual block: x + Linear(ReLU(Linear(x)))."""

    def __init__(self) -> None:
        super().__init__()
        self.linear1 = nn.Linear(10, 20)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(20, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear2(self.relu(self.linear1(x)))


# ------------------------------------------------------------------
#  Tests — Sequential(Linear, ReLU)
# ------------------------------------------------------------------


def test_activation_memory_linear_relu() -> None:
    """Linear(10→20) + ReLU on input (2, 10) → 320 bytes peak."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(2, 10)
    model(x)

    # Linear: 2 * 20 * 4 = 160 bytes
    # ReLU:   2 * 20 * 4 = 160 bytes
    assert tracker.get_activation_memory() == 320
    tracker.detach()


def test_per_layer_memory_linear_relu() -> None:
    """Per-layer breakdown for Linear → ReLU."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    per_layer = tracker.per_layer_memory()
    assert per_layer["0"] == 160  # Linear (named "0" in Sequential)
    assert per_layer["1"] == 160  # ReLU   (named "1" in Sequential)
    tracker.detach()


# ------------------------------------------------------------------
#  Tests — tuple-output model
# ------------------------------------------------------------------


def test_activation_memory_tuple_output() -> None:
    """TupleOutputModel on input (4, 10) → 128 bytes total."""
    model = build_tuple_output_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(4, 10)
    model(x)

    # head_a: 4 * 3 * 4 = 48 bytes
    # head_b: 4 * 5 * 4 = 80 bytes
    assert tracker.get_activation_memory() == 128
    tracker.detach()


def test_per_layer_memory_tuple_output() -> None:
    """Per-layer breakdown for multi-head model."""
    model = build_tuple_output_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(4, 10))

    per_layer = tracker.per_layer_memory()
    assert per_layer["head_a"] == 48
    assert per_layer["head_b"] == 80
    tracker.detach()


# ------------------------------------------------------------------
#  Saved-tensor pinning — the forward peak includes autograd-pinned tensors
# ------------------------------------------------------------------


def test_saved_tensors_context_pins_autograd_saved_tensors() -> None:
    """With the saved-tensor context active, the peak is live ∪ saved-so-far.

    On a real GPU, autograd keeps every saved tensor allocated through the
    forward (they are consumed only during backward), so the true forward
    allocation is the union of the program-live set and the saved tensors
    accumulated so far. The tracker's program-liveness-only peak (320 B)
    under-counts this: Linear(10,20) saves its input (2,10)=80 and the
    ReLU saves its input (2,20)=160, so the forward peak is
    x(80) + linear_out(160) + relu_out(160) = 400 B. Parameter storages
    (the Linear weight) are excluded — they are always-resident static
    memory counted separately by the breakdown.
    """
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(2, 10, requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)

    # x(80, saved) + linear_out(160) + relu_out(160) = 400; weight excluded.
    assert tracker.get_activation_memory() == 400
    tracker.detach()


def test_saved_tensors_context_skips_external_inputs() -> None:
    """Registered external inputs are excluded from saved-tensor pinning.

    The model's external input batch is resident memory but is only counted
    toward the peak when the profiler opts in via ``add_model_inputs``
    (``include_input_in_peak``); autograd saving it must not silently change
    that. With the input registered, the saved pin skips it: the peak stays
    the program-live peak (320 B).
    """
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(2, 10, requires_grad=True)
    tracker.register_external_inputs(x)
    with tracker.saved_tensors_context():
        model(x)

    assert tracker.get_activation_memory() == 320
    tracker.detach()


def test_saved_tensors_context_dedups_shared_storage_on_meta() -> None:
    """A storage that is both a module output and a saved tensor counts once.

    On the meta device the module-output hook and the saved-tensor pack hook
    receive different tensor wrappers; storage-identity keying (not per-object
    ``id(t)``) must dedup them so the union does not double-count the shared
    storage. ReLU's output aliases its input, and the input is saved by the
    ReLU — the peak must be x(80) + linear_out(160) + relu_out(160) = 400,
    not 480.
    """
    model = _build_linear_relu().to("meta")
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.empty(2, 10, device="meta", requires_grad=True)
    with tracker.saved_tensors_context():
        model(x)

    assert tracker.get_activation_memory() == 400
    tracker.detach()


# ------------------------------------------------------------------
#  Tests — detach()
# ------------------------------------------------------------------


def test_detach_removes_hooks() -> None:
    """After detach(), a forward pass must not add activation memory."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320

    tracker.detach()

    # Forward pass after detach — should NOT accumulate
    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320  # unchanged


# ------------------------------------------------------------------
#  Tests — reset()
# ------------------------------------------------------------------


def test_reset_clears_totals_keeps_hooks() -> None:
    """reset() zeroes counters but hooks remain active."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320

    tracker.reset()
    assert tracker.get_activation_memory() == 0
    assert tracker.per_layer_memory() == {}

    # Hooks still attached — new forward accumulates again
    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320
    tracker.detach()


# ------------------------------------------------------------------
#  Tests — non-tensor output
# ------------------------------------------------------------------


def test_non_tensor_output_skipped_gracefully() -> None:
    """A module returning a non-tensor contributes 0 bytes and does not crash."""
    model = _MixedOutputModel()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(3, 10)
    out = model(x)

    # The model returns (tensor, int); only the tensor counts.
    assert isinstance(out, tuple)

    # linear: 3 * 5 * 4 = 60 bytes; non_tensor: 0 bytes
    assert tracker.get_activation_memory() == 60

    per_layer = tracker.per_layer_memory()
    assert per_layer.get("non_tensor", 0) == 0
    assert per_layer["linear"] == 60
    tracker.detach()


# ------------------------------------------------------------------
#  Tests — gradient checkpointing
# ------------------------------------------------------------------


def test_checkpointing_counts_transient_block_internals() -> None:
    """A checkpointed block's transient internals count toward the forward peak.

    The checkpoint scope (``begin_checkpoint_block``/``end_checkpoint_block``)
    makes the segment's internal activations live for the duration of the
    block — the segment's forward genuinely materializes them — and releases
    them when the segment completes, because the backward pass recomputes
    them.  The pre-block stem activation, the boundary output, and the head
    output remain live.  Meta tensors are used so the byte totals are
    allocator-independent (real-tensor storage reuse makes ``data_ptr``-keyed
    dedup collide).
    """
    model = build_checkpointed_model().to("meta")
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        model(torch.empty(2, 10, device="meta"))

    # stem (2,10)=80 + block internals (2,20)=160 x 3 = 560 at the segment peak.
    checkpointed_peak = tracker.get_activation_memory()
    assert checkpointed_peak == 80 + 3 * 160
    # The snapshot at the peak includes the transient internals.
    live_at_peak = dict(tracker.per_layer_live_at_peak())
    assert live_at_peak == {"stem": 80, "block.0": 160, "block.1": 160, "block.2": 160}
    # After the forward, only stem, the block boundary output, and the head
    # output remain: the internals were released when the segment completed.
    assert sorted(tracker._live.values()) == [8, 80, 160]
    assert tracker._checkpoint_scopes == []
    tracker.detach()

    tracker = ActivationTracker()
    tracker.attach(model)
    model(torch.empty(2, 10, device="meta"))
    baseline_peak = tracker.get_activation_memory()
    tracker.detach()

    # Fallback mode retains every output, including the head's: 568 total.
    assert baseline_peak == 80 + 3 * 160 + 8


def test_checkpointed_modules_property_reports_detected_modules() -> None:
    """checkpointed_modules exposes which modules were marked via checkpoint calls.

    The fixture's forward calls ``torch.utils.checkpoint.checkpoint(self.block,
    ...)`` inside the context, so the tracker records "block".  Without the
    context (or on a plain model) the property is empty, and names come back
    sorted for determinism.
    """
    model = build_checkpointed_model().to("meta")
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        model(torch.empty(2, 10, device="meta"))
    assert tracker.checkpointed_modules == ("block",)

    tracker2 = ActivationTracker()
    tracker2.attach(model)
    model(torch.empty(2, 10, device="meta"))
    assert tracker2.checkpointed_modules == ()
    tracker.detach()
    tracker2.detach()


def test_checkpointing_keeps_block_output() -> None:
    """The checkpointed block boundary output is still counted."""
    model = build_checkpointed_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        model(torch.randn(2, 10))

    # Block output: 2 * 20 * 4 = 160
    # Head output: 2 * 1 * 4 = 8
    # Peak should be at least block output + head output = 168
    assert tracker.get_activation_memory() >= 160 + 8
    tracker.detach()


def test_checkpoint_restored_after_exception() -> None:
    """The checkpoint patch is restored even when the forward raises."""
    orig = torch.utils.checkpoint.checkpoint
    tracker = ActivationTracker()
    with pytest.raises(RuntimeError):
        with GradientCheckpointingContext(tracker):
            raise RuntimeError("boom")
    assert torch.utils.checkpoint.checkpoint is orig


def test_checkpoint_restored_after_normal_exit() -> None:
    """The checkpoint patch is restored after a normal context exit."""
    orig = torch.utils.checkpoint.checkpoint
    tracker = ActivationTracker()
    with GradientCheckpointingContext(tracker):
        assert torch.utils.checkpoint.checkpoint is not orig
    assert torch.utils.checkpoint.checkpoint is orig


def test_checkpoint_sequential_patched_and_restored() -> None:
    """checkpoint_sequential is patched during the context and restored after."""
    orig = torch.utils.checkpoint.checkpoint_sequential
    tracker = ActivationTracker()
    with GradientCheckpointingContext(tracker):
        assert torch.utils.checkpoint.checkpoint_sequential is not orig
    assert torch.utils.checkpoint.checkpoint_sequential is orig


def test_checkpoint_sequential_marks_checkpointed_block() -> None:
    """A checkpoint_sequential block's transient internals count at the peak.

    The checkpointed segment's leaves (block.0: (2,20)=160, block.1:
    (2,20)=160, block.2: (2,10)=80) are all live during the segment's
    forward, so the peak is the full transient internal sum (400), not just
    the boundary output.  The plain (non-checkpointed) call peaks lower (320)
    because graph-managed refcounts free each output as the chain advances.
    Meta tensors keep the totals deterministic.
    """
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 10)),
        nn.Linear(10, 1),
    ).to("meta")
    block = model[1]
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        torch.utils.checkpoint.checkpoint_sequential(block, 2, torch.empty(2, 10, device="meta"))

    checkpointed_peak = tracker.get_activation_memory()
    assert checkpointed_peak == 160 + 160 + 80
    tracker.detach()

    tracker = ActivationTracker()
    tracker.attach(model)
    block(torch.empty(2, 10, device="meta"))
    baseline_peak = tracker.get_activation_memory()
    tracker.detach()

    assert baseline_peak == 320


def test_checkpointed_pending_inputs_consumed() -> None:
    """Checkpointed leaves consume their pending-input entries.

    The checkpointed block's leaves return from the post-hook early, but
    must still pop their ``_pending_inputs`` entries so per-run state does
    not accumulate entries for every checkpointed module.
    """
    model = build_checkpointed_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        model(torch.randn(2, 10))

    assert tracker._pending_inputs == {}
    tracker.detach()


def test_enter_partial_failure_does_not_leak_contextvar(monkeypatch: pytest.MonkeyPatch) -> None:
    """If a patch step fails inside __enter__, the contextvar is rolled back."""
    orig = torch.utils.checkpoint.checkpoint
    tracker = ActivationTracker()

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("patch construction failed")

    monkeypatch.setattr(checkpointing, "_make_patched_checkpoint", _boom)
    with pytest.raises(RuntimeError, match="patch construction failed"):
        with GradientCheckpointingContext(tracker):
            pass

    assert checkpointing._active_tracker.get() is None
    assert torch.utils.checkpoint.checkpoint is orig


# ------------------------------------------------------------------
#  Baseline characterization — deep Sequential
# ------------------------------------------------------------------


def test_activation_memory_deep_sequential() -> None:
    """4-layer Sequential: peak = max cumulative live at any leaf module."""
    model = _build_deep_sequential()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(2, 10)
    model(x)

    # Linear(10→20):  2*20*4 = 160
    # ReLU:           2*20*4 = 160  → peak so far = 320 (linear+relu output alive)
    # Linear(20→10):  2*10*4 = 80
    # ReLU:           2*10*4 = 80
    # Peak = 320 (max live: linear1_out + relu1_out simultaneously)
    assert tracker.get_activation_memory() == 320

    per_layer = tracker.per_layer_memory()
    assert per_layer["0"] == 160  # Linear(10,20)
    assert per_layer["1"] == 160  # ReLU
    assert per_layer["2"] == 80  # Linear(20,10)
    assert per_layer["3"] == 80  # ReLU
    tracker.detach()


# ------------------------------------------------------------------
#  Baseline characterization — residual model
# ------------------------------------------------------------------


def test_activation_memory_residual() -> None:
    """Residual block: x + Linear(ReLU(Linear(x))) — input not tracked in live set."""
    model = _ResidualModel()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(2, 10)
    model(x)

    # linear1: 2*20*4 = 160
    # relu:    2*20*4 = 160
    # linear2: 2*10*4 = 80
    # x is external input, never in live set, so no double-counting
    # Peak = 160 + 160 = 320 (linear1_out alive when relu runs)
    assert tracker.get_activation_memory() == 320
    tracker.detach()


# ------------------------------------------------------------------
#  Baseline characterization — fan-out (tuple output)
# ------------------------------------------------------------------


def test_activation_memory_fan_out_shared_input() -> None:
    """Fan-out model: both heads consume the same input tensor.

    On meta device the external input is never tracked in the live set,
    so both heads' outputs are counted independently.
    """
    model = build_tuple_output_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(4, 10)
    model(x)

    # head_a: 4*3*4 = 48, head_b: 4*5*4 = 80
    # Both outputs are new, neither consumed by the other → peak = 48 + 80
    assert tracker.get_activation_memory() == 128
    tracker.detach()


# ------------------------------------------------------------------
#  Baseline characterization — multiple forward passes
# ------------------------------------------------------------------


def test_multiple_forward_passes_accumulate_peak() -> None:
    """Peak is the maximum across all forward passes, not the last one."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    # First pass: small input → Linear(1,20)=80 + ReLU(1,20)=80 → peak=160
    model(torch.randn(1, 10))
    peak_after_first = tracker.get_activation_memory()
    assert peak_after_first == 160

    # Second pass: larger input. Peak must be strictly greater than the
    # first pass. Exact value depends on GC timing (old live-set entries
    # may or may not survive), so we only assert strict increase.
    model(torch.randn(4, 10))
    assert tracker.get_activation_memory() > peak_after_first
    tracker.detach()


def test_reset_then_forward_rebuilds_peak() -> None:
    """After reset(), a new forward pass rebuilds peak from zero."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(4, 10))
    assert tracker.get_activation_memory() == 640

    tracker.reset()
    assert tracker.get_activation_memory() == 0

    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320
    tracker.detach()


# ------------------------------------------------------------------
#  Baseline characterization — forward order recording
# ------------------------------------------------------------------


def test_forward_order_matches_sequential_execution() -> None:
    """Leaf modules execute in named_modules() order; _forward_order records it."""
    model = _build_deep_sequential()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    names = [name for name, _ in tracker.run_forward_order()]
    assert names == ["0", "1", "2", "3"]
    tracker.detach()


def test_forward_order_records_activation_bytes() -> None:
    """Each _forward_order entry records the module's output bytes."""
    model = _build_deep_sequential()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    expected = [
        ("0", 160),  # Linear(10,20): 2*20*4
        ("1", 160),  # ReLU: 2*20*4
        ("2", 80),  # Linear(20,10): 2*10*4
        ("3", 80),  # ReLU: 2*10*4
    ]
    assert tracker.run_forward_order() == expected
    tracker.detach()


def test_forward_order_includes_checkpointed_modules() -> None:
    """Checkpointed modules appear in _forward_order (all leaf modules do)."""
    model = build_checkpointed_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        model(torch.randn(2, 10))

    names = [name for name, _ in tracker.run_forward_order()]
    # stem, block.0 (Linear), block.1 (ReLU), block.2 (Linear), head
    assert "stem" in names
    assert "block.0" in names
    assert "block.1" in names
    assert "block.2" in names
    assert "head" in names
    # Order preserved
    assert names == ["stem", "block.0", "block.1", "block.2", "head"]
    tracker.detach()


def test_forward_order_consumed_per_run() -> None:
    """run_forward_order() consumes one forward run; a second call returns []."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))
    first = tracker.run_forward_order()
    assert first == [("0", 160), ("1", 160)]  # Linear, ReLU

    assert tracker.run_forward_order() == []
    tracker.detach()


def test_forward_order_cleared_by_reset() -> None:
    """reset() clears _forward_order along with other state."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))
    assert len(tracker.run_forward_order()) == 2

    tracker.reset()
    assert tracker.run_forward_order() == []

    model(torch.randn(2, 10))
    assert len(tracker.run_forward_order()) == 2
    tracker.detach()


# ------------------------------------------------------------------
#  Baseline characterization — refcount infrastructure
# ------------------------------------------------------------------


def test_refcounts_populated_for_live_tensors() -> None:
    """After forward pass, _refcounts has entries for tensors in the live set."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    # At end, live set has ReLU output; refcounts should track it
    for tid in tracker._live:
        assert tid in tracker._refcounts
    tracker.detach()


def test_refcounts_cleared_by_reset() -> None:
    """reset() clears _refcounts."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))
    assert len(tracker._refcounts) > 0

    tracker.reset()
    assert len(tracker._refcounts) == 0
    tracker.detach()


# ------------------------------------------------------------------
#  Graph-based refcounting — integration
# ------------------------------------------------------------------


@pytest.mark.parametrize("builder", [_build_linear_relu, _build_deep_sequential])
def test_peak_unchanged_with_graph(builder: Callable[[], nn.Sequential]) -> None:
    """Graph-based refcounting yields the same peak as the fallback path."""
    model = builder()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320
    tracker.detach()


def test_dynamic_model_falls_back_gracefully() -> None:
    """Model with dynamic control flow uses fallback refcounting (no graph)."""

    class _IfModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(10, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.shape[0] > 1:
                return self.linear(x)
            return x

    model = _IfModel()
    tracker = ActivationTracker()
    tracker.attach(model)

    # Tracing fails -> _graph_consumer_counts is None
    assert tracker._graph_consumer_counts is None
    # Forward still works (dynamic fallback)
    model(torch.randn(3, 10))
    assert tracker.get_activation_memory() > 0
    tracker.detach()


def test_graph_consumer_counts_stored() -> None:
    """Sequential model stores graph consumer counts in the tracker."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    # Tracing should succeed for Sequential
    assert tracker._graph_consumer_counts is not None
    assert tracker._graph_consumer_counts["0"] == 1
    assert tracker._graph_consumer_counts["1"] == 0
    tracker.detach()


def test_forward_order_unchanged_with_graph() -> None:
    """_forward_order is populated identically with graph-based refcounting."""
    model = _build_deep_sequential()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    expected = [
        ("0", 160),
        ("1", 160),
        ("2", 80),
        ("3", 80),
    ]
    assert tracker.run_forward_order() == expected
    tracker.detach()


def test_graph_managed_cleared_on_detach() -> None:
    """_graph_managed is cleared on detach()."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    # Run a forward pass to populate _graph_managed
    model(torch.randn(2, 10))
    assert len(tracker._graph_managed) > 0

    tracker.detach()
    assert len(tracker._graph_managed) == 0


# ------------------------------------------------------------------
#  Graph-managed fan-out — regression tests
# ------------------------------------------------------------------


class _FanOutModel(nn.Module):
    """Shared linear feeds two independent branches (tuple output)."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(10, 20)
        self.branch_a = nn.Linear(20, 5)
        self.branch_b = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.branch_a(h), self.branch_b(h)


def test_fan_out_shared_output_survives_all_consumers() -> None:
    """Shared output with N=2 consumers stays alive through both consumers.

    The shared linear output (160 B) must remain in the live set while both
    branch_a (40 B) and branch_b (40 B) execute.  The peak must reflect all
    three tensors simultaneously (240 B), not the buggy value (200 B) where
    the shared output is freed after the first consumer.
    """
    model = _FanOutModel()
    tracker = ActivationTracker()
    tracker.attach(model)

    assert tracker._graph_consumer_counts is not None
    assert tracker._graph_consumer_counts["shared"] == 2

    x = torch.randn(2, 10)
    model(x)

    # shared: 2*20*4 = 160, branch_a: 2*5*4 = 40, branch_b: 2*5*4 = 40
    # Peak = 160 + 40 + 40 = 240 (all three alive at branch_b's post-hook)
    assert tracker.get_activation_memory() == 240
    tracker.detach()


def test_fan_out_shared_tensor_not_prematurely_freed() -> None:
    """Shared output refcount reaches 0 only after the LAST consumer."""
    model = _FanOutModel()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(2, 10)
    model(x)

    # After both branches, shared output should be freed (refcount 0).
    # Only branch_a and branch_b outputs remain in live set.
    assert len(tracker._live) == 2  # branch_a + branch_b outputs only
    tracker.detach()


def test_per_layer_live_at_peak_returns_execution_order() -> None:
    """Live-at-peak entries follow forward execution order, not name order.

    The fan-out model executes ``shared`` -> ``branch_a`` -> ``branch_b``;
    alphabetical sorting would order them ``branch_a``, ``branch_b``,
    ``shared`` and corrupt the reverse-execution walk of the backward-peak
    simulation (``compute_backward_peak`` frees layers in reverse order).
    """
    model = _FanOutModel()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    live_at_peak = tracker.per_layer_live_at_peak()
    assert live_at_peak == [
        ("shared", 160),
        ("branch_a", 40),
        ("branch_b", 40),
    ]
    assert sum(bytes_ for _, bytes_ in live_at_peak) == tracker.get_activation_memory()
    tracker.detach()


class _MixedConsumerModel(nn.Module):
    """``embed``'s output feeds a module (``head``) AND a non-module node (``sum``)."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(10, 10)
        self.head = nn.Linear(10, 5)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        y = self.relu(self.head(h))
        return y + h.sum(dim=1, keepdim=True)


def test_mixed_module_and_function_consumers_retain_output() -> None:
    """A tensor consumed by a module and a function survives the module.

    ``embed``'s output feeds both ``head`` (module) and ``sum``
    (call_method), so it must stay live through ``relu``: the peak is
    embed(80) + head(40) + relu(40) = 160, not 120 with the embed output
    freed at ``head``'s post-hook while ``sum`` still needs it.
    """
    model = _MixedConsumerModel()
    tracker = ActivationTracker()
    tracker.attach(model)

    assert tracker._graph_consumer_counts is not None
    # head (module) + sum (non-module) + 1 for the mixed-consumer retention
    assert tracker._graph_consumer_counts["embed"] == 3
    assert tracker._graph_consumer_counts["head"] == 1  # consumed by relu
    assert tracker._graph_consumer_counts["relu"] == 1  # consumed by the add

    model(torch.randn(2, 10))

    assert tracker.get_activation_memory() == 160
    tracker.detach()


# ------------------------------------------------------------------
#  Conservative fallback retention — untraceable models
# ------------------------------------------------------------------


class _UntraceableFanOutModel(nn.Module):
    """Fan-out model whose forward branches on tensor data (untraceable).

    The ``if h.sum() > 0`` branch on tensor data breaks
    ``torch.fx.symbolic_trace``, so the tracker falls back to conservative
    retention: the shared output is never freed mid-pass.
    """

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(10, 20)
        self.branch_a = nn.Linear(20, 5)
        self.branch_b = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        if h.sum() > 0:
            return self.branch_a(h), self.branch_b(h)
        return self.branch_a(h), self.branch_b(h)


def test_untraceable_fan_out_peak_is_conservative_upper_bound() -> None:
    """Untraceable fan-out: peak >= true coexistence (shared retained).

    The shared output (160 B) must stay in the live set through both
    branches, so the peak is at least 160 + 40 + 40 = 240 B — the true
    coexistence value.  The old dynamic fallback freed the shared output
    after the first branch, reporting only 200 B.
    """
    model = _UntraceableFanOutModel()
    tracker = ActivationTracker()
    tracker.attach(model)

    assert tracker.used_fallback is True
    assert tracker._graph_consumer_counts is None

    x = torch.randn(2, 10)
    model(x)

    # shared: 2*20*4 = 160, branch_a: 2*5*4 = 40, branch_b: 2*5*4 = 40
    assert tracker.get_activation_memory() >= 160 + 40 + 40
    tracker.detach()


def test_used_fallback_false_for_traceable_model() -> None:
    """build_simple_model traces, so used_fallback is False and peak is exact."""
    model = build_simple_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    assert tracker.used_fallback is False
    assert tracker._graph_consumer_counts is not None

    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320
    tracker.detach()


def test_used_fallback_reflects_last_attach() -> None:
    """used_fallback reflects the most recent attach(), not history."""
    tracker = ActivationTracker()

    tracker.attach(build_simple_model())
    assert tracker.used_fallback is False

    tracker.attach(_UntraceableFanOutModel())
    assert tracker.used_fallback is True

    tracker.attach(build_simple_model())
    assert tracker.used_fallback is False
    tracker.detach()


def test_finalize_forward_clears_live_state_preserves_peak() -> None:
    """finalize_forward() clears live state but keeps peak and per-layer."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320
    assert tracker.per_layer_memory() != {}
    assert len(tracker._live) > 0
    assert len(tracker._refcounts) > 0

    tracker.finalize_forward()

    assert tracker._live == {}
    assert tracker._refcounts == {}
    assert tracker._pending_inputs == {}
    assert tracker.get_activation_memory() == 320  # preserved
    assert tracker.per_layer_memory() != {}  # preserved
    tracker.detach()


def test_finalize_forward_allows_new_forward_pass() -> None:
    """After finalize_forward(), a new forward pass rebuilds live state."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))
    tracker.finalize_forward()

    model(torch.randn(2, 10))
    assert tracker.get_activation_memory() == 320
    tracker.detach()


# ------------------------------------------------------------------
#  Branching topologies — residual and attention fixtures
# ------------------------------------------------------------------


def test_residual_peak_below_cumulative_sum() -> None:
    """Residual peak (320 B) is below the naive sum of all outputs (400 B).

    The skip connection shares the external input between ``linear1`` and
    the add.  Refcounting keeps only simultaneously-live tensors in the
    peak, so the peak is lower than the cumulative sum of every module
    output (the old approach would overcount the shared input).
    """
    model = build_residual_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    # linear1: 2*20*4 = 160, relu: 2*20*4 = 160, linear2: 2*10*4 = 80
    cumulative = sum(tracker.per_layer_memory().values())
    assert cumulative == 160 + 160 + 80
    # linear1_out and relu_out coexist (320 B); linear2_out (80 B) never
    # coexists with linear1_out, so the refcounted peak is below the sum.
    assert tracker.get_activation_memory() == 320
    assert tracker.get_activation_memory() < cumulative
    tracker.detach()


def test_residual_consumer_graph_non_none() -> None:
    """build_consumer_graph succeeds for the residual fixture."""
    model = build_residual_model()
    graph = build_consumer_graph(model)
    assert graph is not None
    assert graph["linear1"] == 1  # consumed by relu
    assert graph["relu"] == 1  # consumed by linear2
    assert graph["linear2"] == 1  # consumed by the add call_function


def test_attention_consumer_graph_non_none() -> None:
    """build_consumer_graph succeeds for the attention fixture."""
    model = build_multi_head_attention_model()
    graph = build_consumer_graph(model)
    assert graph is not None
    assert graph["embed"] == 3  # consumed by q_proj, k_proj, v_proj
    assert graph["out_proj"] == 0  # terminal


def test_attention_peak_matches_manual_calculation() -> None:
    """Attention peak = embed + q + k + v simultaneously (4 × 2×8×16×4 B)."""
    model = build_multi_head_attention_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 8, 16))

    # embed, q, k, v each (2, 8, 16) fp32 = 1024 B; all four coexist at
    # v_proj's post-hook before the embed tensor is freed.
    assert tracker.get_activation_memory() == 4 * 2 * 8 * 16 * 4
    tracker.detach()


def test_vit_activation_memory_within_tolerance() -> None:
    """ViT-like peak is within 20% of the manually computed expected value."""
    model = build_multi_head_attention_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 8, 16))

    # Expected peak: embed + q + k + v = 4 × 2×8×16×4 = 4096 B.  The
    # attention matrix (2×8×8×4 = 512 B) is a call_function output, not
    # tracked by the module-output tracker, so the expected value is the
    # module-output peak.  The old cumulative sum (5120 B) would exceed the
    # 20% tolerance, so this test fails if the tracker overcounts.
    expected = 4 * 2 * 8 * 16 * 4
    peak = tracker.get_activation_memory()
    assert abs(peak - expected) / expected <= 0.20
    tracker.detach()


def test_residual_forward_order_populated() -> None:
    """Residual _forward_order records all 3 leaf modules in execution order."""
    model = build_residual_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    assert tracker.run_forward_order() == [
        ("linear1", 160),
        ("relu", 160),
        ("linear2", 80),
    ]
    tracker.detach()


def test_attention_forward_order_populated() -> None:
    """Attention _forward_order records all 5 leaf modules in execution order."""
    model = build_multi_head_attention_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 8, 16))

    assert tracker.run_forward_order() == [
        ("embed", 1024),
        ("q_proj", 1024),
        ("k_proj", 1024),
        ("v_proj", 1024),
        ("out_proj", 1024),
    ]
    tracker.detach()


def test_simple_model_sequential_regression() -> None:
    """build_simple_model (Sequential) peak matches the pre-refactor value."""
    model = build_simple_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    # Pre-refactor value (see tests/integration/test_profiler.py):
    # Linear(10→20) = 160, ReLU = 160, Linear(20→1) = 8.
    # Peak = 320 (linear1_out + relu_out coexist; linear2_out is 8).
    assert tracker.get_activation_memory() == 320
    tracker.detach()


# ------------------------------------------------------------------
#  Storage-key dedup — real tensors sharing storage
# ------------------------------------------------------------------


class _ViewModule(nn.Module):
    """Leaf module returning a view of its input (same underlying storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class _TransposeModule(nn.Module):
    """Leaf module returning a transposed view of its input (same storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(0, 1)


@pytest.mark.parametrize("view_cls", [_ViewModule, _TransposeModule])
def test_view_output_does_not_double_count_bytes(view_cls: type[nn.Module]) -> None:
    """A module outputting a view of a live tensor shares its storage key.

    The linear output (160 B) and its view alias the same storage, so the
    peak must be 160 B — not 320 B, which would double-count the shared
    storage.
    """
    model = nn.Sequential(nn.Linear(10, 20), view_cls())
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 10))

    # linear: 2*20*4 = 160; the view shares the same storage -> no double count
    assert tracker.get_activation_memory() == 160
    tracker.detach()


def test_meta_device_behavior_unchanged() -> None:
    """On the meta device, accounting stays per-object (peak unchanged)."""
    model = build_simple_model().to("meta")
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    # Meta tensors have data_ptr() == 0, so storage dedup does not apply;
    # the peak matches the CPU value (320 B).
    assert tracker.get_activation_memory() == 320
    tracker.detach()


def test_meta_view_stays_per_object() -> None:
    """On meta, views alias one storage and are deduplicated.

    Meta tensors always report ``data_ptr() == 0``, but
    ``untyped_storage()`` still returns the stable per-storage wrapper that
    aliased views share, so the tracker keys the live set by storage identity
    on the meta device too. A view of the linear output (2,20) shares its
    storage, so the peak is 160 B — the view must not be counted a second
    time as if it were a fresh allocation.
    """
    model = nn.Sequential(nn.Linear(10, 20), _ViewModule()).to("meta")
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    # linear 160; the view aliases the same storage -> counted once.
    assert tracker.get_activation_memory() == 160
    tracker.detach()


class _SliceViewModule(nn.Module):
    """Leaf module returning a slice view of its input (same storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :50]


def test_view_of_live_tensor_does_not_shrink_live_bytes() -> None:
    """A view output must not shrink its storage's live byte count.

    The linear0 output (8000 B) and the slice view (400 B) alias one
    storage; the storage stays fully allocated while the view keeps it
    alive, so linear2's output must peak at 8000 + 4000 = 12000 B — not
    8000 B from shrinking the live entry to the view's size.
    """
    model = nn.Sequential(nn.Linear(2, 1000), _SliceViewModule(), nn.Linear(50, 500))
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.randn(2, 2))

    # linear0: 2*1000*4 = 8000; slice view aliases it; linear2: 2*500*4 = 4000
    assert tracker.get_activation_memory() == 8000 + 4000
    tracker.detach()


# ------------------------------------------------------------------
#  Tests — checkpointed fan-out boundary survives both consumers
# ------------------------------------------------------------------


class _CheckpointedFanOutModel(nn.Module):
    """Traceable checkpointed block whose output feeds two branches.

    Unlike :class:`tests._fixtures._CheckpointedModel`, forward has no
    ``isinstance`` assertion, so ``torch.fx.symbolic_trace`` succeeds and the
    tracker runs in graph mode — the mode where the boundary output's refcount
    matters.  The block output (2,100)=800 B dominates the block internals so
    the with-fix peak (boundary live through both branches) exceeds the
    with-bug peak.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.block = nn.Sequential(
            nn.Linear(10, 2),
            nn.ReLU(),
            nn.Linear(2, 100),
        )
        self.branch_a = nn.Linear(100, 5)
        self.branch_b = nn.Linear(100, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        h = torch.utils.checkpoint.checkpoint(self.block, x, use_reentrant=False)
        return self.branch_a(h), self.branch_b(h)


def test_checkpointed_fan_out_boundary_survives_both_consumers() -> None:
    """Graph-mode checkpoint fan-out: boundary output stays live through both.

    stem (2,10)=80, block internals (2,2)=8+8, block.2 boundary (2,100)=800.
    Segment peak = 896.  The boundary is re-added by ``end_checkpoint_block``
    and must keep its graph-managed refcount (2) so it survives branch_a and
    branch_b: 80 + 800 + 40 + 40 = 960.  With the bug (refcount reset to 0)
    branch_a frees it and the peak stops at 920.
    """
    model = _CheckpointedFanOutModel().to("meta")
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        model(torch.empty(2, 10, device="meta"))

    assert tracker.get_activation_memory() == 960
    tracker.detach()


# ------------------------------------------------------------------
#  Tests — add_live_tensors keeps the peak-snapshot invariant
# ------------------------------------------------------------------


def test_add_live_tensors_keeps_peak_snapshot_invariant() -> None:
    """add_live_tensors raising the peak must keep the per-layer snapshot in sync.

    ``sum(per_layer_live_at_peak())`` must equal ``get_activation_memory()``
    (the invariant ``compute_backward_peak`` relies on); a second
    ``add_live_tensors`` call that raises the peak must rebuild the snapshot.
    """
    tracker = ActivationTracker()
    t1 = torch.empty(2, 10, device="meta")
    t2 = torch.empty(3, 5, device="meta")
    tracker.add_live_tensors(t1)
    tracker.add_live_tensors(t2)

    assert tracker.get_activation_memory() == 2 * 10 * 4 + 3 * 5 * 4
    assert sum(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == tracker.get_activation_memory()


# ------------------------------------------------------------------
#  Tests — add_model_inputs (external model input pinned in the peak)
# ------------------------------------------------------------------


def test_add_model_inputs_pins_input_through_forward() -> None:
    """A pinned model input contributes to the peak and survives its consumers.

    The input (2,10) fp32 = 80 B is added before the forward; it is never a
    leaf output, so without pinning it would be invisible.  With pinning it
    stays live through both leaf consumers: the peak is input 80 + linear
    160 + relu 160 = 400, and the input is still in the live set afterwards.
    """
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(2, 10)
    tracker.add_model_inputs(x)
    assert tracker.get_activation_memory() == 80

    model(x)

    assert tracker.get_activation_memory() == 400
    assert len(tracker._input_tids) == 1
    live_at_peak = dict(tracker.per_layer_live_at_peak())
    assert live_at_peak == {"<model_input>": 80, "0": 160, "1": 160}
    tracker.detach()


def test_add_model_inputs_dict_input() -> None:
    """Nested dict inputs are flattened and every tensor is pinned."""
    model = build_dict_input_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    inputs = {
        "input_ids": torch.ones(2, 10, dtype=torch.long),
        "attention_mask": torch.ones(2, 10, dtype=torch.long),
    }
    tracker.add_model_inputs(inputs)
    model(**inputs)

    input_bytes = 2 * 10 * 8 + 2 * 10 * 8  # two int64 tensors
    assert len(tracker._input_tids) == 2
    assert tracker.get_activation_memory() >= input_bytes
    assert sum(bytes_ for _, bytes_ in tracker.per_layer_live_at_peak()) == tracker.get_activation_memory()
    tracker.detach()


def test_add_model_inputs_cleared_by_finalize_forward() -> None:
    """finalize_forward() unpins the inputs and clears the live set, keeping the peak."""
    model = _build_linear_relu()
    tracker = ActivationTracker()
    tracker.attach(model)

    x = torch.randn(2, 10)
    tracker.add_model_inputs(x)
    model(x)
    assert tracker._input_tids

    tracker.finalize_forward()

    assert tracker._input_tids == set()
    assert tracker._live == {}
    assert tracker.get_activation_memory() == 400  # peak preserved
    tracker.detach()


# ------------------------------------------------------------------
#  Tests — multi-output module frees each output after its own consumers
# ------------------------------------------------------------------


def test_multi_output_module_frees_each_output_after_own_consumers() -> None:
    """Tuple-output leaf: each element freed after its own last consumer.

    Element ``a`` (2,20)=160 is consumed by a1 and a2; element ``b``
    (2,20)=160 by b1.  With per-position counts both are freed after their
    last consumer, leaving only the three terminal heads (2,5)=40 each.  With
    the old per-module count both would be retained until end of forward.
    """
    model = build_multi_output_model().to("meta")
    tracker = ActivationTracker()
    tracker.attach(model)

    model(torch.empty(2, 10, device="meta"))

    assert sorted(tracker._live.values()) == [40, 40, 40]
    tracker.detach()
