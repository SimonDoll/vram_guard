"""Unit tests for :mod:`vram_guard.core.hooks.ActivationTracker`."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint

from tests._fixtures import build_checkpointed_model, build_tuple_output_model
from vram_guard.core import checkpointing
from vram_guard.core.checkpointing import GradientCheckpointingContext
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


def test_checkpointing_reduces_peak_activation_memory() -> None:
    """A checkpointed block retains only its boundary activations."""
    model = build_checkpointed_model()
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        model(torch.randn(2, 10))

    checkpointed_peak = tracker.get_activation_memory()
    tracker.detach()

    tracker = ActivationTracker()
    tracker.attach(model)
    model(torch.randn(2, 10))
    baseline_peak = tracker.get_activation_memory()
    tracker.detach()

    assert checkpointed_peak < baseline_peak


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
    """A checkpoint_sequential block retains only its boundary activations."""
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 10)),
        nn.Linear(10, 1),
    )
    block = model[1]
    tracker = ActivationTracker()
    tracker.attach(model)

    with GradientCheckpointingContext(tracker):
        torch.utils.checkpoint.checkpoint_sequential(block, 2, torch.randn(2, 10))

    checkpointed_peak = tracker.get_activation_memory()
    tracker.detach()

    tracker = ActivationTracker()
    tracker.attach(model)
    block(torch.randn(2, 10))
    baseline_peak = tracker.get_activation_memory()
    tracker.detach()

    assert checkpointed_peak < baseline_peak


def test_enter_partial_failure_does_not_leak_contextvar(monkeypatch: pytest.MonkeyPatch) -> None:
    """If a patch step fails inside __enter__, the contextvar is rolled back."""
    orig = torch.utils.checkpoint.checkpoint
    tracker = ActivationTracker()

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("patch construction failed")

    monkeypatch.setattr(checkpointing, "_make_patched_checkpoint", _boom)
    with pytest.raises(RuntimeError, match="patch construction failed"):
        with GradientCheckpointingContext(tracker):
            pass

    assert checkpointing._active_tracker.get() is None
    assert torch.utils.checkpoint.checkpoint is orig
