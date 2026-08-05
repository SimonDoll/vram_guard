"""Unit tests for :mod:`vram_guard.core.hooks.ActivationTracker`."""

from __future__ import annotations

import torch
import torch.nn as nn

from tests._fixtures import build_tuple_output_model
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


# ------------------------------------------------------------------
#  Tests — Sequential(Linear, ReLU)
# ------------------------------------------------------------------


def test_activation_memory_linear_relu() -> None:
    """Linear(10→20) + ReLU on input (2, 10) → 320 bytes total."""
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
