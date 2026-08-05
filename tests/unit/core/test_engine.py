"""Unit tests for vram_guard.core.engine memory functions."""

from __future__ import annotations

import pytest
import torch.nn as nn

from vram_guard._types import MemoryBreakdown
from vram_guard.core.devices import init_meta_weights
from vram_guard.core.engine import (
    gradient_memory,
    memory_breakdown,
    optimizer_memory,
    parameter_memory,
)

# ---------------------------------------------------------------------------
# nn.Linear(10, 20) — float32
# weight: 20 * 10 = 200 floats, bias: 20 floats → 220 params
# param bytes: 220 * 4 = 880
# grad bytes:  880 (all require_grad=True)
# optimizer:   8 * 220 = 1760
# ---------------------------------------------------------------------------


def test_parameter_memory_linear() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert parameter_memory(model) == 880


def test_gradient_memory_linear() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert gradient_memory(model) == 880


def test_optimizer_memory_linear() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert optimizer_memory(model, optimizer="adamw") == 1760


# ---------------------------------------------------------------------------
# nn.Conv2d(3, 8, kernel_size=3, padding=1) — float32
# weight: 8 * 3 * 3 * 3 = 216 floats, bias: 8 floats → 224 params
# param bytes: 224 * 4 = 896
# grad bytes:  896
# optimizer:   8 * 224 = 1792
# ---------------------------------------------------------------------------


def test_parameter_memory_conv2d() -> None:
    with init_meta_weights():
        model = nn.Conv2d(3, 8, kernel_size=3, padding=1)
    assert parameter_memory(model) == 896


def test_gradient_memory_conv2d() -> None:
    with init_meta_weights():
        model = nn.Conv2d(3, 8, kernel_size=3, padding=1)
    assert gradient_memory(model) == 896


def test_optimizer_memory_conv2d() -> None:
    with init_meta_weights():
        model = nn.Conv2d(3, 8, kernel_size=3, padding=1)
    assert optimizer_memory(model, optimizer="adamw") == 1792


# ---------------------------------------------------------------------------
# nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1)) — float32
# Linear(10,20): 20*10 + 20 = 220 params
# Linear(20,1):  1*20 + 1  = 21 params
# total: 241 params
# param bytes: 241 * 4 = 964
# grad bytes:  964
# optimizer:   8 * 241 = 1928
# ---------------------------------------------------------------------------


def test_parameter_memory_sequential() -> None:
    with init_meta_weights():
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )
    assert parameter_memory(model) == 964


def test_gradient_memory_sequential() -> None:
    with init_meta_weights():
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )
    assert gradient_memory(model) == 964


def test_optimizer_memory_sequential() -> None:
    with init_meta_weights():
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )
    assert optimizer_memory(model, optimizer="adamw") == 1928


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_optimizer_memory_unsupported_raises() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        optimizer_memory(model, optimizer="sgd")


# ---------------------------------------------------------------------------
# memory_breakdown
# ---------------------------------------------------------------------------


def test_memory_breakdown_total_equals_sum() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model)
    assert isinstance(bd, MemoryBreakdown)
    assert bd.total == bd.parameters + bd.gradients + bd.optimizer_states + bd.activations


def test_memory_breakdown_exact_values() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model)
    assert bd.parameters == 880
    assert bd.gradients == 880
    assert bd.optimizer_states == 1760
    assert bd.activations == 0
    assert bd.total == 880 + 880 + 1760 + 0
