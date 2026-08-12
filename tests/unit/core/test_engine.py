"""Unit tests for vram_guard.core.engine memory functions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vram_guard._types import MemoryBreakdown
from vram_guard.core.devices import init_meta_weights
from vram_guard.core.engine import (
    gradient_memory,
    memory_breakdown,
    parameter_memory,
)
from vram_guard.core.optimizers import optimizer_memory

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


def test_optimizer_memory_sequential_adafactor() -> None:
    # Adafactor factored second moment:
    # Linear(10,20): 4 * (10 + 20) + 4 * 20 = 200
    # Linear(20,1):  4 * (20 + 1)  + 4 * 1  = 88
    # ReLU has no trainable parameters.
    with init_meta_weights():
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )
    assert optimizer_memory(model, optimizer="adafactor") == 288


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_optimizer_memory_sgd_linear() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert optimizer_memory(model, optimizer="sgd") == 880


def test_optimizer_memory_adam_linear() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert optimizer_memory(model, optimizer="adam") == 1760


def test_optimizer_memory_lion_linear() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert optimizer_memory(model, optimizer="lion") == 880


def test_optimizer_memory_adafactor_linear() -> None:
    # Adafactor stores a factored second moment:
    # weight (10, 20) -> 4 * (10 + 20) = 120
    # bias (20,) -> 4 * 20 = 80
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert optimizer_memory(model, optimizer="adafactor") == 200


def test_optimizer_memory_adamw_8bit_linear() -> None:
    # Per trainable parameter: 2 bytes per element + 8 bytes of block scales
    # (one scale per 2048-element block per state).
    # weight (20,10): 2*200 + 8 = 408
    # bias (20,):    2*20  + 8 = 48
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert optimizer_memory(model, optimizer="adamw_8bit") == 456


def test_optimizer_memory_unsupported_raises() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        optimizer_memory(model, optimizer="rmsprop")


def test_optimizer_intermediate_memory_values() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    from vram_guard.core.optimizers import optimizer_intermediate_memory

    # Linear(10, 20) has 220 trainable elements. 4 bytes per elem = 880 B.
    assert optimizer_intermediate_memory(model, optimizer="adamw") == 880
    assert optimizer_intermediate_memory(model, optimizer="adam") == 880
    assert optimizer_intermediate_memory(model, optimizer="adamw_8bit") == 880
    assert optimizer_intermediate_memory(model, optimizer="sgd") == 0
    assert optimizer_intermediate_memory(model, optimizer="adafactor") == 0


# ---------------------------------------------------------------------------
# memory_breakdown
# ---------------------------------------------------------------------------


def test_memory_breakdown_total_equals_sum() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model)
    assert isinstance(bd, MemoryBreakdown)
    assert bd.total == bd.parameters + bd.gradients + bd.optimizer_states + bd.activations_forward


def test_memory_breakdown_exact_values() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model)
    assert bd.parameters == 880
    assert bd.gradients == 880
    assert bd.optimizer_states == 1760
    assert bd.activations_forward == 0
    assert bd.total == 880 + 880 + 1760 + 0


def test_parameter_memory_bf16_is_half_fp32() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert parameter_memory(model, dtype=torch.bfloat16) == 440


def test_parameter_memory_fp16_is_half_fp32() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert parameter_memory(model, dtype=torch.float16) == 440


def test_gradient_memory_bf16_is_half_fp32() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert gradient_memory(model, dtype=torch.bfloat16) == 440


def test_memory_breakdown_bf16_halves_parameters_and_gradients() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model, dtype=torch.bfloat16)
    assert bd.parameters == 440
    assert bd.gradients == 440
    assert bd.optimizer_states == 1760


def test_memory_breakdown_master_weights_adds_fp32_copy() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model, dtype=torch.bfloat16, master_weights=True)
    assert bd.master_weights == 880
    assert bd.total == 440 + 440 + 1760 + 880


def test_memory_breakdown_fp32_dtype_same_as_no_dtype() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    default_bd = memory_breakdown(model)
    fp32_bd = memory_breakdown(model, dtype=torch.float32)
    assert fp32_bd.parameters == default_bd.parameters
    assert fp32_bd.gradients == default_bd.gradients
