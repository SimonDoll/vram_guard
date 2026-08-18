"""Unit tests for vram_guard.core.engine memory functions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vram_guard.core.devices import init_meta_weights
from vram_guard.core.engine import (
    gradient_memory,
    memory_breakdown,
    parameter_memory,
    per_layer_gradient_memory,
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


def test_memory_breakdown_exact_values() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model)
    assert bd.parameters == 880
    assert bd.gradients == 880
    assert bd.optimizer_states == 1760
    assert bd.activations_forward == 0
    assert bd.total == 880 + 880 + 1760 + 880 + 0


def test_parameter_memory_bf16_is_half_fp32() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert parameter_memory(model, dtype=torch.bfloat16) == 440


def test_parameter_memory_fp16_is_half_fp32() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert parameter_memory(model, dtype=torch.float16) == 440


def test_parameter_memory_complex64() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    # complex64 = 8 bytes per element (2 x float32).
    assert parameter_memory(model, dtype=torch.complex64) == 220 * 8


def test_parameter_memory_bool() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    # torch.bool = 1 byte per element.
    assert parameter_memory(model, dtype=torch.bool) == 220


def test_gradient_memory_bf16_is_half_fp32() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert gradient_memory(model, dtype=torch.bfloat16) == 440


# ---------------------------------------------------------------------------
# per_layer_gradient_memory
# ---------------------------------------------------------------------------


def test_per_layer_gradient_memory_sequential_totals() -> None:
    # build_simple_model: Linear(10, 20) -> ReLU -> Linear(20, 1)
    # "0" owns 220 fp32 elements (880 B), "2" owns 21 (84 B); ReLU owns none.
    with init_meta_weights():
        model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
    result = per_layer_gradient_memory(model)
    assert result == {"0": 880, "2": 84}
    assert sum(result.values()) == gradient_memory(model)


def test_per_layer_gradient_memory_dtype_override() -> None:
    with init_meta_weights():
        model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
    result = per_layer_gradient_memory(model, dtype=torch.bfloat16)
    assert result == {"0": 440, "2": 42}
    assert sum(result.values()) == gradient_memory(model, dtype=torch.bfloat16)


def test_per_layer_gradient_memory_frozen_params_excluded() -> None:
    with init_meta_weights():
        model = nn.Sequential(nn.Linear(10, 20), nn.Linear(20, 1))
    model[0].requires_grad_(False)
    result = per_layer_gradient_memory(model)
    assert result == {"1": 84}
    assert sum(result.values()) == gradient_memory(model)


def test_per_layer_gradient_memory_no_trainable_params() -> None:
    with init_meta_weights():
        model = nn.Sequential(nn.Linear(10, 20), nn.Linear(20, 1))
    for p in model.parameters():
        p.requires_grad_(False)
    assert per_layer_gradient_memory(model) == {}


def test_per_layer_gradient_memory_nested_owning_modules() -> None:
    # Nested Sequential: params map to their direct owning leaf module names.
    # "0.0" Linear(10, 20): 220 elems, "0.1" Linear(20, 10): 210 elems,
    # "1" Linear(10, 1): 11 elems.
    with init_meta_weights():
        model = nn.Sequential(
            nn.Sequential(nn.Linear(10, 20), nn.Linear(20, 10)),
            nn.Linear(10, 1),
        )
    result = per_layer_gradient_memory(model)
    assert result == {"0.0": 880, "0.1": 840, "1": 44}
    assert sum(result.values()) == gradient_memory(model)


def test_memory_breakdown_bf16_keeps_params_and_grads_fp32_native_amp() -> None:
    # Native AMP: dtype only affects activations; params/grads stay fp32.
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model, dtype=torch.bfloat16)
    assert bd.parameters == 880
    assert bd.gradients == 880
    assert bd.optimizer_states == 1760
    # Stored-precision mode: params stored at bf16, grads still fp32.
    stored = memory_breakdown(model, dtype=torch.bfloat16, master_weights=True)
    assert stored.parameters == 440
    assert stored.gradients == 880
    assert stored.master_weights == 880


def test_memory_breakdown_master_weights_stored_precision_mode() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model, dtype=torch.bfloat16, master_weights=True)
    assert bd.parameters == 440
    assert bd.gradients == 880
    assert bd.master_weights == 880
    assert bd.optimizer_states == 1760
    assert bd.total == 440 + 880 + 1760 + 880 + 880


def test_memory_breakdown_fp32_dtype_same_as_no_dtype() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    default_bd = memory_breakdown(model)
    fp32_bd = memory_breakdown(model, dtype=torch.float32)
    assert fp32_bd.parameters == default_bd.parameters
    assert fp32_bd.gradients == default_bd.gradients


def test_memory_breakdown_master_weights_requires_mp_dtype() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    with pytest.raises(ValueError, match="master_weights=True requires"):
        memory_breakdown(model, master_weights=True)


def test_memory_breakdown_master_weights_fp32_dtype_still_requires_mp_dtype() -> None:
    # torch.float32 resolves to no effective mp dtype, so it must raise too.
    with init_meta_weights():
        model = nn.Linear(10, 20)
    with pytest.raises(ValueError, match="master_weights=True requires"):
        memory_breakdown(model, dtype=torch.float32, master_weights=True)
