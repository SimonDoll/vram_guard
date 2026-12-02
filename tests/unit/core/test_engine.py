"""Unit tests for vram_guard.core.engine memory functions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vram_guard.core.devices import init_meta_weights
from vram_guard.core.engine import (
    _dtype_bytes,
    _max_layer_parameter_bytes,
    gradient_memory,
    memory_breakdown,
    parameter_memory,
    per_layer_gradient_memory,
)
from vram_guard.core.optimizers import (
    SUPPORTED_OPTIMIZERS,
    Optimizer,
    optimizer_intermediate_memory,
    optimizer_memory,
)
from vram_guard.core.quantization import QuantizationFormat, quantized_parameter_bytes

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


def test_optimizer_memory_lion_removed_raises() -> None:
    # Lion was removed: it has no torch.optim implementation in the supported
    # builds and no measured transient factor, so it is no longer a supported
    # optimizer. Requesting it must raise like any other unsupported name.
    with init_meta_weights():
        model = nn.Linear(10, 20)
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        optimizer_memory(model, optimizer="lion")
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        optimizer_intermediate_memory(model, optimizer="lion")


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

    # Linear(10, 20) has 220 trainable elements.
    # adamw/adam: measured step transient is exactly 1.0x gradients (one
    # denominator sqrt temp, per the GPU-measured factor) = 4 B/elem = 880 B.
    assert optimizer_intermediate_memory(model, optimizer="adamw") == 880
    assert optimizer_intermediate_memory(model, optimizer="adam") == 880
    # adamw_8bit: measured 0.0x on the GPU — the bitsandbytes kernel performs
    # the dequantized fp32 update fully in-place (no temp buffer above the
    # resident gradients), like sgd/fused. Kept conservative no longer needed.
    assert optimizer_intermediate_memory(model, optimizer="adamw_8bit") == 0
    # SGD: measured in-place momentum update, 0 transient.
    assert optimizer_intermediate_memory(model, optimizer="sgd") == 0
    # Adafactor: measured 0.9403x, rounded UP to 1.0x (the factor must never
    # round below the measured transient) = 4 B/elem.
    assert optimizer_intermediate_memory(model, optimizer="adafactor") == 880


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


def test_memory_breakdown_counts_buffers() -> None:
    class BufferModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(10, 20)
            self.register_buffer("running_var", torch.ones(10))

    model = BufferModel()
    bd = memory_breakdown(model)
    assert bd.buffers == 40  # 10 float32 elements
    assert bd.total == bd.parameters + bd.gradients + bd.optimizer_states + bd.optimizer_intermediates + bd.buffers
    assert bd.peak_estimate >= bd.parameters + bd.buffers + bd.optimizer_states


def test_optimizer_intermediates_vit_b8_scale_matches_measured() -> None:
    # ViTForImageClassification(ViTConfig(num_labels=1000)) has 86,464,512
    # trainable elements (GPU-measured: params ~330 MiB, grads ~346 MB). The
    # measured adamw step transient (per the GPU-measured factor) is
    # exactly 1.0000x gradients, so the
    # intermediates drop from the old 2x heuristic (~660 MB) to ~330 MB and
    # the step term (gradients + optimizer_intermediates) lands within 20% of
    # the measured ViT b8 step delta (703,257,088 B).
    with init_meta_weights():
        model = nn.Linear(6143, 14073)  # 86,464,512 trainable elements
    grads = gradient_memory(model)
    assert grads == 86_464_512 * 4

    intermediates = optimizer_intermediate_memory(model, optimizer="adamw")
    assert intermediates == grads  # 1.0x measured factor
    assert intermediates == 345_858_048  # ~330 MB, down from ~660 MB at 2x

    step_term = grads + intermediates
    measured_step_delta = 703_257_088
    assert step_term <= measured_step_delta * 1.2
    assert step_term >= measured_step_delta * 0.8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_parameter_memory_half_precision_is_half_fp32(dtype: torch.dtype) -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    assert parameter_memory(model, dtype=dtype) == 440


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
# Quantized-but-trainable parameters — gradients are fp32 in practice
# ---------------------------------------------------------------------------
# PyTorch only allows requires_grad on floating-point dtypes, so fp8 is the
# realistic trainable-quantized case; int8/uint8 params are always frozen
# (the QLoRA convention) and excluded by the requires_grad filter.


def test_gradient_memory_trainable_fp8_param_counts_fp32() -> None:
    # A quantized-but-trainable fp8 parameter: autograd produces a float32
    # gradient, so gradient memory is 4 B/element, not the 1 B storage size.
    with init_meta_weights():
        model = nn.Module()
        model.weight = nn.Parameter(torch.empty(64, dtype=torch.float8_e4m3fn), requires_grad=True)
    assert gradient_memory(model) == 64 * 4


def test_gradient_memory_frozen_quantized_params_excluded() -> None:
    # The common QLoRA case: quantized weights (int8, fp8, bnb 4-bit) are
    # frozen, so they contribute zero gradient memory.
    with init_meta_weights():
        model = nn.Module()
        model.int8_weight = nn.Parameter(torch.empty(100, dtype=torch.int8), requires_grad=False)
        model.fp8_weight = nn.Parameter(torch.empty(100, dtype=torch.float8_e4m3fn), requires_grad=False)
    assert gradient_memory(model) == 0


class _QuantFp8Module(nn.Module):
    """A module owning a single trainable fp8 parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(100, dtype=torch.float8_e4m3fn), requires_grad=True)


def test_gradient_memory_mixed_quantized_and_fp32_params() -> None:
    with init_meta_weights():
        model = nn.Sequential(_QuantFp8Module(), nn.Linear(10, 20))
    assert gradient_memory(model) == 100 * 4 + 880


class _Params4bit(nn.Module):
    """Stands in for a frozen bitsandbytes Params4bit module (detected by type name)."""

    def __init__(self, packed_numel: int) -> None:
        super().__init__()
        # bnb stores 4-bit tensors already 2x-packed: numel is half the
        # original element count. Params4bit is always frozen (uint8 data).
        self.weight = nn.Parameter(torch.empty(packed_numel, dtype=torch.uint8), requires_grad=False)


def test_gradient_memory_frozen_packed_4bit_excluded() -> None:
    with init_meta_weights():
        model = _Params4bit(packed_numel=50)
    assert gradient_memory(model) == 0


def test_per_layer_gradient_memory_trainable_quantized_counts_fp32() -> None:
    with init_meta_weights():
        model = nn.Sequential(_QuantFp8Module(), nn.Linear(10, 20))
    result = per_layer_gradient_memory(model)
    assert result == {"0": 100 * 4, "1": 880}
    assert sum(result.values()) == gradient_memory(model)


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


@pytest.mark.parametrize("dtype", [None, torch.float32])
def test_memory_breakdown_master_weights_requires_mp_dtype(dtype: torch.dtype | None) -> None:
    # master_weights needs a mixed-precision dtype; float32 (explicit or default)
    # resolves to no effective mp dtype and must raise too.
    with init_meta_weights():
        model = nn.Linear(10, 20)
    with pytest.raises(ValueError, match="master_weights=True requires"):
        memory_breakdown(model, dtype=dtype, master_weights=True)


def test_max_layer_parameter_bytes_uses_non_leaf_wrapping_units() -> None:
    model = nn.Sequential(
        nn.Linear(10, 20),  # 220 elems
        nn.Sequential(nn.Linear(20, 100), nn.Linear(100, 100)),  # 2100 + 10100 = 12200 elems
        nn.Linear(100, 10),  # 1010 elems
    )
    # Largest non-root wrapping unit is the inner Sequential (12200 elems = 48800 B),
    # larger than any leaf (Linear(100,100) = 10100 elems = 40400 B).
    assert _max_layer_parameter_bytes(model) == 48800


def test_max_layer_parameter_bytes_single_unit_uses_root() -> None:
    model = nn.Linear(10, 20)  # 220 elems = 880 B; the root IS the wrap unit
    assert _max_layer_parameter_bytes(model) == 880


def test_max_layer_parameter_bytes_deep_model_uses_single_block() -> None:
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.Linear(10, 10)  # 110 elems
            self.fc = nn.Linear(10, 20)  # 220 elems
            self.ln2 = nn.Linear(20, 10)  # 210 elems

    class DeepModel(nn.Module):
        def __init__(self, num_blocks: int) -> None:
            super().__init__()
            self.embed = nn.Linear(10, 10)  # 110 elems
            self.layers = nn.ModuleList([Block() for _ in range(num_blocks)])
            self.head = nn.Linear(10, 10)  # 110 elems

    # 3 sibling blocks of 540 elems each (ln1 110 + fc 220 + ln2 210 = 2160 B).
    # The outer `layers` ModuleList must NOT be the wrapping unit: recursive
    # counting would sum all 3 sibling blocks (6480 B); depth-2 counting caps
    # the unit at a single block (2160 B).
    model = DeepModel(num_blocks=3)
    assert _max_layer_parameter_bytes(model) == 2160


def test_dtype_bytes_matches_itemsize() -> None:
    assert _dtype_bytes(torch.bool) == 1
    assert _dtype_bytes(torch.float32) == 4
    assert _dtype_bytes(torch.bfloat16) == 2
    assert _dtype_bytes(torch.complex128) == 16
    assert _dtype_bytes(torch.float8_e4m3fn) == 1


def test_supported_optimizers_are_plain_strings() -> None:
    assert SUPPORTED_OPTIMIZERS == tuple(m.value for m in Optimizer)
    assert all(type(opt) is str and not isinstance(opt, Optimizer) for opt in SUPPORTED_OPTIMIZERS)


@pytest.mark.parametrize("bad_world_size", [0, -1])
@pytest.mark.parametrize("strategy", [None, "deepspeed_zero_3"])
def test_memory_breakdown_invalid_world_size_raises(bad_world_size: int, strategy: str | None) -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    with pytest.raises(ValueError, match="world_size must be >= 1"):
        memory_breakdown(model, distributed_strategy=strategy, world_size=bad_world_size)


class Params4bit(nn.Parameter):
    """Local stand-in for bitsandbytes Params4bit (packed uint8 Parameter subclass)."""

    def __new__(cls, packed_elements: int) -> Params4bit:
        return super().__new__(cls, torch.empty(packed_elements, dtype=torch.uint8), requires_grad=False)

    def __init__(self, packed_elements: int) -> None:
        del packed_elements


def test_max_layer_parameter_bytes_handles_quantized_and_dtype_override() -> None:
    class QuantizedBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.packed_w = Params4bit(512)  # 1024 original 4-bit elements -> 544 B
            self.fp8_w = nn.Parameter(torch.empty(256, dtype=torch.float8_e4m3fn), requires_grad=False)  # 256 B
            self.fp32_proj = nn.Linear(16, 16, bias=False)  # 256 elems: 1024 B fp32, 512 B bf16

    class QuantizedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.small = nn.Linear(4, 4, bias=False)  # 16 elems = 64 B fp32
            self.block = QuantizedBlock()

    with init_meta_weights():
        model = QuantizedModel()

    expected_fp32 = (
        quantized_parameter_bytes(1024, QuantizationFormat.INT4)
        + quantized_parameter_bytes(256, QuantizationFormat.FP8_E4M3)
        + 256 * 4
    )
    expected_bf16 = (
        quantized_parameter_bytes(1024, QuantizationFormat.INT4)
        + quantized_parameter_bytes(256, QuantizationFormat.FP8_E4M3)
        + 256 * 2
    )
    assert _max_layer_parameter_bytes(model) == expected_fp32
    assert _max_layer_parameter_bytes(model, dtype=torch.bfloat16) == expected_bf16
    assert expected_bf16 < expected_fp32

    bd = memory_breakdown(
        model,
        dtype=torch.bfloat16,
        master_weights=True,
        distributed_strategy="fsdp_full_shard",
        world_size=2,
    )
    assert bd.parameters == parameter_memory(model, dtype=torch.bfloat16) // 2 + expected_bf16
