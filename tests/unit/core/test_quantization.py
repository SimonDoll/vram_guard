"""Unit tests for Quantization memory calculations."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vram_guard.core.engine import parameter_memory
from vram_guard.core.quantization import (
    QuantizationFormat,
    bits_per_element,
    detect_format,
    is_packed_4bit,
    quantized_parameter_bytes,
)


class Params4bit(torch.nn.Parameter):
    """Stand-in for bitsandbytes Params4bit (a Parameter subclass, packed uint8)."""

    def __new__(cls, packed_elements: int) -> Params4bit:
        return super().__new__(cls, torch.empty(packed_elements, dtype=torch.uint8), requires_grad=False)

    def __init__(self, packed_elements: int) -> None:
        # The tensor is fully constructed in __new__; Parameter.__init__ would
        # re-validate a `data` argument we do not pass.
        del packed_elements


class Linear4bit(nn.Module):
    """Stand-in for bnb Linear4bit: weight IS a Params4bit parameter."""

    def __init__(self, original_elements: int) -> None:
        super().__init__()
        self.weight = Params4bit(original_elements // 2)


def test_bits_per_element() -> None:
    assert bits_per_element(QuantizationFormat.INT4) == 4.0
    assert bits_per_element(QuantizationFormat.INT8) == 8.0
    assert bits_per_element(QuantizationFormat.FP8_E4M3) == 8.0
    assert bits_per_element(QuantizationFormat.FP8_E5M2) == 8.0
    assert bits_per_element("fp8_e5m2") == 8.0


def test_bits_per_element_unknown_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown quantization format"):
        bits_per_element("nope")


def test_quantized_parameter_bytes() -> None:
    # 1024 elements of int4: 1024 * 0.5 = 512 bytes + 8 blocks * 4 bytes scale = 544 bytes
    assert quantized_parameter_bytes(1024, QuantizationFormat.INT4) == 544
    # 1024 elements of int8: 1024 * 1 = 1024 bytes + 32 bytes scale = 1056 bytes
    assert quantized_parameter_bytes(1024, QuantizationFormat.INT8) == 1056
    # Native FP8 has 1 byte/element and no block-scale metadata overhead.
    assert quantized_parameter_bytes(1024, QuantizationFormat.FP8_E4M3) == 1024
    assert quantized_parameter_bytes(1024, QuantizationFormat.FP8_E5M2) == 1024
    assert quantized_parameter_bytes(1024, "fp8_e4m3") == 1024


def test_quantized_parameter_bytes_int4_odd_elements_rounds_up() -> None:
    # 1025 elements of int4: ceil(1025 / 2) = 513 bytes + 9 blocks * 4 = 549 bytes
    assert quantized_parameter_bytes(1025, QuantizationFormat.INT4) == 549


def test_quantized_parameter_bytes_unknown_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown quantization format"):
        quantized_parameter_bytes(1024, "nope")


def test_detect_format_none_for_unrecognized() -> None:
    assert detect_format("weight", torch.float32) is None
    assert detect_format("weight", torch.float16) is None
    assert detect_format("weight", torch.bfloat16) is None
    assert detect_format("weight", torch.int32) is None


def test_detect_format_fp8_dtypes() -> None:
    assert detect_format("weight", torch.float8_e4m3fn) is QuantizationFormat.FP8_E4M3
    assert detect_format("weight", torch.float8_e5m2) is QuantizationFormat.FP8_E5M2


def test_detect_format_int8_and_uint8() -> None:
    assert detect_format("weight", torch.int8) is QuantizationFormat.INT8
    assert detect_format("weight", torch.uint8) is QuantizationFormat.INT8


def test_detect_format_name_heuristic_int4() -> None:
    for token in ("4bit", "int4", "bnb", "awq", "gptq"):
        assert detect_format(f"layer.weight_{token}", torch.float16) is QuantizationFormat.INT4
    # The name heuristic overrides the uint8 -> int8 dtype default.
    assert detect_format("layer.weight_4bit", torch.uint8) is QuantizationFormat.INT4


def test_detect_format_bnb_int8_is_int8() -> None:
    # A bnb int8 parameter whose name contains "bnb" is INT8, not INT4.
    assert detect_format("layer.weight_bnb", torch.int8) is QuantizationFormat.INT8


def test_detect_format_bnb_uint8_is_int8() -> None:
    # bnb Int8Params may store uint8; uint8 must map to INT8, not INT4.
    assert detect_format("layer.weight_bnb", torch.uint8) is QuantizationFormat.INT8


def test_parameter_memory_auto_detect_quantization() -> None:
    class QuantizedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.int8_weight = nn.Parameter(torch.empty(1024, dtype=torch.int8), requires_grad=False)

    model = QuantizedModel()
    assert parameter_memory(model) == 1056  # 1024 bytes + 32 bytes scale


def test_parameter_memory_bnb_uint8_is_8bit() -> None:
    class BnbUint8Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # bnb Int8Params may be uint8; the "bnb" name marks 8-bit.
            self.weight_bnb = nn.Parameter(torch.empty(1024, dtype=torch.uint8), requires_grad=False)

    model = BnbUint8Model()
    assert parameter_memory(model) == 1056  # 1024 data + 32 scale bytes


def test_parameter_memory_fp8_auto_detect() -> None:
    class FP8Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(1024, dtype=torch.float8_e4m3fn), requires_grad=False)

    model = FP8Model()
    assert parameter_memory(model) == 1024  # native FP8 is 1 byte/element, no scale overhead


def test_parameter_memory_int4_name_heuristic() -> None:
    class Int4Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 4-bit weights stored at 16-bit dtype, named with the 4bit marker.
            self.weight_4bit = nn.Parameter(torch.empty(1024, dtype=torch.float16), requires_grad=False)

    model = Int4Model()
    assert parameter_memory(model) == 544  # ceil(1024 / 2) + 32 bytes scale


def test_parameter_memory_packed_bnb_4bit() -> None:
    # bnb Params4bit stores 1024 original elements in 512 packed uint8 bytes.
    model = Linear4bit(original_elements=1024)
    assert is_packed_4bit(model.weight) is True
    # The engine must double the packed numel to recover the original count:
    # ceil(1024 / 2) = 512 data bytes + 8 blocks * 4 = 32 scale = 544.
    # The param is named "weight" with uint8 dtype and no 4-bit marker, so this
    # proves the authoritative param-type check fixes the real-world bnb case.
    assert parameter_memory(model) == 544


def test_parameter_memory_unpacked_4bit() -> None:
    class Unpacked4Bit(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 4-bit weights stored one element per slot, NOT pre-packed.
            self.weight_4bit = nn.Parameter(torch.empty(512, dtype=torch.uint8), requires_grad=False)

    model = Unpacked4Bit()
    assert is_packed_4bit(model.weight_4bit) is False
    # ceil(512 / 2) = 256 data bytes + 4 blocks * 4 = 16 scale = 272.
    assert parameter_memory(model) == 272


def test_parameter_memory_delegates_to_quantization_module() -> None:
    class QuantizedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.int8_weight = nn.Parameter(torch.empty(1024, dtype=torch.int8), requires_grad=False)
            self.weight_4bit = nn.Parameter(torch.empty(1024, dtype=torch.float16), requires_grad=False)

    model = QuantizedModel()
    expected = quantized_parameter_bytes(1024, QuantizationFormat.INT8) + quantized_parameter_bytes(
        1024, QuantizationFormat.INT4
    )
    assert parameter_memory(model) == expected


def test_parameter_memory_plain_fp32_model_still_numel_times_four() -> None:
    class PlainModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(1024, dtype=torch.float32), requires_grad=False)

    model = PlainModel()
    assert parameter_memory(model) == 4096  # 1024 * 4


def test_parameter_memory_dtype_override_still_wins_for_non_quantized() -> None:
    class PlainModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(1024, dtype=torch.float32), requires_grad=False)

    model = PlainModel()
    # Stored-precision mode: stored at bf16 = 2 bytes/element.
    assert parameter_memory(model, dtype=torch.bfloat16) == 2048


def test_parameter_memory_dtype_override_does_not_apply_to_quantized() -> None:
    class QuantizedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.int8_weight = nn.Parameter(torch.empty(1024, dtype=torch.int8), requires_grad=False)

    model = QuantizedModel()
    # Quantized params ignore the dtype override; still 1056.
    assert parameter_memory(model, dtype=torch.bfloat16) == 1056
