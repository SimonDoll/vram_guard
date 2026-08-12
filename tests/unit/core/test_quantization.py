"""Unit tests for Quantization memory calculations."""

from __future__ import annotations

from vram_guard.core.quantization import QuantizationFormat, bits_per_element, quantized_parameter_bytes


def test_bits_per_element() -> None:
    assert bits_per_element(QuantizationFormat.INT4) == 4.0
    assert bits_per_element(QuantizationFormat.INT8) == 8.0
    assert bits_per_element(QuantizationFormat.FP8_E4M3) == 8.0


def test_quantized_parameter_bytes() -> None:
    # 1024 elements of int4: 1024 * 0.5 = 512 bytes + 8 blocks * 4 bytes scale = 544 bytes
    assert quantized_parameter_bytes(1024, QuantizationFormat.INT4) == 544
    # 1024 elements of int8: 1024 * 1 = 1024 bytes + 32 bytes scale = 1056 bytes
    assert quantized_parameter_bytes(1024, QuantizationFormat.INT8) == 1056


def test_parameter_memory_auto_detect_quantization() -> None:
    import torch
    import torch.nn as nn

    from vram_guard.core.engine import parameter_memory

    class QuantizedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.int8_weight = nn.Parameter(torch.empty(1024, dtype=torch.int8), requires_grad=False)

    model = QuantizedModel()
    assert parameter_memory(model) == 1056  # 1024 bytes + 32 bytes scale
