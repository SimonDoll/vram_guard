"""Quantization memory accounting module for vram_guard.

Supports memory calculations for Int8/Int4 (bitsandbytes, AWQ, GPTQ) and FP8 representations.
"""

from __future__ import annotations

from enum import Enum


class QuantizationFormat(str, Enum):
    INT8 = "int8"
    INT4 = "int4"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"


def bits_per_element(fmt: QuantizationFormat | str) -> float:
    """Return effective bits per element for a quantization format."""
    normalized = str(fmt).lower()
    if "int4" in normalized:
        return 4.0
    if "int8" in normalized:
        return 8.0
    if "fp8" in normalized:
        return 8.0
    return 16.0


def quantized_parameter_bytes(num_elements: int, fmt: QuantizationFormat | str) -> int:
    """Compute memory in bytes for quantized parameter tensors.

    Includes block scale metadata overhead (1 float32 scale per 64/128 elements).
    """
    bpe = bits_per_element(fmt)
    raw_bytes = int(num_elements * (bpe / 8.0))
    # Block scale overhead: 4 bytes per 128 elements block
    scale_blocks = (num_elements + 127) // 128
    return raw_bytes + (scale_blocks * 4)
