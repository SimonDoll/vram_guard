"""Quantization memory accounting module for vram_guard.

Supports memory calculations for Int8/Int4 (bitsandbytes, AWQ, GPTQ) and FP8
representations, and is the single implementation of quantized-parameter memory
math in the codebase (:func:`vram_guard.core.engine.parameter_memory` delegates
here).

Detection is fully automatic: :func:`detect_format` maps a parameter's name and
dtype to a :class:`QuantizationFormat` (or ``None`` when the parameter is not
quantized — it never guesses a byte size).
"""

from __future__ import annotations

import math
from enum import Enum

import torch


class QuantizationFormat(str, Enum):
    """Quantization formats supported by the memory accounting.

    The enum values double as the canonical string names (e.g., ``"int8"``)
    accepted by :func:`bits_per_element`, :func:`detect_format`, and
    :func:`quantized_parameter_bytes`.
    """

    INT8 = "int8"
    INT4 = "int4"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"


def _format_name(fmt: QuantizationFormat | str) -> str:
    """Extract the lowercased canonical string name from a format enum or string."""
    raw = fmt.value if isinstance(fmt, QuantizationFormat) else fmt
    return str(raw).lower()


def bits_per_element(fmt: QuantizationFormat | str) -> float:
    """Return effective bits per element for a quantization format.

    Args:
        fmt: A :class:`QuantizationFormat` or its canonical string name.

    Returns:
        Effective bits per element (``4.0`` for int4, ``8.0`` for int8 and
        fp8).

    Raises:
        ValueError: If *fmt* is not a recognized quantization format.
    """
    normalized = _format_name(fmt)
    if "int4" in normalized:
        return 4.0
    if "int8" in normalized:
        return 8.0
    if "fp8" in normalized:
        return 8.0
    raise ValueError(f"Unknown quantization format: {fmt!r}")


def detect_format(name: str, dtype: torch.dtype) -> QuantizationFormat | None:
    """Detect the quantization format of a parameter from its name and dtype.

    Detection is dtype-first (fp8 dtypes), then an explicit 4-bit name heuristic
    (``"4bit"``/``"int4"``/``"awq"``/``"gptq"`` in the lowercased parameter
    name), then a ``"bnb"`` name check that maps to INT8 for int8/uint8
    dtypes, and finally the int8/uint8 dtype default. The ``"bnb"`` token
    alone does NOT imply 4-bit: a bnb int8/uint8 parameter whose name
    contains ``"bnb"`` is INT8; bnb ``Params4bit`` parameters are classified
    INT4 by the caller
    (the engine), authoritatively, from the parameter type rather than the name.

    Args:
        name: Parameter name used by the name heuristic for 4-bit formats.
        dtype: Parameter dtype; fp8 dtypes map directly to FP8 formats and
            int8/uint8 to INT8 (unless a name heuristic matches first).

    Returns:
        The detected :class:`QuantizationFormat`, or ``None`` for any format
        this module does not recognize — it never guesses a byte size.
    """
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return QuantizationFormat.FP8_E4M3 if dtype is torch.float8_e4m3fn else QuantizationFormat.FP8_E5M2
    lowered = name.lower()
    if any(token in lowered for token in ("4bit", "int4", "awq", "gptq")):
        return QuantizationFormat.INT4
    if "bnb" in lowered:
        return QuantizationFormat.INT8 if dtype in (torch.int8, torch.uint8) else QuantizationFormat.INT4
    if dtype in (torch.int8, torch.uint8):
        return QuantizationFormat.INT8
    return None


def is_packed_4bit(param: torch.Tensor) -> bool:
    """Return True when *param* is a bitsandbytes ``Params4bit``.

    bnb 4-bit parameters are stored already 2x-packed: the tensor's ``numel`` is
    half the original element count and each packed byte holds two 4-bit values.
    GPTQ/AWQ 4-bit tensors are not pre-packed.

    Args:
        param: The parameter tensor (bnb ``Params4bit`` is a
            :class:`torch.nn.Parameter` subclass, not an ``nn.Module``, so the
            type check runs on the parameter itself).

    Returns:
        True when the parameter type name is ``Params4bit``, False otherwise.
    """
    return type(param).__name__ == "Params4bit"


def quantized_parameter_bytes(num_elements: int, fmt: QuantizationFormat | str) -> int:
    """Compute memory in bytes for quantized parameter tensors.

    *num_elements* is the number of ORIGINAL (unpacked) elements. For bnb
    ``Params4bit`` tensors that are already 2x-packed, pass the original element
    count (``tensor.numel() * 2``).

    Includes block scale metadata overhead (1 float32 scale per 128 elements) for
    INT4 and INT8. Native FP8 (float8_e4m3fn / float8_e5m2) is a real 1-byte dtype
    with no block-scale metadata, so no scale overhead is added for FP8 formats.

    Args:
        num_elements: Number of ORIGINAL (unpacked) elements.
        fmt: A :class:`QuantizationFormat` or its canonical string name.

    Returns:
        Memory in bytes, including block-scale metadata overhead for INT4 and
        INT8 formats.

    Raises:
        ValueError: If *fmt* is not a recognized quantization format.
    """
    bpe = bits_per_element(fmt)
    raw_bytes = math.ceil(num_elements * (bpe / 8.0))
    # Block scale overhead: 4 bytes per 128 elements block. Native FP8
    # (float8_e4m3fn / float8_e5m2) is a real 1-byte dtype with no block-scale
    # metadata, so the scale overhead applies only to INT4 and INT8.
    if "fp8" in _format_name(fmt):
        return raw_bytes
    scale_blocks = (num_elements + 127) // 128
    return raw_bytes + (scale_blocks * 4)
