"""Optimizer-state memory formulas for vram_guard.

Each supported optimizer has a documented byte-per-parameter model. The models
are analytical estimates, not measured allocations, and assume float32 states
unless the optimizer is explicitly quantized.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import nn


class Optimizer(str, Enum):
    """Supported optimizer names for memory estimation."""

    ADAMW = "adamw"
    ADAM = "adam"
    SGD = "sgd"
    ADAFACTOR = "adafactor"
    ADAMW_8BIT = "adamw_8bit"
    LION = "lion"


SUPPORTED_OPTIMIZERS: tuple[str, ...] = tuple(Optimizer)
"""Canonical string names accepted for the ``--optimizer`` option."""


class UnsupportedOptimizerError(ValueError):
    """Raised when a requested optimizer is not supported.

    Inherits from :class:`ValueError` so existing callers that catch
    ``ValueError`` continue to work.
    """

    def __init__(self, optimizer: str, supported: Iterable[str]) -> None:
        self.optimizer = optimizer
        self.supported = tuple(supported)
        super().__init__(
            f"Unsupported optimizer: {optimizer!r}. Supported optimizers are: {', '.join(sorted(self.supported))}.",
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_optimizer(raw: str) -> Optimizer:
    """Parse and normalize an optimizer name string.

    The comparison is case-insensitive and treats ``-`` and ``_`` as
    equivalent. A small set of common aliases is also accepted.

    Args:
        raw: The raw optimizer name (e.g., ``"adamw"``, ``"AdamW"``,
            ``"adamw-8bit"``).

    Returns:
        The canonical :class:`Optimizer` enum member.

    Raises:
        UnsupportedOptimizerError: If *raw* does not match a supported
            optimizer.
    """
    normalized = raw.strip().lower().replace("-", "_")

    aliases: dict[str, str] = {
        "adamw8bit": Optimizer.ADAMW_8BIT.value,
        "8bit_adamw": Optimizer.ADAMW_8BIT.value,
        "8bitadamw": Optimizer.ADAMW_8BIT.value,
    }
    canonical = aliases.get(normalized, normalized)

    try:
        return Optimizer(canonical)
    except ValueError as exc:
        raise UnsupportedOptimizerError(raw, SUPPORTED_OPTIMIZERS) from exc


def optimizer_memory(model: nn.Module, optimizer: str | Optimizer = Optimizer.ADAMW) -> int:
    """Compute memory required for optimizer states in bytes.

    Supported optimizers and their state models:

    - ``adamw`` / ``adam``: 8 bytes per trainable element
      (first moment + second moment, both float32).
    - ``sgd``: 4 bytes per trainable element (momentum buffer, float32).
    - ``lion``: 4 bytes per trainable element (single momentum buffer, float32).
    - ``adafactor``: factored second moment. For an ``n``-dimensional parameter
      with ``shape = (d_0, ..., d_{n-1})``:

        - If ``n >= 2``: ``4 * (product(d_0..d_{n-2}) + d_{n-1})`` bytes.
        - If ``n == 1``: ``4 * numel`` bytes (fall back to a full vector).
    - ``adamw_8bit``: approximately 2 bytes per element for the two 8-bit
      states plus one float32 scale per 2048-element block per state.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        optimizer: Optimizer name or enum member. Defaults to ``adamw``.

    Returns:
        Total optimizer-state memory in bytes.

    Raises:
        UnsupportedOptimizerError: If *optimizer* is not supported.
    """
    parsed = optimizer if isinstance(optimizer, Optimizer) else parse_optimizer(optimizer)

    match parsed:
        case Optimizer.ADAMW | Optimizer.ADAM:
            return _adam_or_adamw_memory(model)
        case Optimizer.SGD | Optimizer.LION:
            return _sgd_or_lion_memory(model)
        case Optimizer.ADAFACTOR:
            return _adafactor_memory(model)
        case Optimizer.ADAMW_8BIT:
            return _adamw_8bit_memory(model)


def optimizer_intermediate_memory(model: nn.Module, optimizer: str | Optimizer = Optimizer.ADAMW) -> int:
    """Compute memory required for temporary optimizer intermediate buffers in bytes.

    During the optimizer update step, temporary memory is allocated to compute
    parameter updates:
    - ``adamw`` / ``adam`` / ``adamw_8bit``: 2x gradient memory (8 bytes per
      trainable parameter element). A real fused/foreach AdamW step keeps the
      gradient resident while it also materializes transient update, denominator,
      bias-correction, and step-size buffers — typically another 2-3x the gradient
      size. The 2x factor reflects the transient buffers on top of the resident
      gradient (which is accounted separately via ``gradients``).
    - ``lion``: temporary update buffers equal to gradient memory (4 bytes per
      trainable parameter element); LION has a single momentum state and no
      bias correction, so its step transient is lighter than Adam's.
    - ``sgd`` / ``adafactor``: 0 bytes (updates computed in-place or negligible
      extra memory).

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        optimizer: Optimizer name or enum member. Defaults to ``adamw``.

    Returns:
        Temporary optimizer intermediate memory in bytes.

    Raises:
        UnsupportedOptimizerError: If *optimizer* is not supported.
    """
    parsed = optimizer if isinstance(optimizer, Optimizer) else parse_optimizer(optimizer)

    match parsed:
        case Optimizer.ADAMW | Optimizer.ADAM | Optimizer.ADAMW_8BIT:
            return 8 * _num_trainable_elements(model)
        case Optimizer.LION:
            return 4 * _num_trainable_elements(model)
        case Optimizer.SGD | Optimizer.ADAFACTOR:
            return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _num_trainable_elements(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _adam_or_adamw_memory(model: nn.Module) -> int:
    # Adam and AdamW both store two float32 states per trainable element.
    return 8 * _num_trainable_elements(model)


def _sgd_or_lion_memory(model: nn.Module) -> int:
    # SGD with momentum and LION store one float32 momentum buffer per trainable element.
    return 4 * _num_trainable_elements(model)


def _adafactor_memory(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        shape = tuple(p.shape)
        if len(shape) < 2:
            # Adafactor falls back to a full second-moment vector for 1-D params.
            total += 4 * p.numel()
        else:
            rows = p.numel() // shape[-1]
            cols = shape[-1]
            total += 4 * (rows + cols)
    return total


def _adamw_8bit_memory(model: nn.Module) -> int:
    block_size = 2048
    total = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        numel = p.numel()
        blocks = math.ceil(numel / block_size)
        # Two 8-bit states plus one float32 scale per block per state.
        total += 2 * numel + 8 * blocks
    return total
