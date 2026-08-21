"""Optimizer-state memory formulas for vram_guard.

Each supported optimizer has a documented byte-per-parameter model. The models
are analytical estimates, not measured allocations, and assume float32 states
unless the optimizer is explicitly quantized. The optimizer *intermediate*
(step-transient) factors are calibrated from GPU measurement — see
:func:`optimizer_intermediate_memory` and ``artifacts/gpu/opt-transients.json``.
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


# ---------------------------------------------------------------------------
# GPU-calibrated step-transient factors (todo 7 of improve_estimates_plan)
# ---------------------------------------------------------------------------
# Evidence: artifacts/gpu/opt-transients.json (git-excluded), measured on an
# AMD Radeon RX 9070 XT / torch 2.13.0+rocm7.1 / ROCm 7.1, byte-exact across
# two runs. The factor is the peak allocation during ``optimizer.step()``
# above the resident gradients (the estimate's step term is
# ``gradients + optimizer_intermediates``):
#
#   adamw (non-fused)  factor 1.0000x -> 4 B/elem (exact)
#   adamw (foreach)    factor 1.0000x -> 4 B/elem
#   adamw (fused)      factor 0.0000x (single fused kernel, no temps; the
#                      fused variant is not modeled separately)
#   sgd (momentum)     factor 0.0000x (in-place momentum update)  -> 0 B/elem
#   adafactor          factor 0.9403x -> 4 B/elem (rounded UP to 1.0x: the
#                      factor must never round below the measured transient,
#                      so the estimate stays conservative)
#   lion               unmeasured (torch.optim.Lion absent from this build)
#                      -> 4 B/elem (historical 1x, unverified, conservative)
#   adamw_8bit         unmeasured -> 8 B/elem (historical 2x, unverified,
#                      conservative)
_INTERMEDIATE_BYTES_PER_ELEM_ADAMW = 4
_INTERMEDIATE_BYTES_PER_ELEM_ADA_FACTOR = 4
_INTERMEDIATE_BYTES_PER_ELEM_LION = 4
_INTERMEDIATE_BYTES_PER_ELEM_ADAMW_8BIT = 8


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

    During the optimizer update step, temporary memory is allocated on top of
    the resident gradients (which are accounted separately via ``gradients``).
    The per-element factors are calibrated from GPU measurement
    (``artifacts/gpu/opt-transients.json`` — AMD Radeon RX 9070 XT / ROCm 7.1 /
    torch 2.13.0+rocm7.1, byte-exact across two runs):

    - ``adamw`` / ``adam``: 4 bytes per trainable element. The measured step
      transient is exactly 1.0x gradients (one denominator ``sqrt`` temp for
      the non-fused and foreach paths; the fused kernel allocates none and is
      not modeled separately).
    - ``adamw_8bit``: 8 bytes per trainable element. Unverified on the
      measuring GPU — kept at the historical 2x estimate, conservative.
    - ``lion``: 4 bytes per trainable element. Unmeasured
      (``torch.optim.Lion`` is absent from the measuring torch build) — kept
      at the historical 1x estimate, conservative.
    - ``adafactor``: 4 bytes per trainable element. Measured 0.9403x, rounded
      UP to 1.0x so the estimate never falls below the measured transient.
    - ``sgd``: 0 bytes (in-place momentum update, measured transient 0).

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
        case Optimizer.ADAMW | Optimizer.ADAM:
            return _INTERMEDIATE_BYTES_PER_ELEM_ADAMW * _num_trainable_elements(model)
        case Optimizer.ADAMW_8BIT:
            return _INTERMEDIATE_BYTES_PER_ELEM_ADAMW_8BIT * _num_trainable_elements(model)
        case Optimizer.LION:
            return _INTERMEDIATE_BYTES_PER_ELEM_LION * _num_trainable_elements(model)
        case Optimizer.ADAFACTOR:
            return _INTERMEDIATE_BYTES_PER_ELEM_ADA_FACTOR * _num_trainable_elements(model)
        case Optimizer.SGD:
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
