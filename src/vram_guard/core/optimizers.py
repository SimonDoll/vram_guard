"""Optimizer-state memory formulas for vram_guard.

Each supported optimizer has a documented byte-per-parameter model. The models
are analytical estimates, not measured allocations, and assume float32 states
unless the optimizer is explicitly quantized. The optimizer *intermediate*
(step-transient) factors are calibrated from GPU measurement — see
:func:`optimizer_intermediate_memory`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Final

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


SUPPORTED_OPTIMIZERS: tuple[str, ...] = tuple(m.value for m in Optimizer)
"""Canonical string names accepted for the ``--optimizer`` option."""

_OPTIMIZER_ALIASES: Final[dict[str, str]] = {
    "adamw8bit": Optimizer.ADAMW_8BIT.value,
    "8bit_adamw": Optimizer.ADAMW_8BIT.value,
    "8bitadamw": Optimizer.ADAMW_8BIT.value,
}


@dataclass(frozen=True, slots=True)
class _OptimizerSpec:
    """Memory formula specification for a supported optimizer."""

    state_memory_fn: Callable[[nn.Module], int]
    intermediate_bytes_per_elem: int


class UnsupportedOptimizerError(ValueError):
    """Raised when a requested optimizer is not supported."""

    def __init__(self, optimizer: str, supported: Iterable[str]) -> None:
        """Initialize the error for an unsupported optimizer.

        Args:
            optimizer: The unsupported optimizer name that was requested.
            supported: Iterable of supported optimizer names, used to build
                the error message.
        """
        self.optimizer = optimizer
        self.supported = tuple(supported)
        super().__init__(
            f"Unsupported optimizer: {optimizer!r}. Supported optimizers are: {', '.join(sorted(self.supported))}.",
        )


# ---------------------------------------------------------------------------
# Helpers & Registry
# ---------------------------------------------------------------------------


def _num_trainable_elements(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _adam_or_adamw_memory(model: nn.Module) -> int:
    return 8 * _num_trainable_elements(model)


def _sgd_memory(model: nn.Module) -> int:
    return 4 * _num_trainable_elements(model)


def _adafactor_memory(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        shape = p.shape
        if len(shape) < 2:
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
        total += 2 * numel + 8 * blocks
    return total


_OPTIMIZER_SPECS: Final[dict[Optimizer, _OptimizerSpec]] = {
    Optimizer.ADAMW: _OptimizerSpec(_adam_or_adamw_memory, intermediate_bytes_per_elem=4),
    Optimizer.ADAM: _OptimizerSpec(_adam_or_adamw_memory, intermediate_bytes_per_elem=4),
    Optimizer.SGD: _OptimizerSpec(_sgd_memory, intermediate_bytes_per_elem=0),
    Optimizer.ADAFACTOR: _OptimizerSpec(_adafactor_memory, intermediate_bytes_per_elem=4),
    Optimizer.ADAMW_8BIT: _OptimizerSpec(_adamw_8bit_memory, intermediate_bytes_per_elem=0),
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_optimizer(raw: str) -> Optimizer:
    """Parse and normalize an optimizer name string.

    Strips surrounding whitespace, lowercases, and treats ``-`` and ``_`` as
    equivalent; ``8bit`` aliases (e.g., ``"8bit_adamw"``) map to
    :attr:`Optimizer.ADAMW_8BIT`.

    Args:
        raw: The raw optimizer name (e.g., ``"AdamW"``, ``"adamw_8bit"``).

    Returns:
        The canonical :class:`Optimizer` enum member.

    Raises:
        UnsupportedOptimizerError: If *raw* does not name a supported
            optimizer.
    """
    normalized = raw.strip().lower().replace("-", "_")
    canonical = _OPTIMIZER_ALIASES.get(normalized, normalized)
    try:
        return Optimizer(canonical)
    except ValueError as exc:
        raise UnsupportedOptimizerError(raw, SUPPORTED_OPTIMIZERS) from exc


def optimizer_memory(model: nn.Module, optimizer: str | Optimizer = Optimizer.ADAMW) -> int:
    """Compute memory required for optimizer states in bytes.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        optimizer: Optimizer name or :class:`Optimizer` member; defaults to
            ``Optimizer.ADAMW``.

    Returns:
        Optimizer state memory in bytes.

    Raises:
        UnsupportedOptimizerError: If *optimizer* is a string that does not
            name a supported optimizer.
    """
    parsed = optimizer if isinstance(optimizer, Optimizer) else parse_optimizer(optimizer)
    return _OPTIMIZER_SPECS[parsed].state_memory_fn(model)


def optimizer_intermediate_memory(model: nn.Module, optimizer: str | Optimizer = Optimizer.ADAMW) -> int:
    """Compute memory required for temporary optimizer intermediate buffers in bytes.

    These are the step-transient buffers allocated during the optimizer
    update (e.g., the Adam update vector), not resident between steps; the
    factors are calibrated from GPU measurement.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        optimizer: Optimizer name or :class:`Optimizer` member; defaults to
            ``Optimizer.ADAMW``.

    Returns:
        Optimizer intermediate memory in bytes (``0`` for optimizers whose
        step has no transient buffers, e.g., SGD and 8-bit AdamW).

    Raises:
        UnsupportedOptimizerError: If *optimizer* is a string that does not
            name a supported optimizer.
    """
    parsed = optimizer if isinstance(optimizer, Optimizer) else parse_optimizer(optimizer)
    factor = _OPTIMIZER_SPECS[parsed].intermediate_bytes_per_elem
    return factor * _num_trainable_elements(model) if factor else 0
