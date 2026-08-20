"""Distributed-training memory sharding models for vram_guard.

Estimates per-device (per-rank) memory for common PyTorch distributed
strategies. All returned byte counts are per-GPU estimates unless otherwise
noted.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from vram_guard._types import MemoryBreakdown


class DistributedStrategy(str, Enum):
    """Supported distributed training strategies for memory estimation."""

    NONE = "none"
    DEEPSPEED_ZERO_1 = "deepspeed_zero_1"
    DEEPSPEED_ZERO_2 = "deepspeed_zero_2"
    DEEPSPEED_ZERO_3 = "deepspeed_zero_3"
    FSDP_FULL_SHARD = "fsdp_full_shard"
    FSDP_SHARD_GRAD_OP = "fsdp_shard_grad_op"
    TENSOR_PARALLELISM = "tensor_parallelism"
    PIPELINE_PARALLELISM = "pipeline_parallelism"


SUPPORTED_DISTRIBUTED_STRATEGIES: tuple[str, ...] = tuple(DistributedStrategy)
"""Canonical string names accepted for the ``--distributed-strategy`` option."""


class UnsupportedDistributedStrategyError(ValueError):
    """Raised when a requested distributed strategy is not supported."""

    def __init__(self, strategy: str, supported: tuple[str, ...]) -> None:
        self.strategy = strategy
        self.supported = supported
        super().__init__(
            f"Unsupported distributed strategy: {strategy!r}. "
            f"Supported strategies are: {', '.join(sorted(supported))}.",
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_distributed_strategy(raw: str | None) -> DistributedStrategy:
    """Parse and normalize a distributed strategy string.

    The comparison is case-insensitive and treats ``-`` and ``_`` as
    equivalent. ``None`` maps to :attr:`DistributedStrategy.NONE`.

    Args:
        raw: The raw strategy name (e.g., ``"deepspeed_zero_3"``,
            ``"fsdp-full-shard"``).

    Returns:
        The canonical :class:`DistributedStrategy` enum member.

    Raises:
        UnsupportedDistributedStrategyError: If *raw* is not a supported
            strategy.
    """
    if raw is None:
        return DistributedStrategy.NONE
    normalized = raw.strip().lower().replace("-", "_")
    aliases = {
        "tp": DistributedStrategy.TENSOR_PARALLELISM.value,
        "pp": DistributedStrategy.PIPELINE_PARALLELISM.value,
    }
    canonical = aliases.get(normalized, normalized)
    try:
        return DistributedStrategy(canonical)
    except ValueError as exc:
        raise UnsupportedDistributedStrategyError(raw, SUPPORTED_DISTRIBUTED_STRATEGIES) from exc


def apply_sharding(
    breakdown: MemoryBreakdown,
    strategy: DistributedStrategy | str,
    world_size: int,
    max_layer_parameter_bytes: int = 0,
) -> MemoryBreakdown:
    """Return a per-device :class:`MemoryBreakdown` after applying sharding.

    Args:
        breakdown: Unsharded memory breakdown.
        strategy: Distributed strategy to apply.
        world_size: Number of data-parallel ranks.
        max_layer_parameter_bytes: Size of the largest sharding unit's
            parameters in bytes. Required for FSDP strategies to estimate
            transient unsharded parameter chunks during forward/backward.

    Returns:
        A new :class:`MemoryBreakdown` with per-device byte counts and
        ``world_size`` set.

    The measured activation terms (``activations_forward``,
    ``activations_backward``, and the backward-pass peak) are NOT sharded
    here: they are runtime measurements produced by the activation tracker
    and the saved-tensor estimate after this static model is built. Apply
    :func:`activation_shard_factors` to those measurements so the final
    report is per-device.

    Raises:
        UnsupportedDistributedStrategyError: If *strategy* is not supported.
        ValueError: If *world_size* is less than 1.
    """
    parsed = strategy if isinstance(strategy, DistributedStrategy) else parse_distributed_strategy(strategy)
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if parsed == DistributedStrategy.NONE or world_size == 1:
        return breakdown

    sharded = _SHARDED_COMPONENTS[parsed]
    per_device: dict[str, int] = {
        "parameters": _shard_component(breakdown.parameters, "parameters", sharded, world_size),
        "gradients": _shard_component(breakdown.gradients, "gradients", sharded, world_size),
        "optimizer_states": _shard_component(breakdown.optimizer_states, "optimizer_states", sharded, world_size),
        "optimizer_intermediates": _shard_component(
            breakdown.optimizer_intermediates, "optimizer_intermediates", sharded, world_size
        ),
        "master_weights": _shard_component(breakdown.master_weights, "master_weights", sharded, world_size),
    }

    if parsed == DistributedStrategy.FSDP_FULL_SHARD:
        # FSDP materializes full unsharded parameters for the current sharding
        # unit during forward/backward. Use the largest layer as a conservative
        # estimate of the transient overhead.
        per_device["parameters"] = per_device["parameters"] + max_layer_parameter_bytes
    elif parsed in _DEEPSPEED_STRATEGIES:
        # DeepSpeed allocates small communication buffers for optimizer-state
        # and gradient aggregation.
        per_device["optimizer_states"] = per_device["optimizer_states"] + _COMMUNICATION_BUFFER_BYTES

    return dataclasses.replace(
        breakdown,
        world_size=world_size,
        flops=breakdown.flops,
        **per_device,
    )


class ActivationShardFactors(NamedTuple):
    """Per-strategy sharding divisors for the measured activation terms.

    Attributes:
        activation_divisor: Divisor for the forward-activation peak and the
            backward saved-tensor estimate. Greater than 1 for strategies
            that split activation memory across ranks: tensor parallelism
            (hidden-dimension split) and pipeline parallelism (per-stage
            layers).
        gradient_divisor: Divisor for the per-layer gradient bytes fed into
            the backward-pass simulation. Greater than 1 for every strategy
            that shards the ``gradients`` component (tensor/pipeline
            parallelism, ZeRO-2/3, both FSDP variants) and 1 otherwise
            (ZeRO-1, no strategy).
    """

    activation_divisor: int
    gradient_divisor: int


def activation_shard_factors(
    strategy: DistributedStrategy | str | None,
    world_size: int,
) -> ActivationShardFactors:
    """Return the per-rank sharding divisors for the measured activation terms.

    Activation memory is measured at runtime by the profiler — the activation
    tracker's forward peak, the backward saved-tensor estimate, and the
    backward-pass peak simulation — unlike the static component model in
    :func:`apply_sharding`. This helper returns the divisors the profiler
    applies to those measurements so the final report is per-device.

    Divisor selection mirrors the sharding sets in
    :data:`_SHARDED_COMPONENTS`:

    - Activation memory is split across ranks only for tensor parallelism and
      pipeline parallelism.
    - Gradient memory is split for every strategy that shards the
      ``gradients`` component, but not for ZeRO-1 or no strategy.

    Args:
        strategy: The distributed strategy (or its string name). ``None``
            means no strategy.
        world_size: Number of ranks.

    Returns:
        An :class:`ActivationShardFactors` with both divisors set to 1 when
        *strategy* is ``None`` or *world_size* is 1.
    """
    if strategy is None or world_size <= 1:
        return ActivationShardFactors(activation_divisor=1, gradient_divisor=1)
    parsed = strategy if isinstance(strategy, DistributedStrategy) else parse_distributed_strategy(strategy)
    activation_divisor = (
        world_size
        if parsed in (DistributedStrategy.TENSOR_PARALLELISM, DistributedStrategy.PIPELINE_PARALLELISM)
        else 1
    )
    gradient_divisor = world_size if "gradients" in _SHARDED_COMPONENTS[parsed] else 1
    return ActivationShardFactors(activation_divisor=activation_divisor, gradient_divisor=gradient_divisor)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Which MemoryBreakdown fields are divided by world_size for each strategy.
_SHARDED_COMPONENTS: dict[DistributedStrategy, set[str]] = {
    DistributedStrategy.NONE: set(),
    DistributedStrategy.DEEPSPEED_ZERO_1: {"optimizer_states", "optimizer_intermediates"},
    DistributedStrategy.DEEPSPEED_ZERO_2: {"gradients", "optimizer_states", "optimizer_intermediates"},
    DistributedStrategy.DEEPSPEED_ZERO_3: {"parameters", "gradients", "optimizer_states", "optimizer_intermediates"},
    DistributedStrategy.FSDP_FULL_SHARD: {"parameters", "gradients", "optimizer_states", "optimizer_intermediates"},
    DistributedStrategy.FSDP_SHARD_GRAD_OP: {"gradients", "optimizer_states", "optimizer_intermediates"},
    DistributedStrategy.TENSOR_PARALLELISM: {"parameters", "gradients", "optimizer_states", "optimizer_intermediates"},
    DistributedStrategy.PIPELINE_PARALLELISM: {
        "parameters",
        "gradients",
        "optimizer_states",
        "optimizer_intermediates",
    },
}


_DEEPSPEED_STRATEGIES: frozenset[DistributedStrategy] = frozenset(
    {
        DistributedStrategy.DEEPSPEED_ZERO_1,
        DistributedStrategy.DEEPSPEED_ZERO_2,
        DistributedStrategy.DEEPSPEED_ZERO_3,
    }
)

# Fixed 16 MiB communication buffer added per rank only for DeepSpeed
# strategies (see apply_sharding). FSDP's transient unsharded-parameter chunk
# is modeled separately via max_layer_parameter_bytes in apply_sharding.
_COMMUNICATION_BUFFER_BYTES: int = 16 * 1024 * 1024  # 16 MiB


def _shard_component(value: int, name: str, sharded: set[str], world_size: int) -> int:
    if name in sharded:
        return value // world_size
    # Master weights are fp32 copies maintained by the optimizer, so they are
    # sharded whenever optimizer states are sharded.
    if name == "master_weights" and "optimizer_states" in sharded:
        return value // world_size
    return value
