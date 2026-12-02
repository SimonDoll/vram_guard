"""Distributed-training memory sharding models for vram_guard.

Estimates per-device (per-rank) memory for common PyTorch distributed
strategies. All returned byte counts are per-GPU estimates unless otherwise
noted.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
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


SUPPORTED_DISTRIBUTED_STRATEGIES: tuple[str, ...] = tuple(m.value for m in DistributedStrategy)
"""Canonical string names accepted for the ``--distributed-strategy`` option."""


class UnsupportedDistributedStrategyError(ValueError):
    """Raised when a requested distributed strategy is not supported."""

    def __init__(self, strategy: str, supported: tuple[str, ...]) -> None:
        """Initialize the error for an unsupported strategy.

        Args:
            strategy: The unsupported strategy name that was requested.
            supported: The canonical names of the supported strategies,
                used to build the error message.
        """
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


@dataclass(frozen=True, slots=True)
class _ShardingPolicy:
    """Per-strategy sharding policy definition."""

    shard_parameters: bool = False
    shard_gradients: bool = False
    shard_optimizer: bool = False  # shards states, intermediates, and master_weights
    shard_activations: bool = False
    comm_buffer_bytes: int = 0
    transient_param_overhead: bool = False


_COMMUNICATION_BUFFER_BYTES: int = 16 * 1024 * 1024  # 16 MiB


_SHARDING_POLICIES: dict[DistributedStrategy, _ShardingPolicy] = {
    DistributedStrategy.NONE: _ShardingPolicy(),
    DistributedStrategy.DEEPSPEED_ZERO_1: _ShardingPolicy(
        shard_optimizer=True,
        comm_buffer_bytes=_COMMUNICATION_BUFFER_BYTES,
    ),
    DistributedStrategy.DEEPSPEED_ZERO_2: _ShardingPolicy(
        shard_gradients=True,
        shard_optimizer=True,
        comm_buffer_bytes=_COMMUNICATION_BUFFER_BYTES,
    ),
    DistributedStrategy.DEEPSPEED_ZERO_3: _ShardingPolicy(
        shard_parameters=True,
        shard_gradients=True,
        shard_optimizer=True,
        comm_buffer_bytes=_COMMUNICATION_BUFFER_BYTES,
    ),
    DistributedStrategy.FSDP_FULL_SHARD: _ShardingPolicy(
        shard_parameters=True,
        shard_gradients=True,
        shard_optimizer=True,
        transient_param_overhead=True,
    ),
    DistributedStrategy.FSDP_SHARD_GRAD_OP: _ShardingPolicy(
        shard_gradients=True,
        shard_optimizer=True,
    ),
    DistributedStrategy.TENSOR_PARALLELISM: _ShardingPolicy(
        shard_parameters=True,
        shard_gradients=True,
        shard_optimizer=True,
        shard_activations=True,
    ),
    DistributedStrategy.PIPELINE_PARALLELISM: _ShardingPolicy(
        shard_parameters=True,
        shard_gradients=True,
        shard_optimizer=True,
        shard_activations=True,
    ),
}


def apply_sharding(
    breakdown: MemoryBreakdown,
    strategy: DistributedStrategy | str,
    world_size: int,
    max_layer_parameter_bytes: int = 0,
) -> MemoryBreakdown:
    """Return a per-device :class:`MemoryBreakdown` after applying sharding.

    Divides the always-resident components (parameters, gradients, optimizer
    states, optimizer intermediates, master weights) by the world size
    according to the strategy's sharding policy, and adds the per-strategy
    communication buffer to the optimizer states. Strategies that shard
    parameters transiently (FSDP full shard) add the largest module's
    parameters (recursive over its subtree) back as the transient
    re-materialization overhead. Model buffers are per-rank and never sharded
    by any strategy.

    Args:
        breakdown: The unsharded (full-model) :class:`MemoryBreakdown`.
        strategy: A :class:`DistributedStrategy` or its canonical string
            name (e.g., ``"deepspeed_zero_3"``).
        world_size: Number of data-parallel ranks. A world size of ``1``
            (or a no-op strategy) returns *breakdown* unchanged.
        max_layer_parameter_bytes: Size in bytes of the largest module's
            parameters (recursive over its subtree), used when the strategy
            shards parameters transiently (FSDP full shard).

    Returns:
        A new :class:`MemoryBreakdown` with per-device byte counts and the
        world size set.

    Raises:
        ValueError: If *world_size* is less than 1.
    """
    parsed = strategy if isinstance(strategy, DistributedStrategy) else parse_distributed_strategy(strategy)
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if parsed == DistributedStrategy.NONE or world_size == 1:
        return breakdown

    policy = _SHARDING_POLICIES[parsed]
    div = world_size

    params = (breakdown.parameters // div) if policy.shard_parameters else breakdown.parameters
    if policy.transient_param_overhead:
        params += max_layer_parameter_bytes

    grads = (breakdown.gradients // div) if policy.shard_gradients else breakdown.gradients
    opt_states = (breakdown.optimizer_states // div) if policy.shard_optimizer else breakdown.optimizer_states
    opt_states += policy.comm_buffer_bytes
    opt_inter = (
        (breakdown.optimizer_intermediates // div) if policy.shard_optimizer else breakdown.optimizer_intermediates
    )
    master_weights = (breakdown.master_weights // div) if policy.shard_optimizer else breakdown.master_weights

    return dataclasses.replace(
        breakdown,
        world_size=world_size,
        parameters=params,
        gradients=grads,
        optimizer_states=opt_states,
        optimizer_intermediates=opt_inter,
        master_weights=master_weights,
        flops=breakdown.flops,
    )


class ActivationShardFactors(NamedTuple):
    """Per-strategy sharding divisors for the measured activation terms."""

    activation_divisor: int
    gradient_divisor: int


def activation_shard_factors(
    strategy: DistributedStrategy | str | None,
    world_size: int,
) -> ActivationShardFactors:
    """Return the per-rank sharding divisors for the measured activation terms.

    Args:
        strategy: A :class:`DistributedStrategy`, its canonical string name,
            or ``None`` for no strategy.
        world_size: Number of data-parallel ranks.

    Returns:
        An :class:`ActivationShardFactors` with divisors for the measured
        activations and per-layer gradients: the world size for terms the
        strategy shards, ``1`` otherwise (and always ``1`` when no strategy
        is set or the world size is 1).

    Raises:
        ValueError: If *world_size* is less than 1.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if strategy is None or world_size == 1:
        return ActivationShardFactors(activation_divisor=1, gradient_divisor=1)
    parsed = strategy if isinstance(strategy, DistributedStrategy) else parse_distributed_strategy(strategy)
    policy = _SHARDING_POLICIES[parsed]
    return ActivationShardFactors(
        activation_divisor=world_size if policy.shard_activations else 1,
        gradient_divisor=world_size if policy.shard_gradients else 1,
    )
