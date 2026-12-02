"""Unit tests for vram_guard.core.distributed sharding models."""

from __future__ import annotations

import pytest
import torch.nn as nn

from vram_guard._types import MemoryBreakdown
from vram_guard.core.devices import init_meta_weights
from vram_guard.core.distributed import (
    SUPPORTED_DISTRIBUTED_STRATEGIES,
    ActivationShardFactors,
    DistributedStrategy,
    UnsupportedDistributedStrategyError,
    activation_shard_factors,
    apply_sharding,
    parse_distributed_strategy,
)
from vram_guard.core.engine import memory_breakdown

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["none", "None", "NONE", "deepspeed_zero_3", "fsdp-full-shard"])
def test_parse_distributed_strategy_valid(raw: str) -> None:
    strategy = parse_distributed_strategy(raw)
    assert isinstance(strategy, DistributedStrategy)
    assert strategy in SUPPORTED_DISTRIBUTED_STRATEGIES


def test_parse_distributed_strategy_none_maps_to_none() -> None:
    assert parse_distributed_strategy(None) == DistributedStrategy.NONE


def test_parse_distributed_strategy_invalid_raises() -> None:
    with pytest.raises(UnsupportedDistributedStrategyError, match="Unsupported distributed strategy"):
        parse_distributed_strategy("megatron")


# ---------------------------------------------------------------------------
# Sharding
# ---------------------------------------------------------------------------


def _simple_breakdown() -> MemoryBreakdown:
    """Return a 1000/800/600/200/0 breakdown with no FLOPs."""
    return MemoryBreakdown(
        parameters=1000,
        gradients=800,
        optimizer_states=600,
        activations_forward=200,
        master_weights=0,
    )


def test_apply_sharding_none_unchanged() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.NONE, world_size=4)
    assert result == bd


def test_apply_sharding_zero_1_shards_only_optimizer_states() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.DEEPSPEED_ZERO_1, world_size=4)
    assert result.parameters == 1000
    assert result.gradients == 800
    assert result.optimizer_states == 600 // 4 + 16 * 1024 * 1024
    assert result.activations_forward == 200
    assert result.world_size == 4


def test_apply_sharding_zero_2_shards_gradients_and_optimizer_states() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.DEEPSPEED_ZERO_2, world_size=4)
    assert result.parameters == 1000
    assert result.gradients == 800 // 4
    assert result.optimizer_states == 600 // 4 + 16 * 1024 * 1024


def test_apply_sharding_zero_3_shards_all_trainable_states() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.DEEPSPEED_ZERO_3, world_size=4)
    assert result.parameters == 1000 // 4
    assert result.gradients == 800 // 4
    assert result.optimizer_states == 600 // 4 + 16 * 1024 * 1024


def test_apply_sharding_master_weights_follow_optimizer_state_sharding() -> None:
    bd = MemoryBreakdown(
        parameters=1000,
        gradients=800,
        optimizer_states=600,
        activations_forward=200,
        master_weights=400,
    )
    result = apply_sharding(bd, DistributedStrategy.DEEPSPEED_ZERO_2, world_size=4)
    # master_weights are sharded whenever optimizer_states are sharded.
    assert result.master_weights == 400 // 4


def test_apply_sharding_activations_not_sharded() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.DEEPSPEED_ZERO_3, world_size=4)
    assert result.activations_forward == 200


def test_apply_sharding_fsdp_full_shard_adds_transient_overhead() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.FSDP_FULL_SHARD, world_size=4, max_layer_parameter_bytes=300)
    assert result.parameters == 1000 // 4 + 300
    assert result.gradients == 800 // 4
    assert result.optimizer_states == 600 // 4


def test_apply_sharding_buffers_never_sharded() -> None:
    bd = MemoryBreakdown(
        parameters=1000,
        buffers=40,
        gradients=800,
        optimizer_states=600,
        activations_forward=200,
    )
    result = apply_sharding(bd, DistributedStrategy.FSDP_FULL_SHARD, world_size=4, max_layer_parameter_bytes=300)
    assert result.buffers == 40  # buffers are per-rank, never sharded


def test_apply_sharding_fsdp_shard_grad_op_parameters_replicated() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.FSDP_SHARD_GRAD_OP, world_size=4)
    assert result.parameters == 1000  # replicated
    assert result.gradients == 800 // 4
    assert result.optimizer_states == 600 // 4


def test_apply_sharding_fsdp_full_shard_between_total_and_total_over_world_size() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.FSDP_FULL_SHARD, world_size=4, max_layer_parameter_bytes=300)
    total = bd.parameters + bd.gradients + bd.optimizer_states + bd.activations_forward
    per_device = result.parameters + result.gradients + result.optimizer_states + result.activations_forward
    assert total // 4 < per_device < total


def test_apply_sharding_world_size_one_returns_unchanged() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.DEEPSPEED_ZERO_3, world_size=1)
    assert result == bd


def test_apply_sharding_invalid_world_size_raises() -> None:
    with pytest.raises(ValueError, match="world_size must be >= 1"):
        apply_sharding(_simple_breakdown(), DistributedStrategy.DEEPSPEED_ZERO_3, world_size=0)


def test_apply_sharding_unsupported_strategy_raises() -> None:
    with pytest.raises(UnsupportedDistributedStrategyError):
        apply_sharding(_simple_breakdown(), "unsupported", world_size=4)


# ---------------------------------------------------------------------------
# Cluster total
# ---------------------------------------------------------------------------


def test_cluster_total_multiplies_per_device_total() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.DEEPSPEED_ZERO_3, world_size=4)
    assert result.cluster_total == result.total * 4


# ---------------------------------------------------------------------------
# Engine integration
# ---------------------------------------------------------------------------


def test_memory_breakdown_zero_3_parameter_memory_scaled() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    # Total params: 220 floats * 4 = 880 bytes.
    bd = memory_breakdown(model, distributed_strategy="deepspeed_zero_3", world_size=4)
    assert bd.parameters == 880 // 4
    assert bd.gradients == 880 // 4
    assert bd.optimizer_states >= 1760 // 4  # sharded (plus communication buffer)
    assert bd.world_size == 4


def test_memory_breakdown_none_strategy_ignores_world_size() -> None:
    with init_meta_weights():
        model = nn.Linear(10, 20)
    bd = memory_breakdown(model, distributed_strategy="none", world_size=4)
    assert bd.parameters == 880
    assert bd.world_size == 1


def test_memory_breakdown_fsdp_full_shard_uses_wrapping_unit() -> None:
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.Sequential(nn.Linear(20, 100), nn.Linear(100, 100)),
        nn.Linear(100, 10),
    )
    total_elems = 220 + 2100 + 10100 + 1010  # 13430
    bd = memory_breakdown(model, distributed_strategy="fsdp_full_shard", world_size=2)
    # params sharded (13430*4 // 2) + largest non-root wrapping unit (48800)
    assert bd.parameters == (total_elems * 4) // 2 + 48800


def test_memory_breakdown_fsdp_deep_model_wrap_unit_is_single_block() -> None:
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

    # Same structure as the test_engine deep-model test: embed 110 + 3 blocks
    # (540 each) + head 110 = 1840 elems. The wrap unit is one block
    # (2160 B), not all 3 sibling blocks (6480 B).
    model = DeepModel(num_blocks=3)
    total_elems = 110 + 3 * 540 + 110  # 1840
    bd = memory_breakdown(model, distributed_strategy="fsdp_full_shard", world_size=2)
    assert bd.parameters == (total_elems * 4) // 2 + 2160  # 3680 + 2160 = 5840


def test_apply_sharding_tensor_parallelism() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.TENSOR_PARALLELISM, world_size=4)
    assert result.parameters == 1000 // 4
    assert result.gradients == 800 // 4
    assert result.optimizer_states == 600 // 4
    # Activations are runtime measurements, sharded by the profiler via
    # activation_shard_factors, never inside apply_sharding.
    assert result.activations_forward == 200


def test_apply_sharding_pipeline_parallelism() -> None:
    bd = _simple_breakdown()
    result = apply_sharding(bd, DistributedStrategy.PIPELINE_PARALLELISM, world_size=4)
    assert result.parameters == 1000 // 4
    assert result.gradients == 800 // 4
    assert result.optimizer_states == 600 // 4
    assert result.activations_forward == 200


# ---------------------------------------------------------------------------
# Activation shard factors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("strategy", "activation_divisor", "gradient_divisor"),
    [
        (DistributedStrategy.NONE, 1, 1),
        (DistributedStrategy.DEEPSPEED_ZERO_1, 1, 1),
        (DistributedStrategy.DEEPSPEED_ZERO_2, 1, 4),
        (DistributedStrategy.DEEPSPEED_ZERO_3, 1, 4),
        (DistributedStrategy.FSDP_FULL_SHARD, 1, 4),
        (DistributedStrategy.FSDP_SHARD_GRAD_OP, 1, 4),
        (DistributedStrategy.TENSOR_PARALLELISM, 4, 4),
        (DistributedStrategy.PIPELINE_PARALLELISM, 4, 4),
    ],
)
def test_activation_shard_factors_per_strategy(
    strategy: DistributedStrategy, activation_divisor: int, gradient_divisor: int
) -> None:
    factors = activation_shard_factors(strategy, world_size=4)
    assert factors.activation_divisor == activation_divisor
    assert factors.gradient_divisor == gradient_divisor


def test_activation_shard_factors_accepts_string_names() -> None:
    factors = ActivationShardFactors(activation_divisor=4, gradient_divisor=4)
    assert activation_shard_factors("tp", 4) == factors
    assert activation_shard_factors("deepspeed_zero_3", 4) == ActivationShardFactors(1, 4)


def test_activation_shard_factors_none_or_single_rank_are_identity() -> None:
    assert activation_shard_factors(None, 4) == ActivationShardFactors(1, 1)
    assert activation_shard_factors("deepspeed_zero_3", 1) == ActivationShardFactors(1, 1)


def test_supported_distributed_strategies_are_plain_strings() -> None:
    assert SUPPORTED_DISTRIBUTED_STRATEGIES == tuple(m.value for m in DistributedStrategy)
    assert all(type(s) is str and not isinstance(s, DistributedStrategy) for s in SUPPORTED_DISTRIBUTED_STRATEGIES)


@pytest.mark.parametrize("bad_world_size", [0, -1])
@pytest.mark.parametrize("strategy", [None, DistributedStrategy.DEEPSPEED_ZERO_3])
def test_activation_shard_factors_invalid_world_size_raises(
    bad_world_size: int, strategy: DistributedStrategy | None
) -> None:
    with pytest.raises(ValueError, match="world_size must be >= 1"):
        activation_shard_factors(strategy, bad_world_size)
