"""Unit tests for :mod:`vram_guard.core.dag` — torch.fx consumer graph."""

from __future__ import annotations

import torch
import torch.nn as nn

from tests._fixtures import build_multi_head_attention_model, build_multi_output_model
from vram_guard.core.dag import build_consumer_graph

# ------------------------------------------------------------------
#  Fixtures — models for tracing
# ------------------------------------------------------------------


class _DynamicControlFlowModel(nn.Module):
    """Model with a Python if in forward — breaks torch.fx symbolic_trace."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > 1:
            return self.linear(x)
        return x


# ------------------------------------------------------------------
#  Tests — happy path: Sequential tracing
# ------------------------------------------------------------------


def test_build_consumer_graph_sequential_returns_dict() -> None:
    """build_consumer_graph on a Sequential model returns a dict."""
    model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
    result = build_consumer_graph(model)
    assert result is not None
    assert isinstance(result, dict)


def test_build_consumer_graph_sequential_counts_correctly() -> None:
    """Sequential(Linear, ReLU, Linear) — each intermediate consumed once."""
    model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
    result = build_consumer_graph(model)
    assert result is not None
    # "0" (Linear) output consumed by "1" (ReLU): count 1
    assert result["0"] == 1
    # "1" (ReLU) output consumed by "2" (Linear): count 1
    assert result["1"] == 1
    # "2" (Linear) output is the model output — 0 consumers
    assert result["2"] == 0


# ------------------------------------------------------------------
#  Tests — failure path: dynamic control flow
# ------------------------------------------------------------------


def test_build_consumer_graph_dynamic_control_flow_returns_none() -> None:
    """Model with if in forward returns None (tracing failure)."""
    model = _DynamicControlFlowModel()
    result = build_consumer_graph(model)
    assert result is None


# ------------------------------------------------------------------
#  Tests — edge cases
# ------------------------------------------------------------------


def test_build_consumer_graph_single_module_in_sequential() -> None:
    """Single module inside Sequential: output has 0 consumers."""
    model = nn.Sequential(nn.Linear(10, 5))
    result = build_consumer_graph(model)
    assert result is not None
    assert result["0"] == 0


def test_build_consumer_graph_deep_sequential() -> None:
    """4-layer Sequential: each intermediate consumed exactly once."""
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 10),
        nn.ReLU(),
    )
    result = build_consumer_graph(model)
    assert result is not None
    assert result["0"] == 1  # Linear(10,20) -> ReLU
    assert result["1"] == 1  # ReLU -> Linear(20,10)
    assert result["2"] == 1  # Linear(20,10) -> ReLU
    assert result["3"] == 0  # ReLU (terminal)


# ------------------------------------------------------------------
#  Tests — fan-out topology
# ------------------------------------------------------------------


class _FanOutModel(nn.Module):
    """Shared linear feeds two independent branches (tuple output)."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(10, 20)
        self.branch_a = nn.Linear(20, 5)
        self.branch_b = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.branch_a(h), self.branch_b(h)


def test_build_consumer_graph_fan_out_counts_correctly() -> None:
    """Fan-out: shared output consumed by two branches (count = 2)."""
    model = _FanOutModel()
    result = build_consumer_graph(model)
    assert result is not None
    assert result["shared"] == 2  # consumed by branch_a and branch_b
    assert result["branch_a"] == 0  # terminal (tuple element)
    assert result["branch_b"] == 0  # terminal (tuple element)


# ------------------------------------------------------------------
#  Tests — mixed module + non-module consumers
# ------------------------------------------------------------------


class _MixedConsumerModel(nn.Module):
    """Module output consumed by both a module and a non-module node."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(10, 10)
        self.head = nn.Linear(10, 5)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        y = self.relu(self.head(h))
        return y + h.sum(dim=1, keepdim=True)


def test_build_consumer_graph_mixed_module_and_function_consumers() -> None:
    """Mixed consumers are counted one higher than their module consumers.

    ``embed``'s output feeds ``head`` (call_module) and ``sum``
    (call_method), so its count must be 3 — one per consumer plus one extra
    so the tracker's refcount never reaches zero at ``head``'s post-hook
    while the non-module consumer still needs the tensor.  ``relu``'s
    output is consumed only by the add (non-module), so it keeps its plain
    count.
    """
    model = _MixedConsumerModel()
    result = build_consumer_graph(model)
    assert result is not None
    assert result["embed"] == 3  # head + sum + mixed-consumer retention
    assert result["head"] == 1  # consumed by relu
    assert result["relu"] == 1  # consumed by the add call_function only


# ------------------------------------------------------------------
#  Tests — shape-introspection ops do not inflate consumer counts
# ------------------------------------------------------------------


class _MetadataIntrospectionModel(nn.Module):
    """Model whose forward reads tensor metadata on a module output."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(10, 10)
        self.head = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.embed(x)
        b = x.size(0)
        s = x.shape[1]
        return self.head(x), b, s


class _MetadataFreeModel(nn.Module):
    """Metadata-free equivalent of :class:`_MetadataIntrospectionModel`."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(10, 10)
        self.head = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        return self.head(x)


def test_metadata_introspection_does_not_inflate_consumer_counts() -> None:
    """x.size(0) / x.shape yield the same counts as the metadata-free model."""
    with_meta = build_consumer_graph(_MetadataIntrospectionModel())
    without_meta = build_consumer_graph(_MetadataFreeModel())
    assert with_meta is not None
    assert without_meta is not None
    assert with_meta == without_meta
    assert with_meta == {"embed": 1, "head": 0}


def test_attention_fixture_counts_survive_shape_unpacking() -> None:
    """Attention counts stay exact even though forward shape-unpacks q.shape."""
    graph = build_consumer_graph(build_multi_head_attention_model())
    assert graph is not None
    assert graph == {
        "embed": 3,
        "q_proj": 1,
        "k_proj": 1,
        "v_proj": 1,
        "out_proj": 0,
    }


# ------------------------------------------------------------------
#  Tests — per-output-position counts for tuple-output leaf modules
# ------------------------------------------------------------------


def test_build_consumer_graph_tuple_output_per_position_counts() -> None:
    """Multi-output module: per-position counts, not one per-module count.

    The tuple-output leaf opts in via ``_vram_guard_tuple_outputs``; the
    consumer graph must report ``(2, 1)`` — element ``a`` consumed twice,
    element ``b`` once — instead of a single module-wide count.
    """
    graph = build_consumer_graph(build_multi_output_model())
    assert graph is not None
    assert graph["proj"] == (2, 1)  # a -> a1+a2, b -> b1
    assert graph["a1"] == 0
    assert graph["a2"] == 0
    assert graph["b1"] == 0
