"""Unit tests for :mod:`vram_guard.core.dag` — torch.fx consumer graph."""

from __future__ import annotations

import torch
import torch.nn as nn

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


def test_build_consumer_graph_two_layer_sequential() -> None:
    """Sequential(Linear, ReLU) — Linear consumed once, ReLU is terminal."""
    model = nn.Sequential(nn.Linear(10, 20), nn.ReLU())
    result = build_consumer_graph(model)
    assert result is not None
    assert result["0"] == 1
    assert result["1"] == 0


# ------------------------------------------------------------------
#  Tests — failure path: dynamic control flow
# ------------------------------------------------------------------


def test_build_consumer_graph_dynamic_control_flow_returns_none() -> None:
    """Model with if in forward returns None (tracing failure)."""
    model = _DynamicControlFlowModel()
    result = build_consumer_graph(model)
    assert result is None


def test_build_consumer_graph_returns_none_no_exception() -> None:
    """Tracing failure returns None without raising any exception."""
    model = _DynamicControlFlowModel()
    # Must not raise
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
