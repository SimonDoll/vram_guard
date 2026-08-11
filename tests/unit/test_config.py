"""Unit tests for :mod:`vram_guard.core.config` and :class:`ProfileConfig`."""

from __future__ import annotations

from pathlib import Path

import torch

from vram_guard._types import MemoryBreakdown, ProfileConfig
from vram_guard.capture import save_sample_input
from vram_guard.core.profiler import profile


def test_profile_config_sample_mode(tmp_path: Path) -> None:
    sample_path = tmp_path / "sample.pkl"
    save_sample_input(torch.randn(2, 10), sample_path)
    config = ProfileConfig(
        model_factory="tests._fixtures:build_simple_model",
        input_mode="sample",
        input_path=sample_path,
        optimizer="adamw",
        output_format="markdown",
    )
    report = profile(config)
    assert report.breakdown.total > 0
    assert report.formatted_output is not None


def test_profile_config_backward_mode_defaults_to_none() -> None:
    config = ProfileConfig(model_factory="tests._fixtures:build_simple_model")
    assert config.backward_mode == "none"


def test_profile_config_backward_mode_can_be_set() -> None:
    config = ProfileConfig(
        model_factory="tests._fixtures:build_simple_model",
        backward_mode="meta",
    )
    assert config.backward_mode == "meta"


def test_memory_breakdown_backward_defaults() -> None:
    breakdown = MemoryBreakdown()
    assert breakdown.activations_backward == 0
    assert breakdown.activations_backward_pct is None


def test_memory_breakdown_total_includes_backward() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        activations=200,
        activations_backward=50,
    )
    assert breakdown.total == 350
