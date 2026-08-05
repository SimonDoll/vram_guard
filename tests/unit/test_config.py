"""Unit tests for :mod:`vram_guard.core.config` and :class:`ProfileConfig`."""

from __future__ import annotations

from pathlib import Path

import torch

from vram_guard._types import ProfileConfig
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
