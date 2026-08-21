"""Unit tests for :mod:`vram_guard.core.config` and :class:`ProfileConfig`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vram_guard._types import MemoryBreakdown, ProfileConfig
from vram_guard.capture import save_sample_input
from vram_guard.core.config import (
    validate_backward_mode,
    validate_no_flash_attn,
    validate_platform_overhead,
)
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


def test_profile_config_backward_mode_defaults_to_meta() -> None:
    config = ProfileConfig(model_factory="tests._fixtures:build_simple_model")
    assert config.backward_mode == "meta"


def test_memory_breakdown_backward_defaults() -> None:
    breakdown = MemoryBreakdown()
    assert breakdown.activations_backward == 0
    assert breakdown.activations_backward_pct is None


def test_memory_breakdown_total_includes_backward() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        activations_forward=200,
        activations_backward=50,
    )
    assert breakdown.total == 350


def test_validate_backward_mode_normalizes_case() -> None:
    assert validate_backward_mode("META") == "meta"
    assert validate_backward_mode("CPU") == "cpu"


def test_validate_backward_mode_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported backward_mode"):
        validate_backward_mode("quantum")
    with pytest.raises(ValueError, match="Unsupported backward_mode"):
        validate_backward_mode("none")


def test_profile_config_no_flash_attn_defaults_to_false() -> None:
    config = ProfileConfig(model_factory="tests._fixtures:build_simple_model")
    assert config.no_flash_attn is False


def test_validate_no_flash_attn_accepts_meta() -> None:
    # The flag is meaningful with backward_mode="meta" (the kernel decision is
    # assumed there), so both flag states must pass.
    validate_no_flash_attn(False, "meta")
    validate_no_flash_attn(True, "meta")


def test_validate_no_flash_attn_rejects_cpu_combination() -> None:
    # With backward_mode="cpu" real kernels decide what is saved, so the flag
    # would be silently ignored — the combination must raise, never no-op.
    validate_no_flash_attn(False, "cpu")
    with pytest.raises(ValueError, match="no_flash_attn=True requires backward_mode='meta'"):
        validate_no_flash_attn(True, "cpu")


def test_profile_config_platform_overhead_defaults_to_256_mib() -> None:
    # The default padding covers the measured ROCm hipBLASLt workspace
    # (~158-215 MiB) observed in the demo steady-state base.
    config = ProfileConfig(model_factory="tests._fixtures:build_simple_model")
    assert config.platform_overhead_bytes == 256 * 1024**2


def test_memory_breakdown_platform_overhead_defaults_to_zero() -> None:
    # MemoryBreakdown constructed directly (tests, callers) gets no padding
    # unless the profiler wires it in — the field is additive.
    breakdown = MemoryBreakdown()
    assert breakdown.platform_overhead == 0


def test_validate_platform_overhead_accepts_non_negative() -> None:
    # Zero disables the padding explicitly; the default and larger values pass.
    validate_platform_overhead(0)
    validate_platform_overhead(256 * 1024**2)


def test_validate_platform_overhead_rejects_negative() -> None:
    with pytest.raises(ValueError, match="platform_overhead_bytes must be >= 0"):
        validate_platform_overhead(-1)
