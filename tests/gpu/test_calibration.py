"""GPU calibration tests for ``vguard calibrate``.

This directory is deliberately OUTSIDE the CI-collected test directories
(ci.yml runs explicit dirs: tests/unit, tests/integration, tests/cli), so the
GPU tests here never run in CI. The ``gpu`` marker plus the ``skipif`` guard
are belt-and-braces for any future runner that collects the whole tree: on a
GPU-less machine these tests report as skipped, never as failed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from pytest_console_scripts import ScriptRunner

_FACTORY = "tests._fixtures:build_simple_model"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
class TestCalibrateOnGpu:
    """Real-GPU calibration runs (skipped when ``torch.cuda`` is unavailable)."""

    def test_calibrate_writes_json_with_measured_estimated_ratio(
        self, script_runner: ScriptRunner, tmp_path: Path
    ) -> None:
        out_file = tmp_path / "calib.json"
        result = script_runner.run(
            ["vguard", "calibrate", "--factory", _FACTORY, "--shape", "2,10", "--output", str(out_file)]
        )
        assert result.returncode == 0, result.stderr  # type: ignore[union-attr]
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert "device" in data
        assert "measured" in data
        assert "estimated" in data
        assert "ratio" in data

    def test_calibrate_stdout_is_valid_json_with_positive_peaks(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(["vguard", "calibrate", "--factory", _FACTORY, "--shape", "2,10"])
        assert result.returncode == 0, result.stderr  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert data["measured"]["peak_allocated"] > 0
        assert data["measured"]["peak_reserved"] > 0
        assert data["estimated"]["peak_estimate"] > 0

    def test_calibrate_reports_device_name(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(["vguard", "calibrate", "--factory", _FACTORY, "--shape", "2,10"])
        assert result.returncode == 0, result.stderr  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert data["device"] == torch.cuda.get_device_name(0)


class TestCalibrateWithoutGpu:
    """CPU-only behavior: a clear error, never an AttributeError crash."""

    def test_calibrate_errors_cleanly_without_gpu(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(["vguard", "calibrate", "--factory", _FACTORY, "--shape", "2,10"])
        if torch.cuda.is_available():
            assert result.returncode == 0, result.stderr  # type: ignore[union-attr]
        else:
            assert result.returncode == 1
            assert "GPU" in result.stderr  # type: ignore[union-attr]
