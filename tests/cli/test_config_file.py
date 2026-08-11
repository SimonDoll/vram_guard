"""Tests for ``vguard profile --profile-config`` YAML config loading."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from pytest_console_scripts import ScriptRunner

from vram_guard.capture import save_sample_input

_FIXTURES_DIR = Path(__file__).resolve().parent.parent / "_fixtures"
_PROFILE_SCHEMA_YAML = _FIXTURES_DIR / "profile_schema.yaml"
_PROFILE_INTERP_YAML = _FIXTURES_DIR / "profile_with_interpolation.yaml"
_BATCH_JSON = _FIXTURES_DIR / "batch.json"
_FACTORY = "tests._fixtures:build_simple_model"


class TestProfileConfigFile:
    def test_profile_with_yaml_config_schema_mode(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(["vguard", "profile", "--profile-config", str(_PROFILE_SCHEMA_YAML)])
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "Parameters" in result.stdout  # type: ignore[union-attr]
        assert "Total" in result.stdout  # type: ignore[union-attr]

    def test_cli_flags_override_config_file(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(
            [
                "vguard",
                "profile",
                "--profile-config",
                str(_PROFILE_SCHEMA_YAML),
                "--optimizer",
                "sgd",
                "--format",
                "json",
            ]
        )
        assert result.returncode == 0  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]

        sgd_result = script_runner.run(
            [
                "vguard",
                "profile",
                "--factory",
                _FACTORY,
                "--input",
                str(_BATCH_JSON),
                "--optimizer",
                "sgd",
                "--format",
                "json",
            ]
        )
        assert sgd_result.returncode == 0  # type: ignore[union-attr]
        sgd_data = json.loads(sgd_result.stdout)  # type: ignore[union-attr]

        assert data["breakdown"]["optimizer_states"] == sgd_data["breakdown"]["optimizer_states"]

    def test_hydra_interpolation_resolves(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        sample_path = tmp_path / "sgd.pkl"
        save_sample_input(torch.randn(2, 10), sample_path)

        result = script_runner.run(
            ["vguard", "profile", "--profile-config", str(_PROFILE_INTERP_YAML)],
            cwd=str(tmp_path),
        )
        assert result.returncode == 0, result.stderr  # type: ignore[union-attr]
        assert "Parameters" in result.stdout  # type: ignore[union-attr]
        assert "Total" in result.stdout  # type: ignore[union-attr]
