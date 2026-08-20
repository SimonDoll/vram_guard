"""Tests for ``vguard profile --profile-config`` YAML config loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from pytest_console_scripts import ScriptRunner

from vram_guard._types import ProfileConfig
from vram_guard.capture import save_sample_input
from vram_guard.core.config_loader import load_profile_config

_FIXTURES_DIR = Path(__file__).resolve().parent.parent / "_fixtures"
_PROFILE_SCHEMA_YAML = _FIXTURES_DIR / "profile_schema.yaml"
_PROFILE_INTERP_YAML = _FIXTURES_DIR / "profile_with_interpolation.yaml"
_BATCH_JSON = _FIXTURES_DIR / "batch.json"
_FACTORY = "tests._fixtures:build_simple_model"


def _write_per_layer_yaml(tmp_path: Path, per_layer: bool) -> Path:
    """Write a minimal profile YAML with the given ``per_layer`` value."""
    yaml_path = tmp_path / f"per_layer_{per_layer}.yaml"
    yaml_path.write_text(
        "model_factory: tests._fixtures:build_simple_model\n"
        "batch_schema:\n"
        "  shape: [2, 10]\n"
        "  dtype: torch.float32\n"
        "input_mode: schema\n"
        "input_path: tests/_fixtures/batch.json\n"
        "optimizer: adamw\n"
        "output_format: markdown\n"
        f"per_layer: {str(per_layer).lower()}\n",
        encoding="utf-8",
    )
    return yaml_path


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

    @pytest.mark.parametrize("per_layer", [True, False])
    def test_per_layer_yaml_round_trip(self, tmp_path: Path, per_layer: bool) -> None:
        """A YAML config round-trips ``per_layer`` into ``ProfileConfig.per_layer``."""
        yaml_path = _write_per_layer_yaml(tmp_path, per_layer=per_layer)

        config = load_profile_config(yaml_path)

        assert isinstance(config, ProfileConfig)
        assert config.per_layer is per_layer

    @pytest.mark.parametrize("with_flag", [True, False], ids=["with_flag", "without_flag"])
    def test_per_layer_cli_flag_emits_breakdown_section(
        self, script_runner: ScriptRunner, tmp_path: Path, with_flag: bool
    ) -> None:
        """``--per-layer`` (or its absence) controls the per-layer section in output."""
        yaml_path = _write_per_layer_yaml(tmp_path, per_layer=False)
        args = ["vguard", "profile", "--profile-config", str(yaml_path)]
        if with_flag:
            args.append("--per-layer")
        result = script_runner.run(args)
        assert result.returncode == 0, result.stderr  # type: ignore[union-attr]
        assert ("Per-layer activation breakdown" in result.stdout) is with_flag  # type: ignore[union-attr]
