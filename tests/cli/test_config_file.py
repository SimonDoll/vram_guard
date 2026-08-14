"""Tests for ``vguard profile --profile-config`` YAML config loading."""

from __future__ import annotations

import json
from pathlib import Path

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

    def test_per_layer_yaml_round_trip(self, tmp_path: Path) -> None:
        """A YAML config with ``per_layer: true`` loads into ``ProfileConfig.per_layer is True``."""
        yaml_path = _write_per_layer_yaml(tmp_path, per_layer=True)

        config = load_profile_config(yaml_path)

        assert isinstance(config, ProfileConfig)
        assert config.per_layer is True

    def test_per_layer_yaml_round_trip_false_default(self, tmp_path: Path) -> None:
        """``per_layer: false`` in YAML (or absent) leaves ``per_layer is False``."""
        yaml_path = _write_per_layer_yaml(tmp_path, per_layer=False)

        config = load_profile_config(yaml_path)

        assert config.per_layer is False

    def test_per_layer_cli_flag_emits_breakdown_section(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        """``--per-layer`` overrides the YAML value via cli_overrides and emits the section."""
        yaml_path = _write_per_layer_yaml(tmp_path, per_layer=False)

        result = script_runner.run(["vguard", "profile", "--profile-config", str(yaml_path), "--per-layer"])

        assert result.returncode == 0, result.stderr  # type: ignore[union-attr]
        assert "Per-layer activation breakdown" in result.stdout  # type: ignore[union-attr]
        assert "| Module | Bytes |" in result.stdout  # type: ignore[union-attr]

    def test_per_layer_disabled_by_default(self, script_runner: ScriptRunner) -> None:
        """Without ``--per-layer`` no per-layer section appears in the output."""
        result = script_runner.run(["vguard", "profile", "--profile-config", str(_PROFILE_SCHEMA_YAML)])

        assert result.returncode == 0, result.stderr  # type: ignore[union-attr]
        assert "Per-layer activation breakdown" not in result.stdout  # type: ignore[union-attr]
