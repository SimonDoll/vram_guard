"""CLI tests for ``vguard profile``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from pytest import MonkeyPatch
from pytest_console_scripts import ScriptRunner

from vram_guard.capture import save_sample_input

_FIXTURES_DIR = Path(__file__).resolve().parent.parent
_BATCH_JSON = _FIXTURES_DIR / "_fixtures" / "batch.json"
_FACTORY = "tests._fixtures:build_simple_model"


def _run_profile(
    script_runner: ScriptRunner,
    mode: str | None = "schema",
    input_path: Path | None = None,
    *extra_args: str,
) -> object:
    args = ["vguard", "profile", "--factory", _FACTORY]
    if mode is not None:
        args.extend(["--mode", mode])
    args.extend(["--input", str(input_path or _BATCH_JSON)])
    args.extend(extra_args)
    return script_runner.run(args)


class TestProfileMarkdown:
    def test_exit_code_zero(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON)
        assert result.returncode == 0  # type: ignore[union-attr]

    def test_stdout_contains_markdown_table(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON)
        assert "Parameters" in result.stdout  # type: ignore[union-attr]
        assert "Total" in result.stdout  # type: ignore[union-attr]
        assert "|" in result.stdout  # type: ignore[union-attr]

    def test_default_mode_is_schema(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, None, _BATCH_JSON)
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "Parameters" in result.stdout  # type: ignore[union-attr]


class TestProfileJson:
    def test_exit_code_zero(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        assert result.returncode == 0  # type: ignore[union-attr]

    def test_valid_json_with_breakdown(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert "breakdown" in data
        breakdown = data["breakdown"]
        for key in ("parameters", "gradients", "optimizer_states", "activations_forward", "total"):
            assert key in breakdown

    def test_json_contains_flops_or_note(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        breakdown = data["breakdown"]
        if "flops" not in breakdown:
            assert data["notes"]


class TestProfileOutputFile:
    def test_output_written_to_file(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        out_file = tmp_path / "report.md"
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--output", str(out_file))
        assert result.returncode == 0  # type: ignore[union-attr]
        assert out_file.exists()
        content = out_file.read_text()
        assert "Parameters" in content
        assert "Total" in content


class TestProfileSampleMode:
    def test_sample_mode_exit_code_zero(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        sample_path = tmp_path / "sample.pkl"
        save_sample_input(torch.randn(2, 10), sample_path)
        result = _run_profile(script_runner, mode="sample", input_path=sample_path)
        assert result.returncode == 0  # type: ignore[union-attr]

    def test_sample_mode_stdout_contains_markdown(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        sample_path = tmp_path / "sample.pkl"
        save_sample_input(torch.randn(2, 10), sample_path)
        result = _run_profile(script_runner, mode="sample", input_path=sample_path)
        assert "Parameters" in result.stdout  # type: ignore[union-attr]
        assert "Total" in result.stdout  # type: ignore[union-attr]


class TestProfileShapeOverride:
    def test_shape_overrides_profile_config_batch_schema(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        yaml_path = tmp_path / "profile_4x10.yaml"
        yaml_path.write_text(
            "model_factory: tests._fixtures:build_simple_model\n"
            "batch_schema:\n"
            "  shape: [4, 10]\n"
            "  dtype: torch.float32\n"
            "input_mode: schema\n"
            "input_path: tests/_fixtures/batch.json\n"
            "optimizer: adamw\n"
            "output_format: markdown\n",
            encoding="utf-8",
        )
        override_result = script_runner.run(
            ["vguard", "profile", "--profile-config", str(yaml_path), "--shape", "2,10", "--format", "json"]
        )
        assert override_result.returncode == 0, override_result.stderr  # type: ignore[union-attr]
        override_data = json.loads(override_result.stdout)  # type: ignore[union-attr]

        plain_result = script_runner.run(
            ["vguard", "profile", "--factory", _FACTORY, "--shape", "2,10", "--format", "json"]
        )
        assert plain_result.returncode == 0, plain_result.stderr  # type: ignore[union-attr]
        plain_data = json.loads(plain_result.stdout)  # type: ignore[union-attr]

        assert override_data["breakdown"] == plain_data["breakdown"]


class TestProfilePickleHint:
    def test_pickle_input_suggests_sample_mode(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        sample_path = tmp_path / "sample.pkl"
        save_sample_input(torch.randn(2, 10), sample_path)
        result = script_runner.run(["vguard", "profile", "--factory", _FACTORY, "--input", str(sample_path)])
        assert result.returncode != 0
        assert "--mode sample" in result.stderr


class TestProfileOptimizer:
    def test_sgd_optimizer_is_accepted(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--optimizer", "sgd")
        assert result.returncode == 0  # type: ignore[union-attr]

    def test_optimizer_states_scale_with_optimizer(self, script_runner: ScriptRunner) -> None:
        adamw_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--optimizer", "adamw")
        sgd_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--optimizer", "sgd")
        adamw_data = json.loads(adamw_result.stdout)  # type: ignore[union-attr]
        sgd_data = json.loads(sgd_result.stdout)  # type: ignore[union-attr]
        assert adamw_data["breakdown"]["optimizer_states"] == 2 * sgd_data["breakdown"]["optimizer_states"]

    def test_unsupported_optimizer_is_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--optimizer", "rmsprop")
        assert result.returncode != 0  # type: ignore[union-attr]
        assert "invalid" in result.stderr.lower()  # type: ignore[union-attr]


class TestMissingArguments:
    def test_missing_factory(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(["vguard", "profile", "--input", str(_BATCH_JSON)])
        assert result.returncode != 0
        assert "factory" in result.stderr.lower() or "required" in result.stderr.lower()

    def test_missing_input(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(["vguard", "profile", "--factory", _FACTORY])
        assert result.returncode != 0
        assert "input" in result.stderr.lower() or "required" in result.stderr.lower()


class TestInvalidInputs:
    def test_invalid_factory_path(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(
            [
                "vguard",
                "profile",
                "--factory",
                "nonexistent.module:build_model",
                "--input",
                str(_BATCH_JSON),
            ]
        )
        assert result.returncode != 0
        assert result.stderr

    def test_invalid_input_file(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(
            [
                "vguard",
                "profile",
                "--factory",
                _FACTORY,
                "--input",
                "/nonexistent/path/batch.json",
            ]
        )
        assert result.returncode != 0
        assert result.stderr

    def test_shapes_flag_is_rejected(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(
            [
                "vguard",
                "profile",
                "--factory",
                _FACTORY,
                "--shapes",
                str(_BATCH_JSON),
            ]
        )
        assert result.returncode != 0
        assert "unrecognized" in result.stderr.lower() or "error" in result.stderr.lower()


class TestProfileMixedPrecision:
    def test_mixed_precision_bf16_exit_code_zero(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--mixed-precision", "bf16")
        assert result.returncode == 0  # type: ignore[union-attr]

    def test_mixed_precision_bf16_keeps_parameters_fp32(self, script_runner: ScriptRunner) -> None:
        fp32_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        bf16_result = _run_profile(
            script_runner, "schema", _BATCH_JSON, "--format", "json", "--mixed-precision", "bf16"
        )
        fp32_data = json.loads(fp32_result.stdout)  # type: ignore[union-attr]
        bf16_data = json.loads(bf16_result.stdout)  # type: ignore[union-attr]
        assert bf16_data["breakdown"]["parameters"] == fp32_data["breakdown"]["parameters"]

    def test_master_weights_adds_memory(self, script_runner: ScriptRunner) -> None:
        fp32_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--format",
            "json",
            "--mixed-precision",
            "bf16",
            "--master-weights",
        )
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        fp32_data = json.loads(fp32_result.stdout)  # type: ignore[union-attr]
        assert data["breakdown"]["master_weights"] > 0
        assert data["breakdown"]["parameters"] == fp32_data["breakdown"]["parameters"] // 2

    def test_master_weights_alone_is_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--master-weights")
        assert result.returncode != 0  # type: ignore[union-attr]
        assert "master_weights=True requires" in result.stderr  # type: ignore[union-attr]

    def test_invalid_mixed_precision_is_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--mixed-precision", "int8")
        assert result.returncode != 0  # type: ignore[union-attr]


class TestProfileBackwardMode:
    def test_default_backward_mode_includes_backward_row(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON)
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "Activations (Backward)" in result.stdout  # type: ignore[union-attr]

    def test_backward_mode_meta_exit_code_zero(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--backward-mode", "meta")
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "Activations (Backward)" in result.stdout  # type: ignore[union-attr]

    def test_backward_mode_cpu_exit_code_zero(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--backward-mode", "cpu")
        assert result.returncode == 0  # type: ignore[union-attr]

    def test_invalid_backward_mode_is_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--backward-mode", "quantum")
        assert result.returncode != 0  # type: ignore[union-attr]

    def test_removed_none_backward_mode_is_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--backward-mode", "none")
        assert result.returncode != 0  # type: ignore[union-attr]


class TestProfileDistributed:
    def test_deepspeed_zero_3_halves_parameters_with_world_size_2(self, script_runner: ScriptRunner) -> None:
        single_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        zero_result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--format",
            "json",
            "--distributed-strategy",
            "deepspeed_zero_3",
            "--world-size",
            "2",
        )
        single_data = json.loads(single_result.stdout)  # type: ignore[union-attr]
        zero_data = json.loads(zero_result.stdout)  # type: ignore[union-attr]
        assert zero_data["breakdown"]["parameters"] == single_data["breakdown"]["parameters"] // 2
        assert zero_data["breakdown"]["world_size"] == 2

    def test_distributed_markdown_contains_cluster_total(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--distributed-strategy",
            "deepspeed_zero_3",
            "--world-size",
            "2",
        )
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "Per-Device VRAM" in result.stdout  # type: ignore[union-attr]
        assert "Cluster Total" in result.stdout  # type: ignore[union-attr]

    def test_invalid_distributed_strategy_is_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--distributed-strategy",
            "megatron",
        )
        assert result.returncode != 0  # type: ignore[union-attr]

    def test_fsdp_full_shard_per_device_between_total_and_total_over_world_size(
        self, script_runner: ScriptRunner
    ) -> None:
        single_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        fsdp_result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--format",
            "json",
            "--distributed-strategy",
            "fsdp_full_shard",
            "--world-size",
            "2",
        )
        single_data = json.loads(single_result.stdout)  # type: ignore[union-attr]
        fsdp_data = json.loads(fsdp_result.stdout)  # type: ignore[union-attr]
        total = single_data["breakdown"]["total"]
        per_device = fsdp_data["breakdown"]["total"]
        assert total // 2 < per_device < total

    def test_gradient_checkpointing_detected_by_default(self, script_runner: ScriptRunner) -> None:
        """Checkpointing is detected automatically; the note and accounting reflect it.

        The checkpointed model's forward peak (560 B: stem (2,10)=80 + block
        internals (2,20)=160 x 3) includes the activations the segment
        genuinely materializes; the baseline simple model peaks at 320 B.
        Both values are deterministic (meta device, no storage-reuse dedup).
        """
        baseline_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        checkpointed_result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--factory",
            "tests._fixtures:build_checkpointed_model",
            "--format",
            "json",
        )
        baseline_data = json.loads(baseline_result.stdout)  # type: ignore[union-attr]
        checkpointed_data = json.loads(checkpointed_result.stdout)  # type: ignore[union-attr]
        assert checkpointed_data["breakdown"]["activations_forward"] == 560
        assert baseline_data["breakdown"]["activations_forward"] == 320
        # The saved-tensor estimate re-runs the model's forward, so the real
        # checkpoint shadows the segment's internal saves (800 B); the plain
        # architecture would save 2720 B more.
        assert checkpointed_data["breakdown"]["activations_backward"] == 800
        assert any("gradient checkpointing" in note for note in checkpointed_data["notes"])
        assert not any("gradient checkpointing" in note for note in baseline_data["notes"])

    def test_no_checkpoint_detection_disables_accounting(self, script_runner: ScriptRunner) -> None:
        """--no-checkpoint-detection accounts the model as if it did not checkpoint.

        Forward peak reverts to the fallback cumulative sum (568 B) and the
        saved-tensor estimate neutralizes the checkpoint calls (3520 B),
        letting the user compare against the default detected run.
        """
        result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--factory",
            "tests._fixtures:build_checkpointed_model",
            "--format",
            "json",
            "--no-checkpoint-detection",
        )
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert data["breakdown"]["activations_forward"] == 568
        assert data["breakdown"]["activations_backward"] == 3520
        assert any("detection is disabled" in note for note in data["notes"])


class TestProfileMaxPeak:
    def test_over_budget_exits_one(self, script_runner: ScriptRunner) -> None:
        baseline_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        baseline_data = json.loads(baseline_result.stdout)  # type: ignore[union-attr]
        peak = baseline_data["breakdown"]["peak_estimate"]
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", str(peak - 1))
        assert result.returncode == 1  # type: ignore[union-attr]

    def test_exact_boundary_passes(self, script_runner: ScriptRunner) -> None:
        baseline_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        baseline_data = json.loads(baseline_result.stdout)  # type: ignore[union-attr]
        peak = baseline_data["breakdown"]["peak_estimate"]
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", str(peak))
        assert result.returncode == 0  # type: ignore[union-attr]

    def test_under_budget_passes(self, script_runner: ScriptRunner) -> None:
        baseline_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        baseline_data = json.loads(baseline_result.stdout)  # type: ignore[union-attr]
        peak = baseline_data["breakdown"]["peak_estimate"]
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", str(peak + 1))
        assert result.returncode == 0  # type: ignore[union-attr]

    def test_human_readable_threshold(self, script_runner: ScriptRunner) -> None:
        one_kib = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "1KiB")
        assert one_kib.returncode == 1  # type: ignore[union-attr]
        eight_kib = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "8KiB")
        assert eight_kib.returncode == 0  # type: ignore[union-attr]
        one_gib = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "1GiB")
        assert one_gib.returncode == 0  # type: ignore[union-attr]

    def test_invalid_max_peak_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "notabytes")
        assert result.returncode != 0  # type: ignore[union-attr]
        assert "Invalid byte size" in result.stderr  # type: ignore[union-attr]

    def test_gate_message_on_stderr(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "1KiB")
        assert result.returncode == 1  # type: ignore[union-attr]
        assert "exceeds --max-peak" in result.stderr  # type: ignore[union-attr]

    def test_json_format_with_gate(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--max-peak", "1KiB")
        assert result.returncode == 1  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert "breakdown" in data
        assert "exceeds --max-peak" in result.stderr  # type: ignore[union-attr]

    def test_output_file_with_gate(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        out_file = tmp_path / "report.md"
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--output", str(out_file), "--max-peak", "1KiB")
        assert result.returncode == 1  # type: ignore[union-attr]
        assert out_file.exists()
        assert "Parameters" in out_file.read_text()
        assert "exceeds --max-peak" in result.stderr  # type: ignore[union-attr]

    def test_max_peak_with_profile_config(self, script_runner: ScriptRunner) -> None:
        config_path = _FIXTURES_DIR / "_fixtures" / "profile_schema.yaml"
        result = script_runner.run(["vguard", "profile", "--profile-config", str(config_path), "--max-peak", "1KiB"])
        assert result.returncode == 1  # type: ignore[union-attr]

    def test_under_budget_json_stdout_clean(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--max-peak", "1GiB")
        assert result.returncode == 0  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert "breakdown" in data
        assert result.stderr == ""  # type: ignore[union-attr]


class TestFactoryImportFromCwd:
    """The ``vguard`` executable must behave like ``python -m``: the working
    directory is importable, so ``--factory`` can point at a module in the
    user's project without it being installed."""

    def test_imports_factory_from_cwd(
        self,
        script_runner: ScriptRunner,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
    ) -> None:
        (tmp_path / "train_model.py").write_text(
            "import torch.nn as nn\ndef build_model(config_path=None):\n    return nn.Linear(10, 10)\n"
        )
        batch = tmp_path / "batch.json"
        batch.write_text('{"shape": [2, 10], "dtype": "torch.float32"}')
        monkeypatch.chdir(tmp_path)
        result = script_runner.run(["vguard", "profile", "--factory", "train_model:build_model", "--input", str(batch)])
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "Parameters" in result.stdout  # type: ignore[union-attr]

        # Inprocess mode shares the interpreter: keep the session clean.
        cwd = str(tmp_path)
        if cwd in sys.path:
            sys.path.remove(cwd)
        sys.modules.pop("train_model", None)
