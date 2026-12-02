"""CLI tests for ``vguard profile``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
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


class TestProfileHtml:
    def test_html_format_exit_zero(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(["vguard", "profile", "--factory", _FACTORY, "--shape", "2,10", "--format", "html"])
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "<table>" in result.stdout  # type: ignore[union-attr]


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

    def test_sample_mode_emits_pickle_warning(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        sample_path = tmp_path / "sample.pkl"
        save_sample_input(torch.randn(2, 10), sample_path)
        result = _run_profile(script_runner, mode="sample", input_path=sample_path)
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "pickle" in result.stderr  # type: ignore[union-attr]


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

    def test_empty_schema_file_has_no_pickle_hint(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        empty = tmp_path / "empty.json"
        empty.write_bytes(b"")
        result = script_runner.run(["vguard", "profile", "--factory", _FACTORY, "--input", str(empty)])
        assert result.returncode != 0
        assert "--mode sample" not in result.stderr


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

    def test_input_directory_fails_cleanly(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        result = _run_profile(script_runner, "schema", tmp_path)
        assert result.returncode == 1  # type: ignore[union-attr]
        assert "Error loading schema file" in result.stderr  # type: ignore[union-attr]
        assert "Traceback" not in result.stderr  # type: ignore[union-attr]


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

    def test_world_size_zero_is_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--world-size", "0")
        assert result.returncode == 1  # type: ignore[union-attr]
        stderr = result.stderr.lower()  # type: ignore[union-attr]
        assert "world-size" in stderr or "world_size" in stderr
        assert "Traceback" not in result.stderr  # type: ignore[union-attr]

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

    def test_tensor_parallelism_shards_activations_and_backward_peak(self, script_runner: ScriptRunner) -> None:
        single_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        tp_result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--format",
            "json",
            "--distributed-strategy",
            "tensor_parallelism",
            "--world-size",
            "2",
        )
        single_data = json.loads(single_result.stdout)  # type: ignore[union-attr]
        tp_data = json.loads(tp_result.stdout)  # type: ignore[union-attr]
        sb, tb = single_data["breakdown"], tp_data["breakdown"]
        # TP shards activations and gradients by the same factor, so the
        # per-rank backward peak is the unsharded peak divided by world size.
        assert tb["activations_forward"] == sb["activations_forward"] // 2
        assert tb["activations_backward"] == sb["activations_backward"] // 2
        assert tb["backward_peak"] == sb["backward_peak"] // 2

    def test_pipeline_parallelism_shards_activations_and_backward_peak(self, script_runner: ScriptRunner) -> None:
        single_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        pp_result = _run_profile(
            script_runner,
            "schema",
            _BATCH_JSON,
            "--format",
            "json",
            "--distributed-strategy",
            "pipeline_parallelism",
            "--world-size",
            "2",
        )
        single_data = json.loads(single_result.stdout)  # type: ignore[union-attr]
        pp_data = json.loads(pp_result.stdout)  # type: ignore[union-attr]
        sb, pb = single_data["breakdown"], pp_data["breakdown"]
        # PP shards activations (per-stage) and gradients (per-stage params),
        # so the per-rank backward peak is the unsharded peak divided by world
        # size, consistent with activations_forward.
        assert pb["activations_forward"] == sb["activations_forward"] // 2
        assert pb["activations_backward"] == sb["activations_backward"] // 2
        assert pb["backward_peak"] == sb["backward_peak"] // 2

    def test_zero3_shards_gradients_inside_backward_peak_but_not_activations(self, script_runner: ScriptRunner) -> None:
        single_result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        zero3_result = _run_profile(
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
        zero3_data = json.loads(zero3_result.stdout)  # type: ignore[union-attr]
        sb, zb = single_data["breakdown"], zero3_data["breakdown"]
        # ZeRO-3 keeps activations full per rank but shards gradients, so the
        # per-rank backward peak is recomputed over the mixed trajectory: at
        # least half the unsharded peak (activations stay full) and below it
        # (gradients shrink). A scalar division cannot express this.
        assert zb["activations_forward"] == sb["activations_forward"]
        assert zb["activations_backward"] == sb["activations_backward"]
        assert sb["backward_peak"] // 2 <= zb["backward_peak"] <= sb["backward_peak"]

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
        # checkpoint shadows the segment's internal saves (320 B); the plain
        # architecture would save 160 B more.
        assert checkpointed_data["breakdown"]["activations_backward"] == 320
        assert any("gradient checkpointing" in note for note in checkpointed_data["notes"])
        assert not any("gradient checkpointing" in note for note in baseline_data["notes"])

    def test_no_checkpoint_detection_disables_accounting(self, script_runner: ScriptRunner) -> None:
        """--no-checkpoint-detection accounts the model as if it did not checkpoint.

        Forward peak is the transient materialization sum (560 B) and the
        saved-tensor estimate neutralizes the checkpoint calls (480 B with
        aliased saved views deduplicated and parameter storages excluded),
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
        assert data["breakdown"]["activations_forward"] == 560
        assert data["breakdown"]["activations_backward"] == 480
        assert any("detection is disabled" in note for note in data["notes"])


@pytest.fixture
def _peak(script_runner: ScriptRunner) -> int:
    baseline = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
    data = json.loads(baseline.stdout)  # type: ignore[union-attr]
    return data["breakdown"]["peak_estimate"]


class TestProfileMaxPeak:
    @pytest.mark.parametrize(("offset", "expected_code"), [(-1, 1), (0, 0), (1, 0)])
    def test_gate_threshold_is_strict_greater(
        self,
        script_runner: ScriptRunner,
        _peak: int,
        offset: int,
        expected_code: int,
    ) -> None:
        # Over budget fails (strict >); equal and under pass.
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", str(_peak + offset))
        assert result.returncode == expected_code  # type: ignore[union-attr]

    def test_max_peak_accepts_gb_units(self, script_runner: ScriptRunner) -> None:
        # Primary GB/MB/KB spellings parse through the CLI (1KB over, 1GB under).
        assert _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "1KB").returncode == 1  # type: ignore[union-attr]
        assert _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "1GB").returncode == 0  # type: ignore[union-attr]

    def test_invalid_max_peak_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "notabytes")
        assert result.returncode != 0  # type: ignore[union-attr]
        assert "Invalid byte size" in result.stderr  # type: ignore[union-attr]

    def test_gate_message_on_stderr(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--max-peak", "1KB")
        assert result.returncode == 1  # type: ignore[union-attr]
        assert "exceeds --max-peak" in result.stderr  # type: ignore[union-attr]

    def test_gate_with_json_keeps_stdout_pure(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--max-peak", "1KB")
        assert result.returncode == 1  # type: ignore[union-attr]
        assert "breakdown" in json.loads(result.stdout)  # type: ignore[union-attr]
        assert "exceeds --max-peak" in result.stderr  # type: ignore[union-attr]

    def test_output_file_with_gate(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        out_file = tmp_path / "report.md"
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--output", str(out_file), "--max-peak", "1KB")
        assert result.returncode == 1  # type: ignore[union-attr]
        assert out_file.exists()
        assert "Parameters" in out_file.read_text()
        assert "exceeds --max-peak" in result.stderr  # type: ignore[union-attr]

    def test_max_peak_with_profile_config(self, script_runner: ScriptRunner) -> None:
        config_path = _FIXTURES_DIR / "_fixtures" / "profile_schema.yaml"
        result = script_runner.run(["vguard", "profile", "--profile-config", str(config_path), "--max-peak", "1KB"])
        assert result.returncode == 1  # type: ignore[union-attr]

    def test_under_budget_json_stdout_clean(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--max-peak", "1GB")
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "breakdown" in json.loads(result.stdout)  # type: ignore[union-attr]
        assert result.stderr == ""  # type: ignore[union-attr]


class TestProfileInputParsingWarnings:
    def test_shape_ignored_when_input_provided(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(
            ["vguard", "profile", "--factory", _FACTORY, "--input", str(_BATCH_JSON), "--shape", "2,10"]
        )
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "--shape is ignored" in result.stderr  # type: ignore[union-attr]
        assert "--input takes precedence" in result.stderr  # type: ignore[union-attr]

    def test_input_dtype_ignored_when_input_provided(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(
            [
                "vguard",
                "profile",
                "--factory",
                _FACTORY,
                "--input",
                str(_BATCH_JSON),
                "--input-dtype",
                "float64",
            ]
        )
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "--input-dtype is ignored" in result.stderr  # type: ignore[union-attr]

    def test_input_dtype_not_warned_with_shape(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(
            ["vguard", "profile", "--factory", _FACTORY, "--shape", "2,10", "--input-dtype", "float64"]
        )
        assert result.returncode == 0  # type: ignore[union-attr]
        assert "--input-dtype is ignored" not in result.stderr  # type: ignore[union-attr]


class TestProfileMissingModelFactory:
    def test_profile_config_without_model_factory_fails(self, script_runner: ScriptRunner, tmp_path: Path) -> None:
        yaml_path = tmp_path / "no_factory.yaml"
        yaml_path.write_text(
            "batch_schema:\n"
            "  shape: [2, 10]\n"
            "  dtype: torch.float32\n"
            "input_mode: schema\n"
            "optimizer: adamw\n"
            "output_format: markdown\n",
            encoding="utf-8",
        )
        result = script_runner.run(["vguard", "profile", "--profile-config", str(yaml_path)])
        assert result.returncode != 0  # type: ignore[union-attr]
        assert "model_factory is required" in result.stderr  # type: ignore[union-attr]


class TestProfileIncludeInputInPeak:
    def test_flag_raises_forward_activation_peak_by_input_size(self, script_runner: ScriptRunner) -> None:
        """--include-input-in-peak adds the input batch (2,10) fp32 = 80 B to the
        forward activation peak compared to the default run."""
        default = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        with_input = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--include-input-in-peak")
        assert default.returncode == 0  # type: ignore[union-attr]
        assert with_input.returncode == 0  # type: ignore[union-attr]
        default_fwd = json.loads(default.stdout)["breakdown"]["activations_forward"]  # type: ignore[union-attr]
        with_input_fwd = json.loads(with_input.stdout)["breakdown"]["activations_forward"]  # type: ignore[union-attr]
        assert with_input_fwd == default_fwd + 80


class TestProfileNoFlashAttn:
    """--no-flash-attn switches SDPA saved-tensor accounting to the
    conservative math-path counting (pre-fix behavior).

    The SDPA fixture's attention matrix [2,2,8,8] fp32 is exactly 1024 B, so
    the flag's effect is a deterministic 1024-B delta in the saved-tensor
    estimate and the forward peak.
    """

    _SDPA_FACTORY = "tests._fixtures:build_sdpa_attention_model"

    def _run_sdpa(self, script_runner: ScriptRunner, *extra_args: str) -> object:
        return script_runner.run(
            ["vguard", "profile", "--factory", self._SDPA_FACTORY, "--shape", "2,8,16", *extra_args]
        )

    def test_default_recompute_note_present(self, script_runner: ScriptRunner) -> None:
        """Default (no flag): the report names the SDPA recompute assumption
        and the --no-flash-attn escape hatch."""
        result = self._run_sdpa(script_runner, "--format", "json")
        assert result.returncode == 0  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert any("scaled_dot_product_attention" in note for note in data["notes"])
        assert any("--no-flash-attn" in note for note in data["notes"])

    def test_no_flash_attn_restores_pre_fix_numbers(self, script_runner: ScriptRunner) -> None:
        """--no-flash-attn: conservative note present and the saved-tensor
        numbers match the pre-fix behavior (attention matrix counted)."""
        default = self._run_sdpa(script_runner, "--format", "json")
        conservative = self._run_sdpa(script_runner, "--format", "json", "--no-flash-attn")
        assert default.returncode == 0  # type: ignore[union-attr]
        assert conservative.returncode == 0  # type: ignore[union-attr]
        default_data = json.loads(default.stdout)  # type: ignore[union-attr]
        conservative_data = json.loads(conservative.stdout)  # type: ignore[union-attr]
        assert any("Conservative SDPA accounting active" in note for note in conservative_data["notes"])
        assert conservative_data["breakdown"]["activations_backward"] == 8192
        assert conservative_data["breakdown"]["activations_forward"] == 17408
        assert (
            conservative_data["breakdown"]["activations_backward"]
            == default_data["breakdown"]["activations_backward"] + 1024
        )

    def test_no_flash_attn_with_cpu_backward_mode_succeeds(self, script_runner: ScriptRunner) -> None:
        """The flag drives the cpu saved-tensor estimator too, so the
        combination the CLI used to reject now exits 0."""
        result = self._run_sdpa(script_runner, "--no-flash-attn", "--backward-mode", "cpu", "--format", "json")
        assert result.returncode == 0  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert data["breakdown"]["activations_backward"] > 0


class TestProfilePlatformOverhead:
    """--platform-overhead sets the peak padding; the default is 256 MiB.

    The padding models the always-resident platform workspace that the
    component sum cannot express, and shows up in the JSON breakdown as
    ``platform_overhead``.
    """

    _DEFAULT = 256 * 1024**2

    def test_default_padding_applied(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json")
        assert result.returncode == 0  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert data["breakdown"]["platform_overhead"] == self._DEFAULT
        assert data["human_readable"]["platform_overhead"] == "256.00 MB"

    def test_option_parses_binary_size(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--platform-overhead", "128MiB")
        assert result.returncode == 0  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert data["breakdown"]["platform_overhead"] == 128 * 1024**2

    def test_option_zero_disables_padding(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--format", "json", "--platform-overhead", "0")
        assert result.returncode == 0  # type: ignore[union-attr]
        data = json.loads(result.stdout)  # type: ignore[union-attr]
        assert data["breakdown"]["platform_overhead"] == 0

    def test_invalid_value_rejected(self, script_runner: ScriptRunner) -> None:
        result = _run_profile(script_runner, "schema", _BATCH_JSON, "--platform-overhead", "notabytes")
        assert result.returncode != 0  # type: ignore[union-attr]
        assert "Invalid byte size" in result.stderr  # type: ignore[union-attr]


class TestProfileHelp:
    def test_profile_help_hides_docstring_sections_and_lists_all_options(self, script_runner: ScriptRunner) -> None:
        result = script_runner.run(["vguard", "profile", "--help"])
        assert result.returncode == 0  # type: ignore[union-attr]
        stdout = result.stdout  # type: ignore[union-attr]
        assert "Args:" not in stdout
        assert "Raises:" not in stdout
        assert "ctx:" not in stdout
        assert "tensor_parallelism" in stdout
        assert "pipeline_parallelism" in stdout
        assert "Only meaningful with --backward-mode meta" not in stdout
