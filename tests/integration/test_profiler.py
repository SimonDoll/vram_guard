"""Integration tests for :func:`vram_guard.core.profiler.profile`.

Exercises the full profiling pipeline — model building on the meta device,
input reconstruction, activation tracking, memory computation, and report
formatting — against small real ``nn.Module`` models from ``tests._fixtures``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from examples.model_vit_style import build_model as build_vit_model

import vram_guard.core.profiler as profiler_module
from vram_guard._types import BatchSchema, ProfileConfig, Report, primitive_marker
from vram_guard.capture import capture_batch_schema, create_batch_schema, save_sample_input
from vram_guard.core.backward import SavedTensorEstimate
from vram_guard.core.profiler import _parse_dtype, _reconstruct_inputs, _simulate_backward_peak, profile
from vram_guard.core.trace_liveness import TraceLivenessTracker


def _assert_flops_or_note(report: Report) -> None:
    flops = report.breakdown.flops
    if flops is None:
        assert report.notes
    else:
        assert isinstance(flops, int)
        assert flops >= 0


# ------------------------------------------------------------------
# Simple MLP (markdown output)
# ------------------------------------------------------------------


class TestProfileSimpleModelMarkdown:
    """End-to-end profiling of ``build_simple_model`` with markdown output."""

    def test_total_exceeds_parameters(self, simple_profile_config: ProfileConfig) -> None:
        report: Report = profile(simple_profile_config)
        assert report.breakdown.total > report.breakdown.parameters

    def test_activations_are_positive(self, simple_profile_config: ProfileConfig) -> None:
        report: Report = profile(simple_profile_config)
        assert report.breakdown.activations_forward > 0

    def test_backward_peak_is_964(self, simple_profile_config: ProfileConfig) -> None:
        """build_simple_model's saved-tensor-residency backward peak is 964.

        The backward peak is simulated over the deduplicated per-layer saved
        activations (0: 80, 1: 160 = 240), which all reside at backward start;
        the reverse walk frees each layer's saved tensors and accumulates its
        gradient, peaking at the final state where every gradient coexists
        (0: 880 + 2: 84 = 964). Parameter storages are excluded from the
        residency (always-resident static memory), so layer 2 contributes no
        saved bytes and enters the walk only via its gradient.
        """
        report: Report = profile(simple_profile_config)
        assert report.breakdown.backward_peak == 964

    def test_formatted_output_is_markdown_table(self, simple_profile_config: ProfileConfig) -> None:
        report: Report = profile(simple_profile_config)
        output = report.formatted_output
        assert isinstance(output, str)
        assert len(output) > 0
        # Markdown table markers
        assert "| Component | VRAM |" in output
        assert "|---|---|" in output
        assert "**Total (worst-case sum)**" in output


# ------------------------------------------------------------------
# Simple MLP (JSON output)
# ------------------------------------------------------------------


class TestProfileSimpleModelJson:
    """End-to-end profiling of ``build_simple_model`` with JSON output."""

    @pytest.fixture
    def json_config(self, simple_model_batch_schema: BatchSchema) -> ProfileConfig:
        return ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="json",
        )

    def test_formatted_output_is_valid_json(self, json_config: ProfileConfig) -> None:
        report: Report = profile(json_config)
        parsed = json.loads(report.formatted_output)  # type: ignore[arg-type]
        assert isinstance(parsed, dict)

    def test_json_contains_breakdown_keys(self, json_config: ProfileConfig) -> None:
        report: Report = profile(json_config)
        parsed = json.loads(report.formatted_output)  # type: ignore[arg-type]
        breakdown = parsed["breakdown"]
        for key in (
            "parameters",
            "gradients",
            "optimizer_states",
            "optimizer_intermediates",
            "activations_forward",
            "activations_backward",
            "total",
        ):
            assert key in breakdown
            assert isinstance(breakdown[key], int)

    def test_json_total_matches_sum(self, json_config: ProfileConfig) -> None:
        report: Report = profile(json_config)
        parsed = json.loads(report.formatted_output)  # type: ignore[arg-type]
        b = parsed["breakdown"]
        assert b["total"] == (
            b["parameters"]
            + b["gradients"]
            + b["optimizer_states"]
            + b["optimizer_intermediates"]
            + b["activations_forward"]
            + b["activations_backward"]
        )


# ------------------------------------------------------------------
# Tuple-output model
# ------------------------------------------------------------------


class TestProfileTupleOutputModel:
    """Profiling a model whose forward returns a tuple of tensors."""

    def test_tuple_output_model_profiles_successfully(self, tuple_output_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_tuple_output_model",
            batch_schema=tuple_output_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.total > 0
        assert report.breakdown.parameters > 0
        assert report.breakdown.activations_forward > 0
        assert report.formatted_output is not None
        assert len(report.formatted_output) > 0


# ------------------------------------------------------------------
# Dict-input model (HF-style forward(**batch))
# ------------------------------------------------------------------


class TestProfileDictInputModel:
    """Profiling a model whose forward takes named tensor kwargs (HF-style ``forward(**batch)``)."""

    def test_dict_input_model_profiles_in_meta_mode(self) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_dict_input_model",
            batch_schema=create_batch_schema(input_ids=([2, 10], "int64"), attention_mask=([2, 10], "float32")),
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.total > 0
        assert report.breakdown.activations_forward > 0
        assert report.formatted_output is not None
        assert len(report.formatted_output) > 0

    def test_dict_input_model_profiles_in_cpu_backward_mode(self) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_dict_input_model",
            batch_schema=create_batch_schema(input_ids=([2, 10], "int64"), attention_mask=([2, 10], "float32")),
            optimizer="adamw",
            output_format="markdown",
            backward_mode="cpu",
        )
        report: Report = profile(config)
        assert report.breakdown.total > 0
        assert report.breakdown.activations_forward > 0
        assert report.formatted_output is not None
        assert len(report.formatted_output) > 0


# ------------------------------------------------------------------
# Backward-pass saved-tensor estimation
# ------------------------------------------------------------------


class TestProfileBackwardMode:
    """End-to-end backward saved-tensor estimation via ``backward_mode``."""

    def test_default_backward_mode_is_meta(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.activations_backward > 0
        assert report.breakdown.peak_tolerance_pct == 20

    def test_meta_mode_populates_backward_fields(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            backward_mode="meta",
        )
        report: Report = profile(config)
        assert report.breakdown.activations_backward > 0
        assert report.breakdown.peak_tolerance_pct == 20

    def test_cpu_mode_populates_backward_fields(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            backward_mode="cpu",
        )
        report: Report = profile(config)
        assert report.breakdown.activations_backward > 0
        assert report.breakdown.peak_tolerance_pct == 25

    def test_cpu_mode_with_self_checkpointing_model_works(self, simple_model_batch_schema: BatchSchema) -> None:
        """CPU backward mode must work on a self-checkpointing model.

        The real checkpoint runs inside the CPU estimate and shadows its
        segment's saves, so it measures correctly. The value must match the
        meta estimate (320 B: input 80 + boundary 80 + segment output saved by
        head 160, parameter storages excluded) — both estimators deduplicate
        by storage identity, so CPU and meta agree.
        """
        config = ProfileConfig(
            model_factory="tests._fixtures:build_checkpointed_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            backward_mode="cpu",
        )
        report: Report = profile(config)
        assert report.breakdown.activations_backward == 320
        assert report.breakdown.peak_tolerance_pct == 25

    def test_unknown_backward_mode_raises(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            backward_mode="quantum",
        )
        with pytest.raises(ValueError, match="Unsupported backward_mode"):
            profile(config)

    def test_meta_mode_markdown_includes_backward_row(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            backward_mode="meta",
        )
        report: Report = profile(config)
        assert report.formatted_output is not None
        assert "Activations (Backward)" in report.formatted_output

    def test_meta_mode_json_includes_backward_keys(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="json",
            backward_mode="meta",
        )
        report: Report = profile(config)
        parsed = json.loads(report.formatted_output)  # type: ignore[arg-type]
        breakdown = parsed["breakdown"]
        assert breakdown["activations_backward"] > 0
        assert breakdown["peak_tolerance_pct"] == 20

    def test_meta_mode_populates_backward_peak(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            backward_mode="meta",
        )
        report: Report = profile(config)
        assert report.breakdown.backward_peak is not None
        assert report.breakdown.backward_peak > 0

    def test_markdown_includes_backward_peak_row(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            backward_mode="meta",
        )
        report: Report = profile(config)
        assert report.formatted_output is not None
        assert "| Backward Peak |" in report.formatted_output

    def test_json_includes_backward_peak_key(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="json",
            backward_mode="meta",
        )
        report: Report = profile(config)
        parsed = json.loads(report.formatted_output)  # type: ignore[arg-type]
        assert "backward_peak" in parsed["breakdown"]
        assert "backward_peak" in parsed["human_readable"]


# ------------------------------------------------------------------
# Non-uniform model — backward peak
# ------------------------------------------------------------------


class TestProfileNonuniformModel:
    """End-to-end profiling of ``build_nonuniform_model`` — backward peak."""

    def test_backward_peak_populated_and_exceeds_uniform_approximation(self) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_nonuniform_model",
            batch_schema={"shape": [2, 10], "dtype": "torch.float32"},
            optimizer="adamw",
            output_format="markdown",
            backward_mode="meta",
        )
        report: Report = profile(config)
        b = report.breakdown
        # Saved-tensor residency (0: 80, 1: 512, 2: 512, 3: 8192) with per-layer
        # gradients (2816, 16640, 266240, 41000) simulates a backward peak of
        # 326696 — the final backward state where every layer's gradient
        # coexists (sum of the per-layer gradients) after the saved
        # activations are freed layer by layer.
        assert b.backward_peak is not None
        assert b.backward_peak == 326_696
        uniform_approximation = (b.activations_forward + b.gradients) // 2
        assert b.backward_peak > uniform_approximation


class TestProfileBackwardCpuMixedPrecision:
    """``backward_mode="cpu"`` combined with ``mixed_precision`` must succeed."""

    @pytest.mark.parametrize("mp", ["bf16", "fp16"])
    def test_cpu_mode_with_mixed_precision_succeeds(self, simple_model_batch_schema: BatchSchema, mp: str) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            backward_mode="cpu",
            mixed_precision=mp,
        )
        report: Report = profile(config)
        assert report.breakdown.activations_backward > 0
        assert report.breakdown.peak_tolerance_pct == 25


# ------------------------------------------------------------------
# Error paths
# ------------------------------------------------------------------


class TestProfileErrorPaths:
    """Verify that invalid inputs raise clear errors."""

    def test_unsupported_optimizer_raises_value_error(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="sgd_momentum",
            output_format="markdown",
        )
        with pytest.raises(ValueError, match="Unsupported optimizer"):
            profile(config)

    def test_invalid_batch_schema_raises_type_error(self) -> None:
        """A schema element that is neither a tensor descriptor nor a dict/list
        should raise a ``TypeError`` during reconstruction."""
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema="not_a_valid_schema",  # type: ignore[arg-type]
            optimizer="adamw",
            output_format="markdown",
        )
        with pytest.raises(TypeError, match="Unsupported schema element"):
            profile(config)

    def test_unsupported_output_format_raises_value_error(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="csv",
        )
        with pytest.raises(ValueError, match="Unsupported output format"):
            profile(config)

    def test_schema_mode_requires_batch_schema(self) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            input_mode="schema",
            batch_schema=None,
            optimizer="adamw",
            output_format="markdown",
        )
        with pytest.raises(ValueError, match="batch_schema is required"):
            profile(config)

    def test_unsupported_mixed_precision_raises_value_error(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            mixed_precision="int8",
            output_format="markdown",
        )
        with pytest.raises(ValueError, match="Unsupported mixed_precision"):
            profile(config)

    @pytest.mark.parametrize("bad_world_size", [0, -1])
    def test_invalid_world_size_raises_value_error(
        self, simple_model_batch_schema: BatchSchema, bad_world_size: int
    ) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            world_size=bad_world_size,
        )
        with pytest.raises(ValueError, match="world_size must be >= 1"):
            profile(config)


class _EmbeddingModel(torch.nn.Module):
    """Small model combining an int64 Embedding lookup with a Linear projection."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(32, 16)
        self.proj = torch.nn.Linear(16, 4)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(input_ids) * attention_mask.unsqueeze(-1)
        return self.proj(hidden)


def build_embedding_model(config_path: str | None = None) -> torch.nn.Module:
    """Factory returning :class:`_EmbeddingModel` for mixed-precision integration tests."""
    del config_path
    return _EmbeddingModel()


class _Fp8PlusLinearModel(torch.nn.Module):
    """Model mixing an fp8 parameter with a standard float32 linear layer."""

    def __init__(self) -> None:
        super().__init__()
        self.fp8_weight = torch.nn.Parameter(torch.empty(16, 16, dtype=torch.float8_e4m3fn), requires_grad=False)
        self.linear = torch.nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use fp8_weight shape only so meta forward stays valid while keeping
        # the fp8 parameter attached to the module graph.
        return self.linear(x) + x.new_zeros(x.shape[0], 8) + (self.fp8_weight.shape[0] * 0)


def build_fp8_plus_linear_model(config_path: str | None = None) -> torch.nn.Module:
    """Factory returning :class:`_Fp8PlusLinearModel` for stored-precision fp8 tests."""
    del config_path
    return _Fp8PlusLinearModel()


class TestProfileMixedPrecision:
    """End-to-end mixed-precision profiling."""

    def test_bf16_keeps_parameters_fp32_native_amp(self, simple_model_batch_schema: BatchSchema) -> None:
        fp32_config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        bf16_config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            mixed_precision="bf16",
            output_format="markdown",
        )
        fp32_report = profile(fp32_config)
        bf16_report = profile(bf16_config)
        assert bf16_report.breakdown.parameters == fp32_report.breakdown.parameters
        assert bf16_report.breakdown.gradients == fp32_report.breakdown.gradients

    def test_bf16_with_master_weights_stored_precision(self, simple_model_batch_schema: BatchSchema) -> None:
        fp32_config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            mixed_precision="bf16",
            master_weights=True,
            output_format="markdown",
        )
        fp32_report = profile(fp32_config)
        report = profile(config)
        assert report.breakdown.parameters == fp32_report.breakdown.parameters // 2
        assert report.breakdown.master_weights > 0
        assert report.formatted_output is not None
        assert "Master Weights" in report.formatted_output

    @pytest.mark.parametrize("mixed_precision", [None, "fp32"])
    def test_master_weights_requires_mixed_precision(
        self, simple_model_batch_schema: BatchSchema, mixed_precision: str | None
    ) -> None:
        # "fp32" parses to no effective mp dtype, so it must raise too.
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            mixed_precision=mixed_precision,
            master_weights=True,
            output_format="markdown",
        )
        with pytest.raises(ValueError, match="master_weights=True requires"):
            profile(config)

    @pytest.mark.parametrize("backward_mode", ["meta", "cpu"])
    def test_bf16_master_weights_preserves_int64_embedding_inputs(self, backward_mode: str) -> None:
        schema = create_batch_schema(
            input_ids=([2, 8], "int64"),
            attention_mask=([2, 8], "float32"),
        )
        config = ProfileConfig(
            model_factory="tests.integration.test_profiler:build_embedding_model",
            batch_schema=schema,
            mixed_precision="bf16",
            master_weights=True,
            backward_mode=backward_mode,
            platform_overhead_bytes=0,
        )
        report = profile(config)
        # Embedding (32*16=512) + Linear (16*4+4=68) = 580 params:
        # bf16 parameters = 1160 B, fp32 master weights & gradients = 2320 B.
        assert report.breakdown.parameters == 580 * 2
        assert report.breakdown.gradients == 580 * 4
        assert report.breakdown.master_weights == 580 * 4
        assert report.breakdown.activations_backward > 0
        assert not any("Backward saved-tensor estimation failed" in note for note in report.notes)

    def test_bf16_master_weights_vit_style_classifier(self) -> None:
        config = ProfileConfig(
            model_factory="examples.model_vit_style:build_model",
            batch_schema=create_batch_schema(shape=[1, 3, 224, 224], dtype="float32"),
            mixed_precision="bf16",
            master_weights=True,
            platform_overhead_bytes=0,
        )
        report = profile(config)
        assert report.breakdown.parameters > 0
        assert report.breakdown.gradients == report.breakdown.parameters * 2
        assert report.breakdown.master_weights == report.breakdown.gradients
        assert report.breakdown.activations_backward > 0
        assert not any("Backward saved-tensor estimation failed" in note for note in report.notes)

    def test_bf16_master_weights_detr_style_detector(self) -> None:
        config = ProfileConfig(
            model_factory="examples.model_detr_style:build_model",
            batch_schema=create_batch_schema(shape=[1, 3, 96, 96], dtype="float32"),
            mixed_precision="bf16",
            master_weights=True,
            platform_overhead_bytes=0,
        )
        report = profile(config)
        assert report.breakdown.parameters > 0
        assert report.breakdown.gradients == report.breakdown.parameters * 2
        assert report.breakdown.master_weights == report.breakdown.gradients
        assert report.breakdown.activations_backward > 0
        assert not any("Backward saved-tensor estimation failed" in note for note in report.notes)

    def test_bf16_master_weights_preserves_quantized_fp8_weights(self) -> None:
        config = ProfileConfig(
            model_factory="tests.integration.test_profiler:build_fp8_plus_linear_model",
            batch_schema=create_batch_schema(shape=[2, 16], dtype="float32"),
            mixed_precision="bf16",
            master_weights=True,
            platform_overhead_bytes=0,
        )
        report = profile(config)
        # fp8_weight (256 * 1 B = 256) + linear (136 * 2 B = 272) = 528 B.
        assert report.breakdown.parameters == 256 + 136 * 2
        # Only linear requires grad: 136 * 4 B = 544 B.
        assert report.breakdown.gradients == 136 * 4


class TestProfileSampleMode:
    def test_sample_mode_profiles_successfully(self, tmp_path: Path) -> None:
        sample_path = tmp_path / "sample.pkl"
        save_sample_input(torch.randn(2, 10), sample_path)
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            input_mode="sample",
            input_path=sample_path,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.total > 0
        assert report.breakdown.activations_forward > 0
        assert report.formatted_output is not None
        assert len(report.formatted_output) > 0
        _assert_flops_or_note(report)

    def test_sample_mode_report_notes_warn_about_pickle(self, tmp_path: Path) -> None:
        sample_path = tmp_path / "sample.pkl"
        save_sample_input(torch.randn(2, 10), sample_path)
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            input_mode="sample",
            input_path=str(sample_path),
        )
        report = profile(config)
        assert any("pickle" in note for note in report.notes)

    def test_in_memory_input_sample_profiles_without_input_path_or_pickle_note(self) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            input_mode="sample",
            input_sample=torch.randn(2, 10),
        )
        report = profile(config)
        assert report.breakdown.total > 0
        assert report.breakdown.activations_forward > 0
        assert not any("pickle" in note for note in report.notes)

    def test_in_memory_input_sample_preserves_int64_under_bf16_master_weights(self) -> None:
        sample = {
            "input_ids": torch.zeros(2, 8, dtype=torch.int64),
            "attention_mask": torch.ones(2, 8, dtype=torch.float32),
        }
        config = ProfileConfig(
            model_factory="tests.integration.test_profiler:build_embedding_model",
            input_mode="sample",
            input_sample=sample,
            mixed_precision="bf16",
            master_weights=True,
            backward_mode="cpu",
            platform_overhead_bytes=0,
        )
        report = profile(config)
        assert report.breakdown.parameters == 580 * 2
        assert report.breakdown.activations_backward > 0
        assert not any("pickle" in note for note in report.notes)

    def test_sample_mode_without_path_or_sample_raises_value_error(self) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            input_mode="sample",
        )
        with pytest.raises(ValueError, match="input_path or input_sample is required"):
            profile(config)


class TestProfileGradientCheckpointing:
    def test_checkpointed_model_counts_transient_block_activations(
        self, simple_model_batch_schema: BatchSchema
    ) -> None:
        """Checkpoint-scope accounting counts the segment's transient internals.

        Detection is automatic: the checkpointed model's forward peak (560 B:
        the pre-block stem activation (2,10)=80 plus the block's three
        internal (2,20)=160 B outputs) includes the activations the segment
        genuinely materializes; they are released when the segment completes.
        The baseline simple model peaks at 320 B.  Both values are
        deterministic because the profiler runs on the meta device.
        """
        baseline_config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        checkpointed_config = ProfileConfig(
            model_factory="tests._fixtures:build_checkpointed_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        baseline_report = profile(baseline_config)
        checkpointed_report = profile(checkpointed_config)
        assert checkpointed_report.breakdown.activations_forward == 560
        assert baseline_report.breakdown.activations_forward == 320
        # The saved-tensor estimate re-runs the model's forward, so the real
        # checkpoint shadows the segment's internal saves: 320 B = input 80 +
        # boundary 80 + segment output (saved by head) 160. Parameter
        # storages are excluded.  Without the checkpoint those internals
        # would add 160 B (see the unit tests in test_backward.py).
        assert checkpointed_report.breakdown.activations_backward == 320
        # Detection was automatic: no --gradient-checkpointing flag exists anymore.
        assert any("gradient checkpointing" in note for note in checkpointed_report.notes)
        assert not any("gradient checkpointing" in note for note in baseline_report.notes)

    def test_disabled_detection_accounts_as_if_not_checkpointed(self, simple_model_batch_schema: BatchSchema) -> None:
        """detect_checkpointing=False accounts the model as if it did not checkpoint.

        The forward peak is the transient materialization sum (560 B: the
        boundary input plus the block's three internals), and the saved-tensor
        estimate neutralizes the checkpoint calls, so the segment's internal
        activations are counted (480 B with aliased saved views deduplicated
        and parameter storages excluded). Comparing against the default run
        quantifies the VRAM gained by gradient checkpointing.
        """
        config = ProfileConfig(
            model_factory="tests._fixtures:build_checkpointed_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            detect_checkpointing=False,
        )
        report = profile(config)
        assert report.breakdown.activations_forward == 560
        assert report.breakdown.activations_backward == 480
        assert any("detection is disabled" in note for note in report.notes)


class TestProfileSchemaWithPrimitives:
    def test_model_with_non_tensor_string_label(self) -> None:
        with pytest.warns(UserWarning, match="Non-tensor primitive 'str'"):
            schema = capture_batch_schema({"x": torch.empty(2, 10), "label": "positive"})
        config = ProfileConfig(
            model_factory="examples.model_non_tensor_input:build_model_non_tensor_input",
            input_mode="schema",
            batch_schema=schema,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.total > 0
        assert report.breakdown.activations_forward > 0
        assert report.formatted_output is not None
        _assert_flops_or_note(report)


class TestMetaDeviceForward:
    def test_meta_device_forward_in_schema_mode(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            input_mode="schema",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.total > 0
        assert report.formatted_output is not None

    def test_meta_device_forward_in_sample_mode(self, tmp_path: Path) -> None:
        sample_path = tmp_path / "sample.pkl"
        save_sample_input(torch.randn(2, 10), sample_path)
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            input_mode="sample",
            input_path=sample_path,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.total > 0
        assert report.formatted_output is not None


class TestProfileFlopCounterUnavailable:
    def test_flop_counter_none_notes_unavailable(
        self, simple_profile_config: ProfileConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("vram_guard.core.profiler.FlopCounterMode", None)
        report: Report = profile(simple_profile_config)
        assert report.breakdown.flops is None
        assert any("requires torch >= 2.1" in note for note in report.notes)


# ------------------------------------------------------------------
# Single-pass forward (T3 / #11)
# ------------------------------------------------------------------


class TestProfileSinglePass:
    """The profiler runs ONE forward pass measuring activations and FLOPs together.

    These tests pin the single-pass contract: identical output across repeated
    runs, hardcoded expected values for a small fixture, exactly one forward
    invocation per ``profile()`` call, and per-layer activation values that
    reflect a single pass (no double-count accumulation).
    """

    def test_profile_is_idempotent(self, simple_model_batch_schema: BatchSchema) -> None:
        """Profiling the same model+config twice yields identical results."""
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        first: Report = profile(config)
        second: Report = profile(config)
        assert first.breakdown == second.breakdown
        assert first.formatted_output == second.formatted_output
        assert first.notes == second.notes

    def test_single_pass_matches_expected_values(self, simple_model_batch_schema: BatchSchema) -> None:
        """Hardcoded expected values for ``build_simple_model`` on (2, 10)."""
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.activations_forward == 320
        assert report.breakdown.flops == 880

    def test_forward_runs_exactly_once(
        self, simple_model_batch_schema: BatchSchema, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``profile()`` invokes the meta forward pass exactly once."""
        calls: list[object] = []
        original = profiler_module._run_forward

        def counting_run_forward(model: torch.nn.Module, inputs: object, dtype: torch.dtype | None = None) -> None:
            calls.append((model, inputs))
            original(model, inputs, dtype=dtype)

        monkeypatch.setattr(profiler_module, "_run_forward", counting_run_forward)
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        profile(config)
        assert len(calls) == 1

    def test_per_layer_memory_is_single_pass(
        self, simple_model_batch_schema: BatchSchema, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Per-layer activation values reflect ONE forward pass (no double-count)."""
        created: list[TraceLivenessTracker] = []

        class RecordingTracker(TraceLivenessTracker):
            def __init__(self, no_flash_attn: bool = False) -> None:
                super().__init__(no_flash_attn=no_flash_attn)
                created.append(self)

        monkeypatch.setattr(profiler_module, "TraceLivenessTracker", RecordingTracker)
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        profile(config)
        assert created, "profile() must construct a TraceLivenessTracker"
        # Linear(10→20): 2*20*4 = 160; ReLU: 2*20*4 = 160; Linear(20→1): 2*1*4 = 8
        assert created[0].per_layer_memory() == {"0": 160, "1": 160, "2": 8}


# Per-layer activation breakdown (T4 / #9)
# ------------------------------------------------------------------


class TestProfilePerLayer:
    """End-to-end per-layer activation breakdown surfacing."""

    def test_per_layer_true_populates_breakdown(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            per_layer=True,
        )
        report: Report = profile(config)
        per_layer = report.breakdown.per_layer_memory
        assert per_layer is not None
        assert per_layer == {"0": 160, "1": 160, "2": 8}

    def test_per_layer_false_leaves_breakdown_none(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.per_layer_memory is None

    def test_per_layer_json_contains_key(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="json",
            per_layer=True,
        )
        report: Report = profile(config)
        parsed = json.loads(report.formatted_output)  # type: ignore[arg-type]
        assert parsed["breakdown"]["per_layer"] == {"0": 160, "1": 160, "2": 8}

    def test_per_layer_json_omits_key_when_disabled(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="json",
        )
        report: Report = profile(config)
        parsed = json.loads(report.formatted_output)  # type: ignore[arg-type]
        assert "per_layer" not in parsed["breakdown"]

    def test_per_layer_markdown_contains_section(self, simple_model_batch_schema: BatchSchema) -> None:
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            per_layer=True,
        )
        report: Report = profile(config)
        output = report.formatted_output or ""
        assert "### Per-layer activation breakdown" in output
        assert "| Module | Bytes |" in output


# ------------------------------------------------------------------
# Non-meta factory (hardcoded device) — warned and moved to meta
# ------------------------------------------------------------------


def build_cpu_model(config_path: str | None = None) -> torch.nn.Module:
    """Factory that hardcodes a real (CPU) device, violating the meta contract."""
    del config_path  # unused
    return torch.nn.Linear(10, 10, device="cpu")


def test_profile_moves_non_meta_factory_to_meta(simple_model_batch_schema: BatchSchema) -> None:
    config = ProfileConfig(
        model_factory="tests.integration.test_profiler:build_cpu_model",
        batch_schema=simple_model_batch_schema,
        optimizer="adamw",
        output_format="markdown",
    )
    with pytest.warns(UserWarning, match="non-meta parameters/buffers"):
        report: Report = profile(config)
    assert report.breakdown is not None


# ------------------------------------------------------------------
# include_input_in_peak — model input counted in the forward peak
# ------------------------------------------------------------------


class TestProfileIncludeInputInPeak:
    def test_input_excluded_by_default(self, simple_model_batch_schema: BatchSchema) -> None:
        """The model input (2,10) fp32 is not counted unless the option is set."""
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        report: Report = profile(config)
        assert report.breakdown.activations_forward == 320

    def test_input_included_when_enabled(self, simple_model_batch_schema: BatchSchema) -> None:
        """With include_input_in_peak, the input batch (2*10*4 = 80 B) is pinned
        into the live set, raising the forward peak to 320 + 80 = 400."""
        config = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            include_input_in_peak=True,
        )
        report: Report = profile(config)
        assert report.breakdown.activations_forward == 400

    def test_input_included_does_not_change_backward_peak(self, simple_model_batch_schema: BatchSchema) -> None:
        """The external input is already a saved tensor (autograd saves it for
        the first layer's backward), so it is resident in the backward-peak
        simulation regardless of include_input_in_peak. The flag only affects
        the forward activation peak (asserted by test_input_included_when_enabled);
        the backward peak is unchanged."""
        default = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
        )
        with_input = ProfileConfig(
            model_factory="tests._fixtures:build_simple_model",
            batch_schema=simple_model_batch_schema,
            optimizer="adamw",
            output_format="markdown",
            include_input_in_peak=True,
        )
        default_report = profile(default)
        with_input_report = profile(with_input)
        default_backward_peak = default_report.breakdown.backward_peak
        with_input_backward_peak = with_input_report.breakdown.backward_peak
        assert default_backward_peak is not None
        assert with_input_backward_peak is not None
        assert with_input_report.breakdown.activations_forward == default_report.breakdown.activations_forward + 80
        assert with_input_backward_peak == default_backward_peak


# ------------------------------------------------------------------
# no_flash_attn — SDPA attention-matrix recompute vs conservative counting
# ------------------------------------------------------------------


class TestProfileNoFlashAttn:
    """``no_flash_attn`` switches SDPA saved-tensor accounting between the
    flash/mem-efficient recompute assumption (default) and the conservative
    math-path counting (pre-fix behavior).

    The fixture's attention matrix [2,2,8,8] fp32 is exactly 1024 B, so the
    flag's effect is a deterministic 1024-B delta in both the forward peak
    and the saved-tensor estimate.
    """

    @staticmethod
    def _config(
        *,
        no_flash_attn: bool = False,
        backward_mode: str = "meta",
    ) -> ProfileConfig:
        return ProfileConfig(
            model_factory="tests._fixtures:build_sdpa_attention_model",
            batch_schema=create_batch_schema(shape=[2, 8, 16], dtype="float32"),
            optimizer="adamw",
            output_format="markdown",
            no_flash_attn=no_flash_attn,
            backward_mode=backward_mode,
        )

    def test_default_recompute_excludes_attention_matrix(self) -> None:
        """Default (no_flash_attn=False): the matrix is recomputed, not saved.

        Saved set = x (1024) + q/k/v bmm copies (6144) = 7168 B; the
        [B,H,N,N] matrix (1024 B) is excluded. The report names the SDPA
        recompute assumption and the --no-flash-attn escape hatch.
        """
        report: Report = profile(self._config())
        assert report.breakdown.activations_backward == 7168
        assert report.breakdown.activations_forward == 16384
        assert any("scaled_dot_product_attention" in note for note in report.notes)
        assert any("--no-flash-attn" in note for note in report.notes)

    def test_no_flash_attn_restores_pre_fix_counting(self) -> None:
        """no_flash_attn=True: the matrix is counted as saved (pre-fix behavior).

        Saved set = x (1024) + q/k/v bmm copies (6144) + matrix (1024) =
        8192 B; the forward peak grows by the same 1024 B. The report names
        the conservative math-path assumption.
        """
        report: Report = profile(self._config(no_flash_attn=True))
        assert report.breakdown.activations_backward == 8192
        assert report.breakdown.activations_forward == 17408
        assert any("Conservative SDPA accounting active" in note for note in report.notes)
        assert any("--no-flash-attn" in note for note in report.notes)

    def test_flag_delta_is_exactly_the_attention_matrix(self) -> None:
        """Both flag states differ by exactly the 1024-B attention matrix."""
        default = profile(self._config())
        conservative = profile(self._config(no_flash_attn=True))
        assert conservative.breakdown.activations_backward == default.breakdown.activations_backward + 1024
        assert conservative.breakdown.activations_forward == default.breakdown.activations_forward + 1024

    def test_no_flash_attn_with_cpu_backward_mode_succeeds(self) -> None:
        """The flag drives the cpu saved-tensor estimator too, so the
        combination profile() used to reject now succeeds end-to-end."""
        report: Report = profile(self._config(no_flash_attn=True, backward_mode="cpu"))
        assert report.breakdown.activations_backward > 0
        assert report.formatted_output is not None

    def test_cpu_backward_mode_without_flag_succeeds(self) -> None:
        """backward_mode='cpu' without the flag is unaffected."""
        report: Report = profile(self._config(backward_mode="cpu"))
        assert report.breakdown.activations_backward > 0
        assert report.formatted_output is not None


def test_schema_reconstruction_uses_shared_marker_keys() -> None:
    schema = {"x": {"shape": [2, 3], "dtype": "torch.float32"}, "label": primitive_marker(5)}
    reconstructed = _reconstruct_inputs(schema, device="meta")
    assert reconstructed["label"] == 5
    assert tuple(reconstructed["x"].shape) == (2, 3)


def test_reconstruct_inputs_uses_zeros_on_cpu() -> None:
    schema = {"input_ids": {"shape": [2, 10], "dtype": "torch.int64"}}
    inputs = _reconstruct_inputs(schema, device="cpu")
    assert torch.equal(inputs["input_ids"], torch.zeros(2, 10, dtype=torch.int64))


def test_simulate_backward_peak_interleaves_gradient_only_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gradient-only layers are placed by registration order, not appended last.

    Layer "1" owns parameters but saved no tensors, so it is absent from
    ``estimate.per_layer``. The backward pass walks the residency in reverse,
    so appending it at the end (the old behavior) would simulate it executing
    first. The merge must interleave it between "0" and "2" instead.
    """
    model = torch.nn.Sequential(torch.nn.Linear(10, 10), torch.nn.Linear(10, 10), torch.nn.Linear(10, 1))
    estimate = SavedTensorEstimate(bytes_used=240, per_layer={"0": 160, "2": 80})
    grads = {"0": 400, "1": 400, "2": 40}
    captured: list[list[tuple[str, int]]] = []

    def fake_compute_backward_peak(
        forward_order: list[tuple[str, int]],
        per_layer_gradient: dict[str, int],
    ) -> int:
        captured.append(list(forward_order))
        return 0

    monkeypatch.setattr(profiler_module, "compute_backward_peak", fake_compute_backward_peak)
    _simulate_backward_peak(estimate, grads, 1, model)
    assert captured[0] == [("0", 160), ("1", 0), ("2", 80)]


def test_parse_dtype_accepts_dtype_and_string() -> None:
    assert _parse_dtype(torch.float32) is torch.float32
    assert _parse_dtype("torch.int64") is torch.int64
    assert _parse_dtype("int64") is torch.int64
    with pytest.raises(TypeError, match="dtype must be a torch.dtype or str"):
        _parse_dtype(123)  # type: ignore[arg-type]


def test_vit_style_classifier_emits_no_false_uncertain_dispatch_notes() -> None:
    config = ProfileConfig(
        model_factory="examples.model_vit_style:build_model",
        batch_schema=create_batch_schema(shape=[1, 3, 224, 224], dtype="float32"),
        platform_overhead_bytes=0,
    )
    report = profile(config)
    assert not any("uncertain dispatch" in note for note in report.notes)

    with torch.device("meta"):
        model = build_vit_model()
    tracker = TraceLivenessTracker()
    tracker.attach(model)
    model(torch.empty(1, 3, 224, 224, device="meta"))
    assert tracker.used_conservative_fallback is False
    assert tracker.conservative_notes == ()
    tracker.detach()


def test_trace_liveness_tracker_deduplicates_notes_preserving_order() -> None:
    class _RepeatedInplaceModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = torch.nn.ReLU(inplace=True)
            self.second = torch.nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Call `first` twice, then `second`, then `first` again.
            x = self.first(x)
            x = self.first(x)
            x = self.second(x)
            return self.first(x)

    model = _RepeatedInplaceModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)
    model(torch.empty(2, 4, device="meta"))
    assert tracker.conservative_notes == ("in-place mutation: first", "in-place mutation: second")
    tracker.detach()
