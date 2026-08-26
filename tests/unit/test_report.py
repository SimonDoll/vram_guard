"""Unit tests for :mod:`vram_guard.report`."""

from __future__ import annotations

import json

import pytest

from vram_guard._types import MemoryBreakdown, Report
from vram_guard.report import format_report


@pytest.fixture
def base_breakdown() -> MemoryBreakdown:
    return MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
    )


def test_markdown_includes_flops_row_when_available() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        flops=1_234_567,
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="markdown")
    assert "| FLOPs |" in output
    assert "1,234,567" in output
    assert "1.23 MFLOPs" in output


def test_markdown_omits_flops_row_when_unavailable(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="markdown")
    assert "| FLOPs |" not in output


def test_markdown_includes_buffers_row_when_present() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        buffers=40,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="markdown")
    assert "| Buffers | 40 B (40.00 B) |" in output


def test_markdown_omits_buffers_row_when_zero(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="markdown")
    assert "Buffers" not in output


def test_json_includes_buffers_key_when_present() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        buffers=40,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert parsed["breakdown"]["buffers"] == 40
    assert parsed["human_readable"]["buffers"] == "40.00 B"


def test_json_includes_buffers_key_when_zero(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert parsed["breakdown"]["buffers"] == 0
    assert parsed["human_readable"]["buffers"] == "0.00 B"


def test_json_includes_flops_when_available() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        flops=1_234_567,
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert parsed["breakdown"]["flops"] == 1_234_567
    assert parsed["human_readable"]["flops"] == "1.23 MFLOPs"


def test_json_omits_flops_when_unavailable(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert "flops" not in parsed["breakdown"]
    assert "flops" not in parsed["human_readable"]


def test_markdown_includes_peak_tolerance_on_realistic_peak() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        activations_backward=328,
        peak_tolerance_pct=20,
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="markdown")
    assert "| Activations (Backward) | 328 B (328.00 B) |" in output
    assert "| **Realistic Peak** | 450 B (450.00 B) ±20% |" in output


def test_markdown_omits_peak_tolerance_when_none(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="markdown")
    assert "±" not in output


def test_markdown_omits_backward_row_when_zero(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="markdown")
    assert "Activations (Backward)" not in output


def test_json_includes_backward_keys_when_present() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        activations_backward=328,
        peak_tolerance_pct=20,
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert parsed["breakdown"]["activations_backward"] == 328
    assert parsed["breakdown"]["peak_tolerance_pct"] == 20
    assert parsed["human_readable"]["activations_backward"] == "328.00 B"


def test_json_omits_backward_keys_when_zero(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert "activations_backward" not in parsed["breakdown"]
    assert "peak_tolerance_pct" not in parsed["breakdown"]


def test_json_includes_backward_peak_when_set() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        backward_peak=1_048_576,
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert parsed["breakdown"]["backward_peak"] == 1_048_576
    assert parsed["human_readable"]["backward_peak"] == "1.00 MB"


def test_json_omits_backward_peak_when_none(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert "backward_peak" not in parsed["breakdown"]
    assert "backward_peak" not in parsed["human_readable"]


def test_markdown_includes_backward_peak_row_when_set() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        backward_peak=1_048_576,
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="markdown")
    assert "| Backward Peak | 1,048,576 B (1.00 MB) |" in output


def test_markdown_omits_backward_peak_row_when_none(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="markdown")
    assert "Backward Peak" not in output


def test_format_report_rejects_invalid_format() -> None:
    report = Report(breakdown=MemoryBreakdown())
    with pytest.raises(ValueError, match="Unsupported format"):
        format_report(report, format="csv")


# ------------------------------------------------------------------
#  Per-layer activation breakdown
# ------------------------------------------------------------------


def test_markdown_includes_per_layer_section_when_present() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        per_layer_memory={"0": 160, "1": 160},
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="markdown")
    assert "### Per-layer activation breakdown" in output
    assert "| Module | Bytes |" in output
    assert "| 0 | 160 B (160.00 B) |" in output
    assert "| 1 | 160 B (160.00 B) |" in output


def test_markdown_omits_per_layer_section_when_absent(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="markdown")
    assert "Per-layer activation breakdown" not in output


def test_json_includes_per_layer_key_when_present() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        per_layer_memory={"0": 160, "1": 160},
    )
    report = Report(breakdown=breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert parsed["breakdown"]["per_layer"] == {"0": 160, "1": 160}


def test_json_omits_per_layer_key_when_absent(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="json")
    parsed = json.loads(output)
    assert "per_layer" not in parsed["breakdown"]


# ------------------------------------------------------------------
#  HTML format
# ------------------------------------------------------------------


def test_html_format_renders_main_table(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    output = format_report(report, format="html")
    assert "<table>" in output
    assert "<th>Component</th>" in output
    assert "Parameters" in output
    assert "<strong>Realistic Peak</strong>" in output


def test_html_format_rows_match_markdown_rows(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown)
    html_output = format_report(report, format="html")
    for line in format_report(report, format="markdown").splitlines():
        if line.startswith("| ") and " | " in line:
            label, value = line.strip("|").split("|")
            assert label.strip().strip("*") in html_output
            assert value.strip() in html_output


def test_html_format_includes_conditional_rows() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        flops=1_234_567,
        peak_tolerance_pct=20,
    )
    output = format_report(Report(breakdown=breakdown), format="html")
    assert "1,234,567 (1.23 MFLOPs)" in output
    assert "±20%" in output


def test_html_format_escapes_per_layer_module_names() -> None:
    breakdown = MemoryBreakdown(
        parameters=100,
        gradients=100,
        optimizer_states=200,
        activations_forward=50,
        per_layer_memory={"<attn>": 160},
    )
    output = format_report(Report(breakdown=breakdown), format="html")
    assert "&lt;attn&gt;" in output
    assert "160 B (160.00 B)" in output


def test_html_format_includes_notes(base_breakdown: MemoryBreakdown) -> None:
    report = Report(breakdown=base_breakdown, notes=["checkpointing enabled"])
    output = format_report(report, format="html")
    assert "checkpointing enabled" in output
    assert "Realistic Peak is phase-based" in output
