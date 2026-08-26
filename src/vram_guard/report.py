"""Report formatting utilities.

Formats a :class:`~vram_guard._types.Report` as Markdown, JSON, or HTML
with human-readable byte sizes using binary units (GB / MB / KB)
and scaled FLOP counts (MFLOPs / GFLOPs / TFLOPs).
"""

from __future__ import annotations

import html
import json
import math
from typing import Any

from vram_guard._types import Report

_BINARY_UNITS = ("B", "KB", "MB", "GB", "TB")
_FLOP_UNITS = ("FLOPs", "KFLOPs", "MFLOPs", "GFLOPs", "TFLOPs")

# Shared by the Markdown, JSON, and HTML renderers so every format carries
# the same caveats.
_METHODOLOGY_NOTE = (
    "Realistic Peak is phase-based (max(forward activations, backward phase, optimizer step intermediates)) "
    "plus the configured platform-overhead padding (Platform Overhead row). "
    "Actual GPU VRAM may still be higher due to memory fragmentation or unmodeled workspace buffers; "
    "raise --platform-overhead / platform_overhead_bytes to add headroom. "
    "Total is the worst-case simultaneous sum of all components (forward and backward activations never coexist); "
    "Realistic Peak is the phase-based estimate."
)


def human_readable_bytes(n: int) -> str:
    """Convert an integer byte count to a human-readable binary-unit string.

    Args:
        n: Number of bytes (non-negative integer).

    Returns:
        A string like ``"1.50 GB"``, ``"80.00 MB"``, or ``"1024.00 B"``.

    Raises:
        ValueError: If *n* is negative.
    """
    if n < 0:
        raise ValueError(f"Byte count must be non-negative, got {n}")
    if n == 0:
        return "0.00 B"

    unit_idx = min(int(math.log2(n) // 10), len(_BINARY_UNITS) - 1)
    divisor = 1 << (unit_idx * 10)
    value = n / divisor
    return f"{value:.2f} {_BINARY_UNITS[unit_idx]}"


def human_readable_flops(n: int) -> str:
    """Convert an integer FLOP count to a scaled, human-readable string.

    Args:
        n: Number of floating-point operations (non-negative integer).

    Returns:
        A string like ``"1.23 GFLOPs"`` or ``"0 FLOPs"``.

    Raises:
        ValueError: If *n* is negative.
    """
    if n < 0:
        raise ValueError(f"FLOP count must be non-negative, got {n}")
    if n == 0:
        return "0 FLOPs"

    unit_idx = min(int(math.log10(n) // 3), len(_FLOP_UNITS) - 1)
    divisor = 10 ** (unit_idx * 3)
    value = n / divisor
    return f"{value:.2f} {_FLOP_UNITS[unit_idx]}"


def _format_memory_cell(n: int) -> str:
    return f"{n:,} B ({human_readable_bytes(n)})"


def _format_flops_cell(n: int) -> str:
    return f"{n:,} ({human_readable_flops(n)})"


def _report_rows(report: Report) -> list[tuple[str, str]]:
    """Return the component-table rows shared by every renderer.

    Args:
        report: The report to render.

    Returns:
        A list of ``(label, value)`` pairs. The ``Total`` and ``Realistic
        Peak`` labels carry Markdown ``**bold**`` markers.
    """
    b = report.breakdown
    rows: list[tuple[str, str]] = [
        ("Parameters", _format_memory_cell(b.parameters)),
        ("Gradients", _format_memory_cell(b.gradients)),
        ("Optimizer States", _format_memory_cell(b.optimizer_states)),
        ("Optimizer Intermediates", _format_memory_cell(b.optimizer_intermediates)),
        ("Activations (Forward)", _format_memory_cell(b.activations_forward)),
    ]
    if b.buffers > 0:
        rows.insert(1, ("Buffers", _format_memory_cell(b.buffers)))
    if b.activations_backward > 0:
        rows.append(("Activations (Backward)", _format_memory_cell(b.activations_backward)))
    if b.backward_peak is not None:
        rows.append(("Backward Peak", _format_memory_cell(b.backward_peak)))
    if b.master_weights > 0:
        rows.append(("Master Weights", _format_memory_cell(b.master_weights)))
    if b.platform_overhead > 0:
        rows.append(("Platform Overhead", _format_memory_cell(b.platform_overhead)))
    if b.flops is not None:
        rows.append(("FLOPs", _format_flops_cell(b.flops)))
    rows.append(("**Total (worst-case sum)**", _format_memory_cell(b.total)))
    peak_cell = _format_memory_cell(b.peak_estimate)
    if b.peak_tolerance_pct is not None:
        peak_cell = f"{peak_cell} ±{b.peak_tolerance_pct}%"
    rows.append(("**Realistic Peak**", peak_cell))
    return rows


def _report_notes(report: Report) -> list[str]:
    notes = list(report.notes)
    notes.append(_METHODOLOGY_NOTE)
    return notes


def _format_markdown(report: Report) -> str:
    b = report.breakdown
    distributed = b.world_size > 1
    vram_header = "Per-Device VRAM" if distributed else "VRAM"
    lines = [f"| Component | {vram_header} |", "|---|---|"]
    for label, value in _report_rows(report):
        lines.append(f"| {label} | {value} |")

    if distributed:
        lines.append(f"| World Size | {b.world_size} |")
        lines.append(f"| **Cluster Realistic Peak** | {_format_memory_cell(b.cluster_peak_estimate)} |")
        lines.append(f"| **Cluster Total** | {_format_memory_cell(b.cluster_total)} |")

    if b.per_layer_memory is not None:
        lines.append("")
        lines.append("### Per-layer activation breakdown")
        lines.append("| Module | Bytes |")
        lines.append("|---|---|")
        for module_name, layer_bytes in b.per_layer_memory.items():
            lines.append(f"| {module_name} | {_format_memory_cell(layer_bytes)} |")

    lines.append("")
    lines.append("### Notes")
    for note in _report_notes(report):
        lines.append(f"- {note}")

    return "\n".join(lines)


def _format_json(report: Report) -> str:
    b = report.breakdown
    breakdown: dict[str, Any] = {
        "parameters": b.parameters,
        "buffers": b.buffers,
        "gradients": b.gradients,
        "optimizer_states": b.optimizer_states,
        "optimizer_intermediates": b.optimizer_intermediates,
        "activations_forward": b.activations_forward,
        "master_weights": b.master_weights,
        "platform_overhead": b.platform_overhead,
        "total": b.total,
        "peak_estimate": b.peak_estimate,
    }
    human_readable: dict[str, Any] = {
        "parameters": human_readable_bytes(b.parameters),
        "buffers": human_readable_bytes(b.buffers),
        "gradients": human_readable_bytes(b.gradients),
        "optimizer_states": human_readable_bytes(b.optimizer_states),
        "optimizer_intermediates": human_readable_bytes(b.optimizer_intermediates),
        "activations_forward": human_readable_bytes(b.activations_forward),
        "master_weights": human_readable_bytes(b.master_weights),
        "platform_overhead": human_readable_bytes(b.platform_overhead),
        "total": human_readable_bytes(b.total),
        "peak_estimate": human_readable_bytes(b.peak_estimate),
    }
    if b.activations_backward > 0:
        breakdown["activations_backward"] = b.activations_backward
        human_readable["activations_backward"] = human_readable_bytes(b.activations_backward)
    if b.peak_tolerance_pct is not None:
        breakdown["peak_tolerance_pct"] = b.peak_tolerance_pct
    if b.backward_peak is not None:
        breakdown["backward_peak"] = b.backward_peak
        human_readable["backward_peak"] = human_readable_bytes(b.backward_peak)
    if b.flops is not None:
        breakdown["flops"] = b.flops
        human_readable["flops"] = human_readable_flops(b.flops)

    if b.per_layer_memory is not None:
        breakdown["per_layer"] = b.per_layer_memory

    if b.world_size > 1:
        breakdown["world_size"] = b.world_size
        breakdown["cluster_total"] = b.cluster_total
        breakdown["cluster_peak_estimate"] = b.cluster_peak_estimate
        human_readable["cluster_total"] = human_readable_bytes(b.cluster_total)
        human_readable["cluster_peak_estimate"] = human_readable_bytes(b.cluster_peak_estimate)

    payload = {
        "breakdown": breakdown,
        "human_readable": human_readable,
        "notes": _report_notes(report),
    }
    return json.dumps(payload, indent=2)


def _format_html(report: Report) -> str:
    """Render the report as a self-contained HTML table fragment."""
    b = report.breakdown
    distributed = b.world_size > 1
    vram_header = "Per-Device VRAM" if distributed else "VRAM"

    def row(label: str, value: str) -> str:
        strong = label.startswith("**") and label.endswith("**")
        label_html = html.escape(label[2:-2] if strong else label)
        if strong:
            label_html = f"<strong>{label_html}</strong>"
        return (
            f'<tr><td>{label_html}</td><td style="text-align:right; white-space:nowrap;">{html.escape(value)}</td></tr>'
        )

    lines = [
        "<table>",
        "<thead>",
        f'<tr><th>Component</th><th style="text-align:right;">{html.escape(vram_header)}</th></tr>',
        "</thead>",
        "<tbody>",
    ]
    for label, value in _report_rows(report):
        lines.append(row(label, value))
    if distributed:
        lines.append(f'<tr><td>World Size</td><td style="text-align:right;">{b.world_size}</td></tr>')
        lines.append(row("**Cluster Realistic Peak**", _format_memory_cell(b.cluster_peak_estimate)))
        lines.append(row("**Cluster Total**", _format_memory_cell(b.cluster_total)))
    lines.append("</tbody>")
    lines.append("</table>")

    parts = ["\n".join(lines)]

    if b.per_layer_memory is not None:
        per_layer = [
            "<table>",
            "<thead>",
            '<tr><th>Module</th><th style="text-align:right;">Bytes</th></tr>',
            "</thead>",
            "<tbody>",
        ]
        for module_name, layer_bytes in b.per_layer_memory.items():
            per_layer.append(row(module_name, _format_memory_cell(layer_bytes)))
        per_layer.append("</tbody>")
        per_layer.append("</table>")
        parts.append("\n".join(per_layer))

    parts.append("<ul>" + "".join(f"<li>{html.escape(note)}</li>" for note in _report_notes(report)) + "</ul>")
    return "\n\n".join(parts)


def format_report(report: Report, format: str = "markdown") -> str:
    """Format a profiling report for display.

    Args:
        report: The report to format.
        format: Output format — ``"markdown"``, ``"json"``, or ``"html"``.

    Returns:
        Formatted report string.  When *format* is ``"json"`` the result is
        valid JSON; when ``"markdown"`` it is a GH-flavoured Markdown table;
        when ``"html"`` it is a self-contained HTML table fragment suitable
        for ``IPython.display.HTML``.

    Raises:
        ValueError: If *format* is not one of the supported values.
    """
    if format not in ("markdown", "json", "html"):
        raise ValueError(f"Unsupported format {format!r}; expected 'markdown', 'json', or 'html'")

    if format == "json":
        return _format_json(report)
    if format == "html":
        return _format_html(report)
    return _format_markdown(report)
