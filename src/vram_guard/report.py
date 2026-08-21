"""Report formatting utilities.

Formats a :class:`~vram_guard._types.Report` as Markdown or JSON
with human-readable byte sizes using binary units (GB / MB / KB)
and scaled FLOP counts (MFLOPs / GFLOPs / TFLOPs).
"""

from __future__ import annotations

import json
import math
from typing import Any

from vram_guard._types import Report

_BINARY_UNITS = ("B", "KB", "MB", "GB", "TB")
_FLOP_UNITS = ("FLOPs", "KFLOPs", "MFLOPs", "GFLOPs", "TFLOPs")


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


def format_report(report: Report, format: str = "markdown") -> str:
    """Format a profiling report for display.

    Args:
        report: The report to format.
        format: Output format — ``"markdown"`` or ``"json"``.

    Returns:
        Formatted report string.  When *format* is ``"json"`` the result is
        valid JSON; when ``"markdown"`` it is a GH-flavoured Markdown table.

    Raises:
        ValueError: If *format* is not one of the supported values.
    """
    if format not in ("markdown", "json"):
        raise ValueError(f"Unsupported format {format!r}; expected 'markdown' or 'json'")

    if format == "json":
        return _format_json(report)
    return _format_markdown(report)


def _format_markdown(report: Report) -> str:
    b = report.breakdown
    distributed = b.world_size > 1
    rows: list[tuple[str, str]] = [
        ("Parameters", _format_memory_cell(b.parameters)),
        ("Gradients", _format_memory_cell(b.gradients)),
        ("Optimizer States", _format_memory_cell(b.optimizer_states)),
        ("Optimizer Intermediates", _format_memory_cell(b.optimizer_intermediates)),
        ("Activations (Forward)", _format_memory_cell(b.activations_forward)),
    ]
    if b.activations_backward > 0:
        backward_cell = _format_memory_cell(b.activations_backward)
        if b.activations_backward_pct is not None:
            backward_cell = f"{backward_cell} ±{b.activations_backward_pct}%"
        rows.append(("Activations (Backward)", backward_cell))
    if b.backward_peak is not None:
        rows.append(("Backward Peak", _format_memory_cell(b.backward_peak)))
    if b.master_weights > 0:
        rows.append(("Master Weights", _format_memory_cell(b.master_weights)))
    if b.platform_overhead > 0:
        rows.append(("Platform Overhead", _format_memory_cell(b.platform_overhead)))
    if b.flops is not None:
        rows.append(("FLOPs", _format_flops_cell(b.flops)))
    rows.append(("**Total**", _format_memory_cell(b.total)))
    rows.append(("**Realistic Peak**", _format_memory_cell(b.peak_estimate)))

    vram_header = "Per-Device VRAM" if distributed else "VRAM"
    lines = [f"| Component | {vram_header} |", "|---|---|"]
    for label, value in rows:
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

    notes = list(report.notes)
    notes.append(
        "Realistic Peak is phase-based (max(forward activations, backward phase, optimizer step intermediates)) "
        "plus the configured platform-overhead padding (Platform Overhead row). "
        "Actual GPU VRAM may still be higher due to memory fragmentation or unmodeled workspace buffers; "
        "raise --platform-overhead / platform_overhead_bytes to add headroom."
    )

    lines.append("")
    lines.append("### Notes")
    for note in notes:
        lines.append(f"- {note}")

    return "\n".join(lines)


def _format_json(report: Report) -> str:
    b = report.breakdown
    breakdown: dict[str, Any] = {
        "parameters": b.parameters,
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
        if b.activations_backward_pct is not None:
            breakdown["activations_backward_pct"] = b.activations_backward_pct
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

    notes = list(report.notes)
    notes.append(
        "Realistic Peak is phase-based (max(forward activations, backward phase, optimizer step intermediates)) "
        "plus the configured platform-overhead padding (Platform Overhead row). "
        "Actual GPU VRAM may still be higher due to memory fragmentation or unmodeled workspace buffers; "
        "raise --platform-overhead / platform_overhead_bytes to add headroom."
    )

    payload = {
        "breakdown": breakdown,
        "human_readable": human_readable,
        "notes": notes,
    }
    return json.dumps(payload, indent=2)


def _format_memory_cell(n: int) -> str:
    return f"{n:,} B ({human_readable_bytes(n)})"


def _format_flops_cell(n: int) -> str:
    return f"{n:,} ({human_readable_flops(n)})"
