"""Profiling configuration.

Re-exports ProfileConfig from _types for the core API and provides output
format validation for the profiler orchestrator.
"""

from __future__ import annotations

from vram_guard._types import ProfileConfig

VALID_OUTPUT_FORMATS = ("markdown", "json")
"""Supported output formats for profiling reports."""


def validate_output_format(fmt: str) -> str:
    """Validate and normalize an output format string.

    Args:
        fmt: The raw output format string (case-insensitive).

    Returns:
        The lowercased, validated format string.

    Raises:
        ValueError: If *fmt* is not one of the entries in
            :data:`VALID_OUTPUT_FORMATS`.
    """
    normalized = fmt.lower()
    if normalized not in VALID_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output format {fmt!r}. Must be one of: {', '.join(VALID_OUTPUT_FORMATS)}")
    return normalized


__all__ = ["ProfileConfig", "VALID_OUTPUT_FORMATS", "validate_output_format"]
