"""Profiling configuration.

Re-exports ProfileConfig from _types for the core API and provides output
format validation for the profiler orchestrator.
"""

from __future__ import annotations

from vram_guard._types import ProfileConfig

VALID_OUTPUT_FORMATS = ("markdown", "json")
"""Supported output formats for profiling reports."""

VALID_BACKWARD_MODES = ("none", "meta", "cpu")
"""Supported backward-mode estimation strategies for saved tensors."""


def validate_backward_mode(mode: str) -> str:
    """Validate and normalize a backward-mode string.

    Args:
        mode: The raw backward-mode string (case-insensitive).

    Returns:
        The lowercased, validated backward-mode string.

    Raises:
        ValueError: If *mode* is not one of the entries in
            :data:`VALID_BACKWARD_MODES`.
    """
    normalized = mode.lower()
    if normalized not in VALID_BACKWARD_MODES:
        raise ValueError(f"Unsupported backward_mode {mode!r}. Must be one of: {', '.join(VALID_BACKWARD_MODES)}")
    return normalized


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


__all__ = [
    "ProfileConfig",
    "VALID_OUTPUT_FORMATS",
    "VALID_BACKWARD_MODES",
    "validate_output_format",
    "validate_backward_mode",
]
