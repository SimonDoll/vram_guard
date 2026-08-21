"""Profiling configuration.

Re-exports ProfileConfig from _types for the core API and provides output
format validation for the profiler orchestrator.
"""

from __future__ import annotations

from vram_guard._types import ProfileConfig

VALID_OUTPUT_FORMATS = ("markdown", "json")
"""Supported output formats for profiling reports."""

VALID_BACKWARD_MODES = ("meta", "cpu")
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


def validate_no_flash_attn(no_flash_attn: bool, backward_mode: str) -> None:
    """Validate the ``no_flash_attn`` flag against the backward mode.

    The flag forces conservative math-path SDPA accounting (the
    ``[B,H,N,N]`` attention matrix counted as saved). It is only meaningful
    with ``backward_mode="meta"``, where the flash/mem-efficient kernel
    decision is assumed rather than observed: ``no_flash_attn=True`` restores
    the pre-fix count-everything behavior. With ``backward_mode="cpu"`` the
    estimate runs real kernels that decide for themselves, so the flag would
    be silently ignored — reject the combination instead.

    Args:
        no_flash_attn: The flag value from :class:`ProfileConfig`.
        backward_mode: The (already validated) backward-mode string.

    Raises:
        ValueError: If *no_flash_attn* is True while *backward_mode* is
            ``"cpu"``.
    """
    if no_flash_attn and backward_mode == "cpu":
        raise ValueError(
            "no_flash_attn=True requires backward_mode='meta': the flag forces the "
            "conservative math-path SDPA accounting, which only applies to the meta "
            "saved-tensor estimate; backward_mode='cpu' runs real kernels that decide "
            "for themselves."
        )


def validate_platform_overhead(platform_overhead_bytes: int) -> None:
    """Validate the platform-overhead padding byte count.

    The padding models the always-resident per-device workspace real training
    runs allocate on top of the model components (measured ~158-215 MiB ROCm
    hipBLASLt workspace; CUDA context on NVIDIA). It must be non-negative —
    zero disables the padding, a negative value is a configuration error.

    Args:
        platform_overhead_bytes: The value from :class:`ProfileConfig`.

    Raises:
        ValueError: If *platform_overhead_bytes* is negative.
    """
    if platform_overhead_bytes < 0:
        raise ValueError(f"platform_overhead_bytes must be >= 0, got {platform_overhead_bytes}")


__all__ = [
    "ProfileConfig",
    "VALID_OUTPUT_FORMATS",
    "VALID_BACKWARD_MODES",
    "validate_output_format",
    "validate_backward_mode",
    "validate_no_flash_attn",
    "validate_platform_overhead",
]
