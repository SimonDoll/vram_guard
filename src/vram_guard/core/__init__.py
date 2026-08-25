"""Core profiling engine for vram_guard.

This package contains the low-level profiling machinery:

- :class:`ProfileConfig`: configuration for the profiling engine
- :func:`profile`: main profiling function
- :class:`MemoryBreakdown`, :class:`Report`: data types for results

Lower-level internals (``backward``, ``optimizers``, ``trace_liveness``,
``engine``, etc.) are importable from their own submodules and are not part of
this package's public surface.
"""

from __future__ import annotations

from vram_guard._types import MemoryBreakdown, Report
from vram_guard.core.config import ProfileConfig
from vram_guard.core.profiler import profile

__all__ = [
    "MemoryBreakdown",
    "ProfileConfig",
    "Report",
    "profile",
]
