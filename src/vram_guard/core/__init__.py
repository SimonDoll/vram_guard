"""Core profiling engine for vram_guard.

This package contains the low-level profiling machinery:
- ProfileConfig: configuration for the profiling engine
- profile: main profiling function
- TraceLivenessTracker: dispatch-level activation liveness tracking
- MemoryBreakdown, Report: data types for results
"""

from __future__ import annotations

from vram_guard._types import MemoryBreakdown, Report
from vram_guard.core.backward_peak import compute_backward_peak
from vram_guard.core.config import ProfileConfig
from vram_guard.core.optimizers import optimizer_intermediate_memory, optimizer_memory
from vram_guard.core.profiler import profile
from vram_guard.core.trace_liveness import TraceLivenessTracker

__all__ = [
    "MemoryBreakdown",
    "ProfileConfig",
    "Report",
    "TraceLivenessTracker",
    "compute_backward_peak",
    "optimizer_intermediate_memory",
    "optimizer_memory",
    "profile",
]
