"""vram_guard — PyTorch VRAM profiler.

Estimate training memory on CPU via meta device.
"""

from __future__ import annotations

import importlib.metadata

from vram_guard._types import BatchSchema, MemoryBreakdown, ProfileConfig, Report
from vram_guard.builder import build_model
from vram_guard.capture import (
    capture_batch_schema,
    create_batch_schema,
    load_batch_schema,
    load_sample_input,
    save_batch_schema,
    save_sample_input,
)
from vram_guard.core.profiler import profile
from vram_guard.report import format_report

try:
    __version__ = importlib.metadata.version("vram_guard")
except importlib.metadata.PackageNotFoundError:
    # Source-tree / non-installed development checkout: no distribution metadata.
    __version__ = "0.0.0.dev0"

__all__ = [
    "BatchSchema",
    "MemoryBreakdown",
    "ProfileConfig",
    "Report",
    "__version__",
    "build_model",
    "capture_batch_schema",
    "create_batch_schema",
    "format_report",
    "load_batch_schema",
    "load_sample_input",
    "profile",
    "save_batch_schema",
    "save_sample_input",
]
