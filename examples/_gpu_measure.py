"""Measurement helpers for the GPU example notebooks.

These helpers exercise a real CUDA/ROCm device: they run an actual
forward/backward/optimizer step and query PyTorch's allocator stats
(``torch.cuda``) to report the peak VRAM used.  Only ``torch.cuda`` is used
for measurement — no vendor SMI library (``pynvml``/``amdsmi``) is imported,
so this module works identically on NVIDIA CUDA and AMD ROCm builds and
imports cleanly on CPU-only machines.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn


def require_gpu() -> None:
    """Ensure a CUDA-capable GPU is available, or fail with instructions.

    Raises:
        RuntimeError: When ``torch.cuda.is_available()`` is false, telling the
            user to run in a GPU-enabled environment/devcontainer and to
            install ``vram_guard[gpu_nvidia]`` for NVIDIA CUDA or
            ``vram_guard[gpu_amd]`` for AMD ROCm.
    """
    if torch.cuda.is_available():
        return
    raise RuntimeError(
        "No GPU detected. These notebooks need a real CUDA/ROCm device. "
        "Run them in a GPU-enabled environment or devcontainer, and install "
        "the matching extra: 'vram_guard[gpu_nvidia]' for NVIDIA CUDA or "
        "'vram_guard[gpu_amd]' for AMD ROCm."
    )


def run_training_step(
    model: nn.Module,
    inputs: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> None:
    """Run one forward / backward / optimizer step on the CUDA device.

    Mirrors what :func:`vram_guard.profile` models: parameters, gradients,
    optimizer states, and activations all live on the GPU for the duration of
    the step.  *model* and *inputs* must already be on ``cuda``.
    """
    model.zero_grad(set_to_none=True)
    output = model(inputs)
    loss = criterion(output, torch.zeros_like(output))
    loss.backward()
    optimizer.step()


def measure_peak_allocated(fn: Callable[[], Any]) -> int:
    """Run *fn* and return the peak CUDA memory allocated in bytes.

    A warmup call first populates the CUDA workspace and the caching
    allocator's block pools, then the peak counter is reset so the measured
    run reflects steady-state allocation only.
    """
    fn()  # warmup: populate CUDA workspace and allocator caches
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    return torch.cuda.max_memory_allocated()
