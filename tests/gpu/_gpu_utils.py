"""Measurement helpers for GPU comparison tests.

These helpers exercise a real CUDA/ROCm device: they run an actual
forward/backward/optimizer step and query both PyTorch's allocator stats and
the vendor SMI (``pynvml`` on NVIDIA, ``amdsmi`` on AMD ROCm).  The vendor
libraries are imported lazily so this module imports cleanly on CPU-only
machines.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn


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


def device_vram_used() -> int:
    """Return the device VRAM currently used, in bytes.

    Dispatches to ``amdsmi`` on ROCm builds of PyTorch and to ``pynvml``
    otherwise.  The vendor library is imported lazily inside the chosen
    branch so this function never fails merely because the other vendor
    library is absent.
    """
    if torch.version.hip is not None:
        return _rocm_vram_used()
    return _nvidia_vram_used()


def model_parameter_bytes(model: nn.Module) -> int:
    """Return the total bytes of all parameter storage in *model*."""
    return sum(p.numel() * p.element_size() for p in model.parameters())


def _nvidia_vram_used() -> int:
    """Query the NVIDIA driver for device-0 VRAM usage via ``pynvml``."""
    import pynvml  # pyright: ignore[reportMissingImports]  # optional: only installed with the gpu_nvidia extra

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
    finally:
        pynvml.nvmlShutdown()


def _rocm_vram_used() -> int:
    """Query the ROCm driver for device-0 VRAM usage via ``amdsmi``."""
    import amdsmi  # pyright: ignore[reportMissingImports]  # optional: only installed with the gpu_amd extra

    amdsmi.amdsmi_init()
    try:
        # Newer amdsmi releases name this ``amdsmi_get_processor_handles``;
        # older releases kept the ``amdsmi_get_gpu_handles`` alias.  The
        # fallback must be a second getattr, not a default argument: the
        # default is evaluated eagerly and amdsmi v7 dropped the old name.
        get_handles = getattr(amdsmi, "amdsmi_get_processor_handles", None)
        if get_handles is None:
            get_handles = getattr(amdsmi, "amdsmi_get_gpu_handles")
        info = amdsmi.amdsmi_get_gpu_vram_usage(get_handles()[0])
        # amdsmi reports VRAM usage in MiB, not bytes; convert so that
        # ``device_vram_used`` honors its documented "in bytes" contract.
        return int(info["vram_used"]) * 1024 * 1024
    finally:
        amdsmi.amdsmi_shut_down()
