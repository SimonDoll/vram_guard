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
import torch.nn.functional as F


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


def measure_phase_peaks_steady(
    model: nn.Module,
    build_inputs: Callable[[], tuple[Any, Any]],
    optimizer: torch.optim.Optimizer,
    steps: int = 10,
) -> tuple[int, int, int, int, int, int, int, int, dict[str, Any]]:
    """Measure steady-state per-phase memory deltas with optimizer warmup.

    AdamW (and most optimizers) create their state lazily on the first
    ``optimizer.step()``, so a base reading taken before any step sees only
    parameters.  This helper runs warmup steps until the optimizer state is
    fully populated (``len(optimizer.state) == len(model.parameters())``, or
    the state count stops growing for parameters that never receive
    gradients), then captures the steady-state base after
    ``zero_grad(set_to_none=True)`` and records per-phase deltas
    (``max_memory_allocated() - base``) for forward / backward / optimizer
    step.

    *build_inputs* returns ``(inputs, targets)``; the loss is derived from the
    model output shape (DETR-style dict, HF ``.logits``, or plain tensor).
    *model* and the built inputs must already be on ``cuda``.

    Returns ``(base, fwd_delta, bwd_delta, step_delta, fwd_reserved,
    bwd_reserved, step_reserved, vendor_used, metadata)`` where the deltas
    are bytes above *base* and *metadata* carries device name, torch version,
    batch, dtype, and the warmup step count.
    """
    param_count = len(list(model.parameters()))
    warmup_steps = 0
    prev_state_count = -1
    for _ in range(steps):
        _run_full_step(model, build_inputs, optimizer)
        warmup_steps += 1
        state_count = len(optimizer.state)
        if state_count >= param_count:
            break
        if state_count == prev_state_count and state_count > 0:
            break  # stable: no new state created (params without gradients)
        prev_state_count = state_count

    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()

    torch.cuda.reset_peak_memory_stats()
    x, y = build_inputs()
    out = model(x)
    fwd_delta = torch.cuda.max_memory_allocated() - base
    fwd_reserved = torch.cuda.max_memory_reserved()

    torch.cuda.reset_peak_memory_stats()
    loss = _loss_for(out, y)
    loss.backward()
    bwd_delta = torch.cuda.max_memory_allocated() - base
    bwd_reserved = torch.cuda.max_memory_reserved()

    torch.cuda.reset_peak_memory_stats()
    optimizer.step()
    step_delta = torch.cuda.max_memory_allocated() - base
    step_reserved = torch.cuda.max_memory_reserved()

    torch.cuda.synchronize()
    vendor_used = device_vram_used()

    metadata: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "batch": int(x.shape[0]),
        "dtype": str(x.dtype),
        "num_params": model_parameter_bytes(model),
        "warmup_steps_required": warmup_steps,
        "optimizer_state_count": len(optimizer.state),
        "base_reserved": base_reserved,
    }
    return (base, fwd_delta, bwd_delta, step_delta, fwd_reserved, bwd_reserved, step_reserved, vendor_used, metadata)


def _run_full_step(
    model: nn.Module,
    build_inputs: Callable[[], tuple[Any, Any]],
    optimizer: torch.optim.Optimizer,
) -> None:
    """Run one forward / backward / optimizer step with derived loss."""
    optimizer.zero_grad(set_to_none=True)
    x, y = build_inputs()
    out = model(x)
    loss = _loss_for(out, y)
    loss.backward()
    optimizer.step()


def _loss_for(out: Any, y: Any) -> torch.Tensor:
    """Build a loss from the model output shape (DETR dict, HF logits, tensor)."""
    if isinstance(out, dict) and "pred_logits" in out:
        logits = out["pred_logits"].flatten(0, 1)
        boxes = out["pred_boxes"].flatten(0, 1)
        labels, box_targets = y
        return F.cross_entropy(logits, labels.flatten()) + F.l1_loss(boxes, box_targets.flatten(0, 1))
    logits = getattr(out, "logits", None)
    if logits is not None:
        return F.cross_entropy(logits, y)
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"Unsupported model output type: {type(out).__name__}")
    return F.mse_loss(out, torch.zeros_like(out))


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
