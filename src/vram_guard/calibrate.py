"""GPU calibration core for ``vguard calibrate``.

Runs a real forward (+ backward) pass on a CUDA/ROCm GPU, measures the peak
allocated/reserved memory, and compares it against the analytical estimate
from :func:`vram_guard.core.profiler.profile`.

This module is deliberately NOT imported at package import time — the CLI
imports it lazily inside the ``calibrate`` command, so a CPU-only install
never touches ``torch.cuda`` unless the user explicitly runs calibration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils._pytree import tree_map_only

from vram_guard._types import ProfileConfig
from vram_guard.builder import build_model
from vram_guard.capture import load_sample_input
from vram_guard.core.profiler import _reconstruct_inputs, profile


class CalibrationError(RuntimeError):
    """Raised when calibration cannot run (e.g. no CUDA/ROCm GPU available)."""


def run_calibration(config: ProfileConfig) -> dict[str, Any]:
    """Measure real GPU memory and compare it against the analytical estimate.

    Builds the model and inputs on ``cuda``, runs a real forward pass and a
    backward pass, records ``torch.cuda`` peak statistics, then runs
    :func:`profile` for the analytical breakdown. Returns a JSON-serializable
    diff report with ``device``, ``measured``, ``estimated``, and ``ratio``
    keys.

    Args:
        config: Profiling configuration (model factory, input mode, optimizer).

    Returns:
        A dict of the form::

            {
                "device": <torch.cuda.get_device_name(0)>,
                "measured": {"peak_allocated": int, "peak_reserved": int,
                             "forward": int, "backward": int},
                "estimated": {<profile breakdown fields>},
                "ratio": {<component: measured / estimated>},
            }

    Raises:
        CalibrationError: If no CUDA/ROCm GPU is available.
    """
    if not torch.cuda.is_available():
        raise CalibrationError("calibration requires a CUDA/ROCm GPU (torch.cuda.is_available() is False)")

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)

    model = build_model(config.model_factory, config.config_path).to(device)
    inputs = _resolve_inputs(config, device)

    torch.cuda.reset_peak_memory_stats()
    output = _run_forward(model, inputs)
    forward_peak = torch.cuda.max_memory_allocated()

    loss = _as_scalar_loss(output)
    loss.backward()
    backward_peak = torch.cuda.max_memory_allocated()
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    report = profile(config)
    breakdown = report.breakdown

    estimated: dict[str, Any] = {
        "parameters": breakdown.parameters,
        "gradients": breakdown.gradients,
        "optimizer_states": breakdown.optimizer_states,
        "optimizer_intermediates": breakdown.optimizer_intermediates,
        "activations_forward": breakdown.activations_forward,
        "activations_backward": breakdown.activations_backward,
        "master_weights": breakdown.master_weights,
        "total": breakdown.total,
        "peak_estimate": breakdown.peak_estimate,
    }
    if breakdown.per_layer_memory is not None:
        estimated["per_layer"] = breakdown.per_layer_memory

    measured = {
        "peak_allocated": peak_allocated,
        "peak_reserved": peak_reserved,
        "forward": forward_peak,
        "backward": backward_peak,
    }

    ratio = {
        "peak_allocated": _ratio(peak_allocated, breakdown.peak_estimate),
        "peak_reserved": _ratio(peak_reserved, breakdown.peak_estimate),
    }

    return {"device": device_name, "measured": measured, "estimated": estimated, "ratio": ratio}


# ------------------------------------------------------------------
#  Helpers
# ------------------------------------------------------------------


def _resolve_inputs(config: ProfileConfig, device: torch.device) -> Any:
    """Reconstruct real inputs on *device* from the config's input mode."""
    if config.input_mode == "schema":
        if config.batch_schema is None:
            raise ValueError("batch_schema is required when input_mode='schema'.")
        return _reconstruct_inputs(config.batch_schema, device=str(device))
    if config.input_mode == "sample":
        if config.input_path is None:
            raise ValueError("input_path is required when input_mode='sample'.")
        sample = config.input_sample
        if sample is None:
            sample = load_sample_input(Path(config.input_path))
        return tree_map_only(torch.Tensor, lambda t: t.to(device), sample)
    raise ValueError(f"Unsupported input_mode {config.input_mode!r}. Must be 'schema' or 'sample'.")


def _run_forward(model: nn.Module, inputs: Any) -> Any:
    """Run the model forward, dispatching on the reconstructed input shape."""
    if isinstance(inputs, torch.Tensor):
        return model(inputs)
    if isinstance(inputs, list | tuple):
        return model(*inputs)
    if isinstance(inputs, dict):
        return model(**inputs)
    raise TypeError(f"Unsupported reconstructed input type: {type(inputs).__name__}")


def _as_scalar_loss(output: Any) -> torch.Tensor:
    """Reduce a model output (tensor / tuple / dict of tensors) to a scalar loss."""
    tensors = _collect_tensors(output)
    if not tensors:
        raise TypeError(f"Unsupported model output type: {type(output).__name__}")
    total = tensors[0].sum()
    for tensor in tensors[1:]:
        total = total + tensor.sum()
    return total


def _collect_tensors(value: Any) -> list[torch.Tensor]:
    """Recursively collect every tensor in a nested output structure."""
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, list | tuple):
        collected: list[torch.Tensor] = []
        for item in value:
            collected.extend(_collect_tensors(item))
        return collected
    if isinstance(value, dict):
        collected = []
        for item in value.values():
            collected.extend(_collect_tensors(item))
        return collected
    return []


def _ratio(measured: int, estimated: int) -> float | None:
    """Return ``measured / estimated`` rounded to 3 decimals, or ``None`` when *estimated* is 0."""
    if estimated == 0:
        return None
    return round(measured / estimated, 3)
