"""Core profiling orchestrator.

Wires together model building on the ``meta`` device, meta-device
input reconstruction, activation tracking, and memory computation to
produce a :class:`Report`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch
from torch.utils._pytree import tree_map_only
from torch.utils.flop_counter import FlopCounterMode

from vram_guard._types import Report
from vram_guard.builder import build_model
from vram_guard.capture import load_sample_input
from vram_guard.core.config import ProfileConfig, validate_output_format
from vram_guard.core.devices import init_meta_weights
from vram_guard.core.engine import memory_breakdown
from vram_guard.core.hooks import ActivationTracker
from vram_guard.report import format_report


def profile(config: ProfileConfig) -> Report:
    """Profile a model's VRAM usage for a given batch configuration.

    Builds the model on the ``meta`` device, reconstructs placeholder
    inputs from a batch schema or a pickled sample, runs a forward pass
    with activation tracking, computes parameter / gradient / optimizer /
    activation memory, and returns a formatted :class:`Report`.

    Args:
        config: Profiling configuration specifying the model factory,
            input mode, and optimizer/output format.

    Returns:
        A :class:`Report` with the full memory breakdown and formatted
        output string.

    Raises:
        ValueError: If the optimizer is unsupported, the output format
            is invalid, or the input configuration is inconsistent.
        ImportError: If the model factory module cannot be imported.
        AttributeError: If the factory function does not exist.
    """
    # 1. Validate output format and input mode consistency.
    validate_output_format(config.output_format)
    inputs = _resolve_inputs(config)

    # 2. Build the model and run the forward pass inside the meta-device
    #    context so every parameter and intermediate activation lands on
    #    ``torch.device("meta")``.
    with init_meta_weights():
        model = build_model(config.model_factory, config.config_path)

        tracker = ActivationTracker(mode=config.activation_mode)
        tracker.attach(model)
        try:
            _run_forward(model, inputs)
        finally:
            tracker.detach()
        activation_mem = tracker.get_activation_memory()

        flops = None
        flops_note: str | None = None
        try:
            with FlopCounterMode(display=False) as flop_counter:
                _run_forward(model, inputs)
            flops = flop_counter.get_total_flops()
        except Exception as exc:
            flops_note = f"FLOPs counting unavailable: {exc}"

    # 3. Compute parameter / gradient / optimizer memory and splice
    #    in the activation count.
    breakdown = memory_breakdown(model, optimizer=config.optimizer)
    breakdown = dataclasses.replace(breakdown, activations=activation_mem, flops=flops)

    # 4. Format and return the report.
    notes = [flops_note] if flops_note else []
    report = Report(breakdown=breakdown, notes=notes)
    formatted = format_report(report, format=config.output_format)
    return dataclasses.replace(report, formatted_output=formatted)


# ------------------------------------------------------------------
#  Input resolution
# ------------------------------------------------------------------


def _resolve_inputs(config: ProfileConfig) -> Any:
    """Resolve and validate the profiling inputs based on *config.input_mode*.

    :param config: A frozen :class:`ProfileConfig`.
    :returns: The reconstructed inputs (meta tensors for schema mode, or
        a sample with tensors moved to the meta device for sample mode).
    :raises ValueError: If the input mode is unknown or required fields
        are missing.
    """
    if config.input_mode == "schema":
        if config.batch_schema is None:
            raise ValueError("batch_schema is required when input_mode='schema'.")
        return _reconstruct_inputs(config.batch_schema)

    if config.input_mode == "sample":
        if config.input_path is None:
            raise ValueError("input_path is required when input_mode='sample'.")
        sample = config.input_sample
        if sample is None:
            sample = load_sample_input(Path(config.input_path))
        return tree_map_only(
            torch.Tensor,
            lambda t: t.to(torch.device("meta")),
            sample,
        )

    raise ValueError(f"Unsupported input_mode {config.input_mode!r}. Must be 'schema' or 'sample'.")


def _run_forward(model: torch.nn.Module, inputs: Any) -> None:
    if isinstance(inputs, torch.Tensor):
        model(inputs)
    elif isinstance(inputs, list | tuple):
        model(*inputs)
    elif isinstance(inputs, dict):
        model(inputs)
    else:
        raise TypeError(f"Unsupported reconstructed input type: {type(inputs).__name__}")


# ------------------------------------------------------------------
#  Schema reconstruction helpers
# ------------------------------------------------------------------


_PRIMITIVE_MARKER_KEY = "__vram_guard_primitive__"


def _reconstruct_inputs(schema: Any) -> Any:
    """Recursively reconstruct meta-device tensors and primitives from a schema.

    Mirrors :func:`vram_guard.capture.capture_batch_schema`: each
    ``{"shape": [...], "dtype": "..."}`` entry is converted to a meta-device
    tensor via ``torch.empty(..., device="meta")``, each primitive marker is
    converted to its default value, and nested ``dict`` / ``list`` structures
    are preserved.

    Args:
        schema: A :class:`BatchSchema` — a recursive dict / list of
            tensor descriptors and primitive markers.

    Returns:
        A structure isomorphic to *schema* with tensor descriptors
        replaced by meta-device tensors and primitive markers replaced
        by their default values.

    Raises:
        TypeError: If a schema element is not a recognised tensor
            descriptor, primitive marker, ``dict``, or ``list``.
    """
    if isinstance(schema, dict) and "shape" in schema:
        # Leaf: tensor descriptor — {"shape": [...], "dtype": "torch.float32"}
        shape: list[int] = schema["shape"]
        dtype_str: str = schema["dtype"]
        dtype = _parse_dtype(dtype_str)
        return torch.empty(*shape, dtype=dtype, device="meta")
    if isinstance(schema, dict) and _PRIMITIVE_MARKER_KEY in schema:
        # Leaf: primitive marker — {"__vram_guard_primitive__": {"value": 0}}
        return schema[_PRIMITIVE_MARKER_KEY]["value"]
    if isinstance(schema, dict):
        return {key: _reconstruct_inputs(value) for key, value in schema.items()}
    if isinstance(schema, list | tuple):
        return type(schema)(_reconstruct_inputs(item) for item in schema)
    raise TypeError(
        f"Unsupported schema element type: {type(schema).__name__}. "
        f"Expected tensor descriptor dict, primitive marker, nested dict, or list."
    )


def _parse_dtype(dtype_str: str) -> torch.dtype:
    """Parse a dtype string into a :class:`torch.dtype`.

    Handles both ``"torch.float32"`` (as produced by ``str(dtype)``)
    and bare ``"float32"`` forms.

    Args:
        dtype_str: Dtype string from a batch schema.

    Returns:
        The corresponding :class:`torch.dtype`.

    Raises:
        AttributeError: If the dtype name does not match any PyTorch
            dtype attribute.
    """
    name = dtype_str.removeprefix("torch.") if isinstance(dtype_str, str) else dtype_str
    return getattr(torch, name)
