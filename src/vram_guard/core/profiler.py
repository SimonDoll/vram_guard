"""Core profiling orchestrator.

Wires together model building on the ``meta`` device, meta-device
input reconstruction, activation tracking, and memory computation to
produce a :class:`Report`.
"""

from __future__ import annotations

import dataclasses
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from torch.utils._pytree import tree_map_only

try:
    from torch.utils.flop_counter import FlopCounterMode
except ImportError:  # torch < 2.1
    FlopCounterMode = None

from vram_guard._types import _PRIMITIVE_MARKER_KEY, _PRIMITIVE_VALUE_KEY, Report
from vram_guard.builder import build_model
from vram_guard.capture import load_sample_input
from vram_guard.core._util import run_forward
from vram_guard.core.backward import SavedTensorEstimate, compute_backward_peak, estimate_saved_tensors
from vram_guard.core.checkpointing import GradientCheckpointingContext
from vram_guard.core.config import (
    ProfileConfig,
    validate_backward_mode,
    validate_output_format,
    validate_platform_overhead,
)
from vram_guard.core.devices import ensure_model_on_meta, init_meta_weights
from vram_guard.core.distributed import activation_shard_factors
from vram_guard.core.engine import memory_breakdown, per_layer_gradient_memory
from vram_guard.core.quantization import detect_format, is_packed_4bit
from vram_guard.core.trace_liveness import TraceLivenessTracker
from vram_guard.report import format_report

# Validated over-prediction bounds of the final realistic peak with the
# default platform-overhead padding. The padding is added specifically to
# avoid under-predictions caused by always-resident system VRAM overhead
# (CUDA context / kernel workspaces);
_PEAK_TOLERANCE_PCT_BY_MODE = {
    "meta": 20,
    "cpu": 25,
}


def _cast_stored_precision(model: nn.Module, dtype: torch.dtype) -> None:
    """Cast non-quantized floating-point parameters and buffers in place to *dtype*."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.is_floating_point():
                continue
            if is_packed_4bit(param) or detect_format(name, param.dtype) is not None:
                continue
            if param.dtype != dtype:
                param.data = param.data.to(dtype)
        converted_buffers: dict[int, torch.Tensor] = {}
        for module in model.modules():
            for key, buf in module._buffers.items():
                if buf is None or not buf.is_floating_point() or buf.dtype == dtype:
                    continue
                buf_id = id(buf)
                converted = converted_buffers.get(buf_id)
                if converted is None:
                    converted = buf.to(dtype)
                    converted_buffers[buf_id] = converted
                module._buffers[key] = converted


def _run_forward(model: torch.nn.Module, inputs: Any, dtype: torch.dtype | None = None) -> None:
    """Run the model forward under optional autocast, delegating dispatch to :func:`run_forward`."""
    if dtype is not None:
        with torch.autocast(device_type="cpu", dtype=dtype):
            run_forward(model, inputs)
        return
    run_forward(model, inputs)


def _run_forward_pass(
    model: nn.Module,
    inputs: Any,
    tracker: TraceLivenessTracker,
    config: ProfileConfig,
    mp_dtype: torch.dtype | None,
) -> tuple[int, dict[str, int] | None, int | None, str | None]:
    flops = None
    flops_note: str | None = None
    tracker.register_external_inputs(inputs)
    if config.include_input_in_peak:
        tracker.add_model_inputs(inputs)

    checkpoint_ctx = GradientCheckpointingContext(tracker) if config.detect_checkpointing else nullcontext()

    try:
        if FlopCounterMode is None:
            flops_note = "FLOP counting unavailable: torch.utils.flop_counter requires torch >= 2.1"
            with checkpoint_ctx, tracker.saved_tensors_context():
                _run_forward(model, inputs, dtype=mp_dtype)
        else:
            with FlopCounterMode(display=False) as flop_counter:
                with checkpoint_ctx, tracker.saved_tensors_context():
                    _run_forward(model, inputs, dtype=mp_dtype)
            try:
                flops = flop_counter.get_total_flops()
            except Exception as exc:
                flops_note = f"FLOPs counting unavailable: {exc}"
    finally:
        tracker.detach()

    activation_mem = tracker.get_activation_memory()
    per_layer_mem = tracker.per_layer_memory() if config.per_layer else None
    return activation_mem, per_layer_mem, flops, flops_note


def _simulate_backward_peak(
    estimate: SavedTensorEstimate,
    sharded_per_layer_grads: dict[str, int],
    activation_divisor: int,
    model: nn.Module,
) -> int:
    """Simulate the backward pass peak, interleaving gradient-only layers.

    Layers that saved tensors keep their exact forward-execution order in the
    residency list. Layers that own parameters but saved no tensors
    (gradient-only) carry no residency and are placed by module-registration
    order relative to the saved-tensor layers, so the reversed backward pass
    processes them in the same relative order as the forward pass.
    """
    residency = [(name, bytes_ // activation_divisor) for name, bytes_ in estimate.per_layer.items()]
    saved_names = {name for name, _ in residency}
    grad_only = [name for name in sharded_per_layer_grads if name not in saved_names]
    if not grad_only:
        return compute_backward_peak(residency, sharded_per_layer_grads)
    registration = {name: idx for idx, (name, _m) in enumerate(model.named_modules())}

    def reg_key(name: str) -> int:
        return registration.get(name, len(registration))

    grad_only.sort(key=reg_key)
    merged: list[tuple[str, int]] = []
    gi = 0
    for name, bytes_ in residency:
        while gi < len(grad_only) and reg_key(grad_only[gi]) < reg_key(name):
            merged.append((grad_only[gi], 0))
            gi += 1
        merged.append((name, bytes_))
    merged.extend((name, 0) for name in grad_only[gi:])
    return compute_backward_peak(merged, sharded_per_layer_grads)


def _estimate_saved_tensors_or_analytic(
    model: nn.Module,
    inputs: Any,
    tracker: TraceLivenessTracker,
    *,
    mode: Literal["meta", "cpu"],
    autocast_dtype: torch.dtype | None,
    disable_checkpointing: bool,
    no_flash_attn: bool,
) -> tuple[SavedTensorEstimate, Exception | None]:
    """Estimate saved-tensor memory, falling back to analytic live set if estimate fails.

    Returns ``(estimate, error)`` where ``estimate`` is always a
    :class:`SavedTensorEstimate` (never ``None``) with a populated
    ``per_layer``, so callers never guard for a missing estimate or residency.
    When the estimator raises — or yields no per-layer residency — the
    estimate is rebuilt from the tracker's live-at-forward-peak set (the
    analytic backward-peak fallback) and *error* carries the original
    exception (``None`` on success).
    """
    try:
        estimate = estimate_saved_tensors(
            model,
            inputs,
            mode=mode,
            autocast_dtype=autocast_dtype,
            disable_checkpointing=disable_checkpointing,
            no_flash_attn=no_flash_attn,
        )
    except Exception as exc:
        estimate = None
        error = exc
    else:
        error = None

    if estimate is None or not estimate.per_layer:
        live = tracker.per_layer_live_at_peak()
        estimate = SavedTensorEstimate(
            bytes_used=sum(bytes_ for _, bytes_ in live),
            per_layer=dict(live),
        )

    return estimate, error


def _backward_fallback_note(error: Exception) -> str:
    return (
        "WARNING: Backward saved-tensor estimation failed "
        f"({error}). peak_estimate falls back to the analytic backward_peak "
        "(computed from per-layer gradient bytes and the forward live set); "
        "the Activations (Backward) row is omitted."
    )


def _assemble_notes(
    config: ProfileConfig,
    tracker: TraceLivenessTracker,
    flops_note: str | None,
    backward_note: str | None,
) -> list[str]:
    checkpoint_note: str | None = None
    checkpointed = tracker.checkpointed_modules
    if config.detect_checkpointing and checkpointed:
        checkpoint_note = (
            "Model uses gradient checkpointing (detected torch.utils.checkpoint calls on: "
            + ", ".join(checkpointed)
            + "). Transient segment internals are counted at the forward peak and released "
            "when the segment completes; the saved-tensor estimate excludes them. Run with "
            "--no-checkpoint-detection to compare against a non-checkpointed accounting."
        )
    elif not config.detect_checkpointing:
        checkpoint_note = (
            "Gradient-checkpointing detection is disabled (--no-checkpoint-detection): "
            "torch.utils.checkpoint segments are accounted as if the model did not checkpoint."
        )

    sdpa_note: str | None = None
    if config.no_flash_attn:
        sdpa_note = (
            "Conservative SDPA accounting active (--no-flash-attn): the [B,H,N,N] "
            "attention-probability matrix of the scaled_dot_product_attention op "
            "family is counted as saved for backward (math-path semantics)."
        )
    elif tracker.used_sdpa_recompute:
        sdpa_note = (
            "scaled_dot_product_attention: the [B,H,N,N] attention-probability matrix "
            "is modeled as recomputed in backward (flash/mem-efficient kernel "
            "assumption), not counted as saved. Pass --no-flash-attn to force the "
            "conservative math-path counting."
        )

    notes = [note for note in (flops_note, backward_note, checkpoint_note, sdpa_note) if note]
    if config.input_mode == "sample" and config.input_sample is None:
        notes.append(
            "Sample input loaded from a pickle file; pickle can execute arbitrary code — only use trusted inputs."
        )
    if tracker.used_conservative_fallback:
        notes.append(
            "Activation liveness handled uncertain dispatch (custom autograd "
            "functions, in-place/custom ops) conservatively; "
            "activations_forward is a conservative upper bound."
        )
    return notes


# ------------------------------------------------------------------
#  Schema reconstruction helpers
# ------------------------------------------------------------------


def _parse_dtype(dtype_str: str | torch.dtype) -> torch.dtype:
    """Parse a dtype string or dtype into a :class:`torch.dtype`.

    Handles ``"torch.float32"`` (as produced by ``str(dtype)``), bare
    ``"float32"`` forms, and already-constructed :class:`torch.dtype`
    instances (returned unchanged).

    Args:
        dtype_str: Dtype string from a batch schema, or a torch.dtype.

    Returns:
        The corresponding :class:`torch.dtype`.

    Raises:
        TypeError: If *dtype_str* is neither a string nor a torch.dtype.
        AttributeError: If the dtype name does not match any PyTorch dtype
            attribute.
    """
    if isinstance(dtype_str, torch.dtype):
        return dtype_str
    if not isinstance(dtype_str, str):
        raise TypeError(f"dtype must be a torch.dtype or str, got {type(dtype_str).__name__}")
    name = dtype_str.removeprefix("torch.")
    return getattr(torch, name)


def _reconstruct_inputs(
    schema: Any,
    dtype: torch.dtype | None = None,
    device: str = "meta",
) -> Any:
    """Recursively reconstruct tensors and primitives from a schema.

    Mirrors :func:`vram_guard.capture.capture_batch_schema`: each
    ``{"shape": [...], "dtype": "..."}`` entry is converted to a tensor via
    ``torch.zeros(..., device=device)``, each primitive marker is
    converted to its default value, and nested ``dict`` / ``list`` structures
    are preserved. Zeros (not ``torch.empty``) avoid garbage values that
    crash integer-indexed ops (e.g. ``nn.Embedding``) in CPU backward mode.

    Args:
        schema: A :class:`BatchSchema` — a recursive dict / list of
            tensor descriptors and primitive markers.
        dtype: Optional mixed-precision dtype. When provided, it overrides the
            schema descriptor dtype for floating-point tensor leaves.
        device: Device for the reconstructed tensors (``"meta"`` by default;
            use ``"cpu"`` for real forward/backward estimation).

    Returns:
        A structure isomorphic to *schema* with tensor descriptors
        replaced by tensors on *device* and primitive markers replaced
        by their default values.

    Raises:
        TypeError: If a schema element is not a recognised tensor
            descriptor, primitive marker, ``dict``, or ``list``.
    """
    if isinstance(schema, dict) and "shape" in schema:
        # Leaf: tensor descriptor — {"shape": [...], "dtype": "torch.float32"}
        shape: list[int] = schema["shape"]
        dtype_str: str = schema["dtype"]
        leaf_dtype = _parse_dtype(dtype_str)
        if dtype is not None and leaf_dtype.is_floating_point:
            leaf_dtype = dtype
        return torch.zeros(*shape, dtype=leaf_dtype, device=device)
    if isinstance(schema, dict) and _PRIMITIVE_MARKER_KEY in schema:
        # Leaf: primitive marker — {"__vram_guard_primitive__": {"value": 0}}
        return schema[_PRIMITIVE_MARKER_KEY][_PRIMITIVE_VALUE_KEY]
    if isinstance(schema, dict):
        return {key: _reconstruct_inputs(value, dtype=dtype, device=device) for key, value in schema.items()}
    if isinstance(schema, list | tuple):
        return type(schema)(_reconstruct_inputs(item, dtype=dtype, device=device) for item in schema)
    raise TypeError(
        f"Unsupported schema element type: {type(schema).__name__}. "
        f"Expected tensor descriptor dict, primitive marker, nested dict, or list."
    )


# ------------------------------------------------------------------
#  Input resolution
# ------------------------------------------------------------------


def _resolve_inputs(
    config: ProfileConfig,
    dtype: torch.dtype | None = None,
    device: str = "meta",
) -> Any:
    """Resolve and validate the profiling inputs based on *config.input_mode*.

    Schema mode reconstructs the batch schema as tensors; sample mode uses
    the in-memory ``input_sample`` or loads the sample input from disk and
    moves its tensors to *device*.

    Args:
        config: A frozen :class:`ProfileConfig`.
        dtype: Optional mixed-precision dtype. When provided, floating-point
            schema inputs are reconstructed with this dtype and floating-point
            sample inputs are cast to it.
        device: Device for reconstructed tensors (``"meta"`` by default;
            use ``"cpu"`` for real forward/backward estimation).

    Returns:
        The reconstructed inputs (meta tensors for schema mode, or a sample
        with tensors moved to the meta device for sample mode).

    Raises:
        ValueError: If the input mode is unknown or required fields are
            missing.
    """
    if config.input_mode == "schema":
        if config.batch_schema is None:
            raise ValueError("batch_schema is required when input_mode='schema'.")
        return _reconstruct_inputs(config.batch_schema, dtype=dtype, device=device)

    if config.input_mode == "sample":
        sample = config.input_sample
        if sample is None:
            if config.input_path is None:
                raise ValueError("input_path or input_sample is required when input_mode='sample'.")
            sample = load_sample_input(Path(config.input_path))
        return tree_map_only(
            torch.Tensor,
            lambda t: (
                t.to(torch.device(device), dtype=dtype)
                if (dtype is not None and t.is_floating_point())
                else t.to(torch.device(device))
            ),
            sample,
        )

    raise ValueError(f"Unsupported input_mode {config.input_mode!r}. Must be 'schema' or 'sample'.")


_MIXED_PRECISION_DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _parse_mixed_precision(value: str | None) -> torch.dtype | None:
    """Normalize a mixed-precision string to a :class:`torch.dtype`.

    Accepts bf16/bfloat16, fp16/float16, fp32/float32, and ``None``.

    Args:
        value: The mixed-precision option from :class:`ProfileConfig`.

    Returns:
        The corresponding dtype, or ``None`` when mixed precision is disabled.

    Raises:
        ValueError: If *value* is not a recognized mixed-precision string.
    """
    if value is None:
        return None
    normalized = value.lower()
    if normalized not in _MIXED_PRECISION_DTYPES:
        valid = ", ".join(sorted(_MIXED_PRECISION_DTYPES))
        raise ValueError(f"Unsupported mixed_precision {value!r}. Must be one of: {valid}")
    dtype = _MIXED_PRECISION_DTYPES[normalized]
    if dtype == torch.float32:
        return None
    return dtype


def profile(config: ProfileConfig) -> Report:
    """Profile a model's VRAM usage for a given batch configuration.

    Validates the configuration, builds the model on the ``meta`` device,
    runs a forward pass with activation tracking, estimates backward
    saved-tensor memory (meta or CPU mode), and assembles a
    :class:`Report` with the memory breakdown, FLOPs, and notes.

    Args:
        config: Fully populated :class:`ProfileConfig` describing the model
            factory, batch inputs, optimizer, and profiling options.

    Returns:
        A :class:`Report` with the memory breakdown and formatted output.

    Raises:
        ValueError: If *config* combines invalid precision modes (e.g.,
            ``master_weights`` without a mixed-precision dtype), specifies a
            ``world_size`` less than 1, uses an unknown input mode, or requests
            an unsupported backward mode.
    """
    # 1. Validate configuration and determine precision modes.
    validate_output_format(config.output_format)
    validate_backward_mode(config.backward_mode)
    validate_platform_overhead(config.platform_overhead_bytes)
    if config.world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {config.world_size}")
    mp_dtype = _parse_mixed_precision(config.mixed_precision)
    if config.master_weights and mp_dtype is None:
        raise ValueError("master_weights=True requires mixed_precision (e.g. 'bf16' or 'fp16')")
    stored_mode = mp_dtype is not None and config.master_weights
    param_dtype = mp_dtype if stored_mode else None
    input_dtype = mp_dtype if stored_mode else None
    inputs = _resolve_inputs(config, dtype=input_dtype)

    # 2. Build model on meta device, compute pre-cast breakdown/gradients,
    #    then cast non-quantized params/buffers when stored_mode is active.
    with init_meta_weights():
        model = build_model(config.model_factory, config.config_path)
        ensure_model_on_meta(model)

        breakdown = memory_breakdown(
            model,
            optimizer=config.optimizer,
            dtype=param_dtype,
            master_weights=config.master_weights,
            distributed_strategy=config.distributed_strategy,
            world_size=config.world_size,
        )
        per_layer_grads = per_layer_gradient_memory(model, dtype=None)

        if stored_mode and mp_dtype is not None:
            _cast_stored_precision(model, mp_dtype)

        tracker = TraceLivenessTracker(no_flash_attn=config.no_flash_attn)
        tracker.attach(model)
        activation_mem, per_layer_mem, flops, flops_note = _run_forward_pass(model, inputs, tracker, config, mp_dtype)

    # 3. Estimate backward saved-tensor memory (meta or cpu mode).
    backward_bytes = 0
    backward_note: str | None = None
    if config.backward_mode == "meta":
        estimate, backward_error = _estimate_saved_tensors_or_analytic(
            model,
            inputs,
            tracker,
            mode="meta",
            autocast_dtype=None,
            disable_checkpointing=not config.detect_checkpointing,
            no_flash_attn=config.no_flash_attn,
        )
    elif config.backward_mode == "cpu":
        # CPU backward mode is the fallback when meta execution is unsupported
        # and directly captures tensors autograd saved during real execution.
        cpu_model = build_model(config.model_factory, config.config_path)
        if stored_mode and mp_dtype is not None:
            _cast_stored_precision(cpu_model, mp_dtype)
        cpu_inputs = _resolve_inputs(config, dtype=input_dtype, device="cpu")
        estimate, backward_error = _estimate_saved_tensors_or_analytic(
            cpu_model,
            cpu_inputs,
            tracker,
            mode="cpu",
            autocast_dtype=mp_dtype,
            no_flash_attn=config.no_flash_attn,
            disable_checkpointing=not config.detect_checkpointing,
        )
    else:
        raise ValueError(f"Unsupported backward_mode {config.backward_mode!r}. Must be 'meta' or 'cpu'.")
    if backward_error is None:
        backward_bytes = estimate.bytes_used
    else:
        backward_note = _backward_fallback_note(backward_error)

    # 4. Apply activation/gradient sharding and simulate backward peak.
    act_factors = activation_shard_factors(config.distributed_strategy, config.world_size)
    sharded_per_layer_grads = {name: bytes_ // act_factors.gradient_divisor for name, bytes_ in per_layer_grads.items()}

    backward_peak = _simulate_backward_peak(estimate, sharded_per_layer_grads, act_factors.activation_divisor, model)
    tracker.finalize_forward()

    if per_layer_mem is not None:
        per_layer_mem = {name: bytes_ // act_factors.activation_divisor for name, bytes_ in per_layer_mem.items()}

    # MemoryBreakdown is frozen; replace returns an updated copy
    breakdown = dataclasses.replace(
        breakdown,
        activations_forward=activation_mem // act_factors.activation_divisor,
        activations_backward=backward_bytes // act_factors.activation_divisor,
        peak_tolerance_pct=_PEAK_TOLERANCE_PCT_BY_MODE[config.backward_mode],
        flops=flops,
        per_layer_memory=per_layer_mem,
        backward_peak=backward_peak,
        platform_overhead=config.platform_overhead_bytes,
    )

    notes = _assemble_notes(config, tracker, flops_note, backward_note)
    report = Report(breakdown=breakdown, notes=notes)
    formatted = format_report(report, format=config.output_format)
    return dataclasses.replace(report, formatted_output=formatted)
