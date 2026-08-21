"""Core profiling orchestrator.

Wires together model building on the ``meta`` device, meta-device
input reconstruction, activation tracking, and memory computation to
produce a :class:`Report`.
"""

from __future__ import annotations

import dataclasses
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.utils._pytree import tree_map_only

try:
    from torch.utils.flop_counter import FlopCounterMode
except ImportError:  # torch < 2.1
    FlopCounterMode = None

from vram_guard._types import Report
from vram_guard.builder import build_model
from vram_guard.capture import load_sample_input
from vram_guard.core._util import run_forward
from vram_guard.core.backward import SavedTensorEstimate, estimate_saved_tensors_cpu, estimate_saved_tensors_meta
from vram_guard.core.backward_peak import compute_backward_peak
from vram_guard.core.checkpointing import GradientCheckpointingContext
from vram_guard.core.config import (
    ProfileConfig,
    validate_backward_mode,
    validate_no_flash_attn,
    validate_output_format,
    validate_platform_overhead,
)
from vram_guard.core.devices import ensure_model_on_meta, init_meta_weights
from vram_guard.core.distributed import activation_shard_factors
from vram_guard.core.engine import memory_breakdown, per_layer_gradient_memory
from vram_guard.core.trace_liveness import TraceLivenessTracker
from vram_guard.report import format_report

# Validated over-prediction bounds of the final realistic peak with the
# default platform-overhead padding. The padding is added specifically to
# avoid under-predictions caused by always-resident system VRAM overhead
# (CUDA context / kernel workspaces); with it, the estimate over-predicts
# only and never under-predicts in the tested matrix.
_PEAK_TOLERANCE_PCT_META = 20
_PEAK_TOLERANCE_PCT_CPU = 25
_PEAK_TOLERANCE_PCT_BY_MODE = {
    "meta": _PEAK_TOLERANCE_PCT_META,
    "cpu": _PEAK_TOLERANCE_PCT_CPU,
}


def profile(config: ProfileConfig) -> Report:
    """Profile a model's VRAM usage for a given batch configuration.

    Builds the model on the ``meta`` device, reconstructs placeholder
    inputs from a batch schema or a pickled sample, runs a forward pass
    with activation tracking, computes parameter / gradient / optimizer /
    activation memory, and returns a formatted :class:`Report`.

    The backward peak is simulated from the per-layer gradient bytes and the
    tracker's live set at the forward peak (see
    :meth:`TraceLivenessTracker.per_layer_live_at_peak`).  When uncertain
    dispatch is encountered (custom autograd functions, in-place/custom ops),
    the affected storages are retained conservatively and a note is appended
    to the report, consistent with the upper-bound contract.

    Args:
        config: Profiling configuration specifying the model factory,
            input mode, and optimizer/output format.

    Returns:
        A :class:`Report` with the full memory breakdown and formatted
        output string.

    Raises:
        ValueError: If the optimizer is unsupported, the output format
            is invalid, the input configuration is inconsistent, the
            backward mode is unknown, or ``master_weights=True`` is
            combined with no effective mixed-precision dtype.
        ImportError: If the model factory module cannot be imported.
        AttributeError: If the factory function does not exist.
    """
    # 1. Validate output format, backward mode, and input mode consistency.
    validate_output_format(config.output_format)
    validate_backward_mode(config.backward_mode)
    validate_no_flash_attn(config.no_flash_attn, config.backward_mode)
    validate_platform_overhead(config.platform_overhead_bytes)
    mp_dtype = _parse_mixed_precision(config.mixed_precision)
    if config.master_weights and mp_dtype is None:
        raise ValueError("master_weights=True requires mixed_precision (e.g. 'bf16' or 'fp16')")
    stored_mode = mp_dtype is not None and config.master_weights
    param_dtype = mp_dtype if stored_mode else None
    input_dtype = mp_dtype if stored_mode else None
    inputs = _resolve_inputs(config, dtype=input_dtype)

    # 2. Build the model and run the forward pass inside the meta-device
    #    context so every parameter and intermediate activation lands on
    #    ``torch.device("meta")``.
    with init_meta_weights():
        model = build_model(config.model_factory, config.config_path)
        ensure_model_on_meta(model)

        tracker = TraceLivenessTracker(no_flash_attn=config.no_flash_attn)
        tracker.attach(model)
        flops = None
        flops_note: str | None = None
        # Record the external input batch's storage keys so the saved-tensor
        # pin below skips it: autograd saves the input for the backward pass,
        # but it must only count toward the forward peak when the user opted
        # in via include_input_in_peak (the top-level module is never a leaf,
        # so the input would otherwise be invisible to the tracker despite
        # being resident for the whole forward).
        tracker.register_external_inputs(inputs)
        if config.include_input_in_peak:
            tracker.add_model_inputs(inputs)
        # Gradient-checkpointing detection is always on: the patched
        # torch.utils.checkpoint marks checkpointed segments on the tracker,
        # which accounts their transient internals correctly.  With
        # detect_checkpointing=False the patch is skipped entirely, so the
        # model is accounted as if it did not use checkpointing.
        checkpoint_ctx = GradientCheckpointingContext(tracker) if config.detect_checkpointing else nullcontext()
        try:
            if FlopCounterMode is None:
                flops_note = "FLOP counting unavailable: torch.utils.flop_counter requires torch >= 2.1"
                with checkpoint_ctx:
                    with tracker.saved_tensors_context():
                        _run_forward(model, inputs, dtype=mp_dtype)
            else:
                try:
                    with FlopCounterMode(display=False) as flop_counter:
                        with checkpoint_ctx:
                            with tracker.saved_tensors_context():
                                _run_forward(model, inputs, dtype=mp_dtype)
                    flops = flop_counter.get_total_flops()
                except Exception as exc:
                    flops_note = f"FLOPs counting unavailable: {exc}"
        finally:
            tracker.detach()
        activation_mem = tracker.get_activation_memory()
        per_layer_mem = tracker.per_layer_memory() if config.per_layer else None

        # 3. Estimate backward saved-tensor memory on the meta device. Must
        #    stay inside the meta context so intermediate tensors are shape-only.
        #    With detection disabled, the estimate neutralizes the model's
        #    torch.utils.checkpoint calls so it reflects the non-checkpointed
        #    accounting, matching the forward pass above.
        backward_bytes = 0
        backward_note: str | None = None
        estimate: SavedTensorEstimate | None = None
        if config.backward_mode == "meta":
            try:
                estimate = estimate_saved_tensors_meta(
                    model,
                    inputs,
                    disable_checkpointing=not config.detect_checkpointing,
                    no_flash_attn=config.no_flash_attn,
                )
                backward_bytes = estimate.bytes_used
            except Exception as exc:
                backward_note = (
                    "WARNING: Backward saved-tensor estimation failed "
                    f"({exc}). peak_estimate falls back to the analytic backward_peak "
                    "(computed from per-layer gradient bytes and the forward live set); "
                    "the Activations (Backward) row is omitted."
                )

    # 4. For ``backward_mode="cpu"``, build a real CPU model and inputs and
    #    run an actual forward+backward pass to measure saved tensors.
    if config.backward_mode == "cpu":
        cpu_model = build_model(config.model_factory, config.config_path)
        if stored_mode and mp_dtype is not None:
            cpu_model = cpu_model.to(mp_dtype)
        cpu_inputs = _resolve_inputs(config, dtype=input_dtype, device="cpu")
        estimate = estimate_saved_tensors_cpu(cpu_model, cpu_inputs, autocast_dtype=mp_dtype)
        backward_bytes = estimate.bytes_used

    # 5. Compute parameter / gradient / optimizer memory and splice
    #    in the activation and backward counts. The backward peak is
    #    simulated from the per-layer gradient bytes and the forward
    #    execution order recorded by the tracker.
    breakdown = memory_breakdown(
        model,
        optimizer=config.optimizer,
        dtype=param_dtype,
        master_weights=config.master_weights,
        distributed_strategy=config.distributed_strategy,
        world_size=config.world_size,
    )
    per_layer_grads = per_layer_gradient_memory(model, dtype=None)
    # Activation terms are runtime measurements, so they are sharded here —
    # not in apply_sharding, which only models the static parameter/gradient/
    # optimizer components. The backward simulation runs on the per-rank live
    # activations and per-layer gradients, so the returned peak is already
    # per-device: TP/PP divide both inputs (the peak scales exactly), while
    # ZeRO-2/3 and FSDP divide only the gradients and keep activations full
    # (the peak is recomputed over the mixed trajectory, which a scalar
    # division of the unsharded peak cannot express).
    act_factors = activation_shard_factors(config.distributed_strategy, config.world_size)
    sharded_per_layer_grads = {name: bytes_ // act_factors.gradient_divisor for name, bytes_ in per_layer_grads.items()}
    # Backward peak: simulate over the per-layer SAVED-TENSOR residency
    # (deduplicated, in forward execution order) — the tensors the backward
    # pass actually holds and frees layer-by-layer. This is the accurate
    # resident set for the backward phase. Fall back to the tracker's
    # live-at-forward-peak set only when the saved-tensor estimate is
    # unavailable (estimation failed, or the estimate carries no per-layer
    # residency).
    saved_residency = estimate.per_layer if estimate is not None else None
    if saved_residency:
        residency = [(name, bytes_ // act_factors.activation_divisor) for name, bytes_ in saved_residency.items()]
        # Layers whose only saved tensors were parameters/buffers (excluded
        # from the saved-tensor estimate) are absent from the residency but
        # still produce gradients during the backward pass; append them with
        # zero resident bytes so the simulation walks them in reverse order
        # (processed first) and accumulates their gradients.
        present = {name for name, _ in residency}
        for name in sharded_per_layer_grads:
            if name not in present:
                residency.append((name, 0))
    else:
        live_at_peak = tracker.per_layer_live_at_peak()
        residency = [(name, bytes_ // act_factors.activation_divisor) for name, bytes_ in live_at_peak]
    backward_peak = compute_backward_peak(residency, sharded_per_layer_grads)
    # The live-at-peak snapshot is read above; finalize the tracker's per-run
    # live state so the profiler's tracker stays single-run.
    tracker.finalize_forward()
    if per_layer_mem is not None:
        per_layer_mem = {name: bytes_ // act_factors.activation_divisor for name, bytes_ in per_layer_mem.items()}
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

    # 6. Format and return the report.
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
    if tracker.used_conservative_fallback:
        notes.append(
            "Activation liveness handled uncertain dispatch (custom autograd "
            "functions, in-place/custom ops) conservatively; "
            "activations_forward is a conservative upper bound."
        )
    report = Report(breakdown=breakdown, notes=notes)
    formatted = format_report(report, format=config.output_format)
    return dataclasses.replace(report, formatted_output=formatted)


# ------------------------------------------------------------------
#  Input resolution
# ------------------------------------------------------------------


def _resolve_inputs(
    config: ProfileConfig,
    dtype: torch.dtype | None = None,
    device: str = "meta",
) -> Any:
    """Resolve and validate the profiling inputs based on *config.input_mode*.

    :param config: A frozen :class:`ProfileConfig`.
    :param dtype: Optional mixed-precision dtype. When provided, schema inputs
        are reconstructed with this dtype and sample inputs are cast to it.
    :param device: Device for reconstructed tensors (``"meta"`` by default;
        use ``"cpu"`` for real forward/backward estimation).
    :returns: The reconstructed inputs (meta tensors for schema mode, or
        a sample with tensors moved to the meta device for sample mode).
    :raises ValueError: If the input mode is unknown or required fields
        are missing.
    """
    if config.input_mode == "schema":
        if config.batch_schema is None:
            raise ValueError("batch_schema is required when input_mode='schema'.")
        return _reconstruct_inputs(config.batch_schema, dtype=dtype, device=device)

    if config.input_mode == "sample":
        if config.input_path is None:
            raise ValueError("input_path is required when input_mode='sample'.")
        sample = config.input_sample
        if sample is None:
            sample = load_sample_input(Path(config.input_path))
        return tree_map_only(
            torch.Tensor,
            lambda t: t.to(torch.device(device), dtype=dtype),
            sample,
        )

    raise ValueError(f"Unsupported input_mode {config.input_mode!r}. Must be 'schema' or 'sample'.")


def _run_forward(model: torch.nn.Module, inputs: Any, dtype: torch.dtype | None = None) -> None:
    """Run the model forward under optional autocast, delegating dispatch to :func:`run_forward`."""
    if dtype is not None:
        with torch.autocast(device_type="cpu", dtype=dtype):
            run_forward(model, inputs)
        return
    run_forward(model, inputs)


# ------------------------------------------------------------------
#  Schema reconstruction helpers
# ------------------------------------------------------------------


_PRIMITIVE_MARKER_KEY = "__vram_guard_primitive__"


def _reconstruct_inputs(
    schema: Any,
    dtype: torch.dtype | None = None,
    device: str = "meta",
) -> Any:
    """Recursively reconstruct tensors and primitives from a schema.

    Mirrors :func:`vram_guard.capture.capture_batch_schema`: each
    ``{"shape": [...], "dtype": "..."}`` entry is converted to a tensor via
    ``torch.empty(..., device=device)``, each primitive marker is
    converted to its default value, and nested ``dict`` / ``list`` structures
    are preserved.

    Args:
        schema: A :class:`BatchSchema` — a recursive dict / list of
            tensor descriptors and primitive markers.
        dtype: Optional mixed-precision dtype. When provided, it overrides the
            schema descriptor dtype for tensor leaves.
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
        if dtype is not None:
            leaf_dtype = dtype
        return torch.empty(*shape, dtype=leaf_dtype, device=device)
    if isinstance(schema, dict) and _PRIMITIVE_MARKER_KEY in schema:
        # Leaf: primitive marker — {"__vram_guard_primitive__": {"value": 0}}
        return schema[_PRIMITIVE_MARKER_KEY]["value"]
    if isinstance(schema, dict):
        return {key: _reconstruct_inputs(value, dtype=dtype, device=device) for key, value in schema.items()}
    if isinstance(schema, list | tuple):
        return type(schema)(_reconstruct_inputs(item, dtype=dtype, device=device) for item in schema)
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
        ValueError: If *value* is not a recognised mixed-precision string.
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
