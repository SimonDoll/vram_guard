"""Backward-pass saved-tensor memory estimation.

Provides two estimation strategies:

* ``meta``: run a forward pass on the meta device and sum the bytes of every
  tensor autograd saves for backward, deduplicating aliased views by storage
  identity. Fast and allocation-free, but an approximation.
* ``cpu``: build the model on CPU with real tensors, run ``forward().backward()``,
  and capture saved tensors via ``torch.autograd.graph.saved_tensors_hooks``.
  More accurate, but requires enough CPU memory for the model and a small batch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.hooks import RemovableHandle

_META_ERROR_PCT = 15
_CPU_ERROR_PCT = 5


class _SdpaRecomputeMarker(TorchDispatchMode):
    """Live-mark SDPA attention-matrix storages for the saved-tensor estimate.

    On the meta device an SDPA call decomposes into the math primitives
    (bmm / ``_safe_softmax`` / bmm).  The ``_safe_softmax`` op is the
    SDPA-math signature: its input (the qk^T product) and output (the
    ``[B,H,N,N]`` attention-probability matrix) are exactly what a flash /
    mem-efficient kernel recomputes in backward.  Input storages are marked
    before the op runs (the qk save fires inside its dispatch); output
    storages are marked after (the matrix save fires when the following bmm
    dispatches).  ``no_flash_attn=True`` disables the marking so the matrix
    is counted (the pre-fix behavior).
    """

    def __init__(self, no_flash_attn: bool) -> None:
        super().__init__()
        self.no_flash_attn = no_flash_attn
        self.recompute_storages: set[int] = set()
        # Strong refs pin the marked storages so their ids cannot be recycled
        # while the forward runs. On the meta device storages are freed and
        # Python reuses ids, so a later saved tensor (e.g. a q/k/v bmm copy)
        # could otherwise collide with a marked id and be wrongly dropped from
        # the saved-tensor count. Mirrors the tracker's ``_live_refs`` pattern.
        self._pinned: list[torch.Tensor] = []

    def __torch_dispatch__(
        self, func: Any, types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        kwargs = kwargs or {}
        base_name = func.__name__.split(".", 1)[0]
        active = base_name == "_safe_softmax" and not self.no_flash_attn and _args_on_meta(args)
        if active:
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    self.recompute_storages.add(id(arg.untyped_storage()))
                    self._pinned.append(arg)
        result = func(*args, **kwargs)
        if active:
            for tensor in _iter_output_tensors(result):
                self.recompute_storages.add(id(tensor.untyped_storage()))
                self._pinned.append(tensor)
        return result


def _args_on_meta(args: tuple[Any, ...]) -> bool:
    """True when any tensor argument of *args* lives on the meta device."""
    return any(isinstance(arg, torch.Tensor) and arg.device.type == "meta" for arg in args)


@dataclass(frozen=True)
class SavedTensorEstimate:
    """Estimated memory consumed by tensors saved for the backward pass.

    ``bytes_used`` is the unique-storage saved-tensor footprint (aliased views
    of the same storage counted once), and ``per_layer`` maps each producing
    leaf module to its deduplicated saved bytes in forward execution order.

    ``error_pct`` is this estimate's internal uncertainty about the
    saved-tensor component only. It is NOT the user-facing tolerance of the
    final realistic peak: the reported tolerance lives on
    :attr:`MemoryBreakdown.peak_tolerance_pct`, set by the profiler from
    validated over-prediction bounds of the whole peak.
    """

    bytes_used: int
    error_pct: int
    per_layer: dict[str, int] = field(default_factory=dict)


def estimate_saved_tensors_meta(
    model: nn.Module, inputs: Any, *, disable_checkpointing: bool = False, no_flash_attn: bool = False
) -> SavedTensorEstimate:
    """Estimate saved-tensor memory on the meta device.

    Autograd's ``pack_hook`` fires during the forward pass whenever an op saves
    a tensor for backward. On the meta device the tensors have no real storage,
    but their ``numel()`` and ``element_size()`` are correct, so we can sum the
    byte sizes without allocating memory.

    Saved tensors are deduplicated by storage identity (``untyped_storage()``):
    the meta device has no usable ``data_ptr()``, but aliased views of the same
    storage share a storage object, so they are counted once — matching the
    dedup the CPU path already enforces via ``data_ptr()``. This is essential
    for deep models whose forward saves many views of the same intermediate
    (attention, pooling, slicing); without it the estimate is inflated by
    aliasing and over-reports the backward resident set.

    Parameter and buffer storages (weights, running statistics) are excluded:
    autograd saves them for the backward pass, but they are always-resident
    static memory counted separately by the breakdown, so the footprint here
    is the backward pass's *incremental* activation allocation.

    Each saved tensor is attributed to the leaf module whose forward is
    currently executing (a forward-hook stack), so ``per_layer`` holds the
    deduplicated saved bytes per producing module in forward execution order.
    The returned ``error_pct`` reflects the residual uncertainty from meta
    tensors.

    Gradient-checkpointing awareness: the forward is re-run as the model
    actually executes, so a real ``torch.utils.checkpoint`` call installs its
    own (inner) saved-tensor hooks that shadow this function's outer hooks
    for the segment.  The segment's internal saved tensors are therefore not
    counted — only its boundary input, the segment output saved by the
    downstream consumer, and the non-checkpointed layers' saves — which is
    exactly the memory semantics of gradient checkpointing.  Models that do
    not call ``torch.utils.checkpoint`` are unaffected.

    When *disable_checkpointing* is True, ``torch.utils.checkpoint`` calls
    are patched to plain function calls for the duration of the forward, so
    the estimate reflects the same model *without* gradient checkpointing
    (every internal saved tensor counted).  This supports comparing the two
    to quantify the VRAM gained by checkpointing.

    SDPA recompute awareness: flash / mem-efficient SDPA kernels recompute the
    ``[B,H,N,N]`` attention matrix in backward, but on the meta device the op
    decomposes into the math primitives (bmm / ``_safe_softmax`` / bmm) which
    save it.  By default (*no_flash_attn* False) the estimate applies the
    no-GPU modern-GPU assumption and drops the ``_safe_softmax`` input/output
    storages (the qk^T product and the attention matrix) from the count —
    matching what a real flash/mem-efficient kernel keeps resident.  Set
    *no_flash_attn* True to restore the pre-fix behavior and count them.

    Args:
        model: A model whose parameters and buffers live on the meta device.
        inputs: Reconstructed inputs (meta tensors). Non-tensor leaves are
            ignored for the purpose of setting ``requires_grad``.
        disable_checkpointing: When True, run the forward with checkpoint
            calls neutralized (see above).
        no_flash_attn: When True, count the SDPA attention matrix as saved
            (math-path semantics); when False (default), model flash /
            mem-efficient kernels that recompute it.

    Returns:
        A :class:`SavedTensorEstimate` with the meta-device heuristic.
    """
    grad_inputs = _require_grad(inputs)
    total_bytes = 0
    per_layer: dict[str, int] = {}
    seen_storages: set[int] = set()
    active_stack: list[str] = []
    handles: list[RemovableHandle] = []
    sdpa_marker = _SdpaRecomputeMarker(no_flash_attn)
    module_name = {id(module): name for name, module in model.named_modules() if len(list(module.children())) == 0}
    # Parameter and buffer storages are always-resident static memory counted
    # separately by the breakdown (parameters / optimizer states), so the
    # saved-tensor footprint must not fold them in — autograd saves weights
    # and running stats for the backward pass, but they are resident before
    # the forward starts and never add to the activation phases.
    static_tids = {id(p.untyped_storage()) for p in model.parameters()} | {
        id(b.untyped_storage()) for b in model.buffers()
    }

    def _pre_hook(module: nn.Module, _args: Any) -> None:
        active_stack.append(module_name.get(id(module), "unknown"))

    def _post_hook(module: nn.Module, _args: Any, _output: Any) -> None:
        if active_stack:
            active_stack.pop()

    def pack_hook(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal total_bytes
        storage_id = id(tensor.untyped_storage())
        # SDPA attention matrices modeled as recomputed are not saved for
        # backward: the flash/mem-efficient kernel recomputes them, so they
        # must not be counted in the saved-tensor footprint.
        if storage_id in sdpa_marker.recompute_storages:
            return tensor
        if storage_id not in seen_storages and storage_id not in static_tids:
            seen_storages.add(storage_id)
            size = tensor.numel() * tensor.element_size()
            total_bytes += size
            layer = active_stack[-1] if active_stack else "unknown"
            per_layer[layer] = per_layer.get(layer, 0) + size
        return tensor

    def unpack_hook(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    try:
        for module in model.modules():
            if len(list(module.children())) == 0:
                handles.append(module.register_forward_pre_hook(_pre_hook))
                handles.append(module.register_forward_hook(_post_hook))

        if disable_checkpointing:
            original_checkpoint = torch.utils.checkpoint.checkpoint
            original_checkpoint_sequential = torch.utils.checkpoint.checkpoint_sequential

            def _noop_checkpoint(function: Any, *args: Any, **kwargs: Any) -> Any:
                return function(*args)

            def _noop_checkpoint_sequential(functions: Any, segments: int, input: Any, **kwargs: Any) -> Any:
                return functions(input)

            torch.utils.checkpoint.checkpoint = _noop_checkpoint
            torch.utils.checkpoint.checkpoint_sequential = _noop_checkpoint_sequential
            try:
                with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook), sdpa_marker:
                    _run_forward(model, grad_inputs)
            finally:
                torch.utils.checkpoint.checkpoint = original_checkpoint
                torch.utils.checkpoint.checkpoint_sequential = original_checkpoint_sequential
        else:
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook), sdpa_marker:
                _run_forward(model, grad_inputs)
    finally:
        for handle in handles:
            handle.remove()

    return SavedTensorEstimate(bytes_used=total_bytes, error_pct=_META_ERROR_PCT, per_layer=per_layer)


def estimate_saved_tensors_cpu(
    model: nn.Module, inputs: Any, autocast_dtype: torch.dtype | None = None
) -> SavedTensorEstimate:
    """Measure saved-tensor memory by running a real forward+backward on CPU.

    The model and inputs must contain real tensors (not meta tensors). The
    function deduplicates saved tensors by storage identity
    (``id(t.untyped_storage())``) so that aliased views sharing the same
    storage are counted once — the same semantics as
    :func:`estimate_saved_tensors_meta`.  Each newly-deduplicated storage is
    attributed to the leaf module whose forward is executing when the saving
    op runs (a forward-hook stack), so ``per_layer`` holds the deduplicated
    saved bytes per consuming module in forward execution order.

    Args:
        model: A model with real CPU tensors.
        inputs: Reconstructed inputs with real CPU tensors and
            ``requires_grad=True``.
        autocast_dtype: Optional mixed-precision dtype. When provided, only the
            forward pass runs under ``torch.autocast(device_type="cpu", ...)``
            so an fp32 model can consume fp32 inputs at the mp dtype (native
            AMP). The backward pass stays outside autocast; saved-tensor
            packing is unaffected.

    Returns:
        A :class:`SavedTensorEstimate` with the measured CPU value.
    """
    model = model.to("cpu").train()
    grad_inputs = _to_cpu(_require_grad(inputs))
    saved_tensors: list[torch.Tensor] = []
    seen_storages: set[int] = set()
    per_layer: dict[str, int] = {}
    active_stack: list[str] = []
    handles: list[RemovableHandle] = []
    module_name = {id(module): name for name, module in model.named_modules() if len(list(module.children())) == 0}
    # See estimate_saved_tensors_meta: parameter/buffer storages are
    # always-resident static memory counted by the breakdown.
    static_tids = {id(p.untyped_storage()) for p in model.parameters()} | {
        id(b.untyped_storage()) for b in model.buffers()
    }

    def _pre_hook(module: nn.Module, _args: Any) -> None:
        active_stack.append(module_name.get(id(module), "unknown"))

    def _post_hook(module: nn.Module, _args: Any, _output: Any) -> None:
        if active_stack:
            active_stack.pop()

    def pack_hook(tensor: torch.Tensor) -> torch.Tensor:
        # Deduplicate by storage identity, not by ``id(tensor)``: the tensor
        # handed to the hook is a transient Python wrapper that can be garbage
        # collected mid-forward, after which Python reuses its id for a
        # DIFFERENT tensor — silently dropping a real saved storage from the
        # sum. ``untyped_storage()`` returns a wrapper that is cached per
        # storage and shared by aliased views (so ``id`` is stable while the
        # storage is alive), and the detached copy kept below pins the
        # storage for the whole collection window.
        storage_id = id(tensor.untyped_storage())
        if storage_id not in seen_storages and storage_id not in static_tids:
            seen_storages.add(storage_id)
            saved_tensors.append(tensor.detach())
            layer = active_stack[-1] if active_stack else "unknown"
            per_layer[layer] = per_layer.get(layer, 0) + tensor.numel() * tensor.element_size()
        return tensor.detach()

    def unpack_hook(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    try:
        for module in model.modules():
            if len(list(module.children())) == 0:
                handles.append(module.register_forward_pre_hook(_pre_hook))
                handles.append(module.register_forward_hook(_post_hook))

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            if autocast_dtype is not None:
                with torch.autocast(device_type="cpu", dtype=autocast_dtype):
                    output = _run_forward(model, grad_inputs)
            else:
                output = _run_forward(model, grad_inputs)
            tensors = list(_iter_output_tensors(output))
            if not tensors:
                return SavedTensorEstimate(bytes_used=0, error_pct=_CPU_ERROR_PCT)
            loss = torch.stack([t.sum().float() for t in tensors]).sum()
            loss.backward()
    finally:
        for handle in handles:
            handle.remove()

    total_bytes = sum(t.numel() * t.element_size() for t in saved_tensors)
    return SavedTensorEstimate(bytes_used=total_bytes, error_pct=_CPU_ERROR_PCT, per_layer=per_layer)


def _iter_output_tensors(output: Any) -> Any:
    """Yield every tensor leaf in *output*, skipping non-tensor values."""
    if isinstance(output, torch.Tensor):
        yield output
    elif isinstance(output, dict):
        for value in output.values():
            yield from _iter_output_tensors(value)
    elif isinstance(output, list | tuple):
        for item in output:
            yield from _iter_output_tensors(item)


def _require_grad(obj: Any) -> Any:
    """Return *obj* with every float or complex tensor marked as requiring gradients.

    Integer tensors (e.g. ``input_ids`` in a HF-style batch) cannot require
    gradients — ``requires_grad_`` raises for them — so they are returned as-is.
    """
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() or obj.is_complex():
            return obj.requires_grad_(True)
        return obj
    if isinstance(obj, list):
        return [_require_grad(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_require_grad(item) for item in obj)
    if isinstance(obj, dict):
        return {key: _require_grad(value) for key, value in obj.items()}
    return obj


def _to_cpu(obj: Any) -> Any:
    """Move every tensor in *obj* to the CPU, leaving the structure intact."""
    if isinstance(obj, torch.Tensor):
        return obj.to("cpu")
    if isinstance(obj, list):
        return [_to_cpu(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(item) for item in obj)
    if isinstance(obj, dict):
        return {key: _to_cpu(value) for key, value in obj.items()}
    return obj


def _run_forward(model: nn.Module, inputs: Any) -> Any:
    """Invoke *model* with *inputs* regardless of whether inputs is a tensor, list, tuple, or dict."""
    if isinstance(inputs, torch.Tensor):
        return model(inputs)
    if isinstance(inputs, list):
        return model(*inputs)
    if isinstance(inputs, tuple):
        return model(*inputs)
    if isinstance(inputs, dict):
        return model(**inputs)
    raise TypeError(f"Unsupported input type for backward estimation: {type(inputs).__name__}")
