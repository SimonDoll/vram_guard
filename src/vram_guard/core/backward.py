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

from vram_guard.core._util import iter_output_tensors, run_forward, storage_key, tensor_bytes
from vram_guard.core.sdpa import sdpa_op_recompute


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
        # The marker runs only inside estimate_saved_tensors_meta (meta path),
        # where SDPA always decomposes into the math primitives, so only
        # ``_safe_softmax`` ever matches here. Guard explicitly to keep the
        # fused-kernel ops (_scaled_dot_product*) from widening the marking.
        active = base_name == "_safe_softmax" and sdpa_op_recompute(base_name, args, self.no_flash_attn)
        if active:
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    self.recompute_storages.add(storage_key(arg))
                    self._pinned.append(arg)
        result = func(*args, **kwargs)
        if active:
            for tensor in iter_output_tensors(result):
                self.recompute_storages.add(storage_key(tensor))
                self._pinned.append(tensor)
        return result


class _SavedTensorCollector:
    """Shared saved-tensor collection machinery for the meta and cpu estimators.

    Owns the leaf-module forward-hook stack, the parameter/buffer static-storage
    exclusion, the storage-dedup set, and the per-layer attribution that the
    meta and cpu saved-tensor estimators share. The estimator supplies the
    per-save action (sum bytes for meta, keep a detached ref for cpu) via the
    return value of :meth:`pack`.
    """

    def __init__(self, model: nn.Module, *, sdpa_recompute_storages: set[int] | None = None) -> None:
        self.module_name = {
            id(module): name for name, module in model.named_modules() if len(list(module.children())) == 0
        }
        # Parameter and buffer storages are always-resident static memory
        # counted separately by the breakdown; exclude them from the
        # incremental saved-tensor footprint.
        self.static_tids = {storage_key(p) for p in model.parameters()} | {storage_key(b) for b in model.buffers()}
        self.sdpa_recompute_storages = sdpa_recompute_storages
        self.active_stack: list[str] = []
        self.seen: set[int] = set()
        self.per_layer: dict[str, int] = {}
        self._handles: list[RemovableHandle] = []
        for module in model.modules():
            if len(list(module.children())) == 0:
                self._handles.append(module.register_forward_pre_hook(self._pre_hook))
                self._handles.append(module.register_forward_hook(self._post_hook))

    def _pre_hook(self, module: nn.Module, _args: Any) -> None:
        self.active_stack.append(self.module_name.get(id(module), "unknown"))

    def _post_hook(self, module: nn.Module, _args: Any, _output: Any) -> None:
        if self.active_stack:
            self.active_stack.pop()

    def pack(self, tensor: torch.Tensor) -> int:
        """Record *tensor* if it is a new, non-static, non-recomputed save.

        Returns the byte size when the tensor was newly counted, 0 when it was
        skipped (already seen, a parameter/buffer storage, or an SDPA-recompute
        matrix).
        """
        key = storage_key(tensor)
        if self.sdpa_recompute_storages is not None and key in self.sdpa_recompute_storages:
            return 0
        if key in self.seen or key in self.static_tids:
            return 0
        self.seen.add(key)
        size = tensor_bytes(tensor)
        layer = self.active_stack[-1] if self.active_stack else "unknown"
        self.per_layer[layer] = self.per_layer.get(layer, 0) + size
        return size

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


@dataclass(frozen=True)
class SavedTensorEstimate:
    """Estimated memory consumed by tensors saved for the backward pass.

    ``bytes_used`` is the unique-storage saved-tensor footprint (aliased views
    of the same storage counted once), and ``per_layer`` maps each producing
    leaf module to its deduplicated saved bytes in forward execution order.
    """

    bytes_used: int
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
    sdpa_marker = _SdpaRecomputeMarker(no_flash_attn)
    collector = _SavedTensorCollector(model, sdpa_recompute_storages=sdpa_marker.recompute_storages)

    def pack_hook(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal total_bytes
        total_bytes += collector.pack(tensor)
        return tensor

    def unpack_hook(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    try:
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
                    run_forward(model, grad_inputs)
            finally:
                torch.utils.checkpoint.checkpoint = original_checkpoint
                torch.utils.checkpoint.checkpoint_sequential = original_checkpoint_sequential
        else:
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook), sdpa_marker:
                run_forward(model, grad_inputs)
    finally:
        collector.detach()

    return SavedTensorEstimate(bytes_used=total_bytes, per_layer=collector.per_layer)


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
    collector = _SavedTensorCollector(model)
    # Detached refs pin the saved storages for the whole collection window so
    # their ids cannot be recycled mid-forward (see _util.storage_key's
    # identity contract); the collector's dedup keys stay valid while they live.
    saved_tensors: list[torch.Tensor] = []

    def pack_hook(tensor: torch.Tensor) -> torch.Tensor:
        size = collector.pack(tensor)
        if size:
            saved_tensors.append(tensor.detach())
        return tensor

    def unpack_hook(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    try:
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            if autocast_dtype is not None:
                with torch.autocast(device_type="cpu", dtype=autocast_dtype):
                    output = run_forward(model, grad_inputs)
            else:
                output = run_forward(model, grad_inputs)
            tensors = list(iter_output_tensors(output))
            if not tensors:
                return SavedTensorEstimate(bytes_used=0)
            loss = torch.stack([t.sum().float() for t in tensors]).sum()
            loss.backward()
    finally:
        collector.detach()

    total_bytes = sum(tensor_bytes(t) for t in saved_tensors)
    return SavedTensorEstimate(bytes_used=total_bytes, per_layer=collector.per_layer)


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
