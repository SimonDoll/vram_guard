"""Backward-pass memory estimation.

Provides two saved-tensor estimation strategies:

* ``meta``: run a forward pass on the meta device and sum the bytes of every
  tensor autograd saves for backward, deduplicating aliased views by storage
  identity. Fast and allocation-free, but an approximation.
* ``cpu``: build the model on CPU with real tensors, run ``forward().backward()``,
  and capture saved tensors via ``torch.autograd.graph.saved_tensors_hooks``.
  More accurate, but requires enough CPU memory for the model and a small batch.

Also provides :func:`compute_backward_peak`, a pure reverse-pass simulation
that turns the per-layer saved-tensor residency into the peak coexistence of
resident tensors plus accumulated gradients during the backward pass.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map_only
from torch.utils.hooks import RemovableHandle

from vram_guard.core._util import iter_output_tensors, run_forward, storage_key, tensor_bytes
from vram_guard.core.sdpa import _MAX_FUSED_WINDOW_OPS, is_window_shape, sdpa_op_recompute


class _SdpaRecomputeMarker(TorchDispatchMode):
    """Live-mark SDPA attention-matrix storages for the saved-tensor estimate.

    On the meta device an SDPA call decomposes into the math primitives
    (bmm / ``_safe_softmax`` / bmm); the ``_safe_softmax`` input (the qk^T
    product) and output (the ``[B,H,N,N]`` probability matrix) are exactly
    what a flash / mem-efficient kernel recomputes in backward.  Input
    storages are marked before the op runs (the qk save fires inside its
    dispatch); output storages are marked after (the matrix save fires when
    the following bmm dispatches).  ``no_flash_attn=True`` disables the
    marking so the matrix is counted.

    With attention dropout the decomposition also materializes a mask and
    out-of-place dropped probs — saved by MulBackward/BmmBackward yet never
    kept by a fused kernel (RNG recomputation).  After a marked softmax the
    marker therefore keeps a mini window open on the matrix geometry and
    marks every ``[.., q, k]``-shaped output until the attn@V matmul (first
    non-matching consumer of a marked storage) closes it, bounded by the
    same op cap as the forward fusion windows.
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
        self._window: tuple[int, int] | None = None  # (q, k) of the open SDPA window
        self._count = 0

    def __torch_dispatch__(
        self, func: Any, types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        kwargs = kwargs or {}
        base_name = func.__name__.split(".", 1)[0]
        # Only the SDPA math decomposition fires ``_safe_softmax`` (the meta
        # device always decomposes; real devices do under the math backend),
        # so guard explicitly to keep the fused-kernel ops
        # (_scaled_dot_product*) from widening the marking.
        active = base_name == "_safe_softmax" and sdpa_op_recompute(base_name, args, self.no_flash_attn)
        if active:
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    self.recompute_storages.add(storage_key(arg))
                    self._pinned.append(arg)
        result = func(*args, **kwargs)
        if active:
            first = None
            for tensor in iter_output_tensors(result):
                self.recompute_storages.add(storage_key(tensor))
                self._pinned.append(tensor)
                if first is None:
                    first = tensor
            if not self.no_flash_attn and first is not None and first.dim() >= 2:
                self._window = (int(first.shape[-2]), int(first.shape[-1]))
                self._count = 0
        elif self._window is not None:
            self._track_window_op(args, result)
        return result

    def _track_window_op(self, args: tuple[Any, ...], result: Any) -> None:
        """Mark dropout-artifact storages produced inside the open window."""
        if self._window is None:
            return
        q, k = self._window
        outputs = list(iter_output_tensors(result))
        if outputs and not all(is_window_shape(t, q, k) for t in outputs):
            consumes_marked = any(
                isinstance(a, torch.Tensor) and storage_key(a) in self.recompute_storages for a in args
            )
            if consumes_marked:
                self._window = None  # attn@V matmul closed the window
            return
        for tensor in outputs:
            key = storage_key(tensor)
            if key not in self.recompute_storages:
                self.recompute_storages.add(key)
                self._pinned.append(tensor)
        self._count += 1
        if self._count > _MAX_FUSED_WINDOW_OPS:
            self._window = None


class _SavedTensorCollector:
    """Shared saved-tensor collection machinery for the meta and cpu estimators.

    Owns the leaf-module forward-hook stack, the parameter/buffer static-storage
    exclusion, the storage-dedup set, and the per-layer attribution that the
    meta and cpu saved-tensor estimators share. The estimator supplies the
    per-save action (sum bytes for meta, keep a detached ref for cpu) via the
    return value of :meth:`pack`.
    """

    def __init__(self, model: nn.Module, *, sdpa_recompute_storages: set[int] | None = None) -> None:
        self.module_name = {id(module): name for name, module in model.named_modules() if not any(module.children())}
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
            if not any(module.children()):
                self._handles.append(module.register_forward_pre_hook(self._pre_hook))
                self._handles.append(module.register_forward_hook(self._post_hook))

    def _pre_hook(self, module: nn.Module, _args: Any) -> None:
        self.active_stack.append(self.module_name.get(id(module), "unknown"))

    def _post_hook(self, module: nn.Module, _args: Any, _output: Any) -> None:
        if self.active_stack:
            self.active_stack.pop()

    def pack(self, tensor: torch.Tensor) -> int:
        """Record *tensor* if it is a new, non-static, non-recomputed save.

        Args:
            tensor: Tensor saved by an autograd ``pack_hook`` during forward.

        Returns:
            The byte size when the tensor was newly counted, 0 when it was
            skipped (already seen, a parameter/buffer storage, or an
            SDPA-recompute matrix).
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


@contextmanager
def _checkpointing_context(disable: bool) -> Any:
    """Temporarily neutralize checkpoint calls when requested.

    When enabled, ``torch.utils.checkpoint.checkpoint`` is replaced with a
    noop that simply calls the wrapped function, and
    ``checkpoint_sequential`` with a noop that applies every function in the
    segment chain in order. Both noops forward any keyword arguments, so
    functions that take kwargs (e.g. ``scale=``) behave exactly as they would
    without checkpointing.
    """
    if not disable:
        yield
        return

    original_checkpoint = torch.utils.checkpoint.checkpoint
    original_checkpoint_sequential = torch.utils.checkpoint.checkpoint_sequential

    # Keyword-only options of torch.utils.checkpoint.checkpoint that must not
    # be forwarded to the wrapped function.
    checkpoint_options = frozenset({"use_reentrant", "context_fn", "determinism_check", "debug", "early_stop"})

    def _noop_checkpoint(function: Any, *args: Any, **kwargs: Any) -> Any:
        fn_kwargs = {k: v for k, v in kwargs.items() if k not in checkpoint_options}
        return function(*args, **fn_kwargs)

    def _noop_checkpoint_sequential(functions: Any, segments: int, input: Any, **kwargs: Any) -> Any:
        del segments
        del kwargs  # checkpoint-call options (use_reentrant etc.) are irrelevant to the noop
        for fn in functions:
            input = fn(input)
        return input

    torch.utils.checkpoint.checkpoint = _noop_checkpoint
    torch.utils.checkpoint.checkpoint_sequential = _noop_checkpoint_sequential
    try:
        yield
    finally:
        torch.utils.checkpoint.checkpoint = original_checkpoint
        torch.utils.checkpoint.checkpoint_sequential = original_checkpoint_sequential


def _make_tensors_require_grad(obj: Any) -> Any:
    """Return *obj* with every float or complex tensor marked as requiring gradients."""
    return tree_map_only(
        torch.Tensor,
        lambda t: t.requires_grad_(True) if (t.is_floating_point() or t.is_complex()) else t,
        obj,
    )


def _to_cpu(obj: Any) -> Any:
    """Move every tensor in *obj* to the CPU, leaving the structure intact."""
    return tree_map_only(torch.Tensor, lambda t: t.to("cpu"), obj)


def estimate_saved_tensors(
    model: nn.Module,
    inputs: Any,
    *,
    mode: Literal["meta", "cpu"] = "meta",
    autocast_dtype: torch.dtype | None = None,
    disable_checkpointing: bool = False,
    no_flash_attn: bool = False,
) -> SavedTensorEstimate:
    """Estimate saved-tensor memory using meta or real CPU execution.

    Autograd's ``pack_hook`` fires during the forward pass whenever an op saves
    a tensor for backward. On the meta device the tensors have no real storage,
    but their ``numel()`` and ``element_size()`` are correct, so we can sum the
    byte sizes without allocating memory.

    Saved tensors are deduplicated by storage identity (``untyped_storage()``):
    aliased views share a single entry to avoid over-reporting the backward
    resident set.

    Parameter and buffer storages (weights, running statistics) are excluded:
    they are static memory counted separately by the breakdown, so the footprint
    here represents incremental activation saves only.

    Each saved tensor is attributed to the leaf module whose forward is
    currently executing, yielding ``per_layer`` saved bytes in execution order.

    Gradient-checkpointing awareness: ``torch.utils.checkpoint`` installs inner
    saved-tensor hooks that shadow outer hooks, excluding transient internal saves
    and retaining only boundary inputs and outputs. Set *disable_checkpointing* to
    True to simulate the same model without checkpointing.

    SDPA recompute awareness: Flash/mem-efficient kernels recompute the attention
    matrix in backward. By default (*no_flash_attn* False), ``_safe_softmax``
    storages are excluded from saved tensors. Pass *no_flash_attn* True to count
    them (math-path semantics).

    Args:
        model: A model on the selected device. Meta mode expects meta tensors;
            CPU mode moves the model and inputs to CPU.
        inputs: Reconstructed inputs. Non-tensor leaves are ignored for the
            purpose of setting ``requires_grad``.
        mode: ``"meta"`` for allocation-free estimation or ``"cpu"`` for a
            real forward and synthetic backward pass.
        autocast_dtype: Optional CPU autocast dtype. Only used in CPU mode.
        disable_checkpointing: When True, run the forward with checkpoint
            calls neutralized (see above).
        no_flash_attn: When True, count the SDPA attention matrix as saved
            (math-path semantics); when False (default), model flash /
            mem-efficient kernels that recompute it.

    Returns:
        A :class:`SavedTensorEstimate` with the meta-device heuristic.
    """
    if mode not in ("meta", "cpu"):
        raise ValueError(f"Unsupported saved-tensor estimation mode {mode!r}. Must be 'meta' or 'cpu'.")
    if mode == "meta" and autocast_dtype is not None:
        raise ValueError("autocast_dtype is only supported in CPU mode.")
    if mode == "cpu":
        model = model.to("cpu").train()
        inputs = _to_cpu(inputs)

    grad_inputs = _make_tensors_require_grad(inputs)
    total_bytes = 0
    sdpa_marker = _SdpaRecomputeMarker(no_flash_attn)
    collector = _SavedTensorCollector(model, sdpa_recompute_storages=sdpa_marker.recompute_storages)
    saved_tensors: list[torch.Tensor] = []

    def pack_hook(tensor: torch.Tensor) -> torch.Tensor:
        """Record a saved tensor with the collector and accumulate its size.

        Args:
            tensor: Tensor saved by autograd for the backward pass.

        Returns:
            The tensor unchanged (required by the saved-tensor hook
            contract).
        """
        nonlocal total_bytes
        size = collector.pack(tensor)
        if mode == "meta":
            total_bytes += size
        elif size:
            saved_tensors.append(tensor.detach())
        return tensor

    def unpack_hook(tensor: torch.Tensor) -> torch.Tensor:
        """Return a saved tensor unchanged.

        Args:
            tensor: Tensor being unpacked for the backward pass.

        Returns:
            The tensor unchanged (required by the saved-tensor hook
            contract).
        """
        return tensor

    try:
        with _checkpointing_context(disable_checkpointing):
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook), sdpa_marker:
                if mode == "cpu" and autocast_dtype is not None:
                    with torch.autocast(device_type="cpu", dtype=autocast_dtype):
                        output = run_forward(model, grad_inputs)
                else:
                    output = run_forward(model, grad_inputs)
                if mode == "cpu":
                    tensors = list(iter_output_tensors(output))
                    if tensors:
                        loss = torch.stack([t.sum().float() for t in tensors]).sum()
                        loss.backward()
    finally:
        collector.detach()

    return SavedTensorEstimate(
        bytes_used=total_bytes if mode == "meta" else sum(tensor_bytes(t) for t in saved_tensors),
        per_layer=collector.per_layer,
    )


def compute_backward_peak(
    forward_order: list[tuple[str, int]],
    per_layer_gradient: dict[str, int],
) -> int:
    """Simulate the backward pass and return the peak memory in bytes.

    ``forward_order`` maps modules to resident bytes **live at the backward
    start** — typically the deduplicated saved-tensor residency per producing
    layer (freed layer-by-layer as each layer's backward completes), or, as a
    fallback, the tracker's live-at-forward-peak set (then absent layers are
    skipped). The backward pass processes layers in reverse execution order: at
    start all resident tensors coexist, then each step frees the current
    layer's resident bytes and accumulates its gradient. The peak is the
    maximum memory observed across all steps.

    A module appearing multiple times in ``forward_order`` (shared/tied
    weights, loops) frees its resident bytes on each occurrence, but its
    gradient is counted once: shared parameters allocate a single gradient
    tensor.

    Args:
        forward_order: Per-layer resident bytes live at the backward start, as
            ``(module_name, bytes)`` pairs in forward execution order.
        per_layer_gradient: Mapping from module name to gradient bytes for
            that layer. Missing names contribute zero gradient bytes.

    Returns:
        Peak backward-pass memory in bytes. Zero when *forward_order* is empty.

    Raises:
        ValueError: If any activation or gradient byte value is negative.
    """
    for module_name, activation_bytes in forward_order:
        if activation_bytes < 0:
            raise ValueError(
                f"activation bytes must be non-negative, got {activation_bytes} for module {module_name!r}"
            )
    for module_name, gradient_bytes in per_layer_gradient.items():
        if gradient_bytes < 0:
            raise ValueError(f"gradient bytes must be non-negative, got {gradient_bytes} for module {module_name!r}")

    remaining_activations = sum(activation for _, activation in forward_order)
    peak = remaining_activations
    cumulative_gradients = 0
    seen_grads: set[str] = set()
    for module_name, activation_bytes in reversed(forward_order):
        remaining_activations -= activation_bytes
        if module_name not in seen_grads:
            cumulative_gradients += per_layer_gradient.get(module_name, 0)
            seen_grads.add(module_name)
        current = remaining_activations + cumulative_gradients
        if current > peak:
            peak = current
    return peak
