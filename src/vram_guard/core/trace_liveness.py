"""Dispatch-level storage liveness tracker.

This module replaces the old FX/leaf-hook :class:`ActivationTracker` with a
lean :class:`torch.utils._python_dispatch.TorchDispatchMode`-based engine.  It
records every ATen operation dispatched during a forward pass, then replays the
trace post-hoc to compute the *exact* last-use liveness of each tensor storage.

Design
------
A storage is live from the op that produces it until the op that consumes it
last completes.  The forward peak is the maximum sum of live storage bytes at
any op-output boundary, where the op's inputs are still counted live (they are
freed only after the op completes).  This is what makes a sequential chain peak
at two layers rather than the cumulative sum of every layer output.

The tracker records ``OpRecord`` entries in :meth:`TraceLivenessTracker.__torch_dispatch__`
(one per dispatched ATen op) during the tracked forward.  After the forward
finishes (root post-hook), it replays the trace:

1. Build a per-storage consumer count from the full trace.
2. Walk the ops in order; maintain a live map keyed by storage identity.
3. At each op's output boundary measure the live sum; free each consumed
   storage when its consumer count reaches zero.
4. Pin saved tensors, model outputs, and registered model inputs, then
   re-measure the peak.

Per-layer attribution: each storage is attributed to the innermost module whose
forward was executing when its producing op ran (a leaf-module forward-hook
stack).  The peak snapshot therefore preserves producer execution order, which
:func:`vram_guard.core.backward_peak.compute_backward_peak` depends on.

Conservative non-negotiables (never under-predict)
--------------------------------------------------
- Autograd saved tensors are pinned through the forward/backward boundary.
- Model outputs (nested pytrees) are pinned until :meth:`finalize_forward`.
- Parameters, buffers, and registered external inputs are NOT counted as
  activation bytes.
- View/transpose/expand/slice aliases share one storage entry, counted once at
  the maximum bytes of the aliased storage.
- In-place / custom / unsupported ops never silently lower the estimate: the
  affected storages are retained conservatively and a note is recorded in
  :attr:`conservative_notes`, with :attr:`used_conservative_fallback` set.

SDPA recompute awareness
------------------------
Flash / mem-efficient SDPA kernels recompute the ``[B,H,N,N]`` attention
matrix in backward; the math decomposition saves it.  The tracker models SDPA
as recomputed by default (the no-GPU modern-GPU assumption, and the actual
behavior of fused kernel ops like ``_scaled_dot_product_flash_attention_for_cpu``),
so the attention-probability matrix is excluded from the saved-tensor pin
(:attr:`used_sdpa_recompute` + :attr:`sdpa_notes` report the assumption).
Forced math paths (``sdpa_kernel(SDPBackend.MATH)`` on a real device) and
``no_flash_attn=True`` keep counting the matrix.  Manual attention
(matmul + softmax) never matches an SDPA op and always counts it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode, _pop_mode, _push_mode
from torch.utils.hooks import RemovableHandle

#: Producer label for external model inputs pinned via :meth:`add_model_inputs`.
#: Cannot collide with a module name (``named_modules()`` never uses ``<>``).
_MODEL_INPUT_LABEL = "<model_input>"

#: Root-module label for ops that fire outside any leaf module's forward (e.g.
#: a residual ``+`` at the top level of the model body).
_ROOT_LABEL = "<root>"

#: Storage keys whose producer module is unknown (should not normally occur).
_UNKNOWN_LABEL = "unknown"

#: Ops that are structurally "safe" — they either produce a fresh storage or a
#: known alias/view of their input.  Anything else is treated as an uncertain
#: dispatch boundary and handled conservatively (see the class docstring).
_SAFE_OPS: frozenset[str] = frozenset(
    {
        "addmm",
        "mm",
        "bmm",
        "add",
        "add_",
        "sub",
        "relu",
        "relu_",
        "gelu",
        "silu",
        "tanh",
        "sigmoid",
        "softmax",
        "log_softmax",
        "view",
        "reshape",
        "reshape_",
        "t",
        "transpose",
        "expand",
        "expand_copy",
        "slice",
        "slice_copy",
        "narrow",
        "cat",
        "split",
        "chunk",
        "select",
        "unsqueeze",
        "squeeze",
        "flatten",
        "permute",
        "contiguous",
        "clone",
        "detach",
        "detach_",
        "to",
        "to_dense",
        "linear",
        "conv2d",
        "conv1d",
        "conv3d",
        "layer_norm",
        "batch_norm",
        "dropout",
        "dropout_",
        "div",
        "mean",
        "sum",
        "max",
        "min",
        "argmax",
        "where",
        "masked_fill",
        "masked_fill_",
        "index_select",
        "gather",
        "scatter",
        "scatter_",
        "softplus",
        "hardtanh",
        "leaky_relu",
        "elu",
        "group_norm",
        "instance_norm",
        "embedding",
        "addcmul",
        "addcdiv",
        "pow",
        "exp",
        "log",
        "sqrt",
        "rsqrt",
        "neg",
        "abs",
        "copy_",
        "fill_",
        "zero_",
        "normal_",
        "uniform_",
        "empty",
        "empty_like",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "randn",
        "randn_like",
        "new_empty",
        "arange",
        "linspace",
        "full",
        "full_like",
        "diagonal",
        "triu",
        "tril",
        "matmul",
        "einsum",
        "repeat",
        "repeat_interleave",
        "roll",
        "flip",
        "sort",
        "topk",
        "stack",
        "unbind",
        "cumsum",
        "cumprod",
        "floor_divide",
        "remainder",
        "fmod",
    }
)


def _extract_tensors(obj: object) -> list[torch.Tensor]:
    """Recursively extract every :class:`torch.Tensor` leaf in *obj*."""
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, tuple | list):
        result: list[torch.Tensor] = []
        for item in obj:
            result.extend(_extract_tensors(item))
        return result
    if isinstance(obj, dict):
        result = []
        for value in obj.values():
            result.extend(_extract_tensors(value))
        return result
    return []


def _tensor_bytes(t: torch.Tensor) -> int:
    """Return the byte size of a tensor (``numel() * element_size()``)."""
    return t.numel() * t.element_size()


def _storage_key(t: torch.Tensor) -> int:
    """Return the storage identity of *t*, stable across devices and aliases.

    ``untyped_storage()`` returns a wrapper cached per storage and shared by
    every aliased view, so ``id`` of that wrapper is a stable storage identity:
    two views of one storage produce the same key.  The caller must hold a
    strong reference to the storage (via the tracker's ``_live_refs``) for the
    key to remain unique while it is live.
    """
    return id(t.untyped_storage())


def _args_are_meta(args: tuple[Any, ...]) -> bool:
    """True when any tensor argument of *args* lives on the meta device."""
    return any(isinstance(a, torch.Tensor) and a.device.type == "meta" for a in args)


#: Note appended when an SDPA op runs in recompute mode (the attention matrix
#: is modeled as recomputed by the flash/mem-efficient kernel in backward).
_SDPA_RECOMPUTE_NOTE = (
    "the [B,H,N,N] attention-probability matrix of the _scaled_dot_product_attention* "
    "op family is modeled as recomputed in backward (flash/mem-efficient kernel "
    "assumption), not counted as saved"
)


@dataclass
class _OpRecord:
    """One dispatched ATen op captured during the tracked forward."""

    inputs: list[int] = field(default_factory=list)  # input storage keys
    outputs: list[int] = field(default_factory=list)  # output storage keys
    output_refs: list[torch.Tensor] = field(default_factory=list)  # strong refs
    output_bytes: list[int] = field(default_factory=list)
    output_modules: list[str] = field(default_factory=list)
    inplace: bool = False
    uncertain: bool = False
    module: str = _UNKNOWN_LABEL
    scope: int = 0  # checkpoint-scope depth when this op ran (0 = outside)
    scope_begin: bool = False
    scope_end: bool = False
    sdpa: bool = False  # op belongs to the SDPA family (_scaled_dot_product* / _safe_softmax)
    sdpa_recompute: bool = False  # the op ran in recompute mode (matrix not saved)


class TraceLivenessTracker(TorchDispatchMode):
    """Storage-liveness engine driven by an ATen dispatch trace.

    See the module docstring for the liveness model and conservative policy.
    """

    def __init__(self, no_flash_attn: bool = False) -> None:
        super().__init__()
        self._no_flash_attn = no_flash_attn
        self._peak_bytes: int = 0
        self._trace: list[_OpRecord] = []
        self._live: dict[int, int] = {}  # storage_key -> bytes
        self._live_refs: dict[int, torch.Tensor] = {}
        self._live_module: dict[int, str] = {}  # storage_key -> producer module
        self._per_layer: dict[str, int] = {}
        self._peak_live_by_module: dict[str, int] = {}
        self._peak_live_snapshot: dict[int, int] = {}
        self._produced_storages: set[int] = set()
        self._scope_stack: list[int] = []  # checkpoint-scope begin trace indices
        self._saved_sizes: dict[int, tuple[int, torch.Tensor]] = {}
        self._input_sizes: dict[int, tuple[int, torch.Tensor]] = {}  # pinned model inputs
        self._external_storages: set[int] = set()  # excluded external inputs
        self._param_storages: set[int] = set()
        self._checkpointed: set[str] = set()
        self._notes: list[str] = []
        self._sdpa_recompute_storages: set[int] = set()  # attention matrices modeled as recomputed
        self._used_sdpa_recompute: bool = False
        self._sdpa_notes: list[str] = []
        self._collecting: bool = False
        self._module_stack: list[str] = []
        self._handles: list[RemovableHandle] = []
        self._model: nn.Module | None = None
        self._pushed: bool = False

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def attach(self, model: nn.Module) -> None:
        """Push the dispatch mode and register forward hooks on *model*."""
        self.detach()
        self.reset()
        self._model = model
        self._param_storages = {_storage_key(p) for p in model.parameters()} | {
            _storage_key(b) for b in model.buffers()
        }
        module_names = {id(m): name for name, m in model.named_modules()}
        self._all_module_names = module_names

        # Leaf-module stack hooks for per-layer attribution.
        self._leaf_names: dict[int, str] = {
            id(m): name for name, m in model.named_modules() if len(list(m.children())) == 0
        }
        for module in model.modules():
            if len(list(module.children())) == 0:
                self._handles.append(module.register_forward_pre_hook(self._module_pre_hook))
                self._handles.append(module.register_forward_hook(self._module_post_hook))

        # Root hooks to bracket each forward run.
        self._handles.append(model.register_forward_pre_hook(self._root_pre_hook))
        self._handles.append(model.register_forward_hook(self._root_post_hook, always_call=True))

        _push_mode(self)
        self._pushed = True

    def detach(self) -> None:
        """Pop the dispatch mode and remove all registered hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._pushed:
            _pop_mode()
            self._pushed = False
        self._model = None

    def reset(self) -> None:
        """Clear accumulated state, keeping the mode and hooks attached."""
        self._peak_bytes = 0
        self._trace.clear()
        self._live.clear()
        self._live_refs.clear()
        self._live_module.clear()
        self._per_layer.clear()
        self._peak_live_by_module.clear()
        self._peak_live_snapshot.clear()
        self._produced_storages.clear()
        self._saved_sizes.clear()
        self._input_sizes.clear()
        self._external_storages.clear()
        self._checkpointed.clear()
        self._notes.clear()
        self._sdpa_recompute_storages.clear()
        self._used_sdpa_recompute = False
        self._sdpa_notes.clear()
        self._collecting = False
        self._module_stack.clear()

    def finalize_forward(self) -> None:
        """Drop the live set but keep the accumulated peak and per-layer map."""
        self._live.clear()
        self._live_refs.clear()
        self._live_module.clear()
        self._saved_sizes.clear()
        self._input_sizes.clear()
        self._produced_storages.clear()
        self._collecting = False

    def get_activation_memory(self) -> int:
        """Return the peak live activation memory observed, in bytes."""
        return self._peak_bytes

    def per_layer_memory(self) -> dict[str, int]:
        """Return the accumulated produced-output bytes per module."""
        return dict(self._per_layer)

    def per_layer_live_at_peak(self) -> list[tuple[str, int]]:
        """Return per-module live bytes at the forward peak, in execution order."""
        return list(self._peak_live_by_module.items())

    def register_external_inputs(self, obj: object) -> None:
        """Record storage keys of external inputs to exclude from saved-tensor pinning."""
        for tensor in _extract_tensors(obj):
            self._external_storages.add(_storage_key(tensor))

    def add_model_inputs(self, obj: object) -> None:
        """Pin external model inputs into the live set so they count toward the peak."""
        for tensor in _extract_tensors(obj):
            key = _storage_key(tensor)
            self._live[key] = max(self._live.get(key, 0), _tensor_bytes(tensor))
            self._live_refs[key] = tensor
            self._live_module.setdefault(key, _MODEL_INPUT_LABEL)
            self._input_sizes[key] = (_tensor_bytes(tensor), tensor)
        self._refresh_peak()

    def mark_checkpointed(self, module: nn.Module) -> None:
        """Record *module* as gradient-checkpointed."""
        name = self._all_module_names.get(id(module))
        if name is not None:
            self._checkpointed.add(name)

    @property
    def checkpointed_modules(self) -> tuple[str, ...]:
        """Return the names of gradient-checkpointed modules, sorted."""
        return tuple(sorted(self._checkpointed))

    @property
    def used_conservative_fallback(self) -> bool:
        """True when any uncertain/in-place op was handled conservatively."""
        return bool(self._notes)

    @property
    def conservative_notes(self) -> tuple[str, ...]:
        """Notes describing each conservative handling decision."""
        return tuple(self._notes)

    @property
    def used_sdpa_recompute(self) -> bool:
        """True when any SDPA op ran in recompute mode.

        Recomputed SDPA ops model the [B,H,N,N] attention matrix as recomputed
        by the flash/mem-efficient kernel in backward (not counted as saved).
        """
        return self._used_sdpa_recompute

    @property
    def sdpa_notes(self) -> tuple[str, ...]:
        """Notes naming the SDPA recompute assumption per affected op."""
        return tuple(self._sdpa_notes)

    @contextmanager
    def saved_tensors_context(self) -> Iterator[None]:
        """Pin autograd saved tensors into the live set (union semantics)."""

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            key = _storage_key(tensor)
            # SDPA attention matrices modeled as recomputed are not saved for
            # backward: the flash/mem-efficient kernel recomputes them, so they
            # must not be pinned through the forward/backward boundary.
            if key in self._sdpa_recompute_storages:
                return tensor
            # Exclude parameters/buffers and registered external inputs: they
            # are static memory or pinned separately, not incremental saves.
            if key not in self._param_storages and key not in self._external_storages:
                self._saved_sizes[key] = (_tensor_bytes(tensor), tensor)
            return tensor

        def unpack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield

    # ------------------------------------------------------------------
    #  Dispatch
    # ------------------------------------------------------------------

    def __torch_dispatch__(
        self, func: Any, types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        kwargs = kwargs or {}
        base_name = func.__name__.split(".", 1)[0]
        # SDPA recompute handling: when an SDPA op runs in recompute mode, mark
        # the attention-probability matrix storages (the _safe_softmax input —
        # the qk^T product — and output, which alias on the meta device) so the
        # saved-tensor pack hook skips them. Input storages must be marked
        # BEFORE the op runs: the qk save fires inside its dispatch. The
        # fused-kernel ops (_scaled_dot_product_flash_attention* /
        # _scaled_dot_product_flash_attention_for_cpu / mem-efficient variants)
        # recompute the matrix; the *_math path and a real-device math
        # decomposition save it. On meta we assume the no-GPU modern-GPU
        # default (flash/mem-efficient eligibility) and model it as recomputed.
        recompute = self._collecting and not self._no_flash_attn and self._sdpa_op_recompute(base_name, args)
        if recompute and base_name == "_safe_softmax":
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    self._sdpa_recompute_storages.add(_storage_key(arg))
        result = func(*args, **kwargs)
        if recompute and base_name == "_safe_softmax":
            for out in _extract_tensors(result):
                self._sdpa_recompute_storages.add(_storage_key(out))
        if recompute:
            self._used_sdpa_recompute = True
            self._sdpa_notes.append(f"{func.__name__}: {_SDPA_RECOMPUTE_NOTE}")
        if not self._collecting:
            return result
        self._record_op(func.__name__, args, result)
        return result

    def _sdpa_op_recompute(self, base_name: str, args: tuple[Any, ...]) -> bool:
        """True when an SDPA-family op runs in recompute mode.

        Fused kernel ops (``_scaled_dot_product_flash_attention*``,
        ``_scaled_dot_product_flash_attention_for_cpu``, mem-efficient
        variants) recompute the attention matrix in backward.  The ``_math``
        variant and a real-device ``_safe_softmax`` (the math decomposition
        actually executing) genuinely save it.  On the meta device the kernel
        cannot be probed, so ``_safe_softmax`` assumes the no-GPU modern-GPU
        default: flash/mem-efficient eligibility, hence recompute.
        """
        if base_name.startswith("_scaled_dot_product"):
            return "_math" not in base_name
        if base_name == "_safe_softmax":
            return _args_are_meta(args)
        return False

    # ------------------------------------------------------------------
    #  Forward hooks
    # ------------------------------------------------------------------

    def _module_pre_hook(self, module: nn.Module, _args: Any) -> None:
        self._module_stack.append(self._leaf_names.get(id(module), _UNKNOWN_LABEL))

    def _module_post_hook(self, module: nn.Module, _args: Any, _output: Any) -> None:
        if self._module_stack:
            self._module_stack.pop()

    def _root_pre_hook(self, module: nn.Module, _args: Any) -> None:
        del module, _args  # unused
        self._collecting = True
        self._trace.clear()
        self._saved_sizes.clear()
        self._scope_stack.clear()
        self._sdpa_recompute_storages.clear()
        self._used_sdpa_recompute = False
        self._sdpa_notes.clear()

    def _root_post_hook(self, module: nn.Module, _args: Any, output: Any) -> None:
        del module, _args
        self._collecting = False
        self._module_stack.clear()
        if output is None:
            # Forward raised: wipe all state so a subsequent forward starts clean.
            self._wipe_on_exception()
            return
        try:
            self._replay_trace()
            # Pin model outputs (nested pytrees) until finalize_forward.
            self._pin_outputs(output)
            self._refresh_peak()
            self._finalize_peak()
        finally:
            self._trace.clear()

    # ------------------------------------------------------------------
    #  Recording
    # ------------------------------------------------------------------

    def _record_op(self, op_name: str, args: tuple[Any, ...], result: Any) -> None:
        rec = _OpRecord()
        base_name = op_name.split(".", 1)[0]
        in_tensors: list[int] = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                in_tensors.append(_storage_key(arg))
        rec.inputs = [k for k in in_tensors if k not in self._param_storages]
        for out in _extract_tensors(result):
            key = _storage_key(out)
            if key not in self._param_storages:
                rec.output_refs.append(out)
                rec.outputs.append(key)
        rec.inplace = base_name.endswith("_") and bool(rec.inputs)
        rec.uncertain = base_name not in _SAFE_OPS
        rec.module = self._module_stack[-1] if self._module_stack else _ROOT_LABEL
        rec.scope = len(self._scope_stack)
        rec.sdpa = base_name.startswith("_scaled_dot_product") or base_name == "_safe_softmax"
        rec.sdpa_recompute = rec.sdpa and not self._no_flash_attn and self._sdpa_op_recompute(base_name, args)
        self._trace.append(rec)

    def begin_checkpoint_block(self) -> None:
        """Open a checkpoint scope: the boundary input is retained, internals transient.

        Called by the patched ``torch.utils.checkpoint`` before a checkpointed
        segment runs.  The segment's boundary input (the first consumer inside
        the scope) stays live through the segment for the backward recompute;
        the segment's internal activations are materialized (they count toward
        the forward peak) and released when :meth:`end_checkpoint_block` runs,
        because the backward pass recomputes them.
        """
        self._scope_stack.append(len(self._trace))

    def end_checkpoint_block(self, result: object) -> None:
        """Close a checkpoint scope, releasing transient internals.

        Pops the innermost scope and appends an end marker carrying the
        segment's boundary output (retained as a saved tensor).  Internal
        activations produced inside the scope are released from the live set at
        replay time (they are recomputed during the backward pass), so the
        forward peak counts them transiently without double-counting the
        recompute.
        """
        if not self._scope_stack:
            return
        self._scope_stack.pop()
        rec = _OpRecord(scope_end=True)
        for tensor in _extract_tensors(result):
            key = _storage_key(tensor)
            if key not in self._param_storages:
                rec.output_refs.append(tensor)
                rec.outputs.append(key)
        self._trace.append(rec)

    def _replay_trace(self) -> None:
        """Replay the recorded ops to compute exact last-use liveness."""
        # Pass 1: count consumers for every storage produced in the trace.
        consumer_count: dict[int, int] = {}
        for rec in self._trace:
            for key in rec.inputs:
                consumer_count[key] = consumer_count.get(key, 0) + 1

        self._live.clear()
        self._live_refs.clear()
        self._live_module.clear()
        self._produced_storages = {key for rec in self._trace for key in rec.outputs}

        # Seed the live set with saved tensors: autograd pins them through the
        # forward/backward boundary, so they are resident from the start and are
        # never freed by the consumer-cleanup path.
        for key, (size, tensor) in self._saved_sizes.items():
            self._live[key] = max(self._live.get(key, 0), size)
            self._live_refs[key] = tensor
            self._live_module.setdefault(key, _ROOT_LABEL)

        # Seed the live set with model inputs pinned via add_model_inputs: they
        # are resident for the whole forward pass and must not be dropped when
        # the live set is rebuilt for the replay.
        for key, (size, tensor) in self._input_sizes.items():
            self._live[key] = max(self._live.get(key, 0), size)
            self._live_refs[key] = tensor
            self._live_module.setdefault(key, _MODEL_INPUT_LABEL)

        # Checkpoint-scope bookkeeping.  Inside a checkpoint segment every
        # produced activation is materialized and pinned (counts toward the
        # forward peak) until the segment completes, then released together
        # because the backward pass recomputes them; the segment's boundary
        # input and boundary output stay live.
        scope_internals: list[set[int]] = []
        scope_boundaries: list[set[int]] = []
        pinned: set[int] = set()

        for rec in self._trace:
            if rec.scope_end:
                # Close the innermost scope: release its transient internals,
                # then retain the segment's boundary output.
                if scope_internals:
                    internals = scope_internals.pop()
                    for key in scope_boundaries.pop():
                        pinned.discard(key)
                    for key in internals:
                        pinned.discard(key)
                        if key not in self._saved_sizes:
                            self._live.pop(key, None)
                            self._live_refs.pop(key, None)
                            self._live_module.pop(key, None)
                self._add_outputs(rec)  # boundary output retained
                self._refresh_peak()
                continue

            # Enter any newly opened scopes for this op's depth.
            while rec.scope > len(scope_internals):
                scope_internals.append(set())
                scope_boundaries.append(set())

            if rec.scope > 0:
                # First op at this depth: its inputs are the boundary inputs.
                if rec.scope == len(scope_internals) and not scope_boundaries[-1]:
                    scope_boundaries[-1].update(rec.inputs)
                    pinned.update(rec.inputs)
                # Produced outputs are scope internals, pinned until scope end.
                for key in rec.outputs:
                    if key not in rec.inputs:
                        scope_internals[-1].add(key)
                        pinned.add(key)

            self._add_outputs(rec)
            self._refresh_peak()
            # Free consumed storages whose last consumer just completed.
            for key in rec.inputs:
                remaining = consumer_count.get(key, 0) - 1
                consumer_count[key] = remaining
                if (
                    remaining <= 0
                    and key not in self._saved_sizes
                    and key not in self._input_sizes
                    and key not in pinned
                ):
                    self._live.pop(key, None)
                    self._live_refs.pop(key, None)
                    self._live_module.pop(key, None)

    def _add_outputs(self, rec: _OpRecord) -> None:
        module = rec.module
        for tensor, key in zip(rec.output_refs, rec.outputs, strict=False):
            bytes_ = _tensor_bytes(tensor)
            if key in rec.inputs:
                # View/alias/in-place: output shares an input storage. Never
                # create a second entry; max-guard the existing one.
                if key in self._live:
                    self._live[key] = max(self._live[key], bytes_)
                    self._live_refs[key] = tensor
                continue
            self._live[key] = max(self._live.get(key, 0), bytes_)
            self._live_refs[key] = tensor
            self._live_module.setdefault(key, module)
            self._per_layer[module] = self._per_layer.get(module, 0) + bytes_

        if rec.uncertain:
            self._notes.append(f"uncertain dispatch: {module}")
        if rec.inplace:
            self._notes.append(f"in-place mutation: {module}")

    def _pin_outputs(self, output: Any) -> None:
        for tensor in _extract_tensors(output):
            key = _storage_key(tensor)
            self._live[key] = max(self._live.get(key, 0), _tensor_bytes(tensor))
            self._live_refs[key] = tensor
            self._live_module.setdefault(key, _ROOT_LABEL)

    def _refresh_peak(self) -> None:
        total = sum(self._live.values())
        if total > self._peak_bytes:
            self._peak_bytes = total
            self._peak_live_snapshot = dict(self._live)
            grouped: dict[str, int] = {}
            for key, bytes_ in self._live.items():
                module = self._live_module.get(key, _UNKNOWN_LABEL)
                grouped[module] = grouped.get(module, 0) + bytes_
            self._peak_live_by_module = grouped

    def _finalize_peak(self) -> None:
        """Compute the retained-through-backward peak for saved-tensor runs.

        When the saved-tensor context is active, autograd pins the saved
        tensors AND the peak intermediate activations through the
        forward/backward boundary, alongside the model output.  The realistic
        forward peak is the union of the program-live-at-peak storages, the
        saved tensors, and the model output — each counted once at its max
        bytes.  This only raises the peak when the saved context contributed
        retained tensors; otherwise it leaves the program-liveness peak.
        """
        if not self._saved_sizes:
            return
        retained: dict[int, int] = {}
        for key, size in self._peak_live_snapshot.items():
            retained[key] = max(retained.get(key, 0), size)
        for key, (size, _tensor) in self._saved_sizes.items():
            retained[key] = max(retained.get(key, 0), size)
        # The model output joins the retained set only when the saved set
        # includes a storage beyond the program-live-at-peak activations (e.g.
        # an external model input saved for backward). When every saved tensor
        # is already a program activation, the realistic peak stays at the
        # program-liveness level and the small output does not inflate it.
        has_external_save = any(key not in self._produced_storages for key in self._saved_sizes)
        if has_external_save:
            for key, bytes_ in self._live.items():  # pinned model outputs
                retained[key] = max(retained.get(key, 0), bytes_)
        total = sum(retained.values())
        if total > self._peak_bytes:
            self._peak_bytes = total
            grouped: dict[str, int] = {}
            for key, bytes_ in retained.items():
                module = self._live_module.get(key, _UNKNOWN_LABEL)
                grouped[module] = grouped.get(module, 0) + bytes_
            self._peak_live_by_module = grouped

    def _wipe_on_exception(self) -> None:
        self._peak_bytes = 0
        self._trace.clear()
        self._live.clear()
        self._live_refs.clear()
        self._live_module.clear()
        self._per_layer.clear()
        self._peak_live_by_module.clear()
        self._peak_live_snapshot.clear()
        self._produced_storages.clear()
        self._saved_sizes.clear()
        self._input_sizes.clear()
        self._notes.clear()
        self._sdpa_recompute_storages.clear()
        self._used_sdpa_recompute = False
        self._sdpa_notes.clear()
        self._module_stack.clear()
