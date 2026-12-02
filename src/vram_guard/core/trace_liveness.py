"""Storage liveness tracker for the forward pass.

A :class:`torch.utils._python_dispatch.TorchDispatchMode`-based engine that
records every ATen op dispatched during a forward pass and replays the trace
afterwards to compute the exact last-use liveness of each tensor storage.

How it works
------------
A storage is live from the op that creates it until the last op that consumes
it finishes. The tracker records one ``OpRecord`` per dispatched op, then
replays the trace after the forward (root post-hook):

1. Count the consumers of each storage.
2. Walk the ops in order, tracking a live map keyed by storage.
3. At every op-output boundary, measure the summed live bytes (the forward
   peak) and free storages whose consumer count hits zero.
4. The walk only knows about forward ops, so it frees at the last *forward*
   use. Backward and the caller keep saved tensors, model outputs, and
   registered inputs alive past that — pin them and re-measure, since the
   retained-through-backward peak can exceed the forward peak.

Each storage is attributed to the innermost module running when it was created
(a leaf-module hook stack), so the peak snapshot keeps producer execution
order, which the backward estimator relies on.

Private torch APIs
------------------
This module and :mod:`vram_guard.core.backward` use private, underscore-
prefixed PyTorch modules — ``torch.utils._python_dispatch``
(``TorchDispatchMode``, ``_push_mode``, ``_pop_mode``) and
``torch.utils._pytree``. They are not public API and may change between
releases; the test suite pins their behavior and all usage stays in these two
modules.

Conservative guarantees (never under-predict)
---------------------------------------------
- Autograd saved tensors stay pinned through the forward/backward boundary.
- Model outputs stay pinned until :meth:`finalize_forward`.
- Parameters, buffers, and registered external inputs are not activation bytes.
- Aliases (view/transpose/expand/slice) share one storage, counted once.
- In-place, custom, or unsupported ops never silently lower the estimate:
  their storages are kept alive and a note is recorded in
  :attr:`conservative_notes` (:attr:`used_conservative_fallback` is set).

SDPA recompute awareness
------------------------
Flash/mem-efficient SDPA kernels recompute the ``[B,H,N,N]`` attention matrix
in backward; the math decomposition saves it. By default the tracker assumes
recompute (:attr:`used_sdpa_recompute` / :attr:`sdpa_notes` report it) and
pseudo-fuses the ``_safe_softmax`` window (score bmm → softmax → attn@V) into
one record whose footprint is q/k/v + attn_output, never the phantom
``[.., N, N]`` intermediates. Shape/order/scope surprises abort the fusion and
replay the suppressed records verbatim (conservative note).
``no_flash_attn=True`` disables both effects; manual attention is always
counted per-op.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode, _pop_mode, _push_mode
from torch.utils.hooks import RemovableHandle

from vram_guard.core._util import iter_output_tensors, storage_key, tensor_bytes
from vram_guard.core.sdpa import _MAX_FUSED_WINDOW_OPS, is_window_shape, sdpa_op_recompute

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
        "convolution",
        "native_layer_norm",
        "native_batch_norm",
        "_native_batch_norm_legit",
        "_native_batch_norm_legit_no_stats",
        "native_dropout",
        "mul",
        "mul_",
        "cos",
        "sin",
        "max_pool2d_with_indices",
        "split_with_sizes",
        "_unsafe_view",
        "bernoulli_",
        "div_",
    }
)


#: Note appended when an SDPA op runs in recompute mode.
_SDPA_RECOMPUTE_NOTE = (
    "the [B,H,N,N] attention-probability matrix of the _scaled_dot_product_attention* "
    "op family is modeled as recomputed by the fused kernel (flash/mem-efficient "
    "assumption): not counted as a backward save and pseudo-fused in the forward "
    "liveness (q/k/v + attn_output counted, phantom math intermediates dropped)"
)


def _window_keys(rec: _OpRecord, q: int, k: int) -> set[int]:
    """Output storage keys of *rec* whose tensors are ``[.., q, k]``-shaped."""
    return {key for key, tensor in zip(rec.outputs, rec.output_refs, strict=True) if is_window_shape(tensor, q, k)}


@dataclass(slots=True)
class _FusedWindow:
    """An open SDPA pseudo-fusion window awaiting its attn@V close."""

    # slots=True: created per fusion window on the hot dispatch path, keep instances small.
    geom: tuple[int, int]  # (q, k) attention-matrix geometry of the window
    window_inputs: set[int]  # input storage keys collected from the popped score chain
    suppressed: list[_OpRecord]  # popped score records + softmax + suppressed ops, dispatch order
    produced_nn: set[int]  # [.., q, k]-shaped storage keys produced inside the window
    count: int  # number of ops suppressed after the softmax
    module: str  # module label attributed to the synthetic record
    scope: int  # checkpoint-scope depth frozen when the window opened


@dataclass(slots=True)
class _OpRecord:
    """One dispatched ATen op captured during the tracked forward."""

    # slots=True: one record per dispatched op (thousands per forward), keep instances small.
    inputs: list[int] = field(default_factory=list)  # input storage keys
    outputs: list[int] = field(default_factory=list)  # output storage keys
    output_refs: list[torch.Tensor] = field(default_factory=list)  # strong refs
    inplace: bool = False
    uncertain: bool = False
    module: str = _UNKNOWN_LABEL
    scope: int = 0  # checkpoint-scope depth when this op ran (0 = outside)
    scope_end: bool = False


class TraceLivenessTracker(TorchDispatchMode):
    """Storage-liveness engine driven by an ATen dispatch trace.

    See the module docstring for the liveness model and conservative policy.
    """

    def __init__(self, no_flash_attn: bool = False) -> None:
        """Initialize the tracker with the SDPA recompute policy.

        Args:
            no_flash_attn: When True, disable SDPA recompute modeling and
                pseudo-fusion so every attention op is counted per-op
                (math-path semantics).
        """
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
        self._seen_notes: set[str] = set()
        self._sdpa_recompute_storages: set[int] = set()  # attention matrices modeled as recomputed
        self._used_sdpa_recompute: bool = False
        self._sdpa_notes: list[str] = []
        self._collecting: bool = False
        self._module_stack: list[str] = []
        self._fused: _FusedWindow | None = None  # open SDPA pseudo-fusion window
        # Records absorbed by closed fusion windows.  Held until the next
        # forward so their output_refs keep the suppressed storages' identities
        # unique (storage keys are id()-based) for the whole pass.
        self._fused_records: list[_OpRecord] = []
        self._handles: list[RemovableHandle] = []
        self._model: nn.Module | None = None
        self._pushed: bool = False

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def attach(self, model: nn.Module) -> None:
        """Push the dispatch mode and register forward hooks on *model*.

        Args:
            model: The module whose forward pass is to be tracked.
        """
        self.detach()
        self.reset()
        self._model = model
        # Storage keys of params and buffers: static model memory, never counted as activations.
        self._param_storages = {storage_key(p) for p in model.parameters()} | {storage_key(b) for b in model.buffers()}
        module_names = {id(m): name for name, m in model.named_modules()}
        self._all_module_names = module_names

        # Leaf-module stack hooks for per-layer attribution.
        self._leaf_names: dict[int, str] = {id(m): name for name, m in model.named_modules() if not any(m.children())}
        for module in model.modules():
            if not any(module.children()):
                self._handles.append(module.register_forward_pre_hook(self._module_pre_hook))
                self._handles.append(module.register_forward_hook(self._module_post_hook))

        # Root hooks to bracket each forward run.
        self._handles.append(model.register_forward_pre_hook(self._root_pre_hook))
        # Always run this hook to clean up even if the forward raises an exception.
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
        self._seen_notes.clear()
        self._sdpa_recompute_storages.clear()
        self._used_sdpa_recompute = False
        self._sdpa_notes.clear()
        self._collecting = False
        self._module_stack.clear()
        self._fused = None
        self._fused_records.clear()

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
        """Return the peak live activation memory observed, in bytes.

        Returns:
            The peak live activation memory in bytes.
        """
        return self._peak_bytes

    def per_layer_memory(self) -> dict[str, int]:
        """Return the accumulated produced-output bytes per module.

        Returns:
            A mapping from module name to produced-output bytes.
        """
        return dict(self._per_layer)

    def per_layer_live_at_peak(self) -> list[tuple[str, int]]:
        """Return per-module live bytes at the forward peak, in execution order.

        Returns:
            A list of ``(module_name, bytes)`` pairs in execution order.
        """
        return list(self._peak_live_by_module.items())

    def register_external_inputs(self, obj: object) -> None:
        """Record storage keys of external inputs to exclude from saved-tensor pinning.

        Args:
            obj: A tensor or nested structure of tensors to exclude.
        """
        for tensor in iter_output_tensors(obj):
            self._external_storages.add(storage_key(tensor))

    def add_model_inputs(self, obj: object) -> None:
        """Pin external model inputs into the live set so they count toward the peak.

        Args:
            obj: A tensor or nested structure of tensors to pin as model inputs.
        """
        for tensor in iter_output_tensors(obj):
            key = storage_key(tensor)
            self._live[key] = max(self._live.get(key, 0), tensor_bytes(tensor))
            self._live_refs[key] = tensor
            self._live_module.setdefault(key, _MODEL_INPUT_LABEL)
            self._input_sizes[key] = (tensor_bytes(tensor), tensor)
        self._refresh_peak()

    def mark_checkpointed(self, module: nn.Module) -> None:
        """Record *module* as gradient-checkpointed.

        Args:
            module: The module to mark as gradient-checkpointed.
        """
        name = self._all_module_names.get(id(module))
        if name is not None:
            self._checkpointed.add(name)

    @property
    def checkpointed_modules(self) -> tuple[str, ...]:
        """Return the names of gradient-checkpointed modules, sorted.

        Returns:
            A tuple of checkpointed module names in sorted order.
        """
        return tuple(sorted(self._checkpointed))

    @property
    def used_conservative_fallback(self) -> bool:
        """True when any uncertain/in-place op was handled conservatively.

        Returns:
            True when any conservative handling decision was recorded.
        """
        return bool(self._notes)

    @property
    def conservative_notes(self) -> tuple[str, ...]:
        """Notes describing each conservative handling decision.

        Returns:
            A tuple of notes describing each conservative decision.
        """
        return tuple(self._notes)

    @property
    def used_sdpa_recompute(self) -> bool:
        """True when any SDPA op ran in recompute mode (matrix not counted as saved).

        Returns:
            True when any SDPA op ran in recompute mode.
        """
        return self._used_sdpa_recompute

    @property
    def sdpa_notes(self) -> tuple[str, ...]:
        """Notes naming the SDPA recompute assumption per affected op.

        Returns:
            A tuple of notes naming the SDPA recompute assumption per op.
        """
        return tuple(self._sdpa_notes)

    @contextmanager
    def saved_tensors_context(self) -> Generator[None, None, None]:
        """Pin autograd saved tensors into the live set (union semantics).

        Yields:
            A context in which autograd saved tensors are pinned into the
            live set.
        """

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            """Pin a saved tensor into the live set unless it is static.

            Args:
                tensor: Tensor saved by autograd for the backward pass.

            Returns:
                The tensor unchanged (required by the saved-tensor hook
                contract).
            """
            key = storage_key(tensor)
            # SDPA attention matrices modeled as recomputed are not saved for
            # backward: the flash/mem-efficient kernel recomputes them, so they
            # must not be pinned through the forward/backward boundary.
            if key in self._sdpa_recompute_storages:
                return tensor
            # Exclude parameters/buffers and registered external inputs: they
            # are static memory or pinned separately, not incremental saves.
            if key not in self._param_storages and key not in self._external_storages:
                self._saved_sizes[key] = (tensor_bytes(tensor), tensor)
            return tensor

        def unpack(tensor: torch.Tensor) -> torch.Tensor:
            """Return a saved tensor unchanged.

            Args:
                tensor: Tensor being unpacked for the backward pass.

            Returns:
                The tensor unchanged (required by the saved-tensor hook
                contract).
            """
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield

    # ------------------------------------------------------------------
    #  Dispatch
    # ------------------------------------------------------------------

    def __torch_dispatch__(
        self, func: Any, types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        """Intercept and record every ATen op dispatched while collecting.

        When the tracker is collecting, the op is either recorded into the
        trace or absorbed into an open SDPA pseudo-fusion window, and
        ``_safe_softmax`` input/output storages are marked as recomputed so
        their saved tensors are never pinned. Ops dispatched while not
        collecting pass through to *func* unmodified.

        Args:
            func: The ATen op dispatched by the mode.
            types: The specialized tensor types involved in this dispatch.
            args: Positional arguments passed to *func*.
            kwargs: Keyword arguments passed to *func*.

        Returns:
            The result of dispatching *func* with the given arguments.
        """
        kwargs = kwargs or {}
        base_name = func.__name__.split(".", 1)[0]
        # Mark _safe_softmax input/output storages to skip saved-tensor packing
        # (a fused kernel recomputes this matrix). Inputs must be marked before
        # dispatch: the qk^T save fires inside the op.
        recompute = self._collecting and sdpa_op_recompute(base_name, args, self._no_flash_attn)
        if recompute and base_name == "_safe_softmax":
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    self._sdpa_recompute_storages.add(storage_key(arg))
        result = func(*args, **kwargs)
        if recompute and base_name == "_safe_softmax":
            for out in iter_output_tensors(result):
                self._sdpa_recompute_storages.add(storage_key(out))
        if recompute:
            self._used_sdpa_recompute = True
            self._sdpa_notes.append(f"{func.__name__}: {_SDPA_RECOMPUTE_NOTE}")
        if not self._collecting:
            return result
        if self._fused is not None:
            self._suppress_or_close_fused_op(func.__name__, args, result)
            return result
        if self._open_fused_window(func.__name__, args, result):
            return result
        self._record_op(func.__name__, args, result)
        return result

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
        self._fused = None
        self._fused_records.clear()

    def _root_post_hook(self, module: nn.Module, _args: Any, output: Any) -> None:
        del module, _args
        self._collecting = False
        self._module_stack.clear()
        if self._fused is not None:
            # Forward ended inside a fusion window (CLOSE never fired, e.g. the
            # model returns attention probabilities): flush verbatim before replay.
            self._abort_fused_window("sdpa fusion aborted: forward ended inside the window")
        if output is None:
            # Forward raised: wipe all state so a subsequent forward starts clean.
            self.reset()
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
        self._trace.append(self._build_record(op_name, args, result))

    def _build_record(self, op_name: str, args: tuple[Any, ...], result: Any) -> _OpRecord:
        rec = _OpRecord()
        base_name = op_name.split(".", 1)[0]
        in_tensors: list[int] = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                in_tensors.append(storage_key(arg))
        rec.inputs = [k for k in in_tensors if k not in self._param_storages]
        for out in iter_output_tensors(result):
            key = storage_key(out)
            if key not in self._param_storages:
                rec.output_refs.append(out)
                rec.outputs.append(key)
        rec.inplace = base_name.endswith("_") and bool(rec.inputs)
        rec.uncertain = base_name not in _SAFE_OPS
        rec.module = self._module_stack[-1] if self._module_stack else _ROOT_LABEL
        rec.scope = len(self._scope_stack)
        return rec

    # ------------------------------------------------------------------
    #  SDPA forward pseudo-fusion
    # ------------------------------------------------------------------

    def _open_fused_window(self, op_name: str, args: tuple[Any, ...], result: Any) -> bool:
        """Open a fusion window at a ``_safe_softmax`` dispatch; True when opened.

        Walks the trace backwards popping the ``[.., q, k]`` score-producing
        chain feeding the softmax (each popped record's outputs consumed by the
        next popped record or by the softmax input), removes those records from
        the trace, and starts suppressing subsequent ops until the attn@V matmul
        closes the window.  A standalone ``_safe_softmax`` (no score producer)
        opens nothing and is recorded normally.
        """
        base_name = op_name.split(".", 1)[0]
        if self._no_flash_attn or base_name != "_safe_softmax":
            return False
        probe = args[0] if args else None
        if not isinstance(probe, torch.Tensor) or probe.dim() < 2:
            return False
        q, k = int(probe.shape[-2]), int(probe.shape[-1])
        required = {storage_key(probe)}
        popped: list[_OpRecord] = []
        for rec in reversed(self._trace):
            if not rec.output_refs or not all(is_window_shape(t, q, k) for t in rec.output_refs):
                break
            if not required.intersection(rec.outputs):
                break
            popped.append(rec)
            required = set(rec.inputs)
        if not popped:
            return False
        popped.reverse()
        del self._trace[len(self._trace) - len(popped) :]
        window_inputs: set[int] = set()
        produced_nn: set[int] = set()
        for rec in popped:
            window_inputs.update(rec.inputs)
            produced_nn.update(_window_keys(rec, q, k))
        softmax_rec = self._build_record(op_name, args, result)
        produced_nn.update(_window_keys(softmax_rec, q, k))
        self._fused = _FusedWindow(
            geom=(q, k),
            window_inputs=window_inputs,
            suppressed=popped + [softmax_rec],
            produced_nn=produced_nn,
            count=0,
            module=self._module_stack[-1] if self._module_stack else _ROOT_LABEL,
            scope=len(self._scope_stack),
        )
        return True

    def _suppress_or_close_fused_op(self, op_name: str, args: tuple[Any, ...], result: Any) -> None:
        """Handle one op dispatched inside an open fusion window."""
        state = self._fused
        if state is None:
            return
        try:
            rec = self._build_record(op_name, args, result)
        except Exception:
            self._abort_fused_window("sdpa fusion aborted: op record construction failed")
            return
        if self._closes_fused_window(rec):
            self._close_fused_window(rec)
            return
        state.suppressed.append(rec)
        # Mid-window [.., q, k] outputs (dropout's dropped-probs mul) must join
        # produced_nn or the attn@V close check never fires.
        q, k = state.geom
        state.produced_nn.update(_window_keys(rec, q, k))
        state.count += 1
        if state.count > _MAX_FUSED_WINDOW_OPS:
            self._abort_fused_window(f"sdpa fusion aborted: window exceeded {_MAX_FUSED_WINDOW_OPS} suppressed ops")
        elif len(self._scope_stack) != state.scope:
            self._abort_fused_window("sdpa fusion aborted: checkpoint scope depth changed mid-window")

    def _closes_fused_window(self, rec: _OpRecord) -> bool:
        """True when *rec* is the attn@V matmul closing the open window.

        The close fires on the first op with a non-``[.., q, k]`` output that
        consumed an ``[.., q, k]`` storage produced inside the window.
        """
        state = self._fused
        if state is None or not rec.output_refs:
            return False
        q, k = state.geom
        if all(is_window_shape(t, q, k) for t in rec.output_refs):
            return False
        return bool(set(rec.inputs) & state.produced_nn)

    def _close_fused_window(self, closing: _OpRecord) -> None:
        """Collapse the window into ONE synthetic record at the attn@V boundary.

        The synthetic record's inputs are the union of the OPEN-walk collected
        keys and every suppressed op's input keys, minus the phantom ``[.., q,
        k]`` storages produced inside the window — this keeps v's projection
        storage (which enters only via post-softmax view/expand ops) and the
        scaled-q/scaled-k copies live until the fused boundary.
        """
        state = self._fused
        if state is None:
            return
        q, k = state.geom
        inputs = set(state.window_inputs)
        for rec in state.suppressed:
            inputs.update(rec.inputs)
        inputs.update(closing.inputs)
        inputs -= state.produced_nn
        output_refs: list[torch.Tensor] = []
        outputs: list[int] = []
        for tensor, key in zip(closing.output_refs, closing.outputs, strict=True):
            if is_window_shape(tensor, q, k):
                continue
            output_refs.append(tensor)
            outputs.append(key)
        # Bookkeeping record: carries the absorbed records' output keys so
        # storages produced inside the window (e.g. the v bmm-copy, an
        # autograd save) stay classified as trace-produced, not external.
        # It has no input/output_refs, so replay adds nothing to the live set.
        absorbed = _OpRecord(module=state.module, scope=state.scope)
        for rec in state.suppressed:
            absorbed.outputs.extend(rec.outputs)
        fused_record = _OpRecord(
            inputs=sorted(inputs), outputs=outputs, output_refs=output_refs, module=state.module, scope=state.scope
        )
        self._trace.append(absorbed)
        self._trace.append(fused_record)
        # Mid-window [.., q, k] outputs (dropout mask, dropped probs) never exist
        # as saved tensors under a fused kernel (RNG-recomputed), so exclude
        # them from save pinning — only once the window closed successfully.
        # Evict too: their pack hooks fired mid-window, before this point.
        for rec in state.suppressed:
            for key in _window_keys(rec, q, k):
                self._sdpa_recompute_storages.add(key)
                self._saved_sizes.pop(key, None)
        self._fused_records.extend(state.suppressed)
        self._fused = None

    def _append_note(self, note: str) -> None:
        """Record a conservative-handling note once while preserving insertion order."""
        if note not in self._seen_notes:
            self._seen_notes.add(note)
            self._notes.append(note)

    def _abort_fused_window(self, reason: str) -> None:
        """Flush the window's records back into the trace verbatim (conservative)."""
        state = self._fused
        if state is None:
            return
        self._trace.extend(state.suppressed)
        self._fused = None
        self._append_note(reason)

    def begin_checkpoint_block(self) -> None:
        """Open a checkpoint scope: the boundary input is retained, internals transient."""
        self._scope_stack.append(len(self._trace))

    def end_checkpoint_block(self, result: object) -> None:
        """Close a checkpoint scope, releasing transient internals.

        Args:
            result: The output of the checkpointed block, whose tensors are
                retained as the block boundary.
        """
        if not self._scope_stack:
            return
        self._scope_stack.pop()
        rec = _OpRecord(scope_end=True)
        for tensor in iter_output_tensors(result):
            key = storage_key(tensor)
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

        # Checkpoint-scope bookkeeping.
        scope_internals: list[set[int]] = []
        scope_boundaries: list[set[int]] = []
        pinned: set[int] = set()

        for rec in self._trace:
            if rec.scope_end:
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
                self._add_outputs(rec)
                self._refresh_peak()
                continue

            while rec.scope > len(scope_internals):
                scope_internals.append(set())
                scope_boundaries.append(set())

            if rec.scope > 0:
                if rec.scope == len(scope_internals) and not scope_boundaries[-1]:
                    scope_boundaries[-1].update(rec.inputs)
                    pinned.update(rec.inputs)
                for key in rec.outputs:
                    if key not in rec.inputs:
                        scope_internals[-1].add(key)
                        pinned.add(key)

            self._add_outputs(rec)
            self._refresh_peak()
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
            bytes_ = tensor_bytes(tensor)
            if key in rec.inputs:
                if key in self._live:
                    self._live[key] = max(self._live[key], bytes_)
                    self._live_refs[key] = tensor
                continue
            self._live[key] = max(self._live.get(key, 0), bytes_)
            self._live_refs[key] = tensor
            self._live_module.setdefault(key, module)
            self._per_layer[module] = self._per_layer.get(module, 0) + bytes_

        if rec.uncertain:
            self._append_note(f"uncertain dispatch: {module}")
        if rec.inplace:
            self._append_note(f"in-place mutation: {module}")

    def _pin_outputs(self, output: Any) -> None:
        """Pin returned tensors in the live set until forward finalization."""
        for tensor in iter_output_tensors(output):
            key = storage_key(tensor)
            self._live[key] = max(self._live.get(key, 0), tensor_bytes(tensor))
            self._live_refs[key] = tensor
            self._live_module.setdefault(key, _ROOT_LABEL)

    def _refresh_peak(self) -> None:
        """Update the peak bytes and per-module snapshot for the live set."""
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

        The replayed trace measures forward liveness, but tensors saved by
        autograd remain resident until backward consumes them.
        Therefore the retained peak is the union of the forward peak, autograd-saved tensors,
        and any external tensors still live at the end of the forward pass.
        Storage keys make this a true union: aliases and duplicate references
        are counted once. The result updates the peak only when this retained
        set is larger than the forward peak.
        """
        if not self._saved_sizes:
            return
        retained: dict[int, int] = {}
        for key, size in self._peak_live_snapshot.items():
            retained[key] = max(retained.get(key, 0), size)
        for key, (size, _tensor) in self._saved_sizes.items():
            retained[key] = max(retained.get(key, 0), size)
        has_external_save = any(key not in self._produced_storages for key in self._saved_sizes)
        if has_external_save:
            for key, bytes_ in self._live.items():
                retained[key] = max(retained.get(key, 0), bytes_)
        total = sum(retained.values())
        if total > self._peak_bytes:
            self._peak_bytes = total
            grouped: dict[str, int] = {}
            for key, bytes_ in retained.items():
                module = self._live_module.get(key, _UNKNOWN_LABEL)
                grouped[module] = grouped.get(module, 0) + bytes_
            self._peak_live_by_module = grouped
