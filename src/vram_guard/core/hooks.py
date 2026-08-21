"""Activation tracking hooks for PyTorch models.

Provides :class:`ActivationTracker`, which registers forward hooks on every
leaf module of a :class:`torch.nn.Module` and tracks peak activation memory.

The tracker uses a reference-counted liveness approximation: it maintains a
set of tensors that are still alive during the forward pass and records the
maximum live memory observed at any leaf module. Each tensor in the live set
carries a reference count; the count is incremented when a downstream consumer
declares intent (pre-hook) and decremented when the consumer finishes without
the tensor in its output. The tensor is freed only when its refcount reaches
zero.

When an optional consumer graph is available (built from
``torch.fx.symbolic_trace``), the tracker initialises each output's refcount
to the exact number of downstream consumers.  The pre-hook skips incrementing
for graph-managed tensors, so each consumer's post-hook decrement brings the
refcount one step closer to zero.  This gives correct liveness for fan-out
topologies (e.g. residual connections, multi-head attention) where the dynamic
fallback would free a shared tensor too early.

Without a consumer graph the tracker uses a conservative fallback: input
tensors are never freed mid-pass, so every live tensor is retained until the
end of the forward.  This yields a conservative upper bound on peak
activation memory — shared fan-out tensors cannot be freed before their later
consumers — at the cost of overcounting for sequential topologies.  The
:attr:`used_fallback` property reports whether the last :meth:`attach`
produced no consumer graph, and :meth:`finalize_forward` clears the per-run
live state after a forward pass.  External model inputs can additionally be
pinned into the live set via :meth:`add_model_inputs` (the profiler's
``include_input_in_peak`` option), which applies the same retain-until-end
rule in graph mode too: the input batch is resident memory for the whole
forward, yet never passes through a leaf post-hook.

The live set is keyed by *storage identity* (see :func:`_storage_key`), so
views that alias the same underlying storage (``view``, ``transpose``,
slices) are counted once instead of once per tensor object.  Storage dedup
applies on both real and meta devices: ``untyped_storage()`` returns the
stable per-storage wrapper that aliased views share, so ``id`` of that
wrapper is a device-independent storage identity.  A known caveat is that
in-place ops on shared storage mutate the bytes of every aliased view
simultaneously; the tracker reflects the storage as a single live entry.

Additionally, ``_forward_order`` records ``(module_name, activation_bytes)``
for every leaf module in execution order, providing a reproducible trace of
the forward pass.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from vram_guard.core.dag import build_consumer_graph


def _extract_tensors(obj: object) -> list[torch.Tensor]:
    """Recursively extract all :class:`torch.Tensor` instances from *obj*.

    Handles a single tensor, ``tuple`` / ``list`` of tensors, and
    nested ``dict`` of tensors.

    Args:
        obj: The module output to traverse.

    Returns:
        A flat list of tensors found in *obj*.
    """
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, tuple | list):
        list_result: list[torch.Tensor] = []
        for item in obj:
            list_result.extend(_extract_tensors(item))
        return list_result
    if isinstance(obj, dict):
        dict_result: list[torch.Tensor] = []
        for value in obj.values():
            dict_result.extend(_extract_tensors(value))
        return dict_result
    return []


def _tensor_bytes(t: torch.Tensor) -> int:
    """Return the byte size of a tensor (``numel() * element_size()``)."""
    return t.numel() * t.element_size()


def _storage_key(t: torch.Tensor) -> int:
    """Return the storage identity of *t*, stable across devices and aliases.

    ``untyped_storage()`` returns a wrapper that is cached per storage and
    shared by every aliased view (``view``, ``transpose``, slices) on both
    real and meta devices, so ``id`` of that wrapper is a stable storage
    identity: two views of one storage produce the same key, and two
    distinct storages produce distinct keys while both are alive.  This
    makes the live set's dedup device-independent (the meta device has no
    usable ``data_ptr()``, so the old key fell back to ``id(t)`` and counted
    aliased views on meta as separate allocations).

    ``id`` is only stable while the storage object is alive; the tracker
    holds a strong reference to a tensor (and therefore its storage) for
    every entry in ``_live`` via ``_live_refs``, so a key can never be
    recycled for a different storage while it is live.
    """
    return id(t.untyped_storage())


# Producer label for external model inputs pinned into the live set via
# :meth:`ActivationTracker.add_model_inputs`. Cannot collide with a module
# name from ``named_modules()``, which never contains angle brackets.
_MODEL_INPUT_LABEL = "<model_input>"


# allow: SIZE_OK — single cohesive ActivationTracker class + helpers; the
# dag-tensor-lifetime plan's serial hooks.py lane (T7/T8/T9) keeps adding to
# this file, and splitting is a separate refactor task outside that scope.
class ActivationTracker:
    """Tracks peak activation memory during a forward pass.

    The tracker uses a forward pre-hook to record each leaf module's input
    tensor IDs and a forward post-hook to update a live set of output tensors.
    Reference counts track how many downstream consumers still need each live
    tensor; a tensor is freed only when its refcount reaches zero.

    :attr:`_forward_order` records ``(module_name, activation_bytes)`` for
    every leaf module in execution order.

    Example::

        model = torch.nn.Sequential(torch.nn.Linear(10, 20), torch.nn.ReLU())
        tracker = ActivationTracker()
        tracker.attach(model)
        model(torch.empty(1, 10))
        print(tracker.get_activation_memory())  # peak activation bytes
        print(tracker._forward_order)           # [(name, bytes), ...]
        tracker.detach()
    """

    def __init__(self) -> None:
        """Initialize an activation tracker."""
        self._peak_bytes: int = 0
        self._live: dict[int, int] = {}
        # Strong references for every entry in ``_live``.  ``_live`` is keyed
        # by storage identity (``data_ptr`` for real tensors, ``id()`` for
        # meta tensors), which is only unique while the underlying object is
        # alive.  Without holding a reference here, a tensor can be garbage
        # collected mid-forward and a later tensor allocated at the same
        # address collides with the stale key — the ``max`` guard then
        # dedupes a genuinely new activation against an entry that no longer
        # exists.  Keeping the tensor alive for as long as its key is in
        # ``_live`` makes the tracking allocator-independent.
        self._live_refs: dict[int, torch.Tensor] = {}
        self._refcounts: dict[int, int] = {}
        self._pending_inputs: dict[int, list[int]] = {}
        self._per_layer: dict[str, int] = {}
        self._handles: list[RemovableHandle] = []
        self._module_name_map: dict[int, str] = {}
        self._all_module_names: dict[int, str] = {}
        self._checkpointed_names: set[str] = set()
        self._forward_order: list[tuple[str, int]] = []
        self._graph_consumer_counts: dict[str, int | tuple[int, ...]] | None = None
        self._graph_managed: set[int] = set()
        self._tid_to_module: dict[int, str] = {}
        self._peak_live_by_module: dict[str, int] = {}
        self._checkpoint_scopes: list[set[int]] = []
        self._input_tids: set[int] = set()
        #: Storage keys of tensors pinned by the saved-tensor hook (see
        #: :meth:`saved_tensors_context`): autograd-pinned saved tensors are
        #: genuine allocations during the forward and must not be freed by
        #: the consumer-cleanup path.
        self._saved_tids: set[int] = set()
        #: Storage keys of the model's parameters and buffers, populated at
        #: :meth:`attach`. These are always-resident static memory counted by
        #: the breakdown, so the saved-tensor pin excludes them.
        self._param_tids: set[int] = set()

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def attach(self, model: nn.Module) -> None:
        """Register hooks on every leaf module of *model*.

        A leaf module is one with no children
        (``len(list(module.children())) == 0``). Any previously attached
        hooks are removed and accumulated state is reset before re-attaching.
        Both a forward pre-hook and a forward hook are registered for each leaf.

        If ``torch.fx.symbolic_trace`` succeeds, a consumer graph is built
        and stored for use in the post-hook.  Tracing failures (dynamic
        control flow, graph breaks) silently fall back to dynamic refcounting.

        Args:
            model: The PyTorch module to instrument.
        """
        self.detach()
        self.reset()

        self._graph_consumer_counts = build_consumer_graph(model)
        # Parameter/buffer storages are always-resident static memory counted
        # separately by the breakdown; the saved-tensor pin must not fold them
        # into the activation peak. ``id(untyped_storage())`` keys are stable
        # while the model holds the parameter alive.
        self._param_tids = {_storage_key(p) for p in model.parameters()} | {_storage_key(b) for b in model.buffers()}

        for name, module in model.named_modules():
            self._all_module_names[id(module)] = name
            if len(list(module.children())) == 0:
                self._module_name_map[id(module)] = name
                self._handles.append(module.register_forward_pre_hook(self._peak_pre_hook))
                self._handles.append(module.register_forward_hook(self._peak_hook))

    def detach(self) -> None:
        """Remove all registered hooks.

        Accumulated state is preserved so that ``get_activation_memory``
        and ``per_layer_memory`` remain readable after detachment.
        """
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._module_name_map.clear()
        self._pending_inputs.clear()
        self._graph_managed.clear()
        self._checkpoint_scopes.clear()
        self._input_tids.clear()
        self._saved_tids.clear()
        self._param_tids.clear()

    def get_activation_memory(self) -> int:
        """Return the peak activation memory observed in bytes.

        Returns:
            Maximum live activation memory during the tracked forward passes.
        """
        return self._peak_bytes

    @property
    def used_fallback(self) -> bool:
        """Return True when the last :meth:`attach` produced no consumer graph.

        When True, the tracker ran in conservative-fallback mode: input
        tensors were retained until the end of the forward, so
        :meth:`get_activation_memory` is a conservative upper bound.
        """
        return self._graph_consumer_counts is None

    def reset(self) -> None:
        """Clear accumulated activation state, keeping hooks attached."""
        self._peak_bytes = 0
        self._live.clear()
        self._live_refs.clear()
        self._refcounts.clear()
        self._pending_inputs.clear()
        self._per_layer.clear()
        self._checkpointed_names.clear()
        self._forward_order.clear()
        self._graph_managed.clear()
        self._tid_to_module.clear()
        self._peak_live_by_module.clear()
        self._checkpoint_scopes.clear()
        self._input_tids.clear()
        self._saved_tids.clear()

    def finalize_forward(self) -> None:
        """Clear per-run live state after a forward pass.

        Clears ``_live``, ``_refcounts``, ``_pending_inputs``,
        ``_graph_managed``, ``_input_tids``, ``_saved_tids``, and
        ``_checkpoint_scopes`` so a new forward run starts from a clean
        slate.  ``_peak_bytes`` and ``per_layer_memory`` are preserved — they
        accumulate across runs.  ``_forward_order`` is intentionally NOT
        cleared here; per-run forward-order scoping is a separate concern.
        """
        self._live.clear()
        self._live_refs.clear()
        self._refcounts.clear()
        self._pending_inputs.clear()
        self._graph_managed.clear()
        self._checkpoint_scopes.clear()
        self._input_tids.clear()
        self._saved_tids.clear()

    def run_forward_order(self) -> list[tuple[str, int]]:
        """Return and consume the current forward-order trace.

        Returns a copy of ``_forward_order`` — the ``(module_name,
        activation_bytes)`` entries recorded during the most recent forward
        run — and clears it, so each invocation consumes exactly one forward
        run.  Also calls :meth:`finalize_forward` to drop any live tensors
        whose only consumers were non-module nodes.  A second call returns
        ``[]``.
        """
        order = list(self._forward_order)
        self._forward_order.clear()
        self.finalize_forward()
        return order

    def per_layer_memory(self) -> dict[str, int]:
        """Return a mapping from module name to accumulated output bytes.

        Returns:
            A dictionary where keys are module names (from
            :meth:`torch.nn.Module.named_modules`) and values are the total
            output bytes produced by each module across all forward passes.
        """
        return dict(self._per_layer)

    def per_layer_live_at_peak(self) -> list[tuple[str, int]]:
        """Return per-module activation bytes live at the forward peak.

        Returns a list of ``(module_name, activation_bytes)`` pairs captured
        when the tracker's peak was last raised — the live set at that
        moment grouped by producer module, in forward execution order (the
        order in which the producers' outputs entered the live set).
        ``sum(bytes)`` equals :meth:`get_activation_memory` (best-effort; see
        the dedup note in :meth:`_peak_hook`).  Unlike
        :meth:`run_forward_order`, this does NOT consume forward order.
        Checkpointed modules are included when their transient activations
        are live at the peak (see :meth:`begin_checkpoint_block`); those
        activations are released when the checkpointed block completes.

        The execution-order contract matters: callers such as
        :func:`vram_guard.core.backward_peak.compute_backward_peak` walk the
        list in reverse to simulate the backward pass, so the ordering must
        reflect producer execution order, not name order.
        """
        return list(self._peak_live_by_module.items())

    def mark_checkpointed(self, module: nn.Module) -> None:
        """Mark *module* and its descendants as gradient-checkpointed.

        Checkpointed leaf modules contribute their output activations to the
        live set *transiently*: the block's forward materializes them, so
        they count toward the forward peak, and they are released by
        :meth:`end_checkpoint_block` when the block completes (the backward
        pass recomputes them).  Checkpointed leaves never decrement their
        inputs — the block's boundary input is retained for the backward
        recompute.
        """
        name = self._all_module_names.get(id(module))
        if name is not None:
            self._checkpointed_names.add(name)

    @property
    def checkpointed_modules(self) -> tuple[str, ...]:
        """Return the names of gradient-checkpointed modules detected so far.

        Populated by the patched ``torch.utils.checkpoint`` via
        :meth:`mark_checkpointed` during a tracked forward; empty when the
        model does not call ``torch.utils.checkpoint``.  Sorted for
        determinism.
        """
        return tuple(sorted(self._checkpointed_names))

    def add_live_tensors(self, obj: object) -> None:
        """Add tensors from *obj* to the live set and update the peak.

        New tensors are added with a refcount of zero; downstream consumers
        will increment the refcount via the pre-hook when they declare intent
        to use them.  When a checkpoint scope is active, the added tensors
        are also registered in that scope (they belong to the checkpointed
        block and will be released by :meth:`end_checkpoint_block`).
        """
        tensors = _extract_tensors(obj)
        for t in tensors:
            tid = _storage_key(t)
            # Never shrink an existing live entry: a view of an already-live
            # storage (slicing, ``narrow``, chunk heads) reports fewer bytes
            # than the storage it aliases, which is still fully allocated.
            self._live[tid] = max(self._live.get(tid, 0), _tensor_bytes(t))
            self._live_refs[tid] = t
            if tid not in self._refcounts:
                self._refcounts[tid] = 0
        if self._checkpoint_scopes:
            self._checkpoint_scopes[-1].update(_storage_key(t) for t in tensors)
        peak = sum(self._live.values())
        if peak > self._peak_bytes:
            self._peak_bytes = peak
            # Rebuild the snapshot so sum(per_layer_live_at_peak()) == the new
            # peak (the invariant compute_backward_peak relies on). Tensors
            # added here have no producer, so they fall back to "unknown".
            self._peak_live_by_module = {}
            for tid, bytes_ in self._live.items():
                producer = self._tid_to_module.get(tid, "unknown")
                self._peak_live_by_module[producer] = self._peak_live_by_module.get(producer, 0) + bytes_

    def add_model_inputs(self, obj: object) -> None:
        """Pin external model inputs into the live set so they count toward the peak.

        The top-level model is never a leaf module, so its input batch never
        passes through a leaf post-hook and would otherwise be invisible to the
        tracker — yet it is genuinely resident memory for the whole forward
        pass (the training loop holds the batch until the step completes).  This
        method adds the input tensors to the live set and *pins* them: the
        refcount cleanup in :meth:`_peak_hook` never frees them mid-pass, so
        they stay live from before the forward starts until
        :meth:`finalize_forward`.  They are attributed to the
        :data:`_MODEL_INPUT_LABEL` producer in the peak snapshot, and therefore
        stay live throughout the backward-peak simulation too (the input is
        still resident during the same training step's backward pass).

        Tensors are keyed by storage identity like every other live entry, so a
        model that outputs a view of its input does not double-count it.
        """
        tensors = _extract_tensors(obj)
        for t in tensors:
            tid = _storage_key(t)
            self._live[tid] = max(self._live.get(tid, 0), _tensor_bytes(t))
            self._live_refs[tid] = t
            self._refcounts.setdefault(tid, 0)
            self._tid_to_module[tid] = _MODEL_INPUT_LABEL
            self._input_tids.add(tid)
        peak = sum(self._live.values())
        if peak > self._peak_bytes:
            self._peak_bytes = peak
            self._peak_live_by_module = {}
            for tid, bytes_ in self._live.items():
                producer = self._tid_to_module.get(tid, "unknown")
                self._peak_live_by_module[producer] = self._peak_live_by_module.get(producer, 0) + bytes_

    def register_external_inputs(self, obj: object) -> None:
        """Record the storage keys of the model's external input batch.

        Autograd saves the model's external inputs for the backward pass (an
        op's backward needs them to compute weight gradients), so without this
        registration the saved-tensor pin would fold the input batch into the
        forward peak even when ``include_input_in_peak`` is off.  Recording
        the keys here — without adding them to the live set — makes the
        saved-tensor pin skip them; the input only counts toward the peak when
        the caller additionally pins it via :meth:`add_model_inputs`.
        """
        for tensor in _extract_tensors(obj):
            self._input_tids.add(_storage_key(tensor))

    @contextmanager
    def saved_tensors_context(self) -> Iterator[None]:
        """Context manager that pins autograd saved tensors into the live set.

        On a real device, autograd keeps every saved tensor allocated through
        the forward pass (they are consumed only during the backward), so the
        true forward allocation is the union of the program-live set and the
        saved tensors accumulated so far.  The program-liveness-only peak
        under-counts activation-heavy models by exactly that saved set.

        While this context is active, each tensor autograd saves during a
        tracked forward is pinned into the live set as an additional resident
        entry (see :meth:`_pin_saved`), so :meth:`get_activation_memory`
        reports the union peak.  Pinned entries are excluded from the
        consumer-cleanup path and released by :meth:`finalize_forward`.

        Gradient checkpointing is handled naturally: a real
        ``torch.utils.checkpoint`` call installs its own inner saved-tensor
        hooks that shadow this context's hooks for the segment, so the
        segment's internal saves are neither pinned nor retained — matching
        the recompute semantics — while the boundary output saved by the
        downstream consumer is pinned.
        """

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            self._pin_saved(tensor)
            return tensor

        def unpack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield

    def _pin_saved(self, tensor: torch.Tensor) -> None:
        """Pin one autograd-saved tensor into the live set (union semantics).

        The saved tensor's storage is keyed identically to module outputs
        (see :func:`_storage_key`), so a storage that is both a live module
        output and a saved tensor is counted once (the max-guard keeps the
        larger entry).  External inputs and parameter/buffer storages are
        skipped: the former are only counted via :meth:`add_model_inputs`, and
        the latter are always-resident static memory counted by the breakdown.
        """
        tid = _storage_key(tensor)
        if tid in self._input_tids or tid in self._param_tids or tid in self._saved_tids:
            return
        self._saved_tids.add(tid)
        self._live[tid] = max(self._live.get(tid, 0), _tensor_bytes(tensor))
        self._live_refs[tid] = tensor
        self._refcounts.setdefault(tid, 0)
        peak = sum(self._live.values())
        if peak > self._peak_bytes:
            self._peak_bytes = peak
            self._peak_live_by_module = {}
            for tid_, bytes_ in self._live.items():
                producer = self._tid_to_module.get(tid_, "unknown")
                self._peak_live_by_module[producer] = self._peak_live_by_module.get(producer, 0) + bytes_

    def begin_checkpoint_block(self) -> None:
        """Push a new checkpoint scope onto the tracker's scope stack.

        Called by the patched ``torch.utils.checkpoint`` before a
        checkpointed segment runs.  While the scope is active, every output
        of a checkpointed leaf module — and every tensor added via
        :meth:`add_live_tensors` — is registered in the scope instead of
        being held for the whole forward pass: the segment's internal
        activations are materialized during the segment's forward, so they
        count toward the forward peak, but they are released when the
        segment completes because the backward pass recomputes them.
        Checkpointed leaves do NOT decrement their inputs while a scope is
        active: the segment's boundary input is retained for the backward
        recompute.  Nested checkpoint calls (a checkpoint inside a
        checkpoint) simply push further scopes.
        """
        self._checkpoint_scopes.append(set())

    def end_checkpoint_block(self, result: object) -> None:
        """Pop the innermost checkpoint scope and release its internals.

        Called by the patched ``torch.utils.checkpoint`` after a checkpointed
        segment's forward completes.  Removes every activation registered in
        the innermost scope from the live set and the refcount map (they are
        recomputed during backward), then re-adds the segment's *boundary
        output* via :meth:`add_live_tensors` — real gradient checkpointing
        retains the segment output as a saved tensor for the backward pass,
        so it stays live (and is registered in the enclosing scope, if any,
        for nested blocks).  Calling this without an active scope is a no-op
        for the release step; the result is still added to the live set.
        """
        if not self._checkpoint_scopes:
            self.add_live_tensors(result)
            return
        scope = self._checkpoint_scopes.pop()
        # Save the boundary output's liveness metadata before the scope pop
        # wipes it. add_live_tensors() re-adds it with the defaults (refcount
        # 0, unmanaged), so the first consumer's post-hook frees it and later
        # consumers undercount; the saved values are restored below.
        result_tids = {_storage_key(t) for t in _extract_tensors(result)}
        saved_refcounts = {tid: self._refcounts[tid] for tid in result_tids if tid in self._refcounts}
        saved_graph_managed = {tid for tid in result_tids if tid in self._graph_managed}
        for tid in scope:
            if tid in self._saved_tids or tid in self._input_tids:
                # Saved-pinned tensors and pinned external inputs are released
                # by finalize_forward, not by the scope: they remain resident
                # for the backward pass (or for the whole step), so evicting
                # them here would under-count the forward peak.
                continue
            self._live.pop(tid, None)
            self._live_refs.pop(tid, None)
            self._refcounts.pop(tid, None)
            self._graph_managed.discard(tid)
        self.add_live_tensors(result)
        # Restore the boundary output's refcount and graph-managed membership so
        # graph-mode consumers decrement it correctly across all consumers.
        for tid, count in saved_refcounts.items():
            self._refcounts[tid] = count
        self._graph_managed |= saved_graph_managed

    # ------------------------------------------------------------------
    #  Internal
    # ------------------------------------------------------------------

    def _consumer_count_for(self, module_name: str, position: int) -> int:
        """Return the consumer count for *module_name*'s output at *position*.

        ``build_consumer_graph`` returns an ``int`` for single-output modules
        and a ``tuple[int, ...]`` of per-output-position counts for
        multi-output modules; *position* indexes the output list produced by
        ``_extract_tensors``.  Falls back to zero (retain-until-end) when the
        module has no graph entry.
        """
        counts = self._graph_consumer_counts
        if counts is None:
            return 0
        entry = counts.get(module_name, 0)
        if isinstance(entry, tuple):
            return entry[position] if position < len(entry) else 0
        return entry

    def _peak_pre_hook(self, module: nn.Module, input: tuple[Any, ...]) -> None:
        """Forward pre-hook callback — records input tensor IDs and increments refcounts.

        When a consumer graph is available, refcount increments are skipped for
        graph-managed tensors (the graph already accounts for all consumers).
        External inputs that are not in the live set are never incremented.
        """
        tensors = _extract_tensors(input)
        self._pending_inputs[id(module)] = [_storage_key(t) for t in tensors]
        for t in tensors:
            tid = _storage_key(t)
            if (
                tid in self._live
                and tid not in self._graph_managed
                and tid not in self._input_tids
                and tid not in self._saved_tids
            ):
                self._refcounts[tid] = self._refcounts.get(tid, 0) + 1

    def _peak_hook(self, module: nn.Module, _input: object, output: object) -> None:
        """Forward hook callback — updates live set, refcounts, and peak.

        When a consumer graph is available, output refcounts are initialized
        from the graph's consumer counts (the full count, not count minus
        one).  The pre-hook skips incrementing for graph-managed tensors, so
        each consumer's post-hook decrement brings the refcount one step
        closer to zero.  The tensor is freed only when the refcount reaches
        zero — after *all* N consumers have processed it.  Outputs with
        non-module consumers (``torch.cat``, ``+``, ...) have no hook to
        decrement: pure non-module consumers keep the count at zero, and
        mixed module+non-module consumers are counted one higher (see
        :func:`vram_guard.core.dag.build_consumer_graph`), so such tensors
        are retained until the end of the forward pass.

        Without a graph, input tensors are retained until the end of the
        forward (conservative upper bound): the input-cleanup loop is
        skipped entirely, so shared fan-out tensors cannot be freed before
        their later consumers.
        """
        output_tensors = _extract_tensors(output)
        output_bytes_all = sum(_tensor_bytes(t) for t in output_tensors)

        module_name = self._module_name_map.get(id(module), "unknown")
        self._forward_order.append((module_name, output_bytes_all))

        if self._is_checkpointed(module):
            # Checkpointed leaves contribute their outputs to the live set
            # TRANSIENTLY: the segment's forward materializes them, so they
            # count toward the forward peak, and they are registered in the
            # innermost checkpoint scope so that end_checkpoint_block()
            # releases them when the segment completes (the backward pass
            # recomputes them).  Their *inputs* are intentionally NOT
            # decremented here, matching real gradient checkpointing: the
            # segment's boundary input is retained for the backward recompute,
            # and each internal activation stays live for the whole segment
            # (the segment function's Python frame holds every local until it
            # returns).  Only the pending-input entry is consumed, keeping
            # per-run state clean.
            self._pending_inputs.pop(id(module), None)
            output_bytes_new = sum(_tensor_bytes(t) for t in output_tensors if _storage_key(t) not in self._live)

            peak_during = sum(self._live.values()) + output_bytes_new
            new_peak = peak_during > self._peak_bytes
            if new_peak:
                self._peak_bytes = peak_during

            for position, t in enumerate(output_tensors):
                tid = _storage_key(t)
                # Never shrink an existing live entry (see the normal path).
                self._live[tid] = max(self._live.get(tid, 0), _tensor_bytes(t))
                self._live_refs[tid] = t
                self._tid_to_module[tid] = module_name
                if self._checkpoint_scopes:
                    self._checkpoint_scopes[-1].add(tid)
                if self._graph_consumer_counts is not None:
                    count = self._consumer_count_for(module_name, position)
                    self._refcounts[tid] = count
                    self._graph_managed.add(tid)
                elif tid not in self._refcounts:
                    self._refcounts[tid] = 0

            # Snapshot the live set grouped by producer module at the new
            # peak (same invariant as the normal path: taken after the
            # current module's output joined ``_live``; the max-guard keeps
            # every entry at its storage's full footprint).
            if new_peak:
                self._peak_live_by_module = {}
                for tid, bytes_ in self._live.items():
                    producer = self._tid_to_module.get(tid, "unknown")
                    self._peak_live_by_module[producer] = self._peak_live_by_module.get(producer, 0) + bytes_

            self._update_per_layer(module, output_bytes_all)
            return

        output_ids = {_storage_key(t) for t in output_tensors}
        input_ids = self._pending_inputs.pop(id(module), [])
        output_bytes_new = sum(_tensor_bytes(t) for t in output_tensors if _storage_key(t) not in self._live)

        peak_during = sum(self._live.values()) + output_bytes_new
        new_peak = peak_during > self._peak_bytes
        if new_peak:
            self._peak_bytes = peak_during

        for position, t in enumerate(output_tensors):
            tid = _storage_key(t)
            # Never shrink an existing live entry: a module may output a view
            # of an already-live storage (attention heads, pooling, slicing),
            # which reports fewer bytes than the still-fully-allocated
            # storage it aliases.  ``max`` keeps the storage's full footprint.
            self._live[tid] = max(self._live.get(tid, 0), _tensor_bytes(t))
            self._live_refs[tid] = t
            self._tid_to_module[tid] = module_name
            if self._graph_consumer_counts is not None:
                count = self._consumer_count_for(module_name, position)
                # The pre-hook skips incrementing for graph-managed tensors,
                # so we set the full consumer count.  Each consumer's
                # post-hook decrements by one; the tensor is freed when the
                # refcount reaches zero after the last consumer.
                self._refcounts[tid] = count
                self._graph_managed.add(tid)
            elif tid not in self._refcounts:
                self._refcounts[tid] = 0

        # Snapshot the live set grouped by producer module at the new peak.
        # Taken AFTER the current module's output joined ``_live`` and BEFORE
        # the input cleanup below, so that
        # ``sum(_peak_live_by_module.values()) == _peak_bytes`` at this moment
        # (the peak was computed from the pre-cleanup live set).  The max-guard
        # above keeps every live entry at its storage's full footprint, so a
        # storage-deduped view cannot shrink an entry between the peak
        # computation and this snapshot; the invariant holds exactly.
        if new_peak:
            self._peak_live_by_module = {}
            for tid, bytes_ in self._live.items():
                producer = self._tid_to_module.get(tid, "unknown")
                self._peak_live_by_module[producer] = self._peak_live_by_module.get(producer, 0) + bytes_

        if self._graph_consumer_counts is not None:
            for input_id in input_ids:
                if (
                    input_id not in output_ids
                    and input_id in self._live
                    and input_id not in self._input_tids
                    and input_id not in self._saved_tids
                ):
                    refcount = self._refcounts.get(input_id, 1)
                    if refcount <= 1:
                        del self._live[input_id]
                        self._live_refs.pop(input_id, None)
                        self._refcounts.pop(input_id, None)
                    else:
                        self._refcounts[input_id] = refcount - 1

        self._update_per_layer(module, output_bytes_all)

    def _is_checkpointed(self, module: nn.Module) -> bool:
        """Return whether *module* sits inside a gradient-checkpointed block."""
        name = self._module_name_map.get(id(module))
        if name is None:
            return False
        for checkpointed_name in self._checkpointed_names:
            if name == checkpointed_name or name.startswith(f"{checkpointed_name}."):
                return True
        return False

    def _update_per_layer(self, module: nn.Module, layer_bytes: int) -> None:
        """Add *layer_bytes* to the running total for *module*."""
        module_name = self._module_name_map.get(id(module), "unknown")
        self._per_layer[module_name] = self._per_layer.get(module_name, 0) + layer_bytes
