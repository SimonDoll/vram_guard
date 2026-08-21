"""Gradient-checkpointing detection for activation tracking.

Provides a context manager that monkey-patches ``torch.utils.checkpoint`` so
that checkpointed modules can be identified during a meta-device forward pass.
Each patched checkpoint call opens a *checkpoint scope* on the tracker
(``begin_checkpoint_block``) for the duration of the segment's forward and
closes it afterwards (``end_checkpoint_block``).  Inside the scope, the
segment's internal leaf-module outputs are counted toward the forward peak
(they are genuinely materialized by the segment) and released when the
segment completes, because the backward pass recomputes them; the segment's
boundary output is retained as a saved tensor, matching the memory semantics
of gradient checkpointing.
"""

from __future__ import annotations

import contextvars
from typing import Any

import torch
import torch.utils.checkpoint

_active_tracker: contextvars.ContextVar[Any] = contextvars.ContextVar("vram_guard_checkpoint_tracker", default=None)


class GradientCheckpointingContext:
    """Context manager that marks checkpointed modules for an activation tracker."""

    def __init__(self, tracker: Any) -> None:
        """Initialize the context manager.

        Args:
            tracker: An object with ``mark_checkpointed``,
                ``begin_checkpoint_block``, and ``end_checkpoint_block``
                methods (typically a
                :class:`~vram_guard.core.trace_liveness.TraceLivenessTracker`).
        """
        self.tracker = tracker
        self._original_checkpoint = torch.utils.checkpoint.checkpoint
        self._original_checkpoint_sequential = torch.utils.checkpoint.checkpoint_sequential
        self._token: contextvars.Token[Any] | None = None

    def __enter__(self) -> None:
        self._token = _active_tracker.set(self.tracker)
        try:
            torch.utils.checkpoint.checkpoint = _make_patched_checkpoint(self._original_checkpoint)
            torch.utils.checkpoint.checkpoint_sequential = _make_patched_checkpoint_sequential(
                self._original_checkpoint_sequential
            )
        except BaseException:
            # If a patch step fails after the contextvar was set, __exit__ never
            # runs (the with-protocol skips it when __enter__ raises), so roll
            # back here to avoid leaking the contextvar.
            self._restore()
            raise

    def __exit__(self, *args: object) -> None:
        self._restore()

    def _restore(self) -> None:
        torch.utils.checkpoint.checkpoint = self._original_checkpoint
        torch.utils.checkpoint.checkpoint_sequential = self._original_checkpoint_sequential
        if self._token is not None:
            _active_tracker.reset(self._token)
            self._token = None


def _make_patched_checkpoint(original: Any) -> Any:
    """Return a patched ``checkpoint`` function that marks checkpointed modules.

    The patched function opens a checkpoint scope on the tracker for the
    duration of the segment's forward: internal leaf outputs count toward the
    forward peak and are released by ``end_checkpoint_block`` when the
    segment completes, while the boundary output is re-added to the live set
    (it is retained as a saved tensor for the backward recompute).
    """

    def patched(function: Any, *args: Any, **kwargs: Any) -> Any:
        tracker = _active_tracker.get()
        module = _function_to_module(function)
        if tracker is not None and module is not None:
            tracker.mark_checkpointed(module)
            tracker.begin_checkpoint_block()
        if "use_reentrant" not in kwargs:
            kwargs["use_reentrant"] = False
        result = None
        try:
            result = original(function, *args, **kwargs)
        finally:
            if tracker is not None and module is not None:
                tracker.end_checkpoint_block(result)
        return result

    return patched


def _make_patched_checkpoint_sequential(original: Any) -> Any:
    """Return a patched ``checkpoint_sequential`` that marks checkpointed modules.

    Same scope semantics as :func:`_make_patched_checkpoint`: the segment's
    transient internals are released when the segment completes and its
    boundary output is retained.
    """

    def patched(functions: Any, segments: int, input: Any, **kwargs: Any) -> Any:
        tracker = _active_tracker.get()
        module = _function_to_module(functions)
        if tracker is not None and module is not None:
            tracker.mark_checkpointed(module)
            tracker.begin_checkpoint_block()
        if "use_reentrant" not in kwargs:
            kwargs["use_reentrant"] = False
        result = None
        try:
            result = original(functions, segments, input, **kwargs)
        finally:
            if tracker is not None and module is not None:
                tracker.end_checkpoint_block(result)
        return result

    return patched


def _function_to_module(function: Any) -> torch.nn.Module | None:
    """Return the ``nn.Module`` being checkpointed, if any."""
    if isinstance(function, torch.nn.Module):
        return function
    if hasattr(function, "__self__") and isinstance(function.__self__, torch.nn.Module):
        return function.__self__
    return None
