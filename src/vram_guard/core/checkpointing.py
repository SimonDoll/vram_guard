"""Gradient-checkpointing detection for activation tracking.

Provides a context manager that monkey-patches ``torch.utils.checkpoint`` to
identify checkpointed modules during a meta-device forward pass.
The patch brackets segments with ``begin_checkpoint_block`` and
``end_checkpoint_block``: internal leaf outputs contribute to the forward peak
but are released upon completion (simulating backward recomputation), while
the boundary output is retained as a saved tensor.
"""

from __future__ import annotations

import contextvars
from typing import Any

import torch
import torch.utils.checkpoint

_active_tracker: contextvars.ContextVar[Any] = contextvars.ContextVar("vram_guard_checkpoint_tracker", default=None)


def _function_to_module(function: Any) -> torch.nn.Module | None:
    """Return the ``nn.Module`` being checkpointed, if any."""
    if isinstance(function, torch.nn.Module):
        return function
    if hasattr(function, "__self__") and isinstance(function.__self__, torch.nn.Module):
        return function.__self__
    return None


def _wrap_checkpoint(original: Any) -> Any:
    """Wrap a checkpoint function with activation-tracker scope bracketing."""

    def patched(target: Any, *args: Any, **kwargs: Any) -> Any:
        """Call *original* under activation-tracker scope bracketing.

        Marks the target module as checkpointed and brackets the call with
        checkpoint block begin/end when an active tracker is present, and
        forces ``use_reentrant=False`` unless the caller already set it.

        Args:
            target: The function or module passed to the checkpoint call.
            *args: Positional arguments forwarded to the original checkpoint
                function.
            **kwargs: Keyword arguments forwarded to the original checkpoint
                function.
        """
        tracker = _active_tracker.get()
        module = _function_to_module(target)
        if tracker is not None and module is not None:
            tracker.mark_checkpointed(module)
            tracker.begin_checkpoint_block()
        if "use_reentrant" not in kwargs:
            kwargs["use_reentrant"] = False
        result = None
        try:
            result = original(target, *args, **kwargs)
        finally:
            if tracker is not None and module is not None:
                tracker.end_checkpoint_block(result)
        return result

    return patched


def _make_patched_checkpoint(original: Any) -> Any:
    return _wrap_checkpoint(original)


def _make_patched_checkpoint_sequential(original: Any) -> Any:
    return _wrap_checkpoint(original)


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
        """Enter the context, activating the tracker and patching checkpoint functions.

        Sets the tracker contextvar and replaces the
        ``torch.utils.checkpoint`` functions with patched wrappers that
        bracket checkpoint segments. If patching fails partway, the
        contextvar is rolled back and the error is re-raised.
        """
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
        """Exit the context, restoring the original checkpoint functions."""
        self._restore()

    def _restore(self) -> None:
        torch.utils.checkpoint.checkpoint = self._original_checkpoint
        torch.utils.checkpoint.checkpoint_sequential = self._original_checkpoint_sequential
        if self._token is not None:
            _active_tracker.reset(self._token)
            self._token = None
