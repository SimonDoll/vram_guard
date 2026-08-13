"""Gradient-checkpointing detection for activation tracking.

Provides a context manager that monkey-patches ``torch.utils.checkpoint`` so
that checkpointed modules can be identified during a meta-device forward pass.
When a module is checkpointed, its internal leaf-module outputs are not
retained in the activation live set, matching the memory savings of gradient
checkpointing.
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
            tracker: An object with a ``mark_checkpointed`` method (typically
                an :class:`~vram_guard.core.hooks.ActivationTracker`).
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
    """Return a patched ``checkpoint`` function that marks checkpointed modules."""

    def patched(function: Any, *args: Any, **kwargs: Any) -> Any:
        tracker = _active_tracker.get()
        module = _function_to_module(function)
        if tracker is not None and module is not None:
            tracker.mark_checkpointed(module)
        if "use_reentrant" not in kwargs:
            kwargs["use_reentrant"] = False
        result = original(function, *args, **kwargs)
        if tracker is not None and module is not None:
            # The checkpoint boundary output is retained across the backward pass,
            # so it must be added to the live set even though internal outputs
            # are not.
            tracker.add_live_tensors(result)
        return result

    return patched


def _make_patched_checkpoint_sequential(original: Any) -> Any:
    """Return a patched ``checkpoint_sequential`` that marks checkpointed modules."""

    def patched(functions: Any, segments: int, input: Any, **kwargs: Any) -> Any:
        tracker = _active_tracker.get()
        module = _function_to_module(functions)
        if tracker is not None and module is not None:
            tracker.mark_checkpointed(module)
        if "use_reentrant" not in kwargs:
            kwargs["use_reentrant"] = False
        result = original(functions, segments, input, **kwargs)
        if tracker is not None and module is not None:
            tracker.add_live_tensors(result)
        return result

    return patched


def _function_to_module(function: Any) -> torch.nn.Module | None:
    """Return the ``nn.Module`` being checkpointed, if any."""
    if isinstance(function, torch.nn.Module):
        return function
    if hasattr(function, "__self__") and isinstance(function.__self__, torch.nn.Module):
        return function.__self__
    return None
