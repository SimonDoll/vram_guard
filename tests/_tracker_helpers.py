"""Test-only helpers for activation tracking.

This module holds the legacy cumulative tracker that is intentionally kept
out of the public API. It is used by unit and integration tests to validate
that the liveness-based peak tracker produces sane results.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from vram_guard.core.hooks import _extract_tensors


def _tensor_bytes(t: torch.Tensor) -> int:
    """Return the byte size of a tensor (``numel() * element_size()``)."""
    return t.numel() * t.element_size()


class CumulativeTracker:
    """Legacy test-only tracker that sums every leaf-module output.

    This is the old behavior of :class:`vram_guard.core.hooks.ActivationTracker`
    before the liveness-based peak estimator was introduced. It is kept in the
    test suite only to compare against the peak tracker.

    Example::

        model = torch.nn.Sequential(torch.nn.Linear(10, 20), torch.nn.ReLU())
        tracker = CumulativeTracker()
        tracker.attach(model)
        model(torch.empty(1, 10))
        print(tracker.get_activation_memory())
        tracker.detach()
    """

    def __init__(self) -> None:
        """Initialize a cumulative tracker."""
        self._total_bytes: int = 0
        self._per_layer: dict[str, int] = {}
        self._handles: list[RemovableHandle] = []
        self._module_name_map: dict[int, str] = {}

    def attach(self, model: nn.Module) -> None:
        """Register a forward hook on every leaf module of *model*."""
        self.detach()
        self.reset()

        for name, module in model.named_modules():
            if len(list(module.children())) == 0:
                self._module_name_map[id(module)] = name
                handle = module.register_forward_hook(self._hook)
                self._handles.append(handle)

    def detach(self) -> None:
        """Remove all registered hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._module_name_map.clear()

    def get_activation_memory(self) -> int:
        """Return the cumulative sum of all tracked leaf-module outputs."""
        return self._total_bytes

    def reset(self) -> None:
        """Clear accumulated activation state, keeping hooks attached."""
        self._total_bytes = 0
        self._per_layer.clear()

    def per_layer_memory(self) -> dict[str, int]:
        """Return a mapping from module name to accumulated output bytes."""
        return dict(self._per_layer)

    def _hook(self, module: nn.Module, _input: object, output: object) -> None:
        """Forward hook callback — accumulates output tensor sizes."""
        layer_bytes = sum(_tensor_bytes(t) for t in _extract_tensors(output))
        self._total_bytes += layer_bytes

        module_name = self._module_name_map.get(id(module), "unknown")
        self._per_layer[module_name] = self._per_layer.get(module_name, 0) + layer_bytes
