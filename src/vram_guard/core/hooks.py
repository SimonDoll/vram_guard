"""Activation tracking hooks for PyTorch models.

Provides :class:`ActivationTracker`, which registers forward hooks on every
leaf module of a :class:`torch.nn.Module` and accumulates the byte size of
output tensors.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle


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
        result: list[torch.Tensor] = []
        for item in obj:
            result.extend(_extract_tensors(item))
        return result
    if isinstance(obj, dict):
        result: list[torch.Tensor] = []
        for value in obj.values():
            result.extend(_extract_tensors(value))
        return result
    return []


class ActivationTracker:
    """Tracks activation memory during a forward pass.

    Attaches forward hooks to every leaf module in a :class:`torch.nn.Module`
    and accumulates the byte size of output tensors. Supports single tensors,
    ``tuple`` / ``list`` of tensors, and nested ``dict`` of tensors as module
    outputs.

    Example::

        model = torch.nn.Sequential(torch.nn.Linear(10, 20), torch.nn.ReLU())
        tracker = ActivationTracker()
        tracker.attach(model)
        model(torch.empty(1, 10))
        print(tracker.get_activation_memory())  # e.g. 160 for float32
        tracker.detach()
    """

    def __init__(self) -> None:
        """Initialize an empty activation tracker."""
        self._total_bytes: int = 0
        self._per_layer: dict[str, int] = {}
        self._handles: list[RemovableHandle] = []
        self._module_name_map: dict[int, str] = {}

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def attach(self, model: nn.Module) -> None:
        """Register a forward hook on every leaf module of *model*.

        A leaf module is one with no children
        (``len(list(module.children())) == 0``). Any previously attached
        hooks are removed and accumulated state is reset before re-attaching.

        Args:
            model: The PyTorch module to instrument.
        """
        self.detach()
        self.reset()

        for name, module in model.named_modules():
            if len(list(module.children())) == 0:
                self._module_name_map[id(module)] = name
                handle = module.register_forward_hook(self._hook)
                self._handles.append(handle)

    def detach(self) -> None:
        """Remove all registered forward hooks.

        Accumulated state is preserved so that ``get_activation_memory``
        and ``per_layer_memory`` remain readable after detachment.
        """
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._module_name_map.clear()

    def get_activation_memory(self) -> int:
        """Return total accumulated activation memory in bytes.

        Returns:
            The sum of ``numel() * element_size()`` across all tracked output tensors.
        """
        return self._total_bytes

    def reset(self) -> None:
        """Clear accumulated activation state, keeping hooks attached."""
        self._total_bytes = 0
        self._per_layer.clear()

    def per_layer_memory(self) -> dict[str, int]:
        """Return a mapping from module name to accumulated activation bytes.

        Returns:
            A dictionary where keys are module names (from
            :meth:`torch.nn.Module.named_modules`) and values are the total
            bytes accumulated for each module across all forward passes.
        """
        return dict(self._per_layer)

    # ------------------------------------------------------------------
    #  Internal
    # ------------------------------------------------------------------

    def _hook(self, module: nn.Module, _input: object, output: object) -> None:
        """Forward hook callback — accumulates output tensor sizes.

        Called after every forward pass through an instrumented module.
        Handles :class:`torch.Tensor`, ``tuple`` / ``list`` of tensors, and
        nested ``dict`` of tensors as module outputs.

        Args:
            module: The module that just executed.
            _input: The input to the module (unused).
            output: The output of the module.
        """
        tensors = _extract_tensors(output)
        layer_bytes = 0
        for t in tensors:
            layer_bytes += t.numel() * t.element_size()

        self._total_bytes += layer_bytes

        module_name = self._module_name_map.get(id(module), "unknown")
        self._per_layer[module_name] = self._per_layer.get(module_name, 0) + layer_bytes
