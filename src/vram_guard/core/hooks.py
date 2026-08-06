"""Activation tracking hooks for PyTorch models.

Provides :class:`ActivationTracker`, which registers forward hooks on every
leaf module of a :class:`torch.nn.Module` and tracks peak activation memory.

The tracker uses a liveness-based approximation: it maintains the set of
tensors that are still alive during the forward pass and records the maximum
live memory observed at any leaf module. This is closer to the true peak than
summing every output, but it is still an approximation: it only tracks
leaf-module inputs/outputs, and in non-sequential topologies where one output
is consumed by many later modules it may be conservative.
"""

from __future__ import annotations

from typing import Any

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


def _tensor_bytes(t: torch.Tensor) -> int:
    """Return the byte size of a tensor (``numel() * element_size()``)."""
    return t.numel() * t.element_size()


class ActivationTracker:
    """Tracks peak activation memory during a forward pass.

    The tracker uses a forward pre-hook to record each leaf module's input
    tensor IDs and a forward post-hook to update a live set of output tensors.
    The peak is computed as the live memory plus any new output bytes produced
    by the module. Inputs that are not also present in the outputs are freed
    (removed from the live set), while identity/residual pass-through tensors
    stay alive.

    Example::

        model = torch.nn.Sequential(torch.nn.Linear(10, 20), torch.nn.ReLU())
        tracker = ActivationTracker()
        tracker.attach(model)
        model(torch.empty(1, 10))
        print(tracker.get_activation_memory())  # peak activation bytes
        tracker.detach()
    """

    def __init__(self) -> None:
        """Initialize an activation tracker."""
        self._peak_bytes: int = 0
        self._live: dict[int, int] = {}
        self._pending_inputs: dict[int, list[int]] = {}
        self._per_layer: dict[str, int] = {}
        self._handles: list[RemovableHandle] = []
        self._module_name_map: dict[int, str] = {}
        self._all_module_names: dict[int, str] = {}
        self._checkpointed_names: set[str] = set()

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def attach(self, model: nn.Module) -> None:
        """Register hooks on every leaf module of *model*.

        A leaf module is one with no children
        (``len(list(module.children())) == 0``). Any previously attached
        hooks are removed and accumulated state is reset before re-attaching.
        Both a forward pre-hook and a forward hook are registered for each leaf.

        Args:
            model: The PyTorch module to instrument.
        """
        self.detach()
        self.reset()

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

    def get_activation_memory(self) -> int:
        """Return the peak activation memory observed in bytes.

        Returns:
            Maximum live activation memory during the tracked forward passes.
        """
        return self._peak_bytes

    def reset(self) -> None:
        """Clear accumulated activation state, keeping hooks attached."""
        self._peak_bytes = 0
        self._live.clear()
        self._pending_inputs.clear()
        self._per_layer.clear()
        self._checkpointed_names.clear()

    def per_layer_memory(self) -> dict[str, int]:
        """Return a mapping from module name to accumulated output bytes.

        Returns:
            A dictionary where keys are module names (from
            :meth:`torch.nn.Module.named_modules`) and values are the total
            output bytes produced by each module across all forward passes.
        """
        return dict(self._per_layer)

    def mark_checkpointed(self, module: nn.Module) -> None:
        """Mark *module* and its descendants as gradient-checkpointed.

        Checkpointed leaf modules do not contribute their output activations
        to the live set, because those activations are recomputed during the
        backward pass instead of being retained.
        """
        name = self._all_module_names.get(id(module))
        if name is not None:
            self._checkpointed_names.add(name)

    def add_live_tensors(self, obj: object) -> None:
        """Add tensors from *obj* to the live set and update the peak."""
        tensors = _extract_tensors(obj)
        for t in tensors:
            self._live[id(t)] = _tensor_bytes(t)
        peak = sum(self._live.values())
        if peak > self._peak_bytes:
            self._peak_bytes = peak

    # ------------------------------------------------------------------
    #  Internal
    # ------------------------------------------------------------------

    def _peak_pre_hook(self, module: nn.Module, input: tuple[Any, ...]) -> None:
        """Forward pre-hook callback — records input tensor IDs."""
        self._pending_inputs[id(module)] = [id(t) for t in _extract_tensors(input)]

    def _peak_hook(self, module: nn.Module, _input: object, output: object) -> None:
        """Forward hook callback — updates live set and peak."""
        output_tensors = _extract_tensors(output)
        output_bytes_all = sum(_tensor_bytes(t) for t in output_tensors)

        if self._is_checkpointed(module):
            self._update_per_layer(module, output_bytes_all)
            return

        output_ids = {id(t) for t in output_tensors}
        output_bytes_new = sum(_tensor_bytes(t) for t in output_tensors if id(t) not in self._live)

        peak_during = sum(self._live.values()) + output_bytes_new
        if peak_during > self._peak_bytes:
            self._peak_bytes = peak_during

        for t in output_tensors:
            self._live[id(t)] = _tensor_bytes(t)

        input_ids = self._pending_inputs.pop(id(module), [])
        for input_id in input_ids:
            if input_id not in output_ids and input_id in self._live:
                del self._live[input_id]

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
