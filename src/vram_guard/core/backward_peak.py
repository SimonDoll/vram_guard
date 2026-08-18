"""Backward-pass peak memory simulation for non-uniform layer sizes.

Pure function module. Given the forward execution order of a model (module
name, output activation bytes) and per-layer gradient bytes, simulate the
backward pass in reverse execution order and return the peak coexistence of
remaining activations plus accumulated gradients.
"""

from __future__ import annotations


def compute_backward_peak(
    forward_order: list[tuple[str, int]],
    per_layer_gradient: dict[str, int],
) -> int:
    """Simulate the backward pass and return the peak memory in bytes.

    The backward pass processes layers in reverse execution order. Before it
    starts, every forward activation coexists in memory, so ``remaining``
    starts at the sum of all activation bytes. Each step frees the current
    layer's activation and produces its gradient; gradients already produced
    by processed layers persist, so a running cumulative is maintained. The
    peak is the maximum of the initial forward coexistence and every backward
    step's ``remaining activations + cumulative gradients``.

    Args:
        forward_order: Execution order of leaf modules during the forward
            pass, as ``(module_name, activation_bytes)`` pairs.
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
    for module_name, activation_bytes in reversed(forward_order):
        remaining_activations -= activation_bytes
        cumulative_gradients += per_layer_gradient.get(module_name, 0)
        current = remaining_activations + cumulative_gradients
        if current > peak:
            peak = current
    return peak
