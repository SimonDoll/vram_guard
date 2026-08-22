"""Backward-pass peak memory simulation for non-uniform layer sizes.

Pure function module. Given the per-layer resident bytes **live at the
backward start** — by default the deduplicated saved-tensor residency per
producing layer (the tensors autograd holds for backward, freed layer-by-layer
as each layer's backward completes) — and per-layer gradient bytes, simulate
the backward pass in reverse execution order and return the peak coexistence
of remaining resident tensors plus accumulated gradients.

All resident bytes coexist at the backward start, so the peak is at least the
saved-tensor total; the reverse walk adds each layer's gradient as it is
produced and subtracts that layer's resident bytes as it is freed. The
profiler may also feed the tracker's live-at-forward-peak set as a fallback
when the saved-tensor estimate is unavailable (then the semantics are the
live-set ones: layers absent from the live set are skipped, lowering the peak
for sequential models).
"""

from __future__ import annotations


def compute_backward_peak(
    forward_order: list[tuple[str, int]],
    per_layer_gradient: dict[str, int],
) -> int:
    """Simulate the backward pass and return the peak memory in bytes.

    ``forward_order`` maps modules to resident bytes **live at the backward
    start** (typically deduplicated saved-tensors per layer) in forward execution
    order. As a fallback, the tracker's live-at-forward-peak set may be used,
    in which case absent layers are skipped during the reverse walk.

    The backward pass processes layers in reverse execution order. At start,
    all resident tensors coexist. Each step frees the current layer's resident
    bytes and accumulates its gradient. The peak is the maximum memory observed
    across all steps.

    Args:
        forward_order: Per-layer resident bytes live at the backward start
            (deduplicated saved-tensor residency per producing layer, or the
            tracker's live set as a fallback), as ``(module_name, bytes)``
            pairs in forward execution order.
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
