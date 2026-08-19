"""Backward-pass peak memory simulation for non-uniform layer sizes.

Pure function module. Given the per-layer activation bytes **live at the
backward start** — the activation tracker's live set at the forward peak —
and per-layer gradient bytes, simulate the backward pass in reverse execution
order and return the peak coexistence of remaining live activations plus
accumulated gradients. Live-set semantics intentionally drop activations that
are not simultaneously alive at the forward peak (already-freed
intermediates, checkpointed internals released after their segment
completed), which lowers the reported peak for sequential models — the
intended moderate unification.  Checkpointed internals that ARE live at the
forward peak (the segment's transient activations, released only when the
segment completes) are included, so their gradients contribute to the
backward peak too.
"""

from __future__ import annotations


def compute_backward_peak(
    forward_order: list[tuple[str, int]],
    per_layer_gradient: dict[str, int],
) -> int:
    """Simulate the backward pass and return the peak memory in bytes.

    ``forward_order`` is the per-layer activation bytes **live at the backward
    start** — the activation tracker's live set at the moment the forward peak
    was reached, NOT the full leaf execution order. Consequently
    ``sum(activation for _, activation in forward_order)`` equals the forward
    peak, not the sum of all leaf outputs. Layers whose activations are not
    simultaneously alive at the forward peak are absent from ``forward_order``
    (their activations were already freed or never retained), so the reverse
    walk never visits them and their gradients do not contribute to the peak.
    This intentional lowering (e.g. 964 -> 880 for build_simple_model and
    326696 -> 282880 for build_nonuniform_model) is the intended moderate
    unification of the backward peak with the tracker's actual forward peak.

    The backward pass processes layers in reverse execution order. Before it
    starts, every live forward activation coexists in memory, so ``remaining``
    starts at the sum of all live activation bytes. Each step frees the
    current layer's activation and produces its gradient; gradients already
    produced by processed layers persist, so a running cumulative is
    maintained. The peak is the maximum of the initial forward coexistence and
    every backward step's ``remaining activations + cumulative gradients``.

    Args:
        forward_order: Per-layer activation bytes live at the backward start
            (the tracker's live set at the forward peak), as
            ``(module_name, activation_bytes)`` pairs. Checkpointed internals
            are included only while they are live at the forward peak (a
            checkpointed segment's transient activations are released when
            the segment completes, so they are absent from the live set once
            released); ``per_layer_live_at_peak()`` reflects exactly that
            live set, which satisfies this contract.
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
