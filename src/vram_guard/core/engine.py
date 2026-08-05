"""Memory math engine for computing parameter, gradient, and optimizer-state memory.

This module operates on a PyTorch model placed on the ``meta`` device. All functions
are pure and side-effect-free.
"""

from __future__ import annotations

from torch import nn

from vram_guard._types import MemoryBreakdown


def parameter_memory(model: nn.Module) -> int:
    """Compute total memory occupied by model parameters in bytes.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).

    Returns:
        Total parameter memory in bytes.
    """
    return sum(p.numel() * p.element_size() for p in model.parameters())


def gradient_memory(model: nn.Module) -> int:
    """Compute memory required for gradients in bytes.

    Only parameters with ``requires_grad=True`` are counted.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).

    Returns:
        Total gradient memory in bytes.
    """
    return sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)


def optimizer_memory(model: nn.Module, optimizer: str = "adamw") -> int:
    """Compute memory required for optimizer states in bytes.

    For AdamW, the optimizer maintains:

    - First moment (momentum): 4 bytes per trainable parameter element
    - Second moment (variance): 4 bytes per trainable parameter element

    Total: 8 bytes per trainable parameter element.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        optimizer: Optimizer name. Only ``"adamw"`` is supported.

    Returns:
        Total optimizer-state memory in bytes.

    Raises:
        ValueError: If *optimizer* is anything other than ``"adamw"``.
    """
    if optimizer != "adamw":
        raise ValueError(f"Unsupported optimizer: {optimizer!r}. Only 'adamw' is supported.")
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return 8 * num_trainable


def memory_breakdown(
    model: nn.Module,
    optimizer: str = "adamw",
) -> MemoryBreakdown:
    """Compute a full memory breakdown for a model.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        optimizer: Optimizer name. Only ``"adamw"`` is supported.

    Returns:
        A :class:`MemoryBreakdown` with parameter, gradient, optimizer-state,
        and activation (always ``0``) byte counts, plus their sum via ``.total``.
    """
    params = parameter_memory(model)
    grads = gradient_memory(model)
    opt = optimizer_memory(model, optimizer=optimizer)
    return MemoryBreakdown(
        parameters=params,
        gradients=grads,
        optimizer_states=opt,
        activations=0,
    )
