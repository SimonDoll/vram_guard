"""Memory math engine for computing parameter, gradient, and optimizer-state memory.

This module operates on a PyTorch model placed on the ``meta`` device. All functions
are pure and side-effect-free.
"""

from __future__ import annotations

import torch
from torch import nn

from vram_guard._types import MemoryBreakdown


def _dtype_bytes(dtype: torch.dtype) -> int:
    """Return the element size of a PyTorch dtype in bytes.

    Uses :func:`torch.finfo` for floating-point dtypes and
    :func:`torch.iinfo` for integer dtypes.
    """
    if dtype.is_floating_point:
        return torch.finfo(dtype).bits // 8
    return torch.iinfo(dtype).bits // 8


def parameter_memory(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Compute total memory occupied by model parameters in bytes.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        dtype: Optional dtype to assume for parameter memory. When ``None``,
            the actual dtype of each parameter is used.

    Returns:
        Total parameter memory in bytes.
    """
    if dtype is None:
        return sum(p.numel() * p.element_size() for p in model.parameters())
    return sum(p.numel() * _dtype_bytes(dtype) for p in model.parameters())


def gradient_memory(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Compute memory required for gradients in bytes.

    Only parameters with ``requires_grad=True`` are counted.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        dtype: Optional dtype to assume for gradient memory. When ``None``,
            the actual dtype of each parameter is used.

    Returns:
        Total gradient memory in bytes.
    """
    if dtype is None:
        return sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() * _dtype_bytes(dtype) for p in model.parameters() if p.requires_grad)


def master_weights_memory(model: nn.Module) -> int:
    """Compute float32 master-weight memory for mixed-precision training.

    Most AMP training loops keep an fp32 copy of every trainable parameter.
    This costs 4 bytes per trainable parameter element.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).

    Returns:
        Total master-weight memory in bytes.
    """
    return sum(p.numel() * 4 for p in model.parameters() if p.requires_grad)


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
    dtype: torch.dtype | None = None,
    master_weights: bool = False,
) -> MemoryBreakdown:
    """Compute a full memory breakdown for a model.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        optimizer: Optimizer name. Only ``"adamw"`` is supported.
        dtype: Optional dtype to assume for parameter and gradient memory.
        master_weights: Whether to include a float32 master-weight copy
            for every trainable parameter.

    Returns:
        A :class:`MemoryBreakdown` with parameter, gradient, optimizer-state,
        master-weight, and activation (always ``0``) byte counts, plus their
        sum via ``.total``.
    """
    params = parameter_memory(model, dtype=dtype)
    grads = gradient_memory(model, dtype=dtype)
    opt = optimizer_memory(model, optimizer=optimizer)
    mw = master_weights_memory(model) if master_weights else 0
    return MemoryBreakdown(
        parameters=params,
        gradients=grads,
        optimizer_states=opt,
        master_weights=mw,
        activations=0,
    )
