"""Memory math engine for computing parameter, gradient, and optimizer-state memory.

This module operates on a PyTorch model placed on the ``meta`` device. All functions
are pure and side-effect-free.
"""

from __future__ import annotations

import torch
from torch import nn

from vram_guard._types import MemoryBreakdown
from vram_guard.core.distributed import apply_sharding
from vram_guard.core.optimizers import optimizer_intermediate_memory, optimizer_memory
from vram_guard.core.quantization import QuantizationFormat, detect_format, is_packed_4bit, quantized_parameter_bytes


def _dtype_bytes(dtype: torch.dtype) -> int:
    """Return the element size of a PyTorch dtype in bytes.

    Uses :func:`torch.finfo` for floating-point dtypes,
    :func:`torch.iinfo` for integer dtypes, ``itemsize`` for complex
    dtypes, and 1 for ``torch.bool``.
    """
    if dtype is torch.bool:
        return 1
    if dtype.is_complex:
        return dtype.itemsize
    if dtype.is_floating_point:
        return torch.finfo(dtype).bits // 8
    return torch.iinfo(dtype).bits // 8


def _owning_module(model: nn.Module, name: str) -> nn.Module:
    """Return the module that directly owns the parameter named *name*."""
    if "." in name:
        module_name, _ = name.rsplit(".", 1)
        return model.get_submodule(module_name)
    return model


def parameter_memory(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Compute total memory occupied by model parameters in bytes.

    Quantized parameters (fp8, int8, and 4-bit formats) are detected
    automatically and delegated to :mod:`vram_guard.core.quantization`; all
    other parameters use the standard element-size accounting.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        dtype: Optional dtype override to assume for non-quantized parameter memory.

    Returns:
        Total parameter memory in bytes.
    """
    total = 0
    for name, p in model.named_parameters():
        fmt = detect_format(name, p.dtype)
        if fmt is None:
            # Non-quantized parameter: standard path (dtype override, then element size).
            if dtype is not None:
                total += p.numel() * _dtype_bytes(dtype)
            else:
                total += p.numel() * p.element_size()
            continue
        num_elements = p.numel()
        if fmt is QuantizationFormat.INT4 and is_packed_4bit(_owning_module(model, name)):
            # bnb Params4bit tensors are already 2x-packed: numel is half the
            # original element count.
            num_elements *= 2
        total += quantized_parameter_bytes(num_elements, fmt)
    return total


def gradient_memory(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Compute memory required for gradients in bytes.

    Only parameters with ``requires_grad=True`` are counted.

    Quantized-but-trainable parameters (int8, int4, fp8) are counted at 4
    bytes per *original* element: autograd produces float32 gradients
    regardless of the parameter's storage dtype, so counting at the storage
    size would undercount them. Frozen quantized parameters are excluded by
    the ``requires_grad`` filter (the common QLoRA case).

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        dtype: Optional dtype to assume for gradient memory. When ``None``,
            the actual dtype of each parameter is used (float32 for
            quantized-but-trainable parameters).

    Returns:
        Total gradient memory in bytes.
    """
    if dtype is not None:
        return sum(p.numel() * _dtype_bytes(dtype) for p in model.parameters() if p.requires_grad)
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        fmt = detect_format(name, p.dtype)
        if fmt is None:
            total += p.numel() * p.element_size()
            continue
        num_elements = p.numel()
        if fmt is QuantizationFormat.INT4 and is_packed_4bit(_owning_module(model, name)):
            # bnb Params4bit tensors are already 2x-packed: numel is half the
            # original element count, and the gradient is fp32 per original element.
            num_elements *= 2
        total += num_elements * 4
    return total


def per_layer_gradient_memory(model: nn.Module, dtype: torch.dtype | None = None) -> dict[str, int]:
    """Compute per-layer gradient memory in bytes.

    Maps each trainable parameter to the module that directly owns it (via
    :func:`_owning_module`) and sums its gradient bytes per module. This is
    the per-layer companion to :func:`gradient_memory`, which returns a
    single total.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        dtype: Optional dtype to assume for gradient memory. When ``None``,
            the actual dtype of each parameter is used (float32 for
            quantized-but-trainable parameters).

    Returns:
        A dictionary mapping owning module names to gradient bytes. Only
        parameters with ``requires_grad=True`` are counted. Empty when the
        model has no trainable parameters.
    """
    module_names = {id(module): name for name, module in model.named_modules()}
    per_layer: dict[str, int] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        owner_name = module_names[id(_owning_module(model, name))]
        if dtype is not None:
            bytes = p.numel() * _dtype_bytes(dtype)
        else:
            fmt = detect_format(name, p.dtype)
            if fmt is None:
                bytes = p.numel() * p.element_size()
            else:
                num_elements = p.numel()
                if fmt is QuantizationFormat.INT4 and is_packed_4bit(_owning_module(model, name)):
                    # bnb Params4bit tensors are already 2x-packed: numel is half
                    # the original element count, and the gradient is fp32 per
                    # original element.
                    num_elements *= 2
                bytes = num_elements * 4
        per_layer[owner_name] = per_layer.get(owner_name, 0) + bytes
    return per_layer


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


def _max_layer_parameter_bytes(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Return the largest leaf module's parameter memory in bytes.

    This is used by FSDP sharding to estimate the transient unsharded
    parameter chunk that is materialized during forward/backward.
    """
    return max(
        (
            sum(p.numel() * (p.element_size() if dtype is None else _dtype_bytes(dtype)) for p in module.parameters())
            for module in model.modules()
            if len(list(module.children())) == 0 and len(list(module.parameters())) > 0
        ),
        default=0,
    )


def memory_breakdown(
    model: nn.Module,
    optimizer: str = "adamw",
    dtype: torch.dtype | None = None,
    master_weights: bool = False,
    distributed_strategy: str | None = None,
    world_size: int = 1,
) -> MemoryBreakdown:
    """Compute a full memory breakdown for a model.

    Two mixed-precision modes are modeled:

    - Native AMP (``dtype`` is ``None`` or ``torch.float32``): parameters,
      gradients, and optimizer states are all fp32; the dtype affects only
      activations, which are not part of this breakdown.
    - Stored precision (``dtype`` is a real mixed-precision dtype such as
      ``torch.bfloat16``, combined with ``master_weights=True``): parameters
      are stored at *dtype* with an fp32 master copy for the optimizer step;
      gradients remain fp32.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        optimizer: Optimizer name. Supported names are defined in
            :data:`vram_guard.core.optimizers.SUPPORTED_OPTIMIZERS`.
        dtype: Stored-precision dtype for parameters. ``None`` or
            ``torch.float32`` selects native AMP (fp32 everywhere in this
            breakdown).
        master_weights: Whether to include a float32 master-weight copy
            for every trainable parameter. Requires a stored-precision
            *dtype*; raises ``ValueError`` otherwise.
        distributed_strategy: Optional distributed strategy name (e.g.,
            ``"deepspeed_zero_3"``). When provided, the returned breakdown
            represents per-device memory.
        world_size: Number of data-parallel ranks. Ignored when no strategy
            is specified.

    Returns:
        A :class:`MemoryBreakdown` with parameter, gradient, optimizer-state,
        master-weight, and activation (always ``0``) byte counts, plus their
        sum via ``.total``. When a distributed strategy is requested, the
        values are per-device estimates.

    Raises:
        ValueError: If ``master_weights=True`` without a stored-precision
            dtype (``None`` or ``torch.float32``).
    """
    effective_dtype = dtype if (dtype is not None and dtype != torch.float32 and master_weights) else None
    if master_weights and effective_dtype is None:
        raise ValueError(
            "master_weights=True requires a stored-precision dtype (pass dtype=..., "
            "e.g. torch.bfloat16, or set mixed_precision in the profile config)"
        )
    params = parameter_memory(model, dtype=effective_dtype)
    grads = gradient_memory(model)
    opt = optimizer_memory(model, optimizer=optimizer)
    opt_inter = optimizer_intermediate_memory(model, optimizer=optimizer)
    mw = master_weights_memory(model) if master_weights else 0
    breakdown = MemoryBreakdown(
        parameters=params,
        gradients=grads,
        optimizer_states=opt,
        optimizer_intermediates=opt_inter,
        master_weights=mw,
    )
    if distributed_strategy is None or world_size <= 1:
        return breakdown
    return apply_sharding(
        breakdown,
        distributed_strategy,
        world_size,
        max_layer_parameter_bytes=_max_layer_parameter_bytes(model, dtype=effective_dtype),
    )
