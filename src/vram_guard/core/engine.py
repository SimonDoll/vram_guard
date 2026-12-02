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

    ``dtype.itemsize`` is authoritative for every dtype, including bool (1),
    complex (16 for complex128), and float8 (1) — no finfo/iinfo fallback
    needed.
    """
    return dtype.itemsize


def _parameter_bytes(param: nn.Parameter, name: str, dtype: torch.dtype | None = None) -> int:
    """Return parameter memory in bytes, delegating quantized parameters."""
    packed = is_packed_4bit(param)
    fmt = QuantizationFormat.INT4 if packed else detect_format(name, param.dtype)
    if fmt is None:
        # Non-quantized parameter: standard path (dtype override, then element size).
        if dtype is not None:
            return param.numel() * _dtype_bytes(dtype)
        return param.numel() * param.element_size()
    # bnb Params4bit tensors are already 2x-packed: numel is half the
    # original element count.
    num_elements = param.numel() * 2 if packed else param.numel()
    return quantized_parameter_bytes(num_elements, fmt)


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
    return sum(_parameter_bytes(p, name, dtype=dtype) for name, p in model.named_parameters())


def buffer_memory(model: nn.Module) -> int:
    """Compute total memory occupied by model buffers in bytes.

    Buffers (e.g. BatchNorm running statistics, RoPE frequency tables,
    position embeddings registered via ``register_buffer``) are always-resident
    static memory on the device. They are counted at their storage size.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).

    Returns:
        Total buffer memory in bytes.
    """
    return sum(b.numel() * b.element_size() for b in model.buffers())


def _parameter_gradient_bytes(
    param: nn.Parameter,
    name: str,
    dtype: torch.dtype | None = None,
) -> int:
    """Return the gradient memory in bytes for a single parameter."""
    if dtype is not None:
        return param.numel() * _dtype_bytes(dtype)
    packed = is_packed_4bit(param)
    fmt = QuantizationFormat.INT4 if packed else detect_format(name, param.dtype)
    if fmt is None:
        return param.numel() * param.element_size()
    num_elements = param.numel() * 2 if packed else param.numel()
    return num_elements * 4


def per_layer_gradient_memory(model: nn.Module, dtype: torch.dtype | None = None) -> dict[str, int]:
    """Compute per-layer gradient memory in bytes.

    Only parameters with ``requires_grad=True`` are counted; each layer's
    memory is keyed by its owning module name (the empty string for the root
    model).

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        dtype: Optional dtype override to assume for gradient memory.

    Returns:
        A mapping of owning-module name to gradient memory in bytes.
    """
    per_layer: dict[str, int] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        owner_name = name.rsplit(".", 1)[0] if "." in name else ""
        bytes_ = _parameter_gradient_bytes(p, name=name, dtype=dtype)
        per_layer[owner_name] = per_layer.get(owner_name, 0) + bytes_
    return per_layer


def gradient_memory(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Compute memory required for gradients in bytes.

    Only parameters with ``requires_grad=True`` are counted.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).
        dtype: Optional dtype override to assume for gradient memory.

    Returns:
        Total gradient memory in bytes.
    """
    return sum(per_layer_gradient_memory(model, dtype=dtype).values())


def master_weights_memory(model: nn.Module) -> int:
    """Compute float32 master-weight memory for mixed-precision training.

    Args:
        model: A PyTorch module (typically on the ``meta`` device).

    Returns:
        Total master-weight memory in bytes (4 bytes per trainable element).
    """
    return sum(p.numel() * 4 for p in model.parameters() if p.requires_grad)


def _max_layer_parameter_bytes(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Return the largest FSDP wrapping unit's parameter memory in bytes.

    FSDP wrapping units are typically non-leaf modules (e.g. Transformer
    blocks), so the transient re-materialization overhead is the largest
    non-root module's parameter bytes. Each candidate unit is counted at
    depth 2 (the module's own direct parameters plus each direct child's
    direct parameters), so a container such as a ``ModuleList`` of blocks
    no longer sums every sibling block into a single unit. The root is
    excluded: wrapping the whole model at the root is not the typical
    configuration, and including it would always select the entire model.
    When no non-root module owns parameters (a single-unit model), the root
    itself is the wrapping unit and its bytes are returned.
    """
    param_sizes = {id(p): _parameter_bytes(p, name, dtype=dtype) for name, p in model.named_parameters()}

    def unit_bytes(module: nn.Module) -> int:
        return sum(param_sizes[id(p)] for p in module.parameters(recurse=False)) + sum(
            param_sizes[id(p)] for child in module.children() for p in child.parameters(recurse=False)
        )

    return max(
        (
            unit_bytes(module)
            for module in model.modules()
            if module is not model and next(module.parameters(), None) is not None
        ),
        default=unit_bytes(model),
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
            dtype (``None`` or ``torch.float32``), or if *world_size* is less
            than 1.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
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
        buffers=buffer_memory(model),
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
