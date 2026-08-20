"""Device-context helpers for the profiler."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import torch


def _torch_version_tuple() -> tuple[int, ...]:
    """Parse ``torch.__version__`` into a comparable ``(major, minor, ...)`` tuple.

    Strips any local/suffix markers (``+cu121``, ``.dev...``, ``a``/``b``/``rc``)
    so only the numeric release components remain.
    """
    raw = torch.__version__.split("+", 1)[0]
    parts: list[int] = []
    for token in raw.split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts)


def _check_torch_version() -> None:
    """Raise :class:`RuntimeError` when PyTorch is older than 2.0."""
    if _torch_version_tuple() < (2, 0):
        raise RuntimeError(
            f"vram_guard requires PyTorch >= 2.0 (got {torch.__version__}). "
            "Install with: uv pip install 'vram_guard[cpu]'."
        )


def assert_model_on_meta(model: torch.nn.Module) -> None:
    """Raise if any parameter or buffer is not on the meta device.

    The factory must build the model under ``torch.device("meta")``; if it
    hardcodes a real device, the profiler's shape-only simulation breaks and
    real memory would be allocated.

    Args:
        model: The model built inside :func:`init_meta_weights`.

    Raises:
        RuntimeError: If any parameter or buffer has a non-meta device.
    """
    for name, tensor in _iter_named_tensors(model):
        if tensor.device.type != "meta":
            raise RuntimeError(
                "Model contains non-meta parameters/buffers "
                f"({name} is on {tensor.device.type!r}; factory likely hardcoded a device). "
                "vram_guard requires all tensors on torch.device('meta')."
            )


def _iter_named_tensors(model: torch.nn.Module):
    for name, param in model.named_parameters():
        yield name, param
    for name, buffer in model.named_buffers():
        yield name, buffer


@contextmanager
def init_meta_weights() -> Generator[None, None, None]:
    """Context manager that forces all tensor allocations to the meta device.

    Uses ``torch.device("meta")`` as a context manager to set the default
    device for tensor factory functions (``torch.empty``, ``torch.zeros``,
    etc.).  The original device behaviour is restored on exit, even if the
    context body raises.

    This lets the profiler build a huge model on the meta device without
    allocating real memory: every parameter and intermediate tensor becomes
    shape-only.

    Example::

        with init_meta_weights():
            model = torch.nn.Linear(1024, 1024)
        assert model.weight.device.type == "meta"
    """
    _check_torch_version()
    with torch.device("meta"):
        yield
