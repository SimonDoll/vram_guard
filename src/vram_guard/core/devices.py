"""Device-context helpers for the profiler."""

from __future__ import annotations

import warnings
from collections.abc import Generator
from contextlib import contextmanager

import torch


def _iter_named_tensors(model: torch.nn.Module):
    for name, param in model.named_parameters():
        yield name, param
    for name, buffer in model.named_buffers():
        yield name, buffer


def ensure_model_on_meta(model: torch.nn.Module) -> None:
    """In place move every parameter and buffer onto the meta device, warning if any were not.

    The factory should build the model under ``torch.device("meta")``; if it
    hardcodes a real device, the profiler's shape-only simulation would break
    and real memory could be allocated. Rather than failing, we relocate those
    tensors to ``meta`` and warn so the user can fix the factory.

    Args:
        model: The model built inside :func:`init_meta_weights`.
    """
    non_meta = [name for name, tensor in _iter_named_tensors(model) if tensor.device.type != "meta"]
    if non_meta:
        warnings.warn(
            "Model contains non-meta parameters/buffers "
            f"({', '.join(non_meta)} are on a real device; factory likely hardcoded a device). "
            "Moving them to torch.device('meta') so profiling can continue — fix the factory to build "
            "on meta to avoid allocating real memory.",
            stacklevel=2,
        )
        model.to("meta")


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
    with torch.device("meta"):
        yield
