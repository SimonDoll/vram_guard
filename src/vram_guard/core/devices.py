"""Device-context helpers for the profiler."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import torch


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
