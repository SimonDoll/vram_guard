"""Shared low-level tensor helpers for the vram_guard core.

This module is the single source of truth for the low-level tensor utilities
used across the core: storage identity (:func:`storage_key`), byte sizing
(:func:`tensor_bytes`), forward invocation (:func:`run_forward`), and
output-tensor iteration (:func:`iter_output_tensors`).

In particular, :func:`storage_key`'s identity contract is authoritative here:
``untyped_storage()`` returns a wrapper cached per storage and shared by every
aliased view, so ``id`` of that wrapper is a stable storage identity while a
strong reference to the storage is held (Python may recycle ids once the
reference is dropped).  This contract was previously documented in three
places; it now lives here only.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import torch
import torch.nn as nn


def tensor_bytes(t: torch.Tensor) -> int:
    """Return the byte size of a tensor (``numel() * element_size()``).

    Args:
        t: Tensor whose byte size is computed.

    Returns:
        The number of bytes occupied by *t*.
    """
    return t.numel() * t.element_size()


def storage_key(t: torch.Tensor) -> int:
    """Return the storage identity of *t*, stable across devices and aliases.

    ``untyped_storage()`` returns a wrapper cached per storage and shared by
    every aliased view, so ``id`` of that wrapper is a stable storage identity:
    two views of one storage produce the same key.  The caller must hold a
    strong reference to the storage (via the tracker's ``_live_refs``) for the
    key to remain unique while it is live.

    Args:
        t: Tensor whose storage identity is returned.

    Returns:
        The ``id`` of the cached ``untyped_storage()`` wrapper, stable across
        devices and aliases.
    """
    return id(t.untyped_storage())


def iter_output_tensors(output: Any) -> Iterator[torch.Tensor]:
    """Yield every tensor leaf in *output*, skipping non-tensor values.

    Args:
        output: A tensor, dict, list, tuple, set, frozenset, namedtuple, or
            any other iterable container (non-iterables are skipped) to
            traverse.

    Yields:
        Every tensor leaf found in *output*, in traversal order.
    """
    if isinstance(output, torch.Tensor):
        yield output
    elif isinstance(output, dict):
        for value in output.values():
            yield from iter_output_tensors(value)
    elif isinstance(output, (list, tuple, set, frozenset)):
        for item in output:
            yield from iter_output_tensors(item)
    elif isinstance(output, Iterable) and not isinstance(
        output, (str, bytes, bytearray)
    ):
        for item in output:
            yield from iter_output_tensors(item)


def run_forward(model: nn.Module, inputs: Any) -> Any:
    """Invoke *model* with *inputs* regardless of the input container type.

    Tensors are passed positionally; lists and tuples are unpacked as
    positional arguments and dicts as keyword arguments.

    Args:
        model: The model to invoke.
        inputs: A tensor, list, tuple, or dict of inputs for *model*.

    Returns:
        The model's output.

    Raises:
        TypeError: If *inputs* is not a tensor, list, tuple, or dict.
    """
    if isinstance(inputs, torch.Tensor):
        return model(inputs)
    if isinstance(inputs, list):
        return model(*inputs)
    if isinstance(inputs, tuple):
        return model(*inputs)
    if isinstance(inputs, dict):
        return model(**inputs)
    raise TypeError(f"Unsupported input type for backward estimation: {type(inputs).__name__}")
