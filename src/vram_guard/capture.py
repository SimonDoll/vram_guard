"""Batch schema and sample input serialization utilities.

Recursively inspects a PyTorch training batch and produces a
JSON-serializable schema describing the shape and dtype of every tensor.
Non-tensor primitives are replaced with a marker and a warning.
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import torch

from vram_guard._types import BatchSchema, primitive_marker

_PRIMITIVE_TYPES = (int, float, str, bool, type(None))


def _primitive_default(value: int | float | str | bool | None) -> int | float | str | bool | None:
    """Return the default placeholder value for a primitive type.

    Args:
        value: The primitive value encountered in the batch.

    Returns:
        ``0`` for ints, ``0.0`` for floats, ``""`` for strings,
        ``False`` for booleans, and ``None`` for ``NoneType``.

    Raises:
        TypeError: If *value* is not a supported primitive type.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return 0
    if isinstance(value, float):
        return 0.0
    if isinstance(value, str):
        return ""
    raise TypeError(f"Unsupported primitive type: {type(value).__name__}")


def capture_batch_schema(batch: Any) -> Any:
    """Capture the schema (shapes and dtypes) of a training batch.

    Recursively traverses the batch structure, extracting ``shape`` and
    ``dtype`` for every ``torch.Tensor`` encountered.  Non-tensor leaf
    primitives (``int``, ``float``, ``str``, ``bool``, ``None``) are
    replaced with a JSON-serializable marker and a warning is emitted.
    Custom types raise a ``TypeError``.

    Args:
        batch: A training batch — a tensor, dict, list, tuple, or
            nested combination thereof.

    Returns:
        A ``BatchSchema`` (recursive dict/list) describing the
        structure, where each tensor is replaced by
        ``{"shape": [...], "dtype": "..."}`` and each primitive is
        replaced by a marker dict.

    Raises:
        TypeError: When a non-primitive, non-tensor leaf value is
            encountered.
    """
    if isinstance(batch, torch.Tensor):
        return {"shape": list(batch.shape), "dtype": str(batch.dtype)}
    if isinstance(batch, dict):
        return {key: capture_batch_schema(value) for key, value in batch.items()}
    if isinstance(batch, list | tuple):
        return [capture_batch_schema(item) for item in batch]
    if isinstance(batch, _PRIMITIVE_TYPES):
        warnings.warn(
            f"Non-tensor primitive {type(batch).__name__!r} encountered in batch; using default value in schema.",
            UserWarning,
            stacklevel=2,
        )
        return primitive_marker(_primitive_default(batch))
    raise TypeError(
        f"Unsupported batch element type: {type(batch).__name__}. "
        "Expected torch.Tensor, dict, list, tuple, or primitive (int, float, str, bool, None)."
    )


def save_batch_schema(batch: Any, path: str | Path) -> None:
    """Capture the schema of *batch* and write it as JSON to *path*.

    Args:
        batch: A training batch (see :func:`capture_batch_schema`).
        path: Filesystem path for the output JSON file.
    """
    schema = capture_batch_schema(batch)
    Path(path).write_text(json.dumps(schema, indent=2), encoding="utf-8")


def load_batch_schema(path: str | Path) -> BatchSchema:
    """Load a previously saved batch schema from a JSON file at *path*.

    Args:
        path: Filesystem path to the JSON file.

    Returns:
        The deserialized ``BatchSchema``.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_sample_input(batch: Any, path: str | Path) -> None:
    """Pickle a real input sample and write it to *path*.

    The produced pickle can execute arbitrary code when loaded; treat it as
    untrusted data.

    Args:
        batch: A training batch — tensors, primitives, dicts, lists,
            tuples, or nested combinations.
        path: Filesystem path for the output pickle file.
    """
    Path(path).write_bytes(pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL))


def load_sample_input(path: str | Path) -> Any:
    """Load a pickled input sample from *path*.

    WARNING: pickle can execute arbitrary code during deserialization. Only
    load sample files you created or fully trust.

    Args:
        path: Filesystem path to the pickle file.

    Returns:
        The deserialized sample batch.
    """
    return pickle.loads(Path(path).read_bytes())


def create_batch_schema(
    shape: list[int] | tuple[int, ...] | None = None,
    dtype: str | torch.dtype = "torch.float32",
    **named_tensors: tuple[list[int] | tuple[int, ...], str | torch.dtype],
) -> BatchSchema:
    """Create a JSON-compatible batch schema dict without instantiating tensors.

    Args:
        shape: Shape list or tuple for a single-tensor input (e.g. ``[4, 10]``).
        dtype: PyTorch dtype or string representation (e.g. ``"torch.float32"``).
        named_tensors: Key-value mapping of tensor names to ``(shape, dtype)`` tuples
            for dict-based inputs (e.g. ``input_ids=([4, 512], "int64")``).

    Returns:
        A :class:`BatchSchema` dict compatible with :func:`vram_guard.core.profiler.profile`.

    Raises:
        ValueError: If neither *shape* nor *named_tensors* are provided.
    """

    def _normalize_dtype(d: str | torch.dtype) -> str:
        s = str(d)
        return s if s.startswith("torch.") else f"torch.{s}"

    if shape is not None and named_tensors:
        raise ValueError("Provide either 'shape' or named tensor keyword arguments, not both.")

    if named_tensors:
        return {
            name: {"shape": list(tensor_spec[0]), "dtype": _normalize_dtype(tensor_spec[1])}
            for name, tensor_spec in named_tensors.items()
        }

    if shape is not None:
        return {"shape": list(shape), "dtype": _normalize_dtype(dtype)}

    raise ValueError("Must provide either 'shape' or named tensor keyword arguments to create_batch_schema().")


__all__ = [
    "capture_batch_schema",
    "create_batch_schema",
    "load_batch_schema",
    "load_sample_input",
    "save_batch_schema",
    "save_sample_input",
]
