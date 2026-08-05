"""Unit tests for :mod:`vram_guard.capture`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from vram_guard._types import primitive_marker
from vram_guard.capture import (
    capture_batch_schema,
    load_batch_schema,
    load_sample_input,
    save_batch_schema,
    save_sample_input,
)

# ---------------------------------------------------------------------------
# capture_batch_schema — single tensor
# ---------------------------------------------------------------------------


def test_capture_single_tensor() -> None:
    t = torch.empty(2, 3, dtype=torch.float32)
    schema = capture_batch_schema(t)
    assert schema == {"shape": [2, 3], "dtype": "torch.float32"}


def test_capture_single_tensor_1d() -> None:
    t = torch.zeros(5, dtype=torch.int64)
    schema = capture_batch_schema(t)
    assert schema == {"shape": [5], "dtype": "torch.int64"}


# ---------------------------------------------------------------------------
# capture_batch_schema — dict of tensors
# ---------------------------------------------------------------------------


def test_capture_dict_of_tensors() -> None:
    batch = {
        "input_ids": torch.empty(4, 128, dtype=torch.int64),
        "attention_mask": torch.empty(4, 128, dtype=torch.float32),
    }
    schema = capture_batch_schema(batch)
    assert schema == {
        "input_ids": {"shape": [4, 128], "dtype": "torch.int64"},
        "attention_mask": {"shape": [4, 128], "dtype": "torch.float32"},
    }


# ---------------------------------------------------------------------------
# capture_batch_schema — list / tuple of tensors
# ---------------------------------------------------------------------------


def test_capture_list_of_tensors() -> None:
    batch = [torch.empty(2, 3), torch.empty(4, 5)]
    schema = capture_batch_schema(batch)
    assert schema == [
        {"shape": [2, 3], "dtype": "torch.float32"},
        {"shape": [4, 5], "dtype": "torch.float32"},
    ]


def test_capture_tuple_of_tensors() -> None:
    batch = (torch.empty(2, 3), torch.empty(4, 5))
    schema = capture_batch_schema(batch)
    # Tuples are converted to lists in the schema
    assert isinstance(schema, list)
    assert schema == [
        {"shape": [2, 3], "dtype": "torch.float32"},
        {"shape": [4, 5], "dtype": "torch.float32"},
    ]


# ---------------------------------------------------------------------------
# capture_batch_schema — nested structures
# ---------------------------------------------------------------------------


def test_capture_nested_dict_list_tensor() -> None:
    batch = {
        "inputs": [torch.empty(2, 3, dtype=torch.float16)],
        "labels": torch.empty(2, dtype=torch.int64),
    }
    schema = capture_batch_schema(batch)
    assert schema == {
        "inputs": [{"shape": [2, 3], "dtype": "torch.float16"}],
        "labels": {"shape": [2], "dtype": "torch.int64"},
    }


def test_capture_deeply_nested() -> None:
    batch = {"a": {"b": [torch.empty(1)]}}
    schema = capture_batch_schema(batch)
    assert schema == {"a": {"b": [{"shape": [1], "dtype": "torch.float32"}]}}


# ---------------------------------------------------------------------------
# capture_batch_schema — mixed dtypes
# ---------------------------------------------------------------------------


def test_capture_mixed_dtypes() -> None:
    batch = {
        "float32": torch.empty(1, dtype=torch.float32),
        "int64": torch.empty(1, dtype=torch.int64),
        "float16": torch.empty(1, dtype=torch.float16),
    }
    schema = capture_batch_schema(batch)
    assert schema["float32"]["dtype"] == "torch.float32"
    assert schema["int64"]["dtype"] == "torch.int64"
    assert schema["float16"]["dtype"] == "torch.float16"


def test_capture_string_primitive_emits_warning_and_marker() -> None:
    with pytest.warns(UserWarning, match="Non-tensor primitive 'str'"):
        schema = capture_batch_schema("not a tensor")
    assert schema == primitive_marker("")


def test_capture_int_primitive_emits_warning_and_marker() -> None:
    with pytest.warns(UserWarning, match="Non-tensor primitive 'int'"):
        schema = capture_batch_schema(42)
    assert schema == primitive_marker(0)


def test_capture_primitive_in_nested_emits_warning_and_marker() -> None:
    with pytest.warns(UserWarning, match="Non-tensor primitive 'str'"):
        schema = capture_batch_schema({"key": "string_value"})
    assert schema == {"key": primitive_marker("")}


class _CustomType:
    pass


def test_capture_custom_type_raises_type_error() -> None:
    with pytest.raises(TypeError, match="Unsupported batch element type"):
        capture_batch_schema(_CustomType())


def test_save_load_roundtrip(tmp_path: Path) -> None:
    batch = {
        "input_ids": torch.empty(4, 128, dtype=torch.int64),
        "labels": torch.empty(4, dtype=torch.int64),
    }
    path = tmp_path / "schema.json"
    save_batch_schema(batch, path)

    raw = json.loads(path.read_text())
    assert "input_ids" in raw
    assert raw["input_ids"]["shape"] == [4, 128]

    loaded = load_batch_schema(path)
    assert loaded == capture_batch_schema(batch)


def test_save_load_roundtrip_nested(tmp_path: Path) -> None:
    batch = {"data": [torch.empty(2, 3), torch.empty(4)]}
    path = tmp_path / "nested.json"
    save_batch_schema(batch, path)
    loaded = load_batch_schema(path)
    assert loaded == capture_batch_schema(batch)


def test_save_load_sample_input_roundtrip(tmp_path: Path) -> None:
    batch = {
        "x": torch.empty(2, 10, dtype=torch.float32),
        "label": "positive",
    }
    path = tmp_path / "sample.pkl"
    save_sample_input(batch, path)
    loaded = load_sample_input(path)
    assert isinstance(loaded, dict)
    assert loaded["x"].shape == batch["x"].shape
    assert loaded["x"].dtype == batch["x"].dtype
    assert loaded["label"] == batch["label"]
