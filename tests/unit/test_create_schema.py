"""Unit tests for create_batch_schema utility."""

from __future__ import annotations

import pytest

from vram_guard.capture import create_batch_schema


def test_create_batch_schema_single_tensor() -> None:
    schema = create_batch_schema(shape=[4, 512], dtype="int64")
    assert schema == {"shape": [4, 512], "dtype": "torch.int64"}


def test_create_batch_schema_named_tensors() -> None:
    schema = create_batch_schema(
        input_ids=([4, 512], "int64"),
        attention_mask=([4, 512], "int64"),
    )
    assert schema == {
        "input_ids": {"shape": [4, 512], "dtype": "torch.int64"},
        "attention_mask": {"shape": [4, 512], "dtype": "torch.int64"},
    }


def test_create_batch_schema_empty_raises() -> None:
    with pytest.raises(ValueError, match="Must provide either 'shape' or named tensor"):
        create_batch_schema()


def test_create_batch_schema_shape_and_named_raises() -> None:
    with pytest.raises(ValueError, match="not both"):
        create_batch_schema(shape=[2, 10], input_ids=([2, 10], "int64"))
