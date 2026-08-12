"""Unit tests for HuggingFace auto-config batch schema generator."""

from __future__ import annotations

from vram_guard.core.hf_autoconfig import generate_hf_batch_schema


def test_generate_hf_batch_schema_default() -> None:
    schema = generate_hf_batch_schema(batch_size=2, seq_len=128)
    assert schema["input_ids"]["shape"] == [2, 128]
    assert schema["attention_mask"]["shape"] == [2, 128]
    assert schema["labels"]["shape"] == [2, 128]


def test_generate_hf_batch_schema_no_labels() -> None:
    schema = generate_hf_batch_schema(batch_size=4, seq_len=256, include_labels=False)
    assert "labels" not in schema
    assert schema["input_ids"]["shape"] == [4, 256]
