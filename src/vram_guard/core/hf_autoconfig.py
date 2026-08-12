"""HuggingFace Model Input Resolution helper for vram_guard.

Constructs synthetic input batch schemas automatically for common HuggingFace model architectures.
"""

from __future__ import annotations

from vram_guard._types import BatchSchema


def generate_hf_batch_schema(
    batch_size: int = 1,
    seq_len: int = 512,
    include_labels: bool = True,
    dtype_str: str = "torch.int64",
) -> BatchSchema:
    """Generate a standard HuggingFace transformer input schema (input_ids, attention_mask, labels).

    Args:
        batch_size: Batch size dimension.
        seq_len: Sequence length dimension.
        include_labels: Whether to include ``labels`` for training pass.
        dtype_str: PyTorch dtype representation string.

    Returns:
        A :class:`BatchSchema` dict compatible with :func:`vram_guard.core.profiler.profile`.
    """
    schema: BatchSchema = {
        "input_ids": {"shape": [batch_size, seq_len], "dtype": dtype_str},
        "attention_mask": {"shape": [batch_size, seq_len], "dtype": dtype_str},
    }
    if include_labels:
        schema["labels"] = {"shape": [batch_size, seq_len], "dtype": dtype_str}
    return schema
