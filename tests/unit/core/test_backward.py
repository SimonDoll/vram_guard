"""Unit tests for backward-pass saved-tensor estimation."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vram_guard.builder import build_model
from vram_guard.core.backward import SavedTensorEstimate, estimate_saved_tensors_cpu, estimate_saved_tensors_meta
from vram_guard.core.devices import init_meta_weights


def test_meta_mode_returns_positive_estimate() -> None:
    with init_meta_weights():
        model = build_model("tests._fixtures:build_simple_model")
        inputs = torch.empty(2, 10, dtype=torch.float32, device="meta")

    estimate = estimate_saved_tensors_meta(model, inputs)

    assert isinstance(estimate, SavedTensorEstimate)
    assert estimate.bytes_used > 0
    assert estimate.error_pct == 15


def test_cpu_mode_returns_positive_estimate() -> None:
    model = build_model("tests._fixtures:build_simple_model")
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors_cpu(model, inputs)

    assert isinstance(estimate, SavedTensorEstimate)
    assert estimate.bytes_used > 0
    assert estimate.error_pct == 5


def test_cpu_mode_deduplicates_aliased_views() -> None:
    class AliasModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x * x
            z = x.view_as(x) * x
            return (y + z).sum()

    model = AliasModel()
    inputs = torch.randn(2, 10, requires_grad=True)

    estimate = estimate_saved_tensors_cpu(model, inputs)

    assert estimate.bytes_used > 0, "expected saved tensors from non-constant multiplication"
    assert estimate.bytes_used <= 2 * 10 * 4, "aliased views should share one storage"


def test_meta_mode_with_non_tensor_inputs_raises() -> None:
    with init_meta_weights():
        model = build_model("tests._fixtures:build_simple_model")

    bad_inputs = ["not a tensor"]

    with pytest.raises(TypeError):
        estimate_saved_tensors_meta(model, bad_inputs)


def test_cpu_mode_counts_saved_tensors_for_linear() -> None:
    model = nn.Linear(10, 5, bias=False)
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors_cpu(model, inputs)

    assert estimate.bytes_used >= 2 * 10 * 4, "Linear must save at least the input batch"


def test_cpu_mode_autocast_bf16_with_fp32_weights() -> None:
    """fp32 model + bf16 autocast forward must succeed (native-AMP semantics)."""
    model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
    inputs = torch.randn(2, 10, requires_grad=True)

    estimate = estimate_saved_tensors_cpu(model, inputs, autocast_dtype=torch.bfloat16)

    assert estimate.bytes_used > 0
    assert estimate.error_pct == 5


def test_cpu_mode_accepts_dict_output() -> None:
    model = build_model("tests._fixtures:build_dict_output_model")
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors_cpu(model, inputs)

    assert estimate.bytes_used > 0
    assert estimate.error_pct == 5


def test_cpu_mode_accepts_tuple_with_non_tensor_leaf() -> None:
    class TupleWithLabelModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(10, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, str]:
            return self.head(x), "label"

    model = TupleWithLabelModel()
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors_cpu(model, inputs)

    assert estimate.bytes_used > 0
    assert estimate.error_pct == 5


def test_cpu_mode_non_tensor_output_returns_zero() -> None:
    class StringOutputModel(nn.Module):
        def forward(self, x: torch.Tensor) -> str:
            del x  # unused
            return "hello"

    model = StringOutputModel()
    inputs = torch.randn(2, 10, dtype=torch.float32, requires_grad=True)

    estimate = estimate_saved_tensors_cpu(model, inputs)

    assert estimate.bytes_used == 0
    assert estimate.error_pct == 5


def test_cpu_mode_accepts_dict_inputs() -> None:
    model = build_model("tests._fixtures:build_dict_input_model")
    inputs = {
        "input_ids": torch.randint(0, 10, (2, 10), dtype=torch.int64),
        "attention_mask": torch.rand(2, 10, dtype=torch.float32, requires_grad=True),
    }

    estimate = estimate_saved_tensors_cpu(model, inputs)

    assert estimate.bytes_used > 0
    assert estimate.error_pct == 5
