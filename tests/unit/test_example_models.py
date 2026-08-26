"""Unit tests for the self-contained example models and GPU helper.

These tests pin the factory contract used by the example notebooks:
``examples.model_detr_style`` and ``examples.model_vit_style`` must expose a
``build_model(config_path=None)`` factory that returns a meta-device-safe
``nn.Module`` whose forward pass is CPU-runnable with the documented output
shapes, and ``examples._gpu_measure`` must fail loudly with actionable
instructions when no GPU is present. All tests here are CPU-only; the real
device comparison lives in the notebooks (executed in a GPU container).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from examples._gpu_measure import require_gpu
from examples.model_detr_style import build_model as build_detr_model
from examples.model_vit_style import build_model as build_vit_model

from vram_guard import ProfileConfig, profile


def test_detr_style_factory_returns_module_with_expected_forward_shape() -> None:
    """``build_model`` returns a module whose forward yields DETR-style outputs."""
    model = build_detr_model()
    assert isinstance(model, nn.Module)

    outputs = model(torch.randn(1, 3, 96, 96))
    assert isinstance(outputs, dict)
    assert outputs["pred_logits"].shape == (1, 100, 92)
    assert outputs["pred_boxes"].shape == (1, 100, 4)


def test_vit_style_factory_returns_module_with_expected_forward_shape() -> None:
    """``build_model`` returns a module whose forward yields ViT-style logits."""
    model = build_vit_model()
    assert isinstance(model, nn.Module)

    logits = model(torch.randn(1, 3, 224, 224))
    assert logits.shape == (1, 1000)


def test_detr_style_meta_profile_runs_without_gpu() -> None:
    """The DETR-style model profiles on the meta device with no real memory."""
    config = ProfileConfig(
        model_factory="examples.model_detr_style:build_model",
        batch_schema={"shape": [1, 3, 96, 96], "dtype": "torch.float32"},
        optimizer="adamw",
        platform_overhead_bytes=0,
    )
    report = profile(config)
    assert report.breakdown.parameters > 0
    assert report.breakdown.platform_overhead == 0


def test_vit_style_meta_profile_runs_without_gpu() -> None:
    """The ViT-style model profiles on the meta device with no real memory."""
    config = ProfileConfig(
        model_factory="examples.model_vit_style:build_model",
        batch_schema={"shape": [1, 3, 224, 224], "dtype": "torch.float32"},
        optimizer="adamw",
        platform_overhead_bytes=0,
    )
    report = profile(config)
    assert report.breakdown.parameters > 0
    assert report.breakdown.platform_overhead == 0


def test_gpu_measure_require_gpu_raises_with_instructions(monkeypatch: pytest.MonkeyPatch) -> None:
    """``require_gpu`` raises an actionable error when no GPU is available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="gpu_nvidia"):
        require_gpu()
