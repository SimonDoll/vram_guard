"""GPU tests comparing vram_guard's offline VRAM estimate to real GPU usage.

These tests run only on machines with a CUDA or ROCm GPU; on CPU-only
machines every test is skipped (exit 0).

The headroom and simple-model cases exercise the fixture models.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from tests._fixtures import build_gpu_headroom_model, build_simple_model
from tests.gpu._gpu_utils import measure_peak_allocated, model_parameter_bytes, run_training_step
from vram_guard import ProfileConfig, profile


@pytest.fixture
def headroom_profile_config() -> ProfileConfig:
    """A ``ProfileConfig`` for ``build_gpu_headroom_model`` (~1.4 GB estimate)."""
    return ProfileConfig(
        model_factory="tests._fixtures:build_gpu_headroom_model",
        batch_schema={"shape": [2, 512], "dtype": "torch.float32"},
        optimizer="adamw",
    )


@pytest.fixture
def headroom_gpu_inputs(gpu_device: torch.device) -> torch.Tensor:
    """A ``[2, 512]`` float32 input tensor on the GPU for the headroom model."""
    return torch.randn(2, 512, device=gpu_device, dtype=torch.float32)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_measured_peak_within_headroom_of_estimate(
    headroom_profile_config: ProfileConfig,
    headroom_gpu_inputs: torch.Tensor,
) -> None:
    """A real training step's peak GPU allocation fits inside the estimate.

    The model must be realistically sized: on ROCm the caching allocator and
    kernel workspaces impose a fixed overhead of roughly 190 MB, which
    dwarfs :func:`build_simple_model` (estimate ~5 KB) and makes the ratio
    unbounded for small models.  ``build_gpu_headroom_model`` yields a
    ~1.4 GB estimate so the measured peak dominates that overhead and the
    measured/estimate ratio converges to ~1.1 (verified on ROCm 7.0 /
    RX 9070 XT: measured 1587 MB vs estimate 1428 MB, stable across runs).
    """
    model = build_gpu_headroom_model().to("cuda")
    optimizer = torch.optim.AdamW(model.parameters())
    criterion = nn.MSELoss()

    def training_step() -> None:
        run_training_step(model, headroom_gpu_inputs, optimizer, criterion)

    measured = measure_peak_allocated(training_step)
    estimate = profile(headroom_profile_config).breakdown.peak_estimate

    assert measured >= model_parameter_bytes(model)
    assert measured <= estimate * 1.2, f"measured {measured} B exceeds estimate {estimate} B * 1.2"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_measured_peak_covers_parameters(
    gpu_device: torch.device,
    simple_gpu_inputs: torch.Tensor,
) -> None:
    """A plain forward pass keeps at least the parameters resident on the GPU."""
    model = build_simple_model().to(gpu_device)
    measured_peak = measure_peak_allocated(lambda: model(simple_gpu_inputs))
    assert measured_peak >= model_parameter_bytes(model)
