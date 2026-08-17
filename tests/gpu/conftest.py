"""Pytest fixtures for the GPU comparison tests under ``tests/gpu``.

These tests are deselected by default and run only with ``pytest --gpu``
(see the root ``conftest.py``). The ``gpu`` marker is registered in
``pyproject.toml``.
"""

from __future__ import annotations

import pytest
import torch

from vram_guard import ProfileConfig


@pytest.fixture
def gpu_device() -> torch.device:
    """Return the CUDA/ROCm device; skip when no GPU is available."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm GPU")
    return torch.device("cuda")


@pytest.fixture
def gpu_profile_config() -> ProfileConfig:
    """A ``ProfileConfig`` for ``build_simple_model`` used as the estimate side."""
    return ProfileConfig(
        model_factory="tests._fixtures:build_simple_model",
        batch_schema={"shape": [2, 10], "dtype": "torch.float32"},
        optimizer="adamw",
    )


@pytest.fixture
def simple_gpu_inputs(gpu_device: torch.device) -> torch.Tensor:
    """A ``[2, 10]`` float32 input tensor on the GPU, matching ``gpu_profile_config``."""
    return torch.randn(2, 10, device=gpu_device, dtype=torch.float32)
