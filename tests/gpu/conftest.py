"""Pytest fixtures for the GPU comparison tests under ``tests/gpu``.

These tests are deselected by default and run only with ``pytest --gpu``
(see ``tests/conftest.py``). The ``gpu`` marker is registered in
``pyproject.toml``.
"""

from __future__ import annotations

import pytest
import torch


@pytest.fixture
def gpu_device() -> torch.device:
    """Return the CUDA/ROCm device; skip when no GPU is available."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm GPU")
    return torch.device("cuda")


@pytest.fixture
def simple_gpu_inputs(gpu_device: torch.device) -> torch.Tensor:
    """A ``[2, 10]`` float32 input tensor on the GPU."""
    return torch.randn(2, 10, device=gpu_device, dtype=torch.float32)
