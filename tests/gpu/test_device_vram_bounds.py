"""Device-level VRAM bounds tests using the vendor SMI (``pynvml`` / ``amdsmi``).

The device-level ``used`` reading covers at least the VRAM allocated by this
process, so it is an upper bound on the process's own peak allocation.
"""

from __future__ import annotations

import pytest
import torch

from tests._fixtures import build_simple_model
from tests.gpu._gpu_utils import device_vram_used


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_device_vram_used_covers_process_peak(
    gpu_device: torch.device,
    simple_gpu_inputs: torch.Tensor,
) -> None:
    """The device-level VRAM usage reported by ``pynvml`` covers our peak."""
    pytest.importorskip("pynvml")
    if torch.version.hip is not None:
        pytest.skip("pynvml is NVIDIA-only; ROCm builds of PyTorch use amdsmi")

    model = build_simple_model().to(gpu_device)
    _ = model(simple_gpu_inputs)  # keep the model and peak allocations alive
    measured_peak = torch.cuda.max_memory_allocated()
    device_used = device_vram_used()

    assert device_used >= measured_peak


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_device_vram_used_covers_process_peak_rocm(
    gpu_device: torch.device,
    simple_gpu_inputs: torch.Tensor,
) -> None:
    """The device-level VRAM usage reported by ``amdsmi`` covers our peak."""
    pytest.importorskip("amdsmi")
    if torch.version.hip is None:
        pytest.skip("amdsmi is only used with ROCm builds of PyTorch")

    model = build_simple_model().to(gpu_device)
    _ = model(simple_gpu_inputs)  # keep the model and peak allocations alive
    measured_peak = torch.cuda.max_memory_allocated()
    try:
        device_used = device_vram_used()
    except Exception as exc:  # amdsmi raises several types when no AMD driver is present
        pytest.skip(f"amdsmi unavailable (no AMD GPU driver?): {exc}")

    assert device_used >= measured_peak
