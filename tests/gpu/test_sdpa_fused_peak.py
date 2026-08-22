"""GPU end-to-end accuracy test for the fused-kernel SDPA peak estimate.

Builds a self-contained transformer encoder whose attention calls
``F.scaled_dot_product_attention`` explicitly (separate q/k/v/out
projections), runs real training steps on the CUDA/ROCm device, and compares
the measured step peak against ``profile(...)``'s ``peak_estimate`` computed
entirely on CPU via the meta device.

Measurement contract (mirrors ``tests.gpu._gpu_utils.measure_peak_allocated``):
a warmup training step runs first so the one-time device-library workspace
fault-in (rocBLAS / hipBLASLT buffers persist once allocated) and the lazy
first-step creation of the AdamW moments land outside the measured window;
the counters are then reset and ONE training step is measured as
``max_memory_allocated() - memory_allocated()`` around it. With
``platform_overhead_bytes=0`` the estimate carries no padding for those same
workspaces, so both sides of the comparison describe the model's own
allocation behavior on a fused-kernel device.
"""

from __future__ import annotations

import gc

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.gpu._gpu_utils import run_training_step
from vram_guard import ProfileConfig, profile

_VOCAB = 1024
_D_MODEL = 256
_HEADS = 8
_FF = 1024
_BLOCKS = 2
_BATCH = 2

pytestmark = pytest.mark.gpu


class _SdpaBlock(nn.Module):
    """LayerNorm -> explicit-SDPA self-attention -> residual -> FFN."""

    def __init__(self) -> None:
        super().__init__()
        self.heads = _HEADS
        self.head_dim = _D_MODEL // _HEADS
        self.norm1 = nn.LayerNorm(_D_MODEL)
        self.q_proj = nn.Linear(_D_MODEL, _D_MODEL)
        self.k_proj = nn.Linear(_D_MODEL, _D_MODEL)
        self.v_proj = nn.Linear(_D_MODEL, _D_MODEL)
        self.out_proj = nn.Linear(_D_MODEL, _D_MODEL)
        self.norm2 = nn.LayerNorm(_D_MODEL)
        self.ffn_in = nn.Linear(_D_MODEL, _FF)
        self.ffn_out = nn.Linear(_FF, _D_MODEL)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, s, -1)
        x = x + self.out_proj(attn)
        return x + self.ffn_out(F.gelu(self.ffn_in(self.norm2(x))))


class SdpaEncoder(nn.Module):
    """Token embedding followed by SDPA transformer blocks; input ``[batch, seq]`` ids."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(_VOCAB, _D_MODEL)
        self.blocks = nn.ModuleList(_SdpaBlock() for _ in range(_BLOCKS))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        return x


def build_sdpa_encoder(config_path: str | None = None) -> nn.Module:
    """Factory for :class:`SdpaEncoder` (signature-compatible with vram_guard builders)."""
    del config_path  # unused
    return SdpaEncoder()


_FACTORY = "tests.gpu.test_sdpa_fused_peak:build_sdpa_encoder"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("seq_len", [512, 1024], ids=["seq512", "seq1024"])
def test_training_step_peak_matches_fused_sdpa_estimate(seq_len: int) -> None:
    """A real training step's peak stays inside the fused-kernel estimate.

    Given: the encoder on cuda plus its meta-device ``peak_estimate``.
    When:  one forward + MSE-loss + backward + AdamW step runs on the GPU
           after a warmup step primed the allocator and optimizer state.
    Then:  the measured allocation delta sits within the one-sided bounds
           around ``peak_estimate``.
    """
    breakdown = profile(
        ProfileConfig(
            model_factory=_FACTORY,
            batch_schema={"input_ids": {"shape": [_BATCH, seq_len], "dtype": "torch.int64"}},
            optimizer="adamw",
            backward_mode="meta",
            no_flash_attn=False,
            platform_overhead_bytes=0,
        )
    ).breakdown

    model = SdpaEncoder().cuda()
    optimizer = torch.optim.AdamW(model.parameters())
    criterion = nn.MSELoss()
    inputs = torch.randint(0, _VOCAB, (_BATCH, seq_len), device="cuda", dtype=torch.int64)

    run_training_step(model, inputs, optimizer, criterion)  # warmup: prime workspaces + optimizer state
    gc.collect()
    torch.cuda.empty_cache()

    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    run_training_step(model, inputs, optimizer, criterion)
    measured = torch.cuda.max_memory_allocated() - baseline

    assert measured <= breakdown.peak_estimate * 1.2, (
        f"measured {measured} B exceeds estimate {breakdown.peak_estimate} B * 1.2"
    )
    assert breakdown.peak_estimate >= measured * 0.5, (
        f"estimate {breakdown.peak_estimate} B is below half of measured {measured} B"
    )
