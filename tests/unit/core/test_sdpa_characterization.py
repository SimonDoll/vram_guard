"""Characterization tests freezing SDPA math-graph activation byte counts.

These tests pin byte-exact activation and peak values for representative
attention models so that any change to how the profiler accounts the SDPA
math decomposition (the ``_safe_softmax`` phantom intermediates a fused
kernel never allocates) is forced to update them deliberately.

Two layers are frozen:

- Profile level: :func:`vram_guard.profile` end-to-end on three
  self-contained models — a 4-block SDPA transformer encoder, a ViT-style
  patch-embedding transformer, and a tiny MLP control with no attention —
  each under both ``no_flash_attn`` values.
- Estimator level: direct ``estimate_saved_tensors_meta`` /
  ``estimate_saved_tensors_cpu`` byte totals on a tiny attention model.

The CPU-mode fixture forces the math path inside its forward via
``sdpa_kernel(SDPBackend.MATH)``: the default CPU backend dispatches the
fused flash-cpu kernel, which never fires ``_safe_softmax``, making the
saved-tensor rows vacuous. The cpu rows are frozen from direct estimator
calls (the ``no_flash_attn`` flag is inert there); meta rows pass the flag
explicitly.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tests._fixtures import build_simple_model
from vram_guard import BatchSchema, ProfileConfig, create_batch_schema, profile
from vram_guard.core.backward import estimate_saved_tensors_cpu, estimate_saved_tensors_meta

# ---------------------------------------------------------------------------
# Self-contained attention models
# ---------------------------------------------------------------------------


class _SdpaSelfAttention(nn.Module):
    """Multi-head self-attention: separate q/k/v Linear projections + explicit SDPA."""

    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = x.shape
        q = self.q_proj(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(attn.transpose(1, 2).reshape(batch, seq, dim))


class _SdpaEncoderBlock(nn.Module):
    """LayerNorm -> SDPA self-attention -> residual add -> FFN (GELU) -> residual add."""

    def __init__(self, d_model: int, heads: int, ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = _SdpaSelfAttention(d_model, heads)
        self.ffn = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Linear(ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm(x))
        return x + self.ffn(x)


class _SdpaEncoder(nn.Module):
    """Linear(64->256) embed + 4 SDPA encoder blocks (d=256, heads=8, ff=1024).

    Expects ``(8, 625, 64)`` fp32. Each block's [B,H,N,N] attention matrix is
    8*8*625*625*4 = 100,000,000 B — the dominant term whose accounting these
    tests pin.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(64, 256)
        self.blocks = nn.ModuleList(_SdpaEncoderBlock(256, 8, 1024) for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return h


class _ViTLike(nn.Module):
    """Conv2d patch embed + cls token + 6 SDPA encoder blocks (d=192, heads=8, ff=768).

    Expects ``(8, 3, 224, 224)`` fp32: (224/16)^2 = 196 patches + 1 cls token
    gives seq 197.
    """

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 192, kernel_size=16, stride=16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 192))
        self.blocks = nn.ModuleList(_SdpaEncoderBlock(192, 8, 768) for _ in range(6))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batch = image.shape[0]
        patches = self.patch_embed(image).flatten(2).transpose(1, 2)
        h = torch.cat([self.cls_token.expand(batch, -1, -1), patches], dim=1)
        for block in self.blocks:
            h = block(h)
        return h


class _TinyMathSdpaModel(nn.Module):
    """One SDPA attention layer (seq=32, batch=2, d=64, heads=4), math backend forced.

    Wrapping the ``F.scaled_dot_product_attention`` call in
    ``sdpa_kernel(SDPBackend.MATH)`` makes the real-CPU dispatch fire the same
    math primitives the meta device traces (bmm / ``_safe_softmax`` / bmm), so
    the saved-tensor estimators observe the math path's saves — including the
    [B,H,N,N] matrix — on both devices. Without this context the default CPU
    kernel is the fused flash-cpu op and never dispatches ``_safe_softmax``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(64, 64)
        self.k_proj = nn.Linear(64, 64)
        self.v_proj = nn.Linear(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, 4, 16).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, 4, 16).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, 4, 16).transpose(1, 2)
        with sdpa_kernel(SDPBackend.MATH):
            attn = F.scaled_dot_product_attention(q, k, v)
        return attn.transpose(1, 2).reshape(batch, seq, -1)


# ---------------------------------------------------------------------------
# Factories (canonical builder signature; same module so factory strings resolve)
# ---------------------------------------------------------------------------


def build_sdpa_encoder(config_path: str | None = None) -> nn.Module:
    del config_path
    return _SdpaEncoder()


def build_vit_like(config_path: str | None = None) -> nn.Module:
    del config_path
    return _ViTLike()


def build_mlp_control(config_path: str | None = None) -> nn.Module:
    del config_path
    return build_simple_model()


# ---------------------------------------------------------------------------
# Frozen constants — measured in this environment; do not hand-edit.
# ---------------------------------------------------------------------------

_PROFILE_CASES: dict[str, tuple[str, BatchSchema]] = {
    "sdpa_encoder": (
        "tests.unit.core.test_sdpa_characterization:build_sdpa_encoder",
        create_batch_schema(shape=[8, 625, 64], dtype="float32"),
    ),
    "vit_like": (
        "tests.unit.core.test_sdpa_characterization:build_vit_like",
        create_batch_schema(shape=[8, 3, 224, 224], dtype="float32"),
    ),
    "mlp_control": (
        "tests.unit.core.test_sdpa_characterization:build_mlp_control",
        create_batch_schema(shape=[2, 10], dtype="float32"),
    ),
}

# model -> no_flash_attn -> (activations_forward, activations_backward,
# backward_peak, peak_estimate), all in bytes. The SDPA models' rows differ
# between the flags: the flag toggles the SDPA recompute marking of the
# _safe_softmax storages, which changes what the forward liveness pins.
FROZEN: dict[str, dict[bool, tuple[int, int, int | None, int]]] = {
    "sdpa_encoder": {
        False: (512_480_000, 308_640_000, 310_745_344, 550_563_584),
        True: (812_480_000, 708_640_000, 710_745_344, 850_563_584),
    },
    "vit_like": {
        False: (130_089_344, 113_825_664, 115_605_120, 163_865_984),
        True: (179_764_864, 173_436_288, 175_215_744, 213_541_504),
    },
    "mlp_control": {
        False: (320, 240, 964, 4_820),
        True: (320, 240, 964, 4_820),
    },
}

# estimator -> no_flash_attn -> bytes_used on _TinyMathSdpaModel. The meta rows
# pass the flag explicitly (the recompute marker excludes the _safe_softmax
# saves under False). The cpu rows carry the same measured value under both
# flags: the cpu estimator has no no_flash_attn parameter yet, so the flag is
# inert there — that inertness is exactly what gets pinned.
ESTIMATOR_FROZEN: dict[str, dict[bool, int]] = {
    "meta": {False: 65_536, True: 98_304},
    "cpu": {False: 98_304, True: 98_304},
}


def _profile_frozen_tuple(model_key: str, no_flash_attn: bool) -> tuple[int, int, int | None, int]:
    factory, schema = _PROFILE_CASES[model_key]
    breakdown = profile(
        ProfileConfig(
            model_factory=factory,
            batch_schema=schema,
            platform_overhead_bytes=0,
            no_flash_attn=no_flash_attn,
        )
    ).breakdown
    return (
        breakdown.activations_forward,
        breakdown.activations_backward,
        breakdown.backward_peak,
        breakdown.peak_estimate,
    )


def _meta_estimator_bytes(no_flash_attn: bool) -> int:
    model = _TinyMathSdpaModel().to("meta")
    inputs = torch.empty(2, 32, 64, device="meta")
    return estimate_saved_tensors_meta(model, inputs, no_flash_attn=no_flash_attn).bytes_used


def _cpu_estimator_bytes() -> int:
    torch.manual_seed(0)
    model = _TinyMathSdpaModel()
    inputs = torch.randn(2, 32, 64)
    return estimate_saved_tensors_cpu(model, inputs).bytes_used


# ---------------------------------------------------------------------------
# Profile-level characterization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("model_key", "no_flash_attn"), [(key, flag) for key in FROZEN for flag in (False, True)])
def test_profile_matches_frozen_constants(model_key: str, no_flash_attn: bool) -> None:
    assert _profile_frozen_tuple(model_key, no_flash_attn) == FROZEN[model_key][no_flash_attn]


# ---------------------------------------------------------------------------
# Estimator-level characterization (tiny MATH-forced attention model)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("no_flash_attn", [False, True])
def test_meta_estimator_matches_frozen_constants(no_flash_attn: bool) -> None:
    assert _meta_estimator_bytes(no_flash_attn) == ESTIMATOR_FROZEN["meta"][no_flash_attn]


@pytest.mark.parametrize("no_flash_attn", [False, True])
def test_cpu_estimator_matches_frozen_constants(no_flash_attn: bool) -> None:
    # Direct call, no no_flash_attn kwarg: the parameter does not exist on the
    # cpu estimator, so both frozen rows pin the identical measured value.
    assert _cpu_estimator_bytes() == ESTIMATOR_FROZEN["cpu"][no_flash_attn]
