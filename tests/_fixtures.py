"""Shared test fixtures for the vram_guard test suite.

Pure-PyTorch model factory functions matching the canonical builder signature::

    def factory(config_path: str | None = None) -> nn.Module:
        ...

These factories are used by unit tests (builder), integration tests, and CLI
tests.  No test logic lives in this module.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


class _TupleOutputModel(nn.Module):
    """A tiny module whose forward returns a tuple of two tensors."""

    def __init__(self) -> None:
        super().__init__()
        self.head_a = nn.Linear(10, 3)
        self.head_b = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head_a(x), self.head_b(x)


def build_simple_model(config_path: str | None = None) -> nn.Module:
    """Return a small ``nn.Sequential`` (Linear -> ReLU -> Linear).

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 1),
    )


def build_gpu_headroom_model(config_path: str | None = None) -> nn.Module:
    """Return a realistically sized MLP for GPU-vs-estimate headroom tests.

    The tiny :func:`build_simple_model` (964 B of parameters) is dwarfed on
    ROCm by the caching-allocator and kernel-workspace fixed overhead
    (~190 MB), so its measured peak cannot be compared against the estimate.
    This model (estimate ~1.4 GB) dominates that overhead and the measured /
    estimate ratio converges to ~1.1.

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return nn.Sequential(
        nn.Linear(512, 8192),
        nn.ReLU(),
        nn.Linear(8192, 8192),
        nn.ReLU(),
        nn.Linear(8192, 10),
    )


def build_conv_model(config_path: str | None = None) -> nn.Module:
    """Return a small CNN (Conv2d -> ReLU -> Flatten -> Linear).

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return nn.Sequential(
        nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(8 * 8 * 8, 10),
    )


def build_tuple_output_model(config_path: str | None = None) -> nn.Module:
    """Return a module whose forward returns a tuple of two tensors.

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return _TupleOutputModel()


class _DictOutputModel(nn.Module):
    """A tiny module whose forward returns a dict of tensors."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(10, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.head(x)}


def build_dict_output_model(config_path: str | None = None) -> nn.Module:
    """Return a module whose forward returns a dict of tensors.

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return _DictOutputModel()


class _DictInputModel(nn.Module):
    """A tiny module whose forward takes named tensor kwargs (HF-style)."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(10, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = input_ids.float() * attention_mask
        return self.head(x)


def build_dict_input_model(config_path: str | None = None) -> nn.Module:
    """Return a module whose forward accepts named tensor kwargs.

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return _DictInputModel()


class _CheckpointedModel(nn.Module):
    """A tiny model with one checkpointed block."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.block = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 20),
        )
        self.head = nn.Linear(20, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        checkpointed = torch.utils.checkpoint.checkpoint(self.block, x, use_reentrant=False)
        assert isinstance(checkpointed, torch.Tensor), "checkpointed block must return a tensor"
        x = checkpointed
        return self.head(x)


def build_checkpointed_model(config_path: str | None = None) -> nn.Module:
    """Return a small model with a gradient-checkpointed block.

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return _CheckpointedModel()


# ------------------------------------------------------------------
#  Residual block — skip connection topology
# ------------------------------------------------------------------


class _ResidualBlock(nn.Module):
    """Residual block: ``x + Linear2(ReLU(Linear1(x)))``.

    The input ``x`` feeds both the MLP path and the skip connection.
    This exercises graph-managed refcounting: ``linear1`` output is
    consumed by ``relu`` (1 consumer), ``relu`` output by ``linear2``
    (1 consumer), and ``linear2`` output by the ``add`` call_function
    (0 call_module consumers).
    """

    def __init__(self) -> None:
        super().__init__()
        self.linear1 = nn.Linear(10, 20)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(20, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear2(self.relu(self.linear1(x)))


def build_residual_model(config_path: str | None = None) -> nn.Module:
    """Return a residual block with a skip connection.

    The skip connection adds the input directly to the output of a
    two-layer MLP.  The *config_path* argument is accepted for signature
    compatibility with :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return _ResidualBlock()


# ------------------------------------------------------------------
#  Multi-head attention — ViT-like fan-out topology
# ------------------------------------------------------------------


class _MultiHeadAttentionModel(nn.Module):
    """Small ViT-like model with multi-head self-attention.

    The embedding output feeds three projection heads (``q_proj``,
    ``k_proj``, ``v_proj``), creating a fan-out of 3 consumers.  This
    exercises graph-managed refcounting: the embedding tensor stays alive
    through all three consumers before being freed.

    Expects a 3D input ``(batch, seq_len, features)``; the attention
    computation splits the projections into ``num_heads`` heads of
    ``head_dim`` features each.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(16, 16)
        self.q_proj = nn.Linear(16, 16)
        self.k_proj = nn.Linear(16, 16)
        self.v_proj = nn.Linear(16, 16)
        self.out_proj = nn.Linear(16, 16)
        self.num_heads = 4
        self.head_dim = 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Split into num_heads heads and run scaled dot-product attention.
        # Shape-unpacking q.shape exercises metadata introspection: the
        # consumer graph must not count it as a consumer of q_proj.
        b, s, _ = q.shape
        q = q.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        weights = torch.softmax(scores, dim=-1)
        attn = torch.matmul(weights, v).transpose(1, 2).reshape(b * s, -1)
        return self.out_proj(attn)


def build_multi_head_attention_model(config_path: str | None = None) -> nn.Module:
    """Return a small ViT-like model with multi-head self-attention.

    Uses explicit Q/K/V projections and manual scaled dot-product attention
    over ``num_heads=4`` heads.  Expects a 3D input ``(batch, seq_len,
    features)``.  The *config_path* argument is accepted for signature
    compatibility with :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return _MultiHeadAttentionModel()


# ------------------------------------------------------------------
#  Non-uniform layers — backward peak simulation
# ------------------------------------------------------------------


def build_nonuniform_model(config_path: str | None = None) -> nn.Module:
    """Return a four-layer MLP with deliberately non-uniform layer sizes.

    ``Linear(10, 64) -> Linear(64, 64) -> Linear(64, 1024) ->
    Linear(1024, 10)``.  Layer 2 expands to 1024 features, so on a ``(2, 10)``
    input its output activation (``2 * 1024 * 4 = 8192`` B) is 16x larger than
    layers 0/1 (``2 * 64 * 4 = 512`` B each) and 102x larger than layer 3
    (``2 * 10 * 4 = 80`` B).  The backward-pass simulation must therefore
    report a peak above the uniform approximation ``(A + G) // 2``.

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return nn.Sequential(
        nn.Linear(10, 64),
        nn.Linear(64, 64),
        nn.Linear(64, 1024),
        nn.Linear(1024, 10),
    )


# ------------------------------------------------------------------
#  Tuple-output leaf module — per-output-position consumer counting
# ------------------------------------------------------------------


class _TupleLeafProj(nn.Module):
    """Leaf module returning ``(h, h * 2)``; opts into per-position counting.

    Setting ``_vram_guard_tuple_outputs`` makes the FX tracer keep this module
    as a single ``call_module`` node instead of tracing through it, so the
    consumer graph can count each tuple element's consumers separately instead
    of applying one per-module count to every output.
    """

    _vram_guard_tuple_outputs = 2

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(10, 20))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.matmul(x, self.weight)
        return h, h * 2


class _MultiOutputConsumerModel(nn.Module):
    """Consumes tuple element ``a`` twice and element ``b`` once."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = _TupleLeafProj()
        self.a1 = nn.Linear(20, 5)
        self.a2 = nn.Linear(20, 5)
        self.b1 = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a, b = self.proj(x)
        return self.a1(a), self.a2(a), self.b1(b)


def build_multi_output_model(config_path: str | None = None) -> nn.Module:
    """Return a model whose tuple-output leaf is consumed asymmetrically.

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return _MultiOutputConsumerModel()


# ------------------------------------------------------------------
#  SDPA attention — kernel-aware saved-tensor accounting
# ------------------------------------------------------------------


class _SdpaAttentionModel(nn.Module):
    """One projection to stacked q/k/v, then a single SDPA call.

    Fixture dims B=2, H=2, N=8, D=16 (fp32): the attention matrix
    [2,2,8,8] is 256 elements = 1024 B — a unique byte value against the
    2048-B q/k/v views and the 6144-B qkv projection output, so any
    recompute-vs-saved delta of exactly 1024 B identifies the matrix.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 96)  # stacked q,k,v: B*N*H*D*3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Bn, Nn, _ = x.shape
        qkv = self.proj(x)  # (2,8,96) = 6144 B
        q, k, v = qkv.chunk(3, dim=-1)  # views of the qkv storage
        q = q.view(Bn, Nn, 2, 16).transpose(1, 2)  # (2,2,8,16) views
        k = k.view(Bn, Nn, 2, 16).transpose(1, 2)
        v = v.view(Bn, Nn, 2, 16).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v)  # (2,2,8,16) = 2048 B


def build_sdpa_attention_model(config_path: str | None = None) -> nn.Module:
    """Return a model whose forward calls ``F.scaled_dot_product_attention``.

    Expects a ``(2, 8, 16)`` fp32 input. The [B,H,N,N] attention matrix is
    modeled as recomputed by default (flash/mem-efficient kernel assumption)
    and counted as saved under ``no_flash_attn=True`` — a 1024-B delta.

    The *config_path* argument is accepted for signature compatibility with
    :func:`vram_guard.builder.build_model` but is ignored.
    """
    del config_path  # unused
    return _SdpaAttentionModel()
