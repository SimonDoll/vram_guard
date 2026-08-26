"""Meta-device-safe Vision Transformer (ViT) example model.

A self-contained, dependency-free reimplementation of the
google/vit-base-patch16-224 architecture using only ``torch.nn``. The model is
built on ``torch.device("meta")`` by the vram_guard profiler, so ``forward``
performs no real compute and makes no data-dependent shape decisions; only
shape introspection (``x.shape``) is used.
"""

from __future__ import annotations

import torch
import torch.nn as nn

HIDDEN = 768
NUM_BLOCKS = 12
NUM_HEADS = 12
MLP_DIM = 3072
PATCH = 16
NUM_CLASSES = 1000
IMAGE_SIZE = 224


class _MLP(nn.Module):
    """Position-wise feed-forward network used inside each encoder block."""

    def __init__(self, hidden: int = HIDDEN, mlp_dim: int = MLP_DIM) -> None:
        """Initialize the two-layer MLP with a GELU activation.

        Args:
            hidden: Input/output feature dimension.
            mlp_dim: Hidden dimension of the intermediate layer.
        """
        super().__init__()
        self.fc1 = nn.Linear(hidden, mlp_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP to the input tokens.

        Args:
            x: Token tensor of shape ``(B, N, hidden)``.

        Returns:
            Transformed token tensor of shape ``(B, N, hidden)``.
        """
        return self.fc2(self.act(self.fc1(x)))


class _EncoderBlock(nn.Module):
    """A single ViT transformer encoder block."""

    def __init__(self, hidden: int = HIDDEN, num_heads: int = NUM_HEADS, mlp_dim: int = MLP_DIM) -> None:
        """Initialize the self-attention and MLP sub-blocks with residual connections.

        Args:
            hidden: Token feature dimension.
            num_heads: Number of attention heads.
            mlp_dim: Hidden dimension of the MLP intermediate layer.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden)
        self.mlp = _MLP(hidden, mlp_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run self-attention and the MLP, each followed by a residual connection.

        Args:
            x: Token tensor of shape ``(B, N, hidden)``.

        Returns:
            Token tensor of shape ``(B, N, hidden)``.
        """
        normed = self.norm1(x)
        x = x + self.attn(normed, normed, normed, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class VitStyleClassifier(nn.Module):
    """A ViT-Base/16 image classifier built from pure ``torch.nn`` modules.

    Mirrors the google/vit-base-patch16-224 architecture: a convolutional
    patch embedding, a learned CLS token, learned positional embeddings, 12
    transformer encoder blocks, a final layer norm, and a linear head.
    """

    def __init__(
        self,
        hidden: int = HIDDEN,
        num_blocks: int = NUM_BLOCKS,
        num_heads: int = NUM_HEADS,
        mlp_dim: int = MLP_DIM,
        patch: int = PATCH,
        image_size: int = IMAGE_SIZE,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        """Initialize the ViT layers.

        Args:
            hidden: Token feature dimension.
            num_blocks: Number of transformer encoder blocks.
            num_heads: Number of attention heads per block.
            mlp_dim: Hidden dimension of the MLP intermediate layer.
            patch: Side length of each image patch.
            image_size: Side length of the square input image.
            num_classes: Number of output classes.
        """
        super().__init__()
        num_patches = (image_size // patch) ** 2
        self.patch_embed = nn.Conv2d(3, hidden, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, hidden))
        self.blocks = nn.ModuleList([_EncoderBlock(hidden, num_heads, mlp_dim) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify an image into logits.

        Args:
            x: Input image tensor of shape ``(B, 3, image_size, image_size)``.

        Returns:
            Logits tensor of shape ``(B, num_classes)``.
        """
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, hidden)
        tokens = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), tokens], dim=1)
        tokens = tokens + self.pos_embed
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return self.head(tokens[:, 0])


def build_model(config_path: str | None = None) -> VitStyleClassifier:
    """Build a ViT-style classifier for vram_guard profiling.

    Args:
        config_path: Optional path to a model configuration file. This example
            model has no configurable hyperparameters, so the argument is
            accepted for the vram_guard factory contract and ignored.

    Returns:
        A configured VitStyleClassifier instance.
    """
    del config_path  # unused; kept for the vram_guard factory contract
    return VitStyleClassifier()
