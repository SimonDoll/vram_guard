"""Self-contained, dependency-free DETR-style object detection model.

This module provides a DETR-like transformer detector built only from
``torch.nn`` primitives (no torchvision, no transformers). It is designed to
run on ``torch.device("meta")`` for vram_guard profiling: the forward pass
performs no real compute and no data-dependent shape branching, so it is safe
to execute with shape-only meta tensors.

The architecture mirrors DETR but replaces the torchvision ResNet50 backbone
with a small hand-written convolutional stem plus three residual stages, a
1x1 projection to the transformer hidden dimension, a sine/cosine positional
encoding, a standard ``nn.Transformer`` encoder-decoder, learned object
queries, and two prediction heads (class logits and normalized boxes).
"""

from __future__ import annotations

import torch
import torch.nn as nn

NUM_QUERIES = 100
NUM_CLASSES = 91
HIDDEN = 256


class _BasicBlock(nn.Module):
    """A two-convolution residual block with an optional stride-2 downsample.

    Each block applies ``Conv2d -> BatchNorm2d -> ReLU -> Conv2d ->
    BatchNorm2d``, adds the (optionally downsampled) input as a residual, and
    finishes with a ReLU. The first convolution uses *stride* to halve the
    spatial size when the block is the first of a stage.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        """Initialize the residual block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            stride: Stride of the first convolution (2 downsamples spatially).
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the residual block.

        Args:
            x: Input tensor of shape ``(B, in_channels, H, W)``.

        Returns:
            Output tensor of shape ``(B, out_channels, H', W')``.
        """
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return nn.functional.relu(out)


class _ConvBackbone(nn.Module):
    """A small convolutional stem plus three residual stages.

    The stem applies ``Conv2d(3, 64, 7, stride=2) -> BatchNorm2d -> ReLU ->
    MaxPool2d(3, stride=2)``, then three stages of two residual blocks each
    widen channels ``64 -> 128 -> 256 -> 512`` while halving the spatial size
    per stage. The total spatial reduction is 32x, ending at 512 channels.
    """

    def __init__(self) -> None:
        """Initialize the convolutional backbone."""
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = self._make_stage(64, 128, stride=2)
        self.stage2 = self._make_stage(128, 256, stride=2)
        self.stage3 = self._make_stage(256, 512, stride=2)

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
        """Build a stage of two residual blocks.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            stride: Stride of the first block (2 downsamples spatially).

        Returns:
            A sequential container of two :class:`_BasicBlock` modules.
        """
        return nn.Sequential(
            _BasicBlock(in_channels, out_channels, stride=stride),
            _BasicBlock(out_channels, out_channels, stride=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the backbone.

        Args:
            x: Input tensor of shape ``(B, 3, H, W)``.

        Returns:
            Feature map of shape ``(B, 512, H // 32, W // 32)``.
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x


class _PositionEmbeddingSine(nn.Module):
    """Sine/cosine positional embedding computed from the feature map shape.

    The embedding is derived purely from the spatial dimensions of the input
    feature map using ``torch.arange`` with tensor ``sin``/``cos``, so it
    performs no real compute and is safe on the meta device.
    """

    def __init__(self, num_pos_feats: int = HIDDEN // 2, temperature: float = 10000.0) -> None:
        """Initialize the positional embedding.

        Args:
            num_pos_feats: Number of positional features per spatial axis
                (half the hidden dimension).
            temperature: Denominator temperature for the sine/cosine scaling.
        """
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the positional embedding for a feature map.

        Args:
            x: Feature map of shape ``(B, C, H, W)``.

        Returns:
            Positional embedding of shape ``(B, 2 * num_pos_feats, H, W)``.
        """
        batch_size, _, h, w = x.shape
        y_embed = torch.arange(h, device=x.device, dtype=torch.float32)
        x_embed = torch.arange(w, device=x.device, dtype=torch.float32)
        dim_t = torch.arange(self.num_pos_feats, device=x.device, dtype=torch.float32)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_y = y_embed[:, None] / dim_t
        pos_x = x_embed[:, None] / dim_t
        pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2).flatten(1)
        pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
        pos = torch.cat(
            (pos_y[:, None, :].expand(h, w, -1), pos_x[None, :, :].expand(h, w, -1)),
            dim=2,
        )
        return pos.permute(2, 0, 1).unsqueeze(0).repeat(batch_size, 1, 1, 1).to(x.dtype)


class DetrStyleDetector(nn.Module):
    """A DETR-style transformer object detector.

    The model runs a convolutional backbone over the input image, projects the
    feature map to the transformer hidden dimension, adds a sine/cosine
    positional embedding, and feeds the flattened sequence through an
    ``nn.Transformer`` encoder-decoder driven by learned object queries. Two
    heads predict per-query class logits and normalized bounding boxes.
    """

    def __init__(self) -> None:
        """Initialize the detector with default DETR hyperparameters."""
        super().__init__()
        self.backbone = _ConvBackbone()
        self.input_proj = nn.Conv2d(512, HIDDEN, kernel_size=1)
        self.position_embedding = _PositionEmbeddingSine()
        self.transformer = nn.Transformer(
            d_model=HIDDEN,
            nhead=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            dim_feedforward=2048,
            batch_first=True,
        )
        self.query_embed = nn.Embedding(NUM_QUERIES, HIDDEN)
        self.class_embed = nn.Linear(HIDDEN, NUM_CLASSES + 1)
        self.bbox_embed = nn.Linear(HIDDEN, 4)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run a forward pass through the detector.

        Args:
            x: Input image tensor of shape ``(B, 3, H, W)``.

        Returns:
            A dict with ``pred_logits`` of shape ``(B, NUM_QUERIES,
            NUM_CLASSES + 1)`` and ``pred_boxes`` of shape ``(B, NUM_QUERIES,
            4)``.
        """
        batch_size = x.shape[0]
        features = self.backbone(x)
        features = self.input_proj(features)
        pos = self.position_embedding(features)

        _, _, h, w = features.shape
        src = features.flatten(2).permute(0, 2, 1)
        pos_flat = pos.flatten(2).permute(0, 2, 1)
        queries = self.query_embed.weight.unsqueeze(0).repeat(batch_size, 1, 1)

        memory = self.transformer.encoder(src + pos_flat)
        hs = self.transformer.decoder(queries, memory)

        pred_logits = self.class_embed(hs)
        pred_boxes = torch.sigmoid(self.bbox_embed(hs))
        return {"pred_logits": pred_logits, "pred_boxes": pred_boxes}


def build_model(config_path: str | None = None) -> DetrStyleDetector:
    """Build a :class:`DetrStyleDetector` for profiling.

    Args:
        config_path: Optional path to a model configuration file. Accepted for
            signature compatibility with the vram_guard factory contract but
            ignored.

    Returns:
        A configured :class:`DetrStyleDetector` instance.
    """
    del config_path  # unused
    return DetrStyleDetector()
