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
