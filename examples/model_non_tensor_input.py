"""Labeled MLP model for the sample-input profiling example."""

from __future__ import annotations

import torch
import torch.nn as nn


class ModelNonTensorInput(nn.Module):
    """A tiny MLP that also accepts a non-tensor input (e.g., a text label)."""

    def __init__(self, input_dim: int = 10, hidden_dim: int = 32, num_classes: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, label: str | None = None) -> torch.Tensor:
        # label is a non-tensor input — used here for demo. It does not affect
        # the forward pass, but a real model might embed it or use it for
        # conditional logic.
        self._last_label = label
        return self.fc2(self.relu(self.fc1(x)))


def build_model_non_tensor_input() -> ModelNonTensorInput:
    """Factory function for the model builder."""
    return ModelNonTensorInput()
