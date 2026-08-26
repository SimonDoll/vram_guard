"""Labeled MLP model for the sample-input profiling example."""

from __future__ import annotations

import torch
import torch.nn as nn


class ModelNonTensorInput(nn.Module):
    """A tiny MLP that also accepts a non-tensor input (e.g., a text label)."""

    def __init__(self, input_dim: int = 10, hidden_dim: int = 32, num_classes: int = 4):
        """Initialize the MLP layers.

        Args:
            input_dim: Size of the input features.
            hidden_dim: Size of the hidden layer.
            num_classes: Number of output classes.
        """
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, label: str | None = None) -> torch.Tensor:
        """Run a forward pass, optionally recording a non-tensor label.

        Args:
            x: Input tensor.
            label: Optional text label; recorded for the demo but does not
                affect the forward pass.

        Returns:
            Output tensor.
        """
        # label is a non-tensor input — used here for demo. It does not affect
        # the forward pass, but a real model might embed it or use it for
        # conditional logic.
        self._last_label = label
        return self.fc2(self.relu(self.fc1(x)))


def build_model_non_tensor_input() -> ModelNonTensorInput:
    """Build a ModelNonTensorInput model for profiling.

    Returns:
        A configured ModelNonTensorInput instance.
    """
    return ModelNonTensorInput()
