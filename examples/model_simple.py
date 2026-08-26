"""Tiny MLP model for the simple profiling example."""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyMLP(nn.Module):
    """A tiny two-layer perceptron for demonstration."""

    def __init__(self, input_dim: int = 10, hidden_dim: int = 32, output_dim: int = 4):
        """Initialize the MLP layers.

        Args:
            input_dim: Size of the input features.
            hidden_dim: Size of the hidden layer.
            output_dim: Size of the output features.
        """
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass through the network.

        Args:
            x: Input tensor.

        Returns:
            Output tensor.
        """
        return self.fc2(self.relu(self.fc1(x)))


def build_tiny_mlp() -> TinyMLP:
    """Build a TinyMLP model for profiling.

    Returns:
        A configured TinyMLP instance.
    """
    return TinyMLP()
