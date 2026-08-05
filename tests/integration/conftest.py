"""Shared fixtures for integration tests."""

from __future__ import annotations

import pytest

from vram_guard._types import BatchSchema, ProfileConfig


@pytest.fixture
def simple_model_batch_schema() -> BatchSchema:
    """Batch schema for ``build_simple_model`` (Linear(10,20) -> ReLU -> Linear(20,1))."""
    return {"shape": [2, 10], "dtype": "torch.float32"}


@pytest.fixture
def tuple_output_model_batch_schema() -> BatchSchema:
    """Batch schema for ``build_tuple_output_model`` (takes a single (B, 10) tensor)."""
    return {"shape": [4, 10], "dtype": "torch.float32"}


@pytest.fixture
def simple_profile_config(simple_model_batch_schema: BatchSchema) -> ProfileConfig:
    """A ready-to-use ``ProfileConfig`` for the simple MLP model."""
    return ProfileConfig(
        model_factory="tests._fixtures:build_simple_model",
        batch_schema=simple_model_batch_schema,
        optimizer="adamw",
        output_format="markdown",
    )
