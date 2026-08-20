"""Tests for device-context helpers (meta-device relocation)."""

from __future__ import annotations

import warnings

import pytest
import torch.nn as nn

from vram_guard.core.devices import (
    ensure_model_on_meta,
    init_meta_weights,
)


def test_ensure_model_on_meta_noop_for_meta_model() -> None:
    with init_meta_weights():
        model = nn.Linear(4, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ensure_model_on_meta(model)  # must not warn or raise
    assert all(t.device.type == "meta" for t in _tensors(model))


def test_ensure_model_on_meta_moves_non_meta_and_warns() -> None:
    model = nn.Linear(4, 4)  # built on the default (non-meta) device
    with pytest.warns(UserWarning, match="non-meta parameters/buffers"):
        ensure_model_on_meta(model)
    assert all(t.device.type == "meta" for t in _tensors(model))


def _tensors(model: nn.Module):
    yield from model.parameters()
    yield from model.buffers()
