"""Tests for device-context helpers (torch version guard + meta assertion)."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn as nn

import vram_guard.core.devices as devices
from vram_guard.core.devices import (
    _torch_version_tuple,
    ensure_model_on_meta,
    init_meta_weights,
)


def test_torch_version_tuple_parses_release() -> None:
    assert _torch_version_tuple() >= (2, 0)


def test_version_guard_raises_on_old_torch(monkeypatch) -> None:
    monkeypatch.setattr(torch, "__version__", "1.13.1+cu117")
    with pytest.raises(RuntimeError, match="requires PyTorch >= 2.0"):
        devices._check_torch_version()


def test_version_guard_passes_on_2_0(monkeypatch) -> None:
    monkeypatch.setattr(torch, "__version__", "2.0.0")
    devices._check_torch_version()  # should not raise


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
