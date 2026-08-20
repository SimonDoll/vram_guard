"""Tests for device-context helpers (torch version guard + meta assertion)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import vram_guard.core.devices as devices
from vram_guard.core.devices import (
    _torch_version_tuple,
    assert_model_on_meta,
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


def test_assert_model_on_meta_passes_for_meta_model() -> None:
    with init_meta_weights():
        model = nn.Linear(4, 4)
    assert_model_on_meta(model)  # should not raise


def test_assert_model_on_meta_raises_for_non_meta() -> None:
    model = nn.Linear(4, 4)  # built on the default (non-meta) device
    with pytest.raises(RuntimeError, match="non-meta parameters/buffers"):
        assert_model_on_meta(model)
