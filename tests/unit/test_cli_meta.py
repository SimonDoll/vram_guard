"""Tests for CLI meta-device error detection."""

from __future__ import annotations

import pytest

from vram_guard.cli import _is_meta_device_error


@pytest.mark.parametrize(
    "message",
    [
        "Cannot copy out of meta tensor; no data!",
        "copy out of meta tensor",
        "calling .item() on a meta tensor is not supported",
        "some error mentioning the meta device",
        "tensor is on meta and cannot be materialized",
    ],
)
def test_is_meta_device_error_detects(message: str) -> None:
    assert _is_meta_device_error(RuntimeError(message))


def test_is_meta_device_error_ignores_unrelated() -> None:
    assert not _is_meta_device_error(RuntimeError("shape mismatch: expected 3 got 4"))
