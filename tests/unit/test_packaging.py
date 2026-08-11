"""Packaging and legal hygiene tests."""

from __future__ import annotations

import importlib.metadata

import vram_guard


def test_package_has_version() -> None:
    """Expose the installed package version."""
    expected = importlib.metadata.version("vram_guard")
    assert vram_guard.__version__ == expected
