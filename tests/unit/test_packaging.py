"""Packaging and legal hygiene tests."""

from __future__ import annotations

import importlib.metadata

import vram_guard


def test_package_has_version() -> None:
    """Expose the installed package version."""
    expected = importlib.metadata.version("vram_guard")
    assert vram_guard.__version__ == expected


def test_version_falls_back_in_source_tree(monkeypatch) -> None:
    original_version = vram_guard.importlib.metadata.version

    def boom(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(vram_guard.importlib.metadata, "version", boom)
    importlib.reload(vram_guard)
    assert vram_guard.__version__ == "0.0.0.dev0"

    # Restore the module state for the rest of the session.
    monkeypatch.setattr(vram_guard.importlib.metadata, "version", original_version)
    importlib.reload(vram_guard)
    assert vram_guard.__version__ == original_version("vram_guard")
