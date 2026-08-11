"""Packaging and legal hygiene tests."""

from __future__ import annotations

import importlib.metadata
import zipfile
from pathlib import Path

import vram_guard


def test_package_has_version() -> None:
    """Expose the installed package version."""
    expected = importlib.metadata.version("vram_guard")
    assert vram_guard.__version__ == expected


def test_py_typed_in_wheel(tmp_path: Path) -> None:
    """py.typed marker ships in the built wheel."""
    import subprocess

    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(wheelhouse)],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
    )
    wheels = list(wheelhouse.glob("*.whl"))
    assert wheels, "expected at least one built wheel"

    marker = "vram_guard/py.typed"
    with zipfile.ZipFile(wheels[0]) as whl:
        names = whl.namelist()
    assert marker in names, f"{marker} not found in wheel: {names}"


def test_no_dead_dependencies() -> None:
    """numpy and hydra-core are not direct runtime dependencies."""
    requires = importlib.metadata.requires("vram_guard") or []
    direct = {req.split(";")[0].strip() for req in requires if "extra ==" not in req}
    extras = {req.split(";")[0].strip() for req in requires if "extra ==" in req}

    assert not any(req.startswith("numpy") for req in direct), "numpy is a direct dependency"
    assert not any(req.startswith("hydra-core") for req in direct), "hydra-core is a direct dependency"
    assert any(req.startswith("hydra-core") for req in extras), "hydra-core missing from [hydra] extra"
