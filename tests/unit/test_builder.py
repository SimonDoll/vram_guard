"""Unit tests for :mod:`vram_guard.builder`."""

from __future__ import annotations

import pytest
import torch.nn as nn

from vram_guard.builder import build_model
from vram_guard.core.devices import init_meta_weights

# ---------------------------------------------------------------------------
# Helper used by the non-Module return test
# ---------------------------------------------------------------------------

_VALID_FACTORY = "tests._fixtures:build_simple_model"
_VALID_FACTORY_CONV = "tests._fixtures:build_conv_model"


def _return_int(config_path: str | None = None) -> int:
    """Return a plain int — used to exercise the non-Module guard."""
    del config_path
    return 42


def _build_model_without_config() -> nn.Module:
    """Plug-and-play factory that does not accept config_path."""
    return nn.Linear(10, 1)


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------


def test_build_model_returns_sequential() -> None:
    model = build_model(_VALID_FACTORY)
    assert isinstance(model, nn.Module)
    assert isinstance(model, nn.Sequential)


def test_build_model_with_config_path_none() -> None:
    model = build_model(_VALID_FACTORY, config_path=None)
    assert isinstance(model, nn.Sequential)


def test_build_model_conv_factory() -> None:
    model = build_model(_VALID_FACTORY_CONV)
    assert isinstance(model, nn.Sequential)


def test_build_model_factory_without_config_path() -> None:
    """Factories without a config_path parameter should be callable directly."""
    model = build_model(f"{__name__}:_build_model_without_config")
    assert isinstance(model, nn.Linear)


def test_build_model_factory_without_config_path_and_no_config() -> None:
    """Passing config_path to a factory that does not accept it is an error."""
    with pytest.raises(ValueError, match="config_path"):
        build_model(f"{__name__}:_build_model_without_config", config_path="/tmp/dummy.yaml")


# ---------------------------------------------------------------------------
# Device tests (meta vs cpu)
# ---------------------------------------------------------------------------


def test_build_model_inside_init_meta_weights_is_meta() -> None:
    with init_meta_weights():
        model = build_model(_VALID_FACTORY)

    params = list(model.parameters())
    assert len(params) > 0, "Expected at least one parameter"
    for p in params:
        assert p.device.type == "meta", f"Expected meta device, got {p.device}"


def test_build_model_outside_init_meta_weights_is_cpu() -> None:
    model = build_model(_VALID_FACTORY)

    params = list(model.parameters())
    assert len(params) > 0
    for p in params:
        assert p.device.type == "cpu", f"Expected cpu device, got {p.device}"


# ---------------------------------------------------------------------------
# Error-path tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_spec", ["no_colon_here", ":func_name", "module.name:"])
def test_invalid_factory_path_format_raises_value_error(bad_spec: str) -> None:
    with pytest.raises(ValueError, match="module:function"):
        build_model(bad_spec)


def test_missing_module_raises_value_error_with_install_hint() -> None:
    with pytest.raises(ValueError, match="vram_guard\\[cpu\\]"):
        build_model("nonexistent_module_xyz:factory")


def test_missing_dotted_module_raises_value_error_with_install_hint() -> None:
    with pytest.raises(ValueError, match="vram_guard\\[cpu\\]"):
        build_model("nonexistent_pkg_xyz.submod:factory")


def test_missing_function_raises_value_error_with_install_hint() -> None:
    with pytest.raises(ValueError, match="has no attribute 'does_not_exist'"):
        build_model("tests._fixtures:does_not_exist")


def test_factory_module_internal_import_error_propagates(tmp_path, monkeypatch) -> None:
    # A factory module whose BODY imports a missing package must surface the
    # original ImportError, not a masked ValueError with the PyTorch hint.
    mod_dir = tmp_path / "mod"
    mod_dir.mkdir()
    (mod_dir / "broken_factory.py").write_text("import totally_missing_pkg_xyz\n\ndef factory():\n    return None\n")
    monkeypatch.syspath_prepend(str(mod_dir))
    with pytest.raises(ImportError, match="totally_missing_pkg_xyz"):
        build_model("broken_factory:factory")


def test_packaged_factory_module_internal_import_error_propagates(tmp_path, monkeypatch) -> None:
    pkg_dir = tmp_path / "broken_pkg_xyz"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    (pkg_dir / "submod.py").write_text("import totally_missing_dep_xyz\n\ndef factory():\n    return None\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ImportError, match="totally_missing_dep_xyz"):
        build_model("broken_pkg_xyz.submod:factory")


def test_factory_returning_non_module_raises_value_error() -> None:
    path = f"{__name__}:_return_int"
    with pytest.raises(ValueError, match="expected torch.nn.Module"):
        build_model(path)
