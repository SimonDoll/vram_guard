"""Unit tests for :mod:`vram_guard.builder`."""

from __future__ import annotations

import sys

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


def test_build_model_with_dummy_config_path() -> None:
    # The fixture factory ignores config_path, so any string is fine.
    model = build_model(_VALID_FACTORY, config_path="/tmp/dummy.yaml")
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


def test_invalid_factory_path_no_colon_raises_value_error() -> None:
    with pytest.raises(ValueError, match="module:function"):
        build_model("no_colon_here")


def test_invalid_factory_path_empty_module_raises_value_error() -> None:
    with pytest.raises(ValueError, match="module:function"):
        build_model(":func_name")


def test_invalid_factory_path_empty_function_raises_value_error() -> None:
    with pytest.raises(ValueError, match="module:function"):
        build_model("module.name:")


def test_missing_module_raises_import_error() -> None:
    with pytest.raises(ImportError):
        build_model("nonexistent_module_xyz:factory")


def test_missing_function_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        build_model("tests._fixtures:does_not_exist")


def test_factory_returning_non_module_raises_value_error() -> None:
    path = f"{__name__}:_return_int"
    with pytest.raises(ValueError, match="expected torch.nn.Module"):
        build_model(path)


# ---------------------------------------------------------------------------
# Working-directory import (console-script compatibility)
# ---------------------------------------------------------------------------


def test_build_model_imports_factory_from_cwd(tmp_path, monkeypatch) -> None:
    """The console script does not put cwd on sys.path; build_model must make
    the project directory importable so --factory train.model:build_model
    resolves in a plain (non-installed) project checkout."""
    module_dir = tmp_path / "train"
    module_dir.mkdir()
    (module_dir / "model.py").write_text(
        "import torch.nn as nn\n"
        "\n"
        "class Tiny(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x\n"
        "\n"
        "def build_model():\n"
        "    return Tiny()\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    assert str(tmp_path) not in sys.path

    model = build_model("train.model:build_model")

    assert isinstance(model, nn.Module)
    assert str(tmp_path) not in sys.path, "cwd must be removed from sys.path after the call"
    sys.modules.pop("train.model", None)
    sys.modules.pop("train", None)
