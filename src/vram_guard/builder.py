"""Model builder utilities.

Dynamically imports a user-provided factory function and calls it to
produce a :class:`torch.nn.Module`.

Factories are plug-and-play: the builder inspects the signature and only
passes *config_path* when the factory accepts a parameter named
``config_path``.  A factory can therefore be as simple as::

    def build_model() -> nn.Module:
        ...

or opt-in to config loading with::

    def build_model(config_path: str | None = None) -> nn.Module:
        ...

The builder is device-agnostic — it does not force meta-device
instantiation.  Use :func:`vram_guard.core.devices.init_meta_weights` as a
context manager when you need to profile without allocating real memory.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

import torch.nn as nn


def build_model(factory_path: str, config_path: str | Path | None = None) -> nn.Module:
    """Dynamically import a factory function and build a model.

    *factory_path* must be a colon-separated string of the form
    ``"module.submodule:function_name"``.  The module is imported via
    :func:`importlib.import_module` and the function is looked up with
    :func:`getattr`.

    The factory is called with no arguments by default.  If *config_path*
    is provided, it is passed as a keyword argument only when the factory
    declares a ``config_path`` parameter.  The function *must* return a
    :class:`torch.nn.Module`; otherwise :exc:`ValueError` is raised.

    :param factory_path: Fully-qualified factory reference, e.g.
        ``"tests._fixtures:build_simple_model"``.
    :param config_path: Optional path to a config file (YAML / JSON) that
        the factory function knows how to parse.
    :returns: The constructed :class:`torch.nn.Module`.
    :raises ValueError: If *config_path* is provided but the factory does
        not accept a ``config_path`` argument, if the module or function named
        in *factory_path* cannot be imported/resolved (e.g. when PyTorch is
        missing), or if the factory does not return a
        :class:`torch.nn.Module` instance.
    """
    module_name, _, func_name = factory_path.rpartition(":")
    if not module_name or not func_name:
        raise ValueError(f"factory_path must be 'module:function', got {factory_path!r}")

    try:
        module = importlib.import_module(module_name)
        factory_func = getattr(module, func_name)
    except (ImportError, AttributeError) as exc:
        message = (
            f"Failed to resolve factory '{factory_path}': {exc}. "
            "If PyTorch is not installed, install it with: "
            "uv pip install 'vram_guard[cpu]' (or gpu_nvidia / gpu_amd)."
        )
        raise ValueError(message) from exc

    model = _call_factory(factory_func, config_path)

    if not isinstance(model, nn.Module):
        raise ValueError(f"Factory {factory_path!r} returned {type(model).__name__}, expected torch.nn.Module")

    return model


def _call_factory(factory_func: Any, config_path: str | Path | None = None) -> Any:
    sig = inspect.signature(factory_func)
    accepts_config = "config_path" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    if config_path is not None and not accepts_config:
        raise ValueError("config_path was provided but the factory does not accept a 'config_path' argument")

    if accepts_config:
        return factory_func(config_path=str(Path(config_path)) if config_path is not None else None)
    return factory_func()
