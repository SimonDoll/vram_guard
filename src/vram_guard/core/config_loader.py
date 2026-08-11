"""Structured YAML config loading for :class:`ProfileConfig`.

Uses OmegaConf to merge a typed dataclass default, a profiler YAML file, and
CLI overrides with strict key validation and Hydra-style interpolation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from vram_guard._types import ProfileConfig


def load_profile_config(path: str | Path | None, cli_overrides: dict[str, Any] | None = None) -> ProfileConfig:
    """Load a :class:`ProfileConfig` from a YAML file and CLI overrides.

    The precedence order is::

        CLI overrides > YAML file > dataclass defaults

    The YAML file may use Hydra-style ``${...}`` interpolations; they are
    resolved when the merged config is materialised into a
    :class:`ProfileConfig`.

    The special YAML key ``model_config`` is accepted as an alias for the
    dataclass field ``config_path`` and is forwarded to the model factory.

    Args:
        path: Path to the profiler YAML file, or ``None`` to build the config
            purely from defaults and CLI overrides.
        cli_overrides: Mapping of field names to values supplied by the CLI.
            ``None`` values must be filtered out by the caller.

    Returns:
        A resolved, frozen :class:`ProfileConfig`.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the YAML contains unknown keys, missing mandatory
            values, or otherwise cannot be merged into a
            :class:`ProfileConfig`.
    """
    cli_overrides = cli_overrides or {}
    base = OmegaConf.structured(ProfileConfig)

    configs: list[Any] = [base]

    if path is not None:
        yaml_cfg = OmegaConf.load(path)
        if not isinstance(yaml_cfg, DictConfig):
            raise ValueError(f"YAML config must be a mapping, got {type(yaml_cfg).__name__}")
        _rename_model_config(yaml_cfg)
        OmegaConf.set_struct(yaml_cfg, True)
        configs.append(yaml_cfg)

    if cli_overrides:
        override_cfg = OmegaConf.create(cli_overrides)
        OmegaConf.set_struct(override_cfg, True)
        configs.append(override_cfg)

    merged = OmegaConf.merge(*configs)
    config_obj = OmegaConf.to_object(merged)

    if not isinstance(config_obj, ProfileConfig):
        raise TypeError(f"Expected ProfileConfig, got {type(config_obj).__name__}")

    return config_obj


def _rename_model_config(cfg: DictConfig) -> None:
    """Move ``model_config`` to ``config_path`` so it maps to :class:`ProfileConfig`."""
    if "model_config" in cfg:
        cfg["config_path"] = cfg.model_config
        del cfg["model_config"]
