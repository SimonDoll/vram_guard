"""CLI interface for vram_guard using Click.

The two commands (``profile`` and ``calibrate``) are intentionally parallel:
each carries its own declarative option set, so the file grows by option data
rather than logic. SIZE_OK — the option declarations are data tables and the
file is the command registry; the GPU measurement core lives in
:mod:`vram_guard.calibrate`, which is lazily imported so CPU-only installs
never touch ``torch.cuda`` at import time.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import click
from omegaconf.errors import OmegaConfBaseException

from vram_guard.capture import create_batch_schema, load_batch_schema
from vram_guard.core.config import VALID_BACKWARD_MODES, validate_output_format
from vram_guard.core.config_loader import load_profile_config
from vram_guard.core.distributed import SUPPORTED_DISTRIBUTED_STRATEGIES, DistributedStrategy
from vram_guard.core.optimizers import SUPPORTED_OPTIMIZERS, Optimizer, parse_optimizer
from vram_guard.core.profiler import profile


@click.group()
def cli() -> None:
    """PyTorch VRAM profiler — estimate training memory on CPU via meta device."""


@cli.command("profile")
@click.option(
    "--factory",
    required=False,
    metavar="MODULE:ATTR",
    help="Factory path to instantiate the model (e.g., 'mymod:build_model'). Required without --profile-config.",
)
@click.option(
    "--profile-config",
    default=None,
    metavar="PATH",
    help="Path to a profiler YAML config file.",
)
@click.option(
    "--model-config",
    default=None,
    metavar="PATH",
    help="Optional model config file passed to the factory.",
)
@click.option(
    "--mode",
    default=None,
    type=click.Choice(["schema", "sample"]),
    metavar="MODE",
    help="Input mode: 'schema' (JSON batch schema) or 'sample' (pickled input).",
)
@click.option(
    "--input",
    "input_path",
    default=None,
    metavar="PATH",
    help="Path to the input file for the selected mode.",
)
@click.option(
    "--shape",
    default=None,
    metavar="SHAPE",
    help="Input tensor shape as comma-separated integers (e.g., '4,512' or '2,10'); "
    "overrides the config file's batch schema when --profile-config is given.",
)
@click.option(
    "--input-dtype",
    default="float32",
    metavar="DTYPE",
    help="Input tensor dtype for --shape (default: 'float32').",
)
@click.option(
    "--optimizer",
    default=None,
    type=click.Choice(SUPPORTED_OPTIMIZERS, case_sensitive=False),
    metavar="NAME",
    help="Optimizer name (default: 'adamw').",
)
@click.option(
    "--mixed-precision",
    default=None,
    type=click.Choice(["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"]),
    metavar="DTYPE",
    help="Mixed-precision dtype: bf16/bfloat16, fp16/float16, or fp32/float32.",
)
@click.option(
    "--master-weights",
    is_flag=True,
    default=None,
    help="Store parameters at the mixed-precision dtype with an fp32 master copy (requires --mixed-precision).",
)
@click.option(
    "--distributed-strategy",
    default=None,
    type=click.Choice(SUPPORTED_DISTRIBUTED_STRATEGIES, case_sensitive=False),
    metavar="STRATEGY",
    help="Distributed strategy: deepspeed_zero_1/2/3, fsdp_full_shard, fsdp_shard_grad_op.",
)
@click.option(
    "--world-size",
    default=None,
    type=int,
    metavar="N",
    help="Number of data-parallel ranks (default: 1).",
)
@click.option(
    "--gradient-checkpointing",
    is_flag=True,
    default=None,
    help="Simulate gradient checkpointing (drop checkpointed segment outputs from activation peak).",
)
@click.option(
    "--backward-mode",
    default=None,
    type=click.Choice(VALID_BACKWARD_MODES, case_sensitive=False),
    metavar="MODE",
    help="Backward saved-tensor estimation: 'meta' (default, heuristic) or 'cpu' (real forward+backward).",
)
@click.option(
    "--format",
    "output_format",
    default=None,
    type=click.Choice(["markdown", "json"]),
    metavar="FMT",
    help="Output format: 'markdown' or 'json' (default: 'markdown').",
)
@click.option(
    "--output",
    default=None,
    metavar="PATH",
    help="Write output to PATH instead of stdout.",
)
def profile_command(
    factory: str | None,
    profile_config: str | None,
    model_config: str | None,
    mode: str | None,
    input_path: str | None,
    shape: str | None,
    input_dtype: str,
    optimizer: str | None,
    mixed_precision: str | None,
    master_weights: bool | None,
    distributed_strategy: str | None,
    world_size: int | None,
    gradient_checkpointing: bool | None,
    backward_mode: str | None,
    output_format: str | None,
    output: str | None,
) -> None:
    """Profile a model's VRAM usage for a given batch configuration."""
    if profile_config is None and factory is None:
        click.echo("Error: --factory is required when --profile-config is not provided.", err=True)
        raise click.exceptions.Exit(1)

    batch_schema = None
    if shape is not None and input_path is None:
        try:
            parsed_shape = [int(dim.strip()) for dim in shape.split(",")]
            batch_schema = create_batch_schema(shape=parsed_shape, dtype=input_dtype)
        except Exception as exc:
            click.echo(f"Error: Invalid --shape '{shape}': {exc}", err=True)
            raise click.exceptions.Exit(1)

    elif profile_config is None and input_path is None:
        click.echo("Error: Provide --input PATH or --shape SHAPE when --profile-config is omitted.", err=True)
        raise click.exceptions.Exit(1)

    cli_overrides: dict[str, Any] = {
        key: value
        for key, value in {
            "model_factory": factory,
            "batch_schema": batch_schema,
            "config_path": model_config,
            "input_mode": mode,
            "input_path": input_path,
            "optimizer": optimizer.value if isinstance(optimizer, Optimizer) else optimizer,
            "mixed_precision": mixed_precision,
            "master_weights": master_weights,
            "distributed_strategy": distributed_strategy.value
            if isinstance(distributed_strategy, DistributedStrategy)
            else distributed_strategy,
            "world_size": world_size,
            "gradient_checkpointing": gradient_checkpointing,
            "backward_mode": backward_mode,
            "output_format": output_format,
        }.items()
        if value is not None
    }

    try:
        config_obj = load_profile_config(profile_config, cli_overrides)
    except FileNotFoundError as exc:
        click.echo(f"Error: config file not found: {exc}", err=True)
        raise click.exceptions.Exit(1)
    except (ValueError, OmegaConfBaseException) as exc:
        click.echo(f"Error loading config: {exc}", err=True)
        raise click.exceptions.Exit(1)

    if config_obj.input_mode == "schema" and config_obj.batch_schema is None and config_obj.input_path:
        try:
            config_obj = replace(config_obj, batch_schema=load_batch_schema(config_obj.input_path))
        except FileNotFoundError:
            click.echo(f"Error: schema file not found: {config_obj.input_path}", err=True)
            raise click.exceptions.Exit(1)
        except Exception as exc:  # noqa: BLE001
            message = f"Error loading schema file from '{config_obj.input_path}': {exc}"
            if Path(config_obj.input_path).read_bytes()[:2].startswith(b"\x80"):
                message += " If this is a pickled sample input, use --mode sample."
            click.echo(message, err=True)
            raise click.exceptions.Exit(1)

    try:
        fmt = validate_output_format(config_obj.output_format)
        parsed_optimizer = parse_optimizer(config_obj.optimizer).value
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        raise click.exceptions.Exit(1)

    config_obj = replace(config_obj, output_format=fmt, optimizer=parsed_optimizer)

    try:
        report = profile(config_obj)
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Error during profiling: {exc}", err=True)
        raise click.exceptions.Exit(1)

    formatted = report.formatted_output or ""

    if output:
        try:
            Path(output).write_text(formatted, encoding="utf-8")
        except OSError as exc:
            click.echo(f"Error writing to '{output}': {exc}", err=True)
            raise click.exceptions.Exit(1)
    else:
        click.echo(formatted)


@cli.command("calibrate")
@click.option(
    "--factory",
    required=False,
    metavar="MODULE:ATTR",
    help="Factory path to instantiate the model (e.g., 'mymod:build_model'). Required without --profile-config.",
)
@click.option(
    "--profile-config",
    default=None,
    metavar="PATH",
    help="Path to a profiler YAML config file.",
)
@click.option(
    "--model-config",
    default=None,
    metavar="PATH",
    help="Optional model config file passed to the factory.",
)
@click.option(
    "--mode",
    default=None,
    type=click.Choice(["schema", "sample"]),
    metavar="MODE",
    help="Input mode: 'schema' (JSON batch schema) or 'sample' (pickled input).",
)
@click.option(
    "--input",
    "input_path",
    default=None,
    metavar="PATH",
    help="Path to the input file for the selected mode.",
)
@click.option(
    "--shape",
    default=None,
    metavar="SHAPE",
    help="Input tensor shape as comma-separated integers (e.g., '4,512' or '2,10'); "
    "overrides the config file's batch schema when --profile-config is given.",
)
@click.option(
    "--input-dtype",
    default="float32",
    metavar="DTYPE",
    help="Input tensor dtype for --shape (default: 'float32').",
)
@click.option(
    "--optimizer",
    default=None,
    type=click.Choice(SUPPORTED_OPTIMIZERS, case_sensitive=False),
    metavar="NAME",
    help="Optimizer name (default: 'adamw').",
)
@click.option(
    "--per-layer",
    is_flag=True,
    default=None,
    help="Include the analytical per-layer activation breakdown in the estimated report.",
)
@click.option(
    "--output",
    default=None,
    metavar="PATH",
    help="Write the JSON diff report to PATH instead of stdout.",
)
def calibrate_command(
    factory: str | None,
    profile_config: str | None,
    model_config: str | None,
    mode: str | None,
    input_path: str | None,
    shape: str | None,
    input_dtype: str,
    optimizer: str | None,
    per_layer: bool | None,
    output: str | None,
) -> None:
    """Calibrate VRAM estimates against a real CUDA/ROCm GPU."""
    if profile_config is None and factory is None:
        click.echo("Error: --factory is required when --profile-config is not provided.", err=True)
        raise click.exceptions.Exit(1)

    batch_schema = None
    if shape is not None and input_path is None:
        try:
            parsed_shape = [int(dim.strip()) for dim in shape.split(",")]
            batch_schema = create_batch_schema(shape=parsed_shape, dtype=input_dtype)
        except Exception as exc:
            click.echo(f"Error: Invalid --shape '{shape}': {exc}", err=True)
            raise click.exceptions.Exit(1)
    elif profile_config is None and input_path is None:
        click.echo("Error: Provide --input PATH or --shape SHAPE when --profile-config is omitted.", err=True)
        raise click.exceptions.Exit(1)

    cli_overrides: dict[str, Any] = {
        key: value
        for key, value in {
            "model_factory": factory,
            "batch_schema": batch_schema,
            "config_path": model_config,
            "input_mode": mode,
            "input_path": input_path,
            "optimizer": optimizer.value if isinstance(optimizer, Optimizer) else optimizer,
            "per_layer": per_layer,
        }.items()
        if value is not None
    }

    try:
        config_obj = load_profile_config(profile_config, cli_overrides)
    except FileNotFoundError as exc:
        click.echo(f"Error: config file not found: {exc}", err=True)
        raise click.exceptions.Exit(1)
    except (ValueError, OmegaConfBaseException) as exc:
        click.echo(f"Error loading config: {exc}", err=True)
        raise click.exceptions.Exit(1)

    if config_obj.input_mode == "schema" and config_obj.batch_schema is None and config_obj.input_path:
        try:
            config_obj = replace(config_obj, batch_schema=load_batch_schema(config_obj.input_path))
        except FileNotFoundError:
            click.echo(f"Error: schema file not found: {config_obj.input_path}", err=True)
            raise click.exceptions.Exit(1)
        except Exception as exc:  # noqa: BLE001
            click.echo(f"Error loading schema file from '{config_obj.input_path}': {exc}", err=True)
            raise click.exceptions.Exit(1)

    try:
        parsed_optimizer = parse_optimizer(config_obj.optimizer).value
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        raise click.exceptions.Exit(1)
    config_obj = replace(config_obj, optimizer=parsed_optimizer)

    try:
        from vram_guard.calibrate import CalibrationError, run_calibration
    except ImportError as exc:
        click.echo(f"Error during calibration: {exc}", err=True)
        raise click.exceptions.Exit(1)

    try:
        report = run_calibration(config_obj)
    except CalibrationError as exc:
        click.echo(f"Error: {exc}", err=True)
        raise click.exceptions.Exit(1)
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Error during calibration: {exc}", err=True)
        raise click.exceptions.Exit(1)

    payload = json.dumps(report, indent=2)
    if output:
        try:
            Path(output).write_text(payload, encoding="utf-8")
        except OSError as exc:
            click.echo(f"Error writing to '{output}': {exc}", err=True)
            raise click.exceptions.Exit(1)
    else:
        click.echo(payload)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``vguard`` CLI.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code: ``0`` on success. Click raises ``SystemExit`` for usage
        errors or command failures, which the ``vguard`` console-script
        wrapper propagates.
    """
    cli(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
