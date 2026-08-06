"""CLI interface for vram_guard using Click."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from vram_guard._types import ProfileConfig
from vram_guard.capture import load_batch_schema, load_sample_input
from vram_guard.core.config import validate_output_format
from vram_guard.core.distributed import SUPPORTED_DISTRIBUTED_STRATEGIES
from vram_guard.core.optimizers import SUPPORTED_OPTIMIZERS, parse_optimizer
from vram_guard.core.profiler import profile


@click.group()
def cli() -> None:
    """PyTorch VRAM profiler — estimate training memory on CPU via meta device."""


@cli.command("profile")
@click.option(
    "--factory",
    required=True,
    metavar="MODULE:ATTR",
    help="Factory path to instantiate the model (e.g., 'mymod:build_model').",
)
@click.option(
    "--config",
    default=None,
    metavar="PATH",
    help="Optional model config file passed to the factory.",
)
@click.option(
    "--mode",
    default="schema",
    type=click.Choice(["schema", "sample"]),
    metavar="MODE",
    help="Input mode: 'schema' (JSON batch schema) or 'sample' (pickled input). Default: 'schema'.",
)
@click.option(
    "--input",
    "input_path",
    required=True,
    metavar="PATH",
    help="Path to the input file for the selected mode.",
)
@click.option(
    "--optimizer",
    default="adamw",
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
    default=False,
    help="Include a float32 master-weight copy (4 bytes per trainable parameter).",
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
    default=1,
    type=int,
    metavar="N",
    help="Number of data-parallel ranks (default: 1).",
)
@click.option(
    "--gradient-checkpointing",
    is_flag=True,
    default=False,
    help="Simulate gradient checkpointing (drop checkpointed segment outputs from activation peak).",
)
@click.option(
    "--format",
    "output_format",
    default="markdown",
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
    factory: str,
    config: str | None,
    mode: str,
    input_path: str,
    optimizer: str,
    mixed_precision: str | None,
    master_weights: bool,
    distributed_strategy: str | None,
    world_size: int,
    gradient_checkpointing: bool,
    output_format: str,
    output: str | None,
) -> None:
    """Profile a model's VRAM usage for a given batch shape."""
    batch_schema = None
    input_sample = None

    if mode == "schema":
        try:
            batch_schema = load_batch_schema(input_path)
        except FileNotFoundError:
            click.echo(f"Error: schema file not found: {input_path}", err=True)
            raise click.exceptions.Exit(1)
        except Exception as exc:  # noqa: BLE001
            click.echo(f"Error loading schema file from '{input_path}': {exc}", err=True)
            raise click.exceptions.Exit(1)
    elif mode == "sample":
        try:
            input_sample = load_sample_input(input_path)
        except FileNotFoundError:
            click.echo(f"Error: sample file not found: {input_path}", err=True)
            raise click.exceptions.Exit(1)
        except Exception as exc:  # noqa: BLE001
            click.echo(f"Error loading sample input from '{input_path}': {exc}", err=True)
            raise click.exceptions.Exit(1)

    try:
        fmt = validate_output_format(output_format)
        parsed_optimizer = parse_optimizer(optimizer).value
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        raise click.exceptions.Exit(1)

    if mode == "schema":
        config_obj = ProfileConfig(
            model_factory=factory,
            batch_schema=batch_schema,
            config_path=config,
            optimizer=parsed_optimizer,
            mixed_precision=mixed_precision,
            master_weights=master_weights,
            distributed_strategy=distributed_strategy,
            world_size=world_size,
            gradient_checkpointing=gradient_checkpointing,
            output_format=fmt,
        )
    else:
        config_obj = ProfileConfig(
            model_factory=factory,
            input_mode="sample",
            input_path=input_path,
            input_sample=input_sample,
            config_path=config,
            optimizer=parsed_optimizer,
            mixed_precision=mixed_precision,
            master_weights=master_weights,
            distributed_strategy=distributed_strategy,
            world_size=world_size,
            gradient_checkpointing=gradient_checkpointing,
            output_format=fmt,
        )

    try:
        report = profile(config_obj)
    except NotImplementedError:
        click.echo("Error: The profiler is not yet implemented.", err=True)
        raise click.exceptions.Exit(1)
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
