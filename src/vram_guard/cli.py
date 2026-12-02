"""CLI interface for vram_guard using Click."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import click
from omegaconf.errors import OmegaConfBaseException

from vram_guard.capture import create_batch_schema, load_batch_schema
from vram_guard.core.bytesize import parse_byte_size
from vram_guard.core.config import VALID_BACKWARD_MODES, validate_output_format
from vram_guard.core.config_loader import load_profile_config
from vram_guard.core.distributed import SUPPORTED_DISTRIBUTED_STRATEGIES, DistributedStrategy
from vram_guard.core.optimizers import SUPPORTED_OPTIMIZERS, Optimizer, parse_optimizer
from vram_guard.core.profiler import profile
from vram_guard.report import human_readable_bytes


@click.group()
def cli() -> None:
    """PyTorch VRAM profiler — estimate training memory on CPU via meta device."""


@cli.command("profile", help="Profile a model's VRAM usage for a given batch configuration.")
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
    help=(
        "Distributed strategy: none, deepspeed_zero_1/2/3, fsdp_full_shard, "
        "fsdp_shard_grad_op, tensor_parallelism, pipeline_parallelism."
    ),
)
@click.option(
    "--world-size",
    default=None,
    type=int,
    metavar="N",
    help="Number of data-parallel ranks (default: 1).",
)
@click.option(
    "--no-checkpoint-detection",
    is_flag=True,
    default=None,
    help=(
        "Disable gradient-checkpointing detection: account torch.utils.checkpoint "
        "segments as if the model did not checkpoint, in both the forward peak and "
        "the backward saved-tensor estimate. Compare with the default run to see "
        "the VRAM gained by gradient checkpointing."
    ),
)
@click.option(
    "--backward-mode",
    default=None,
    type=click.Choice(VALID_BACKWARD_MODES, case_sensitive=False),
    metavar="MODE",
    help="Backward saved-tensor estimation: 'meta' (default, heuristic) or 'cpu' (real forward+backward).",
)
@click.option(
    "--per-layer",
    is_flag=True,
    default=None,
    help="Include a per-layer activation memory breakdown in the report.",
)
@click.option(
    "--include-input-in-peak",
    is_flag=True,
    default=None,
    help=(
        "Count the model's input tensors (the batch) in the forward activation "
        "peak. The top-level input never passes through a leaf module hook, so it "
        "is excluded by default; enable this for input-heavy models where the "
        "batch is a significant resident allocation during forward."
    ),
)
@click.option(
    "--no-flash-attn",
    is_flag=True,
    default=None,
    help=(
        "Force conservative SDPA accounting: count the [B,H,N,N] attention-probability "
        "matrix of scaled_dot_product_attention as saved for backward (math-path "
        "semantics). By default the flash/mem-efficient kernel assumption models it as "
        "recomputed."
    ),
)
@click.option(
    "--format",
    "output_format",
    default=None,
    type=click.Choice(["markdown", "json", "html"]),
    metavar="FMT",
    help="Output format: 'markdown', 'json', or 'html' (default: 'markdown').",
)
@click.option(
    "--platform-overhead",
    default=None,
    metavar="SIZE",
    help="Padding added to the realistic peak for the always-resident per-device "
    "platform workspace (CUDA context, kernel workspaces). Binary units like "
    "--max-peak: '256MiB', '200MB', '1GB' (GiB/MiB/KiB also accepted; case-insensitive). "
    "Default: 256MiB; '0' disables it.",
)
@click.option(
    "--max-peak",
    default=None,
    metavar="SIZE",
    help="Fail (exit 1) if the estimated realistic peak VRAM exceeds this threshold. "
    "Binary units: '6GB', '7000MB', or raw bytes '3000000' (GiB/MiB/KiB also accepted; case-insensitive).",
)
@click.option(
    "--output",
    default=None,
    metavar="PATH",
    help="Write output to PATH instead of stdout.",
)
@click.pass_context
def profile_command(
    ctx: click.Context,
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
    no_checkpoint_detection: bool | None,
    backward_mode: str | None,
    per_layer: bool | None,
    include_input_in_peak: bool | None,
    no_flash_attn: bool | None,
    output_format: str | None,
    output: str | None,
    platform_overhead: str | None,
    max_peak: str | None,
) -> None:
    """Profile a model's VRAM usage for a given batch configuration.

    All parameters map to the ``profile`` command's options and override the
    profiler config file when provided.

    Args:
        ctx: The Click invocation context (used for parameter-source
            inspection and error exits).
        factory: Factory path to instantiate the model (e.g.,
            ``mymod:build_model``). Required without ``--profile-config``.
        profile_config: Path to a profiler YAML config file.
        model_config: Optional model config file passed to the factory.
        mode: Input mode: ``"schema"`` (JSON batch schema) or ``"sample"``
            (pickled input).
        input_path: Path to the input file for the selected mode.
        shape: Input tensor shape as comma-separated integers (e.g.,
            ``"4,512"``); overrides the config file's batch schema when
            ``--profile-config`` is given.
        input_dtype: Input tensor dtype for ``--shape`` (default
            ``"float32"``).
        optimizer: Optimizer name (default ``"adamw"``).
        mixed_precision: Mixed-precision dtype: bf16/bfloat16, fp16/float16,
            or fp32/float32.
        master_weights: Store parameters at the mixed-precision dtype with an
            fp32 master copy (requires ``--mixed-precision``).
        distributed_strategy: Distributed strategy: none, deepspeed_zero_1/2/3,
            fsdp_full_shard, fsdp_shard_grad_op, tensor_parallelism,
            pipeline_parallelism.
        world_size: Number of data-parallel ranks (default 1).
        no_checkpoint_detection: Disable gradient-checkpointing detection:
            account checkpoint segments as if the model did not checkpoint.
        backward_mode: Backward saved-tensor estimation: ``"meta"`` (default,
            heuristic) or ``"cpu"`` (real forward+backward).
        per_layer: Include a per-layer activation memory breakdown in the
            report.
        include_input_in_peak: Count the model's input tensors (the batch) in
            the forward activation peak.
        no_flash_attn: Force conservative SDPA accounting: count the
            [B,H,N,N] attention-probability matrix of
            scaled_dot_product_attention as saved for backward (math-path
            semantics); by default the flash/mem-efficient kernel assumption
            models it as recomputed.
        output_format: Output format: ``"markdown"``, ``"json"``, or
            ``"html"`` (default ``"markdown"``).
        output: Write output to this path instead of stdout.
        platform_overhead: Padding added to the realistic peak for the
            always-resident per-device platform workspace (CUDA context,
            kernel workspaces), e.g. ``"256MiB"`` or ``"0"`` to disable.
        max_peak: Fail (exit 1) if the estimated realistic peak VRAM exceeds
            this threshold, e.g. ``"6GB"`` or raw bytes.

    Raises:
        click.exceptions.Exit: With code ``1`` when usage errors occur or the
            estimated peak exceeds ``--max-peak``.
    """
    if profile_config is None and factory is None:
        click.echo("Error: --factory is required when --profile-config is not provided.", err=True)
        raise click.exceptions.Exit(1)

    batch_schema = None
    if shape is not None and input_path is not None:
        click.echo(
            "Warning: --shape is ignored because --input/--input-path was provided; --input takes precedence.",
            err=True,
        )
    if shape is not None and input_path is None:
        try:
            parsed_shape = [int(dim.strip()) for dim in shape.split(",")]
            batch_schema = create_batch_schema(shape=parsed_shape, dtype=input_dtype)
        except Exception as exc:
            click.echo(f"Error: Invalid --shape '{shape}': {exc}", err=True)
            raise click.exceptions.Exit(1)
    elif (
        shape is None
        and input_path is not None
        and ctx.get_parameter_source("input_dtype") is click.core.ParameterSource.COMMANDLINE
    ):
        click.echo(
            "Warning: --input-dtype is ignored because --input (schema file) was provided; "
            "--input-dtype only applies together with --shape.",
            err=True,
        )

    elif profile_config is None and input_path is None:
        click.echo("Error: Provide --input PATH or --shape SHAPE when --profile-config is omitted.", err=True)
        raise click.exceptions.Exit(1)

    max_peak_bytes: int | None = None
    if max_peak is not None:
        try:
            max_peak_bytes = parse_byte_size(max_peak)
        except ValueError as exc:
            click.echo(f"Error: {exc}", err=True)
            raise click.exceptions.Exit(1)

    platform_overhead_bytes: int | None = None
    if platform_overhead is not None:
        try:
            platform_overhead_bytes = parse_byte_size(platform_overhead)
        except ValueError as exc:
            click.echo(f"Error: {exc}", err=True)
            raise click.exceptions.Exit(1)

    if world_size is not None and world_size < 1:
        click.echo(f"Error: --world-size must be >= 1, got {world_size}.", err=True)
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
            "detect_checkpointing": False if no_checkpoint_detection else None,
            "backward_mode": backward_mode,
            "per_layer": per_layer,
            "include_input_in_peak": include_input_in_peak,
            "no_flash_attn": no_flash_attn,
            "platform_overhead_bytes": platform_overhead_bytes,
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
        if factory is None and "model_factory" in str(exc):
            click.echo(
                "Error: model_factory is required: pass --factory or set model_factory in the config file.",
                err=True,
            )
            raise click.exceptions.Exit(1)
        click.echo(f"Error loading config: {exc}", err=True)
        raise click.exceptions.Exit(1)

    if not getattr(config_obj, "model_factory", None) and factory is None:
        click.echo(
            "Error: model_factory is required: pass --factory or set model_factory in the config file.",
            err=True,
        )
        raise click.exceptions.Exit(1)

    if config_obj.input_mode == "schema" and config_obj.batch_schema is None and config_obj.input_path:
        try:
            config_obj = replace(config_obj, batch_schema=load_batch_schema(config_obj.input_path))
        except FileNotFoundError:
            click.echo(f"Error: schema file not found: {config_obj.input_path}", err=True)
            raise click.exceptions.Exit(1)
        except Exception as exc:  # noqa: BLE001
            message = f"Error loading schema file from '{config_obj.input_path}': {exc}"
            is_pickle = False
            try:
                with open(config_obj.input_path, "rb") as f:
                    is_pickle = f.read(2).startswith(b"\x80")
            except OSError:
                pass
            if is_pickle:
                message += " If this is a pickled sample input, use --mode sample."
            click.echo(message, err=True)
            raise click.exceptions.Exit(1)

    if config_obj.world_size < 1:
        click.echo(f"Error: world_size must be >= 1, got {config_obj.world_size}.", err=True)
        raise click.exceptions.Exit(1)

    try:
        fmt = validate_output_format(config_obj.output_format)
        parsed_optimizer = parse_optimizer(config_obj.optimizer).value
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        raise click.exceptions.Exit(1)

    config_obj = replace(config_obj, output_format=fmt, optimizer=parsed_optimizer)

    if config_obj.input_mode == "sample" and config_obj.input_sample is None:
        click.echo(
            "Warning: --mode sample deserializes a pickle file, which can execute arbitrary code. "
            "Only use trusted .pkl files.",
            err=True,
        )

    try:
        report = profile(config_obj)
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Error during profiling: {exc}", err=True)
        click.echo(
            "This error may be caused by hardcoded calls in the model factory or forward "
            "(e.g. .to('cuda'), .item(), .cpu()) — vram_guard requires all tensors on the meta device.",
            err=True,
        )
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

    if max_peak_bytes is not None and report.breakdown.peak_estimate > max_peak_bytes:
        message = (
            f"Error: Estimated peak VRAM {report.breakdown.peak_estimate} bytes "
            f"({human_readable_bytes(report.breakdown.peak_estimate)}) exceeds --max-peak limit of "
            f"{max_peak_bytes} bytes ({human_readable_bytes(max_peak_bytes)})."
        )
        click.echo(message, err=True)
        raise click.exceptions.Exit(1)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``vguard`` CLI.

    The factory module must be importable in the environment where the CLI
    runs (install the model project into the same venv, e.g. ``uv pip
    install -e .``). The CLI never mutates ``sys.path``.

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
