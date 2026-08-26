"""Core data types for vram_guard.

This module defines the dataclasses used throughout the package.

``MemoryBreakdown.peak_estimate`` carries an optional platform-overhead
padding (``platform_overhead_bytes`` in :class:`ProfileConfig`) that models
the always-resident per-device workspace real training runs allocate on top
of the model components (CUDA context / kernel workspaces). It is additive
with a 256 MiB default and configurable per platform.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# BatchSchema is a recursive, JSON-serializable dict structure.
# Each key maps to either:
#   - {"shape": [...], "dtype": str} for a tensor
#   - A primitive marker dict produced by :func:`vram_guard.capture.primitive_marker`
#   - A nested BatchSchema dict for nested structures
BatchSchema = dict[str, Any]


# Primitive marker keys for serializing non-tensor leaves in schema mode.
_PRIMITIVE_MARKER_KEY = "__vram_guard_primitive__"
_PRIMITIVE_VALUE_KEY = "value"


def primitive_marker(value: int | float | str | bool | None) -> dict[str, Any]:
    """Return a JSON-serializable marker for a non-tensor primitive leaf.

    Args:
        value: A primitive value (``int``, ``float``, ``str``, ``bool``,
            or ``None``).

    Returns:
        A dict of the form ``{"__vram_guard_primitive__": {"value": 0}}``.
    """
    return {_PRIMITIVE_MARKER_KEY: {_PRIMITIVE_VALUE_KEY: value}}


@dataclass(frozen=True)
class ProfileConfig:
    """Configuration for a profiling run.

    Attributes:
        model_factory: Dotted ``module:attribute`` path to the model factory callable.
        batch_schema: JSON-serializable schema describing the model input.
        input_mode: Input mode, one of ``"schema"`` or ``"sample"``.
        input_path: Path to the input file for the selected mode.
        input_sample: In-memory sample input used when ``input_mode`` is ``"sample"``.
        config_path: Optional model config file passed to the factory.
        optimizer: Optimizer name used to size optimizer states (default: ``"adamw"``).
        output_format: Report format, one of ``"markdown"``, ``"json"``, or ``"html"``.
        mixed_precision: Mixed-precision dtype (``"bf16"``, ``"fp16"``, or ``"fp32"``).
        master_weights: Keep an fp32 master copy alongside mixed-precision parameters.
        distributed_strategy: Sharding strategy (e.g. ``"deepspeed_zero_3"``) or ``None``.
        world_size: Number of data-parallel ranks (default: ``1``).
        detect_checkpointing: Whether to auto-detect gradient-checkpointing segments.
        backward_mode: Backward saved-tensor estimation, ``"meta"`` or ``"cpu"``.
        per_layer: Include a per-layer activation memory breakdown in the report.
        include_input_in_peak: Count the model's input tensors in the forward activation peak.
        no_flash_attn: Force conservative SDPA accounting instead of the flash/mem-efficient kernel assumption.
        platform_overhead_bytes: Padding added to ``peak_estimate`` for the
            always-resident per-device platform workspace (CUDA context /
            kernel workspaces). Configurable per platform; ``0`` disables it.
    """

    model_factory: str
    batch_schema: BatchSchema | None = None
    input_mode: str = "schema"
    input_path: str | Path | None = None
    input_sample: Any | None = None
    config_path: str | None = None
    optimizer: str = "adamw"
    output_format: str = "markdown"
    mixed_precision: str | None = None
    master_weights: bool = False
    distributed_strategy: str | None = None
    world_size: int = 1
    detect_checkpointing: bool = True
    backward_mode: str = "meta"
    per_layer: bool = False
    include_input_in_peak: bool = False
    no_flash_attn: bool = False
    platform_overhead_bytes: int = 256 * 1024**2


@dataclass(frozen=True)
class MemoryBreakdown:
    """Memory usage breakdown in bytes.

    When ``world_size`` is greater than 1, the component values are per-device
    (per-rank) estimates. Use :attr:`cluster_total` for the aggregate memory
    across all ranks.

    Attributes:
        peak_tolerance_pct: Tolerance of the final realistic peak estimate
            (:attr:`peak_estimate`), as a percentage. Set by the profiler
            from validated over-prediction bounds per backward mode; ``None``
            when no tolerance applies.
        platform_overhead: Always-resident per-device platform workspace
            padding (see ``ProfileConfig.platform_overhead_bytes``). Included
            in :attr:`peak_estimate` only; ``total`` stays the pure
            model-component sum.
    """

    parameters: int = 0
    buffers: int = 0
    gradients: int = 0
    optimizer_states: int = 0
    optimizer_intermediates: int = 0
    activations_forward: int = 0
    activations_backward: int = 0
    peak_tolerance_pct: int | None = None
    master_weights: int = 0
    flops: int | None = None
    world_size: int = 1
    per_layer_memory: dict[str, int] | None = None
    backward_peak: int | None = None
    platform_overhead: int = 0

    @property
    def total(self) -> int:
        """Sum of all model components in bytes, assuming worst-case simultaneous allocation.

        Adds parameters, buffers, gradients, optimizer states and
        intermediates, forward/backward activations, and master weights.
        Forward and backward activations never coexist in a real training
        step, so ``total`` is an upper bound — use :attr:`peak_estimate` for
        the realistic peak. Excludes the :attr:`platform_overhead` padding,
        which contributes only to :attr:`peak_estimate`.
        """
        return (
            self.parameters
            + self.buffers
            + self.gradients
            + self.optimizer_states
            + self.optimizer_intermediates
            + self.activations_forward
            + self.activations_backward
            + self.master_weights
        )

    @property
    def peak_estimate(self) -> int:
        """Realistic peak VRAM during a training step.

        Uses the HuggingFace/PyTorch phase model: the always-resident static
        components (parameters, buffers, optimizer state, and master weights)
        plus the maximum over the three phases that never peak simultaneously —
        the forward phase (:attr:`activations_forward`, the peak forward
        allocation including autograd-pinned saved tensors), the backward
        phase, and the optimizer step phase (gradients plus step-transient
        intermediates).

        The backward-phase term is the liveness-simulated :attr:`backward_peak`
        when it is available (the profiler's backward simulation), because it
        reflects the actual resident set — saved tensors are consumed and freed
        layer-by-layer during the backward pass, so they do not all coexist.
        Only when the backward simulation is unavailable (``backward_peak`` is
        ``None``) does the estimate fall back to
        ``activations_forward + gradients`` — the forward allocation already
        contains every saved tensor, and the backward phase can at most hold
        those plus the accumulated gradients.

        These phases do not peak simultaneously, so this is never larger than
        :attr:`total` unless a platform-overhead padding
        (:attr:`platform_overhead`) is configured — the padding models the
        always-resident per-device workspace (CUDA context, kernel workspaces)
        that is not a model component, so it is added on top of the phase
        model and can push the peak above the pure component sum.
        """
        backward_term = (
            self.backward_peak if self.backward_peak is not None else self.activations_forward + self.gradients
        )
        return (
            self.parameters
            + self.buffers
            + self.master_weights
            + self.optimizer_states
            + max(
                self.activations_forward,
                backward_term,
                self.gradients + self.optimizer_intermediates,
            )
            + self.platform_overhead
        )

    @property
    def cluster_peak_estimate(self) -> int:
        """Aggregate realistic peak across all ranks in bytes."""
        return self.peak_estimate * self.world_size

    @property
    def cluster_total(self) -> int:
        """Aggregate memory across all ranks in bytes."""
        return self.total * self.world_size


@dataclass(frozen=True)
class Report:
    """Profiling report for a model + batch configuration.

    Attributes:
        breakdown: The :class:`MemoryBreakdown` computed for the profiled
            model.
        formatted_output: Rendered report text (Markdown or JSON), or
            ``None``.
        notes: Human-readable notes attached to the profiling run.
    """

    breakdown: MemoryBreakdown = field(default_factory=MemoryBreakdown)
    formatted_output: str | None = None
    notes: list[str] = field(default_factory=list)
