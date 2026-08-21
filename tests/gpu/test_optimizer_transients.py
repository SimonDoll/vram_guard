"""Measure the real per-optimizer step-transient allocation on a CUDA/ROCm GPU.

The estimate models the optimizer step phase as ``gradients +
optimizer_intermediates`` (see ``src/vram_guard/core/optimizers.py``), where
``optimizer_intermediates`` was a heuristic (8 B/elem = 2x grads for AdamW)
before todo 7 replaced it with the measured factor. This test measures what
the step actually allocates ON TOP of the resident gradients so the heuristic
could be replaced with a measured factor (plan todo 6; todo 7 hardcodes the
result).

Measurement protocol (per optimizer, run twice for reproducibility):

1. Build ``build_gpu_headroom_model`` on the GPU and create the optimizer.
2. Run 2 warmup full steps (forward + backward + step) so lazy optimizer
   state (AdamW ``exp_avg``/``exp_avg_sq``, SGD momentum buffer, Adafactor
   factored moments) is populated.
3. Run one final backward so the gradients are RESIDENT, then
   ``torch.cuda.synchronize()`` and capture ``base = memory_allocated()``.
4. ``reset_peak_memory_stats()``, run ``optimizer.step()``,
   ``torch.cuda.synchronize()``, and read ``max_memory_allocated()``.
5. ``transient = step_peak - base`` (gradients are inside ``base``), and
   ``factor = transient / gradient_bytes``.

Why gradients must be resident: the plan's literal formula (base captured
after ``zero_grad(set_to_none=True)``, then ``transient = step_peak - base -
gradients``) frees the gradient tensors before the step, so the step window
contains NO gradients and every optimizer measures ``step_delta ≈ 0`` — the
formula then evaluates to ``-gradient_bytes``. The step's transient buffers
(AdamW's denominator ``sqrt`` temp, Adafactor's squared-gradient mean) are
allocated on top of the resident gradients, which is exactly what the
estimate's step term models. Both readings are recorded in the artifact; the
grads-resident one is the factor used for calibration.

Results on ROCm 7.1 / RX 9070 XT (torch 2.13.0+rocm7.1, byte-exact across
runs): adamw 1.00x, adamw fused 0.00x, adamw foreach 1.00x, sgd(momentum)
0.00x, adafactor 0.94x; ``torch.optim.Lion`` is absent from this build and is
skipped with a recorded reason.

The per-optimizer record (``transient_bytes``, ``gradient_bytes``, ``factor``,
``fused``/``foreach`` flags, ``supported``, ``skip_reason``) plus device
metadata is written to ``artifacts/gpu/opt-transients.json`` (git-excluded).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NoReturn

import pytest
import torch
import torch.nn as nn

from tests._fixtures import build_gpu_headroom_model

_WARMUP_STEPS = 2
"""Full steps run before the base reading so lazy optimizer state is resident."""

_ARTIFACT_PATH = Path("artifacts/gpu/opt-transients.json")


def _case_id(optimizer_name: str, fused: bool, foreach: bool) -> str:
    """Stable JSON key for an optimizer case (e.g. ``"adamw-fused"``)."""
    suffix = "-fused" if fused else "-foreach" if foreach else ""
    return f"{optimizer_name.lower()}{suffix}"


def _gradient_bytes(model: nn.Module) -> int:
    """Total gradient bytes: all parameters are trainable in the fixture model."""
    return sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)


def _run_warmup(model: nn.Module, optimizer: torch.optim.Optimizer, inputs: torch.Tensor, criterion: nn.Module) -> None:
    """Run forward / backward / step rounds so lazy optimizer state is created."""
    for _ in range(_WARMUP_STEPS):
        optimizer.zero_grad(set_to_none=True)
        out = model(inputs)
        criterion(out, torch.zeros_like(out)).backward()
        optimizer.step()


def _measure_transient(
    model: nn.Module, optimizer: torch.optim.Optimizer, inputs: torch.Tensor, criterion: nn.Module
) -> tuple[int, int]:
    """Measure the step transient with gradients resident.

    Returns ``(transient, base)``: ``transient`` is the peak allocation during
    ``optimizer.step()`` above ``base``, where ``base`` already includes the
    resident gradients.
    """
    optimizer.zero_grad(set_to_none=True)
    out = model(inputs)
    criterion(out, torch.zeros_like(out)).backward()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    optimizer.step()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base, base


def _measure_step_delta_grads_freed(model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """Plan-literal variant: step peak above a base with gradients freed.

    ``zero_grad(set_to_none=True)`` frees the gradient tensors, so this
    measures the step's allocation with NO gradients resident. It is recorded
    for the evidence artifact to document why the grads-resident protocol is
    the correct one (this reading is ~0 for every optimizer).
    """
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    optimizer.step()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def _measure_case(
    optimizer_cls: type[torch.optim.Optimizer], kwargs: dict[str, Any], device: torch.device
) -> tuple[int, int, int, int]:
    """Build a fresh model + optimizer, warm up, and measure the step transient.

    Returns ``(transient, base, step_delta_grads_freed, gradient_bytes)``.
    """
    model = build_gpu_headroom_model().to(device)
    optimizer = optimizer_cls(model.parameters(), **kwargs)
    inputs = torch.randn(2, 512, device=device)
    criterion = nn.MSELoss()
    try:
        _run_warmup(model, optimizer, inputs, criterion)
        transient, base = _measure_transient(model, optimizer, inputs, criterion)
        step_delta_freed = _measure_step_delta_grads_freed(model, optimizer)
        return transient, base, step_delta_freed, _gradient_bytes(model)
    finally:
        del model, optimizer, inputs, criterion
        torch.cuda.empty_cache()


@pytest.fixture(scope="session")
def opt_transients_artifact() -> Iterator[dict[str, Any]]:
    """Session accumulator; writes ``artifacts/gpu/opt-transients.json`` at teardown.

    Teardown runs even when individual tests skip or fail, so every case —
    including skipped ones — is recorded with its reason.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm GPU")
    records: dict[str, Any] = {
        "device": {
            "device_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "hip_version": torch.version.hip,
            "cuda_version": torch.version.cuda,
        },
        "model": {
            "factory": "tests._fixtures:build_gpu_headroom_model",
            "dtype": "torch.float32",
            "warmup_steps": _WARMUP_STEPS,
        },
        "protocol": {
            "description": (
                "2 warmup full steps populate lazy optimizer state; a final backward leaves gradients "
                "resident; base = memory_allocated() after synchronize (includes gradients); transient = "
                "max_memory_allocated() during optimizer.step() - base; factor = transient / gradient_bytes."
            ),
            "note_plan_literal_formula": (
                "The plan's literal formula (base after zero_grad(set_to_none=True), transient = "
                "step_peak - base - gradients) measures a step window WITHOUT resident gradients; "
                "step_delta_grads_freed is ~0 for every optimizer, so that formula evaluates to "
                "-gradient_bytes. Gradients must be resident during the step window, matching the "
                "estimate's step term = gradients + optimizer_intermediates."
            ),
        },
        "optimizers": {},
    }
    yield records
    _ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _ARTIFACT_PATH.write_text(json.dumps(records, indent=2) + "\n")


# (torch.optim class name, kwargs, fused flag, foreach flag)
_OPTIMIZER_CASES: tuple[tuple[str, dict[str, Any], bool, bool], ...] = (
    ("AdamW", {}, False, False),
    ("AdamW", {"fused": True}, True, False),
    ("AdamW", {"foreach": True}, False, True),
    ("SGD", {"momentum": 0.9}, False, False),
    ("Lion", {}, False, False),
    ("Adafactor", {}, False, False),
)

_CASE_IDS = [_case_id(name, fused, foreach) for name, _, fused, foreach in _OPTIMIZER_CASES]


def _record_and_skip(record: dict[str, Any], reason: str) -> NoReturn:
    """Record an unsupported case in the artifact and skip the test.

    ``pytest.skip`` is not typed as ``NoReturn``, so the trailing ``raise``
    lets flow analysis know this never returns.
    """
    record.update({"supported": False, "skip_reason": reason})
    pytest.skip(reason)
    raise AssertionError("unreachable")  # pragma: no cover


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize(
    ("optimizer_name", "kwargs", "fused", "foreach"),
    _OPTIMIZER_CASES,
    ids=_CASE_IDS,
)
def test_optimizer_step_transient(
    optimizer_name: str,
    kwargs: dict[str, Any],
    fused: bool,
    foreach: bool,
    gpu_device: torch.device,
    opt_transients_artifact: dict[str, Any],
) -> None:
    """Measure the real step transient per optimizer and assert it is sane.

    Unsupported cases (optimizer class absent, fused/foreach unavailable on
    the torch build) are recorded in the artifact with a skip reason and
    skipped, never failed.
    """
    case_id = _case_id(optimizer_name, fused, foreach)
    optimizers_record = opt_transients_artifact["optimizers"]
    assert isinstance(optimizers_record, dict)

    record: dict[str, Any] = {
        "optimizer": optimizer_name,
        "fused": fused,
        "foreach": foreach,
    }
    optimizers_record[case_id] = record

    try:
        optimizer_cls = getattr(torch.optim, optimizer_name)
    except AttributeError:
        _record_and_skip(record, f"torch.optim.{optimizer_name} is not available in this torch build")

    if fused or foreach:
        # Fused/foreach kernels may be missing from a torch build (e.g. some
        # ROCm releases); that is a skip with a recorded reason, not a failure.
        try:
            transient1, base1, step_delta_freed, gradient_bytes = _measure_case(optimizer_cls, kwargs, gpu_device)
            transient2, _, _, _ = _measure_case(optimizer_cls, kwargs, gpu_device)
        except Exception as exc:
            _record_and_skip(record, f"{type(exc).__name__}: {exc}")
    else:
        transient1, base1, step_delta_freed, gradient_bytes = _measure_case(optimizer_cls, kwargs, gpu_device)
        transient2, _, _, _ = _measure_case(optimizer_cls, kwargs, gpu_device)

    assert transient1 >= 0, "step transient must never be negative"
    assert transient2 >= 0, "step transient must never be negative"

    spread = abs(transient1 - transient2)
    reproducible = max(transient1, transient2) == 0 or spread / max(transient1, transient2) <= 0.10
    assert reproducible, f"transients not reproducible: run1 {transient1} B, run2 {transient2} B"

    record.update(
        {
            "supported": True,
            "skip_reason": None,
            "transient_bytes": transient1,
            "transient_bytes_run2": transient2,
            "gradient_bytes": gradient_bytes,
            "factor": transient1 / gradient_bytes,
            "reproducible_within_10pct": True,
            "base_bytes_grads_resident": base1,
            "step_delta_grads_freed": step_delta_freed,
            "plan_formula_transient": step_delta_freed - gradient_bytes,
        }
    )
