"""Contract tests for gradient-checkpointing scope handling.

These tests exercise the checkpoint-scope semantics of
:class:`vram_guard.core.trace_liveness.TraceLivenessTracker`: a checkpointed
segment's transient internal activations are materialized (they count toward
the forward peak) and released when the segment completes, because the
backward pass recomputes them; the segment's boundary input and output stay
live.  They cover ``use_reentrant`` True/False, ``checkpoint_sequential``,
nested checkpoint calls, and the forward-exception cleanup path.

All models run on ``torch.device("meta")`` so byte totals are deterministic.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint

from tests._fixtures import build_checkpointed_model
from vram_guard.core.checkpointing import GradientCheckpointingContext
from vram_guard.core.trace_liveness import TraceLivenessTracker


class _CheckpointedModel(nn.Module):
    """stem -> checkpointed block -> head, mirroring build_checkpointed_model."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.block = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 20))
        self.head = nn.Linear(20, 1)

    def forward(self, x: torch.Tensor, reentrant: bool) -> torch.Tensor:
        x = self.stem(x)
        x = torch.utils.checkpoint.checkpoint(self.block, x, use_reentrant=reentrant)
        assert isinstance(x, torch.Tensor)
        return self.head(x)


class _SequentialCheckpointModel(nn.Module):
    """Calls checkpoint_sequential on a block inside its forward."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.block = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 10))
        self.head = nn.Linear(10, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = torch.utils.checkpoint.checkpoint_sequential(self.block, 2, x)
        return self.head(x)


class _NestedCheckpointModel(nn.Module):
    """A checkpoint inside a checkpoint (nested scope)."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.inner = nn.Linear(10, 20)
        self.outer = nn.Sequential(nn.Linear(20, 20), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = torch.utils.checkpoint.checkpoint(
            lambda y: self.outer(torch.utils.checkpoint.checkpoint(self.inner, y, use_reentrant=False)),
            x,
            use_reentrant=False,
        )
        return x


class _BoomCheckpointModel(nn.Module):
    """Raises after a checkpointed segment completes."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 10)
        self.block = nn.Sequential(nn.Linear(10, 20), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = torch.utils.checkpoint.checkpoint(self.block, x, use_reentrant=False)
        raise RuntimeError("boom after checkpoint")


def test_checkpointed_transient_internals_count_at_forward_liveness_peak() -> None:
    """A checkpointed block's internal activations coexist at the forward peak.

    build_checkpointed_model: stem (2,10)=80, block [Linear(10->20)=160, ReLU
    =160, Linear(20->20)=160].  The boundary input (stem output) is retained
    through the segment, so the peak is 80 + 3*160 = 560.
    """
    model = build_checkpointed_model().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)
    with GradientCheckpointingContext(tracker):
        model(torch.empty(2, 10, device="meta"))
    assert tracker.get_activation_memory() == 560
    assert tracker.checkpointed_modules == ("block",)
    tracker.detach()


def test_use_reentrant_true_and_false_give_same_peak() -> None:
    """Both reentrant modes materialize the same transient internals."""
    results: dict[bool, int] = {}
    for reentrant in (True, False):
        model = _CheckpointedModel().to("meta")
        tracker = TraceLivenessTracker()
        tracker.attach(model)
        with GradientCheckpointingContext(tracker):
            model(torch.empty(2, 10, device="meta"), reentrant)
        results[reentrant] = tracker.get_activation_memory()
        tracker.detach()
    assert results[True] == results[False] == 560


def test_checkpoint_sequential_segments() -> None:
    """checkpoint_sequential marks the block and counts transient internals."""
    model = _SequentialCheckpointModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)
    with GradientCheckpointingContext(tracker):
        model(torch.empty(2, 10, device="meta"))
    assert tracker.checkpointed_modules == ("block",)
    # stem (2,10)=80 plus the block's transient internals (block.0 (2,20)=160,
    # block.1 (2,20)=160, block.2 (2,10)=80) coexist at the forward peak.
    assert tracker.get_activation_memory() == 480
    tracker.detach()


def test_nested_checkpoint_scopes() -> None:
    """Nested checkpoint calls open stacked scopes without corrupting state."""
    model = _NestedCheckpointModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)
    with GradientCheckpointingContext(tracker):
        model(torch.empty(2, 10, device="meta"))
    # The outer checkpoint target is a lambda (plain function), now bracketed
    # by the M7 fix: the outer segment's transient internals (outer.0 (2,20)=160,
    # outer.1 (2,20)=160) are released at scope end, while the inner
    # checkpoint's boundary output (2,20)=160 is retained through the outer
    # segment.  Peak = stem (2,10)=80 + inner boundary 160 + outer.0 160 +
    # outer.1 160 = 560.  Pre-fix the un-bracketed lambda let the inner
    # boundary be freed by consumer cleanup right after outer.0, under-counting
    # at 400; the bracketed accounting is strictly higher, not lower.
    assert tracker.get_activation_memory() == 560
    assert tracker.get_activation_memory() > 400  # M7 fix: full nested materialization
    tracker.detach()


def test_checkpoint_forward_exception_propagates_and_cleans_up() -> None:
    """An exception after a checkpointed segment wipes state and restores."""
    model = _BoomCheckpointModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)
    try:
        with GradientCheckpointingContext(tracker):
            model(torch.empty(2, 10, device="meta"))
    except RuntimeError as exc:
        assert "boom after checkpoint" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")

    assert tracker.get_activation_memory() == 0
    assert tracker.per_layer_memory() == {}
    # The checkpoint patch is restored after the exception.
    assert torch.utils.checkpoint.checkpoint.__name__ == "checkpoint"

    # A clean rerun on a working model gives the exact expected peak.
    tracker.detach()
    working = build_checkpointed_model().to("meta")
    tracker.attach(working)
    with GradientCheckpointingContext(tracker):
        working(torch.empty(2, 10, device="meta"))
    assert tracker.get_activation_memory() == 560
    tracker.detach()


def test_checkpoint_does_not_double_count_recompute() -> None:
    """A checkpointed run must not exceed the transient materialization peak.

    The recompute during backward is not part of the forward trace, so the
    forward peak is exactly the transient internal sum plus boundary, never
    doubled by the recompute path.
    """
    model = _CheckpointedModel().to("meta")
    tracker = TraceLivenessTracker()
    tracker.attach(model)
    with GradientCheckpointingContext(tracker):
        model(torch.empty(2, 10, device="meta"), False)
    assert tracker.get_activation_memory() == 560  # not 1120
    tracker.detach()
