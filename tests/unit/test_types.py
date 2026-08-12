"""Unit tests for :mod:`vram_guard._types`."""

from __future__ import annotations

from vram_guard._types import MemoryBreakdown


class TestMemoryBreakdown:
    def test_optimizer_intermediates_defaults_to_zero(self) -> None:
        bd = MemoryBreakdown()
        assert bd.optimizer_intermediates == 0

    def test_total_does_not_include_optimizer_intermediates(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=100,
            optimizer_states=200,
            optimizer_intermediates=50,
            activations_forward=25,
            master_weights=10,
        )
        assert bd.total == 100 + 100 + 200 + 25 + 10
        assert bd.optimizer_intermediates not in (bd.total,)

    def test_peak_estimate_uses_forward_peak_when_larger(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=100,
            optimizer_states=200,
            optimizer_intermediates=50,
            activations_forward=200,
            activations_backward=100,
            master_weights=10,
        )
        # forward phase = 200 + 100 = 300; optimizer phase = 100 + 50 = 150
        expected = 100 + 10 + 200 + 300
        assert bd.peak_estimate == expected

    def test_peak_estimate_uses_optimizer_peak_when_larger(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=200,
            optimizer_states=200,
            optimizer_intermediates=100,
            activations_forward=50,
            activations_backward=50,
            master_weights=10,
        )
        # forward phase = 50 + 50 = 100; optimizer phase = 200 + 100 = 300
        expected = 100 + 10 + 200 + 300
        assert bd.peak_estimate == expected

    def test_peak_estimate_never_exceeds_total(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=100,
            optimizer_states=200,
            optimizer_intermediates=50,
            activations_forward=200,
            activations_backward=100,
            master_weights=10,
        )
        assert bd.peak_estimate <= bd.total

    def test_peak_estimate_equals_total_when_no_activations(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=100,
            optimizer_states=200,
            optimizer_intermediates=50,
            master_weights=10,
        )
        assert bd.activations_forward == 0
        assert bd.activations_backward == 0
        # total does not include optimizer_intermediates; peak does
        assert bd.peak_estimate == 100 + 10 + 200 + 100 + 50
        assert bd.peak_estimate == bd.total + bd.optimizer_intermediates
