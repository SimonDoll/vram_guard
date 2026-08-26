"""Unit tests for :mod:`vram_guard._types`."""

from __future__ import annotations

import random

from vram_guard._types import MemoryBreakdown


class TestMemoryBreakdown:
    def test_optimizer_intermediates_defaults_to_zero(self) -> None:
        bd = MemoryBreakdown()
        assert bd.optimizer_intermediates == 0

    def test_total_includes_optimizer_intermediates(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=100,
            optimizer_states=200,
            optimizer_intermediates=50,
            activations_forward=25,
            master_weights=10,
        )
        assert bd.total == 100 + 100 + 200 + 50 + 25 + 10

    def test_total_and_peak_include_buffers(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            buffers=100,
            gradients=100,
            optimizer_states=200,
            optimizer_intermediates=50,
            activations_forward=25,
            activations_backward=10,
        )
        # total = 100 + 100 + 100 + 200 + 50 + 25 + 10 = 585
        assert bd.total == 585
        # peak = static (100 + 100 + 200) + max(forward 25, backward 125,
        # step 150) = 550; buffers are always-resident so they are included.
        assert bd.peak_estimate == 550
        assert bd.peak_estimate <= bd.total

    def test_peak_estimate_uses_forward_phase_peak_when_larger(self) -> None:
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

    def test_peak_estimate_forward_bound_model_driven_by_forward_phase(self) -> None:
        """A forward-bound model (activation-heavy backbone) peaks in forward.

        The DETR case: the real forward allocation (live program set plus
        autograd-pinned saved tensors) exceeds both the liveness-simulated
        backward peak and the optimizer step, so the phase model selects
        ``activations_forward``.
        """
        bd = MemoryBreakdown(
            parameters=100,
            gradients=50,
            optimizer_states=200,
            optimizer_intermediates=50,
            activations_forward=400,
            activations_backward=300,
            master_weights=10,
            backward_peak=300,
        )
        # forward 400 > backward 300 > step 100 -> the forward phase drives.
        expected = 100 + 10 + 200 + 400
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
        # Big-number case: optimizer_intermediates dominates the optimizer
        # phase (28e9 > activations 2e9), so peak is driven by intermediates.
        big = MemoryBreakdown(
            parameters=28_000_000_000,
            gradients=28_000_000_000,
            optimizer_states=56_000_000_000,
            optimizer_intermediates=28_000_000_000,
            activations_forward=1_000_000_000,
            activations_backward=1_000_000_000,
        )
        assert big.peak_estimate <= big.total

    def test_peak_estimate_never_exceeds_total_for_random_components(self) -> None:
        rng = random.Random(42)
        for _ in range(50):
            bd = MemoryBreakdown(
                parameters=rng.randint(0, 10**9),
                gradients=rng.randint(0, 10**9),
                optimizer_states=rng.randint(0, 10**9),
                optimizer_intermediates=rng.randint(0, 10**9),
                activations_forward=rng.randint(0, 10**9),
                activations_backward=rng.randint(0, 10**9),
                master_weights=rng.randint(0, 10**9),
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
        # total includes optimizer_intermediates, so the optimizer phase
        # drives the peak and both bounds coincide.
        assert bd.peak_estimate == bd.total

    def test_per_layer_memory_not_included_in_total_or_peak(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=100,
            optimizer_states=200,
            activations_forward=50,
            per_layer_memory={"0": 160, "1": 160},
        )
        assert bd.total == 100 + 100 + 200 + 50
        # No backward_peak: the fallback backward term is
        # activations_forward + gradients (50 + 100) = 150, which drives the
        # peak over the optimizer step (100 + 0).
        assert bd.peak_estimate == 100 + 200 + 150
        assert bd.per_layer_memory == {"0": 160, "1": 160}

    def test_backward_peak_defaults_to_none(self) -> None:
        bd = MemoryBreakdown()
        assert bd.backward_peak is None

    def test_peak_estimate_uses_backward_peak_when_available(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=50,
            optimizer_states=200,
            optimizer_intermediates=50,
            activations_forward=50,
            activations_backward=50,
            master_weights=10,
            backward_peak=600,
        )
        # backward_peak is available → it replaces the naive
        # activations_forward + activations_backward sum (100) as the
        # backward-phase term; optimizer phase = 50 + 50 = 100.
        expected = 100 + 10 + 200 + 600
        assert bd.peak_estimate == expected

    def test_peak_estimate_prefers_backward_peak_over_larger_naive_sum(self) -> None:
        # An attention-heavy fp32 transformer at b8@800² input: the naive
        # activations_forward + activations_backward sum (2661 MB) is a
        # cumulative saved-tensor total, not a peak — the liveness-simulated
        # backward_peak (557 MB) is the accurate backward-phase resident set
        # and must win even though it is smaller.
        bd = MemoryBreakdown(
            parameters=158,
            gradients=158,
            optimizer_states=316,
            optimizer_intermediates=158,
            activations_forward=551,
            activations_backward=2110,
            master_weights=0,
            backward_peak=557,
        )
        # optimizer phase = 158 + 158 = 316 < 557 → backward_peak drives peak.
        expected = 158 + 0 + 316 + 557
        assert bd.peak_estimate == expected
        # and it must stay below the old conservative bound.
        assert bd.peak_estimate < 158 + 0 + 316 + (551 + 2110)

    def test_peak_estimate_falls_back_to_old_formula_when_backward_peak_none(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=200,
            optimizer_states=200,
            optimizer_intermediates=100,
            activations_forward=50,
            activations_backward=50,
            master_weights=10,
            backward_peak=None,
        )
        # backward_peak is None → the fallback backward term
        # (activations_forward + gradients = 50 + 200 = 250) loses to the
        # optimizer phase (200 + 100 = 300), which drives the peak.
        expected = 100 + 10 + 200 + 300
        assert bd.peak_estimate == expected

    def test_peak_estimate_ignores_zero_backward_peak(self) -> None:
        bd = MemoryBreakdown(
            parameters=100,
            gradients=200,
            optimizer_states=200,
            optimizer_intermediates=100,
            activations_forward=50,
            activations_backward=50,
            master_weights=10,
            backward_peak=0,
        )
        # backward_peak == 0 contributes nothing; optimizer phase drives peak.
        expected = 100 + 10 + 200 + 300
        assert bd.peak_estimate == expected

    def test_peak_estimate_includes_platform_overhead(self) -> None:
        # The padding term is additive on top of the phase model: it models
        # the always-resident platform workspace (CUDA context / kernel
        # workspaces) that the component sum cannot express.
        bd = MemoryBreakdown(
            parameters=100,
            gradients=200,
            optimizer_states=200,
            optimizer_intermediates=100,
            activations_forward=50,
            activations_backward=50,
            master_weights=10,
            platform_overhead=256 * 1024**2,
        )
        assert bd.peak_estimate == 100 + 10 + 200 + 300 + 256 * 1024**2

    def test_total_excludes_platform_overhead(self) -> None:
        # total stays the pure model-component worst-case sum; the padding is
        # a peak-only allowance, so docs must cite peak_estimate for it.
        bd = MemoryBreakdown(
            parameters=100,
            gradients=200,
            optimizer_states=200,
            optimizer_intermediates=100,
            activations_forward=50,
            activations_backward=50,
            master_weights=10,
            platform_overhead=512,
        )
        assert bd.total == 100 + 200 + 200 + 100 + 50 + 50 + 10
        # peak = static (310) + max(forward 50, backward 250, step 300) + padding.
        assert bd.peak_estimate == 100 + 10 + 200 + 300 + 512

    def test_peak_estimate_with_padding_can_exceed_total(self) -> None:
        # With the padding active the peak is no longer bounded by total —
        # the padding models per-device platform overhead (CUDA context,
        # kernel workspaces) that is not a model component. This is the
        # documented semantic change; total remains the pure component sum.
        bd = MemoryBreakdown(
            parameters=100,
            gradients=100,
            optimizer_states=200,
            platform_overhead=10_000,
        )
        assert bd.total == 400
        assert bd.peak_estimate == 400 + 10_000
        assert bd.peak_estimate > bd.total
