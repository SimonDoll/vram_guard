"""Unit tests for :func:`vram_guard.core.backward.compute_backward_peak`.

``forward_order`` follows live-set semantics: it is the per-layer activation
bytes live at the backward start (the tracker's live set at the forward
peak), so ``sum(activation for _, activation in forward_order)`` equals the
forward peak — not the sum of all leaf outputs. Layers whose activations are
not simultaneously alive at the forward peak are absent from ``forward_order``
and their gradients are not accumulated by the reverse simulation.
"""

from __future__ import annotations

import pytest
import torch

from tests._fixtures import build_nonuniform_model
from vram_guard._types import MemoryBreakdown
from vram_guard.core.backward import compute_backward_peak
from vram_guard.core.engine import per_layer_gradient_memory

# ---------------------------------------------------------------------------
# Uniform layers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("forward_order", "grads", "expected"),
    [
        # 2 layers, both live at the forward peak: peak is the live-activation total.
        ([("L0", 1024), ("L1", 1024)], {"L0": 512, "L1": 512}, 2048),
        # 3 layers, all live at the forward peak: same property holds.
        ([("a", 100), ("b", 100), ("c", 100)], {"a": 50, "b": 50, "c": 50}, 300),
    ],
)
def test_uniform_peak_is_full_activation_sum(forward_order, grads, expected) -> None:
    assert compute_backward_peak(forward_order, grads) == expected


def test_uniform_layers_peak_equals_uniform_approximation() -> None:
    # When every live layer has equal activation and gradient bytes, the
    # backward peak coincides with the uniform approximation (A + G) // 2.
    result = compute_backward_peak([("L0", 512), ("L1", 512)], {"L0": 512, "L1": 512})
    assert result == (512 + 512 + 512 + 512) // 2
    assert result == 1024


# ---------------------------------------------------------------------------
# Non-uniform layers
# ---------------------------------------------------------------------------


def test_nonuniform_backward_peak_exceeds_uniform_estimate() -> None:
    # Plan acceptance scenario: (A + G) / 2 = (1152 + 576) / 2 = 864; the
    # simulated backward peak is higher because the big layer's activation
    # coexists with gradients accumulated from already-processed layers.
    result = compute_backward_peak([("small", 128), ("big", 1024)], {"small": 64, "big": 512})
    assert result == 1152
    assert result > 864


def test_simple_model_live_set_backward_peak_is_880() -> None:
    # build_simple_model on (2, 10): Linear(10,20) -> ReLU -> Linear(20,1).
    # Tracker forward peak is 320: layers '0' (160 B) and '1' (160 B) are
    # simultaneously alive, while the final layer's 8 B output is not. The
    # live-set forward_order is [('0', 160), ('1', 160)] (sum 320 == forward
    # peak); layer '2' is absent, so its 84 B gradient is dropped from the
    # reverse walk and the peak lowers from the full-order 964 to 880 — the
    # intended moderate unification.
    forward_order = [("0", 160), ("1", 160)]
    per_layer_grads = {"0": 880, "2": 84}
    assert sum(activation for _, activation in forward_order) == 320
    result = compute_backward_peak(forward_order, per_layer_grads)
    assert result == 880


def test_nonuniform_fixture_backward_peak_exceeds_uniform_approximation() -> None:
    # build_nonuniform_model on input (2, 10): Linear(10,64) -> Linear(64,64)
    # -> Linear(64,1024) -> Linear(1024,10). At the forward peak only layers
    # '1' (512 B) and '2' (8192 B) are simultaneously alive (live-set sum 8704
    # == forward peak); '0' and '3' activations are not. Per-layer gradients
    # still cover every layer: 2816, 16640, 266240, 41000 (G = 326696). The
    # live-set backward peak (282880) is lower than the full-order 326696 —
    # the intended moderate unification — and still exceeds the uniform
    # approximation (A + G) // 2 = 167700.
    model = build_nonuniform_model()
    forward_order = [("1", 512), ("2", 8192)]
    per_layer_grads = per_layer_gradient_memory(model)
    assert per_layer_grads == {"0": 2816, "1": 16640, "2": 266240, "3": 41000}
    assert sum(activation for _, activation in forward_order) == 8704
    result = compute_backward_peak(forward_order, per_layer_grads)
    uniform_approximation = (sum(a for _, a in forward_order) + sum(per_layer_grads.values())) // 2
    assert result == 282_880
    assert result > uniform_approximation


def test_per_layer_gradient_memory_default_matches_dtype_none_and_differs_from_bf16() -> None:
    # For an fp32 model, per_layer_gradient_memory(model) must equal
    # per_layer_gradient_memory(model, dtype=None) (both use p.element_size(),
    # i.e. fp32) and must DIFFER from per_layer_gradient_memory(model,
    # dtype=torch.bfloat16). This proves the stored-precision profiler path
    # must call per_layer_gradient_memory with dtype=None (not param_dtype),
    # otherwise backward_peak would undercount gradients relative to the
    # fp32 grads term in the breakdown.
    model = build_nonuniform_model()
    default = per_layer_gradient_memory(model)
    none_dtype = per_layer_gradient_memory(model, dtype=None)
    bf16 = per_layer_gradient_memory(model, dtype=torch.bfloat16)
    assert default == none_dtype
    assert default != bf16
    # bf16 gradients are exactly half the fp32 bytes.
    assert bf16 == {name: b // 2 for name, b in default.items()}


def test_nonuniform_fixture_backward_peak_drives_peak_estimate() -> None:
    # The fixture's live-set simulated backward peak (282880, see the test
    # above) exceeds both the forward phase (activations_forward +
    # activations_backward = 18592) and the optimizer phase (gradients +
    # optimizer_intermediates = 150000), so peak_estimate must select the
    # backward peak.
    bd = MemoryBreakdown(
        parameters=100,
        gradients=100_000,
        optimizer_states=200,
        optimizer_intermediates=50_000,
        activations_forward=9_296,
        activations_backward=9_296,
        master_weights=10,
        backward_peak=282_880,
    )
    assert bd.peak_estimate == 100 + 10 + 200 + 282_880


def test_saved_tensor_residency_backward_peak() -> None:
    # Option C: the backward peak is simulated over the deduplicated saved-tensor
    # residency (build_simple_model: 0: 880, 1: 160, 2: 80 = 1120), which all
    # coexist at the backward start. The reverse walk frees each layer's saved
    # tensors and adds its gradient: layer 2 frees 80 and adds its 84 B gradient
    # (1040 + 84 = 1124) -> peak. Gradients for ReLU (layer 1) are zero.
    residency = [("0", 880), ("1", 160), ("2", 80)]
    grads = {"0": 880, "1": 0, "2": 84}
    assert sum(b for _, b in residency) == 1120
    result = compute_backward_peak(residency, grads)
    assert result == 1124
    assert result >= sum(b for _, b in residency)


def test_saved_tensor_residency_peak_is_resident_total_when_gradients_small() -> None:
    # When accumulated gradients never exceed the resident saved tensors freed,
    # the backward peak is simply the saved-tensor total resident at backward
    # start — the dominant term for deep transformers (DETR-style).
    residency = [("L0", 100), ("L1", 100), ("L2", 100)]
    grads = {"L0": 10, "L1": 10, "L2": 10}
    assert compute_backward_peak(residency, grads) == 300


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_forward_order_returns_zero() -> None:
    assert compute_backward_peak([], {}) == 0


def test_empty_forward_order_with_gradients_returns_zero() -> None:
    # Gradient entries for layers not live at the forward peak contribute no
    # activation bytes and are never visited by the reverse walk, so the peak
    # stays zero.
    assert compute_backward_peak([], {"ghost": 64}) == 0


def test_single_layer_peak_is_activation_sum() -> None:
    # A single live layer: its activation coexists alone before backward
    # starts, and its gradient never coexists with any other activation.
    result = compute_backward_peak([("only", 512)], {"only": 256})
    assert result == 512


def test_missing_gradient_key_contributes_zero() -> None:
    # "a" has no gradient entry, so its gradient contributes zero bytes.
    result = compute_backward_peak([("a", 100), ("b", 200)], {"b": 50})
    assert result == 300


def test_shared_module_gradient_counted_once() -> None:
    # "tied" appears twice (shared weights used at two points in the forward).
    # Its gradient is allocated once: peak = 250 resident - 100 freed + 200 grad = 350.
    result = compute_backward_peak([("tied", 100), ("a", 50), ("tied", 100)], {"tied": 200, "a": 10})
    assert result == 350


def test_zero_byte_activation_allowed() -> None:
    # A zero-byte live activation is legal; it frees nothing and contributes
    # nothing to the peak.
    result = compute_backward_peak([("empty", 0), ("real", 128)], {"empty": 32, "real": 32})
    assert result == 128


# ---------------------------------------------------------------------------
# Sharded simulation (distributed strategies)
# ---------------------------------------------------------------------------


def test_sharding_activations_and_gradients_scales_peak_exactly() -> None:
    # Tensor/pipeline parallelism shard activations AND gradients by the same
    # factor, so the per-rank backward peak is the unsharded peak divided by
    # the world size (the max of a uniformly scaled sum scales exactly).
    forward_order = [("big_last", 1024), ("rest1", 100), ("rest2", 100)]
    grads = {"big_last": 2000, "rest1": 50, "rest2": 50}
    full = compute_backward_peak(forward_order, grads)
    sharded = compute_backward_peak(
        [(name, bytes_ // 2) for name, bytes_ in forward_order],
        {name: bytes_ // 2 for name, bytes_ in grads.items()},
    )
    assert full == 2100
    assert sharded == full // 2


def test_sharding_gradients_only_is_not_scalar_division_of_peak() -> None:
    # ZeRO-2/3 and FSDP shard gradients but not activations. Sharding the
    # gradient inputs is NOT the same as dividing the unsharded peak: the
    # activation term stays full, so the peak can flip to the
    # activation-dominated regime. A naive backward_peak // 2 would report
    # 1050 while the true per-rank peak is 1224.
    forward_order = [("big_last", 1024), ("rest1", 100), ("rest2", 100)]
    grads = {"big_last": 2000, "rest1": 50, "rest2": 50}
    full = compute_backward_peak(forward_order, grads)
    sharded = compute_backward_peak(
        forward_order,  # activations stay full (not sharded)
        {name: bytes_ // 2 for name, bytes_ in grads.items()},
    )
    assert full == 2100
    assert full // 2 < sharded < full
    assert sharded == 1224  # the live-activation coexistence now dominates


# ---------------------------------------------------------------------------
# Negative byte values
# ---------------------------------------------------------------------------


def test_negative_activation_bytes_raise_value_error() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        compute_backward_peak([("L0", -1)], {})


def test_negative_gradient_bytes_raise_value_error() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        compute_backward_peak([("L0", 10)], {"L0": -5})


def test_negative_gradient_for_unreferenced_module_raises() -> None:
    # Validation covers every gradient entry, even ones absent from forward_order.
    with pytest.raises(ValueError, match="non-negative"):
        compute_backward_peak([("L0", 10)], {"ghost": -5})
