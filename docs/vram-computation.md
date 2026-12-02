# VRAM Computation

How `vram_guard` estimates the training memory footprint of a PyTorch `nn.Module`.

## Overview

Models are instantiated on `torch.device("meta")`, using near-zero real RAM. Memory requirements are calculated analytically:
- **Forward activations**: Tracked via dispatch-mode exact last-use storage liveness.
- **Backward activations & peak**: Simulated analytically or via autograd hooks.
- **Static components**: Derived directly from tensor shapes, dtypes, and optimizer configs.

---

## Dispatch-Level Tracking (ATen)

Both activation paths below are measured by hooking PyTorch's *dispatch* layer
rather than tracing the model's Python code.

**What ATen is.** ATen is PyTorch's underlying C++ tensor library — the layer at
which every tensor operation is actually implemented and dispatched. High-level
Python calls (`x + y`, `torch.matmul`, `F.linear`, `nn.MultiheadAttention`) all
lower to ATen ops (`add`, `mm`, `softmax`, `bmm`, ...) before a kernel runs.
`TorchDispatchMode` hooks into PyTorch's dispatcher, so vram_guard observes
exactly the ops a model executes at runtime — the same granularity as the real
kernel launch graph — regardless of how the Python code is structured.

This is used in two places:

- **Forward liveness** (`core/trace_liveness.py`): `TraceLivenessTracker`
  records every ATen op dispatched during the tracked forward and replays the
  trace to compute exact last-use storage liveness.
- **Backward saved-tensor estimation** (`core/backward.py`): the
  `_SdpaRecomputeMarker` dispatches alongside the meta forward to live-mark
  attention-matrix storages that a fused kernel would recompute, keeping them
  out of the saved-tensor byte count.

**Why not `torch.fx`?** Versions before 0.3.0 traced the model with the public
`torch.fx` module and derived liveness from the resulting consumer graph.
Dispatch-level tracking replaces that approach for three reasons:

- **Fidelity.** FX symbolically traces the Python module structure, not the ops
  actually dispatched at runtime. Data-dependent control flow, custom
  `autograd.Function`s, and dynamic shapes either break tracing or force a
  conservative dynamic fallback — the source of the old "dynamic-fallback
  upper bound" over-prediction. Dispatch-mode tracking sees every ATen op the
  forward pass really runs, so storage liveness is exact (true last use,
  including intra-module frees) with no fallback ceiling.
- **Granularity.** An FX graph is a static call graph between modules and
  Python-level calls; it cannot see the intermediate storages allocated and
  freed *inside* a module's forward, so liveness had to be inferred from
  consumer edges. ATen dispatch records every intermediate op, so each
  storage's last use is measured, not inferred.
- **Robustness.** Symbolic tracing can fail or silently diverge on real models.
  Dispatch-mode tracking wraps the actual execution and never needs to
  reconstruct a graph — the trace *is* what ran.

**Private torch APIs.** Both engines rely on underscore-prefixed (private)
PyTorch modules: `torch.utils._python_dispatch` (`TorchDispatchMode`,
`_push_mode`, `_pop_mode`) and `torch.utils._pytree` (`tree_map_only`). These
are not part of PyTorch's public API and may change or move between releases;
vram_guard pins their behavior with the test suite and isolates all usage in
`core/trace_liveness.py` / `core/backward.py`, so a compatibility fix stays
contained to one place.

---

## Memory Components

`MemoryBreakdown` tracks byte counts across the following components:

### Parameters

$$\text{Memory}_{\text{params}} = \sum_{p \in \text{params}} \text{numel}(p) \times \text{element\_size}(p)$$

```python
sum(p.numel() * p.element_size() for p in model.parameters())
```

- **Standard Dtypes**: Counted at storage size (e.g., 4 B for float32, 2 B for float16/bfloat16).
- **Int4 / 4-bit Packing**: Accounts for 2 elements per container byte ($0.5\text{ B / element}$).
- **Quantization Metadata**: Adds per-block scales (e.g., 4 B float32 scale per 128 elements).

### Buffers

$$\text{Memory}_{\text{buffers}} = \sum_{b \in \text{buffers}} \text{numel}(b) \times \text{element\_size}(b)$$

```python
sum(b.numel() * b.element_size() for b in model.buffers())
```

- Covers persistent non-parameter tensors registered via `register_buffer` (e.g., BatchNorm running statistics, RoPE frequency tables, fixed position embeddings).
- Counted at storage size as always-resident static memory on the device.
- Per-rank and **never sharded** by any distributed strategy.

### Gradients

$$\text{Memory}_{\text{grads}} = \sum_{p \in \text{trainable}} \text{numel}(p) \times \text{element\_size}(p)$$

```python
sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
```

- Only parameters with `requires_grad=True` are counted. Frozen weights (e.g., base weights in LoRA/QLoRA) are excluded ($0\text{ B}$).
- Quantized-but-trainable weights produce float32 gradients in autograd ($4\text{ B / element}$).

### Optimizer States

Memory for optimizer state buffers maintained across training steps:

| Optimizer | State Model | Bytes / Trainable Element |
|---|---|---|
| `adamw` / `adam` | Two float32 moment buffers | `8` |
| `sgd` | One float32 momentum buffer | `4` |
| `adafactor` | Factored second moments | Shape-dependent |
| `adamw_8bit` | Two 8-bit states + float32 block scales | $\approx 2 + \frac{8}{2048}$ |

**Formulas by Optimizer:**

- **Adam / AdamW**:
  ```python
  8 * sum(p.numel() for p in model.parameters() if p.requires_grad)
  ```
- **SGD (with momentum)**:
  ```python
  4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
  ```
- **Adafactor**:
  ```python
  # For parameter shape (d_0, ..., d_{n-1}):
  4 * (d_0 * ... * d_{n-2} + d_{n-1}) if n >= 2 else 4 * numel
  ```
- **8-bit AdamW**:
  ```python
  2 * numel + 8 * ceil(numel / 2048)
  ```

*Note: Optimizer state sizes depend on the optimizer's internal representation, not the parameter storage dtype.*

### Optimizer Intermediates

Temporary buffers allocated during the optimizer update step:

- `adam` / `adamw`: **4 B / elem** (1.0× gradient size temp buffer for non-fused/foreach paths).
- `adafactor`: **4 B / elem** (1.0× gradient size temp buffer).
- `adamw_8bit`: **0 B / elem** (in-place float32 update via bitsandbytes).
- `sgd`: **0 B / elem** (in-place momentum update).

### Activations (Forward)

Measured by `TraceLivenessTracker`, which intercepts every ATen operation (see [Dispatch-Level Tracking (ATen)](#dispatch-level-tracking-aten)) and computes exact last-use storage liveness.

- **Peak Coexistence**: Measures the maximum simultaneous live storage during forward execution.
- **Storage Aliasing**: Views (`view`, `transpose`, `expand`, `as_strided`, slices) sharing storage are counted once at maximum observed size and freed on final use.
- **Branching Topologies**: Shared tensors (e.g., skip connections, QKV projections) are deduplicated.
- **Saved Tensors**: Tensors retained for the backward pass are pinned into the live set.
- **Input Batch**: Excluded by default; included if `include_input_in_peak=True` (`--include-input-in-peak`).
- **Per-Layer Metrics**: Tracks layer attribution for `vguard profile --per-layer`.

### Attention Kernel Accounting

Attention memory saving depends on the kernel executed:

- **Math Path (`SDPBackend.MATH`)**: Saves the $[B, H, N, N]$ attention matrix for backward.
- **Flash / Memory-Efficient Kernels**: Recomputes the attention matrix during backward (not saved).
- **Default**: `vram_guard` assumes Flash / Memory-Efficient attention (matrix recomputed).
- **Flag**: Pass `--no-flash-attn` (`no_flash_attn=True`) to force conservative math-path accounting (matrix counted as saved).

### Activations (Backward)

Saved tensors retained by autograd for gradient computation:

- Deduplicated by storage identity (`id(t.untyped_storage())`).
- Parameters and persistent buffers are excluded (counted under static memory).
- Measured via autograd hooks (`backward_mode="cpu"`) or estimated analytically (`backward_mode="meta"`); the meta path runs the `_SdpaRecomputeMarker` dispatch mode (see [Dispatch-Level Tracking (ATen)](#dispatch-level-tracking-aten)) to exclude attention matrices a fused kernel recomputes.

### Backward Peak

Simulates layer-by-layer reverse execution order to compute maximum coexistence of saved tensors and accumulating gradients:

$$\text{For each layer } i \text{ (in reverse order)}: \quad \text{Memory}_i = \text{Remaining Saved Tensors}_i + \text{Accumulated Gradients}_i$$

$$\text{Backward Peak} = \max_i (\text{Memory}_i)$$

- Uniform layers peak at roughly $\frac{\text{saved tensors} + \text{gradients}}{2}$.
- Non-uniform architectures (e.g., alternating large/small layers) are simulated step-by-step to find the exact peak.

---

## Total vs. Realistic Peak

```python
total = (
    parameters
    + buffers
    + gradients
    + optimizer_states
    + optimizer_intermediates
    + activations_forward
    + activations_backward
    + master_weights
)

peak_estimate = (
    parameters
    + buffers
    + master_weights
    + optimizer_states
    + max(
        activations_forward,
        backward_peak if backward_peak is not None else activations_forward + gradients,
        gradients + optimizer_intermediates,
    )
    + platform_overhead
)
```

- **`total`**: Upper bound sum of all components assuming worst-case simultaneous allocation.
- **`peak_estimate`**: Realistic peak based on non-overlapping execution phases:
  - **Forward Phase**: `activations_forward` (includes pinned saved tensors).
  - **Backward Phase**: `backward_peak` (or `activations_forward + gradients` fallback).
  - **Optimizer Phase**: `gradients + optimizer_intermediates`.

### Platform Overhead

Models non-freed per-device workspace (e.g., CUDA context, driver allocations):
- **Default**: 256 MiB (`--platform-overhead 256MiB`; set to `0` to disable).
- Added to `peak_estimate` only (scaled per rank).
- Validated tolerance: Over-predicts by at most $\sim 20\%$ (meta mode) or $\sim 25\%$ (CPU mode).

---

## Distributed Sharding

When using `--distributed-strategy` with `world_size > 1`, reported metrics are per-rank:

| Strategy | Sharded Components | Activation Sharding |
|---|---|---|
| **ZeRO-1** | `optimizer_states`, `optimizer_intermediates` | Full (unsharded) |
| **ZeRO-2** | `optimizer_states`, `optimizer_intermediates`, `gradients` | Full (unsharded) |
| **ZeRO-3 / FSDP** | `parameters`, `gradients`, `optimizer_states`, `optimizer_intermediates` | Full (unsharded) |
| **Tensor Parallelism (TP)** | All static components ($\div \text{world\_size}$) | Divided by `world_size` |
| **Pipeline Parallelism (PP)** | Per-stage layer subsets | Divided across stages |

- **Backward Peak**: Re-simulated on sharded tensors rather than scaled down linearly.
- **Cluster Aggregates**: `cluster_total = total * world_size` and `cluster_peak_estimate = peak_estimate * world_size`.
- **Communication Buffer**: ZeRO-1/2/3 add a fixed 16 MiB communication buffer (`_COMMUNICATION_BUFFER_BYTES`) to the per-rank `optimizer_states` for gradient/state all-reduces.
- **FSDP Transient Overhead**: FSDP full-shard adds back the largest module's parameter bytes (recursive over its subtree) to `parameters` as the transient re-materialization overhead of unsharding each wrap unit during forward/backward.
- **Model Buffers**: Buffers are per-rank and never sharded by any strategy.

---

## FLOPs

Forward-pass FLOPs are measured via `FlopCounterMode` and recorded in `MemoryBreakdown.flops`.

---

## Worked Example

A model with 241 float32 parameters (964 B), all trainable, profiled with AdamW, meta backward mode, and default 256 MiB platform overhead:

| Component | Bytes | Derivation |
|---|---|---|
| Parameters | 964 | 241 elements × 4 B |
| Gradients | 964 | 241 elements × 4 B (all trainable) |
| Optimizer States | 1,928 | 8 B × 241 elements (AdamW) |
| Optimizer Intermediates | 964 | 4 B × 241 elements (1.0× gradients) |
| Activations (Forward) | 320 | Measured via hooks |
| Activations (Backward) | 240 | Meta saved-tensor estimate |
| Backward Peak | 964 | Backward simulation |
| Platform Overhead | 268,435,456 | Default 256 MiB padding (peak only) |
| **Total** | **5,380** | Sum of components (excludes overhead) |
| **Realistic Peak** | **268,440,276** | Phase max + 256 MiB overhead ($\pm 20\%$) |

*Pass `--platform-overhead 0` to view the raw compute peak (4,820 B).*

---

## Limitations

- Training memory estimation only (no inference-only mode).
- No per-tensor quantization variation within a single layer.
- Backward peak is an analytical simulation rather than hardware measurement.
