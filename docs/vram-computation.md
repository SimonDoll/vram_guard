# VRAM computation

How vram_guard estimates the training memory footprint of an `nn.Module`.

## Meta-device approach

The model is built on `torch.device("meta")`, so every parameter and intermediate tensor is shape-only. A model with billions of parameters uses near-zero real RAM. The memory figures are computed analytically, not by allocation.

The profiler runs a simulated forward pass under a dispatch-mode activation tracker that computes exact last-use storage liveness, and computes the analytical memory requirements for the backward pass.

## The components

`MemoryBreakdown` carries byte counts for `parameters`, `gradients`, `optimizer_states`, `optimizer_intermediates`, `master_weights` (when enabled), `activations_forward`, and `activations_backward` (when a backward mode is active).

### Parameters

```python
sum(p.numel() * p.element_size() for p in model.parameters())
```

Every parameter is counted with its dtype size (4 B for float32).

#### Quantized Parameters (Int8, Int4, FP8)

For quantized models (e.g. `bitsandbytes`, `AWQ`, `GPTQ`, or native PyTorch Int8/FP8), parameters are auto-detected and calculated with specialized models:

- **4-bit / Int4 Packing**: PyTorch lacks a native `torch.int4` dtype and packs two 4-bit elements into a single 8-bit container byte. `vram_guard` accounts for this packing ($0.5\text{ B / element}$) rather than raw container size.
- **Quantization Metadata Overhead**: Includes per-block scale metadata ($4\text{ B}$ float32 scale per 128 elements).

### Gradients

```python
sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
```

Same sum, but only for parameters with `requires_grad=True`. Frozen params are excluded. Quantized-but-trainable parameters (int8, int4, fp8) are an exception: autograd produces float32 gradients regardless of the parameter's storage dtype, so they are counted at 4 bytes per *original* element instead of their storage size. The common QLoRA case (quantized weights frozen) is excluded entirely by the `requires_grad` filter.

### Optimizer states

The profiler supports a small set of common optimizers. Each has a documented,
analytical state model:

| Optimizer | State model | Bytes per trainable element (typical) |
|-----------|-------------|----------------------------------------|
| `adamw` / `adam` | Two float32 moment buffers | `8` |
| `sgd` | One float32 momentum buffer | `4` |
| `adafactor` | Factored second-moment vectors | depends on tensor shape |
| `adamw_8bit` | Two 8-bit quantized states + float32 block scales | `~2 + 8/2048` |

For `adamw` and `adam`:

```python
8 * sum(p.numel() for p in model.parameters() if p.requires_grad)
```

For `sgd` (with momentum):

```python
4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
```

For `adafactor`, an `n`-dimensional parameter with `shape = (d_0, ..., d_{n-1})`
uses a factored second moment:

```python
4 * (d_0 * ... * d_{n-2} + d_{n-1})   # when n >= 2
4 * numel                               # when n == 1
```

For `adamw_8bit`, each trainable parameter contributes two 8-bit states plus one
float32 scale per 2048-element block per state:

```python
2 * numel + 8 * ceil(numel / 2048)
```

These are fixed byte counts, not dtype-scaled, because optimizer states are
stored in their own representation regardless of the parameter dtype.

### Activations (forward)

Measured by `TraceLivenessTracker`, a `torch.utils._python_dispatch.TorchDispatchMode` that intercepts **every ATen operation dispatched during the forward pass** and computes the deterministic last-use storage liveness. The profiler records each dispatched op's identity, input/output storage keys, byte sizes, alias/in-place classification, module-invocation label, and sequence index, then replays the trace to free each storage exactly when its final consumer runs. The reported `activations_forward` is the peak coexistence of live storage across the forward pass — not the sum of all outputs, and not a module-granularity approximation.

This dispatch-level model is exact for **all** operations, not just leaf-module boundaries: residual adds, `view`/`reshape`/`transpose`, `cat`/`split`, matrix multiplications, activations, and every other op dispatched inside the model are each a liveness event. Because freeing is modeled at true last-use, a tensor is released the moment its last consumer has read it, even when that happens *inside* a module — the coarse module/consumer-boundary freeing that inflated the old FX/refcount estimator is gone.

A few properties of the accounting:

- **Storage-level aliasing.** The live set is keyed by storage identity. Views that alias one storage (`view`, `transpose`, `expand`, `as_strided`, slices) share a single entry counted at its maximum observed bytes, and the alias group is never freed before its final known use.
- **Branching topologies.** In a residual or attention model, a shared tensor (a skip-connection input, a query/key/value projection) is counted once while it feeds multiple consumers, not once per consumer.
- **Per-layer attribution.** The tracker pushes a leaf-module invocation stack during the forward, so every produced storage is attributed to the module that produced it. `per_layer_memory()` gives the accumulated produced-output bytes per module; `per_layer_live_at_peak()` gives per-module live bytes at the forward peak in execution order. Both surface via `vguard profile --per-layer`; see [per-layer-and-peft.md](per-layer-and-peft.md).
- **Conservative uncertainty policy.** Dispatch coverage, aliasing, mutation, custom autograd functions, or other uncertain/in-place ops never silently lower the estimate. When the tracker cannot prove a safe last-use bound it retains the affected storage conservatively, records a note in `conservative_notes`, sets `used_conservative_fallback`, and the report flags `activations_forward` as a conservative upper bound. It never returns a lower number than a safe analysis would.

`activations_forward` includes the tensors autograd saves for the backward pass. The profiler wraps the tracked forward in `torch.autograd.graph.saved_tensors_hooks` (`TraceLivenessTracker.saved_tensors_context`); each saved tensor is pinned into the live set (union semantics, so a tensor that is both a live op output and a saved tensor counts once). Autograd keeps saved tensors allocated through the forward (they are consumed only during backward), so the forward peak includes them. Parameter and buffer storages are excluded (always-resident static memory counted by `parameters`), and the external input batch is excluded unless `include_input_in_peak` is set (see below). Gradient-checkpointing segments install their own inner saved-tensor hooks that shadow the tracker's for the segment, so a checkpointed segment's internal saves are neither pinned nor retained, while the boundary output saved by the downstream consumer is pinned.

The model's external input batch is excluded from the forward peak by default: the profiler records the input's storage keys (`TraceLivenessTracker.register_external_inputs`) and the saved-tensor pin skips them; the input only enters the forward peak when the user opts in. For input-heavy models where the batch is a significant resident allocation, pass `include_input_in_peak=True` (CLI: `--include-input-in-peak`) to pin the input tensors into the live set for the whole forward via `TraceLivenessTracker.add_model_inputs`. The backward peak is unaffected by this flag: the external input is always a saved tensor, so it is already resident in the backward-pass simulation.

### Activations (backward)

The tensors autograd saves for the backward pass. Measured by `estimate_saved_tensors_cpu` via `torch.autograd.graph.saved_tensors_hooks` on a real forward+backward pass (`backward_mode="cpu"`, error margin ±5%), or estimated analytically from the saved-tensor shapes by `estimate_saved_tensors_meta` (`backward_mode="meta"`, error margin ±15%). The estimate is reported with its error margin; if estimation fails, the count falls back to 0 and a note is attached to the report.

`activations_backward` is the deduplicated saved-tensor footprint: aliased views of the same storage are counted once, by storage identity (`id(t.untyped_storage())`). Parameter and buffer storages are excluded: autograd saves weights and running statistics for the backward pass, but they are always-resident static memory counted by the `parameters` / `optimizer_states` components, so folding them into the activation footprint would double-count. It is still not the backward-pass peak: during the backward pass, activations are freed layer by layer while gradients accumulate, so they do not all coexist at full size. The backward peak is simulated separately (see below).

### Attention kernel accounting

Attention is the one place where what a training run *saves* for the backward pass depends on which kernel executes, not on the math. On a real GPU, `scaled_dot_product_attention` (SDPA) is a single fused op; on the meta device it runs the *math decomposition* — a sequence of ordinary primitives (matmul, `transpose`, `_safe_softmax`, `view`/`clone`), none of which carries the SDPA name. The `_safe_softmax` op is the SDPA signature in the dispatch trace: it only appears inside SDPA math decompositions (`torch.softmax` never dispatches it).

The kernel choice changes what is saved:

- **Math path** (`SDPBackend.MATH`, and any execution of the math decomposition): the softmax output — the `[B, H, N, N]` attention-probability matrix — is genuinely *saved* for the backward pass, because the softmax gradient needs it.
- **Flash / memory-efficient kernels** (modern GPUs): the kernel *recomputes* the attention matrix in backward instead of saving it. The saving is one `[B, H, N, N]` float32 matrix per attention head per layer.

vram_guard detects SDPA ops in the dispatch trace — ops whose name starts with `_scaled_dot_product` (the fused flash/mem-efficient kernel variants, including `_scaled_dot_product_flash_attention_for_cpu`) or that are exactly `_safe_softmax` (the meta/math signature) — and models the attention matrix as **recomputed by default**, matching what the flash/mem-efficient kernel does on a real GPU. The marked storages are excluded from the tracker's saved-tensor pin (they do not inflate `activations_forward`) and from the meta saved-tensor estimate (they do not inflate `activations_backward` / `backward_peak`).

Pass `--no-flash-attn` (`ProfileConfig.no_flash_attn=True`) to force the conservative math-path counting — the matrix is counted as saved — for unknown or old targets where flash/mem-efficient eligibility cannot be assumed. The flag is only meaningful with `backward_mode="meta"`: `estimate_saved_tensors_cpu` measures real saves and has no recompute assumption, so combining the flag with `"cpu"` is an error.

Manual attention (matmul + `softmax`) never matches the SDPA detection: `torch.softmax` does not dispatch `_safe_softmax`, so the matrix is always counted as saved — which is correct, because a manual implementation genuinely saves it.

The report surfaces the assumption: `TraceLivenessTracker.used_sdpa_recompute` is True and `sdpa_notes` names the affected ops when any SDPA op ran in recompute mode; the report then carries a consolidated note ("scaled_dot_product_attention: the [B,H,N,N] attention-probability matrix is modeled as recomputed in backward (flash/mem-efficient kernel assumption), not counted as saved. Pass --no-flash-attn to force the conservative math-path counting."). With the flag set, the note instead reads "Conservative SDPA accounting active (--no-flash-attn): ... counted as saved for backward (math-path semantics)."

### Backward peak (non-uniform layers)

The backward pass runs in reverse execution order. Each step frees one layer's saved tensors and produces that layer's gradient; gradients produced by earlier steps persist until the optimizer step. The peak coexistence of remaining resident tensors plus accumulated gradients depends on the *ordering* of layer sizes.

For uniformly sized layers, the backward peak is roughly `(saved tensors + gradients) / 2`. For non-uniform layers it can be much higher: if a small layer is followed by a large one, the small layer's saved tensors are freed early while the large layer's gradient is still being produced, so the large gradient coexists with most of the remaining saved tensors.

`compute_backward_peak` (in `src/vram_guard/core/backward_peak.py`) simulates this exactly. It takes the per-layer saved-tensor residency at the backward start (`estimate_saved_tensors_meta`/`estimate_saved_tensors_cpu`'s `per_layer`: a list of `(module_name, saved_bytes)` pairs in forward execution order whose sum is the deduplicated saved-tensor footprint), plus the per-layer gradient bytes (`per_layer_gradient_memory` in `src/vram_guard/core/engine.py`), then walks the layers in reverse order, per step:

1. Free the current layer's saved tensors.
2. Add the current layer's gradient to the running cumulative.
3. Record the coexistence of remaining saved tensors plus cumulative gradients.

Layers whose only saved tensors were parameters/buffers are absent from the residency; the profiler appends them with zero resident bytes so the walk still accumulates their gradients.

All saved tensors coexist at the backward start, so the peak is at least the saved-tensor footprint; the walk adds each layer's gradient as it is produced. The peak of all steps is the backward peak, carried on `MemoryBreakdown.backward_peak`. When the saved-tensor estimate is unavailable (it carries no per-layer residency), the simulation falls back to the tracker's live-at-forward-peak set (`per_layer_live_at_peak()`).

`backward_peak` feeds `peak_estimate` only. It is exposed in the JSON export as `breakdown.backward_peak` (and `human_readable.backward_peak`, human-readable bytes) and as a "Backward Peak" row in the Markdown report whenever it is available; both are omitted when `backward_peak` is `None`.

### Optimizer intermediates

Temporary buffers allocated during the optimizer update step on top of the
resident gradients. The per-element factors are calibrated from GPU measurement
(`artifacts/gpu/opt-transients.json`, RX 9070 XT / ROCm 7.1 / torch
2.13.0+rocm7.1, byte-exact across two runs):

- `adam` / `adamw`: **4 B/elem** — measured 1.0x gradients (one denominator
  `sqrt` temp for the non-fused and foreach paths; the fused kernel allocates
  none and is not modeled separately).
- `adafactor`: **4 B/elem** — measured 0.9403x, rounded up to 1.0x so the
  estimate never falls below the measured transient.
- `lion`: **4 B/elem** — unmeasured on the calibration GPU
  (`torch.optim.Lion` is absent from the torch 2.13 rocm build); kept
  conservative.
- `adamw_8bit`: **8 B/elem** — unmeasured; kept conservative.
- `sgd`: **0 B/elem** — measured in-place momentum update (transient 0).

### Total & Realistic Peak

```python
total = (
    parameters
    + gradients
    + optimizer_states
    + master_weights
    + activations_forward
    + activations_backward
    + optimizer_intermediates
)

peak_estimate = (
    parameters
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

`MemoryBreakdown.total` is the worst-case capacity-planning upper bound. `MemoryBreakdown.peak_estimate` models the realistic peak VRAM based on PyTorch/HuggingFace execution phases: the always-resident static components plus the maximum over three phases that do not peak simultaneously:

- the forward phase: `activations_forward`, which already contains every tensor autograd retains for the backward pass (saved tensors are pinned into the live set),
- the backward phase: the liveness-simulated `backward_peak` when available; otherwise `activations_forward + gradients` (the forward allocation already contains every saved tensor, and the backward phase can at most hold those plus the accumulated gradients),
- the optimizer phase: gradients plus optimizer update-step temporaries (`gradients + optimizer_intermediates`).

#### Platform overhead padding

Real GPUs hold an always-resident per-device workspace that is not a model component: on ROCm this is the hipBLASLt kernel workspace (~158-215 MiB, measured on an RX 9070 XT / ROCm 7.1 — a live allocation held by the hipBLASLt handle that `empty_cache()` cannot free), and on NVIDIA the CUDA context plays the same role. The workspace sits inside the measured steady-state base on a real GPU, so an estimate that omits it under-predicts the real peak on exactly the models whose components are otherwise exact (see [Real-world accuracy](#real-world-accuracy)).

`ProfileConfig.platform_overhead_bytes` (default 256 MiB; CLI `--platform-overhead`, accepting binary sizes like `--platform-overhead 128MiB`; `0` disables it) models this per-device workspace. The padding is added to `peak_estimate` only — it is exposed as `MemoryBreakdown.platform_overhead` and as a "Platform Overhead" row in the markdown report (and `platform_overhead` in JSON) whenever it is nonzero, but `total` stays the pure model-component sum, so with the padding active `peak_estimate` can exceed `total`. It scales per-rank (`cluster_peak_estimate = peak_estimate * world_size`): every rank owns its own workspace.

The default 256 MiB is a conservative round-up of the measured workspace and covers the worst observed gap with margin (the largest under-prediction with the padding disabled was ViT b8 meta at ~223 MiB); the GPU-validated matrix never under-predicts with it. Tune it per platform — `--platform-overhead 0` on a backend with no workspace, a larger value where drivers reserve more. Actual GPU VRAM may still be slightly higher than `peak_estimate` due to memory fragmentation or unmodeled workspace buffers; `--platform-overhead` is the headroom knob.

### Distributed sharding

With a distributed strategy (`--distributed-strategy`) and `world_size > 1`, every `MemoryBreakdown` value is a per-rank (per-device) estimate. Sharding is split across two layers because the two groups of terms are produced at different points in the pipeline:

- **Static components** (`parameters`, `gradients`, `optimizer_states`, `optimizer_intermediates`, `master_weights`) are derived from the model's shape before the forward pass runs. `apply_sharding` divides them by the world size for exactly the strategies that shard that component: ZeRO-1 shards only optimizer state; ZeRO-2/3 and FSDP shard gradients and optimizer state (FSDP additionally shards parameters); TP and PP shard all of them (each PP stage owns a slice of the layers).
- **Measured activation terms** (`activations_forward`, `activations_backward`, `backward_peak`) are runtime measurements produced by the activation tracker and the saved-tensor estimate after the static model is built. The profiler applies `activation_shard_factors` to them so the final report is per-device:

  - `activations_forward` and `activations_backward` are divided by the world size only for tensor parallelism (hidden-dimension split) and pipeline parallelism (per-stage layers); all other strategies keep them full per rank.
  - `backward_peak` is recomputed by running the backward simulation on the sharded inputs rather than dividing the unsharded peak: the live activations are divided exactly when activations are sharded (TP/PP, so the peak scales exactly with the world size), and the per-layer gradients are divided whenever the strategy shards the `gradients` component (TP/PP, ZeRO-2/3, FSDP). For ZeRO-2/3 and FSDP the peak is a genuinely different trajectory: full activations coexisting with sharded gradients, which a scalar division of the unsharded peak cannot express.

The cluster-level aggregates (`cluster_total`, `cluster_peak_estimate`) multiply the per-rank values by the world size.

## FLOPs

FLOPs are a bonus metric, not memory. They are counted during the forward pass via `FlopCounterMode` and stored in `MemoryBreakdown.flops`. If FLOP counting fails, a note is attached to the report and counting is skipped (the forward pass still runs).

## Worked example

A model with 964 B of float32 parameters that are all trainable, profiled with AdamW and meta backward mode (default settings, including the 256 MiB platform-overhead padding):

| Component | Bytes | Derivation |
|-----------|-------|------------|
| Parameters | 964 | 241 elements × 4 B |
| Gradients | 964 | same, all trainable |
| Optimizer States | 1,928 | 8 B × 241 elements |
| Optimizer Intermediates | 964 | 4 B × 241 elements (measured 1.0x grads) |
| Activations (Forward) | 320 | measured by hooks |
| Activations (Backward) | 240 | meta estimate, ±15% |
| Backward Peak | 964 | simulated |
| Platform Overhead | 268,435,456 | default 256 MiB padding, peak only |
| **Total** | 5,380 | worst-case sum (padding excluded) |
| **Realistic Peak** | 268,440,276 | phase-based max + 256 MiB padding |

The padding is what the CLI prints by default; pass `--platform-overhead 0` to drop it (peak back to 4,820 B).

## Real-world accuracy

The estimate is validated against real GPU training runs on an AMD Radeon RX 9070 XT (15.9 GB, ROCm 7.1, torch 2.13.0+rocm7.1) with two real Hugging Face models — ViT-b/16 (86.6M parameters, 224²) and DETR (ResNet50 backbone + transformer, 41.4M parameters, 800²), AdamW fp32, batch sizes 1 and 8, in both backward modes. The measurement protocol reads steady-state per-phase deltas in a fresh process after optimizer warmup; `pct` is `(peak_estimate - abs_peak) / peak_estimate`, positive when the estimate is above the measured steady-state peak. Full evidence: `artifacts/gpu/summary.md`.

| Config | Pre-fix | After fixes, no padding | After fixes + 256 MiB padding |
|---|---:|---:|---:|
| ViT b1 (meta) | +9.7% | -9.4% | **+5.2%** |
| ViT b1 (cpu) | +9.7% | -9.4% | **+5.2%** |
| ViT b8 (meta) | +16.6% | -10.3% | **+1.5%** |
| ViT b8 (cpu) | +14.2% | -8.7% | **+3.8%** |
| DETR b1 (meta) | +35.5% | +6.5% | **+17.3%** |
| DETR b1 (cpu) | +35.5% | +10.5% | **+20.4%** |
| DETR b8 (meta) | +26.8% | +13.8% | **+15.6%** |
| DETR b8 (cpu) | +26.8% | +17.6% | **+19.2%** |

The documented tolerance band: **on these real-world models the estimate with the default padding over-predicts the measured steady-state peak by roughly +1% to +20%, and it never under-predicts in the tested matrix.** With the padding disabled, the platform workspace (~150-200 MiB on ROCm) is not modeled and ViT-sized peaks can under-predict by up to ~10% (the worst case, ViT b8 meta at -10.3%).

Interpretation:

- **DETR b1 carries the padding's fixed cost.** Its measured peak is the smallest in the matrix (1.8 GB), so the 256 MiB padding alone contributes ~14 percentage points of over-prediction there. The padding is sized for the worst config (ViT b8's ~223 MiB unmodeled workspace gap); the binding acceptance — never under-predict — takes precedence over the soft per-config target.
- **SDPA recompute** shrank the backward term on every config that runs SDPA (DETR b1 meta backward +23.6% → +19.2%, and the forward term dropped from +20.6% to +15.8% at DETR b8) — the demo HF ViT uses SDPA in this transformers build, so it benefits too (ViT b1 forward +16.2% → +2.0%).
- **Calibrated transients** brought the optimizer step term to within -0.5% to -1.5% of the measured step delta on every config (it was +32-33% pre-fix).
- **`backward_mode="cpu"` measures real saves and has no recompute assumption**, so DETR's cpu-mode backward keeps the attention matrix counted (+19.6% to +23.6%) — the documented trade-off of the meta-only recompute flag.
- These figures describe the tested matrix on one GPU; other platforms can differ, which is why `--platform-overhead` and `--no-flash-attn` are configurable.

## Limitations

- No inference-only mode
- No per-tensor quantization accounting
- The backward peak is an analytical model of the backward pass, not a measurement of a real backward run.
