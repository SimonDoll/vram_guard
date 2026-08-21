# VRAM computation

How vram_guard estimates the training memory footprint of an `nn.Module`.

## Meta-device approach

The model is built inside `init_meta_weights()` on `torch.device("meta")`, so every parameter and intermediate tensor is shape-only. A model with billions of parameters uses near-zero real RAM. The memory figures are computed analytically, not by allocation.

The profiler walks the module graph, tracks activation sizes via forward hooks, and computes the analytical memory requirements for the backward pass.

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

For `adafactor`, an ``n``-dimensional parameter with ``shape = (d_0, ..., d_{n-1})``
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

Measured by `ActivationTracker`, which registers forward hooks on every leaf module (a module with no children, found via `named_modules()` + `len(list(module.children())) == 0`) and tracks the *lifetime* of each output tensor instead of summing every output. Each tensor carries a reference count equal to the number of downstream leaf modules that consume it. A tensor is live only while its refcount is above zero; once the last consumer has processed it, it is freed from the live set. The reported `activations_forward` is the peak coexistence of live tensors across the forward pass, not the sum of all outputs. This matters for branching topologies: in a residual or attention model, a shared tensor (a skip-connection input, a query/key/value projection) is counted once while it feeds multiple consumers, not once per consumer.

The tracker handles single tensors, tuple/list of tensors, and nested dict outputs via the recursive `_extract_tensors`. A per-layer breakdown is available through `per_layer_memory()` and surfaced via `vguard profile --per-layer`; see [per-layer-and-peft.md](per-layer-and-peft.md).

#### Consumer counting

By default the tracker counts consumers dynamically. Each module's pre-hook increments the refcount of every live input tensor it consumes, and its post-hook decrements them, freeing a tensor when its refcount reaches zero. This is exact for sequential models and for fan-out topologies where the shared tensor is consumed by modules that run after it.

When the model supports it, `ActivationTracker` also runs `torch.fx.symbolic_trace` before the forward pass and builds a static consumer graph (`build_consumer_graph` in `src/vram_guard/core/dag.py`) that maps each module to the exact number of downstream consumers. Shape-introspection uses of a module output (`size`, `shape`, `numel`, `dim`, `ndim`, `dtype`, `device`, `is_contiguous`, `stride`, `element_size`, `data_ptr`, `item`, `tolist`) do not count as consumers. Refcounts are initialized from that graph, so a fan-out tensor survives until *all* of its consumers have run. Tracing is optional and silent: if `symbolic_trace` fails (dynamic control flow, graph breaks, unsupported ops), the tracker falls back to conservative retention — input tensors are kept in the live set until the end of the forward pass instead of being freed after their first consumer — so the reported `activations_forward` is a conservative upper bound. The report flags this with a note ("Activation liveness used dynamic fallback (torch.fx tracing unavailable); activations_forward is a conservative upper bound.").

The live set is keyed by storage identity: views that alias one storage (`view`, `transpose`, slices) are counted once. The key is `id(t.untyped_storage())`, which is stable on both real and meta devices (the wrapper is cached per storage and shared by aliased views) and requires no `data_ptr()` — the meta device's `data_ptr()` is always 0. In-place ops on shared storage are a known caveat on both surfaces.

The reported `activations_forward` is the peak coexistence of live tensors during the forward pass **including the tensors autograd pins for the backward pass**. The profiler wraps the tracked forward in `torch.autograd.graph.saved_tensors_hooks` (`ActivationTracker.saved_tensors_context`); each saved tensor is pinned into the live set (union semantics, so a tensor that is both a live module output and a saved tensor counts once). On a real device, autograd keeps every saved tensor allocated through the forward — they are consumed only during backward — so the program-liveness-only peak under-counts activation-heavy models (e.g. a ResNet backbone) by exactly that saved set. Parameter and buffer storages are excluded (they are always-resident static memory counted by `parameters`), and the external input batch is excluded unless `include_input_in_peak` is set (see below). Gradient-checkpointing segments install their own inner saved-tensor hooks that shadow the tracker's for the segment, so a checkpointed segment's internal saves are neither pinned nor retained — matching the recompute semantics — while the boundary output saved by the downstream consumer is pinned.

The model's external input batch is excluded from the forward peak by default: the top-level module is never a leaf, so its input never passes through a leaf post-hook and the tracker never sees it (the convention is that the input is the data pipeline's allocation). Autograd still saves the input for the first layer's backward pass, so the profiler records the input's storage keys (`ActivationTracker.register_external_inputs`) and the saved-tensor pin skips them — the input only enters the forward peak when the user opts in. For input-heavy models where the batch is a significant resident allocation, pass `include_input_in_peak=True` (CLI: `--include-input-in-peak`) to pin the input tensors into the live set for the whole forward — they are counted in `activations_forward`. The backward peak is unaffected by this flag: the external input is always a saved tensor (autograd retains it for the first layer's backward), so it is already resident in the backward-pass simulation.

### Activations (backward)

The tensors autograd saves for the backward pass. Measured by `estimate_saved_tensors_cpu` via `torch.autograd.graph.saved_tensors_hooks` on a real forward+backward pass (`backward_mode="cpu"`, error margin ±5%), or estimated analytically from the saved-tensor shapes without running a backward pass by `estimate_saved_tensors_meta` (`backward_mode="meta"`, error margin ±15%). The estimate is reported with its error margin; if estimation fails, the count falls back to 0 and a note is attached to the report.

`activations_backward` is the deduplicated saved-tensor footprint: aliased views of the same storage are counted once, by storage identity (`id(t.untyped_storage())`) on both the meta and the CPU paths — the CPU path historically deduplicated by the transient Python wrapper's `id`, whose ids are recycled mid-forward and silently dropped real storages, making cpu mode disagree with meta mode and under-report. Both estimators now share the same dedup and agree on the same model. Parameter and buffer storages are excluded: autograd saves weights and running statistics for the backward pass, but they are always-resident static memory counted by the `parameters` / `optimizer_states` components, so folding them into the activation footprint would double-count. It is still not the backward-pass peak: during the backward pass, activations are freed layer by layer while gradients accumulate, so they do not all coexist at full size beyond the resident footprint. The backward peak is simulated separately (see below).

### Backward peak (non-uniform layers)

The backward pass runs in reverse execution order. Each step frees one layer's saved tensors and produces that layer's gradient; gradients produced by earlier steps persist until the optimizer step. The peak coexistence of remaining resident tensors plus accumulated gradients depends on the *ordering* of layer sizes.

For uniformly sized layers, the backward peak is roughly `(saved tensors + gradients) / 2`. For non-uniform layers it can be much higher: if a small layer is followed by a large one, the small layer's saved tensors are freed early while the large layer's gradient is still being produced, so the large gradient coexists with most of the remaining saved tensors.

`compute_backward_peak` (in `src/vram_guard/core/backward_peak.py`) simulates this exactly. It takes the per-layer saved-tensor residency at the backward start — `estimate_saved_tensors_meta`/`estimate_saved_tensors_cpu`'s `per_layer`, a list of `(module_name, saved_bytes)` pairs in forward execution order whose sum is the deduplicated saved-tensor footprint — plus the per-layer gradient bytes (`per_layer_gradient_memory` in `src/vram_guard/core/engine.py`), then walks the layers in reverse order, per step:

1. Free the current layer's saved tensors.
2. Add the current layer's gradient to the running cumulative.
3. Record the coexistence of remaining saved tensors plus cumulative gradients.

Layers whose only saved tensors were parameters/buffers are absent from the residency; the profiler appends them with zero resident bytes so the walk still accumulates their gradients (the final backward state holds every layer's gradient).

All saved tensors coexist at the backward start, so the peak is at least the saved-tensor footprint; the walk adds each layer's gradient as it is produced. The peak of all steps is the backward peak. It is carried on `MemoryBreakdown.backward_peak` and feeds `peak_estimate` only. When the saved-tensor estimate is unavailable (it carries no per-layer residency), the simulation falls back to the tracker's live-at-forward-peak set (`per_layer_live_at_peak()`), whose sum equals the forward peak.

Both improvements are automatic: they add no CLI flags and no configuration fields. `backward_peak` is exposed in the JSON export as `breakdown.backward_peak` (and `human_readable.backward_peak`, human-readable bytes) and as a "Backward Peak" row in the Markdown report whenever it is available; both are omitted when `backward_peak` is `None`.

### Optimizer intermediates

Temporary buffers allocated during the optimizer update step (e.g. gradient casts, update step temporaries). Equal to 8 bytes per trainable element for `adam`, `adamw`, and `adamw_8bit` (2x the gradient size — a real fused/foreach AdamW step materializes transient update, denominator, bias-correction, and step-size buffers on top of the resident gradient), 4 bytes per trainable element for `lion`, and 0 for `sgd` and `adafactor`.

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
)
```

`MemoryBreakdown.total` is the worst-case capacity-planning upper bound. `MemoryBreakdown.peak_estimate` models the realistic peak VRAM based on PyTorch/HuggingFace execution phases. It takes the maximum of three phases that do not peak simultaneously:

- the forward phase: `activations_forward` — the peak forward allocation, which (since the tracker pins autograd saved tensors into the live set) already contains every tensor autograd retains for the backward pass. Activation-heavy models whose peak is forward-bound (e.g. a ResNet backbone with large feature maps) are now driven by this term; previously the forward phase never entered `peak_estimate`, silently under-predicting them by the whole forward term,
- the backward phase: the liveness-simulated `backward_peak` when it is available (see above), which reflects the true resident set — saved tensors are consumed and freed layer-by-layer during backward, so they do not all coexist. Only when `backward_peak` is unavailable (`None`) does the estimate fall back to `activations_forward + gradients`: the forward allocation already contains every saved tensor, and the backward phase can at most hold those plus the accumulated gradients,
- the optimizer phase: gradients plus optimizer update-step temporaries (`gradients + optimizer_intermediates`).

Actual GPU VRAM may be slightly higher due to CUDA context (~500 MB), memory fragmentation, or cuDNN/NCCL workspace buffers.

### Distributed sharding

With a distributed strategy (`--distributed-strategy`) and `world_size > 1`, every `MemoryBreakdown` value is a per-rank (per-device) estimate. Sharding is split across two layers because the two groups of terms are produced at different points in the pipeline:

- **Static components** (`parameters`, `gradients`, `optimizer_states`, `optimizer_intermediates`, `master_weights`) are derived from the model's shape before the forward pass runs. `apply_sharding` divides them by the world size for exactly the strategies that shard that component: ZeRO-1 shards only optimizer state; ZeRO-2/3 and FSDP shard gradients and optimizer state (FSDP additionally shards parameters); TP and PP shard all of them (each PP stage owns a slice of the layers).
- **Measured activation terms** (`activations_forward`, `activations_backward`, `backward_peak`) are runtime measurements produced by the activation tracker and the saved-tensor estimate after the static model is built. The profiler applies `activation_shard_factors` to them so the final report is per-device:

  - `activations_forward` and `activations_backward` are divided by the world size only for tensor parallelism (hidden-dimension split) and pipeline parallelism (per-stage layers); all other strategies keep them full per rank.
  - `backward_peak` is recomputed by running the backward simulation on the sharded inputs rather than dividing the unsharded peak: the live activations are divided exactly when activations are sharded (TP/PP, so the peak scales exactly with the world size), and the per-layer gradients are divided whenever the strategy shards the `gradients` component (TP/PP, ZeRO-2/3, FSDP). For ZeRO-2/3 and FSDP the peak is a genuinely different trajectory — full activations coexisting with sharded gradients — which a scalar division of the unsharded peak cannot express.

The cluster-level aggregates (`cluster_total`, `cluster_peak_estimate`) multiply the per-rank values by the world size.

## FLOPs

FLOPs are a bonus metric, not memory. They are counted during the forward pass via `FlopCounterMode` and stored in `MemoryBreakdown.flops`. If FLOP counting fails, a note is attached to the report and counting is skipped (the forward pass still runs).

## Worked example

A model with 964 B of float32 parameters that are all trainable:

| Component             | Bytes | Derivation |
|-----------------------|-------|------------|
| Parameters            | 964   | 241 elements × 4 B |
| Gradients             | 964   | same, all trainable |
| Optimizer States      | 1,928 | 8 B × 241 elements |
| Optimizer Intermediates | 964 | 4 B × 241 elements |
| Activations (Forward) | 328   | measured by hooks |
| Activations (Backward)| 164   | meta estimate, ±15% |
| **Total**             | 5,312 | worst-case sum |

## Limitations

- No inference-only mode
- No per-tensor quantization accounting

Activation tracking is liveness-based: it reports the peak coexistence of live tensors, not a sum of every leaf-module output — and, since the profiler pins autograd saved tensors into the live set, the reported `activations_forward` is the peak forward allocation, not just the program-live set. The backward peak is simulated from the per-layer saved-tensor residency at the backward start (`estimate_saved_tensors_meta`/`estimate_saved_tensors_cpu`'s `per_layer`); when the estimate carries no residency it falls back to the tracker's live-at-forward-peak set (`per_layer_live_at_peak()`), whose sum equals the forward peak. Starting from the residency rather than every leaf output **lowers** the reported backward peak for sequential models (build_simple_model: 964 → 880; build_nonuniform_model: 326696 → 282880), which is the intended live-set semantics. The forward order (`run_forward_order()`) is consumed per run: each call returns one forward pass's order and clears it, so state never accumulates across runs. The backward peak is an analytical model of the backward pass, not a measurement of a real backward run.
