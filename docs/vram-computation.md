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

Same sum, but only for parameters with `requires_grad=True`. Frozen params are excluded.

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

Measured by `ActivationTracker`, which registers forward hooks on every leaf module (a module with no children, found via `named_modules()` + `len(list(module.children())) == 0`) and accumulates `numel() * element_size()` of each output tensor. It handles single tensors, tuple/list of tensors, and nested dict outputs via the recursive `_extract_tensors`. A per-layer breakdown is available through `per_layer_memory()` and surfaced via `vguard profile --per-layer` — see [per-layer-and-peft.md](per-layer-and-peft.md).

### Activations (backward)

The tensors autograd saves for the backward pass. Measured by `estimate_saved_tensors_cpu` via `torch.autograd.graph.saved_tensors_hooks` on a real forward+backward pass (`backward_mode="cpu"`, error margin ±5%), or estimated analytically from the saved-tensor shapes without running a backward pass by `estimate_saved_tensors_meta` (`backward_mode="meta"`, error margin ±15%). The estimate is reported with its error margin; if estimation fails, the count falls back to 0 and a note is attached to the report.

### Optimizer intermediates

Temporary buffers allocated during the optimizer update step (e.g. gradient casts, update step temporaries). Equal to 4 bytes per trainable element for `adam`, `adamw`, and `adamw_8bit`, and 0 for `sgd` and `adafactor`.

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
        activations_forward + activations_backward,
        gradients + optimizer_intermediates,
    )
)
```

`MemoryBreakdown.total` is the worst-case capacity-planning upper bound. `MemoryBreakdown.peak_estimate` models the realistic peak VRAM based on PyTorch/HuggingFace execution phases (peak of forward/backward activation residency vs peak of optimizer update step temporaries). Actual GPU VRAM may be slightly higher due to CUDA context (~500 MB), memory fragmentation, or cuDNN/NCCL workspace buffers.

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

Activations are a peak-ish accumulation of leaf-module output sizes — a forward-pass approximation, not a full autograd graph peak.
