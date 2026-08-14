# Per-layer breakdown, PEFT/LoRA, and Hugging Face models

How to see where activation memory goes inside a model, how vram_guard accounts
for PEFT/LoRA adapters and quantized frozen base models, and how to profile a
Hugging Face model through the factory + `config_path` mechanism.

## Per-layer activation breakdown

By default the report shows only the aggregate `Activations (Forward)` figure.
Pass `--per-layer` to also see how those bytes are distributed across the
model's leaf modules:

```bash
vguard profile \
  --factory tests._fixtures:build_simple_model \
  --shape 2,10 \
  --per-layer
```

The markdown report gains a section after the main table:

```
### Per-layer activation breakdown
| Module | Bytes |
|---|---|
| 0 | 160 B (160.00 B) |
| 1 | 160 B (160.00 B) |
| 2 | 8 B (8.00 B) |
```

The module names are the keys from `nn.Module.named_modules()` restricted to
leaf modules (modules with no children). For a `nn.Sequential` these are the
positional indices (`"0"`, `"1"`, ...); for a named model they are the dotted
paths (`"encoder.layer.0.attention.self.query"`, ...).

With `--format json`, the same data appears under `breakdown.per_layer`:

```bash
vguard profile \
  --factory tests._fixtures:build_simple_model \
  --shape 2,10 \
  --format json \
  --per-layer
```

```json
{
  "breakdown": {
    "parameters": 964,
    "optimizer_intermediates": 964,
    "activations_forward": 320,
    "per_layer": {
      "0": 160,
      "1": 160,
      "2": 8
    },
    "total": 6420,
    "peak_estimate": 4820,
    "flops": 880
  }
}
```

Notes:

- The per-layer values are **output bytes per leaf module**, accumulated over
  the tracked forward pass. They are informational: they are **not** added to
  `total` or `peak_estimate`, which already account for activations once via
  `activations_forward`.
- The key is omitted entirely when `--per-layer` is not given, so existing
  consumers of the JSON output are unaffected.
- The same switch is available in the Python API via
  `ProfileConfig(per_layer=True)` and in a YAML config file via
  `per_layer: true`.

## PEFT / LoRA

PEFT (Parameter-Efficient Fine-Tuning) freezes the base model and adds small
trainable adapter modules. vram_guard's accounting follows `requires_grad`,
so it handles PEFT models correctly with no special configuration.

### Adapter parameters are counted in gradients and optimizer states

`gradient_memory` and the optimizer-state formulas only count parameters with
`requires_grad=True`:

```python
sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
```

A LoRA adapter is a small `nn.Linear` (or `lora.Linear`) whose weight and bias
have `requires_grad=True`, while the base model's parameters are frozen
(`requires_grad=False`). The result:

- **Parameters**: every parameter is counted, frozen or not — the base model
  still occupies VRAM.
- **Gradients**: only the adapter parameters contribute.
- **Optimizer states**: only the adapter parameters contribute (e.g. `adamw`
  is `8` bytes per trainable element).

So profiling a LoRA-tuned model reports a small gradient/optimizer footprint
sitting on top of the full base-model parameter footprint — exactly the memory
profile of a real PEFT training run.

### Quantized frozen base parameters are counted once

When the base model is quantized (e.g. `bitsandbytes` 4-bit or 8-bit), its
parameters are frozen and stored in a compact representation. vram_guard
counts them **once**, at their quantized size:

- `parameter_memory` auto-detects quantized dtypes (`torch.int8`,
  `torch.uint8`, `torch.float8_*`) and 4-bit-by-name parameters, and computes
  the packed byte count plus per-block scale metadata.
- Because the base parameters have `requires_grad=False`, they contribute
  **zero** to gradients and optimizer states — no gradient is ever materialized
  for a frozen quantized weight.

The adapter parameters, by contrast, are unquantized float32 and trainable, so
they are counted at full precision in parameters, gradients, and optimizer
states. This matches how bitsandbytes + PEFT actually train: the frozen
quantized base stays in its compact form, and only the adapters get gradients
and optimizer state.

## Hugging Face models

vram_guard profiles any `nn.Module`, including Hugging Face `PreTrainedModel`
instances. The factory mechanism passes an optional model config through to
your builder function.

### Factory + `config_path`

A factory is a `module:function` reference. The builder inspects the factory's
signature and passes `config_path` only when the factory declares it:

```python
# mymodel.py
from transformers import AutoConfig, AutoModelForCausalLM


def build_model(config_path: str | None = None) -> AutoModelForCausalLM:
    config = AutoConfig.from_pretrained(config_path)
    return AutoModelForCausalLM.from_config(config)
```

```bash
vguard profile \
  --factory mymodel:build_model \
  --model-config ./config.json \
  --shape 2,512 \
  --per-layer
```

`--model-config` maps to `ProfileConfig.config_path` and is forwarded to the
factory as the `config_path` keyword argument. The model is built inside
`init_meta_weights()`, so `from_config` produces a shape-only model with
near-zero real RAM even for billions of parameters.

### Batch schema for HF-style forward

Hugging Face models take named keyword arguments (`input_ids`,
`attention_mask`, ...). Pass a JSON batch schema whose keys are passed as
keyword arguments to `forward`:

```bash
vguard profile \
  --factory mymodel:build_model \
  --model-config ./config.json \
  --input batch_schema.json \
  --per-layer
```

```json
{
  "input_ids": {"shape": [2, 512], "dtype": "torch.int64"},
  "attention_mask": {"shape": [2, 512], "dtype": "torch.int64"}
}
```

The per-layer table then shows the transformer's leaf modules (attention
projections, MLP, layer norms, ...) with their activation output bytes, which
is useful for spotting which blocks dominate activation memory before deciding
on gradient checkpointing or a smaller batch.
