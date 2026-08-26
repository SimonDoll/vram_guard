# Per-layer breakdown, PEFT/LoRA, and Hugging Face

Profile activation memory by module, analyze PEFT/LoRA adapters, and profile Hugging Face models using factory functions and batch schemas.

## Per-layer activation breakdown

Pass `--per-layer` to view activation memory broken down across leaf modules:

```bash
vguard profile \
  --factory tests._fixtures:build_simple_model \
  --shape 2,10 \
  --per-layer
```

Output:

```
### Per-layer activation breakdown
| Module | Bytes |
|---|---|
| 0 | 160 B (160.00 B) |
| 1 | 160 B (160.00 B) |
| 2 | 8 B (8.00 B) |
```

For JSON output:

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
    "buffers": 0,
    "gradients": 964,
    "optimizer_states": 1928,
    "optimizer_intermediates": 964,
    "activations_forward": 320,
    "master_weights": 0,
    "platform_overhead": 0,
    "total": 5380,
    "peak_estimate": 4820,
    "activations_backward": 240,
    "peak_tolerance_pct": 20,
    "backward_peak": 964,
    "flops": 880,
    "per_layer": {
      "0": 160,
      "1": 160,
      "2": 8
    }
  },
  "human_readable": {
    "parameters": "964.00 B",
    "buffers": "0.00 B",
    "gradients": "964.00 B",
    "optimizer_states": "1.88 KB",
    "optimizer_intermediates": "964.00 B",
    "activations_forward": "320.00 B",
    "master_weights": "0.00 B",
    "platform_overhead": "0.00 B",
    "total": "5.25 KB",
    "peak_estimate": "4.71 KB",
    "activations_backward": "240.00 B",
    "backward_peak": "964.00 B",
    "flops": "880.00 FLOPs"
  },
  "notes": [
    "Realistic Peak is phase-based (max(forward activations, backward phase, optimizer step intermediates)) plus the configured platform-overhead padding (Platform Overhead row). Actual GPU VRAM may still be higher due to memory fragmentation or unmodeled workspace buffers; raise --platform-overhead / platform_overhead_bytes to add headroom. Total is the worst-case simultaneous sum of all components (forward and backward activations never coexist); Realistic Peak is the phase-based estimate."
  ]
}
```

- Per-layer values report output bytes per leaf module during the forward pass.
- They are informational and not double-counted in `total` or `peak_estimate`.
- Also supported in Python (`ProfileConfig(per_layer=True)`) and YAML (`per_layer: true`).

## PEFT / LoRA

vram_guard inspects `requires_grad` to accurately profile parameter-efficient fine-tuning without extra configuration.

### Trainable adapters

Gradients and optimizer states only count trainable parameters (`requires_grad=True`):

- **Parameters**: All parameters are counted (frozen base + trainable adapters).
- **Gradients**: Only adapter parameters contribute.
- **Optimizer states**: Only adapter parameters allocate state memory (e.g. 8 bytes/element for AdamW).

### Quantized base models

When using quantized base models (e.g. bitsandbytes 4-bit/8-bit, `torch.float8_*`):
- Base parameters are counted once at their quantized size.
- Since base parameters are frozen (`requires_grad=False`), they contribute zero gradient and optimizer memory.
- Adapters are counted at unquantized precision for parameters, gradients, and optimizer states.

## Hugging Face models

Profile Hugging Face `PreTrainedModel` architectures on meta device via a factory function.

### Factory with config path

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

`--model-config` forwards `config_path` to the factory. The model instantiates with meta weights without loading full checkpoints into RAM.

### Multi-input batch schema

Pass a JSON schema for multi-input models expecting dictionary inputs:

```json
{
  "input_ids": {"shape": [2, 512], "dtype": "torch.int64"},
  "attention_mask": {"shape": [2, 512], "dtype": "torch.int64"}
}
```

```bash
vguard profile \
  --factory mymodel:build_model \
  --model-config ./config.json \
  --input batch_schema.json \
  --per-layer
```
