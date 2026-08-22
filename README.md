# VRAM Guard

<p align="center">
  <img src="assets/logo.svg" alt="VRAM Guard" width="100%">
</p>

Fast, zero-GPU PyTorch VRAM profiler. Estimates training memory requirements (parameters, gradients, optimizer states, peak activations) on CPU via `torch.device("meta")` with near-zero real RAM.

## Features

- **Meta-device estimation** — Simulates models of any size on CPU without allocating real tensor memory.
- **Per-layer breakdown** — Pinpoint layer-by-layer activation memory in terminal tables or JSON (`--per-layer`).
- **Precision modes** — Supports native AMP (`--mixed-precision`) and fp32 master weights (`--master-weights`).
- **Gradient checkpointing** — Auto-detects checkpointed segments and accounts for transient vs. retained activations.
- **Distributed strategies** — DeepSpeed ZeRO-1/2/3 and PyTorch FSDP (`--distributed-strategy`, `--world-size`).
- **Quantization** — Auto-detects 4-bit, 8-bit, and fp8 parameters (bitsandbytes, AWQ, GPTQ).
- **Kernel-aware attention** — Models FlashAttention / SDPA memory behavior (`--no-flash-attn` to disable).
- **CI budget gating** — Exit code 1 when memory exceeds budget (`--max-peak 6GB`).

## Installation

Requires Python 3.10+ and PyTorch 2.0+.

```bash
# Repo / dev sync with uv
uv sync --extra cpu          # CPU-only (default)
uv sync --extra gpu_nvidia   # NVIDIA CUDA 12.6
uv sync --extra gpu_amd      # AMD ROCm 7.1

# Or install into an existing environment
uv pip install 'vram_guard[cpu]'
```

## Quick Start

### Single-tensor input
```bash
vguard profile --factory mymodule:build_model --shape 2,10
```

### Multi-input / Hugging Face batch
Pass a JSON schema whose keys match `forward(**batch)` arguments:
```bash
vguard profile --factory mymodule:build_model --input batch_schema.json
```

### Example output
```
| Component | VRAM |
|---|---|
| Parameters | 964 B (964.00 B) |
| Gradients | 964 B (964.00 B) |
| Optimizer States | 1,928 B (1.88 KB) |
| Optimizer Intermediates | 964 B (964.00 B) |
| Activations (Forward) | 320 B (320.00 B) |
| Activations (Backward) | 240 B (240.00 B) |
| Backward Peak | 964 B (964.00 B) |
| Platform Overhead | 268,435,456 B (256.00 MB) |
| FLOPs | 880 (880.00 FLOPs) |
| **Total** | 5,380 B (5.25 KB) |
| **Realistic Peak** | 268,440,276 B (256.00 MB) ±20% |
```

Use `--format json` for machine-readable output and `--max-peak 6GB` to enforce a memory budget in CI.

## Python API

```python
from vram_guard import ProfileConfig, create_batch_schema, profile

# Single-tensor schema
schema = create_batch_schema(shape=[2, 10], dtype="float32")

# Multi-input schema:
# schema = create_batch_schema(
#     input_ids=([2, 512], "int64"),
#     attention_mask=([2, 512], "int64"),
# )

config = ProfileConfig(
    model_factory="mymodule:build_model",
    batch_schema=schema,
    optimizer="adamw",
    output_format="markdown",
)

report = profile(config)
print(report.formatted_output)
print(f"Peak estimate: {report.breakdown.peak_estimate} bytes")
```

## Documentation

- [docs/vram-computation.md](docs/vram-computation.md) — Memory accounting methodology.
- [docs/per-layer-and-peft.md](docs/per-layer-and-peft.md) — Per-layer breakdowns, PEFT/LoRA, and HF models.
- [docs/docker.md](docs/docker.md) — Docker images and GPU backend setup.
- [examples/](examples/) — Example notebooks and model factories.
