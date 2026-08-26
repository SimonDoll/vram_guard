# VRAM Guard

<p align="center">
  <img src="assets/logo.svg" alt="VRAM Guard" width="100%">
</p>

> **TLDR**: Tired of queuing a training job only to watch it OOM in the first steps?
> VRAM Guard estimates the real VRAM usage of your model training from your
> model config without the need for a GPU.
>One command: `vguard profile --factory mymodule:build_model --shape 2,512` to get the vram usage of your model

Fast, GPU-free PyTorch VRAM profiler. Estimates training memory requirements on
CPU via `torch.device("meta")` with near-zero real RAM usage.

## Features

- **Meta-device estimation** simulates models of any size on CPU without
  allocating real tensor memory.
- **Per-layer breakdown** pinpoints layer-by-layer activation memory in terminal
  tables or JSON (`--per-layer`).
- **Precision modes** support native AMP (`--mixed-precision`) and fp32 master
  weights (`--master-weights`).
- **Gradient checkpointing** auto-detects checkpointed segments and accounts for
  transient vs. retained activations.
- **Distributed strategies** model DeepSpeed ZeRO-1/2/3 and PyTorch FSDP
  (`--distributed-strategy`, `--world-size`).
- **Quantization** auto-detects 4-bit, 8-bit, and fp8 parameters (bitsandbytes,
  AWQ, GPTQ).
- **Kernel-aware attention** models FlashAttention / SDPA memory behavior
  (`--no-flash-attn` to disable).
- **CI budget gating** exits 1 when memory exceeds the budget (`--max-peak 6GB`).

## Installation

Requires Python 3.10+ and PyTorch 2.0+. vram_guard is distributed as a GitHub
release artifact (not yet on PyPI). Install the prebuilt wheel from the latest
release, picking the extra that matches your torch build:

```bash
uv pip install 'vram_guard[cpu] @ https://github.com/SimonDoll/vram_guard/releases/latest/download/vram_guard-0.3.1-py3-none-any.whl'
uv pip install 'vram_guard[gpu_nvidia] @ https://github.com/SimonDoll/vram_guard/releases/latest/download/vram_guard-0.3.1-py3-none-any.whl'  # CUDA torch (cu126 wheels)
uv pip install 'vram_guard[gpu_amd] @ https://github.com/SimonDoll/vram_guard/releases/latest/download/vram_guard-0.3.1-py3-none-any.whl'  # ROCm torch (rocm7.1 wheels)
```

or use latest `main`:

```bash
uv pip install 'vram_guard[cpu] @ git+https://github.com/SimonDoll/vram_guard.git'
```

For a development setup (local or docker) see [CONTRIBUTING.md](CONTRIBUTING.md)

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

`--platform-overhead 0` disables the default 256 MiB per-device padding so the
report shows the model's own memory. Add `--max-peak 6GB` to enforce a memory
budget in CI.

### Example output (tiny model)

```
| Component | VRAM |
|---|---|
| Parameters | 1,936 B (1.89 KB) |
| Gradients | 1,936 B (1.89 KB) |
| Optimizer States | 3,872 B (3.78 KB) |
| Optimizer Intermediates | 1,936 B (1.89 KB) |
| Activations (Forward) | 1,024 B (1.00 KB) |
| Activations (Backward) | 672 B (672.00 B) |
| Backward Peak | 1,936 B (1.89 KB) |
| FLOPs | 3,584 (3.58 KFLOPs) |
| **Total** | 11,376 B (11.11 KB) |
| **Realistic Peak** | 9,680 B (9.45 KB) ±20% |
```

### Example output (real-world model)

A DETR-style detector (about 109 MB of parameters) at a `1,3,800,800` batch:

```
| Component | VRAM |
|---|---|
| Parameters | 114,296,448 B (109.00 MB) |
| Gradients | 114,296,448 B (109.00 MB) |
| Optimizer States | 228,592,896 B (218.00 MB) |
| Optimizer Intermediates | 114,296,448 B (109.00 MB) |
| Activations (Forward) | 372,444,552 B (355.19 MB) |
| Activations (Backward) | 364,764,552 B (347.87 MB) |
| Backward Peak | 439,500,264 B (419.14 MB) |
| FLOPs | 50,025,625,600 (50.03 GFLOPs) |
| **Total** | 1,308,691,344 B (1.22 GB) |
| **Realistic Peak** | 782,389,608 B (746.14 MB) ±20% |
```

Use `--format json` for machine-readable output and `--output report.json` to
write it to a file. `--format html` renders a self-contained HTML table
fragment (also available via the Python API).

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
    platform_overhead_bytes=0,  # disable the 256 MiB default padding
)

report = profile(config)
print(report.formatted_output)
print(f"Peak estimate: {report.breakdown.peak_estimate} bytes")
```

## Examples

- `profile_simple_model.ipynb` profiles a tiny MLP from a batch schema.
- `profile_with_sample_input.ipynb` profiles a model with non-tensor inputs
  (pickle/sample mode).
- `profile_gpu_detr.ipynb` compares the estimate against a real GPU training
  step for a DETR-style detector. Requires a CUDA or ROCm GPU; raises with setup
  instructions otherwise.
- `profile_gpu_vit.ipynb` does the same for a ViT-style classifier.
- `profile_cli.ipynb` walks through the `vguard` CLI, including JSON output,
  budget gating, and YAML configs.
- `profile_schema.yaml` is a ready-made profiler config.

The GPU notebooks measure the real peak with PyTorch allocator stats only, so
they work identically on NVIDIA CUDA and AMD ROCm.

## Documentation

- [docs/architecture.md](docs/architecture.md) Architecture overview: pipeline diagram, public API, and engine internals.
- [docs/vram-computation.md](docs/vram-computation.md) Memory accounting methodology.
- [docs/per-layer-and-peft.md](docs/per-layer-and-peft.md) Per-layer breakdowns, PEFT/LoRA, and HF models.
- [docs/docker.md](docs/docker.md) Docker images and GPU backend setup.
- [examples/](examples/) Example notebooks and model factories.
