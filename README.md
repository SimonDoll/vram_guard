# VRAM Guard

<p align="center">
  <img src="assets/logo.svg" alt="VRAM Guard" width="100%">
</p>

> **TL;DR** — you are tired of queuing large model jobs and letting them fail due to VRAM constraints. VRAM Guard estimates your model's training memory footprint **before you queue** — on CPU, via the meta device. No GPU needed, near-zero real RAM.

VRAM Guard builds your `nn.Module` on `torch.device("meta")`, runs a simulated forward pass with activation tracking, and computes the full training memory requirement: parameters, gradients, optimizer states, and peak activations — so you know whether the job fits before you spend a single GPU-hour.

## Features

- **Meta-device estimation** — profile any `nn.Module` on CPU with near-zero real RAM; a model with billions of parameters costs nothing to simulate.
- **Per-layer breakdown** — `vguard profile --per-layer` shows where activation memory goes, in the terminal and in JSON.
- **Mixed precision** — model native AMP (`--mixed-precision`) and stored-precision mode with fp32 master weights (`--master-weights`).
- **Gradient checkpointing** — detected automatically: if the model calls `torch.utils.checkpoint`, its segments are accounted with checkpoint-scope semantics — a checkpointed segment's transient internal activations count toward the forward peak and are released when the segment completes, while the retained boundary activation stays live. The backward saved-tensor estimate re-runs the model's forward under the real `torch.utils.checkpoint`, so the segment's internal saves are excluded there too — the savings show up in `Activations (Backward)`. Run with `--no-checkpoint-detection` to account the model as if it did not checkpoint, and compare the two runs to see the VRAM gained by gradient checkpointing.
- **Distributed strategies** — DeepSpeed ZeRO-1/2/3 and FSDP via `--distributed-strategy` and `--world-size`.
- **Quantization-aware accounting** — auto-detects int8, 4-bit, and fp8 parameters (bitsandbytes, AWQ, GPTQ) and counts them at their quantized size.
- **Kernel-aware attention accounting** — `scaled_dot_product_attention` ops are auto-detected in the dispatch trace and their `[B,H,N,N]` attention matrix is modeled as recomputed by the flash/mem-efficient kernel (matching real GPUs) instead of saved. `--no-flash-attn` forces the conservative math-path counting for unknown or old targets.
- **Platform-overhead padding** — `--platform-overhead` models the always-resident per-device workspace (CUDA context / kernel workspaces; default 256 MiB) on top of the realistic peak.
- **GPU-validated estimates** — `uv run pytest --gpu` runs a real forward/backward/optimizer step on CUDA or ROCm and diffs the measured peak against the offline estimate. On the validated ViT/DETR matrix (RX 9070 XT, ROCm 7.1) the estimate with the default padding over-predicts the measured steady-state peak by roughly +1% to +20% and never under-predicts; disabling the padding leaves ViT-sized peaks under-predicting by up to ~10% (unmodeled platform workspace).
- **CI budget gate** — `vguard profile --max-peak 6GB` exits 1 when the estimated realistic peak VRAM exceeds the threshold, so CI fails on over-budget models.

## Where to go next

- [examples/](examples/) — Jupyter notebooks that walk through profiling a model with a batch schema and with a sample input.
- [docs/vram-computation.md](docs/vram-computation.md) — how the memory math works.
- [docs/per-layer-and-peft.md](docs/per-layer-and-peft.md) — per-layer breakdowns, PEFT/LoRA accounting, and Hugging Face models.
- [docs/docker.md](docs/docker.md) — the base/dev Docker images and GPU backend selection (CPU, NVIDIA, ROCm).

## Install

The default install is CPU-only; GPU machines select their PyTorch build via
an extra (each maps `torch` to its own wheel index, so one lockfile serves all
three builds):

```bash
uv sync --extra cpu          # CPU-only (default; also what CI and the docker images use)
uv sync --extra gpu_nvidia   # NVIDIA GPU (CUDA 12.6 wheels from download.pytorch.org/whl/cu126)
uv sync --extra gpu_amd      # AMD GPU (ROCm 7.1 wheels from download.pytorch.org/whl/rocm7.1)
```

> Note: plain `uv sync` installs no torch — uv cannot default to an extra.
> Always pass one explicitly.

Requires Python 3.10+ and PyTorch 2.0+.

## Quick start

Profile a single-input tensor directly from the terminal without creating any files:

```bash
vguard profile \
  --factory mymodule:build_model \
  --shape 2,10
```

For multi-input models (e.g. `input_ids`, `attention_mask`), pass a JSON batch schema file. The schema's keys are passed as keyword arguments to the model's `forward` (Hugging Face-style `forward(**batch)`):

```bash
vguard profile \
  --factory mymodule:build_model \
  --input batch_schema.json
```


Output:

```
| Component | VRAM |
|---|---|
| Parameters | 964 B (964.00 B) |
| Gradients | 964 B (964.00 B) |
| Optimizer States | 1,928 B (1.88 KB) |
| Optimizer Intermediates | 964 B (964.00 B) |
| Activations (Forward) | 320 B (320.00 B) |
| Activations (Backward) | 240 B (240.00 B) ±15% |
| Backward Peak | 964 B (964.00 B) |
| Platform Overhead | 268,435,456 B (256.00 MB) |
| FLOPs | 880 (880.00 FLOPs) |
| **Total** | 5,380 B (5.25 KB) |
| **Realistic Peak** | 268,440,276 B (256.00 MB) |

### Notes
- Realistic Peak is phase-based (max(forward activations, backward phase, optimizer step intermediates)) plus the configured platform-overhead padding (Platform Overhead row). Actual GPU VRAM may still be higher due to memory fragmentation or unmodeled workspace buffers; raise --platform-overhead / platform_overhead_bytes to add headroom.
```

The Platform Overhead row models the always-resident per-device workspace
(CUDA context / kernel workspaces, default 256 MiB); `--platform-overhead 0`
disables it.

JSON output:

```bash
vguard profile \
  --factory mymodule:build_model \
  --shape 2,10 \
  --format json
```

Add `--max-peak 6GB` to gate on the estimated realistic peak: the command exits 1 when the model exceeds the budget. Add `--no-flash-attn` to force conservative SDPA accounting (count the attention matrix as saved) for unknown or old targets.

## Python API

```python
from vram_guard import profile, ProfileConfig, create_batch_schema

# For single-tensor models:
schema = create_batch_schema(shape=[2, 10], dtype="float32")

# Or for multi-input dict models — the dict keys are passed as keyword
# arguments to the model's forward (HF-style forward(**batch)):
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
print(f"Total: {report.breakdown.total} bytes")
```


The profiler uses `torch.device("meta")` so that all tensor allocations are shape-only — a model with billions of parameters uses near-zero real RAM. A dispatch-mode activation tracker records every ATen operation and computes exact last-use storage liveness, and the profiler computes the analytical memory requirements for the backward pass.


See [docs/vram-computation.md](docs/vram-computation.md) for how the memory math works.

## Mixed precision

`mixed_precision` models native AMP (automatic mixed precision): parameters,
gradients, and optimizer states stay fp32, and only activations run at the
mixed-precision dtype (e.g. `bf16`). Combine `--mixed-precision` with
`--master-weights` to switch to stored-precision mode, where parameters are
stored at the mixed-precision dtype with an fp32 master copy for the optimizer
step. `--master-weights` without `--mixed-precision` is an error.

## Docker

`docker/build_docker.sh` builds both images sequentially with the same
`GPU_BACKEND` (default `cpu`) — base first, dev second — so the shared
`/opt/venv` always stays in sync:

```bash
docker/build_docker.sh                      # CPU torch (default)
GPU_BACKEND=gpu_amd docker/build_docker.sh  # ROCm torch in both images
```

The base image is runtime-only (fixed UID/GID 1000); the dev image extends it
with your host user mapped in and the dev tooling on top:

```bash
docker run --rm vram_guard:base python -m vram_guard --help            # runtime
docker run --rm -it -v "$(pwd):/workspace" -u dev vram_guard:dev bash  # interactive dev
```

See [docs/docker.md](docs/docker.md) for the two-image design: a runtime-only base image that owns the shared `/opt/venv`, and a dev image with your user mapped in.

## Development

```bash
# Run tests (GPU tests are deselected by default)
uv run pytest

# Include the GPU calibration suite (requires a CUDA/ROCm GPU)
uv run pytest --gpu

# Lint / format / type check
uv run ruff check .
uv run ruff format --check .
uv run pyright
```

The GPU tests under `tests/gpu/` run a real forward/backward/optimizer step on
the device and compare the measured peak allocation against the profiler's
offline estimate. They are marked `@pytest.mark.gpu` and only collected when
`--gpu` is passed; the suite skips itself when no CUDA/ROCm device is
available.
