# vram_guard

PyTorch VRAM profiler. Estimate training memory on CPU via the meta device.

Profile any `nn.Module` without a GPU. The profiler builds your model on `torch.device("meta")`, runs a simulated forward pass with activation tracking, and computes the full training memory footprint: parameters, gradients, optimizer states, and peak activations.

## Install

PyTorch is selected via extras — each maps to its own wheel index, so the same
lockfile serves CPU, CUDA, and ROCm machines. Pick the one matching your setup:

```bash
# CPU-only (default; what CI and the dev docker image use)
uv sync --extra cpu

# NVIDIA GPU (CUDA 12.6 wheels from download.pytorch.org/whl/cu126)
uv sync --extra gpu_nvidia

# AMD GPU (ROCm 7.1 wheels from download.pytorch.org/whl/rocm7.1)
uv sync --extra gpu_amd
```

> **Important:** `uv sync` alone installs **no PyTorch** — torch exists only via
> the three extras (uv has no way to make an extra the default, and the extras
> are mutually exclusive so the lockfile can pin all three wheel builds).
> Always sync with an extra, or use the Makefile (`make sync`, default `cpu`).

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
| Component               | VRAM                |
|-------------------------|---------------------|
| Parameters              | 964 B (964.00 B)    |
| Gradients               | 964 B (964.00 B)    |
| Optimizer States        | 1,928 B (1.88 KiB)  |
| Activations (Forward)   | 328 B (328.00 B)    |
| Activations (Backward)  | 164 B (164.00 B) ±15% |
| **Total**               | 5,312 B (5.19 KiB)  |
```

JSON output:

```bash
vguard profile \
  --factory mymodule:build_model \
  --shape 2,10 \
  --format json
```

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


The profiler uses `torch.device("meta")` so that all tensor allocations are shape-only — a model with billions of parameters uses near-zero real RAM. The profiler walks the module graph, tracks activation sizes via forward hooks, and computes the analytical memory requirements for the backward pass.


See [docs/vram-computation.md](docs/vram-computation.md) for how the memory math works.

## Mixed precision

`mixed_precision` models native AMP (automatic mixed precision): parameters,
gradients, and optimizer states stay fp32, and only activations run at the
mixed-precision dtype (e.g. `bf16`). Combine `--mixed-precision` with
`--master-weights` to switch to stored-precision mode, where parameters are
stored at the mixed-precision dtype with an fp32 master copy for the optimizer
step. `--master-weights` without `--mixed-precision` is an error.

## Docker

Quick start with the base image (builds from anywhere via `docker/build_base.sh`):

```bash
docker/build_base.sh
docker run --rm vram_guard:base python -m vram_guard --help
```

The Docker build selects the PyTorch build with the `GPU_BACKEND` env var —
one of `cpu` (default), `gpu_nvidia`, or `gpu_amd`, matching the project extras:

```bash
GPU_BACKEND=gpu_amd docker/build_base.sh
GPU_BACKEND=gpu_amd docker/build_dev.sh
```

The base and dev images must use the same `GPU_BACKEND`. The dev image defaults
to `cpu`, so a plain `docker/build_dev.sh` is unaffected.

For interactive development with the dev image (maps your host UID/GID into the `dev` user):

```bash
docker/build_dev.sh
docker run --rm -it -v "$(pwd):/workspace" -u dev vram_guard:dev bash
```

See [docs/docker.md](docs/docker.md) for the two-image design: a runtime-only base image that owns the shared `/opt/venv`, and a dev image with your user mapped in.

## Development

The Makefile wraps the uv workflow and always passes the torch extra:

```bash
make sync        # uv sync --extra cpu (GPU: make sync EXTRA=gpu_amd)
make test        # CPU suite (GPU tests deselected by default)
make test-gpu    # include the GPU calibration suite (needs CUDA/ROCm)
make lint        # ruff check
make format-check
make typecheck   # pyright
```

Or directly with uv:

```bash
# Run tests (GPU tests are deselected by default)
uv run pytest

# Include the GPU calibration suite (requires a CUDA/ROCm GPU)
uv run pytest --gpu
```

The GPU tests under `tests/gpu/` run a real forward/backward/optimizer step on
the device and compare the measured peak allocation against the profiler's
offline estimate. They are marked `@pytest.mark.gpu` and only collected when
`--gpu` is passed; the suite skips itself when no CUDA/ROCm device is
available.

## Examples

See the [examples/](examples/) folder for Jupyter notebooks that walk through profiling a model with a batch schema and with a sample input.
