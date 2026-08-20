# AGENTS.md: vram_guard integration playbook

This file tells an AI coding agent how to integrate vram_guard into a user's
project or CI so model VRAM usage is checked before trainings are queued.
Every command below is copy-pasteable. Read the linked docs in section 9 when
a section leaves a question open.

## 1. What this is

vram_guard is a PyTorch VRAM profiler that estimates training memory
(parameters, gradients, optimizer states, peak activations) on CPU via the
meta device, with near-zero real RAM. It ships a `vguard` console script and a
Python API (`vram_guard.profile`). The model is built on
`torch.device("meta")`, a simulated forward pass tracks activation sizes, and
the backward and optimizer phases are computed analytically from those sizes.
No GPU is needed to run it.

## 2. Install into a target project

torch is NOT a base dependency, so pick the extra that matches the target
environment:

```bash
pip install 'vram_guard[cpu]'        # torch absent: CPU wheels
pip install vram_guard               # torch already installed: no extra needed
pip install 'vram_guard[gpu_nvidia]' # CUDA torch (cu126 wheels)
pip install 'vram_guard[gpu_amd]'    # ROCm torch (rocm7.1 wheels)
```

Requires Python >= 3.10 and PyTorch >= 2.0. The extras are mutually exclusive;
install exactly one. In CI, install into the same venv that runs the training
job so the factory module is importable.

## 3. The factory pattern

`vguard profile` builds the model through a factory you point at:

```bash
vguard profile --factory train.model:build_model --shape 2,512
```

`MODULE:ATTR` is a dotted module path plus attribute, importable in the
environment where vguard runs (the target project's venv or cwd). The factory
signature is:

```python
def build_model(config_path: str | None = None) -> nn.Module: ...
```

`config_path` is optional; pass it via `--model-config PATH`. The model is
built on `torch.device("meta")`, so `forward` must do NO real compute and NO
data-dependent shapes: no `.item()`, no `.cpu()`, no branching on tensor
values. Shape introspection (`x.shape`) is fine.

## 4. Input specification

Single-tensor models: `--shape 2,10` (comma-separated ints, default dtype
float32, override with `--input-dtype`).

Multi-input / HF-style models (`forward(**batch)`): write a JSON batch schema
file whose keys become kwargs, then pass it with `--input`:

```bash
vguard profile --factory train.model:build_model --input batch_schema.json
```

```json
{
  "input_ids": {"shape": [2, 512], "dtype": "torch.int64"},
  "attention_mask": {"shape": [2, 512], "dtype": "torch.int64"}
}
```

Or build the schema from Python:

```python
from vram_guard import create_batch_schema

schema = create_batch_schema(
    input_ids=([2, 512], "int64"),
    attention_mask=([2, 512], "int64"),
)
```

Exotic inputs (non-tensor leaves, nested structures): `--mode sample` with a
pickled input via `--input sample.pkl`. `--shape` overrides the config file's
schema when `--profile-config` is also given.

## 5. Python API pre-flight

Gate a training launch in code before it starts:

```python
from vram_guard import profile, ProfileConfig, create_batch_schema

config = ProfileConfig(
    model_factory="train.model:build_model",
    batch_schema=create_batch_schema(shape=[2, 512], dtype="float32"),
    optimizer="adamw",
    output_format="markdown",
)
report = profile(config)

budget = 6 * 1024**3  # 6 GiB
if report.breakdown.total > budget:
    raise SystemExit(f"model needs {report.breakdown.total} bytes, budget {budget}")
print(report.formatted_output)
```

`report.breakdown.total` and `report.breakdown.peak_estimate` are byte counts;
`report.formatted_output` is the rendered markdown or JSON string.

## 6. CI integration (GitHub Actions)

```yaml
- name: Check model VRAM budget
  run: |
    pip install 'vram_guard[cpu]'
    vguard profile --factory train.model:build_model --shape 2,512 --max-total 6GiB
```

Exit codes: 0 = fits, 1 = over budget or error. The gate message goes to
stderr; add `--format json` to keep stdout machine-readable, and `--output
report.json` still writes the report file. `--max-total` accepts binary sizes
(GiB/MiB/KiB; GB is an alias for GiB).

## 7. Common pitfalls

- torch is not a base dependency: installs without an extra have no torch and
  fail at import. Always use `vram_guard[cpu]` (or a GPU extra).
- Meta-device constraints: forward must not do real compute or data-dependent
  shapes (no `.item()`, `.cpu()`, branching on tensor values).
- HF-style models need a schema dict (`--input batch_schema.json`), not
  `--shape`.
- All units are binary: GB == GiB here, do not assume decimal.
- `--max-total` gates on the per-device total (per-rank when `--world-size >
  1`), NOT the cluster total.
- The gate compares `total`, not `peak_estimate`.

## 8. Repo dev workflow

```bash
uv sync --extra cpu
uv run ruff check .
uv run ruff format .
uv run pyright
uv run pytest
./ci.sh
```

`./ci.sh` runs ruff (fix mode), pyright, and the unit/integration/CLI tests.
Commits use conventional-commit style: `feat(cli): ...`, `docs(...): ...`.

## 9. Links

- README.md: overview, install, quick start, Python API.
- docs/vram-computation.md: how the memory math works.
- docs/per-layer-and-peft.md: per-layer breakdowns, PEFT/LoRA, HF models.
- docs/docker.md: base/dev Docker images and GPU backend selection.
- examples/: notebooks and runnable models; examples/model_simple.py has a
  `build_tiny_mlp` factory.
- tests/_fixtures.py: `build_simple_model` and other factories usable for
  smoke tests.
