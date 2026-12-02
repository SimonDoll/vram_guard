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

vram_guard is distributed as a GitHub release artifact, not on PyPI. Install
the prebuilt wheel from the latest release into the venv where `train.model`
is already importable and runnable, then run `vguard`.

Prebuilt wheels do NOT embed `[tool.uv.sources]`, so `torch` resolution depends
on whether the target environment already has PyTorch:

- **Target venv already has `torch` (normal case for training projects):**
  install without extras (add `nvidia-ml-py` or `amdsmi` separately only if
  needed):

```bash
# Latest release wheel (recommended). Bump the version in the URL on each release.
uv pip install 'vram_guard @ https://github.com/SimonDoll/vram_guard/releases/latest/download/vram_guard-1.0.0-py3-none-any.whl'
```

- **Fresh venv without `torch`:** pick the matching extra and pass
  `--torch-backend` so `uv` uses the corresponding PyTorch wheel index instead
  of pulling default CUDA wheels from PyPI:

```bash
uv pip install --torch-backend=cpu 'vram_guard[cpu] @ https://github.com/SimonDoll/vram_guard/releases/latest/download/vram_guard-1.0.0-py3-none-any.whl'
uv pip install --torch-backend=cu126 'vram_guard[gpu_nvidia] @ https://github.com/SimonDoll/vram_guard/releases/latest/download/vram_guard-1.0.0-py3-none-any.whl'  # CUDA torch (cu126 wheels)
uv pip install --torch-backend=rocm7.1 'vram_guard[gpu_amd] @ https://github.com/SimonDoll/vram_guard/releases/latest/download/vram_guard-1.0.0-py3-none-any.whl'  # ROCm torch (rocm7.1 wheels)

# Or the bleeding-edge git checkout, for development:
uv pip install --torch-backend=cpu 'vram_guard[cpu] @ git+https://github.com/SimonDoll/vram_guard.git'
```

Or declare it in the project's `pyproject.toml` and let `uv sync` handle it.
For projects that already depend on `torch`, omit `[cpu]` so `uv` does not pull
PyPI CUDA `torch`:

```toml
[project]
dependencies = [
    "vram_guard @ https://github.com/SimonDoll/vram_guard/releases/latest/download/vram_guard-1.0.0-py3-none-any.whl",
]
```

If the project does not already declare `torch`, either use `"vram_guard[cpu] @ ..."`
with a PyTorch `[[tool.uv.index]]` / `[tool.uv.sources]` entry (or `--index`
on `uv sync`), or install into the venv with `uv pip install --torch-backend=cpu`.
The extras are mutually exclusive; install at most one. Requires Python >= 3.10
and PyTorch >= 2.1.

## 3. The factory pattern

`vguard profile` builds the model through a factory you point at:

```bash
vguard profile --factory train.model:build_model --shape 2,512
```

`MODULE:ATTR` is a dotted module path plus attribute — the same import your
training code already uses. vram_guard imports it like any other Python
module, so it resolves wherever the model code is importable (section 2
guarantees that: you run `vguard` in the environment that already runs your
model). The factory signature is:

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

budget = 6 * 1024**3  # 6 GB
print(report.formatted_output)  # always show where the memory goes
if report.breakdown.peak_estimate > budget:
    raise SystemExit(f"model peak needs {report.breakdown.peak_estimate} bytes, budget {budget}")
```

`report.breakdown.peak_estimate` is the realistic peak in bytes: the
always-resident components (parameters, master weights, optimizer state) plus
the maximum over the three phases that never peak simultaneously — forward
activations, the backward phase, and the optimizer step (gradients plus
step-transient intermediates) — plus a default 256 MiB platform-overhead
padding for the always-resident CUDA context / kernel workspaces. The padding
lives in `ProfileConfig.platform_overhead_bytes`; set it to 0 if you do not
want it in the gate. `report.breakdown.total` is the sum of all components
(no padding); both are byte counts. `report.formatted_output` is the rendered
markdown or JSON string. Print it before the budget check so the breakdown is
visible when the gate fails.

## 6. CI integration (GitHub Actions)

The model's dependencies must be available to the CI job: install the project
(which also makes `train.model` importable) and vram_guard into the same
environment, then run the gate:

```yaml
- name: Install uv
  uses: astral-sh/setup-uv@v6
- name: Install project deps (+ vram_guard)
  run: uv sync --extra vram-guard   # vram_guard declared in pyproject.toml (see section 2)
- name: Check model VRAM budget
  run: uv run vguard profile --factory train.model:build_model --shape 2,512 --max-peak 6GB
```

Exit codes: 0 = fits, 1 = over budget or error. The gate message goes to
stderr; add `--format json` to keep stdout machine-readable, and `--output
report.json` still writes the report file. `--max-peak` accepts binary sizes
(GB/MB/KB; GiB/MiB/KiB also accepted).

## 7. Common pitfalls

- torch is not a base dependency, and prebuilt wheels do not embed
  `[tool.uv.sources]`: `[cpu]` / `[gpu_*]` extras pull `torch` from PyPI unless
  `--torch-backend` (with `uv pip install`) or a custom `uv` index is used.
  Projects that already depend on `torch` can install bare `vram_guard` without
  extras.
- Meta-device constraints: forward must not do real compute or data-dependent
  shapes (no `.item()`, `.cpu()`, branching on tensor values).
- HF-style models need a schema dict (`--input batch_schema.json`), not
  `--shape`.
- All units are binary: GB == GiB (GPU VRAM is marketed in GB but is a
  binary amount), so do not assume decimal.
- `--max-peak` gates on the per-device realistic peak (per-rank when
  `--world-size > 1`), NOT the cluster peak.
- The gate compares `peak_estimate` (always-resident components + max over
  phases + platform-overhead padding), not the sum of all components.

## 8. Repo dev workflow

```bash
uv sync --extra cpu
uv run ruff check .
uv run ruff format .
uv run pyright
uv run pytest
./ci.sh
```

`./ci.sh` runs ruff (fix mode), pyright, the unit/integration/CLI tests, and a docstring gate (`uv run ruff check src --select D`, ruff pydocstyle with the Google convention).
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
