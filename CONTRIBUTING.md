# Contributing

Thanks for contributing to vram_guard. This guide covers local setup, running
the checks, and the release flow.

## Setup

### Local with uv

vram_guard has no GPU requirements for development. Pick the torch extra that
matches your environment:

```bash
uv sync --extra cpu          # CPU-only (default)
uv sync --extra gpu_nvidia   # NVIDIA CUDA 12.6
uv sync --extra gpu_amd      # AMD ROCm 7.1
```

### Docker

```bash
docker/build_docker.sh
docker run --rm -it -v "$(pwd):/workspace" -u dev vram_guard:dev bash
```

The repo ships GPU devcontainer variants for both backends
(`.devcontainer/gpu-nvidia` and `.devcontainer/gpu-amd`), which is the easiest
way to run the real-device example notebooks. See [docs/docker.md](docs/docker.md)
for details.

### Notebooks

The example notebooks live in `examples/`. The devcontainer has Jupyter
installed; execute a notebook and re-bake its outputs with:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace examples/profile_gpu_detr.ipynb
```

If the `python3` kernel is unavailable, pass
`--ExecutePreprocessor.kernel_name=vram-guard`. The two GPU notebooks
(`profile_gpu_detr.ipynb`, `profile_gpu_vit.ipynb`) require a CUDA or ROCm GPU;
they raise with setup instructions when none is present.

## Checks

Run the full gate with `./ci.sh`, or step by step:

```bash
uv run ruff check .
uv run ruff format . --check
uv run ruff check src --select D   # docstring gate (Google convention)
uv run pyright
uv run pytest
```

- The docstring gate (`ruff check src --select D`) enforces Google-style
  docstrings on all public API in `src/`.
- GPU comparison tests under `tests/gpu/` are marked `@pytest.mark.gpu` and are
  deselected by default. Pass `--gpu` on a machine with a CUDA/ROCm device to
  include them: `uv run pytest tests/gpu --gpu`.

## Pre-commit hooks

Enable the shared pre-commit hooks once:

```bash
git config --local core.hooksPath .githooks
```

## Conventions

- **Python 3.10+** syntax.
- **Ruff** for linting and formatting (`line-length = 120`, double quotes).
- **Pyright** in standard mode.
- **Tests** located in `tests/unit`, `tests/integration`, and `tests/cli`.
- **Conventional commits**: `feat(cli): ...`, `docs(...): ...`,
  `fix(...): ...`, `chore(...): ...`, `ci(...): ...`, `refactor(...): ...`.

## Pull requests and releases

- PRs target `main`; CI enforces the checks above on every opened or updated
  PR.
- Releases are cut by pushing a tag named after the version in
  `pyproject.toml` (e.g. `v0.4.0`). The release workflow re-runs the full CI
  gate, builds the wheel and sdist, and attaches them to a GitHub release. It
  extracts the matching `## [x.y.z]` section from `CHANGELOG.md` as the release
  body, so every release needs a Keep a Changelog entry. Installers pull the
  prebuilt wheel from that release, not from PyPI.
