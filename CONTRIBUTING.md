# Contributing

## Setup

### Option 1: Local development with uv

```bash
# Sync dependencies and create the virtual environment.
# CPU torch by default; GPU machines use --extra gpu_nvidia or --extra gpu_amd
uv sync --extra cpu

# Activate the venv (optional — uv run also works)
source .venv/bin/activate
```

### Option 2: Docker

Two images are provided. The base image is runtime-only; the dev image maps your host user into the container. `docker/build_docker.sh` builds both sequentially with the same `GPU_BACKEND` (default `cpu`):

```bash
# Build both images (CPU torch; GPU: GPU_BACKEND=gpu_amd docker/build_docker.sh)
docker/build_docker.sh

# Run an interactive dev shell with the project mounted
docker run --rm -it -v "$(pwd):/workspace" -u dev vram_guard:dev bash
```

See [docs/docker.md](docs/docker.md) for the full two-image design, devcontainer usage, and permission model.

## Checks

Run the same checks that pre-commit runs:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

## Conventions

- **Python 3.10+** syntax only.
- **Ruff** handles linting and formatting (`line-length = 120`, double quotes, spaces).
- **Pyright** runs in standard mode; no `as any` or `# type: ignore` without a strong reason.
- Tests live under `tests/unit`, `tests/integration`, and `tests/cli`.
- Keep docstrings concise. Prefer self-documenting code over verbose comments.

Enable the shared pre-commit hook (works for both local and container development):

```bash
git config --local core.hooksPath .githooks
```

The hook in `.githooks/pre-commit` runs `uv run pre-commit`, so it resolves to the correct virtual environment in both places. Do not use `pre-commit install` directly — it hardcodes the path to the pre-commit binary and breaks when switching environments.
