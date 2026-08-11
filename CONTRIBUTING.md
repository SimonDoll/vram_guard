# Contributing

## Setup

### Option 1: Local development with uv

```bash
# Sync dependencies and create the virtual environment
uv sync

# Activate the venv (optional — uv run also works)
source .venv/bin/activate
```

### Option 2: Docker

Two images are provided. The base image is runtime-only; the dev image maps your host user into the container.

```bash
# Build both images
docker/build_base.sh
docker/build_dev.sh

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
uv run pytest tests/unit tests/integration tests/cli
```

## Conventions

- **Python 3.10+** syntax only.
- **Ruff** handles linting and formatting (`line-length = 120`, double quotes, spaces).
- **Pyright** runs in standard mode; no `as any` or `# type: ignore` without a strong reason.
- Tests live under `tests/unit`, `tests/integration`, and `tests/cli`.
- Keep docstrings concise. Prefer self-documenting code over verbose comments.
- Factory functions consumed by the profiler can be as simple as `factory() -> nn.Module`. If you want to load a config file inside the factory, accept a `config_path: str | None = None` parameter; the profiler will pass `--model-config` to it automatically.

Enable the shared pre-commit hook (works for both local and container development):

```bash
git config --local core.hooksPath .githooks
```

The hook in `.githooks/pre-commit` runs `uv run pre-commit`, so it resolves to the correct virtual environment in both places. Do not use `pre-commit install` directly — it hardcodes the path to the pre-commit binary and breaks when switching environments.
