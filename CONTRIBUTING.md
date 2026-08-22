# Contributing

## Setup

### Local with uv
```bash
uv sync --extra cpu   # Or --extra gpu_nvidia / --extra gpu_amd
```

### Docker
```bash
docker/build_docker.sh
docker run --rm -it -v "$(pwd):/workspace" -u dev vram_guard:dev bash
```
See [docs/docker.md](docs/docker.md) for details.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

## Conventions

- **Python 3.10+** syntax.
- **Ruff** for linting and formatting (`line-length = 120`, double quotes).
- **Pyright** in standard mode.
- **Tests** located in `tests/unit`, `tests/integration`, and `tests/cli`.

Enable the shared pre-commit hook:
```bash
git config --local core.hooksPath .githooks
```
