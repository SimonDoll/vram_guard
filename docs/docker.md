# Docker

vram_guard provides a runtime **base** image and an interactive **dev** image. Both share `/opt/venv` and are built sequentially with matching PyTorch backends.

## Overview

| Image | Tag | Purpose |
|---|---|---|
| `docker/base.Dockerfile` | `vram_guard:base` | Runtime profiler image; owns shared `/opt/venv` |
| `docker/dev.Dockerfile` | `vram_guard:dev` | Interactive dev image with dev tools and host UID mapping |

## GPU backend selection

PyTorch is selected via project extras (`cpu`, `gpu_nvidia`, `gpu_amd`). Set `GPU_BACKEND` when building:

| `GPU_BACKEND` | Extra | Torch wheel source | Target |
|---|---|---|---|
| `cpu` (default) | `cpu` | `whl/cpu` | CPU runtime |
| `gpu_nvidia` | `gpu_nvidia` | `whl/cu126` | NVIDIA GPUs (CUDA 12.6) |
| `gpu_amd` | `gpu_amd` | `whl/rocm7.1` | AMD GPUs (ROCm 7.1) |

## Build & run

Build both images:

```bash
docker/build_docker.sh                       # CPU default
GPU_BACKEND=gpu_nvidia docker/build_docker.sh # NVIDIA CUDA
```

### Run base image

```bash
docker run --rm vram_guard:base python -m vram_guard --help
```

### Run dev image

```bash
docker run --rm -it -v "$(pwd):/workspace" -u dev vram_guard:dev bash
```

## Shared venv & permissions

`/opt/venv` and `/workspace` are owned by `user:base` with mode 775 and the setgid bit. Users in group `base` (including `dev`) have full access to install and manage packages with `uv` without requiring runtime `chmod` or `chown`.

## Devcontainer

Open the repository in VS Code via **Dev Containers: Reopen in Container**.

Highlights:
- **User mapping**: Maps host UID/GID to container user `dev`.
- **Cache sharing**: Host `~/.cache/uv` bind-mounted to `/opt/uv-cache` for fast dependency caching.
- **Tooling**: Includes git, GitHub CLI (`gh`), Node.js, Bun, OpenCode CLI (`opencode-ai`), and pre-installed extensions (Ruff, Even Better TOML, Python).
- **Git hooks**: Configured to run `uv run pre-commit` with pyright and ruff.
- **Authentication**: `gh` auth bootstraps from host `~/.netrc`. OpenCode auth is configured directly inside the container via `opencode auth`.
