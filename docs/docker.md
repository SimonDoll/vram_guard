# Docker

vram_guard provides a runtime **base** image and an interactive **dev** image. Both share `/opt/venv` and are built sequentially with matching PyTorch backends.

## Overview

| Image | Tags | Purpose |
|---|---|---|
| `docker/base.Dockerfile` | `vram_guard:base{-cpu,-nvidia,-amd}` | Runtime profiler image; owns shared `/opt/venv` |
| `docker/dev.Dockerfile` | `vram_guard:dev{-cpu,-nvidia,-amd}` | Interactive dev image with dev tools and host UID mapping |

The untagged `vram_guard:base` / `vram_guard:dev` are aliases for whichever backend was built last.

## GPU backend selection

PyTorch is selected via project extras (`cpu`, `gpu_nvidia`, `gpu_amd`). Set `GPU_BACKEND` when building:

| `GPU_BACKEND` | Extra | Torch wheel source | Target |
|---|---|---|---|
| `cpu` (default) | `cpu` | `whl/cpu` | CPU runtime |
| `gpu_nvidia` | `gpu_nvidia` | `whl/cu126` | NVIDIA GPUs (CUDA 12.6) |
| `gpu_amd` | `gpu_amd` | `whl/rocm7.1` | AMD GPUs (ROCm 7.1) |

Each backend is tagged separately (`vram_guard:base-cpu`, `vram_guard:dev-nvidia`, ...) so several backends can coexist locally — the devcontainer variants pin these tags (see [Devcontainer](#devcontainer)). The untagged `vram_guard:base` / `vram_guard:dev` tags always point at the backend built last.

## Build & run

Build both images:

```bash
docker/build_docker.sh                       # CPU default
GPU_BACKEND=gpu_nvidia docker/build_docker.sh # NVIDIA CUDA
GPU_BACKEND=gpu_amd docker/build_docker.sh    # AMD ROCm
```

### Run base image

```bash
docker run --rm vram_guard:base python -m vram_guard --help
```

### Run dev image

Containers never see host GPUs unless the devices are passed at run time.

CPU backend:

```bash
docker run --rm -it -v "$(pwd):/workspace" -u dev vram_guard:dev bash
```

`gpu_amd` backend — pass `/dev/kfd`, `/dev/dri`, and add the host's numeric `video` and `render` group IDs (the `render` GID inside Ubuntu/ROCm images often differs from the host's):

```bash
docker run --rm -it -v "$(pwd):/workspace" -u dev \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  vram_guard:dev bash
```

Verify inside the container with `amd-smi` or `python -c "import torch; print(torch.cuda.is_available())"`.

`gpu_nvidia` backend — requires the NVIDIA container toolkit:

```bash
docker run --rm -it -v "$(pwd):/workspace" -u dev --gpus all vram_guard:dev bash
```

## Shared venv & permissions

`/opt/venv` and `/workspace` are owned by `user:base` with mode 775 and the setgid bit. Users in group `base` (including `dev`) have full access to install and manage packages with `uv` without requiring runtime `chmod` or `chown`.

## Devcontainer

Open the repository in VS Code via **Dev Containers: Reopen in Container**. VS Code discovers three variants — pick one from the command palette (**Dev Containers: Open a Workspace Configuration File** lists them all):

| Config | Image | GPU passthrough | `postCreateCommand` extra |
|---|---|---|---|
| `.devcontainer/cpu/devcontainer.json` | `vram_guard:dev-cpu` | — (default) | `cpu` |
| `.devcontainer/gpu-nvidia/devcontainer.json` | `vram_guard:dev-nvidia` | `--gpus=all` | `gpu_nvidia` |
| `.devcontainer/gpu-amd/devcontainer.json` | `vram_guard:dev-amd` | `/dev/kfd`, `/dev/dri`, groups `video`/`render` | `gpu_amd` |

The three variants are standalone configs differing only in image tag, GPU device forwarding, and the torch extra they sync. Build the matching image first (`GPU_BACKEND=gpu_amd docker/build_docker.sh`), then reopen in the corresponding container.

Host prerequisites mirror the plain `docker run` commands above: the NVIDIA container toolkit for `gpu_nvidia`; access to `/dev/kfd` + `/dev/dri` (member of the host `video`/`render` groups) for `gpu_amd`. If `torch.cuda.is_available()` is `False` in the `gpu-amd` devcontainer because the host `render` GID differs from the container's, replace `--group-add=render` in `.devcontainer/gpu-amd/devcontainer.json` with `--group-add=<host-render-gid>` (`getent group render`).

Highlights:
- **User mapping**: Maps host UID/GID to container user `dev`.
- **Cache sharing**: Host `~/.cache/uv` bind-mounted to `/opt/uv-cache` for fast dependency caching.
- **Tooling**: Includes `git`, GitHub CLI (`gh`), `ripgrep`, `vim`, `htop`, and pre-installed VS Code extensions (Ruff, Even Better TOML, Python, Jupyter).
- **Git hooks**: Configured to run `uv run pre-commit` with pyright and ruff.
