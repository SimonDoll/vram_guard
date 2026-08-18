# Docker

Two images: a slim runtime **base** image that owns a shared `/opt/venv`, and a **dev** image that maps the host user into the container and can use that venv without any `chmod`. `docker/build_docker.sh` builds both sequentially with the same `GPU_BACKEND`, so the two can never drift apart.

## Overview

| Image | Tag | Purpose |
|---|---|---|
| `docker/base.Dockerfile` | `vram_guard:base` | Runtime-only profiler image; owns the shared venv |
| `docker/dev.Dockerfile` | `vram_guard:dev` | Interactive dev image; host UID/GID mapped to user `dev` |

## Base image

The base image is the runtime-only profiler image. It owns the shared venv at `/opt/venv`.

- `FROM python:3.13-slim-bookworm`, with `uv` copied from `ghcr.io/astral-sh/uv:latest`.
- Creates group `base` (GID 1000) and user `user` (UID 1000).
- Creates `/opt/venv` and `/workspace` owned `user:base`, chmod 775 plus the setgid bit on the directories. Group `base` gets read/write; `setfacl` is applied as belt-and-suspenders.
- Sets `UV_PROJECT_ENVIRONMENT=/opt/venv` and `PATH="/opt/venv/bin:$PATH"`. The venv lives at `/opt/venv`, NOT `/workspace/.venv`, so a host bind-mount of `/workspace` never shadows container tools.
- Installs runtime deps only: `uv sync --locked --no-dev --extra "${GPU_BACKEND}"`. `CMD ["bash"]`.
- Built by `docker/build_docker.sh` (works from any directory; base UID/GID are fixed constants).

### GPU backend selection

PyTorch is not a base dependency — it is chosen via the project extras
(`cpu` | `gpu_nvidia` | `gpu_amd`), each mapping `torch` to its own wheel index
in `pyproject.toml` (`download.pytorch.org/whl/cpu`, `/cu126`, `/rocm7.1`).
`[tool.uv] conflicts` keeps the extras mutually exclusive, so one `uv.lock`
pins all three torch variants. The `GPU_BACKEND` build arg selects which extra
to sync into `/opt/venv`.

| GPU_BACKEND | Extra installed | torch wheel source | Use for |
|---|---|---|---|
| `cpu` (default) | `cpu` | `whl/cpu` | CPU-only runtime; plain dev image |
| `gpu_nvidia` | `gpu_nvidia` | `whl/cu126` | NVIDIA GPUs (CUDA 12.6) |
| `gpu_amd` | `gpu_amd` | `whl/rocm7.1` | AMD GPUs (ROCm 7.1) |

```bash
GPU_BACKEND=gpu_amd docker/build_docker.sh   # ROCm 7.1 torch in both images
```

The single script builds the base image first, then the dev image, always with
the same `GPU_BACKEND` — the dev image inherits `/opt/venv` from the base and
re-syncs the same extra as the `dev` user, so base and dev can never drift
apart. The default `cpu` keeps both images on plain CPU torch.

```bash
docker/build_docker.sh
```

Run the profiler:

```bash
docker run --rm vram_guard:base python -m vram_guard --help
```

## Dev image

The dev image extends the base image and adds interactive tooling.

- `FROM vram_guard:base`; build args `USER_UID`/`USER_GID` (default 1000).
- Installs dev tools: git, vim, curl, htop, sudo, gnupg, ca-certificates, unzip, GitHub CLI (`gh`), Node.js 20.x LTS, Bun, and the OpenCode CLI (`opencode-ai`).
- **User mapping logic**:
  - If host UID/GID == 1000/1000: renames the base `user` account to `dev` (home stays `/home/user`).
  - Otherwise: creates a new `dev` user/group with the host IDs and hands over the base user's home.
- Adds `dev` to the `base` group (this is what grants venv access).
- No `chown -R` of `/opt/venv`: the base image creates it with group-writable directories (775 + setgid + default ACL `g:base:rwx`), so group `base` can create/remove/replace files. `uv` writes package files 644 root-owned (group read-only in place), but install/upgrade/uninstall all work through the directory permissions; files the dev user creates are dev-owned 664.
- Installs dev dependencies as the dev user: `uv sync --locked --extra "${GPU_BACKEND}"` (must match the base image's `GPU_BACKEND`; default `cpu` keeps the dev image CPU-only).
- Passwordless sudo for `dev` (sudoers.d entry).
- The venv auto-activates in interactive bash (`.bashrc` sources `/opt/venv/bin/activate`); `.inputrc` adds arrow-up/down history search.
- `WORKDIR /workspace`; **no ENTRYPOINT** (a deliberate design decision — the base image's `CMD ["bash"]` and the dev image's own `CMD ["bash"]` give you an interactive shell directly).

Built by `docker/build_docker.sh` as the second step (reads host `id -u`/`id -g` automatically; overridable via `USER_UID`/`USER_GID` env):

```bash
docker/build_docker.sh
```

Run an interactive shell with the project mounted:

```bash
docker run --rm -it -v "$(pwd):/workspace" -u dev vram_guard:dev bash
```

## Shared venv & permissions

This is the core design: no runtime `chmod` is needed.

- `/opt/venv` and `/workspace` are owned `user:base` with mode 775 and the setgid bit. Every new file or directory inherits group `base`; the default ACL makes every new directory group-writable.
- Any user who is a member of group `base` (the base `user` and any dev `dev`) gets full read/write access to the directories — which is what makes `uv pip install` work.
- Verified behavior: a dev user with a completely different UID (e.g. 1005) can run `uv pip install <pkg>` into `/opt/venv` with no permission changes.
- Mechanism: directories 775 + setgid + default ACL `g:base:rwx` are the entire mechanism (uv writes files 644 root-owned; replacing them only needs directory write — the default ACL makes umask irrelevant, verified: builds with and without `umask 002` produce byte-identical permissions). The `setfacl` xattrs do survive into child image layers (verified on Docker 28.3.2/BuildKit).

## Devcontainer

`.devcontainer/devcontainer.json` builds the dev image, sets `remoteUser: dev`, and `updateRemoteUserUID: true` so file ownership matches the host.

- Only `~/.netrc`, `~/.cache/uv`, and `~/.config/gh` are mounted (into `/home/user/.netrc`, `/opt/uv-cache`, and `/home/user/.config/gh`) — deliberately NOT `~/.ssh` (container isolation) and not `~/.gitconfig`. No volume is mounted at `/workspace/.venv`: the venv stays in the image at `/opt/venv` (see the base image notes), so a stale empty `.venv` never shadows host tooling.
- The host `~/.cache/uv` is bind-mounted into `/opt/uv-cache` (the image's `UV_CACHE_DIR`) so the container reuses the host's uv wheel cache. The `initializeCommand` runs `mkdir -p` on the host cache dir first, so the mount never fails on a machine without one — an empty dir is created and uv populates it. uv's cache is lock-protected and platform-keyed, so sharing with the host is safe; on a macOS/Windows host the cached wheels simply don't match the Linux container and uv re-downloads. Image builds additionally use a build-time `--mount=type=cache` for `/opt/uv-cache`.
- The host `~/.config/gh` is bind-mounted into `/home/user/.config/gh`, so the container's GitHub CLI reuses the host's `gh` authentication (`hosts.yml`) instead of requiring a separate `gh auth login` inside the container. The `initializeCommand` also pre-creates this host dir. Note the tradeoff: the container can read the host's GitHub token — acceptable for a dev container, but keep this in mind before mounting untrusted projects.
- Extensions: Ruff (`charliermarsh.ruff`), Even Better TOML (`tamasfe.even-better-toml`), Python (`ms-python.python`).
- `postStartCommand` sets `core.hooksPath` to `.githooks` so the shared `uv run pre-commit` wrapper is used instead of a hardcoded-binary install. The pyright pre-commit hook is a `language: system` hook that runs `uv run pyright`: `[tool.pyright]` in `pyproject.toml` declares no `venvPath`/`venv`, so pyright resolves the interpreter from `PATH`, and `uv run` always puts the project venv first — `.venv` on the host, `/opt/venv` in the container — so the same config serves both environments.
- Open in VS Code via **Dev Containers: Reopen in Container**.

### OpenCode and OMO

The dev image ships with the OpenCode CLI (`opencode-ai`), Bun, and the two plugins declared in `opencode.jsonc` (`opencode-gemini-auth` and `oh-my-openagent`). Plugin packages are pre-cached under `/home/user/.cache/opencode/packages/`, so the first container launch does not need to download them.

- **Authentication is in-container only.** No host `~/.config/opencode/`, `~/.local/share/opencode/auth.json`, or `~/.omo/` config is mounted. Run `opencode auth` inside the container to authenticate (API-key providers; OAuth providers may need device-code or env-var auth instead).
- **Only project-level OMO config is used.** The repo's `.omo/omo.jsonc` overrides any host `~/.omo/omo.jsonc`.
- **`~/.netrc` is created on demand.** The devcontainer `initializeCommand` pre-creates the host `~/.netrc` file so the bind mount never fails on a fresh machine. The file content is never modified by the devcontainer setup.
