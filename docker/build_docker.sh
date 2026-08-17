#!/usr/bin/env bash
set -euo pipefail

# Build both docker images sequentially with the same PyTorch backend:
#   docker/build_docker.sh                # CPU torch (default)
#   GPU_BACKEND=gpu_amd docker/build_docker.sh
# The base image (runtime-only, fixed UID/GID 1000) is built first; the dev
# image extends it with the host user's UID/GID. Both must use the same
# GPU_BACKEND so the shared /opt/venv stays in sync.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GPU_BACKEND="${GPU_BACKEND:-cpu}"
USER_UID="${USER_UID:-$(id -u)}"
USER_GID="${USER_GID:-$(id -g)}"

case "${GPU_BACKEND}" in
  cpu|gpu_nvidia|gpu_amd) ;;
  *)
    echo "error: GPU_BACKEND must be one of: cpu, gpu_nvidia, gpu_amd (got '${GPU_BACKEND}')" >&2
    exit 1
    ;;
esac

echo "==> [1/2] vram_guard:base (GPU_BACKEND=${GPU_BACKEND}, UID/GID 1000)"
docker build \
  --build-arg USER_UID=1000 \
  --build-arg USER_GID=1000 \
  --build-arg GPU_BACKEND="${GPU_BACKEND}" \
  -f "${REPO_ROOT}/docker/base.Dockerfile" \
  -t vram_guard:base \
  "${REPO_ROOT}"

echo "==> [2/2] vram_guard:dev (GPU_BACKEND=${GPU_BACKEND}, host UID/GID ${USER_UID}/${USER_GID})"
docker build \
  --build-arg USER_UID="${USER_UID}" \
  --build-arg USER_GID="${USER_GID}" \
  --build-arg GPU_BACKEND="${GPU_BACKEND}" \
  -f "${REPO_ROOT}/docker/dev.Dockerfile" \
  -t vram_guard:dev \
  "${REPO_ROOT}"

echo "==> Done: vram_guard:base and vram_guard:dev built with GPU_BACKEND=${GPU_BACKEND}"
