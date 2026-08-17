#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Build the dev image using the current host user's UID/GID.
USER_UID=$(id -u)
USER_GID=$(id -g)

# PyTorch build selection: which project extra to sync (cpu | gpu_nvidia | gpu_amd).
# Must match the GPU_BACKEND the base image was built with. Default "cpu": dev
# image behaves exactly as before — CPU torch, no GPU needed.
GPU_BACKEND="${GPU_BACKEND:-cpu}"

case "${GPU_BACKEND}" in
  cpu|gpu_nvidia|gpu_amd) ;;
  *)
    echo "error: GPU_BACKEND must be one of: cpu, gpu_nvidia, gpu_amd (got '${GPU_BACKEND}')" >&2
    exit 1
    ;;
esac

docker build \
  --build-arg USER_UID="${USER_UID}" \
  --build-arg USER_GID="${USER_GID}" \
  --build-arg GPU_BACKEND="${GPU_BACKEND}" \
  -f "${REPO_ROOT}/docker/dev.Dockerfile" \
  -t vram_guard:dev \
  "${REPO_ROOT}"
