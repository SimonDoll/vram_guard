#!/usr/bin/env bash
set -euo pipefail

# Build the base image. Callable from any directory.
# The base user/group IDs are fixed constants; the base image is intentionally
# not tied to the host user.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BASE_UID=1000
BASE_GID=1000

# PyTorch build selection: which project extra to sync (cpu | gpu_nvidia | gpu_amd).
# Each extra maps torch to its own wheel index in pyproject.toml; uv.lock pins
# all three variants. Default "cpu": plain CPU torch, no GPU needed.
GPU_BACKEND="${GPU_BACKEND:-cpu}"

case "${GPU_BACKEND}" in
  cpu|gpu_nvidia|gpu_amd) ;;
  *)
    echo "error: GPU_BACKEND must be one of: cpu, gpu_nvidia, gpu_amd (got '${GPU_BACKEND}')" >&2
    exit 1
    ;;
esac

docker build \
  --build-arg USER_UID="${BASE_UID}" \
  --build-arg USER_GID="${BASE_GID}" \
  --build-arg GPU_BACKEND="${GPU_BACKEND}" \
  -f "${REPO_ROOT}/docker/base.Dockerfile" \
  -t vram_guard:base \
  "${REPO_ROOT}"
