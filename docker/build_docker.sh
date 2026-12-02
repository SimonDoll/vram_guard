#!/usr/bin/env bash
set -euo pipefail

# Builds base (fixed UID/GID 1000) then dev (host UID/GID) with the same GPU_BACKEND.
#   docker/build_docker.sh                                    # CPU torch (default)
#   GPU_BACKEND=gpu_amd docker/build_docker.sh                # ROCm torch
#   VRAM_NO_CACHE=1 docker/build_docker.sh                    # full rebuild
#
# Tags: per-backend vram_guard:{base,dev}-{cpu|nvidia|amd}, so several backends
# can coexist locally (the .devcontainer variants pin these tags). The untagged
# vram_guard:{base,dev} aliases always point at the backend built LAST, keeping
# the plain `docker run ... vram_guard:dev` commands in docs/docker.md working.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GPU_BACKEND="${GPU_BACKEND:-cpu}"
USER_UID="${USER_UID:-$(id -u)}"
USER_GID="${USER_GID:-$(id -g)}"
BUILD=(docker build)
if [ "${VRAM_NO_CACHE:-0}" = "1" ]; then
  BUILD+=(--no-cache)
fi

case "${GPU_BACKEND}" in
  cpu|gpu_nvidia|gpu_amd) ;;
  *)
    echo "error: GPU_BACKEND must be one of: cpu, gpu_nvidia, gpu_amd (got '${GPU_BACKEND}')" >&2
    exit 1
    ;;
esac

case "${GPU_BACKEND}" in
  cpu)        TAG_SUFFIX="cpu" ;;
  gpu_nvidia) TAG_SUFFIX="nvidia" ;;
  gpu_amd)    TAG_SUFFIX="amd" ;;
esac

# The AMD backend needs a ROCm base image: torch's rocm build imports the `amdsmi`
# PyPI wrapper at startup, which dlopens libamd_smi.so (not shipped by the wheel,
# and AMD publishes no Debian packages). The plain 7.1 tag (~1.2 GB) carries it.
case "${GPU_BACKEND}" in
  gpu_amd) BASE_IMAGE="rocm/dev-ubuntu-24.04:7.1" ;;
  *)       BASE_IMAGE="python:3.13-slim-bookworm" ;;
esac

echo "==> [1/2] vram_guard:base-${TAG_SUFFIX} (GPU_BACKEND=${GPU_BACKEND}, base=${BASE_IMAGE}, UID/GID 1000)"
"${BUILD[@]}" \
  --build-arg USER_UID=1000 \
  --build-arg USER_GID=1000 \
  --build-arg GPU_BACKEND="${GPU_BACKEND}" \
  --build-arg BASE_IMAGE="${BASE_IMAGE}" \
  -f "${REPO_ROOT}/docker/base.Dockerfile" \
  -t "vram_guard:base-${TAG_SUFFIX}" \
  -t vram_guard:base \
  "${REPO_ROOT}"

echo "==> [2/2] vram_guard:dev-${TAG_SUFFIX} (GPU_BACKEND=${GPU_BACKEND}, host UID/GID ${USER_UID}/${USER_GID})"
"${BUILD[@]}" \
  --build-arg USER_UID="${USER_UID}" \
  --build-arg USER_GID="${USER_GID}" \
  --build-arg GPU_BACKEND="${GPU_BACKEND}" \
  --build-arg BASE_IMAGE="vram_guard:base-${TAG_SUFFIX}" \
  -f "${REPO_ROOT}/docker/dev.Dockerfile" \
  -t "vram_guard:dev-${TAG_SUFFIX}" \
  -t vram_guard:dev \
  "${REPO_ROOT}"

echo "==> Done: vram_guard:dev-${TAG_SUFFIX} (+ alias vram_guard:dev) built with GPU_BACKEND=${GPU_BACKEND}"
