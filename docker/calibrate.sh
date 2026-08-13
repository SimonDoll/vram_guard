#!/usr/bin/env bash
set -euo pipefail

# Run `vguard calibrate` inside the ROCm container with AMD GPU passthrough.
# Callable from any directory. Builds the image on first use.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

IMAGE_TAG="${IMAGE_TAG:-vram_guard:rocm}"

if ! docker image inspect "${IMAGE_TAG}" >/dev/null 2>&1; then
  docker build \
    -f "${REPO_ROOT}/docker/rocm.Dockerfile" \
    -t "${IMAGE_TAG}" \
    "${REPO_ROOT}"
fi

docker run --rm \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  "${IMAGE_TAG}" \
  python -m vram_guard calibrate "$@"
