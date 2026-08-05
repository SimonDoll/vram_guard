#!/usr/bin/env bash
set -euo pipefail

# Build the base image. Callable from any directory.
# The base user/group IDs are fixed constants; the base image is intentionally
# not tied to the host user.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BASE_UID=1000
BASE_GID=1000

docker build \
  --build-arg USER_UID="${BASE_UID}" \
  --build-arg USER_GID="${BASE_GID}" \
  -f "${REPO_ROOT}/docker/base.Dockerfile" \
  -t vram_guard:base \
  "${REPO_ROOT}"
