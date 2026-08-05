#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Build the dev image using the current host user's UID/GID.
USER_UID=$(id -u)
USER_GID=$(id -g)

docker build \
  --build-arg USER_UID="${USER_UID}" \
  --build-arg USER_GID="${USER_GID}" \
  -f "${REPO_ROOT}/docker/dev.Dockerfile" \
  -t vram_guard:dev \
  "${REPO_ROOT}"
