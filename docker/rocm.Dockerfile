# syntax=docker/dockerfile:1
# ROCm calibration image for vram_guard.
#
# Deliberately NOT based on pytorch/pytorch:*-rocm: the upstream ROCm wheel
# does not include gfx1201 kernels for this machine's RX 9070 XT, so GPU ops
# fail with HIPBLAS_STATUS_INTERNAL_ERROR (see sandbox/README.md). Instead we
# start from a plain base, install the project with the CPU torch from
# uv.lock, then override torch with the AMD multi-arch wheel that bundles the
# gfx1201 kernels.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /workspace

# libatomic + libgomp are required by the AMD ROCm torch wheel at import time.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
    libatomic1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install deps (cached layer)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv venv /opt/venv && uv sync --locked --no-dev --no-install-project

# Copy ALL project files (dockerignore already filters); then install project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv sync --locked --no-dev

# Override the CPU torch from uv.lock with the AMD multi-arch wheel so
# torch.cuda.is_available() is True inside the container. Pinned to the exact
# version validated in the sandbox (sandbox/README.md).
RUN uv pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
    "torch[device-gfx1201]==2.11.0+rocm7.13.0"

CMD ["bash"]
