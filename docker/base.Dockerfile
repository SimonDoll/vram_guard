# syntax=docker/dockerfile:1
FROM python:3.13-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

ARG USER_UID=1000
ARG USER_GID=1000

# PyTorch build selection: which project extra to install. Each extra maps torch
# to its own wheel index in pyproject.toml (cpu | gpu_nvidia | gpu_amd); uv.lock
# pins all three variants, so --extra just picks the one to sync into /opt/venv.
# Default "cpu" keeps this image identical to a plain CPU torch install.
ARG GPU_BACKEND=cpu

WORKDIR /workspace

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 acl libatomic1 \
    && rm -rf /var/lib/apt/lists/*

# Create base user/group (uid/gid 1000)
RUN groupadd --gid "${USER_GID}" base \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /bin/bash user

# Create shared dirs owned by user:base, group-writable, setgid, ACLs for group base
RUN mkdir -p /opt/venv /workspace \
    && chown -R user:base /opt/venv /workspace \
    && chmod -R 775 /opt/venv /workspace \
    && find /opt/venv /workspace -type d -exec chmod g+s {} + \
    && setfacl -R -m g:base:rwx /opt/venv /workspace \
    && setfacl -R -d -m g:base:rwx /opt/venv /workspace

# Install deps (cached layer)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv venv /opt/venv && uv sync --locked --no-dev --no-install-project --extra "${GPU_BACKEND}"

# Copy ALL project files (dockerignore already filters); then install project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv sync --locked --no-dev --extra "${GPU_BACKEND}"

CMD ["bash"]
