# syntax=docker/dockerfile:1
FROM python:3.13-slim-bookworm

# Pin uv for reproducible builds (bump deliberately).
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_CACHE_DIR=/opt/uv-cache \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

ARG USER_UID=1000
ARG USER_GID=1000

# GPU_BACKEND selects the PyTorch extra (cpu | gpu_nvidia | gpu_amd); all three are pinned in uv.lock.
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

# Shared dirs owned by user:base, group-writable, setgid, ACLs for group base (/opt/venv, /opt/uv-cache, /workspace)
RUN mkdir -p /opt/venv /opt/uv-cache /workspace \
    && chown -R user:base /opt/venv /opt/uv-cache /workspace \
    && chmod -R 775 /opt/venv /opt/uv-cache /workspace \
    && find /opt/venv /opt/uv-cache /workspace -type d -exec chmod g+s {} + \
    && setfacl -R -m g:base:rwx /opt/venv /opt/uv-cache /workspace \
    && setfacl -R -d -m g:base:rwx /opt/venv /opt/uv-cache /workspace

# Install deps (cached layer)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/opt/uv-cache,sharing=locked,uid=1000,gid=1000 \
    uv venv /opt/venv && uv sync --locked --no-dev --no-install-project --extra "${GPU_BACKEND}"

# Copy ALL project files (dockerignore already filters); then install project
COPY . .
RUN --mount=type=cache,target=/opt/uv-cache,sharing=locked,uid=1000,gid=1000 \
    uv sync --locked --no-dev --extra "${GPU_BACKEND}"

CMD ["bash"]
