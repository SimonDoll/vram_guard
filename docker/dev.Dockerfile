# syntax=docker/dockerfile:1

FROM vram_guard:base

# Map the host user into the image (see build_docker.sh).
ARG USER_UID=1000
ARG USER_GID=1000

# Must match the base image's GPU_BACKEND (shared /opt/venv).
ARG GPU_BACKEND=cpu

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    BUN_INSTALL=/usr/local/bun \
    PATH="/opt/venv/bin:/usr/local/bun/bin:${PATH}"

# ---- Install system dev tools ------------------------------------------
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
    git \
    vim \
    curl \
    htop \
    sudo \
    gnupg \
    ca-certificates \
    unzip \
    ripgrep \
    # Bun (pinned; npm-compatible, used for the OpenCode plugin pre-cache)
    && curl -fsSL https://bun.sh/install | bash -s -- bun-v1.3.14 \
    && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
    | gpg --dearmor -o /usr/share/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
    | tee /etc/apt/sources.list.d/github-cli.list > /dev/null \
    && apt-get update && apt-get install -y --no-install-recommends gh \
    && rm -rf /var/lib/apt/lists/*

# ---- Create dev user and hand over the shared venv ---------------------
# Hand over the base user's account (uid/gid 1000) to 'dev', or create 'dev' with host ids.
# No chown -R of /opt/venv: base created it with group-writable dirs (775 + setgid +
# default ACL g:base:rwx); adding dev to group base is what grants access. /home/user
# chown covers the skel dotfiles.
RUN if [ "${USER_UID}" -eq 1000 ] && [ "${USER_GID}" -eq 1000 ]; then \
        usermod -l dev user; \
    else \
        groupadd --gid "${USER_GID}" dev \
        && useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /bin/bash dev \
        && chown -R dev:base /home/user; \
    fi \
    && usermod -d /home/user dev \
    && usermod -aG base dev

# ---- Passwordless sudo for the dev user ----------------------------------
RUN echo "dev ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/dev \
    && chmod 0440 /etc/sudoers.d/dev

# ---- OpenCode CLI from the pinned glibc release (no node/npm needed) ----
# The official image ships a musl-linked binary that cannot run on bookworm;
# the pinned glibc asset runs on python:3.13-slim-bookworm with no extra libs.
RUN curl -fsSL https://github.com/anomalyco/opencode/releases/download/v1.18.18/opencode-linux-x64.tar.gz \
    | tar -xz -C /usr/local/bin \
    && /usr/local/bin/opencode --version

USER dev

# Pre-install OpenCode plugins so first launch needs no network.
# --ignore-scripts: oh-my-openagent's postinstall deletes its own cache dir.
RUN --mount=type=cache,target=/home/user/.bun,sharing=locked,uid=1000,gid=1000,mode=0777 \
    mkdir -p /home/user/.cache/opencode/packages/oh-my-openagent@latest \
    && cd /home/user/.cache/opencode/packages/oh-my-openagent@latest \
    && printf '{"dependencies":{"oh-my-openagent":"latest"}}\n' > package.json \
    && bun install --ignore-scripts \
    && mkdir -p /home/user/.cache/opencode/packages/opencode-gemini-auth@latest \
    && cd /home/user/.cache/opencode/packages/opencode-gemini-auth@latest \
    && printf '{"dependencies":{"opencode-gemini-auth":"latest"}}\n' > package.json \
    && bun install --ignore-scripts

# ---- Convenience helpers for the dev user ------------------------------------
RUN echo "source /opt/venv/bin/activate" >> /home/user/.bashrc \
    && printf '"\e[A": history-search-backward\n"\e[B": history-search-forward\n' > /home/user/.inputrc

# ---- Empty workspace in the image; source is bind-mounted from the host at runtime
USER dev
RUN find /workspace -mindepth 1 -maxdepth 1 -exec rm -rf {} +
WORKDIR /workspace

CMD ["bash"]
