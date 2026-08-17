# syntax=docker/dockerfile:1

FROM vram_guard:base

# Build arguments for host UID/GID matching.
# Pass --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) at build time.
ARG USER_UID=1000
ARG USER_GID=1000

# PyTorch build selection (project extra): cpu | gpu_nvidia | gpu_amd.
# The dev image inherits the base image's /opt/venv, so this must match the
# GPU_BACKEND the base image was built with. Default "cpu" = dev is unaffected.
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
    # Node.js 20.x LTS (required for opencode-ai and plugins)
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    # Bun (used by some OpenCode plugin install paths)
    && curl -fsSL https://bun.sh/install | bash -s -- bun-v1.2.2 \
    && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
    | gpg --dearmor -o /usr/share/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
    | tee /etc/apt/sources.list.d/github-cli.list > /dev/null \
    && apt-get update && apt-get install -y --no-install-recommends gh \
    && rm -rf /var/lib/apt/lists/*

# ---- Create dev user and hand over the shared venv ---------------------
# If host uid/gid match the base user (1000/1000), rename `user` -> `dev`
# (uid stays 1000, primary group stays `base`, home stays /home/user).
# Otherwise create a fresh `dev` user/group and hand over the base home.
RUN if [ "${USER_UID}" -eq 1000 ] && [ "${USER_GID}" -eq 1000 ]; then \
        usermod -l dev user; \
    else \
        groupadd --gid "${USER_GID}" dev \
        && useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /bin/bash dev \
        && chown -R dev:base /home/user; \
    fi \
    && usermod -d /home/user dev \
    && usermod -aG base dev \
    && chown -R dev:base /opt/venv

# ---- Passwordless sudo for the dev user ----------------------------------
RUN echo "dev ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/dev \
    && chmod 0440 /etc/sudoers.d/dev

# ---- Install OpenCode CLI globally (root) --------------------------------
RUN npm install -g opencode-ai

# ---- Install OpenCode CLI and plugins as the dev user --------------------
USER dev
RUN --mount=type=cache,target=/home/user/.cache/uv,sharing=locked,uid=1000,gid=1000 \
    uv sync --locked --extra "${GPU_BACKEND}"

# Pre-install OpenCode plugins so the first container launch does not require network.
# --ignore-scripts is required because oh-my-openagent's postinstall script invalidates
# any existing cache directory named oh-my-openagent@*; we skip the self-deletion here
# and let the plugin's runtime platform-binary setup run on first launch.
RUN mkdir -p /home/user/.cache/opencode/packages/oh-my-openagent@latest \
    && cd /home/user/.cache/opencode/packages/oh-my-openagent@latest \
    && printf '{"dependencies":{"oh-my-openagent":"latest"}}\n' > package.json \
    && npm install --ignore-scripts \
    && mkdir -p /home/user/.cache/opencode/packages/opencode-gemini-auth@latest \
    && cd /home/user/.cache/opencode/packages/opencode-gemini-auth@latest \
    && printf '{"dependencies":{"opencode-gemini-auth":"latest"}}\n' > package.json \
    && npm install --ignore-scripts

# ---- Convenience helpers for the dev user ------------------------------------
RUN echo "source /opt/venv/bin/activate" >> /home/user/.bashrc \
    && printf '"\e[A": history-search-backward\n"\e[B": history-search-forward\n' > /home/user/.inputrc

# ---- Empty workspace in the image; source is bind-mounted from the host at runtime
USER dev
RUN find /workspace -mindepth 1 -maxdepth 1 -exec rm -rf {} +
WORKDIR /workspace

CMD ["bash"]
