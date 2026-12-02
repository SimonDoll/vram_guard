# syntax=docker/dockerfile:1

# Base image for the selected GPU backend (build_docker.sh passes
# vram_guard:base-{cpu|nvidia|amd}); default keeps direct builds working.
ARG BASE_IMAGE=vram_guard:base
FROM ${BASE_IMAGE}

# Map the host user into the image (see build_docker.sh).
ARG USER_UID=1000
ARG USER_GID=1000

# Must match the base image's GPU_BACKEND (shared /opt/venv).
ARG GPU_BACKEND=cpu

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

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

# ---- Convenience helpers for the dev user ------------------------------------
USER dev
RUN echo "source /opt/venv/bin/activate" >> /home/user/.bashrc \
    && printf '"\e[A": history-search-backward\n"\e[B": history-search-forward\n' > /home/user/.inputrc

# ---- Empty workspace in the image; source is bind-mounted from the host at runtime
RUN find /workspace -mindepth 1 -maxdepth 1 -exec rm -rf {} +
WORKDIR /workspace

CMD ["bash"]
