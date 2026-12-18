FROM ubuntu:24.04

COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git python3.12 \
        # triton's kernel launchers and torch's C++ extensions (the dataset helpers) compile with them
        g++ libc6-dev python3.12-dev \
        # for the interactive shells
        curl rsync openssh-client tmux vim \
    && rm -rf /var/lib/apt/lists/*

# the environment of uv.lock with the system's python, used by uv in any checkout of the repository
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# only the environment: pyproject.toml and uv.lock are mounted for the sync, not copied, the repository is cloned in
# the container
RUN --mount=type=bind,source=pyproject.toml,target=/tmp/project/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/tmp/project/uv.lock \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --project /tmp/project --frozen --no-install-project \
        --extra rocm --extra hf --extra msc --extra wandb --extra dev

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

WORKDIR /opt/workdir
