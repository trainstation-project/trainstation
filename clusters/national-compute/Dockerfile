FROM ubuntu:24.04

COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git python3.12 \
        # triton compiles its kernels' launchers with a C compiler and the python headers
        gcc libc6-dev python3.12-dev \
        # for the interactive shells
        curl rsync openssh-client tmux vim \
    && rm -rf /var/lib/apt/lists/*

# the environment of uv.lock with the system's python
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /opt/trainstation
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --extra rocm --extra hf --extra msc --extra wandb --extra dev

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN python -c "import torch, transformers; print(torch.__version__, torch.version.hip)"
