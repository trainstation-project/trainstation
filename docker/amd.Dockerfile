FROM ubuntu:24.04

COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/

# the Rust toolchain that builds the extension of the package (Cargo.toml) when the checkout is installed, newer than
# the rustc of Ubuntu 24.04 (1.75) for the rust-version of pyo3
COPY --from=rust:1.97.1-slim /usr/local/rustup /usr/local/rustup
COPY --from=rust:1.97.1-slim /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git python3.12 \
        # triton's kernel launchers compile with them, the Rust extension links with them
        g++ libc6-dev python3.12-dev \
        # for the interactive shells
        curl rsync openssh-client tmux vim \
    && rm -rf /var/lib/apt/lists/*

# the names of the AMD GPUs (by PCI id) for the libdrm_amdgpu of the torch wheel, which reads them from this path:
# without it every GPU is "AMD Radeon Graphics" (no peak FLOPS, MFU and HFU aren't logged) and the GPU enumeration
# prints "(null): No such file or directory"
ADD --checksum=sha256:ffd2a8f1bfa755f4d90f537b4969fc4676f116e5af051ce2f18ef93a96d8beb6 --chmod=644 \
    https://gitlab.freedesktop.org/mesa/drm/-/raw/libdrm-2.4.134/data/amdgpu.ids \
    /opt/amdgpu/share/libdrm/amdgpu.ids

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
