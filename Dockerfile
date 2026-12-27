# Toolchain for building, testing and running every study.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      g++-13 clang-18 cmake ninja-build libgtest-dev libbenchmark-dev git make ca-certificates curl \
      && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python CC=gcc-13 CXX=g++-13 PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
COPY requirements.txt /tmp/requirements.txt
RUN uv venv --python 3.11 /opt/venv && VIRTUAL_ENV=/opt/venv uv pip install -r /tmp/requirements.txt
WORKDIR /work
