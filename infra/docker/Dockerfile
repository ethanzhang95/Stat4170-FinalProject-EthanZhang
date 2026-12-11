# Linux environment for the final project: the C++ build and tests, and the Python pipeline.
# Build from the repo root (the .dockerignore keeps data/ out of the build):
#   docker build -t stat4170-final -f infra/docker/Dockerfile .
FROM ubuntu:24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Python 3.13 and the pinned packages, installed with uv into /opt/venv (outside the mounted repo,
# so it never mixes with a .venv on the host). torch comes from the CPU-only index (no GPU in Docker).
COPY --from=ghcr.io/astral-sh/uv:0.8.0 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN uv venv --python 3.13 /opt/venv \
 && uv pip install --python /opt/venv/bin/python torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && uv pip install --python /opt/venv/bin/python -r /tmp/requirements.txt

WORKDIR /work
