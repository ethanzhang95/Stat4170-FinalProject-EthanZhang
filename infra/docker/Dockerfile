# Linux build and test environment. Core pinning, busy-polling and DPDK need Linux, so the
# C++ tests also run here, not only on macOS.
FROM ubuntu:24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /work
