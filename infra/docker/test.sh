#!/bin/sh
# Build the dev image and run cpp/test.sh inside it with the repo mounted at /work.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
docker build -t stat4170-hotpath-dev "$ROOT/infra/docker"
docker run --rm -v "$ROOT:/work" -w /work stat4170-hotpath-dev cpp/test.sh "$@"
