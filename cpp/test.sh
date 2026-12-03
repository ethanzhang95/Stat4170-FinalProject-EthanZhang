#!/bin/sh
# Configure, build and run the C++ tests. Extra arguments go to cmake, e.g. -DHOTPATH_SANITIZE=ON
set -eu
cd "$(dirname "$0")"
BUILD="build/$(uname -s)-$(uname -m)"
cmake -S . -B "$BUILD" "$@"
cmake --build "$BUILD" -j
ctest --test-dir "$BUILD" --output-on-failure
