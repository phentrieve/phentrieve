#!/bin/sh
# Install the locked dev environment with the CPU build of the locked torch version, like
# api/Dockerfile. The CUDA wheels made every cached environment 2.9 GB, and three of them
# nearly filled the 10 GB cache quota. Needs UV_NO_SYNC=1 afterwards: a plain `uv run`
# would install the locked CUDA build again.
set -eu

reqs="$(uv export --locked --all-extras --dev --no-hashes --no-emit-project --quiet)"
torch="$(printf '%s\n' "$reqs" | sed -nE 's/^torch==([^ ;]+).*/\1/p')"
skip="$(printf '%s\n' "$reqs" | sed -nE 's/^(torch|triton|(nvidia|cuda)-[a-z0-9-]+)==.*/--no-install-package \1/p')"
test -n "$torch"

# shellcheck disable=SC2086 # one flag and one package name per word
uv sync --locked --all-extras --dev $skip
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==${torch}+cpu"
