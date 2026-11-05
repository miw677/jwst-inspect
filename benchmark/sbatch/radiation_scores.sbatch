#!/bin/bash
set -euo pipefail
: "${G2_RAD_REPO:?Set the personal source worktree}"
: "${G2_RAD_NOTEBOOK:?Set the built scoring notebook}"
: "${G2_RAD_NOTEBOOK_PYTHON:?Set the pinned notebook interpreter}"
: "${G2_RAD_NATIVE_PYTHON:?Set the pinned container Python}"
: "${G2_RAD_CONTAINER:?Set the pinned project container}"
: "${G2_RAD_SIZING:?Set the measured scoring preflight record}"
: "${G2_RAD_BATCH_ROWS:?Set the measured batch rows}"
cd "$G2_RAD_REPO"
export PYTHONDONTWRITEBYTECODE=1
SCORER_SHA=$(sha256sum benchmark/src/experiments/radiation_scores.py | cut -d ' ' -f 1)
RUNTIME_SHA=$(sha256sum benchmark/src/experiments/radiation_runtime.py | cut -d ' ' -f 1)
jwst-gpu-preflight check --record "$G2_RAD_SIZING" --identity "scorer_sha256=$SCORER_SHA" --identity "runtime_sha256=$RUNTIME_SHA"
srun --ntasks=1 --container-image="$G2_RAD_CONTAINER" --no-container-entrypoint --container-writable \
    --container-mounts="/data:/data,$HOME:$HOME" --container-workdir="$G2_RAD_REPO" \
    env PATH="/data/shared/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" PYTHONDONTWRITEBYTECODE=1 \
    "$G2_RAD_NOTEBOOK_PYTHON" -B "$G2_RAD_REPO/benchmark/src/temporal/execute_quality_notebook.py" "$G2_RAD_NOTEBOOK"
