#!/bin/bash
#SBATCH --no-requeue
set -euo pipefail
: "${G2_OPERATING_REPO:?Set the personal clone}"
: "${G2_OPERATING_NOTEBOOK:?Set the built proof notebook}"
: "${G2_OPERATING_NOTEBOOK_PYTHON:?Set the pinned notebook interpreter}"
: "${G2_OPERATING_CONTAINER:?Set the pinned container}"
: "${G2_OPERATING_SIZING:?Set the measured sizing record}"
: "${G2_OPERATING_NATIVE:?Set the native attempt directory}"
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
    printf 'Native simulator state cannot resume; preserve the interrupted attempt %s\n' "$G2_OPERATING_NATIVE" >&2
    exit 1
fi
if [ -d "$G2_OPERATING_NATIVE" ] && [ ! -f "$G2_OPERATING_NATIVE/result.json" ]; then
    printf 'Incomplete native attempt requires recovery before launch: %s\n' "$G2_OPERATING_NATIVE" >&2
    exit 1
fi
cd "$G2_OPERATING_REPO"
export PYTHONDONTWRITEBYTECODE=1
export PATH=/data/shared/bin:$PATH
G2_CONTAINER_MOUNTS="/data:/data,$HOME:$HOME,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin"
if [ "${G2_NATIVE_TIMELINE:-0}" = 1 ]; then
    : "${G2_NSYS_ROOT:?Set the verified profiler installation}"
    G2_CONTAINER_MOUNTS+=",$G2_NSYS_ROOT:$G2_NSYS_ROOT:ro"
fi
srun --ntasks=1 --container-image="$G2_OPERATING_CONTAINER" --no-container-entrypoint --container-writable \
    --container-mounts="$G2_CONTAINER_MOUNTS" \
    --container-workdir="$G2_OPERATING_REPO" \
    env PATH="/data/shared/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" PYTHONDONTWRITEBYTECODE=1 \
    "$G2_OPERATING_NOTEBOOK_PYTHON" -B "$G2_OPERATING_REPO/benchmark/src/temporal/execute_quality_notebook.py" "$G2_OPERATING_NOTEBOOK"
