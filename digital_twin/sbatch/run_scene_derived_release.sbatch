#!/bin/bash
#SBATCH -J dt-scene-derive
#SBATCH -p batch
#SBATCH --gres=shard:12
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:00:00

# One derived scene release inside one GPU grant: derive, render and compare phases of tools/derive_scene_release.py.
# Submit from the personal clone's digital_twin package after allocating the attempt:
#   A=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment scene_derived_release_v1 --input <source>/PUBLICATION_MANIFEST.csv | tail -1)
#   DT_SDR_SOURCE=<source> DT_SDR_SOURCE_NAME=<name> DT_SDR_RELEASE_NAME=<name> DT_SDR_TARGET=<target> DT_ATTEMPT_ROOT=$A sbatch --comment="$(jwst-gpu-plan comment <plan.json>)" -o $A/logs/dt-scene-derive_%j.out sbatch/run_scene_derived_release.sbatch
set -euo pipefail
A=${DT_ATTEMPT_ROOT:?the attempt root tools/allocate_attempt.py allocated}
PY=${DT_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export DT_CONTAINER_IMAGE=${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh} DT_CONTAINER_MOUNTS=${DT_CONTAINER_MOUNTS:-/data,$HOME}
echo "[SDR job] job_id=$SLURM_JOB_ID commit=$(git rev-parse HEAD) dirty=$(git status --porcelain -- . | grep -v '^??' | wc -l) attempt=$A phases=${SDR_PHASES:-derive render compare}"
jwst-gpu-budget || true
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.pending --format=csv,noheader | tee "$A/logs/ecc_start_$SLURM_JOB_ID.csv"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv,noheader -l "${SDR_GPU_SAMPLE_S:-5}" > "$A/logs/gpu_samples_$SLURM_JOB_ID.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
for phase in ${SDR_PHASES:-derive render compare}; do
  echo "[SDR job] phase=$phase start=$(date -u +%FT%TZ)"
  "$PY" tools/derive_scene_release.py "$phase" --attempt "$A"
  echo "[SDR job] phase=$phase done=$(date -u +%FT%TZ)"
done
nvidia-smi --query-gpu=uuid,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.pending --format=csv,noheader | tee "$A/logs/ecc_end_$SLURM_JOB_ID.csv"
