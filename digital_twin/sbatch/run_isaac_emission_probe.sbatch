#!/bin/bash
#SBATCH --job-name=isaac-emission-probe
#SBATCH --partition=interactive
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -euo pipefail
# Probe of the pinned Isaac Sim for an emission or self-illumination AOV and sensor processing graph nodes, run as a container job step. Allocate the attempt first, then:
#   sbatch -p interactive --time=00:45:00 --gres=shard:user:4 --export=ALL,DT_ATTEMPT_ROOT=<attempt> -o <attempt>/logs/slurm-%j.out sbatch/run_isaac_emission_probe.sbatch
# 45 min is the interactive partition's required limit, sized above the measured 34 to 110 s Kit startup (src/dtlib/container.py) plus a full extension-tree scan.
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
export DT_CONTAINER_IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
OUT="$DT_ATTEMPT_ROOT/outputs"
mkdir -p "$OUT" "$DT_ATTEMPT_ROOT/logs"
echo "[isaac-probe] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT image=$DT_CONTAINER_IMAGE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) start=$(date -u +%FT%TZ)"
scontrol show job "$SLURM_JOB_ID" > "$OUT/allocation_${SLURM_JOB_ID}.txt"
jwst-gpu-budget > "$OUT/gpu_budget_${SLURM_JOB_ID}.txt" 2>&1 || echo "[isaac-probe] jwst-gpu-budget returned non-zero; see the file"
squeue -h -o "%i %u %j %b %T" > "$OUT/cotenants_${SLURM_JOB_ID}.txt" 2>&1 || true
sha256sum "$DT_CONTAINER_IMAGE" > "$OUT/image_sha256.txt" &
cd "$PKG"
/data/shared/env/miniforge3/envs/jwst-dt/bin/python - <<PYEOF
import sys
from pathlib import Path
sys.path.insert(0, "src")
from dtlib import container
result = container.run_step([container.PYTHON, "$PKG/tools/isaac_emission_probe.py", "$OUT/isaac_emission_probe.json"], log_path=Path("$DT_ATTEMPT_ROOT/logs/isaac_emission_probe_container.log"), workdir=Path("$PKG"), check=False, cache_name="isaac_emission_probe")
print(f"[isaac-probe] container step returncode={result.returncode} elapsed={result.elapsed_s:.1f} s log={result.log_path}", flush=True)
sys.exit(result.returncode)
PYEOF
wait
echo "[isaac-probe] end=$(date -u +%FT%TZ)"
