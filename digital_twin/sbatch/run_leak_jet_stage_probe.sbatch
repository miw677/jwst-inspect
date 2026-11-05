#!/bin/bash
#SBATCH --job-name=leak-jet-stage-probe
#SBATCH --partition=interactive
#SBATCH --time=01:00:00
set -euo pipefail
# Bounded stage probe of the free-jet SPARTA deck on one GPU: full base-grid fill, every later stage capped, per-level seconds per step, cell count and device memory, and the full-case re-estimate:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=4 --mem=32G --export=ALL,DT_PROBE_ROOT=<attempt>/outputs/stage_probe,DT_DAMAGE_SOURCES_ATTEMPT=<leak catalog attempt>,DT_PROBE_ORIFICE_MM=0.25:1 sbatch/run_leak_jet_stage_probe.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_PROBE_ROOT:?Name the probe output directory inside an allocated attempt}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt of the leak catalog}"
echo "[leak-jet-stage-probe] job=$SLURM_JOB_ID gpu=${CUDA_VISIBLE_DEVICES:-none} $(nvidia-smi --query-gpu=uuid,name,utilization.gpu,memory.used,memory.total --format=csv,noheader)"
squeue -t R -h -o "%i %u %j %b"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/leak_jet_stage_probe.py
