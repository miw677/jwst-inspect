#!/bin/bash
#SBATCH --job-name=leak-jet-ladder
#SBATCH --partition=interactive
#SBATCH --time=00:50:00
set -euo pipefail
# Particle-count ladder of the free-jet SPARTA deck on one GPU, recording step time, particle moves per second and the co-tenants:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=4 --mem=32G --export=ALL,DT_LADDER_ROOT=<attempt>/outputs/ladder,DT_DAMAGE_SOURCES_ATTEMPT=<leak catalog attempt> sbatch/run_leak_jet_ladder.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_LADDER_ROOT:?Name the ladder output directory inside an allocated attempt}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt of the leak catalog}"
echo "[leak-jet-ladder] job=$SLURM_JOB_ID gpu=${CUDA_VISIBLE_DEVICES:-none} $(nvidia-smi --query-gpu=uuid,name,utilization.gpu,memory.used --format=csv,noheader)"
squeue -t R -h -o "%i %u %j %b"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/leak_jet_ladder.py
