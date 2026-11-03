#!/usr/bin/env bash
#SBATCH --job-name=g3-rtx-calibration
#SBATCH --partition=interactive
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/raster/rtx_calibration/logs/%x_%j.log

# Measure the live RTX real-time camera pipeline on recorded views (G2_benchmark/raster/rtx_calibration.py).
# It runs in the Isaac Lab environment with the live capture's experience file, not in the Isaac Sim container.
# Interactive jobs up to 3 h need no GPU plan. Slurm opens the log before this script runs, so create its folder
# first, then submit from the package root:
#   mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/raster/rtx_calibration/logs
#   sbatch G2_benchmark/sbatch/rtx_calibration.sbatch
# Optional environment: SOURCE, FRAMES ("5 24 52"), RUN_ID, RT_SUBFRAMES (4), HDR_DTYPE (float32),
# JWST_OUTPUT_ROOT (default /data/scratch/$USER/jwst_output; the log path above stays fixed), KIT_PORTABLE_ROOT,
# INSPECTION_ROOT, ISAACLAB_ROOT. Output: <ROOT>/<RUN_ID>/ with 20 cases per frame (3 frames: about 3.8 GB with
# float32 HDR, 2.0 GB with float16).
# KIT_PORTABLE_ROOT stays unset unless given, so prepare_isaac_runtime reuses the Kit cache of the live flights
# (~/.cache/jwst_inspect/isaac-sim-<version>/group1) and its compiled MDL shaders; a fresh cache spends minutes on
# shader compiles inside the 45 min wall and the 600 s per-render timeout.

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "RTX calibration needs a GPU Slurm allocation; submit with sbatch, not bash." >&2
    exit 64
fi

export OMNI_KIT_ACCEPT_EULA=Y ACCEPT_EULA=Y PRIVACY_CONSENT=Y
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1

INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
OUTPUT_ROOT="${JWST_OUTPUT_ROOT:-/data/scratch/${USER}/jwst_output}/G2_model_output"
ROOT="${OUTPUT_ROOT}/raster/rtx_calibration"
SOURCE="${SOURCE:-${OUTPUT_ROOT}/captures/sources/capture_727a937b187b}"
FRAMES="${FRAMES:-5 24 52}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID}}"

if [[ ! -f "${INSPECTION_ROOT}/G2_benchmark/raster/rtx_calibration.py" ]]; then
    echo "Submit from the jwst_code package root or set INSPECTION_ROOT: ${INSPECTION_ROOT}" >&2
    exit 66
fi
if [[ ! -r "${ISAACLAB_ROOT}/env_isaaclab/bin/activate" ]]; then
    echo "Isaac Lab environment not found under ${ISAACLAB_ROOT}" >&2
    exit 66
fi
source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate"
cd "${INSPECTION_ROOT}"
read -r -a frame_ids <<< "${FRAMES}"
echo "RTX calibration: source=${SOURCE} frames=${FRAMES} output=${ROOT}/${RUN_ID}" \
    "kit_cache_base=${KIT_PORTABLE_ROOT:-default}"
srun python -u -B -m G2_benchmark.raster.rtx_calibration --source "${SOURCE}" --frames "${frame_ids[@]}" \
    --output "${ROOT}/${RUN_ID}" --rt-subframes "${RT_SUBFRAMES:-4}" --hdr-dtype "${HDR_DTYPE:-float32}"
