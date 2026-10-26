#!/usr/bin/env bash
#SBATCH --job-name=g3-raster-flight
#SBATCH --partition=interactive
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/raster/logs/%x_%j.log
#
# Render one capture source with g3-raster-v1: recover its preview-material stage once per capture, then render every
# frame (or FRAMES) in one Raster process. Submit from the package root (Slurm does not create the log folder):
#   mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/raster/logs
#   RASTER_PYTHON=<raster-nvdiffrast venv>/bin/python \
#   SOURCE=/data/scratch/$USER/jwst_output/G2_model_output/captures/sources/capture_<id> \
#   sbatch --export=ALL G2_benchmark/sbatch/render_flight.sbatch
# Optional: OUT (new directory), FRAMES ("5 24 52"), CALIBRATION (g3-raster-light-calibration-v1 JSON),
# NORMAL_MAPS (1: the stage wires the Inspector's normal textures and the targets' MDL detail normal maps; default 0),
# MATERIAL_DIR (default <OUT>/../material, or <OUT>/../material_nm with NORMAL_MAPS=1; a missing stage is built
# with that choice, and an existing stage whose receipt holds the other one is refused),
# ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH (1: accept a CALIBRATION fitted on a stage with the other normal-map
# choice, recorded in the report; default 0 refuses it), JWST_OUTPUT_ROOT (default /data/scratch/$USER/jwst_output).
# The default OUT ends in <job>_<restart count>, so a requeued job renders into a fresh directory; an explicit OUT
# that already holds a (failed) run is refused. Size slices with a short FRAMES run before a full flight (with
# NORMAL_MAPS=1, check the log's peak_allocated_mib on one frame first).

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Raster needs a GPU Slurm allocation; submit with sbatch, not bash on the login node." >&2
    exit 64
fi
if [[ -z "${RASTER_PYTHON:-}" || ! -x "${RASTER_PYTHON}" ]]; then
    echo "Set RASTER_PYTHON to the raster-nvdiffrast interpreter (torch, nvdiffrast, usd-core, PIL)." >&2
    exit 64
fi
if [[ -z "${SOURCE:-}" || ! -f "${SOURCE}/manifest.json" ]]; then
    echo "Set SOURCE to a capture source directory (captures/sources/capture_<id>) with manifest.json." >&2
    exit 66
fi
NORMAL_MAPS="${NORMAL_MAPS:-0}"
if [[ "${NORMAL_MAPS}" != 0 && "${NORMAL_MAPS}" != 1 ]]; then
    echo "NORMAL_MAPS must be 0 or 1, not ${NORMAL_MAPS}." >&2
    exit 64
fi
ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH="${ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH:-0}"
if [[ "${ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH}" != 0 && "${ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH}" != 1 ]]; then
    echo "ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH must be 0 or 1, not ${ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH}." >&2
    exit 64
fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
# Slurm spools this script elsewhere: submit from the package root or set INSPECTION_ROOT explicitly.
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
cd -- "${INSPECTION_ROOT}"
if [[ ! -f G2_benchmark/raster/render_flight.py ]]; then
    echo "INSPECTION_ROOT=${INSPECTION_ROOT} is not the jwst_code package root." >&2
    exit 66
fi

SOURCE="$(realpath -- "${SOURCE}")"
RASTER_ROOT="${JWST_OUTPUT_ROOT:-/data/scratch/${USER}/jwst_output}/G2_model_output/raster"
CAPTURE_RUN_ID="$("${RASTER_PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["capture_run_id"])' \
    "${SOURCE}/manifest.json")"
OUT="${OUT:-${RASTER_ROOT}/${CAPTURE_RUN_ID}/g3_raster_v1_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}}"
material_name=material
material_args=(-u -B -m G2_benchmark.capture.material_stage)
if [[ "${NORMAL_MAPS}" == 1 ]]; then
    material_name=material_nm
    material_args+=(--normal-maps)
fi
MATERIAL_DIR="${MATERIAL_DIR:-$(dirname -- "${OUT}")/${material_name}}"
MATERIAL_DIR="${MATERIAL_DIR%/}"
MATERIAL_STAGE="${MATERIAL_DIR}/raster_material_stage.usdc"
echo "[g3-raster] job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) source=${SOURCE}" \
    "out=${OUT} material=${MATERIAL_STAGE} normal_maps=${NORMAL_MAPS}"

# One material stage per capture; the lock keeps two render jobs of the same capture from building it together.
# The receipt is the stage's only completion marker: without it the recovery reruns and discards a partial stage.
mkdir -p -- "$(dirname -- "${MATERIAL_DIR}")"
exec 9>"${MATERIAL_DIR}.lock"
flock 9
if [[ ! -f "${MATERIAL_DIR}/material_recovery.json" ]]; then
    "${RASTER_PYTHON}" "${material_args[@]}" --source "${SOURCE}" --output "${MATERIAL_DIR}"
fi
flock -u 9
# The receipt owns the normal-map choice (render_flight reads it there): a stage holding the other one is refused.
held="$("${RASTER_PYTHON}" -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["normal_maps"] is True))' \
    "${MATERIAL_DIR}/material_recovery.json")"
if [[ "${held}" != "${NORMAL_MAPS}" ]]; then
    echo "Material stage ${MATERIAL_DIR} holds normal_maps=${held}, not NORMAL_MAPS=${NORMAL_MAPS}." >&2
    exit 65
fi

args=(--source "${SOURCE}" --material-stage "${MATERIAL_STAGE}" --output "${OUT}")
if [[ -n "${FRAMES:-}" ]]; then
    read -r -a frame_ids <<< "${FRAMES}"
    args+=(--frames "${frame_ids[@]}")
fi
if [[ -n "${CALIBRATION:-}" ]]; then
    args+=(--calibration "$(realpath -- "${CALIBRATION}")")
fi
if [[ "${ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH}" == 1 ]]; then
    args+=(--allow-calibration-normal-maps-mismatch)
fi
srun --kill-on-bad-exit=1 "${RASTER_PYTHON}" -u -B -m G2_benchmark.raster.render_flight "${args[@]}"
