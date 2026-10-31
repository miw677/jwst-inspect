#!/usr/bin/env bash
#SBATCH --job-name=g3-raster-dr
#SBATCH --partition=interactive
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/raster/logs/%x_%j.log
#
# Domain-randomized Raster renders (G2_benchmark.raster.randomize) of one or more capture sources, one Raster process
# per source in turn: VARIANTS randomized renders of every frame, seeded by SEED. Submit from the package root (Slurm
# does not create the log folder):
#   mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/raster/logs
#   RASTER_PYTHON=<raster-nvdiffrast venv>/bin/python LIST=<file> VARIANTS=4 SEED=50 \
#   CALIBRATION=<light_calibration.json> sbatch --export=ALL G2_benchmark/sbatch/render_randomized.sbatch
# LIST holds one line per source, "<capture source dir> <material stage .usdc> <new output dir>"; the stage must
# already exist with its receipt (render_flight.sbatch builds one). Optional: RANDOMIZATION (a
# g3-raster-randomization-v1 JSON; default the module's DEFAULT_RANDOMIZATION) and
# ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH (1: accept a calibration fitted with the other normal-map choice). A source
# whose output already holds a complete report.json is skipped, so a resubmitted job goes on where it stopped; a
# failed or partial output is refused by the module and must be moved aside by hand. The header asks for what the
# team's full Raster renders needed (up to 15.8 GB of device memory, so 6 slices, and 1.8 GB resident); size a long
# LIST from a one-source run's report.json (timing.peak_allocated_mib) and its MaxRSS.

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
if [[ -z "${LIST:-}" || ! -f "${LIST}" ]]; then
    echo "Set LIST to a file of '<source dir> <material stage> <output dir>' lines." >&2
    exit 66
fi
if [[ ! "${VARIANTS:-}" =~ ^[1-9][0-9]*$ || ! "${SEED:-}" =~ ^[0-9]+$ ]]; then
    echo "Set VARIANTS (1 or more) and SEED (a non-negative integer)." >&2
    exit 64
fi
ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH="${ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH:-0}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
cd -- "${INSPECTION_ROOT}"
if [[ ! -f G2_benchmark/raster/randomize.py ]]; then
    echo "INSPECTION_ROOT=${INSPECTION_ROOT} is not the jwst_code package root." >&2
    exit 66
fi
echo "[g3-raster-dr] job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) list=${LIST}" \
    "variants=${VARIANTS} seed=${SEED} randomization=${RANDOMIZATION:-defaults} calibration=${CALIBRATION:-none}"

# The list is read on descriptor 3: srun reads standard input and would otherwise swallow the remaining lines.
while read -r SOURCE STAGE OUT <&3; do
    [[ -z "${SOURCE}" || "${SOURCE}" == \#* ]] && continue
    if [[ -f "${OUT}/report.json" ]] && "${RASTER_PYTHON}" -c \
        'import json, sys; sys.exit(json.load(open(sys.argv[1])).get("status") != "complete")' "${OUT}/report.json"; then
        echo "[g3-raster-dr] complete already, skipped: ${OUT}"
        continue
    fi
    args=(--source "${SOURCE}" --material-stage "${STAGE}" --output "${OUT}" --variants "${VARIANTS}" --seed "${SEED}")
    if [[ -n "${CALIBRATION:-}" ]]; then
        args+=(--calibration "$(realpath -- "${CALIBRATION}")")
    fi
    if [[ -n "${RANDOMIZATION:-}" ]]; then
        args+=(--randomization "$(realpath -- "${RANDOMIZATION}")")
    fi
    if [[ "${ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH}" == 1 ]]; then
        args+=(--allow-calibration-normal-maps-mismatch)
    fi
    srun --kill-on-bad-exit=1 "${RASTER_PYTHON}" -u -B -m G2_benchmark.raster.randomize "${args[@]}" < /dev/null
done 3< "${LIST}"
echo "[g3-raster-dr] done"
