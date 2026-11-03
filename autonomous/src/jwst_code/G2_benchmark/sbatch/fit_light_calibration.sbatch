#!/usr/bin/env bash
#SBATCH --job-name=g3-raster-light-fit
#SBATCH --partition=interactive
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/raster/logs/%x_%j.log
#
# Fit the Raster light calibration (g3-raster-light-calibration-v1) to RTX single-light renders
# (G2_benchmark/raster/fit_light_calibration.py): build each run's missing material stage under the render jobs' lock,
# then render every frame and light once per source in one Raster process. Submit from the package root (Slurm does
# not create the log folder):
#   mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/raster/logs
#   RASTER_PYTHON=<raster-nvdiffrast venv>/bin/python \
#   RUNS="<rtx_calibration>/<run> <rtx_calibration>/<run>" \
#   SUN_FRAMES="<run directory name>:<frame id> ..." \
#   sbatch --export=ALL G2_benchmark/sbatch/fit_light_calibration.sbatch
# SUN_FRAMES names exactly the frames that set the exposure gain (sun-facing views); without it every frame whose
# sun share reaches MIN_SUN_SHARE does. Optional: OUT (new directory; default <raster root>/light_fit/<job>_<restart
# count>, so a requeued job writes a fresh directory), MIN_SIGNAL, MIN_SUN_SHARE, MIN_PIXELS, MIN_LAMP_FRAME_PIXELS,
# MIN_LAMP_PIXELS, MIN_ALIGNED_FRACTION, CLASSES ("structure sunshield bus solar_array antenna sensor mli"),
# NORMAL_MAPS (1: material stages with the Inspector's normal textures and the targets' MDL detail normal maps;
# default 0), MATERIAL_NAME (stage folder below <raster root>/<capture_run_id>/, default material, or material_nm
# with NORMAL_MAPS=1; a missing stage is built with that choice and one whose receipt holds the other is refused),
# JWST_OUTPUT_ROOT (default /data/scratch/$USER/jwst_output; the log path above stays fixed), INSPECTION_ROOT.
# A refused fit (no usable sun frame, every frame skipped) exits with code 2 and leaves fit_report.json in OUT.
# Interactive jobs up to 3 h need no GPU plan.

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "The light fit renders on a GPU; submit with sbatch, not bash on the login node." >&2
    exit 64
fi
if [[ -z "${RASTER_PYTHON:-}" || ! -x "${RASTER_PYTHON}" ]]; then
    echo "Set RASTER_PYTHON to the raster-nvdiffrast interpreter (torch, nvdiffrast, usd-core, PIL)." >&2
    exit 64
fi
if [[ -z "${RUNS:-}" ]]; then
    echo "Set RUNS to one or more RTX calibration run directories (space-separated)." >&2
    exit 66
fi
NORMAL_MAPS="${NORMAL_MAPS:-0}"
if [[ "${NORMAL_MAPS}" != 0 && "${NORMAL_MAPS}" != 1 ]]; then
    echo "NORMAL_MAPS must be 0 or 1, not ${NORMAL_MAPS}." >&2
    exit 64
fi
default_material=material
material_args=(-u -B -m G2_benchmark.capture.material_stage)
if [[ "${NORMAL_MAPS}" == 1 ]]; then
    default_material=material_nm
    material_args+=(--normal-maps)
fi
MATERIAL_NAME="${MATERIAL_NAME:-${default_material}}"
if [[ ! "${MATERIAL_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo "MATERIAL_NAME must be one plain folder name, not ${MATERIAL_NAME}." >&2
    exit 64
fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
# Slurm spools this script elsewhere: submit from the package root or set INSPECTION_ROOT explicitly.
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
cd -- "${INSPECTION_ROOT}"
if [[ ! -f G2_benchmark/raster/fit_light_calibration.py ]]; then
    echo "INSPECTION_ROOT=${INSPECTION_ROOT} is not the jwst_code package root." >&2
    exit 66
fi

read -r -a runs <<< "${RUNS}"
for index in "${!runs[@]}"; do
    runs[index]="$(realpath -- "${runs[index]}")"
done
RASTER_ROOT="${JWST_OUTPUT_ROOT:-/data/scratch/${USER}/jwst_output}/G2_model_output/raster"
OUT="${OUT:-${RASTER_ROOT}/light_fit/${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}}"
echo "[g3-light-fit] job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) out=${OUT}" \
    "runs=${runs[*]} material=${MATERIAL_NAME} normal_maps=${NORMAL_MAPS}"

# Each run names its own capture source; the fit module reads it from the run, not from this script.
sources="$("${RASTER_PYTHON}" -u -B -m G2_benchmark.raster.fit_light_calibration --runs "${runs[@]}" --list-sources)"
# One material stage per capture; the lock keeps render jobs of the same capture from building it together.
# The receipt is the stage's only completion marker: without it the recovery reruns and discards a partial stage.
# Only '<capture_run_id><TAB>/<source dir>' lines name a source; anything else printed is reported and left alone.
source_count=0
while IFS=$'\t' read -r capture_run_id source; do
    if [[ ! "${capture_run_id}" =~ ^capture_[A-Za-z0-9_.-]+$ || "${source}" != /* ]]; then
        [[ -z "${capture_run_id}${source}" ]] || echo "[g3-light-fit] ignored --list-sources line:" \
            "${capture_run_id} ${source}" >&2
        continue
    fi
    source_count=$((source_count + 1))
    material_dir="${RASTER_ROOT}/${capture_run_id}/${MATERIAL_NAME}"
    echo "[g3-light-fit] source=${source} material=${material_dir}"
    mkdir -p -- "$(dirname -- "${material_dir}")"
    exec 9>"${material_dir}.lock"
    flock 9
    if [[ ! -f "${material_dir}/material_recovery.json" ]]; then
        "${RASTER_PYTHON}" "${material_args[@]}" --source "${source}" \
            --output "${material_dir}" < /dev/null
    fi
    flock -u 9
    exec 9>&-
    # The receipt owns the normal-map choice: refuse a stage holding the other one before anything renders.
    held="$("${RASTER_PYTHON}" -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["normal_maps"] is True))' \
        "${material_dir}/material_recovery.json" < /dev/null)"
    if [[ "${held}" != "${NORMAL_MAPS}" ]]; then
        echo "Material stage ${material_dir} holds normal_maps=${held}, not NORMAL_MAPS=${NORMAL_MAPS}." >&2
        exit 65
    fi
done <<< "${sources}"
if (( source_count == 0 )); then
    echo "No capture source was listed for RUNS=${RUNS}." >&2
    exit 66
fi

args=(--runs "${runs[@]}" --output "${OUT}" --raster-root "${RASTER_ROOT}" --material-name "${MATERIAL_NAME}")
if [[ "${NORMAL_MAPS}" == 1 ]]; then
    args+=(--normal-maps)
fi
if [[ -n "${MIN_SIGNAL:-}" ]]; then
    args+=(--min-signal "${MIN_SIGNAL}")
fi
if [[ -n "${MIN_SUN_SHARE:-}" ]]; then
    args+=(--min-sun-share "${MIN_SUN_SHARE}")
fi
if [[ -n "${SUN_FRAMES:-}" ]]; then
    read -r -a sun_frames <<< "${SUN_FRAMES}"
    args+=(--sun-frames "${sun_frames[@]}")
fi
if [[ -n "${MIN_PIXELS:-}" ]]; then
    args+=(--min-pixels "${MIN_PIXELS}")
fi
if [[ -n "${MIN_LAMP_FRAME_PIXELS:-}" ]]; then
    args+=(--min-lamp-frame-pixels "${MIN_LAMP_FRAME_PIXELS}")
fi
if [[ -n "${MIN_LAMP_PIXELS:-}" ]]; then
    args+=(--min-lamp-pixels "${MIN_LAMP_PIXELS}")
fi
if [[ -n "${MIN_ALIGNED_FRACTION:-}" ]]; then
    args+=(--min-aligned-fraction "${MIN_ALIGNED_FRACTION}")
fi
if [[ -n "${CLASSES:-}" ]]; then
    read -r -a classes <<< "${CLASSES}"
    args+=(--classes "${classes[@]}")
fi
srun --kill-on-bad-exit=1 "${RASTER_PYTHON}" -u -B -m G2_benchmark.raster.fit_light_calibration "${args[@]}"
