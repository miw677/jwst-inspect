#!/usr/bin/env bash
#SBATCH --job-name=g3-seg-eval
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/eval/logs/%x_%j.log
#
# Score models or select a run's epoch. score and select run on the GPU: pass --gres=shard:3 at submit (compare and
# check22900 run on the CPU: submit them with -p cpu and no --gres). Submit from the package root (Slurm does not
# create the log folder):
#   mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/eval/logs
# MODE=score (default): DATASET, EVAL_SET (val|test|optionb), MODELS ("a0_original" and/or
#   "unet_ft=<run>/best.pt deeplab_ft=<run>/best.pt ...", a second run of a model tagged "unet_ft:seed1=<run>/best.pt";
#   score every variant of one model in one job), optional EVAL_ROOT (default <G2>/eval), A0_MODES
#   ("g2_squash native"), NO_PRED=1, ALLOW_TRAIN_MISMATCH=1 (contenders trained on another training split, labelled):
#     MODE=score DATASET=<G2>/datasets/g2seg_t15 EVAL_SET=optionb MODELS=a0_original \
#     sbatch --export=ALL --gres=shard:3 G2_benchmark/sbatch/eval_segmentation.sbatch
#   Results are written into a hidden .<eval_set>.partial-<id> folder and renamed at the end, so a requeued or
#   crashed job leaves no half-written eval folder (remove a dead attempt's partial folder by hand).
# MODE=select: RUN (training run folder), DATASET (with a final val split), optional ALLOW_TRAIN_MISMATCH=1.
# MODE=compare: EVAL_ROOT; writes <EVAL_ROOT>/comparison.csv.
# MODE=check22900: STATS (job 22900 per_capture_stats.npz), DATASET, CAPTURES (default 20), DEVICE (default cpu);
#   inference uses cpus-per-task - 4 threads beside 4 decode workers:
#   MODE=check22900 STATS=... DATASET=... sbatch -p cpu --export=ALL G2_benchmark/sbatch/eval_segmentation.sbatch
# Optional: TRAIN_PYTHON (default the shared jwst-base interpreter), WORKERS (default 8), JWST_OUTPUT_ROOT. The first
# frames log peak_allocated_mib; a full-frame fp32 UNet is estimated near 3.5 GB.

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Scoring needs a Slurm allocation; submit with sbatch, not bash on the login node." >&2
    exit 64
fi
TRAIN_PYTHON="${TRAIN_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}"
if [[ ! -x "${TRAIN_PYTHON}" ]]; then
    echo "TRAIN_PYTHON=${TRAIN_PYTHON} is not an interpreter (expected jwst-base: torch, torchvision, PIL)." >&2
    exit 64
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
cd -- "${INSPECTION_ROOT}"
if [[ ! -f G2_benchmark/eval/score.py ]]; then
    echo "INSPECTION_ROOT=${INSPECTION_ROOT} is not the jwst_code package root." >&2
    exit 66
fi
G2_ROOT="${JWST_OUTPUT_ROOT:-/data/scratch/${USER}/jwst_output}/G2_model_output"
MODE="${MODE:-score}"
WORKERS="${WORKERS:-8}"
echo "[g3-seg eval] job=${SLURM_JOB_ID} host=$(hostname) mode=${MODE} gres=${SLURM_JOB_GRES:-none}"

case "${MODE}" in
    score)
        if [[ -z "${DATASET:-}" || -z "${EVAL_SET:-}" || -z "${MODELS:-}" ]]; then
            echo "MODE=score needs DATASET, EVAL_SET and MODELS." >&2
            exit 64
        fi
        read -r -a models <<< "${MODELS}"
        read -r -a modes <<< "${A0_MODES:-g2_squash native}"
        args=(--dataset "${DATASET}" --eval-set "${EVAL_SET}" --models "${models[@]}" --modes "${modes[@]}"
              --eval-root "${EVAL_ROOT:-${G2_ROOT}/eval}" --workers "${WORKERS}")
        if [[ "${NO_PRED:-0}" == 1 ]]; then
            args+=(--no-pred)
        fi
        if [[ "${ALLOW_TRAIN_MISMATCH:-0}" == 1 ]]; then
            args+=(--allow-train-mismatch)
        fi
        srun --kill-on-bad-exit=1 "${TRAIN_PYTHON}" -u -B -m G2_benchmark.eval.score "${args[@]}"
        ;;
    select)
        if [[ -z "${RUN:-}" || -z "${DATASET:-}" ]]; then
            echo "MODE=select needs RUN and DATASET." >&2
            exit 64
        fi
        args=(--run "${RUN}" --dataset "${DATASET}" --workers "${WORKERS}")
        if [[ "${ALLOW_TRAIN_MISMATCH:-0}" == 1 ]]; then
            args+=(--allow-train-mismatch)
        fi
        srun --kill-on-bad-exit=1 "${TRAIN_PYTHON}" -u -B -m G2_benchmark.training.select "${args[@]}"
        ;;
    compare)
        srun --kill-on-bad-exit=1 "${TRAIN_PYTHON}" -u -B -m G2_benchmark.eval.compare \
            --eval-root "${EVAL_ROOT:-${G2_ROOT}/eval}"
        ;;
    check22900)
        if [[ -z "${STATS:-}" || -z "${DATASET:-}" ]]; then
            echo "MODE=check22900 needs STATS and DATASET." >&2
            exit 64
        fi
        threads=$(( ${SLURM_CPUS_PER_TASK:-10} > 5 ? ${SLURM_CPUS_PER_TASK:-10} - 4 : 1 ))
        OMP_NUM_THREADS="${threads}" srun --kill-on-bad-exit=1 "${TRAIN_PYTHON}" -u -B \
            -m G2_benchmark.eval.check_22900 --stats "${STATS}" --dataset "${DATASET}" --captures "${CAPTURES:-20}" \
            --device "${DEVICE:-cpu}" --workers 4
        ;;
    *)
        echo "MODE must be score, select, compare or check22900, not ${MODE}." >&2
        exit 64
        ;;
esac
