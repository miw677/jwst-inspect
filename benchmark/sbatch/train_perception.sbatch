#!/usr/bin/env bash
#SBATCH --job-name=bm_perception
#SBATCH --partition=batch
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%x-%j.out
# Train the perception baseline (UNet semantic segmentation) on a generated dataset.
#
# Sizing: 2 slices = 5.7 GB VRAM, inside the review-free envelope (slurm_policy.md s3/s7).
# In MIG mode (2026-09-12) a slice is 1/8 of Group 2's own 24 GB instance, ~2.9 GB; the
# scheduler retypes --gres=shard:N onto that instance itself. The 1024px UNet costs about
# 2.9 GB of VRAM per sample in the batch (2.91 GB at BATCH=1, 11.55 GB at BATCH=4), so
# size slices from BATCH: ceil(2.9*BATCH/2.9) + headroom. The run reports peak_vram_gb, so
# right-size from that number rather than guessing - raise shards if it approaches budget.
# Cores/mem are deliberately small: 4 loader workers + main, and the dataset is ~100 MB.
#
# Env is jwst-base, not jwst-rl: jwst-rl has torch but no mlflow, and G2-06 requires
# every run tracked. Both carry the identical torch 2.12.1+cu130 build.
#
# Interrupted? Resubmit the same command with RESUME=1 and the same OUT; the run
# continues from ckpt_last.pt and refuses a checkpoint from a different configuration.
#   DATASET=/data/shared/datasets/jwst_synth_v0.1 SEED=1 \
#     sbatch benchmark/sbatch/train_perception.sbatch
# Splits come from <DATASET>/splits.json when the release ships one (v0.1 does).
set -euo pipefail
ENV_DIR="${ENV_DIR:-/data/shared/env}"
PY="${JWST_PY:-${ENV_DIR}/miniforge3/envs/jwst-base/bin/python}"
# Slurm copies this script into /var/spool, so $0 does not resolve to the repo -
# locate the source tree from the submit directory instead, overridable with JWST_REPO.
REPO="${JWST_REPO:-${SLURM_SUBMIT_DIR:-${HOME}/jwst_inspect}}"
SRC="${SRC:-${REPO}/benchmark/src/perception}"
if [ ! -f "${SRC}/perception_baseline.py" ]; then
  echo "ERROR: perception_baseline.py not found under ${SRC}." >&2
  echo "       Submit from the repo root, or set JWST_REPO=/path/to/jwst_inspect." >&2
  exit 1
fi

export DATASET="${DATASET:?set DATASET to the dataset root}"
export OUT="${OUT:-/data/scratch/${USER}/runs/perception-$(date -u +%Y%m%dT%H%M%SZ)-seed${SEED:-20260627}}"
export TAXONOMY="${TAXONOMY:-native}"
export RENDERER="${RENDERER:-rt}"
export EPOCHS="${EPOCHS:-80}"
export BATCH="${BATCH:-1}"   # 2.9 GB/sample at 1024px: BATCH=1 fits 2 slices review-free
export SEED="${SEED:-20260627}"
export IMG_SIZE="${IMG_SIZE:-1024}"
export WORKERS="${WORKERS:-8}"
# Throughput knobs, defaults set from the 2026-09-19 A/B (runs hpc-a..hpc-h).
# CUDNN_BENCHMARK is off because autotuning cost 2.8 GB of peak VRAM - 97% of the 5860 MiB
# selfcap - for no measured speedup. AMP, CHANNELS_LAST and TF32 measured about 10% on top
# of the worker change but alter numerics, and the single-seed noise floor is currently too
# large to show they cost nothing, so they stay opt-in until the seeded comparison runs.
export CUDNN_BENCHMARK="${CUDNN_BENCHMARK:-0}"
export AMP="${AMP:-off}"
export CHANNELS_LAST="${CHANNELS_LAST:-0}"
export TF32="${TF32:-0}"
export PREFETCH="${PREFETCH:-4}"
export PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-1}"
export PIN_MEMORY="${PIN_MEMORY:-1}"
export RESUME="${RESUME:-0}"            # 1 = continue from ${OUT}/ckpt_last.pt
export CKPT_MINUTES="${CKPT_MINUTES:-60}"  # alignment 4.4: checkpoint at least hourly
export DEV_ONLY="${DEV_ONLY:-1}"        # development-only until the G2-17 splits land
export LATENCY_FRAMES="${LATENCY_FRAMES:-32}"

mkdir -p "${OUT}"
echo "job=${SLURM_JOB_ID:-none} shards=${SLURM_SHARDS_ON_NODE:-?} out=${OUT}"
# Print the budget, then eval it so the run enforces it: slices do not fence memory, and an
# unenforced run at BATCH=4/1024px took 15 GB of the team instance while holding 2 slices.
jwst-gpu-budget 2>/dev/null || true
eval "$(jwst-gpu-budget --export 2>/dev/null)" || true

# Attach Crystal's GPU sampler (benchmark/src/sample_gpu_utilization.py, G2-02 MR 4).
# A single reading after the job ends says nothing about utilization during the run, and
# G2-22 asks for utilization alongside peak memory. Samples land beside the run outputs.
GPU_SAMPLES="${OUT}/gpu_samples.jsonl"
# MR 10 relocates this file into benchmark/src/validation/, so resolve it rather than
# hardcoding one path: a stale path would fail silently here and the only symptom would be
# a missing utilization file discovered after the run.
SAMPLER=""
BENCH_SRC="${BENCH_SRC:-${REPO}/benchmark/src}"
for cand in "${BENCH_SRC}/validation/sample_gpu_utilization.py" \
            "${BENCH_SRC}/sample_gpu_utilization.py"; do
  if [ -f "${cand}" ]; then SAMPLER="${cand}"; break; fi
done
if [ -z "${SAMPLER}" ]; then
  echo "ERROR: sample_gpu_utilization.py not found under ${BENCH_SRC}[/validation]." >&2
  echo "       G2-22 requires utilization alongside peak memory; refusing to run blind." >&2
  exit 1
fi
"${PY}" "${SAMPLER}" --out "${GPU_SAMPLES}" &
SAMPLER_PID=$!
echo "GPU sampler: ${SAMPLER} PID ${SAMPLER_PID}, samples -> ${GPU_SAMPLES}"

stop_sampler() {
  kill "${SAMPLER_PID}" 2>/dev/null || true
  wait "${SAMPLER_PID}" 2>/dev/null || true
  echo "GPU sampler stopped, sample count: $(wc -l < "${GPU_SAMPLES}" 2>/dev/null || echo 0)"
}
trap stop_sampler EXIT

# Run in the background and wait, so the batch shell stays responsive to the --signal
# TERM and can forward it to the trainer rather than being killed with it.
"${PY}" "${SRC}/perception_baseline.py" &
TRAIN_PID=$!
forward_term() {
  echo "Slurm TERM received; forwarding to trainer pid ${TRAIN_PID} for a final checkpoint"
  kill -TERM "${TRAIN_PID}" 2>/dev/null || true
}
trap forward_term TERM
wait "${TRAIN_PID}"
EXIT_CODE=$?
echo "trainer exit=${EXIT_CODE}"
exit "${EXIT_CODE}"
