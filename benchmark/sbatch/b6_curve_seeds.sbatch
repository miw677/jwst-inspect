#!/bin/bash
#SBATCH --job-name=b6-curve-seeds
#SBATCH --partition=batch
#SBATCH --signal=B:TERM@180
#SBATCH --output=slurm-%x-%j.out
# Train the B6 reported curve: one perception_baseline run per seed, WORKERS at a time, each through
# the maintained train_perception.sbatch so every run keeps its GPU sampler, budget cap and TERM
# forwarding. The trainer configuration comes from the submitting environment (DATASET, SPLITS,
# IMG_W/IMG_H, AMP, EPOCHS, ...), which sbatch exports by default. Submit with a measured plan:
#   SEEDS="1 2 3" WORKERS=1 CURVE_ROOT=... JWST_REPO=... sbatch --gres=shard:N \
#     --comment="$(jwst-gpu-plan comment plan.json)" -t HH:MM:SS benchmark/sbatch/b6_curve_seeds.sbatch
set -uo pipefail
: "${SEEDS:?space-separated seeds}" "${WORKERS:?concurrent runs}" "${CURVE_ROOT:?one directory per seed goes here}" "${JWST_REPO:?checkout}"
mkdir -p "$CURVE_ROOT"
echo "job=${SLURM_JOB_ID} shards=${SLURM_SHARDS_ON_NODE:-?} seeds=[$SEEDS] workers=$WORKERS curve_root=$CURVE_ROOT start=$(date -Is)"
pids=()
forward_term() {
  echo "Slurm TERM received; forwarding to ${#pids[@]} run(s) for a final checkpoint"
  kill -TERM "${pids[@]}" 2>/dev/null || true
}
trap forward_term TERM
for s in $SEEDS; do
  while [ "$(jobs -rp | wc -l)" -ge "$WORKERS" ]; do sleep 30; done
  echo "seed $s start $(date -Is)"
  OUT="$CURVE_ROOT/seed_$s" SEED="$s" bash "$JWST_REPO/benchmark/sbatch/train_perception.sbatch" > "$CURVE_ROOT/seed_$s.log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all seeds finished fail=$fail $(date -Is)"
exit $fail
