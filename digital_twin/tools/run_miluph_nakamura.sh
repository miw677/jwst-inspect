#!/bin/bash
# Port check of the pinned miluphcuda build on our GPU: rerun the upstream Nakamura & Fujiwara (1991) basalt impact case
# exactly as shipped (inputs, Weibull seed, material file, integrator, end time) and sample the device for the whole run.
# Only the dump cadence is a knob, because it changes the file count and not the physics. Run inside a GPU grant:
#   sbatch -p interactive --gres=shard:admin:8 --cpus-per-task=4 --mem=32G tools/run_miluph_nakamura.sh, from the package root
set -euo pipefail
BUILD="${DT_MILUPH_ROOT:-/data/scratch/$USER/g1_24_fault_pack_v2/codes/miluphcuda-build}/nakamura"
RUN="${DT_MILUPH_RUN:-/data/scratch/$USER/g1_24_fault_pack_v2/runs/nakamura_${SLURM_JOB_ID:-local}}"
DUMPS="${DT_MILUPH_DUMPS:-25}"
END_TIME="${DT_MILUPH_END_S:-5e-5}"
SAMPLE_S="${DT_GPU_SAMPLE_S:-1}"
WEIBULL_SEED="${DT_MILUPH_WEIBULL_SEED:-1}"
STEP=$(python3 -c "print(f'{float(\"$END_TIME\")/int(\"$DUMPS\"):.6e}')")
echo "[NAKAMURA start] build=$BUILD run=$RUN dumps=$DUMPS end_s=$END_TIME step_s=$STEP seed=$WEIBULL_SEED job=${SLURM_JOB_ID:-none} cvd=${CUDA_VISIBLE_DEVICES:-unset}"
[ -e "$RUN" ] && { echo "[NAKAMURA refuse] $RUN exists"; exit 2; }
mkdir -p "$RUN" && cp "$BUILD/test_cases/nakamura/material.cfg" "$RUN/" && cp -r "$BUILD/test_cases/nakamura/input" "$RUN/input"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader | tee "$RUN/device.txt"
cd "$RUN/input"
gcc projectile.c -lm -o projectile && ./projectile > projectile.0000
gcc target.c -lm -o target && ./target > target.0000
gcc weibullit.c -o weibullit -lm
./weibullit -v -n "$(wc -l < target.0000)" -k 5e34 -m 8.5 -f target.0000 -o targetw.0000 -t 0 -M 28 -s "$WEIBULL_SEED" > weibullit.log 2>&1
cat projectile.0000 targetw.0000 > "$RUN/impact.0000"
echo "[NAKAMURA input] particles=$(wc -l < "$RUN/impact.0000") projectile=$(wc -l < projectile.0000) target=$(wc -l < targetw.0000) sha256=$(sha256sum "$RUN/impact.0000" | cut -c1-16)"
cd "$RUN"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv -l "$SAMPLE_S" > gpu_samples.csv &
SAMPLER=$!
START=$(date +%s)
"$BUILD/build/miluphcuda" -f impact.0000 -m material.cfg -n "$DUMPS" -t "$STEP" -I rk2_adaptive -Q 1e-5 -v -H -A > miluphcuda.output 2> miluphcuda.error
STATUS=$?
kill "$SAMPLER" || true
echo "[NAKAMURA done] status=$STATUS elapsed_s=$(( $(date +%s) - START )) dumps=$(ls impact.*.h5 2>/dev/null | wc -l) run=$RUN"
