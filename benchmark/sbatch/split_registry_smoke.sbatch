#!/usr/bin/env bash
#SBATCH --partition=interactive
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=split-registry-smoke
set -euo pipefail
REPO="${JWST_REPO:-${HOME}/jwst_inspect}"
PY="${B3_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
WORK="${B3_ATTEMPT:?Set B3_ATTEMPT to a new allowed run root}"
FRAMES="${B3_SMOKE_FRAMES:-30}"
RESOLUTION="${B3_RESOLUTION:-1920x1080}"
CAPTURE="${B3_CAPTURE:-viewport}"
mkdir -p "$WORK"
echo "B3 start job=${SLURM_JOB_ID} work=${WORK} frames=${FRAMES} resolution=${RESOLUTION}"
jwst-gpu-budget
"$PY" "$REPO/benchmark/src/validation/sample_gpu_utilization.py" --out "$WORK/gpu_samples.jsonl" &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true; wait "$sampler_pid" 2>/dev/null || true' EXIT
"$PY" "$REPO/benchmark/src/generation/prepare_group1_shared_run.py" --work-dir "$WORK/profile" --attempt b3_profile --frames "$FRAMES" --resolution "$RESOLUTION" --capture "$CAPTURE"
"$PY" "$REPO/benchmark/src/validation/validate_split_registry.py" prepare-registry --config "$WORK/profile/group1_smoke.yaml" --output "$WORK/registry.json"
family_id=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["families"][0]["family_id"])' "$WORK/registry.json")
"$PY" "$REPO/benchmark/src/generation/prepare_group1_shared_run.py" --work-dir "$WORK/registered" --attempt b3_registered --frames "$FRAMES" --resolution "$RESOLUTION" --capture "$CAPTURE" --split-registry "$WORK/registry.json" --split-family "$family_id"
echo "B3 registry bound before launch family=${family_id}"
"$PY" "$WORK/registered/source/benchmark/src/generation/run_shared_job.py" "$WORK/registered/group1_smoke.yaml"
echo "B3 registered generation completed job=${SLURM_JOB_ID}"
