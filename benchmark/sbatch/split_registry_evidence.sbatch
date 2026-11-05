#!/usr/bin/env bash
#SBATCH --partition=interactive
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --job-name=split-registry-evidence
set -euo pipefail
REPO="${JWST_REPO:-${HOME}/jwst_inspect}"
PY="${B3_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}"
TEST_PY="${B3_TEST_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
ROOT="${B3_EVIDENCE_ROOT:?Set B3_EVIDENCE_ROOT}"
PILOTS="${B3_PILOTS:-/data/groups/benchmark/records/b1_pilots}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO/benchmark/src/generation"
export B3_TEST_INVENTORY="$ROOT/initial/pilot_inventory_verified.json"
export B3_NOTEBOOK_OUTPUT="$ROOT/notebook"
cd "$REPO"
EVIDENCE_COMMIT=$(git rev-parse HEAD)
cp benchmark/configs/split_registry.json "$ROOT/initial/split_registry_settings.json"
echo "B3 evidence start job=${SLURM_JOB_ID} root=${ROOT}"
jwst-gpu-budget
"$PY" benchmark/src/validation/sample_gpu_utilization.py --out "$ROOT/initial/final_gpu_samples.jsonl" &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true; wait "$sampler_pid" 2>/dev/null || true' EXIT
"$PY" benchmark/src/validation/validate_split_registry.py inventory --pilot "$PILOTS/pilot_1" --pilot "$PILOTS/pilot_2" --output "$B3_TEST_INVENTORY"
"$PY" benchmark/src/validation/validate_split_registry.py compile --settings "$ROOT/initial/split_registry_settings.json" --output "$ROOT/initial/compiled_registry.json"
"$TEST_PY" -m unittest discover -s benchmark/tests -v
for batch in ${B3_AUDIT_LADDER:-8 16 32}; do
    "$PY" benchmark/src/validation/audit_split_images.py --inventory "$B3_TEST_INVENTORY" --output "$ROOT/initial/image-audit-final-$batch" --batch-size "$batch" --workers "${B3_DECODE_WORKERS:-4}"
done
"$PY" benchmark/src/validation/validate_split_registry.py image-leakage --inventory "$B3_TEST_INVENTORY" --candidates "$ROOT/initial/image-audit-final-8/near_duplicate_candidates.csv" --output "$ROOT/initial/image-negative-controls"
"$PY" benchmark/src/validation/validate_split_registry.py cache --inventory "$B3_TEST_INVENTORY" --output "$ROOT/initial/cache-controls"
manifest_args=()
for attempt in "$ROOT"/generation-*; do
    run=$("$PY" -c 'import pathlib,sys; roots=list(pathlib.Path(sys.argv[1]).glob("registered/outputs/experiments/*/runs/*/launch_result.json")); assert len(roots)==1,roots; print(roots[0].parent)' "$attempt")
    "$PY" benchmark/src/validation/validate_split_registry.py consumer --config "$attempt/registered/group1_smoke.yaml" --run "$run" --output "$attempt/consumer_evidence.json"
    manifest_args+=(--manifest "$run/split_lineage.json")
done
"$PY" benchmark/src/validation/validate_split_registry.py collection "${manifest_args[@]}" --output "$ROOT/initial/generated_collection_verified.json"
"$PY" benchmark/src/validation/audit_split_images.py --inventory "$ROOT/initial/generated_collection_verified.json" --output "$ROOT/initial/generated-image-audit" --batch-size "${B3_COLLECTION_BATCH:-8}" --workers "${B3_DECODE_WORKERS:-4}"
mkdir -p "$B3_NOTEBOOK_OUTPUT"
"$PY" -m jupytext --to ipynb --output "$B3_NOTEBOOK_OUTPUT/b3_split_lineage_evidence.ipynb" benchmark/notebooks/b3_split_lineage_evidence.py
"$PY" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout="${B3_NOTEBOOK_STALL_SECONDS:-600}" "$B3_NOTEBOOK_OUTPUT/b3_split_lineage_evidence.ipynb"
"$PY" -m jupyter nbconvert --to html "$B3_NOTEBOOK_OUTPUT/b3_split_lineage_evidence.ipynb"
echo "B3 evidence complete job=${SLURM_JOB_ID} notebook=${B3_NOTEBOOK_OUTPUT}"

# Optional tracking follows validation and notebook export; failure cannot mask their result.
if ! timeout --kill-after=5s "${MLFLOW_LOG_TIMEOUT_SECONDS:-60}" "$PY" benchmark/src/validation/log_run_to_mlflow.py \
    --split-evidence "$ROOT" --settings "$ROOT/initial/split_registry_settings.json" \
    --git-commit "$EVIDENCE_COMMIT" --job-id "$SLURM_JOB_ID" --receipt "$ROOT/initial/mlflow_receipt.json"; then
    echo "WARNING: optional MLflow summary failed or timed out; validated evidence remains complete."
fi
