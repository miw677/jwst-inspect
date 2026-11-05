#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=g2-b6-training-budget
# Execute the B6 training-budget notebook end to end inside this allocation, then export HTML and
# PDF from the executed .ipynb and write the proof-set manifest (AGENTS.md section 43).
# Six slices hold the batch ladder at 1920x1080: bf16 reserves about 3.2 GB per sample, batch 4 about 12 GB.
# Submit from the repository root with a measured plan:
#   sbatch --comment="$(jwst-gpu-plan comment plan.json)" benchmark/sbatch/b6_training_budget.sbatch \
#     benchmark/notebooks/b6_training_budget.ipynb <attempt_root> [full|test]
# A test run needs no plan on the interactive partition:
#   srun -p interactive --gres=shard:4 -c 10 --mem=32G -t 60 bash benchmark/sbatch/b6_training_budget.sbatch ... test
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH=/data/shared/env/miniforge3/envs/jwst-base/bin:$PATH
export MPLBACKEND=Agg
notebook=$(readlink -f "$1")
export B6_ATTEMPT_ROOT=$(readlink -f "$2")
export B6_RUN_MODE=${3:-full}
export B6_REPO=$(readlink -f "${B6_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}")
name=$(basename "$notebook" .ipynb)
mkdir -p "$B6_ATTEMPT_ROOT"
executed="$B6_ATTEMPT_ROOT/${name}.ipynb"
if [ -f "$executed" ]; then
    echo "Refusing to overwrite an executed notebook: $executed" >&2
    exit 2
fi
echo "job=${SLURM_JOB_ID:-none} mode=$B6_RUN_MODE repo=$B6_REPO notebook=$notebook attempt_root=$B6_ATTEMPT_ROOT start=$(date -Is)"
# The python3 kernel is this environment's interpreter, which carries torch for the trainer runs.
# --allow-errors keeps a failed notebook as evidence; the check below fails the job on any error output.
jupyter nbconvert --to notebook --execute "$notebook" --output "$executed" \
    --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 --allow-errors
python - "$executed" <<'PY'
import json, sys
nb = json.load(open(sys.argv[1]))
errors = [(i, o["ename"], o["evalue"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"
          for o in c.get("outputs", []) if o.get("output_type") == "error"]
for i, name, value in errors:
    print(f"cell {i}: {name}: {value}", file=sys.stderr)
if errors:
    print(f"execution failed in {len(errors)} cell(s); failed notebook kept at {sys.argv[1]}", file=sys.stderr)
    sys.exit(1)
PY
echo "executed notebook: $executed"
jupyter nbconvert --to html "$executed" --output "$B6_ATTEMPT_ROOT/${name}.html"
echo "html: $B6_ATTEMPT_ROOT/${name}.html"
# PDF through headless Chrome from the HTML export of the executed notebook.
google-chrome --headless=new --no-sandbox --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$B6_ATTEMPT_ROOT/${name}.pdf" "file://$B6_ATTEMPT_ROOT/${name}.html" 2>/dev/null
echo "pdf: $B6_ATTEMPT_ROOT/${name}.pdf"
python - "$B6_ATTEMPT_ROOT" "$name" "${SLURM_JOB_ID:-none}" "$B6_RUN_MODE" <<'PY'
import hashlib, json, os, sys, time
from pathlib import Path
root, name, job, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
digest = hashlib.sha256((root / f"{name}.ipynb").read_bytes()).hexdigest()
set_name = f"{name}_{mode}_{digest[:6]}"
files = []
for kind in ("ipynb", "html", "pdf"):
    p = root / f"{name}.{kind}"
    files.append({"path": f"{set_name}/{name}.{kind}", "kind": kind, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                  "bytes": p.stat().st_size, "slurm_job_id": job, "run_mode": mode})
manifest = {"schema": "benchmark-notebook-proof-set-v1", "set": set_name, "description": f"{name} {mode}-mode run, job {job}",
            "attempt_root": str(root), "records_read": os.environ.get("B6_RECORDS_READ", "/data/groups/benchmark/records/b1_pilots/pilot_1"),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "collected_by": os.environ.get("USER"), "files": files}
(root / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"proof set: {set_name}")
print(f"manifest: {root / 'manifest.json'}")
PY
echo "done $(date -Is)"
