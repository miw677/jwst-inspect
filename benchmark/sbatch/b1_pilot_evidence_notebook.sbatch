#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --job-name=g2-b1-evidence-nb
# Execute the B1 pilot evidence notebook end to end inside this allocation, then export
# HTML and PDF from the executed .ipynb and write the proof-set manifest (AGENTS.md section 43).
# Submit with a measured plan: sbatch --comment="$(jwst-gpu-plan comment plan.json)" ... <notebook.ipynb> <attempt_root> [full|test]
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH=/data/shared/env/miniforge3/envs/jwst-dt/bin:$PATH
export MPLBACKEND=Agg
notebook=$(readlink -f "$1")
export B1_ATTEMPT_ROOT=$(readlink -f "$2")
export B1_RUN_MODE=${3:-full}
name=$(basename "$notebook" .ipynb)
mkdir -p "$B1_ATTEMPT_ROOT"
executed="$B1_ATTEMPT_ROOT/${name}.ipynb"
if [ -f "$executed" ]; then
    echo "Refusing to overwrite an executed notebook: $executed" >&2
    exit 2
fi
echo "job=${SLURM_JOB_ID:-none} mode=$B1_RUN_MODE notebook=$notebook attempt_root=$B1_ATTEMPT_ROOT start=$(date -Is)"
# Execute into the attempt root. --allow-errors keeps a failed notebook as evidence; the check below fails the job on any error output.
jupyter nbconvert --to notebook --execute "$notebook" --output "$executed" \
    --ExecutePreprocessor.kernel_name=jwst-dt --ExecutePreprocessor.timeout=-1 --allow-errors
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
jupyter nbconvert --to html "$executed" --output "$B1_ATTEMPT_ROOT/${name}.html"
echo "html: $B1_ATTEMPT_ROOT/${name}.html"
# PDF through Chromium from the HTML export of the executed notebook (webpdf's own renderer).
google-chrome --headless=new --no-sandbox --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$B1_ATTEMPT_ROOT/${name}.pdf" "file://$B1_ATTEMPT_ROOT/${name}.html" 2>/dev/null
echo "pdf: $B1_ATTEMPT_ROOT/${name}.pdf"
python - "$B1_ATTEMPT_ROOT" "$name" "${SLURM_JOB_ID:-none}" "$B1_RUN_MODE" <<'PY'
import hashlib, json, sys, time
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
            "attempt_root": str(root), "records_read": "/data/groups/benchmark/records/b1_pilots",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "collected_by": __import__("os").environ.get("USER"), "files": files}
(root / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"proof set: {set_name}")
print(f"manifest: {root / 'manifest.json'}")
PY
echo "done $(date -Is)"
