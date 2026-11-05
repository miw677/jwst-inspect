#!/bin/bash
# Every static check this folder has, in one command, ordered cheapest first so a broken edit is reported in
# seconds rather than after the suite. Stages 1 to 5 only read the notebook: no GPU, no container, no Slurm job.
# This is the gate that runs before a run is worth submitting, and the gate a continuous-integration job would
# run. Stage 6 is the dry gate, which does execute the notebook on this host and is off unless asked for.
#
#   1. notebook JSON and cell syntax, with warnings promoted to errors (this is what catches an invalid escape
#      sequence in an embedded script, which is a syntax error in a future Python rather than a warning)
#   2. define-before-use across cells in execution order, checkpoint restores included
#   3. the checkpoint contract: every guarded step declares the names its downstream consumers read
#   4. lint over the maintained .py sources (ruff, configured in ruff.toml)
#   5. the unit and gate test suite over the notebook's own functions (pytest)
#
# Exit code is the number of failed stages, and each stage prints its own one-line verdict.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${DT_P1_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
FAILED=0

stage() {
  local name="$1"; shift
  echo "=== $name"
  if "$@"; then
    echo "--- $name: ok"
  else
    echo "--- $name: FAILED"
    FAILED=$((FAILED + 1))
  fi
}

stage "notebook cell syntax and warnings" "$PY" - <<'EOF'
import json, sys, warnings
from pathlib import Path
cells = json.loads(Path("phase1_weeks1_2.ipynb").read_text())["cells"]
problems, checked = [], 0
for index, cell in enumerate(cells):
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
    if source.lstrip().startswith("%%"):
        source = source.split("\n", 1)[1] if "\n" in source else ""
    if not source.strip():
        continue
    checked += 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            compile(source, f"<cell {index}>", "exec")
        except (SyntaxError, Warning) as failure:
            problems.append(f"cell {index}: {type(failure).__name__}: {failure}")
print(f"{checked} code cell(s) compiled with warnings as errors, {len(problems)} problem(s)")
for problem in problems:
    print(f"  {problem}")
sys.exit(1 if problems else 0)
EOF

stage "define-before-use across cells" "$PY" assets/rework/check_order.py
stage "checkpoint contract" "$PY" assets/rework/ckpt_provides.py
stage "lint (ruff)" "$PY" -m ruff check .
stage "test suite (pytest)" "$PY" -m pytest tests -q

# 6. the dry gate, off by default. Everything above answers in seconds by reading the notebook; this one
#    executes it, which takes about two minutes and uses the GPU on the host (no container, no Slurm job).
#    Turn it on with DT_P1_DRY_GATE=1, or by naming the donor run whose container children it should replay.
if [ -n "${DT_P1_DONOR_RUN_ID:-}" ] || [ "${DT_P1_DRY_GATE:-0}" = "1" ]; then
  stage "dry execution against a donor" ./assets/dry_run.sh ${DT_P1_DONOR_RUN_ID:-}
fi

echo
if [ "$FAILED" -eq 0 ]; then
  echo "all static checks passed"
else
  echo "$FAILED stage(s) failed"
fi
exit "$FAILED"
