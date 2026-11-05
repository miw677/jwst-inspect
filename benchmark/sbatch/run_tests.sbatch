#!/usr/bin/env bash
#SBATCH --job-name=bm_tests
#SBATCH --partition=interactive
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out
# Run the benchmark test suite on a GPU allocation.
#
# Why a GPU allocation for tests: the suite used to run on --partition=cpu, so the
# device-specific machinery this project depends on was never executed by any test. The
# VRAM budget that stops one job starving the teammates sharing the instance, and the CUDA
# RNG restore that makes a resumed run the same experiment as the one it resumed, were
# exercised only by real training runs - which is to say, discovered only when they broke.
#
# Two slices is the review-free envelope (slurm_policy.md s3/s7) and is what the training
# jobs take, so the budget test measures the configuration that actually ships.
#
# Why two passes: no single environment on this box can run the whole suite. jwst-base
# carries torch but not USD, jwst-dt carries USD but not torch, so a one-environment run
# always reports skips that are artefacts of the interpreter rather than of the code. Pass
# one runs everything under jwst-base; pass two re-runs only the modules that skipped,
# under jwst-dt. Outcomes are merged per test, with a pass in either environment winning
# over a skip in the other. A test is only reported skipped when both passes skipped it.
#
# There is no pytest in any environment on this box, so the harness below imports each
# test module and calls every test_* function. That is not a substitute for a real runner
# and should be replaced when pytest lands in jwst-base.
#
#   sbatch benchmark/sbatch/run_tests.sbatch
set -euo pipefail

# Resolved the same way train_perception.sbatch does it: Slurm copies this script into
# /var/spool, so $0 does not point at the repo.
ENV_DIR="${ENV_DIR:-/data/shared/env}"
PY="${JWST_PY:-${ENV_DIR}/miniforge3/envs/jwst-base/bin/python}"
PY_USD="${JWST_PY_USD:-${ENV_DIR}/miniforge3/envs/jwst-dt/bin/python}"
REPO="${JWST_REPO:-${SLURM_SUBMIT_DIR:-${HOME}/jwst_inspect}}"
SRC="${SRC:-${REPO}/benchmark/src}"
# --chdir moves the submit dir, so fall back to the checkout before giving up. Tests get
# run from wherever the output should land, not necessarily from the repo root.
# MR 10 moved perception_baseline.py into src/perception/, so probe both shapes: this
# script has to keep working either side of that merge.
_probe() { [ -f "$1/perception/perception_baseline.py" ] || [ -f "$1/perception_baseline.py" ]; }
if ! _probe "${SRC}" && _probe "${HOME}/jwst_inspect/benchmark/src"; then
  SRC="${HOME}/jwst_inspect/benchmark/src"
fi
if ! _probe "${SRC}"; then
  echo "ERROR: perception_baseline.py not found under ${SRC} or ${SRC}/perception." >&2
  echo "       Submit from the repo root, or set JWST_REPO=/path/to/jwst_inspect." >&2
  exit 1
fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} gres=${SLURM_JOB_GRES:-none}"

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
HARNESS="${SRC}/validation/unittest_harness.py"

# The harness lives in the tree rather than in this heredoc, because a harness that
# cannot itself be tested is how "0 failed" stopped meaning anything: setUpClass errors,
# failed subtests and unexpected successes were all reported as passes.
# See benchmark/src/validation/test_unittest_harness.py for the cases that reproduce it.
if [ ! -f "${HARNESS}" ]; then
  echo "ERROR: test harness not found at ${HARNESS}" >&2
  exit 1
fi

# A pass that crashes, or that leaves no result file, is an execution failure. It must
# never be read as an absence of failures: the merge step treated a missing file as an
# empty set of outcomes, so a segfaulting interpreter printed "0 passed, 0 failed" and
# exited 0.
run_pass () {
  local label="$1" interp="$2" out="$3" mods="${4:-}"
  echo "=== ${label}: ${interp} ==="
  set +e
  JWST_TEST_RESULT="${out}" "${interp}" "${HARNESS}" "${SRC}" ${mods}
  local rc=$?
  set -e
  if [ "${rc}" -ne 0 ]; then
    echo "EXECUTION FAILURE: ${label} exited ${rc}" >&2
    return 1
  fi
  if [ ! -s "${out}" ]; then
    echo "EXECUTION FAILURE: ${label} produced no result file at ${out}" >&2
    return 1
  fi
  return 0
}

if ! run_pass "pass 1" "${PY}" "${WORK}/pass1.json"; then
  echo "pass 1 is required; refusing to print a verdict from an incomplete run." >&2
  exit 1
fi

# Only the modules that skipped are worth a second interpreter. Re-running the whole
# suite would double the wall time and re-report torch tests that cannot load there.
SKIPPED_MODS="$("${PY}" -c '
import json, sys
d = json.load(open(sys.argv[1]))["outcomes"]
print(",".join(sorted({k.split(".")[0] for k, v in d.items() if v == "skip"})))
' "${WORK}/pass1.json")"

if [ -n "${SKIPPED_MODS}" ] && [ -x "${PY_USD}" ]; then
  echo ""
  if ! run_pass "pass 2" "${PY_USD}" "${WORK}/pass2.json" "${SKIPPED_MODS}"; then
    echo "pass 2 was required (modules skipped in pass 1) but did not complete." >&2
    exit 1
  fi
elif [ -n "${SKIPPED_MODS}" ]; then
  echo "NOTE: ${PY_USD} is not executable, so the skipped modules get no second pass."
fi

echo ""
echo "=== merged result ==="
"${PY}" - "${WORK}/pass1.json" "${WORK}/pass2.json" <<'PYEOF'
import json, os, sys

def load(path):
    if not os.path.isfile(path):
        return {"outcomes": {}, "detail": {}}
    with open(path) as fh:
        return json.load(fh)

first, second = load(sys.argv[1]), load(sys.argv[2])
# A pass in either environment beats a skip in the other; a real failure outranks both,
# because a test that fails where it can run is not excused by skipping where it cannot.
# error  = a class/module fixture failed, so its tests never ran
# notrun = enumerated but never observed to execute; a harness defect, never a pass
PASS, FAIL, SKIP, ERROR, NOTRUN = "pass", "fail", "skip", "error", "notrun"
FAILING = (FAIL, ERROR, NOTRUN)
# Nothing outranks a failure. A test that fails, errors or vanishes in one interpreter is
# not excused by passing in the other, so a pass can only ever overwrite a skip.
RANK = {SKIP: 0, PASS: 1, NOTRUN: 2, ERROR: 3, FAIL: 4}
merged, detail = dict(first["outcomes"]), dict(first["detail"])
for tid, state in second["outcomes"].items():
    if tid not in merged or RANK[state] > RANK[merged[tid]]:
        merged[tid] = state
        detail.pop(tid, None)
        if tid in second["detail"]:
            detail[tid] = second["detail"][tid]
    elif state == "pass" and merged[tid] == "skip":
        merged[tid] = "pass"; detail.pop(tid, None)

counts = {k: sum(1 for v in merged.values() if v == k)
          for k in (PASS, FAIL, SKIP, ERROR, NOTRUN)}
failed = sum(counts[k] for k in FAILING)
resolved = sum(1 for t, s in first["outcomes"].items()
               if s == "skip" and second["outcomes"].get(t) == "pass")
extra = []
if counts[ERROR]:
    extra.append(f"{counts[ERROR]} fixture error(s)")
if counts[NOTRUN]:
    extra.append(f"{counts[NOTRUN]} never executed")
print(f"{counts[PASS]} passed, {failed} failed, {counts[SKIP]} skipped"
      + (f" [{'; '.join(extra)}]" if extra else "")
      + (f" ({resolved} skip(s) resolved by the second environment)" if resolved else ""))
for tid in sorted(t for t, v in merged.items() if v in FAILING):
    print(f"  {merged[tid].upper()} {tid}: {detail.get(tid, '')}")
for tid in sorted(t for t, s in merged.items() if s == "skip"):
    print(f"  SKIP {tid}: {detail.get(tid, '')}")

# A skipped GPU test is not a passing GPU test. Say so plainly, so a run on the wrong
# partition cannot be mistaken for coverage.
import torch
if not torch.cuda.is_available():
    print("NOTE: no CUDA device was visible, so every GPU path was skipped, not tested. "
          "This run does not demonstrate GPU coverage.")
else:
    print(f"CUDA device: {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB visible")
    remaining = sorted(t for t, s in merged.items() if s == "skip")
    if remaining:
        print("WARNING: GPU was available but these skipped in both environments: "
              + ", ".join(remaining))

sys.exit(1 if failed else 0)
PYEOF
