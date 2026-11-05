#!/bin/bash
#SBATCH -J dt-roman-transfer-configs
#SBATCH -p cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_roman_transfer_configs_%j.log

# Operator submit path for roman_transfer_configs_v1 (G1-25) on the CPU partition: it reads YAML and JSON contracts and
# five sphere attributes of each release stage without loading its payloads; it opens no image, texture, mesh or tensor.
#   ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment roman_transfer_configs_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_roman_transfer_configs.sbatch
# A step is killed only when its log stops growing for the stall window; the 1 h directive is the scheduler's requirement.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
STALL_S="${DT_STAGE_STALL_S:-600}"
POLL_S="${DT_STALL_POLL_S:-5}"
MAP="${DT_TRANSFER_CONSUMER_CLASS_MAP:-$PKG/../benchmark/interface/roman_jwst_common_classes_v1.json}"

if [ -z "${DT_ATTEMPT_ROOT:-}" ] || [ ! -f "${DT_ATTEMPT_ROOT}/attempt.json" ]; then
  echo "dt roman transfer configs refused: DT_ATTEMPT_ROOT must name an allocated attempt root (tools/allocate_attempt.py)" >&2
  exit 2
fi
test -f "$MAP" || { echo "dt roman transfer configs refused: no consumer class map at $MAP" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
OUT="$DT_ATTEMPT_ROOT/outputs"
LOGDIR="$DT_ATTEMPT_ROOT/logs"
mkdir -p "$OUT/reports" "$LOGDIR"
cd "$PKG"
echo "dt roman transfer configs start $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} host $(hostname) commit $(git rev-parse HEAD) stall_s $STALL_S attempt $DT_ATTEMPT_ROOT map $MAP"

run_step() {
  local log="$1"; shift
  "$@" > "$log" 2>&1 &
  local pid=$! last=0 stalled=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_S"
    local size; size=$(stat -c %s "$log" 2>/dev/null || echo 0)
    if [ "$size" -gt "$last" ]; then last=$size; stalled=0; else stalled=$((stalled + POLL_S)); fi
    if [ "$stalled" -ge "$STALL_S" ]; then
      echo "stall: $log unchanged for ${stalled}s at ${size} bytes, mtime $(stat -c %y "$log"), state $(ps -o stat= -p "$pid"); terminating pid $pid"
      kill "$pid"; wait "$pid"; return 124
    fi
  done
  wait "$pid"
}

run_step "$LOGDIR/build_transfer_configs.log" "$PY/python" tools/build_transfer_configs.py --out-dir "$OUT/configs" --report "$OUT/reports/transfer_configs_report.json" --consumer-class-map "$MAP"
BUILD=$?
for target in roman jwst; do
  contract=$("$PY/python" -c "import yaml,pathlib,sys; c=yaml.safe_load(open('interface/v2/mission_contract_v1_3.yaml')); root=pathlib.Path(c['mission']['targets']['$target']['release']).parent; print(next(iter(sorted(root.glob('scene_contract*.yaml')))))")
  run_step "$LOGDIR/target_adapter_$target.log" "$PY/python" -m programs.target_adapter_check --target "$target" --root . --contract "$contract" --out "$OUT/reports/target_adapter_$target.json"
  eval "ADAPTER_${target}=\$?"
done
cat "$LOGDIR"/build_transfer_configs.log "$LOGDIR"/target_adapter_*.log

"$PY/python" - "$OUT" "$BUILD" "$ADAPTER_roman" "$ADAPTER_jwst" <<'PY'
import hashlib, json, sys
from pathlib import Path
import yaml
out, build, roman, jwst = Path(sys.argv[1]), *map(int, sys.argv[2:])
report = json.loads((out / "reports/transfer_configs_report.json").read_text())
docs = {p.name: yaml.safe_load(p.read_text()) for p in sorted((out / "configs").rglob("eval_*.yaml"))}
envs = {name: (hashlib.sha256(json.dumps(d["environment"], sort_keys=True, default=str).encode()).hexdigest(), d["environment_sha256"]) for name, d in docs.items()}
adapters = {t: json.loads((out / f"reports/target_adapter_{t}.json").read_text())["passed"] for t in ("roman", "jwst")}
criteria = [
    {"id": "TC-01", "criterion": "both generated configs equal the committed files byte for byte", "measured": {k: v["matches_committed"] for k, v in report["files"].items()}, "verdict": "PASS" if build == 0 and len(report["files"]) == 2 and not report["mismatched_with_committed"] else "FAIL"},
    {"id": "TC-02", "criterion": "both configs carry the same environment and environment sha256", "measured": envs, "verdict": "PASS" if len(docs) == 2 and len({v for pair in envs.values() for v in pair}) == 1 else "FAIL"},
    {"id": "TC-03", "criterion": "the Roman and JWST target adapter checks pass", "measured": {**adapters, "exit_codes": {"roman": roman, "jwst": jwst}}, "verdict": "PASS" if all(adapters.values()) and roman == 0 and jwst == 0 else "FAIL"},
]
green = all(c["verdict"] == "PASS" for c in criteria)
(out / "reports/acceptance.json").write_text(json.dumps({"stage": "roman_transfer_configs_v1", "green": green, "criteria": criteria}, indent=2) + "\n")
for c in criteria:
    print(f"[ACCEPTANCE {c['verdict']}] {c['id']} {c['criterion']} measured={c['measured']}", flush=True)
print(f"[ACCEPTANCE done] green={green}", flush=True)
sys.exit(0 if green else 1)
PY
STATUS=$?
echo "dt roman transfer configs done $(date -u +%FT%TZ) build=$BUILD adapter_roman=$ADAPTER_roman adapter_jwst=$ADAPTER_jwst acceptance_exit=$STATUS"
exit $STATUS
