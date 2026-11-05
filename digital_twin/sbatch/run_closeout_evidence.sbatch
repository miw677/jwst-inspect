#!/bin/bash
#SBATCH -J dt-closeout-evidence
#SBATCH -p batch
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_closeout_evidence_%j.log

# G1-28 close-out evidence figures: recomputes the check behind each September 25 close-out figure from published
# packages, sealed records and named gate runs, and renders nothing. The frame differences and the point-to-box
# clearance over every recorded trajectory step are device work, so the job holds a shard grant. Submit from the
# personal clone's digital_twin package after allocating:
#   ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment closeout_evidence_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_closeout_evidence.sbatch
# The GPU plan gate refuses a batch GPU job without a measured plan. plan.json sizes the slices from a prior run's
# pid-attributed device memory (reports/process_vram_<job>.json, written by this script), never from the device-wide
# samples, which carry co-tenants; that measurement run goes to the interactive tier with -p interactive.
# The 2 h directive is a partition requirement, not an expected duration; a step dies only after its log and outputs
# stop changing for the stall window, and the liveness evidence prints first.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
STALL_S="${DT_CLOSEOUT_STALL_WINDOW_S:-600}"
POLL_S="${DT_STALL_POLL_S:-30}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE=closeout_evidence_v1
NB="$PKG/notebooks/experiments/reuse_reproduction/${STAGE}.py"

test -f "$ATTEMPT/attempt.json" || { echo "closeout refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
test -n "$GPU_UUID" || { echo "closeout refused: no physical GPU in this allocation" >&2; exit 3; }
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(cat "$NB" "$PKG/src/dtlib/glare.py" "$PKG/src/dtlib/composition.py" | sha256sum | cut -d' ' -f1)"
# jwst-gpu-preflight records training, serving and render workloads; this analysis job runs under the long-run threshold,
# so it declares each parameter with its source here instead.
"$PY/python" - "$OUT/reports/sizing_${SLURM_JOB_ID}.json" <<EOF
import json, sys
json.dump({"workload": "analysis", "uuid": "$GPU_UUID", "gres": "shard:user", "identity": {"source_sha256": "$ENTRY_SHA", "stage": "$STAGE", "run_mode": "$MODE"},
  "workers": {"value": 1, "source": "protocol", "evidence": "one notebook kernel; its device work is batched arrays (frame differences, a chunked point-to-box distance), not independent processes"},
  "distance_chunk": {"value": int("${DT_CLOSEOUT_DISTANCE_CHUNK:-20000}"), "source": "derived", "evidence": "config/experiments/closeout_evidence_v1.yaml; three float64 point-by-box arrays per chunk over the release's mesh boxes"},
  "shards": {"value": int("${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}" or 0), "source": "protocol", "evidence": "slices granted to this job"},
  "memory_budget_mib": {"value": int("${JWST_GPU_MEM_BUDGET_MIB:-0}" or 0), "source": "derived", "evidence": "jwst-gpu-budget inside this allocation"}}, open(sys.argv[1], "w"), indent=2)
EOF

echo "closeout start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S"

# One step under a stall window: the process dies only after its log stops growing and no file under the attempt's
# outputs changes for the window, never for elapsed time alone.
run_watched() {
  local command_log="$1"; shift
  "$@" > "$command_log" 2>&1 &
  local pid=$! last_size=0 stalled_s=0 size state age marker
  marker=$(mktemp)
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_S"
    size=$(stat -c %s "$command_log" 2>/dev/null || echo 0)
    if [ "$size" -gt "$last_size" ] || [ -n "$(find "$OUT" "$ATTEMPT/exports" -type f -newer "$marker" -print -quit 2>/dev/null)" ]; then
      last_size=$size; stalled_s=0; touch "$marker"
    else
      stalled_s=$(( stalled_s + POLL_S ))
      if [ "$stalled_s" -ge "$STALL_S" ]; then
        state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
        age=$(( $(date +%s) - $(stat -c %Y "$command_log" 2>/dev/null || date +%s) ))
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/closeout stall gpu /'
        echo "closeout stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "closeout heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
  done
  rm -f "$marker"
  wait "$pid"
}

EXPORT_DIR="$ATTEMPT/exports/$STAGE"
EXPORT_LOG="$LOGDIR/${STAGE}_export_${SLURM_JOB_ID}.log"
mkdir -p "$EXPORT_DIR"
cp "$NB" "$EXPORT_DIR/"
IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 || { tail -n 20 "$EXPORT_LOG"; echo "closeout FAILED job=$SLURM_JOB_ID notebook build" >&2; exit 1; }
# the job's own device memory: every compute process on the card whose cgroup is this job's, summed per sample; the
# device-wide figure carries co-tenants and is not a per-worker VRAM
VRAM_SAMPLE_S="${DT_CLOSEOUT_VRAM_SAMPLE_S:-1}"
VRAM_CSV="$OUT/reports/process_vram_${SLURM_JOB_ID}.csv"
echo "utc,pid,used_mib" > "$VRAM_CSV"
( while true; do
    stamp=$(date -u +%FT%TZ)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=', ' read -r pid mib; do
      grep -qs "/job_${SLURM_JOB_ID}/" "/proc/$pid/cgroup" && echo "$stamp,$pid,$mib"
    done >> "$VRAM_CSV"
    sleep "$VRAM_SAMPLE_S"
  done ) &
VRAM_SAMPLER=$!
set -m
run_watched "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log" env MPLBACKEND="$EXPORT_MPLBACKEND" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
EXEC_CODE=$?
set +m
kill "$VRAM_SAMPLER" 2>/dev/null; wait "$VRAM_SAMPLER" 2>/dev/null
"$PY/python" - "$VRAM_CSV" "$OUT/reports/process_vram_${SLURM_JOB_ID}.json" "$VRAM_SAMPLE_S" <<'EOF'
import collections, csv, json, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
per_sample = collections.Counter()
for row in rows:
    per_sample[row["utc"]] += int(row["used_mib"])
peak = max(per_sample.values()) if per_sample else None
record = {"source": sys.argv[1], "sample_s": float(sys.argv[3]), "samples": len(per_sample), "pids": sorted({row["pid"] for row in rows}), "peak_mib": peak,
          "rule": "sum over this job's compute processes (cgroup match) per sample; the peak is the per-worker VRAM for the GPU plan"}
json.dump(record, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
print(f"closeout process_vram samples={record['samples']} peak_mib={peak} pids={record['pids']} record={sys.argv[2]}")
EOF
tail -n 8 "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log"
if [ "$EXEC_CODE" -ne 0 ]; then
  echo "closeout FAILED job=$SLURM_JOB_ID notebook execution exit=$EXEC_CODE; the partially executed notebook is $IPYNB" >&2
  "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 || true
  exit 1
fi
if "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && timeout "$EXPORT_PDF_TIMEOUT_S" "$PY/jupyter" nbconvert --to webpdf "$IPYNB" >> "$EXPORT_LOG" 2>&1; then
  echo "closeout export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "closeout FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
REPORTS="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)/reports"
# an executed notebook is not a passed run: the acceptance record decides
GREEN="$("$PY/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["green"])' "$REPORTS/acceptance.json" 2>/dev/null || echo missing)"
if [ "$GREEN" = "True" ]; then
  echo "closeout PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=green reports=$REPORTS"
else
  echo "closeout NOT GREEN job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$REPORTS" >&2
  exit 1
fi
