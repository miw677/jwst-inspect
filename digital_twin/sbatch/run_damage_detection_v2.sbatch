#!/bin/bash
#SBATCH -J dt-damage-detection-v2
#SBATCH -p batch
#SBATCH --gres=shard:user:6
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_damage_detection_%j.log

# G1-23, G1-24, G1-27 damage detection: v2 and v3 on every drawn site of the fault pack's flagship scene at the survey ring and the standoff shell, healthy and damaged, judged by the pack's observability rule.
# One Kit launch per candidate, state and distance (and the vehicle sheet) renders its views as container steps inside this allocation; the notebook reads DT_DD_CAPTURE_WORKERS.
# The time directive is the partition's own requirement, sized from the probe job's per-view render time with wide headroom.
# Submit from the personal clone's digital_twin package after allocating the attempt with tools/allocate_attempt.py, with the measured GPU plan.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
STALL_S="${DT_DD_STALL_WINDOW_S:-1800}"
POLL_S="${DT_STALL_POLL_S:-30}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE=damage_detection_v2
NB="$PKG/notebooks/experiments/inspector_physics/${STAGE}.py"

test -f "$ATTEMPT/attempt.json" || { echo "damage detection refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
test -n "$GPU_UUID" || { echo "damage detection refused: no physical GPU in this allocation" >&2; exit 3; }
eval "$(jwst-gpu-budget --export)" || true
# the notebook reads the same DT_ variable, so the recorded owner count is the one that runs
# the owner count defaults to the experiment layer's DD_CAPTURE_WORKERS, the count the plan measured, so the batch default never overrides it
WORKERS="${DT_DD_CAPTURE_WORKERS:-$("$PY/python" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["knobs"]["DD_CAPTURE_WORKERS"]["value"])' "$PKG/config/experiments/${STAGE}.yaml")}"
export DT_DD_CAPTURE_WORKERS="$WORKERS"
ENTRY_SHA="$(cat "$NB" "$PKG/config/experiments/${STAGE}.yaml" | sha256sum | cut -d' ' -f1)"
# Every parameter that shapes the renders is declared with its source; the owner count is the one the submitted GPU plan measured.
"$PY/python" - "$OUT/reports/sizing_${SLURM_JOB_ID}.json" <<EOF
import json, sys
json.dump({"workload": "rendering", "uuid": "$GPU_UUID", "gres": "shard:user", "identity": {"source_sha256": "$ENTRY_SHA", "stage": "$STAGE", "run_mode": "$MODE"},
  "workers": {"value": int("$WORKERS"), "source": "measured", "evidence": "${DT_DD_WORKERS_EVIDENCE:-the worker ladder of the GPU plan in the job comment}"},
  "resolution": {"value": "2464x2056", "source": "derived", "evidence": "the full inspector sensor (engineering.json camera, DD_RESOLUTION_SCALE)"},
  "samples_per_pixel": {"value": int("${DT_DD_TOTAL_SPP:-128}"), "source": "protocol", "evidence": "DD_TOTAL_SPP, the published validation sample count"},
  "frames_per_process": {"value": "every view of one candidate, state and distance", "source": "protocol", "evidence": "research/studies/inspector_physics/protocols/damage_detection_v2.md"},
  "shards": {"value": int("${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}" or 0), "source": "protocol", "evidence": "slices granted to this job"},
  "memory_budget_mib": {"value": int("${JWST_GPU_MEM_BUDGET_MIB:-0}" or 0), "source": "derived", "evidence": "jwst-gpu-budget inside this allocation"}}, open(sys.argv[1], "w"), indent=2)
EOF

echo "damage detection start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S"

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
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/damage detection stall gpu /'
        echo "damage detection stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "damage detection heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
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
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 || { tail -n 20 "$EXPORT_LOG"; echo "damage detection FAILED job=$SLURM_JOB_ID notebook build" >&2; exit 1; }
# the job's own device memory: every compute process on the card whose cgroup is this job's, summed per sample; the
# device-wide figure carries co-tenants and is not a per-worker VRAM
VRAM_SAMPLE_S="${DT_DD_VRAM_SAMPLE_S:-1}"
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
print(f"damage detection process_vram samples={record['samples']} peak_mib={peak} pids={record['pids']} record={sys.argv[2]}")
EOF
tail -n 8 "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log"
if [ "$EXEC_CODE" -ne 0 ]; then
  echo "damage detection FAILED job=$SLURM_JOB_ID notebook execution exit=$EXEC_CODE; the partially executed notebook is $IPYNB" >&2
  "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 || true
  exit 1
fi
if "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && timeout "$EXPORT_PDF_TIMEOUT_S" "$PY/jupyter" nbconvert --to webpdf "$IPYNB" >> "$EXPORT_LOG" 2>&1; then
  echo "damage detection export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "damage detection FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
REPORTS="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)/reports"
# an executed notebook is not a passed run: the acceptance record decides
GREEN="$("$PY/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["green"])' "$REPORTS/acceptance.json" 2>/dev/null || echo missing)"
if [ "$GREEN" = "True" ]; then
  echo "damage detection PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=green reports=$REPORTS"
else
  echo "damage detection NOT GREEN job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$REPORTS" >&2
  exit 1
fi
