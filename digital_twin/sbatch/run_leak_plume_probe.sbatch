#!/bin/bash
#SBATCH --job-name=leak-plume-probe
#SBATCH --partition=batch
#SBATCH --time=01:00:00
set -uo pipefail
# Runs run_leak_plume_v1.sbatch under whole-life device telemetry and exits with the workload's own status.
#   sbatch -p batch --time=<measured unit wall x DT_TIME_HEADROOM_FRAC> --gres=shard:<type>:<n> --comment="$(jwst-gpu-plan comment plan.json)" --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<leak catalog attempt>,DT_LEAK_ORIFICE_MM=<mm> sbatch/run_leak_plume_probe.sbatch
# DT_TIME_HEADROOM_FRAC (documented default 1.5) is applied by the submitter to the plan's expected_wall_s when sizing --time.
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
TEL="$DT_ATTEMPT_ROOT/outputs/telemetry"
SAMPLE_S="${DT_TELEMETRY_SAMPLE_S:-1}"
mkdir -p "$TEL"
echo "[leak-plume-probe] job=$SLURM_JOB_ID gpu=${CUDA_VISIBLE_DEVICES:-none} telemetry=$TEL sample_s=$SAMPLE_S"
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader || true
echo "[leak-plume-probe] co-tenant compute apps at start:"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader || true
squeue -h -t R -o '%i %u %P %b %j' > "$TEL/squeue_start.txt" 2>&1 || true
nvidia-smi pmon -s u -d "$SAMPLE_S" > "$TEL/pmon.txt" 2>&1 &
PMON_PID=$!
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l "$SAMPLE_S" > "$TEL/device.csv" 2>&1 &
DEV_PID=$!
bash "$PKG/sbatch/run_leak_plume_v1.sbatch"
RC=$?
for pid in "$PMON_PID" "$DEV_PID"; do
  kill -0 "$pid" 2>/dev/null && kill "$pid" 2>/dev/null || true
done
wait "$PMON_PID" "$DEV_PID" 2>/dev/null || true
echo "[leak-plume-probe] workload rc=$RC pmon_lines=$(wc -l < "$TEL/pmon.txt") device_lines=$(wc -l < "$TEL/device.csv")"
exit "$RC"
