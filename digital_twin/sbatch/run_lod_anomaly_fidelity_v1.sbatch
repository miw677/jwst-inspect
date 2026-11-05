#!/bin/bash
#SBATCH --job-name=lod-anomaly-fidelity
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail

# Evaluates empirical anomaly mask and visibility preservation on decimated LOD overlays
# (lod_r0500, lod_r0250, lod_r0100) across jwst_anomaly_scenes v2 release scenes.
#
# Usage:
#   cd <repo>/digital_twin
#   ROOT=$(/data/shared/env/miniforge3/envs/jwst-dt/bin/python tools/allocate_attempt.py --study render_fidelity_regression --experiment lod_anomaly_fidelity_v1 | tail -1)
#   # Test run (12 arm renders across 3 roots, sized for a contended GPU):
#   sbatch -p interactive --time=03:00:00 --gres=shard:user:4 --mem=64G -o "$ROOT/slurm-%j.out" --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE=test sbatch/run_lod_anomaly_fidelity_v1.sbatch
#   # Resumed run in same attempt (re-enters unfinished run, reuses MEASURED arms, renders missing):
#   sbatch -p interactive --time=03:00:00 --gres=shard:user:4 --mem=64G -o "$ROOT/slurm-%j.out" --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE=test sbatch/run_lod_anomaly_fidelity_v1.sbatch
#   # Full run (120 arm launches across 30 roots, resumable). DT_RENDER_WORKERS concurrent Kit launches each hold
#   # one shader cache lane; the grant must cover DT_RENDER_WORKERS x DT_REQUIRED_MIB_PER_WORKER, and the worker
#   # count comes from the measured ladder recorded in the plan (render_throughput.json of each ladder attempt):
#   sbatch -p batch --gres=shard:user:N --cpus-per-task=C --mem=M --comment="$(jwst-gpu-plan comment plan.json)" -o "$ROOT/slurm-%j.out" --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE=full,DT_RENDER_WORKERS=W sbatch/run_lod_anomaly_fidelity_v1.sbatch
#   # The administrator runs the same command on the admin card with -p admin --gres=shard:admin:N.
#   # DT_TELEMETRY_INTERVAL_S sets the notebook sampler cadence; render_throughput.json reports the render-phase utilization.

PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_RUN_ID="${DT_RUN_ID:-}"
export DT_NOTEBOOK_STUDY=render_fidelity_regression
export DT_NOTEBOOK_STAGE=lod_anomaly_fidelity_v1

echo "[lod-anomaly-fidelity] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) budget=$(jwst-gpu-budget --mib 2>/dev/null || echo unknown)MiB"
cd "$PKG"
if [[ "${DT_PROBE:-0}" == "1" ]] && command -v jwst-gpu-preflight >/dev/null 2>&1; then
    (
        DT_PROBE_DELAY_S="${DT_PROBE_DELAY_S:-45}"
        sleep "$DT_PROBE_DELAY_S"
        echo "[probe] launching jwst-gpu-preflight probe --seconds ${DT_PROBE_SECONDS:-180} -> $DT_ATTEMPT_ROOT/probe.json"
        if jwst-gpu-preflight probe --seconds "${DT_PROBE_SECONDS:-180}" --out "$DT_ATTEMPT_ROOT/probe.json" > "$DT_ATTEMPT_ROOT/probe.log" 2>&1; then
            echo "[probe] completed successfully (probe.json present=$([[ -f "$DT_ATTEMPT_ROOT/probe.json" ]] && echo yes || echo no))"
        else
            echo "[probe] ERROR: jwst-gpu-preflight probe failed with exit code $?; see $DT_ATTEMPT_ROOT/probe.log" >&2
        fi
    ) &
fi
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
