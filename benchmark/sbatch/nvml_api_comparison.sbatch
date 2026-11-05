#!/bin/bash
#SBATCH --no-requeue
set -uo pipefail
: "${G2_OPERATING_REPO:?Set the personal clone}"
: "${G2_API_NOTEBOOK:?Set the comparison notebook}"
: "${G2_API_NATIVE_DONE:?Set the native completion marker}"
: "${G2_OPERATING_NOTEBOOK_PYTHON:?Set the pinned interpreter}"
"$G2_OPERATING_NOTEBOOK_PYTHON" -B "$G2_OPERATING_REPO/benchmark/src/temporal/execute_quality_notebook.py" "$G2_API_NOTEBOOK" > "${G2_API_NOTEBOOK%.ipynb}.log" 2>&1 &
comparison_pid=$!
bash "$G2_OPERATING_REPO/benchmark/sbatch/operating_profile.sbatch"
native_status=$?
printf '{"returncode":%s}\n' "$native_status" > "$G2_API_NATIVE_DONE.tmp"
mv "$G2_API_NATIVE_DONE.tmp" "$G2_API_NATIVE_DONE"
wait "$comparison_pid"
comparison_status=$?
printf 'API comparison native_status=%s comparison_status=%s\n' "$native_status" "$comparison_status"
if [ "$native_status" -ne 0 ]; then exit "$native_status"; fi
exit "$comparison_status"
