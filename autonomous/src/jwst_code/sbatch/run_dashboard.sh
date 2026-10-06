#!/usr/bin/env bash
# Laptop entrypoint: stdout is only the ready HTTP port; diagnostics use stderr.
set -euo pipefail
umask 077

# Slurm copies batch scripts to its spool. The submitted worker receives the
# original root from the launcher; an ordinary invocation locates itself.
if [[ "${1:-}" == "--serve" || "${1:-}" == "--stream-worker" ]]; then
    : "${INSPECTION_ROOT:?Missing submitted project root}"
else
    INSPECTION_ROOT="$(dirname -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")")"
fi
export INSPECTION_ROOT
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
export ISAACLAB_ROOT
dashboard_python="${JWST_DASHBOARD_PYTHON:-${ISAACLAB_ROOT}/env_isaaclab/bin/python}"
if [[ ! -x "${dashboard_python}" ]]; then
    echo "Existing Python not found: ${dashboard_python}. Set JWST_DASHBOARD_PYTHON to an installed environment with NumPy." >&2
    exit 66
fi
if [[ -f "${ISAACLAB_ROOT}/env_isaaclab/bin/activate" ]]; then
    source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate" >&2
fi
cd -- "${INSPECTION_ROOT}"
# The worker launcher composes HTTP with the validated session; backend management stays independent.
dashboard_module="interface.dashboard.dashboard_workstation"
if [[ "${1:-}" == "--serve" ]]; then
    dashboard_module="launchers.run_dashboard"
elif [[ "${1:-}" == "--stream-worker" ]]; then
    dashboard_module="interface.workstation_backend"
fi
exec "${dashboard_python}" -u -B -m "${dashboard_module}" "$@"
