"""Start the Dashboard HTTP API locally or inside its verified workstation session."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Direct file execution needs the same package root as python -m launchers.run_dashboard.
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from interface.dashboard.dashboard_web import run_server
from interface.dashboard.dashboard_workstation import open_api_session
from interface.task_storage import default_output_root


def main():
    """Start HTTP with local options or keep the workstation session lock for the entire server lifetime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8088, help="HTTP port; 0 asks the OS for a free port")
    parser.add_argument("--out-dir", default=default_output_root())
    parser.add_argument("--serve", metavar="SESSION_JSON", help="Use the submitted workstation CPU API session")
    args = parser.parse_args()

    if args.serve:
        try:
            with open_api_session(args.serve) as server_settings:
                run_server(**server_settings)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"Dashboard: {exc}", file=sys.stderr, flush=True)
            return 1
        return 0

    # Starting the API does not start a flight; its controls submit an owned GPU Slurm job.
    run_server(args.out_dir, port=args.port)


if __name__ == "__main__":
    sys.exit(main())
