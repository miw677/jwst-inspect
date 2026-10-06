"""E.3: compare a recorded PhysX flight with the RK4 reference replaying the same applied thrust.

Reads a run directory (or its metrics/ folder) and prints the drift result as JSON; --out also saves it.

  python -m launchers.run_drift_check --run <run-dir> --out <file.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.evaluation.drift_check import DEFAULT_DRIFT_LIMIT_M, DEFAULT_MIN_PATH_M, drift_check  # noqa: E402


def main(argv=None) -> int:
    """Run the comparison; exit 0 when the target class is met, 1 when it is not, 2 on bad input."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Run directory or its metrics/ folder.")
    parser.add_argument("--episode", type=int, default=None, help="Episode id (default: the first episode).")
    parser.add_argument("--drift-limit-m", type=float, default=DEFAULT_DRIFT_LIMIT_M)
    parser.add_argument("--min-path-m", type=float, default=DEFAULT_MIN_PATH_M)
    parser.add_argument("--out", default="", help="Optional JSON file for the result.")
    args = parser.parse_args(argv)
    try:
        result = drift_check(args.run, episode_id=args.episode, drift_limit_m=args.drift_limit_m,
                             min_path_m=args.min_path_m)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f"run_drift_check: error: {error}\n")
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if result["target_class_met"] else 1


if __name__ == "__main__":
    sys.exit(main())
