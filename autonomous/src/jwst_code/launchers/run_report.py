"""Write a safety report for recorded BC/PPO runs, with the R2P gap when both conditions are given.

Runs on CPU from saved results only; it never starts Isaac, Slurm or a policy. Examples:

  python -m launchers.run_report --run bc rasterized <run-dir> --out reports/bc_raster
  python -m launchers.run_report --run ppo rasterized <run-a> --run ppo path_traced <run-b> --out reports/ppo_r2p
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.evaluation.run_report import CONDITIONS, POLICIES, RunSpec, write_report  # noqa: E402


def main(argv=None) -> int:
    """Parse --run POLICY CONDITION PATH triples, write the report and print where it went."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run", nargs=3, action="append", required=True, metavar=("POLICY", "CONDITION", "PATH"),
        help=f"POLICY in {POLICIES} (scripted = coverage-floor reference), CONDITION in {CONDITIONS}, "
             "PATH = run directory or its metrics/ folder. Repeat for each run.",
    )
    parser.add_argument("--out", required=True, help="New or existing directory for the report files.")
    args = parser.parse_args(argv)
    try:
        specs = [RunSpec(policy, condition, Path(path)) for policy, condition, path in args.run]
        paths = write_report(specs, args.out)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"run_report: error: {error}\n")
    for name, path in paths.items():
        print(f"{name:15s} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
