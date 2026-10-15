"""Full R2P evaluation as a resumable campaign of harness attempts, one per matrix cell (J.2).

    python -m launchers.run_r2p_campaign init --root R --config cells.json      # CPU, no job
    python -m launchers.run_r2p_campaign init --root R --plan plan.json [--episodes-per-pair N]   # from an I.2 plan
    sbatch -p long --gres=shard:6 --comment="$(jwst-gpu-plan comment plan.json)" ../../sbatch/r2p_campaign_long.sbatch R
    python -m launchers.run_r2p_campaign finalize --root R                        # after the job: receipts
    python -m launchers.run_r2p_campaign status --root R

Guide: autonomous/evaluation/r2p_campaign.py. Resubmitting the same root continues where it stopped. `run` exits 0
whatever the cells did, so the job ends COMPLETED and its cells' receipts can pass; `finalize` and `status` exit 1
when any cell is failed. `finalize` may need repeating once Slurm accounting is final (a deferred cell stays `ran`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from autonomous.evaluation import r2p_campaign as rc

HARNESS_SRC = Path(__file__).resolve().parents[2]          # autonomous/src, which holds r2p_harness/
ALLOWED_ROOTS = ("/data/scratch/", "/data/groups/autonomous/runs/")   # what the harness's plan step accepts


def _runner(stop):
    """Run one harness command with the cell's knobs, appending its output to the cell log."""
    def run(argv, env, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            stop["child"] = subprocess.Popen(argv, cwd=HARNESS_SRC, env={**os.environ, **env}, text=True,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            output = []
            for line in stop["child"].stdout:
                log.write(line)
                output.append(line)
            code = stop["child"].wait()
        stop["child"] = None
        return code, "".join(output)
    return run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="create a campaign root from a cells JSON or an I.2 sweep plan")
    init.add_argument("--root", required=True, type=Path)
    source = init.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="campaign cells JSON")
    source.add_argument("--plan", type=Path, help="plan.json written by autonomous.evaluation.sweep_plan")
    init.add_argument("--episodes-per-pair", type=int, default=1, help="R2P_EPISODES per harness pair (--plan only)")
    for name in ("run", "finalize", "status"):
        sub.add_parser(name).add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    python = os.environ.get("R2P_PYTHON", "/data/shared/env/IsaacLab/env_isaaclab/bin/python")
    stop = {"requested": False, "child": None}
    try:
        if args.command == "init":
            root = args.root.resolve()
            if not str(root).startswith(ALLOWED_ROOTS):
                print(f"warning: {root} is outside {ALLOWED_ROOTS}; the harness's plan step refuses such roots, so every "
                      "cell would burn its tries at once", flush=True)
            if args.plan:
                config = rc.cells_from_plan(json.loads(args.plan.read_text(encoding="utf-8")),
                                            episodes_per_pair=args.episodes_per_pair)
            else:
                config = json.loads(args.config.read_text(encoding="utf-8"))
            record = rc.init_campaign(args.root, config)
            print(json.dumps({"root": str(root), "cells": [c["id"] for c in record["cells"]]}, indent=2))
            return 0
        if args.command == "run":
            def request_stop(signum, _frame):
                stop["requested"] = True
                print(f"signal {signum}: stopping after the current cell; the next job resumes it", flush=True)
            for signum in (signal.SIGUSR1, signal.SIGTERM):
                signal.signal(signum, request_stop)
            deadline = os.environ.get("SLURM_JOB_END_TIME")          # Slurm 23.02+: the job's end time (epoch s)
            budget = os.environ.get("R2P_CAMPAIGN_CELL_BUDGET_S")      # optional override of the per-cell reserve
            result = rc.run_cells(args.root, _runner(stop), HARNESS_SRC, python=python,
                                  should_stop=lambda: stop["requested"], log=lambda s: print(s, flush=True),
                                  deadline_unix=float(deadline) if deadline else None,
                                  budget_s=float(budget) if budget else None)
            print(json.dumps(result, indent=2))
            return 0      # the job must end COMPLETED for its cells' receipts; failed cells are in the state files
        elif args.command == "finalize":
            result = rc.finalize(args.root, _runner(stop), python=python, log=lambda s: print(s, flush=True))
        else:
            result = rc.summary(args.root)
        print(json.dumps(result, indent=2))
        return 0 if not result["failed"] else 1
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"R2P campaign: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
