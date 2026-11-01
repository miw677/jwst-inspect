"""The domain-randomization study of viewpoint policies: per arm, perception seed and policy seed, BC then PPO, and
every policy evaluated on the same evaluation episodes under each rendering condition; a blind (state-only) control
per policy seed and the expert reference. analysis.py turns the results into gaps and effects.

Arms (the perception model that turns images into features, and the images the policy trains on):
    none        <base>_s<s>  nominal Raster          no domain randomization
    full        <dr>_s<s>    randomized images       randomized perception and randomized policy training
    perception  <dr>_s<s>    nominal Raster          randomized perception only
    policy      <base>_s<s>  randomized images       randomized policy training only
    strong      <strong>_s<s> randomized images      strong, non-realistic randomized perception (--aug strong)
    blind       <base>_s<s0> nominal Raster, blank   every image feature zero (one run per policy seed)
Conditions (evaluation images): "raster" (nominal Raster), "rt" (RTX real time, the R2P harness's rasterized arm) and
"pt" (path traced). A run is named <arm>/s<s>_p<p> (blind/p<p>); runs with the same name in two arms share the
perception seed, the training episodes and the initial weights, and every policy plays the same evaluation episodes.

Resumable: learn.py publishes each file whole, a step is skipped when its files exist, so a restart redoes no
finished step; progress.json is rewritten around every step (the heartbeat). A run's steps are sequential; runs go
in parallel (--workers).

    python -m autonomous.viewpoint_policy.study ATLAS OUT [--arms ...] [--perception-seeds 50 51 52]
        [--policy-seeds 0 1 2 3 4] [--workers 3] [--episodes 1000] [--device cuda] [--dry-run] [--learn-args ...]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from autonomous.evaluation.artifact_io import atomic_json

ARMS = ("none", "full", "perception", "policy", "strong", "blind")
CONDITIONS = ("raster", "rt", "pt")
STAGES = ("bc", "ppo")
DR_VARIANTS = tuple(f"dr{k}" for k in range(5))


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--perception-seeds", nargs="+", type=int, default=[50, 51, 52])
    parser.add_argument("--policy-seeds", nargs="+", type=int,
                        default=list(range(int(os.environ.get("POLICY_SEEDS", "5")))))
    parser.add_argument("--base-prefix", default="base", help="perception models trained without randomization")
    parser.add_argument("--dr-prefix", default="dr", help="perception models trained with randomization")
    parser.add_argument("--strong-prefix", default="strong", help="perception models trained with --aug strong")
    parser.add_argument("--nominal-variants", nargs="+", default=["raster"])
    parser.add_argument("--dr-variants", nargs="+", default=list(DR_VARIANTS))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--episodes", type=int, default=int(os.environ.get("R2P_EVAL_EPISODES", "1000")))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="print the steps and stop")
    parser.add_argument("--learn-args", nargs=argparse.REMAINDER, default=[],
                        help="further learn.py arguments for every step, last on the command line")
    return parser.parse_args(argv)


def plan(args) -> list[dict]:
    """Every run as {"name", "steps"}; a step is (its output files, learn.py arguments)."""
    arms = {"none": (args.base_prefix, args.nominal_variants), "full": (args.dr_prefix, args.dr_variants),
            "perception": (args.dr_prefix, args.nominal_variants), "policy": (args.base_prefix, args.dr_variants),
            "strong": (args.strong_prefix, args.dr_variants)}
    runs = []

    def run(name, model, variants, seed, blind):
        folder = args.out / "runs" / name
        common = ["--atlas", str(args.atlas), "--model", model, "--device", args.device,
                  *(["--blind"] if blind else [])]
        steps = [([folder / "bc.pt", folder / "bc.json"],
                  ["bc", *common, "--variants", *variants, "--seed", str(seed), "--out", str(folder)]),
                 ([folder / "ppo.pt", folder / "ppo.json"],
                  ["ppo", *common, "--variants", *variants, "--seed", str(seed), "--init", str(folder / "bc.pt"),
                   "--out", str(folder)])]
        for stage in STAGES:
            for condition in args.conditions:
                out = args.out / "evals" / name / f"{stage}_{condition}.csv"
                steps.append(([out], ["evaluate", *common, "--variants", condition, "--policy",
                                      str(folder / f"{stage}.pt"), "--episodes", str(args.episodes),
                                      "--out", str(out)]))
        runs.append({"name": name, "steps": steps})

    for arm in args.arms:
        if arm == "blind":
            for p in args.policy_seeds:
                run(f"blind/p{p}", f"{args.base_prefix}_s{args.perception_seeds[0]}", args.nominal_variants, p, True)
            continue
        prefix, variants = arms[arm]
        for s in args.perception_seeds:
            for p in args.policy_seeds:
                run(f"{arm}/s{s}_p{p}", f"{prefix}_s{s}", variants, p, False)
    expert = args.out / "evals" / "expert.csv"
    runs.append({"name": "expert", "steps": [([expert], [
        "expert", "--atlas", str(args.atlas), "--model", f"{args.base_prefix}_s{args.perception_seeds[0]}",
        "--variants", args.nominal_variants[0], "--episodes", str(args.episodes), "--device", args.device,
        "--out", str(expert)])]})
    return runs


def subprocess_runner(python: str):
    """Run one learn.py step in its own Python process, output to the run's log; returns the exit code."""
    def run(command, log) -> int:
        return subprocess.run([python, "-u", "-B", "-m", "autonomous.viewpoint_policy.learn", *command],
                              stdout=log, stderr=subprocess.STDOUT).returncode
    return run


def main(argv=None, runner=None) -> int:
    """runner(command, log) -> exit code runs one learn.py step; the default starts a Python process per step."""
    args = parse(argv)
    runner = runner or subprocess_runner(args.python)
    runs = plan(args)
    total = sum(len(run["steps"]) for run in runs)
    if args.dry_run:
        for run in runs:
            for outputs, command in run["steps"]:
                done = "done" if all(path.is_file() for path in outputs) else "todo"
                print(f"{done} {run['name']} learn {' '.join(command)}")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    state = {"started": stamp(), "job": os.environ.get("SLURM_JOB_ID"), "total_steps": total, "done_steps": 0,
             "skipped_steps": 0, "failed": [], "running": {},
             "arguments": [str(item) for item in (sys.argv[1:] if argv is None else argv)]}
    lock = threading.Lock()

    def beat():
        with lock:
            atomic_json(args.out / "progress.json", {**state, "updated": stamp()})

    def execute(run):
        log_path = args.out / "logs" / (run["name"].replace("/", "__") + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        for outputs, command in run["steps"]:
            if all(path.is_file() for path in outputs):
                with lock:
                    state["skipped_steps"] += 1
                continue
            with lock:
                state["running"][run["name"]] = command[0]
            beat()
            started = time.perf_counter()
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"== learn {' '.join(command)}\n")
                log.flush()
                code = runner([*command, *args.learn_args], log)
                log.write(f"== exit {code} after {time.perf_counter() - started:.1f} s\n")
            ok = code == 0 and all(path.is_file() for path in outputs)
            with lock:
                state["running"].pop(run["name"], None)
                if ok:
                    state["done_steps"] += 1
                else:
                    state["failed"].append({"run": run["name"], "step": command[0], "exit": code})
            print(f"[study] {run['name']} {command[0]} {'done' if ok else 'FAILED'} in "
                  f"{time.perf_counter() - started:.0f} s ({state['done_steps'] + state['skipped_steps']}/{total})",
                  flush=True)
            beat()
            if not ok:
                return

    beat()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute, runs))
    state["finished"] = stamp()
    beat()
    print(json.dumps({key: state[key] for key in ("total_steps", "done_steps", "skipped_steps", "failed")}),
          flush=True)
    return 1 if state["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
