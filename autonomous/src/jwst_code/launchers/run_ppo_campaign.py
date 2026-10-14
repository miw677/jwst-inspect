"""Long PPO training as resumable segments: create a campaign, run it inside a GPU job, report it, export curves.

    python -m launchers.run_ppo_campaign init --root R --total-iterations 4000 --segment-iterations 400 [training flags]
    sbatch -p long --gres=shard:N --comment="$(jwst-gpu-plan comment plan.json)" sbatch/train_ppo_long.sbatch R
    python -m launchers.run_ppo_campaign status --root R
    python -m launchers.run_ppo_campaign curves --root R --out R/curves.csv

`run` (called by the sbatch) starts one trainer process per segment through `launchers.run_ppo_training --worker`.
A requeued or resubmitted job resumes from the newest durable checkpoint. Guide: autonomous/ppo/campaign.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.ppo.campaign import (
    CampaignSettings, completed_iterations, export_curves, init_campaign, latest_checkpoint, load_campaign,
    run_campaign,
)
from launchers.run_ppo_training import prepare_request


def _init(args) -> int:
    """Validate the training request exactly as a single run would, then write campaign.json."""
    training_args = argparse.Namespace(
        mode="train", config=args.config, run_config=args.run_config, scene=args.scene, checkpoint=None,
        iterations=None, num_envs=args.num_envs, steps_per_env=args.steps_per_env, save_interval=args.save_interval,
        seed=args.seed, learning_rate=args.learning_rate, interrupt_iteration=None, resume_iterations=None,
        gpu_slices=args.gpu_slices, gpu_time_limit=60,
    )
    request = prepare_request(training_args)["training"]
    settings = CampaignSettings(args.total_iterations, args.segment_iterations, args.retain_last,
                                args.max_failed_segments)
    record = init_campaign(Path(args.root), request, settings)
    print(json.dumps({"root": str(Path(args.root).resolve()), **record["settings"],
                      "seed": request["seed"], "gpu_slices": request["run_config"]["gpu_slices"]}, indent=2))
    return 0


def _run(args) -> int:
    """Inside a GPU allocation: run segments until done; SIGUSR1/SIGTERM end the loop for a requeue."""
    root = Path(args.root).resolve()
    stop = {"requested": False, "child": None}

    def request_stop(signum, _frame):
        stop["requested"] = True
        print(f"signal {signum}: stopping after the current segment's last checkpoint", flush=True)
        child = stop["child"]
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)

    for signum in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(signum, request_stop)

    def worker(directory: Path, training: dict) -> int:
        payload = {"mode": "train", "training": training, "recovery": {}}
        atomic_json(directory / "worker_request.json", payload)
        command = [sys.executable, "-u", "-B", "-m", "launchers.run_ppo_training", "--worker",
                   str(directory / "worker_request.json"), "--output", str(directory)]
        with (directory / "worker.log").open("a", encoding="utf-8") as log:
            stop["child"] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=Path.cwd())
            code = stop["child"].wait()
        stop["child"] = None
        return code

    state = run_campaign(root, worker, should_stop=lambda: stop["requested"],
                         log=lambda line: print(line, flush=True))
    return {"completed": 0, "stopped": 0}.get(state["state"], 1)


def _status(args) -> int:
    request, settings = load_campaign(Path(args.root))
    print(json.dumps({
        "completed_iterations": completed_iterations(Path(args.root)), "total_iterations": settings.total_iterations,
        "latest_checkpoint": latest_checkpoint(Path(args.root)), "seed": request["seed"],
        "heartbeat": read_json(Path(args.root) / "heartbeat.json"),
    }, indent=2))
    return 0


def _curves(args) -> int:
    rows = export_curves(Path(args.root), Path(args.out))
    print(f"{rows} curve rows written to {args.out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="create a campaign root (CPU, no job)")
    init.add_argument("--root", required=True)
    init.add_argument("--total-iterations", type=int, required=True, help="learner updates of the whole campaign")
    init.add_argument("--segment-iterations", type=int, required=True, help="updates per trainer process")
    init.add_argument("--retain-last", type=int, default=int(os.environ.get("PPO_RETAIN_LAST", "0")),
                      help="periodic checkpoints kept besides each segment's final one; 0 keeps all")
    init.add_argument("--max-failed-segments", type=int, default=2)
    for flag in ("--config", "--run-config"):
        init.add_argument(flag)
    init.add_argument("--scene", choices=("simple", "jwst", "roman", "solar"))
    for flag in ("--num-envs", "--steps-per-env", "--save-interval", "--seed"):
        init.add_argument(flag, type=int)
    init.add_argument("--learning-rate", type=float)
    init.add_argument("--gpu-slices", type=int, default=4, help="must equal the --gres=shard:N of the job")
    run = sub.add_parser("run", help="run segments inside the GPU allocation (called by the sbatch)")
    run.add_argument("--root", required=True)
    status = sub.add_parser("status", help="print progress and the newest durable checkpoint")
    status.add_argument("--root", required=True)
    curves = sub.add_parser("curves", help="export every segment's training curves to one CSV")
    curves.add_argument("--root", required=True)
    curves.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        return {"init": _init, "run": _run, "status": _status, "curves": _curves}[args.command](args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"PPO campaign: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
