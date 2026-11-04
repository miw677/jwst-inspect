"""Train, resume, inspect and evaluate the PPO viewpoint chooser (G3-07) on the survey surrogate.

    python -m launchers.run_nbv_chooser train --root <run root> --seed 0 --track oracle --start cloned
    python -m launchers.run_nbv_chooser train --root <run root>            # resume an existing root
    python -m launchers.run_nbv_chooser status --root <run root>
    python -m launchers.run_nbv_chooser evaluate --checkpoint <run root>/checkpoints/best.pt --episodes 1000
    python -m launchers.run_nbv_chooser exploit --checkpoint <...>.pt        # reward-exploitation probes
    python -m launchers.run_nbv_chooser export --checkpoint <...>.pt --out <bundle dir>   # flight bundle

Runs on the CPU lane (sbatch/train_nbv_chooser.sbatch); nothing here imports Isaac.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


def _train(args):
    from autonomous.nbv_chooser.ppo import ChooserRun, TrainingConfig

    root = Path(args.root)
    config = None
    if not (root / "config.json").exists():
        overrides = json.loads(args.config) if args.config else {}
        config = TrainingConfig(seed=args.seed, track=args.track, start=args.start, iterations=args.iterations,
                                threads=args.threads, **overrides)
    run = ChooserRun(root, config)
    state = run.train(stop_after=args.stop_after)
    print(json.dumps({"root": str(root), "state": state, "iteration": run.iteration,
                      "transitions": run.transitions}))
    return 0 if state in ("completed", "running") else 3


def _status(args):
    root = Path(args.root)
    out = {"root": str(root)}
    for name in ("heartbeat.json", "state.json", "greedy_validation.json"):
        path = root / name
        if path.exists():
            out[name.removesuffix(".json")] = json.loads(path.read_text())
    validation = root / "validation.jsonl"
    if validation.exists():
        out["last_validation"] = json.loads(validation.read_text().splitlines()[-1])
    print(json.dumps(out, indent=1))
    return 0


def _load(checkpoint):
    from autonomous.nbv_chooser.policy import ChooserPolicy
    from autonomous.nbv_chooser.ppo import TrainingConfig

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = TrainingConfig(**payload["config"])
    policy = ChooserPolicy(tuple(payload["policy_config"]["hidden"]))
    policy.load_state_dict(payload["model"])
    policy.eval()
    return payload, config, policy


def _evaluate(args):
    from autonomous.nbv_chooser.ppo import make_surrogate, mission_geometry, rollout, summarize
    from autonomous.nbv_chooser.surrogate import SurveyTiming

    payload, config, policy = _load(args.checkpoint)
    if args.track:
        config.track = args.track
    geometry = mission_geometry()
    timing = SurveyTiming(**{k: tuple(v) if isinstance(v, list) else v for k, v in config.timing.items()})
    result = {"checkpoint": str(args.checkpoint), "track": config.track, "seed": args.seed}
    for chooser in ("greedy", "policy_greedy_argmax"):
        env = make_surrogate(config, geometry, args.episodes, seed=args.seed)
        _, episodes = rollout(env, chooser, policy=policy, keep=False)
        result[chooser] = summarize(episodes, timing)
        result[chooser + "_per_episode"] = {k: v.tolist() for k, v in episodes.items() if torch.is_tensor(v)}
    _write(args.out, result)
    return 0


def _exploit(args):
    from autonomous.nbv_chooser.exploit import probes

    payload, config, policy = _load(args.checkpoint)
    _write(args.out, probes(config, policy, episodes=args.episodes, seed=args.seed))
    return 0


def _export(args):
    from autonomous.nbv_chooser.planner import export_bundle

    print(json.dumps(export_bundle(args.checkpoint, args.out), indent=1))
    return 0


def _write(out, result):
    text = json.dumps(result, indent=1, default=float)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n", encoding="utf-8")
        summary = {k: v for k, v in result.items() if not k.endswith("_per_episode")}
        print(json.dumps(summary, indent=1, default=float))
    else:
        print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description="PPO viewpoint chooser (G3-07)")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--root", required=True)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--track", choices=("oracle", "estimated"), default="oracle")
    train.add_argument("--start", choices=("cloned", "random"), default="cloned")
    train.add_argument("--iterations", type=int, default=300)
    train.add_argument("--threads", type=int, default=4)
    train.add_argument("--config", default="", help="JSON overrides of TrainingConfig fields for a new root")
    train.add_argument("--stop-after", type=int, default=None, help="stop after this many updates (drills)")
    status = sub.add_parser("status")
    status.add_argument("--root", required=True)
    for name in ("evaluate", "exploit"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--episodes", type=int, default=512)
        p.add_argument("--seed", type=int, default=910_000)
        p.add_argument("--out", default="")
        if name == "evaluate":
            p.add_argument("--track", choices=("oracle", "estimated"), default="")
    export = sub.add_parser("export")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return {"train": _train, "status": _status, "evaluate": _evaluate, "exploit": _exploit,
            "export": _export}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
