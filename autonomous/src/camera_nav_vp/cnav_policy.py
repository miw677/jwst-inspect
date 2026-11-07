"""Train and evaluate the viewpoint policy on Christian's task (cnav_env.CnavEpisodes) with our own trainers.

The same commands as autonomous.viewpoint_policy.learn (bc, ppo, evaluate, expert), the same seeds, sizes and
checkpoint format; only the episodes are his: his 192 views, his time model and return rule, his geometric coverage
as the reward. Result rows carry his four components, targets met and the mission time (cnav_env.cnav_episode_results,
which replaces learn.episode_results for these episodes).

FEATURES is an npz with features__<model>__<variant> arrays (192, 24): our segmenters' features (atlas.mask_features)
of each of his views' images, in his atlas's view order; "truth" models built from the render labels themselves give
the perfect-segmentation reference.

CLI (PYTHONPATH: a checkout's autonomous/src/jwst_code with the viewpoint policy, and this folder):
    python cnav_policy.py bc --atlas-dir A --features F --model M --variants raster --out RUN
    python cnav_policy.py ppo --atlas-dir A --features F --model M --variants raster --init RUN/bc.pt --out RUN
    python cnav_policy.py evaluate --atlas-dir A --features F --model M --variants pt --policy RUN/ppo.pt --out E.csv
    python cnav_policy.py expert --atlas-dir A --features F --model M --out E.csv
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.viewpoint_policy import learn
from autonomous.viewpoint_policy.policy import PolicyEnsemble, SetPolicy
from cnav_env import CnavEpisodes, cnav_atlas, cnav_episode_results, cnav_settings, load_features
from cnav_task import Task

learn.episode_results = cnav_episode_results          # rollout() and evaluate() report his task's rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("bc", "ppo", "evaluate", "expert"))
    parser.add_argument("--atlas-dir", type=Path, required=True, help="his atlas folder (atlas.npz, config.json)")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--variants", nargs="+", default=["raster"])
    parser.add_argument("--max-time-s", type=float, help="mission time (default his config's max_time_s)")
    parser.add_argument("--kernel-deg", type=float, default=20.0)
    parser.add_argument("--no-rotation", action="store_true")
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--init", type=Path)
    parser.add_argument("--policy", type=Path, nargs="+")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--bc-iterations", type=int, default=learn.BC_DEFAULTS["iterations"])
    parser.add_argument("--bc-episodes", type=int, default=learn.BC_DEFAULTS["episodes"])
    parser.add_argument("--bc-epochs", type=int, default=learn.BC_DEFAULTS["epochs"])
    parser.add_argument("--ppo-updates", type=int, default=learn.PPO_DEFAULTS["updates"])
    parser.add_argument("--ppo-episodes", type=int, default=learn.PPO_DEFAULTS["episodes"])
    parser.add_argument("--ppo-batch", type=int, default=learn.PPO_DEFAULTS["batch"])
    parser.add_argument("--critic-warmup", type=int, default=learn.PPO_DEFAULTS["critic_warmup"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    task = Task(args.atlas_dir)
    atlas = cnav_atlas(task, load_features(args.features))
    settings = cnav_settings(task, args.max_time_s, kernel_deg=args.kernel_deg, rotate=not args.no_rotation,
                             variants=tuple(args.variants), blind=args.blind)
    env = CnavEpisodes(task, atlas, args.model, settings, args.device)
    started = time.perf_counter()
    meta = {"task": str(args.atlas_dir), "features": str(args.features), "model": args.model,
            "settings": asdict(settings), "seed": args.seed, "device": args.device,
            "units": "travel_budget_m is the mission time in s, view_cost_m the per-view settle and dwell in s"}
    if args.command in ("bc", "ppo"):
        args.out.mkdir(parents=True, exist_ok=True)
        if args.command == "bc":
            sizes = {"iterations": args.bc_iterations, "episodes": args.bc_episodes, "epochs": args.bc_epochs}
            policy, history = learn.train_bc(env, seed=args.seed, chunk=args.chunk, **sizes)
        else:
            blob = torch.load(args.init, map_location=args.device, weights_only=False)
            policy = SetPolicy.from_checkpoint(blob).to(args.device)
            sizes = {"updates": args.ppo_updates, "episodes": args.ppo_episodes, "critic_warmup": args.critic_warmup,
                     "batch": args.ppo_batch}
            policy, history = learn.train_ppo(env, policy, seed=args.seed, chunk=args.chunk, **sizes)
        meta.update(command=args.command, init=str(args.init) if args.init else None, sizes=sizes,
                    seconds=round(time.perf_counter() - started, 1), history=history)
        buffer = io.BytesIO()
        torch.save(policy.checkpoint(**meta), buffer)
        learn._atomic_bytes(args.out / f"{args.command}.pt", buffer.getvalue())
        atomic_json(args.out / f"{args.command}.json", meta, nonfinite="error")
        return 0
    policy = None
    if args.command == "evaluate":
        if not args.policy:
            parser.error("evaluate needs --policy")
        members = [SetPolicy.from_checkpoint(torch.load(p, map_location=args.device, weights_only=False))
                   .to(args.device).eval() for p in args.policy]
        policy = members[0] if len(members) == 1 else PolicyEnsemble(members)
    results = learn.evaluate(env, policy, args.episodes, expert=args.command == "expert", chunk=args.chunk)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    learn._atomic_bytes(args.out, stream.getvalue().encode("utf-8"))
    summary = {key: float(np.mean([r[key] for r in results])) for key in results[0]
               if key not in ("seed", "poses")}
    print(json.dumps({"episodes": len(results), "mean": summary, "policy": [str(p) for p in args.policy or []],
                      "command": args.command, "model": args.model, "variants": args.variants}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
