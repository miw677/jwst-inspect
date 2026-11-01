"""Freeze trained chooser runs into one evidence folder: checkpoints, flight bundles, curves and model cards.

For every run root: the training checkpoints that carry model, input normalization, optimizer and every random
stream (best.pt by the predeclared rule, final.pt), the flight bundle exported from best.pt, the per-update and
validation logs, and a model card. Across runs: a seed table per track and start, the cloned-versus-random
comparison at matched PPO transition counts, REPRODUCE.json and MANIFEST.sha256.

    python -m autonomous.nbv_chooser.freeze --out <folder> <run root> [...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from autonomous.nbv_chooser.planner import export_bundle

SELECTION_RULE = ("best.pt: the checkpoint with the lowest mean time to 0.95 coverage on the 512 development "
                  "validation surveys (seed 900000; misses count as 800 s), evaluated every 10 updates; "
                  "final.pt is kept beside it. Gate scenarios (seeds 50-149) are never used in training or selection.")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


PRIVATE = re.compile(r"/(?:data/scratch2?|home)/[A-Za-z0-9_.][A-Za-z0-9_.-]*")


def scrub(text):
    """Replace member-private roots (scratch, home) so a published folder names no private path."""
    return PRIVATE.sub(lambda m: "<member " + ("home>" if m.group(0).startswith("/home") else "scratch>"), text)


def freeze_run(root, out):
    root, out = Path(root), Path(out)
    config = json.loads((root / "config.json").read_text())["config"]
    name = f"{config['track']}-{config['start']}-s{config['seed']}"
    target = out / "runs" / name
    (target / "checkpoints").mkdir(parents=True, exist_ok=True)
    existing = target / "bundle" / "bundle.json"
    if existing.exists() and json.loads(existing.read_text())["training_checkpoint_sha256"] != _sha(
            root / "checkpoints" / "best.pt"):
        raise ValueError(f"{target} was frozen from a different best.pt; freeze into a new folder")
    for file in ("best.pt", "final.pt"):
        shutil.copy2(root / "checkpoints" / file, target / "checkpoints" / file)
    for file in ("config.json", "progress.jsonl", "validation.jsonl", "greedy_validation.json", "state.json",
                 "clone.jsonl", "events.jsonl", "jobs.log"):
        if (root / file).exists():
            (target / file).write_text(scrub((root / file).read_text(encoding="utf-8")), encoding="utf-8")
    # A bundle already flown keeps its bytes (flight manifests record its hash); only a new run is exported.
    bundle = json.loads(existing.read_text()) if existing.exists() else export_bundle(
        target / "checkpoints" / "best.pt", target / "bundle", checkpoint_label=f"runs/{name}/checkpoints/best.pt")
    state = json.loads((root / "state.json").read_text())
    validation = _jsonl(root / "validation.jsonl")
    greedy = json.loads((root / "greedy_validation.json").read_text())
    best = state["best"]
    (target / "MODEL_CARD.md").write_text(_card(name, config, state, best, greedy, bundle, validation), encoding="utf-8")
    return {"name": name, "track": config["track"], "start": config["start"], "seed": config["seed"],
            "state": state["state"], "iterations": state["iteration"], "transitions": state["transitions"],
            "demo_transitions": state["demo_transitions"], "best": best, "greedy_validation": greedy,
            "bundle": f"runs/{name}/bundle/chooser.pt", "bundle_sha256": bundle["bundle_sha256"],
            "curve": [(v["iteration"], v["transitions"], v["mean_time_to_target_s"], v["mean_final_coverage"])
                      for v in validation]}


def _card(name, config, state, best, greedy, bundle, validation):
    est = config["estimated"] if config["track"] == "estimated" else None
    lines = [
        f"# Model card: PPO viewpoint chooser `{name}` (G3-07)", "",
        "**What it does.** At each Total NBV re-plan it chooses the next viewpoint among the 256 Fibonacci "
        "candidates the Scripted planner scores. Scripted flies every metre: approach, shell cruise, attitude, "
        "keep-out recovery, abort, retreat and return. Replanning triggers are NBVPlanner's (arrival within 5 deg, "
        "or a goal with no uncovered patches). The candidate set and eligibility mask are the Scripted planner's.", "",
        "**Inputs.** For each candidate: endpoint gain, gain swept along the great-circle path, travel angle, travel "
        "time against the time left, alignment with the current direction and with the uncovered centroid. As "
        "context: coverage, travel left and uncovered mass (`features.py`, `nbv-chooser-features-v1`). No images.",
        f"- Track **{config['track']}**: " + (
            "truth direction and the environment's coverage map (oracle state)." if est is None else
            f"a declared position estimate (bias {est['bias_std_m']} m, noise {est['noise_std_m']} m per axis, "
            f"delay {est['delay_s']} s) and the chooser's own coverage belief built from it. The chooser never reads "
            "the truth direction or the truth map. The flight controller remains truth-state Scripted (the runtime "
            "has no estimated-state source yet)."), "",
        "**Architecture.** A shared MLP (64-64, tanh) scores each candidate from its features and the context. "
        "There is a masked softmax over eligible candidates, and the critic is an MLP over the context and pooled "
        "features. Inputs are normalized with running means and variances, which are saved in the checkpoint.", "",
        f"**Training.** Semi-Markov PPO on the decision-level survey surrogate calibrated to the runtime "
        f"(`surrogate.py`, `calibration.py`): seed {config['seed']}, {config['start']} start "
        f"({'behaviour cloning of the Scripted choice first' if config['start'] == 'cloned' else 'random initialisation'}), "
        f"{state['iteration']} updates, {state['transitions']:,} PPO decisions"
        + (f" plus {state['demo_transitions']:,} demonstration decisions" if state['demo_transitions'] else "")
        + f", {config['num_envs']} surveys per update. lr {config['learning_rate']}, clip {config['clip']}, "
        f"entropy {config['entropy_coef']}, GAE lambda {config['gae_lambda']}, discount "
        f"{config['rewards']['discount_per_s']} per second.",
        "Reward terms, each logged per update in `progress.jsonl`: coverage x10 per unit of truth coverage gained, "
        "and +2 once at 0.95 coverage.", "",
        f"**Selection rule (predeclared).** {SELECTION_RULE}", "",
        f"**Validation (development surveys, surrogate).** Best at update {best['iteration']}: mean time to 0.95 "
        f"{best['mean_time_to_target_s']:.1f} s vs Scripted rule {greedy['mean_time_to_target_s']:.1f} s; mean final "
        f"coverage {best['mean_final_coverage']:.4f} vs {greedy['mean_final_coverage']:.4f}; reached 0.95 on "
        f"{best['reached_target_fraction']:.1%}; {best['mean_decisions']:.1f} decisions per survey "
        f"(Scripted {greedy['mean_decisions']:.1f}).", "",
        "**Files.**",
        "- `checkpoints/best.pt` and `final.pt`: training checkpoints with model, normalization, optimizer and all RNG states.",
        f"- `bundle/chooser.pt`: the flight bundle, sha256 `{bundle['bundle_sha256']}`. Fly it with "
        "`--controller ppo_nbv --checkpoint <bundle>`.", "",
        "**Limits.**",
        "- The gate's coverage is the team's directional proxy (256 patches, 40 deg cone), not image-qualified "
        "useful coverage.",
        "- The surrogate abstracts the rigid body: Scripted greedy matches the runtime goal sequence 11/11 on "
        "jwst-050, and time to 0.95 within 1.4 %.",
        "- Trained for the gate envelope only: 800 s surveys, 0.5 m/s cruise, 25-27.4 m stand-off; "
        "`exploit.py` reports robustness outside it.",
        "- The estimated-state track uses a declared stand-in, not a perception estimate.", "",
        "**Gate evidence.** See the gate summaries in the freeze folder.",
    ]
    return "\n".join(lines) + "\n"


def compare_starts(runs):
    """Mean validation time to 0.95 per track and start at matched PPO transition counts (interpolated)."""
    out = {}
    for track in sorted({r["track"] for r in runs}):
        table = {}
        for start in ("cloned", "random"):
            group = [r for r in runs if r["track"] == track and r["start"] == start]
            if group:
                table[start] = group
        if len(table) < 2:
            continue
        horizon = min(max(t for _, t, _, _ in r["curve"]) for g in table.values() for r in g)
        grid = [horizon * k / 10 for k in range(1, 11)]
        rows = []
        for budget in grid:
            row = {"ppo_transitions": int(budget)}
            for start, group in table.items():
                vals = [_interp(r["curve"], budget) for r in group]
                row[start] = {"mean_time_to_0.95_s": sum(vals) / len(vals), "seeds": len(vals),
                              "per_seed": [round(v, 1) for v in vals],
                              "demo_transitions_per_seed": group[0]["demo_transitions"]}
            rows.append(row)
        out[track] = rows
    return out


def _interp(curve, budget):
    points = sorted((t, y) for _, t, y, _ in curve)
    previous = points[0]
    for t, y in points:
        if t >= budget:
            if t == previous[0]:
                return y
            w = (budget - previous[0]) / (t - previous[0])
            return previous[1] + w * (y - previous[1])
        previous = (t, y)
    return points[-1][1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--repository", default="git@gitlab.com:nvidia-harvard/jwst_inspect-autonomous.git")
    parser.add_argument("--slurm-jobs", default="", help="comma-separated training/gate job ids for the record")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [freeze_run(root, out) for root in args.roots]
    summary = {"schema": "nbv-chooser-freeze-v1", "selection_rule": SELECTION_RULE, "runs": runs,
               "cloned_vs_random_at_matched_transitions": compare_starts(runs)}
    (out / "training_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    jobs = [j for j in args.slurm_jobs.split(",") if j]
    reproduce = {
        # The asset gate's record (jwst-asset-publish): repository, commit, entry point, environment, run record.
        "schema": "jwst-asset-reproduce-v1", "repository": args.repository, "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(_git("status", "--porcelain")),
        "entry_point": ("cd autonomous/src/jwst_code && sbatch -c 14 --mem=24G "
                        "sbatch/train_nbv_chooser_matrix.sbatch <matrix>, one line per run: <root> --seed S "
                        "--track oracle|estimated --start cloned|random --iterations 300 --config "
                        "{\"validation_episodes\":512[,\"num_envs\":128 on the estimated track]}; then "
                        "python -m autonomous.nbv_chooser.freeze --out <folder> <run roots>"),
        "environment": "/data/shared/env/IsaacLab/env_isaaclab (python -B, from autonomous/src/jwst_code)",
        "run_record": f"slurm:{jobs[0]}" if jobs else "",
        "slurm_jobs": jobs,
        "inputs": [],
        "gate": ("GATE_ROOT=<dir> SCENE=jwst|simple LABEL=<track> BUNDLES=<s0>:<s1>:<s2>:<s3>:<s4> "
                 "sbatch sbatch/gate_nbv_chooser_driver.sh; then python -m autonomous.nbv_chooser.gate_report "
                 "--gate <dir> --scene <scene> --label <track>"),
        "drill": "bash sbatch/drill_nbv_chooser.sh <dir>",
        "probes": "python -m launchers.run_nbv_chooser exploit --checkpoint <run>/checkpoints/best.pt --out <json>",
        "runs": {r["name"]: {"bundle_sha256": r["bundle_sha256"], "seed": r["seed"]} for r in runs},
    }
    (out / "REPRODUCE.json").write_text(json.dumps(reproduce, indent=1) + "\n", encoding="utf-8")
    manifest = [f"{_sha(p)}  {p.relative_to(out)}" for p in sorted(out.rglob("*"))
                if p.is_file() and p.name != "MANIFEST.sha256"]
    (out / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(runs), "out": str(out)}, indent=1))


if __name__ == "__main__":
    main()
