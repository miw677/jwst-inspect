"""Evidence for a frozen chooser folder: learning curves, safety interventions, a compute ledger, an export check.

Reads only what the freeze folder holds (runs/<name>/ logs and bundles, gate/<set>/flights/<scene>-<seed>/
records) plus the matched Scripted reference flights, and writes to <folder>/evidence/:

- curves_<track>.png, curves.csv: validation time to 0.95 and final coverage against PPO decisions, per seed and
  start, beside the Scripted rule on the same development surveys; training reward per survey per update;
- safety.png, safety.csv, safety.json: per flight, the runtime safety layer's interventions (keep-out recoveries,
  hovers, aborts) and violation counters, chooser against the matched Scripted flight of the same seed;
- ledger.csv, ledger.json: per run, updates, PPO and demonstration decisions, training wall time, and the Slurm
  jobs with their CPU-hours shared across the runs each job trained (sacct when available); per gate set, the
  flights and their summed wall time on one shard;
- export_check.json: each flight bundle, loaded in a clean interpreter, re-flies the 512 development validation
  surveys; its actions must equal the training checkpoint's and its summary the recorded one.

    python -m autonomous.nbv_chooser.evidence --freeze <folder> [--reference <root>] [--no-export-check]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

INTERVENTIONS = ("recovery_count", "hover_count", "abort_count", "return_to_inspect_count")
VIOLATIONS = ("keepout_violation_count", "corridor_violation_count", "velocity_violation_count",
              "angular_velocity_violation_count", "outside_range_count", "collision_count")
SUMMARY_KEYS = ("reached_target_fraction", "mean_time_to_target_s", "mean_final_coverage", "mean_decisions")


def _jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _runs(freeze):
    return sorted(p for p in (Path(freeze) / "runs").iterdir() if (p / "config.json").exists())


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# ---- learning curves ---------------------------------------------------------------------------------------
def learning_curves(freeze, out):
    rows, by_track = [], {}
    for run in _runs(freeze):
        config = json.loads((run / "config.json").read_text())["config"]
        greedy = json.loads((run / "greedy_validation.json").read_text())
        progress = {p["iteration"]: p for p in _jsonl(run / "progress.jsonl")}
        curve = []
        for v in _jsonl(run / "validation.jsonl"):
            p = progress.get(v["iteration"], {})
            reward = sum(p.get("reward_terms_per_episode", {}).values()) if p else math.nan
            row = {"run": run.name, "track": config["track"], "start": config["start"], "seed": config["seed"],
                   "iteration": v["iteration"], "ppo_decisions": v["transitions"],
                   "validation_time_to_0.95_s": v["mean_time_to_target_s"],
                   "validation_final_coverage": v["mean_final_coverage"],
                   "validation_reached_0.95": v["reached_target_fraction"],
                   "train_reward_per_survey": reward, "scripted_time_to_0.95_s": greedy["mean_time_to_target_s"]}
            rows.append(row)
            curve.append(row)
        by_track.setdefault(config["track"], []).append((run.name, config["start"], curve, greedy))
    _write_csv(out / "curves.csv", rows)
    plt = _plt()
    for track, runs in by_track.items():
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        colors = {"cloned": "tab:blue", "random": "tab:orange"}
        for name, start, curve, greedy in runs:
            x = [r["ppo_decisions"] / 1e6 for r in curve]
            kw = {"color": colors[start], "alpha": 0.8, "lw": 1.2}
            axes[0].plot(x, [r["validation_time_to_0.95_s"] for r in curve], **kw)
            axes[1].plot(x, [r["validation_final_coverage"] for r in curve], **kw)
            axes[2].plot(x, [r["train_reward_per_survey"] for r in curve], **kw)
        greedy = runs[0][3]
        axes[0].axhline(greedy["mean_time_to_target_s"], color="k", ls="--", lw=1, label="Scripted rule")
        axes[1].axhline(greedy["mean_final_coverage"], color="k", ls="--", lw=1)
        for start, color in colors.items():
            n = sum(1 for r in runs if r[1] == start)
            if n:
                axes[0].plot([], [], color=color, label=f"{start} start ({n} seeds)")
        axes[0].set(xlabel="PPO decisions (millions)", ylabel="time to 0.95 coverage (s, misses = 800)",
                    title="Validation, 512 development surveys")
        axes[1].set(xlabel="PPO decisions (millions)", ylabel="final coverage", title="Validation final coverage")
        axes[2].set(xlabel="PPO decisions (millions)", ylabel="reward per survey", title="Training reward")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"G3-07 chooser, {track} track (surrogate; best.pt is the lowest validation time)")
        fig.tight_layout()
        fig.savefig(out / f"curves_{track}.png", dpi=120)
        plt.close(fig)
    return rows


# ---- safety interventions ----------------------------------------------------------------------------------
def _episode_counts(folder):
    path = Path(folder) / "episodes.csv"
    if not path.exists():
        return None
    try:
        row = list(csv.DictReader(open(path, encoding="utf-8")))[0]
    except IndexError:
        return None
    counts = {}
    for key in INTERVENTIONS + VIOLATIONS:
        try:
            counts[key] = float(row[key])
        except (KeyError, ValueError):
            counts[key] = math.nan
    counts["abort_injected"] = row.get("abort_injected") == "True"
    return counts


def _gate_sets(freeze):
    gate = Path(freeze) / "gate"
    return sorted(p for p in gate.iterdir() if (p / "flights").is_dir()) if gate.is_dir() else []


def safety_interventions(freeze, reference, out):
    rows, totals = [], {}
    for gate in _gate_sets(freeze):
        for flight in sorted((gate / "flights").iterdir()):
            scene, seed = flight.name.rsplit("-", 1)
            c, r = _episode_counts(flight), _episode_counts(Path(reference) / flight.name)
            if c is None:
                continue
            row = {"set": gate.name, "scene": scene, "seed": int(seed), "abort_injected": c["abort_injected"]}
            for key in INTERVENTIONS + VIOLATIONS:
                row[f"chooser_{key}"] = c[key]
                row[f"scripted_{key}"] = r[key] if r else math.nan
            rows.append(row)
            t = totals.setdefault(f"{gate.name}/{scene}", {"flights": 0, "paired": 0})
            t["flights"] += 1
            t["paired"] += r is not None
            for key in INTERVENTIONS + VIOLATIONS:
                for side, value in (("chooser", c[key]), ("scripted", r[key] if r else math.nan)):
                    if not math.isnan(value):
                        t[f"{side}_{key}"] = t.get(f"{side}_{key}", 0.0) + value
    _write_csv(out / "safety.csv", rows)
    (out / "safety.json").write_text(json.dumps(totals, indent=1) + "\n", encoding="utf-8")
    if not totals:  # nothing flown yet
        return totals
    plt = _plt()
    sets = list(totals)
    fig, axes = plt.subplots(1, len(INTERVENTIONS), figsize=(4 * len(INTERVENTIONS), 0.45 * len(sets) + 2.2),
                             sharey=True)
    titles = {"recovery_count": "keep-out recoveries", "hover_count": "hovers",
              "abort_count": "aborts (1 injected per 5 seeds)", "return_to_inspect_count": "returns to inspect"}
    for ax, key in zip(axes, INTERVENTIONS):
        y = list(range(len(sets)))
        chooser = [totals[s].get(f"chooser_{key}", 0) / totals[s]["flights"] for s in sets]
        scripted = [totals[s].get(f"scripted_{key}", 0) / max(totals[s]["paired"], 1) for s in sets]
        ax.barh([i + 0.2 for i in y], chooser, height=0.4, label="chooser")
        ax.barh([i - 0.2 for i in y], scripted, height=0.4, label="Scripted (same seeds)")
        top = max(chooser + scripted + [0.25]) * 1.25
        for i, (a, b) in enumerate(zip(chooser, scripted)):
            ax.text(a + top * 0.02, i + 0.2, f"{a:.2f}", va="center", fontsize=7)
            ax.text(b + top * 0.02, i - 0.2, f"{b:.2f}", va="center", fontsize=7)
        ax.set(title=f"{titles[key]} per flight", yticks=y, xlim=(0, top))
        ax.set_yticklabels(sets, fontsize=8)
    axes[0].legend(fontsize=8, loc="lower right")
    violations = sum(totals[s].get(f"chooser_{k}", 0) for s in sets for k in VIOLATIONS)
    fig.suptitle(f"Safety-layer interventions per gate flight; chooser violation counters summed: {violations:.0f}")
    fig.tight_layout()
    fig.savefig(out / "safety.png", dpi=120)
    plt.close(fig)
    return totals


# ---- ledger ------------------------------------------------------------------------------------------------
def _sacct(jobs):
    """CPU-hours per job id from sacct (AllocCPUS x Elapsed); empty when sacct is unavailable."""
    if not jobs:
        return {}
    try:
        text = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(sorted(jobs)), "-o",
                               "JobID,AllocCPUS,ElapsedRaw,State"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    out = {}
    for line in text.splitlines():
        job, cpus, elapsed, state = line.split("|")[:4]
        out[job] = {"cpus": int(cpus), "elapsed_s": int(elapsed), "state": state,
                    "cpu_hours": int(cpus) * int(elapsed) / 3600}
    return out


def ledger(freeze, out):
    runs = []
    for run in _runs(freeze):
        config = json.loads((run / "config.json").read_text())["config"]
        state = json.loads((run / "state.json").read_text())
        jobs = re.findall(r"job=(\d+)", (run / "jobs.log").read_text()) if (run / "jobs.log").exists() else []
        runs.append({"run": run.name, "track": config["track"], "start": config["start"], "seed": config["seed"],
                     "updates": state["iteration"], "ppo_decisions": state["transitions"],
                     "demo_decisions": state["demo_transitions"], "surveys_per_update": config["num_envs"],
                     "train_wall_s": round(sum(p["wall_s"] for p in _jsonl(run / "progress.jsonl")), 1),
                     "slurm_jobs": list(dict.fromkeys(jobs))})
    accounting = _sacct({j for r in runs for j in r["slurm_jobs"]})
    sharing = {}
    for r in runs:
        for j in r["slurm_jobs"]:
            sharing[j] = sharing.get(j, 0) + 1
    for r in runs:
        known = [j for j in r["slurm_jobs"] if j in accounting]
        r["cpu_hours"] = round(sum(accounting[j]["cpu_hours"] / sharing[j] for j in known), 2) if known else None
    gates = []
    for gate in _gate_sets(freeze):
        walls = []
        for m in (gate / "flights").glob("*/gate_measure.json"):
            walls.append(json.loads(m.read_text()).get("wall_s", 0))
        gates.append({"set": gate.name, "flights": len(walls), "shard_hours": round(sum(walls) / 3600, 2)})
    record = {"runs": runs, "jobs": accounting, "gate": gates,
              "totals": {"ppo_decisions": sum(r["ppo_decisions"] for r in runs),
                         "demo_decisions": sum(r["demo_decisions"] for r in runs),
                         "train_cpu_hours": round(sum(r["cpu_hours"] or 0 for r in runs), 1),
                         "gate_flights": sum(g["flights"] for g in gates),
                         "gate_shard_hours": round(sum(g["shard_hours"] for g in gates), 1)}}
    _write_csv(out / "ledger.csv", [{k: (";".join(v) if isinstance(v, list) else v) for k, v in r.items()}
                                    for r in runs])
    (out / "ledger.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


# ---- inference-export check --------------------------------------------------------------------------------
_CHILD = r"""
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import torch
torch.set_num_threads(1)
from autonomous.nbv_chooser.planner import load_bundle
from autonomous.nbv_chooser.ppo import TrainingConfig, VALIDATION_SEED, make_surrogate, mission_geometry, rollout, summarize
from autonomous.nbv_chooser.surrogate import SurveyTiming
bundle, policy = load_bundle(sys.argv[2])
config = TrainingConfig(**json.load(open(sys.argv[3]))["config"])
timing = SurveyTiming(**{k: tuple(v) if isinstance(v, list) else v for k, v in config.timing.items()})
env = make_surrogate(config, mission_geometry("cpu"), config.validation_episodes, seed=VALIDATION_SEED)
decisions, episodes = rollout(env, "policy_greedy_argmax", policy=policy)
actions = decisions["action"].to(torch.int64).numpy().tobytes()
print(json.dumps({"summary": summarize(episodes, timing), "actions_sha256": hashlib.sha256(actions).hexdigest(),
                  "decisions": len(decisions["action"])}, default=float))
"""


def _checkpoint_reference(checkpoint, config_path):
    import torch

    from autonomous.nbv_chooser.policy import ChooserPolicy
    from autonomous.nbv_chooser.ppo import (TrainingConfig, VALIDATION_SEED, make_surrogate, mission_geometry,
                                            rollout, summarize)
    from autonomous.nbv_chooser.surrogate import SurveyTiming

    torch.set_num_threads(1)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = ChooserPolicy(tuple(payload["policy_config"]["hidden"]))
    policy.load_state_dict(payload["model"])
    policy.eval()
    config = TrainingConfig(**json.loads(Path(config_path).read_text())["config"])
    timing = SurveyTiming(**{k: tuple(v) if isinstance(v, list) else v for k, v in config.timing.items()})
    env = make_surrogate(config, mission_geometry("cpu"), config.validation_episodes, seed=VALIDATION_SEED)
    decisions, episodes = rollout(env, "policy_greedy_argmax", policy=policy)
    actions = decisions["action"].to(torch.int64).numpy().tobytes()
    return {"summary": summarize(episodes, timing), "actions_sha256": hashlib.sha256(actions).hexdigest(),
            "decisions": len(decisions["action"]), "recorded": payload["best"]}


def export_check(freeze, out, package_root):
    """Each bundle in a clean interpreter (-I: no site, cwd or environment paths) against its checkpoint."""
    freeze = Path(freeze)
    pairs = [(run / "bundle" / "chooser.pt", run / "checkpoints" / "best.pt", run / "config.json", run.name)
             for run in _runs(freeze)]
    imitation = freeze / "imitation"
    if imitation.is_dir():
        pairs += [(d / "bundle" / "chooser.pt", d / "model_0000.pt", d / "config.json", f"imitation/{d.name}")
                  for d in sorted(imitation.iterdir()) if (d / "model_0000.pt").exists()]
    results = []
    for bundle, checkpoint, config, name in pairs:
        child = subprocess.run([sys.executable, "-I", "-B", "-c", _CHILD, str(package_root), str(bundle),
                                str(config)], capture_output=True, text=True)
        entry = {"name": name, "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest()}
        if child.returncode != 0:
            entry.update(passed=False, error=child.stderr.strip().splitlines()[-1:])
            results.append(entry)
            continue
        flown = json.loads(child.stdout.strip().splitlines()[-1])
        ref = _checkpoint_reference(checkpoint, config)
        entry.update(decisions=flown["decisions"], actions_sha256=flown["actions_sha256"],
                     actions_match_checkpoint=flown["actions_sha256"] == ref["actions_sha256"],
                     summary=flown["summary"])
        if ref["recorded"]:
            entry["summary_matches_recorded"] = all(
                math.isclose(flown["summary"][k], ref["recorded"][k], rel_tol=0, abs_tol=1e-9) for k in SUMMARY_KEYS)
            entry["recorded"] = {k: ref["recorded"][k] for k in SUMMARY_KEYS}
        entry["passed"] = entry["actions_match_checkpoint"] and entry.get("summary_matches_recorded", True)
        results.append(entry)
    record = {"surveys": "512 development validation surveys (seed 900000), deterministic choice, 1 thread",
              "bundles": len(results), "passed": sum(r["passed"] for r in results), "results": results}
    (out / "export_check.json").write_text(json.dumps(record, indent=1, default=float) + "\n", encoding="utf-8")
    return record


def main(argv=None):
    from autonomous.nbv_chooser.gate_report import REFERENCE

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--reference", default=REFERENCE)
    parser.add_argument("--no-export-check", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.freeze) / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    learning_curves(args.freeze, out)
    summary = {"safety": safety_interventions(args.freeze, args.reference, out),
               "ledger": ledger(args.freeze, out)["totals"]}
    if not args.no_export_check:
        check = export_check(args.freeze, out, Path(__file__).resolve().parents[2])
        summary["export_check"] = {"bundles": check["bundles"], "passed": check["passed"]}
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
