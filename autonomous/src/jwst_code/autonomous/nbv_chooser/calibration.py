"""Check the survey surrogate against recorded runtime flights of the Scripted policy.

For each flight folder (telemetry.csv of a bounded gate flight), take the recorded reset direction, stand-off and
INSPECT start, fly the Scripted NBV rule in the surrogate from there, and compare the goal sequence, the goal
change times and the coverage milestones with the recording. Writes calibration.json.

    python -m autonomous.nbv_chooser.calibration --out <dir> <flight folder> [...]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from autonomous.nbv_chooser.features import CandidateGeometry
from autonomous.nbv_chooser.surrogate import SurveySurrogate, SurveyTiming

MILESTONES = (0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def read_flight(folder):
    rows = list(csv.DictReader(open(Path(folder) / "telemetry.csv", encoding="utf-8")))
    pos = torch.tensor([[float(r[f"position_{a}_m"]) for a in "xyz"] for r in rows])
    phase = [r["phase"] for r in rows]
    cov = torch.tensor([float(r["coverage_fraction"]) for r in rows])
    goal = [int(float(r["navigation_goal_index"])) for r in rows]
    dt = float(rows[0]["dt_s"])
    inspect = phase.index("inspect")
    changes = [(round(i * dt, 1), goal[i]) for i in range(1, len(goal)) if goal[i] != goal[i - 1]]
    inspecting = torch.tensor([p == "inspect" for p in phase])
    # The steady shell radius; the first INSPECT rows are still settling onto it.
    standoff = pos[inspecting].norm(dim=1).median().item()
    return {"start_direction": (pos[0] / pos[0].norm()).tolist(), "standoff_m": standoff,
            "inspect_at_s": inspect * dt, "first_goal": goal[0], "goal_changes": changes,
            "milestones": milestone_times(cov, dt), "final_coverage": cov[-1].item(),
            "episode_s": len(rows) * dt}


def milestone_times(coverage, dt):
    out = {}
    for m in MILESTONES:
        hit = torch.nonzero(coverage >= m - 1e-9)
        out[str(m)] = round(hit[0].item() * dt, 1) if len(hit) else None
    return out


def fly_greedy(record, substep_s, policy=None):
    """Fly the Scripted rule (or, with policy, the chooser on the oracle inputs) from the recorded start."""
    timing = SurveyTiming(substep_s=substep_s, episode_s=record["episode_s"])
    geometry = CandidateGeometry(256, 256, 40.0, 0.05)
    s = SurveySurrogate(geometry, 1, timing=timing)
    s.reset(start_direction=record["start_direction"], standoff_m=record["standoff_m"],
            inspect_at_s=record["inspect_at_s"])
    goals, coverage = [], []
    while True:
        rows = s.pending_rows()
        if len(rows):
            direction, covered, time_left, rate = s.chooser_inputs(rows)
            if policy is None:
                choice = geometry.greedy_choice(direction, covered)
            else:
                f = geometry.features(direction, covered, time_left, rate)
                choice, _, _ = policy.act(f["candidate"], f["context"], f["mask"], deterministic=True)
            goals.append((round(s.time_s[0].item(), 1), int(choice[0])))
            s.set_goals(rows, choice)
        if bool(s.done.all()):
            break
        s.step()
        coverage.append((s.time_s[0].item(), s.coverage()[0].item()))
    times = torch.tensor([c[0] for c in coverage])
    covs = torch.tensor([c[1] for c in coverage])
    milestones = {}
    for m in MILESTONES:
        hit = torch.nonzero(covs >= m - 1e-9)
        milestones[str(m)] = round(times[hit[0]].item(), 1) if len(hit) else None
    return {"goals": goals, "milestones": milestones, "final_coverage": covs[-1].item()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flights", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--substeps", default="0.1,0.5")
    parser.add_argument("--bundle", default="", help="replay this oracle chooser bundle instead of Scripted")
    args = parser.parse_args(argv)
    policy = None
    if args.bundle:
        from autonomous.nbv_chooser.planner import load_bundle

        bundle, policy = load_bundle(args.bundle)
        if bundle["track"] != "oracle":
            raise ValueError("the replay uses the recorded truth start; pass an oracle-track bundle")
    report = {"schema": "nbv-chooser-calibration-v1", "chooser": args.bundle or "scripted", "flights": []}
    for folder in args.flights:
        record = read_flight(folder)
        entry = {"flight": str(folder), "runtime": record, "surrogate": {}}
        for sub in (float(x) for x in args.substeps.split(",")):
            model = fly_greedy(record, sub, policy)
            ms = {k: (None if v is None or model["milestones"][k] is None else round(model["milestones"][k] - v, 1))
                  for k, v in record["milestones"].items()}
            runtime_goals = [record["first_goal"]] + [g for _, g in record["goal_changes"]]
            # A re-selection of the same goal is not a change in the recording.
            model_goals = [g for i, (_, g) in enumerate(model["goals"]) if i == 0 or g != model["goals"][i - 1][1]]
            prefix = 0
            for a, b in zip(runtime_goals, model_goals):
                if a != b:
                    break
                prefix += 1
            entry["surrogate"][str(sub)] = {**model, "milestone_error_s": ms,
                                            "matching_goal_prefix": prefix,
                                            "runtime_goal_count": len(runtime_goals)}
        report["flights"].append(entry)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("calibration_chooser.json" if policy is not None else "calibration.json")).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for entry in report["flights"]:
        print(entry["flight"], "runtime", entry["runtime"]["milestones"], "final", entry["runtime"]["final_coverage"])
        for sub, model in entry["surrogate"].items():
            print(f"  substep {sub}: err_s {model['milestone_error_s']} final {model['final_coverage']:.4f} "
                  f"goal prefix {model['matching_goal_prefix']}/{model['runtime_goal_count']}")


if __name__ == "__main__":
    main()
