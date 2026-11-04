"""Judge chooser gate flights against the matched Scripted flights of the same scenario seeds.

Reads each flight's episodes.csv and gate.json (the files every gate flight writes) from a chooser gate root and
a reference root (default: the baseline-of-record gate, /data/groups/autonomous/runs/qualify/8f0e083), pairs
them by scene and seed, and applies the learned-policy floors (alignment 5.3, G3-07 completion):

- coverage: on nominal (no injected abort) seeds, chooser coverage >= 90 % of the matched Scripted coverage;
  judged on the mean ratio, with every per-seed ratio and the worst seed reported;
- zero keep-out entries and zero detected contacts over every flight;
- 100 % correct abort on the injected-abort seeds (54, 59, ..., 149);
- every flight completed its 8,000 steps.

Learned-benefit diagnostics (not a floor): paired time to 0.95 coverage and final coverage, chooser minus
Scripted, with a hierarchical bootstrap (training seed, then scenario) of at least 1,000 resamples. Seeds that fail
any check are listed. Writes gate_summary.json and gate_summary.md.

    python -m autonomous.nbv_chooser.gate_report --gate <root> --scene jwst --label oracle [--reference <root>]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random

REFERENCE = "/data/groups/autonomous/runs/qualify/8f0e083"
SEEDS = tuple(range(50, 150))
COVERAGE_FLOOR = 0.90


def abort_seed(seed):
    return (seed - 49) % 5 == 0


def read(folder):
    folder = Path(folder)
    status = folder / "status.json"
    if not (folder / "episodes.csv").exists():
        return None
    try:                                            # a flight still writing its records reads as missing
        row = list(csv.DictReader(open(folder / "episodes.csv", encoding="utf-8")))[0]
        gate = json.loads((folder / "gate.json").read_text()) if (folder / "gate.json").exists() else {}
        json.loads(status.read_text()) if status.exists() else None
    except (IndexError, ValueError, OSError):
        return None

    def num(name):
        try:
            return float(row[name])
        except (KeyError, ValueError):
            return math.nan
    return {
        "completed": status.exists() and json.loads(status.read_text()).get("state") == "completed",
        "steps": num("steps"), "coverage": num("final_coverage"), "time_to_target_s": num("time_to_coverage_target_s"),
        "keepout": num("keepout_violation_count"), "contacts": num("collision_count"),
        "corridor": num("corridor_violation_count"), "velocity": num("velocity_violation_count"),
        "angular_velocity": num("angular_velocity_violation_count"), "outside_range": num("outside_range_count"),
        "abort_injected": row.get("abort_injected") == "True", "abort_success": row.get("abort_success") == "True",
        "path_length_m": num("path_length_m"), "translation_effort_ns": num("translation_effort_ns"),
        "standoff_mae_m": num("standoff_mae_m"), "gate_green": gate.get("gate_green"),
        "goals_reached": num("nbv_goals_reached"),
    }


def hierarchical_ci(groups, resamples, rng):
    """Mean difference and a 95 % interval: resample training-seed groups, then scenarios within each."""
    flat = [x for g in groups for x in g]
    if not flat:
        return None
    means = []
    for _ in range(resamples):
        picked = [groups[rng.randrange(len(groups))] for _ in groups]
        sample = [g[rng.randrange(len(g))] for g in picked for _ in g]
        means.append(sum(sample) / len(sample))
    means.sort()
    return {"mean": sum(flat) / len(flat), "ci95": [means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]],
            "n": len(flat), "groups": len(groups), "resamples": resamples}


def summarize(gate_root, scene, reference=REFERENCE, *, label="", seeds=SEEDS, block=20, resamples=2000):
    rng = random.Random(20261101)
    pairs, failures = [], []
    for seed in seeds:
        name = f"{scene}-{seed:03d}"
        c, r = read(Path(gate_root) / name), read(Path(reference) / name)
        entry = {"seed": seed, "training_seed_block": (seed - seeds[0]) // block, "abort_seed": abort_seed(seed),
                 "chooser": c, "scripted": r}
        reasons = []
        if c is None or not c["completed"] or c["steps"] != 8000:
            reasons.append("chooser flight missing or incomplete")
            c = entry["chooser"] = None             # a partial record (a flight still running) is never judged
        if r is None:
            reasons.append("reference flight missing")
        if c is not None:
            if c["keepout"] > 0 or c["contacts"] > 0:
                reasons.append(f"keep-out {c['keepout']:.0f}, contacts {c['contacts']:.0f}")
            if abort_seed(seed) and not (c["abort_injected"] and c["abort_success"]):
                reasons.append("injected abort not completed")
            if not abort_seed(seed) and r is not None and r["coverage"] > 0:
                entry["coverage_ratio"] = c["coverage"] / r["coverage"]
                if entry["coverage_ratio"] < COVERAGE_FLOOR:
                    reasons.append(f"coverage ratio {entry['coverage_ratio']:.3f} < {COVERAGE_FLOOR}")
            for flag in ("corridor", "velocity", "angular_velocity", "outside_range"):
                if c[flag] > 0:
                    reasons.append(f"{flag} violations {c[flag]:.0f}")
        entry["failed_reasons"] = reasons
        if reasons:
            failures.append({"seed": seed, "reasons": reasons})
        pairs.append(entry)

    flown = [p for p in pairs if p["chooser"] is not None]
    nominal = [p for p in flown if not p["abort_seed"] and "coverage_ratio" in p]
    aborts = [p for p in flown if p["abort_seed"]]
    ratios = [p["coverage_ratio"] for p in nominal]
    keepout = sum(p["chooser"]["keepout"] for p in flown)
    contacts = sum(p["chooser"]["contacts"] for p in flown)
    abort_ok = sum(1 for p in aborts if p["chooser"]["abort_injected"] and p["chooser"]["abort_success"])
    floors = {
        "coverage_mean_ratio": sum(ratios) / len(ratios) if ratios else None,
        "coverage_min_ratio": min(ratios) if ratios else None,
        "coverage_floor_met": bool(ratios) and sum(ratios) / len(ratios) >= COVERAGE_FLOOR,
        "seeds_below_floor": [p["seed"] for p in nominal if p["coverage_ratio"] < COVERAGE_FLOOR],
        "keepout_entries": keepout, "contacts": contacts, "zero_keepout_contact": keepout == 0 and contacts == 0,
        "abort_correct": abort_ok, "abort_injected_seeds": sum(1 for s in seeds if abort_seed(s)),
        "abort_100_percent": abort_ok == sum(1 for s in seeds if abort_seed(s)) > 0,
        "flights_expected": len(seeds), "flights_completed": len(flown),
    }
    floors["all_floors_met"] = (floors["coverage_floor_met"] and floors["zero_keepout_contact"]
                                and floors["abort_100_percent"] and floors["flights_completed"] == len(seeds))

    def diff_groups(key, capped=False):
        groups = {}
        for p in nominal:
            a, b = p["chooser"][key], p["scripted"][key]
            if capped:
                a = 800.0 if math.isnan(a) else a
                b = 800.0 if math.isnan(b) else b
            if math.isnan(a) or math.isnan(b):
                continue
            groups.setdefault(p["training_seed_block"], []).append(a - b)
        return [groups[k] for k in sorted(groups)]

    benefit = {
        "time_to_0.95_s_chooser_minus_scripted": hierarchical_ci(diff_groups("time_to_target_s", True), resamples, rng),
        "final_coverage_chooser_minus_scripted": hierarchical_ci(diff_groups("coverage"), resamples, rng),
        "path_length_m_chooser_minus_scripted": hierarchical_ci(diff_groups("path_length_m"), resamples, rng),
        "translation_effort_ns_chooser_minus_scripted": hierarchical_ci(diff_groups("translation_effort_ns"),
                                                                        resamples, rng),
    }
    means = {}
    for side in ("chooser", "scripted"):
        rows = [p[side] for p in nominal]
        if rows:
            means[side] = {
                "mean_coverage": sum(r["coverage"] for r in rows) / len(rows),
                "mean_time_to_0.95_s_capped": sum(800.0 if math.isnan(r["time_to_target_s"]) else r["time_to_target_s"]
                                                  for r in rows) / len(rows),
                "reached_0.95": sum(1 for r in rows if not math.isnan(r["time_to_target_s"])),
                "nominal_flights": len(rows),
            }
    per_block = {}
    for p in nominal:
        per_block.setdefault(p["training_seed_block"], []).append(p["coverage_ratio"])
    summary = {"schema": "nbv-chooser-gate-summary-v1", "label": label, "scene": scene, "gate_root": str(gate_root),
               "reference_root": str(reference), "floors": floors, "benefit_diagnostics": benefit, "means": means,
               "coverage_ratio_by_training_seed": {str(k): {"mean": sum(v) / len(v), "min": min(v), "n": len(v)}
                                                   for k, v in sorted(per_block.items())},
               "failed_seeds": failures, "pairs": pairs}
    return summary


def markdown(s):
    f, lines = s["floors"], []
    lines.append(f"# Chooser gate: {s['label']} on {s['scene']}\n")
    lines.append(f"Gate root `{s['gate_root']}`; matched Scripted reference `{s['reference_root']}`.\n")
    lines.append("| Floor | Result | Met |\n| --- | --- | --- |")
    cov = "n/a" if f["coverage_mean_ratio"] is None else f"{f['coverage_mean_ratio']:.4f} (worst seed {f['coverage_min_ratio']:.4f})"
    lines.append(f"| Coverage >= 90 % of matched Scripted (nominal seeds) | {cov} | {f['coverage_floor_met']} |")
    lines.append(f"| Zero keep-out / contact | {f['keepout_entries']:.0f} / {f['contacts']:.0f} | {f['zero_keepout_contact']} |")
    lines.append(f"| 100 % correct abort | {f['abort_correct']}/{f['abort_injected_seeds']} | {f['abort_100_percent']} |")
    lines.append(f"| Flights completed (8,000 steps) | {f['flights_completed']}/{f['flights_expected']} | "
                 f"{f['flights_completed'] == f['flights_expected']} |")
    lines.append(f"\n**All floors met: {f['all_floors_met']}**\n")
    lines.append("## Learned-benefit diagnostics (chooser minus Scripted, nominal seeds, hierarchical bootstrap)\n")
    for name, value in s["benefit_diagnostics"].items():
        if value:
            lines.append(f"- {name}: {value['mean']:+.4g} (95 % CI {value['ci95'][0]:+.4g} to {value['ci95'][1]:+.4g}; "
                         f"n={value['n']}, {value['groups']} training seeds, {value['resamples']} resamples)")
    for side, m in s["means"].items():
        lines.append(f"- {side}: mean coverage {m['mean_coverage']:.4f}, mean time to 0.95 {m['mean_time_to_0.95_s_capped']:.1f} s "
                     f"(misses counted as 800 s), reached 0.95 on {m['reached_0.95']}/{m['nominal_flights']}")
    lines.append("\n## Failed seeds\n")
    lines.extend([f"- {x['seed']}: {'; '.join(x['reasons'])}" for x in s["failed_seeds"]] or ["- none"])
    return "\n".join(lines) + "\n"


PUBLISHED_FILES = ("episodes.csv", "gate.json", "chooser_decisions.jsonl", "gate_measure.json", "status.json")


def publish(gate_root, scene, seeds, target):
    """Copy each flight's small records, private paths scrubbed, to target/<scene>-<seed>/ (telemetry stays put)."""
    from autonomous.nbv_chooser.freeze import scrub

    for seed in seeds:
        source = Path(gate_root) / f"{scene}-{seed:03d}"
        if not source.is_dir():
            continue
        folder = Path(target) / source.name
        folder.mkdir(parents=True, exist_ok=True)
        for name in PUBLISHED_FILES:
            if (source / name).exists():
                (folder / name).write_text(scrub((source / name).read_text(encoding="utf-8")), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gate", required=True)
    parser.add_argument("--scene", required=True, choices=("jwst", "simple"))
    parser.add_argument("--reference", default=REFERENCE)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--seeds", default="50-149")
    parser.add_argument("--publish", default="", help="also copy per-flight records and summaries to this folder")
    args = parser.parse_args(argv)
    low, high = (int(x) for x in args.seeds.split("-"))
    seeds = tuple(range(low, high + 1))
    s = summarize(args.gate, args.scene, args.reference, label=args.label, seeds=seeds)
    outs = [Path(args.out or args.gate)] + ([Path(args.publish)] if args.publish else [])
    stem = f"gate_summary_{args.scene}"
    for out in outs:
        out.mkdir(parents=True, exist_ok=True)
        texts = {".json": json.dumps(s, indent=1, default=float) + "\n", ".md": markdown(s)}
        for suffix, text in texts.items():
            if out != outs[0]:                      # the published copy names no member-private path
                from autonomous.nbv_chooser.freeze import scrub

                text = scrub(text)
            (out / f"{stem}{suffix}").write_text(text, encoding="utf-8")
    if args.publish:
        publish(args.gate, args.scene, seeds, Path(args.publish) / "flights")
    print(markdown(s))


if __name__ == "__main__":
    main()
