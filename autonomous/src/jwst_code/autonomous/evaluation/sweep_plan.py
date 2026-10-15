"""Size an R2P sweep matrix from measured cost before it runs (pilot I.2, full evaluation J.1).

A matrix config names its dimensions and levels; every combination is one cell flown for `episodes_per_cell`
episodes. Wall time and storage per episode come from a completed R2P harness attempt (per render arm), scaled
by the planned step budget. The plan refuses fewer episodes than the R2P bar and evaluation seeds that overlap
training seeds, then writes the cell table and the totals. Standard library only; runs on a laptop.

    python -m autonomous.evaluation.sweep_plan --config autonomous/evaluation/sweeps/r2p_pilot_v1.json --attempt <attempt root> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import sys

PLAN_SCHEMA = "g3-r2p-sweep-plan-v1"
RENDER_DIMENSION = "render"
RENDER_LEVELS = ("rasterized", "path_traced")


def episodes_bar() -> int:
    """The ratified minimum episodes per condition per policy (knob R2P_EVAL_EPISODES, default 100)."""
    return int(os.environ.get("R2P_EVAL_EPISODES", "100"))


# ========================================================================================================
# MEASURED COST FROM A HARNESS ATTEMPT
# ========================================================================================================
def measured_cost(attempt: Path) -> dict[str, dict]:
    """Return {render arm: seconds_per_step, bytes_per_step, episodes, steps, wall_s} from accepted arms.

    Wall seconds (wall_s, Kit start-up included, so estimates err high) come from each arm's arm_receipt.json,
    steps from exports/episode_records.csv, bytes from the arm's output tree. Costs are per control step so a
    plan can scale them to its own step budget.
    """
    attempt = Path(attempt)
    steps: dict[tuple[str, str], int] = {}
    episodes: dict[tuple[str, str], int] = {}
    with (attempt / "exports" / "episode_records.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["pair_id"], row["arm"])
            steps[key] = steps.get(key, 0) + int(row["steps"])
            episodes[key] = episodes.get(key, 0) + 1
    totals: dict[str, dict] = {}
    for receipt_path in sorted((attempt / "pairs").glob("*/*/arm_receipt.json")):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        pair, arm = receipt_path.parent.parent.name, receipt_path.parent.name
        if not receipt.get("accepted") or (pair, arm) not in steps:
            continue
        size = sum(p.stat().st_size for p in receipt_path.parent.rglob("*") if p.is_file())
        entry = totals.setdefault(arm, {"wall_s": 0.0, "steps": 0, "episodes": 0, "bytes": 0})
        entry["wall_s"] += float(receipt["wall_s"])
        entry["steps"] += steps[(pair, arm)]
        entry["episodes"] += episodes[(pair, arm)]
        entry["bytes"] += size
    if set(totals) != set(RENDER_LEVELS):
        raise ValueError(f"{attempt}: need accepted arms for {RENDER_LEVELS}, found {sorted(totals)}")
    for entry in totals.values():
        entry["seconds_per_step"] = entry["wall_s"] / entry["steps"]
        entry["bytes_per_step"] = entry["bytes"] / entry["steps"]
    return totals


# ========================================================================================================
# MATRIX: VALIDATION, CELLS AND TOTALS
# ========================================================================================================
def validate_config(config: dict) -> list[str]:
    """Return problems with a matrix config; empty means it may be planned."""
    problems = []
    dims = config.get("dimensions")
    if not isinstance(dims, dict) or not dims:
        return ["dimensions must be a non-empty object of level lists"]
    for name, levels in dims.items():
        if not isinstance(levels, list) or not levels or len(set(map(str, levels))) != len(levels):
            problems.append(f"dimension {name} needs a non-empty list of distinct levels")
    if sorted(dims.get(RENDER_DIMENSION, [])) != sorted(RENDER_LEVELS):
        problems.append(f"dimension {RENDER_DIMENSION} must hold exactly {list(RENDER_LEVELS)} (paired conditions)")
    if config.get("episodes_per_cell", 0) < episodes_bar():
        problems.append(f"episodes_per_cell {config.get('episodes_per_cell')} is below the R2P bar {episodes_bar()}")
    if not isinstance(config.get("max_steps"), int) or config["max_steps"] < 1:
        problems.append("max_steps must be a positive integer")
    start = config.get("eval_seed_start")
    if not isinstance(start, int) or start < 0:
        problems.append("eval_seed_start must be a non-negative integer")
    else:
        eval_seeds = set(range(start, start + config.get("episodes_per_cell", 0)))
        overlap = eval_seeds & set(config.get("training_seeds", []))
        if overlap:
            problems.append(f"evaluation seeds overlap training seeds: {sorted(overlap)[:10]}")
    if not isinstance(config.get("gpu_slices"), int) or config["gpu_slices"] < 1:
        problems.append("gpu_slices must be a positive integer (slices one arm holds)")
    if "project_seed" in config and type(config["project_seed"]) is not int:
        problems.append("project_seed must be an integer (the one project seed the campaign flies under)")
    level_knobs = config.get("level_knobs", {})
    if not isinstance(level_knobs, dict) or any(
            not isinstance(levels, dict) or any(not isinstance(knobs, dict) for knobs in levels.values())
            for levels in level_knobs.values()):
        problems.append("level_knobs must map dimension -> level -> {knob: value}")
    return problems


def plan_matrix(config: dict, cost: dict[str, dict]) -> dict:
    """Expand the config into cells with estimated wall time, slice-hours and storage; return the plan."""
    problems = validate_config(config)
    if problems:
        raise ValueError("; ".join(problems))
    names = list(config["dimensions"])
    cells = []
    for index, levels in enumerate(itertools.product(*(config["dimensions"][n] for n in names))):
        cell = dict(zip(names, levels))
        render = cost[cell[RENDER_DIMENSION]]
        steps = config["episodes_per_cell"] * config["max_steps"]
        wall_s = steps * render["seconds_per_step"]
        cells.append({
            "cell": index, **cell, "episodes": config["episodes_per_cell"],
            "seed_first": config["eval_seed_start"], "seed_last": config["eval_seed_start"] + config["episodes_per_cell"] - 1,
            "wall_hours": wall_s / 3600, "slice_hours": wall_s * config["gpu_slices"] / 3600,
            "storage_gib": steps * render["bytes_per_step"] / 2**30,
        })
    totals = {key: sum(c[key] for c in cells) for key in ("episodes", "wall_hours", "slice_hours", "storage_gib")}
    return {
        "schema": PLAN_SCHEMA, "name": config.get("name", ""), "dimensions": config["dimensions"],
        "cell_count": len(cells), "episodes_per_cell": config["episodes_per_cell"], "max_steps": config["max_steps"],
        "episodes_bar": episodes_bar(), "gpu_slices": config["gpu_slices"], "measured_cost": cost,
        "project_seed": config.get("project_seed"), "training_seeds": list(config.get("training_seeds", [])),
        "level_knobs": config.get("level_knobs", {}),
        "totals": totals, "cells": cells,
    }


def write_plan(plan: dict, out: Path) -> None:
    """Write plan.json, cells.csv and summary.md."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    columns = list(plan["cells"][0])
    with (out / "cells.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(plan["cells"])
    t = plan["totals"]
    lines = [
        f"# Sweep plan {plan['name']}", "",
        f"{plan['cell_count']} cells x {plan['episodes_per_cell']} episodes (bar {plan['episodes_bar']}), "
        f"{plan['max_steps']} steps each, {plan['gpu_slices']} slices per arm.", "",
        "| Dimension | Levels |", "| --- | --- |",
        *[f"| {k} | {', '.join(map(str, v))} |" for k, v in plan["dimensions"].items()], "",
        "| Measured (per step) | rasterized | path_traced |", "| --- | --- | --- |",
        "| seconds | " + " | ".join(f"{plan['measured_cost'][r]['seconds_per_step']:.4f}" for r in RENDER_LEVELS) + " |",
        "| bytes | " + " | ".join(f"{plan['measured_cost'][r]['bytes_per_step']:.0f}" for r in RENDER_LEVELS) + " |", "",
        f"**Totals:** {t['episodes']} episodes, {t['wall_hours']:.1f} arm-hours, {t['slice_hours']:.1f} slice-hours, "
        f"{t['storage_gib']:.1f} GiB.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--attempt", required=True, type=Path, help="completed R2P harness attempt root")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        plan = plan_matrix(json.loads(args.config.read_text(encoding="utf-8")), measured_cost(args.attempt))
    except (ValueError, FileNotFoundError, KeyError) as error:
        print(f"sweep plan: {error}", file=sys.stderr)
        return 2
    write_plan(plan, args.out)
    t = plan["totals"]
    print(f"{plan['cell_count']} cells, {t['episodes']} episodes, {t['slice_hours']:.1f} slice-hours, "
          f"{t['storage_gib']:.1f} GiB -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
