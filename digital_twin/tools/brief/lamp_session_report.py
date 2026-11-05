#!/usr/bin/env python3
"""Summarise a live observatory session's planned lights from its activity log: per target, the plans, their cost against the plan period, how much of the tracked sensor's shadowed view the lights made visible, which charge the budget read and whether any light stayed on below the battery floor.

The live counterpart of lamp_replay.py: the replay judges the planner on recorded poses, this report reads what the
planner did inside a running session (veritas.lamp_plan, veritas.lamp_plan.sample, .warning and .error events between
two UTC stamps) and writes one row per sample and a summary that names the code, the log and the window it read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))

from observatory.common import knob  # noqa: E402

FIELDS = ("utc", "target", "distance_m", "battery_fraction", "battery_source", "tier", "power_w", "on", "plan_s", "tracked", "tracked_cover", "tracked_dark_share", "tracked_wants_light",
          "tracked_served_share", "served_share", "legacy_would_light")


def event_counts(events: list[dict]) -> dict:
    """Plan events by kind, a plan change named by what it changed."""
    kinds: dict[str, int] = {}
    for e in events:
        name = e["event"] if e["event"] != "veritas.lamp_plan" else f"veritas.lamp_plan.{e.get('change')}"
        kinds[name] = kinds.get(name, 0) + 1
    return kinds


def summary(rows: list[dict], events: list[dict], target: str) -> dict:
    """Per-target counts and measures over the window's samples and events."""
    period = 1.0 / knob("OBS_LAMP_PLAN_HZ", 4.0)
    floor, serve = knob("OBS_LAMP_BATTERY_FLOOR", 0.15), knob("OBS_LAMP_SERVE_TARGET", 0.85)
    mine = [r for r in rows if r["target"] == target]
    plan_s = np.array([r["plan_s"] for r in mine], dtype=float)
    wanting = [r for r in mine if r["tracked_wants_light"]]
    served = np.array([r["tracked_served_share"] for r in wanting if r["tracked_served_share"] is not None], dtype=float)
    batteries = [r["battery_fraction"] for r in mine if r["battery_fraction"] is not None]
    times = np.array([np.datetime64(r["utc"][:26]) for r in mine])
    power = np.array([r["power_w"] for r in mine], dtype=float)
    # sample-held power over each gap between samples; the samples arrive every OBS_LAMP_LOG_S
    energy_wh = float((power[:-1] * (np.diff(times) / np.timedelta64(1, "s"))).sum() / 3600) if len(mine) > 1 else 0.0
    kinds = event_counts([e for e in events if e.get("target") == target])
    return {
        "target": target, "samples": len(mine), "events": kinds, "plan_period_s": period,
        "plan_s": {"p50": float(np.median(plan_s)) if len(plan_s) else None, "p95": float(np.percentile(plan_s, 95)) if len(plan_s) else None, "max": float(plan_s.max()) if len(plan_s) else None},
        "tracked_wanting_light": len(wanting), "tracked_served_share_mean": float(served.mean()) if len(served) else None,
        "tracked_served_at_target": int((served >= serve).sum()), "serve_target": serve,
        "tracked_wanting_light_old_rule_lit": sum(1 for r in wanting if r["legacy_would_light"]), "tracked_wanting_light_planner_lit": sum(1 for r in wanting if r["on"]),
        "battery_source": {s: sum(1 for r in mine if r["battery_source"] == s) for s in sorted({r["battery_source"] for r in mine})},
        "tiers": {t: sum(1 for r in mine if r["tier"] == t) for t in sorted({r["tier"] for r in mine})},
        "battery_min": min(batteries) if batteries else None, "battery_floor": floor,
        "lit_below_floor": sum(1 for r in mine if r["battery_fraction"] is not None and r["battery_fraction"] < floor and r["on"]),
        "power_w_max": float(power.max()) if len(power) else None, "energy_wh_sampled": energy_wh,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activity", type=Path, required=True, help="the session attempt's logs/activity.jsonl")
    parser.add_argument("--since", required=True, help="first UTC stamp of the session, ISO 8601")
    parser.add_argument("--until", required=True, help="last UTC stamp of the session, ISO 8601")
    parser.add_argument("--session", required=True, help="the session id the window belongs to")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"[SESSION REPORT start] activity={args.activity} bytes={args.activity.stat().st_size} session={args.session} window={args.since}..{args.until}", flush=True)
    events, rows = [], []
    with args.activity.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not (args.since <= row["utc"] <= args.until) or not row["event"].startswith("veritas.lamp_plan"):
                continue
            if row["event"] != "veritas.lamp_plan.sample":
                events.append(row)
                continue
            cameras = row.get("cameras") or {}
            tracked = next((name for name, c in cameras.items() if c.get("role") == "tracked"), None)
            t = cameras.get(tracked) or {}
            rows.append({"utc": row["utc"], "target": row["target"], "distance_m": row["distance_m"], "battery_fraction": row.get("battery_fraction"), "battery_source": row.get("battery_source", "unrecorded"),
                         "tier": row.get("tier"), "power_w": float(row.get("power_w") or 0.0), "on": list(row.get("on") or []), "plan_s": float(row["plan_s"]), "tracked": tracked, "tracked_cover": t.get("cover"),
                         "tracked_dark_share": t.get("dark_share"), "tracked_wants_light": bool(t.get("wants_light")), "tracked_served_share": t.get("served_share"), "served_share": row.get("served_share"),
                         "legacy_would_light": (row.get("legacy") or {}).get("would_light")})
    if not rows:
        raise SystemExit(f"no veritas.lamp_plan.sample in {args.activity} between {args.since} and {args.until}")
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out / f"session_{args.session[:8]}_samples.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows([{**r, "on": " ".join(r["on"])} for r in rows])
    git = ["git", "-C", str(PACKAGE)]
    report = {"schema": "brief-lamp-session-v1", "session": args.session, "since": args.since, "until": args.until,
              "activity": {"path": str(args.activity), "bytes": args.activity.stat().st_size, "sha256": hashlib.sha256(args.activity.read_bytes()).hexdigest()},
              "code": {"commit": subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                       "modified_tracked_files": len(subprocess.run([*git, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.splitlines())},
              "samples_csv": {"path": str(table), "sha256": hashlib.sha256(table.read_bytes()).hexdigest()},
              "session_events": event_counts(events), "targets": [summary(rows, events, target) for target in sorted({r["target"] for r in rows})]}
    out = args.out / f"session_{args.session[:8]}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for s in report["targets"]:
        print(f"[SESSION REPORT] {s['target']} samples={s['samples']} events={s['events']} plan_s p95={s['plan_s']['p95']:.4f} of {s['plan_period_s']:.3f} s; tracked wanting light={s['tracked_wanting_light']} served mean={s['tracked_served_share_mean']} "
              f"old rule lit={s['tracked_wanting_light_old_rule_lit']} planner lit={s['tracked_wanting_light_planner_lit']}; battery {s['battery_source']} min={s['battery_min']} lit below floor={s['lit_below_floor']}; energy={s['energy_wh_sampled']:.1f} Wh", flush=True)
    print(f"[SESSION REPORT done] session events={report['session_events']} report={out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
