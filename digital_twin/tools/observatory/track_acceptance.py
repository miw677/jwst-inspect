"""Score target tracking from a live encounter's retained interval receipts: at the end of every accepted interval, the tracked sensor's boresight error to the tracked point, in pixels of that sensor, against the acceptance limit.

The limit is OBS_TRACK_MAX_ERROR_PX when set, otherwise OBS_TRACK_MAX_FIELD_FRACTION (default 0.5) of the sensor's smaller
half field in its own pixels. An interval inside the shaped acquisition slew the solver reports, or within OBS_TRACK_SETTLE_S
(default 60 s) of its end, is a slew and is reported apart; receipts written before the solver reported its slew fall back to
OBS_TRACK_SETTLE_S after the track change. A Sun hold or a plume-safe burn attitude the solver reported is counted apart and never hidden.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from observatory.tracking import boresight_error, sensor_mounts  # noqa: E402


def knob(name, default):
    return type(default)(os.environ.get(name, default))


def receipts(directory: Path):
    """Interval receipts of one encounter directory in epoch order, read once."""
    rows = []
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith(".checkpoint.json") or path.name in ("selection.json", "mission_selection.json"):
            continue
        record = json.loads(path.read_text())
        if record.get("schema") == "observatory-encounter-interval-v1":
            rows.append((float(record["state"]["et"]), path, record))
    rows.sort(key=lambda row: row[0])
    return rows


def engineering_of(directory: Path):
    for path in sorted(directory.glob("*.checkpoint.json")):
        return json.loads(path.read_text())["core"]["engineering"]
    raise FileNotFoundError(f"{directory} retains no checkpoint to read the vehicle engineering from")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounter", type=Path, required=True, nargs="+", help="encounter directories under outputs/encounters/<session>/")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    settle = knob("OBS_TRACK_SETTLE_S", 60.0)
    fraction = knob("OBS_TRACK_MAX_FIELD_FRACTION", 0.5)
    fixed = knob("OBS_TRACK_MAX_ERROR_PX", 0.0)
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Track acceptance start encounters={len(args.encounter)} settle_s={settle} field_fraction={fraction} fixed_limit_px={fixed} out={args.out}", flush=True)
    rows = []
    for directory in args.encounter:
        intervals = receipts(directory)
        if not intervals:
            print(f"Track acceptance skip {directory}: no interval receipts, the encounter never flew", flush=True)
            continue
        engineering = engineering_of(directory)
        mounts = sensor_mounts(engineering)
        print(f"Track acceptance reading {directory} intervals={len(intervals)} sensors={sorted(mounts)}", flush=True)
        changed_et, previous = None, None
        for index, (et, path, record) in enumerate(intervals):
            state, environment = record["state"], record["environment"]
            tracking = state.get("tracking") or {}
            track, status = tracking.get("track"), tracking.get("status") or {}
            key = None if track is None else (track["sensor"], tuple(track["point_body_m"]))
            if key != previous:
                changed_et, previous = et, key
            if track is None:
                continue
            mount = mounts[track["sensor"]]
            point = np.asarray(environment["target"]["body_to_inertial"], dtype=float) @ np.asarray(track["point_body_m"], dtype=float)
            error = boresight_error(np.asarray(state["body_to_inertial"]), np.asarray(state["relative_com_state"][:3]), np.asarray(state["center_of_mass_body_m"]), mount, point)
            limit = fixed if fixed > 0 else fraction * min(mount["half_fov_rad"]) / mount["ifov_rad"]
            held = status.get("held")
            rows.append(
                {
                    "encounter": directory.name,
                    "receipt": path.name,
                    "et": et,
                    "target": environment["target"]["name"],
                    "phase": state["phase"],
                    "mode": track["mode"],
                    "area": track.get("area") or "whole target",
                    "sensor": track["sensor"],
                    "error_px": error["error_px"],
                    "error_deg": math.degrees(error["error_rad"]),
                    "limit_px": limit,
                    "range_m": error["range_m"],
                    "in_field": error["in_field"],
                    "held": held or "",
                    "slewing": bool(status["slewing"] or et - status["slew_end_et"] < settle) if "slew_end_et" in status else et - changed_et < settle,
                    "slew_angle_deg": status.get("slew_angle_deg", ""),
                    "slew_end_et": status.get("slew_end_et", ""),
                    "within": error["error_px"] <= limit,
                }
            )
            if index % max(1, len(intervals) // 10) == 0:
                print(f"Track acceptance {directory.name} interval {index + 1}/{len(intervals)} et={et:.1f} phase={state['phase']} sensor={track['sensor']} error_px={error['error_px']:.1f} limit_px={limit:.1f} held={held}", flush=True)
    if not rows:
        raise SystemExit("no tracked interval in the named encounters; nothing to score")
    with (args.out / "track_intervals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"schema": "observatory-track-acceptance-v1", "encounters": [str(path) for path in args.encounter], "settle_s": settle, "field_fraction": fraction, "fixed_limit_px": fixed, "targets": {}}
    for target in sorted({row["target"] for row in rows}):
        mine = [row for row in rows if row["target"] == target]
        steady = [row for row in mine if not row["slewing"] and not row["held"]]
        held = [row for row in mine if row["held"]]
        missed = [row for row in steady if not row["within"]]
        errors = np.asarray([row["error_px"] for row in steady]) if steady else np.zeros(0)
        summary["targets"][target] = {
            "intervals": len(mine),
            "steady": len(steady),
            "slewing": sum(row["slewing"] and not row["held"] for row in mine),
            "held": {kind: sum(row["held"] == kind for row in held) for kind in sorted({row["held"] for row in held})},
            "steady_within_limit": len(steady) - len(missed),
            "steady_missed": len(missed),
            "steady_error_px": {"median": float(np.median(errors)) if errors.size else None, "p95": float(np.percentile(errors, 95)) if errors.size else None, "max": float(errors.max()) if errors.size else None},
            "out_of_field": sum(not row["in_field"] for row in mine),
            "out_of_field_unexplained": sum(not row["in_field"] and not row["held"] and not row["slewing"] for row in mine),
            "areas": sorted({row["area"] for row in mine}),
            "sensors": sorted({row["sensor"] for row in mine}),
            "phases": sorted({row["phase"] for row in mine}),
        }
        summary["targets"][target]["accepted"] = summary["targets"][target]["steady_missed"] == 0 and summary["targets"][target]["out_of_field_unexplained"] == 0 and len(steady) > 0
    summary["accepted"] = all(row["accepted"] for row in summary["targets"].values())
    summary["elapsed_s"] = time.perf_counter() - started
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for target, row in summary["targets"].items():
        print(f"Track acceptance {target}: intervals={row['intervals']} steady={row['steady']} slewing={row['slewing']} held={row['held']} missed={row['steady_missed']} median_px={row['steady_error_px']['median']} p95_px={row['steady_error_px']['p95']} accepted={row['accepted']}", flush=True)
    print(f"Track acceptance done accepted={summary['accepted']} elapsed_s={summary['elapsed_s']:.1f} summary={args.out / 'summary.json'}", flush=True)
    return 0 if summary["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
