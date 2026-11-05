"""Replay a retained encounter from its checkpoint through its retained interval environments under this source, report each interval's attitude and safety quantities, and state whether the replay reproduces the retained receipts."""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_encounter_kernels import numeric_leaves, restored  # noqa: E402

from observatory import encounter as encounter_module  # noqa: E402
from observatory.common import atomic_json, sha256, utc  # noqa: E402


def retained(directory):
    """Checkpoints of an encounter directory in epoch order with the receipt each one belongs to."""
    records = []
    for path in directory.glob("*.checkpoint.json"):
        record = json.loads(path.read_text())
        records.append((float(record["core"]["et"]), path, record))
    records.sort(key=lambda item: item[0])
    return records


def sample(core):
    """The quantities that decide an attitude abort, read from the encounter after an interval."""
    state = core.state()
    actuators = state["actuators"]
    return {
        "et": float(state["et"]),
        "phase": state["phase"],
        "status": state["status"],
        "rate_rad_s": float(np.linalg.norm(state["angular_velocity_body_rad_s"])),
        "commanded_rate_rad_s": float(np.linalg.norm(actuators["commanded_angular_velocity_body_rad_s"])),
        "maneuver_attitude": bool(actuators["maneuver_attitude"]),
        "plume_blocked_thrusters": int(actuators["plume_blocked_thrusters"]),
        "allocation_residual": float(np.linalg.norm(actuators["allocation_residual"])),
        "commanded_torque_nm": float(np.linalg.norm(actuators["commanded_torque_body_nm"])),
        "tracking_error_m": float(actuators["tracking_error_m"]),
        "surface_clearance_bound_m": float(state["safety"]["surface_clearance_bound_m"]),
        "relative_speed_m_s": float(state["safety"]["relative_speed_m_s"]),
        "camera_valid": bool(state["safety"].get("camera_valid", False)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounter-dir", type=Path, required=True)
    parser.add_argument("--from-et", type=float, required=True, help="restore the last retained checkpoint at or before this epoch")
    parser.add_argument("--to-et", type=float, required=True, help="advance through every retained interval ending at or before this epoch")
    parser.add_argument("--kernel", choices=("numba", "python"), default="numba")
    parser.add_argument("--add-parameters", type=Path, help="an encounter config whose parameters the retained run predates are added to the restored core; parameters the run already had keep their retained values")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ["OBS_ENCOUNTER_KERNEL"] = args.kernel
    records = retained(args.encounter_dir)
    start = max((index for index, (et, _, _) in enumerate(records) if et <= args.from_et), default=None)
    if start is None:
        raise SystemExit(f"no retained checkpoint at or before et {args.from_et} in {args.encounter_dir}")
    chain = [item for item in records[start + 1 :] if item[0] <= args.to_et]
    if not chain:
        raise SystemExit(f"no retained interval after the checkpoint at et {records[start][0]} ends at or before et {args.to_et}")
    print(f"encounter replay dir={args.encounter_dir.name} kernel={args.kernel} from_et={records[start][0]:.3f} intervals={len(chain)} to_et={chain[-1][0]:.3f} source={sha256(Path(encounter_module.__file__))[:12]}", flush=True)
    checkpoint = copy.deepcopy(records[start][2]["core"])
    added, differing = {}, {}
    if args.add_parameters:
        current = encounter_module.resolved_config(json.loads(args.add_parameters.read_text()))["parameters"]
        kept = checkpoint["config"]["parameters"]
        added = {key: value for key, value in current.items() if key not in kept}
        differing = {key: {"retained": kept[key], "config": value} for key, value in current.items() if key in kept and kept[key] != value}
        checkpoint["config"]["parameters"].update(added)
        checkpoint["p"].update(added)
        print(f"encounter replay added_parameters={added} differing_kept_retained={sorted(differing)}", flush=True)
    core = restored(checkpoint)
    rows, started, worst = [], time.perf_counter(), {"max_abs": 0.0, "key": None, "et": None}
    for index, (et, _, record) in enumerate(chain):
        receipt = json.loads(Path(record["receipt"]).read_text())
        core.advance(copy.deepcopy(receipt["environment"]))
        row = sample(core)
        # reproduction: the replayed state against the state the session retained for the same interval
        replayed, kept = dict(numeric_leaves(core.state())), dict(numeric_leaves(receipt["state"]))
        gap = max((float(np.max(np.abs(replayed[key] - kept[key]))) for key in set(replayed) & set(kept) if replayed[key].shape == kept[key].shape and replayed[key].size), default=0.0)
        row["retained_phase"], row["retained_state_max_abs_difference"] = receipt["state"]["phase"], gap
        if gap > worst["max_abs"]:
            worst = {"max_abs": gap, "key": None, "et": row["et"]}
        rows.append(row)
        if index % 25 == 0 or row["phase"] != rows[max(0, index - 1)]["phase"]:
            print(f"encounter replay et={row['et']:.2f} phase={row['phase']} rate_deg_s={np.degrees(row['rate_rad_s']):.4f} maneuver={row['maneuver_attitude']} blocked={row['plume_blocked_thrusters']} "
                  f"retained_phase={row['retained_phase']} state_gap={gap:.3e} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    limit = core.p["maximum_angular_rate_rad_s"]
    peak = max(rows, key=lambda row: row["rate_rad_s"])
    result = {
        "schema": "observatory-encounter-replay-v1",
        "created_utc": utc(),
        "encounter_dir": str(args.encounter_dir),
        "python": sys.executable,
        "kernel": args.kernel,
        "encounter_source_sha256": sha256(Path(encounter_module.__file__)),
        "from_checkpoint_et": records[start][0],
        "added_parameters": added,
        "differing_parameters_kept_retained": differing,
        "intervals": len(rows),
        "events": copy.deepcopy(core.event_log),
        "final_phase": rows[-1]["phase"],
        "final_status": rows[-1]["status"],
        "peak_rate_rad_s": peak["rate_rad_s"],
        "peak_rate_et": peak["et"],
        "maximum_angular_rate_rad_s": limit,
        "minimum_surface_clearance_bound_m": min(row["surface_clearance_bound_m"] for row in rows),
        "maximum_tracking_error_m": max(row["tracking_error_m"] for row in rows),
        "maximum_relative_speed_m_s": max(row["relative_speed_m_s"] for row in rows),
        "camera_valid_fraction": sum(row["camera_valid"] for row in rows) / len(rows),
        "mode_changes": [{"et": row["et"], "maneuver_attitude": row["maneuver_attitude"]} for previous, row in zip(rows, rows[1:], strict=False) if row["maneuver_attitude"] != previous["maneuver_attitude"]],
        "reproduces_retained": all(row["phase"] == row["retained_phase"] for row in rows) and worst["max_abs"] == 0.0,
        "largest_state_difference": worst,
        "rows": rows,
    }
    atomic_json(args.out, result)
    print(f"encounter replay done final_phase={result['final_phase']} peak_rate_deg_s={np.degrees(peak['rate_rad_s']):.4f} at et={peak['et']:.2f} limit_deg_s={np.degrees(limit):.4f} "
          f"min_clearance_m={result['minimum_surface_clearance_bound_m']:.2f} max_tracking_m={result['maximum_tracking_error_m']:.2f} camera_valid={result['camera_valid_fraction']:.3f} mode_changes={len(result['mode_changes'])} "
          f"reproduces_retained={result['reproduces_retained']} largest_gap={worst['max_abs']:.3e} elapsed_s={time.perf_counter() - started:.1f} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
