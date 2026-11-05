"""Replay retained encounters healthy and with G1-24 temporal faults applied: a healthy-replay guard against the retained receipts, and worker shards over a unit plan that write step-rate truth for every paired episode."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dtlib import fault_episodes as fe  # noqa: E402


def truth_tables(truth: dict, inertial_hz: float, state_hz: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Truth an inertial unit reads, at its declared rate, and the attitude, relative state and resources the slower channels read, at the state rate; time is seconds from the episode start."""
    from scipy.spatial.transform import Rotation

    arrays = truth["arrays"]
    fast = fe._rate_indices(arrays["et"], truth["start_et"], inertial_hz)
    rotation = arrays["rotation"][fast]
    srp_body = np.einsum("nji,nj->ni", rotation, arrays["srp_inertial_m_s2"][fast])
    # single precision resolves body rates and specific force far below the G1-23 noise floors; position, battery and propellant keep double precision
    inertial = {
        "t_s": (arrays["et"][fast] - truth["start_et"]).astype(np.float32),
        "omega_body_rad_s": arrays["omega_body"][fast].astype(np.float32),
        "specific_force_body_m_s2": (arrays["force_body_n"][fast] / arrays["mass_kg"][fast][:, None] + srp_body).astype(np.float32),
    }
    slow = fe._rate_indices(arrays["et"], truth["start_et"], state_hz)
    state = {
        "t_s": arrays["et"][slow] - truth["start_et"],
        "quaternion_xyzw": Rotation.from_matrix(arrays["rotation"][slow]).as_quat().astype(np.float32),
        "relative_m": arrays["relative_m"][slow],
        "velocity_m_s": arrays["velocity_m_s"][slow].astype(np.float32),
        "battery_j": arrays["battery_j"][slow],
        "load_power_w": arrays["load_power_w"][slow].astype(np.float32),
        "solar_power_w": arrays["solar_power_w"][slow].astype(np.float32),
        "propellant_kg": arrays["propellant_kg"][slow],
        "thrusters_on": arrays["thrust_on"][slow].sum(axis=1).astype(np.float32),
    }
    return inertial, state


def guard(args: argparse.Namespace) -> int:
    """Replay retained intervals healthy and with an empty and an out-of-episode fault window, and report whether every replay reproduces the retained states."""
    chain = fe.encounter_chain(args.encounter_dir)
    start = args.start_index
    horizon = args.intervals * float(np.median(np.diff([row["et"] for row in chain])))
    started = time.perf_counter()
    nozzles = len(fe.restore(chain[start]["checkpoint"]).duty)
    healthy = fe.replay(chain, start, horizon, None, compare_retained=True)
    empty = fe.replay(chain, start, horizon, {"start_et": 0.0, "end_et": 0.0, "thrust_scale": np.ones(nozzles), "extra_power_w": 0.0}, compare_retained=True)
    outside = fe.replay(chain, start, horizon, {"start_et": healthy["end_et"] + 1e6, "end_et": healthy["end_et"] + 2e6, "thrust_scale": np.full(nozzles, 0.5), "extra_power_w": 100.0}, compare_retained=True)
    identical = all(np.array_equal(healthy["arrays"][key], other["arrays"][key]) for other in (empty, outside) for key in fe.STEP_FIELDS)
    report = {"schema": "g1_24_fault_hook_guard_v1", "encounter": Path(args.encounter_dir).name, "start_index": start, "start_et": healthy["start_et"], "intervals": healthy["intervals"],
              "steps": healthy["steps"], "kernels": healthy["kernels"], "largest_retained_difference": {"healthy": healthy["largest_retained_difference"], "empty_window": empty["largest_retained_difference"], "outside_window": outside["largest_retained_difference"]},
              "reproduces_retained": healthy["largest_retained_difference"] == 0.0 and empty["largest_retained_difference"] == 0.0 and outside["largest_retained_difference"] == 0.0,
              "inactive_windows_bit_identical": identical, "elapsed_s": time.perf_counter() - started}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[fault guard] intervals={report['intervals']} steps={report['steps']} kernels={report['kernels']} reproduces_retained={report['reproduces_retained']} bit_identical={identical} largest={report['largest_retained_difference']} elapsed_s={report['elapsed_s']:.1f} out={args.out}", flush=True)
    return 0 if report["reproduces_retained"] and identical else 1


def run(args: argparse.Namespace) -> int:
    """Simulate this worker's share of the unit plan, skipping units already complete, with a heartbeat per unit."""
    units = [json.loads(line) for line in Path(args.plan).read_text(encoding="utf-8").splitlines() if line.strip()]
    mine = [unit for index, unit in enumerate(units) if index % args.workers == args.worker]
    rate = float(args.rate_hz)
    heartbeat = Path(args.out_dir) / "heartbeats" / f"worker_{args.worker:03d}.jsonl"
    heartbeat.parent.mkdir(parents=True, exist_ok=True)
    chains: dict[str, list] = {}
    print(f"[fault worker] worker={args.worker}/{args.workers} units={len(mine)} of {len(units)} host={socket.gethostname()} pid={os.getpid()} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    done = skipped = 0
    for unit in mine:
        destination = Path(args.out_dir) / unit["target"] / "truth" / f"{unit['unit_id']}.json"
        if destination.is_file():
            skipped += 1
            continue
        began = time.perf_counter()
        chain = chains.setdefault(unit["encounter_dir"], fe.encounter_chain(Path(unit["encounter_dir"])))
        command = json.loads(Path(unit["command_path"]).read_text(encoding="utf-8")) if unit.get("command_path") else None
        core = fe.restore(chain[unit["start_index"]]["checkpoint"])
        window = fe.fault_window(command, core, float(core.et))
        truth = fe.replay(chain, unit["start_index"], float(unit["horizon_s"]), window, compare_retained=unit["kind"] == "healthy")
        event = fe.command_event(command, truth["start_et"])
        if event is not None:
            truth["events"] = [*truth["events"], event]
        inertial, state = truth_tables(truth, rate, float(args.state_hz))
        inertial_path = destination.with_name(f"{unit['unit_id']}.inertial.parquet")
        state_path = destination.with_name(f"{unit['unit_id']}.state.parquet")
        inertial_digest, state_digest = fe.write_parquet_atomic(inertial_path, inertial), fe.write_parquet_atomic(state_path, state)
        record = {k: v for k, v in truth.items() if k != "arrays"}
        faulted_on = None
        if window and "thrust_scale" in window:
            nozzle = int(np.argmin(window["thrust_scale"]))
            inside = (truth["arrays"]["et"] >= window["start_et"]) & (truth["arrays"]["et"] < window["end_et"])
            faulted_on = float(truth["arrays"]["thrust_on"][inside, nozzle].mean()) if inside.any() else 0.0
        # records name the encounter by its identifier and the command relative to the output root, never a private run root
        recorded = {**unit, "encounter_dir": Path(unit["encounter_dir"]).name}
        if unit.get("command_path"):
            recorded["command_path"] = os.path.relpath(unit["command_path"], Path(args.out_dir).parent)
        record.update(unit=recorded, window={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in (window or {}).items()}, faulted_nozzle_duty_in_window=faulted_on,
                      inertial_parquet=inertial_path.name, inertial_parquet_sha256=inertial_digest, state_parquet=state_path.name, state_parquet_sha256=state_digest,
                      inertial_rows=int(len(inertial["t_s"])), state_rows=int(len(state["t_s"])), inertial_hz=rate, state_hz=float(args.state_hz), elapsed_s=time.perf_counter() - began, worker=args.worker)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        temporary.replace(destination)
        done += 1
        beat = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "worker": args.worker, "unit": unit["unit_id"], "status": truth["status"], "intervals": truth["intervals"],
                "elapsed_s": record["elapsed_s"], "done": done, "skipped": skipped, "remaining": len(mine) - done - skipped}
        with heartbeat.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(beat) + "\n")
        print(f"[fault worker] worker={args.worker} unit={unit['unit_id']} status={truth['status']} intervals={truth['intervals']} inertial_rows={record['inertial_rows']} duty={faulted_on} elapsed_s={record['elapsed_s']:.1f} done={done} remaining={beat['remaining']}", flush=True)
    print(f"[fault worker done] worker={args.worker} done={done} skipped={skipped}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("guard", help="reproduce retained intervals with the fault hook inactive")
    g.add_argument("--encounter-dir", type=Path, required=True)
    g.add_argument("--start-index", type=int, required=True)
    g.add_argument("--intervals", type=int, default=int(os.environ.get("DT_FAULT_GUARD_INTERVALS", "24")))
    g.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="simulate one worker's share of a unit plan")
    r.add_argument("--plan", type=Path, required=True)
    r.add_argument("--worker", type=int, required=True)
    r.add_argument("--workers", type=int, required=True)
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--rate-hz", type=float, required=True, help="the inertial sample rate the fast truth table is resampled at")
    r.add_argument("--state-hz", type=float, required=True, help="the rate of the attitude, relative-state and resource table")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("OBS_ENCOUNTER_KERNEL", "numba")
    return guard(args) if args.command == "guard" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
