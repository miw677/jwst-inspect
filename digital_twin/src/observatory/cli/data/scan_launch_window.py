"""Survey launch epochs for the VERITAS Earth to JWST leg: python -m observatory.data scan launch_window --attempt R --start 2026-07-01 --days 60 --step-minutes 30."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from observatory.ascent_record import reconstruct, separation_barycentric
from observatory.cli.data.prepare_veritas_adapter import current_adapter
from observatory.common import atomic_json, knob, sha256, utc
from observatory.ephemeris import Reference
from observatory.mission_legs import LegDynamics, ballistic_survey, lambert_survey, station_clearance, vehicle_from_engineering

SCHEMA = "observatory-launch-window-scan-v1"
_WORKER = {}


def load_world(root):
    root = Path(root).resolve()
    configuration = json.loads((root / "outputs/config.json").read_text())
    reference = Reference(root, configuration)
    engineering = json.loads(Path(current_adapter(root)["engineering"]).read_text())
    specification = json.loads((study / "config/observatory/veritas_engineering.json").read_text())
    encounter = json.loads((study / "config/observatory/encounter_jwst.json").read_text())
    vehicle = vehicle_from_engineering(engineering, specification)
    return root, reference, engineering, vehicle, encounter


def worker_init(root, target, arrival_window_s, method="ballistic"):
    root, reference, engineering, vehicle, encounter = load_world(root)
    _WORKER.update(
        method=method,
        root=root,
        reference=reference,
        vehicle=vehicle,
        dynamics=LegDynamics(reference, root, vehicle),
        clearance=station_clearance(reference, target, engineering, encounter)["clearance_m"],
        target=target,
        window=arrival_window_s,
    )


def survey_one(candidate):
    """One launch epoch and azimuth: reconstruct the ascent, coast the separation state, report the closest station pass."""
    launch_utc, azimuth = candidate
    w = _WORKER
    started = time.perf_counter()
    try:
        r = reconstruct(w["root"], w["reference"], launch_utc, azimuth, w["vehicle"]["initial_mass_kg"], quiet=True)
        start = separation_barycentric(w["reference"], r)
        if w["method"] == "lambert":
            # the injection the stage would add on a two-body arc to the station, per arrival epoch: no propagation, so a day of launch times costs seconds
            best = lambert_survey(
                w["dynamics"], r["separation_et"], start, w["target"], w["clearance"], w["window"], knob("OBS_LAUNCH_WINDOW_LAMBERT_STEP_S", 86400.0)
            )
            best = {key: value for key, value in best.items() if key not in ("grid", "status")}
            best["miss_m"] = 0.0
            best["relative_speed_m_s"] = best["arrival_relative_speed_m_s"]
        else:
            best = ballistic_survey(
                w["dynamics"],
                r["separation_et"],
                start,
                w["vehicle"]["initial_mass_kg"],
                w["target"],
                w["clearance"],
                w["window"],
                knob("OBS_LEG_SAMPLE_S", 600.0),
            )
        return {
            "launch_utc": launch_utc,
            "azimuth_deg": float(azimuth),
            "separation_et": float(r["separation_et"]),
            "separation_utc": w["reference"].clock(float(r["separation_et"]))["utc"],
            "apogee_altitude_m": float(r["elements"]["apoapsis_radius_m"] - r["earth_radius"]),
            "inclination_equatorial_deg": float(r["elements"]["inclination_equatorial_deg"]),
            "status": "surveyed",
            **best,
            "arrival_utc": w["reference"].clock(best["epoch_et"])["utc"],
            "wall_s": time.perf_counter() - started,
        }
    except Exception as exc:
        return {
            "launch_utc": launch_utc,
            "azimuth_deg": float(azimuth),
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": time.perf_counter() - started,
        }


def candidates(start, days, step_minutes, azimuths):
    first = datetime.fromisoformat(start)
    count = int(days * 24 * 60 / step_minutes)
    for k in range(count):
        stamp = (first + timedelta(minutes=k * step_minutes)).isoformat(timespec="seconds")
        for azimuth in azimuths:
            yield (stamp, float(azimuth))


def main(root, target, start, days, step_minutes, azimuths, arrival_days, workers, output, method="ballistic"):
    root = Path(root).resolve()
    rows = list(candidates(start, days, step_minutes, azimuths))
    window = (float(arrival_days[0]) * 86400.0, float(arrival_days[1]) * 86400.0)
    identity = {
        "method": method,
        "target": target,
        "start": start,
        "days": days,
        "step_minutes": step_minutes,
        "azimuths": list(map(float, azimuths)),
        "arrival_days": list(map(float, arrival_days)),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    output = Path(output) if output else root / "outputs/mission/veritas_mission_v1/launch_window" / key
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"Launch window scan start target={target} candidates={len(rows)} start={start} days={days} step_minutes={step_minutes} azimuths={azimuths} arrival_days={arrival_days} workers={workers} output={output}",
        flush=True,
    )
    began = time.perf_counter()
    results = []
    partial = output / "launch_window.partial.jsonl"
    with partial.open("w") as stream, ProcessPoolExecutor(max_workers=workers, initializer=worker_init, initargs=(str(root), target, window, method)) as pool:
        for index, row in enumerate(pool.map(survey_one, rows, chunksize=4), start=1):
            results.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if index % max(1, len(rows) // 40) == 0 or index == len(rows):
                surveyed = [r for r in results if r["status"] == "surveyed"]
                best = min(surveyed, key=lambda r: r["delta_v_estimate_m_s"]) if surveyed else None
                print(
                    f"Launch window scan progress {index}/{len(rows)} elapsed_s={time.perf_counter() - began:.0f} failed={len(results) - len(surveyed)} best_estimate_m_s={best['delta_v_estimate_m_s'] if best else float('nan'):.1f} best_launch={best['launch_utc'] if best else None} best_miss_km={best['miss_m'] / 1e3 if best else float('nan'):.0f}",
                    flush=True,
                )
    surveyed = sorted((r for r in results if r["status"] == "surveyed"), key=lambda r: r["delta_v_estimate_m_s"])
    if not surveyed:
        raise RuntimeError("no launch candidate could be surveyed")
    record = {
        "schema": SCHEMA,
        "utc": utc(),
        "identity": identity,
        "candidates": len(rows),
        "surveyed": len(surveyed),
        "failed": len(rows) - len(surveyed),
        "best": surveyed[0],
        "ranked": surveyed[: int(knob("OBS_LAUNCH_WINDOW_RANKED", 25))],
        "all": results,
        "estimate_rule": (
            "lambert: the two-body injection the stage adds plus the arrival relative speed the inspector nulls, per arrival epoch on the window grid; the Sun's tide is what the full-model Newton removes"
            if method == "lambert"
            else "ballistic: midcourse a day after separation absorbs the miss over the remaining time of flight; the arrival burn nulls the relative speed; both linear, both upper bounds only for the ranking"
        ),
        "elapsed_s": time.perf_counter() - began,
        "implementation_sha256": sha256(__file__),
    }
    atomic_json(output / "launch_window.json", record)
    print(
        f"Launch window scan done surveyed={len(surveyed)} failed={record['failed']} best_launch={surveyed[0]['launch_utc']} azimuth={surveyed[0]['azimuth_deg']} arrival={surveyed[0]['arrival_utc']} miss_km={surveyed[0]['miss_m'] / 1e3:.0f} relative_speed_m_s={surveyed[0]['relative_speed_m_s']:.1f} estimate_m_s={surveyed[0]['delta_v_estimate_m_s']:.1f} elapsed_s={record['elapsed_s']:.0f} path={output / 'launch_window.json'}",
        flush=True,
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--target", default="JWST")
    parser.add_argument("--start", required=True, help="first launch epoch, UTC ISO text")
    parser.add_argument("--days", type=float, required=True, help="span of launch epochs after --start")
    parser.add_argument("--step-minutes", type=float, default=knob("OBS_LAUNCH_WINDOW_STEP_MIN", 30.0))
    parser.add_argument("--azimuth-deg", type=float, action="append", help="launch azimuths to survey; repeat the flag")
    parser.add_argument("--arrival-days", type=float, nargs=2, default=(knob("OBS_LEG_A_ARRIVAL_MIN_DAYS", 20.0), knob("OBS_LEG_A_ARRIVAL_MAX_DAYS", 45.0)))
    parser.add_argument("--workers", type=int, default=knob("OBS_LAUNCH_WINDOW_WORKERS", 8))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--method",
        choices=("ballistic", "lambert"),
        default="ballistic",
        help="ballistic coast survey, or the two-body Lambert injection cost per arrival epoch",
    )
    args = parser.parse_args()
    azimuths = args.azimuth_deg or [knob("OBS_ASCENT_AZIMUTH_DEG", 90.0)]
    main(args.attempt, args.target, args.start, args.days, args.step_minutes, azimuths, args.arrival_days, args.workers, args.output, args.method)
