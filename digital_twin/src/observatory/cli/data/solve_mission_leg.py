"""Solve one VERITAS mission leg as finite burns with an independent replay: leg_a from the recorded ascent (--launch-window, --arrival-scan), leg_b and leg_c from the previous leg's arrival (--from-leg, --dwell-days, --arrival-utc or --arrival-scan)."""

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.ascent_record import build, reconstruct, separation_barycentric
from observatory.cli.data.prepare_veritas_adapter import current_adapter
from observatory.common import atomic_json, knob, sha256, utc
from observatory.ephemeris import Reference
from observatory.mission_legs import (
    STANDARD_GRAVITY_M_S2,
    LegDynamics,
    burn_duration,
    capture_station,
    impulsive_pass,
    lambert_injection,
    leg_definition,
    return_survey,
    solve_leg,
    station_clearance,
    station_state,
    upper_stage_burn,
    vehicle_from_engineering,
)

# the allocation line each inspector burn is measured against, per leg and burn name
ALLOCATION_LINES = {
    ("leg_a", "arrival"): "leg_a_midcourse",
    ("leg_a", "midcourse"): "leg_a_midcourse",
    ("leg_b", "departure"): "leg_b_hop",
    ("leg_b", "arrival"): "leg_b_hop",
    ("leg_c", "departure"): "leg_c_departure",
    ("leg_c", "capture"): "earth_capture",
}

SCHEMA = "observatory-mission-leg-run-v1"
SCAN_SCHEMA = "observatory-mission-leg-arrival-scan-v1"
_WORKER = {}


def load_world(root):
    root = Path(root).resolve()
    configuration = json.loads((root / "outputs/config.json").read_text())
    reference = Reference(root, configuration)
    engineering = json.loads(Path(current_adapter(root)["engineering"]).read_text())
    specification = json.loads((study / "config/observatory/veritas_engineering.json").read_text())
    vehicle = vehicle_from_engineering(engineering, specification)
    return root, reference, engineering, vehicle


def leg_a(root, reference, engineering, vehicle, launch_utc, azimuth_deg, arrival_et, target):
    """Leg A: the separation state of the recorded ascent to the JWST station, a midcourse burn a day out and an arrival burn that ends before the station."""
    encounter = json.loads((study / "config/observatory/encounter_jwst.json").read_text())
    ascent_dir = (
        root
        / "outputs/mission/veritas_mission_v1/ascent"
        / hashlib.sha256(
            json.dumps({"launch_utc": launch_utc, "azimuth_deg": azimuth_deg, "payload_mass_kg": vehicle["initial_mass_kg"]}, sort_keys=True).encode()
        ).hexdigest()[:12]
    )
    record_path = ascent_dir / "ascent.json"
    if record_path.is_file():
        ascent = json.loads(record_path.read_text())
        if abs(float(ascent["injection_extension"]["payload_mass_kg"]) - vehicle["initial_mass_kg"]) > knob("OBS_LEG_PAYLOAD_MASS_TOL_KG", 1e-6):
            raise RuntimeError(f"ascent record {record_path} was flown with another payload mass than the vehicle now declares")
        print(f"Ascent record reused path={record_path} separation_utc={ascent['separation']['utc']}", flush=True)
    else:
        ascent = build(root, reference, launch_utc, azimuth_deg, vehicle["initial_mass_kg"], ascent_dir)
    reconstruction = reconstruct(root, reference, launch_utc, azimuth_deg, vehicle["initial_mass_kg"], quiet=True)
    start = separation_barycentric(reference, reconstruction)
    if abs(reconstruction["separation_et"] - ascent["separation"]["tdb_et_s"]) > knob("OBS_LEG_ASCENT_EPOCH_TOL_S", 1e-6):
        raise RuntimeError("the written ascent record and its in-memory reconstruction disagree on the separation epoch")
    clearance = station_clearance(reference, target, engineering, encounter)
    injection = bool(knob("OBS_LEG_A_INJECTION_TARGETING", 1))
    # the arrival burn ends the offset before arrival whatever its length, as leg_b's does
    offsets = {"arrival": (-float(knob("OBS_LEG_ARRIVAL_BURN_OFFSET_S", 6 * 3600.0)), "end")}
    # the launch vehicle targets the injection: the ballistic separation state misses the station by hundreds of thousands of kilometres and that error belongs to the upper stage; a nominal solve has no injection error left for a midcourse to correct, so the midcourse is a targeting unknown only without the stage (a day after the stage burn it is degenerate with it and the Newton step oscillates)
    if not injection or bool(knob("OBS_LEG_A_MIDCOURSE_TARGETING", 0)):
        offsets["midcourse"] = float(knob("OBS_LEG_MIDCOURSE_OFFSET_S", 86400.0))
    leg = leg_definition(
        "leg_a",
        reference,
        reconstruction["separation_et"],
        start,
        vehicle["initial_mass_kg"],
        target,
        arrival_et,
        clearance,
        vehicle["engine"],
        offsets,
        injection=injection,
    )
    leg["ascent"] = {"path": str(record_path), "sha256": sha256(record_path), "launch_utc": launch_utc, "azimuth_deg": float(azimuth_deg)}
    if injection and bool(knob("OBS_LEG_A_LAMBERT_SEED", 1)):
        # the two-body arc to the station fixes the injection's plane and energy; from zero the Newton must rotate the departure asymptote through the perigee's ill-conditioned linearization
        dynamics = LegDynamics(reference, root, vehicle)
        seed = lambert_injection(dynamics, float(leg["start"]["tdb_et_s"]), start, target, arrival_et, clearance["clearance_m"])
        leg["initial_delta_v_m_s"] = list(seed["injection_m_s"]) + [0.0] * (3 * (len(leg["burns"]) - 1))
        leg["lambert_seed"] = seed
    leg["midcourse_allocation"] = (
        "leg_a_midcourse allocation reserved for injection dispersions; the nominal deterministic leg does not exercise it"
        if "midcourse" not in offsets
        else "exercised"
    )
    return leg


def previous_arrival(previous_record):
    """The state a leg departs from: the previous leg's arrival mass and epoch, read from its passed record."""
    record = json.loads(Path(previous_record).read_text())
    if record.get("status") != "passed":
        raise RuntimeError(f"previous leg {previous_record} did not pass; a chained leg needs a passed record")
    return record


def departure_mass(vehicle, previous):
    """The mass a chained leg starts with: the previous arrival mass, or on a sizing pass the assumed load less everything the earlier legs used."""
    used = float(previous["start"]["mass_kg"]) - float(previous["arrival"]["mass_kg"]) + float(previous.get("origin", {}).get("used_before_kg", 0.0))
    if vehicle.get("sizing_load_kg"):
        return vehicle["dry_mass_kg"] + vehicle["hydrazine_kg"] - used, used
    return float(previous["arrival"]["mass_kg"]), used


def leg_b(root, reference, engineering, vehicle, previous, dwell_s, arrival_et, target):
    """Leg B: from the JWST station after the dwell to the Roman station, a departure burn an hour out and an arrival burn that ends before the station."""
    encounter = json.loads((study / f"config/observatory/encounter_{target.lower()}.json").read_text())
    dynamics = LegDynamics(reference, root, vehicle)
    departure_et = float(previous["arrival"]["tdb_et_s"]) + float(dwell_s)
    origin = previous["arrival"]["target"]
    start = station_state(dynamics, origin, departure_et, float(previous["arrival"]["clearance_m"]))
    clearance = station_clearance(reference, target, engineering, encounter)
    # the departure burn starts at its epoch and the arrival burn ends at its epoch, so a burn of hours never spills over the leg boundary
    offsets = {
        "departure": (float(knob("OBS_LEG_DEPARTURE_OFFSET_S", 3600.0)), "start"),
        "arrival": (-float(knob("OBS_LEG_ARRIVAL_BURN_OFFSET_S", 6 * 3600.0)), "end"),
    }
    mass, used = departure_mass(vehicle, previous)
    leg = leg_definition("leg_b", reference, departure_et, start, mass, target, arrival_et, clearance, vehicle["engine"], offsets)
    leg["origin"] = {"station": origin, "clearance_m": float(previous["arrival"]["clearance_m"]), "dwell_s": float(dwell_s), "previous_leg": previous["name"], "used_before_kg": used}
    if vehicle.get("sizing_load_kg"):
        leg["sizing_load_kg"] = vehicle["sizing_load_kg"]
    return leg


def leg_c(root, reference, engineering, vehicle, previous, dwell_s):
    """Leg C: from the Roman station after the dwell to the Earth capture station, a departure burn an hour out and the capture burn into the declared capture orbit that ends before perigee. A full-model ballistic survey over departure burns fixes the perigee direction, the orbit plane and the arrival epoch."""
    specification = json.loads((study / "config/observatory/veritas_engineering.json").read_text())
    capture = specification["transfer_propulsion"]["capture_orbit"]
    dynamics = LegDynamics(reference, root, vehicle)
    departure_et = float(previous["arrival"]["tdb_et_s"]) + float(dwell_s)
    origin = previous["arrival"]["target"]
    start = station_state(dynamics, origin, departure_et, float(previous["arrival"]["clearance_m"]))
    arrival = {
        "kind": "earth_capture",
        "perigee_altitude_m": float(capture["perigee_altitude_m"]["value"]),
        "apogee_altitude_m": float(capture["apogee_altitude_m"]["value"]),
        "basis": capture["basis"],
    }
    mass, used = departure_mass(vehicle, previous)
    offsets = {"departure": (float(knob("OBS_LEG_DEPARTURE_OFFSET_S", 3600.0)), "start")}
    survey = return_survey(
        dynamics, departure_et, start, mass, arrival, float(knob("OBS_LEG_RETURN_WINDOW_S", 60 * 86400.0)), burn_et=departure_et + offsets["departure"][0], engine=vehicle["engine"]
    )
    arrival.update({key: survey[key] for key in ("perigee_direction", "orbit_normal")})
    # the capture burn is centred on the perigee and the leg ends a margin later, on the captured orbit, so the whole burn lies inside the leg
    perigee_et = float(survey["closest_approach_et"])
    arrival["perigee_et"] = perigee_et
    # the capture seed is the velocity gap at the surveyed perigee between the arriving coast and the capture station
    station = capture_station(dynamics, arrival, perigee_et) - dynamics.body_state("Earth", perigee_et)
    capture_seed = station[3:] - np.asarray(survey["arriving_velocity_m_s"])
    # the leg ends this far past the perigee so the centred capture burn fits as the solve grows it: the solved capture has come out near twice the seed
    # (v3 leg_c: seed 67.5 m/s and 4306 s, solved 126.2 m/s and 7731 s against a 4000 s margin), so the margin is the whole seeded duration times the factor, never under the floor
    seed_mass = mass * np.exp(-float(np.linalg.norm(survey["departure_m_s"])) / (vehicle["engine"]["specific_impulse_s"] * STANDARD_GRAVITY_M_S2))
    seed_duration = burn_duration(float(np.linalg.norm(capture_seed)), seed_mass, vehicle["engine"])
    margin = max(float(knob("OBS_LEG_CAPTURE_MARGIN_S", 4000.0)), seed_duration * float(knob("OBS_LEG_CAPTURE_MARGIN_FACTOR", 1.5)))
    print(f"Leg leg_c capture seed {np.linalg.norm(capture_seed):.1f} m/s burns {seed_duration:.0f} s on {seed_mass:.2f} kg; leg ends {margin:.0f} s after the perigee", flush=True)
    offsets["capture"] = (-margin, "center")
    leg = leg_definition("leg_c", reference, departure_et, start, mass, "Earth", perigee_et + margin, arrival, vehicle["engine"], offsets)
    leg["origin"] = {"station": origin, "clearance_m": float(previous["arrival"]["clearance_m"]), "dwell_s": float(dwell_s), "previous_leg": previous["name"], "used_before_kg": used}
    leg["initial_delta_v_m_s"] = list(survey["departure_m_s"]) + capture_seed.tolist()
    leg["return_survey"] = survey
    if vehicle.get("sizing_load_kg"):
        leg["sizing_load_kg"] = vehicle["sizing_load_kg"]
    return leg


def build_leg(w, leg_name, candidate):
    """One leg definition for a scan or solve candidate: leg_a from (launch_utc, azimuth_deg, arrival_et), the chained legs from (dwell_s, arrival_et)."""
    if leg_name == "leg_a":
        launch_utc, azimuth_deg, arrival_et = candidate
        return leg_a(w["root"], w["reference"], w["engineering"], w["vehicle"], launch_utc, float(azimuth_deg), float(arrival_et), w["target"])
    if leg_name == "leg_b":
        dwell_s, arrival_et = candidate
        return leg_b(w["root"], w["reference"], w["engineering"], w["vehicle"], w["previous"], float(dwell_s), float(arrival_et), w["target"])
    if leg_name == "leg_c":
        (dwell_s,) = candidate
        return leg_c(w["root"], w["reference"], w["engineering"], w["vehicle"], w["previous"], float(dwell_s))
    raise ValueError(f"unknown leg {leg_name}")


def scan_worker_init(root, target, leg_name="leg_a", previous_record=None):
    root, reference, engineering, vehicle = load_world(root)
    previous = previous_arrival(previous_record) if previous_record else None
    _WORKER.update(
        root=root, reference=reference, engineering=engineering, vehicle=vehicle, target=target, leg_name=leg_name, previous=previous, dynamics=LegDynamics(reference, root, vehicle)
    )


def candidate_row(leg_name, candidate):
    if leg_name == "leg_a":
        launch_utc, azimuth_deg, arrival_et = candidate
        return {"launch_utc": launch_utc, "azimuth_deg": float(azimuth_deg), "arrival_et": float(arrival_et)}
    if leg_name == "leg_c":
        (dwell_s,) = candidate
        return {"dwell_s": float(dwell_s)}
    dwell_s, arrival_et = candidate
    return {"dwell_s": float(dwell_s), "arrival_et": float(arrival_et)}


def scan_one(candidate):
    """One candidate: build the leg to that arrival epoch and run the impulsive pass; the inspector's own correction is the ranking."""
    w = _WORKER
    started = time.perf_counter()
    row = candidate_row(w["leg_name"], candidate)
    try:
        leg = build_leg(w, w["leg_name"], candidate)
        row["arrival_et"] = float(leg["arrival"]["tdb_et_s"])
        result = impulsive_pass(w["dynamics"], leg)
        return {
            **row,
            "arrival_utc": w["reference"].clock(row["arrival_et"])["utc"],
            "flight_days": (row["arrival_et"] - float(leg["start"]["tdb_et_s"])) / 86400.0,
            "status": "converged" if result["converged"] else "unconverged",
            "stage_delta_v_m_s": result["stage_delta_v_m_s"],
            "inspector_delta_v_m_s": result["inspector_delta_v_m_s"],
            "iterations": len(result["history"]),
            "final_residual": {k: result["history"][-1][k] for k in ("position_residual_m", "velocity_residual_m_s")},
            "parameters_m_s": result["parameters"].tolist(),
            "wall_s": time.perf_counter() - started,
        }
    except Exception as exc:
        return {**row, "status": "failed", "error": f"{type(exc).__name__}: {exc}", "wall_s": time.perf_counter() - started}


def arrival_scan(root, reference, vehicle, candidates, identity, target, output, workers, leg_name="leg_a", previous_record=None):
    """Solve the impulsive leg for every candidate and rank by the inspector's own correction; every point is kept. Leg A candidates are (launch_utc, azimuth_deg, arrival_et); chained legs take (dwell_s, arrival_et)."""
    print(f"Leg {leg_name} arrival scan start points={len(candidates)} identity={json.dumps(identity)} workers={workers} output={output}", flush=True)
    began = time.perf_counter()
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    partial = output / "arrival_scan.partial.jsonl"
    # the parent has SPICE kernels open; a forked child would share their file offsets and CSPICE dies in daffa, so every worker starts fresh
    context = multiprocessing.get_context("spawn")
    with (
        partial.open("w") as stream,
        ProcessPoolExecutor(
            max_workers=workers, mp_context=context, initializer=scan_worker_init, initargs=(str(root), target, leg_name, previous_record)
        ) as pool,
    ):
        for row in pool.map(scan_one, candidates):
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            done = len(rows)
            best = min((r for r in rows if r["status"] == "converged"), key=lambda r: r["inspector_delta_v_m_s"], default=None)
            print(
                f"Leg {leg_name} arrival scan progress {done}/{len(candidates)} elapsed_s={time.perf_counter() - began:.0f} last={row.get('launch_utc', row.get('dwell_s'))} last_days={row.get('flight_days', float('nan')):.1f} last_status={row['status']} last_inspector_m_s={row.get('inspector_delta_v_m_s', float('nan')):.2f} best={best.get('launch_utc', best.get('dwell_s')) if best else None} best_days={best['flight_days'] if best else None} best_inspector_m_s={best['inspector_delta_v_m_s'] if best else None}",
                flush=True,
            )
    converged = [r for r in rows if r["status"] == "converged"]
    if not converged:
        raise RuntimeError(f"no arrival epoch converged; first failure {next((r for r in rows if r['status'] != 'converged'), None)}")
    best = min(converged, key=lambda r: r["inspector_delta_v_m_s"])
    record = {
        "schema": SCAN_SCHEMA,
        "utc": utc(),
        "leg": leg_name,
        "identity": identity,
        "ranking": "smallest inspector delta-v among converged impulsive solves; the stage's injection correction is reported beside it and is the launch vehicle's cost",
        "points": rows,
        "converged": len(converged),
        "failed": len(rows) - len(converged),
        "best": best,
        "elapsed_s": time.perf_counter() - began,
        "implementation_sha256": sha256(__file__),
    }
    atomic_json(output / "arrival_scan.json", record)
    partial.unlink()
    print(
        f"Leg {leg_name} arrival scan done converged={len(converged)} failed={record['failed']} best={best.get('launch_utc', best.get('dwell_s'))} best_flight_days={best['flight_days']:.1f} best_arrival={best['arrival_utc']} inspector_m_s={best['inspector_delta_v_m_s']:.2f} stage_m_s={best['stage_delta_v_m_s']:.2f} elapsed_s={record['elapsed_s']:.0f} path={output / 'arrival_scan.json'}",
        flush=True,
    )
    return record


def solve_and_record(root, reference, vehicle, leg, leg_name, output, scan_record=None, scan_dir=None):
    """Write the definition, solve the leg, and write the run receipt with every inspector burn measured against its allocation line."""
    if scan_record is not None:
        leg["initial_delta_v_m_s"] = scan_record["best"]["parameters_m_s"]
        leg["arrival_scan"] = {"path": str(scan_dir / "arrival_scan.json"), "sha256": sha256(scan_dir / "arrival_scan.json"), "best": scan_record["best"]}
    key = hashlib.sha256(json.dumps({k: leg[k] for k in ("start", "arrival", "burns", "engine")}, sort_keys=True, default=str).encode()).hexdigest()[:12]
    output = Path(output) if output else root / "outputs/mission/veritas_mission_v1/legs" / leg_name / key
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "leg_definition.json", leg)
    dynamics = LegDynamics(reference, root, vehicle)
    began = time.perf_counter()
    record = solve_leg(dynamics, leg, output, root=root)
    allocation = vehicle["delta_v_allocation_m_s"]
    lines = {}
    for burn in record["burns"]:
        if upper_stage_burn(burn):
            continue
        line = ALLOCATION_LINES[(leg_name, burn["name"])]
        lines.setdefault(line, {"allocation_m_s": float(allocation[line]), "burns": [], "delta_v_m_s": 0.0})
        lines[line]["burns"].append(burn["name"])
        lines[line]["delta_v_m_s"] += float(burn["delta_v_m_s"])
    for line in lines.values():
        line["within_allocation"] = bool(line["delta_v_m_s"] <= line["allocation_m_s"])
    run = {
        "schema": SCHEMA,
        "utc": utc(),
        "leg": leg_name,
        "definition": str(output / "leg_definition.json"),
        "record": str(output / "leg.json"),
        "status": record["status"],
        "delta_v_total_m_s": record["delta_v_total_m_s"],
        "upper_stage_delta_v_m_s": record["upper_stage_delta_v_m_s"],
        "propellant_used_kg": record["propellant_used_kg"],
        "budget": {"lines": lines, "within_allocation": all(line["within_allocation"] for line in lines.values()), "capability_m_s": vehicle["delta_v_capability_m_s"]},
        "elapsed_s": time.perf_counter() - began,
        "implementation_sha256": sha256(__file__),
    }
    atomic_json(output / "run.json", run)
    print(
        f"Leg run done leg={leg_name} status={record['status']} delta_v_total_m_s={record['delta_v_total_m_s']:.3f} upper_stage_delta_v_m_s={record['upper_stage_delta_v_m_s']:.3f} lines={json.dumps({k: (round(v['delta_v_m_s'], 2), v['allocation_m_s'], v['within_allocation']) for k, v in lines.items()})} propellant_kg={record['propellant_used_kg']:.4f} path={output}",
        flush=True,
    )
    return run


def chained_leg(root, leg_name, previous_record, dwell_days, arrival_utc, target, output, scan, scan_step_days, workers):
    """Solve leg_b or leg_c from the previous leg's passed record: the dwell fixes the departure, the arrival is given or scanned."""
    root, reference, engineering, vehicle = load_world(root)
    previous = previous_arrival(previous_record)
    if not dwell_days:
        raise SystemExit("--dwell-days is required for a chained leg")
    dwells = [float(value) for value in dwell_days]
    scan_record = scan_dir = None
    if scan:
        # the porkchop over dwell and flight time: every dwell in the list against every arrival on the grid, ranked by the inspector's correction
        grid = np.arange(float(scan[0]), float(scan[1]) + 1e-9, float(scan_step_days))
        arrival_of = lambda dwell, days: float(previous["arrival"]["tdb_et_s"]) + dwell * 86400.0 + days * 86400.0  # noqa: E731
        if leg_name == "leg_c":
            # the return leg's arrival epoch is the closest approach its ballistic survey finds; the scan runs over the dwell alone
            candidates = [(dwell * 86400.0,) for dwell in dwells]
        else:
            candidates = [(dwell * 86400.0, arrival_of(dwell, days)) for dwell in dwells for days in grid]
        identity = {"leg": leg_name, "previous_leg": str(previous_record), "previous_sha256": sha256(previous_record), "dwell_days": dwells, "target": target, "arrival_days": list(map(float, scan)), "step_days": float(scan_step_days)}
        scan_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
        scan_dir = root / "outputs/mission/veritas_mission_v1/legs" / leg_name / "arrival_scan" / scan_key
        if (scan_dir / "arrival_scan.json").is_file():
            scan_record = json.loads((scan_dir / "arrival_scan.json").read_text())
            print(f"Leg {leg_name} arrival scan reused path={scan_dir / 'arrival_scan.json'} best_flight_days={scan_record['best']['flight_days']:.1f}", flush=True)
        else:
            scan_record = arrival_scan(root, reference, vehicle, candidates, identity, target, scan_dir, workers, leg_name=leg_name, previous_record=str(previous_record))
        arrival_et = float(scan_record["best"]["arrival_et"])
        dwell_s = float(scan_record["best"]["dwell_s"])
    elif leg_name == "leg_c":
        if len(dwells) != 1:
            raise SystemExit("leg_c without a scan takes exactly one --dwell-days value")
        dwell_s, arrival_et = dwells[0] * 86400.0, None
    elif arrival_utc:
        if len(dwells) != 1:
            raise SystemExit("--arrival-utc takes exactly one --dwell-days value")
        arrival_et = reference.epoch(arrival_utc)
        dwell_s = dwells[0] * 86400.0
    else:
        raise SystemExit("a chained leg needs --arrival-utc or --arrival-scan")
    w = {"root": root, "reference": reference, "engineering": engineering, "vehicle": vehicle, "previous": previous, "target": target}
    leg = build_leg(w, leg_name, (dwell_s,) if leg_name == "leg_c" else (dwell_s, arrival_et))
    print(f"Leg {leg_name} departs {leg['start']['utc']} from the {leg['origin']['station']} station after a {dwell_s / 86400.0:.1f} day dwell, arrives {leg['arrival']['utc']} mass_kg={leg['start']['mass_kg']:.3f}", flush=True)
    return solve_and_record(root, reference, vehicle, leg, leg_name, output, scan_record, scan_dir)


def main(
    root,
    leg_name,
    launch_window,
    launch_utc,
    azimuth_deg,
    arrival_utc,
    target,
    output,
    scan=None,
    scan_step_days=None,
    workers=None,
    launches_per_day=None,
    launch_days=None,
):
    root, reference, engineering, vehicle = load_world(root)
    ranked_launches = []
    if launch_window is not None:
        window = json.loads(Path(launch_window).read_text())
        best = window["best"]
        launch_utc = launch_utc or best["launch_utc"]
        azimuth_deg = best["azimuth_deg"] if azimuth_deg is None else azimuth_deg
        arrival_et = reference.epoch(arrival_utc) if arrival_utc else float(best["epoch_et"])
        if launches_per_day:
            # the porkchop: the cheapest surveyed launches of each of the best days, so the full model sees the daily alignment and not one hour's guess
            surveyed = sorted((row for row in window["all"] if row["status"] == "surveyed"), key=lambda row: row["delta_v_estimate_m_s"])
            seen = {}
            for row in surveyed:
                day = row["launch_utc"][:10]
                if day not in seen and len(seen) >= int(launch_days or len(surveyed)):
                    continue
                if seen.get(day, 0) < launches_per_day:
                    seen[day] = seen.get(day, 0) + 1
                    ranked_launches.append((row["launch_utc"], float(row["azimuth_deg"])))
        print(
            f"Leg {leg_name} from launch window {launch_window}: launch_utc={launch_utc} azimuth_deg={azimuth_deg} arrival={reference.clock(arrival_et)['utc']} survey_estimate_m_s={best['delta_v_estimate_m_s']:.1f}",
            flush=True,
        )
    else:
        if not (launch_utc and (arrival_utc or scan)):
            raise SystemExit("either --launch-window, or --launch-utc with --arrival-utc or --arrival-scan, is required")
        azimuth_deg = knob("OBS_ASCENT_AZIMUTH_DEG", 90.0) if azimuth_deg is None else azimuth_deg
        arrival_et = reference.epoch(arrival_utc) if arrival_utc else None
    if leg_name != "leg_a":
        raise SystemExit("leg_a is the only leg that starts from the recorded ascent; solve leg_b and leg_c with --from-leg")
    scan_record = scan_dir = None
    if scan:
        launches = ranked_launches or [(launch_utc, float(azimuth_deg))]
        launches = [(lu, az, reconstruct(root, reference, lu, az, vehicle["initial_mass_kg"], quiet=True)["separation_et"]) for lu, az in launches]
        grid = np.arange(float(scan[0]), float(scan[1]) + 1e-9, float(scan_step_days))
        candidates = [(lu, float(az), float(separation_et + days * 86400.0)) for lu, az, separation_et in launches for days in grid]
        identity = {
            "launches": [{"launch_utc": lu, "azimuth_deg": float(az)} for lu, az, _ in launches],
            "target": target,
            "arrival_days": list(map(float, scan)),
            "step_days": float(scan_step_days),
        }
        scan_key = hashlib.sha256(
            json.dumps(
                {"launches": [(lu, az) for lu, az, _ in launches], "days": list(map(float, scan)), "step": float(scan_step_days), "target": target},
                sort_keys=True,
            ).encode()
        ).hexdigest()[:12]
        scan_dir = root / "outputs/mission/veritas_mission_v1/legs/leg_a/arrival_scan" / scan_key
        if (scan_dir / "arrival_scan.json").is_file():
            scan_record = json.loads((scan_dir / "arrival_scan.json").read_text())
            print(f"Leg A arrival scan reused path={scan_dir / 'arrival_scan.json'} best_flight_days={scan_record['best']['flight_days']:.1f}", flush=True)
        else:
            scan_record = arrival_scan(root, reference, vehicle, candidates, identity, target, scan_dir, workers)
        arrival_et = float(scan_record["best"]["arrival_et"])
        launch_utc = scan_record["best"]["launch_utc"]
        azimuth_deg = float(scan_record["best"]["azimuth_deg"])
    leg = leg_a(root, reference, engineering, vehicle, launch_utc, float(azimuth_deg), arrival_et, target)
    return solve_and_record(root, reference, vehicle, leg, leg_name, output, scan_record, scan_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--leg", default="leg_a")
    parser.add_argument("--launch-window", type=Path, help="launch_window.json whose best candidate fixes launch epoch, azimuth and arrival")
    parser.add_argument("--launch-utc")
    parser.add_argument("--azimuth-deg", type=float)
    parser.add_argument("--arrival-utc")
    parser.add_argument("--target", help="rendezvous target body; JWST for leg_a, Roman for leg_b, Earth for leg_c")
    parser.add_argument("--from-leg", type=Path, help="leg_b and leg_c: the previous leg's passed leg.json the departure state and mass are read from")
    parser.add_argument("--dwell-days", type=float, nargs="+", help="leg_b and leg_c: days held at the previous station before departure; several values with --arrival-scan scan every dwell")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--arrival-scan",
        type=float,
        nargs=2,
        metavar=("MIN_DAYS", "MAX_DAYS"),
        help="scan station arrival epochs this many days after separation with the impulsive pass and solve the one with the smallest inspector correction",
    )
    parser.add_argument("--scan-step-days", type=float, default=knob("OBS_LEG_A_SCAN_STEP_DAYS", 1.0))
    parser.add_argument("--workers", type=int, default=knob("OBS_LEG_A_SCAN_WORKERS", 8))
    parser.add_argument(
        "--launches-per-day",
        type=int,
        help="with --launch-window and --arrival-scan, scan the cheapest surveyed launches of each day as well (a porkchop over launch and arrival epochs)",
    )
    parser.add_argument(
        "--launch-days", type=int, help="with --launches-per-day, the number of best days (by the window's estimate) to carry into the porkchop"
    )
    args = parser.parse_args()
    if args.leg in ("leg_b", "leg_c"):
        if args.from_leg is None:
            raise SystemExit(f"{args.leg} needs --from-leg")
        chained_leg(
            args.attempt,
            args.leg,
            args.from_leg,
            args.dwell_days,
            args.arrival_utc,
            args.target or {"leg_b": "Roman", "leg_c": "Earth"}[args.leg],
            args.output,
            args.arrival_scan,
            args.scan_step_days,
            args.workers,
        )
        raise SystemExit(0)
    main(
        args.attempt,
        args.leg,
        args.launch_window,
        args.launch_utc,
        args.azimuth_deg,
        args.arrival_utc,
        args.target or "JWST",
        args.output,
        scan=args.arrival_scan,
        scan_step_days=args.scan_step_days,
        workers=args.workers,
        launches_per_day=args.launches_per_day,
        launch_days=args.launch_days,
    )
