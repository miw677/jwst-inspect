"""The connected VERITAS mission: the recorded ascent, the solved legs, the station dwells between them and the captured coast joined into one horizon with resource carry, a mission event table, propellant sizing against the load, boundary checks and a coast replay; the archive the runtime serves is built from these segments."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc
from .mission_archive import ascent_segment, build_archive_from_segments, leg_segment
from .mission_legs import STANDARD_GRAVITY_M_S2, LegDynamics, capture_orbit, propagate, replay_leg, station_state

SCHEMA = "observatory-mission-sequence-v1"


def load_leg(path):
    record = json.loads(Path(path).read_text())
    if record.get("status") != "passed":
        raise ValueError(f"leg {path} did not pass; the sequence takes only passed legs")
    return record


def dwell_segment(reference, dynamics, name, target, clearance_m, start_et, end_et, mass_kg, sample_s):
    """A kinematic hold at the target's station between two legs: the station state sampled through the dwell, mass constant. Station-keeping propellant is not modeled; the target's reference motion already carries its own maneuvers."""
    if end_et <= start_et:
        raise ValueError(f"dwell {name} must end after it starts")
    et = np.arange(float(start_et), float(end_et), float(sample_s))
    if et[-1] < end_et:
        et = np.r_[et, float(end_et)]
    state = np.array([station_state(dynamics, target, float(epoch), float(clearance_m)) for epoch in et])
    return {
        "name": name,
        "kind": f"station dwell at {target} (kinematic hold sunward of the target; the proximity encounter flies inside it)",
        "owner": "inspector",
        "et": et,
        "state": state,
        "mass_kg": np.full(len(et), float(mass_kg)),
        "state_kind": ["hold"] * len(et),
        "source": {"target": target, "clearance_m": float(clearance_m), "sample_s": float(sample_s)},
        "events": {"start_utc": reference.clock(float(start_et))["utc"], "end_utc": reference.clock(float(end_et))["utc"], "target": target},
    }


def coast_geometry(reference, coast):
    """Closest and farthest Earth and Moon distances over the recorded coast, so the record states the geometry the declared orbit met rather than implying a stable orbit."""
    earth = reference.indices["Earth"]
    moon = reference.indices["Moon"]
    distances = {"earth_km": [], "moon_km": []}
    for et, state in zip(coast["et"], coast["state"], strict=True):
        states, _ = reference.states(float(et))
        distances["earth_km"].append(float(np.linalg.norm(state[:3] - states[earth, :3])) / 1e3)
        distances["moon_km"].append(float(np.linalg.norm(state[:3] - states[moon, :3])) / 1e3)
    return {key: {"minimum": min(values), "maximum": max(values), "final": values[-1]} for key, values in distances.items()}


def coast_segment(reference, dynamics, name, start_et, state, mass_kg, duration_s, log):
    """The captured coast after the last burn: a full-model propagation with no burns, replayed independently."""
    epochs, samples, evaluations = propagate(dynamics, float(start_et), np.asarray(state, dtype=float)[:6], float(mass_kg), [], float(start_et) + float(duration_s))
    replay = replay_leg(dynamics, float(start_et), np.asarray(state, dtype=float)[:6], float(mass_kg), [], float(start_et) + float(duration_s), log)
    gap = np.abs(replay["final_state"] - samples[-1, :6])
    tolerance = (knob("OBS_LEG_REPLAY_POSITION_TOL_M", 50.0), knob("OBS_LEG_REPLAY_VELOCITY_TOL_M_S", 1e-3))
    agreement = bool(np.linalg.norm(gap[:3]) <= tolerance[0] and np.linalg.norm(gap[3:]) <= tolerance[1])
    if not agreement:
        raise RuntimeError(f"captured coast replay disagreed: position gap {np.linalg.norm(gap[:3]):.3f} m, velocity gap {np.linalg.norm(gap[3:]):.6f} m/s")
    return {
        "name": name,
        "kind": "captured coast in the declared Earth orbit (no burns)",
        "owner": "inspector",
        "et": epochs,
        "state": samples[:, :6],
        "mass_kg": samples[:, 6],
        "state_kind": ["coast"] * len(epochs),
        "source": {"replay": {"method": "RK45", "evaluations": int(replay["evaluations"]), "final_gap_position_m": float(np.linalg.norm(gap[:3])), "final_gap_velocity_m_s": float(np.linalg.norm(gap[3:])), "agreement": agreement}},
        "events": {"start_utc": reference.clock(float(start_et))["utc"], "end_utc": reference.clock(float(epochs[-1]))["utc"], "evaluations": int(evaluations)},
    }


def burn_events(reference, leg, record):
    events = []
    for burn in record["burns"]:
        end = float(burn["start_et"]) + float(burn["duration_s"])
        events.append({"event": f"{leg} {burn['name']} burn start", "et": float(burn["start_et"]), "utc": reference.clock(float(burn["start_et"]))["utc"], "owner": burn.get("owner", "inspector"), "delta_v_m_s": float(burn["delta_v_m_s"])})
        if burn["duration_s"] > 0:
            events.append({"event": f"{leg} {burn['name']} burn end", "et": end, "utc": reference.clock(end)["utc"], "owner": burn.get("owner", "inspector"), "propellant_kg": float(burn["propellant_kg"])})
    return events


def check_boundary(label, left, right, position_tol_m, velocity_tol_m_s):
    gap = np.asarray(right, dtype=float)[:6] - np.asarray(left, dtype=float)[:6]
    position, velocity = float(np.linalg.norm(gap[:3])), float(np.linalg.norm(gap[3:]))
    if position > position_tol_m or velocity > velocity_tol_m_s:
        raise RuntimeError(f"{label}: the segments do not meet; position gap {position:.3f} m, velocity gap {velocity:.6f} m/s against {position_tol_m} m and {velocity_tol_m_s} m/s")
    return {"boundary": label, "position_gap_m": position, "velocity_gap_m_s": velocity}


def propellant_sizing(engineering, records, margin):
    """The hydrazine load the solved legs need with the declared margin against the load the specification declares."""
    load = float(engineering["stores"]["hydrazine_kg"]["initial_kg"])
    dry = float(engineering["initial_wet"]["mass_kg"]) - load
    exhaust = float(engineering["transfer_propulsion"]["engine"]["specific_impulse_s"]) * STANDARD_GRAVITY_M_S2
    total = float(sum(float(record["delta_v_total_m_s"]) for record in records))
    required = dry * (np.exp(total * (1.0 + margin) / exhaust) - 1.0)
    return {
        "inspector_delta_v_m_s": total,
        "margin": margin,
        "dry_mass_for_legs_kg": dry,
        "required_load_kg": float(required),
        "declared_load_kg": load,
        "sufficient": bool(load >= required),
        "rule": "rocket equation at the rated specific impulse over the solved inspector delta-v with the margin; the load is a declared assumption in veritas_engineering.json",
    }


def build_sequence(root, reference, engineering_path, leg_records, output):
    """Assemble the horizon and build its archive; refuse a chain whose legs do not meet at their stations or whose propellant the declared load cannot carry."""
    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    engineering = json.loads(Path(engineering_path).read_text())
    specification = json.loads((root / "outputs/config.json").read_text())
    log_lines = []

    def log(text):
        log_lines.append(text)
        print(f"Mission sequence {text}", flush=True)

    records = [load_leg(path) for path in leg_records]
    for record in records:
        if record.get("sizing_load_kg") or record["vehicle"].get("sizing_load_kg"):
            raise ValueError(f"leg {record['name']} was solved on a sizing load; solve it on the declared load before sequencing")
    vehicle = records[0]["vehicle"]
    dynamics = LegDynamics(reference, root, vehicle)
    sizing = propellant_sizing(engineering, records, float(knob("OBS_MISSION_PROPELLANT_MARGIN", 0.10)))
    log(f"propellant sizing inspector_delta_v_m_s={sizing['inspector_delta_v_m_s']:.1f} required_load_kg={sizing['required_load_kg']:.2f} declared_load_kg={sizing['declared_load_kg']:.2f} sufficient={sizing['sufficient']}")
    if not sizing["sufficient"]:
        raise RuntimeError(f"the declared hydrazine load {sizing['declared_load_kg']:.2f} kg cannot carry the solved mission ({sizing['required_load_kg']:.2f} kg needed with the margin)")
    definition = json.loads((Path(leg_records[0]).parent / "leg_definition.json").read_text())
    segments = [ascent_segment(reference, definition["ascent"]["path"])]
    events = [
        {"event": "liftoff", "et": float(segments[0]["et"][0]), "utc": segments[0]["events"]["launch_utc"], "owner": "launch_vehicle"},
        {"event": "upper stage separation", "et": segments[0]["events"]["separation_et"], "utc": segments[0]["events"]["separation_utc"], "owner": "launch_vehicle"},
    ]
    boundaries = []
    sample_s = float(knob("OBS_MISSION_DWELL_SAMPLE_S", 600.0))
    position_tol = float(knob("OBS_MISSION_BOUNDARY_POSITION_TOL_M", 100.0))
    velocity_tol = float(knob("OBS_MISSION_BOUNDARY_VELOCITY_TOL_M_S", 1e-2))
    previous = None
    for path, record in zip(leg_records, records, strict=True):
        segment = leg_segment(path)
        if previous is not None:
            # the dwell runs from the previous arrival to this departure at the previous target's station; the leg must start where the dwell ends
            dwell_start = float(previous["arrival"]["tdb_et_s"])
            dwell_end = float(record["start"]["tdb_et_s"])
            hold = dwell_segment(reference, dynamics, f"dwell_{previous['arrival']['target'].lower()}", previous["arrival"]["target"], previous["arrival"]["clearance_m"], dwell_start, dwell_end, previous["arrival"]["mass_kg"], sample_s)
            boundaries.append(check_boundary(f"{previous['name']} arrival to {hold['name']}", previous["arrival"]["state_ssb_eclipj2000_m_m_s"], hold["state"][0], position_tol, velocity_tol))
            boundaries.append(check_boundary(f"{hold['name']} to {record['name']} start", hold["state"][-1], record["start"]["state_ssb_eclipj2000_m_m_s"], position_tol, velocity_tol))
            if abs(float(record["start"]["mass_kg"]) - float(previous["arrival"]["mass_kg"])) > float(knob("OBS_MISSION_MASS_CARRY_TOL_KG", 1e-6)):
                raise RuntimeError(f"{record['name']} does not carry {previous['name']}'s arrival mass")
            segments.append(hold)
            events.append({"event": f"{hold['name']} start", "et": dwell_start, "utc": hold["events"]["start_utc"], "owner": "inspector"})
            events.append({"event": f"{hold['name']} end", "et": dwell_end, "utc": hold["events"]["end_utc"], "owner": "inspector"})
        segments.append(segment)
        events.extend(burn_events(reference, record["name"], record))
        events.append({"event": f"{record['name']} arrival at {record['arrival']['target']}", "et": float(record["arrival"]["tdb_et_s"]), "utc": record["arrival"]["utc"], "owner": "inspector", "mass_kg": float(record["arrival"]["mass_kg"])})
        previous = record
    if previous["arrival"].get("kind") == "earth_capture":
        orbit = capture_orbit(reference, previous["arrival"])
        period = 2 * np.pi * np.sqrt(orbit["semi_major_axis_m"] ** 3 / orbit["mu_m3_s2"])
        # the recorded coast is a declared span, not a revolution: the declared orbit reaches the Moon's distance and its first apogee pass is lunar-perturbed, so the record ends outbound and reports the geometry it saw
        duration = min(float(knob("OBS_MISSION_CAPTURE_COAST_S", 2 * 86400.0)), period)
        coast = coast_segment(reference, dynamics, "captured_coast", float(previous["arrival"]["tdb_et_s"]), previous["arrival"]["state_ssb_eclipj2000_m_m_s"], previous["arrival"]["mass_kg"], duration, log)
        coast["events"]["orbit_period_s"] = float(period)
        coast["events"]["geometry"] = coast_geometry(reference, coast)
        log(f"captured coast {duration:.0f} s of a {period:.0f} s period: {coast['events']['geometry']}")
        segments.append(coast)
        events.append({"event": "captured coast end", "et": float(coast["et"][-1]), "utc": coast["events"]["end_utc"], "owner": "inspector"})
    events.sort(key=lambda row: row["et"])
    summary = {
        "inspector_delta_v_m_s": float(sum(float(record["delta_v_total_m_s"]) for record in records)),
        "upper_stage_delta_v_m_s": float(sum(float(record.get("upper_stage_delta_v_m_s", 0.0)) for record in records)),
        "propellant_used_kg": float(sum(float(record["propellant_used_kg"]) for record in records)),
        "legs": {record["name"]: {"delta_v_m_s": float(record["delta_v_total_m_s"]), "propellant_kg": float(record["propellant_used_kg"]), "arrival_utc": record["arrival"]["utc"]} for record in records},
    }
    manifest = build_archive_from_segments(
        reference,
        segments,
        output / "archive",
        engineering_path,
        {"sequence": str(output / "mission_sequence.json"), "events": events, "boundaries": boundaries, "propellant": sizing, "first_leg_record": {"path": str(leg_records[0]), "sha256": sha256(leg_records[0])}},
    )
    identity = hashlib.sha256(json.dumps([{"path": str(path), "sha256": sha256(path)} for path in leg_records], sort_keys=True).encode()).hexdigest()
    sequence = {
        "schema": SCHEMA,
        "utc": utc(),
        "identity": identity,
        "legs": [{"path": str(path), "sha256": sha256(path)} for path in leg_records],
        "segments": [{"name": segment["name"], "kind": segment["kind"], "owner": segment["owner"], "start_utc": reference.clock(float(segment["et"][0]))["utc"], "end_utc": reference.clock(float(segment["et"][-1]))["utc"], "samples": int(len(segment["et"]))} for segment in segments],
        "events": events,
        "boundaries": boundaries,
        "propellant": sizing,
        "summary": summary,
        "archive": {"manifest": str(manifest), "sha256": sha256(manifest)},
        "configuration": {"path": str(root / "outputs/config.json"), "epoch_utc": specification.get("epoch_utc")},
        "replay": "every leg carries its own independent RK45 replay in its record; the captured coast is replayed here; the dwells are kinematic holds with no dynamics to replay; the boundaries above are the chain checks",
        "qualification": "a connected mission horizon for display and handover; the legs are finite-burn solutions against the reference ephemeris, the dwells are holds, none of it is a navigation product",
        "log": log_lines,
    }
    atomic_json(output / "mission_sequence.json", sequence)
    log(f"written path={output / 'mission_sequence.json'} segments={[segment['name'] for segment in segments]} events={len(events)} inspector_delta_v_m_s={summary['inspector_delta_v_m_s']:.1f} propellant_kg={summary['propellant_used_kg']:.3f}")
    return output / "mission_sequence.json"
