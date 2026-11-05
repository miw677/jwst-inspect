"""The recorded VERITAS mission trajectory: solved ascent and transfer legs joined into one archive the runtime serves at any epoch, so the inspector is visible from liftoff and the proximity controller takes over only at a station."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp

from .array_drive import cruise_attitude
from .common import atomic_json, knob, sha256, utc
from .encounter import pointing
from .veritas_mass import mass_properties, propellant_stores

SCHEMA = "observatory-mission-archive-v1"


def _checked(path, digest=None):
    path = Path(path)
    if digest is not None and sha256(path) != digest:
        raise ValueError(f"mission archive source changed: {path}")
    return path


def ascent_segment(reference, ascent_record):
    """Barycentric samples of the recorded ascent: the Earth-relative record plus Earth's pinned state at every sample epoch."""
    record = json.loads(Path(ascent_record).read_text())
    states_path = _checked(record["states"]["path"], record["states"]["sha256"])
    data = np.load(states_path)
    launch_et = float(record["launch"]["tdb_et_s"])
    et = launch_et + np.asarray(data["elapsed_s"], dtype=float)
    relative = np.asarray(data["earth_relative_eclipj2000_m_m_s"], dtype=float)
    kinds = [str(kind) for kind in data["state_kind"]]
    earth = reference.indices["Earth"]
    absolute = np.empty_like(relative)
    for row, epoch in enumerate(et):
        states, active = reference.states(float(epoch))
        if not active[earth]:
            raise ValueError("Earth has no pinned state inside the recorded ascent")
        absolute[row] = relative[row] + states[earth]
    # the inspector rides as payload with full stores until separation; the ascent record carries the payload mass in its injection extension
    mass = np.full(len(et), float(record["injection_extension"]["payload_mass_kg"]))
    return {
        "name": "ascent",
        "kind": "recorded ascent (launch vehicle flight; the inspector rides as payload)",
        "owner": "launch_vehicle",
        "et": et,
        "state": absolute,
        "mass_kg": mass,
        "state_kind": kinds,
        "source": {"path": str(ascent_record), "sha256": sha256(ascent_record), "states": str(states_path), "states_sha256": record["states"]["sha256"]},
        "events": {"launch_utc": record["launch"]["utc"], "cutoff_utc": record["cutoff"]["utc"], "separation_utc": record["separation"]["utc"], "separation_et": float(record["separation"]["tdb_et_s"])},
    }


def _allocation(record, leg_record):
    """The alignment allocation lines a leg's burns were measured against, read from the run receipt beside the record; the older single-line form of the vehicle record is the fallback."""
    run_path = Path(leg_record).parent / "run.json"
    if run_path.is_file():
        budget = json.loads(run_path.read_text()).get("budget", {})
        if "lines" in budget:
            return {
                line: {"line": line, "m_s": float(value["allocation_m_s"]), "delta_v_m_s": float(value["delta_v_m_s"]), "burns": value["burns"], "within": bool(value["within_allocation"])}
                for line, value in budget["lines"].items()
            }
    lines = record["vehicle"].get("delta_v_allocation_m_s", {})
    for key, value in lines.items():
        if key.startswith(record["name"] + "_") and isinstance(value, (int, float)):
            return {key: {"line": key, "m_s": float(value), "delta_v_m_s": float(record["delta_v_total_m_s"]), "burns": [burn["name"] for burn in record["burns"]], "within": float(record["delta_v_total_m_s"]) <= float(value)}}
    return {}


def leg_segment(leg_record):
    """Barycentric samples of a solved transfer leg with the mass the solver carried."""
    record = json.loads(Path(leg_record).read_text())
    if record["status"] != "passed":
        raise ValueError(f"leg {record['name']} did not pass; the archive takes only passed legs")
    states_path = _checked(record["states"]["path"], record["states"]["sha256"])
    data = np.load(states_path)
    et = np.asarray(data["et"], dtype=float)
    rows = np.asarray(data["state_ssb_eclipj2000_m_m_s_kg"], dtype=float)
    return {
        "name": record["name"],
        "kind": "solved finite-burn transfer leg (inspector owns its burns; the injection is the upper stage's)",
        "owner": "inspector",
        "et": et,
        "state": rows[:, :6],
        "mass_kg": rows[:, 6],
        "state_kind": ["solved"] * len(et),
        "source": {"path": str(leg_record), "sha256": sha256(leg_record), "states": str(states_path), "states_sha256": record["states"]["sha256"]},
        "events": {
            "start_utc": record["start"]["utc"],
            "arrival_utc": record["arrival"]["utc"],
            "arrival_et": float(record["arrival"]["tdb_et_s"]),
            "target": record["arrival"]["target"],
            "arrival_kind": record["arrival"].get("kind", "station"),
            "station_state_ssb_eclipj2000_m_m_s": record["arrival"]["station_state_ssb_eclipj2000_m_m_s"],
            "arrival_clearance_m": record["arrival"].get("clearance_m"),
            "capture_orbit": record["arrival"].get("capture_orbit"),
        },
        "delta_v": {
            "inspector_m_s": float(record["delta_v_total_m_s"]),
            "upper_stage_m_s": float(record.get("upper_stage_delta_v_m_s", 0.0)),
            "propellant_used_kg": float(record["propellant_used_kg"]),
            "allocations": _allocation(record, leg_record),
        },
        "vehicle": record["vehicle"],
    }


def build_archive(reference, leg_records, output, engineering_path):
    """Join the ascent the first leg departed from and every passed leg into one continuous archive; a gap or overlap between segments is refused."""
    definition = json.loads((Path(leg_records[0]).parent / "leg_definition.json").read_text())
    segments = [ascent_segment(reference, definition["ascent"]["path"]), *(leg_segment(path) for path in leg_records)]
    return build_archive_from_segments(reference, segments, output, engineering_path, {"first_leg_record": {"path": str(leg_records[0]), "sha256": sha256(leg_records[0])}})


def build_archive_from_segments(reference, segments, output, engineering_path, extra=None):
    """Join prebuilt segments (ascent, legs, dwells, coasts) into one continuous archive; a gap or overlap between segments is refused."""
    output = Path(output)
    tolerance = float(knob("OBS_MISSION_ARCHIVE_JOIN_TOL_S", 1e-3))
    for previous, current in zip(segments, segments[1:], strict=False):
        gap = current["et"][0] - previous["et"][-1]
        if not -tolerance <= gap <= tolerance:
            raise ValueError(f"segments {previous['name']} and {current['name']} do not join: gap {gap} s")
        # the joined sample belongs to the later segment (its burn or ownership starts there)
        previous["et"] = previous["et"][:-1]
        previous["state"] = previous["state"][:-1]
        previous["mass_kg"] = previous["mass_kg"][:-1]
        previous["state_kind"] = previous["state_kind"][:-1]
    et = np.concatenate([segment["et"] for segment in segments])
    if np.any(np.diff(et) <= 0):
        raise ValueError("archive epochs must increase strictly")
    state = np.vstack([segment["state"] for segment in segments])
    mass = np.concatenate([segment["mass_kg"] for segment in segments])
    index = np.concatenate([np.full(len(segment["et"]), number, dtype=np.int16) for number, segment in enumerate(segments)])
    kinds = sum((segment["state_kind"] for segment in segments), [])
    engineering = json.loads(Path(engineering_path).read_text())
    declared = propellant_stores(engineering)
    dry = float(mass_properties(engineering, 0.0, 0.0 if "hydrazine_kg" in declared else None)["mass_kg"])
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "mission_states.partial.npz"
    np.savez_compressed(temporary, et=et, state_ssb_eclipj2000_m_m_s=state, mass_kg=mass, segment=index, state_kind=np.asarray(kinds))
    temporary.replace(output / "mission_states.npz")
    legs = [segment for segment in segments if "delta_v" in segment]
    allocations = {}
    for segment in legs:
        for line, value in segment["delta_v"]["allocations"].items():
            allocations[line] = {**value, "leg": segment["name"]}
    summary = {
        "inspector_delta_v_m_s": float(sum(segment["delta_v"]["inspector_m_s"] for segment in legs)),
        "upper_stage_delta_v_m_s": float(sum(segment["delta_v"]["upper_stage_m_s"] for segment in legs)),
        "propellant_used_kg": float(sum(segment["delta_v"]["propellant_used_kg"] for segment in legs)),
        "hydrazine_loaded_kg": float(legs[0]["vehicle"]["hydrazine_kg"]) if legs else None,
        "legs": {segment["name"]: {"inspector_m_s": segment["delta_v"]["inspector_m_s"], "propellant_used_kg": segment["delta_v"]["propellant_used_kg"], "allocations": segment["delta_v"]["allocations"]} for segment in legs},
        "allocations": allocations,
        "within_allocation": all(value["within"] for value in allocations.values()) if allocations else None,
        "disclosure": "the solved legs exceed the alignment allocation lines they were sized against; the film flies the solved trajectory and states the figure (owner decision 2026-09-20)",
    }
    manifest = {
        "schema": SCHEMA,
        "created_utc": utc(),
        "states": {"path": str(output / "mission_states.npz"), "sha256": sha256(output / "mission_states.npz"), "samples": int(len(et))},
        "coverage": {"start_et": float(et[0]), "end_et": float(et[-1]), "start_utc": reference.clock(float(et[0]))["utc"], "end_utc": reference.clock(float(et[-1]))["utc"]},
        "segments": [
            {
                "index": number,
                "name": segment["name"],
                "kind": segment["kind"],
                "owner": segment["owner"],
                "start_et": float(segment["et"][0]),
                "end_et": float(segment["et"][-1]),
                "samples": int(len(segment["et"])),
                "source": segment["source"],
                "events": segment["events"],
                **({"delta_v": segment["delta_v"]} if "delta_v" in segment else {}),
            }
            for number, segment in enumerate(segments)
        ],
        "vehicle": {"dry_mass_kg": dry, "engineering": {"path": str(engineering_path), "sha256": sha256(engineering_path)}, "stores": declared},
        "summary": summary,
        "attitude": "cruise attitude rule: body z toward the Sun (arrays lit), body x along the barycentric velocity; an assumption for the film, not a flown profile",
        "frame": "SSB ECLIPJ2000, metres and metres per second, TDB seconds",
        "interpolation": "cubic Hermite in position with the recorded velocities; mass linear",
        "qualification": "a recorded mission trajectory for display and handover; not a navigation product",
        **(extra or {}),
    }
    identity = hashlib.sha256(json.dumps({k: manifest[k] for k in ("states", "segments", "vehicle")}, sort_keys=True).encode()).hexdigest()
    manifest["identity"] = identity
    atomic_json(output / "mission_archive.json", manifest)
    print(
        f"Mission archive written path={output / 'mission_archive.json'} samples={len(et)} coverage={manifest['coverage']['start_utc']}..{manifest['coverage']['end_utc']} segments={[s['name'] for s in segments]} inspector_dv_m_s={summary['inspector_delta_v_m_s']:.3f}",
        flush=True,
    )
    return output / "mission_archive.json"


class MissionEvents:
    """The mission event table a film waits on, read against the live world epoch."""

    def __init__(self, archive, epoch):
        self.archive = archive
        self.epoch = epoch

    def event_reached(self, name):
        return self.archive.event_reached(name, self.epoch())

    def next_event(self):
        return self.archive.next_event(self.epoch())

    def state(self):
        return {"events": len(self.archive.events), "next": self.next_event()}


class MissionArchive:
    """A verified archive served at any epoch inside its coverage."""

    def __init__(self, manifest_path, engineering):
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest.get("schema") != SCHEMA:
            raise ValueError("unsupported mission archive schema")
        states = _checked(self.manifest["states"]["path"], self.manifest["states"]["sha256"])
        data = np.load(states)
        self.et = np.asarray(data["et"], dtype=float)
        self.state = np.asarray(data["state_ssb_eclipj2000_m_m_s"], dtype=float)
        self.mass = np.asarray(data["mass_kg"], dtype=float)
        self.segment = np.asarray(data["segment"], dtype=int)
        self.kinds = [str(kind) for kind in data["state_kind"]]
        if len(self.et) < 2 or np.any(np.diff(self.et) <= 0) or not np.isfinite(self.state).all():
            raise ValueError("mission archive samples are not a strictly increasing finite series")
        self.spline = CubicHermiteSpline(self.et, self.state[:, :3], self.state[:, 3:], extrapolate=False)
        # a recorded proximity segment keeps its flown attitude and its state relative to the target, so it is served beside the live target wherever the world places it
        self.rotation = np.asarray(data["body_to_inertial"], dtype=float) if "body_to_inertial" in data.files else None
        self.relative = {}
        for number, segment in enumerate(self.manifest["segments"]):
            if segment.get("relative_to") is None:
                continue
            rows = np.flatnonzero(self.segment == number)
            relative = np.asarray(data["relative_state_m_m_s"], dtype=float)[rows] if "relative_state_m_m_s" in data.files else None
            if relative is None or self.rotation is None or len(rows) < 2 or not np.isfinite(relative).all() or not np.isfinite(self.rotation[rows]).all():
                raise ValueError(f"target-relative segment {segment['name']} needs finite relative states and recorded attitudes for every sample")
            self.relative[number] = (segment["relative_to"], float(self.et[rows[0]]), float(self.et[rows[-1]]), CubicHermiteSpline(self.et[rows], relative[:, :3], relative[:, 3:], extrapolate=False))
        self.engineering = copy.deepcopy(engineering)
        self.identity = self.manifest["identity"]
        self.manifest_sha256 = sha256(self.manifest_path)
        self.events = sorted(self.manifest.get("events", []), key=lambda row: row["et"])

    def event_reached(self, name, et):
        """True once the named mission event lies at or before the epoch; an unknown name is refused so a film cannot wait forever on a typo."""
        matches = [row for row in self.events if row["event"] == name]
        if not matches:
            raise KeyError(f"mission event {name!r} is not in the archive; known events: {[row['event'] for row in self.events]}")
        return bool(et >= min(float(row["et"]) for row in matches))

    def next_event(self, et):
        """The first event after the epoch, or None past the last one."""
        return next((row for row in self.events if float(row["et"]) > et), None)

    @property
    def coverage(self):
        return float(self.et[0]), float(self.et[-1])

    def covers(self, et):
        start, end = self.coverage
        return start <= et <= end

    def segment_at(self, et):
        index = int(np.searchsorted(self.et, et, side="right") - 1)
        index = min(max(index, 0), len(self.et) - 1)
        return self.manifest["segments"][int(self.segment[index])], self.kinds[index]

    def relative_at(self, et):
        """The target and target-relative COM state when the epoch lies inside a recorded proximity segment, else None."""
        for target, start, end, spline in self.relative.values():
            if start <= et <= end:
                return target, np.r_[spline(et), spline(et, 1)]
        return None

    def state_at(self, et, targets=None):
        """The COM state at an epoch; inside a target-relative segment it is the live target state (targets(name)) plus the recorded relative state."""
        if not self.covers(et):
            raise ValueError(f"epoch {et} lies outside the recorded mission coverage {self.coverage}")
        relative = self.relative_at(et) if targets is not None else None
        if relative is not None:
            return np.asarray(targets(relative[0]), dtype=float)[:6] + relative[1]
        position = self.spline(et)
        velocity = self.spline(et, 1)
        return np.r_[position, velocity]

    def recorded_attitude(self, et):
        """The flown attitude slerped between the two recorded samples around the epoch, or None where the archive carries the cruise rule."""
        if self.rotation is None:
            return None
        index = int(np.searchsorted(self.et, et, side="right") - 1)
        if index < 0 or index >= len(self.et):
            return None
        if index == len(self.et) - 1 or self.et[index] == et:
            return self.rotation[index] if np.isfinite(self.rotation[index]).all() else None
        pair = self.rotation[index : index + 2]
        if not np.isfinite(pair).all():
            return None
        fraction = (et - self.et[index]) / (self.et[index + 1] - self.et[index])
        return Slerp([0.0, 1.0], Rotation.from_matrix(pair))([fraction]).as_matrix()[0]

    def mass_at(self, et):
        return float(np.interp(et, self.et, self.mass))

    def stores_at(self, et):
        """Remaining stores at an epoch: the transfer propellant is what the solver's mass says is left, the cold gas is untouched before proximity flight."""
        declared = propellant_stores(self.engineering)
        dry = float(self.manifest["vehicle"]["dry_mass_kg"])
        remaining = max(0.0, self.mass_at(et) - dry - declared["nitrogen_kg"]["initial_kg"])
        stores = {"propellant_kg": float(declared["nitrogen_kg"]["initial_kg"])}
        if "hydrazine_kg" in declared:
            stores["hydrazine_kg"] = float(min(remaining, declared["hydrazine_kg"]["initial_kg"]))
        return stores

    def attitude(self, et, sun_state):
        """Cruise attitude: back to the Sun with every array lit and the cameras shaded by the rear arrays, arm axis rolled to the configured up so the H reads upright (OBS_MISSION_CRUISE_UP, default ecliptic_north; target_ring is meaningless in cruise and refused); a recorded proximity segment keeps its flown attitude."""
        recorded = self.recorded_attitude(et)
        if recorded is not None:
            return recorded
        state = self.state_at(et)
        toward_sun = np.asarray(sun_state[:3], dtype=float) - state[:3]
        up_reference = str(knob("OBS_MISSION_CRUISE_UP", "ecliptic_north"))
        if up_reference != "ecliptic_north":
            raise ValueError(f"cruise attitude up reference must be ecliptic_north; found {up_reference!r}")
        return cruise_attitude(toward_sun, up_reference, pointing)

    def packet(self, et, sun_state, branch, targets=None):
        """A VERITAS state packet in the shape the proximity encounter publishes, marked as recorded; targets(name) supplies the live target state a recorded proximity segment is served beside."""
        state = self.state_at(et, targets)
        stores = self.stores_at(et)
        mass = mass_properties(self.engineering, stores["propellant_kg"], stores.get("hydrazine_kg"))
        rotation = self.attitude(et, sun_state)
        com = np.asarray(mass["center_of_mass_body_m"], dtype=float)
        body_state = np.r_[state[:3] - rotation @ com, state[3:]]
        segment, kind = self.segment_at(et)
        corners = np.array(np.meshgrid(*np.asarray(self.engineering["body_bounds_m"]).T, indexing="ij")).reshape(3, -1).T
        radius = float(np.max(np.linalg.norm(corners - com, axis=1)))
        return {
            "schema": "observatory-encounter-state-v1",
            "name": "VERITAS",
            "active": True,
            "et": float(et),
            "tdb_et_s": float(et),
            "frame": "ECLIPJ2000",
            "origin": "SSB",
            "units": "m,m/s,kg,s,rad",
            "state": body_state.tolist(),
            "body_state": body_state.tolist(),
            "com_state": state.tolist(),
            "body_to_inertial": rotation.tolist(),
            "body_to_eclipj2000": rotation.tolist(),
            "angular_velocity_body_rad_s": [0.0, 0.0, 0.0],
            "center_of_mass_body_m": com.tolist(),
            "center_of_mass_rate_body_m_s": [0.0, 0.0, 0.0],
            "inertia_com_body_kg_m2": mass["inertia_com_body_kg_m2"],
            "body_bounds_m": copy.deepcopy(self.engineering["body_bounds_m"]),
            "enclosing_radius_about_com_m": radius,
            "branch": branch,
            "environment_branch": branch,
            "step_id": int(np.searchsorted(self.et, et)),
            "source": {"mission_archive": str(self.manifest_path), "mission_archive_sha256": self.manifest_sha256, "identity": self.identity},
            "solver_owner": "recorded mission archive",
            "state_kind": "recorded",
            "status": "running",
            "phase": segment["name"],
            "segment": {"name": segment["name"], "owner": segment["owner"], "kind": segment["kind"], "sample_kind": kind, "relative_to": segment.get("relative_to")},
            "resources": {"mass_kg": mass["mass_kg"], **stores},
            "mission": {**copy.deepcopy(self.manifest["summary"]), "next_event": copy.deepcopy(self.next_event(float(et)))},
            "arrival": None,
            "reason": None,
            "safety": {},
            "events": [],
            "qualification": self.manifest["qualification"],
        }

    def handover_target(self, et):
        """The body whose station the archive holds at this epoch: inside a dwell segment it is the dwell's target, within the handover window of the archive end it is the last leg's target; anywhere else there is no station to hand over at."""
        segment, kind = self.segment_at(et)
        if kind == "hold":
            return segment["events"]["target"]
        start, end = self.coverage
        window = float(knob("OBS_MISSION_HANDOVER_WINDOW_S", 5.0))
        if end - window <= et <= end + window and segment.get("events", {}).get("arrival_kind", "station") == "station":
            return segment["events"]["target"]
        return None

    def handover(self, et, target_state, target=None):
        """The target-relative COM state and remaining stores the proximity encounter starts from at a station: inside a dwell, or within the handover window of an archive that ends at a station."""
        station_target = self.handover_target(et)
        if station_target is None:
            raise ValueError(f"no station to hand over at epoch {et}: VERITAS is in flight or the archive has no dwell there")
        if target is not None and target != station_target:
            raise ValueError(f"the archive holds the {station_target} station at this epoch; the encounter configuration targets {target}")
        _, end = self.coverage
        state = self.state_at(min(et, end))
        relative = state - np.asarray(target_state, dtype=float)[:6]
        return relative, self.stores_at(min(et, end))
