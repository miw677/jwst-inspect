"""Published mission events and explicitly reconstructed finite-duration thrust."""

import json
from pathlib import Path

import numpy as np

from .common import knob, sha256
from .layout import package_root


def reconstruction_identity(reference, root):
    base = Path(__file__).parent
    event_path = Path(root) / "outputs/mission/published_events.json"
    return {
        "implementations": {name: sha256(base / name) for name in ("dynamics.py", "ephemeris.py", "harmonics.py", "mission.py")},
        "config": reference.config,
        "earth_gravity_degree": knob("OBS_EARTH_GRAVITY_DEGREE", 30),
        "published_events_sha256": sha256(event_path) if event_path.is_file() else None,
    }


def published_events(root):
    source = json.loads((package_root() / "config/observatory/mission_sources.json").read_text())
    events = [dict(event, body=body) for body, data in source.items() if isinstance(data, dict) for event in data.get("maneuvers", [])]
    extra = Path(root) / "outputs/mission/published_events.json"
    if extra.is_file():
        events.extend(json.loads(extra.read_text())["events"])
    if len({(event["body"], event["name"]) for event in events}) != len(events):
        raise ValueError("duplicate maneuver names in mission inputs")
    return events


class MissionForces:
    def __init__(self, reference, root, load_reconstruction=True):
        self.reference = reference
        self.source_path = package_root() / "config/observatory/mission_sources.json"
        self.source = json.loads(self.source_path.read_text())
        self.burns = []
        self.reported_events = []
        self.deployment = {}
        for name, body in self.source.items():
            if name not in reference.indices:
                continue
            if "srp" in body:
                self.deployment[name] = (reference.epoch(body["srp"]["deployment_start_utc"]), reference.epoch(body["srp"]["deployment_end_utc"]))
        self.reconstruction_path = Path(root) / "outputs/mission/maneuver_reconstruction.json"
        self.reconstruction = None
        if load_reconstruction and self.reconstruction_path.is_file():
            self.reconstruction = json.loads(self.reconstruction_path.read_text())
            if self.reconstruction["mission_sources_sha256"] != sha256(self.source_path):
                raise ValueError("maneuver reconstruction is stale after a mission-source change")
            if self.reconstruction.get("force_identity") != reconstruction_identity(reference, root):
                raise ValueError(
                    "maneuver reconstruction is stale after a force implementation, configuration, or event-source change; run reconstruct_maneuvers.py"
                )
            for path, digest in self.reconstruction["input_hashes"].items():
                if sha256(path) != digest:
                    raise ValueError(f"maneuver reference input changed: {path}")
            for record in self.reconstruction["burns"]:
                self.reported_events.append(record)
                if not record["applied"]:
                    continue
                direction = np.asarray(record["direction_eclipj2000"], dtype=float)
                if not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction), 1, rtol=0, atol=knob("OBS_MANEUVER_UNIT_TOLERANCE", 1e-10)):
                    raise ValueError("reconstructed burn direction is not a unit vector")
                self.burns.append({**record, "direction": direction})

    def signature(self):
        return {
            "mission_sources_sha256": sha256(self.source_path),
            "reconstruction_sha256": sha256(self.reconstruction_path) if self.reconstruction else None,
            "implementation_sha256": sha256(__file__),
        }

    def boundaries(self, start, end):
        points = {float(b[key]) for b in self.burns for key in ("start_et", "end_et") if start < b[key] <= end}
        points.update(float(t) for span in self.deployment.values() for t in span if start < t <= end)
        return sorted(points)

    def srp_coefficient(self, name, et, default):
        body = self.source.get(name)
        if not body or "srp" not in body:
            return default
        param = body["srp"]
        start, end = self.deployment[name]
        fraction = float(np.clip((et - start) / (end - start), 0, 1))
        area = (1 - fraction) * param["pre_deployment_area_m2"] + fraction * param["post_deployment_area_m2"]
        return param["coefficient"] * area / body["mass_kg"]

    def thrust_acceleration(self, name, et):
        acceleration = np.zeros(3)
        for burn in self.burns:
            if burn["body"] == name and burn["start_et"] <= et < burn["end_et"]:
                acceleration += burn["direction"] * burn["delta_v_m_s"] / (burn["end_et"] - burn["start_et"])
        return acceleration

    def events(self, et):
        return [
            {
                "body": burn["body"],
                "name": burn["name"],
                "phase": "before" if et < burn["start_et"] else "after" if et >= burn["end_et"] else "firing",
                "kind": burn["kind"],
                "applied": burn["applied"],
                "qualification": burn["qualification"],
            }
            for burn in self.reported_events
        ]
