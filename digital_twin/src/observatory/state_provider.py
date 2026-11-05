"""Guard external state ownership and keep physical truth separate from policy observations."""

import copy
import json
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .common import knob, sha256

# exact leaf types met on every snapshot; the identity check on the type is far cheaper than the isinstance chain below
_LEAF_TYPES = frozenset({str, bool, int, float, type(None), np.float64, np.float32, np.int64, np.int32, np.bool_})


def immutable(value):
    """Deep-freeze a physical snapshot or packet; a value this function already froze is returned as is, so shared frozen provenance costs nothing per frame."""
    kind = type(value)
    if kind in _LEAF_TYPES or kind is MappingProxyType:
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("physical snapshots cannot contain object arrays")
        # a bytes-backed view cannot be made writable again, unlike a copy whose flags a consumer could reset
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    if kind is list or kind is tuple or isinstance(value, (list, tuple)):
        # a flat numeric row (a state vector, a matrix row) freezes in one pass instead of one recursive call per number
        if all(type(item) in _LEAF_TYPES for item in value):
            return tuple(value)
        return tuple(immutable(item) for item in value)
    if isinstance(value, Mapping):
        return MappingProxyType({key: immutable(item) for key, item in value.items()})
    if isinstance(value, (str, bool, int, float, np.generic)):
        return value
    raise TypeError(f"unsupported snapshot value: {type(value).__name__}")


def serializable(value):
    if isinstance(value, Mapping):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"unsupported physical-state export: {type(value).__name__}")


from .frames import frame_transform
from .kinematics import relative_state

STATE_SCHEMA = "observatory-state-provider-v1"
UNITS = {"position": "m", "velocity": "m/s", "orientation": "dimensionless", "angular_velocity": "rad/s"}
FRAME = {"axes": "ECLIPJ2000", "origin": "solar_system_barycenter", "orientation": "body-to-ECLIPJ2000 rotation matrix; column vectors"}


def finite(value, shape, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must have finite shape {shape}")
    return value


@dataclass(frozen=True)
class OwnerLease:
    provider_id: str
    version: str
    session: str
    lease_id: str
    bodies: tuple

    def identity(self):
        return {"id": self.provider_id, "version": self.version, "session": self.session, "lease_id": self.lease_id}


class StateBoundary:
    def __init__(self, body_ids, utc_to_et):
        self.body_ids = tuple(body_ids)
        if not self.body_ids or len(set(self.body_ids)) != len(self.body_ids):
            raise ValueError("state boundary requires unique configured body identities")
        if not callable(utc_to_et):
            raise ValueError("state boundary requires the pinned UTC-to-TDB converter")
        self.utc_to_et = utc_to_et
        self.owners = {}
        self.leases = {}
        self.latest = {}
        self.sequences = {}
        self.lock = threading.RLock()

    def claim(self, provider_id, version, session, body_ids):
        bodies = tuple(body_ids)
        if not all(isinstance(value, str) and value for value in (provider_id, version, session)):
            raise ValueError("provider identity, version and session are required")
        if not bodies or len(set(bodies)) != len(bodies) or not set(bodies).issubset(self.body_ids):
            raise ValueError("ownership claim must name unique configured bodies")
        with self.lock:
            conflicts = {body: self.owners[body].identity() for body in bodies if body in self.owners}
            if conflicts:
                raise RuntimeError(f"translation and attitude already have a solver owner: {conflicts}")
            lease = OwnerLease(provider_id, version, session, uuid.uuid4().hex, bodies)
            self.leases[lease.lease_id] = lease
            self.owners.update(dict.fromkeys(bodies, lease))
            return lease

    def _require(self, lease):
        if self.leases.get(lease.lease_id) != lease or any(self.owners.get(body) != lease for body in lease.bodies):
            raise RuntimeError("stale or released physical-state ownership lease")

    def release(self, lease):
        """Revoke publication after the runtime adapter drains and stops its owning solver."""
        with self.lock:
            self._require(lease)
            for body in lease.bodies:
                self.owners.pop(body)
                self.latest.pop(body, None)
            self.leases.pop(lease.lease_id)
            self.sequences.pop(lease.lease_id, None)
        return {"released": lease.identity(), "bodies": list(lease.bodies)}

    def publish(self, lease, packet):
        # a frozen packet cannot be mutated by its producer afterwards, so only a mutable one is copied before it is retained
        packet = packet if isinstance(packet, MappingProxyType) else copy.deepcopy(packet)
        with self.lock:
            self._require(lease)
            if packet.get("schema") != STATE_SCHEMA or packet.get("provider") != lease.identity():
                raise ValueError("state packet schema or provider identity differs from its lease")
            if packet.get("units") != UNITS or packet.get("frame") != FRAME:
                raise ValueError("physical state requires explicit SI units and barycentric ECLIPJ2000 conventions")
            epoch = packet.get("epoch", {})
            et = float(epoch.get("tdb_et_s", np.nan))
            if epoch.get("time_scale") != "TDB" or epoch.get("reference_epoch") != "J2000" or not np.isfinite(et):
                raise ValueError("physical epoch requires finite TDB seconds past J2000")
            converted = float(self.utc_to_et(epoch.get("utc")))
            if not np.isfinite(converted) or abs(converted - et) > knob("OBS_PROVIDER_TIME_TOL_S", 0.001):
                raise ValueError("UTC and TDB epoch disagree beyond the configured conversion tolerance")
            sequence = packet.get("sequence")
            if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= self.sequences.get(lease.lease_id, -1):
                raise ValueError("state sequence must advance within its provider lease")
            if not isinstance(packet.get("branch"), str) or not packet["branch"] or packet.get("state_kind") not in ("propagated", "recorded", "reference"):
                raise ValueError("state branch and propagated/recorded/reference kind are required")
            if not isinstance(packet.get("provenance"), Mapping) or not packet["provenance"]:
                raise ValueError("state provenance must identify its source and model qualifications")
            states = packet.get("bodies", {})
            if set(states) != set(lease.bodies):
                raise ValueError("state packet must atomically cover exactly the leased bodies")
            tolerance = knob("OBS_PROVIDER_ROTATION_TOL", 1e-8)
            for body, state in states.items():
                if type(state.get("active")) is not bool:
                    raise ValueError(f"{body} requires explicit state validity")
                if not state["active"]:
                    if any(state.get(name) is not None for name in ("position_m", "velocity_m_s", "body_to_inertial", "angular_velocity_inertial_rad_s")):
                        raise ValueError(f"{body} inactive state must not invent unavailable coordinates")
                    continue
                finite(state.get("position_m"), (3,), f"{body} position")
                finite(state.get("velocity_m_s"), (3,), f"{body} velocity")
                orientation = finite(state.get("body_to_inertial"), (3, 3), f"{body} orientation")
                if not np.allclose(orientation.T @ orientation, np.eye(3), rtol=0, atol=tolerance) or abs(np.linalg.det(orientation) - 1) > tolerance:
                    raise ValueError(f"{body} orientation is not a proper rotation")
                if state.get("angular_velocity_inertial_rad_s") is not None:
                    finite(state["angular_velocity_inertial_rad_s"], (3,), f"{body} angular velocity")
                previous = self.latest.get(body)
                if (
                    previous
                    and previous["packet"]["branch"] == packet["branch"]
                    and packet["state_kind"] == "propagated"
                    and et < previous["packet"]["epoch"]["tdb_et_s"]
                ):
                    raise ValueError("reverse navigation must publish a recorded state or a separately initialized branch")
            kinematics = packet.get("frame_kinematics", {})
            if "sun_earth_rotating" in kinematics:
                finite(kinematics["sun_earth_rotating"].get("angular_velocity_inertial_rad_s"), (3,), "rotating-frame angular velocity")
            for body in states:
                self.latest[body] = {"packet": packet, "state": states[body]}
            self.sequences[lease.lease_id] = sequence
            return {
                "accepted": True,
                "provider": lease.identity(),
                "sequence": sequence,
                "epoch": serializable(epoch),
                "state_kind": packet["state_kind"],
                "bodies": list(states),
            }

    def query(self, body, frame="barycentric"):
        if frame not in ("barycentric", "heliocentric", "earth", "moon", "sun_earth_rotating"):
            raise ValueError(f"unsupported state query frame: {frame}")
        with self.lock:
            if body not in self.latest:
                raise ValueError(f"no current provider snapshot for {body}")
            entry = self.latest[body]
            packet = entry["packet"]
            state = entry["state"]
            if not state["active"]:
                raise ValueError(f"{body} has no valid state at the requested epoch")
            origins = {"barycentric": (), "heliocentric": ("Sun",), "earth": ("Earth",), "moon": ("Moon",), "sun_earth_rotating": ("Sun", "Earth")}
            names = tuple(dict.fromkeys((body, *origins[frame])))
            indices = {name: index for index, name in enumerate(names)}
            states = []
            for name in names:
                row = self.latest.get(name)
                if row is None or not row["state"]["active"]:
                    raise ValueError(f"reference body {name} has no valid current state")
                if row["packet"]["epoch"]["tdb_et_s"] != packet["epoch"]["tdb_et_s"]:
                    raise ValueError("frame query cannot combine asynchronous provider epochs")
                states.append([*row["state"]["position_m"], *row["state"]["velocity_m_s"]])
            states = np.asarray(states, dtype=np.float64)
            rate = packet.get("frame_kinematics", {}).get("sun_earth_rotating", {}).get("angular_velocity_inertial_rad_s")
            relative = relative_state(frame, states, indices, indices[body], rate)
            origin, basis = frame_transform(frame, states, indices)
            angular = state.get("angular_velocity_inertial_rad_s")
            if angular is not None:
                angular = (np.asarray(angular) - (np.asarray(rate) if frame == "sun_earth_rotating" else 0)) @ basis
            return {
                "schema": "observatory-frame-state-v1",
                "classification": "truth_label",
                "body": body,
                "provider": serializable(packet["provider"]),
                "sequence": packet["sequence"],
                "branch": packet["branch"],
                "epoch": serializable(packet["epoch"]),
                "state_kind": packet["state_kind"],
                "units": UNITS.copy(),
                "reference_frame": frame,
                "inertial_axes": "ECLIPJ2000",
                "origin_inertial_m": origin.tolist(),
                "frame_to_inertial": basis.tolist(),
                "position_m": relative[:3].tolist(),
                "velocity_m_s": relative[3:].tolist(),
                "body_to_frame": (basis.T @ np.asarray(state["body_to_inertial"])).tolist(),
                "angular_velocity_frame_rad_s": None if angular is None else angular.tolist(),
                "angular_velocity_valid": angular is not None,
                "provenance": serializable(packet["provenance"]),
            }

    def ownership(self):
        with self.lock:
            return {body: {"provider": lease.identity(), "degrees_of_freedom": ["translation", "attitude"]} for body, lease in self.owners.items()}


def packet_from_snapshot(snapshot, names, lease, sequence, provenance):
    indices = {name: index for index, name in enumerate(names)}
    bodies = {}
    for name in lease.bodies:
        index = indices[name]
        active = bool(snapshot["active"][index])
        orientation = snapshot["orientations"].get(name)
        if active and orientation is None:
            raise ValueError(f"active body {name} lacks an authoritative orientation")
        angular = snapshot.get("angular_velocities", {}).get(name)
        bodies[name] = {
            "active": active,
            "position_m": np.asarray(snapshot["states"][index, :3]).tolist() if active else None,
            "velocity_m_s": np.asarray(snapshot["states"][index, 3:]).tolist() if active else None,
            "body_to_inertial": np.asarray(orientation).tolist() if active else None,
            "angular_velocity_inertial_rad_s": np.asarray(angular).tolist() if active and angular is not None else None,
        }
    return {
        "schema": STATE_SCHEMA,
        "provider": lease.identity(),
        "sequence": sequence,
        "branch": snapshot["branch"],
        "state_kind": "reference" if snapshot["mode"] == "reference" else "propagated",
        "epoch": {"tdb_et_s": float(snapshot["et"]), "utc": snapshot["clock"]["utc"], "time_scale": "TDB", "reference_epoch": "J2000"},
        "frame": FRAME.copy(),
        "units": UNITS.copy(),
        "bodies": bodies,
        "frame_kinematics": serializable(snapshot.get("frame_kinematics", {})),
        "provenance": provenance if isinstance(provenance, MappingProxyType) else copy.deepcopy(provenance),
    }


def policy_observations(channels, allowlist, action_time_s):
    """Return only declared delivered sensor/prior channels, never physical truth."""
    action = float(action_time_s)
    if not np.isfinite(action):
        raise ValueError("policy action time must be finite")
    allowed = ("measurement", "estimate", "known_prior")
    output = {}
    for name, spec in allowlist.items():
        if spec.get("classification") not in allowed:
            raise ValueError(f"policy allowlist cannot expose truth channel {name}")
        channel = channels.get(name)
        if channel is None:
            raise ValueError(f"configured policy channel is absent: {name}")
        for key in ("classification", "units", "frame_id", "sensor_config_sha256"):
            if not spec.get(key) or channel.get(key) != spec[key]:
                raise ValueError(f"policy channel {name} differs from its declared {key}")
        digest = spec["sensor_config_sha256"]
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"policy channel {name} requires a SHA256 configuration identity")
        for key in ("episode_id", "target_id", "sensor_id"):
            if not isinstance(channel.get(key), str) or not channel[key]:
                raise ValueError(f"policy channel {name} requires {key}")
        acquired, received = finite([channel.get("t_acquired_s"), channel.get("t_received_s")], (2,), f"{name} timestamps")
        if acquired > received or received > action:
            raise ValueError(f"policy channel {name} is unavailable at the action time")
        if type(channel.get("validity")) is not bool:
            raise ValueError(f"policy channel {name} requires explicit validity")
        value = channel.get("value")
        if channel["validity"]:
            numeric = np.asarray(value, dtype=np.float64)
            if numeric.shape != tuple(spec.get("shape", ())) or not np.isfinite(numeric).all():
                raise ValueError(f"policy channel {name} violates its declared numeric shape")
            value = numeric.tolist()
        else:
            value = None
        output[name] = {
            key: copy.deepcopy(channel[key])
            for key in (
                "episode_id",
                "target_id",
                "sensor_id",
                "t_acquired_s",
                "t_received_s",
                "frame_id",
                "units",
                "validity",
                "sensor_config_sha256",
                "classification",
            )
        }
        output[name]["value"] = value
    return output


def contract_schema():
    vector = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    body = {
        "type": "object",
        "required": ["active", "position_m", "velocity_m_s", "body_to_inertial", "angular_velocity_inertial_rad_s"],
        "properties": {
            "active": {"type": "boolean"},
            "position_m": {"anyOf": [vector, {"type": "null"}]},
            "velocity_m_s": {"anyOf": [vector, {"type": "null"}]},
            "body_to_inertial": {"anyOf": [{"type": "array", "items": vector, "minItems": 3, "maxItems": 3}, {"type": "null"}]},
            "angular_velocity_inertial_rad_s": {"anyOf": [vector, {"type": "null"}]},
        },
    }
    properties = {
        "schema": {"const": STATE_SCHEMA},
        "provider": {
            "type": "object",
            "required": ["id", "version", "session", "lease_id"],
            "properties": {key: {"type": "string", "minLength": 1} for key in ("id", "version", "session", "lease_id")},
        },
        "sequence": {"type": "integer", "minimum": 0},
        "branch": {"type": "string", "minLength": 1},
        "state_kind": {"enum": ["propagated", "recorded", "reference"]},
        "epoch": {
            "type": "object",
            "required": ["tdb_et_s", "utc", "time_scale", "reference_epoch"],
            "properties": {
                "tdb_et_s": {"type": "number"},
                "utc": {"type": "string", "minLength": 1},
                "time_scale": {"const": "TDB"},
                "reference_epoch": {"const": "J2000"},
            },
        },
        "frame": {"const": FRAME},
        "units": {"const": UNITS},
        "bodies": {"type": "object", "minProperties": 1, "additionalProperties": body},
        "frame_kinematics": {"type": "object"},
        "provenance": {"type": "object", "minProperties": 1},
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "urn:jwst-inspect:observatory:state-provider:v1",
        "title": "Observatory State Provider",
        "type": "object",
        "required": list(properties),
        "properties": properties,
        "description": "Structural schema; StateBoundary additionally verifies solver leases, active-state validity, physical rotations, epoch conversion and frame-rate consistency.",
    }


def world_metadata(config_path):
    path = Path(config_path)
    config = json.loads(path.read_text())
    if config.get("schema") != "observatory-reconstructed-targets-v1":
        raise ValueError("world metadata requires the versioned reconstructed-target adapter configuration")
    targets = []
    for target in config["targets"]:
        for record in [target["source"], *target["layers"], *target["release_metadata"]]:
            source = Path(record["path"])
            if not source.is_file() or source.stat().st_size != record["bytes"] or sha256(source) != record["sha256"]:
                raise ValueError(f"published target dependency differs from its pin: {source}")
        targets.append(
            {
                key: copy.deepcopy(target[key])
                for key in ("name", "source", "source_root", "layers", "dependency_remaps", "release_metadata", "alignment", "inactive_asset_prims")
            }
        )
    return {
        "schema": "observatory-world-spec-v1",
        "status": "proposed additive Group 1 consumer contract; Group 3 adoption pending",
        "target_adapter": {"path": str(path.resolve()), "sha256": sha256(path)},
        "stage_convention": {key: config[key] for key in ("meters_per_unit", "up_axis")},
        "physical_state_contract": STATE_SCHEMA,
        "targets": targets,
        "solver_ownership": "complete body translation and attitude have one live provider lease; runtime drains the former solver before revocation and external claim",
        "policy_truth_access": "state queries are truth_label; independent declared measurement/estimate/known_prior channels are the only policy inputs",
        "limitations": [
            "Published asset dimension and material discrepancy reports remain authoritative.",
            "Headless source composition does not establish rendered sensor quality, mission physics or controller acceptance.",
        ],
    }
