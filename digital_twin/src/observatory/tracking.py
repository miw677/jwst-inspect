"""Target tracking for VERITAS H: the attitude that puts one body-fixed sensor's boresight on a point of the live target, the error a sensor sees, and the target areas the published semantic labels define.

Every sensor is fixed to the body, so tracking turns the whole vehicle. A tracked point is held in the target's body
frame (the frame the encounter's target bounds use, the parent of the registered GeometryAlignment), so it moves with
the telescope and is re-evaluated at every control boundary. Roll follows the encounter's upright reference.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TRACK_MODES = ("auto", "manual")
# classes a survey does not inspect: the residual bucket and the inspector's own body
UNINSPECTED_CLASSES = ("unclassified_structure", "inspector_body")


def unit(vector: np.ndarray) -> np.ndarray:
    v = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("finite nonzero direction required")
    return v / norm


def frame(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Columns x, forward, up: forward exact, up the part of the hint orthogonal to it, x completing a right-handed frame."""
    y = unit(forward)
    z = np.asarray(up, dtype=float) - float(np.dot(up, y)) * y
    if np.linalg.norm(z) < 1e-9:
        axis = np.eye(3)[int(np.argmin(np.abs(y)))]
        z = axis - float(np.dot(axis, y)) * y
    z = unit(z)
    return np.column_stack((np.cross(y, z), y, z))


def sensor_mounts(engineering: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every mounted camera of the vehicle with its body-frame position, boresight, up, angular pixel size and field of view."""
    rows = (engineering.get("payload_v3") or {}).get("cameras") or engineering["camera"]["mounts"]
    base = engineering["camera"]
    mounts = {}
    for row in rows:
        focal = float(row.get("focal_length_m", base["focal_length_m"]))
        pitch = float(row.get("pixel_pitch_m", base["pixel_pitch_m"]))
        pixels = [int(v) for v in row.get("resolution_pixels", base["resolution_pixels"])]
        mounts[row["name"]] = {
            "name": row["name"],
            "band": row.get("band", "visible"),
            "position_body_m": np.asarray(row["position_body_m"], dtype=float),
            "axis_body": unit(row["optical_axis_body"]),
            "up_body": unit(row["up_body"]),
            "ifov_rad": pitch / focal,
            "half_fov_rad": (math.atan(pixels[0] * pitch / (2 * focal)), math.atan(pixels[1] * pitch / (2 * focal))),
            "resolution_pixels": pixels,
        }
    if not mounts:
        raise ValueError("the vehicle declares no camera mounts to track with")
    return mounts


def track_attitude(relative: np.ndarray, com_body: np.ndarray, mount: dict[str, Any], point: np.ndarray, up_hint: np.ndarray, iterations: int) -> np.ndarray:
    """The body-to-inertial rotation whose sensor boresight, from the sensor's own mount rather than the centre of mass, passes through the point.

    relative is the centre of mass and point the tracked point, both relative to the target origin in the inertial frame.
    """
    sensor = frame(mount["axis_body"], mount["up_body"])
    lever = np.asarray(mount["position_body_m"], dtype=float) - np.asarray(com_body, dtype=float)
    rotation = frame(np.asarray(point) - np.asarray(relative), up_hint) @ sensor.T
    for _ in range(int(iterations)):
        eye = np.asarray(relative) + rotation @ lever
        rotation = frame(np.asarray(point) - eye, up_hint) @ sensor.T
    return rotation


def roll_hint(forward: np.ndarray, reference_up: np.ndarray, current_up: np.ndarray, singular_rad: float, blend_rad: float) -> np.ndarray:
    """The up the track frame rolls to: the configured reference while the line of sight is well clear of it, the vehicle's present roll where the line of sight runs along it, blended smoothly between, so the commanded roll never jumps through the singularity."""
    y = unit(forward)

    def across(vector):
        v = np.asarray(vector, dtype=float) - float(np.dot(vector, y)) * y
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 1e-12 else None

    separation = angle_between(y, reference_up)
    separation = min(separation, math.pi - separation)
    weight = float(np.clip((separation - singular_rad) / blend_rad, 0.0, 1.0)) if blend_rad > 0 else float(separation > singular_rad)
    weight = weight * weight * (3.0 - 2.0 * weight)
    reference, current = across(reference_up), across(current_up)
    if current is None:
        return np.asarray(reference_up, dtype=float)
    if reference is None or weight == 0.0:
        return current
    mixed = weight * reference + (1.0 - weight) * current
    if float(np.linalg.norm(mixed)) < 1e-9:
        return reference if weight >= 0.5 else current
    return mixed


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """The angle between two directions, exact at small angles where an arccosine of the dot product loses half its digits."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b)))


def boresight_error(rotation: np.ndarray, relative: np.ndarray, com_body: np.ndarray, mount: dict[str, Any], point: np.ndarray) -> dict[str, float]:
    """The angle between a sensor's boresight and its line of sight to the point, in radians and in that sensor's pixels, and the range."""
    eye = np.asarray(relative) + np.asarray(rotation) @ (np.asarray(mount["position_body_m"]) - np.asarray(com_body))
    toward = np.asarray(point) - eye
    angle = angle_between(np.asarray(rotation) @ mount["axis_body"], toward)
    return {"error_rad": angle, "error_px": angle / mount["ifov_rad"], "range_m": float(np.linalg.norm(toward)), "in_field": bool(angle <= min(mount["half_fov_rad"]))}


def sun_elongation_rad(rotation: np.ndarray, mount: dict[str, Any], toward_sun: np.ndarray) -> float:
    """Angle between a sensor's boresight and the Sun."""
    return angle_between(np.asarray(rotation) @ mount["axis_body"], toward_sun)


def validated_track(command: dict[str, Any], mounts: dict[str, dict[str, Any]], bounds_body_m: np.ndarray) -> dict[str, Any] | None:
    """A track command checked against the vehicle's sensors and the target's extent; off returns None."""
    mode = command.get("mode", "manual")
    if mode == "off":
        return None
    if mode not in TRACK_MODES:
        raise ValueError(f"track mode must be one of {TRACK_MODES + ('off',)}, not {mode!r}")
    sensor = command.get("sensor")
    if sensor not in mounts:
        raise ValueError(f"track sensor {sensor!r} is not mounted; the vehicle carries {sorted(mounts)}")
    point = np.asarray(command.get("point_body_m"), dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("a track needs a finite point in the target body frame, metres")
    box = np.asarray(bounds_body_m, dtype=float)
    # the point must lie on the target, inside its bounds widened by a small numerical margin
    margin = 1e-6 * max(1.0, float(np.max(np.abs(box))))
    if np.any(point < box[0] - margin) or np.any(point > box[1] + margin):
        raise ValueError(f"track point {point.tolist()} lies outside the target bounds {box.tolist()}")
    area = command.get("area")
    if area is not None and not isinstance(area, str):
        raise ValueError("a track area is a label name")
    return {"mode": mode, "sensor": sensor, "point_body_m": point.tolist(), "area": area}


def visible_areas(areas: list[dict[str, Any]], inspector_body_m: np.ndarray, target_center_body_m: np.ndarray) -> list[dict[str, Any]]:
    """The areas on the inspector's side of the target: their centre lies toward the inspector from the target's bound centre."""
    toward = np.asarray(inspector_body_m, dtype=float) - np.asarray(target_center_body_m, dtype=float)
    return [row for row in areas if float(np.dot(np.asarray(row["point_body_m"]) - target_center_body_m, toward)) > 0.0]


class TrackController:
    """The live tracker: turns a Director or MCP request (auto, an area, a sensor, off) into encounter track commands, tours the visible areas in auto mode during the survey, and re-sends the track when a new encounter starts."""

    def __init__(self, runtime):
        from .common import knob

        self.runtime = runtime
        self.mode = str(knob("OBS_TRACK_DEFAULT_MODE", "auto"))
        if self.mode not in TRACK_MODES + ("off",):
            raise ValueError(f"OBS_TRACK_DEFAULT_MODE must be one of {TRACK_MODES + ('off',)}, not {self.mode!r}")
        self.tour = bool(knob("OBS_TRACK_AUTO_TOUR", 1))
        self.sensor = None
        self.area = None
        self.catalogs: dict[str, dict[str, Any]] = {}
        self.sent = None
        self.tour_index = -1
        self.tour_switch_et = None
        self.view = bool(knob("OBS_TRACK_VIEW", 1))

    def catalog(self, target: str) -> dict[str, Any]:
        if target not in self.catalogs:
            self.catalogs[target] = area_catalog(self.runtime.stage, target)
        return self.catalogs[target]

    def default_sensor(self, area: str | None) -> str:
        from .common import knob

        return str(knob("OBS_TRACK_AREA_SENSOR", "PortTelephoto") if area else knob("OBS_TRACK_SENSOR", "PortNavigation"))

    def encounter_ready(self):
        encounter = getattr(self.runtime, "encounter", None)
        packet = getattr(encounter, "packet", None)
        if encounter is None or packet is None or not getattr(encounter, "solver_owned", False) or getattr(encounter, "lifecycle", None) is not None:
            return None
        if packet.get("status") != "running" or encounter.target not in self.runtime.ref.indices:
            return None
        return encounter, packet

    def inspector_body(self, encounter, packet) -> np.ndarray:
        rotation = np.asarray(self.runtime.snapshot["orientations"][encounter.target], dtype=float)
        return rotation.T @ np.asarray(packet["relative_com_state"][:3], dtype=float)

    def wanted(self, encounter, packet) -> dict[str, Any] | None:
        """The track the current mode asks for: off, the whole target, the chosen area, or in an auto survey the visible area the tour has reached."""
        if self.mode == "off":
            return None
        geometry = getattr(encounter, "geometry", None) or self.runtime.telescope_geometry(encounter.target)
        center = (np.asarray(geometry["minimum_m"]) + np.asarray(geometry["maximum_m"])) / 2
        area = self.area
        if self.mode == "auto":
            area = None
            if self.tour and packet.get("phase") == "survey":
                area = self.tour_area(encounter, packet, center)
        if area is None:
            return {"kind": "track", "mode": self.mode, "sensor": self.sensor or self.default_sensor(None), "point_body_m": center.tolist(), "area": None}
        row = next((row for row in self.catalog(encounter.target)["areas"] if row["area"] == area), None)
        if row is None:
            raise ValueError(f"{area!r} is not an inspection area of {encounter.target}")
        return {"kind": "track", "mode": self.mode, "sensor": self.sensor or self.default_sensor(area), "point_body_m": row["point_body_m"], "area": area}

    def tour_area(self, encounter, packet, center) -> str | None:
        from .common import knob

        et = float(packet["et"])
        dwell = float(knob("OBS_TRACK_AUTO_DWELL_S", 600.0))
        # the tour holds its area while the vehicle flies a burn attitude, so a new slew never starts under an outward push
        burning = ((packet.get("tracking") or {}).get("status") or {}).get("held") == "maneuver"
        if self.tour_index >= 0 and (burning or self.tour_switch_et is not None and et - self.tour_switch_et < dwell):
            return self.catalog(encounter.target)["areas"][self.tour_index]["area"]
        areas = self.catalog(encounter.target)["areas"]
        seen = {row["area"] for row in visible_areas(areas, self.inspector_body(encounter, packet), center)}
        for step in range(1, len(areas) + 1):
            index = (self.tour_index + step) % len(areas)
            if areas[index]["area"] in seen:
                self.tour_index, self.tour_switch_et = index, et
                return areas[index]["area"]
        self.tour_index, self.tour_switch_et = -1, et
        return None

    def tick(self):
        """Keep the solver's track equal to what the mode asks for; called at the UI refresh rate."""
        ready = self.encounter_ready()
        if ready is None:
            self.sent = None
            return None
        encounter, packet = ready
        command = self.wanted(encounter, packet)
        current = (packet.get("tracking") or {}).get("track")
        key = None if command is None else (command["mode"], command["sensor"], tuple(np.round(command["point_body_m"], 9)), command["area"])
        held = None if current is None else (current["mode"], current["sensor"], tuple(np.round(current["point_body_m"], 9)), current.get("area"))
        if key == held or (key, id(encounter.service)) == self.sent:
            return None
        accepted = encounter.fly(command or {"kind": "track", "mode": "off"})
        self.sent = (key, id(encounter.service))
        self.runtime.activity.emit("veritas.track", command=command or {"mode": "off"}, accepted=accepted.get("status") if isinstance(accepted, dict) else accepted)
        return accepted

    def request(self, mode=None, area=None, sensor=None, view=None):
        """A Director or MCP request: auto keeps the whole target or tours its visible areas, an area names one, a sensor chooses whose boresight is held on it, off returns to the centroid law."""
        if view is not None:
            if not isinstance(view, bool):
                raise ValueError("track view must be true or false")
            self.view = view
        if area is not None and mode is None:
            mode = "manual"
        if mode is not None:
            if mode not in TRACK_MODES + ("off",):
                raise ValueError(f"track mode must be one of {TRACK_MODES + ('off',)}, not {mode!r}")
            self.mode = mode
        if mode == "manual" and area is None and self.area is None:
            raise ValueError("a manual track names an area")
        if area is not None:
            self.area = area
        if sensor is not None:
            self.sensor = None if sensor == "default" else sensor
        if mode in ("auto", "off"):
            self.tour_index, self.tour_switch_et = -1, None
        accepted = self.tick()
        return {"mode": self.mode, "area": self.area if self.mode == "manual" else None, "sensor": self.sensor, "tour": self.tour, "view": self.view, "solver": accepted, "physical_state_changed": accepted is not None}

    def status(self) -> dict[str, Any] | None:
        encounter = getattr(self.runtime, "encounter", None)
        packet = getattr(encounter, "packet", None) or {}
        return (packet.get("tracking") or {}).get("status")

    def view_point(self, snapshot) -> np.ndarray | None:
        """Where the tracking viewport camera aims: the tracked point of the encounter target in the snapshot's world coordinates."""
        if not self.view:
            return None
        encounter = getattr(self.runtime, "encounter", None)
        packet = getattr(encounter, "packet", None)
        target = getattr(encounter, "target", None)
        if packet is None or target is None or target not in self.runtime.ref.indices or target not in snapshot.get("orientations", {}):
            return None
        track = (packet.get("tracking") or {}).get("track")
        if track is None:
            geometry = self.runtime.telescope_geometry(target)
            point = (np.asarray(geometry["minimum_m"]) + np.asarray(geometry["maximum_m"])) / 2
        else:
            point = np.asarray(track["point_body_m"], dtype=float)
        return np.asarray(snapshot["states"][self.runtime.ref.indices[target], :3], dtype=float) + np.asarray(snapshot["orientations"][target], dtype=float) @ point


def area_catalog(stage, target: str, exclude: tuple[str, ...] = UNINSPECTED_CLASSES) -> dict[str, Any]:
    """Inspection areas of a loaded target from its semantic classes: per class the bounds and centre in the target body frame, ordered by the class id the asset assigns."""
    from pxr import Usd, UsdGeom

    root = stage.GetPrimAtPath(f"/World/Bodies/{target}/MetersToStage/GeometryAlignment")
    if not root or not root.IsActive():
        raise ValueError(f"target {target} has no registered geometry to derive areas from")
    parent = UsdGeom.Xformable(root.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    ids = {}
    for prim in Usd.PrimRange(root):
        identifier = prim.GetAttribute("semantic:id")
        name = prim.GetAttribute("semantic:class")
        if identifier and identifier.Get() is not None and name and name.Get():
            ids[str(name.Get())] = int(identifier.Get())
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=False)
    boxes: dict[str, list[np.ndarray]] = {}
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        label = prim.GetAttribute("semantic:class")
        if not label or not label.Get():
            continue
        name = str(label.Get())
        if name in exclude:
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        corners = [parent.Transform(box.GetCorner(i)) for i in range(8)]
        boxes.setdefault(name, []).append(np.asarray(corners, dtype=float))
    areas = []
    for name, corners in boxes.items():
        stacked = np.concatenate(corners)
        low, high = stacked.min(axis=0), stacked.max(axis=0)
        areas.append({"area": name, "label": name.replace("_", " ").capitalize(), "class_id": ids.get(name), "minimum_m": low.tolist(), "maximum_m": high.tolist(),
                      "point_body_m": ((low + high) / 2).tolist(), "meshes": len(corners)})
    if not areas:
        raise ValueError(f"target {target} carries no labelled meshes to track")
    areas.sort(key=lambda row: (row["class_id"] is None, row["class_id"] if row["class_id"] is not None else 0, row["area"]))
    return {"schema": "observatory-track-areas-v1", "target": target, "frame": "target body (MetersToStage), metres", "areas": areas,
            "rule": "one area per inspected semantic class: the union of its mesh bounds, centred; the residual and inspector classes are not areas"}
