"""Safety-zone overlay of the live encounter: the shells the proximity controller enforces, drawn as depth-tested native lines around the moving target, and the approach corridor VERITAS H flew in on.

The shells are the controller's own conservative envelopes, read from the same configuration it flies with: the
enclosing sphere of the target bounds plus the inspector's enclosing radius plus a surface clearance. The keep-out shell
uses the minimum surface clearance, the survey ring the survey clearance, and the abort shell the initial clearance plus
the abort margin. The corridor is the straight path from the arrival point to the survey ring; its drawn width is a
presentation knob, because the controller holds no lateral corridor.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .common import knob

SHELLS = (
    ("keep_out", "minimum_surface_clearance_m", None),
    ("survey_ring", "survey_surface_clearance_m", None),
    ("abort_shell", "initial_surface_clearance_m", "abort_extra_clearance_m"),
)


def circle(center: np.ndarray, normal: np.ndarray, radius: float, segments: int) -> np.ndarray:
    """Points of a closed circle about a centre in the plane normal to a direction."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    helper = np.eye(3)[int(np.argmin(np.abs(n)))]
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    angles = np.linspace(0.0, 2.0 * np.pi, segments + 1)
    return np.asarray(center) + radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)


def shell_radii(config: dict[str, Any], bounds_body_m: np.ndarray, inspector_radius_m: float) -> dict[str, float]:
    """Centre-to-centre radius of each controller shell: target bounding sphere plus inspector radius plus the shell's clearance."""
    parameters = config["parameters"]
    box = np.asarray(bounds_body_m, dtype=float)
    target_radius = float(np.linalg.norm(np.diff(box, axis=0)[0] / 2))
    radii = {}
    for name, key, extra in SHELLS:
        clearance = float(parameters[key]) + (float(parameters[extra]) if extra else 0.0)
        radii[name] = target_radius + float(inspector_radius_m) + clearance
    return radii


class SafetyOverlay:
    """Native lines for the controller shells and the approach corridor of the encounter VERITAS H flies now."""

    COLORS = {"keep_out": (1.0, 0.25, 0.2, 0.95), "survey_ring": (0.46, 0.73, 0.0, 0.95), "abort_shell": (1.0, 0.62, 0.1, 0.85), "corridor": (0.3, 0.75, 1.0, 0.9)}

    def __init__(self, runtime):
        self.runtime = runtime
        self.visible = bool(knob("OBS_ZONES_VISIBLE", 1))
        self.arrival = {}
        self.metrics = {"lines": 0, "shells": {}}

    def show(self, visible: bool = True):
        if not isinstance(visible, bool):
            raise ValueError("zones visible must be true or false")
        self.visible = visible
        return {"zones": visible, "shells": dict(self.metrics.get("shells", {})), "physical_state_changed": False}

    def lines(self) -> tuple[list, list, list, list]:
        """World segments of every shell and the corridor in stage coordinates, empty when hidden or without an encounter."""
        r = self.runtime
        encounter = getattr(r, "encounter", None)
        packet = getattr(encounter, "packet", None)
        target = getattr(encounter, "target", None)
        config = getattr(encounter, "config", None)
        snapshot = getattr(r, "display_snapshot", None) or getattr(r, "snapshot", None)
        # the shells belong to the proximity controller; a recorded mission's replayed packet carries no controller state to draw them from
        owned = bool(getattr(encounter, "solver_owned", False)) and packet is not None and "relative_com_state" in packet
        if not self.visible or not owned or target is None or config is None or snapshot is None or target not in r.ref.indices or target not in snapshot.get("orientations", {}):
            self.metrics = {"lines": 0, "shells": {}}
            return [], [], [], []
        geometry = getattr(encounter, "geometry", None) or r.telescope_geometry(target)
        bounds = np.asarray([geometry["minimum_m"], geometry["maximum_m"]], dtype=float)
        rotation = np.asarray(snapshot["orientations"][target], dtype=float)
        origin = np.asarray(snapshot["states"][r.ref.indices[target], :3], dtype=float)
        center = origin + rotation @ bounds.mean(axis=0)
        radii = shell_radii(config, bounds, float(packet.get("enclosing_radius_about_com_m", 0.0)))
        segments = int(knob("OBS_ZONE_SEGMENTS", 96))
        width = float(knob("OBS_ZONE_WIDTH_PX", 2.0))
        eye = np.asarray(getattr(r, "display_eye", r.eye), dtype=float)
        polylines = []
        for name, radius in radii.items():
            # the outline the camera sees and the target's own equator, so the sphere reads from any view
            polylines.append((name, circle(center, eye - center, radius, segments)))
            polylines.append((name, circle(center, rotation[:, 2], radius, segments)))
        relative = np.asarray(packet["relative_com_state"][:3], dtype=float)
        key = (target, getattr(encounter, "directory", None))
        if key not in self.arrival:
            # the first accepted state of this encounter is where VERITAS H arrived; the corridor runs from there to the ring
            self.arrival[key] = rotation.T @ relative
        start_body = self.arrival[key]
        start = origin + rotation @ start_body
        bearing = (start - center) / np.linalg.norm(start - center)
        ring = center + bearing * radii["survey_ring"]
        corridor = float(knob("OBS_ZONE_CORRIDOR_RADIUS_M", 2.0))
        polylines.append(("corridor", np.stack([start, ring])))
        polylines.append(("corridor", circle(start, bearing, corridor, segments // 4)))
        polylines.append(("corridor", circle(ring, bearing, corridor, segments // 4)))
        starts, ends, colors, widths = [], [], [], []
        for name, points in polylines:
            stage = (points - np.asarray(r.origin)) @ np.asarray(r.frame_r) / float(r.units)
            for a, b in zip(stage[:-1], stage[1:], strict=True):
                starts.append(tuple(float(v) for v in a))
                ends.append(tuple(float(v) for v in b))
                colors.append(self.COLORS[name])
                widths.append(width)
        self.metrics = {"lines": len(starts), "shells": {name: float(radius) for name, radius in radii.items()}, "corridor_presentation_radius_m": corridor, "target": target}
        return starts, ends, colors, widths
