"""Plan VERITAS H's lights from what its cameras see.

Each decision traces a grid of rays from every camera that matters (the tracked sensor, the navigation camera and the
Director viewport) onto the target's thermal-state mesh on the GPU, and marks each visible point lit or in shadow with
a ray toward the Sun. A second kernel measures what every light would deliver at each shadowed point: its beam profile,
distance and incidence, and whether the target itself blocks it. Each floodlight is aimed inside its gimbal travel at
the shadowed points it can still help; the strobe heads are fixed along the telephoto boresight. Lights are added in
order of shadowed view made visible per watt, each shadowed point credited in proportion to how near its light comes to
the need, until the views are served or the battery's power budget is spent; the cameras other than the tracked sensor
lose weight as the charge falls.
The inspector's own body is not in the mesh, so it casts no shadow on the plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from .common import knob
from .inspector_aim import beam_direction, pan_tilt_for


@wp.kernel
def _view_samples(mesh: wp.uint64, tri_n: wp.array(dtype=wp.vec3), origin: wp.vec3, right: wp.vec3, up: wp.vec3, fwd: wp.vec3, tan_w: float, tan_h: float, nx: int, ny: int,
                  sun: wp.vec3, offset: float, reach: float, sigma: float,
                  points: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), hit: wp.array(dtype=wp.int32), lit: wp.array(dtype=wp.int32), weight: wp.array(dtype=float)):
    # one pinhole ray per grid cell, row 0 at the top; the weight favours the centre of the frame, where the camera looks
    i = wp.tid()
    x = (float(i % nx) + 0.5) / float(nx) * 2.0 - 1.0
    y = 1.0 - (float(i // nx) + 0.5) / float(ny) * 2.0
    d = wp.normalize(fwd + right * (x * tan_w) + up * (y * tan_h))
    weight[i] = wp.exp(-0.5 * (x * x + y * y) / (sigma * sigma))
    hit[i] = 0
    lit[i] = 0
    q = wp.mesh_query_ray(mesh, origin, d, reach)
    if not q.result:
        return
    n = tri_n[q.face]
    if wp.dot(n, d) > 0.0:
        n = -n
    p = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    hit[i] = 1
    points[i] = p
    normals[i] = n
    if wp.dot(n, sun) <= 0.0:
        return
    s = wp.mesh_query_ray(mesh, p + n * offset, sun, reach)
    if not s.result:
        lit[i] = 1


@wp.kernel
def _light_lux(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), pos: wp.array(dtype=wp.vec3), axis: wp.array(dtype=wp.vec3),
               cd: wp.array(dtype=float), cos_outer: wp.array(dtype=float), cos_inner: wp.array(dtype=float), n_lights: int, offset: float, meters_per_unit: float,
               lux: wp.array(dtype=float)):
    # illuminance of one light at one point: its intensity off the beam axis through the shaping cone's soft edge, the cosine of incidence, the inverse square, zero where the target blocks it
    tid = wp.tid()
    i = tid // n_lights
    k = tid % n_lights
    lux[tid] = 0.0
    to_light = pos[k] - points[i]
    dist = wp.length(to_light)
    if dist <= 2.0 * offset:
        return
    l_dir = to_light / dist
    cos_i = wp.dot(normals[i], l_dir)
    if cos_i <= 0.0:
        return
    c = wp.dot(-l_dir, axis[k])
    if c <= cos_outer[k]:
        return
    profile = 1.0
    if c < cos_inner[k]:
        t = (c - cos_outer[k]) / wp.max(cos_inner[k] - cos_outer[k], 1.0e-6)
        profile = t * t * (3.0 - 2.0 * t)
    q = wp.mesh_query_ray(mesh, points[i] + normals[i] * offset, l_dir, dist - 2.0 * offset)
    if q.result:
        return
    dm = dist * meters_per_unit
    lux[tid] = cd[k] * profile * cos_i / (dm * dm)


@dataclass
class Camera:
    """One camera the plan serves, in the target mesh's frame and units."""

    name: str
    role: str
    position: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    tan_half_w: float
    tan_half_h: float
    need_lux: float
    kinds: tuple[str, ...]
    weight: float = 1.0


@dataclass
class Light:
    """One light in the target mesh's frame: a fixed strobe head with its axis, or a floodlight with its gimbal pivot, body axes and travel."""

    name: str
    kind: str
    position: np.ndarray
    on_axis_cd: float
    cone_half_rad: float
    softness: float
    power_w: float
    axis: np.ndarray | None = None
    body_axes: np.ndarray | None = None
    pan_limits: tuple[float, float] = (-math.pi, math.pi)
    tilt_limits: tuple[float, float] = (-math.pi / 2, math.pi / 2)
    aim: dict = field(default_factory=dict)


def secondary_weight(battery_fraction: float) -> float:
    """The share of its weight a camera other than the tracked sensor keeps: all of it at the full mark, none at the low mark, so a falling charge goes to the tracked view first."""
    full, low = knob("OBS_LAMP_BATTERY_FULL", 0.6), knob("OBS_LAMP_BATTERY_LOW", 0.3)
    if not np.isfinite(battery_fraction):
        return 1.0
    return float(np.clip((battery_fraction - low) / max(full - low, 1e-9), 0.0, 1.0))


def power_budget(battery_fraction: float, strobe_w: float, flood_w: float, floods: int) -> dict:
    """The lamp power the battery allows: every light above the full mark, one to all floodlights between the low and full marks, the strobes alone down to the floor, nothing below it."""
    full, low, floor = knob("OBS_LAMP_BATTERY_FULL", 0.6), knob("OBS_LAMP_BATTERY_LOW", 0.3), knob("OBS_LAMP_BATTERY_FLOOR", 0.15)
    if not np.isfinite(battery_fraction):
        return {"budget_w": math.inf, "tier": "unknown battery"}
    if battery_fraction >= full:
        return {"budget_w": math.inf, "tier": "full"}
    if battery_fraction >= low:
        count = 1 + (floods - 1) * (battery_fraction - low) / max(full - low, 1e-9)
        return {"budget_w": strobe_w + flood_w * count + 1e-6, "tier": f"{count:.1f} floodlights"}
    if battery_fraction >= floor:
        return {"budget_w": strobe_w + 1e-6, "tier": "strobes only"}
    return {"budget_w": 0.0, "tier": "lights off to save the battery"}


class LampPlanner:
    """The traced samples of each camera and the per-light illuminance at them, on the device of the target's mesh."""

    def __init__(self, mesh, tri_n, meters_per_unit: float, device: str):
        self.mesh, self.tri_n, self.mpu, self.device = mesh, tri_n, float(meters_per_unit), device

    def samples(self, camera: Camera, sun: np.ndarray, grid: tuple[int, int]) -> dict:
        nx, ny = grid
        n = nx * ny
        out = {key: wp.empty(n, dtype=dtype, device=self.device) for key, dtype in (("points", wp.vec3), ("normals", wp.vec3), ("hit", wp.int32), ("lit", wp.int32), ("weight", float))}
        f = camera.forward / np.linalg.norm(camera.forward)
        r = np.cross(f, camera.up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        offset = knob("OBS_LAMP_RAY_OFFSET_M", 0.02) / self.mpu
        reach = knob("OBS_LAMP_AUTO_RANGE_M", 1000.0) / self.mpu
        wp.launch(_view_samples, dim=n, inputs=[self.mesh.id, self.tri_n, wp.vec3(*camera.position), wp.vec3(*r), wp.vec3(*u), wp.vec3(*f), float(camera.tan_half_w), float(camera.tan_half_h),
                                                 nx, ny, wp.vec3(*sun), float(offset), float(reach), float(knob("OBS_LAMP_CENTRE_SIGMA", 0.6))],
                  outputs=[out["points"], out["normals"], out["hit"], out["lit"], out["weight"]], device=self.device)
        return {key: value.numpy() for key, value in out.items()}

    def lux(self, points: np.ndarray, normals: np.ndarray, lights: list[Light]) -> np.ndarray:
        """Illuminance in lux of each light at each point, shape (points, lights)."""
        if not len(points) or not lights:
            return np.zeros((len(points), len(lights)))
        offset = knob("OBS_LAMP_RAY_OFFSET_M", 0.02) / self.mpu
        w = lambda a, dt: wp.array(np.ascontiguousarray(a), dtype=dt, device=self.device)  # noqa: E731
        axes = np.array([light.axis for light in lights], dtype=np.float32)
        cones = np.array([light.cone_half_rad for light in lights])
        out = wp.empty(len(points) * len(lights), dtype=float, device=self.device)
        wp.launch(_light_lux, dim=len(points) * len(lights), inputs=[self.mesh.id, w(points.astype(np.float32), wp.vec3), w(normals.astype(np.float32), wp.vec3),
                                                                      w(np.array([light.position for light in lights], dtype=np.float32), wp.vec3), w(axes, wp.vec3),
                                                                      w(np.array([light.on_axis_cd for light in lights], dtype=np.float32), float), w(np.cos(cones).astype(np.float32), float),
                                                                      w(np.cos(cones * (1.0 - np.array([light.softness for light in lights]))).astype(np.float32), float), len(lights), float(offset), self.mpu],
                  outputs=[out], device=self.device)
        return out.numpy().reshape(len(points), len(lights))


def aim_flood(light: Light, points: np.ndarray, weights: np.ndarray) -> bool:
    """Turn a floodlight onto the weighted centroid of the points it should light, inside its gimbal travel; the axis it then has is the one the pan and tilt give."""
    if not len(points) or weights.sum() <= 0:
        return False
    centre = (points * weights[:, None]).sum(axis=0) / weights.sum()
    direction_body = light.body_axes @ (centre - light.position)
    if np.linalg.norm(direction_body) <= 0:
        return False
    pan, tilt = pan_tilt_for(direction_body)
    pan = float(np.clip(pan, *light.pan_limits))
    tilt = float(np.clip(tilt, *light.tilt_limits))
    light.aim = {"pan_rad": pan, "tilt_rad": tilt, "point": centre.tolist()}
    light.axis = light.body_axes.T @ beam_direction(pan, tilt)
    light.axis = light.axis / np.linalg.norm(light.axis)
    return True


def plan(planner: LampPlanner, cameras: list[Camera], lights: list[Light], sun: np.ndarray, budget_w: float, want) -> dict:
    """Which lights to switch on, where each floodlight points, and what each camera sees: its target cover, the share of it in shadow, and the share the chosen lights make visible; want(name, cover, dark_share) says whether a camera asks for light."""
    grid = (int(knob("OBS_LAMP_GRID_X", 48)), int(knob("OBS_LAMP_GRID_Y", 40)))
    rows, report = [], {}
    for camera in cameras:
        s = planner.samples(camera, sun, grid)
        hit, lit, weight = s["hit"] > 0, s["lit"] > 0, s["weight"]
        target = float((weight * hit).sum())
        dark = hit & ~lit
        report[camera.name] = {"role": camera.role, "cover": float(hit.mean()), "dark_share": float((weight * dark).sum() / target) if target > 0 else 0.0, "need_lux": camera.need_lux, "kinds": list(camera.kinds)}
        report[camera.name]["wants_light"] = bool(want(camera.name, report[camera.name]["cover"], report[camera.name]["dark_share"]))
        # a view the battery has weighted to zero asks for nothing, so its shadow neither draws power nor leaves the served share undefined
        if report[camera.name]["wants_light"] and dark.any() and camera.weight > 0:
            index = np.flatnonzero(dark)
            rows.append({"camera": camera.name, "points": s["points"][index], "normals": s["normals"][index], "weight": weight[index] * camera.weight / max(target, 1e-9),
                         "need": np.full(len(index), camera.need_lux), "kinds": camera.kinds})
    if not rows:
        return {"on": [], "aims": {}, "cameras": report, "served_share": None, "power_w": 0.0}
    points = np.concatenate([r["points"] for r in rows])
    normals = np.concatenate([r["normals"] for r in rows])
    weight = np.concatenate([r["weight"] for r in rows])
    need = np.concatenate([r["need"] for r in rows])
    owner = np.concatenate([np.full(len(r["points"]), i) for i, r in enumerate(rows)])
    allowed = {light.name: np.concatenate([np.full(len(r["points"]), light.kind in r["kinds"]) for r in rows]) for light in lights}
    total = weight.sum()
    strobes = [light for light in lights if light.kind == "strobe"]
    floods = [light for light in lights if light.kind == "flood"]
    received = np.zeros(len(points))
    lux = {}
    if strobes:
        for light, column in zip(strobes, planner.lux(points, normals, strobes).T, strict=True):
            lux[light.name] = column * allowed[light.name]

    def served(level):
        # a lit point counts in proportion to how near it comes to the need, up to fully visible, so a light that brings a shadow most of the way still counts
        return float((weight * np.minimum(level / need, 1.0)).sum())

    def refresh_floods(remaining):
        # every floodlight not yet on turns onto the shadowed points it may serve that are still short of light
        short = received < need
        active = [light for light in remaining if aim_flood(light, points[short & allowed[light.name]], weight[short & allowed[light.name]])]
        if active:
            for light, column in zip(active, planner.lux(points, normals, active).T, strict=True):
                lux[light.name] = column * allowed[light.name]
        for light in remaining:
            if light not in active:
                lux[light.name] = np.zeros(len(points))

    chosen, spent = [], 0.0
    target_share, min_gain = knob("OBS_LAMP_SERVE_TARGET", 0.85), knob("OBS_LAMP_MIN_GAIN", 0.03)
    refresh_floods(floods)
    while True:
        base = served(received)
        if base >= target_share * total:
            break
        # one light may fall short where several of its kind together reach the need, so the candidates are each light and the strongest two, three or more of a kind together
        candidates = [[light] for light in lights if light not in chosen]
        for kind in ("strobe", "flood"):
            pool = sorted((light for light in lights if light.kind == kind and light not in chosen), key=lambda light: -float((weight * np.minimum(lux[light.name], need)).sum()))
            candidates += [pool[:n] for n in range(2, len(pool) + 1)]
        best, best_ratio = None, 0.0
        for group in candidates:
            power = sum(light.power_w for light in group)
            if spent + power > budget_w:
                continue
            gain = served(received + sum(lux[light.name] for light in group)) - base
            if gain < min_gain * total:
                continue
            ratio = gain / max(power, 1e-6)
            if ratio > best_ratio:
                best, best_ratio = group, ratio
        if best is None:
            break
        chosen += best
        spent += sum(light.power_w for light in best)
        received = received + sum(lux[light.name] for light in best)
        refresh_floods([light for light in floods if light not in chosen])
    for i, r in enumerate(rows):
        mask = owner == i
        report[r["camera"]]["served_share"] = float((weight[mask] * np.minimum(received[mask] / need[mask], 1.0)).sum() / max(weight[mask].sum(), 1e-12))
        report[r["camera"]]["full_share"] = float((weight[mask] * (received[mask] >= need[mask])).sum() / max(weight[mask].sum(), 1e-12))
    return {"on": [light.name for light in chosen], "aims": {light.name: light.aim for light in chosen if light.kind == "flood"}, "cameras": report,
            "served_share": served(received) / total, "power_w": spent, "dark_points": int(len(points))}
