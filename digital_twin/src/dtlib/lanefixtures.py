"""Geometry and radiometry fixtures for every render lane: a target grid over the field of view at each published range, lit by the release sun.

Every expectation is derived from published inputs: the sensor intrinsics from the inspector camera block, the ranges
from the footprint table, the light from the release's own distant light, and the target albedos from the published
exposure so each target sits at a declared linear output level. The measurement reads a lane's own buffers and compares
them with the pinhole projection of the target corners, the ray distance to the target and backdrop planes, and the
Lambert radiance the published exposure predicts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

TARGET_CLASS = "fixture_target"
BACKDROP_CLASS = "fixture_backdrop"
FIXTURES_ROOT = "/World/LaneFixtures"
# the fraction of a target's half side trimmed from each end of the band its levels and profiles are read along
INNER_FRACTION = 0.5


def srgb_encode(linear: Any) -> Any:
    linear = np.clip(np.asarray(linear, dtype=np.float64), 0.0, None)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)


def srgb_decode(encoded: Any) -> Any:
    encoded = np.clip(np.asarray(encoded, dtype=np.float64), 0.0, None)
    return np.where(encoded <= 0.04045, encoded / 12.92, np.power((encoded + 0.055) / 1.055, 2.4))


def rtx_exposure_gain(exposure_time_s: float, film_iso: float, f_number: float, responsivity: float) -> float:
    """The linear gain the hypothesis under test assigns RTX's physical camera: time times ISO over 100 over the f-number squared, times responsivity."""
    return exposure_time_s * (film_iso / 100.0) / (f_number * f_number) * responsivity


def release_sun(release: Path) -> dict[str, Any]:
    """The release's one active distant light: the world direction toward it and its irradiance, intensity times two to the exposure times colour."""
    from pxr import UsdLux

    stage = Usd.Stage.Open(str(release))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    lights = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdLux.DistantLight) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        light = UsdLux.DistantLight(prim)
        matrix = cache.GetLocalToWorldTransform(prim)
        toward = np.asarray(matrix.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0)), dtype=np.float64)
        toward /= np.linalg.norm(toward)
        color = np.asarray(light.GetColorAttr().Get() or Gf.Vec3f(1, 1, 1), dtype=np.float64)
        scale = float(light.GetIntensityAttr().Get() or 1.0) * 2.0 ** float(light.GetExposureAttr().Get() or 0.0)
        lights.append({"path": str(prim.GetPath()), "toward": toward.tolist(), "irradiance_rgb": (scale * color).tolist(), "irradiance_luma": float(scale * (color @ np.array([0.2126, 0.7152, 0.0722]))), "angle_deg": float(light.GetAngleAttr().Get() or 0.0)})
    if len(lights) != 1:
        raise ValueError(f"expected one visible distant light in {release}, found {[light['path'] for light in lights]}")
    return lights[0]


def scene_bounds(release: Path) -> dict[str, Any]:
    """The release's world bounding box over default and render purposes, as a centre and a bounding radius."""
    stage = Usd.Stage.Open(str(release))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    lo, hi = np.asarray(box.GetMin(), dtype=np.float64), np.asarray(box.GetMax(), dtype=np.float64)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError(f"the release {release} has no finite world bound")
    return {"min": lo.tolist(), "max": hi.tolist(), "centre": ((lo + hi) / 2).tolist(), "radius": float(np.linalg.norm(hi - lo) / 2)}


@dataclass(frozen=True)
class Sensor:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    focal_length_mm: float
    horizontal_aperture_mm: float
    vertical_aperture_mm: float

    @classmethod
    def from_spec(cls, camera: dict[str, Any]) -> Sensor:
        width, height = (int(v) for v in camera["resolution_pixels"])
        pitch = float(camera["pixel_pitch_m"])
        focal = float(camera["focal_length_m"])
        intrinsics = camera["intrinsics_pixels"]
        sensor = cls(width, height, focal / pitch, focal / pitch, width / 2.0, height / 2.0, focal * 1e3, width * pitch * 1e3, height * pitch * 1e3)
        published = (float(intrinsics[0][0]), float(intrinsics[1][1]), float(intrinsics[0][2]), float(intrinsics[1][2]))
        derived = (sensor.fx, sensor.fy, sensor.cx, sensor.cy)
        if any(abs(a - b) > 1e-6 * max(1.0, abs(a)) for a, b in zip(published, derived, strict=True)):
            raise ValueError(f"published intrinsics {published} disagree with those the camera block implies {derived}")
        return sensor


def published_camera(spec_path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """The camera block an inspector specification publishes, followed through the source a later specification pins for its camera geometry."""
    import hashlib

    import yaml

    def digest(path: Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    spec = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8"))
    if "camera" in spec:
        return spec["camera"], {"spec": str(spec_path), "spec_sha256": digest(spec_path), "camera_source": str(spec_path), "camera_source_sha256": digest(spec_path)}
    # inspector v3's specification restates no camera: its geometry names the block it adopts, and its extends entry pins that file
    source = str(spec["sensors"]["camera"]["geometry"]["source"])
    path, _, block = source.partition(" ")
    pinned = spec.get("extends") or {}
    if block != "camera block" or pinned.get("path") != path:
        raise ValueError(f"{spec_path} names its camera as {source!r}, which is not the camera block of the sheet it extends ({pinned.get('path')})")
    if digest(Path(path)) != pinned.get("sha256"):
        raise ValueError(f"{path} sha256 {digest(Path(path))[:16]} differs from the {str(pinned.get('sha256'))[:16]} {spec_path} pins for its camera")
    camera = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["camera"]
    return camera, {"spec": str(spec_path), "spec_sha256": digest(spec_path), "camera_source": path, "camera_source_sha256": pinned["sha256"]}


def subpixel_phases(count: int) -> list[tuple[float, float]]:
    """One (u, v) sub-pixel phase per target, spread evenly over the pixel on each axis and decorrelated between the axes."""
    stride = next(k for k in range(max(2, count // 2 + 1), 2 * count + 2) if math.gcd(k, count) == 1) if count > 1 else 1
    return [(k / count, (k * stride % count) / count) for k in range(count)]


def layout(sensor: Sensor, ranges: list[float], *, sun_toward: np.ndarray, scene_centre: np.ndarray, scene_radius: float, grid_fraction: float, target_px: float, backset_m: float, standoff_factor: float, lateral_spacing_factor: float, backdrop_margin: float, stage_up: np.ndarray, phased: bool = True) -> dict[str, Any]:
    """Cameras, target grids and backdrops for every range, sunward of the observatory so nothing shadows them."""
    toward = np.asarray(sun_toward, dtype=np.float64)
    toward /= np.linalg.norm(toward)
    forward = -toward
    up = np.asarray(stage_up, dtype=np.float64) - np.dot(stage_up, forward) * forward
    up /= np.linalg.norm(up)
    right = np.cross(forward, up)
    r_max = max(ranges)
    camera_plane = scene_centre + toward * (scene_radius * standoff_factor + r_max + backset_m)
    half_w = sensor.width / 2.0 / sensor.fx
    half_h = sensor.height / 2.0 / sensor.fy
    widest = 2 * (r_max + backset_m) * max(half_w, half_h) * backdrop_margin
    spacing = widest * lateral_spacing_factor
    groups = []
    offsets = [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    # each target's leading edges sit at their own fraction of a pixel, so a lane's sampling is measured across the pixel
    phases = subpixel_phases(len(offsets)) if phased else [None] * len(offsets)
    for index, r in enumerate(sorted(ranges)):
        lateral = (index - (len(ranges) - 1) / 2.0) * spacing
        eye = camera_plane + right * lateral
        targets = []
        side = target_px * r / sensor.fx
        for (gx, gy), phase in zip(offsets, phases, strict=True):
            u = sensor.cx + gx * grid_fraction * sensor.width / 2.0
            v = sensor.cy + gy * grid_fraction * sensor.height / 2.0
            if phase is not None:
                u += (phase[0] - (u - target_px / 2.0)) % 1.0
                v += (phase[1] - (v - target_px / 2.0)) % 1.0
            x = (u - sensor.cx) / sensor.fx * r
            y = -(v - sensor.cy) / sensor.fy * r
            centre = eye + forward * r + right * x + up * y
            targets.append({
                "name": f"r{int(round(r)):03d}_{'lcr'[gx + 1]}{'tmb'[gy + 1]}", "grid": [gx, gy], "centre": centre.tolist(), "side_m": side, "subpixel_phase": list(phase) if phase is not None else None,
                "expected_px": {"u_left": sensor.cx + sensor.fx * (x - side / 2) / r, "u_right": sensor.cx + sensor.fx * (x + side / 2) / r, "v_top": sensor.cy - sensor.fy * (y + side / 2) / r, "v_bottom": sensor.cy - sensor.fy * (y - side / 2) / r, "u_centre": u, "v_centre": v},
            })
        backdrop_half = (r + backset_m) * max(half_w, half_h) * backdrop_margin
        groups.append({
            "range_m": r, "eye": eye.tolist(), "look_at": (eye + forward * r).tolist(), "up": up.tolist(), "targets": targets,
            "backdrop": {"centre": (eye + forward * (r + backset_m)).tolist(), "half_width_m": backdrop_half}, "backset_m": backset_m,
        })
    return {"forward": forward.tolist(), "right": right.tolist(), "up": up.tolist(), "sun_toward": toward.tolist(), "camera_plane_distance_m": float(np.dot(camera_plane - scene_centre, toward)), "spacing_m": spacing, "groups": groups}


def albedos(level_target: float, level_backdrop: float, *, gain: float, irradiance: float) -> dict[str, float]:
    """Lambert albedos that put a sun-facing target and backdrop at the declared linear output levels under an exposure gain."""
    out = {}
    for name, level in (("target", level_target), ("backdrop", level_backdrop)):
        albedo = float(level) * math.pi / (gain * irradiance)
        if not 0.0 < albedo <= 1.0:
            raise ValueError(f"{name} level {level} needs albedo {albedo:.4f} under gain {gain:.4g} and irradiance {irradiance:.4g}; outside (0, 1]")
        out[name] = albedo
    return out


def _lambert(stage: Usd.Stage, path: str, albedo: float) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(albedo, albedo, albedo))
    # the specular workflow with a black specular colour is UsdPreviewSurface's pure Lambert surface
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _quad(stage: Usd.Stage, path: str, centre: list[float], right: np.ndarray, up: np.ndarray, half_u: float, half_v: float, label: str, material: UsdShade.Material, *, casts_shadows: bool = True) -> None:
    c = np.asarray(centre, dtype=np.float64)
    corners = [c - right * half_u - up * half_v, c + right * half_u - up * half_v, c + right * half_u + up * half_v, c - right * half_u + up * half_v]
    normal = np.cross(right, up)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in corners])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(*map(float, normal))] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    prim = mesh.GetPrim()
    prim.AddAppliedSchema("SemanticsLabelsAPI:class")
    prim.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set([label])
    prim.CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(label)
    if not casts_shadows:
        # the sun lies along the optical axis, so a target's shadow on its backdrop would border its inner edges
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def author(release: Path, out_usda: Path, plan: dict[str, Any], albedo: dict[str, float]) -> dict[str, Any]:
    """The fixture stage: the release sublayered, the target grids and backdrops over it, the release's units and up axis carried."""
    base = Usd.Stage.Open(str(release))
    out_usda.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(out_usda))
    layer.subLayerPaths.append(str(release))
    layer.defaultPrim = base.GetRootLayer().defaultPrim
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, UsdGeom.GetStageMetersPerUnit(base))
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, UsdGeom.GetStageUpAxis(base))
    layer.Save()
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(stage.GetRootLayer())
    UsdGeom.Xform.Define(stage, FIXTURES_ROOT)
    target_material = _lambert(stage, f"{FIXTURES_ROOT}/Looks/Target", albedo["target"])
    backdrop_material = _lambert(stage, f"{FIXTURES_ROOT}/Looks/Backdrop", albedo["backdrop"])
    right, up = np.asarray(plan["right"]), np.asarray(plan["up"])
    for group in plan["groups"]:
        root = f"{FIXTURES_ROOT}/Range_{int(round(group['range_m'])):03d}"
        UsdGeom.Xform.Define(stage, root)
        half = group["backdrop"]["half_width_m"]
        _quad(stage, f"{root}/Backdrop", group["backdrop"]["centre"], right, up, half, half, BACKDROP_CLASS, backdrop_material)
        for target in group["targets"]:
            _quad(stage, f"{root}/{target['name']}", target["centre"], right, up, target["side_m"] / 2, target["side_m"] / 2, TARGET_CLASS, target_material, casts_shadows=False)
    stage.GetRootLayer().Save()
    check = Usd.Stage.Open(str(out_usda))
    if UsdGeom.GetStageMetersPerUnit(check) != UsdGeom.GetStageMetersPerUnit(base) or UsdGeom.GetStageUpAxis(check) != UsdGeom.GetStageUpAxis(base):
        raise RuntimeError("the fixture stage's units or up axis differ from the release's after reopening")
    targets = sum(len(group["targets"]) for group in plan["groups"])
    return {"path": str(out_usda), "release": str(release), "targets": targets, "groups": len(plan["groups"]), "albedo": albedo, "meters_per_unit": UsdGeom.GetStageMetersPerUnit(check), "up_axis": str(UsdGeom.GetStageUpAxis(check))}


def views(plan: dict[str, Any], sensor: Sensor, exposure_time_s: float) -> list[dict[str, Any]]:
    """One capture view per range, on the published intrinsics and exposure."""
    return [{
        "name": f"fixture_r{int(round(group['range_m'])):03d}", "position": group["eye"], "look_at": group["look_at"], "up": group["up"],
        "focal_length_mm": sensor.focal_length_mm, "horizontal_aperture_mm": sensor.horizontal_aperture_mm, "vertical_aperture_mm": sensor.vertical_aperture_mm,
        "exposure_time_s": exposure_time_s,
    } for group in plan["groups"]]


def _edge(profile: np.ndarray, start: int, stop: int, *, level_in: float, level_out: float, inside_after: bool) -> float | None:
    """Edge position, in continuous pixel coordinates, from the covered fraction integrated over a window holding the whole transition.

    Exact for an area-sampled edge and unbiased under any symmetric blur; a point-sampled edge reads as its pixel boundary.
    """
    if start < 0 or stop > len(profile) or stop - start < 2 or level_in == level_out:
        return None
    coverage = (np.asarray(profile[start:stop], dtype=np.float64) - level_out) / (level_in - level_out)
    if not np.isfinite(coverage).all():
        return None
    covered = float(coverage.sum())
    return float(stop - covered) if inside_after else float(start + covered)


def measure(luma_linear: np.ndarray, distance: np.ndarray, group: dict[str, Any], sensor: Sensor, *, window_px: float, expected_linear: dict[str, float]) -> list[dict[str, Any]]:
    """Edges, depth and radiance of every target in one view, against the pinhole projection, the plane distances and the Lambert prediction."""
    rows = []
    r, b = group["range_m"], group["backset_m"]
    luma = np.asarray(luma_linear, dtype=np.float64)
    for target in group["targets"]:
        e = target["expected_px"]
        row_index = int(math.floor(e["v_centre"]))
        col_index = int(math.floor(e["u_centre"]))
        # profiles, levels and side bands are read along the middle half of each side, clear of the corners; a straight
        # edge is averaged along its length and every level is a mean, the statistic the integrated coverage is consistent with
        half = (e["u_right"] - e["u_left"]) / 2
        band_v = slice(int(e["v_top"] + half * INNER_FRACTION), int(e["v_bottom"] - half * INNER_FRACTION))
        band_u = slice(int(e["u_left"] + half * INNER_FRACTION), int(e["u_right"] - half * INNER_FRACTION))
        horizontal = luma[band_v, :].mean(axis=0)
        vertical = luma[:, band_u].mean(axis=1)
        inner = luma[band_v, band_u]
        near, far = int(math.ceil(window_px)), int(math.ceil(window_px * 2))
        # the backdrop on each side of the target, sampled beyond the edge window, so a lane that shadows or blooms one side shows it
        sides = {
            "u_left": horizontal[max(0, int(e["u_left"]) - far):max(0, int(e["u_left"]) - near)],
            "u_right": horizontal[int(e["u_right"]) + near + 1:int(e["u_right"]) + far + 1],
            "v_top": vertical[max(0, int(e["v_top"]) - far):max(0, int(e["v_top"]) - near)],
            "v_bottom": vertical[int(e["v_bottom"]) + near + 1:int(e["v_bottom"]) + far + 1],
        }
        side_levels = {edge: float(np.mean(values)) if values.size else float("nan") for edge, values in sides.items()}
        level_in = float(np.mean(inner)) if inner.size else float("nan")
        level_out = float(np.nanmedian(list(side_levels.values())))
        w = near
        measured = {
            "u_left": _edge(horizontal, int(e["u_left"]) - w, int(e["u_left"]) + w + 1, level_in=level_in, level_out=side_levels["u_left"], inside_after=True),
            "u_right": _edge(horizontal, int(e["u_right"]) - w, int(e["u_right"]) + w + 1, level_in=level_in, level_out=side_levels["u_right"], inside_after=False),
            "v_top": _edge(vertical, int(e["v_top"]) - w, int(e["v_top"]) + w + 1, level_in=level_in, level_out=side_levels["v_top"], inside_after=True),
            "v_bottom": _edge(vertical, int(e["v_bottom"]) - w, int(e["v_bottom"]) + w + 1, level_in=level_in, level_out=side_levels["v_bottom"], inside_after=False),
        }
        errors = {edge: (measured[edge] - e[edge]) if measured[edge] is not None else None for edge in measured}
        ray = math.sqrt(1 + ((col_index + 0.5 - sensor.cx) / sensor.fx) ** 2 + ((row_index + 0.5 - sensor.cy) / sensor.fy) ** 2)
        backdrop_col = int(e["u_left"] - window_px * 0.75)
        backdrop_ray = math.sqrt(1 + ((backdrop_col + 0.5 - sensor.cx) / sensor.fx) ** 2 + ((row_index + 0.5 - sensor.cy) / sensor.fy) ** 2)
        depth = float(distance[row_index, col_index])
        backdrop_depth = float(distance[row_index, backdrop_col]) if 0 <= backdrop_col < distance.shape[1] else float("nan")
        rows.append({
            "range_m": r, "target": target["name"], "grid_x": target["grid"][0], "grid_y": target["grid"][1],
            **{f"expected_{k}": v for k, v in e.items() if k in measured}, **{f"measured_{k}": v for k, v in measured.items()}, **{f"error_{k}": v for k, v in errors.items()},
            "worst_edge_error_px": max((abs(v) for v in errors.values() if v is not None), default=float("nan")),
            "missing_edges": sum(v is None for v in errors.values()),
            "span_u_error_px": (errors["u_right"] - errors["u_left"]) if errors["u_right"] is not None and errors["u_left"] is not None else None,
            "centre_u_error_px": (errors["u_right"] + errors["u_left"]) / 2 if errors["u_right"] is not None and errors["u_left"] is not None else None,
            "centre_v_error_px": (errors["v_top"] + errors["v_bottom"]) / 2 if errors["v_top"] is not None and errors["v_bottom"] is not None else None,
            "expected_distance_m": r * ray, "measured_distance_m": depth, "distance_error_m": depth - r * ray,
            "expected_backdrop_distance_m": (r + b) * backdrop_ray, "measured_backdrop_distance_m": backdrop_depth, "backdrop_distance_error_m": backdrop_depth - (r + b) * backdrop_ray,
            "target_linear": level_in, "backdrop_linear": level_out, "expected_target_linear": expected_linear["target"], "expected_backdrop_linear": expected_linear["backdrop"],
            "target_radiometric_ratio": level_in / expected_linear["target"] if expected_linear["target"] else float("nan"),
            "contrast_linear": level_in - level_out,
            **{f"backdrop_{edge}_linear": level for edge, level in side_levels.items()},
            "backdrop_side_spread_linear": float(np.nanmax(list(side_levels.values())) - np.nanmin(list(side_levels.values()))),
        })
    return rows
