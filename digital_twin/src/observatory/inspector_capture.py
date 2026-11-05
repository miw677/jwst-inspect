"""Inspector validation renders through the project capture contract: lit stage, declared views, capture_suite step, and a hard colour verdict."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from dtlib import config as config_lib
from dtlib import renderstage
from observatory.veritas_asset import author_face_varying_normals

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_LAYERS = (REPO_ROOT / "config" / "common" / "pipeline.yaml", REPO_ROOT / "config" / "experiments" / "inspector_microsat_v2.yaml")
STAGE_SCHEMA = "inspector-capture-stage-v1"
VERDICT_SCHEMA = "inspector-capture-verdict-v1"
SUN_PATH = "/World/Environment/Sun"
WHOLE_VIEWS = ("front", "rear", "oblique_front_left", "oblique_front_right", "oblique_rear_left", "top", "underside")
CLOSE_VIEWS = {
    # name: (component centre in the body frame, camera offset direction[, multiple of the close focal length, labelled components the view frames])
    "close_bus_optics": ((0.0, 0.42, 0.0), (0.25, 1.0, 0.35)),
    "close_ring_left": ((-0.42, 0.0, 0.0), (-0.3, 1.0, 0.45)),
    "close_thrusters_left_top": ((-0.75, -0.05, 0.82), (-0.6, 0.9, 0.7)),
    "close_array_right": ((0.9, 0.0, -0.2), (1.0, 0.9, 0.3)),
    "close_radiator_right": ((0.68, 0.32, -0.55), (0.3, 1.0, -0.2)),
    "close_dish_mast": ((0.0, 0.05, 0.42), (0.6, 1.0, 0.8)),
    # a lamp spans its arm end and stands higher than it is wide; its views keep the close distance (the view camera clips inside one metre) behind a slightly wider lens
    # each frames the whole lamp, cover plate to head, over its arm-end thruster cluster and side exhaust: floodlight and thruster classes
    "close_floodlight_left_top": ((-0.696, 0.0, 1.065), (-0.45, 1.0, 0.3), 0.9, 2),
    "close_floodlight_right_top_side": ((0.696, 0.0, 1.065), (1.0, 0.45, 0.3), 0.9, 2),
}


def sha256_file(path: Path) -> str:
    """Hex digest of one file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Atomic JSON write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def registry(run_mode: str | None = None) -> config_lib.Registry:
    """Resolve the capture knobs from the common pipeline layer and the inspector experiment layer."""
    environ = dict(os.environ)
    if run_mode:
        environ["DT_RUN_MODE"] = run_mode
    K = config_lib.Registry("inspector_microsat_v2", list(CONFIG_LAYERS), environ=environ)
    K("INSPECTOR_CAPTURE_WIDTH", 1920, units="px")
    K("INSPECTOR_CAPTURE_HEIGHT", 1080, units="px")
    K("INSPECTOR_CAPTURE_TOTAL_SPP", 128, test=16, units="samples")
    K("INSPECTOR_CAPTURE_TIMEOUT_S", 7200.0, units="s")
    K("INSPECTOR_CAPTURE_REQUIRED_MIB", 11602, units="MiB")
    K("INSPECTOR_SUN_SOURCE_LAYER", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/layers/lighting_presets_v1.usda")
    K("INSPECTOR_SUN_SOURCE_VARIANT", "mirror_specular")
    K("INSPECTOR_SUN_AZIMUTH_DEG", 35.0, units="deg")
    K("INSPECTOR_SUN_ELEVATION_DEG", 30.0, units="deg")
    K("INSPECTOR_SUN_ALTERNATE_AZIMUTH_DEG", 215.0, units="deg")
    K("INSPECTOR_SUN_ALTERNATE_ELEVATION_DEG", -20.0, units="deg")
    K("INSPECTOR_VIEW_FOCAL_MM", 50.0, units="mm")
    K("INSPECTOR_VIEW_APERTURE_MM", 36.0, units="mm")
    K("INSPECTOR_VIEW_FIT_MARGIN", 1.15)
    K("INSPECTOR_CLOSE_FOCAL_MM", 85.0, units="mm")
    K("INSPECTOR_CLOSE_DISTANCE_M", 1.6, units="m")
    K("INSPECTOR_ORBIT_VIEWS", 8, test=2, units="views")
    K("INSPECTOR_ORBIT_ELEVATION_DEG", 18.0, units="deg")
    K("INSPECTOR_MIN_FOREGROUND_NONZERO", 0.5, units="fraction")
    K("INSPECTOR_MIN_LIT_PIXELS", 5000, units="pixels")
    K("INSPECTOR_MIN_VIEW_NONZERO", 0.05, units="fraction")
    K("EXPOSURE_TONEMAP_OP", 1)
    K("EXPOSURE_FILM_ISO", 100.0, units="ISO")
    K("EXPOSURE_F_NUMBER", 5.0)
    K("EXPOSURE_RESPONSIVITY", 1.0)
    K("EXPOSURE_SRGB_TO_GAMMA", True)
    K("EXPOSURE_LADDER", "2.0,2e-9,1", test="2.0,2e-9,4")
    K("EXPOSURE_LADDER_SPP", 32, units="samples")
    K("EXPOSURE_BAND_LOW", 0.05)
    K("EXPOSURE_BAND_HIGH", 0.9)
    K("EXPOSURE_TARGET_MEDIAN", 0.2121)
    K("EXPOSURE_CLIPPED_MAX", 0.25)
    K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02)
    K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0)
    K("EXPOSURE_PROBE_STOPS", 2.0)
    K("EXPOSURE_SETTLE_STEPS", 1)
    K("RENDER_DENOISER", True)
    K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
    K("KIT_WARMUP_STEPS", 2)
    K.freeze()
    return K


def sun_from_published_layer(layer_path: Path, variant: str) -> dict[str, Any]:
    """Read the normalised photometric sun (angle, colour, intensity) from a published lighting-preset layer."""
    stage = Usd.Stage.Open(str(layer_path))
    if stage is None:
        raise RuntimeError(f"sun source layer did not open: {layer_path}")
    environment = stage.GetPrimAtPath("/World/Environment")
    vset = environment.GetVariantSets().GetVariantSet("lighting")
    if variant not in vset.GetVariantNames():
        raise ValueError(f"lighting variant {variant!r} is not in {layer_path}: {vset.GetVariantNames()}")
    vset.SetVariantSelection(variant)
    sun = UsdLux.DistantLight(stage.GetPrimAtPath(SUN_PATH))
    if not sun or not bool(sun.GetNormalizeAttr().Get()):
        raise RuntimeError(f"published sun at {SUN_PATH} in {layer_path} is absent or not normalised")
    return {
        "source_layer": str(layer_path),
        "source_layer_sha256": sha256_file(layer_path),
        "source_variant": variant,
        "angle_deg": float(sun.GetAngleAttr().Get()),
        "color": [float(c) for c in sun.GetColorAttr().Get()],
        "intensity_lux": float(sun.GetIntensityAttr().Get()),
        "normalize": True,
    }


def direction_from_angles(azimuth_deg: float, elevation_deg: float) -> Gf.Vec3d:
    """Unit vector toward the sun: azimuth measured from +Y toward +X, elevation above the XY plane, Z up."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    return Gf.Vec3d(math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)).GetNormalized()


def vehicle_bounds(stage: Usd.Stage, vehicle_path: str) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    """World bounds of the vehicle at the default time."""
    prim = stage.GetPrimAtPath(vehicle_path)
    if not prim:
        raise ValueError(f"vehicle prim absent: {vehicle_path}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=False)
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return box.GetMin(), box.GetMax()


def build_lighting_stage(asset_path: Path, out_path: Path, *, vehicle_path: str, sun: dict[str, Any], sun_direction: Gf.Vec3d, set_name: str) -> dict[str, Any]:
    """Compose the asset under the declared sun into one flattened stage the capture step opens."""
    asset_path = Path(asset_path).resolve()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    working = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(working, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(working, 1.0)
    world = UsdGeom.Xform.Define(working, "/World")
    working.SetDefaultPrim(world.GetPrim())
    world.GetPrim().GetReferences().AddReference(str(asset_path))
    if not working.GetPrimAtPath(vehicle_path):
        raise RuntimeError(f"asset {asset_path} did not compose a vehicle at {vehicle_path}")
    environment = UsdGeom.Xform.Define(working, "/World/Environment")
    environment.GetPrim().CreateAttribute("lighting:setName", Sdf.ValueTypeNames.String).Set(set_name)
    environment.GetPrim().CreateAttribute("lighting:sunDirection", Sdf.ValueTypeNames.Double3).Set(sun_direction)
    light = UsdLux.DistantLight.Define(working, SUN_PATH)
    light.CreateAngleAttr().Set(float(sun["angle_deg"]))
    light.CreateColorAttr().Set(Gf.Vec3f(*sun["color"]))
    light.CreateIntensityAttr().Set(float(sun["intensity_lux"]))
    light.CreateNormalizeAttr().Set(True)
    light.CreateEnableColorTemperatureAttr().Set(False)
    # A distant light emits along its local -Z; rotate that axis onto the travel direction (from the sun into the scene).
    travel = Gf.Vec3d(-sun_direction[0], -sun_direction[1], -sun_direction[2])
    rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, -1.0), travel)
    UsdGeom.Xformable(light.GetPrim()).AddOrientOp().Set(Gf.Quatf(rotation.GetQuat()))
    normals = author_face_varying_normals(working, vehicle_path)
    flattened = working.Flatten()
    flattened.Export(str(out_path))
    check = Usd.Stage.Open(str(out_path))
    if check is None or not check.GetPrimAtPath(SUN_PATH) or not check.GetPrimAtPath(vehicle_path):
        raise RuntimeError(f"flattened lighting stage failed to reopen with sun and vehicle: {out_path}")
    low, high = vehicle_bounds(check, vehicle_path)
    record = {
        "schema": STAGE_SCHEMA,
        "asset": str(asset_path),
        "asset_sha256": sha256_file(asset_path),
        "stage": str(out_path),
        "stage_sha256": sha256_file(out_path),
        "vehicle_path": vehicle_path,
        "set_name": set_name,
        "sun": {**sun, "direction_to_sun": [float(v) for v in sun_direction], "prim": SUN_PATH},
        "bounds_m": [[float(v) for v in low], [float(v) for v in high]],
        "normals": {"mesh_count": normals["mesh_count"], "interpolation": normals["interpolation"]},
    }
    write_json(out_path.with_suffix(".json"), record)
    print(f"[INSPECTOR stage] set={set_name} asset={asset_path.name} stage={out_path} meshes={normals['mesh_count']} sun_dir={[round(float(v), 4) for v in sun_direction]} bounds={record['bounds_m']}", flush=True)
    return record


def declared_views(bounds: tuple[Gf.Vec3d, Gf.Vec3d], *, width: int, height: int, focal_mm: float, aperture_mm: float, fit_margin: float, close_focal_mm: float, close_distance_m: float, orbit_views: int, orbit_elevation_deg: float) -> list[dict[str, Any]]:
    """The G1-14 view set for the inspector: whole-vehicle views, component close-ups and an orbit, all derived from the bounds."""
    low, high = bounds
    centre = (low + high) * 0.5
    vertical_aperture = aperture_mm * height / width
    tan_h = aperture_mm / (2.0 * focal_mm)
    tan_v = vertical_aperture / (2.0 * focal_mm)
    corners = [Gf.Vec3d(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]

    def fit_distance(direction: Gf.Vec3d, up_hint: Gf.Vec3d) -> float:
        # Camera basis: forward toward the centre, right and up from the hint; the vehicle's projected corners set the distance.
        forward = -direction
        right = Gf.Cross(forward, up_hint).GetNormalized()
        up = Gf.Cross(right, forward).GetNormalized()
        needed = 0.0
        for corner in corners:
            offset = corner - centre
            along = Gf.Dot(offset, forward)
            needed = max(needed, abs(Gf.Dot(offset, right)) / tan_h - along, abs(Gf.Dot(offset, up)) / tan_v - along)
        return fit_margin * needed

    def whole(name: str, direction: tuple[float, float, float], up: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> dict[str, Any]:
        d = Gf.Vec3d(*direction).GetNormalized()
        distance = fit_distance(d, Gf.Vec3d(*up))
        position = centre + d * distance
        return {"name": name, "position": [float(v) for v in position], "look_at": [float(v) for v in centre], "up": list(up), "focal_length_mm": focal_mm, "horizontal_aperture_mm": aperture_mm, "tag": "whole"}

    views = [
        whole("front", (0.0, 1.0, 0.12)),
        whole("rear", (0.0, -1.0, 0.12)),
        whole("oblique_front_left", (-0.75, 0.9, 0.4)),
        whole("oblique_front_right", (0.75, 0.9, 0.4)),
        whole("oblique_rear_left", (-0.75, -0.9, 0.35)),
        whole("top", (0.0, 0.05, 1.0), up=(0.0, 1.0, 0.0)),
        whole("underside", (0.35, 0.4, -1.0)),
    ]
    for name, (target, offset, *detail) in CLOSE_VIEWS.items():
        d = Gf.Vec3d(*offset).GetNormalized()
        position = Gf.Vec3d(*target) + d * close_distance_m
        focal = close_focal_mm * (detail[0] if detail else 1.0)
        view = {"name": name, "position": [float(v) for v in position], "look_at": list(target), "up": [0.0, 0.0, 1.0], "focal_length_mm": focal, "horizontal_aperture_mm": aperture_mm, "tag": "close"}
        if detail:
            view["require_semantic_classes"] = int(detail[1])
        views.append(view)
    for index in range(orbit_views):
        angle = math.tau * index / orbit_views
        d = Gf.Vec3d(math.sin(angle) * math.cos(math.radians(orbit_elevation_deg)), math.cos(angle) * math.cos(math.radians(orbit_elevation_deg)), math.sin(math.radians(orbit_elevation_deg)))
        views.append({**whole(f"orbit_{index:02d}", tuple(d)), "tag": "orbit"})
    names = [v["name"] for v in views]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate view names: {names}")
    return views


def capture_set(*, name: str, stage_path: Path, views: list[dict[str, Any]], out_dir: Path, log_path: Path, K: config_lib.Registry, require_semantic_classes: int, annotators: str, calibration_view: str = "front") -> renderstage.CaptureResult:
    """Run the capture step for one lit stage through the same contract the release renders use."""
    knobs = K.values()
    return renderstage.capture(
        name=name,
        stage_path=Path(stage_path),
        views=views,
        out_dir=Path(out_dir),
        log_path=Path(log_path),
        width=int(knobs["INSPECTOR_CAPTURE_WIDTH"]),
        height=int(knobs["INSPECTOR_CAPTURE_HEIGHT"]),
        total_spp=int(knobs["INSPECTOR_CAPTURE_TOTAL_SPP"]),
        knobs=knobs,
        exposure_mode="ladder",
        exposure_time_s=0.02,
        calibration_view=calibration_view,
        exposure_scope="set",
        annotators=annotators,
        render_category="mission_physics",
        require_semantic_classes=require_semantic_classes,
        timeout_s=float(knobs["INSPECTOR_CAPTURE_TIMEOUT_S"]),
        cache=None,
    )


def _load_buffer(path: Path) -> np.ndarray:
    """Load one npy buffer."""
    return np.load(path, allow_pickle=False)


def verdict(out_dir: Path, *, min_foreground_nonzero: float, expected_views: int, lit_cosine_floor: float = 0.2, min_lit_pixels: int = 5000, min_view_nonzero: float = 0.05) -> dict[str, Any]:
    """Judge a finished capture directory: report status, every view present, and colour present on the sun-facing depth foreground of every view.

    Physical darkness is distinguished from an unrendered buffer with the geometry buffers: a pixel is judged only when its
    depth is finite and its world normal faces the declared sun; a shadowed face may legitimately be black.
    """
    out_dir = Path(out_dir)
    report_path = out_dir / "capture_report.json"
    prepared_path = out_dir / "prepared.json"
    sun_dir = None
    if prepared_path.is_file():
        prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
        sun_dir = np.asarray(prepared["stage"]["sun"]["direction_to_sun"], dtype=np.float32)
    rows: list[dict[str, Any]] = []
    problems: list[str] = []
    if not report_path.is_file():
        problems.append("capture_report.json absent")
        report: dict[str, Any] = {}
    else:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "MEASURED":
            problems.append(f"report status {report.get('status')!r} failure={report.get('failure')!r}")
        if int(report.get("views", 0)) != expected_views:
            problems.append(f"report views {report.get('views')} != expected {expected_views}")
    if sun_dir is None:
        problems.append("prepared.json absent; the sun direction the lit-pixel judge needs is unknown")
    for capture in report.get("captures", []):
        view = capture.get("view") or capture.get("name")
        buffers = capture.get("buffers", {})

        def buffer_path(name: str) -> Path | None:
            entry = buffers.get(name)
            return out_dir / entry["path"] if isinstance(entry, dict) and entry.get("path") else None

        rgb_path, depth_path, normals_path = buffer_path("rgb"), buffer_path("distance_to_camera"), buffer_path("normals")
        row: dict[str, Any] = {"view": view, "sidecar": f"{view}.sidecar.json", "rgb_png": buffers.get("rgb", {}).get("png") if isinstance(buffers.get("rgb"), dict) else None}
        if any(p is None or not p.is_file() for p in (rgb_path, depth_path, normals_path)):
            problems.append(f"view {view!r}: rgb, depth or normals npy missing ({rgb_path}, {depth_path}, {normals_path})")
            rows.append(row)
            continue
        rgb3 = np.asarray(_load_buffer(rgb_path))[..., :3]
        depth = _load_buffer(depth_path)
        normals = np.asarray(_load_buffer(normals_path))[..., :3]
        foreground = np.isfinite(depth) & (depth > 0) & (depth < np.finfo(np.float32).max / 2)
        nonzero = np.any(rgb3 > 0, axis=-1)
        cosine = normals @ sun_dir if sun_dir is not None else np.zeros(depth.shape, dtype=np.float32)
        lit = foreground & (cosine > lit_cosine_floor)
        fg_count, lit_count = int(foreground.sum()), int(lit.sum())
        fg_nonzero = float(nonzero[foreground].mean()) if fg_count else 0.0
        lit_nonzero = float(nonzero[lit].mean()) if lit_count else 0.0
        row.update({"rgb_mean": float(rgb3.mean()), "nonzero_fraction": float(nonzero.mean()), "foreground_fraction": float(foreground.mean()), "foreground_nonzero_fraction": fg_nonzero, "foreground_pixels": fg_count, "lit_pixels": lit_count, "lit_nonzero_fraction": lit_nonzero})
        if fg_count == 0:
            problems.append(f"view {view!r}: no depth foreground; the vehicle is out of frame")
        elif lit_count < min_lit_pixels:
            row["judgement"] = "shadowed view; no sun-facing surface visible, colour not judged"
        elif lit_nonzero < min_view_nonzero:
            # sun-facing pixels can sit in cast shadow behind other geometry; an unrendered buffer scores exactly zero, a shadowed rendered view does not
            problems.append(f"view {view!r}: sun-facing foreground rgb nonzero {lit_nonzero:.4f} below the per-view floor {min_view_nonzero} over {lit_count} lit pixels")
        rows.append(row)
    judged = [r for r in rows if r.get("lit_pixels", 0) >= min_lit_pixels]
    if rows and not judged:
        problems.append("no view carries a sun-facing surface; the set cannot establish colour rendering")
    elif judged:
        # the most sun-facing view of the set carries the full colour floor; cast shadow cannot cover it
        best = max(judged, key=lambda r: r["lit_pixels"])
        if best["lit_nonzero_fraction"] < min_foreground_nonzero:
            problems.append(f"most sun-facing view {best['view']!r}: lit rgb nonzero {best['lit_nonzero_fraction']:.4f} below floor {min_foreground_nonzero} over {best['lit_pixels']} lit pixels")
    payload = {"schema": VERDICT_SCHEMA, "out_dir": str(out_dir), "status": "PASSED" if not problems else "FAILED", "problems": problems, "expected_views": expected_views, "min_foreground_nonzero": min_foreground_nonzero, "min_view_nonzero": min_view_nonzero, "lit_cosine_floor": lit_cosine_floor, "min_lit_pixels": min_lit_pixels, "sun_direction": [float(v) for v in sun_dir] if sun_dir is not None else None, "views": rows, "report_status": report.get("status"), "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(out_dir / "capture_verdict.json", payload)
    print(f"[INSPECTOR verdict] out_dir={out_dir} status={payload['status']} views={len(rows)}/{expected_views} problems={len(problems)}", flush=True)
    for problem in problems:
        print(f"[INSPECTOR verdict problem] {problem}", flush=True)
    return payload
