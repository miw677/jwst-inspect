#!/usr/bin/env python3
"""Inspector-perspective stills: for every area a recorded observatory session tracked steadily, the best-centred tracked interval is re-rendered path traced at 4K from the mounted sensor's own pose and optics, lit by the Sun from its recorded direction and by VERITAS H's own floodlights or strobe heads exactly as the interval flew them.

Nothing is posed by hand: the session's encounter receipts give the inspector's centre of mass and attitude, the target's attitude, the Sun, the tracked sensor and area, the lights that were on and the floodlight gimbal angles; the selection rule (steady, in field, least boresight error per area and sensor among the candidate poses a low-resolution label render shows the area from) is the only choice. The target is the observatory's own target asset, whose stage frame is the target body frame the receipts use, and the vehicle is the session's own adapter. Run inside a GPU allocation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdLux

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))
sys.path.insert(0, str(PACKAGE / "tools"))

from render_version_comparison import facing  # noqa: E402

from dtlib import config, renderstage  # noqa: E402
from observatory.tracking import sensor_mounts  # noqa: E402

SUN_PRIM = "/World/BriefSun"


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / float(np.linalg.norm(v))


def sensor_focal_m(engineering: dict, sensor: str) -> float:
    """The mounted sensor's focal length, its own where the payload declares one, else the vehicle camera's."""
    rows = (engineering.get("payload_v3") or {}).get("cameras") or engineering["camera"]["mounts"]
    row = next((r for r in rows if r["name"] == sensor), None)
    if row is None:
        raise SystemExit(f"no mounted sensor {sensor}")
    return float(row.get("focal_length_m", engineering["camera"]["focal_length_m"]))


def tracked_intervals(directory: Path) -> list[dict]:
    rows = []
    for path in directory.glob("*.json"):
        if path.name.endswith((".checkpoint.json", ".failure.json")):
            continue
        record = json.loads(path.read_text())
        if record.get("schema") != "observatory-encounter-interval-v1":
            continue
        status = ((record["state"].get("tracking") or {}).get("status")) or {}
        if not status or status.get("held") or status.get("slewing") or not status.get("in_field"):
            continue
        rows.append({"path": path, "record": record, "status": status})
    return rows


def tracked_intervals_at(directory: Path, name: str) -> list[dict]:
    """One interval record, kept only if it is a steady in-field tracked interval."""
    path = directory / name
    record = json.loads(path.read_text())
    status = ((record["state"].get("tracking") or {}).get("status")) or {}
    if record.get("schema") != "observatory-encounter-interval-v1" or not status or status.get("held") or status.get("slewing") or not status.get("in_field"):
        return []
    return [{"path": path, "record": record, "status": status}]


def camera_from(record: dict, mount: dict, status: dict) -> dict:
    """The mounted sensor's eye, boresight and up in the target body frame at the interval's end."""
    state, env = record["state"], record["environment"]
    target_rotation = np.asarray(env["target"]["body_to_inertial"], dtype=float)
    vehicle_rotation = np.asarray(state["body_to_inertial"], dtype=float)
    relative = np.asarray(state["relative_com_state"][:3], dtype=float)
    com = np.asarray(state["center_of_mass_body_m"], dtype=float)
    eye = target_rotation.T @ (relative + vehicle_rotation @ (mount["position_body_m"] - com))
    axis = target_rotation.T @ vehicle_rotation @ mount["axis_body"]
    up = target_rotation.T @ vehicle_rotation @ mount["up_body"]
    sun = next(b for b in env["gravitating_bodies"] if b["name"] == "Sun")
    toward_sun = target_rotation.T @ (np.asarray(sun["state"][:3]) - np.asarray(env["target"]["state"][:3]) - relative)
    return {"position": eye.tolist(), "look_at": (eye + axis * float(status["range_m"])).tolist(), "up": unit(up).tolist(), "toward_sun_body": unit(toward_sun).tolist(), "range_m": float(status["range_m"])}


def vehicle_pose(record: dict) -> tuple[np.ndarray, np.ndarray]:
    """VERITAS H's body origin and body-to-target rotation in the target body frame at the interval's end."""
    state, env = record["state"], record["environment"]
    target_rotation = np.asarray(env["target"]["body_to_inertial"], dtype=float)
    vehicle_rotation = np.asarray(state["body_to_inertial"], dtype=float)
    relative = np.asarray(state["relative_com_state"][:3], dtype=float)
    com = np.asarray(state["center_of_mass_body_m"], dtype=float)
    return target_rotation.T @ (relative - vehicle_rotation @ com), target_rotation.T @ vehicle_rotation


def pose_vehicle(stage: Usd.Stage, record: dict, manifest: Path, camera: dict, limit_rad: float) -> dict:
    """Compose VERITAS H from the session's own adapter at its recorded pose, with exactly the lights the interval flew switched on, the floodlight gimbals at their recorded angles (or, for a receipt without them, aimed at the boresight point as the session aims them) and the wings tracking the recorded Sun."""
    from types import SimpleNamespace

    from pxr import Gf

    from observatory.array_drive import sun_direction_body
    from observatory.inspector_aim import pan_tilt_for
    from observatory.veritas_actuators import LAMPS, STROBE_PREFIX, VeritasActuators
    from observatory.veritas_asset import compose_veritas

    origin, rotation = vehicle_pose(record)
    parent = compose_veritas(stage, "/World/Inspector", manifest)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[3, :3] = rotation.T, origin
    UsdGeom.Xformable(parent).AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(matrix.tolist()))
    operator = record["state"].get("operator") or {}
    on = set(operator.get("lamps_on") or [])
    angles = operator.get("lamp_angles") or {}
    actuators = VeritasActuators(SimpleNamespace(activity=SimpleNamespace(emit=lambda *_args, **_fields: None)))
    found = actuators.discover(parent)
    aimed = "recorded"
    for name in LAMPS:
        actuators.lamps[name]["on"] = name in on
        if name in angles:
            actuators.lamps[name]["pan_rad"], actuators.lamps[name]["tilt_rad"] = np.radians(angles[name]["pan_deg"]), np.radians(angles[name]["tilt_deg"])
    if any(name in on for name in LAMPS) and not angles:
        # a receipt written before the lamp angles were recorded: the session aims every floodlight at the tracked boresight point
        aimed = "boresight point"
        axes = rotation.T
        for name, row in found["lamps"].items():
            pivot = np.asarray(UsdGeom.Xformable(row["pan"].prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation(), dtype=float)
            pan, tilt = pan_tilt_for(axes @ (np.asarray(camera["look_at"], dtype=float) - pivot))
            actuators.lamps[name]["pan_rad"], actuators.lamps[name]["tilt_rad"] = row["pan"].clamp(pan), row["tilt"].clamp(tilt)
    actuators.strobe_heads = {head: STROBE_PREFIX + head in on for head in found["strobes"]}
    for side, row in (operator.get("array_commands") or {}).items():
        actuators.wings[side] = dict(row)
    env = record["environment"]
    sun = next(b for b in env["gravitating_bodies"] if b["name"] == "Sun")
    inertial = np.asarray(env["target"]["state"][:3], dtype=float) + np.asarray(record["state"]["relative_com_state"][:3], dtype=float)
    state = actuators.pose(parent, sun_direction_body(np.asarray(record["state"]["body_to_inertial"], dtype=float), np.asarray(sun["state"][:3], dtype=float), inertial), limit_rad)
    return {"manifest": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "origin_target_m": origin.tolist(), "lamps_on": sorted(on), "lamp_aim": aimed if any(name in on for name in LAMPS) else None,
            "strobes_on": actuators.strobes_on, "lamps": state.get("lamps"), "wings": state.get("wings")}


def lit_target(out: Path, asset: Path, toward_sun: np.ndarray, intensity: float, angle_deg: float, vehicle: dict | None = None) -> tuple[Path, dict | None]:
    """The target asset under one distant Sun from the recorded direction, with VERITAS H and its lights as the interval flew them when a vehicle is given."""
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    target = stage.DefinePrim("/World/Target", "Xform")
    target.GetReferences().AddReference(Sdf.Reference(str(asset)))
    sun = UsdLux.DistantLight.Define(stage, SUN_PRIM)
    sun.CreateIntensityAttr(float(intensity))
    sun.CreateAngleAttr(float(angle_deg))
    UsdGeom.Xformable(sun).AddTransformOp().Set(facing(np.asarray(toward_sun, dtype=float), np.array([0.0, 0.0, 1.0]) if abs(toward_sun[2]) < 0.9 else np.array([1.0, 0.0, 0.0])))
    posed = pose_vehicle(stage, vehicle["record"], vehicle["manifest"], vehicle["camera"], vehicle["limit_rad"]) if vehicle else None
    stage.GetRootLayer().Save()
    if stage.GetCompositionErrors():
        raise SystemExit(f"{out} composes with errors: {stage.GetCompositionErrors()}")
    return out, posed


def render_knobs(target: str) -> tuple[dict, float]:
    layers = [PACKAGE / "config/common/pipeline.yaml", PACKAGE / "config/experiments/appearance_audit_v1.yaml", PACKAGE / f"config/targets/{target.lower()}/target.yaml", PACKAGE / "config/experiments/lookdev_review_v1.yaml"]
    K = config.Registry("lookdev_review_v1", layers)
    knobs = {name: K(name, default, cast) if cast else K(name, default) for name, default, cast in (
        ("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit", None), ("RENDER_DENOISER", True, config.as_bool), ("KIT_WARMUP_STEPS", 2, int),
        ("EXPOSURE_LADDER", "2.0,2e-9,1", None), ("EXPOSURE_LADDER_SPP", 32, int), ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float),
        ("EXPOSURE_TARGET_MEDIAN", 0.2121, float), ("EXPOSURE_CLIPPED_MAX", 0.25, float), ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float),
        ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float), ("EXPOSURE_SETTLE_STEPS", 1, int), ("EXPOSURE_TONEMAP_OP", 1, int),
        ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 5.0, float), ("EXPOSURE_RESPONSIVITY", 1.0, float), ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool))}
    timeout_s = K("LOOKDEV_RENDER_TIMEOUT_S", 3600.0, float)
    K.freeze()
    return knobs, timeout_s


def project(view: dict, point: np.ndarray, width: int, height: int) -> tuple[float, float, float]:
    """The pixel a target-frame point lands on in a pinhole view, with its depth along the boresight."""
    eye = np.asarray(view["position"], dtype=float)
    forward = unit(np.asarray(view["look_at"], dtype=float) - eye)
    right = unit(np.cross(forward, np.asarray(view["up"], dtype=float)))
    upward = np.cross(right, forward)
    d = np.asarray(point, dtype=float) - eye
    depth = float(d @ forward)
    scale = view["focal_length_mm"] / view["horizontal_aperture_mm"] * width
    return width / 2 + float(d @ right) / depth * scale, height / 2 - float(d @ upward) / depth * scale, depth


def probed_already(probe_dir: Path, views: list[dict], width: int, height: int, spp: int) -> bool:
    """A measured probe of exactly these poses at this resolution is already on disk."""
    report_path, views_path = probe_dir / "capture_report.json", probe_dir / "views.json"
    if not report_path.is_file() or not views_path.is_file():
        return False
    report, rendered = json.loads(report_path.read_text()), json.loads(views_path.read_text())
    return (report.get("status") == "MEASURED" and (report.get("width"), report.get("height"), report.get("total_spp")) == (width, height, spp) and len(rendered) == len(views)
            and all(a["name"] == b["name"] and np.allclose(a["position"], b["position"], atol=1e-6) and np.allclose(a["look_at"], b["look_at"], atol=1e-6) for a, b in zip(rendered, views, strict=True)))


def probe_visibility(target: str, groups: dict, wanted: dict, mounts: dict, engineering: dict, asset: Path, out: Path, knobs: dict, timeout_s: float) -> dict:
    """For each candidate pose, the share of a small window around the tracked point that the tracked area fills in one low-resolution label render of every candidate: pointing at an area does not mean seeing it past the rest of the telescope, and a window at the tracked point does not penalise a small area as a whole-frame share would."""
    width, spp = knob("BRIEF_STILL_PROBE_WIDTH", 480), knob("BRIEF_STILL_PROBE_SPP", 1)
    radius = max(1, int(round(knob("BRIEF_STILL_PROBE_WINDOW_FRAC", 0.03) * width)))
    views, index, height, points = [], {}, None, {}
    for (area, sensor), rows in sorted(groups.items()):
        mount = mounts[sensor]
        if area not in wanted or mount["band"] != "visible":
            continue
        pixels = mount["resolution_pixels"]
        height = height or int(round(width * pixels[1] / pixels[0]))
        focal_m = sensor_focal_m(engineering, sensor)
        for i, row in enumerate(rows):
            camera = camera_from(row["record"], mount, row["status"])
            name = f"{area}__{sensor}__c{i:02d}"
            views.append({"name": name, "position": camera["position"], "look_at": camera["look_at"], "up": camera["up"], "focal_length_mm": focal_m * 1000.0, "horizontal_aperture_mm": pixels[0] * mount["ifov_rad"] * focal_m * 1000.0})
            index[name] = ((area, sensor), i)
            points[name] = np.asarray(row["record"]["state"]["tracking"]["track"]["point_body_m"], dtype=float)
    if not views:
        return {}
    fractions: dict = {key: [0.0] * len(rows) for key, rows in groups.items()}
    if probed_already(out / "probe", views, width, height, spp):
        print(f"[STILLS probe cache hit] {target} {out / 'probe'} holds these {len(views)} poses at {width}x{height} spp={spp}; reused", flush=True)
        return score_probe(target, out / "probe", views, index, points, fractions, wanted, width, height, radius)
    stage, _ = lit_target(out / "probe.usda", asset, np.array([1.0, 0.0, 0.0]), knob("BRIEF_SUN_INTENSITY", 3000.0), knob("BRIEF_SUN_ANGLE_DEG", 0.53))
    request = {"name": f"stills_probe_{target}", "stage_path": stage, "views": views, "out_dir": out / "probe", "log_path": out / "capture_probe.log", "width": width, "height": height, "total_spp": spp, "knobs": knobs,
               "exposure_mode": "fixed", "exposure_time_s": float(str(knobs["EXPOSURE_LADDER"]).split(",")[0]), "exposure_scope": "set", "calibration_view": None, "require_semantic_classes": 0, "max_unlabelled_fraction": 1.0,
               # the probe reads only the label image, so its colour frame's exposure is no verdict
               "annotators": "rgb,semantic_segmentation", "cache": None, "timeout_s": timeout_s, "extra_flags": ["--no-exposure-probe", "--no-fail-on-saturated"]}
    print(f"[STILLS probe] {target} views={len(views)} {width}x{height} spp={spp} out={out / 'probe'}", flush=True)
    result = renderstage.capture_many({target: request}, workers=1)[target]
    if not result.ok:
        raise SystemExit(f"{target} visibility probe failed: {result.reason}")
    return score_probe(target, out / "probe", views, index, points, fractions, wanted, width, height, radius)


def score_probe(target: str, probe_dir: Path, views: list[dict], index: dict, points: dict, fractions: dict, wanted: dict, width: int, height: int, radius: int) -> dict:
    """The tracked area's share of the window around each candidate's projected tracked point, from the probe's label images."""
    for view in views:
        name = view["name"]
        key, i = index[name]
        labels = json.loads((probe_dir / f"{name}.labels.json").read_text())["annotators"]["semantic_segmentation"]
        ids = [int(label) for label, row in labels["idToLabels"].items() if row.get("class") == key[0]]
        u, v, depth = project(view, points[name], width, height)
        if depth <= 0 or not (0 <= u < width and 0 <= v < height):
            print(f"[STILLS probe] {target} {name} tracked point projects outside the frame at ({u:.0f}, {v:.0f}) depth={depth:.1f}; scored 0", flush=True)
            continue
        seg = np.load(probe_dir / f"{name}__semantic_segmentation.npy")
        window = seg[max(0, int(v) - radius): int(v) + radius + 1, max(0, int(u) - radius): int(u) + radius + 1]
        fractions[key][i] = float(np.isin(window, ids).mean())
    for key, values in sorted(fractions.items()):
        if key[0] in wanted:
            print(f"[STILLS probe] {target} area={key[0]} sensor={key[1]} candidates={len(values)} window_radius_px={radius} area_in_window max={max(values):.3f} median={float(np.median(values)):.3f}", flush=True)
    return fractions


def rendered_already(render_dir: Path, view: dict, width: int, height: int, total_spp: int, asset: Path) -> bool:
    """A measured still of this exact pose, target asset and fidelity is already on disk."""
    report_path, views_path = render_dir / "capture_report.json", render_dir / "views.json"
    still = render_dir.parent.parent / f"{render_dir.name}.still.sidecar.json"
    if not report_path.is_file() or not views_path.is_file() or not still.is_file() or json.loads(still.read_text()).get("asset") != str(asset):
        return False
    report, rendered = json.loads(report_path.read_text()), json.loads(views_path.read_text())
    return (report.get("status") == "MEASURED" and (report.get("width"), report.get("height"), report.get("total_spp")) == (width, height, total_spp) and len(rendered) == 1
            and np.allclose(rendered[0]["position"], view["position"], atol=1e-6) and np.allclose(rendered[0]["look_at"], view["look_at"], atol=1e-6))


def preference(rows: list[dict], fractions: list[float] | None, floor: float) -> list[tuple[dict, dict]]:
    """Every candidate in the order a still tries them: those showing the area by least boresight error, then the rest by the share they show."""
    if fractions is None:
        return [(r, {}) for r in sorted(rows, key=lambda r: r["status"]["error_px"])]
    shown = [i for i, f in enumerate(fractions) if f >= floor]
    order = sorted(shown, key=lambda i: rows[i]["status"]["error_px"]) + sorted((i for i in range(len(rows)) if i not in shown), key=lambda i: -fractions[i])
    return [(rows[i], {"area_in_window": fractions[i], "area_visible": bool(shown) and i in shown, "probe_candidates": len(rows), "probe_visible": len(shown), "probe_floor": floor}) for i in order]


def still_request(ctx: dict, row: dict, seen: dict, manifest: Path, width: int, total_spp: int, sun_intensity: float, sun_angle: float) -> tuple[str, dict, dict]:
    """The capture request and selection record of one still from one tracked interval, the vehicle posed and lit as it flew."""
    target, area, sensor, mount, out = ctx["target"], ctx["area"], ctx["sensor"], ctx["mount"], ctx["out"]
    camera = camera_from(row["record"], mount, row["status"])
    pixels = mount["resolution_pixels"]
    height = int(round(width * pixels[1] / pixels[0]))
    name = f"{area}__{sensor}"
    vehicle = {"record": row["record"], "manifest": manifest, "camera": camera, "limit_rad": float(json.loads((PACKAGE / f"config/observatory/encounter_{target.lower()}.json").read_text())["parameters"]["solar_array_drive_limit_rad"])}
    stage, posed = lit_target(out / f"{name}.usda", ctx["asset"], np.asarray(camera["toward_sun_body"]), sun_intensity, sun_angle, vehicle)
    focal_m = sensor_focal_m(ctx["engineering"], sensor)
    view = {"name": name, "position": camera["position"], "look_at": camera["look_at"], "up": camera["up"], "focal_length_mm": focal_m * 1000.0, "horizontal_aperture_mm": pixels[0] * mount["ifov_rad"] * focal_m * 1000.0}
    entry = {"receipt": str(row["path"]), "receipt_sha256": hashlib.sha256(row["path"].read_bytes()).hexdigest(), "et": row["status"]["et"], "area": area, "purpose": ctx["purpose"], "sensor": sensor,
             "error_px": row["status"]["error_px"], "range_m": row["status"]["range_m"], "lamps_on": (row["record"]["state"].get("operator") or {}).get("lamps_on") or [], "candidates": ctx["candidates"], "camera": camera, "view": view,
             "render_px": [width, height], "asset": str(ctx["asset"]), "stage": str(stage), "vehicle": posed, **seen}
    print(f"[STILLS pick] {target} area={area} sensor={sensor} et={row['status']['et']:.1f} error_px={row['status']['error_px']:.1f} range_m={row['status']['range_m']:.2f} area_in_window={seen.get('area_in_window', float('nan')):.3f} visible={seen.get('area_visible')} sun_body={np.round(camera['toward_sun_body'], 3).tolist()} lamps_on={posed['lamps_on']} lamp_aim={posed['lamp_aim']} strobes={posed['strobes_on']} receipt={row['path'].name}", flush=True)
    request = {"name": f"stills_{target}_{name}", "stage_path": stage, "views": [view], "out_dir": out / "renders" / name, "log_path": out / f"capture_{name}.log",
               "width": width, "height": height, "total_spp": total_spp, "knobs": ctx["knobs"], "exposure_mode": "ladder", "exposure_time_s": float(str(ctx["knobs"]["EXPOSURE_LADDER"]).split(",")[0]),
               "exposure_scope": "set", "calibration_view": name, "require_semantic_classes": 1, "max_unlabelled_fraction": 1.0, "annotators": "rgb,distance_to_camera,semantic_segmentation", "cache": None, "timeout_s": ctx["timeout_s"]}
    return f"{target}/{name}", request, entry


def assess(requests: dict, results: dict, chosen: dict, args: argparse.Namespace, sun_intensity: float, sun_angle: float) -> dict:
    """The failed stills by reason; every measured still gets its sidecar."""
    failed = {}
    for key, request in requests.items():
        name = key.split("/", 1)[1]
        out_dir = Path(request["out_dir"])
        report = json.loads((out_dir / "capture_report.json").read_text()) if (out_dir / "capture_report.json").is_file() else {}
        if report.get("status") not in ("MEASURED", "CACHED"):
            failed[key] = results[key].reason if key in results else f"report_status={report.get('status', 'absent')} failure={report.get('failure', '')}"
            print(f"[STILLS failed] {key} {failed[key][:400]}", flush=True)
            continue
        image = out_dir / f"{name}__rgb.png"
        sidecar = json.loads((out_dir / f"{name}.sidecar.json").read_text())
        record = {"schema": "brief-inspector-still-v1", "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": args.render_job or os.environ.get("SLURM_JOB_ID", "absent"), **chosen[key],
                  "lighting": {"kind": "distant sun from the recorded direction with VERITAS H's lights as flown", "intensity": sun_intensity, "angle_deg": sun_angle}, "renderer": sidecar.get("renderer"), "total_spp": sidecar.get("total_spp"),
                  "denoiser": sidecar.get("denoiser"), "exposure": sidecar.get("exposure"), "image": str(image), "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
        (out_dir.parent.parent / f"{name}.still.sidecar.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
        print(f"[STILLS done] {key} image={image}", flush=True)
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attempt", type=Path, required=True, help="the observatory attempt whose session flew the encounters")
    parser.add_argument("--session", required=True)
    parser.add_argument("--targets", default="JWST,Roman")
    parser.add_argument("--config", type=Path, default=PACKAGE / "config/brief/inspector_stills_v1.json", help="the areas rendered per target and the inspection purpose of each")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated brief attempt's outputs directory")
    parser.add_argument("--select-only", action="store_true", help="choose and record the intervals without rendering")
    parser.add_argument("--finalize-only", action="store_true", help="write the still sidecars and failure record from the captures already on disk, without rendering")
    parser.add_argument("--render-job", help="with --finalize-only, the scheduler job that rendered the captures")
    parser.add_argument("--intervals", type=Path, help="the session's track acceptance table (track_intervals.csv): steady intervals are ranked from it and only the chosen interval records are read")
    parser.add_argument("--vehicle-manifest", type=Path, help="the VERITAS H adapter manifest the session composed; the attempt's current adapter pointer by default")
    args = parser.parse_args()
    manifest = args.vehicle_manifest or Path(json.loads((args.attempt / "outputs/assets/veritas/current.json").read_text())["manifest"])
    print(f"[STILLS vehicle] adapter={manifest} sha256={hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]}", flush=True)
    started = time.time()
    purposes = json.loads(args.config.read_text())["purposes"]
    width, total_spp = knob("BRIEF_STILL_WIDTH", 3840), knob("BRIEF_STILL_TOTAL_SPP", 64)
    sun_intensity, sun_angle = knob("BRIEF_SUN_INTENSITY", 3000.0), knob("BRIEF_SUN_ANGLE_DEG", 0.53)
    asset_dir = args.attempt / knob("BRIEF_TARGET_ASSET_DIR", "outputs/assets/reconstructed_v6")
    print(f"[STILLS] start attempt={args.attempt} session={args.session} width={width} spp={total_spp} sun_intensity={sun_intensity} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    requests, chosen, reused, alternatives = {}, {}, set(), {}
    for target in args.targets.split(","):
        asset = asset_dir / f"{target}.usdc"
        if not asset.is_file():
            raise SystemExit(f"no target asset {asset}")
        runs = [d for d in sorted((args.attempt / "outputs/encounters" / args.session).iterdir()) if d.is_dir()]
        candidates = []
        engineering = None
        if args.intervals:
            # the acceptance table already holds every interval's tracking status; reading the thousands of interval records to rank them again costs minutes per target
            wanted_areas = set(purposes.get(target, {}))
            table = [r for r in csv.DictReader(args.intervals.open()) if r["target"] == target and r["area"] in wanted_areas and not r["held"] and r["slewing"] == "False" and r["in_field"] == "True"]
            ranked: dict[tuple[str, str], list[dict]] = {}
            for r in sorted(table, key=lambda r: float(r["error_px"])):
                ranked.setdefault((r["area"], r["sensor"]), []).append(r)
            # each still carries the vehicle and the lights it flew with, so the best steady interval of each area serves whether the Sun or the lamps lit it;
            # the best-centred interval and others spread over the session are probed, since another part of the telescope can block the best-centred pose
            count = knob("BRIEF_STILL_PROBE_CANDIDATES", 12) if knob("BRIEF_STILL_PROBE", 1) else 1
            for rows_ranked in ranked.values():
                by_time = sorted(rows_ranked, key=lambda r: float(r["et"]))
                spread = [by_time[int(i)] for i in np.linspace(0, len(by_time) - 1, min(count, len(by_time))).round().astype(int)] if count > 1 else []
                for r in {(r["encounter"], r["receipt"]): r for r in [rows_ranked[0], *spread]}.values():
                    directory = args.attempt / "outputs/encounters" / args.session / r["encounter"]
                    rows = tracked_intervals_at(directory, r["receipt"])
                    if not rows:
                        raise SystemExit(f"{directory / r['receipt']} is listed steady in {args.intervals} but its record is not a steady in-field tracked interval")
                    if engineering is None:
                        engineering = json.loads(next(directory.glob("*.checkpoint.json")).read_text())["core"]["engineering"]
                    candidates.extend(rows)
            print(f"[STILLS table] {target} steady_rows={len(table)} area_sensor_pairs={len(ranked)} candidates={len(candidates)} from {args.intervals}", flush=True)
        for directory in [] if args.intervals else runs:
            rows = [row for row in tracked_intervals(directory) if row["record"]["environment"]["target"]["name"] == target]
            if rows and engineering is None:
                checkpoint = next(directory.glob("*.checkpoint.json"))
                engineering = json.loads(checkpoint.read_text())["core"]["engineering"]
            candidates.extend(rows)
        if not candidates:
            raise SystemExit(f"session {args.session} has no steady tracked interval at {target}")
        mounts = sensor_mounts(engineering)
        groups: dict[tuple[str, str], list[dict]] = {}
        for row in candidates:
            groups.setdefault((row["status"].get("area") or "whole_target", row["status"]["sensor"]), []).append(row)
        out = args.out_dir / target.lower()
        out.mkdir(parents=True, exist_ok=True)
        knobs, timeout_s = render_knobs(target)
        wanted = purposes.get(target, {})
        fractions = probe_visibility(target, groups, wanted, mounts, engineering, asset, out, knobs, timeout_s) if knob("BRIEF_STILL_PROBE", 1) and not args.finalize_only else {}
        floor = knob("BRIEF_STILL_MIN_WINDOW_FRAC", 0.5)
        orders = {key: preference(rows, fractions.get(key), floor) for key, rows in groups.items()}
        missing = sorted(set(wanted) - {area for area, _ in orders})
        if missing:
            print(f"[STILLS missing] {target}: no steady tracked interval for {missing} in session {args.session}", flush=True)
        for (area, sensor), order in sorted(orders.items()):
            if area not in wanted:
                continue
            mount = mounts[sensor]
            if mount["band"] != "visible":
                print(f"[STILLS skip] {target} {area} {sensor}: band {mount['band']} is rendered by the session's LWIR chain, not path traced here", flush=True)
                continue
            ctx = {"target": target, "area": area, "sensor": sensor, "mount": mount, "engineering": engineering, "out": out, "asset": asset, "knobs": knobs, "timeout_s": timeout_s, "purpose": wanted[area], "candidates": len(candidates)}
            key, request, entry = still_request(ctx, order[0][0], order[0][1], manifest, width, total_spp, sun_intensity, sun_angle)
            alternatives[key] = (ctx, list(order[1:]))
            chosen[key], requests[key] = entry, request
            if rendered_already(Path(request["out_dir"]), request["views"][0], width, request["height"], total_spp, asset):
                print(f"[STILLS cache hit] {key} {request['out_dir']} renders this pose of {asset.name} at {width}x{request['height']} spp={total_spp}; reused", flush=True)
                reused.add(key)
    rule = "steady, in field, least boresight error per area and sensor among the probed candidates whose label render shows the area over the floor share of the window around the tracked point, else the one showing it most"
    (args.out_dir / "selection.json").write_text(json.dumps({"schema": "brief-inspector-still-selection-v1", "attempt": str(args.attempt), "session": args.session, "rule": rule, "chosen": chosen}, indent=1, default=float) + "\n")
    if args.select_only:
        print(f"[STILLS] select only: {len(chosen)} stills chosen; elapsed_s={time.time() - started:.1f}", flush=True)
        return 0
    pending = {key: request for key, request in requests.items() if key not in reused}
    print(f"[STILLS render] {len(pending)} stills to render, {len(reused)} reused", flush=True)
    workers = knob("BRIEF_STILL_WORKERS", 2)
    results = {} if args.finalize_only or not pending else renderstage.capture_many(pending, workers=workers)
    failed = assess(requests, results, chosen, args, sun_intensity, sun_angle)
    # a pose whose camera sees the area unlit never reaches the exposure band; the next candidate in preference order is tried, every attempt recorded
    for round_index in range(knob("BRIEF_STILL_DARK_RETRIES", 3) if not args.finalize_only else 0):
        dark = [key for key, why in failed.items() if "never reached the band" in why and alternatives.get(key, (None, []))[1]]
        if not dark:
            break
        retry = {}
        for key in dark:
            ctx, rest = alternatives[key]
            row, seen = rest.pop(0)
            previous = chosen[key]
            _, request, entry = still_request(ctx, row, seen, manifest, width, total_spp, sun_intensity, sun_angle)
            entry["dark_attempts"] = previous.get("dark_attempts", []) + [{"receipt": previous["receipt"], "et": previous["et"], "error_px": previous["error_px"], "failure": failed[key][:300]}]
            chosen[key], requests[key], retry[key] = entry, request, request
            print(f"[STILLS dark retry] round={round_index + 1} {key} previous_et={previous['et']:.1f} next_et={entry['et']:.1f} next_error_px={entry['error_px']:.1f} remaining={len(rest)}", flush=True)
        results.update(renderstage.capture_many(retry, workers=workers))
        failed = assess(requests, results, chosen, args, sun_intensity, sun_angle)
    rule = rule + "; a still whose pose leaves the area unlit, so its exposure ladder never reaches the band, falls back to the next candidate in that order"
    (args.out_dir / "selection.json").write_text(json.dumps({"schema": "brief-inspector-still-selection-v1", "attempt": str(args.attempt), "session": args.session, "rule": rule, "chosen": chosen}, indent=1, default=float) + "\n")
    (args.out_dir / "failures.json").write_text(json.dumps(failed, indent=1) + "\n")
    print(f"[STILLS] finished passed={len(requests) - len(failed)} failed={len(failed)} elapsed_s={time.time() - started:.1f}", flush=True)
    if failed:
        raise SystemExit(f"still captures failed: {sorted(failed)}; passed stills keep their sidecars and the failures are recorded in {args.out_dir / 'failures.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
