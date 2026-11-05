#!/usr/bin/env python
"""Author the canonical validation camera rig from the measured envelope of a stage.

Every view in config/camera_rig.yaml is a geometric rule: a look-at point as a fraction of the envelope
half-extent plus an azimuth/elevation direction and a distance factor of the bounding-sphere radius. This
program measures the envelope with dtlib.scene.envelope(), derives world positions, authors a cameras USDA
with one UsdGeom.Camera per view posed by the same SetLookAt math capture_suite uses, and writes the views
JSON that capture_suite consumes plus a derivation report tying every coordinate back to the measurement.
"""

from __future__ import annotations

import argparse  # command line surface
import json  # views and derivation artifacts
import math  # azimuth/elevation to direction vectors
import sys  # exit codes
import time  # elapsed reporting
from pathlib import Path  # artifact paths
from typing import Any  # payload typing

import yaml  # rig configuration
from pxr import Gf, Usd, UsdGeom  # envelope measurement and camera authoring

from dtlib import scene  # measured envelope of the target stage

SCHEMA = "camera_rig_v1"
RIG_KEYS_REQUIRED = ("version", "azimuth_zero_axis", "focal_length_mm", "horizontal_aperture_mm", "clip_near_factor", "clip_far_factor")
VIEW_KEYS_REQUIRED = ("name", "look_at_fraction", "azimuth_deg", "elevation_deg", "distance_factor", "note")


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the rig YAML: rig block plus a non-empty list of geometric view rules."""
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict) or "rig" not in payload or "views" not in payload:
        raise ValueError(f"rig config {path} must be a mapping with 'rig' and 'views' keys, got {type(payload).__name__}")
    rig = payload["rig"]
    missing = [key for key in RIG_KEYS_REQUIRED if key not in rig]
    if missing:
        raise ValueError(f"rig config {path} rig block missing keys {missing}")
    if rig["azimuth_zero_axis"] != "+X":
        raise ValueError(f"rig config {path} azimuth_zero_axis={rig['azimuth_zero_axis']} unsupported; derivation is defined for '+X'")
    views = payload["views"]
    if not isinstance(views, list) or not views:
        raise ValueError(f"rig config {path} views must be a non-empty list")
    names: set[str] = set()
    for item in views:
        missing = [key for key in VIEW_KEYS_REQUIRED if key not in item]
        if missing:
            raise ValueError(f"rig view {item.get('name', '?')} missing keys {missing}")
        if item["name"] in names:
            raise ValueError(f"rig view name {item['name']} duplicated")
        names.add(item["name"])
        fraction = item["look_at_fraction"]
        if not isinstance(fraction, list) or len(fraction) != 3:
            raise ValueError(f"rig view {item['name']} look_at_fraction must be a 3-list, got {fraction}")
        if float(item["distance_factor"]) <= 0:
            raise ValueError(f"rig view {item['name']} distance_factor must be positive, got {item['distance_factor']}")
    return payload


def derive_views(env: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn geometric view rules into world-space eye and look-at coordinates using the measured envelope."""
    centre = [float(v) for v in env["centre"]]
    half = [float(v) / 2.0 for v in env["extent"]]
    radius = float(env["radius_m"])
    rig = config["rig"]
    derived: list[dict[str, Any]] = []
    for item in config["views"]:
        look_at = [centre[i] + float(item["look_at_fraction"][i]) * half[i] for i in range(3)]
        azimuth = math.radians(float(item["azimuth_deg"]))
        elevation = math.radians(float(item["elevation_deg"]))
        direction = [math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
        distance = float(item["distance_factor"]) * radius
        position = [look_at[i] + direction[i] * distance for i in range(3)]
        derived.append({
            "name": str(item["name"]),
            "position": position,
            "look_at": look_at,
            "focal_length_mm": float(rig["focal_length_mm"]),
            "horizontal_aperture_mm": float(rig["horizontal_aperture_mm"]),
            "derivation": {
                "look_at_fraction": [float(v) for v in item["look_at_fraction"]],
                "azimuth_deg": float(item["azimuth_deg"]),
                "elevation_deg": float(item["elevation_deg"]),
                "distance_factor": float(item["distance_factor"]),
                "distance_m": distance,
                "note": str(item["note"]),
            },
        })
    return derived


def author_cameras(views: list[dict[str, Any]], env: dict[str, Any], source_stage: Path, config_path: Path, out_usda: Path, rig: dict[str, Any]) -> dict[str, Any]:
    """Write the cameras USDA: one posed UsdGeom.Camera per view under /World/Cameras, envelope recorded in layer customData."""
    stage = Usd.Stage.CreateNew(str(out_usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Cameras")
    radius = float(env["radius_m"])
    near = float(rig["clip_near_factor"]) * radius
    far = float(rig["clip_far_factor"]) * radius
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    for view in views:
        camera = UsdGeom.Camera.Define(stage, f"/World/Cameras/{view['name']}")
        eye = Gf.Vec3d(*view["position"])
        target = Gf.Vec3d(*view["look_at"])
        matrix = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
        camera.AddTransformOp().Set(matrix)
        camera.GetFocalLengthAttr().Set(float(view["focal_length_mm"]))
        camera.GetHorizontalApertureAttr().Set(float(view["horizontal_aperture_mm"]))
        camera.GetClippingRangeAttr().Set(Gf.Vec2f(near, far))
        derivation = dict(view["derivation"])
        derivation["look_at_fraction"] = Gf.Vec3d(*derivation["look_at_fraction"])
        camera.GetPrim().SetCustomDataByKey("dt:derivation", derivation)
    layer = stage.GetRootLayer()
    # triples become Gf.Vec3d so the text format round-trips them; raw python lists do not survive reparse
    layer.customLayerData = {
        "schema": SCHEMA,
        "source_stage": str(source_stage),
        "rig_config": str(config_path),
        "envelope": {key: Gf.Vec3d(*env[key]) for key in ("min", "max", "centre", "extent")} | {"radius_m": float(env["radius_m"])},
        "clip_near_m": near,
        "clip_far_m": far,
    }
    stage.Save()
    return {"cameras": len(views), "clip_near_m": near, "clip_far_m": far, "bytes": out_usda.stat().st_size}


def main(argv: list[str] | None = None) -> int:
    """Measure the envelope, derive the rig, author cameras USDA and views JSON, and report the derivation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, required=True, help="stage whose measured envelope drives the rig")
    parser.add_argument("--config", type=Path, required=True, help="rig YAML with geometric view rules")
    parser.add_argument("--out-usda", type=Path, required=True, help="cameras layer this program authors")
    parser.add_argument("--out-json", type=Path, required=True, help="views JSON v2 consumed by capture_suite")
    parser.add_argument("--report", type=Path, required=True, help="derivation report tying coordinates to the measurement")
    parser.add_argument("--world-prim", default="/World", help="prim whose geometry subtrees define the envelope")
    parser.add_argument("--exclude", default=",".join(scene.NON_GEOMETRY_SCOPES), help="comma-separated child scopes excluded from the envelope")
    args = parser.parse_args(argv)
    started = time.time()
    config = load_config(args.config)
    exclude = tuple(name for name in args.exclude.split(",") if name)
    print(f"[RIG start] stage={args.stage} config={args.config} views={len(config['views'])} world={args.world_prim} exclude={exclude}")
    source = Usd.Stage.Open(str(args.stage), Usd.Stage.LoadAll)
    if source is None:
        raise RuntimeError(f"stage {args.stage} did not open")
    env = scene.envelope(source, world_prim=args.world_prim, exclude=exclude)
    print(f"[RIG envelope] centre={[round(v, 3) for v in env['centre']]} extent={[round(v, 3) for v in env['extent']]} radius_m={env['radius_m']:.3f}")
    views = derive_views(env, config)
    for view in views:
        d = view["derivation"]
        print(f"[RIG view] name={view['name']} eye={[round(v, 2) for v in view['position']]} look_at={[round(v, 2) for v in view['look_at']]} az={d['azimuth_deg']} el={d['elevation_deg']} dist_m={d['distance_m']:.2f}")
    args.out_usda.parent.mkdir(parents=True, exist_ok=True)
    authored = author_cameras(views, env, args.stage, args.config, args.out_usda, config["rig"])
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    views_payload = [{key: view[key] for key in ("name", "position", "look_at", "focal_length_mm", "horizontal_aperture_mm")} for view in views]
    tmp = args.out_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(views_payload, indent=2) + "\n")
    tmp.replace(args.out_json)
    report = {
        "schema": SCHEMA,
        "stage": str(args.stage),
        "config": str(args.config),
        "world_prim": args.world_prim,
        "exclude": list(exclude),
        "envelope": env,
        "rig": config["rig"],
        "views": views,
        "cameras_usda": str(args.out_usda),
        "views_json": str(args.out_json),
        "authored": authored,
        "elapsed_s": round(time.time() - started, 3),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, default=str) + "\n")
    tmp.replace(args.report)
    print(f"[RIG done] cameras={authored['cameras']} usda={args.out_usda} views_json={args.out_json} report={args.report} elapsed_s={report['elapsed_s']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
