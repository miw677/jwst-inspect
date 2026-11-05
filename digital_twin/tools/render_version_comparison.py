#!/usr/bin/env python3
"""Render published versions of one scene from identical whole-target cameras under a declared lighting (the look-dev clean room, or lights that travel with the camera over a black star background), so a version comparison shows the entire target from the same place and light."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import config, lookdev, renderstage  # noqa: E402
from dtlib.camerafit import fitted_view  # noqa: E402
from dtlib.framing import surface_bounds, triangles  # noqa: E402

CLEANROOM_PRIM = os.environ.get("DT_COMPARE_CLEANROOM_PRIM", "/World/LookdevCleanroom")
LIGHTS_PRIM = os.environ.get("DT_COMPARE_LIGHTS_PRIM", "/World/CompareLights")
LIGHTS_VARIANT_SET = "camera_light"
STARS_PRIM = os.environ.get("DT_COMPARE_STARS_PRIM", "/World/CompareStars")
ENVIRONMENT_PRIM = os.environ.get("DT_COMPARE_ENVIRONMENT_PRIM", "/World/CompareEnvironment")


def world_bounds(stage_path: Path, root: str) -> tuple[np.ndarray, np.ndarray]:
    """Aligned world bounds of the default and render purposes under root."""
    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(root)).ComputeAlignedRange()
    if box.IsEmpty():
        raise ValueError(f"{stage_path} has no geometry bounds under {root}")
    return np.array(box.GetMin(), dtype=float), np.array(box.GetMax(), dtype=float)


def scene_entry(value: str | dict, *, root: str, require_classes: int, max_unlabelled: float) -> dict:
    """A spec scene as a path, or as a dict naming its own root, semantic-class floor, unlabelled ceiling and annotators (an unlabelled source conversion carries no classes)."""
    entry = {"path": value} if isinstance(value, str) else dict(value)
    entry.setdefault("root", root)
    entry.setdefault("require_semantic_classes", require_classes)
    entry.setdefault("max_unlabelled_fraction", max_unlabelled)
    entry.setdefault("annotators", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
    return entry


def is_light(prim: Usd.Prim) -> bool:
    """Whether a prim is a UsdLux light."""
    return prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdLux.BoundableLightBase) or prim.IsA(UsdLux.NonboundableLightBase)


def facing(from_dir: np.ndarray, up: np.ndarray) -> Gf.Matrix4d:
    """Rotation whose -Z axis travels opposite from_dir, so a light placed along from_dir shines back at the target."""
    z = from_dir / np.linalg.norm(from_dir)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Gf.Matrix4d(*x, 0.0, *y, 0.0, *z, 0.0, 0.0, 0.0, 0.0, 1.0)


def unit_vector(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / float(np.linalg.norm(v))


def rotated(axis: np.ndarray, up: np.ndarray, up_deg: float, right_deg: float) -> np.ndarray:
    """The view axis turned up and right by the given angles about the camera's own axes."""
    right = np.cross(-axis, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, -axis)
    a, b = math.radians(up_deg), math.radians(right_deg)
    turned = axis * math.cos(a) * math.cos(b) + true_up * math.sin(a) + right * math.sin(b) * math.cos(a)
    return turned / np.linalg.norm(turned)


def author_scene(out: Path, scene: Path, root: str, lighting: dict, views: list[dict], up: np.ndarray) -> tuple[Path, list[str]]:
    """Compose one lighting over a published scene with the scene's own lights off: the clean-room dome, or per-view camera lights in a variant set with an optional background-only star dome and an optional uniform environment hidden from the camera."""
    stage = Usd.Stage.CreateNew(str(out))
    source = Usd.Stage.Open(str(scene))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    layers = [str(scene)]
    if lighting["kind"] == "cleanroom":
        layers.insert(0, str(lookdev.author_cleanroom(out.with_name(f"{out.stem}_cleanroom_light.usda"), radiance=float(lighting["radiance"]), prim_path=CLEANROOM_PRIM)))
    stage.GetRootLayer().subLayerPaths = layers
    original = [str(p.GetPath()) for p in stage.Traverse() if is_light(p) and not str(p.GetPath()).startswith(CLEANROOM_PRIM)]
    for light in original:
        stage.OverridePrim(light).SetActive(False)
    if lighting["kind"] == "camera":
        holder = UsdGeom.Xform.Define(stage, LIGHTS_PRIM).GetPrim()
        vset = holder.GetVariantSets().AddVariantSet(LIGHTS_VARIANT_SET)
        for view in views:
            vset.AddVariant(view["name"])
            vset.SetVariantSelection(view["name"])
            with vset.GetVariantEditContext():
                axis = np.asarray(view["position"]) - np.asarray(view["look_at"])
                distance = float(np.linalg.norm(axis))
                axis /= distance
                for index, spec in enumerate(lighting["lights"]):
                    # a light that names its world direction keeps it; otherwise it travels with the camera at its offsets
                    from_dir = unit_vector(spec["from_dir"]) if "from_dir" in spec else rotated(axis, up, float(spec.get("offset_up_deg", 0.0)), float(spec.get("offset_right_deg", 0.0)))
                    intensity = float(source.GetPrimAtPath(spec["intensity_from"]).GetAttribute("inputs:intensity").Get()) * float(spec.get("intensity_scale", 1.0)) if "intensity_from" in spec else float(spec["intensity"])
                    path = f"{LIGHTS_PRIM}/{spec['kind']}_{index}"
                    if spec["kind"] == "distant":
                        light = UsdLux.DistantLight.Define(stage, path)
                        light.CreateAngleAttr(float(spec.get("angle_deg", 0.53)))
                        UsdGeom.Xformable(light).AddTransformOp().Set(facing(from_dir, up))
                    elif spec["kind"] == "rect":
                        light = UsdLux.RectLight.Define(stage, path)
                        size = float(spec["size_frac"]) * distance
                        light.CreateWidthAttr(size)
                        light.CreateHeightAttr(size)
                        matrix = facing(from_dir, up)
                        matrix.SetTranslateOnly(Gf.Vec3d(*(np.asarray(view["look_at"]) + from_dir * distance)))
                        UsdGeom.Xformable(light).AddTransformOp().Set(matrix)
                    else:
                        raise ValueError(f"unknown camera light kind {spec['kind']}")
                    light.CreateIntensityAttr(intensity)
                    light.CreateExposureAttr(0.0)
                    # the light's share of the diffuse and specular response, so a reflection source can light only what mirrors it
                    for name, create in (("diffuse", light.CreateDiffuseAttr), ("specular", light.CreateSpecularAttr)):
                        if name in spec:
                            create(float(spec[name]))
        vset.SetVariantSelection(views[0]["name"])
        stars = lighting.get("stars")
        if stars:
            dome_source = source.GetPrimAtPath(stars["from"])
            dome = UsdLux.DomeLight.Define(stage, STARS_PRIM)
            dome.CreateTextureFileAttr(dome_source.GetAttribute("inputs:texture:file").Get())
            dome.CreateTextureFormatAttr(dome_source.GetAttribute("inputs:texture:format").Get() or "automatic")
            dome.CreateIntensityAttr(float(dome_source.GetAttribute("inputs:intensity").Get()) * float(stars["display_gain"]))
            dome.CreateExposureAttr(0.0)
            # a background: seen by the camera, lighting nothing
            dome.CreateDiffuseAttr(0.0)
            dome.CreateSpecularAttr(0.0)
            for op in UsdGeom.Xformable(dome_source).GetOrderedXformOps():
                UsdGeom.Xformable(dome).AddXformOp(op.GetOpType(), op.GetPrecision()).Set(op.Get())
        environment = lighting.get("environment")
        if environment:
            # a uniform dome the surfaces reflect and are filled by, hidden from the camera's primary rays so the background stays black
            dome = UsdLux.DomeLight.Define(stage, ENVIRONMENT_PRIM)
            base = float(source.GetPrimAtPath(environment["intensity_from"]).GetAttribute("inputs:intensity").Get()) if "intensity_from" in environment else 1.0
            dome.CreateIntensityAttr(base * float(environment.get("intensity_scale", 1.0)))
            dome.CreateExposureAttr(0.0)
            dome.CreateColorAttr(Gf.Vec3f(*[float(v) for v in environment.get("colour", [1.0, 1.0, 1.0])]))
            dome.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(bool(environment.get("visible_in_primary_ray", False)))
    stage.SetDefaultPrim(stage.GetPrimAtPath(root))
    stage.GetRootLayer().Save()
    return out, original


def sidecar_direction(path: str) -> list[float]:
    """The optical axis of a retained release view, from its target to its camera."""
    sidecar = json.loads(Path(path).read_text(encoding="utf-8"))
    return [float(p) - float(q) for p, q in zip(sidecar["position"], sidecar["look_at"], strict=True)]


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="comparison spec: target, root, scenes (name to published stage) and view directions")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's outputs directory")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    target = spec["target"]
    layers = [PACKAGE / "config/common/pipeline.yaml", PACKAGE / "config/experiments/appearance_audit_v1.yaml", PACKAGE / f"config/targets/{target}/target.yaml", PACKAGE / "config/experiments/lookdev_review_v1.yaml"]
    K = config.Registry("lookdev_review_v1", layers)
    knobs = {
        "KIT_EXPERIENCE": K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit"),
        "RENDER_DENOISER": K("RENDER_DENOISER", True, config.as_bool),
        "KIT_WARMUP_STEPS": K("KIT_WARMUP_STEPS", 2, int),
        "EXPOSURE_LADDER": K("EXPOSURE_LADDER", "2.0,2e-9,1"),
        "EXPOSURE_LADDER_SPP": K("EXPOSURE_LADDER_SPP", 32, int),
        "EXPOSURE_BAND_LOW": K("EXPOSURE_BAND_LOW", 0.05, float),
        "EXPOSURE_BAND_HIGH": K("EXPOSURE_BAND_HIGH", 0.90, float),
        "EXPOSURE_TARGET_MEDIAN": K("EXPOSURE_TARGET_MEDIAN", 0.2121, float),
        "EXPOSURE_CLIPPED_MAX": K("EXPOSURE_CLIPPED_MAX", 0.25, float),
        "EXPOSURE_SUBJECT_MIN_FRACTION": K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float),
        "EXPOSURE_DEPTH_BACKGROUND_FACTOR": K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float),
        "EXPOSURE_PROBE_STOPS": K("EXPOSURE_PROBE_STOPS", 2.0, float),
        "EXPOSURE_SETTLE_STEPS": K("EXPOSURE_SETTLE_STEPS", 1, int),
        "EXPOSURE_TONEMAP_OP": K("EXPOSURE_TONEMAP_OP", 1, int),
        "EXPOSURE_FILM_ISO": K("EXPOSURE_FILM_ISO", 100.0, float),
        "EXPOSURE_F_NUMBER": K("EXPOSURE_F_NUMBER", 5.0, float),
        "EXPOSURE_RESPONSIVITY": K("EXPOSURE_RESPONSIVITY", 1.0, float),
        "EXPOSURE_SRGB_TO_GAMMA": K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool),
    }
    radiance = K("LOOKDEV_CLEANROOM_RADIANCE", 1000.0, float)
    aperture_mm = K("LOOKDEV_CAMERA_APERTURE_MM", 20.955, float)
    require_classes = K("REQUIRE_SEMANTIC_CLASSES", 2, int)
    max_unlabelled = K("MAX_UNLABELLED_FRACTION", 0.01, float)
    timeout_s = K("LOOKDEV_RENDER_TIMEOUT_S", 3600.0, float)
    width = int(os.environ.get("DT_COMPARE_WIDTH", "1920"))
    height = int(os.environ.get("DT_COMPARE_HEIGHT", "1080"))
    total_spp = int(os.environ.get("DT_COMPARE_TOTAL_SPP", str(K("LOOKDEV_TOTAL_SPP", 64, int))))
    focal_mm = float(os.environ.get("DT_COMPARE_FOCAL_MM", "24"))
    fill = float(os.environ.get("DT_COMPARE_FILL", "0.9"))
    K.freeze()
    lightings = spec.get("lightings") or [{"name": "", "kind": "cleanroom", "radiance": radiance, "exposure": {"mode": "fixed", "from": spec["exposure_from"]}}]
    for lighting in lightings:
        if lighting["kind"] == "cleanroom":
            lighting.setdefault("radiance", radiance)
        exposure = lighting["exposure"]
        if exposure["mode"] == "fixed":
            report_doc = json.loads(Path(exposure["from"]).read_text(encoding="utf-8"))
            if report_doc.get("status") != "MEASURED":
                raise SystemExit(f"exposure source {exposure['from']} is not a measured capture report")
            exposure["time_s"] = float(report_doc["exposure"]["base"]["exposure_time_s"])
        elif exposure["mode"] == "ladder":
            exposure["time_s"] = float(str(knobs["EXPOSURE_LADDER"]).split(",")[0])
        else:
            raise SystemExit(f"lighting {lighting['name']!r}: exposure mode {exposure['mode']!r} is neither fixed nor ladder")
    workers = int(os.environ.get("DT_COMPARE_WORKERS", str(len(spec["scenes"]) * len(lightings))))
    print(f"[COMPARE] target={target} scenes={list(spec['scenes'])} views={[v['name'] for v in spec['views']]} lightings={[(l['name'] or l['kind'], l['exposure']['mode']) for l in lightings]} {width}x{height} spp={total_spp} focal_mm={focal_mm} aperture_mm={aperture_mm} fill={fill} workers={workers} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    usd_dir = args.out_dir / "usd"
    usd_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "logs").mkdir(parents=True, exist_ok=True)
    root = spec["root"]
    scenes = {name: scene_entry(value, root=root, require_classes=require_classes, max_unlabelled=max_unlabelled) for name, value in spec["scenes"].items()}
    for name, entry in scenes.items():
        print(f"[COMPARE scene entry] {name} path={entry['path']} root={entry['root']} require_semantic_classes={entry['require_semantic_classes']} max_unlabelled_fraction={entry['max_unlabelled_fraction']} annotators={entry['annotators']}", flush=True)
    # surface framing leaves the set share of each scene's area out at both ends of every axis, so a thin boom does not set the distance; the default frames the full bounds
    framing = spec.get("framing", "bounds")
    bounds = {name: surface_bounds(triangles(Usd.Stage.Open(entry["path"]), [entry["root"]]), float(spec["frame_percentile"]) if "frame_percentile" in spec else None) if framing == "surface" else world_bounds(Path(entry["path"]), entry["root"]) for name, entry in scenes.items()}
    print(f"[COMPARE framing] bounds from {framing}", flush=True)
    lo = np.min([b[0] for b in bounds.values()], axis=0)
    hi = np.max([b[1] for b in bounds.values()], axis=0)
    for name, (a, b) in bounds.items():
        print(f"[COMPARE bounds] {name} min={np.round(a, 3).tolist()} max={np.round(b, 3).tolist()}", flush=True)
    up = np.asarray(spec.get("up", [0.0, 0.0, 1.0]), dtype=float)
    fill = float(spec.get("fill", fill))

    def direction_of(v: dict) -> list[float]:
        base = np.asarray(v["direction"] if "direction" in v else sidecar_direction(v["direction_from_sidecar"]), dtype=float)
        return rotated(base / np.linalg.norm(base), up, float(v.get("turn_up_deg", 0.0)), float(v.get("turn_right_deg", 0.0))).tolist()

    views = [fitted_view(v["name"], direction_of(v), lo, hi, focal_mm=focal_mm, aperture_mm=aperture_mm, aspect=width / height, fill=fill, up=up) for v in spec["views"]]
    print(f"[COMPARE framing] fill={fill} (spec overrides DT_COMPARE_FILL when it declares one)", flush=True)
    for view in views:
        print(f"[COMPARE view] {view['name']} distance_m={view['distance_m']} position={np.round(view['position'], 3).tolist()}", flush=True)
    requests, switched = {}, {}
    for lighting in lightings:
        tag = lighting["name"]
        for name, entry in scenes.items():
            key = f"{tag}__{name}" if tag else name
            scene, lights = author_scene(usd_dir / f"{key}_{lighting['kind']}.usda", Path(entry["path"]), entry["root"], lighting, views, up)
            switched[key] = lights
            print(f"[COMPARE scene] {key} stage={scene} lighting={lighting['kind']} lights_off={lights}", flush=True)
            capture_views = []
            for view in views:
                item = {k: v for k, v in view.items() if k != "distance_m"}
                if lighting["kind"] == "camera":
                    item["auxiliary_variants"] = [{"prim": LIGHTS_PRIM, "set": LIGHTS_VARIANT_SET, "selection": view["name"]}]
                capture_views.append(item)
            exposure = lighting["exposure"]
            requests[key] = {
                "name": f"compare_{key}", "stage_path": scene, "views": capture_views,
                "out_dir": args.out_dir / "renders" / tag / name if tag else args.out_dir / "renders" / name, "log_path": args.out_dir / "logs" / f"capture_{key}.log",
                "width": width, "height": height, "total_spp": total_spp, "knobs": knobs, "exposure_mode": exposure["mode"], "exposure_time_s": exposure["time_s"],
                "exposure_scope": exposure.get("scope", "set"), "calibration_view": exposure.get("calibration_view"),
                "require_semantic_classes": int(entry["require_semantic_classes"]), "max_unlabelled_fraction": float(entry["max_unlabelled_fraction"]), "annotators": entry["annotators"], "timeout_s": timeout_s, "cache": None,
            }
    started = time.time()
    results = renderstage.capture_many(requests, workers=workers)
    failed = {n: r.reason for n, r in results.items() if not r.ok}
    manifest = {
        "schema": "dt-version-comparison-v3", "target": target, "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"),
        "scenes": scenes, "bounds": {n: {"min": a.tolist(), "max": b.tolist()} for n, (a, b) in bounds.items()}, "union": {"min": lo.tolist(), "max": hi.tolist()},
        "views": views, "lightings": lightings, "lights_off": switched,
        "width": width, "height": height, "total_spp": total_spp, "config_hash": K.config_hash,
        "captures": {n: {"status": r.status, "out_dir": str(r.out_dir), "elapsed_s": round(r.elapsed_s, 1), "reason": r.reason, "exposure_time_s": {v["name"]: json.loads((r.out_dir / f"{v['name']}.sidecar.json").read_text(encoding="utf-8"))["exposure"]["exposure_time_s"] for v in views if (r.out_dir / f"{v['name']}.sidecar.json").is_file()}} for n, r in results.items()},
    }
    (args.out_dir / "comparison_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[COMPARE] done captures={len(results)} failed={len(failed)} elapsed_s={time.time() - started:.1f} manifest={args.out_dir / 'comparison_manifest.json'}", flush=True)
    if failed:
        raise SystemExit(f"captures failed: {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
