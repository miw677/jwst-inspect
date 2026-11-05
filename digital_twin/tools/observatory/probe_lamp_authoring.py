#!/usr/bin/env python3
"""Measure which authoring of the inspector floodlight renders its declared beam at physical illuminance and inverse-square falloff on the metre and kilometre stages, against a plate lit by a Sun-convention reference light."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_photometric_units import lamp_design, plate_mean  # noqa: E402

from observatory.common import atomic_json, knob, sha256  # noqa: E402

SCHEMA = "observatory-lamp-authoring-probe-v1"


def cone_solid_angle_sr(half_angle_deg: float) -> float:
    return 2 * math.pi * (1 - math.cos(math.radians(half_angle_deg)))


def analytic_lux(lamp: dict, distance_m: float) -> float:
    """On-axis illuminance of the declared flux spread uniformly over the hard cone."""
    return lamp["luminous_flux_lm"] / cone_solid_angle_sr(lamp["cone_half_angle_deg"]) / distance_m**2


def photometric_light(stage, path, variant, lamp, *, calibration_distance_m, meters_per_unit, reference=None):
    """One photometric light authored in the rig's metres (or at world scale one), carrying power or illuminance at a distance as the variant names."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    kind = variant["type"]
    light = UsdLux.DiskLight.Define(stage, path) if kind == "disk" else UsdLux.SphereLight.Define(stage, path)
    radius = (reference["radius_m"] if reference else lamp["lens_radius_m"] * float(variant.get("radius_factor", 1.0)))
    if variant.get("scale", "rig") == "world":
        light.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(float(meters_per_unit)))
        radius /= meters_per_unit
    elif variant.get("scale", "rig") != "rig":
        raise ValueError(f"unknown light scale {variant['scale']!r}")
    light.CreateRadiusAttr(float(radius))
    if kind == "sphere":
        light.CreateTreatAsPointAttr(bool(variant.get("treat_as_point", False)))
    prim = light.GetPrim()
    prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhotometricAreaLightAPI"]))
    prim.CreateAttribute("omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int).Set(2505)
    if reference:
        prim.CreateAttribute("photometric:illuminance", Sdf.ValueTypeNames.Float).Set(float(reference["illuminance_lux"]))
        prim.CreateAttribute("photometric:illuminance:distance", Sdf.ValueTypeNames.Float).Set(float(reference["distance_m"]))
    elif variant["quantity"] == "power":
        prim.CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(float(lamp["luminous_flux_lm"]))
    elif variant["quantity"] == "illuminance":
        prim.CreateAttribute("photometric:illuminance", Sdf.ValueTypeNames.Float).Set(float(analytic_lux(lamp, calibration_distance_m)))
        prim.CreateAttribute("photometric:illuminance:distance", Sdf.ValueTypeNames.Float).Set(float(calibration_distance_m))
    else:
        raise ValueError(f"unknown light quantity {variant['quantity']!r}")
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(lamp["colour_temperature_k"])
    if not reference:
        light.CreateNormalizeAttr(True)
        if variant.get("shaping", True):
            shaping = UsdLux.ShapingAPI.Apply(prim)
            shaping.CreateShapingConeAngleAttr(lamp["cone_half_angle_deg"])
            shaping.CreateShapingConeSoftnessAttr(lamp["cone_softness"])
    return str(light.GetPath())


def author_case(path: Path, row: dict, lamp: dict, config: dict, args) -> dict:
    """A plate at the rig origin facing +Z, lit from +Z by the case's light (a lamp, the reference or an emissive self-light), with the capture camera's clipping fitted to the stage unit."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    mpu = row["meters_per_unit"]
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, mpu)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    # the rig is authored in metres and scaled onto the stage as /World/Inspector/MetersToStage scales the published asset
    rig = UsdGeom.Xform.Define(stage, "/World/Rig")
    rig.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0 / mpu))
    half = args.plate_m / 2
    plate = UsdGeom.Mesh.Define(stage, "/World/Rig/Plate")
    plate.CreatePointsAttr([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)])
    plate.CreateFaceVertexCountsAttr([4])
    plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plate.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    plate.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    plate.CreateExtentAttr([(-half, -half, 0.0), (half, half, 0.0)])
    material = UsdShade.Material.Define(stage, "/World/Looks/Plate")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Plate/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    emissive = row["kind"] == "emissive"
    albedo = 0.0 if emissive else args.reflectance
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(albedo, albedo, albedo))
    nits = float(row.get("emissive_nits") or 0.0)
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(nits, nits, nits))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(material)
    light_path = None
    if row["kind"] in ("lamp", "reference"):
        reference = config["reference"] if row["kind"] == "reference" else None
        group = UsdGeom.Xform.Define(stage, "/World/Rig/Source")
        group.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.0, 0.0, float(row["distance_m"])))
        variant = {"type": config["reference"]["type"], "scale": "rig"} if reference else row["variant"]
        light_path = photometric_light(stage, "/World/Rig/Source/Light", variant, lamp, calibration_distance_m=config["calibration_distance_m"], meters_per_unit=mpu, reference=reference)
    camera = UsdGeom.Camera.Define(stage, "/World/CaptureCamera")
    camera_units = args.camera_distance_m / mpu
    camera.CreateClippingRangeAttr(Gf.Vec2f(camera_units * 1e-3, camera_units * 1e3))
    stage.GetRootLayer().Save()
    return {"path": str(path), "sha256": sha256(path), "light": light_path}


def plan_cases(config: dict) -> list[dict]:
    """The reference and emissive plates of each stage, then every variant at every distance on every stage."""
    rows = []
    reference = config["reference"]
    for mpu in config["stages_meters_per_unit"]:
        tag = "m" if mpu == 1.0 else f"u{int(mpu)}"
        nits = reference["illuminance_lux"] * float(knob("OBS_LAMP_PROBE_REFLECTANCE", 0.5)) / math.pi
        rows.append({"name": f"{tag}_reference", "kind": "reference", "meters_per_unit": mpu, "distance_m": reference["distance_m"]})
        rows.append({"name": f"{tag}_emissive", "kind": "emissive", "meters_per_unit": mpu, "emissive_nits": nits})
        for variant in config["variants"]:
            for distance in config["distances_m"]:
                rows.append({"name": f"{tag}_{variant['name']}_{distance:g}m", "kind": "lamp", "meters_per_unit": mpu, "distance_m": float(distance), "variant": variant})
    return rows


def analyse(plan: list[dict], lamp: dict, config: dict, args) -> dict:
    """Illuminance of every lamp case from its stage's reference plate, its ratio to the analytic beam and its falloff exponent across the distances."""
    by = {row["name"]: row for row in plan}
    reflectance = args.reflectance
    ceiling = float(knob("OBS_PHOTOMETRIC_PROBE_BUFFER_CEILING", 65504.0))
    out = {"stages": {}, "variants": {}}
    for mpu in config["stages_meters_per_unit"]:
        tag = "m" if mpu == 1.0 else f"u{int(mpu)}"
        ref = by[f"{tag}_reference"]["measurement"]["mean"]
        per_lux = ref / (config["reference"]["illuminance_lux"] * reflectance / math.pi) * reflectance / math.pi
        emissive = by[f"{tag}_emissive"]["measurement"]["mean"] / by[f"{tag}_emissive"]["emissive_nits"]
        out["stages"][tag] = {"buffer_per_lux": per_lux, "buffer_per_emissive_nit": emissive, "emissive_nit_over_reference_nit": emissive / (per_lux * math.pi / reflectance)}
        for variant in config["variants"]:
            rows = []
            for distance in config["distances_m"]:
                m = by[f"{tag}_{variant['name']}_{distance:g}m"]["measurement"]
                lux = m["mean"] / per_lux
                rows.append({"distance_m": distance, "illuminance_lux": lux, "analytic_lux": analytic_lux(lamp, distance), "ratio_to_analytic": lux / analytic_lux(lamp, distance), "saturated": m["hdr_max"] >= ceiling})
            logd = np.log([r["distance_m"] for r in rows])
            loge = np.log([max(r["illuminance_lux"], 1e-300) for r in rows])
            slope = float(np.polyfit(logd, loge, 1)[0])
            ratios = [r["ratio_to_analytic"] for r in rows]
            spread = float(max(ratios) / min(ratios) - 1.0) if min(ratios) > 0 else float("inf")
            physical = (not any(r["saturated"] for r in rows)) and abs(slope + 2.0) <= args.slope_tolerance and spread <= args.tolerance
            out["variants"].setdefault(variant["name"], {})[tag] = {"rows": rows, "falloff_exponent": slope, "ratio_spread": spread, "physical": physical}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True, help="allocated attempt root the receipt is written under")
    parser.add_argument("--out", type=Path, default=None, help="receipt directory; defaults to <attempt>/outputs/validation/lamp_authoring/<utc>")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "config/observatory/lamp_authoring_probe.json")
    parser.add_argument("--plate-m", type=float, default=float(knob("OBS_LAMP_PROBE_PLATE_M", 2.0)))
    parser.add_argument("--reflectance", type=float, default=float(knob("OBS_LAMP_PROBE_REFLECTANCE", 0.5)))
    parser.add_argument("--camera-distance-m", type=float, default=float(knob("OBS_LAMP_PROBE_CAMERA_M", 3.0)))
    parser.add_argument("--width", type=int, default=int(knob("OBS_LAMP_PROBE_WIDTH", 256)))
    parser.add_argument("--height", type=int, default=int(knob("OBS_LAMP_PROBE_HEIGHT", 256)))
    parser.add_argument("--spp", type=int, default=int(knob("OBS_LAMP_PROBE_SPP", 64)))
    parser.add_argument("--exposure-time-s", type=float, default=float(knob("OBS_LAMP_PROBE_EXPOSURE_S", 1.0)))
    parser.add_argument("--workers", type=int, default=int(knob("OBS_LAMP_PROBE_WORKERS", 1)), help="concurrent capture processes on the granted card")
    parser.add_argument("--tolerance", type=float, default=float(knob("OBS_LAMP_PROBE_TOLERANCE", 0.05)), help="largest relative spread of the ratio to the analytic beam across the distances")
    parser.add_argument("--slope-tolerance", type=float, default=float(knob("OBS_LAMP_PROBE_SLOPE_TOLERANCE", 0.05)), help="largest departure of the fitted falloff exponent from -2")
    parser.add_argument("--only", default="", help="comma-separated variant names to run (default all)")
    parser.add_argument("--author-only", action="store_true", help="author the stages and the plan, render nothing (structural check outside an allocation)")
    args = parser.parse_args()

    started = time.perf_counter()
    package_root = Path(__file__).resolve().parents[2]
    config = json.loads(args.config.read_text())
    if config.get("schema") != "observatory-lamp-authoring-probe-config-v1":
        raise ValueError(f"{args.config} is not a lamp authoring probe config")
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        unknown = wanted - {v["name"] for v in config["variants"]}
        if unknown:
            raise ValueError(f"unknown variants {sorted(unknown)}")
        config["variants"] = [v for v in config["variants"] if v["name"] in wanted]
    lamp = lamp_design(package_root)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or (args.attempt / "outputs/validation/lamp_authoring" / stamp)
    out.mkdir(parents=True, exist_ok=True)
    plan = plan_cases(config)
    print(f"lamp authoring probe lamp={lamp} variants={[v['name'] for v in config['variants']]} distances_m={config['distances_m']} stages={config['stages_meters_per_unit']} cases={len(plan)} workers={args.workers} out={out}", flush=True)
    receipt = {
        "schema": SCHEMA,
        "utc": datetime.now(UTC).isoformat(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "config": {"path": str(args.config), "sha256": sha256(args.config)},
        "lamp": lamp,
        "render": {"width": args.width, "height": args.height, "spp": args.spp, "exposure_time_s": args.exposure_time_s, "workers": args.workers},
        "plate": {"size_m": args.plate_m, "reflectance": args.reflectance, "camera_distance_m": args.camera_distance_m},
        "cases": plan,
        "status": "authoring",
    }
    for row in plan:
        row["stage"] = author_case(out / f"{row['name']}.usda", row, lamp, config, args)
    atomic_json(out / "receipt.json", receipt)
    print(f"authored {len(plan)} stages under {out}", flush=True)
    if args.author_only:
        receipt["status"] = "authored"
        atomic_json(out / "receipt.json", receipt)
        return 0

    from dtlib import renderstage
    from observatory import inspector_capture

    knobs = dict(inspector_capture.registry().values())
    # a radiometric measurement: no denoiser, and the capture program's saturation guard is off because some authorings are expected to clip
    knobs["RENDER_DENOISER"] = False
    requests = {}
    for row in plan:
        view = {"name": "plate", "position": [0.0, 0.0, args.camera_distance_m / row["meters_per_unit"]], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]}
        requests[row["name"]] = {
            "name": f"lamp_authoring_{row['name']}",
            "stage_path": Path(row["stage"]["path"]),
            "views": [view],
            "out_dir": out / row["name"],
            "log_path": out / f"{row['name']}.log",
            "width": args.width,
            "height": args.height,
            "total_spp": args.spp,
            "knobs": knobs,
            "exposure_mode": "fixed",
            "exposure_time_s": args.exposure_time_s,
            "annotators": "rgb,distance_to_camera,HdrColor",
            "require_semantic_classes": 0,
            "max_unlabelled_fraction": 1.0,
            "timeout_s": float(knob("OBS_LAMP_PROBE_TIMEOUT_S", 1800.0)),
            "extra_flags": ["--no-exposure-probe", "--no-fail-on-saturated"],
        }
    results = renderstage.capture_many(requests, workers=args.workers)
    by = {row["name"]: row for row in plan}
    for name, result in results.items():
        if not result.ok:
            receipt["status"] = "failed"
            receipt["failure"] = f"{name}: {result.reason}"
            atomic_json(out / "receipt.json", receipt)
            raise RuntimeError(receipt["failure"])
        by[name]["measurement"] = plate_mean(out / name, "plate", args.camera_distance_m)
        by[name]["capture_report"] = str(result.report_path)
        print(f"measured {name} mean={by[name]['measurement']['mean']:.6g} hdr_max={by[name]['measurement']['hdr_max']:.4g} elapsed_s={result.elapsed_s:.1f}", flush=True)
    analysis = analyse(plan, lamp, config, args)
    receipt["analysis"] = analysis
    for name, stages in analysis["variants"].items():
        for tag, row in stages.items():
            ratios = ", ".join(f"{r['distance_m']:g} m {r['ratio_to_analytic']:.4g}" for r in row["rows"])
            print(f"variant {name} stage {tag}: falloff exponent {row['falloff_exponent']:.3f}, ratio to analytic {ratios}, physical {row['physical']}", flush=True)
    physical = sorted(name for name, stages in analysis["variants"].items() if all(stage["physical"] for stage in stages.values()))
    receipt["verdict"] = {"physical_on_every_stage": physical, "slope_tolerance": args.slope_tolerance, "tolerance": args.tolerance}
    receipt["status"] = "measured"
    receipt["elapsed_s"] = time.perf_counter() - started
    atomic_json(out / "receipt.json", receipt)
    print(f"verdict physical on every stage: {physical or 'none'}; stages {json.dumps(analysis['stages'])}; receipt={out / 'receipt.json'} elapsed_s={receipt['elapsed_s']:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
