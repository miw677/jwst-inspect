#!/usr/bin/env python3
"""Measure how the renderer converts a photometric-power light authored in metres into illuminance on a stage with a different unit scale."""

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

from observatory.common import atomic_json, knob, sha256  # noqa: E402

SCHEMA = "observatory-photometric-unit-probe-v1"
REC709_LUMA = (0.2126, 0.7152, 0.0722)


def lamp_design(package_root: Path) -> dict:
    """The floodlight the inspector asset carries, read from the design the asset was built from."""
    from observatory.inspector_geometry import floodlight_photometry

    design = json.loads((package_root / "config/observatory/inspector_design_v2.json").read_text())
    flood = design["floodlights"]
    return {
        # the beam flux the LEDs send through the cover glass and the reflector
        "luminous_flux_lm": float(floodlight_photometry(design)["beam_flux_lm"]),
        # the lamp's DiskLight fills the bezel aperture in front of its cover glass
        "lens_radius_m": float(flood["head"]["aperture_radius_m"]),
        "cone_half_angle_deg": float(flood["cone_half_angle_deg"]),
        "colour_temperature_k": float(flood["colour_temperature_k"]),
        "cone_softness": float(knob("OBS_INSPECTOR_FLOODLIGHT_CONE_SOFTNESS", 0.3)),
    }


def analytic_illuminance_lux(lamp: dict, distance_m: float) -> float:
    """On-axis illuminance of the declared flux spread uniformly over a hard cone, the reference the measurement is compared against."""
    solid_angle = 2 * math.pi * (1 - math.cos(math.radians(lamp["cone_half_angle_deg"])))
    return lamp["luminous_flux_lm"] / solid_angle / distance_m**2


def author_stage(
    path: Path,
    *,
    meters_per_unit: float,
    lamp: dict,
    power_scale: float | None,
    emissive_nits: float | None,
    distance_m: float,
    plate_m: float,
    reflectance: float,
    camera_distance_m: float,
    light_mode: str = "rig",
) -> dict:
    """One probe stage: a metre-authored rig scaled onto the stage unit, the lamp above a Lambert or emissive plate, the capture camera pre-authored with clipping that fits the scaled rig."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    # the rig is authored in metres and scaled onto the stage exactly as /World/Inspector/MetersToStage scales the published asset
    rig = UsdGeom.Xform.Define(stage, "/World/Rig")
    rig.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0 / meters_per_unit))
    half = plate_m / 2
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
    if emissive_nits is None:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*([float(reflectance)] * 3)))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    else:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*([float(emissive_nits)] * 3)))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(material)
    light_path = None
    if power_scale is not None:
        # the same authoring as observatory.inspector_asset.author_floodlight_sources: a normalized photometric DiskLight with the declared cone, pointing its -Z at the plate
        lamp_group = UsdGeom.Xform.Define(stage, "/World/Rig/Lamp")
        lamp_group.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.0, 0.0, float(distance_m)))
        light = UsdLux.DiskLight.Define(stage, "/World/Rig/Lamp/Light")
        if light_mode == "counterscaled":
            # the light keeps its place in the metre rig but carries a world scale of one, with the lens radius authored in stage units
            light.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(float(meters_per_unit)))
            light.CreateRadiusAttr(lamp["lens_radius_m"] / meters_per_unit)
        elif light_mode == "rig":
            light.CreateRadiusAttr(lamp["lens_radius_m"])
        else:
            raise ValueError(f"unknown light mode {light_mode}")
        light.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhotometricAreaLightAPI"]))
        light.GetPrim().CreateAttribute("omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int).Set(2505)
        light.GetPrim().CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(lamp["luminous_flux_lm"] * power_scale)
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(lamp["colour_temperature_k"])
        light.CreateNormalizeAttr(True)
        shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
        shaping.CreateShapingConeAngleAttr(lamp["cone_half_angle_deg"])
        shaping.CreateShapingConeSoftnessAttr(lamp["cone_softness"])
        light_path = str(light.GetPath())
    # the capture program defines this camera and writes only its transform, focal length and aperture; the clipping range authored here survives and fits the scaled rig
    camera = UsdGeom.Camera.Define(stage, "/World/CaptureCamera")
    camera_units = camera_distance_m / meters_per_unit
    camera.CreateClippingRangeAttr(Gf.Vec2f(camera_units * 1e-3, camera_units * 1e3))
    stage.GetRootLayer().Save()
    return {"path": str(path), "sha256": sha256(path), "meters_per_unit": meters_per_unit, "light": light_path, "camera_units_from_plate": camera_units, "light_mode": light_mode}


def cases(modes: list[str], emissive_nits: float, distance_m: float, second_distance_m: float) -> list[dict]:
    """Emissive calibration plates in both unit stages, the metre lamp at two distances, and the kilometre lamp at the same two distances for every light authoring mode under test."""
    km = 1000.0
    rows = [
        {"name": "m_emissive", "meters_per_unit": 1.0, "power_scale": None, "emissive_nits": emissive_nits, "distance_m": distance_m, "light_mode": "rig"},
        {"name": "km_emissive", "meters_per_unit": km, "power_scale": None, "emissive_nits": emissive_nits, "distance_m": distance_m, "light_mode": "rig"},
        {"name": "m_lambert", "meters_per_unit": 1.0, "power_scale": 1.0, "emissive_nits": None, "distance_m": distance_m, "light_mode": "rig"},
        {"name": "m_lambert_near", "meters_per_unit": 1.0, "power_scale": 1.0, "emissive_nits": None, "distance_m": second_distance_m, "light_mode": "rig"},
    ]
    for mode in modes:
        rows.append({"name": f"km_{mode}_lambert", "meters_per_unit": km, "power_scale": 1.0, "emissive_nits": None, "distance_m": distance_m, "light_mode": mode})
        rows.append({"name": f"km_{mode}_lambert_near", "meters_per_unit": km, "power_scale": 1.0, "emissive_nits": None, "distance_m": second_distance_m, "light_mode": mode})
    return rows


def plate_mean(out_dir: Path, view: str, camera_distance_m: float) -> dict:
    """Mean Rec.709 luma of the HdrColor buffer over the plate, masked by the depth buffer, which the annotator reports in metres whatever the stage unit."""
    hdr = np.load(out_dir / f"{view}__HdrColor.npy").astype(np.float64)
    depth = np.load(out_dir / f"{view}__distance_to_camera.npy").astype(np.float64)
    cut = camera_distance_m * float(knob("OBS_PHOTOMETRIC_PROBE_DEPTH_FACTOR", 2.0))
    on_plate = np.isfinite(depth) & (depth < cut)
    if not on_plate.any():
        raise RuntimeError(f"{view}: no plate pixels below {cut:g} m in the depth buffer (median {np.nanmedian(depth):g})")
    luma = hdr[..., :3] @ np.asarray(REC709_LUMA)
    return {"mean": float(luma[on_plate].mean()), "std": float(luma[on_plate].std()), "pixels": int(on_plate.sum()), "hdr_max": float(hdr[..., :3].max()), "depth_median_m": float(np.nanmedian(depth[on_plate]))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True, help="allocated attempt root the receipt is written under")
    parser.add_argument("--out", type=Path, default=None, help="receipt directory; defaults to <attempt>/outputs/validation/photometric_units/<utc>")
    parser.add_argument("--distance-m", type=float, default=float(knob("OBS_PHOTOMETRIC_PROBE_DISTANCE_M", 25.0)), help="lamp to plate distance, the sweep's clearance bound")
    parser.add_argument("--second-distance-m", type=float, default=float(knob("OBS_PHOTOMETRIC_PROBE_SECOND_DISTANCE_M", 5.0)), help="second lamp distance; a valid power correction must be the same at both")
    parser.add_argument("--plate-m", type=float, default=float(knob("OBS_PHOTOMETRIC_PROBE_PLATE_M", 2.0)))
    parser.add_argument("--reflectance", type=float, default=float(knob("OBS_PHOTOMETRIC_PROBE_REFLECTANCE", 0.5)))
    parser.add_argument("--camera-distance-m", type=float, default=float(knob("OBS_PHOTOMETRIC_PROBE_CAMERA_M", 3.0)))
    parser.add_argument(
        "--modes",
        default=str(knob("OBS_PHOTOMETRIC_PROBE_MODES", "counterscaled")),
        help="kilometre light authoring modes: rig (inside the scaled rig as composed today) and counterscaled (world scale one, radius in stage units)",
    )
    parser.add_argument("--width", type=int, default=int(knob("OBS_PHOTOMETRIC_PROBE_WIDTH", 256)))
    parser.add_argument("--height", type=int, default=int(knob("OBS_PHOTOMETRIC_PROBE_HEIGHT", 256)))
    parser.add_argument("--spp", type=int, default=int(knob("OBS_PHOTOMETRIC_PROBE_SPP", 64)))
    parser.add_argument("--exposure-time-s", type=float, default=float(knob("OBS_PHOTOMETRIC_PROBE_EXPOSURE_S", 1.0)))
    parser.add_argument("--tolerance", type=float, default=float(knob("OBS_PHOTOMETRIC_UNIT_TOLERANCE", 0.05)), help="relative agreement a corrected kilometre lamp needs with the metre lamp")
    parser.add_argument("--author-only", action="store_true", help="author the stages and the plan, render nothing (structural check outside an allocation)")
    args = parser.parse_args()

    started = time.perf_counter()
    package_root = Path(__file__).resolve().parents[2]
    lamp = lamp_design(package_root)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or (args.attempt / "outputs/validation/photometric_units" / stamp)
    out.mkdir(parents=True, exist_ok=True)
    expected_lux = analytic_illuminance_lux(lamp, args.distance_m)
    expected_nits = expected_lux * args.reflectance / math.pi
    modes = [value.strip() for value in args.modes.split(",") if value.strip()]
    plan = cases(modes, expected_nits, args.distance_m, args.second_distance_m)
    print(f"photometric unit probe lamp={lamp} distance_m={args.distance_m} second_distance_m={args.second_distance_m} expected_lux={expected_lux:.4f} expected_plate_nits={expected_nits:.4f} cases={[row['name'] for row in plan]} out={out}", flush=True)
    receipt = {
        "schema": SCHEMA,
        "utc": datetime.now(UTC).isoformat(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "lamp": lamp,
        "distance_m": args.distance_m,
        "plate_m": args.plate_m,
        "reflectance": args.reflectance,
        "camera_distance_m": args.camera_distance_m,
        "analytic": {"illuminance_lux": expected_lux, "plate_luminance_nits": expected_nits, "model": "declared flux spread uniformly over the hard cone; cone softness ignored"},
        "render": {"width": args.width, "height": args.height, "spp": args.spp, "exposure_time_s": args.exposure_time_s},
        "cases": plan,
        "status": "authoring",
    }

    def author(row):
        stage_path = out / f"{row['name']}.usda"
        row["stage"] = author_stage(
            stage_path,
            meters_per_unit=row["meters_per_unit"],
            lamp=lamp,
            power_scale=row["power_scale"],
            emissive_nits=row["emissive_nits"],
            distance_m=row["distance_m"],
            plate_m=args.plate_m,
            reflectance=args.reflectance,
            camera_distance_m=args.camera_distance_m,
            light_mode=row["light_mode"],
        )
        print(f"authored {row['name']} meters_per_unit={row['meters_per_unit']} power_scale={row['power_scale']} light_mode={row['light_mode']} emissive_nits={row['emissive_nits']} distance_m={row['distance_m']} stage={stage_path}", flush=True)

    for row in plan:
        author(row)
    atomic_json(out / "receipt.json", receipt)
    if args.author_only:
        receipt["status"] = "authored"
        atomic_json(out / "receipt.json", receipt)
        print(f"author-only: {len(plan)} stages under {out}, nothing rendered", flush=True)
        return 0

    from dtlib import renderstage
    from observatory import inspector_capture

    knobs = dict(inspector_capture.registry().values())
    # the measurement is radiometric: no denoiser, and the capture program's whole-frame saturation guard is off because the uncorrected kilometre lamp is expected to clip
    knobs["RENDER_DENOISER"] = False

    def render(row, index, total):
        units = row["meters_per_unit"]
        view = {"name": "plate", "position": [0.0, 0.0, args.camera_distance_m / units], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]}
        case_dir = out / row["name"]
        print(f"render {index}/{total} {row['name']} camera_units={view['position'][2]:g} exposure_s={args.exposure_time_s} spp={args.spp}", flush=True)
        result = renderstage.capture(
            name=f"photometric_units_{row['name']}",
            stage_path=Path(row["stage"]["path"]),
            views=[view],
            out_dir=case_dir,
            log_path=out / f"{row['name']}.log",
            width=args.width,
            height=args.height,
            total_spp=args.spp,
            knobs=knobs,
            exposure_mode="fixed",
            exposure_time_s=args.exposure_time_s,
            render_category="controlled_variation",
            annotators="rgb,distance_to_camera,HdrColor",
            require_semantic_classes=0,
            max_unlabelled_fraction=1.0,
            timeout_s=float(knob("OBS_PHOTOMETRIC_PROBE_TIMEOUT_S", 1800.0)),
            extra_flags=["--no-exposure-probe", "--no-fail-on-saturated"],
        )
        if not result.ok:
            receipt["status"] = "failed"
            receipt["failure"] = f"{row['name']}: {result.reason}"
            atomic_json(out / "receipt.json", receipt)
            raise RuntimeError(receipt["failure"])
        row["measurement"] = plate_mean(case_dir, "plate", args.camera_distance_m)
        row["capture_report"] = str(result.report_path)
        print(f"measured {row['name']} mean={row['measurement']['mean']:.6g} std={row['measurement']['std']:.4g} pixels={row['measurement']['pixels']} hdr_max={row['measurement']['hdr_max']:.4g} elapsed_s={result.elapsed_s:.1f}", flush=True)
        atomic_json(out / "receipt.json", receipt)

    for index, row in enumerate(plan, start=1):
        render(row, index, len(plan) + 2)
    by_name = {row["name"]: row for row in plan}
    mean = lambda name: by_name[name]["measurement"]["mean"]  # noqa: E731
    # a half-float buffer tops out at 65504: a case that reaches it carries no ratio
    ceiling = float(knob("OBS_PHOTOMETRIC_PROBE_BUFFER_CEILING", 65504.0))
    scale_m = mean("m_emissive") / expected_nits
    scale_km = mean("km_emissive") / expected_nits
    m_nits = mean("m_lambert") / scale_m
    inverse_square = (args.distance_m / args.second_distance_m) ** 2
    analysis = {
        "buffer_per_nit": {"m": scale_m, "km": scale_km, "agreement": abs(scale_km / scale_m - 1.0)},
        "metre_lamp": {
            "plate_nits": m_nits,
            "illuminance_lux": m_nits * math.pi / args.reflectance,
            "ratio_to_analytic": m_nits / expected_nits,
            "near_over_far_against_inverse_square": (mean("m_lambert_near") / mean("m_lambert")) / inverse_square,
        },
        "modes": {},
    }
    for mode in modes:
        far, near = by_name[f"km_{mode}_lambert"], by_name[f"km_{mode}_lambert_near"]
        saturated = far["measurement"]["hdr_max"] >= ceiling or near["measurement"]["hdr_max"] >= ceiling
        ratio = mean(far["name"]) / mean("m_lambert")
        ratio_near = mean(near["name"]) / mean("m_lambert_near")
        analysis["modes"][mode] = {
            "saturated": saturated,
            "ratio_to_metre": ratio,
            "ratio_to_metre_near": ratio_near,
            "near_over_far_against_inverse_square": (mean(near["name"]) / mean(far["name"])) / inverse_square,
            "distance_spread": abs(ratio_near / ratio - 1.0),
            "physical": (not saturated) and abs(ratio_near / ratio - 1.0) <= args.tolerance,
        }
    candidates = [mode for mode, row in analysis["modes"].items() if row["physical"]]
    verdict = {"tolerance": args.tolerance, "physical_modes": candidates, "accepted_mode": None, "accepted_power_scale": None}
    if candidates:
        # the mode whose illuminance follows the inverse square like the metre lamp needs at most one power factor; it is confirmed at both distances
        mode = min(candidates, key=lambda name: analysis["modes"][name]["distance_spread"])
        power_scale = 1.0 / analysis["modes"][mode]["ratio_to_metre"]
        confirm = [
            {"name": f"km_{mode}_confirm", "meters_per_unit": 1000.0, "power_scale": power_scale, "emissive_nits": None, "distance_m": args.distance_m, "light_mode": mode},
            {"name": f"km_{mode}_confirm_near", "meters_per_unit": 1000.0, "power_scale": power_scale, "emissive_nits": None, "distance_m": args.second_distance_m, "light_mode": mode},
        ]
        for offset, row in enumerate(confirm):
            author(row)
            plan.append(row)
            render(row, len(plan), len(plan) + 1 - offset)
            by_name[row["name"]] = row
        confirmed = {
            "power_scale": power_scale,
            "ratio_to_metre": mean(confirm[0]["name"]) / mean("m_lambert"),
            "ratio_to_metre_near": mean(confirm[1]["name"]) / mean("m_lambert_near"),
        }
        confirmed["within_tolerance"] = all(abs(confirmed[key] - 1.0) <= args.tolerance for key in ("ratio_to_metre", "ratio_to_metre_near"))
        analysis["confirmation"] = {"mode": mode, **confirmed}
        if confirmed["within_tolerance"]:
            verdict.update(accepted_mode=mode, accepted_power_scale=power_scale)
    verdict["statement"] = "; ".join(
        f"{mode}: ratio to metre {row['ratio_to_metre']:.6g} at {args.distance_m:g} m and {row['ratio_to_metre_near']:.6g} at {args.second_distance_m:g} m, near over far {row['near_over_far_against_inverse_square']:.4g} of the inverse square"
        + (" (saturated)" if row["saturated"] else "")
        for mode, row in analysis["modes"].items()
    ) + (
        f"; accepted {verdict['accepted_mode']} with photometric:power scaled by {verdict['accepted_power_scale']:.6g} (confirmation {analysis['confirmation']['ratio_to_metre']:.5f} and {analysis['confirmation']['ratio_to_metre_near']:.5f})"
        if verdict["accepted_mode"]
        else "; no authoring mode restores the metre illuminance at both distances"
    )
    analysis["verdict"] = verdict
    passed = verdict["accepted_mode"] is not None
    receipt["analysis"] = analysis
    receipt["status"] = "measured" if passed else "measured; correction undetermined"
    receipt["elapsed_s"] = time.perf_counter() - started
    atomic_json(out / "receipt.json", receipt)
    print(f"verdict {verdict['statement']} receipt={out / 'receipt.json'} elapsed_s={receipt['elapsed_s']:.1f}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
