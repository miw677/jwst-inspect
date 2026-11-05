#!/usr/bin/env python
"""Measure how the RTX path tracer maps a normalised DistantLight intensity and the tonemap exposure settings into the HdrColor buffer.

The Lambertian gate assumes HdrColor is scene-referred luminance; the first two chain measurements disagreed with the
authored illuminance by a constant factor, so this probe renders the same plate under a sweep of light and exposure
parameters and records the measured plate mean for each case. The sweep varies one parameter at a time around the gate's
own settings, which is what lets a single run separate an exposure-formula scaling from a light-unit scaling.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import nvtxranges
from programs.exposure import ExposureSettings
from programs.kit_app import load_contract, render_iterations_for, shutdown, start, warm_up

REPORT_SCHEMA = "light_response_v1"
# Rec.709 luma weights, the same constants dtlib.spectral uses to score the gate render.
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
SETTLE_UPDATES = int(os.environ.get("DT_PROBE_SETTLE_UPDATES", "8"))
DEPTH_BACKGROUND_FACTOR = float(os.environ.get("DT_PROBE_DEPTH_BACKGROUND_FACTOR", "3.0"))


def build_cases(intensity: float, angle_deg: float, base: ExposureSettings, reflectance: float) -> list[dict[str, Any]]:
    """One-factor-at-a-time sweep around the gate's own light and exposure settings, plus emissive-reference cases."""
    def case(name: str, *, intensity_scale: float = 1.0, normalize: bool = True, angle: float | None = None, material: str = "lambert", emissive_nits: float = 0.0, **exposure_changes: Any) -> dict[str, Any]:
        settings = dataclasses.replace(base, **exposure_changes) if exposure_changes else base
        return {
            "name": name,
            "intensity": intensity * intensity_scale,
            "normalize": normalize,
            "angle_deg": angle_deg if angle is None else angle,
            "exposure": settings,
            "material": material,
            "emissive_nits": emissive_nits,
        }

    # a Lambertian plate under normal-incidence illuminance E returns luminance E*rho/pi
    expected_nits = intensity * reflectance / 3.141592653589793
    return [
        case("base"),
        case("time_x2", exposure_time_s=base.exposure_time_s * 2.0),
        case("time_x0_5", exposure_time_s=base.exposure_time_s * 0.5),
        case("iso_x2", film_iso=base.film_iso * 2.0),
        case("fnumber_x0_7071", f_number=base.f_number / (2.0 ** 0.5)),
        case("responsivity_x2", responsivity=base.responsivity * 2.0),
        case("intensity_x0_5", intensity_scale=0.5),
        case("normalize_off", normalize=False),
        case("angle_zero", angle=0.0),
        case("angle_x10", angle=angle_deg * 10.0),
        case("op_linear", tonemap_op=1),
        # sun off, plate emits the expected luminance itself; equality with base proves emissiveColor maps straight to nits
        case("emissive_ref", intensity_scale=0.0, material="emissive", emissive_nits=expected_nits),
        case("emissive_x0_5", intensity_scale=0.0, material="emissive", emissive_nits=expected_nits * 0.5),
    ]


def author_stage(path: Path, *, reflectance: float, plate_size_m: float, intensity: float, angle_deg: float) -> None:
    """Author the plate, its Lambertian material and the distant light exactly as the week 3 gate does."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    half = plate_size_m / 2
    plate = UsdGeom.Mesh.Define(stage, "/World/CalibrationTarget")
    plate.CreatePointsAttr([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)])
    plate.CreateFaceVertexCountsAttr([4])
    plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plate.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    plate.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    plate.CreateExtentAttr([(-half, -half, 0.0), (half, half, 0.0)])

    lambert = UsdShade.Material.Define(stage, "/World/Looks/CalibrationLambert")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/CalibrationLambert/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*([float(reflectance)] * 3)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    lambert.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(lambert)

    # emissive reference material; the shader's emissiveColor is set per case at runtime
    emissive = UsdShade.Material.Define(stage, "/World/Looks/CalibrationEmissive")
    glow = UsdShade.Shader.Define(stage, "/World/Looks/CalibrationEmissive/Preview")
    glow.CreateIdAttr("UsdPreviewSurface")
    glow.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    glow.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    glow.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    glow.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    glow.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    glow.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    emissive.CreateSurfaceOutput().ConnectToSource(glow.ConnectableAPI(), "surface")

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateAngleAttr().Set(float(angle_deg))
    sun.CreateIntensityAttr().Set(float(intensity))
    sun.CreateNormalizeAttr().Set(True)
    sun.CreateColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    sun.CreateEnableColorTemperatureAttr().Set(False)
    stage.GetRootLayer().Save()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=None, help="Kit application contract; defaults to DT_KIT_CONTRACT")
    parser.add_argument("--out", type=Path, required=True, help="report JSON path; buffers land next to it")
    parser.add_argument("--intensity", type=float, required=True, help="authored light intensity the sweep centres on, from the failed gate report")
    parser.add_argument("--angle-deg", type=float, required=True, help="authored angular diameter the sweep centres on")
    parser.add_argument("--reflectance", type=float, required=True, help="plate albedo, from the failed gate report")
    parser.add_argument("--plate-size-m", type=float, default=1.0, help="plate edge length in metres")
    parser.add_argument("--camera-distance-m", type=float, default=3.0, help="camera height above the plate")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--spp", type=int, default=64, help="samples per case; the plate is flat so noise averages out over its pixels")
    args = parser.parse_args()

    started = time.perf_counter()
    contract = load_contract(args.contract)
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base = ExposureSettings(
        tonemap_op=int(contract["exposure"]["tonemap_op"]),
        film_iso=float(contract["exposure"]["film_iso"]),
        f_number=float(contract["exposure"]["f_number"]),
        responsivity=float(contract["exposure"]["responsivity"]),
        srgb_to_gamma=bool(contract["exposure"]["srgb_to_gamma"]),
        exposure_time_s=float(contract["exposure"]["exposure_time_s"]),
    )
    cases = build_cases(args.intensity, args.angle_deg, base, args.reflectance)
    print(f"[PROBE start] cases={len(cases)} intensity={args.intensity:,.2f} angle_deg={args.angle_deg} reflectance={args.reflectance} px={args.width}x{args.height} spp={args.spp}", flush=True)

    # pxr ships inside Kit, so the app starts before the stage can be authored.
    app, kit_report = start(contract, tag="light_response", require_extra=("omni.replicator.core",))
    stage_path = out_dir / "probe_stage.usda"
    author_stage(stage_path, reflectance=args.reflectance, plate_size_m=args.plate_size_m, intensity=args.intensity, angle_deg=args.angle_deg)
    print(f"[PROBE stage] authored={stage_path} plate_m={args.plate_size_m} camera_m={args.camera_distance_m}", flush=True)
    results: list[dict[str, Any]] = []
    status = "MEASURED"
    failure: str | None = None

    def write_report() -> None:
        payload = {
            "schema": REPORT_SCHEMA,
            "status": status,
            "failure": failure,
            "stage": str(stage_path),
            "intensity": args.intensity,
            "angle_deg": args.angle_deg,
            "reflectance": args.reflectance,
            "plate_size_m": args.plate_size_m,
            "camera_distance_m": args.camera_distance_m,
            "width": args.width,
            "height": args.height,
            "spp": args.spp,
            "settle_updates": SETTLE_UPDATES,
            "cases": results,
            "kit": kit_report,
            "nvtx": nvtxranges.summary(),
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.out)
        print(f"[PROBE report] path={args.out} status={status} cases={len(results)}/{len(cases)}", flush=True)

    try:
        _run_cases(app, contract, args, cases, results, out_dir, stage_path)
    except Exception as exc:
        status = "FAILED"
        failure = f"{type(exc).__name__}: {exc}"
        write_report()
        raise
    write_report()
    shutdown(app)
    return 0


def _run_cases(app: Any, contract: dict[str, Any], args: argparse.Namespace, cases: list[dict[str, Any]], results: list[dict[str, Any]], out_dir: Path, stage_path: Path) -> None:
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux

    from programs import exposure as exposure_control

    with nvtxranges.annotate("stage_load"):
        omni.usd.get_context().open_stage(str(stage_path))
        for _ in range(int(contract.get("stage_settle_updates", 60))):
            app.update()
    from pxr import UsdShade

    stage = omni.usd.get_context().get_stage()
    sun = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Sun"))
    if not sun:
        raise RuntimeError("the probe stage has no /World/Sun distant light after open")
    materials = {
        "lambert": UsdShade.Material(stage.GetPrimAtPath("/World/Looks/CalibrationLambert")),
        "emissive": UsdShade.Material(stage.GetPrimAtPath("/World/Looks/CalibrationEmissive")),
    }
    glow_shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/CalibrationEmissive/Preview"))
    if not all(materials.values()) or not glow_shader:
        raise RuntimeError("the probe stage is missing the Lambertian or emissive calibration material after open")
    plate_binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/World/CalibrationTarget"))

    camera_path = "/World/ProbeCamera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    xformable = UsdGeom.Xformable(camera.GetPrim())
    xformable.ClearXformOpOrder()
    pose_op = xformable.AddTransformOp()

    with nvtxranges.annotate("render_product_create"):
        render_product = rep.create.render_product(camera_path, (args.width, args.height))
        hdr = rep.AnnotatorRegistry.get_annotator("HdrColor")
        depth = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        for annotator in (hdr, depth, rgb):
            annotator.attach([render_product])

    def step_once() -> None:
        rep.orchestrator.step(rt_subframes=1)

    warm_up(step_once, lambda: np.asarray(rgb.get_data()), minimum_steps=int(contract.get("warmup_steps", 2)), tag="PROBE")
    eye = Gf.Vec3d(0.0, 0.0, float(args.camera_distance_m))
    pose_op.Set(Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())

    iterations = render_iterations_for(args.spp)
    weights = np.array(LUMA_WEIGHTS)
    background_cut = float(args.camera_distance_m) * DEPTH_BACKGROUND_FACTOR

    for index, case in enumerate(cases, start=1):
        settings: ExposureSettings = case["exposure"]
        sun.GetIntensityAttr().Set(float(case["intensity"]))
        sun.GetNormalizeAttr().Set(bool(case["normalize"]))
        sun.GetAngleAttr().Set(float(case["angle_deg"]))
        plate_binding.Bind(materials[case["material"]])
        if case["material"] == "emissive":
            from pxr import Gf as _Gf
            glow_shader.GetInput("emissiveColor").Set(_Gf.Vec3f(*([float(case["emissive_nits"])] * 3)))
        exposure_control.apply(settings)
        for _ in range(SETTLE_UPDATES):
            app.update()
        with nvtxranges.annotate("rtx_render"):
            for _ in range(iterations):
                step_once()
        with nvtxranges.annotate("gpu_to_cpu"):
            hdr_frame = np.asarray(hdr.get_data()).astype(np.float64)
            depth_frame = np.asarray(depth.get_data())
        on_plate = np.isfinite(depth_frame) & (depth_frame < background_cut)
        pixels = int(on_plate.sum())
        if pixels == 0:
            raise RuntimeError(f"case {case['name']!r} found no plate pixels below {background_cut:.1f} m; the probe camera missed the plate")
        luminance = hdr_frame[..., :3] @ weights
        measured = float(luminance[on_plate].mean())
        spread = float(luminance[on_plate].std())
        np.save(out_dir / f"case_{case['name']}__HdrColor.npy", hdr_frame.astype(np.float32))
        row = {
            "name": case["name"],
            "intensity": float(case["intensity"]),
            "normalize": bool(case["normalize"]),
            "angle_deg": float(case["angle_deg"]),
            "material": case["material"],
            "emissive_nits": float(case["emissive_nits"]),
            "exposure": settings.as_dict(),
            "measured_mean": measured,
            "measured_std": spread,
            "plate_pixels": pixels,
            "hdr_max": float(hdr_frame[..., :3].max()),
        }
        results.append(row)
        print(f"[PROBE case] {index}/{len(cases)} name={case['name']} intensity={case['intensity']:,.1f} normalize={case['normalize']} angle={case['angle_deg']:.2f} op={settings.tonemap_op} t={settings.exposure_time_s:.4g} iso={settings.film_iso} f={settings.f_number:.4g} resp={settings.responsivity} measured={measured:,.4f} std={spread:.4f} px={pixels}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
