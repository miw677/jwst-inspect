#!/usr/bin/env python
"""Measure how the RTX path tracer maps spp, totalSpp, clampSpp and frameRngSeed into rendered sample counts and noise.

The LOD fidelity gate needs frames whose Monte Carlo noise scales with the requested sample total and repeats that are
statistically independent; chain job 3493 produced byte-identical frames across rungs and repeats instead, and a first
sweep showed raising totalSpp alone changes nothing. This probe renders one deliberately noisy scene under the plain
route the gates used and under the orchestrator's captureMotionBlur accumulation route, recording per case the settings
readback, render wall-clock, buffer hash, luma statistics and the deviation from a high-subframe ground truth, which
together say whether subframe accumulation works, whether noise falls with the subframe count, and whether repeats
decorrelate on their own or under the RNG seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import nvtxranges
from programs.kit_app import load_contract, shutdown, start, warm_up

REPORT_SCHEMA = "spp_response_v3"
# Rec.709 luma weights, the same constants dtlib.spectral uses elsewhere.
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
SPP_PATH = "/rtx/pathtracing/spp"
TOTAL_SPP_PATH = "/rtx/pathtracing/totalSpp"
CLAMP_SPP_PATH = "/rtx/pathtracing/clampSpp"
SEED_PATH = "/rtx-transient/frameRngSeed"
MB_PATH = "/omni/replicator/captureMotionBlur"
MB_SUBSAMPLES_PATH = "/omni/replicator/pathTracedMotionBlurSubSamples"
RESET_FLAG_PATH = "/rtx-transient/resetPtAccumOnlyWhenExternalFrameCounterChanges"


def build_cases(base_spp: int, accum_factor: int, high_factor: int, gt_factor: int) -> list[dict[str, Any]]:
    """Two accumulation routes in dependency order: plain progressive totalSpp raises first, then the captureMotionBlur reset-per-capture route, ground truth last so its converged buffer cannot leak into later captures."""
    mid_factor = max(2, accum_factor // 2)

    def case(name: str, *, total_factor: int, seed: int | None = None, motion_blur: bool = False) -> dict[str, Any]:
        total = base_spp * total_factor
        return {
            "name": name,
            "spp": base_spp,
            "total_spp": total,
            "clamp_spp": total,
            "seed": seed,
            "motion_blur": motion_blur,
            "sub_samples": total_factor if motion_blur else 0,
        }

    return [
        # plain progressive route: ascending totalSpp targets, accumulation freezes at each target
        case("prog_1x", total_factor=1),
        case("prog_mid", total_factor=mid_factor),
        case("prog_accum", total_factor=accum_factor),
        case("prog_accum_repeat", total_factor=accum_factor),
        case("prog_seed_7", total_factor=accum_factor, seed=7),
        # captureMotionBlur route: external frame counter resets accumulation per capture
        case("mb_1x_a", total_factor=1, motion_blur=True),
        case("mb_1x_b", total_factor=1, motion_blur=True),
        case("mb_accum_a", total_factor=accum_factor, motion_blur=True),
        case("mb_accum_b", total_factor=accum_factor, motion_blur=True),
        case("mb_high", total_factor=high_factor, motion_blur=True),
        case("mb_seed_1", total_factor=accum_factor, seed=1, motion_blur=True),
        case("mb_seed_2", total_factor=accum_factor, seed=2, motion_blur=True),
        case("mb_seed_1_again", total_factor=accum_factor, seed=1, motion_blur=True),
        case("ground_truth", total_factor=gt_factor, motion_blur=True),
    ]


def author_stage(path: Path, *, plate_size_m: float, sun_intensity: float, sun_angle_deg: float) -> None:
    """Author a Lambertian plate, a glossy sphere and a shadow-casting cube under a tilted soft distant light."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    half = plate_size_m / 2
    plate = UsdGeom.Mesh.Define(stage, "/World/Plate")
    plate.CreatePointsAttr([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)])
    plate.CreateFaceVertexCountsAttr([4])
    plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plate.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    plate.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    plate.CreateExtentAttr([(-half, -half, 0.0), (half, half, 0.0)])

    def preview_material(name: str, *, diffuse: float, roughness: float, metallic: float) -> UsdShade.Material:
        material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Preview")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*([diffuse] * 3)))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(preview_material("PlateLambert", diffuse=0.35, roughness=1.0, metallic=0.0))

    sphere = UsdGeom.Sphere.Define(stage, "/World/GlossySphere")
    sphere.CreateRadiusAttr(0.5)
    UsdGeom.XformCommonAPI(sphere.GetPrim()).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.5))
    UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(preview_material("SphereGlossy", diffuse=0.8, roughness=0.15, metallic=1.0))

    cube = UsdGeom.Cube.Define(stage, "/World/ShadowCube")
    cube.CreateSizeAttr(0.6)
    UsdGeom.XformCommonAPI(cube.GetPrim()).SetTranslate(Gf.Vec3d(1.2, 0.0, 0.3))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(preview_material("CubeLambert", diffuse=0.6, roughness=1.0, metallic=0.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateAngleAttr().Set(float(sun_angle_deg))
    sun.CreateIntensityAttr().Set(float(sun_intensity))
    sun.CreateNormalizeAttr().Set(True)
    sun.CreateColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    sun.CreateEnableColorTemperatureAttr().Set(False)
    # tilt the sun off the vertical so the cube casts a long soft shadow across the plate
    UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(35.0, 0.0, 20.0))
    stage.GetRootLayer().Save()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=None, help="Kit application contract; defaults to DT_KIT_CONTRACT")
    parser.add_argument("--out", type=Path, required=True, help="report JSON path; buffers land next to it")
    parser.add_argument("--base-spp", type=int, default=None, help="per-iteration sample count; defaults to the contract's samples_per_pixel_per_frame")
    parser.add_argument("--accum-factor", type=int, default=8, help="subframe multiple the accumulation cases request")
    parser.add_argument("--high-factor", type=int, default=32, help="subframe multiple for the near-converged control case")
    parser.add_argument("--gt-factor", type=int, default=64, help="subframe multiple the ground-truth render requests")
    parser.add_argument("--plate-size-m", type=float, default=10.0)
    parser.add_argument("--sun-intensity", type=float, default=1000.0, help="normalized DistantLight intensity")
    parser.add_argument("--sun-angle-deg", type=float, default=8.0, help="large source angle keeps the shadow penumbra noisy")
    parser.add_argument("--camera-distance-m", type=float, default=4.5)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    args = parser.parse_args()

    started = time.perf_counter()
    contract = load_contract(args.contract)
    base_spp = int(contract.get("samples_per_pixel_per_frame", 128)) if args.base_spp is None else int(args.base_spp)
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = build_cases(base_spp, int(args.accum_factor), int(args.high_factor), int(args.gt_factor))
    print(f"[PROBE start] cases={len(cases)} base_spp={base_spp} accum_factor={args.accum_factor} gt_factor={args.gt_factor} px={args.width}x{args.height} denoiser={contract.get('denoiser')}", flush=True)

    app, kit_report = start(contract, tag="spp_response", require_extra=("omni.replicator.core",))
    stage_path = out_dir / "probe_stage.usda"
    author_stage(stage_path, plate_size_m=args.plate_size_m, sun_intensity=args.sun_intensity, sun_angle_deg=args.sun_angle_deg)
    print(f"[PROBE stage] authored={stage_path} plate_m={args.plate_size_m} sun_angle_deg={args.sun_angle_deg}", flush=True)
    results: list[dict[str, Any]] = []
    ground_truth: dict[str, Any] = {}
    status = "MEASURED"
    failure: str | None = None

    def write_report() -> None:
        payload = {
            "schema": REPORT_SCHEMA,
            "status": status,
            "failure": failure,
            "stage": str(stage_path),
            "base_spp": base_spp,
            "accum_factor": int(args.accum_factor),
            "high_factor": int(args.high_factor),
            "gt_factor": int(args.gt_factor),
            "width": args.width,
            "height": args.height,
            "ground_truth": ground_truth,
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
        _run_cases(app, contract, args, base_spp, cases, results, ground_truth, out_dir, stage_path)
    except Exception as exc:
        status = "FAILED"
        failure = f"{type(exc).__name__}: {exc}"
        write_report()
        raise
    write_report()
    shutdown(app)
    return 0


def _run_cases(app: Any, contract: dict[str, Any], args: argparse.Namespace, base_spp: int, cases: list[dict[str, Any]], results: list[dict[str, Any]], ground_truth: dict[str, Any], out_dir: Path, stage_path: Path) -> None:
    import carb
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, UsdGeom

    settings = carb.settings.get_settings()

    with nvtxranges.annotate("stage_load"):
        omni.usd.get_context().open_stage(str(stage_path))
        for _ in range(int(contract.get("stage_settle_updates", 60))):
            app.update()

    stage = omni.usd.get_context().get_stage()
    camera_path = "/World/ProbeCamera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    xformable = UsdGeom.Xformable(camera.GetPrim())
    xformable.ClearXformOpOrder()
    pose_op = xformable.AddTransformOp()
    eye = Gf.Vec3d(float(args.camera_distance_m) * 0.7, -float(args.camera_distance_m) * 0.7, float(args.camera_distance_m) * 0.45)
    pose_op.Set(Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0.0, 0.0, 0.4), Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse())

    with nvtxranges.annotate("render_product_create"):
        render_product = rep.create.render_product(camera_path, (args.width, args.height))
        hdr = rep.AnnotatorRegistry.get_annotator("HdrColor")
        hdr.attach([render_product])

    def step_once() -> None:
        rep.orchestrator.step(rt_subframes=1)

    warm_up(step_once, lambda: np.asarray(hdr.get_data()), minimum_steps=int(contract.get("warmup_steps", 2)), tag="PROBE")
    weights = np.array(LUMA_WEIGHTS)

    def apply_sampling(case: dict[str, Any]) -> None:
        settings.set_int(SPP_PATH, int(case["spp"]))
        settings.set_int(TOTAL_SPP_PATH, int(case["total_spp"]))
        settings.set_int(CLAMP_SPP_PATH, int(case["clamp_spp"]))
        settings.set_bool(MB_PATH, bool(case["motion_blur"]))
        settings.set_int(MB_SUBSAMPLES_PATH, int(case["sub_samples"]))
        if case["seed"] is not None:
            settings.set_int(SEED_PATH, int(case["seed"]))

    def readback() -> dict[str, Any]:
        return {
            "spp": settings.get(SPP_PATH),
            "total_spp": settings.get(TOTAL_SPP_PATH),
            "clamp_spp": settings.get(CLAMP_SPP_PATH),
            "seed": settings.get(SEED_PATH),
            "capture_motion_blur": settings.get(MB_PATH),
            "sub_samples": settings.get(MB_SUBSAMPLES_PATH),
            "reset_flag": settings.get(RESET_FLAG_PATH),
        }

    frames: dict[str, np.ndarray] = {}
    for index, case in enumerate(cases, start=1):
        apply_sampling(case)
        before = readback()
        render_started = time.perf_counter()
        with nvtxranges.annotate("rtx_render"):
            step_once()
        render_s = time.perf_counter() - render_started
        with nvtxranges.annotate("gpu_to_cpu"):
            frame = np.asarray(hdr.get_data()).astype(np.float32)
        luma = frame[..., :3].astype(np.float64) @ weights
        row = {
            "name": case["name"],
            "requested": {key: case[key] for key in ("spp", "total_spp", "clamp_spp", "seed", "motion_blur", "sub_samples")},
            "settings_before": before,
            "settings_after": readback(),
            "render_s": round(render_s, 4),
            "sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
            "mean_luma": float(luma.mean()),
            "std_luma": float(luma.std()),
        }
        frames[case["name"]] = frame
        np.save(out_dir / f"case_{case['name']}__HdrColor.npy", frame)
        results.append(row)
        print(f"[PROBE case] {index}/{len(cases)} name={case['name']} total={case['total_spp']} mb={case['motion_blur']} sub={case['sub_samples']} seed={case['seed']} render_s={row['render_s']} mean_luma={row['mean_luma']:.5f} sha={row['sha256'][:12]}", flush=True)

    # ground truth renders last so its converged buffer cannot alias earlier captures; compare everything afterwards
    gt_luma = frames["ground_truth"][..., :3].astype(np.float64) @ weights
    for row in results:
        luma = frames[row["name"]][..., :3].astype(np.float64) @ weights
        row["mad_vs_gt"] = float(np.abs(luma - gt_luma).mean())
        print(f"[PROBE mad] name={row['name']} mad_gt={row['mad_vs_gt']:.6f}", flush=True)
    ground_truth.update({key: results[-1][key] for key in ("render_s", "sha256", "mean_luma", "std_luma", "settings_after")})


if __name__ == "__main__":
    sys.exit(main())
