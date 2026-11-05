#!/usr/bin/env python
"""Render the level-of-detail sweep: every arm (reference first) at every camera, sample-count rung and repeat, under one declared exposure.

One Kit start serves every arm: the stage is re-opened per arm, the camera and annotators are rebuilt, and the
annotators are detached and the render product dropped before the next arm. The frames are written as arrays
(plus PNG when asked) and the report lists every frame with its timing and memory sample; the host computes the
noise floor, the fidelity delta and the working-LOD decision from those frames (dtlib.imagecompare).

Sampling model, measured on this build by the spp_response probe: each orchestrator step accumulates one
iteration of /rtx/pathtracing/spp samples until the running total reaches /rtx/pathtracing/totalSpp, after which
further steps return the identical converged frame. Each rung therefore raises totalSpp to the rung's count and
steps until the target is reached; repeats of a converged rung are byte-identical by construction, so the
reference arm also renders one anchor frame at a configured multiple of the top rung and the host takes the
noise floor from the convergence residual against that anchor whenever the repeat spread is zero.

Host fallback: if the second or a later open_stage cannot render (the first buffer after warm-up is empty or
all-zero, or the re-open raises), this program raises RuntimeError("multi-stage session unsupported; rerun with
one arm per process") after writing the report with the frames it has. The host then runs one process per arm
with the same flags and `--reference` naming the reference arm, and merges the per-arm reports frame lists;
the reference arm's calibrated exposure is passed to the other arms as `--exposure-mode fixed --exposure-time-s`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import exposure as exposure_control
from programs import nvtxranges
from programs.capture_suite import CAMERA_PRIM_PATH, EXPOSURE_MODES, PNG_WRITERS, WARMUP_STEPS, parse_float_list, save_png, validate_views, write_json_atomic
from programs.devicemem import MemoryTracker
from programs.exposure import ExposureSettings
from programs.imagestats import CLIP_LEVEL, exposure_metrics, flatten_alpha, ladder_points, luminance
from programs.kit_app import load_contract, shutdown, start, warm_up

REPORT_SCHEMA = "lod_sweep_v1"
STOP_RULES = ("all", "resolve")
MULTI_STAGE_MESSAGE = "multi-stage session unsupported; rerun with one arm per process"
# Path-traced sampling settings measured by the spp_response probe: spp is the per-iteration count, totalSpp the
# accumulation target after which frames freeze, clampSpp an upper clamp some builds apply on top of totalSpp.
SPP_SETTING = "/rtx/pathtracing/spp"
TOTAL_SPP_SETTING = "/rtx/pathtracing/totalSpp"
CLAMP_SPP_SETTING = "/rtx/pathtracing/clampSpp"


def parse_arm(text: str) -> tuple[str, Path]:
    name, separator, stage = text.partition("=")
    if not separator or not name.strip() or not stage.strip():
        raise ValueError(f"--arm expects NAME=STAGE, got {text!r}")
    if "/" in name or "__" in name:
        raise ValueError(f"arm name {name!r} must not contain '/' or '__' (it becomes a file name prefix)")
    return name.strip(), Path(stage.strip())


def frame_stem(arm: str, camera: str, spp: int, repeat: int) -> str:
    return f"{arm}__{camera}__spp{spp:05d}__r{repeat:02d}"


def background_cut_for(view: dict[str, Any], depth_background_factor: float) -> float:
    distance = math.dist(view["position"], view["look_at"])
    if distance <= 0:
        raise ValueError(f"camera {view['name']!r} has position equal to look_at; the background cut needs a camera distance")
    return depth_background_factor * distance


class ArmSession:
    """The camera, render product and annotators of one arm on the currently open stage."""

    def __init__(self, rep: Any, gf: Any, usd_geom: Any, stage: Any, camera_path: str, width: int, height: int, settings: Any, per_iteration_spp: int) -> None:
        self.rep = rep
        self.gf = gf
        self.settings = settings
        self.per_iteration_spp = per_iteration_spp
        self.camera = usd_geom.Camera.Define(stage, camera_path)
        xformable = usd_geom.Xformable(self.camera.GetPrim())
        xformable.ClearXformOpOrder()
        self.pose_op = xformable.AddTransformOp()
        up_axis = usd_geom.GetStageUpAxis(stage)
        self.stage_up = gf.Vec3d(0.0, 0.0, 1.0) if up_axis == usd_geom.Tokens.z else gf.Vec3d(0.0, 1.0, 0.0)
        self.default_focal = float(self.camera.GetFocalLengthAttr().Get())
        self.default_aperture = float(self.camera.GetHorizontalApertureAttr().Get())
        self.render_product = rep.create.render_product(camera_path, (width, height))
        self.rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
        self.rgb_annotator.attach([self.render_product])
        self.depth_annotator.attach([self.render_product])

    def step(self) -> None:
        self.rep.orchestrator.step(rt_subframes=1)

    def set_sampling(self, total_spp: int) -> None:
        """Raise the accumulation target to total_spp; the accumulator freezes once the running total reaches it."""
        self.settings.set_int(TOTAL_SPP_SETTING, int(total_spp))
        self.settings.set_int(CLAMP_SPP_SETTING, int(total_spp))

    def iterations_for(self, total_spp: int) -> int:
        return max(1, math.ceil(total_spp / self.per_iteration_spp))

    def render_to_total(self, total_spp: int) -> int:
        """Set the accumulation target and step until it is reached; returns the steps taken."""
        self.set_sampling(total_spp)
        iterations = self.iterations_for(total_spp)
        for _ in range(iterations):
            self.step()
        return iterations

    def pose(self, view: dict[str, Any]) -> None:
        eye = self.gf.Vec3d(*view["position"])
        target = self.gf.Vec3d(*view["look_at"])
        up = self.gf.Vec3d(*view["up"]) if "up" in view else self.stage_up
        self.pose_op.Set(self.gf.Matrix4d().SetLookAt(eye, target, up).GetInverse())
        self.camera.GetFocalLengthAttr().Set(float(view.get("focal_length_mm", self.default_focal)))
        self.camera.GetHorizontalApertureAttr().Set(float(view.get("horizontal_aperture_mm", self.default_aperture)))

    def rgb(self) -> np.ndarray:
        with nvtxranges.annotate("gpu_to_cpu"):
            return np.asarray(self.rgb_annotator.get_data())

    def depth(self) -> np.ndarray:
        with nvtxranges.annotate("gpu_to_cpu"):
            return np.asarray(self.depth_annotator.get_data())

    def render_rgb_depth(self, spp: int) -> tuple[np.ndarray, np.ndarray]:
        self.render_to_total(spp)
        return self.rgb(), self.depth()

    def close(self) -> bool:
        """Detach the annotators and drop the render product so the next arm starts clean; False when the product has no destroy."""
        self.rgb_annotator.detach(self.render_product)
        self.depth_annotator.detach(self.render_product)
        destroy = getattr(self.render_product, "destroy", None)
        if destroy is None:
            print(f"[SWEEP note] render product {self.render_product!r} has no destroy(); left for Kit to reclaim", flush=True)
            return False
        destroy()
        return True


def pairwise_luma_mad(frames: list[np.ndarray]) -> float | None:
    """Mean absolute luma difference over every repeat pair; the in-container estimate the resolve stop rule reads."""
    if len(frames) < 2:
        return None
    lumas = [luminance(frame) for frame in frames]
    total = 0.0
    pairs = 0
    for i in range(len(lumas)):
        for j in range(i + 1, len(lumas)):
            total += float(np.abs(lumas[i] - lumas[j]).mean())
            pairs += 1
    return total / pairs


def sweep(
    arms: list[tuple[str, Path]],
    *,
    reference: str,
    cameras: list[dict[str, Any]],
    repeats: int,
    spp_ladder: list[int],
    floor_anchor_factor: int,
    width: int,
    height: int,
    denoiser: bool,
    contract: dict[str, Any],
    out_dir: Path,
    report_path: Path,
    fidelity_threshold: float,
    detect_ratio: float,
    stop_rule: str,
    exposure_mode: str,
    base_exposure: ExposureSettings,
    ladder: tuple[float, float, float],
    ladder_spp: int,
    band: tuple[float, float],
    target_median: float,
    clipped_max: float,
    subject_min_fraction: float,
    depth_background_factor: float,
    probe_enabled: bool,
    probe_stops: float,
    settle_steps: int,
    png_writer: str,
    memory_probe: str,
    fail_on_saturated: bool,
    saturated_fraction: float,
    camera_path: str = CAMERA_PRIM_PATH,
    warmup_steps: int = WARMUP_STEPS,
) -> dict[str, Any]:
    """Render every arm x camera x rung x repeat and write the lod_sweep_v1 report before Kit closes."""
    started = time.perf_counter()
    arm_names = [name for name, _ in arms]
    if len(set(arm_names)) != len(arm_names):
        raise ValueError(f"arm names repeat: {arm_names}")
    if reference not in arm_names:
        raise ValueError(f"reference arm {reference!r} is not one of {arm_names}")
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    if not spp_ladder or any(s <= 0 for s in spp_ladder) or sorted(spp_ladder) != spp_ladder:
        raise ValueError(f"spp ladder must be positive and ascending, got {spp_ladder}")
    if floor_anchor_factor != 0 and floor_anchor_factor < 2:
        raise ValueError(f"floor anchor factor must be 0 (no anchor) or at least 2x the top rung, got {floor_anchor_factor}")
    floor_anchor_spp = spp_ladder[-1] * floor_anchor_factor if floor_anchor_factor else None
    if exposure_mode == "stage":
        raise ValueError("lod_sweep calibrates on the reference arm; exposure mode must be fixed or ladder")
    if stop_rule not in STOP_RULES:
        raise ValueError(f"stop rule must be one of {STOP_RULES}, got {stop_rule!r}")
    declared = contract.get("launch", {}).get("denoiser")
    if declared is None or bool(declared) != denoiser:
        raise ValueError(f"--denoiser {'on' if denoiser else 'off'} disagrees with the contract launch.denoiser={declared!r}; the contract is what Kit starts with")
    for _, stage in arms:
        if not stage.is_file():
            raise FileNotFoundError(f"arm stage absent: {stage}")
    ordered_arms = [(reference, dict(arms)[reference]), *[(n, p) for n, p in arms if n != reference]]

    app, kit_report = start(contract, tag="lod_sweep", require_extra=("omni.replicator.core",))
    import carb.settings

    settings = carb.settings.get_settings()
    per_iteration = int(kit_report["samples_per_iteration"])
    if per_iteration <= 0:
        raise RuntimeError(f"kit startup reported samples_per_iteration={per_iteration}; the rung step counts cannot be derived")
    image_module = None
    if png_writer == "container":
        try:
            from PIL import Image as image_module
        except ImportError as exc:
            raise RuntimeError(f"PIL is not importable in this container ({exc}); rerun with --png host") from exc
    tracker = MemoryTracker(memory_probe)
    memory_baseline = tracker.baseline()
    print(f"[SWEEP memory] source={memory_baseline['source']} measured={memory_baseline['measured']} device_used_mib={memory_baseline['device_used_mib']} error={memory_baseline['error']}", flush=True)

    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, UsdGeom

    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[dict[str, Any]] = []
    kit_sessions: list[dict[str, Any]] = []
    base = base_exposure
    ladder_result: dict[str, Any] | None = None
    probe_result: dict[str, Any] | None = None
    resolved_rung: int | None = None
    status = "MEASURED"
    failure: str | None = None
    calibration_camera = cameras[0]

    def write_report() -> dict[str, Any]:
        payload = {
            "schema": REPORT_SCHEMA,
            "status": status,
            "failure": failure,
            "arms": [{"name": name, "stage": str(path)} for name, path in ordered_arms],
            "reference": reference,
            "cameras": cameras,
            "repeats": repeats,
            "spp_ladder": spp_ladder,
            "floor_anchor_factor": floor_anchor_factor,
            "floor_anchor_spp": floor_anchor_spp,
            "samples_per_iteration": per_iteration,
            "denoiser": denoiser,
            "exposure": {"mode": exposure_mode, "base": base.as_dict(), "ladder": ladder_result, "probe": probe_result, "calibration_camera": calibration_camera["name"], "settle_steps": settle_steps},
            "resolution": {"width": width, "height": height},
            "fidelity_threshold": fidelity_threshold,
            "detect_ratio": detect_ratio,
            "stop_rule": stop_rule,
            "resolved_rung": resolved_rung,
            "frames": frames,
            "memory_peak": tracker.peak(),
            "memory_probe": memory_probe,
            "png_writer": png_writer,
            "camera_prim": camera_path,
            "kit": kit_report,
            "kit_sessions": kit_sessions,
            "nvtx": nvtxranges.summary(),
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
        write_json_atomic(report_path, payload)
        print(f"[SWEEP report] path={report_path} status={status} frames={len(frames)} elapsed_s={payload['elapsed_s']:,.1f}", flush=True)
        return payload

    rungs_to_render = list(spp_ladder)
    resolve_residuals: dict[int, float] = {}
    try:
        for arm_index, (arm, stage_path) in enumerate(ordered_arms):
            session: dict[str, Any] = {"arm": arm, "stage": str(stage_path), "index": arm_index}
            open_started = time.perf_counter()
            try:
                with nvtxranges.annotate("stage_load"):
                    omni.usd.get_context().open_stage(str(stage_path))
                    for _ in range(int(contract.get("stage_settle_updates", 60))):
                        app.update()
                stage = omni.usd.get_context().get_stage()
                conflicts = exposure_control.check_stage_render_settings(stage)
                if conflicts:
                    raise RuntimeError(f"arm {arm!r} stage authors conflicting render settings: {', '.join(conflicts)}")
                with nvtxranges.annotate("render_product_create"):
                    arm_session = ArmSession(rep, Gf, UsdGeom, stage, camera_path, width, height, settings, per_iteration)
                held = exposure_control.apply(base)
                # Warm up before any pose: the colour pass wakes on the first camera transform change after the render product exists.
                session["warmup"] = warm_up(arm_session.step, arm_session.rgb, minimum_steps=warmup_steps, tag=f"SWEEP {arm}")
            except Exception as exc:
                if arm_index > 0:
                    session["error"] = f"{type(exc).__name__}: {exc}"
                    kit_sessions.append(session)
                    raise RuntimeError(f"{MULTI_STAGE_MESSAGE} (arm {arm!r}: {type(exc).__name__}: {exc})") from exc
                raise
            session["open_s"] = round(time.perf_counter() - open_started, 3)
            session["histogram_enabled"] = held.get(exposure_control.HISTOGRAM_ENABLED_PATH)
            kit_sessions.append(session)
            print(f"[SWEEP arm] index={arm_index + 1}/{len(ordered_arms)} arm={arm} stage={stage_path.name} open_s={session['open_s']:,.1f} exposure_time_s={base.exposure_time_s:.4g}", flush=True)

            if arm == reference:
                if exposure_mode == "ladder":
                    arm_session.pose(calibration_camera)
                    ladder_result = exposure_control.run_ladder(
                        arm_session.render_rgb_depth,
                        ladder_points(ladder[0], ladder[1], ladder[2]),
                        band,
                        target_median,
                        clipped_max,
                        subject_min_fraction,
                        background_cut_for(calibration_camera, depth_background_factor),
                        ladder_spp,
                        settle_steps,
                        arm_session.step,
                    )
                    ladder_result["camera"] = calibration_camera["name"]
                    if not ladder_result["reached_band"]:
                        raise RuntimeError(f"exposure ladder on the reference arm never reached the band {list(band)}: {ladder_result['reason']}")
                    base = base.with_time(float(ladder_result["chosen"]["exposure_time_s"]))
                    exposure_control.apply(base)
                if probe_enabled:
                    arm_session.pose(calibration_camera)
                    exposure_control.apply(base)
                    probe_result = exposure_control.probe(arm_session.render_rgb_depth, probe_stops, total_spp=ladder_spp, background_cut_m=background_cut_for(calibration_camera, depth_background_factor), settle_steps=settle_steps, step_fn=arm_session.step)
                    probe_result["camera"] = calibration_camera["name"]
                    if probe_result["inconclusive"] or not probe_result["responded"]:
                        raise RuntimeError(f"exposure probe on the reference arm {'is inconclusive' if probe_result['inconclusive'] else 'did not respond'}: medians {probe_result['median_a']:.4f} -> {probe_result['median_b']:.4f} at t {probe_result['t_a']:.4g} -> {probe_result['t_b']:.4g}")

            for camera_view in cameras:
                # The first rung's accumulation target is set before the pose so the settle steps count toward it;
                # the pose change is what resets the path-tracing accumulator for this camera.
                arm_session.set_sampling(rungs_to_render[0])
                arm_session.pose(camera_view)
                readback = exposure_control.apply(base)
                for _ in range(settle_steps):
                    arm_session.step()
                background_cut_m = background_cut_for(camera_view, depth_background_factor)
                rung_plan: list[tuple[int, str, int]] = [(spp, "rung", repeats) for spp in rungs_to_render]
                if arm == reference and floor_anchor_spp is not None:
                    rung_plan.append((floor_anchor_spp, "anchor", 1))
                resolve_lumas: dict[int, np.ndarray] = {}
                for spp, role, repeat_count in rung_plan:
                    repeat_frames: list[np.ndarray] = []
                    for repeat in range(repeat_count):
                        render_started = time.perf_counter()
                        with nvtxranges.annotate("rtx_render"):
                            iterations = arm_session.render_to_total(spp)
                        render_s = time.perf_counter() - render_started
                        rgb = arm_session.rgb()
                        stem = frame_stem(arm, camera_view["name"], spp, repeat)
                        if rgb.size == 0:
                            raise RuntimeError(f"frame {stem}: rgb buffer is empty")
                        if not rgb.any():
                            raise RuntimeError(f"frame {stem}: rgb buffer is all zero, the frame was not rendered")
                        clipped = float((luminance(rgb) >= CLIP_LEVEL).mean())
                        if fail_on_saturated and clipped >= saturated_fraction:
                            raise RuntimeError(f"frame {stem}: {clipped:.4f} of the frame is clipped at exposure_time_s={base.exposure_time_s:.4g}")
                        rgb_path = out_dir / f"{stem}__rgb.npy"
                        with nvtxranges.annotate("encode"):
                            np.save(rgb_path, rgb)
                        entry: dict[str, Any] = {
                            "arm": arm,
                            "camera": camera_view["name"],
                            "spp": spp,
                            "role": role,
                            "repeat": repeat,
                            "rgb": rgb_path.name,
                            "png": None,
                            "depth": None,
                            "render_s": render_s,
                            "iterations": iterations,
                            "clipped_fraction": clipped,
                            "shape": list(rgb.shape),
                            "dtype": str(rgb.dtype),
                        }
                        if image_module is not None:
                            with nvtxranges.annotate("encode"):
                                entry["png"] = save_png(image_module, out_dir / f"{stem}__rgb.png", flatten_alpha(rgb)).name
                        elif png_writer == "host":
                            entry["png"] = f"{stem}__rgb.png"
                        if repeat == 0:
                            depth = arm_session.depth()
                            if depth.size == 0:
                                raise RuntimeError(f"frame {stem}: depth buffer is empty")
                            depth_path = out_dir / f"{stem}__distance_to_camera.npy"
                            with nvtxranges.annotate("encode"):
                                np.save(depth_path, depth)
                            entry["depth"] = depth_path.name
                            entry["rgb_stats"] = {**exposure_metrics(rgb, depth, background_cut_m), "background_cut_m": background_cut_m}
                        entry["device_memory"] = tracker.sample(stem)
                        entry["exposure_readback_matches"] = exposure_control.readback_matches(base, readback)
                        frames.append(entry)
                        repeat_frames.append(rgb)
                        print(f"[SWEEP step] arm={arm} camera={camera_view['name']} spp={spp} role={role} repeat={repeat + 1}/{repeat_count} render_s={render_s:,.3f} clipped={clipped:.3f} frames={len(frames)} device_used_mib={entry['device_memory']['device_used_mib']}", flush=True)
                    spread = pairwise_luma_mad(repeat_frames)
                    for entry in frames[-repeat_count:]:
                        entry["repeat_spread_frame_luma"] = spread
                    if arm == reference and stop_rule == "resolve":
                        resolve_lumas[spp] = luminance(repeat_frames[0])
                # The deterministic accumulator makes repeats identical, so the in-container resolve signal is the
                # residual of each rung against the most converged frame of this camera (the anchor when rendered).
                if arm == reference and stop_rule == "resolve" and resolve_lumas:
                    target_spp = floor_anchor_spp if floor_anchor_spp is not None else max(resolve_lumas)
                    target_luma = resolve_lumas[target_spp]
                    for spp, rung_luma in resolve_lumas.items():
                        if spp == target_spp:
                            continue
                        residual = float(np.abs(rung_luma - target_luma).mean())
                        resolve_residuals[spp] = max(resolve_residuals.get(spp, 0.0), residual)

            if arm == reference and stop_rule == "resolve":
                per_rung: dict[int, float] = {}
                for spp in rungs_to_render:
                    spreads = [f["repeat_spread_frame_luma"] for f in frames if f["arm"] == reference and f["spp"] == spp and f["repeat"] == 0 and f.get("repeat_spread_frame_luma") is not None]
                    positive = [s for s in spreads if s > 0]
                    if positive:
                        per_rung[spp] = max(positive)
                    elif resolve_residuals.get(spp, 0.0) > 0:
                        per_rung[spp] = resolve_residuals[spp]
                resolving = [spp for spp, floor in per_rung.items() if floor * detect_ratio <= fidelity_threshold]
                if resolving:
                    resolved_rung = min(resolving)
                    rungs_to_render = [spp for spp in spp_ladder if spp <= resolved_rung]
                    print(f"[SWEEP resolve] resolved_rung={resolved_rung} candidate_rungs={rungs_to_render} per_rung_floor={per_rung}", flush=True)
                else:
                    print(f"[SWEEP resolve] resolved_rung=None reason=no rung where floor x {detect_ratio} <= {fidelity_threshold} per_rung_floor={per_rung}; every rung is rendered", flush=True)

            session["render_product_destroyed"] = arm_session.close()
            print(f"[SWEEP arm done] arm={arm} frames_total={len(frames)} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    except Exception as exc:
        status = "FAILED"
        failure = f"{type(exc).__name__}: {exc}"
        write_report()
        raise

    result = write_report()
    shutdown(app)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", action="append", required=True, help="NAME=STAGE, repeatable; the first is the reference unless --reference names one")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--cameras", type=Path, required=True, help="views JSON v2")
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--spp-ladder", default="64,256,1024")
    parser.add_argument("--floor-anchor-factor", type=int, default=4, help="reference renders one anchor frame at this multiple of the top rung for the convergence-residual noise floor; 0 disables the anchor")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--denoiser", choices=("on", "off"), required=True, help="must match the contract launch.denoiser")
    parser.add_argument("--fidelity-threshold", type=float, required=True)
    parser.add_argument("--detect-ratio", type=float, required=True)
    parser.add_argument("--stop-rule", choices=STOP_RULES, default="all")
    parser.add_argument("--exposure-mode", choices=[m for m in EXPOSURE_MODES if m != "stage"], default="fixed")
    parser.add_argument("--exposure-time-s", type=float, default=exposure_control.RTX_DEFAULT_EXPOSURE_TIME_S)
    parser.add_argument("--tonemap-op", type=int, default=1)
    parser.add_argument("--film-iso", type=float, default=100.0)
    parser.add_argument("--f-number", type=float, default=5.0)
    parser.add_argument("--responsivity", type=float, default=1.0)
    parser.add_argument("--srgb-to-gamma", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exposure-ladder", default="2.0,2e-9,1")
    parser.add_argument("--exposure-ladder-spp", type=int, default=32)
    parser.add_argument("--exposure-band", default="0.05,0.90")
    parser.add_argument("--exposure-target-median", type=float, default=0.2121)
    parser.add_argument("--exposure-clipped-max", type=float, default=0.25)
    parser.add_argument("--exposure-subject-min-fraction", type=float, default=0.02)
    parser.add_argument("--exposure-depth-background-factor", type=float, default=3.0)
    parser.add_argument("--exposure-probe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exposure-probe-stops", type=float, default=2.0)
    parser.add_argument("--exposure-settle-steps", type=int, default=1)
    parser.add_argument("--png", choices=PNG_WRITERS, default="container")
    parser.add_argument("--memory-probe", choices=("auto", "pynvml", "nvidia-smi", "none"), default="auto")
    parser.add_argument("--fail-on-saturated", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--saturated-fraction", type=float, default=0.99)
    parser.add_argument("--camera-path", default=CAMERA_PRIM_PATH)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=None)
    args = parser.parse_args(argv)

    arms = [parse_arm(text) for text in args.arm]
    reference = args.reference if args.reference is not None else arms[0][0]
    cameras = validate_views(json.loads(args.cameras.read_text(encoding="utf-8")))
    spp_ladder = [int(p) for p in parse_float_list(args.spp_ladder, "--spp-ladder", len([p for p in args.spp_ladder.split(",") if p.strip()]))]
    ladder = parse_float_list(args.exposure_ladder, "--exposure-ladder", 3)
    band = parse_float_list(args.exposure_band, "--exposure-band", 2)
    base_exposure = ExposureSettings(
        tonemap_op=args.tonemap_op,
        film_iso=args.film_iso,
        f_number=args.f_number,
        responsivity=args.responsivity,
        srgb_to_gamma=args.srgb_to_gamma,
        exposure_time_s=args.exposure_time_s,
    )
    print(
        f"[SWEEP start] arms={len(arms)} reference={reference} cameras={len(cameras)} repeats={args.repeats} spp_ladder={spp_ladder} floor_anchor_factor={args.floor_anchor_factor} px={args.width}x{args.height} denoiser={args.denoiser} exposure_mode={args.exposure_mode} stop_rule={args.stop_rule} threshold={args.fidelity_threshold} detect_ratio={args.detect_ratio}",
        flush=True,
    )
    result = sweep(
        arms,
        reference=reference,
        cameras=cameras,
        repeats=args.repeats,
        spp_ladder=spp_ladder,
        floor_anchor_factor=args.floor_anchor_factor,
        width=args.width,
        height=args.height,
        denoiser=args.denoiser == "on",
        contract=load_contract(args.contract),
        out_dir=args.out_dir,
        report_path=args.report,
        fidelity_threshold=args.fidelity_threshold,
        detect_ratio=args.detect_ratio,
        stop_rule=args.stop_rule,
        exposure_mode=args.exposure_mode,
        base_exposure=base_exposure,
        ladder=(ladder[0], ladder[1], ladder[2]),
        ladder_spp=args.exposure_ladder_spp,
        band=(band[0], band[1]),
        target_median=args.exposure_target_median,
        clipped_max=args.exposure_clipped_max,
        subject_min_fraction=args.exposure_subject_min_fraction,
        depth_background_factor=args.exposure_depth_background_factor,
        probe_enabled=args.exposure_probe,
        probe_stops=args.exposure_probe_stops,
        settle_steps=args.exposure_settle_steps,
        png_writer=args.png,
        memory_probe=args.memory_probe,
        fail_on_saturated=args.fail_on_saturated,
        saturated_fraction=args.saturated_fraction,
        camera_path=args.camera_path,
        warmup_steps=args.warmup_steps,
    )
    peak = result["memory_peak"]
    print(f"[SWEEP done] status={result['status']} frames={len(result['frames'])} arms={len(arms)} resolved_rung={result['resolved_rung']} exposure_time_s={result['exposure']['base']['exposure_time_s']:.4g} peak_device_used_mib={peak.get('peak_device_used_mib')} memory_measured={peak.get('measured')} report={args.report} elapsed_s={result['elapsed_s']:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
