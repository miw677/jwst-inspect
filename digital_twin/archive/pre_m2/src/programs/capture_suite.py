#!/usr/bin/env python
"""Capture the labelled annotator set for a stage through Replicator at a declared, read-back exposure, and write a sidecar per view.

The annotator set is the Benchmark team's published interface: RGB, depth, world-space normals, semantic and instance
segmentation with their id-to-label maps, plus the camera intrinsics and extrinsics each frame was taken with. Exposure is fixed,
bracketed on the subject (ladder) or read from the stage, applied on both carb branches, read back into every
sidecar and probed for response. Every buffer is checked for emptiness, an unrendered all-zero frame, whole-frame
saturation and, for the semantic buffer, the class count and unlabelled share the caller requires.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import exposure as exposure_control
from programs import nvtxranges
from programs.devicemem import MemoryTracker
from programs.exposure import ExposureSettings
from programs.imagestats import CLIP_LEVEL, encode_ids_png, encode_normals_png, exposure_metrics, flatten_alpha, ladder_points, luminance, semantic_summary
from programs.kit_app import load_contract, render_iterations_for, shutdown, start, warm_up

SIDECAR_SCHEMA = "capture_sidecar_v2"
REPORT_SCHEMA = "capture_report_v2"
LABELS_SCHEMA = "capture_labels_v1"
DEFAULT_ANNOTATORS = ("rgb", "distance_to_camera", "normals", "semantic_segmentation", "instance_segmentation")
SELECTABLE_ANNOTATORS = (*DEFAULT_ANNOTATORS, "instance_id_segmentation", "bounding_box_2d_tight", "HdrColor")
SEGMENTATION_ANNOTATORS = ("semantic_segmentation", "instance_segmentation", "instance_id_segmentation")
# The first orchestrator step after a stage opens returns a buffer that is allocated but not yet rendered, so it
# reads as a full-size frame of zeros. These steps are taken and discarded before anything is recorded.
WARMUP_STEPS = int(os.environ.get("DT_KIT_WARMUP_STEPS", "2"))
# Intrinsics and extrinsics come from the renderer itself rather than from what the caller believes it asked for.
CAMERA_PARAMS_ANNOTATOR = "camera_params"
CAMERA_PRIM_PATH = "/World/CaptureCamera"
VIEW_KEYS_REQUIRED = ("name", "position", "look_at")
VIEW_KEYS_OPTIONAL = ("up", "exposure_time_s", "ev", "focal_length_mm", "horizontal_aperture_mm", "tag", "variant")
EXPOSURE_MODES = ("fixed", "ladder", "stage")
EXPOSURE_SCOPES = ("set", "view")
PNG_WRITERS = ("container", "host", "none")
INTRINSICS_CROSSCHECK_TOLERANCE = float(os.environ.get("DT_INTRINSICS_CROSSCHECK_TOLERANCE", "1e-3"))


class ViewsError(ValueError):
    """Raised when the views JSON does not match the v2 shape."""


def jsonable(value: Any) -> Any:
    """Reduce renderer output (arrays, bytes, numpy scalars, nested containers) to JSON-safe values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    return value


def _triple(value: Any, field: str, name: str) -> list[float]:
    try:
        parts = [float(c) for c in value]
    except (TypeError, ValueError) as exc:
        raise ViewsError(f"view {name!r}: {field} must be three numbers, got {value!r}") from exc
    if len(parts) != 3 or not all(math.isfinite(p) for p in parts):
        raise ViewsError(f"view {name!r}: {field} must be three finite numbers, got {value!r}")
    return parts


def validate_views(raw: Any) -> list[dict[str, Any]]:
    """Validate the views JSON v2 and return normalised view dicts; unknown keys, duplicates and bad values fail."""
    if not isinstance(raw, list) or not raw:
        raise ViewsError("views JSON must be a non-empty list of view objects")
    allowed = set(VIEW_KEYS_REQUIRED) | set(VIEW_KEYS_OPTIONAL)
    seen: set[str] = set()
    views: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ViewsError(f"view {index} is not an object")
        name = item.get("name")
        if not isinstance(name, str) or not name or "/" in name or name != name.strip():
            raise ViewsError(f"view {index}: name must be a non-empty string without slashes, got {name!r}")
        unknown = sorted(set(item) - allowed)
        if unknown:
            raise ViewsError(f"view {name!r}: unknown keys {unknown}; allowed {sorted(allowed)}")
        missing = [key for key in VIEW_KEYS_REQUIRED if key not in item]
        if missing:
            raise ViewsError(f"view {name!r}: missing keys {missing}")
        if name in seen:
            raise ViewsError(f"duplicate view name {name!r}")
        seen.add(name)
        if "exposure_time_s" in item and "ev" in item:
            raise ViewsError(f"view {name!r}: exposure_time_s and ev are mutually exclusive")
        view: dict[str, Any] = {"name": name, "position": _triple(item["position"], "position", name), "look_at": _triple(item["look_at"], "look_at", name)}
        if "up" in item:
            view["up"] = _triple(item["up"], "up", name)
        for key in ("exposure_time_s", "ev", "focal_length_mm", "horizontal_aperture_mm"):
            if key in item:
                try:
                    value = float(item[key])
                except (TypeError, ValueError) as exc:
                    raise ViewsError(f"view {name!r}: {key} must be a number, got {item[key]!r}") from exc
                if not math.isfinite(value) or (key != "ev" and value <= 0):
                    raise ViewsError(f"view {name!r}: {key} must be finite{'' if key == 'ev' else ' and positive'}, got {value!r}")
                view[key] = value
        if "tag" in item:
            if not isinstance(item["tag"], str):
                raise ViewsError(f"view {name!r}: tag must be a string")
            view["tag"] = item["tag"]
        if "variant" in item:
            spec = item["variant"]
            if not isinstance(spec, dict) or sorted(spec) != ["selection", "set"] or not all(isinstance(spec[k], str) and spec[k] for k in ("set", "selection")):
                raise ViewsError(f"view {name!r}: variant must be {{set, selection}} with non-empty strings, got {spec!r}")
            view["variant"] = {"set": spec["set"], "selection": spec["selection"]}
        views.append(view)
    return views


def annotator_init_params(name: str, semantic_types: tuple[str, ...]) -> dict[str, Any] | None:
    """Initialization parameters per annotator: raw ids for segmentation, the declared semantic types for filters."""
    if name in ("semantic_segmentation", "instance_segmentation"):
        return {"colorize": False, "semanticTypes": list(semantic_types)}
    if name == "instance_id_segmentation":
        return {"colorize": False}
    if name.startswith("bounding_box"):
        return {"semanticTypes": list(semantic_types)}
    return None


def camera_intrinsics(camera_params: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    """Pinhole intrinsics from the renderer's row-major projection, cross-checked against focal length over aperture."""
    projection = camera_params.get("cameraProjection")
    if not isinstance(projection, list) or len(projection) != 16:
        raise RuntimeError(f"camera_params.cameraProjection is not a flat 4x4, got {type(projection).__name__} of length {len(projection) if isinstance(projection, list) else 'n/a'}")
    fx = float(projection[0]) * width / 2.0
    fy = float(projection[5]) * height / 2.0
    cx = width / 2.0 * (1.0 - float(projection[8]))
    cy = height / 2.0 * (1.0 + float(projection[9]))
    focal = camera_params.get("cameraFocalLength")
    aperture = camera_params.get("cameraAperture")
    crosscheck: dict[str, Any] = {"available": False}
    if isinstance(focal, int | float) and isinstance(aperture, list) and len(aperture) >= 1 and float(aperture[0]) > 0:
        fx_from_aperture = width * float(focal) / float(aperture[0])
        relative = abs(fx_from_aperture - fx) / max(abs(fx), 1e-12)
        crosscheck = {"available": True, "fx_from_aperture": fx_from_aperture, "relative_difference": relative, "agrees": relative <= INTRINSICS_CROSSCHECK_TOLERANCE, "tolerance": INTRINSICS_CROSSCHECK_TOLERANCE}
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": int(width), "height": int(height), "source": "camera_params.cameraProjection", "crosscheck": crosscheck}


def parse_float_list(text: str, flag: str, count: int) -> list[float]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != count:
        raise ValueError(f"{flag} needs {count} comma-separated numbers, got {text!r}")
    try:
        return [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{flag} holds a non-number: {text!r}") from exc


def write_json_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def save_png(image_module: Any, path: Path, array: np.ndarray) -> Path:
    """Write an array as PNG atomically through PIL and confirm the file is non-empty."""
    temporary = path.with_suffix(".tmp.png")
    image_module.fromarray(np.ascontiguousarray(array)).save(temporary, format="PNG")
    temporary.replace(path)
    if path.stat().st_size == 0:
        raise OSError(f"PNG write produced an empty file: {path}")
    return path


def capture(
    stage_path: Path,
    out_dir: Path,
    *,
    views: list[dict[str, Any]],
    width: int,
    height: int,
    total_spp: int,
    contract: dict[str, Any],
    annotators: tuple[str, ...],
    report_path: Path,
    camera_path: str = CAMERA_PRIM_PATH,
    semantic_types: tuple[str, ...] = ("class",),
    require_semantic_classes: int = 2,
    max_unlabelled_fraction: float = 0.01,
    exposure_mode: str = "fixed",
    base_exposure: ExposureSettings | None = None,
    exposure_prim_path: str = "/World/Environment",
    ladder: tuple[float, float, float] = (2.0, 2e-9, 1.0),
    ladder_spp: int = 32,
    band: tuple[float, float] = (0.05, 0.90),
    target_median: float = 0.2121,
    clipped_max: float = 0.25,
    subject_min_fraction: float = 0.02,
    depth_background_factor: float = 3.0,
    calibration_view: str | None = None,
    exposure_scope: str = "set",
    probe_enabled: bool = True,
    probe_stops: float = 2.0,
    settle_steps: int = 1,
    png_writer: str = "container",
    memory_probe: str = "auto",
    fail_on_saturated: bool = True,
    saturated_fraction: float = 0.99,
    labels_json: bool = True,
    warmup_steps: int = WARMUP_STEPS,
    variant_prim: str = "/World",
    variant_settle_updates: int = 8,
) -> dict[str, Any]:
    """Render each view at a declared exposure and write every annotator buffer with its labels and sidecar."""
    started = time.perf_counter()
    if exposure_mode not in EXPOSURE_MODES:
        raise ValueError(f"exposure_mode must be one of {EXPOSURE_MODES}, got {exposure_mode!r}")
    if exposure_scope not in EXPOSURE_SCOPES:
        raise ValueError(f"exposure_scope must be one of {EXPOSURE_SCOPES}, got {exposure_scope!r}")
    if png_writer not in PNG_WRITERS:
        raise ValueError(f"png_writer must be one of {PNG_WRITERS}, got {png_writer!r}")
    if "rgb" not in annotators:
        raise ValueError("the rgb annotator is required: every guard and the exposure statistics read it")
    needs_depth = exposure_mode == "ladder" or probe_enabled
    if needs_depth and "distance_to_camera" not in annotators:
        raise ValueError("the distance_to_camera annotator is required for the exposure ladder and the probe: it defines the subject mask")
    names = [v["name"] for v in views]
    calibration_name = calibration_view if calibration_view is not None else names[0]
    if calibration_name not in names:
        raise ValueError(f"calibration view {calibration_name!r} is not one of the views {names}")
    base = base_exposure if base_exposure is not None else ExposureSettings()

    app, kit_report = start(contract, tag="capture_suite", require_extra=("omni.replicator.core",))
    tracker = MemoryTracker(memory_probe)
    iterations = render_iterations_for(total_spp)
    captures: list[dict[str, Any]] = []
    ladders: dict[str, dict[str, Any]] = {}
    # Shared with the in-Kit body so a failure after the ladder or the probe still reports what was measured.
    state: dict[str, Any] = {"base": base, "probe": None}
    status = "MEASURED"
    failure: str | None = None

    def write_report() -> dict[str, Any]:
        payload = {
            "schema": REPORT_SCHEMA,
            "status": status,
            "failure": failure,
            "stage": str(stage_path),
            "views": len(captures),
            "views_requested": len(views),
            "annotators": list(annotators),
            "semantic_types": list(semantic_types),
            "camera_prim": camera_path,
            "width": width,
            "height": height,
            "total_spp": total_spp,
            "iterations": iterations,
            "captures": captures,
            "exposure": {
                "mode": exposure_mode,
                "scope": exposure_scope,
                "base": state["base"].as_dict(),
                "calibration_view": calibration_name,
                "ladder_config": {"max_s": ladder[0], "min_s": ladder[1], "stops_step": ladder[2], "ladder_spp": ladder_spp, "band": list(band), "target_median": target_median, "clipped_max": clipped_max, "subject_min_fraction": subject_min_fraction, "depth_background_factor": depth_background_factor},
                "ladders": ladders,
                "probe": state["probe"],
                "settle_steps": settle_steps,
            },
            "guards": {"require_semantic_classes": require_semantic_classes, "max_unlabelled_fraction": max_unlabelled_fraction, "fail_on_saturated": fail_on_saturated, "saturated_fraction": saturated_fraction},
            "warmup": state.get("warmup"),
            "png_writer": png_writer,
            "labels_json": labels_json,
            "memory_peak": tracker.peak(),
            "memory_probe": memory_probe,
            "kit": kit_report,
            "nvtx": nvtxranges.summary(),
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
        # Written before the application is asked to shut down: Kit can exit during close with a zero status, and a
        # summary written after that point is lost while every frame it describes is already on disk.
        write_json_atomic(report_path, payload)
        print(f"[CAPTURE report] path={report_path} status={status} views={payload['views']}/{len(views)} elapsed_s={payload['elapsed_s']:,.1f}", flush=True)
        return payload

    try:
        _capture_in_kit(
            app,
            stage_path,
            out_dir,
            views=views,
            width=width,
            height=height,
            total_spp=total_spp,
            contract=contract,
            annotators=annotators,
            camera_path=camera_path,
            semantic_types=semantic_types,
            require_semantic_classes=require_semantic_classes,
            max_unlabelled_fraction=max_unlabelled_fraction,
            exposure_mode=exposure_mode,
            base=base,
            exposure_prim_path=exposure_prim_path,
            ladder=ladder,
            ladder_spp=ladder_spp,
            band=band,
            target_median=target_median,
            clipped_max=clipped_max,
            subject_min_fraction=subject_min_fraction,
            depth_background_factor=depth_background_factor,
            calibration_name=calibration_name,
            exposure_scope=exposure_scope,
            probe_enabled=probe_enabled,
            probe_stops=probe_stops,
            settle_steps=settle_steps,
            png_writer=png_writer,
            fail_on_saturated=fail_on_saturated,
            saturated_fraction=saturated_fraction,
            labels_json=labels_json,
            warmup_steps=warmup_steps,
            tracker=tracker,
            iterations=iterations,
            captures=captures,
            ladders=ladders,
            state=state,
            variant_prim=variant_prim,
            variant_settle_updates=variant_settle_updates,
        )
    except Exception as exc:
        status = "FAILED"
        failure = f"{type(exc).__name__}: {exc}"
        write_report()
        raise
    report = write_report()
    shutdown(app)
    return report


def _capture_in_kit(
    app: Any,
    stage_path: Path,
    out_dir: Path,
    *,
    views: list[dict[str, Any]],
    width: int,
    height: int,
    total_spp: int,
    contract: dict[str, Any],
    annotators: tuple[str, ...],
    camera_path: str,
    semantic_types: tuple[str, ...],
    require_semantic_classes: int,
    max_unlabelled_fraction: float,
    exposure_mode: str,
    base: ExposureSettings,
    exposure_prim_path: str,
    ladder: tuple[float, float, float],
    ladder_spp: int,
    band: tuple[float, float],
    target_median: float,
    clipped_max: float,
    subject_min_fraction: float,
    depth_background_factor: float,
    calibration_name: str,
    exposure_scope: str,
    probe_enabled: bool,
    probe_stops: float,
    settle_steps: int,
    png_writer: str,
    fail_on_saturated: bool,
    saturated_fraction: float,
    labels_json: bool,
    warmup_steps: int,
    tracker: MemoryTracker,
    iterations: int,
    captures: list[dict[str, Any]],
    ladders: dict[str, dict[str, Any]],
    state: dict[str, Any],
    variant_prim: str,
    variant_settle_updates: int,
) -> None:
    """Everything that happens inside the started application; captures, ladders and state are shared with the caller's report."""
    image_module = None
    if png_writer == "container":
        try:
            from PIL import Image as image_module
        except ImportError as exc:
            raise RuntimeError(f"PIL is not importable in this container ({exc}); rerun with --png host to write PNGs on the host") from exc

    memory_baseline = tracker.baseline()
    print(f"[CAPTURE memory] source={memory_baseline['source']} measured={memory_baseline['measured']} device_used_mib={memory_baseline['device_used_mib']} error={memory_baseline['error']}", flush=True)

    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, UsdGeom

    with nvtxranges.annotate("stage_load"):
        omni.usd.get_context().open_stage(str(stage_path))
        for _ in range(int(contract.get("stage_settle_updates", 60))):
            app.update()
    stage = omni.usd.get_context().get_stage()

    conflicts = exposure_control.check_stage_render_settings(stage)
    if conflicts:
        raise RuntimeError(f"stage {stage_path} authors render settings that fight the declared exposure: {', '.join(conflicts)}; strip them from the root layer customLayerData")

    if exposure_mode == "stage":
        base = exposure_control.stage_exposure(stage, exposure_prim_path)
        state["base"] = base
        print(f"[CAPTURE exposure] mode=stage prim={exposure_prim_path} time_s={base.exposure_time_s:.4g} iso={base.film_iso} f={base.f_number} op={base.tonemap_op_name}", flush=True)

    # The camera is an authored prim rather than a Replicator handle, so its transform is written by this
    # program and read back from the stage, which is what makes the extrinsics in the sidecar the ones used.
    camera = UsdGeom.Camera.Define(stage, camera_path)
    xformable = UsdGeom.Xformable(camera.GetPrim())
    xformable.ClearXformOpOrder()
    pose_op = xformable.AddTransformOp()
    up_axis = UsdGeom.GetStageUpAxis(stage)
    stage_up = Gf.Vec3d(0.0, 0.0, 1.0) if up_axis == UsdGeom.Tokens.z else Gf.Vec3d(0.0, 1.0, 0.0)
    default_focal = float(camera.GetFocalLengthAttr().Get())
    default_aperture = float(camera.GetHorizontalApertureAttr().Get())

    with nvtxranges.annotate("render_product_create"):
        render_product = rep.create.render_product(camera_path, (width, height))
        attached: dict[str, Any] = {}
        for name in (*annotators, CAMERA_PARAMS_ANNOTATOR):
            init_params = annotator_init_params(name, semantic_types)
            annotator = rep.AnnotatorRegistry.get_annotator(name, init_params=init_params) if init_params else rep.AnnotatorRegistry.get_annotator(name)
            annotator.attach([render_product])
            attached[name] = annotator
    print(f"[CAPTURE annotators] attached={len(attached)} names={','.join(attached)} semantic_types={','.join(semantic_types)}", flush=True)

    held = exposure_control.apply(base)
    print(f"[CAPTURE exposure] applied mode={exposure_mode} op={base.tonemap_op}:{base.tonemap_op_name} iso={base.film_iso} f={base.f_number} resp={base.responsivity} srgb={base.srgb_to_gamma} time_s={base.exposure_time_s:.4g} histogram={held.get(exposure_control.HISTOGRAM_ENABLED_PATH)!r}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)

    def step_once() -> None:
        rep.orchestrator.step(rt_subframes=1)

    # One selection tracked per variant set, so repeated poses of the same view do not re-switch and re-settle.
    variant_state: dict[str, str] = {}

    def apply_variant(view: dict[str, Any]) -> None:
        spec = view.get("variant")
        if not spec:
            return
        if variant_state.get(spec["set"]) == spec["selection"]:
            return
        prim = stage.GetPrimAtPath(variant_prim)
        if not prim:
            raise RuntimeError(f"variant prim {variant_prim} is absent from {stage_path}")
        vset = prim.GetVariantSets().GetVariantSet(spec["set"])
        names = vset.GetVariantNames()
        if spec["selection"] not in names:
            raise RuntimeError(f"variant {spec['selection']!r} is not in set {spec['set']!r} on {variant_prim}; available {names}")
        switch_started = time.perf_counter()
        with nvtxranges.annotate("variant_switch"):
            if not vset.SetVariantSelection(spec["selection"]):
                raise RuntimeError(f"variant selection {spec['set']}={spec['selection']} was refused on {variant_prim}")
            variant_state[spec["set"]] = spec["selection"]
            for _ in range(variant_settle_updates):
                app.update()
        print(f"[CAPTURE variant] prim={variant_prim} set={spec['set']} selection={spec['selection']} settle_updates={variant_settle_updates} switch_s={time.perf_counter() - switch_started:.2f}", flush=True)

    def pose(view: dict[str, Any]) -> Any:
        apply_variant(view)
        eye = Gf.Vec3d(*view["position"])
        target = Gf.Vec3d(*view["look_at"])
        up = Gf.Vec3d(*view["up"]) if "up" in view else stage_up
        matrix = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
        pose_op.Set(matrix)
        camera.GetFocalLengthAttr().Set(float(view.get("focal_length_mm", default_focal)))
        camera.GetHorizontalApertureAttr().Set(float(view.get("horizontal_aperture_mm", default_aperture)))
        return matrix

    def read_buffer(name: str) -> tuple[np.ndarray, dict[str, Any]]:
        with nvtxranges.annotate("gpu_to_cpu"):
            raw = attached[name].get_data()
            if isinstance(raw, dict) and "data" in raw:
                return np.asarray(raw["data"]), dict(raw.get("info", {}) or {})
            return np.asarray(raw), {}

    def render_frames(spp: int) -> int:
        count = render_iterations_for(spp)
        with nvtxranges.annotate("rtx_render"):
            for _ in range(count):
                step_once()
        return count

    def render_rgb_depth(spp: int) -> tuple[np.ndarray, np.ndarray]:
        render_frames(spp)
        rgb, _ = read_buffer("rgb")
        depth, _ = read_buffer("distance_to_camera")
        return rgb, depth

    def background_cut_for(view: dict[str, Any]) -> float:
        distance = math.dist(view["position"], view["look_at"])
        if distance <= 0:
            raise ValueError(f"view {view['name']!r} has position equal to look_at; the background cut needs a camera distance")
        return depth_background_factor * distance

    probe_result: dict[str, Any] | None = None
    calibration_view_dict = next(v for v in views if v["name"] == calibration_name)
    # Warm up before any pose: the colour pass wakes on the first camera transform change after the render product exists.
    state["warmup"] = warm_up(step_once, lambda: np.asarray(attached["rgb"].get_data()), minimum_steps=warmup_steps, tag="CAPTURE")

    def ladder_on(view: dict[str, Any]) -> ExposureSettings:
        pose(view)
        points = ladder_points(ladder[0], ladder[1], ladder[2])
        result = exposure_control.run_ladder(
            render_rgb_depth,
            points,
            band,
            target_median,
            clipped_max,
            subject_min_fraction,
            background_cut_for(view),
            ladder_spp,
            settle_steps,
            step_once,
        )
        result["view"] = view["name"]
        result["iterations_per_point"] = render_iterations_for(ladder_spp)
        ladders[view["name"]] = result
        if not result["reached_band"]:
            raise RuntimeError(f"exposure ladder on view {view['name']!r} never reached the band {list(band)}: {result['reason']}")
        return base.with_time(float(result["chosen"]["exposure_time_s"]))

    # The calibration view is bracketed first in both scopes, so the probe runs at an in-band time; per-view
    # ladders reuse this result for the calibration view and bracket the others as they come up.
    if exposure_mode == "ladder":
        base = ladder_on(calibration_view_dict)
        state["base"] = base
        exposure_control.apply(base)
    if probe_enabled:
        pose(calibration_view_dict)
        exposure_control.apply(base)
        probe_result = exposure_control.probe(render_rgb_depth, probe_stops, total_spp=ladder_spp, background_cut_m=background_cut_for(calibration_view_dict), settle_steps=settle_steps, step_fn=step_once)
        probe_result["view"] = calibration_name
        state["probe"] = probe_result
        if probe_result["inconclusive"]:
            raise RuntimeError(f"exposure probe inconclusive on view {calibration_name!r}: medians {probe_result['median_a']:.4f} and {probe_result['median_b']:.4f} are both saturated or both black; the exposure is outside the renderer's range")
        if not probe_result["responded"]:
            raise RuntimeError(f"exposure probe did not respond on view {calibration_name!r}: median {probe_result['median_a']:.4f} at t={probe_result['t_a']:.4g} against {probe_result['median_b']:.4f} at t={probe_result['t_b']:.4g}")

    previous_time: float | None = None
    for index, view in enumerate(views, start=1):
        view_started = time.perf_counter()
        set_base = base
        if exposure_mode == "ladder" and exposure_scope == "view":
            set_base = base.with_time(float(ladders[view["name"]]["chosen"]["exposure_time_s"])) if view["name"] in ladders else ladder_on(view)
        effective = set_base
        if "exposure_time_s" in view:
            effective = set_base.with_time(view["exposure_time_s"])
        elif "ev" in view:
            effective = set_base.with_time(set_base.exposure_time_s * 2.0 ** float(view["ev"]))
        camera_to_world_set = pose(view)
        readback = exposure_control.apply(effective)
        if previous_time != effective.exposure_time_s:
            for _ in range(settle_steps):
                step_once()
        previous_time = effective.exposure_time_s

        render_started = time.perf_counter()
        render_frames(total_spp)
        render_s = time.perf_counter() - render_started

        record: dict[str, Any] = {
            "schema": SIDECAR_SCHEMA,
            "view": view["name"],
            "tag": view.get("tag"),
            "position": list(view["position"]),
            "look_at": list(view["look_at"]),
            "up": list(view["up"]) if "up" in view else None,
            "variant": view.get("variant"),
            "buffers": {},
        }
        buffers: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        with nvtxranges.annotate("annotation_extract"):
            for name in attached:
                if name == CAMERA_PARAMS_ANNOTATOR:
                    record["camera_params"] = jsonable(dict(attached[name].get_data()))
                    continue
                array, info = read_buffer(name)
                # A box annotator legitimately returns zero rows when nothing labelled is in frame; every image buffer must be full size.
                if array.size == 0 and not name.startswith("bounding_box"):
                    raise RuntimeError(f"annotator {name} returned an empty buffer on view {view['name']!r}")
                # A full-size buffer of zeros is the unrendered frame, which passes a size check and fails a reader.
                if name == "rgb" and not array.any():
                    raise RuntimeError(f"annotator {name} returned a full-size all-zero buffer on view {view['name']!r}: the frame was not rendered")
                buffers[name] = (array, info)

        rgb_array = buffers["rgb"][0]
        frame_clipped = float((luminance(rgb_array) >= CLIP_LEVEL).mean())
        if fail_on_saturated and frame_clipped >= saturated_fraction:
            raise RuntimeError(f"view {view['name']!r} is saturated: {frame_clipped:.4f} of the frame is clipped (ceiling {saturated_fraction}); the exposure time {effective.exposure_time_s:.4g} s is too long")
        background_cut_m = background_cut_for(view)
        rgb_stats: dict[str, Any] = {"frame_clipped_fraction": frame_clipped, "background_cut_m": background_cut_m}
        if "distance_to_camera" in buffers:
            rgb_stats.update(exposure_metrics(rgb_array, buffers["distance_to_camera"][0], background_cut_m))

        semantic: dict[str, Any] | None = None
        if "semantic_segmentation" in buffers:
            ids, info = buffers["semantic_segmentation"]
            summary = semantic_summary(ids, info.get("idToLabels", {}), semantic_types[0])
            semantic = {"classes_present": summary["classes_present"], "unlabelled_fraction": summary["unlabelled_fraction"], "background_fraction": summary["background_fraction"], "ids_present": summary["ids_present"]}
            if require_semantic_classes > 0 and len(summary["classes_present"]) < require_semantic_classes:
                raise RuntimeError(f"view {view['name']!r} semantic buffer carries {len(summary['classes_present'])} classes {summary['classes_present']} against the required {require_semantic_classes}; idToLabels={jsonable(info.get('idToLabels', {}))}")
            if summary["unlabelled_fraction"] > max_unlabelled_fraction:
                raise RuntimeError(f"view {view['name']!r} semantic buffer is {summary['unlabelled_fraction']:.4f} unlabelled against the ceiling {max_unlabelled_fraction}")

        write_started = time.perf_counter()
        labels_payload: dict[str, Any] = {"schema": LABELS_SCHEMA, "view": view["name"], "semantic_types": list(semantic_types), "annotators": {}}
        with nvtxranges.annotate("encode"):
            for name, (array, info) in buffers.items():
                path = out_dir / f"{view['name']}__{name}.npy"
                np.save(path, array)
                entry: dict[str, Any] = {"path": path.name, "shape": list(array.shape), "dtype": str(array.dtype), "bytes": path.stat().st_size, "png": None, "png_encoding": None, "png_writer": png_writer}
                if name in SEGMENTATION_ANNOTATORS:
                    packed, encoding = encode_ids_png(array)
                    entry["png_encoding"] = encoding
                    if image_module is not None:
                        entry["png"] = save_png(image_module, out_dir / f"{view['name']}__{name}.png", packed).name
                    elif png_writer == "host":
                        entry["png"] = f"{view['name']}__{name}.png"
                    present, counts = np.unique(array, return_counts=True)
                    labels_payload["annotators"][name] = {
                        "idToLabels": jsonable(info.get("idToLabels", {})),
                        "idToSemantics": jsonable(info.get("idToSemantics", {})),
                        "ids_present": [int(i) for i in present.tolist()],
                        "pixels_per_id": {str(int(i)): int(c) for i, c in zip(present.tolist(), counts.tolist(), strict=True)},
                        "png_encoding": encoding,
                    }
                elif name == "rgb":
                    if image_module is not None:
                        entry["png"] = save_png(image_module, out_dir / f"{view['name']}__rgb.png", flatten_alpha(array)).name
                    elif png_writer == "host":
                        entry["png"] = f"{view['name']}__rgb.png"
                    entry["png_encoding"] = "rgb8_alpha_flattened" if png_writer != "none" else None
                elif name == "normals":
                    packed, normals_encoding = encode_normals_png(array)
                    if image_module is not None:
                        entry["png"] = save_png(image_module, out_dir / f"{view['name']}__normals.png", packed).name
                    elif png_writer == "host":
                        entry["png"] = f"{view['name']}__normals.png"
                    entry["png_encoding"] = normals_encoding if png_writer != "none" else None
                elif info:
                    labels_payload["annotators"][name] = {"info": jsonable(info)}
                record["buffers"][name] = entry
            if labels_json:
                labels_path = write_json_atomic(out_dir / f"{view['name']}.labels.json", labels_payload)
                record["labels_json"] = labels_path.name
        write_s = time.perf_counter() - write_started

        measured = UsdGeom.Xformable(stage.GetPrimAtPath(camera_path)).ComputeLocalToWorldTransform(0.0)
        record["camera_to_world"] = [list(row) for row in measured]
        record["camera_to_world_set"] = [list(row) for row in camera_to_world_set]
        record["camera_prim"] = camera_path
        record["focal_length_mm"] = float(camera.GetFocalLengthAttr().Get())
        record["horizontal_aperture_mm"] = float(camera.GetHorizontalApertureAttr().Get())
        record["width"] = width
        record["height"] = height
        record["total_spp"] = total_spp
        record["iterations"] = iterations
        record["renderer"] = contract.get("launch", {}).get("renderer", "unknown")
        record["denoiser"] = contract.get("launch", {}).get("denoiser")
        record["stage"] = str(stage_path)
        record["exposure"] = {
            "mode": exposure_mode,
            "scope": exposure_scope,
            **effective.as_dict(),
            "base_exposure_time_s": base.exposure_time_s,
            "ev_rel_base": effective.ev_rel(base),
            "readback": readback,
            "readback_matches": exposure_control.readback_matches(effective, readback),
            "probe": probe_result,
            "ladder": ladders.get(view["name"]) if exposure_scope == "view" else ladders.get(calibration_name),
            "auto_exposure_enabled": bool(readback.get(exposure_control.HISTOGRAM_ENABLED_PATH)),
        }
        record["rgb_stats"] = rgb_stats
        record["semantic"] = semantic
        record["camera_intrinsics"] = camera_intrinsics(record["camera_params"], width, height)
        memory_sample = tracker.sample(f"view_{view['name']}")
        record["device_memory"] = memory_sample
        record["timing"] = {
            "render_s": render_s,
            "iterations": iterations,
            "s_per_iteration": render_s / iterations,
            "write_s": write_s,
            "view_total_s": time.perf_counter() - view_started,
        }

        with nvtxranges.annotate("sidecar_write"):
            sidecar = write_json_atomic(out_dir / f"{view['name']}.sidecar.json", record)
        captures.append(record)
        median_text = f"{rgb_stats['median']:.4f}" if "median" in rgb_stats else "n/a"
        classes_text = len(semantic["classes_present"]) if semantic else "n/a"
        print(
            f"[CAPTURE step] view={index}/{len(views)} name={view['name']} render_s={render_s:,.2f} buffers={len(record['buffers'])} time_s={effective.exposure_time_s:.4g} median={median_text} clipped={frame_clipped:.3f} classes={classes_text} device_used_mib={memory_sample['device_used_mib']} sidecar={sidecar.name}",
            flush=True,
        )

    state["base"] = base
    print(f"[CAPTURE views done] views={len(captures)}/{len(views)} exposure_time_s={base.exposure_time_s:.4g}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True, help="views JSON v2: list of {name, position, look_at, [up], [exposure_time_s | ev], [focal_length_mm, horizontal_aperture_mm], [tag], [variant {set, selection}]}")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--total-spp", type=int, required=True)
    parser.add_argument("--annotators", default=",".join(DEFAULT_ANNOTATORS), help=f"comma-separated annotator names from {','.join(SELECTABLE_ANNOTATORS)}")
    parser.add_argument("--semantic-types", default="class", help="comma-separated semantic types the segmentation and box annotators filter on")
    parser.add_argument("--require-semantic-classes", type=int, default=2, help="minimum distinct class labels the semantic buffer must carry per view; 0 disables")
    parser.add_argument("--max-unlabelled-fraction", type=float, default=0.01, help="ceiling on the UNLABELLED share of the semantic buffer per view")
    parser.add_argument("--camera-path", default=CAMERA_PRIM_PATH, help="prim path this program authors the capture camera at")
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--exposure-mode", choices=EXPOSURE_MODES, default="fixed")
    parser.add_argument("--exposure-time-s", type=float, default=exposure_control.RTX_DEFAULT_EXPOSURE_TIME_S, help="camera exposure time in seconds (fixed mode, and the ladder base)")
    parser.add_argument("--tonemap-op", type=int, default=1, help=f"index into {exposure_control.TONEMAP_OPS}")
    parser.add_argument("--film-iso", type=float, default=100.0)
    parser.add_argument("--f-number", type=float, default=5.0)
    parser.add_argument("--responsivity", type=float, default=1.0)
    parser.add_argument("--srgb-to-gamma", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exposure-prim-path", default="/World/Environment", help="prim carrying dt:exposure:* in stage mode")
    parser.add_argument("--exposure-ladder", default="2.0,2e-9,1", help="MAX_S,MIN_S,STOPS_STEP for the geometric bracket")
    parser.add_argument("--exposure-ladder-spp", type=int, default=32)
    parser.add_argument("--exposure-band", default="0.05,0.90", help="LOW,HIGH subject-median band the chosen point must sit inside")
    parser.add_argument("--exposure-target-median", type=float, default=0.2121)
    parser.add_argument("--exposure-clipped-max", type=float, default=0.25)
    parser.add_argument("--exposure-subject-min-fraction", type=float, default=0.02)
    parser.add_argument("--exposure-depth-background-factor", type=float, default=3.0, help="background cut = factor x camera distance to look_at")
    parser.add_argument("--exposure-calibration-view", default=None, help="view name the ladder and probe run on; defaults to the first view")
    parser.add_argument("--exposure-scope", choices=EXPOSURE_SCOPES, default="set", help="set: one calibrated time for every view; view: ladder per view")
    parser.add_argument("--exposure-probe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exposure-probe-stops", type=float, default=2.0)
    parser.add_argument("--exposure-settle-steps", type=int, default=1)
    parser.add_argument("--png", choices=PNG_WRITERS, default="container")
    parser.add_argument("--memory-probe", choices=("auto", "pynvml", "nvidia-smi", "none"), default="auto")
    parser.add_argument("--fail-on-saturated", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--saturated-fraction", type=float, default=0.99, help="whole-frame clipped share at or above which a view fails")
    parser.add_argument("--labels-json", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--variant-prim", default="/World", help="prim carrying the variant set named by per-view variant entries")
    parser.add_argument("--variant-settle-updates", type=int, default=int(os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")), help="app updates after each variant switch so composition and RTX scene rebuild settle")
    args = parser.parse_args(argv)

    views = validate_views(json.loads(args.views.read_text(encoding="utf-8")))
    annotators = tuple(part.strip() for part in args.annotators.split(",") if part.strip())
    unknown = [name for name in annotators if name not in SELECTABLE_ANNOTATORS]
    if unknown:
        raise ValueError(f"annotators {unknown} are not selectable; choose from {SELECTABLE_ANNOTATORS}")
    semantic_types = tuple(part.strip() for part in args.semantic_types.split(",") if part.strip())
    if not semantic_types:
        raise ValueError("--semantic-types needs at least one type")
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
        f"[CAPTURE start] stage={args.stage} views={len(views)} annotators={len(annotators)} px={args.width}x{args.height} total_spp={args.total_spp} exposure_mode={args.exposure_mode} scope={args.exposure_scope} time_s={args.exposure_time_s:.4g} op={base_exposure.tonemap_op_name} probe={args.exposure_probe} png={args.png} memory_probe={args.memory_probe}",
        flush=True,
    )

    result = capture(
        args.stage,
        args.out_dir,
        views=views,
        width=args.width,
        height=args.height,
        total_spp=args.total_spp,
        contract=load_contract(args.contract),
        annotators=annotators,
        report_path=args.report,
        camera_path=args.camera_path,
        semantic_types=semantic_types,
        require_semantic_classes=args.require_semantic_classes,
        max_unlabelled_fraction=args.max_unlabelled_fraction,
        exposure_mode=args.exposure_mode,
        base_exposure=base_exposure,
        exposure_prim_path=args.exposure_prim_path,
        ladder=(ladder[0], ladder[1], ladder[2]),
        ladder_spp=args.exposure_ladder_spp,
        band=(band[0], band[1]),
        target_median=args.exposure_target_median,
        clipped_max=args.exposure_clipped_max,
        subject_min_fraction=args.exposure_subject_min_fraction,
        depth_background_factor=args.exposure_depth_background_factor,
        calibration_view=args.exposure_calibration_view,
        exposure_scope=args.exposure_scope,
        probe_enabled=args.exposure_probe,
        probe_stops=args.exposure_probe_stops,
        settle_steps=args.exposure_settle_steps,
        png_writer=args.png,
        memory_probe=args.memory_probe,
        fail_on_saturated=args.fail_on_saturated,
        saturated_fraction=args.saturated_fraction,
        labels_json=args.labels_json,
        warmup_steps=args.warmup_steps,
        variant_prim=args.variant_prim,
        variant_settle_updates=args.variant_settle_updates,
    )

    peak = result["memory_peak"]
    print(f"[CAPTURE done] status={result['status']} views={result['views']} out_dir={args.out_dir} report={args.report} exposure_time_s={result['exposure']['base']['exposure_time_s']:.4g} peak_device_used_mib={peak.get('peak_device_used_mib')} memory_measured={peak.get('measured')} elapsed_s={result['elapsed_s']:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
