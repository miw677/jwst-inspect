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
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from dtlib.render_category import DEFAULT_RENDER_CATEGORY, GALLERY_FILL_PRIM, RENDER_CATEGORIES, RenderCategory, validate_render_category
from programs import exposure as exposure_control
from programs import nvtxranges
from programs.devicemem import MemoryTracker
from programs.exposure import ExposureSettings
from programs.imagestats import CLIP_LEVEL, encode_ids_png, encode_normals_png, exposure_metrics, flatten_alpha, ladder_points, luminance, semantic_summary
from programs.kit_app import held_settings, load_contract, render_iterations_for, shutdown, start, supervise, warm_up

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
# HdrColor attached to the rgb render product turns its eight-bit rgb linear (job 24982), so HdrColor renders on its own product unless this is 0
HDR_SEPARATE_PRODUCT = os.environ.get("DT_CAPTURE_HDR_SEPARATE_PRODUCT", "1") == "1"
# a session swaps wrappers that share these root facts with its first one, so the swap composes what an open would
SESSION_ROOT_KEYS = ("defaultPrim", "upAxis", "metersPerUnit", "timeCodesPerSecond", "framesPerSecond")
SESSION_POLL_S = float(os.environ.get("DT_CAPTURE_SESSION_POLL_S", "0.5"))
# idle lines keep the step's silence stall window fed while the client prepares its next request
SESSION_HEARTBEAT_S = float(os.environ.get("DT_CAPTURE_SESSION_HEARTBEAT_S", "60"))
# a session with no request for this long closes itself, so a client that died cannot hold the device
SESSION_IDLE_S = float(os.environ.get("DT_CAPTURE_SESSION_IDLE_S", "1800"))
# per-request arguments; every other argument is fixed for the session's life
SESSION_REQUEST_ARGS = ("stage", "out_dir", "views", "report", "contract")
# the mean absolute difference, in fractions of full scale, by which rgb must sit closer to the gamma-encoded than to the linear clipped HdrColor
RGB_ENCODING_MARGIN = float(os.environ.get("DT_CAPTURE_RGB_ENCODING_MARGIN", "0.005"))
# pixels whose clipped linear colour stays at or below this fraction of full scale are black under both encodings and are not judged
RGB_ENCODING_LIT_FLOOR = float(os.environ.get("DT_CAPTURE_RGB_ENCODING_LIT_FLOOR", "0.004"))
# a frame with fewer lit pixels than this leaves the encoding undetermined
RGB_ENCODING_MIN_LIT_PX = int(os.environ.get("DT_CAPTURE_RGB_ENCODING_MIN_LIT_PX", "64"))
# tone mappers under which rgb is the clipped HdrColor before encoding, so the two distances mean something
RGB_ENCODING_LINEAR_OPS = frozenset(p.strip() for p in os.environ.get("DT_CAPTURE_RGB_ENCODING_LINEAR_OPS", "Linear (Off)").split(",") if p.strip())
# app updates after the timeline moves to a view's time code, so time-sampled visibility and transforms reach the renderer
TIME_SETTLE_UPDATES = int(os.environ.get("DT_CAPTURE_TIME_SETTLE_UPDATES", "4"))
# largest difference, in time codes, between a view's requested time and the timeline's read-back
TIME_CODE_TOLERANCE = float(os.environ.get("DT_CAPTURE_TIME_CODE_TOLERANCE", "1e-3"))


def classify_rgb_encoding(rgb: Any, hdr: Any, tonemap_op_name: str, xp: Any = np) -> dict[str, Any]:
    """Classify an eight-bit rgb frame as sRGB-encoded, linear or undetermined against the unclipped colour of the same frame, over its lit pixels; `xp` is numpy or cupy."""
    ldr = rgb[..., :3].astype(xp.float32) / 255.0
    linear = xp.clip(hdr[..., :3].astype(xp.float32), 0.0, 1.0)
    lit = linear.max(axis=-1) > RGB_ENCODING_LIT_FLOOR
    lit_px = int(lit.sum())
    base = {"margin": RGB_ENCODING_MARGIN, "lit_floor": RGB_ENCODING_LIT_FLOOR, "lit_pixels": lit_px, "lit_share": lit_px / max(1, lit.size), "tonemap_op": tonemap_op_name, "mean_abs_to_srgb_of_hdr": None, "mean_abs_to_linear_hdr": None}
    if tonemap_op_name not in RGB_ENCODING_LINEAR_OPS:
        return {**base, "encoding": "undetermined", "reason": f"tone mapper {tonemap_op_name} is not in DT_CAPTURE_RGB_ENCODING_LINEAR_OPS, so rgb is not the encoded HdrColor"}
    if lit_px < RGB_ENCODING_MIN_LIT_PX:
        return {**base, "encoding": "undetermined", "reason": f"{lit_px} lit pixels, fewer than DT_CAPTURE_RGB_ENCODING_MIN_LIT_PX={RGB_ENCODING_MIN_LIT_PX}"}
    gamma = xp.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    to_srgb, to_linear = float(xp.abs(ldr - gamma)[lit].mean()), float(xp.abs(ldr - linear)[lit].mean())
    encoding = "srgb" if to_srgb + RGB_ENCODING_MARGIN < to_linear else "linear" if to_linear + RGB_ENCODING_MARGIN < to_srgb else "undetermined"
    return {**base, "encoding": encoding, "reason": "judged over lit pixels", "mean_abs_to_srgb_of_hdr": to_srgb, "mean_abs_to_linear_hdr": to_linear}
CAMERA_PRIM_PATH = "/World/CaptureCamera"
# The launch pins totalSpp and clampSpp to the per-iteration count, and accumulation freezes at totalSpp, so a
# sample total above one iteration renders only when these are raised (the lod_sweep sampling model).
PT_SPP_SETTING = "/rtx/pathtracing/spp"
PT_TOTAL_SPP_SETTING = "/rtx/pathtracing/totalSpp"
PT_CLAMP_SPP_SETTING = "/rtx/pathtracing/clampSpp"
ACCUMULATE_TOTAL_DEFAULT = os.environ.get("DT_CAPTURE_ACCUMULATE_TOTAL", "0").strip().lower() in {"1", "true", "yes"}
# A scene edit such as a variant switch reaches the renderer over several frames while the camera stays put, so a frozen
# buffer can hold samples from the half-applied edit; restarting accumulation before each recorded render prevents that.
PT_RESET_ON_COUNTER_SETTING = "/rtx-transient/resetPtAccumOnlyWhenExternalFrameCounterChanges"
PT_FRAME_COUNTER_SETTING = "/rtx/externalFrameCounter"
RESET_ACCUMULATION = os.environ.get("DT_CAPTURE_RESET_ACCUMULATION", "1").strip().lower() in {"1", "true", "yes"}
VIEW_KEYS_REQUIRED = ("name", "position", "look_at")
VIEW_KEYS_OPTIONAL = ("up", "exposure_time_s", "ev", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "tag", "variant", "auxiliary_variants", "require_semantic_classes", "settle_frames", "time_code")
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
        for key in ("exposure_time_s", "ev", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm"):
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
        if "time_code" in item:
            code = item["time_code"]
            if isinstance(code, bool) or not isinstance(code, int | float) or not math.isfinite(float(code)):
                raise ViewsError(f"view {name!r}: time_code must be a finite number, got {code!r}")
            view["time_code"] = float(code)
        if "require_semantic_classes" in item:
            # a single-component detail view declares how many labelled components it frames; every other view keeps the run's requirement
            count = item["require_semantic_classes"]
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ViewsError(f"view {name!r}: require_semantic_classes must be a positive integer, got {count!r}")
            view["require_semantic_classes"] = count
        if "variant" in item:
            spec = item["variant"]
            if not isinstance(spec, dict) or sorted(spec) != ["selection", "set"] or not all(isinstance(spec[k], str) and spec[k] for k in ("set", "selection")):
                raise ViewsError(f"view {name!r}: variant must be {{set, selection}} with non-empty strings, got {spec!r}")
            view["variant"] = {"set": spec["set"], "selection": spec["selection"]}
        if "auxiliary_variants" in item:
            specs = item["auxiliary_variants"]
            if not isinstance(specs, list):
                raise ViewsError(f"view {name!r}: auxiliary_variants must be a list")
            owners = set()
            for spec in specs:
                if not isinstance(spec, dict) or set(spec) != {"prim", "set", "selection"} or not all(isinstance(value, str) and value for value in spec.values()) or not spec["prim"].startswith("/"):
                    raise ViewsError(f"view {name!r}: auxiliary variant requires an absolute prim, set and selection")
                owner = (spec["prim"], spec["set"])
                if owner in owners:
                    raise ViewsError(f"view {name!r}: duplicate auxiliary variant owner {owner}")
                owners.add(owner)
            view["auxiliary_variants"] = specs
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


def recorded_stage_path(stage_path: Path, out_dir: Path) -> str:
    """The stage as reports and sidecars name it; a run that publishes its captures records it relative to the output folder so no record names a private run root."""
    return os.path.relpath(stage_path, out_dir) if os.environ.get("DT_CAPTURE_STAGE_RECORD", "absolute") == "relative" else str(stage_path)


def gallery_fill_layer(stage_path: Path, out_dir: Path, intensity: float) -> Path:
    """Write the presentation-only layer that sublayers the stage and defines the dome fill, invisible to primary rays."""
    from pxr import Gf, Sdf, Usd, UsdLux

    # a dome defined after the stage opens is not lit by RTX, so the fill must be part of the stage that is opened
    source = Usd.Stage.Open(str(stage_path), load=Usd.Stage.LoadNone)
    if source.GetPrimAtPath(GALLERY_FILL_PRIM).IsValid():
        raise ValueError(f"stage {stage_path} already contains reserved gallery-fill prim {GALLERY_FILL_PRIM}")
    out_dir.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateAnonymous(".usda")
    root = source.GetRootLayer().pseudoRoot
    for key in root.ListInfoKeys():
        if key not in ("subLayers", "subLayerOffsets", "primChildren"):
            layer.pseudoRoot.SetInfo(key, root.GetInfo(key))
    layer.subLayerPaths.append(recorded_stage_path(stage_path.absolute(), out_dir))
    stage = Usd.Stage.Open(layer, load=Usd.Stage.LoadNone)
    light = UsdLux.DomeLight.Define(stage, GALLERY_FILL_PRIM)
    light.CreateColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    light.CreateIntensityAttr().Set(intensity)
    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    path = out_dir / "presentation_fill.usda"
    temporary = path.with_suffix(".tmp.usda")
    if not layer.Export(str(temporary)):
        raise OSError(f"gallery fill layer export failed: {temporary}")
    temporary.replace(path)
    return path


def _check_gallery_fill(stage: Any, intensity: float) -> None:
    """Confirm the opened stage carries the fill exactly when one was asked for, at the asked intensity."""
    from pxr import UsdLux

    prim = stage.GetPrimAtPath(GALLERY_FILL_PRIM)
    if intensity == 0:
        if prim.IsValid():
            raise ValueError(f"stage already contains reserved gallery-fill prim {GALLERY_FILL_PRIM}")
        return
    if not prim.IsValid():
        raise RuntimeError(f"gallery fill layer was opened but {GALLERY_FILL_PRIM} is absent from the stage")
    authored = UsdLux.DomeLight(prim).GetIntensityAttr().Get()
    if authored != intensity:
        raise RuntimeError(f"gallery fill {GALLERY_FILL_PRIM} composed at intensity {authored}, asked {intensity}")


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
    render_category: RenderCategory = DEFAULT_RENDER_CATEGORY,
    gallery_fill_intensity: float = 0.0,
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
    accumulate_total: bool = ACCUMULATE_TOTAL_DEFAULT,
    app: Any = None,
    kit_report: dict[str, Any] | None = None,
    session: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render each view at a declared exposure and write every annotator buffer with its labels and sidecar."""
    render_category = validate_render_category(render_category)
    if not math.isfinite(gallery_fill_intensity) or gallery_fill_intensity < 0:
        raise ValueError(f"gallery_fill_intensity must be a finite non-negative number, got {gallery_fill_intensity!r}")
    if gallery_fill_intensity > 0 and render_category != "presentation":
        raise ValueError(f"gallery fill is presentation-only; got render_category={render_category!r}")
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

    # a serving session owns the application and closes it once, after its last request
    owns_app = app is None
    if owns_app:
        app, kit_report = start(contract, tag="capture_suite", require_extra=("omni.replicator.core",))
    tracker = MemoryTracker(memory_probe)
    iterations = render_iterations_for(total_spp)
    captures: list[dict[str, Any]] = []
    recorded_stage = recorded_stage_path(stage_path, out_dir)
    ladders: dict[str, dict[str, Any]] = {}
    # Shared with the in-Kit body so a failure after the ladder or the probe still reports what was measured.
    state: dict[str, Any] = {"base": base, "probe": None, "accumulation": None}
    status = "MEASURED"
    failure: str | None = None

    def write_report() -> dict[str, Any]:
        payload = {
            "schema": REPORT_SCHEMA,
            "status": status,
            "failure": failure,
            "stage": recorded_stage,
            "views": len(captures),
            "views_requested": len(views),
            "annotators": list(annotators),
            "semantic_types": list(semantic_types),
            "camera_prim": camera_path,
            "width": width,
            "height": height,
            "total_spp": total_spp,
            "render_category": render_category,
            "gallery_fill_intensity": gallery_fill_intensity,
            "gallery_fill_layer": state.get("gallery_fill_layer"),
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
            "accumulation": state.get("accumulation"),
            "launch_settings_after_open": state.get("launch_settings_after_open"),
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
            render_category=render_category,
            gallery_fill_intensity=gallery_fill_intensity,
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
            accumulate_total=accumulate_total,
            session=session,
        )
    except Exception as exc:
        status = "FAILED"
        failure = f"{type(exc).__name__}: {exc}"
        write_report()
        raise
    report = write_report()
    if owns_app:
        shutdown(app, report_path=report_path)
    return report


def accumulation_limit(total_spp: int, raise_limit: bool) -> dict[str, Any]:
    """Read, and when asked raise, the path tracer's accumulation limit; the effective sample count is what a frame can reach."""
    import carb.settings

    settings = carb.settings.get_settings()
    per_iteration = int(settings.get(PT_SPP_SETTING) or 0)
    before = {"total": int(settings.get(PT_TOTAL_SPP_SETTING) or 0), "clamp": int(settings.get(PT_CLAMP_SPP_SETTING) or 0)}
    if raise_limit:
        settings.set_int(PT_TOTAL_SPP_SETTING, int(total_spp))
        settings.set_int(PT_CLAMP_SPP_SETTING, int(total_spp))
    total_limit = int(settings.get(PT_TOTAL_SPP_SETTING) or 0)
    clamp_limit = int(settings.get(PT_CLAMP_SPP_SETTING) or 0)
    bounds = [b for b in (total_limit, clamp_limit) if b > 0]
    effective = min([int(total_spp), *bounds])
    record = {
        "requested_spp": int(total_spp),
        "per_iteration_spp": per_iteration,
        "raised": bool(raise_limit),
        "total_spp_limit_before": before["total"],
        "clamp_spp_limit_before": before["clamp"],
        "total_spp_limit": total_limit,
        "clamp_spp_limit": clamp_limit,
        "effective_spp": effective,
    }
    print(f"[CAPTURE accumulation] requested_spp={total_spp} per_iteration={per_iteration} raised={raise_limit} totalSpp={before['total']}->{total_limit} clampSpp={before['clamp']}->{clamp_limit} effective_spp={effective}", flush=True)
    if raise_limit and effective < int(total_spp):
        raise RuntimeError(f"the accumulation limit reads back {effective} after raising it to {total_spp}; frames would stop at {effective} samples")
    if effective < int(total_spp):
        print(f"[CAPTURE note] total_spp={total_spp} exceeds the accumulation limit {effective}: frames stop at {effective} samples; pass --accumulate-total (DT_CAPTURE_ACCUMULATE_TOTAL=1) to accumulate the requested count", flush=True)
    return record


def _attach_products(rep: Any, camera_path: str, width: int, height: int, annotators: tuple[str, ...], semantic_types: tuple[str, ...]) -> tuple[Any, Any, dict[str, Any]]:
    """Create the render product, the separate HDR product when asked, and attach every annotator once."""
    with nvtxranges.annotate("render_product_create"):
        render_product = rep.create.render_product(camera_path, (width, height))
        hdr_product = rep.create.render_product(camera_path, (width, height), force_new=True) if HDR_SEPARATE_PRODUCT and "HdrColor" in annotators else render_product
        attached: dict[str, Any] = {}
        for name in (*annotators, CAMERA_PARAMS_ANNOTATOR):
            init_params = annotator_init_params(name, semantic_types)
            annotator = rep.AnnotatorRegistry.get_annotator(name, init_params=init_params) if init_params else rep.AnnotatorRegistry.get_annotator(name)
            annotator.attach([hdr_product if name == "HdrColor" else render_product])
            attached[name] = annotator
    return render_product, hdr_product, attached


def open_session_stage(session: dict[str, Any], stage: Any, stage_path: Path) -> None:
    """Record the opened stage and the root layer facts every later request's wrapper must share."""
    root = stage.GetRootLayer()
    session.update(stage=stage, root_path=Path(root.realPath).resolve(), root_info={key: root.pseudoRoot.GetInfo(key) for key in SESSION_ROOT_KEYS if root.pseudoRoot.HasInfo(key)}, custom_layer_data=dict(root.customLayerData), selected=set(), swaps=0, first_stage=str(stage_path))
    print(f"[CAPTURE session] opened stage={stage_path} root_info={ {key: str(value) for key, value in session['root_info'].items()} }", flush=True)


def swap_session_stage(app: Any, session: dict[str, Any], stage_path: Path, settle_updates: int) -> None:
    """Point the open stage at another wrapper's sublayers, which composes what opening that wrapper would."""
    from pxr import Sdf

    stage = session["stage"]
    for prim_path, set_name in sorted(session["selected"]):
        prim = stage.GetPrimAtPath(prim_path)
        if prim:
            prim.GetVariantSets().GetVariantSet(set_name).ClearVariantSelection()
    session["selected"].clear()
    if Path(stage_path).resolve() == session["root_path"]:
        sublayers = None
    else:
        incoming = Sdf.Layer.FindOrOpen(str(stage_path))
        if incoming is None:
            raise RuntimeError(f"session request stage did not open: {stage_path}")
        if incoming.rootPrims:
            raise RuntimeError(f"a capture session swaps sublayer-only wrappers; {stage_path} authors prims {[prim.path.pathString for prim in incoming.rootPrims]}")
        info = {key: incoming.pseudoRoot.GetInfo(key) for key in SESSION_ROOT_KEYS if incoming.pseudoRoot.HasInfo(key)}
        if info != session["root_info"] or dict(incoming.customLayerData) != session["custom_layer_data"]:
            raise RuntimeError(f"{stage_path} differs from the session's first wrapper in its layer metadata: {info} against {session['root_info']}")
        if any(offset != Sdf.LayerOffset() for offset in incoming.subLayerOffsets):
            raise RuntimeError(f"{stage_path} carries sublayer time offsets, which a session swap does not carry over")
        sublayers = [incoming.ComputeAbsolutePath(path) for path in list(incoming.subLayerPaths)]
    started = time.perf_counter()
    with nvtxranges.annotate("stage_swap"):
        if sublayers is not None:
            stage.GetRootLayer().subLayerPaths = sublayers
        for _ in range(settle_updates):
            app.update()
    session["swaps"] += 1
    print(f"[CAPTURE session] swapped stage={stage_path} sublayers={len(sublayers) if sublayers is not None else 'unchanged'} settle_updates={settle_updates} swap_s={time.perf_counter() - started:.2f} swaps={session['swaps']}", flush=True)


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
    render_category: RenderCategory,
    gallery_fill_intensity: float,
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
    accumulate_total: bool = False,
    session: dict[str, Any] | None = None,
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

    reuse = session is not None and session.get("stage") is not None
    if session is not None and gallery_fill_intensity > 0:
        raise ValueError("a capture session does not take a gallery fill; launch that capture on its own")
    open_path = gallery_fill_layer(stage_path, out_dir, gallery_fill_intensity) if gallery_fill_intensity > 0 else stage_path
    if reuse:
        swap_session_stage(app, session, stage_path, int(contract.get("stage_settle_updates", 60)))
        stage = session["stage"]
    else:
        with nvtxranges.annotate("stage_load"):
            omni.usd.get_context().open_stage(str(open_path))
            for _ in range(int(contract.get("stage_settle_updates", 60))):
                app.update()
        stage = omni.usd.get_context().get_stage()
        if session is not None:
            open_session_stage(session, stage, stage_path)
    _check_gallery_fill(stage, gallery_fill_intensity)
    if open_path != stage_path:
        state["gallery_fill_layer"] = recorded_stage_path(open_path, out_dir)
        print(f"[CAPTURE gallery fill] layer={open_path} prim={GALLERY_FILL_PRIM} intensity={gallery_fill_intensity:g} sublayer={stage_path}", flush=True)

    # a view with a time code renders the stage at that time, with the timeline held there for the whole accumulation
    timed = [view["name"] for view in views if "time_code" in view]
    if timed and len(timed) != len(views):
        raise ValueError(f"{len(timed)} of {len(views)} views carry a time code; a capture renders every view at a stated time or none")
    timeline = None
    if timed:
        import omni.timeline

        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.commit()
        state["timeline"] = {"timecodes_per_second": float(stage.GetTimeCodesPerSecond()), "start": float(stage.GetStartTimeCode()), "end": float(stage.GetEndTimeCode()), "settle_updates": TIME_SETTLE_UPDATES}
        print(f"[CAPTURE timeline] timed_views={len(timed)} timecodes_per_second={stage.GetTimeCodesPerSecond():g} range={stage.GetStartTimeCode():g}..{stage.GetEndTimeCode():g} settle_updates={TIME_SETTLE_UPDATES} step_delta_time=0", flush=True)

    declared_launch = contract.get("launch_settings") or {}
    if declared_launch:
        after_open, drift = held_settings(declared_launch)
        state["launch_settings_after_open"] = after_open
        print(f"[CAPTURE launch settings] after stage open held={after_open} drift={len(drift)}", flush=True)
        if drift:
            raise RuntimeError("declared renderer settings did not survive the stage open: " + "; ".join(drift))

    import carb.settings

    carb_settings = carb.settings.get_settings()
    lane = dict(contract.get("lane") or {})
    runtime_settings = dict(lane.get("runtime_settings") or {})
    settle_frames = int(lane.get("settle_frames", 0))
    readback_paths = list(dict.fromkeys([*contract.get("readback_paths", []), *runtime_settings]))

    def write_runtime_settings() -> None:
        for path, value in runtime_settings.items():
            exposure_control._set_typed(carb_settings, path, value)

    write_runtime_settings()
    state["lane"] = lane
    state["runtime_settings_after_write"] = {path: jsonable(carb_settings.get(path)) for path in runtime_settings}
    print(f"[CAPTURE lane] id={lane.get('id', 'undeclared')} runtime_settings={len(runtime_settings)} settle_frames={settle_frames} readback_paths={len(readback_paths)} held={state['runtime_settings_after_write']}", flush=True)

    conflicts = exposure_control.check_stage_render_settings(stage)
    if conflicts:
        raise RuntimeError(f"stage {stage_path} authors render settings that fight the declared exposure: {', '.join(conflicts)}; strip them from the root layer customLayerData")

    if exposure_mode == "stage":
        base = exposure_control.stage_exposure(stage, exposure_prim_path)
        state["base"] = base
        print(f"[CAPTURE exposure] mode=stage prim={exposure_prim_path} time_s={base.exposure_time_s:.4g} iso={base.film_iso} f={base.f_number} op={base.tonemap_op_name}", flush=True)

    # The camera is an authored prim rather than a Replicator handle, so its transform is written by this
    # program and read back from the stage, which is what makes the extrinsics in the sidecar the ones used.
    up_axis = UsdGeom.GetStageUpAxis(stage)
    stage_up = Gf.Vec3d(0.0, 0.0, 1.0) if up_axis == UsdGeom.Tokens.z else Gf.Vec3d(0.0, 1.0, 0.0)
    if reuse:
        camera, pose_op, render_product, hdr_product, attached = (session[key] for key in ("camera", "pose_op", "render_product", "hdr_product", "attached"))
        default_focal, default_aperture = session["default_focal"], session["default_aperture"]
        print(f"[CAPTURE session] reused camera={camera_path} render_product annotators={len(attached)} swaps={session['swaps']}", flush=True)
    else:
        camera = UsdGeom.Camera.Define(stage, camera_path)
        xformable = UsdGeom.Xformable(camera.GetPrim())
        xformable.ClearXformOpOrder()
        pose_op = xformable.AddTransformOp()
        default_focal = float(camera.GetFocalLengthAttr().Get())
        default_aperture = float(camera.GetHorizontalApertureAttr().Get())
        render_product, hdr_product, attached = _attach_products(rep, camera_path, width, height, annotators, semantic_types)
        if session is not None:
            session.update(camera=camera, pose_op=pose_op, render_product=render_product, hdr_product=hdr_product, attached=attached, default_focal=default_focal, default_aperture=default_aperture)

    print(f"[CAPTURE annotators] attached={len(attached)} names={','.join(attached)} semantic_types={','.join(semantic_types)} hdr_product={'separate' if hdr_product is not render_product else 'shared' if 'HdrColor' in annotators else 'none'}", flush=True)

    held = exposure_control.apply(base)
    print(f"[CAPTURE exposure] applied mode={exposure_mode} op={base.tonemap_op}:{base.tonemap_op_name} iso={base.film_iso} f={base.f_number} resp={base.responsivity} srgb={base.srgb_to_gamma} time_s={base.exposure_time_s:.4g} histogram={held.get(exposure_control.HISTOGRAM_ENABLED_PATH)!r}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)

    def step_once() -> None:
        # a timed capture never lets a step advance the timeline, so every accumulated sample sees the same time
        if timeline is not None:
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
        else:
            rep.orchestrator.step(rt_subframes=1)

    def set_time(view: dict[str, Any]) -> dict[str, Any] | None:
        if timeline is None:
            return None
        code = float(view["time_code"])
        per_second = float(stage.GetTimeCodesPerSecond())
        timeline.set_current_time(code / per_second)
        timeline.commit()
        for _ in range(TIME_SETTLE_UPDATES):
            app.update()
        readback = float(timeline.get_current_time()) * per_second
        if abs(readback - code) > TIME_CODE_TOLERANCE:
            raise RuntimeError(f"view {view['name']!r} asked for time code {code:g} and the timeline reads {readback:g}")
        return {"time_code": code, "timeline_time_code": readback, "timecodes_per_second": per_second}

    view_times: dict[str, dict[str, Any] | None] = {}

    def apply_variant(view: dict[str, Any]) -> None:
        specs = ([{"prim": variant_prim, **view["variant"]}] if view.get("variant") else []) + view.get("auxiliary_variants", [])
        for spec in specs:
            prim = stage.GetPrimAtPath(spec["prim"])
            if not prim:
                raise RuntimeError(f"variant prim {spec['prim']} is absent from {stage_path}")
            vset = prim.GetVariantSets().GetVariantSet(spec["set"])
            names = vset.GetVariantNames()
            if spec["selection"] not in names:
                raise RuntimeError(f"variant {spec['selection']!r} is absent on {spec['prim']}; available {names}")
            if session is not None:
                session["selected"].add((spec["prim"], spec["set"]))
            if vset.GetVariantSelection() == spec["selection"]:
                continue
            switch_started = time.perf_counter()
            with nvtxranges.annotate("variant_switch"):
                if not vset.SetVariantSelection(spec["selection"]) or vset.GetVariantSelection() != spec["selection"]:
                    raise RuntimeError(f"variant selection was refused: {spec}")
                for _ in range(variant_settle_updates):
                    app.update()
            print(f"[CAPTURE variant] prim={spec['prim']} set={spec['set']} selection={vset.GetVariantSelection()} settle_updates={variant_settle_updates} switch_s={time.perf_counter() - switch_started:.2f}", flush=True)

    def pose(view: dict[str, Any]) -> Any:
        apply_variant(view)
        view_times[view["name"]] = set_time(view)
        eye = Gf.Vec3d(*view["position"])
        target = Gf.Vec3d(*view["look_at"])
        up = Gf.Vec3d(*view["up"]) if "up" in view else stage_up
        matrix = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
        pose_op.Set(matrix)
        camera.GetFocalLengthAttr().Set(float(view.get("focal_length_mm", default_focal)))
        camera.GetHorizontalApertureAttr().Set(float(view.get("horizontal_aperture_mm", default_aperture)))
        if "vertical_aperture_mm" in view:
            camera.GetVerticalApertureAttr().Set(float(view["vertical_aperture_mm"]))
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

    state["accumulation"] = accumulation_limit(total_spp, accumulate_total)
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
        # an accumulating renderer keeps sampling through these steps, so the render timed after them is not the view's whole cost
        exposure_settle_steps = settle_steps if previous_time != effective.exposure_time_s else 0
        exposure_settle_started = time.perf_counter()
        for _ in range(exposure_settle_steps):
            step_once()
        exposure_settle_s = time.perf_counter() - exposure_settle_started
        previous_time = effective.exposure_time_s
        write_runtime_settings()
        # a temporal lane is read after the declared number of frames at this pose, never straight after the cut
        view_settle_frames = int(view.get("settle_frames", settle_frames))
        if view_settle_frames < 0:
            raise ValueError(f"view {view['name']!r} settle_frames must be non-negative, got {view_settle_frames}")
        settle_started = time.perf_counter()
        for _ in range(view_settle_frames):
            step_once()
        settle_s = time.perf_counter() - settle_started

        frame_counter = None
        if RESET_ACCUMULATION:
            carb_settings.set(PT_RESET_ON_COUNTER_SETTING, True)
            frame_counter = int(carb_settings.get(PT_FRAME_COUNTER_SETTING) or 0) + 1
            carb_settings.set(PT_FRAME_COUNTER_SETTING, frame_counter)
        render_started = time.perf_counter()
        render_frames(total_spp)
        render_s = time.perf_counter() - render_started
        renderer_readback = {path: jsonable(carb_settings.get(path)) for path in readback_paths}
        if declared_launch:
            _, view_drift = held_settings(declared_launch)
            if view_drift:
                raise RuntimeError(f"declared renderer settings drifted by view {view['name']!r}: " + "; ".join(view_drift))

        record: dict[str, Any] = {
            "schema": SIDECAR_SCHEMA,
            "render_category": render_category,
            "gallery_fill_intensity": gallery_fill_intensity,
            "view_exposure_override": "exposure_time_s" if "exposure_time_s" in view else "ev" if "ev" in view else None,
            "view": view["name"],
            "tag": view.get("tag"),
            "position": list(view["position"]),
            "look_at": list(view["look_at"]),
            "up": list(view["up"]) if "up" in view else None,
            "variant": view.get("variant"),
            "time": view_times.get(view["name"]),
            "auxiliary_variants": [{**spec, "selection": stage.GetPrimAtPath(spec["prim"]).GetVariantSets().GetVariantSet(spec["set"]).GetVariantSelection()} for spec in view.get("auxiliary_variants", [])],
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
        if "HdrColor" in buffers:
            # read the encoding rgb was delivered in against the unclipped colour of the same frame, over its lit pixels
            judged = classify_rgb_encoding(rgb_array, buffers["HdrColor"][0], base.tonemap_op_name)
            record["rgb_encoding"] = {**judged, "hdr_product": "separate" if hdr_product is not render_product else "shared"}
            encoding = judged["encoding"]
            print(f"[CAPTURE rgb encoding] view={view['name']} encoding={encoding} to_srgb={judged['mean_abs_to_srgb_of_hdr']} to_linear={judged['mean_abs_to_linear_hdr']} lit_share={judged['lit_share']:.4f} lit_px={judged['lit_pixels']} op={judged['tonemap_op']} margin={RGB_ENCODING_MARGIN} hdr_product={record['rgb_encoding']['hdr_product']} reason={judged['reason']}", flush=True)
            if base.srgb_to_gamma and encoding == "linear":
                raise RuntimeError(f"view {view['name']!r} rgb is linear although sRGB gamma is declared (to_srgb={judged['mean_abs_to_srgb_of_hdr']:.5f}, to_linear={judged['mean_abs_to_linear_hdr']:.5f} over {judged['lit_pixels']} lit pixels); HdrColor on the rgb render product does this (job 24982)")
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
            required = int(view.get("require_semantic_classes", require_semantic_classes)) if require_semantic_classes > 0 else 0
            if required > 0 and len(summary["classes_present"]) < required:
                raise RuntimeError(f"view {view['name']!r} semantic buffer carries {len(summary['classes_present'])} classes {summary['classes_present']} against the required {required}; idToLabels={jsonable(info.get('idToLabels', {}))}")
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
        record["accumulation"] = state["accumulation"]
        record["renderer"] = contract.get("launch", {}).get("renderer", "unknown")
        # The study's declared fast lane travels beside the lane this frame was rendered in, so a paired frame is attributable to its comparison.
        record["fast_render_mode"] = contract.get("fast_render_mode", "undeclared")
        record["reference_renderer"] = contract.get("reference_renderer", "undeclared")
        record["denoiser"] = contract.get("launch", {}).get("denoiser")
        record["lane"] = lane
        record["renderer_readback"] = renderer_readback
        record["runtime_settings_held"] = {path: renderer_readback.get(path) for path in runtime_settings}
        record["stage"] = recorded_stage_path(stage_path, out_dir)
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
            "settle_frames": view_settle_frames,
            "settle_s": settle_s,
            "exposure_settle_steps": exposure_settle_steps,
            "exposure_settle_s": exposure_settle_s,
            "view_total_s": time.perf_counter() - view_started,
        }
        record["accumulation_reset"] = {"enabled": RESET_ACCUMULATION, "external_frame_counter": frame_counter}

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


def build_parser() -> argparse.ArgumentParser:
    """The capture arguments, shared by a single launch and every request a session serves."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True, help="views JSON v2: list of {name, position, look_at, [up], [exposure_time_s | ev], [focal_length_mm, horizontal_aperture_mm], [tag], [variant {set, selection}]}")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--total-spp", type=int, required=True)
    parser.add_argument("--render-category", choices=RENDER_CATEGORIES, default=DEFAULT_RENDER_CATEGORY)
    parser.add_argument("--gallery-fill-intensity", type=float, default=0.0)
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
    parser.add_argument("--accumulate-total", action="store_true", default=ACCUMULATE_TOTAL_DEFAULT, help="raise the path tracer's totalSpp and clampSpp to --total-spp so frames accumulate the requested count")
    return parser


def capture_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Validate parsed capture arguments and return the keyword arguments of capture()."""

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
    return {
        "stage_path": args.stage,
        "out_dir": args.out_dir,
        "views": views,
        "width": args.width,
        "height": args.height,
        "total_spp": args.total_spp,
        "contract": load_contract(args.contract),
        "annotators": annotators,
        "report_path": args.report,
        "render_category": args.render_category,
        "gallery_fill_intensity": args.gallery_fill_intensity,
        "camera_path": args.camera_path,
        "semantic_types": semantic_types,
        "require_semantic_classes": args.require_semantic_classes,
        "max_unlabelled_fraction": args.max_unlabelled_fraction,
        "exposure_mode": args.exposure_mode,
        "base_exposure": base_exposure,
        "exposure_prim_path": args.exposure_prim_path,
        "ladder": (ladder[0], ladder[1], ladder[2]),
        "ladder_spp": args.exposure_ladder_spp,
        "band": (band[0], band[1]),
        "target_median": args.exposure_target_median,
        "clipped_max": args.exposure_clipped_max,
        "subject_min_fraction": args.exposure_subject_min_fraction,
        "depth_background_factor": args.exposure_depth_background_factor,
        "calibration_view": args.exposure_calibration_view,
        "exposure_scope": args.exposure_scope,
        "probe_enabled": args.exposure_probe,
        "probe_stops": args.exposure_probe_stops,
        "settle_steps": args.exposure_settle_steps,
        "png_writer": args.png,
        "memory_probe": args.memory_probe,
        "fail_on_saturated": args.fail_on_saturated,
        "saturated_fraction": args.saturated_fraction,
        "labels_json": args.labels_json,
        "warmup_steps": args.warmup_steps,
        "variant_prim": args.variant_prim,
        "variant_settle_updates": args.variant_settle_updates,
        "accumulate_total": args.accumulate_total,
    }


def request_signature(args: argparse.Namespace, contract_bytes: bytes) -> dict[str, str]:
    """The arguments a session holds fixed, with the contract by content; only the stage, outputs and views vary per request."""
    fixed = {key: str(value) for key, value in sorted(vars(args).items()) if key not in SESSION_REQUEST_ARGS}
    fixed["contract_sha256"] = hashlib.sha256(contract_bytes).hexdigest()
    return fixed


def _host_rss_mib() -> float:
    """Resident host memory of this process, read from /proc."""
    pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def _next_request(queue_dir: Path, served: set[int]) -> tuple[int, Path] | None:
    """The lowest-numbered request with no response yet, waiting with idle lines; None once the idle window passes."""
    waited_from = time.perf_counter()
    last_line = waited_from
    while True:
        pending = sorted((int(path.stem.split("_")[1]), path) for path in queue_dir.glob("request_*.json") if int(path.stem.split("_")[1]) not in served and not (queue_dir / f"response_{path.stem.split('_')[1]}.json").exists())
        if pending:
            return pending[0]
        now = time.perf_counter()
        if now - waited_from > SESSION_IDLE_S:
            print(f"[SESSION idle] no request for {now - waited_from:,.0f}s against the {SESSION_IDLE_S:,.0f}s window; closing", flush=True)
            return None
        if now - last_line >= SESSION_HEARTBEAT_S:
            print(f"[SESSION idle] waiting_s={now - waited_from:,.0f} served={len(served)} host_rss_mib={_host_rss_mib():,.0f}", flush=True)
            last_line = now
        time.sleep(SESSION_POLL_S)


def serve(argv: list[str]) -> int:
    """Start Kit once and serve capture requests from a queue folder in order until a stop request, a failure, or the idle window."""
    parser = argparse.ArgumentParser(description="serve capture requests from one Kit process")
    parser.add_argument("--serve", type=Path, required=True, help="queue folder holding request_NNNNNN.json files; responses are written beside them")
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--session-report", type=Path, required=True)
    args = parser.parse_args(argv)
    queue_dir = args.serve
    contract_bytes = args.contract.read_bytes()
    contract = load_contract(args.contract)
    print(f"[SESSION start] queue={queue_dir} contract={args.contract} contract_sha256={hashlib.sha256(contract_bytes).hexdigest()[:16]} poll_s={SESSION_POLL_S} heartbeat_s={SESSION_HEARTBEAT_S} idle_s={SESSION_IDLE_S}", flush=True)
    supervise(args.session_report.with_name(args.session_report.stem + ".close.json"))
    app, kit_report = start(contract, tag="capture_session", require_extra=("omni.replicator.core",))
    session: dict[str, Any] = {"stage": None}
    signature: dict[str, str] | None = None
    served: set[int] = set()
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    end_reason = "stop"
    while True:
        found = _next_request(queue_dir, served)
        if found is None:
            end_reason = "idle"
            break
        seq, request_path = found
        served.add(seq)
        request = json.loads(request_path.read_text(encoding="utf-8"))
        response_path = queue_dir / f"response_{seq:06d}.json"
        if request.get("stop"):
            write_json_atomic(response_path, {"seq": seq, "status": "STOPPED", "served": len(served) - 1})
            break
        request_started = time.perf_counter()
        status, error, report_path, peak = "FAILED", None, None, {}
        try:
            request_args = build_parser().parse_args(request["argv"])
            report_path = str(request_args.report)
            current = request_signature(request_args, request_args.contract.read_bytes() if request_args.contract else b"")
            if request_args.contract is None or request_args.contract.read_bytes() != contract_bytes:
                raise ValueError(f"request {seq} names contract {request_args.contract}, not the session's {args.contract}; its launch settings were fixed at Kit start")
            if signature is None:
                signature = current
            elif current != signature:
                raise ValueError(f"request {seq} changes session-fixed arguments {sorted(key for key in current if current[key] != signature.get(key))}; run it in its own session")
            print(f"[SESSION request] seq={seq} stage={request_args.stage} out_dir={request_args.out_dir} served={len(served) - 1}", flush=True)
            result = capture(**capture_kwargs(request_args), app=app, kit_report=kit_report, session=session)
            status, peak = result["status"], result.get("memory_peak", {})
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"[SESSION request failed] seq={seq} error={error}", flush=True)
        row = {"seq": seq, "status": status, "error": error, "report": report_path, "elapsed_s": round(time.perf_counter() - request_started, 3), "swaps": session.get("swaps", 0), "host_rss_mib": round(_host_rss_mib(), 1), "peak_device_used_mib": peak.get("peak_device_used_mib")}
        rows.append(row)
        write_json_atomic(response_path, row)
        print(f"[SESSION response] seq={seq} status={status} elapsed_s={row['elapsed_s']:,.1f} swaps={row['swaps']} host_rss_mib={row['host_rss_mib']:,.0f} peak_device_used_mib={row['peak_device_used_mib']}", flush=True)
        # a failed request may leave Kit in an unknown state, so the next request starts a fresh session
        if status != "MEASURED":
            end_reason = "request_failed"
            break
    session_report = {"schema": "dt-capture-session-v1", "queue": str(queue_dir), "contract": str(args.contract), "first_stage": session.get("first_stage"), "requests": rows, "served": len(rows), "swaps": session.get("swaps", 0), "end_reason": end_reason, "kit": kit_report, "elapsed_s": round(time.perf_counter() - started, 3)}
    write_json_atomic(args.session_report, session_report)
    print(f"[SESSION done] served={len(rows)} end_reason={end_reason} swaps={session_report['swaps']} elapsed_s={session_report['elapsed_s']:,.1f} report={args.session_report}", flush=True)
    shutdown(app, report_path=args.session_report)
    return 0 if end_reason != "request_failed" else 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--serve":
        return serve(argv)
    args = build_parser().parse_args(argv)
    kwargs = capture_kwargs(args)
    print(
        f"[CAPTURE start] stage={args.stage} views={len(kwargs['views'])} annotators={len(kwargs['annotators'])} px={args.width}x{args.height} total_spp={args.total_spp} exposure_mode={args.exposure_mode} scope={args.exposure_scope} time_s={args.exposure_time_s:.4g} op={kwargs['base_exposure'].tonemap_op_name} probe={args.exposure_probe} png={args.png} memory_probe={args.memory_probe}",
        flush=True,
    )
    # Fork the close supervisor only once the inputs are valid, so a refused request never forks.
    supervise(args.report.with_name(args.report.stem + ".close.json"))

    result = capture(**kwargs)

    peak = result["memory_peak"]
    print(f"[CAPTURE done] status={result['status']} views={result['views']} out_dir={args.out_dir} report={args.report} exposure_time_s={result['exposure']['base']['exposure_time_s']:.4g} peak_device_used_mib={peak.get('peak_device_used_mib')} memory_measured={peak.get('measured')} elapsed_s={result['elapsed_s']:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
