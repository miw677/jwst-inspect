"""Render one captured flight with g3-raster-v1 in a single process, frame by frame at the recorded poses.

The material stage is opened through its completion receipt (bytes re-checked, bound to this source's scene and
capture run; the receipt also owns the normal-map choice), extracted and uploaded once; each frame then moves the
Inspector's triangles, its lamps and the camera to the pose recorded in the capture source, renders, and hands the
frame to a small pool of writer threads. Runs in the raster-nvdiffrast python ($RASTER_PYTHON) from the package
root on one GPU:
    python -m G2_benchmark.raster.render_flight --source <captures>/sources/capture_<id> \
        --material-stage <raster>/<capture_run_id>/material/raster_material_stage.usdc --output <new directory>

Per frame: <output>/frame_<id:06d>/rgb_raster.png (tone-mapped 8-bit RGB), hdr_raster.npz (key 'hdr', float16 RGB
after the exposure gain, clamped to 65504) and component_ids.png (uint8 family IDs, 255 ignore). Per flight:
raster_index.jsonl (one row per finished frame, in frame order) and report.json, written with status 'failed', the
error and the frames finished so far when the frame loop fails. A light calibration (g3-raster-light-calibration-v1,
which must name its schema and source) sets the exposure gain, light constants and tone curve; keys it leaves out
come from DEFAULT_CALIBRATION, which is uncalibrated, and the report lists them under calibration.defaults_used.
A calibration fitted on a stage with the other normal-map choice is refused unless
--allow-calibration-normal-maps-mismatch, which the report records (material_stage.calibration_normal_maps).
--lights KEY ... (G2_benchmark.raster.light_keys) shades only those lights, shadows unchanged; the report records the
subset. flight_inputs, open_renderer, light_subset and pose_frame are shared with the light fit
(fit_light_calibration), so the recorded poses become Raster views in one place.
"""
from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np

from autonomous.evaluation.artifact_io import atomic_json
from G2_benchmark.capture import pose_restore
from G2_benchmark.capture.material_stage import RECEIPT_FILE, stage_receipt
from G2_benchmark.capture.pose_restore import flight_poses, inspector_delta, raster_calibration
from G2_benchmark.capture.source_index import file_sha256, load_source
from G2_benchmark.raster import families, light_keys, nvdiffrast_capture as arm
from G2_benchmark.raster.families import FAMILY_IDS, IGNORE_ID, class_family_lut, family_id


# ========================================================================================================
# OUTPUT CONTRACT AND UNCALIBRATED DEFAULTS
# ========================================================================================================
REPORT_SCHEMA = "g3-raster-flight-report-v1"
INDEX_SCHEMA = "g3-raster-index-v1"
CALIBRATION_SCHEMA = "g3-raster-light-calibration-v1"
INDEX_NAME = "raster_index.jsonl"
REPORT_NAME = "report.json"
FRAME_FILES = {"rgb": "rgb_raster.png", "hdr": "hdr_raster.npz", "mask": "component_ids.png"}
# Camera exposure with EV -1 (UsdGeomCamera.ComputeLinearExposureScale) times Group 1's display reference ratio.
DEFAULT_EXPOSURE_GAIN = 3.90625e-5 * 3.13498
DEFAULT_CALIBRATION = {
    "schema": CALIBRATION_SCHEMA, "exposure_gain": DEFAULT_EXPOSURE_GAIN,
    **{key: list(value) if isinstance(value, tuple) else value for key, value in arm.DEFAULT_LIGHTING.items()},
    "tone": {"type": "linear_clip"},
    "source": "uncalibrated g3-raster-v1 defaults: camera EV -1 exposure x Group 1 display ratio 3.13498, UsdLux "
              "normalize=false solid angle for wide distant lights, lamp photometric power over its cone, no ambient, "
              "linear clip tone",
}
# What a fitted calibration records about the material stage it was fitted on (fit_light_calibration); optional,
# never defaulted: a calibration written before the fit recorded them reads them as None.
CALIBRATION_STAGE_KEYS = ("material_normal_maps", "material_name")
# Receipt fields copied into the report: what the stage is, which source it belongs to and its normal-map choice.
RECEIPT_KEYS = ("schema", "private_stage_sha256", "normal_maps", "source_scene_sha256", "source_capture_run_id")
WRITER_THREADS = 3
MAX_PENDING_FRAMES = 2 * WRITER_THREADS
PNG_COMPRESS_LEVEL = 1
TIMING_KEYS = ("pose_update_ms", "shadow_update_ms", "geometry_ms", "shading_ms", "readback_ms", "write_ms")


# ========================================================================================================
# FLIGHT RENDERING: SOURCE AND POSES, RENDERER, PER-FRAME LOOP AND REPORT
# ========================================================================================================
def render_flight(material_stage, source_dir, out_dir, *, frames=None, calibration=None, ssaa: int = 2,
                  near_m: float = 0.1, write_hdr: bool = True, lights: Sequence[str] | None = None,
                  allow_calibration_normal_maps_mismatch: bool = False) -> dict:
    """Render the selected frames (default all) of one capture source into a new out_dir; return the report.

    calibration is a g3-raster-light-calibration-v1 JSON path or mapping, or None for DEFAULT_CALIBRATION; one fitted
    on a stage with the other normal-map choice is refused unless allow_calibration_normal_maps_mismatch
    (calibration_normal_maps). lights is a list of light keys to shade alone (default: every light). If the frame
    loop fails, report.json records the failure and the frames finished so far before the error is re-raised.
    """
    started_utc, started = _utc_now(), time.perf_counter()
    material_stage, source_dir, out_dir = Path(material_stage), Path(source_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Raster output directory is not empty: {out_dir}")
    if lights is not None:
        lights = light_keys.require_keys(lights)
    resolved = load_calibration(calibration)
    manifest, rows = load_source(source_dir)
    rows = _select_frames(rows, frames)
    poses, inspector_prim = flight_inputs(rows, source_dir)
    receipt = material_receipt(material_stage, manifest)
    calibration_check = calibration_normal_maps(resolved, receipt["normal_maps"], calibrated=calibration is not None,
                                                allow_mismatch=allow_calibration_normal_maps_mismatch)
    width, height = (int(value) for value in manifest["resolution"])

    scene, renderer, loaded = open_renderer(material_stage, inspector_prim, ssaa=ssaa,
                                            lighting={key: resolved[key] for key in arm.DEFAULT_LIGHTING},
                                            normal_maps=receipt["normal_maps"])
    subset = light_subset(scene, lights)
    if subset is not None:
        renderer.set_light_subset(subset["prims"])
    print(f"[G3 raster] source={source_dir} frames={len(poses)} px={width}x{height} ssaa={ssaa} "
          f"triangles={len(scene['inspector_tri']):,} lights={len(scene['lights'])} "
          f"light_subset={None if subset is None else subset['keys']} "
          f"normal_maps={receipt['normal_maps']} extract_s={loaded['extract_s']:.1f} "
          f"upload_s={loaded['upload_s']:.1f} calibration={resolved['file'] or 'defaults'} "
          f"calibration_normal_maps={calibration_check} defaults_used={resolved['defaults_used']}", flush=True)
    run = {
        "schema": REPORT_SCHEMA, "renderer": renderer.model(), "implementation": _implementation(),
        "source": {"dir": str(source_dir), "capture_run_id": manifest["capture_run_id"],
                   "source_flight_id": manifest["source_flight_id"], "scene_sha256": manifest["scene_sha256"],
                   "lighting_state_sha256": rows[0]["lighting_state_sha256"]},
        "material_stage": {"path": str(material_stage), "receipt": str(material_stage.parent / RECEIPT_FILE),
                           **{key: receipt[key] for key in RECEIPT_KEYS},
                           "calibration_normal_maps": calibration_check},
        "output": {"dir": str(out_dir), "index": INDEX_NAME,
                   "frame_files": {key: name for key, name in FRAME_FILES.items() if write_hdr or key != "hdr"}},
        "resolution": [width, height], "ssaa": ssaa, "near_m": near_m, "light_subset": subset,
        "calibration": resolved, "environment": _environment(), "device": loaded["device"],
        "scene": _scene_summary(scene), "started_utc": started_utc,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    render_started, records = time.perf_counter(), []
    try:
        optics = _render_frames(renderer, scene, poses, rows, out_dir, records, width=width, height=height,
                                near_m=near_m, calibration=resolved, write_hdr=write_hdr)
    except Exception as error:
        atomic_json(out_dir / REPORT_NAME, {
            **run, "status": "failed", "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(), "frames": _frames_done(records), "finished_utc": _utc_now()},
            nonfinite="error")
        raise
    render_s = time.perf_counter() - render_started
    peaks = [value for value in (loaded["peak_allocated_mib"], *(record["peak_allocated_mib"] for record in records))
             if value is not None]

    report = {
        **run, "status": "complete", "frames": _frames_done(records), "raster_camera": optics,
        "mask_totals": {name: sum(record["mask_counts"][name] for record in records)
                        for name in records[0]["mask_counts"]},
        "timing": {"extract_s": loaded["extract_s"], "upload_s": loaded["upload_s"], "render_s": render_s,
                   "elapsed_s": time.perf_counter() - started, "peak_allocated_mib": max(peaks) if peaks else None,
                   "median_ms": {key: float(np.median([record["timings"][key] for record in records]))
                                 for key in TIMING_KEYS}},
        "finished_utc": _utc_now(),
    }
    atomic_json(out_dir / REPORT_NAME, report, nonfinite="error")
    return report


def flight_inputs(rows: list[dict], source_dir: Path) -> tuple[list[dict], str]:
    """The recorded poses of the selected source rows and the one Inspector prim they name.

    Refuses rows that disagree on the fixed lighting state or name more than one Inspector prim.
    """
    poses = flight_poses(rows)
    if len({row["lighting_state_sha256"] for row in rows}) != 1:
        raise ValueError(f"{source_dir}: frames disagree on the fixed lighting state")
    inspector_prims = {pose["inspector_prim"] for pose in poses}
    if len(inspector_prims) != 1:
        raise ValueError(f"{source_dir}: frames name more than one Inspector prim")
    return poses, inspector_prims.pop()


def material_receipt(material_stage: Path, manifest: dict) -> dict:
    """Return the completed material stage's receipt; refuse one recovered for another scene or capture run.

    stage_receipt already refuses a stage without a receipt or whose bytes differ from it. A normal-mapped stage
    must record every material's detail_normal: one recovered before the target detail maps were wired would
    render the Inspector's normals alone.
    """
    receipt = stage_receipt(material_stage)
    for key, expected in (("source_scene_sha256", manifest["scene_sha256"]),
                          ("source_capture_run_id", manifest["capture_run_id"])):
        if receipt.get(key) != expected:
            raise ValueError(f"Material stage {material_stage} was recovered for {key}={receipt.get(key)!r}, "
                             f"not this source's {expected!r}")
    if not isinstance(receipt.get("normal_maps"), bool):
        raise ValueError(f"Material stage receipt has no boolean normal_maps: {material_stage}")
    if receipt["normal_maps"] and not all("detail_normal" in row for row in receipt.get("materials") or [{}]):
        raise ValueError(f"Normal-mapped material stage predates the detail normal maps; rebuild it: {material_stage}")
    return receipt


def light_subset(scene: dict, keys: Iterable[str] | None) -> dict | None:
    """Resolve light keys to the extracted scene's light prims as {'keys', 'prims'}; None when keys is None.

    A key whose light the extractor left out (the dome, an invisible or dark light) is refused with its reason, as is
    an unknown key or one without exactly one light in the scene.
    """
    if keys is None:
        return None
    keys = light_keys.require_keys(keys)
    skipped = {light_keys.light_key(path): reason for path, reason in scene["skipped_lights"].items()}
    refused = {key: skipped[key] for key in keys if key in skipped}
    if refused:
        raise ValueError(f"The Raster does not shade these lights: {refused}")
    paths = light_keys.select_light_paths(keys, [light["prim"] for light in scene["lights"]])
    return {"keys": list(paths), "prims": list(paths.values())}


def _render_frames(renderer, scene: dict, poses: list[dict], rows: list[dict], out_dir: Path, records: list[dict],
                   *, width: int, height: int, near_m: float, calibration: dict, write_hdr: bool) -> dict:
    """Render, write and index every frame in order, appending each finished record; return the last Raster camera.

    Frames are posed and rendered on this thread and written by the pool; the index gets each row once its files
    are on disk, at most MAX_PENDING_FRAMES behind the renderer. After a failure only indexed frames are complete;
    queued writes are cancelled.
    """
    optics = None
    with ThreadPoolExecutor(WRITER_THREADS) as pool, (out_dir / INDEX_NAME).open("w", encoding="utf-8") as index:
        pending: deque[Future] = deque()
        try:
            for pose, row in zip(poses, rows, strict=True):
                record, hdr, mask, optics = _render_frame(renderer, pose, row, scene, width, height, near_m,
                                                          calibration["exposure_gain"])
                pending.append(pool.submit(_write_frame, out_dir, record, hdr, mask, calibration["tone"], write_hdr))
                if len(pending) > MAX_PENDING_FRAMES:
                    records.append(_finish_frame(pending.popleft(), index, len(records) + 1, len(poses)))
            while pending:
                records.append(_finish_frame(pending.popleft(), index, len(records) + 1, len(poses)))
        finally:
            for future in pending:
                future.cancel()
    return optics


def _select_frames(rows: list[dict], frames) -> list[dict]:
    """The source rows of the requested frame IDs in frames.jsonl order; all rows when frames is None."""
    if frames is None:
        return rows
    wanted = [int(frame_id) for frame_id in frames]
    if not wanted or len(set(wanted)) != len(wanted):
        raise ValueError(f"Requested frames must be one or more distinct frame IDs: {wanted}")
    missing = sorted(set(wanted) - {row["frame"]["frame_id"] for row in rows})
    if missing:
        raise ValueError(f"Requested frames were not captured: {missing}")
    return [row for row in rows if row["frame"]["frame_id"] in set(wanted)]


def open_renderer(material_stage: Path, inspector_prim: str, *, ssaa: int, lighting: dict,
                  normal_maps: bool) -> tuple[dict, Any, dict]:
    """Extract the material stage once (with mesh tangents only for normal maps), map its labels to families and
    upload it to the first visible CUDA device."""
    import torch

    device = torch.device("cuda", 0)
    started = time.perf_counter()
    scene = arm.extract(material_stage, inspector_prim=inspector_prim, tangents=normal_maps)
    extract_s = time.perf_counter() - started
    if not scene["lights"]:
        raise RuntimeError(f"{material_stage}: no distant or sphere light lights its surfaces")
    class_family = class_family_lut(scene["classes"])
    started = time.perf_counter()
    renderer = arm.Renderer(scene, device, ssaa=ssaa, lighting=lighting, class_family=class_family,
                            normal_maps=normal_maps)
    torch.cuda.synchronize(device)
    properties = torch.cuda.get_device_properties(device)
    return scene, renderer, {
        "extract_s": extract_s, "upload_s": time.perf_counter() - started,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "device": {"name": properties.name, "capability": f"{properties.major}.{properties.minor}",
                   "total_mib": properties.total_memory / 2**20, "cuda": torch.version.cuda},
    }


def pose_frame(renderer, pose: dict, scene: dict, width: int, height: int, near_m: float) -> dict:
    """Move the renderer's Inspector and lamps to one recorded frame and build that frame's Raster view.

    Returns the view, its near and far planes in stage units, the Raster optics (raster_calibration) and
    set_frame's timings and shadow-map counts.
    """
    meters_per_unit = float(scene["meters_per_unit"])
    optics = raster_calibration(pose["calibration"], meters_per_unit, near_m)
    inspector_in_stage = np.asarray(scene["inspector_world"], dtype=np.float64)
    step = renderer.set_frame(inspector_delta(pose["body_world"], inspector_in_stage), pose["lights"])
    near, far = optics["clipping_range"]
    view = camera_view(pose["frame_id"], pose["camera_world"], optics, width, height, meters_per_unit)
    return {"view": view, "near": near, "far": far, "optics": optics, "step": step}


def _render_frame(renderer, pose: dict, row: dict, scene: dict, width: int, height: int, near_m: float,
                  gain: float) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Pose, render and read back one frame; return its index record (write fields pending), HDR, mask and optics."""
    device = renderer.device
    _reset_peak(device)
    posed = pose_frame(renderer, pose, scene, width, height, near_m)
    step = posed["step"]
    result = renderer.render(posed["view"], width, height, posed["near"], posed["far"], gain=gain)
    counts = result["mask"].reshape(-1).long().bincount(minlength=256).cpu().numpy()
    hdr_max = float(result["hdr"].max())
    started = time.perf_counter()
    hdr, mask = result["hdr"].cpu().numpy(), result["mask"].cpu().numpy()
    readback_ms = (time.perf_counter() - started) * 1e3
    known = [*FAMILY_IDS.values(), IGNORE_ID]
    if int(counts[known].sum()) != width * height:
        raise RuntimeError(f"frame {pose['frame_id']}: Raster mask holds IDs outside the family table")
    frame = row["frame"]
    record = {
        "schema": INDEX_SCHEMA, "frame_id": pose["frame_id"], "capture_run_id": frame["capture_run_id"],
        "source_flight_id": frame["source_flight_id"], "frame_dir": f"frame_{pose['frame_id']:06d}",
        "timings": {"pose_update_ms": step["pose_update_ms"], "shadow_update_ms": step["shadow_update_ms"],
                    "geometry_ms": result["timing"]["geometry_pass_ms"],
                    "shading_ms": result["timing"]["shading_pass_ms"], "readback_ms": readback_ms},
        "shadow_maps": {key: value for key, value in step.items() if not key.endswith("_ms")},
        "peak_allocated_mib": _peak_mib(device),
        "mask_counts": {**{name: int(counts[value]) for name, value in FAMILY_IDS.items()},
                        "ignore": int(counts[IGNORE_ID])},
        "hdr_max": hdr_max,
    }
    return record, hdr, mask, posed["optics"]


def _write_frame(out_dir: Path, record: dict, hdr: np.ndarray, mask: np.ndarray, tone: dict, write_hdr: bool) -> dict:
    """Write one frame's PNGs (and HDR) on a writer thread; complete its record with file names and image checks."""
    from PIL import Image

    started = time.perf_counter()
    frame_dir = out_dir / record["frame_dir"]
    frame_dir.mkdir()
    ldr = tone_map(hdr, tone)
    Image.fromarray(ldr).save(frame_dir / FRAME_FILES["rgb"], compress_level=PNG_COMPRESS_LEVEL)
    Image.fromarray(mask).save(frame_dir / FRAME_FILES["mask"], compress_level=PNG_COMPRESS_LEVEL)
    files = {key: f"{record['frame_dir']}/{FRAME_FILES[key]}" for key in ("rgb", "mask")}
    if write_hdr:
        np.savez_compressed(frame_dir / FRAME_FILES["hdr"], hdr=hdr)
        files["hdr"] = f"{record['frame_dir']}/{FRAME_FILES['hdr']}"
    foreground = mask != 0
    pixels = int(foreground.sum())
    clipped = int(((ldr == 255).any(axis=-1) & foreground).sum())
    black = int(((ldr == 0).all(axis=-1) & foreground).sum())
    write_ms = (time.perf_counter() - started) * 1e3
    return {**record, "files": files, "timings": {**record["timings"], "write_ms": write_ms},
            "foreground_pixels": pixels, "foreground_clipped_fraction": clipped / pixels if pixels else None,
            "foreground_black_fraction": black / pixels if pixels else None}


def _finish_frame(future: Future, index, number: int, total: int) -> dict:
    """Wait for the oldest written frame, append its index row and log one line."""
    record = future.result()
    index.write(json.dumps(record, allow_nan=False) + "\n")
    index.flush()
    timings = " ".join(f"{key[:-3]}={record['timings'][key]:.0f}ms" for key in TIMING_KEYS)
    print(f"[G3 raster] {number}/{total} frame_id={record['frame_id']} {timings} "
          f"clipped={record['foreground_clipped_fraction']} hdr_max={record['hdr_max']:.4g}", flush=True)
    return record


def _frames_done(records: list[dict]) -> dict:
    return {"count": len(records), "ids": [record["frame_id"] for record in records]}


def _scene_summary(scene: dict) -> dict:
    """What was extracted from the material stage: sizes, label-to-family table, lights and the Inspector root."""
    return {"triangles": int(len(scene["inspector_tri"])), "inspector_triangles": int(np.sum(scene["inspector_tri"])),
            "instances": len(scene["instances"]), "materials": len(scene["materials"]),
            "class_family": {label: family_id(label) for label in scene["classes"]},
            "lights": scene["lights"], "skipped_lights": scene["skipped_lights"],
            "inspector_prim": scene["inspector_prim"], "inspector_world_in_stage": scene["inspector_world"],
            "meters_per_unit": scene["meters_per_unit"]}


# ========================================================================================================
# CAMERA, CALIBRATION AND TONE
# ========================================================================================================
def camera_view(frame_id: int, camera_world, optics: dict, width: int, height: int, meters_per_unit: float) -> dict:
    """The renderer view of one recorded USD camera: its row-vector matrix and its lens in millimetres.

    The renderer is a centred pinhole whose vertical focal length comes from the vertical aperture, so the recorded
    apertures must describe the frame's own aspect and carry no offsets.
    """
    if optics.get("projection", "perspective") != "perspective":
        raise ValueError("Raster renders perspective cameras only")
    if any(float(optics.get(key, 0.0)) != 0.0 for key in ("horizontal_aperture_offset", "vertical_aperture_offset")):
        raise ValueError("Raster needs zero aperture offsets; off-axis projection is unsupported")
    horizontal, vertical = float(optics["horizontal_aperture"]), float(optics["vertical_aperture"])
    if abs(width * vertical / horizontal - height) > 0.5:
        raise ValueError(f"Vertical aperture implies {width * vertical / horizontal:.2f} rows, not {height}")
    # USD lens attributes are in tenths of a stage unit
    millimetres = meters_per_unit * 100.0
    return {"name": f"frame_{frame_id:06d}", "camera_to_world": np.asarray(camera_world, dtype=np.float64).tolist(),
            "focal_length_mm": float(optics["focal_length"]) * millimetres,
            "horizontal_aperture_mm": horizontal * millimetres, "vertical_aperture_mm": vertical * millimetres}


def load_calibration(calibration=None) -> dict:
    """Resolve a light calibration (JSON path, mapping or None) over DEFAULT_CALIBRATION, checking every value.

    A given calibration must name its schema and a non-empty source, so a calibrated run never reports the
    uncalibrated defaults' provenance. The result carries every key, the calibration file (or None) and
    defaults_used, the keys the input left out; CALIBRATION_STAGE_KEYS, the stage a fit was fitted on, are checked
    when present and None otherwise.
    """
    path = None
    if calibration is None:
        given = {}
    elif isinstance(calibration, Mapping):
        given = dict(calibration)
    else:
        path = Path(calibration)
        given = json.loads(path.read_text(encoding="utf-8"))
    if calibration is not None:
        if given.get("schema") != CALIBRATION_SCHEMA:
            raise ValueError(f"Light calibration schema must be {CALIBRATION_SCHEMA}")
        if not isinstance(given.get("source"), str) or not given["source"].strip():
            raise ValueError("Light calibration must name its source (a non-empty string)")
    unknown = sorted(set(given) - set(DEFAULT_CALIBRATION) - set(CALIBRATION_STAGE_KEYS))
    if unknown:
        raise ValueError(f"Unknown light calibration keys: {unknown}")
    resolved = {**DEFAULT_CALIBRATION, **given}
    gain = resolved["exposure_gain"]
    if not isinstance(gain, (int, float)) or isinstance(gain, bool) or not math.isfinite(gain) or gain <= 0:
        raise ValueError("exposure_gain must be a finite number > 0")
    lighting = arm.resolve_lighting({key: resolved[key] for key in arm.DEFAULT_LIGHTING})
    _tone_channels(resolved["tone"])
    fitted_on = {key: given.get(key) for key in CALIBRATION_STAGE_KEYS}
    if fitted_on["material_normal_maps"] is not None and not isinstance(fitted_on["material_normal_maps"], bool):
        raise ValueError("material_normal_maps must be true or false")
    if fitted_on["material_name"] is not None and (not isinstance(fitted_on["material_name"], str)
                                                   or not fitted_on["material_name"].strip()):
        raise ValueError("material_name must be a non-empty string")
    return {**resolved, **lighting, **fitted_on, "exposure_gain": float(gain),
            "ambient_rgb": list(lighting["ambient_rgb"]), "file": None if path is None else str(path),
            "defaults_used": sorted(set(DEFAULT_CALIBRATION) - set(given) - {"schema"})}


def calibration_normal_maps(resolved: dict, stage_normal_maps: bool, *, calibrated: bool,
                            allow_mismatch: bool = False) -> dict:
    """Compare the normal-map choice of the stage a calibration was fitted on with the render stage's receipt.

    A calibration that records no material_normal_maps predates the record; every such fit used a stage without
    normal maps, so it counts as False. A mismatch is refused unless allow_mismatch; the uncalibrated defaults were
    fitted on no stage and always pass. Returns what the report records next to the receipt's normal_maps.
    """
    fitted = resolved.get("material_normal_maps")
    record = {"fitted": fitted, "material_name": resolved.get("material_name"), "matches": None,
              "mismatch_allowed": bool(allow_mismatch)}
    if not calibrated:
        return record
    record["matches"] = bool(fitted) == bool(stage_normal_maps)
    if not record["matches"] and not allow_mismatch:
        recorded = "" if fitted is not None else " (not recorded: fitted before the choice was recorded)"
        raise ValueError(f"Light calibration {resolved['file'] or resolved['source']!r} was fitted on a material "
                         f"stage with normal_maps={bool(fitted)}{recorded}, but the render stage holds "
                         f"normal_maps={bool(stage_normal_maps)}; refit on a matching stage or pass "
                         "--allow-calibration-normal-maps-mismatch")
    return record


def tone_map(hdr: np.ndarray, tone: dict) -> np.ndarray:
    """Encode gained HDR (H, W, 3) to 8-bit RGB: linear clip(rint(x x 255)), or a measured curve per channel.

    A 'lut' tone holds [hdr, ldr] points (ldr in 8-bit levels), shared or one list per channel, interpolated
    linearly and held flat beyond its ends.
    """
    values = np.asarray(hdr, dtype=np.float32)
    channels = _tone_channels(tone)
    if channels is None:
        levels = values * 255.0
    else:
        levels = np.stack([np.interp(values[..., index], points, ldr) for index, (points, ldr) in enumerate(channels)],
                          axis=-1)
    return np.clip(np.rint(levels), 0, 255).astype(np.uint8)


def _tone_channels(tone: dict) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Check a tone definition; return its three (hdr, ldr) curves, or None for the linear clip."""
    kind = tone.get("type") if isinstance(tone, Mapping) else None
    if kind == "linear_clip" and set(tone) == {"type"}:
        return None
    if kind != "lut" or set(tone) != {"type", "lut"}:
        raise ValueError("tone must be {'type': 'linear_clip'} or {'type': 'lut', 'lut': [[hdr, ldr], ...]}")
    lut = tone["lut"]
    per_channel = len(lut) == 3 and all(isinstance(curve, list) and curve and isinstance(curve[0], list)
                                        for curve in lut)
    curves = []
    for curve in (lut if per_channel else [lut] * 3):
        points = np.asarray(curve, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all()
                or np.any(np.diff(points[:, 0]) <= 0) or points[:, 1].min() < 0 or points[:, 1].max() > 255):
            raise ValueError("A tone curve needs two or more [hdr, ldr] points, hdr increasing and ldr in 0-255")
        curves.append((points[:, 0], points[:, 1]))
    return curves


# ========================================================================================================
# RUN RECORD HELPERS: CODE, DEVICE MEMORY, VERSIONS AND TIME
# ========================================================================================================
def _implementation() -> dict:
    """Path and sha256 of each module whose code shapes the images: driver, renderer, family table, pose restore."""
    modules = {"render_flight": __file__, "nvdiffrast_capture": arm.__file__, "families": families.__file__,
               "pose_restore": pose_restore.__file__}
    return {name: {"path": str(Path(path).resolve()), "sha256": file_sha256(path)} for name, path in modules.items()}


def _reset_peak(device) -> None:
    import torch

    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mib(device) -> float | None:
    import torch

    return torch.cuda.max_memory_allocated(device) / 2**20 if torch.device(device).type == "cuda" else None


def _environment() -> dict:
    """Interpreter and package versions of the Raster environment that produced the images."""
    from importlib import metadata
    import platform

    versions = {"python": platform.python_version()}
    for name in ("numpy", "torch", "nvdiffrast", "usd-core", "pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def main(argv=None) -> int:
    """Render one capture source and print where the report went."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="capture source directory (sources/capture_<id>)")
    parser.add_argument("--material-stage", type=Path, required=True, help="raster_material_stage.usdc for that source")
    parser.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--frames", type=int, nargs="+", help="frame IDs to render (default: every captured frame)")
    parser.add_argument("--calibration", type=Path, help=f"{CALIBRATION_SCHEMA} JSON (default: uncalibrated defaults)")
    parser.add_argument("--ssaa", type=int, default=2, help="supersampling per axis for shading (default 2)")
    parser.add_argument("--near-m", type=float, default=0.1, help="Raster near clipping plane in metres (default 0.1)")
    parser.add_argument("--no-hdr", action="store_true", help="skip hdr_raster.npz")
    parser.add_argument("--lights", nargs="+", choices=light_keys.LIGHT_KEYS, metavar="KEY",
                        help=f"shade only these lights (default: all); keys: {', '.join(light_keys.LIGHT_KEYS)}")
    parser.add_argument("--allow-calibration-normal-maps-mismatch", action="store_true",
                        help="use a calibration fitted on a stage with the other normal-map choice (recorded in the "
                             "report)")
    args = parser.parse_args(argv)
    if args.ssaa < 1:
        parser.error("--ssaa must be at least 1")
    if args.lights is not None and len(set(args.lights)) != len(args.lights):
        parser.error("--lights must not repeat a key")
    report = render_flight(args.material_stage, args.source, args.output, frames=args.frames,
                           calibration=args.calibration, ssaa=args.ssaa, near_m=args.near_m, write_hdr=not args.no_hdr,
                           lights=args.lights,
                           allow_calibration_normal_maps_mismatch=args.allow_calibration_normal_maps_mismatch)
    print(json.dumps({"report": str(args.output / REPORT_NAME), "frames": report["frames"]["count"],
                      "elapsed_s": round(report["timing"]["elapsed_s"], 1)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
