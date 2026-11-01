"""Domain randomization for the g3-raster-v1 Raster: each recorded view rendered again under randomized lights and
materials, so a segmentation model trained on Raster images cannot lean on one renderer's appearance.

Read in order: the configuration (DEFAULT_RANDOMIZATION, load_randomization), one variant's draw (variant_rng,
draw_variant), applying a draw to an open Renderer and restoring it (Randomizer), then the per-flight driver
(render_randomized) and its CLI.

What one variant randomizes (every range is a key of the configuration; a scale range of [1, 1], an angle of 0, a
jitter of 0, a probability of 0 or an ambient range of [0, 0] leaves that part nominal):
- the Sun (distant lights narrower than nvdiffrast_capture.WIDE_LIGHT_ANGLE_DEG): its direction turned by an angle
  drawn uniformly over the cap of half-angle sun_direction_deg around the recorded direction, its irradiance times a
  log-uniform factor from sun_intensity_scale;
- the wide fill lights and the Inspector's lamps: irradiance or intensity times a log-uniform factor each;
- the fill lights' specular weight: times U(fill_specular_scale). On the Raster a metal's colour away from the Sun's
  highlight is the fills' specular lobe, which their 10 degree width keeps broad whatever the roughness: that is why
  the primary mirror (metallic gold, roughness 0.08) shows gold there while both RTX renderers show it dark or
  reflecting the sunshield. A weight near 0 renders the dark mirror; above 1 a brighter one.
- every light's colour: each channel times 1 + U(-light_color_jitter, light_color_jitter);
- an ambient term: a fraction drawn from ambient_fraction of the brightest distant light's mean irradiance over pi;
- every material input that is not read from a texture: roughness times a log-uniform factor (kept between
  roughness_floor and 1),
  metallic replaced by U(0, 1) with probability metallic_resample_p, base colour times a log-uniform brightness and a
  per-channel jitter (clamped to [0, 1]). Inputs read from a texture keep it; on JWST only the Inspector's parts are
  textured, and their pixels are ignored by the loss and the scores.
- the exposure: the calibrated gain times a log-uniform factor from exposure_scale.

Geometry, the camera and the family mask never change, so every variant shares the nominal Raster frame's
component_ids.png. The Renderer is restored after every variant, so nothing leaks into the next variant or frame, and
a configuration that randomizes nothing renders the nominal frame bit for bit.

A draw comes from np.random.default_rng([seed, crc32(capture_run_id), frame_id, variant]): independent of the frame
order, of which frames are rendered and of how many variants were rendered before. Every light and material consumes
the same count of numbers whatever the ranges, so narrowing one range never moves the other draws.

Outputs per flight, in a new directory: frame_<id:06d>/rgb_raster_dr<k:02d>.png for variants k = 1..K (tone-mapped
like the nominal frame), randomization_index.jsonl (one row per frame and variant: the draw, the file, its sha256 and
image checks) and report.json. Runs in the raster-nvdiffrast python ($RASTER_PYTHON) from the package root:
    python -m G2_benchmark.raster.randomize --source <captures>/sources/capture_<id> \
        --material-stage <raster>/<capture_run_id>/material_nm/raster_material_stage.usdc \
        --calibration <light_calibration.json> --variants 4 --seed 50 --output <new directory>
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
import traceback
from typing import Any
import zlib

import numpy as np

from autonomous.evaluation.artifact_io import atomic_json
from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.raster import nvdiffrast_capture as arm
from G2_benchmark.raster import render_flight as rf
from G2_benchmark.raster.families import FAMILY_IDS, IGNORE_ID


# ========================================================================================================
# CONFIGURATION
# ========================================================================================================
SCHEMA = "g3-raster-randomization-v1"
REPORT_SCHEMA = "g3-raster-randomized-report-v1"
INDEX_SCHEMA = "g3-raster-randomized-index-v1"
INDEX_NAME = "randomization_index.jsonl"
REPORT_NAME = "report.json"
VARIANT_FILE = "rgb_raster_dr{variant:02d}.png"
DEFAULT_RANDOMIZATION = {
    "schema": SCHEMA,
    "sun_direction_deg": 30.0,
    "sun_intensity_scale": [0.5, 2.0],
    "fill_intensity_scale": [0.25, 2.0],
    "fill_specular_scale": [0.0, 1.5],
    "lamp_intensity_scale": [0.25, 2.0],
    "light_color_jitter": 0.1,
    "ambient_fraction": [0.0, 0.05],
    "roughness_scale": [0.1, 2.0],
    "roughness_floor": 0.035,
    "metallic_resample_p": 0.3,
    "base_color_scale": [0.25, 1.5],
    "base_color_jitter": 0.15,
    "exposure_scale": [1.0, 1.0],
}
# Positive [low, high] ranges drawn log-uniformly.
SCALE_KEYS = ("sun_intensity_scale", "fill_intensity_scale", "lamp_intensity_scale", "roughness_scale",
              "base_color_scale", "exposure_scale")
MATERIAL_INPUTS = ("roughness", "metallic", "diffuseColor")
# The Raster's GGX lobe needs alpha^2 = roughness^4 well above float32's half-step at 1.0 (6e-8): below about
# roughness 0.0316 the term n.h^2 (alpha^2 - 1) + 1 rounds to 0 at a highlight's centre and the pixel turns NaN
# (a randomized mirror at roughness 0.0088 did, 2026-10-31). A randomized roughness never goes below the floor; a
# factor of exactly 1 keeps the nominal value, whatever it is.
ROUGHNESS_FLOOR_MIN = 0.032


def load_randomization(randomization=None) -> dict:
    """The ranges with DEFAULT_RANDOMIZATION filling the gaps, each checked, plus the file and a digest of the values.

    randomization is a JSON path, a mapping or None (the defaults). Unknown keys and another schema are refused.
    """
    path, source = None, {}
    if isinstance(randomization, (str, Path)):
        path = Path(randomization)
        source = json.loads(path.read_text(encoding="utf-8"))
    elif randomization is not None:
        source = dict(randomization)
    if source.get("schema", SCHEMA) != SCHEMA:
        raise ValueError(f"randomization schema must be {SCHEMA}, not {source.get('schema')!r}")
    unknown = sorted(set(source) - set(DEFAULT_RANDOMIZATION) - {"file", "sha256"})
    if unknown:
        raise ValueError(f"unknown randomization keys: {unknown}")
    values = {key: source.get(key, default) for key, default in DEFAULT_RANDOMIZATION.items()}
    for key in SCALE_KEYS:
        low, high = _pair(values[key], key)
        if not 0 < low <= high:
            raise ValueError(f"{key} must be [low, high] with 0 < low <= high, not {values[key]}")
        values[key] = [low, high]
    low, high = _pair(values["ambient_fraction"], "ambient_fraction")
    if not 0 <= low <= high:
        raise ValueError(f"ambient_fraction must be [low, high] with 0 <= low <= high, not {values['ambient_fraction']}")
    values["ambient_fraction"] = [low, high]
    low, high = _pair(values["fill_specular_scale"], "fill_specular_scale")
    if not 0 <= low <= high:
        raise ValueError(f"fill_specular_scale must be [low, high] with 0 <= low <= high, not "
                         f"{values['fill_specular_scale']}")
    values["fill_specular_scale"] = [low, high]
    for key, upper in (("sun_direction_deg", 90.0), ("light_color_jitter", 1.0), ("base_color_jitter", 1.0)):
        if not _finite(values[key]) or not 0 <= values[key] < upper:
            raise ValueError(f"{key} must be a number in [0, {upper:g}), not {values[key]!r}")
        values[key] = float(values[key])
    if not _finite(values["roughness_floor"]) or not ROUGHNESS_FLOOR_MIN <= values["roughness_floor"] <= 1:
        raise ValueError(f"roughness_floor must be in [{ROUGHNESS_FLOOR_MIN}, 1], not {values['roughness_floor']!r}")
    values["roughness_floor"] = float(values["roughness_floor"])
    if not _finite(values["metallic_resample_p"]) or not 0 <= values["metallic_resample_p"] <= 1:
        raise ValueError(f"metallic_resample_p must be in [0, 1], not {values['metallic_resample_p']!r}")
    values["metallic_resample_p"] = float(values["metallic_resample_p"])
    digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()
    return {**values, "file": None if path is None else str(path), "sha256": digest}


# ========================================================================================================
# ONE VARIANT'S DRAW
# ========================================================================================================
def variant_rng(seed: int, capture_run_id: str, frame_id: int, variant: int) -> np.random.Generator:
    """The generator of one (flight, frame, variant); see the module docstring."""
    return np.random.default_rng([int(seed), zlib.crc32(str(capture_run_id).encode("utf-8")), int(frame_id),
                                  int(variant)])


def light_kind(light: dict) -> str:
    """'sun' (a narrow distant light), 'fill' (a wide distant light) or 'lamp' (a sphere light)."""
    if light["type"] != "distant":
        return "lamp"
    return "sun" if light["angle_deg"] < arm.WIDE_LIGHT_ANGLE_DEG else "fill"


def draw_variant(config: dict, lights: list[dict], materials: list[dict], rng: np.random.Generator) -> dict:
    """One variant's lights, materials, ambient fraction and exposure factor (JSON-ready), in the Renderer's order.

    Per light seven numbers (cap position, azimuth, intensity, specular, three colour channels), per material seven
    (roughness, metallic choice and value, brightness, three colour channels), then ambient and exposure. Every value
    is a Python float, so a draw shades in float32 like the nominal constants.
    """
    drawn_lights = []
    for light in lights:
        cap, azimuth, intensity, specular = rng.random(4)
        colour = rng.random(3)
        kind = light_kind(light)
        entry = {"prim": light["prim"], "kind": kind,
                 "intensity_scale": _log_uniform(intensity, config[f"{kind}_intensity_scale"]),
                 "color_scale": [float(1.0 + config["light_color_jitter"] * (2.0 * value - 1.0)) for value in colour]}
        if kind == "sun":
            entry.update(turn_deg=_cap_angle_deg(cap, config["sun_direction_deg"]), azimuth_deg=float(360.0 * azimuth))
        if kind == "fill":
            low, high = config["fill_specular_scale"]
            entry["specular_scale"] = float(low + (high - low) * specular)
        drawn_lights.append(entry)
    drawn_materials = []
    for index, material in enumerate(materials):
        roughness, metallic_choice, metallic, brightness = rng.random(4)
        colour = rng.random(3)
        textured = set(material["textures"])
        entry = {"index": index}
        if "roughness" not in textured:
            nominal = float(material["roughness"])
            factor = _log_uniform(roughness, config["roughness_scale"])
            entry["roughness"] = (nominal if factor == 1.0 else
                                  min(max(nominal * factor, config["roughness_floor"]), max(1.0, nominal)))
        if "metallic" not in textured:
            entry["metallic"] = (float(metallic) if metallic_choice < config["metallic_resample_p"]
                                 else float(material["metallic"]))
        if "diffuseColor" not in textured:
            gain = _log_uniform(brightness, config["base_color_scale"])
            jitter = config["base_color_jitter"]
            entry["base_color"] = [float(min(max(float(c) * gain * (1.0 + jitter * (2.0 * u - 1.0)), 0.0), 1.0))
                                   for c, u in zip(material["diffuseColor"][:3], colour, strict=True)]
        drawn_materials.append(entry)
    ambient, exposure = rng.random(2)
    low, high = config["ambient_fraction"]
    return {"lights": drawn_lights, "materials": drawn_materials, "ambient_fraction": float(low + (high - low) * ambient),
            "exposure_scale": _log_uniform(exposure, config["exposure_scale"])}


def turned(direction, turn_deg: float, azimuth_deg: float) -> np.ndarray:
    """direction turned by turn_deg toward the azimuth azimuth_deg of a frame perpendicular to it (unit length)."""
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    first = np.cross(direction, helper)
    first /= np.linalg.norm(first)
    second = np.cross(direction, first)
    turn, azimuth = math.radians(turn_deg), math.radians(azimuth_deg)
    out = math.cos(turn) * direction + math.sin(turn) * (math.cos(azimuth) * first + math.sin(azimuth) * second)
    return out / np.linalg.norm(out)


# ========================================================================================================
# APPLYING A DRAW TO AN OPEN RENDERER, AND RESTORING IT
# ========================================================================================================
class Randomizer:
    """Applies one draw to a posed nvdiffrast_capture.Renderer and restores the nominal state afterwards.

    It works on the Renderer's per-light states, shadow maps, material columns and lighting constants, the same
    objects set_frame and _shade use. apply() is called after set_frame and restore() before the next set_frame; the
    nominal objects are put back (not recomputed), so a restored Renderer renders exactly as before apply().
    """

    def __init__(self, renderer):
        self.renderer = renderer
        self.saved: dict[str, Any] | None = None

    def apply(self, draw: dict) -> None:
        renderer = self.renderer
        if self.saved is not None:
            raise RuntimeError("restore the previous variant before applying another")
        if [entry["prim"] for entry in draw["lights"]] != [light["prim"] for light in renderer.lights]:
            raise ValueError("the draw's lights are not this Renderer's lights")
        if len(draw["materials"]) != len(renderer.materials):
            raise ValueError("the draw's materials are not this Renderer's materials")
        self.saved = {"states": [dict(state) for state in renderer.light_state],
                      "shadows": [(shadow, shadow.get("inspector")) for shadow in renderer.shadows],
                      "materials": (renderer.mat_diffuse, renderer.mat_roughness, renderer.mat_metallic),
                      "ambient": renderer.lighting["ambient_rgb"],
                      "specular": [light["specular"] for light in renderer.lights]}
        turned_any = False
        for index, (light, entry) in enumerate(zip(renderer.lights, draw["lights"], strict=True)):
            state = renderer.light_state[index]
            key = "irradiance" if light["type"] == "distant" else "intensity"
            factor = entry["intensity_scale"] * np.asarray(entry["color_scale"], dtype=np.float64)
            if not np.all(factor == 1.0):
                state[key] = state[key] * renderer._tensor(factor)
            if entry.get("specular_scale", 1.0) != 1.0:
                light["specular"] = light["specular"] * entry["specular_scale"]
            if entry.get("turn_deg", 0.0) > 0.0:
                toward = turned(state["toward_np"], entry["turn_deg"], entry["azimuth_deg"])
                state.update(toward_np=toward, toward=renderer._tensor(toward))
                renderer.shadows[index] = renderer._light_shadows(light, state, renderer.tri_static)
                turned_any = True
        if turned_any:
            renderer._update_inspector_shadows()
        self._apply_materials(draw["materials"])
        if draw["ambient_fraction"] > 0.0:
            reference = max((float(np.mean(saved["irradiance"].cpu().numpy()))
                             for light, saved in zip(renderer.lights, self.saved["states"], strict=True)
                             if light["type"] == "distant"), default=0.0)
            extra = float(draw["ambient_fraction"]) * reference / math.pi
            renderer.lighting["ambient_rgb"] = tuple(float(value) + extra for value in self.saved["ambient"])

    def restore(self) -> None:
        renderer, saved = self.renderer, self.saved
        if saved is None:
            return
        for state, nominal in zip(renderer.light_state, saved["states"], strict=True):
            state.clear()
            state.update(nominal)
        for index, (shadow, inspector) in enumerate(saved["shadows"]):
            renderer.shadows[index] = shadow
            if "inspector" in shadow:
                shadow["inspector"] = inspector
        renderer.mat_diffuse, renderer.mat_roughness, renderer.mat_metallic = saved["materials"]
        renderer.lighting["ambient_rgb"] = saved["ambient"]
        for light, specular in zip(renderer.lights, saved["specular"], strict=True):
            light["specular"] = specular
        self.saved = None

    def _apply_materials(self, entries: list[dict]) -> None:
        renderer = self.renderer
        diffuse, roughness, metallic = renderer.mat_diffuse, renderer.mat_roughness, renderer.mat_metallic
        changed = {"diffuse": False, "roughness": False, "metallic": False}
        new_diffuse, new_roughness, new_metallic = diffuse.clone(), roughness.clone(), metallic.clone()
        for entry, material in zip(entries, renderer.materials, strict=True):
            index = entry["index"]
            if "roughness" in entry and entry["roughness"] != material["roughness"]:
                new_roughness[index] = entry["roughness"]
                changed["roughness"] = True
            if "metallic" in entry and entry["metallic"] != material["metallic"]:
                new_metallic[index] = entry["metallic"]
                changed["metallic"] = True
            if "base_color" in entry and list(entry["base_color"]) != [float(c) for c in material["diffuseColor"][:3]]:
                new_diffuse[index] = renderer._tensor(entry["base_color"])
                changed["diffuse"] = True
        if changed["diffuse"]:
            renderer.mat_diffuse = new_diffuse
        if changed["roughness"]:
            renderer.mat_roughness = new_roughness
        if changed["metallic"]:
            renderer.mat_metallic = new_metallic


# ========================================================================================================
# FLIGHT DRIVER: EVERY FRAME, K VARIANTS, ONE PNG EACH
# ========================================================================================================
WRITER_THREADS = rf.WRITER_THREADS
MAX_PENDING = 2 * WRITER_THREADS


def render_randomized(material_stage, source_dir, out_dir, *, variants: int, seed: int, randomization=None,
                      calibration=None, frames=None, ssaa: int = 2, near_m: float = 0.1,
                      allow_calibration_normal_maps_mismatch: bool = False, source_rows=None) -> dict:
    """Render variants 1..variants of the selected frames (default all) of one capture source into a new out_dir.

    The source, material stage and calibration are read and checked exactly as render_flight does, so the nominal
    frame of the same settings is this run with randomization switched off. source_rows, a (manifest, rows) pair,
    renders those rows instead of the source's recorded frames: poses that were never flown, such as a viewpoint
    atlas built on a template capture (the manifest still binds the material stage and the calibration checks). If
    the loop fails, report.json records the failure and the variants finished so far before the error is re-raised.
    """
    started_utc, started = rf._utc_now(), time.perf_counter()
    if int(variants) < 1:
        raise ValueError(f"variants must be at least 1, not {variants}")
    material_stage, source_dir, out_dir = Path(material_stage), Path(source_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Randomized Raster output directory is not empty: {out_dir}")
    config = load_randomization(randomization)
    resolved = rf.load_calibration(calibration)
    manifest, rows = rf.load_source(source_dir) if source_rows is None else source_rows
    rows = rf._select_frames(rows, frames)
    poses, inspector_prim = rf.flight_inputs(rows, source_dir)
    receipt = rf.material_receipt(material_stage, manifest)
    calibration_check = rf.calibration_normal_maps(resolved, receipt["normal_maps"], calibrated=calibration is not None,
                                                   allow_mismatch=allow_calibration_normal_maps_mismatch)
    width, height = (int(value) for value in manifest["resolution"])
    scene, renderer, loaded = rf.open_renderer(material_stage, inspector_prim, ssaa=ssaa,
                                               lighting={key: resolved[key] for key in arm.DEFAULT_LIGHTING},
                                               normal_maps=receipt["normal_maps"])
    capture_run_id = manifest["capture_run_id"]
    print(f"[G3 raster DR] source={source_dir} frames={len(poses)} variants={variants} seed={seed} "
          f"px={width}x{height} ssaa={ssaa} lights={len(scene['lights'])} materials={len(scene['materials'])} "
          f"randomization={config['file'] or 'defaults'} sha256={config['sha256'][:12]} "
          f"calibration={resolved['file'] or 'defaults'}", flush=True)
    run = {
        "schema": REPORT_SCHEMA, "renderer": renderer.model(), "implementation": {
            **rf._implementation(), "randomize": {"path": str(Path(__file__).resolve()), "sha256": file_sha256(__file__)}},
        "source": {"dir": str(source_dir), "capture_run_id": capture_run_id,
                   "source_flight_id": manifest["source_flight_id"], "scene_sha256": manifest["scene_sha256"],
                   "lighting_state_sha256": rows[0]["lighting_state_sha256"]},
        "material_stage": {"path": str(material_stage), **{key: receipt[key] for key in rf.RECEIPT_KEYS},
                           "calibration_normal_maps": calibration_check},
        "output": {"dir": str(out_dir), "index": INDEX_NAME, "variant_file": VARIANT_FILE},
        "randomization": config, "variants": int(variants), "seed": int(seed), "resolution": [width, height],
        "ssaa": ssaa, "near_m": near_m, "calibration": resolved, "environment": rf._environment(),
        "device": loaded["device"], "scene": rf._scene_summary(scene), "started_utc": started_utc,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    render_started = time.perf_counter()
    try:
        _render_variants(renderer, Randomizer(renderer), scene, poses, rows, out_dir, records, config=config,
                         variants=int(variants), seed=int(seed), capture_run_id=capture_run_id, width=width,
                         height=height, near_m=near_m, calibration=resolved)
    except Exception as error:
        atomic_json(out_dir / REPORT_NAME, {
            **run, "status": "failed", "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(), "images": len(records), "finished_utc": rf._utc_now()},
            nonfinite="error")
        raise
    peaks = [value for value in (loaded["peak_allocated_mib"], *(record["peak_allocated_mib"] for record in records))
             if value is not None]
    report = {**run, "status": "complete", "images": len(records),
              "frames": {"count": len(poses), "ids": [pose["frame_id"] for pose in poses]},
              "timing": {"extract_s": loaded["extract_s"], "upload_s": loaded["upload_s"],
                         "render_s": time.perf_counter() - render_started, "elapsed_s": time.perf_counter() - started,
                         "peak_allocated_mib": max(peaks) if peaks else None,
                         "median_ms": {key: float(np.median([record["timings"][key] for record in records]))
                                       for key in ("shading_ms", "write_ms")}},
              "finished_utc": rf._utc_now()}
    atomic_json(out_dir / REPORT_NAME, report, nonfinite="error")
    return report


def _render_variants(renderer, randomizer: Randomizer, scene: dict, poses: list[dict], rows: list[dict],
                     out_dir: Path, records: list[dict], *, config: dict, variants: int, seed: int,
                     capture_run_id: str, width: int, height: int, near_m: float, calibration: dict) -> None:
    """Pose each frame once, then draw, apply, render, restore and queue the write of each variant in turn."""
    total = len(poses) * variants
    with ThreadPoolExecutor(WRITER_THREADS) as pool, (out_dir / INDEX_NAME).open("w", encoding="utf-8") as index:
        pending: deque[Future] = deque()
        try:
            for pose, row in zip(poses, rows, strict=True):
                posed = rf.pose_frame(renderer, pose, scene, width, height, near_m)
                frame_dir = out_dir / f"frame_{pose['frame_id']:06d}"
                frame_dir.mkdir()
                for variant in range(1, variants + 1):
                    draw = draw_variant(config, renderer.lights, renderer.materials,
                                        variant_rng(seed, capture_run_id, pose["frame_id"], variant))
                    rf._reset_peak(renderer.device)
                    randomizer.apply(draw)
                    try:
                        result = renderer.render(posed["view"], width, height, posed["near"], posed["far"],
                                                 gain=calibration["exposure_gain"] * draw["exposure_scale"])
                    finally:
                        randomizer.restore()
                    record = {"schema": INDEX_SCHEMA, "capture_run_id": capture_run_id,
                              "source_flight_id": row["frame"]["source_flight_id"], "frame_id": pose["frame_id"],
                              "variant": variant, "file": f"{frame_dir.name}/{VARIANT_FILE.format(variant=variant)}",
                              "draw": draw, "hdr_max": float(result["hdr"].max()),
                              "peak_allocated_mib": rf._peak_mib(renderer.device),
                              "timings": {"shading_ms": result["timing"]["shading_pass_ms"]}}
                    pending.append(pool.submit(_write_variant, out_dir, record, result["hdr"].cpu().numpy(),
                                               result["mask"].cpu().numpy(), calibration["tone"]))
                    if len(pending) > MAX_PENDING:
                        records.append(_finish(pending.popleft(), index, len(records) + 1, total))
            while pending:
                records.append(_finish(pending.popleft(), index, len(records) + 1, total))
        finally:
            for future in pending:
                future.cancel()


def _write_variant(out_dir: Path, record: dict, hdr: np.ndarray, mask: np.ndarray, tone: dict) -> dict:
    """Tone-map and write one variant's PNG on a writer thread; complete its record with the file hash and checks."""
    from PIL import Image

    started = time.perf_counter()
    if not np.isfinite(hdr).all():
        raise RuntimeError(f"frame {record['frame_id']} variant {record['variant']}: "
                           f"{int((~np.isfinite(hdr)).any(axis=-1).sum())} pixels are not finite")
    known = [*FAMILY_IDS.values(), IGNORE_ID]
    if not np.isin(mask, known).all():
        raise RuntimeError(f"frame {record['frame_id']}: Raster mask holds IDs outside the family table")
    ldr = rf.tone_map(hdr, tone)
    path = out_dir / record["file"]
    Image.fromarray(ldr).save(path, compress_level=rf.PNG_COMPRESS_LEVEL)
    foreground = mask != 0
    pixels = int(foreground.sum())
    clipped = int(((ldr == 255).any(axis=-1) & foreground).sum())
    black = int(((ldr == 0).all(axis=-1) & foreground).sum())
    return {**record, "sha256": file_sha256(path), "foreground_pixels": pixels,
            "foreground_clipped_fraction": clipped / pixels if pixels else None,
            "foreground_black_fraction": black / pixels if pixels else None,
            "timings": {**record["timings"], "write_ms": (time.perf_counter() - started) * 1e3}}


def _finish(future: Future, index, number: int, total: int) -> dict:
    record = future.result()
    index.write(json.dumps(record, allow_nan=False) + "\n")
    index.flush()
    print(f"[G3 raster DR] {number}/{total} frame_id={record['frame_id']} variant={record['variant']} "
          f"shading={record['timings']['shading_ms']:.0f}ms write={record['timings']['write_ms']:.0f}ms "
          f"clipped={record['foreground_clipped_fraction']} black={record['foreground_black_fraction']}", flush=True)
    return record


# ========================================================================================================
# HELPERS AND CLI
# ========================================================================================================
def _pair(value, key: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(_finite(item) for item in value):
        raise ValueError(f"{key} must be a [low, high] pair of numbers, not {value!r}")
    return float(value[0]), float(value[1])


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _log_uniform(u: float, bounds) -> float:
    low, high = bounds
    if low == high:
        return float(low)
    return float(math.exp(math.log(low) + float(u) * (math.log(high) - math.log(low))))


def _cap_angle_deg(u: float, half_angle_deg: float) -> float:
    """An angle from the centre of a spherical cap, uniform over the cap's area."""
    if half_angle_deg <= 0.0:
        return 0.0
    cosine = 1.0 - float(u) * (1.0 - math.cos(math.radians(half_angle_deg)))
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="capture source directory (sources/capture_<id>)")
    parser.add_argument("--material-stage", type=Path, required=True, help="raster_material_stage.usdc for that source")
    parser.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--variants", type=int, required=True, help="randomized variants per frame (1 or more)")
    parser.add_argument("--seed", type=int, required=True, help="randomization seed (the project seed by convention)")
    parser.add_argument("--randomization", type=Path, help=f"{SCHEMA} JSON (default: DEFAULT_RANDOMIZATION)")
    parser.add_argument("--calibration", type=Path, help=f"{rf.CALIBRATION_SCHEMA} JSON (default: uncalibrated)")
    parser.add_argument("--frames", type=int, nargs="+", help="frame IDs to render (default: every captured frame)")
    parser.add_argument("--ssaa", type=int, default=2, help="supersampling per axis for shading (default 2)")
    parser.add_argument("--near-m", type=float, default=0.1, help="Raster near clipping plane in metres (default 0.1)")
    parser.add_argument("--allow-calibration-normal-maps-mismatch", action="store_true",
                        help="accept a calibration fitted with the other normal-map choice (recorded in the report)")
    args = parser.parse_args(argv)
    report = render_randomized(args.material_stage, args.source, args.output, variants=args.variants, seed=args.seed,
                               randomization=args.randomization, calibration=args.calibration, frames=args.frames,
                               ssaa=args.ssaa, near_m=args.near_m,
                               allow_calibration_normal_maps_mismatch=args.allow_calibration_normal_maps_mismatch)
    print(f"[G3 raster DR] {report['status']}: {report['images']} images in {report['timing']['elapsed_s']:.1f} s, "
          f"peak {report['timing']['peak_allocated_mib']} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
