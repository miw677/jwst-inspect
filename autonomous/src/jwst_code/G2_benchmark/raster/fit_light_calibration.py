"""Fit the Raster light calibration to RTX single-light HdrColor renders of the same recorded views.

Each RTX calibration run (G2_benchmark.raster.rtx_calibration) names its capture source (completed.json, or
settings.json for a run that stopped early) and holds frames/<frame_id:06d>/<case>__hdr.npy for every case; a frame
counts once its summary.json exists, whose live check against the original photo is copied into the report, so a run
that stopped still gives its finished frames. Per source, the Raster material stage <raster root>/<capture_run_id>/
material is required (another folder with --material-name, by default material_nm with --normal-maps, whose receipt
must then hold normal_maps true; built first with --build-materials, under the render jobs' lock) and opened through
its receipt, and one Renderer is built with neutral light constants: exposure gain 1, every distant light at
intensity x 2^exposure x colour (k_norm 1 for normalize true and false) and every lamp at 1 candela x colour. Those
constants combine only for a normalize=true sun, normalize=false fills and alike lamps, so another light set is
refused. Each frame is posed once and rendered with no light (its emission baseline, as RTX 'none') and once per
light key alone. The calibration records the stage folder and its normal-map choice, which render_flight checks.

The comparison uses interior matte pixels: component GT families (default structure, sunshield, bus, solar_array,
antenna, sensor, mli; never background, mirror, inspector or 255) where the Raster family is the same over the
pixel's 3 x 3 neighbourhood in both masks, so silhouettes and class edges blended by supersampling stay out. A frame
whose GT matte agrees with the Raster mask on less than min_aligned_fraction of its pixels is skipped (a pose or
optics error). Net signals are the RTX case minus 'none' and the Raster light minus its baseline. A pixel is kept
when the Raster luma exceeds min_signal x its median positive value over the matte and the RTX luma exceeds
min_signal x its median positive value over those Raster-lit pixels. The ratio RTX / Raster gives per light and frame
a median k with p25/p75, counts and per-class medians; an evenly strided sample of each frame's ratios pools the
frames per light. The fit then sets
  exposure_gain               k_sun, from the frames named with --sun-frames <run>:<frame>, or else from the frames
                              where the sun holds at least min_sun_share of the RTX single-light signal (refused
                              when a named frame fails or no frame qualifies);
  distant_unnormalized_factor median over the fills of k_fill / k_sun;
  lamp_intensity_mode         {'candela': median over the lamps of k_lamp / k_sun}, each lamp pooling its frames with
                              at least min_lamp_frame_pixels kept, marked weak below min_lamp_pixels in all;
and no ambient. A run frame whose single lights do not add up to its 'all_repeat' case (CONSISTENCY_RANGE) is left out.
The tone is the live photos' curve, fitted from the original RT images against the RTX 'all_repeat' HDR of the
consistent frames (the Replicator pair itself is a linear clip, the viewport capture of the flights is not); without
such frames it stays linear_clip. It writes <output>/light_calibration.json
(g3-raster-light-calibration-v1, checked with render_flight.load_calibration) and <output>/fit_report.json with every
statistic; a refused fit writes only the report (exit code 2). An output that holds anything is refused, so nothing
is overwritten.

Usage from the package root in the Raster python ($RASTER_PYTHON) on one GPU (G2_benchmark/sbatch/
fit_light_calibration.sbatch builds missing material stages first):
  python -m G2_benchmark.raster.fit_light_calibration --runs <rtx_calibration>/<run> ... --output DIR \
      [--sun-frames <run>:<frame> ...] [--normal-maps] [--material-name NAME]
  python -m G2_benchmark.raster.fit_light_calibration --runs <run> ... --list-sources   (capture id and source)
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

from autonomous.evaluation.artifact_io import atomic_json
from G2_benchmark.capture.material_stage import RECEIPT_FILE, STAGE_FILE, recover_preview_materials
from G2_benchmark.capture.source_index import file_sha256, load_source
from G2_benchmark.raster import families, light_keys, nvdiffrast_capture as arm, render_flight
from G2_benchmark.raster.families import FAMILY_IDS, IGNORE_ID
from G2_benchmark.raster.light_keys import FILL_KEYS, LAMP_KEYS, LIGHT_KEYS
from G2_benchmark.raster.render_flight import (CALIBRATION_SCHEMA, flight_inputs, light_subset, load_calibration,
                                               material_receipt, open_renderer, pose_frame, tone_map)


# ========================================================================================================
# CONTRACT: RTX RUN LAYOUT, OUTPUT FILES, NEUTRAL LIGHTING AND FIT THRESHOLDS
# ========================================================================================================
FIT_SCHEMA = "g3-raster-light-fit-v1"
CALIBRATION_FILE = "light_calibration.json"
REPORT_FILE = "fit_report.json"
# The run layout rtx_calibration writes (a test keeps RTX_SCHEMA equal to rtx_calibration.SCHEMA).
RTX_SCHEMA = "g3-rtx-calibration-v1"
RTX_SETTINGS = "settings.json"
RTX_COMPLETED = "completed.json"
RTX_TOGGLE = "light_toggle.json"
RTX_SUMMARY = "summary.json"
RTX_NONE_CASE = "none"
# Material stage folders below <raster root>/<capture_run_id>/, as render_flight.sbatch names them.
MATERIAL_NAME = "material"
NORMAL_MAP_MATERIAL_NAME = "material_nm"
LIVE_CHECK_KEYS = ("mad", "mean_signed", "psnr_db")   # of summary.json's live_check (rtx_calibration.ldr_comparison)
# Raster light constants for the fit: every light at its raw scale, so each RTX / Raster ratio is that light's factor.
NEUTRAL_LIGHTING = {"distant_unnormalized_factor": 1.0, "lamp_intensity_mode": {"candela": 1.0},
                    "ambient_rgb": (0.0, 0.0, 0.0)}
MATTE_CLASSES = ("structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")
# Never matte: no surface, a specular mirror, and Inspector meshes, which are IGNORE in the Raster mask.
EXCLUDED_CLASSES = ("background", "mirror", "inspector")
# Lamp fields that must agree for one candela to stand for every lamp (the Raster applies each lamp's own colour).
LAMP_MATCH_FIELDS = ("photometric_power", "cone_angle_deg", "cone_softness", "intensity", "exposure", "normalize")
CLASS_NAMES = {class_id: name for name, class_id in FAMILY_IDS.items()}
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)   # Rec. 709 luminance of linear RGB
MIN_SIGNAL = 0.1             # kept pixels exceed this fraction of the median positive luma (Raster, then RTX)
MIN_SUN_SHARE = 0.1          # sun share of a frame's RTX single-light signal for the frame to set the exposure gain
MIN_PIXELS = 1000            # kept pixels for a frame to count toward the sun or a fill
MIN_LAMP_FRAME_PIXELS = 200  # kept pixels for a frame to count toward a lamp
MIN_LAMP_PIXELS = 20000      # kept pixels over all frames below which a lamp is marked weak
MIN_ALIGNED_FRACTION = 0.8   # GT matte pixels the Raster mask must agree with for a frame to be measured
SAMPLES_PER_FRAME = 100000   # strided ratio sample per frame and light, so no frame dominates a pooled estimate
# The RTX 'all' case renders first at a new pose and can still carry the previous pose's accumulation; 'all_repeat'
# renders last. In the first frame of a run the single lights also came out about 8 x darker than 'all_repeat'
# (jobs 25477/25478, frames 5 and 16), so a frame enters the fit only when its single lights add up to it.
REFERENCE_CASE = "all_repeat"
CONSISTENCY_RANGE = (0.8, 1.25)   # median over lit matte pixels of sum(single nets) / (reference - none)
# The live photos were captured through the viewport's tone-mapped output, which the RTX calibration's Replicator
# HdrColor/LDR pair does not show; the Raster tone is therefore fitted from live LDR against RTX reference HDR.
TONE_BINS = 64
TONE_HDR_FLOOR = 1e-3        # HDR below this counts as black when the curve's zero point is measured
TONE_MIN_BIN_PIXELS = 200
TONE_SAMPLES_PER_FRAME = 200000


class FitRefused(ValueError):
    """The measurements give no calibration; fit_report.json records why and the command line exits with code 2."""


class NoStrongSunError(FitRefused):
    """No frame sets the exposure gain: a named sun frame failed, or no frame has a strong enough sun signal."""


# ========================================================================================================
# FIT: RUNS, ONE RENDERER PER SOURCE, LIGHT-SET CHECK, CONSTANTS, CALIBRATION AND REPORT
# ========================================================================================================
def fit_light_calibration(runs: Sequence[Any], output: Any, *, raster_root: Any = None,
                          classes: Sequence[str] = MATTE_CLASSES, sun_frames: Sequence[Any] | None = None,
                          min_signal: float = MIN_SIGNAL, min_sun_share: float = MIN_SUN_SHARE,
                          min_pixels: int = MIN_PIXELS, min_lamp_pixels: int = MIN_LAMP_PIXELS,
                          min_lamp_frame_pixels: int = MIN_LAMP_FRAME_PIXELS,
                          min_aligned_fraction: float = MIN_ALIGNED_FRACTION, ssaa: int = 2, near_m: float = 0.1,
                          build_materials: bool = False, normal_maps: bool = False,
                          material_name: str | None = None) -> dict:
    """Measure every run's single-light cases against the Raster, fit the constants and write both files.

    sun_frames ('<run directory name>:<frame id>' or (run_id, frame_id)) names exactly the frames that set the
    exposure gain; None takes every frame with a strong sun share. normal_maps names what each source's material
    stage (folder material_name, see material_stage_name) must hold. Returns the report. A refused fit (FitRefused:
    every frame skipped, a named sun frame failed or no strong-sun frame) writes fit_report.json with status
    'refused' and raises.
    """
    started_utc, started = _utc_now(), time.perf_counter()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Light fit output must be new or empty: {output}")
    material_name = material_stage_name(material_name, normal_maps)
    records = [read_rtx_run(run) for run in runs]
    # Measurements and frame shares are keyed by the run's directory name, so every name must be distinct.
    if len({record["run_id"] for record in records}) != len(records):
        raise ValueError(f"--runs must name distinct runs: {[record['run_id'] for record in records]}")
    class_ids = matte_class_ids(classes)
    named_sun = None if sun_frames is None else named_sun_frames(sun_frames, records)
    raster_root = Path(raster_root) if raster_root is not None else default_raster_root()
    settings = {"classes": list(classes), "min_signal": min_signal, "min_sun_share": min_sun_share,
                "sun_frames": None if named_sun is None else [_frame_name(*frame) for frame in named_sun],
                "min_pixels": min_pixels, "min_lamp_frame_pixels": min_lamp_frame_pixels,
                "min_lamp_pixels": min_lamp_pixels, "min_aligned_fraction": min_aligned_fraction,
                "samples_per_frame": SAMPLES_PER_FRAME, "luma_weights": list(LUMA_WEIGHTS), "ssaa": ssaa,
                "near_m": near_m, "matte": "GT family in classes, same family over 3 x 3 in the GT and Raster masks",
                "net_signal": "RTX case minus 'none'; Raster light minus its no-light baseline",
                "neutral_lighting": {**NEUTRAL_LIGHTING, "ambient_rgb": list(NEUTRAL_LIGHTING["ambient_rgb"])},
                "exposure_gain_while_measuring": 1.0, "raster_root": str(raster_root),
                "material_name": material_name, "normal_maps": normal_maps}
    sources, frames, measurements = [], [], []
    for source, group in _runs_by_source(records).items():
        record, frame_rows, measured = measure_source(
            source, group, raster_root, class_ids=class_ids, min_signal=min_signal,
            min_aligned_fraction=min_aligned_fraction, ssaa=ssaa, near_m=near_m, build_materials=build_materials,
            normal_maps=normal_maps, material_name=material_name)
        sources.append(record)
        frames += frame_rows
        measurements += measured
    report = {"schema": FIT_SCHEMA, "status": "complete", "settings": settings,
              "runs": [_run_record(record) for record in records], "sources": sources, "frames": frames,
              "implementation": _implementation(), "started_utc": started_utc}
    output.mkdir(parents=True, exist_ok=True)
    try:
        if not measurements:
            skipped = {_frame_name(row["run"], row["frame_id"]): row["skipped"] for row in frames if row["skipped"]}
            raise FitRefused(f"No light was measured: every frame was skipped or shades no RTX case; "
                             f"skipped: {skipped}")
        fit = fit_lights(measurements, sun_frames=named_sun, min_sun_share=min_sun_share, min_pixels=min_pixels,
                         min_lamp_pixels=min_lamp_pixels, min_lamp_frame_pixels=min_lamp_frame_pixels)
    except FitRefused as error:
        _write_new(output / REPORT_FILE, {**report, "status": "refused", "error": str(error),
                                          "measurements": _plain(measurements), "finished_utc": _utc_now(),
                                          "elapsed_s": time.perf_counter() - started})
        raise
    consistent = [(row["run"], row["frame_id"]) for row in frames
                  if not row["skipped"] and (row.get("consistency") or {}).get("checked")]
    tone_fit = fit_live_tone(records, consistent, class_ids)
    calibration = calibration_from_fit(fit, source=_calibration_source(records, fit), tone=tone_fit["tone"],
                                       normal_maps=normal_maps, material_name=material_name)
    resolved = load_calibration(calibration)
    report.update(tone_fit=tone_fit["report"])
    report.update(sun_selection=fit["sun_selection"], fit=fit["fit"], lights=fit["lights"],
                  frame_shares=fit["frames"], measurements=_plain(measurements), calibration=calibration,
                  calibration_defaults_used=resolved["defaults_used"], calibration_file=CALIBRATION_FILE,
                  finished_utc=_utc_now(), elapsed_s=time.perf_counter() - started)
    _write_new(output / CALIBRATION_FILE, calibration)
    _write_new(output / REPORT_FILE, report)
    return report


def measure_source(source_dir: Path, runs: list[dict], raster_root: Path, *, class_ids: Sequence[int],
                   min_signal: float, min_aligned_fraction: float, ssaa: int, near_m: float,
                   build_materials: bool, normal_maps: bool = False,
                   material_name: str = MATERIAL_NAME) -> tuple[dict, list[dict], list[dict]]:
    """Render every needed frame and light of one capture source once and compare it with each run that has it.

    The material stage's receipt must hold the requested normal_maps. Returns the source record (material receipt,
    checked light set, renderer model, lights left out), one row per frame and run (matte, aligned and interior
    pixel counts, the RTX live check and why a frame was skipped) and one measurement per run, measured frame and
    light key.
    """
    manifest, rows = load_source(source_dir)
    for run in runs:
        if run["source_scene_sha256"] != manifest["scene_sha256"]:
            raise ValueError(f"{run['run']}: rendered scene {run['source_scene_sha256']} is not the source's "
                             f"{manifest['scene_sha256']}")
    wanted = sorted({frame_id for run in runs for frame_id in run["frames"]})
    by_id = {row["frame"]["frame_id"]: row for row in rows}
    missing = [frame_id for frame_id in wanted if frame_id not in by_id]
    if missing:
        raise ValueError(f"{source_dir}: RTX frames {missing} are not in the capture source")
    rows = [by_id[frame_id] for frame_id in wanted]
    poses, inspector_prim = flight_inputs(rows, source_dir)
    stage = material_stage(source_dir, manifest, raster_root, build=build_materials, name=material_name,
                           normal_maps=normal_maps)
    receipt = material_receipt(stage, manifest)
    if receipt["normal_maps"] is not bool(normal_maps):
        raise ValueError(f"Material stage {stage} holds normal_maps={receipt['normal_maps']}, not the requested "
                         f"{bool(normal_maps)}")
    keys = [key for key in LIGHT_KEYS if any(key in frame["cases"] for run in runs for frame in run["frames"].values())]

    scene, renderer, loaded = open_renderer(stage, inspector_prim, ssaa=ssaa, lighting=NEUTRAL_LIGHTING,
                                            normal_maps=receipt["normal_maps"])
    lights = light_model(scene)
    shaded, not_shaded = {}, {}
    for key in keys:
        try:
            shaded[key] = light_subset(scene, [key])["prims"][0]
        except ValueError as error:
            not_shaded[key] = str(error)
    width, height = (int(value) for value in manifest["resolution"])
    print(f"[G3 light fit] source={source_dir} runs={len(runs)} frames={wanted} lights={list(shaded)} "
          f"not_shaded={sorted(not_shaded)} extract_s={loaded['extract_s']:.1f} upload_s={loaded['upload_s']:.1f}",
          flush=True)
    frame_rows, measurements = [], []
    for pose, row in zip(poses, rows, strict=True):
        frame_id = pose["frame_id"]
        posed = pose_frame(renderer, pose, scene, width, height, near_m)
        present = [(run, run["frames"][frame_id]) for run in runs if frame_id in run["frames"]]
        # The no-light render gives the frame's emission baseline and its mask, which does not depend on the lights.
        renderer.set_light_subset(())
        baseline = renderer.render(posed["view"], width, height, posed["near"], posed["far"])
        baseline_luma = luma(_host(baseline["color"]))
        labels = _read_png(source_dir / row["source_component_gt"])
        matte = matte_pixels(labels, class_ids, _host(baseline["mask"]))
        aligned = matte["counts"]["aligned_fraction"]
        skipped = None
        if aligned is None or aligned < min_aligned_fraction:
            skipped = (f"the Raster mask agrees with {aligned} of the GT matte pixels, below min_aligned_fraction "
                       f"{min_aligned_fraction:g}")
        consistency = {run["run_id"]: None if skipped else frame_consistency(frame, matte["pixels"])
                       for run, frame in present}
        frame_rows += [{"run": run["run_id"], "capture_run_id": manifest["capture_run_id"], "frame_id": frame_id,
                        **matte["counts"], "raster_baseline_luma_max": float(baseline_luma.max()),
                        "live_check": frame["live_check"], "consistency": consistency[run["run_id"]],
                        "skipped": skipped or _inconsistent(consistency[run["run_id"]])} for run, frame in present]
        if skipped:
            print(f"[G3 light fit] frame={frame_id} skipped: {skipped}", flush=True)
            continue
        for run, _ in present:
            reason = _inconsistent(consistency[run["run_id"]])
            if reason:
                print(f"[G3 light fit] run={run['run_id']} frame={frame_id} skipped: {reason}", flush=True)
        present = [(run, frame) for run, frame in present if not _inconsistent(consistency[run["run_id"]])]
        if not present:
            continue
        rtx_base = {run["run_id"]: _none_hdr(frame) for run, frame in present}
        for key, prim in shaded.items():
            cases = [(run, frame) for run, frame in present if key in frame["cases"]]
            if not cases:
                continue
            renderer.set_light_subset([prim])
            result = renderer.render(posed["view"], width, height, posed["near"], posed["far"])
            raster_luma = luma(_host(result["color"])) - baseline_luma
            for run, frame in cases:
                rtx = rtx_case_hdr(frame, key)
                base = rtx_base[run["run_id"]]
                stats = light_ratio(luma(rtx if base is None else rtx - base), raster_luma, labels,
                                    matte["pixels"], min_signal=min_signal)
                measurements.append({"run": run["run_id"], "capture_run_id": manifest["capture_run_id"],
                                     "frame_id": frame_id, "key": key, "none_subtracted": base is not None,
                                     "live_check": frame["live_check"], **stats})
                print(f"[G3 light fit] run={run['run_id']} frame={frame_id} light={key} k={stats['k']} "
                      f"pixels={stats['pixels']}", flush=True)
    renderer.set_light_subset(None)
    record = {"source": str(source_dir), "capture_run_id": manifest["capture_run_id"],
              "runs": [run["run_id"] for run in runs], "frames": wanted, "material_stage": str(stage),
              "material_receipt": {key: receipt.get(key) for key in render_flight.RECEIPT_KEYS}, "lights": lights,
              "renderer": renderer.model(), "lights_not_shaded": not_shaded, "device": loaded["device"],
              "timing": {"extract_s": loaded["extract_s"], "upload_s": loaded["upload_s"]}}
    del renderer, scene
    _release_device()
    return record, frame_rows, measurements


def light_model(scene: dict) -> dict:
    """Each extracted light's normalize flag, intensity, exposure and colour luma (lamps also their power and cone),
    keyed by light key, after checking that the fitted constants can combine.

    exposure_gain = k_sun holds for a normalize=true sun only, distant_unnormalized_factor reaches every
    normalize=false distant light and one candela stands for the lamps only when they share LAMP_MATCH_FIELDS; any
    other light set is refused.
    """
    lights = {}
    for light in scene["lights"]:
        entry = {"prim": light["prim"], "type": light["type"], "normalize": light["normalize"],
                 "intensity": light["intensity"], "exposure": light["exposure"],
                 "color_luma": float(np.dot(np.asarray(light["color"], dtype=np.float64), LUMA_WEIGHTS))}
        if light["type"] == "sphere":
            entry.update({name: light[name] for name in ("photometric_power", "cone_angle_deg", "cone_softness")})
        lights[light_keys.light_key(light["prim"]) or light["prim"]] = entry
    problems = []
    if "sun" in lights and lights["sun"]["normalize"] is not True:
        problems.append("the sun is normalize=false, so the exposure gain would carry the fill factor")
    problems += [f"{key} is normalize=true, so the fill factor would not reach it" for key in FILL_KEYS
                 if key in lights and lights[key]["normalize"] is not False]
    lamps = [lights[key] for key in LAMP_KEYS if key in lights]
    differing = [name for name in LAMP_MATCH_FIELDS if len({repr(lamp.get(name)) for lamp in lamps}) > 1]
    if differing:
        problems.append(f"the lamps differ in {differing}, so one candela cannot stand for them")
    if problems:
        raise ValueError(f"The fitted light constants would not combine for this light set: {'; '.join(problems)}")
    return lights


def fit_lights(measurements: Sequence[dict], *, sun_frames: Sequence[tuple[str, int]] | None = None,
               min_sun_share: float = MIN_SUN_SHARE, min_pixels: int = MIN_PIXELS,
               min_lamp_pixels: int = MIN_LAMP_PIXELS, min_lamp_frame_pixels: int = MIN_LAMP_FRAME_PIXELS) -> dict:
    """Fit exposure gain, fill factor and lamp candela from per-(run, frame, light) measurements.

    Each frame's light shares are the lights' positive RTX net signals over their sum. The sun pools exactly the
    named sun_frames ((run_id, frame_id); each needs a sun measurement with min_pixels kept pixels), or else the
    frames whose sun share reaches min_sun_share with min_pixels; the share then only annotates named frames. A
    fill pools its frames with min_pixels, a lamp its frames with min_lamp_frame_pixels, weak below min_lamp_pixels
    in all. Each measurement gains its 'share'. Returns 'frames' (shares and sun flags per run and frame),
    'lights' (pooled statistics per key), 'sun_selection' (mode 'explicit' or 'share' and the frames used) and
    'fit' (the constants, their spreads and what stayed unfitted). Raises NoStrongSunError when a named frame
    fails or no frame qualifies.
    """
    shares = light_shares(measurements)
    for measurement in measurements:
        measurement["share"] = shares[(measurement["run"], measurement["frame_id"])].get(measurement["key"])
    if sun_frames is not None:
        mode, sun_pool, problems = "explicit", [], []
        for run, frame_id in sun_frames:
            measurement = _find(measurements, run, frame_id, "sun")
            if measurement is None:
                problems.append(f"{_frame_name(run, frame_id)} has no sun measurement (skipped frame; see 'frames')")
            elif not _qualifies(measurement, min_pixels):
                problems.append(f"{_frame_name(run, frame_id)} kept {measurement['pixels']} sun pixels, fewer than "
                                f"{min_pixels}")
            else:
                sun_pool.append(measurement)
        if problems:
            raise NoStrongSunError(f"Named sun frames refused: {'; '.join(problems)}")
    else:
        mode = "share"
        sun_pool = [m for m in measurements if m["key"] == "sun" and _qualifies(m, min_pixels, min_sun_share)]
        if not sun_pool:
            seen = {_frame_name(m["run"], m["frame_id"]): {"share": m["share"], "pixels": m["pixels"]}
                    for m in measurements if m["key"] == "sun"}
            raise NoStrongSunError(f"No frame has a strong sun signal (sun share >= {min_sun_share:g} of the RTX "
                                   f"single-light signal and >= {min_pixels} kept pixels); measured sun frames: "
                                   f"{seen}. Add RTX frames that face the sun, or name them with --sun-frames.")
    selected = {(m["run"], m["frame_id"]) for m in sun_pool}
    frames = [{"run": run, "frame_id": frame_id, "shares": values,
               "sun_strong": _qualifies(_find(measurements, run, frame_id, "sun"), min_pixels, min_sun_share),
               "sun_selected": (run, frame_id) in selected} for (run, frame_id), values in shares.items()]
    lights = {"sun": pooled_ratio(sun_pool)}
    for key in FILL_KEYS:
        used = [m for m in measurements if m["key"] == key and _qualifies(m, min_pixels)]
        if used:
            lights[key] = pooled_ratio(used)
    for key in LAMP_KEYS:
        used = [m for m in measurements if m["key"] == key and _qualifies(m, min_lamp_frame_pixels)]
        if used:
            lights[key] = {**pooled_ratio(used), "weak": sum(m["pixels"] for m in used) < min_lamp_pixels}
    k_sun = lights["sun"]["k"]
    fills = _relative_to_sun(lights, FILL_KEYS, k_sun)
    lamps = _relative_to_sun(lights, LAMP_KEYS, k_sun)
    unfitted = {}
    if fills["value"] is None:
        unfitted["distant_unnormalized_factor"] = f"no fill reached {min_pixels} kept pixels in any frame"
    if lamps["value"] is None:
        unfitted["lamp_intensity_mode"] = f"no lamp reached {min_lamp_frame_pixels} kept pixels in any frame"
    lamps["weak"] = lamps["value"] is not None and (len(lamps["per_light"]) < len(LAMP_KEYS)
                                                   or any(lights[key]["weak"] for key in lamps["per_light"]))
    sun_ks = [entry["k"] for entry in lights["sun"]["frames"]]
    fit = {"exposure_gain": k_sun,
           "sun": {"k": k_sun, "selection": mode, "frames": len(sun_pool), "frame_k_min": min(sun_ks),
                   "frame_k_max": max(sun_ks), "frame_relative_range": (max(sun_ks) - min(sun_ks)) / k_sun},
           "distant_unnormalized_factor": fills["value"], "fills": fills,
           "lamp_candela": lamps["value"], "lamps": lamps, "unfitted": unfitted}
    sun_selection = {"mode": mode, "frames": [_frame_name(m["run"], m["frame_id"]) for m in sun_pool],
                     "min_sun_share": None if mode == "explicit" else min_sun_share}
    return {"frames": frames, "lights": lights, "sun_selection": sun_selection, "fit": fit, "exposure_gain": k_sun,
            "distant_unnormalized_factor": fills["value"], "lamp_candela": lamps["value"], "lamps_weak": lamps["weak"]}


def calibration_from_fit(fit: dict, *, source: str, normal_maps: bool, material_name: str,
                         tone: dict | None = None) -> dict:
    """The g3-raster-light-calibration-v1 mapping of a fit: the live-photo tone curve when one was fitted (linear
    clip otherwise), no ambient and the material stage it was fitted on (folder and normal-map choice, which
    render_flight compares with its own stage); an unfitted key is left to render_flight's defaults."""
    calibration = {"schema": CALIBRATION_SCHEMA, "source": source, "exposure_gain": float(fit["exposure_gain"]),
                   "ambient_rgb": [0.0, 0.0, 0.0], "tone": tone or {"type": "linear_clip"},
                   "material_normal_maps": bool(normal_maps), "material_name": str(material_name)}
    if fit["distant_unnormalized_factor"] is not None:
        calibration["distant_unnormalized_factor"] = float(fit["distant_unnormalized_factor"])
    if fit["lamp_candela"] is not None:
        calibration["lamp_intensity_mode"] = {"candela": float(fit["lamp_candela"])}
    return calibration


# ========================================================================================================
# PIXEL STATISTICS (NUMPY ONLY): LUMA, MATTE PIXELS, ONE LIGHT'S RATIO, POOLING AND SHARES
# ========================================================================================================
def luma(rgb: Any) -> np.ndarray:
    """Rec. 709 luminance of a linear (H, W, >=3) image as float64."""
    return np.asarray(rgb, dtype=np.float64)[..., :3] @ np.asarray(LUMA_WEIGHTS)


def matte_class_ids(classes: Iterable[str]) -> list[int]:
    """Family IDs of the requested matte classes; refuse an unknown name, an EXCLUDED_CLASSES name or no name."""
    names = list(classes)
    refused = [name for name in names if name not in FAMILY_IDS or name in EXCLUDED_CLASSES]
    if not names or refused:
        raise ValueError(f"Matte classes must be component families other than {', '.join(EXCLUDED_CLASSES)}; "
                         f"refused: {refused}")
    return [FAMILY_IDS[name] for name in names]


def matte_pixels(labels: Any, class_ids: Sequence[int], raster_mask: Any = None) -> dict:
    """The comparison pixels of one frame: GT family among class_ids, the same family in the Raster mask when one is
    given, and the same label over the pixel's 3 x 3 neighbourhood in both masks.

    The neighbourhood test drops silhouettes and class edges, where the supersampled Raster colour blends neighbours
    but each mask holds its pixel centre. Counts: GT matte pixels, those the Raster mask agrees with (and their
    fraction, the frame's alignment) and the interior pixels kept.
    """
    labels = np.asarray(labels)
    labelled = np.isin(labels, class_ids) & (labels != IGNORE_ID)
    aligned = labelled if raster_mask is None else labelled & (np.asarray(raster_mask) == labels)
    pixels = aligned & _uniform_neighbourhood(labels)
    if raster_mask is not None:
        pixels &= _uniform_neighbourhood(np.asarray(raster_mask))
    return {"pixels": pixels, "counts": {"gt_matte_pixels": int(labelled.sum()), "aligned_pixels": int(aligned.sum()),
                                         "aligned_fraction": float(aligned.sum() / labelled.sum())
                                         if labelled.any() else None, "interior_pixels": int(pixels.sum())}}


def light_ratio(rtx_luma: Any, raster_luma: Any, labels: Any, matte: Any, *, min_signal: float = MIN_SIGNAL,
                max_samples: int = SAMPLES_PER_FRAME) -> dict:
    """Ratio RTX / Raster net luma of one light in one frame, over the matte pixels where both carry signal.

    A finite matte pixel is Raster-lit when its Raster luma exceeds min_signal x the median positive Raster luma over
    the matte, and kept when its RTX luma also exceeds min_signal x the median positive RTX luma over the Raster-lit
    pixels; a light that reaches a small region is then judged against its own signal there, not against denoiser
    residue elsewhere. Returns k (median ratio), p25, p75, the kept, Raster-lit and matte pixel counts, both
    reference medians, 'rtx_signal' (the RTX net luma summed over all matte pixels: the light's weight in its frame),
    per_class {family: {pixels, k}} and an evenly strided sample of at most max_samples kept ratios with their
    family IDs, for pooling frames.
    """
    rtx, raster = np.asarray(rtx_luma, dtype=np.float64), np.asarray(raster_luma, dtype=np.float64)
    labels, matte = np.asarray(labels), np.asarray(matte, dtype=bool)
    if not rtx.shape == raster.shape == labels.shape == matte.shape:
        raise ValueError(f"RTX {rtx.shape}, Raster {raster.shape}, label {labels.shape} and matte {matte.shape} "
                         "images differ in size")
    matte = matte & np.isfinite(rtx) & np.isfinite(raster)
    raster_reference = _positive_median(raster[matte])
    lit = np.zeros_like(matte) if raster_reference is None else matte & (raster > min_signal * raster_reference)
    rtx_reference = _positive_median(rtx[lit])
    keep = np.zeros_like(matte) if rtx_reference is None else lit & (rtx > min_signal * rtx_reference)
    ratio, classes = rtx[keep] / raster[keep], labels[keep]
    stride = max(1, math.ceil(ratio.size / max_samples))
    return {**quartiles(ratio), "pixels": int(keep.sum()), "raster_lit_pixels": int(lit.sum()),
            "matte_pixels": int(matte.sum()), "rtx_reference": rtx_reference, "raster_reference": raster_reference,
            "rtx_signal": float(rtx[matte].sum()), "per_class": per_class_ratio(ratio, classes),
            "samples": ratio[::stride], "sample_classes": classes[::stride]}


def pooled_ratio(measurements: Sequence[dict]) -> dict:
    """One light's ratio over several frames: quartiles and per-class medians of their pooled samples, the summed
    pixel count and each frame's own k."""
    samples = np.concatenate([np.asarray(m["samples"], dtype=np.float64) for m in measurements])
    classes = np.concatenate([np.asarray(m["sample_classes"]) for m in measurements])
    return {**quartiles(samples), "pixels": int(sum(m["pixels"] for m in measurements)),
            "samples": int(samples.size), "per_class": per_class_ratio(samples, classes),
            "frames": [{"run": m["run"], "frame_id": m["frame_id"], "k": m["k"], "p25": m["p25"], "p75": m["p75"],
                        "pixels": m["pixels"], "share": m.get("share"), "live_check": m.get("live_check")}
                       for m in measurements]}


def light_shares(measurements: Sequence[dict]) -> dict[tuple, dict[str, float | None]]:
    """Each light's share of its frame's positive RTX net signal, keyed by (run, frame_id) then light key."""
    frames: dict[tuple, dict[str, float]] = {}
    for m in measurements:
        frames.setdefault((m["run"], m["frame_id"]), {})[m["key"]] = max(float(m["rtx_signal"]), 0.0)
    return {frame: {key: value / sum(signals.values()) if sum(signals.values()) > 0 else None
                    for key, value in signals.items()} for frame, signals in frames.items()}


def quartiles(values: Any) -> dict:
    """Median ('k'), p25 and p75 of the values, None for none."""
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"k": None, "p25": None, "p75": None}
    p25, k, p75 = (float(value) for value in np.percentile(values, (25, 50, 75)))
    return {"k": k, "p25": p25, "p75": p75}


def per_class_ratio(ratio: Any, classes: Any) -> dict:
    """Pixel count and median ratio per component family present among the ratios."""
    ratio, classes = np.asarray(ratio, dtype=np.float64), np.asarray(classes)
    return {CLASS_NAMES.get(int(class_id), str(int(class_id))): {
                "pixels": int((classes == class_id).sum()), "k": float(np.median(ratio[classes == class_id]))}
            for class_id in np.unique(classes)}


# ========================================================================================================
# RTX FRAME CONSISTENCY AND THE LIVE-PHOTO TONE CURVE
# ========================================================================================================
def frame_consistency(frame: dict, matte: Any, *, min_signal: float = MIN_SIGNAL) -> dict:
    """Whether a frame's single-light cases add up to its reference case: the median, over matte pixels lit in the
    reference, of sum(single - none) / (reference - none). Unchecked (no exclusion) when a needed case is missing."""
    needed = [REFERENCE_CASE, RTX_NONE_CASE, *LIGHT_KEYS]
    missing = [case for case in needed if case not in frame["cases"]]
    if missing:
        return {"checked": False, "reason": f"cases {missing} not rendered"}
    none = luma(rtx_case_hdr(frame, RTX_NONE_CASE))
    reference = luma(rtx_case_hdr(frame, REFERENCE_CASE)) - none
    singles = sum(luma(rtx_case_hdr(frame, key)) - none for key in LIGHT_KEYS)
    matte = np.asarray(matte, dtype=bool) & np.isfinite(reference) & np.isfinite(singles)
    level = _positive_median(reference[matte])
    lit = np.zeros_like(matte) if level is None else matte & (reference > min_signal * level)
    if not lit.any():
        return {"checked": False, "reason": "no lit matte pixel in the reference case"}
    ratio = float(np.median(singles[lit] / reference[lit]))
    low, high = CONSISTENCY_RANGE
    return {"checked": True, "reference": REFERENCE_CASE, "ratio": ratio, "pixels": int(lit.sum()),
            "range": [low, high], "passes": bool(low <= ratio <= high)}


def fit_live_tone(records: Sequence[dict], frames: Sequence[tuple[str, int]], class_ids: Sequence[int]) -> dict:
    """Fit the 8-bit tone curve of the live photos: per channel, the median live RT level in log-spaced bins of the
    RTX reference HDR over interior matte pixels of the given frames, made non-decreasing, with a measured zero
    point. Returns {'tone': lut or None, 'report': frames used, points, residuals or the reason it is unfitted}."""
    by_run = {record["run_id"]: record for record in records}
    hdr_parts, live_parts, used, residual_frames = [], [], [], []
    for run_id, frame_id in frames:
        frame = by_run[run_id]["frames"][frame_id]
        if REFERENCE_CASE not in frame["cases"] or not frame.get("original_rt") or not frame.get("component_ids"):
            continue
        labels = _read_png(Path(frame["component_ids"]))
        keep = np.isin(labels, class_ids) & _uniform_neighbourhood(labels)
        hdr = rtx_case_hdr(frame, REFERENCE_CASE)[keep]
        live = _read_png(Path(frame["original_rt"]))[..., :3][keep].astype(np.float64)
        finite = np.isfinite(hdr).all(axis=1)
        stride = max(1, math.ceil(int(finite.sum()) / TONE_SAMPLES_PER_FRAME))
        hdr_parts.append(hdr[finite][::stride])
        live_parts.append(live[finite][::stride])
        used.append(_frame_name(run_id, frame_id))
    if not used:
        return {"tone": None, "report": {"fitted": False, "reason": "no consistent frame with a reference case, "
                                                                     "live photo and GT mask"}}
    hdr, live = np.concatenate(hdr_parts), np.concatenate(live_parts)
    curves = [tone_curve_points(hdr[:, channel], live[:, channel]) for channel in range(3)]
    if any(len(curve) < 4 for curve in curves):
        return {"tone": None, "report": {"fitted": False, "frames": used,
                                         "reason": f"too few populated bins: {[len(curve) for curve in curves]}"}}
    tone = {"type": "lut", "lut": curves}
    for name, part_hdr, part_live in zip(used, hdr_parts, live_parts, strict=True):
        predicted = tone_map(part_hdr[None], tone)[0].astype(np.float64)
        residual_frames.append({"frame": name, "pixels": int(len(part_hdr)),
                                "median_abs_levels": float(np.median(np.abs(predicted - part_live))),
                                "mean_abs_levels": float(np.mean(np.abs(predicted - part_live)))})
    return {"tone": tone, "report": {"fitted": True, "reference_case": REFERENCE_CASE, "frames": used,
                                     "samples": int(len(hdr)), "bins": TONE_BINS, "hdr_floor": TONE_HDR_FLOOR,
                                     "min_bin_pixels": TONE_MIN_BIN_PIXELS, "points_per_channel":
                                     [len(curve) for curve in curves], "residual": residual_frames}}


def tone_curve_points(hdr: Any, levels: Any) -> list[list[float]]:
    """One channel's [hdr, ldr] curve: a zero point (median level below TONE_HDR_FLOOR, else 0), then the median HDR
    and median level of each log bin holding TONE_MIN_BIN_PIXELS samples, levels made non-decreasing."""
    hdr, levels = np.asarray(hdr, dtype=np.float64), np.asarray(levels, dtype=np.float64)
    dark = hdr < TONE_HDR_FLOOR
    zero = float(np.median(levels[dark])) if dark.sum() >= TONE_MIN_BIN_PIXELS else 0.0
    points = [[0.0, zero]]
    bright = hdr[~dark]
    if bright.size:
        edges = np.geomspace(TONE_HDR_FLOOR, max(float(bright.max()), 10 * TONE_HDR_FLOOR), TONE_BINS + 1)
        index = np.digitize(hdr, edges)
        for b in range(1, TONE_BINS + 1):
            selected = index == b
            if selected.sum() >= TONE_MIN_BIN_PIXELS:
                points.append([float(np.median(hdr[selected])), float(np.median(levels[selected]))])
    points.sort()
    curve, last_hdr, last_level = [], -1.0, 0.0
    for value, level in points:
        if value > last_hdr:
            last_level = min(255.0, max(last_level, level))
            curve.append([value, last_level])
            last_hdr = value
    return curve


def _inconsistent(consistency: dict | None) -> str | None:
    """The reason a run frame is left out of the fit when its single lights do not add up to the reference."""
    if not consistency or not consistency.get("checked") or consistency["passes"]:
        return None
    return (f"single lights add up to {consistency['ratio']:.3f} of {consistency['reference']}, outside "
            f"{consistency['range']}")


# ========================================================================================================
# RTX RUNS: SOURCE, FINISHED FRAMES, CASE IMAGES AND NAMED SUN FRAMES, READ FROM THE RUN ITSELF; MATERIAL STAGE
# ========================================================================================================
def read_rtx_run(run_dir: Any, *, require_toggle: bool = True) -> dict:
    """One RTX calibration run: its source, finished frames (with their live check) and light-toggle check, all read
    from the run.

    The source is completed.json's, or the parent of settings.json's source scene for a run that stopped early;
    when both exist they must agree. A frame is finished once frames/<id>/summary.json exists, and completed.json's
    frame list, when present, must name exactly those. With require_toggle the light toggles must have been judged
    effective, as the single-light cases need; a reader of the 'all' case alone passes False.
    """
    run = Path(run_dir)
    settings = _read_json(run / RTX_SETTINGS)
    if settings.get("schema") != RTX_SCHEMA:
        raise ValueError(f"{run}: {RTX_SETTINGS} is not a {RTX_SCHEMA} record")
    source = Path(settings["scene"]["source_scene"]).parent
    completed = _read_json(run / RTX_COMPLETED) if (run / RTX_COMPLETED).is_file() else None
    if completed is not None and Path(completed["source"]) != source:
        raise ValueError(f"{run}: completed.json source {completed['source']} differs from settings.json's {source}")
    frames, frame_dirs, unfinished = {}, {}, []
    for directory in sorted((run / "frames").iterdir()) if (run / "frames").is_dir() else []:
        if not directory.is_dir() or not directory.name.isdigit():
            continue
        frame_dirs[int(directory.name)] = directory
        if not (directory / RTX_SUMMARY).is_file():
            unfinished.append(int(directory.name))
            continue
        summary = _read_json(directory / RTX_SUMMARY)
        if int(summary["frame_id"]) != int(directory.name):
            raise ValueError(f"{directory}: summary.json names frame {summary['frame_id']}")
        frames[int(directory.name)] = {"dir": directory, "frame_id": int(directory.name),
                                       "cases": list(summary["cases"]), "original_rt": summary.get("original_rt"),
                                       "component_ids": summary.get("component_ids"),
                                       "live_check": _live_check(summary.get("live_check"))}
    if completed is not None and sorted(int(frame) for frame in completed["frames"]) != sorted(frames):
        raise ValueError(f"{run}: completed.json frames {completed['frames']} differ from the finished frames "
                         f"{sorted(frames)}")
    toggle = _read_json(run / RTX_TOGGLE) if (run / RTX_TOGGLE).is_file() else None
    if require_toggle and frames and (toggle is None or toggle.get("effective") is not True):
        raise ValueError(f"{run}: the light toggles were not judged effective ({RTX_TOGGLE}), so its single-light "
                         "cases do not isolate one light")
    return {"run": run, "run_id": run.name, "source": source,
            "source_scene_sha256": settings["scene"]["source_scene_sha256"], "frames": frames,
            "frame_dirs": frame_dirs, "unfinished_frames": unfinished, "completed": completed is not None,
            "light_toggle": toggle}


def rtx_case_hdr(frame: dict, case: str) -> np.ndarray:
    """One case's RTX HdrColor RGB (float32) of a finished frame, after checking that the record of a single-light
    case names exactly that light and the record of 'none' names no light."""
    if case in LIGHT_KEYS or case == RTX_NONE_CASE:
        enabled = _read_json(frame["dir"] / f"{case}.json").get("enabled_lights")
        if case == RTX_NONE_CASE:
            isolated = enabled == []
        else:
            isolated = isinstance(enabled, list) and len(enabled) == 1 and light_keys.light_key(enabled[0]) == case
        if not isolated:
            raise ValueError(f"{frame['dir']}: case {case} rendered the lights {enabled}")
    return np.load(frame["dir"] / f"{case}__hdr.npy").astype(np.float32)[..., :3]


def default_raster_root() -> Path:
    """<output root>/G2_model_output/raster, honouring the package's output-root overrides."""
    from interface.task_storage import default_output_root

    return Path(default_output_root()) / "G2_model_output" / "raster"


def material_stage(source_dir: Path, manifest: dict, raster_root: Path, *, build: bool = False,
                   name: str = MATERIAL_NAME, normal_maps: bool = False) -> Path:
    """The completed material stage <raster_root>/<capture_run_id>/<name> of one source.

    Without its receipt the stage is refused, or recovered first (with normal_maps) when build=True, under
    <name>.lock, the lock the render jobs hold (flock, POSIX only).
    """
    directory = Path(raster_root) / manifest["capture_run_id"] / name
    if not (directory / RECEIPT_FILE).is_file():
        if not build:
            raise FileNotFoundError(f"No completed material stage for {manifest['capture_run_id']} ({directory} has "
                                    "no receipt); run G2_benchmark.capture.material_stage or pass --build-materials")
        import fcntl

        directory.parent.mkdir(parents=True, exist_ok=True)
        with (directory.parent / f"{directory.name}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (directory / RECEIPT_FILE).is_file():
                recover_preview_materials(source_dir, directory, normal_maps=normal_maps)
    return directory / STAGE_FILE


def material_stage_name(name: str | None, normal_maps: bool) -> str:
    """The material stage folder name: name, or by default MATERIAL_NAME (NORMAL_MAP_MATERIAL_NAME with normal
    maps); a plain folder name, never a path."""
    name = name or (NORMAL_MAP_MATERIAL_NAME if normal_maps else MATERIAL_NAME)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(f"A material stage name is one plain folder name, not {name!r}")
    return name


def named_sun_frames(names: Iterable[Any], records: Sequence[dict]) -> list[tuple[str, int]]:
    """The --sun-frames entries ('<run_id>:<frame_id>' or (run_id, frame_id)) as (run_id, frame_id), in order.

    Each must name a run of records, a finished frame of that run and a sun case there; an empty or repeated list
    is refused.
    """
    frames = [parse_sun_frame(name) if isinstance(name, str) else (str(name[0]), int(name[1])) for name in names]
    if not frames or len(set(frames)) != len(frames):
        raise ValueError(f"--sun-frames must name one or more distinct frames: {frames}")
    by_run = {record["run_id"]: record for record in records}
    problems = []
    for run_id, frame_id in frames:
        record = by_run.get(run_id)
        if record is None:
            problems.append(f"{_frame_name(run_id, frame_id)} names no run of --runs {sorted(by_run)}")
        elif frame_id not in record["frames"]:
            problems.append(f"{_frame_name(run_id, frame_id)} is not a finished frame of that run "
                            f"{sorted(record['frames'])}")
        elif "sun" not in record["frames"][frame_id]["cases"]:
            problems.append(f"{_frame_name(run_id, frame_id)} has no sun case")
    if problems:
        raise ValueError(f"Named sun frames refused: {'; '.join(problems)}")
    return frames


def parse_sun_frame(text: str) -> tuple[str, int]:
    """'<run_id>:<frame_id>' as (run_id, frame_id); the run ID is the RTX run directory's name."""
    run_id, separator, frame = str(text).rpartition(":")
    if not separator or not run_id or not frame.isdigit():
        raise ValueError(f"A sun frame is <RTX run directory name>:<frame id>, not {text!r}")
    return run_id, int(frame)


# ========================================================================================================
# HELPERS: QUALIFYING MEASUREMENTS, RATIOS TO THE SUN, RECORDS AND FILES
# ========================================================================================================
def _qualifies(measurement: dict | None, min_pixels: int, min_share: float | None = None) -> bool:
    if measurement is None or measurement["k"] is None or measurement["pixels"] < min_pixels:
        return False
    return min_share is None or (measurement.get("share") is not None and measurement["share"] >= min_share)


def _find(measurements: Sequence[dict], run: str, frame_id: int, key: str) -> dict | None:
    return next((m for m in measurements if (m["run"], m["frame_id"], m["key"]) == (run, frame_id, key)), None)


def _relative_to_sun(lights: dict, keys: Sequence[str], k_sun: float) -> dict:
    """Each measured light's k / k_sun, their median ('value') and spread; None without any measured light."""
    per_light = {key: {"k": lights[key]["k"], "k_over_sun": lights[key]["k"] / k_sun, "pixels": lights[key]["pixels"],
                       "frames": len(lights[key]["frames"])} for key in keys if key in lights}
    ratios = [entry["k_over_sun"] for entry in per_light.values()]
    value = float(np.median(ratios)) if ratios else None
    return {"value": value, "per_light": per_light, "unmeasured": [key for key in keys if key not in lights],
            "spread": None if not ratios else {"min": min(ratios), "max": max(ratios),
                                               "relative_range": (max(ratios) - min(ratios)) / value
                                               if value else None}}


def _none_hdr(frame: dict) -> np.ndarray | None:
    return rtx_case_hdr(frame, RTX_NONE_CASE) if RTX_NONE_CASE in frame["cases"] else None


def _live_check(check: dict | None) -> dict | None:
    """The live-state 'all' render's comparison with the original photo, in brief; None when not recorded."""
    return None if check is None else {key: check.get(key) for key in LIVE_CHECK_KEYS}


def _uniform_neighbourhood(labels: np.ndarray) -> np.ndarray:
    """Pixels whose 3 x 3 neighbourhood holds their own label; the image border repeats its edge pixels."""
    height, width = labels.shape
    padded = np.pad(labels, 1, mode="edge")
    uniform = np.ones(labels.shape, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            uniform &= padded[dy:dy + height, dx:dx + width] == labels
    return uniform


def _runs_by_source(records: list[dict]) -> dict[Path, list[dict]]:
    groups: dict[Path, list[dict]] = {}
    for record in records:
        groups.setdefault(record["source"], []).append(record)
    return groups


def _run_record(record: dict) -> dict:
    return {"run": str(record["run"]), "run_id": record["run_id"], "source": str(record["source"]),
            "completed": record["completed"], "frames": sorted(record["frames"]),
            "unfinished_frames": record["unfinished_frames"], "light_toggle": record["light_toggle"],
            "cases": sorted({case for frame in record["frames"].values() for case in frame["cases"]})}


def _calibration_source(records: list[dict], fit: dict) -> str:
    runs = "; ".join(f"{record['run_id']} (source {record['source'].name}, frames "
                     f"{', '.join(str(frame) for frame in sorted(record['frames']))})" for record in records)
    selection = fit["sun_selection"]
    how = ("named sun frames" if selection["mode"] == "explicit"
           else f"strong-sun frames (sun share >= {selection['min_sun_share']:g})")
    weak = "; lamps weak (few pixels)" if fit["lamps_weak"] else ""
    return (f"{FIT_SCHEMA} fit against RTX calibration runs {runs}; exposure gain from {how} "
            f"{', '.join(selection['frames'])} (sun_selection {selection['mode']}){weak}; statistics in "
            f"{REPORT_FILE}")


def _frame_name(run: str, frame_id: int) -> str:
    return f"{run}:{frame_id}"


def _plain(measurements: Sequence[dict]) -> list[dict]:
    """Measurements without their pixel samples, for the report."""
    return [{key: value for key, value in m.items() if key not in ("samples", "sample_classes")} for m in measurements]


def _implementation() -> dict:
    """Path and sha256 of each module whose code shapes the fit."""
    modules = {"fit_light_calibration": __file__, "render_flight": render_flight.__file__,
               "nvdiffrast_capture": arm.__file__, "light_keys": light_keys.__file__, "families": families.__file__}
    return {name: {"path": str(Path(path).resolve()), "sha256": file_sha256(path)} for name, path in modules.items()}


def _host(array: Any) -> np.ndarray:
    """A renderer buffer (device tensor or array) as a host numpy array."""
    return array.cpu().numpy() if hasattr(array, "cpu") else np.asarray(array)


def _release_device() -> None:
    """Hand a finished source's device memory back before the next source builds its renderer; torch is imported
    only by open_renderer, so a CPU run never loads it here."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _positive_median(values: np.ndarray) -> float | None:
    positive = values[values > 0]
    return float(np.median(positive)) if positive.size else None


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_png(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image).copy()


def _write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    atomic_json(path, value, nonfinite="error")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def main(argv: Sequence[str] | None = None) -> int:
    """Fit the calibration (or list the runs' sources) and print where the files went; a refused fit returns 2."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="RTX calibration run directories")
    parser.add_argument("--output", type=Path, help="new or empty output directory")
    parser.add_argument("--sun-frames", type=_sun_frame, nargs="+", metavar="RUN_ID:FRAME",
                        help="exactly the frames that set the exposure gain, by RTX run directory name and frame ID "
                             "(default: every frame where the sun holds --min-sun-share)")
    parser.add_argument("--min-signal", type=_positive_float, default=MIN_SIGNAL,
                        help=f"kept pixels exceed this fraction of each image's median luma (default {MIN_SIGNAL})")
    parser.add_argument("--classes", nargs="+", default=list(MATTE_CLASSES), metavar="FAMILY",
                        help=f"matte component families (default: {' '.join(MATTE_CLASSES)})")
    parser.add_argument("--min-sun-share", type=_positive_float, default=MIN_SUN_SHARE,
                        help=f"sun share of a frame's RTX single-light signal for the gain (default {MIN_SUN_SHARE})")
    parser.add_argument("--min-pixels", type=_positive_int, default=MIN_PIXELS,
                        help=f"kept pixels for a sun or fill frame (default {MIN_PIXELS})")
    parser.add_argument("--min-lamp-frame-pixels", type=_positive_int, default=MIN_LAMP_FRAME_PIXELS,
                        help=f"kept pixels for a lamp frame (default {MIN_LAMP_FRAME_PIXELS})")
    parser.add_argument("--min-lamp-pixels", type=_positive_int, default=MIN_LAMP_PIXELS,
                        help=f"kept lamp pixels over all frames below which a lamp is weak (default {MIN_LAMP_PIXELS})")
    parser.add_argument("--min-aligned-fraction", type=_fraction, default=MIN_ALIGNED_FRACTION,
                        help=f"GT matte pixels the Raster mask must agree with (default {MIN_ALIGNED_FRACTION})")
    parser.add_argument("--raster-root", type=Path, help="default <output root>/G2_model_output/raster")
    parser.add_argument("--build-materials", action="store_true", help="recover a missing material stage first")
    parser.add_argument("--normal-maps", action="store_true",
                        help="use (or build) material stages with normal maps; each receipt must agree")
    parser.add_argument("--material-name", metavar="NAME",
                        help=f"material stage folder below <raster root>/<capture_run_id>/ (default {MATERIAL_NAME}, "
                             f"{NORMAL_MAP_MATERIAL_NAME} with --normal-maps)")
    parser.add_argument("--ssaa", type=_positive_int, default=2, help="supersampling per axis for shading (default 2)")
    parser.add_argument("--near-m", type=_positive_float, default=0.1,
                        help="Raster near clipping plane in metres (default 0.1)")
    parser.add_argument("--list-sources", action="store_true",
                        help="print '<capture_run_id>\\t<source dir>' once per source of the runs and exit")
    args = parser.parse_args(argv)
    if args.list_sources:
        for source in _runs_by_source([read_rtx_run(run) for run in args.runs]):
            manifest, _ = load_source(source, verify=False)
            print(f"{manifest['capture_run_id']}\t{source}", flush=True)
        return 0
    if args.output is None:
        parser.error("--output is required unless --list-sources is given")
    try:
        material_stage_name(args.material_name, args.normal_maps)
    except ValueError as error:
        parser.error(str(error))
    try:
        report = fit_light_calibration(
            args.runs, args.output, raster_root=args.raster_root, classes=args.classes, sun_frames=args.sun_frames,
            min_signal=args.min_signal, min_sun_share=args.min_sun_share, min_pixels=args.min_pixels,
            min_lamp_pixels=args.min_lamp_pixels, min_lamp_frame_pixels=args.min_lamp_frame_pixels,
            min_aligned_fraction=args.min_aligned_fraction, ssaa=args.ssaa, near_m=args.near_m,
            build_materials=args.build_materials, normal_maps=args.normal_maps, material_name=args.material_name)
    except FitRefused as error:
        print(f"[G3 light fit] refused: {error}\n[G3 light fit] report: {args.output / REPORT_FILE}", file=sys.stderr,
              flush=True)
        return 2
    calibration = report["calibration"]
    print(json.dumps({"calibration": str(args.output / CALIBRATION_FILE), "report": str(args.output / REPORT_FILE),
                      "exposure_gain": calibration["exposure_gain"], "sun_selection": report["sun_selection"],
                      "distant_unnormalized_factor": calibration.get("distant_unnormalized_factor"),
                      "lamp_intensity_mode": calibration.get("lamp_intensity_mode"),
                      "lamps_weak": report["fit"]["lamps"]["weak"]}), flush=True)
    return 0


def _positive_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return value


def _sun_frame(text: str) -> tuple[str, int]:
    try:
        return parse_sun_frame(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


if __name__ == "__main__":
    raise SystemExit(main())
