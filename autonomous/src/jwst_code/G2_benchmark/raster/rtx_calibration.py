"""Measure the live RTX real-time camera pipeline on recorded flight views for the Raster light and tone model.

One Slurm GPU job in the Isaac Lab environment opens a copy of a capture source's flattened scene with the live
capture's experience file and recorded tone settings, then renders 20 cases per chosen frame (all lights, none, each
of the 12 lights alone, five exposure/tone probes, a repeat of all lights) through one render product that carries
LDR 'rgb' and 'HdrColor' and the live sensor product's omni:rtx settings. The live-state LDR is compared with the
original rgb_rt.png before anything else is trusted. Per frame it writes per-class HDR/LDR means, a light-additivity
check, probe ratios, a measured tone curve and a repeat-render stability check. At the end it writes the evidence for
the Raster light model and a draft g3-raster-light-calibration-v1 file holding only what the probes showed to be
measurable. Source files, light intensities, materials and recorded poses are never changed.

Isaac, omni and pxr imports stay inside start_app, derive_scene and RtxSession, so the source, case and analysis
functions import and test without Isaac.

Usage from the package root, inside a GPU allocation (see G2_benchmark/sbatch/rtx_calibration.sbatch):
  python -m G2_benchmark.raster.rtx_calibration --source <captures>/sources/capture_<id> --output DIR
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import faulthandler
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image

# Support both python -m G2_benchmark.raster.rtx_calibration and running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.evaluation.artifact_io import atomic_json
# The capture export owns what a source records about tone, exposure and render products.
from G2_benchmark.capture.flight_export import (
    CAMERA_EXPOSURE_ATTRIBUTES, HISTOGRAM_KEY, RENDER_PRODUCT_PREFIX, TONEMAP_EXPOSURE_TIME_KEY,
    TONEMAP_FILM_ISO_KEY, TONEMAP_FNUMBER_KEY, TONEMAP_OP_KEY, TONEMAP_RESPONSIVITY_KEY, TONEMAP_SRGB_KEY,
    TONEMAP_WHITEPOINT_KEY, render_product_attributes, render_product_record, usd_json,
)
from G2_benchmark.capture.pose_restore import apply_pose_usd, flight_poses
from G2_benchmark.capture.source_index import archive_files, load_source
from G2_benchmark.raster.light_keys import LIGHT_KEYS, light_paths_by_key
from G2_benchmark.raster.render_flight import CALIBRATION_SCHEMA, load_calibration, tone_map
from interface.group2.component_gt import FAMILY_IDS, IGNORE_ID
from interface.isaac.isaac_camera_display import drive_updates
from interface.isaac.runtime_bootstrap import prepare_isaac_runtime


# ========================================================================================================
# RUN CONTRACT: SCHEMAS, EXPERIENCE, RENDER SETTINGS, LIGHTS AND CASES
# ========================================================================================================
SCHEMA = "g3-rtx-calibration-v1"
# The Raster renderer owns the light-calibration schema; the draft is checked with its loader.
LIGHT_CALIBRATION_DRAFT = "light_calibration_draft.json"
LIGHT_CALIBRATION_EVIDENCE = "light_calibration_evidence.json"
# Live WebRTC flights ran this experience: livestream implies headless; no rendering-mode preset, no cameras flag.
EXPERIENCE = "/data/shared/env/IsaacLab/apps/isaaclab.python.kit"
DEFAULT_FRAMES = (5, 24, 52)
RENDER_PRODUCT_NAME = "G3RtxCalibration"
# The live rgb_rt.png images were rendered in this mode.
RT_RENDER_MODE = "RealTimePathTracing"

# Tone keys read back after the recorded ones are applied. responsivity and enableSrgbToGamma are not in
# manifest.tone_settings, so they are read back, not written.
TONE_KEYS = (TONEMAP_OP_KEY, TONEMAP_EXPOSURE_TIME_KEY, TONEMAP_FILM_ISO_KEY, TONEMAP_FNUMBER_KEY,
             TONEMAP_RESPONSIVITY_KEY, TONEMAP_SRGB_KEY, TONEMAP_WHITEPOINT_KEY, HISTOGRAM_KEY)
SNAPSHOT_ROOTS = ("/rtx/post", "/rtx-defaults/post", "/rtx/rtpt", "/rtx/sceneDb", "/rtx/directLighting",
                  "/rtx/shadows", "/rtx/reflections", "/rtx/indirectDiffuse", "/rtx/translucency", "/rtx/raytracing",
                  "/rtx/rendermode", "/renderer", "/omni/replicator", "/isaaclab/rendering",
                  "/exts/omni.replicator.core")
ORCHESTRATOR_ENABLED_KEY = "/exts/omni.replicator.core/Orchestrator/enabled"
CAMERA_OPTICS_ATTRIBUTES = {"focal_length": "focalLength", "horizontal_aperture": "horizontalAperture",
                            "vertical_aperture": "verticalAperture", "clipping_range": "clippingRange"}
# Render-product settings: the live sensor product's omni:rtx values are copied onto the calibration product, except
# ecoMode, which Replicator manages, and rendermode, which holds whatever mode the export caught and is authored.
RENDER_PRODUCT_MODE_ATTRIBUTE = "omni:rtx:rendermode"
RENDER_PRODUCT_NOT_COPIED = ("omni:rtx:rt:ecoMode", RENDER_PRODUCT_MODE_ATTRIBUTE)

# Each of the 12 L0 lights gets one single-light case named by its light key (G2_benchmark.raster.light_keys).
SINGLE_LIGHT_CASES = LIGHT_KEYS
# 'all' (the live state) is always rendered first; these groups add the other 19 cases.
CASE_GROUPS = ("singles", "probes", "repeat")
# Probe -> the case it is divided by.
PROBE_BASELINES = {"all__tonemap_time_x2": "all", "all__camera_time_x2": "all", "all__camera_ev_plus1": "all",
                   "all__op1": "all", "all__op1_srgb_off": "all__op1"}
TONE_CURVE_CASES = ("all", "all__op1")
# Disabled lights are hidden; if hiding alone leaves light in the scene, their intensities are zeroed as well.
TOGGLE_METHODS = ("visibility", "visibility_and_intensity")
LIGHT_INTENSITY_ATTRIBUTES = ("inputs:intensity", "photometric:power")
# Calibration keys the Raster fits against the single-light evidence rather than this job.
RASTER_FITTED_KEYS = ("distant_unnormalized_factor", "lamp_intensity_mode", "ambient_rgb")

# Analysis thresholds.
PROBE_MIN_HDR = 1e-3              # base HDR below which a probe ratio is noise
RATIO_TOLERANCE = 0.10            # relative tolerance when calling a probe ratio x1 or x2
TOGGLE_RELATIVE_TOLERANCE = 0.01  # allowed 'none' difference between toggle methods, as a fraction of 'all'
TOGGLE_MAX_DARK_FRACTION = 0.5    # a 'none' render above this fraction of 'all' means the lights never turned off
TONE_BINS, TONE_HDR_MIN, TONE_MIN_COUNT = 256, 1e-5, 16
TONE_CHANNEL_TOLERANCE_DN = 1.0   # median channel-table difference above which each channel keeps its own table
TONE_ACCEPT_MEDIAN_DN = 2.0       # plan section 3 acceptance 1: median level error of HdrColor through the tone
WARMUP_EXTRA_RENDERS = 20
DRAFT_LUT_POINTS = 256

# Group 1's display-gain certificate ratio, which the Raster's exposure gain carries on top of the linear exposure.
GROUP1_REFERENCE_RATIO = 3.13498
CLASS_NAMES = {class_id: name for name, class_id in FAMILY_IDS.items()}
CHANNELS = ("r", "g", "b")


@dataclass(frozen=True)
class Case:
    """One render of a frame: the lights left on and any tone or camera values that differ from the live state."""

    name: str
    group: str
    enabled: frozenset
    tone_overrides: dict = field(default_factory=dict)
    camera_overrides: dict = field(default_factory=dict)

    def record(self) -> dict:
        return {"name": self.name, "group": self.group, "enabled_lights": sorted(self.enabled),
                "tone_overrides": self.tone_overrides, "camera_overrides": self.camera_overrides}


class LiveImageMismatch(RuntimeError):
    """The live-state render differs from the original flight image by more than --abort-ldr-mad."""

    def __init__(self, frame_id, comparison, limit):
        super().__init__(f"Frame {frame_id}: live-state LDR differs from the original rgb_rt.png by mean abs "
                         f"{comparison['mad']:.2f} levels (limit {limit:g}); check pose, materials and tone")
        self.details = {"frame_id": frame_id, "abort_ldr_mad": limit, "live_check": comparison}


# ========================================================================================================
# ENTRY POINT: ARGUMENTS, SOURCE CHECKS AND THE KIT LIFETIME
# ========================================================================================================
def main(argv=None) -> int:
    """Verify the source before Kit starts, then render and analyse every case; return the process exit code."""
    args = parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("RTX calibration renders on a GPU: run it inside a Slurm allocation (sbatch or srun)")
    manifest, frames = load_frames(args.source, args.frames)
    cases = build_cases(manifest, args.cases)
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output must be new or empty; keep earlier runs and choose another: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    return run_calibration(args, manifest, frames, cases)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="captures/sources/capture_<id> directory")
    parser.add_argument("--frames", type=int, nargs="+", default=list(DEFAULT_FRAMES), help="frame_id values")
    parser.add_argument("--output", type=Path, required=True, help="new or empty run directory")
    parser.add_argument("--cases", type=_case_groups, default=CASE_GROUPS,
                        help=f"comma list of {','.join(CASE_GROUPS)}; the live-state case 'all' always renders")
    # 4 subframes matched the live photos best (a container replay at 4 stayed within 1.8-2.8 levels); 8 converges
    # reflections further than the live capture, which renders only 2-3 frames after each pose change.
    parser.add_argument("--rt-subframes", type=_positive_int, default=4)
    parser.add_argument("--warmup-steps", type=_positive_int, default=3)
    parser.add_argument("--settle-updates", type=_nonnegative_int, default=8,
                        help="app updates after each case change so real-time history flushes")
    parser.add_argument("--open-updates", type=_positive_int, default=60)
    parser.add_argument("--timeout-s", type=_positive_float, default=600.0, help="wall-clock limit per render")
    parser.add_argument("--hdr-dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--abort-ldr-mad", type=_positive_float, default=None,
                        help="optional: stop when the live-state LDR differs from rgb_rt.png by more (mean abs 8-bit "
                             "levels); by default the difference is only recorded in each frame's summary")
    args = parser.parse_args(argv)
    if len(set(args.frames)) != len(args.frames):
        parser.error("--frames must not repeat a frame")
    args.source, args.output = args.source.expanduser().resolve(), args.output.expanduser().resolve()
    return args


def run_calibration(args, manifest, frames, cases) -> int:
    """Own the Kit lifetime; every artefact is written before app.close, which may end the process."""
    started = time.monotonic()
    write_status(args.output, "start_app")
    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=True)
    app, exit_code = None, 1
    try:
        app, runtime = start_app()
        session = RtxSession(app, args, manifest)
        session.prepare(args.source / manifest["scene_file"], frames[0]["pose"]["camera_prim"], runtime)
        summaries = {}
        for index, frame in enumerate(frames):
            summaries[frame["frame_id"]] = calibrate_frame(session, frame, cases, args, first=index == 0)
        session.release()
        write_status(args.output, "summarise")
        results = write_results(args.output, summaries, manifest, session.setup_record())
        atomic_json(args.output / "completed.json", {
            "schema": SCHEMA, "source": str(args.source), "frames": list(summaries),
            "cases": [case.name for case in cases], "light_toggle_method": session.toggle["method"],
            "light_toggle_effective": session.toggle["effective"], **results,
            "wall_s": time.monotonic() - started, "peak_host_rss_mib": peak_host_rss_mib(),
        })
        write_status(args.output, "completed")
        exit_code = 0
    except BaseException as error:
        write_status(args.output, "failed", error=repr(error))
        atomic_json(args.output / "failed.json", {"error": repr(error), "details": getattr(error, "details", None),
                                                  "wall_s": time.monotonic() - started,
                                                  "traceback": traceback.format_exc()})
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        if app is not None:
            app.close(exit_code=exit_code)
    return exit_code


def start_app():
    """Start Kit headless with the live capture's experience; return (SimulationApp, runtime metadata)."""
    from isaaclab.app import AppLauncher

    runtime = argparse.Namespace(scene_source="group1", kit_args="")
    prepare_isaac_runtime(runtime)
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    # The live run passed neither --rendering_mode nor --enable_cameras. Torch is never imported here.
    launch = parser.parse_args(["--headless", "--experience", EXPERIENCE, f"--kit_args={runtime.kit_args}"])
    return AppLauncher(launch).app, runtime.runtime_metadata


# ========================================================================================================
# SOURCE AND CASES: VERIFIED FRAMES, ORIGINAL IMAGES AND THE 20 CASES
# ========================================================================================================
def load_frames(source, frame_ids):
    """Verify the capture source; return its manifest and each requested frame's row, pose, mask and live image.

    Poses come from flight_poses, so every frame's lamps must sit on the first frame's body mounts.
    """
    source = Path(source)
    if source.parent.name != "sources":
        raise ValueError(f"--source must be a captures/sources/capture_<id> directory: {source}")
    manifest, rows = load_source(source)
    by_id = {row["frame"]["frame_id"]: row for row in rows}
    missing = [frame_id for frame_id in frame_ids if frame_id not in by_id]
    if missing:
        raise ValueError(f"Frames {missing} are not in {source / 'frames.jsonl'}")
    selected = [by_id[frame_id] for frame_id in frame_ids]
    raw_root = source.parent.parent / "raw"
    resolution = tuple(manifest["resolution"])
    frames = []
    for row, pose in zip(selected, flight_poses(selected), strict=True):
        original = archive_files(row["frame"], raw_root)["rt_rgb"]
        if not original.is_file():
            raise FileNotFoundError(f"Original live image is missing: {original}")
        with Image.open(original) as image:
            if image.size != resolution:
                raise ValueError(f"{original} is {image.size}, the source resolution is {resolution}")
        frames.append({"frame_id": pose["frame_id"], "row": row, "pose": pose, "original_rt": original,
                       "component_ids": source / row["source_component_gt"]})
    if len({frame["pose"]["camera_prim"] for frame in frames}) != 1:
        raise ValueError("All calibration frames must come from one sensor camera")
    return manifest, frames


def build_cases(manifest, groups=CASE_GROUPS) -> list[Case]:
    """Return the live state, then the selected singles (none + 12 lights), probes and repeat, in render order.

    Every recorded light is named by its light key; unknown, duplicate or missing lights are refused.
    """
    paths = light_paths_by_key(light["path"] for light in manifest["lights"])
    every = frozenset(paths.values())
    tones, exposure = manifest["tone_settings"], manifest["camera_exposure"]
    cases = [Case("all", "live", every)]
    if "singles" in groups:
        cases.append(Case("none", "singles", frozenset()))
        cases += [Case(name, "singles", frozenset({paths[name]})) for name in SINGLE_LIGHT_CASES]
    if "probes" in groups:
        cases += [
            Case("all__tonemap_time_x2", "probes", every,
                 tone_overrides={TONEMAP_EXPOSURE_TIME_KEY: 2.0 * float(tones[TONEMAP_EXPOSURE_TIME_KEY])}),
            Case("all__camera_time_x2", "probes", every,
                 camera_overrides={"exposure:time": 2.0 * float(exposure["exposure:time"])}),
            Case("all__camera_ev_plus1", "probes", every,
                 camera_overrides={"exposure": float(exposure["exposure"]) + 1.0}),
            Case("all__op1", "probes", every, tone_overrides={TONEMAP_OP_KEY: 1}),
            Case("all__op1_srgb_off", "probes", every, tone_overrides={TONEMAP_OP_KEY: 1, TONEMAP_SRGB_KEY: False}),
        ]
    if "repeat" in groups:
        cases.append(Case("all_repeat", "repeat", every))
    return cases


# ========================================================================================================
# NATIVE RUN: ONE FRAME, DERIVED SCENE AND THE KIT-SIDE SESSION
# ========================================================================================================
def calibrate_frame(session, frame, cases, args, *, first) -> dict:
    """Render every case of one frame, stop at a live-image mismatch, then analyse and write summary.json."""
    frame_id = frame["frame_id"]
    directory = args.output / "frames" / f"{frame_id:06d}"
    directory.mkdir(parents=True)
    write_status(args.output, "set_frame_pose", frame_id=frame_id)
    session.set_frame_pose(frame["row"])
    if first:
        write_status(args.output, "warm_up", frame_id=frame_id)
        session.warm_up()
        write_status(args.output, "check_light_toggle", frame_id=frame_id)
        atomic_json(args.output / "light_toggle.json", session.check_light_toggle())
    original, mask = read_png(frame["original_rt"]), read_png(frame["component_ids"])
    for case in cases:
        write_status(args.output, "render_case", frame_id=frame_id, case=case.name)
        with session.case_applied(case) as applied:
            receipt = session.render(args.rt_subframes)
            ldr, hdr = session.read_images()
        write_case(directory, case.name, ldr, hdr, record={**case.record(), **applied, "render": receipt},
                   hdr_dtype=args.hdr_dtype)
        if case.name == "all" and args.abort_ldr_mad is not None:
            live = ldr_comparison(ldr, original, mask)
            if live["mad"] > args.abort_ldr_mad:
                raise LiveImageMismatch(frame_id, live, args.abort_ldr_mad)
    write_status(args.output, "analyse_frame", frame_id=frame_id)
    summary = {"frame_id": frame_id, "original_rt": str(frame["original_rt"]),
               "component_ids": str(frame["component_ids"]), "light_toggle_method": session.toggle["method"],
               **analyze_frame(directory, [case.name for case in cases], mask, original)}
    atomic_json(directory / "summary.json", summary)
    return summary


def derive_scene(source_scene, output_scene):
    """Export a flattened copy without the live /Render products and SDG graph.

    Returns the copy, each live render product's record, and each product's omni:rtx attributes as (type, value) so
    the calibration product can be given the same settings.
    """
    from pxr import Usd

    layer = Usd.Stage.Open(str(source_scene)).Flatten(addSourceFileComment=False)
    stage = Usd.Stage.Open(layer)
    render = stage.GetPrimAtPath("/Render")
    live_products, live_attributes = {}, {}
    if render:
        for prim in Usd.PrimRange(render):
            if prim.GetTypeName() != "RenderProduct":
                continue
            path = str(prim.GetPath())
            live_products[path] = render_product_record(prim)
            live_attributes[path] = {attribute.GetName(): (attribute.GetTypeName(), attribute.Get())
                                     for attribute in render_product_attributes(prim)}
        if not stage.RemovePrim("/Render"):
            raise RuntimeError("Could not remove the exported /Render products from the calibration scene")
    layer.Export(str(output_scene))
    return Path(output_scene), live_products, live_attributes


class RtxSession:
    """Own the Kit-side state of one run: stage, settings, timeline, render product, annotators and light toggles."""

    def __init__(self, app, args, manifest):
        """Stop the timeline and keep Replicator from capturing on play before any stage is opened."""
        import carb
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd

        self.app, self.args, self.manifest, self.rep = app, args, manifest, rep
        self.width, self.height = manifest["resolution"]
        self.context = omni.usd.get_context()
        self.settings = carb.settings.get_settings()
        self.settings_before_open = self.snapshot()
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.stop()
        self.timeline.set_auto_update(False)
        self.timeline.commit_silently()
        rep.orchestrator.set_capture_on_play(False)
        self.light_paths = [light["path"] for light in manifest["lights"]]
        self.toggle = {"method": TOGGLE_METHODS[0], "checked": False, "effective": None}
        self.stage = self.camera = self.render_product = None
        self.tone_readback, self.render_product_parity, self.annotators = {}, {}, {}

    # Preparation: scene, settings, capture and settings.json ----------------------------------------------
    def prepare(self, source_scene, camera_path, runtime):
        """Open the derived scene, apply the recorded render settings, attach the annotators, write settings.json."""
        import omni.kit.app
        import omni.kit.viewport.utility as vp

        output = self.args.output
        write_status(output, "derive_scene")
        scene, live_products, live_attributes = derive_scene(source_scene, output / "calibration_scene.usdc")
        write_status(output, "open_scene")
        if not self.context.open_stage(str(scene)):
            raise RuntimeError(f"Kit could not open {scene}")
        for _ in range(self.args.open_updates):
            self.app.update()
        self.stage = self.context.get_stage()
        settings_after_open = self.snapshot()
        # isaaclab.python.kit disables the orchestrator that drives step_async.
        self.settings.set_bool(ORCHESTRATOR_ENABLED_KEY, True)
        viewport = vp.get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = False
        self.camera = self.stage.GetPrimAtPath(camera_path)
        if not self.camera:
            raise ValueError(f"Recorded sensor camera is missing from the scene: {camera_path}")
        self._check_lights_and_optics()
        write_status(output, "apply_render_settings")
        self.tone_readback = self.apply_render_settings()
        settings_after_apply = self.snapshot()
        write_status(output, "create_capture")
        self.create_capture(camera_path)
        self.render_product_parity = self.match_live_render_product(live_products, live_attributes, camera_path)
        exposure = self.camera_exposure()
        atomic_json(output / "settings.json", {
            "schema": SCHEMA, "experience": EXPERIENCE, "runtime": runtime,
            "kit_version": omni.kit.app.get_app().get_kit_version(),
            "scene": {"source_scene": str(source_scene), "source_scene_sha256": self.manifest["scene_sha256"],
                      "calibration_scene": str(scene), "removed_roots": ["/Render"] if live_products else []},
            "settings_before_open": self.settings_before_open, "settings_after_open": settings_after_open,
            "settings_changed_by_open": settings_diff(self.settings_before_open, settings_after_open),
            "settings_after_apply": settings_after_apply,
            "settings_changed_by_apply": settings_diff(settings_after_open, settings_after_apply),
            "tone_readback": self.tone_readback, "manifest_tone_settings": self.manifest["tone_settings"],
            "tone_match_source": True, "camera_prim": camera_path, "camera_exposure": exposure,
            "manifest_camera_exposure": self.manifest["camera_exposure"],
            "camera_exposure_match_source": all(setting_equal(self.manifest["camera_exposure"][name], exposure[name])
                                                for name in CAMERA_EXPOSURE_ATTRIBUTES),
            "lights": self.light_attributes(), "live_render_products": live_products,
            "render_product": self.render_product_parity,
        })

    def _check_lights_and_optics(self):
        """Require the 12 recorded lights and the recorded camera optics, including the original clipping range."""
        missing = [path for path in self.light_paths if not self.stage.GetPrimAtPath(path)]
        if missing:
            raise ValueError(f"Recorded lights are missing from the scene: {missing}")
        calibration = self.manifest["camera_calibration"]
        for key, attribute in CAMERA_OPTICS_ATTRIBUTES.items():
            value = usd_json(self.camera.GetAttribute(attribute).Get())
            if not setting_equal(calibration[key], value):
                raise ValueError(f"Scene camera {attribute}={value} differs from the recorded {key}={calibration[key]}")

    def apply_render_settings(self) -> dict:
        """Select real-time path tracing, write the recorded tone keys to /rtx and /rtx-defaults, verify by readback.

        A stage open re-applies /rtx-defaults over /rtx, so both branches carry the recorded values.
        """
        self.settings.set_string("/rtx/rendermode", RT_RENDER_MODE)
        self.settings.set_bool("/renderer/multiGpu/enabled", False)
        recorded = {key: value for key, value in self.manifest["tone_settings"].items() if value is not None}
        for key, value in recorded.items():
            for branch in (key, defaults_key(key)):
                set_typed(self.settings, branch, value)
        for _ in range(self.args.settle_updates):
            self.app.update()
        readback = self.read_tones()
        mismatched = {branch: [value, readback.get(branch)] for key, value in recorded.items()
                      for branch in (key, defaults_key(key)) if not setting_equal(value, readback.get(branch))}
        if mismatched or readback[HISTOGRAM_KEY]:
            raise RuntimeError(f"Recorded tone settings did not hold (or auto-exposure is on): {mismatched}")
        return readback

    def create_capture(self, camera_path):
        """Create one render product with LDR 'rgb' and 'HdrColor' attached."""
        self.render_product = self.rep.create.render_product(camera_path, (self.width, self.height),
                                                             name=RENDER_PRODUCT_NAME)
        for name in ("rgb", "HdrColor"):
            annotator = self.rep.AnnotatorRegistry.get_annotator(name)
            annotator.attach([self.render_product])
            self.annotators[name] = annotator

    def match_live_render_product(self, live_products, live_attributes, camera_path) -> dict:
        """Give the calibration product the live sensor product's omni:rtx values and the real-time render mode.

        Returns what was copied, the product's record and its remaining differences from the live sensor product, so
        the 'none' (ambient) result is read in context.
        """
        from pxr import Sdf

        sensors = [path for path, record in live_products.items() if record["camera"] == [camera_path]]
        if len(sensors) > 1:
            raise ValueError(f"More than one live render product views {camera_path}: {sensors}")
        live_path = sensors[0] if sensors else None
        prim = self.stage.GetPrimAtPath(self.render_product.path)
        copied = []
        for name, (type_name, value) in sorted(live_attributes.get(live_path, {}).items()):
            if value is not None and not name.startswith(RENDER_PRODUCT_NOT_COPIED):
                prim.CreateAttribute(name, type_name).Set(value)
                copied.append(name)
        mode = prim.GetAttribute(RENDER_PRODUCT_MODE_ATTRIBUTE)
        if not mode:
            mode = prim.CreateAttribute(RENDER_PRODUCT_MODE_ATTRIBUTE, Sdf.ValueTypeNames.Token)
        mode.Set(RT_RENDER_MODE)
        record = {"path": str(self.render_product.path), **render_product_record(prim)}
        if record.get(RENDER_PRODUCT_MODE_ATTRIBUTE) != RT_RENDER_MODE:
            raise RuntimeError(f"Calibration render product mode is {record.get(RENDER_PRODUCT_MODE_ATTRIBUTE)!r}, "
                               f"not {RT_RENDER_MODE}")
        live = live_products.get(live_path, {})
        return {"live_sensor_render_product": live_path, "copied_attributes": copied, "rendermode": RT_RENDER_MODE,
                "live_rendermode": live.get(RENDER_PRODUCT_MODE_ATTRIBUTE), "record": record,
                "diff_vs_live_sensor": settings_diff(_rtx_values(live), _rtx_values(record))}

    def release(self):
        """Detach both annotators and destroy the render product."""
        for annotator in self.annotators.values():
            annotator.detach([self.render_product.path])
        self.render_product.destroy()

    def setup_record(self) -> dict:
        """The run's own setup that the evidence is read against: light toggle, tone readback, render product."""
        return {"light_toggle": self.toggle, "tone_readback": self.tone_readback,
                "render_product": self.render_product_parity}

    # Frame state and rendering -------------------------------------------------------------------------
    def set_frame_pose(self, row):
        """Author the recorded camera, Inspector body and light matrices; light intensities stay untouched."""
        apply_pose_usd(self.stage, row)

    def render(self, rt_subframes) -> dict:
        """Render one zero-dt Replicator step under the wall-clock deadline; refuse any timeline movement."""
        before = (self.timeline.get_current_time(), self.timeline.is_playing())
        started = time.monotonic()
        drive_updates(self._step_steps(rt_subframes), self.app.update)
        if (self.timeline.get_current_time(), self.timeline.is_playing()) != before:
            raise RuntimeError("A calibration render moved or started the timeline")
        return {"rt_subframes": rt_subframes, "wall_s": time.monotonic() - started}

    def _step_steps(self, rt_subframes):
        """Yield app-update requests until the async Replicator step completes; the synchronous step can spin."""
        future = asyncio.ensure_future(self.rep.orchestrator.step_async(
            rt_subframes=rt_subframes, delta_time=0.0, pause_timeline=True, wait_for_render=True))
        deadline = time.monotonic() + self.args.timeout_s
        try:
            while not future.done():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Replicator step did not finish within {self.args.timeout_s:g} s")
                yield
            future.result()
        finally:
            if not future.done():
                future.cancel()

    def read_images(self):
        """Return copies of the LDR (uint8 RGBA) and HdrColor (float16 RGBA) buffers at the source resolution."""
        ldr, hdr = annotator_array(self.annotators["rgb"]), annotator_array(self.annotators["HdrColor"])
        shape = (self.height, self.width, 4)
        if ldr.dtype != np.uint8 or ldr.shape != shape or hdr.dtype != np.float16 or hdr.shape != shape:
            raise RuntimeError(f"Unexpected annotator buffers: rgb {ldr.dtype}{ldr.shape}, "
                               f"HdrColor {hdr.dtype}{hdr.shape}; expected {shape}")
        return ldr, hdr

    def warm_up(self) -> int:
        """Render single subframes until the LDR buffer holds an image; the first step after an open does not."""
        for count in range(1, self.args.warmup_steps + WARMUP_EXTRA_RENDERS + 1):
            self.render(1)
            ldr = annotator_array(self.annotators["rgb"])
            if count >= self.args.warmup_steps and ldr.size and ldr.any():
                return count
        raise TimeoutError("The render product stayed empty during warm-up")

    def check_light_toggle(self) -> dict:
        """Render 'none' by hiding lights and by hiding plus zeroing intensity; choose a method and judge it."""
        self.render(self.args.rt_subframes)
        live = mean_hdr(self.read_images()[1])
        dark = {}
        for method in TOGGLE_METHODS:
            with self.case_applied(Case("none", "toggle_check", frozenset()), method=method):
                self.render(self.args.rt_subframes)
                dark[method] = mean_hdr(self.read_images()[1])
        self.toggle = {**choose_light_toggle(live, *(dark[method] for method in TOGGLE_METHODS)), "checked": True}
        return self.toggle

    @contextmanager
    def case_applied(self, case, *, method=None):
        """Apply a case's light toggles and overrides, settle, yield the readback, and always restore the live state.

        Enabled lights keep their authored state, so 'all' is exactly the recorded scene.
        """
        from pxr import UsdGeom

        method = method or self.toggle["method"]
        restore = []
        try:
            hidden = [path for path in self.light_paths if path not in case.enabled]
            for path in hidden:
                prim = self.stage.GetPrimAtPath(path)
                visibility = UsdGeom.Imageable(prim).GetVisibilityAttr()
                restore.append(attribute_restorer(visibility))
                visibility.Set(UsdGeom.Tokens.invisible)
                if method == "visibility_and_intensity":
                    for name in LIGHT_INTENSITY_ATTRIBUTES:
                        attribute = prim.GetAttribute(name)
                        if attribute and attribute.HasValue():
                            restore.append(attribute_restorer(attribute))
                            attribute.Set(0.0)
            for key, value in case.tone_overrides.items():
                for branch in (key, defaults_key(key)):
                    restore.append(self.setting_restorer(branch))
                    set_typed(self.settings, branch, value)
            for name, value in case.camera_overrides.items():
                attribute = self.camera.GetAttribute(name)
                restore.append(attribute_restorer(attribute))
                attribute.Set(value)
            for _ in range(self.args.settle_updates):
                self.app.update()
            yield {"toggle_method": method, "hidden_lights": hidden, "tone_readback": self.read_tones(),
                   "camera_exposure": self.camera_exposure()}
        finally:
            for undo in reversed(restore):
                undo()

    # Readback ------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {root: self.settings.get(root) for root in SNAPSHOT_ROOTS}

    def read_tones(self) -> dict:
        return {branch: self.settings.get(branch) for key in TONE_KEYS for branch in (key, defaults_key(key))}

    def camera_exposure(self) -> dict:
        return {name: usd_json(self.camera.GetAttribute(name).Get()) for name in CAMERA_EXPOSURE_ATTRIBUTES}

    def light_attributes(self) -> dict:
        return {path: {attribute.GetName(): usd_json(attribute.Get())
                       for attribute in self.stage.GetPrimAtPath(path).GetAttributes()
                       if not attribute.GetName().startswith("xformOp")}
                for path in self.light_paths}

    def setting_restorer(self, key):
        """Return a callable that restores a carb setting's current value, or removes a setting that did not exist."""
        value = self.settings.get(key)
        if value is None:
            return lambda: self.settings.destroy_item(key)
        return lambda: set_typed(self.settings, key, value)


# ========================================================================================================
# KIT AND USD HELPERS: TYPED SETTINGS, RESTORERS AND SETTING DIFFS (USD values as JSON: flight_export)
# ========================================================================================================
def defaults_key(key) -> str:
    """Return the /rtx-defaults twin of an /rtx setting."""
    if not key.startswith("/rtx/"):
        raise ValueError(f"Not an /rtx setting: {key}")
    return "/rtx-defaults/" + key[len("/rtx/"):]


def set_typed(settings, key, value):
    """Write a carb setting with the type of its JSON value: bool before int, lists as float arrays."""
    if isinstance(value, bool):
        settings.set_bool(key, value)
    elif isinstance(value, int):
        settings.set_int(key, value)
    elif isinstance(value, float):
        settings.set_float(key, value)
    elif isinstance(value, str):
        settings.set_string(key, value)
    elif isinstance(value, (list, tuple)):
        settings.set_float_array(key, [float(item) for item in value])
    else:
        raise TypeError(f"Unsupported setting value for {key}: {value!r}")


def setting_equal(expected, actual) -> bool:
    """Compare a recorded value with a readback: exact for bools and strings, float tolerance otherwise."""
    if isinstance(expected, (bool, str)) or isinstance(actual, (bool, str)) or expected is None or actual is None:
        return expected == actual
    if isinstance(expected, (list, tuple)) or isinstance(actual, (list, tuple)):
        return (isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple))
                and len(expected) == len(actual) and all(map(setting_equal, expected, actual)))
    return math.isclose(float(expected), float(actual), rel_tol=1e-6, abs_tol=1e-12)


def attribute_restorer(attribute):
    """Return a callable that puts back an attribute's authored value, or clears an opinion it did not have."""
    if attribute.HasAuthoredValue():
        value = attribute.Get()
        return lambda: attribute.Set(value)
    return attribute.Clear


def annotator_array(annotator) -> np.ndarray:
    """Copy an annotator's current buffer; some annotators wrap it in a dict under 'data'."""
    data = annotator.get_data()
    return np.array(data["data"] if isinstance(data, dict) else data)


def flatten_settings(tree, prefix="") -> dict:
    """Flatten nested setting dictionaries to {'/path/key': value}."""
    if not isinstance(tree, dict):
        return {prefix: tree}
    flat = {}
    for key, value in tree.items():
        flat.update(flatten_settings(value, f"{prefix}/{key}" if prefix else str(key)))
    return flat


def settings_diff(before, after) -> dict:
    """Return {path: [before, after]} for every flattened setting that changed, appeared or disappeared."""
    old, new = flatten_settings(before), flatten_settings(after)
    return {key: [old.get(key), new.get(key)] for key in sorted(old.keys() | new.keys())
            if old.get(key) != new.get(key)}


def _rtx_values(record) -> dict:
    return {key: value for key, value in record.items() if key.startswith(RENDER_PRODUCT_PREFIX)}


# ========================================================================================================
# ANALYSIS (NUMPY ONLY): CLASS MEANS, LIVE CHECK, ADDITIVITY, PROBES, TONE CURVE, STABILITY
# ========================================================================================================
def analyze_frame(frame_dir, case_names, mask, original_rgba) -> dict:
    """Analyse one frame's saved cases; checks whose cases were not rendered are left out."""
    frame_dir = Path(frame_dir)
    names = set(case_names)

    def hdr(name):
        return np.load(frame_dir / f"{name}__hdr.npy", mmap_mode="r")

    def ldr(name):
        return read_png(frame_dir / f"{name}__ldr.png")

    summary = {"cases": list(case_names),
               "per_class": {name: {"hdr": class_means(hdr(name), mask), "ldr": class_means(ldr(name)[..., :3], mask)}
                             for name in case_names},
               "live_check": ldr_comparison(ldr("all"), original_rgba, mask)}
    if names >= {"none", *SINGLE_LIGHT_CASES}:
        singles_sum = np.zeros(np.shape(hdr("all")), dtype=np.float64)
        for name in SINGLE_LIGHT_CASES:
            singles_sum += hdr(name)
        summary["additivity"] = additivity(hdr("all"), singles_sum, hdr("none"), len(SINGLE_LIGHT_CASES), mask)
    probes = {name: probe_ratios(hdr(base), hdr(name), ldr(base), ldr(name))
              for name, base in PROBE_BASELINES.items() if name in names and base in names}
    if probes:
        summary["probes"] = probes
        summary["hdr_semantics"] = hdr_semantics(probes)
    summary["tone_curve"] = {name: tone_curve(hdr(name), ldr(name), mask) for name in TONE_CURVE_CASES if name in names}
    if "all_repeat" in names:
        summary["stability"] = stability(hdr("all"), hdr("all_repeat"), ldr("all"), ldr("all_repeat"))
    return summary


def class_means(image, mask) -> dict:
    """Return per-family pixel counts and finite means of an (H, W, C) image; 255 in the mask is ignored.

    Families present in the mask are keyed by name; 'labelled' pools families 0-9. Pixels with any non-finite
    channel are counted separately and left out of the mean.
    """
    pixels = np.asarray(image, dtype=np.float64)
    pixels = pixels.reshape(-1, pixels.shape[-1])
    labels = np.asarray(mask).astype(np.intp).ravel()
    if labels.size != pixels.shape[0]:
        raise ValueError("Image and component mask resolutions differ")
    finite = np.isfinite(pixels).all(axis=1)
    counts = np.bincount(labels[finite], minlength=256)
    nonfinite = np.bincount(labels[~finite], minlength=256)
    sums = np.stack([np.bincount(labels[finite], weights=pixels[finite, channel], minlength=256)
                     for channel in range(pixels.shape[1])], axis=1)
    groups = {name: [class_id] for class_id, name in CLASS_NAMES.items()
              if counts[class_id] or nonfinite[class_id]}
    groups["labelled"] = list(CLASS_NAMES)
    result = {}
    for name, ids in groups.items():
        count = int(counts[ids].sum())
        result[name] = {"pixels": count, "nonfinite_pixels": int(nonfinite[ids].sum()),
                        "mean": (sums[ids].sum(axis=0) / count).tolist() if count else None}
    return result


def ldr_comparison(rendered_rgba, original_rgba, mask) -> dict:
    """Compare two 8-bit images on RGB: mean abs and signed difference, PSNR and per-family mean abs difference."""
    rendered, original = np.asarray(rendered_rgba)[..., :3], np.asarray(original_rgba)[..., :3]
    if rendered.shape != original.shape:
        raise ValueError(f"Image shapes differ: {rendered.shape} vs {original.shape}")
    difference = rendered.astype(np.int16) - original.astype(np.int16)
    absolute = np.abs(difference)
    mse = float(np.mean(difference.astype(np.float64) ** 2))
    signed, unsigned = class_means(difference, mask), class_means(absolute, mask)
    return {"mad": float(absolute.mean()), "mean_signed": float(difference.mean()), "max_abs": int(absolute.max()),
            "psnr_db": 10.0 * math.log10(255.0 ** 2 / mse) if mse > 0 else None,
            "per_class": {name: {"pixels": entry["pixels"],
                                 "mad": float(np.mean(entry["mean"])) if entry["mean"] else None,
                                 "mean_signed": float(np.mean(signed[name]["mean"])) if entry["mean"] else None}
                          for name, entry in unsigned.items()}}


def additivity(all_hdr, singles_sum, none_hdr, single_count, mask) -> dict:
    """Per-family residual of all - (sum of singles - (n - 1) * none); every single also carries the 'none' term."""
    live = np.asarray(all_hdr, dtype=np.float64)
    residual = live - (np.asarray(singles_sum, dtype=np.float64)
                       - (single_count - 1) * np.asarray(none_hdr, dtype=np.float64))
    live_means, residual_means = class_means(live, mask), class_means(residual, mask)
    absolute_means = class_means(np.abs(residual), mask)
    per_class = {}
    for name, entry in residual_means.items():
        if entry["mean"] is None:
            continue
        scale = float(np.mean(np.abs(live_means[name]["mean"]))) if live_means[name]["mean"] else 0.0
        per_class[name] = {"pixels": entry["pixels"], "residual_mean": entry["mean"],
                           "abs_residual_mean": absolute_means[name]["mean"], "all_mean": live_means[name]["mean"],
                           "relative_residual": float(np.mean(np.abs(entry["mean"]))) / scale if scale > 0 else None}
    return {"single_count": single_count, "per_class": per_class}


def probe_ratios(base_hdr, probe_hdr, base_ldr, probe_ldr, *, min_hdr=PROBE_MIN_HDR) -> dict:
    """Median probe/base ratios: HDR over elements whose base exceeds min_hdr, LDR over those that stay unclipped."""
    base, probe = (np.asarray(image, dtype=np.float64)[..., :3] for image in (base_hdr, probe_hdr))
    selected = np.isfinite(base) & np.isfinite(probe) & (base > min_hdr)
    base_levels, probe_levels = (np.asarray(image)[..., :3].astype(np.float64) for image in (base_ldr, probe_ldr))
    unclipped = selected & (base_levels > 0) & (base_levels < 255) & (probe_levels < 255)
    return {"hdr_median_ratio": _median_ratio(probe, base, selected), "hdr_elements": int(selected.sum()),
            "ldr_median_ratio": _median_ratio(probe_levels, base_levels, unclipped),
            "ldr_elements": int(unclipped.sum())}


def hdr_semantics(probes, *, tolerance=RATIO_TOLERANCE) -> dict:
    """Classify probe ratios: does HDR follow each exposure and the camera EV, change with the operator, is sRGB on.

    Each answer is True, False or None when the ratio fits neither reading (or the probe was not rendered).
    """
    def ratio(name, kind):
        return probes[name][f"{kind}_median_ratio"] if name in probes else None

    srgb_off = ratio("all__op1_srgb_off", "ldr")
    if srgb_off is None:
        srgb_applied = None
    elif abs(srgb_off - 1.0) <= tolerance:
        srgb_applied = False
    else:
        srgb_applied = True if srgb_off < 1.0 - tolerance else None
    op_ratio = ratio("all__op1", "hdr")
    return {"hdr_scales_with_tonemap_exposure": _doubled(ratio("all__tonemap_time_x2", "hdr"), tolerance),
            "hdr_scales_with_camera_exposure": _doubled(ratio("all__camera_time_x2", "hdr"), tolerance),
            "hdr_scales_with_camera_ev": _doubled(ratio("all__camera_ev_plus1", "hdr"), tolerance),
            "hdr_changes_with_op": None if op_ratio is None else abs(op_ratio - 1.0) > tolerance,
            "ldr_srgb_applied": srgb_applied}


def tone_curve(hdr, ldr, mask=None, *, bins=TONE_BINS, hdr_min=TONE_HDR_MIN, min_count=TONE_MIN_COUNT) -> dict:
    """Measure LDR against HDR per channel: medians over log HDR bins and an inverse LUT over the 256 LDR levels.

    Both directions also carry a count-weighted non-decreasing fit; pixels ignored by the mask are left out. Each
    forward curve also records the median level of the elements below hdr_min, the table's HDR-zero point.
    """
    values = np.asarray(hdr, dtype=np.float64)[..., :3]
    levels = np.asarray(ldr)[..., :3]
    keep = np.ones(values.shape[:2], dtype=bool) if mask is None else np.asarray(mask) != IGNORE_ID
    curve = {"bins": bins, "hdr_min": hdr_min, "min_count": min_count, "channels": {}, "inverse": {}}
    for index, channel in enumerate(CHANNELS):
        x, y = values[..., index][keep], levels[..., index][keep].astype(np.intp)
        finite = np.isfinite(x)
        curve["channels"][channel] = _forward_curve(x[finite], y[finite], bins, hdr_min, min_count)
        curve["inverse"][channel] = _inverse_curve(x[finite], y[finite], min_count)
    return curve


def stability(base_hdr, repeat_hdr, base_ldr, repeat_ldr) -> dict:
    """Difference between two renders of the same state: HDR mean abs (absolute and relative) and LDR mean abs."""
    base, repeat = (np.asarray(image, dtype=np.float64)[..., :3] for image in (base_hdr, repeat_hdr))
    finite = np.isfinite(base) & np.isfinite(repeat)
    hdr_mad = float(np.abs(base - repeat)[finite].mean()) if finite.any() else None
    hdr_mean = float(np.abs(base[finite]).mean()) if finite.any() else None
    levels = (np.asarray(base_ldr)[..., :3].astype(np.int16) - np.asarray(repeat_ldr)[..., :3].astype(np.int16))
    return {"hdr_mad": hdr_mad, "hdr_mean": hdr_mean,
            "hdr_relative_mad": hdr_mad / hdr_mean if hdr_mean else None,
            "ldr_mad": float(np.abs(levels).mean()), "ldr_max_abs": int(np.abs(levels).max())}


def choose_light_toggle(mean_all, mean_none_visibility, mean_none_visibility_and_intensity,
                        *, tolerance=TOGGLE_RELATIVE_TOLERANCE, max_dark_fraction=TOGGLE_MAX_DARK_FRACTION) -> dict:
    """Keep hiding lights alone unless zeroing intensity as well darkens 'none' further; judge the chosen method.

    The toggle is effective only when the chosen 'none' falls below max_dark_fraction of 'all'; otherwise the lights
    never turned off and every single-light case is close to 'all'.
    """
    if not mean_all > 0:
        raise RuntimeError("The live-state render is black; the calibration cannot measure anything")
    gap = (mean_none_visibility - mean_none_visibility_and_intensity) / mean_all
    method = TOGGLE_METHODS[1] if gap > tolerance else TOGGLE_METHODS[0]
    dark = mean_none_visibility if method == TOGGLE_METHODS[0] else mean_none_visibility_and_intensity
    return {"method": method, "effective": dark / mean_all < max_dark_fraction, "dark_fraction": dark / mean_all,
            "max_dark_fraction": max_dark_fraction, "mean_hdr_all": mean_all,
            "mean_hdr_none_visibility": mean_none_visibility,
            "mean_hdr_none_visibility_and_intensity": mean_none_visibility_and_intensity,
            "relative_gap": gap, "tolerance": tolerance}


def isotonic_increasing(values, weights=None) -> np.ndarray:
    """Weighted least-squares non-decreasing fit (pool adjacent violators)."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.ones_like(values) if weights is None else np.asarray(weights, dtype=np.float64)
    levels, totals, sizes = [], [], []
    for value, weight in zip(values, weights):
        levels.append(value)
        totals.append(weight)
        sizes.append(1)
        while len(levels) > 1 and levels[-2] > levels[-1]:
            total = totals[-2] + totals[-1]
            levels[-2] = (levels[-2] * totals[-2] + levels[-1] * totals[-1]) / total
            totals[-2], sizes[-2] = total, sizes[-2] + sizes[-1]
            del levels[-1], totals[-1], sizes[-1]
    return np.repeat(np.asarray(levels, dtype=np.float64), sizes)


def group_medians(keys, values, groups):
    """Return (medians, counts) of values for each integer key in [0, groups); NaN where a key has no values."""
    keys = np.asarray(keys, dtype=np.intp)
    order = np.lexsort((values, keys))
    ordered = np.asarray(values, dtype=np.float64)[order]
    counts = np.bincount(keys, minlength=groups)[:groups]
    starts = np.cumsum(counts) - counts
    medians = np.full(groups, np.nan)
    present = counts > 0
    low = starts[present] + (counts[present] - 1) // 2
    high = starts[present] + counts[present] // 2
    medians[present] = 0.5 * (ordered[low] + ordered[high])
    return medians, counts


def mean_hdr(hdr) -> float:
    """Mean of the finite RGB values of an HDR buffer."""
    values = np.asarray(hdr, dtype=np.float64)[..., :3]
    return float(values[np.isfinite(values)].mean())


def hdr_stats(hdr) -> dict:
    """Raw HdrColor RGB statistics: dtype, NaN/inf/negative counts, finite maximum and per-channel percentiles."""
    rgb = np.asarray(hdr)[..., :3]
    values = rgb.astype(np.float32)
    finite = np.isfinite(values)
    channels = {}
    for index, channel in enumerate(CHANNELS):
        data = values[..., index][finite[..., index]]
        channels[channel] = (dict(zip(("p50", "p99", "p99_9"), map(float, np.percentile(data, (50, 99, 99.9)))))
                             if data.size else None)
    return {"dtype": str(rgb.dtype), "nan": int(np.isnan(values).sum()), "inf": int(np.isinf(values).sum()),
            "negative": int((values < 0).sum()), "max_finite": float(values[finite].max()) if finite.any() else None,
            "channels": channels}


def ldr_stats(ldr) -> dict:
    """Per-channel mean and the fractions of pixels at 0 and at 255 of an 8-bit image."""
    rgb = np.asarray(ldr)[..., :3].reshape(-1, 3)
    return {"mean": rgb.mean(axis=0).tolist(), "clipped_fraction": (rgb == 255).mean(axis=0).tolist(),
            "zero_fraction": (rgb == 0).mean(axis=0).tolist()}


def level_residual(predicted, rendered, mask, valid) -> dict:
    """Median and 95th-percentile abs RGB difference in 8-bit levels, overall and per family; 255 is ignored."""
    difference = np.abs(np.asarray(predicted, dtype=np.int16) - np.asarray(rendered, dtype=np.int16))
    labels = np.asarray(mask)
    keep = np.asarray(valid, dtype=bool) & (labels != IGNORE_ID)

    def residual(selected):
        values = difference[selected]
        return {"pixels": int(selected.sum()), "median_abs_dn": float(np.median(values)) if values.size else None,
                "p95_abs_dn": float(np.percentile(values, 95)) if values.size else None}

    per_class = {}
    for class_id, name in CLASS_NAMES.items():
        selected = keep & (labels == class_id)
        if selected.any():
            per_class[name] = residual(selected)
    return {**residual(keep), "per_class": per_class}


def _median_ratio(numerator, denominator, selected):
    return float(np.median(numerator[selected] / denominator[selected])) if selected.any() else None


def _doubled(ratio, tolerance):
    """True for a ratio near 2, False near 1, None otherwise."""
    if ratio is None:
        return None
    if abs(ratio / 2.0 - 1.0) <= tolerance:
        return True
    return False if abs(ratio - 1.0) <= tolerance else None


def _forward_curve(x, y, bins, hdr_min, min_count) -> dict:
    """Median LDR level in log-spaced HDR bins from hdr_min to the largest value (sparse bins dropped), plus the
    count and median level of the elements below hdr_min."""
    above = x >= hdr_min
    below = {"count": int((~above).sum()), "ldr_median": float(np.median(y[~above])) if (~above).any() else None}
    x, y = x[above], y[above]
    if not x.size or x.max() <= hdr_min:
        return {"hdr": [], "ldr_median": [], "count": [], "ldr_isotonic": [], "below_hdr_min": below}
    edges = np.geomspace(hdr_min, x.max(), bins + 1)
    medians, counts = group_medians(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1), y, bins)
    kept = counts >= min_count
    return {"hdr": np.sqrt(edges[:-1] * edges[1:])[kept].tolist(), "ldr_median": medians[kept].tolist(),
            "count": counts[kept].tolist(), "ldr_isotonic": isotonic_increasing(medians[kept], counts[kept]).tolist(),
            "below_hdr_min": below}


def _inverse_curve(x, y, min_count) -> dict:
    """Median HDR value for each populated LDR level 0-255."""
    medians, counts = group_medians(y, x, 256)
    kept = counts >= min_count
    return {"ldr": np.flatnonzero(kept).tolist(), "hdr_median": medians[kept].tolist(), "count": counts[kept].tolist(),
            "hdr_isotonic": isotonic_increasing(medians[kept], counts[kept]).tolist()}


# ========================================================================================================
# RUN SUMMARY: STATISTICS, EVIDENCE, EXPOSURE AND TONE FITS, DRAFT RASTER LIGHT CALIBRATION
# ========================================================================================================
def write_results(output, summaries, manifest, setup) -> dict:
    """Write stats.json, the evidence and, when it validates, the draft; return what completed.json records of them.

    A draft the Raster's loader refuses is recorded as draft_error in the evidence instead of failing the run, since
    every render and statistic is already on disk.
    """
    output = Path(output)
    atomic_json(output / "stats.json", run_statistics(summaries, setup["light_toggle"]))
    evidence = calibration_evidence(summaries, manifest, setup)
    source = (f"draft from {SCHEMA} run {output.name} (capture {manifest['capture_run_id']}, frames "
              f"{', '.join(str(frame_id) for frame_id in summaries)}; see {LIGHT_CALIBRATION_EVIDENCE})")
    draft = None
    try:
        draft = draft_light_calibration(evidence, source=source)
    except ValueError as error:
        evidence["draft_error"] = str(error)
    if draft is not None and "tone" in draft:
        evidence["tone_residual"] = tone_residuals(output / "frames", summaries, draft["tone"])
    atomic_json(output / LIGHT_CALIBRATION_EVIDENCE, evidence)
    if draft is not None:
        atomic_json(output / LIGHT_CALIBRATION_DRAFT, draft)
    return {"light_calibration_draft": LIGHT_CALIBRATION_DRAFT if draft is not None else None,
            "draft_error": evidence.get("draft_error"),
            "tone_residual_passes": evidence.get("tone_residual", {}).get("passes")}


def run_statistics(summaries, toggle) -> dict:
    """Collect each frame's headline numbers and the HDR semantics on which every frame agrees."""
    def per_frame(read):
        return {str(frame_id): read(summary) for frame_id, summary in summaries.items()}

    return {
        "schema": SCHEMA, "frames": list(summaries), "light_toggle": toggle,
        "live_check": per_frame(lambda s: {key: s["live_check"][key] for key in ("mad", "mean_signed", "psnr_db")}),
        "additivity_relative_residual": per_frame(
            lambda s: s.get("additivity", {}).get("per_class", {}).get("labelled", {}).get("relative_residual")),
        "probes": per_frame(lambda s: s.get("probes")),
        "hdr_semantics": merged_semantics(summaries),
        "stability": per_frame(lambda s: s.get("stability")),
    }


def merged_semantics(summaries) -> dict:
    """Return each HDR-semantics answer that every frame gave identically, else None."""
    answers = [summary["hdr_semantics"] for summary in summaries.values() if "hdr_semantics" in summary]
    keys = sorted({key for answer in answers for key in answer})
    return {key: answers[0].get(key) if all(answer.get(key) == answers[0].get(key) for answer in answers) else None
            for key in keys}


def calibration_evidence(summaries, manifest, setup) -> dict:
    """Collect what the measurement determines for the Raster light model and what it leaves for the Raster to fit.

    'unfitted' maps each calibration key the draft leaves out to its reason. The exposure gain and the tone table are
    kept only under the conditions of fit_exposure and tone_unfitted_reason; each frame's measured tone curve is kept
    either way. The distant-light factor, lamp intensity and ambient term are fitted by the Raster against the
    'none' and single-light class means recorded here, which are left out when the light toggles did not work.
    """
    semantics = merged_semantics(summaries)
    exposure = fit_exposure(semantics, manifest["camera_exposure"], setup["tone_readback"])
    curves = {str(frame_id): summary["tone_curve"].get("all") for frame_id, summary in summaries.items()}
    tone = fit_tone_lut([curve for curve in curves.values() if curve])
    tone_reason = tone_unfitted_reason(semantics, exposure, tone)
    light_reason, lights = light_evidence(summaries, setup["light_toggle"])
    unfitted = {key: light_reason for key in RASTER_FITTED_KEYS}
    if exposure["exposure_gain"] is None:
        unfitted["exposure_gain"] = exposure["reason"]
    if tone_reason:
        unfitted["tone"] = tone_reason
    return {"schema": SCHEMA, **{key: value for key, value in exposure.items() if key != "reason"},
            "tone_lut": None if tone_reason else tone["lut"],
            "tone_fit": None if tone_reason else {key: value for key, value in tone.items() if key != "lut"},
            "tone_lut_ldr_units": "8-bit levels", "unfitted": unfitted, "hdr_semantics": semantics,
            "light_toggle": setup["light_toggle"], "render_product": setup["render_product"],
            "tone_curve_all": curves, **lights}


def fit_exposure(semantics, camera_exposure, tone_readback) -> dict:
    """Return the exposure RTX was measured to apply to HdrColor and the Raster gain, or why the gain stays unfitted.

    The basis is the one exposure ('camera' or 'tonemap') whose time probe doubled HdrColor. For either basis the
    camera EV factor 2^EV is included when the EV+1 probe doubled HdrColor and left out when it kept it; any other EV
    answer leaves the gain unfitted. The gain carries Group 1's display reference ratio, as the Raster's default
    (camera, EV -1) gain does.
    """
    basis = exposure_basis(semantics)
    ev_applied = semantics.get("hdr_scales_with_camera_ev")
    fit = {"exposure_basis": basis, "camera_ev_applied": ev_applied, "linear_exposure": None, "exposure_gain": None,
           "tonemap_responsivity": tone_readback.get(TONEMAP_RESPONSIVITY_KEY), "reason": None}
    if basis is None:
        return {**fit, "reason": "HdrColor did not double with exactly one exposure time (camera or tonemap)"}
    if ev_applied is None:
        return {**fit, "reason": "the camera EV+1 probe neither doubled nor kept HdrColor"}
    linear = camera_linear_exposure(camera_exposure) if basis == "camera" else tonemap_linear_exposure(tone_readback)
    linear *= 2.0 ** float(camera_exposure["exposure"]) if ev_applied else 1.0
    return {**fit, "linear_exposure": linear, "exposure_gain": linear * GROUP1_REFERENCE_RATIO}


def exposure_basis(semantics):
    """Return 'tonemap' or 'camera' when exactly one exposure probe doubled HDR, else None."""
    tonemap = semantics.get("hdr_scales_with_tonemap_exposure")
    camera = semantics.get("hdr_scales_with_camera_exposure")
    if tonemap is True and camera is False:
        return "tonemap"
    if camera is True and tonemap is False:
        return "camera"
    return None


def camera_linear_exposure(exposure) -> float:
    """UsdGeomCamera.ComputeLinearExposureScale without its EV factor: time * ISO/100 * responsivity / fStop^2."""
    return (float(exposure["exposure:time"]) * float(exposure["exposure:iso"]) / 100.0
            * float(exposure["exposure:responsivity"]) / float(exposure["exposure:fStop"]) ** 2)


def tonemap_linear_exposure(tones) -> float:
    """RTX tonemap exposure: exposureTime * filmIso/100 / fNumber^2, times responsivity when the setting exists."""
    responsivity = tones.get(TONEMAP_RESPONSIVITY_KEY)
    return (float(tones[TONEMAP_EXPOSURE_TIME_KEY]) * float(tones[TONEMAP_FILM_ISO_KEY]) / 100.0
            / float(tones[TONEMAP_FNUMBER_KEY]) ** 2 * (1.0 if responsivity is None else float(responsivity)))


def tone_unfitted_reason(semantics, exposure, tone) -> str | None:
    """Return why the measured tone table cannot go into the draft, or None when it can.

    The table maps raw HdrColor to LDR, while the Raster applies it to its own HDR after the exposure gain. That is
    the same quantity only when HdrColor precedes the tone operator (op 1 left it unchanged) and follows the fitted
    exposure.
    """
    changes_with_op = semantics.get("hdr_changes_with_op")
    if changes_with_op is True:
        return "HdrColor changes with the tonemap op: display-encoded, so the tone is not measurable from HdrColor"
    if changes_with_op is None:
        return "the op 1 probe did not establish that HdrColor precedes the tone operator"
    if exposure["exposure_gain"] is None:
        return f"exposure gain unfitted ({exposure['reason']}), so HdrColor has no known scale in Raster HDR"
    if tone is None:
        return "too few HdrColor samples for a tone table"
    return None


def fit_tone_lut(curves, *, points=DRAFT_LUT_POINTS, tolerance_dn=TONE_CHANNEL_TOLERANCE_DN) -> dict | None:
    """Fit HDR -> 8-bit LDR tables to every frame's binned 'all' medians; None without enough samples.

    R, G and B share one table unless their own tables differ by a median of more than tolerance_dn where all three
    were measured (op 6 may mix channels); then each channel keeps its own table, which render_flight accepts.
    """
    shared = _channel_table([curve["channels"][channel] for curve in curves for channel in CHANNELS], points)
    if shared is None:
        return None
    tables = [_channel_table([curve["channels"][channel] for curve in curves], points) for channel in CHANNELS]
    complete = all(table is not None for table in tables)
    spread = _channel_spread(tables) if complete else None
    per_channel = complete and (spread is None or spread > tolerance_dn)
    return {"lut": [table["lut"] for table in tables] if per_channel else shared["lut"], "per_channel": per_channel,
            "channel_median_spread_dn": spread, "channel_tolerance_dn": tolerance_dn,
            "zero_point": ({channel: table["zero_point"] for channel, table in zip(CHANNELS, tables)}
                           if per_channel else shared["zero_point"])}


def _channel_table(curves, points) -> dict | None:
    """One non-decreasing table from binned curves, starting at HDR 0; None with fewer than two distinct samples.

    The HDR-zero level is the count-weighted level of the elements below hdr_min, or 0 when no curve had enough, so
    Raster pixels without light do not take the first bin's level.
    """
    samples = sorted((hdr, level, count) for curve in curves
                     for hdr, level, count in zip(curve["hdr"], curve["ldr_median"], curve["count"]))
    if len(samples) < 2 or samples[0][0] >= samples[-1][0]:
        return None
    below = [curve["below_hdr_min"] for curve in curves if curve["below_hdr_min"]["count"] >= TONE_MIN_COUNT]
    zero_count = sum(entry["count"] for entry in below)
    zero_level = sum(entry["ldr_median"] * entry["count"] for entry in below) / zero_count if zero_count else 0.0
    hdr, levels, counts = np.asarray(samples, dtype=np.float64).T
    fitted = isotonic_increasing(np.r_[zero_level, levels], np.r_[max(zero_count, 1), counts])
    grid = np.geomspace(hdr[0], hdr[-1], points - 1)
    table = np.interp(np.log(grid), np.log(hdr), fitted[1:])
    return {"lut": [[0.0, float(fitted[0])], *([float(x), float(y)] for x, y in zip(grid, table))],
            "zero_point": {"ldr": float(fitted[0]), "count": zero_count, "measured": zero_count > 0}}


def _channel_spread(tables) -> float | None:
    """Median level difference between channel tables at HDR 0 and over the range all of them measured."""
    low, high = max(table["lut"][1][0] for table in tables), min(table["lut"][-1][0] for table in tables)
    if low >= high:
        return None
    grid = np.r_[0.0, np.geomspace(low, high, DRAFT_LUT_POINTS)]
    levels = np.stack([np.interp(grid, *np.asarray(table["lut"]).T) for table in tables])
    return float(np.median(levels.max(axis=0) - levels.min(axis=0)))


def light_evidence(summaries, toggle) -> tuple[str, dict]:
    """Return why the Raster light keys are not fitted here, and the per-frame light evidence for the Raster's fit.

    Every frame records its live-check MAD and additivity residuals. The 'none' class HDR means and each single
    light's class HDR means minus 'none' are added only when the singles were rendered and the toggles worked.
    """
    evidence = {"live_check_mad": {str(frame_id): summary["live_check"]["mad"]
                                   for frame_id, summary in summaries.items()},
                "additivity_relative_residual": {
                    str(frame_id): {name: entry["relative_residual"]
                                    for name, entry in summary["additivity"]["per_class"].items()}
                    for frame_id, summary in summaries.items() if "additivity" in summary}}
    if not all({"none", *SINGLE_LIGHT_CASES} <= set(summary["per_class"]) for summary in summaries.values()):
        return "the single-light cases were not rendered", evidence
    if toggle.get("effective") is not True:
        return ("the light toggles did not turn the lights off (light_toggle.effective is not true), so the "
                "single-light means are unusable", evidence)
    none_means, net_means = {}, {}
    for frame_id, summary in summaries.items():
        per_class = summary["per_class"]
        none = {name: entry["mean"] for name, entry in per_class["none"]["hdr"].items()}
        none_means[str(frame_id)] = none
        net_means[str(frame_id)] = {
            case: {name: (np.asarray(entry["mean"]) - np.asarray(none[name])).tolist()
                   for name, entry in per_class[case]["hdr"].items()
                   if entry["mean"] is not None and none.get(name) is not None}
            for case in SINGLE_LIGHT_CASES}
    return ("fitted by the Raster against none_class_hdr_mean and single_light_net_class_hdr_mean",
            {**evidence, "none_class_hdr_mean": none_means, "single_light_net_class_hdr_mean": net_means})


def draft_light_calibration(evidence, *, source) -> dict:
    """Return a g3-raster-light-calibration-v1 draft holding only the measured values.

    Unfitted keys are left out, so the Raster uses its documented defaults ('usdlux' fill factor, lamp power over
    the cone, no ambient, and the default gain or linear clip) and lists them under defaults_used. The draft is
    checked with the Raster's own loader, which raises ValueError on a value it refuses.
    """
    draft = {"schema": CALIBRATION_SCHEMA, "source": source}
    if evidence["exposure_gain"] is not None:
        draft["exposure_gain"] = evidence["exposure_gain"]
    if evidence["tone_lut"] is not None:
        draft["tone"] = {"type": "lut", "lut": evidence["tone_lut"]}
    load_calibration(draft)
    return draft


def tone_residuals(frames_dir, summaries, tone) -> dict:
    """Plan section 3 acceptance 1 offline: each frame's 'all' HdrColor through the draft tone against its RTX LDR.

    Pixels with a non-finite HdrColor channel are left out; 'passes' holds when every frame's median is within
    TONE_ACCEPT_MEDIAN_DN.
    """
    frames = {}
    for frame_id, summary in summaries.items():
        directory = Path(frames_dir) / f"{frame_id:06d}"
        hdr = np.load(directory / "all__hdr.npy").astype(np.float32)
        finite = np.isfinite(hdr).all(axis=-1)
        predicted = tone_map(np.where(finite[..., None], hdr, 0.0), tone)
        frames[str(frame_id)] = level_residual(predicted, read_png(directory / "all__ldr.png")[..., :3],
                                               read_png(summary["component_ids"]), finite)
    medians = [frame["median_abs_dn"] for frame in frames.values()]
    return {"case": "all", "median_limit_dn": TONE_ACCEPT_MEDIAN_DN, "frames": frames,
            "passes": bool(medians) and all(median is not None and median <= TONE_ACCEPT_MEDIAN_DN
                                            for median in medians)}


# ========================================================================================================
# FILES: STATUS, IMAGES AND ARRAYS
# ========================================================================================================
def write_case(directory, name, ldr, hdr, *, record, hdr_dtype):
    """Write one case's RGBA LDR PNG, RGB HDR array and JSON record, each published atomically."""
    write_png(directory / f"{name}__ldr.png", ldr)
    write_npy(directory / f"{name}__hdr.npy", np.asarray(hdr)[..., :3].astype(hdr_dtype))
    atomic_json(directory / f"{name}.json", {**record, "hdr_stats": hdr_stats(hdr), "ldr_stats": ldr_stats(ldr)})


def write_status(output, phase, **details):
    """Publish the current phase before a call that may block, so a stalled job shows where it stopped."""
    progress = {"utc": datetime.now(timezone.utc).isoformat(), "phase": phase, **details}
    atomic_json(Path(output) / "native_state.json", progress)
    print(f"RTX calibration: {json.dumps(progress)}", flush=True)


def read_png(path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image).copy()


def write_png(path, pixels):
    temporary = path.with_name(path.name + ".tmp")
    Image.fromarray(np.asarray(pixels)).save(temporary, format="PNG", compress_level=1)
    os.replace(temporary, path)


def write_npy(path, array):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array)
    os.replace(temporary, path)


def peak_host_rss_mib() -> float:
    """Peak resident memory of this process (Linux ru_maxrss is in KiB)."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _case_groups(text):
    groups = tuple(item.strip() for item in text.split(",") if item.strip())
    unknown = sorted(set(groups) - set(CASE_GROUPS))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown case groups {unknown}; choose from {','.join(CASE_GROUPS)}")
    return groups


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _nonnegative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or positive")
    return value


def _positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


if __name__ == "__main__":
    sys.exit(main())
