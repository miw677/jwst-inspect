"""Shared capture-source fixtures for the flight export, collection wrapper and source check tests.

CaptureRig stands in for a flying Group2Capture around the real Option B Group2Storage, so records, archives and
pairs.csv are the ones a flight commits. build_stage makes a small live stage with the 12 L0 lights, the Inspector
lamps on reset-stack transforms, a capture camera, flight guides, a file sublayer and a material variant (needs pxr).
write_flight lays out a finished collection flight (metrics, archive and a hash-bound export) without Kit; with pxr the
export is FlightSourceExport's own output, without it write_source writes the same layout.
"""
from __future__ import annotations

from importlib.util import find_spec
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from autonomous.environment.segment_nbv_planner import SEGMENT_CLASSES
from autonomous.evaluation.artifact_io import atomic_json, json_safe
from G2_benchmark.capture.flight_export import (
    CAMERA_EXPOSURE_ATTRIBUTES, L0_LIGHTING_STATE_SHA256, TONE_SETTINGS, UNHASHED_TONE_KEYS, FlightSourceExport,
    lighting_state_sha256,
)
from G2_benchmark.capture.pose_restore import MATRIX_CONVENTION, body_matrix
from G2_benchmark.capture.source_index import (
    LIGHTING_CONDITION, SOURCE_SCHEMA, archive_files, file_sha256, value_sha256,
)
from interface.group2.component_gt import write_component_gt
from interface.group2.group2_storage import Group2Storage


L0_FIXTURE = Path(__file__).with_name("data") / "l0_lighting_capture_727a.json"
GOLDEN_L0 = "44653563b606da1418d0716291a2434d0269d1f7275d27c57b617e5a5c8d9657"
assert L0_LIGHTING_STATE_SHA256 == GOLDEN_L0
ENV = "/World/envs/env_0"
INSPECTOR = f"{ENV}/Inspector"
CAMERA = "/Group2CaptureCamera_0123456789abcdef0123456789abcdef"
RENDER_PRODUCT = "/Render/SensorProduct"
CAPTURE_RUN_ID = "capture_0a1b2c3d4e5f"
SEED = 1013
RESOLUTION = (32, 24)
LAMPS = [f"{INSPECTOR}/Visual/{side}ArmPivot/Arm/Floodlights/{level}/Pan/Tilt/Light"
         for side in ("Left", "Right") for level in ("Top", "Bottom")]
FIXED_LIGHTS = {f"{ENV}/Environment/StarDome": "DomeLight", f"{ENV}/Environment/Sun": "DistantLight",
                **{f"{ENV}/Environment/InspectionFill{sign}{axis}": "DistantLight"
                   for axis in "XYZ" for sign in ("Positive", "Negative")}}
LIGHTS = {**FIXED_LIGHTS, **{path: "SphereLight" for path in LAMPS}}
CAMERA_IN_BODY = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [-0.2745, -0.312, 0.025, 1]], dtype=float)
CALIBRATION = {"projection": "perspective", "focal_length": 0.1599999964237213,
               "horizontal_aperture": 0.08500800281763077, "vertical_aperture": 0.063756,
               "clipping_range": [0.009999999776482582, 1000000.0], "usd_camera_convention": "-Z forward, +Y up"}
TONES = {"/rtx/post/tonemap/op": 6, "/rtx/post/tonemap/exposureTime": 0.02, "/rtx/post/tonemap/filmIso": 100.0,
         "/rtx/post/tonemap/fNumber": 5.0, "/rtx/post/tonemap/whitepoint": [1.0, 1.0, 1.0],
         "/rtx/post/histogram/enabled": False, "/rtx/post/tonemap/responsivity": 1.0,
         "/rtx/post/tonemap/enableSrgbToGamma": True}
assert set(TONES) == {*TONE_SETTINGS, *UNHASHED_TONE_KEYS}
EXPOSURE = {"exposure": -1.0, "exposure:time": 0.005, "exposure:iso": 100.0, "exposure:fStop": 8.0,
            "exposure:responsivity": 1.0}
assert tuple(EXPOSURE) == CAMERA_EXPOSURE_ATTRIBUTES
MIRROR_CLASS = sorted(SEGMENT_CLASSES["mirror"])[0]
FAMILY_COLORS = {"(0, 0, 0, 255)": {"class": "BACKGROUND"}, "(10, 20, 30, 255)": {"class": MIRROR_CLASS}}


# ========================================================================================================
# POSES: BODY, LAMPS ON THEIR MOUNTS, FIXED LIGHTS
# ========================================================================================================
def _rotation(axis, angle) -> np.ndarray:
    """Row-vector 4x4 rotation about a unit axis (Rodrigues), translation zero."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    matrix = np.eye(4)
    matrix[:3, :3] = (np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k).T
    return matrix


def body_pose(frame_id) -> list[float]:
    """A different body pose per frame: [x, y, z, qx, qy, qz, qw] in stage metres."""
    half = 0.15 * (frame_id + 1)
    axis = np.array([0.2, 0.3, 1.0]) / np.linalg.norm([0.2, 0.3, 1.0])
    return [35.0 - frame_id, 0.5 * frame_id, 0.2, *(float(value) for value in axis * math.sin(half)), math.cos(half)]


def _lamp_mount(index) -> np.ndarray:
    mount = _rotation((index + 1, 1.0, 0.5), 0.4 * (index + 1))
    mount[3, :3] = [0.3 * index - 0.5, 0.8 if index % 2 else -0.8, 0.25]
    return mount


LAMP_MOUNTS = {path: _lamp_mount(index) for index, path in enumerate(LAMPS)}
FIXED_WORLD = {path: _rotation((1.0, 0.2 * index, 0.3), 0.2 * index) for index, path in enumerate(FIXED_LIGHTS)}


def light_world(path, pose) -> np.ndarray:
    """A light's world matrix at a body pose: fixed lights stay, lamps ride on their mounts."""
    return LAMP_MOUNTS[path] @ body_matrix(pose) if path in LAMP_MOUNTS else FIXED_WORLD[path]


# ========================================================================================================
# LIVE STAGE (pxr)
# ========================================================================================================
def build_stage(directory):
    """A live stage: anonymous root over one real file sublayer, the 12 L0 lights, guides, camera, render product."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender

    asset = Path(directory) / "asset_layer.usda"
    asset_stage = Usd.Stage.CreateNew(str(asset))
    looks = asset_stage.DefinePrim(f"{ENV}/Looks/GoldOvercoated", "Material")
    variants = looks.GetVariantSets().AddVariantSet("materialModel")
    for name in ("mdl", "preview"):
        variants.AddVariant(name)
    variants.SetVariantSelection("mdl")
    UsdGeom.Mesh.Define(asset_stage, f"{ENV}/Target/Mirror")
    asset_stage.GetRootLayer().Save()

    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths.append(str(asset))
    UsdGeom.Mesh.Define(stage, "/World/FlightVisuals/InspectorTrail")
    inspector = UsdGeom.Xform.Define(stage, INSPECTOR)
    inspector.AddTranslateOp().Set(Gf.Vec3d(37.5, 0, 0))          # the stale authored spawn, as in Fabric flights
    for path, kind in LIGHTS.items():
        light = getattr(UsdLux, kind).Define(stage, path)
        light.CreateIntensityAttr(66050.0 if path.endswith("/Sun") else 1.0)
        xform = UsdGeom.Xformable(light.GetPrim())
        xform.MakeMatrixXform().Set(Gf.Matrix4d(*light_world(path, body_pose(0)).flatten().tolist()))
        if path in LAMP_MOUNTS:
            xform.SetResetXformStack(True)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        camera = UsdGeom.Camera.Define(stage, CAMERA)
        for name, value in EXPOSURE.items():
            camera.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)
        camera.MakeMatrixXform().Set(Gf.Matrix4d(*(CAMERA_IN_BODY @ body_matrix(body_pose(0))).flatten().tolist()))
        camera.SetResetXformStack(True)
        product = UsdRender.Product.Define(stage, RENDER_PRODUCT)
        product.CreateCameraRel().SetTargets([CAMERA])
        product.GetPrim().CreateAttribute("omni:rtx:rendermode", Sdf.ValueTypeNames.Token).Set("RaytracedLighting")
    return stage


def sync_lamps(stage, pose) -> None:
    """Move the Inspector lamps with the body, as the flight's lighting does every physics step."""
    from pxr import Gf, UsdGeom

    for path in LAMPS:
        lamp = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        lamp.MakeMatrixXform().Set(Gf.Matrix4d(*light_world(path, pose).flatten().tolist()))
        lamp.SetResetXformStack(True)          # MakeMatrixXform clears the op order, reset included


def write_scene(path) -> None:
    """Flatten a fresh live stage to path; plain bytes stand in when pxr is not installed."""
    try:
        import pxr  # noqa: F401
    except ImportError:
        Path(path).write_bytes(b"flattened scene stand-in")
        return
    build_stage(Path(path).parent).Flatten(addSourceFileComment=False).Export(str(path))
    (Path(path).parent / "asset_layer.usda").unlink()


# ========================================================================================================
# CAPTURE STREAM: THE REAL OPTION B STORAGE BEHIND A GROUP2CAPTURE STAND-IN
# ========================================================================================================
class CaptureRig:
    """The attributes FlightSourceExport reads from a Group2Capture, and commit() for one captured frame."""

    def __init__(self, captures, run_id, *, stage=None, delivery_option="optionB", archive=True, cadence=50,
                 scene_mode="jwst", storage_root=None, retention_root=None):
        self.run_id, self.run_dir = run_id, Path(captures) / "raw" / run_id
        self.output = self.run_dir / "metrics" / CAPTURE_RUN_ID
        self.output.mkdir(parents=True)
        self.storage = Group2Storage(storage_root or self.run_dir / "captures", cadence_steps=cadence,
                                     archive_enabled=archive, delivery_option=delivery_option,
                                     retention_root=retention_root)
        self.storage.begin_episode(episode=1, seed=SEED, run_id=CAPTURE_RUN_ID)
        self.scene = {"scene_source": "group1", "group1_scene_mode": scene_mode, "inspector_prim": INSPECTOR,
                      "mission_origin_m": [0.0, 0.0, 0.0], "visual_target_center_m": [0.0, 0.0, 0.0]}
        self.viewport, self.settings, self.delivery_option = SimpleNamespace(stage=stage), dict(TONES), delivery_option
        self.factory = SimpleNamespace(realtime_renderer="RealTimePathTracing", pathtraced_renderer="PathTracing",
                                       pathtracing_spp=128, pathtracing_denoiser=False, pathtracing_max_bounces=4,
                                       render_product_path=RENDER_PRODUCT)

    def commit(self, frame_id, step) -> dict:
        """Capture one frame at body pose frame_id: lamps follow, RT/PT/GT are committed and frames.jsonl appended."""
        pose = body_pose(frame_id)
        if self.viewport.stage is not None:
            sync_lamps(self.viewport.stage, pose)
        pending = self.storage.prepare_frame()
        width, height = RESOLUTION
        for name, level in (("rt", 40 + frame_id), ("pt", 42 + frame_id)):
            Image.new("RGB", RESOLUTION, (level, 80, 120)).save(pending / f"{name}.png")
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
        pixels[..., 3] = 255
        pixels[4:20, 4:24 - frame_id] = (10, 20, 30, 255)
        gt = write_component_gt(pending, pixels, FAMILY_COLORS, frame_id=frame_id, resolution=RESOLUTION)
        record = {
            "schema_version": "group3-live-capture-v3", "frame_id": frame_id, "run_id": CAPTURE_RUN_ID,
            "capture_run_id": CAPTURE_RUN_ID, "source_flight_id": self.run_id, "episode_id": 1, "seed": SEED,
            "control_step": step, "sim_time_s": step * 0.1, "dt_s": 0.1, "state_source": "truth",
            "capture_backend": "independent_viewport_capture", "camera_prim": CAMERA, "scene": self.scene,
            "phase": "inspect", "captured_at": "2026-10-23T12:00:00.000000-07:00", "capture_kind": "automatic",
            "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics", "coordinate_frame": "target",
            "units": "m-rad-s", "quaternion_order": "xyzw", "matrix_convention": MATRIX_CONVENTION,
            "true_state": {"position_m": pose[:3], "quaternion_xyzw": pose[3:], "linear_velocity_mps": [0, 0, 0],
                           "angular_velocity_radps": [0, 0, 0]},
            "body_world_pose_xyzw_gt": pose, "camera_in_body_transform": CAMERA_IN_BODY.tolist(),
            "camera_world_transform_gt": (CAMERA_IN_BODY @ body_matrix(pose)).tolist(),
            "camera_calibration": CALIBRATION, "intrinsics_pixels": [[4637.7, 0, 16], [0, 4637.7, 12], [0, 0, 1]],
            "resolution": list(RESOLUTION), "freeze_check": "passed", "semantic_gt_verified": True,
            "semantic_gt_renderer": "realtime", "realtime": {"renderer": "RealTimePathTracing"},
            "pathtraced": {"renderer": "PathTracing", "samples_per_pixel": 128},
            **{key: value for key, value in gt.items() if key != "files"},
        }
        committed = _posix_paths(self.storage.commit_pair(record, realtime_rgb=pending / "rt.png",
                                                          pathtraced_rgb=pending / "pt.png", **gt["files"]))
        with (self.output / "frames.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(committed, allow_nan=False) + "\n")
        return committed

    def close(self) -> None:
        self.storage.close()


def _posix_paths(record) -> dict:
    """Record file paths as the workstation writes them; source_index reads basenames with POSIX separators."""
    files = ("realtime_rgb", "pathtraced_rgb", "semantic_gt", "semantic_labels", "component_gt", "component_labels")
    storage = record["image_storage"]
    return {**record, **{key: Path(record[key]).as_posix() for key in files},
            "image_storage": {**storage, "root": Path(storage["root"]).as_posix(),
                              "archive_record": Path(storage["archive_record"]).as_posix()
                              if storage["archive_record"] else None}}


def flight_args(run_id, captures, **changes):
    """The resolved launcher arguments FlightSourceExport reads."""
    return SimpleNamespace(**{"controller": "scripted", "episodes": 1, "group2_capture_every": 50, "run_id": run_id,
                              "group2_resolution": list(RESOLUTION), **changes})


# ========================================================================================================
# FINISHED FLIGHT: METRICS, ARCHIVE AND EXPORT AS A COLLECTION FLIGHT LEAVES THEM
# ========================================================================================================
def write_flight(captures, run_id, *, frames=2, manual_photo=False, export=True, state="stopped") -> list[dict]:
    """Write a finished flight's metrics, Option B archive and (with export) its source export; return the records.

    With pxr the export is FlightSourceExport's own output on a live stage, frame by frame as the native hook calls
    it; without pxr write_source stands in.
    """
    stage = exporter = None
    if export and find_spec("pxr") is not None:
        stage_dir = Path(captures).parent / f"stage_{run_id}"
        stage_dir.mkdir(parents=True)
        stage = build_stage(stage_dir)
    rig = CaptureRig(captures, run_id, stage=stage)
    if stage is not None:
        exporter = FlightSourceExport(rig.run_dir / "source_export", rig, flight_args(run_id, captures))
    try:
        records = []
        for frame_id in range(frames):
            records.append(rig.commit(frame_id, frame_id * 50))
            if exporter is not None:
                exporter.add_frame(records[-1])
    finally:
        rig.close()
    metrics = rig.run_dir / "metrics"
    if manual_photo:
        with (rig.output / "frames.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**records[-1], "frame_id": frames, "capture_kind": "manual"}) + "\n")
    summary = {"termination_reason": "manual_stop", "safety_failed": False, "keepout_violation_count": 0,
               "collision_count": 0, "duration_s": frames * 5.0, "final_coverage": 0.4}
    atomic_json(metrics / "status.json", {"state": state, "latest": {"step": frames * 50}, "summaries": [summary]})
    (metrics / "telemetry.csv").write_text(f"step,seed\n0,{SEED}\n", encoding="utf-8")
    (metrics / "episodes.csv").write_text(f"episode_id,seed\n1,{SEED}\n", encoding="utf-8")
    if export and records and exporter is None:
        write_source(rig.run_dir / "source_export" / CAPTURE_RUN_ID, records, captures)
    return records


def write_source(source_dir, records, captures) -> dict:
    """Write a hash-bound source for committed records as FlightSourceExport does; return its manifest."""
    source_dir = Path(source_dir)
    source_dir.mkdir(parents=True)
    write_scene(source_dir / "source_scene.usdc")
    lights = [{"path": path, "type": kind, "world_transform": light_world(path, body_pose(0)).tolist(),
               "attributes": {"inputs:intensity": 66050.0 if path.endswith("/Sun") else 1.0}}
              for path, kind in LIGHTS.items()]
    tones = {key: TONES[key] for key in TONE_SETTINGS}
    light_hash = lighting_state_sha256(lights, tones, EXPOSURE, CALIBRATION, inspector_prim=INSPECTOR)
    manifest = {"schema": SOURCE_SCHEMA, "lighting_condition": LIGHTING_CONDITION, "capture_run_id": CAPTURE_RUN_ID,
                "source_flight_id": records[0]["source_flight_id"], "scene": records[0]["scene"],
                "scene_file": "source_scene.usdc", "scene_sha256": file_sha256(source_dir / "source_scene.usdc"),
                "source_layers": [], "lights": lights, "tone_settings": tones, "camera_exposure": EXPOSURE,
                "camera_calibration": CALIBRATION, "resolution": list(RESOLUTION),
                "lighting_state_sha256": light_hash}
    atomic_json(source_dir / "manifest.json", manifest)
    lines = []
    for record in records:
        frame = json_safe(record)
        gt = source_dir / "source_frames" / f"{frame['frame_id']:06d}" / "component_ids.png"
        gt.parent.mkdir(parents=True)
        gt.write_bytes(archive_files(frame, Path(captures) / "raw")["archive_gt"].read_bytes())
        row = {"frame": frame, "source_component_gt": gt.relative_to(source_dir).as_posix(),
               "source_component_gt_sha256": file_sha256(gt), "scene_sha256": manifest["scene_sha256"],
               "lighting_state_sha256": light_hash,
               "light_world_transforms": {path: light_world(path, frame["body_world_pose_xyzw_gt"]).tolist()
                                          for path in LIGHTS},
               "source_frame_sha256": value_sha256(frame)}
        row["source_record_sha256"] = value_sha256(row)
        lines.append(json.dumps(row, allow_nan=False) + "\n")
    (source_dir / "frames.jsonl").write_text("".join(lines), encoding="utf-8")
    return manifest
