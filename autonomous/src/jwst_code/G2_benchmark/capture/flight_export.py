"""Export one segmentation collection flight's capture source while it flies: scene, lights, tone and frame rows.

The native adapter attaches FlightSourceExport only for run_autonomous --group2-source-export DIR, which requires
--exit-after-flight. After each committed automatic Option B frame, at the pre-action boundary where no physics step
has run since the frozen capture, add_frame appends one hash-bound row to DIR/<capture_run_id>/frames.jsonl. The first
frame also writes the flattened scene (flight guides hidden, live MDL material selection) and manifest.json. Layout and
keys are the group3-scripted-static-replay-source-v1 source that source_index, pose_restore, material_stage,
render_flight and the light calibration read; collect_flight.py renames a finished export into captures/sources/.
Errors propagate: a collection flight that cannot export fails, and its export is never published.

This module also owns what a capture source records about light, tone and exposure: the tone setting keys, the camera
exposure attributes, USD values as JSON, a render product's omni:rtx settings and the L0 lighting hash. The RTX
calibration and check_source import them from here. pxr, Kit and Isaac imports stay inside stage operations.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from autonomous.evaluation.artifact_io import atomic_json, json_safe
from G2_benchmark.capture.source_index import (
    LIGHTING_CONDITION, SOURCE_SCHEMA, archive_files, file_sha256, value_sha256,
)
from G2_benchmark.raster.light_keys import light_paths_by_key


# ========================================================================================================
# SOURCE CONTRACT: FILES, L0 IDENTITY, TONE KEYS, CAMERA EXPOSURE AND RENDER-PRODUCT SETTINGS
# ========================================================================================================
SCENE_FILE = "source_scene.usdc"
MANIFEST_FILE = "manifest.json"
FRAMES_FILE = "frames.jsonl"
SOURCE_FRAMES_DIR = "source_frames"
# lighting_state_sha256 of capture_727a937b187b and the 14 other Scripted L0 sources of 2026-10-22; the fixture
# tests/G2_benchmark/data/l0_lighting_capture_727a.json reproduces it. New flights record theirs; equality is evidence
# that L0 is unchanged, not a gate (Kit could expose another attribute set).
L0_LIGHTING_STATE_SHA256 = "44653563b606da1418d0716291a2434d0269d1f7275d27c57b617e5a5c8d9657"

TONEMAP_OP_KEY = "/rtx/post/tonemap/op"
TONEMAP_EXPOSURE_TIME_KEY = "/rtx/post/tonemap/exposureTime"
TONEMAP_FILM_ISO_KEY = "/rtx/post/tonemap/filmIso"
TONEMAP_FNUMBER_KEY = "/rtx/post/tonemap/fNumber"
TONEMAP_WHITEPOINT_KEY = "/rtx/post/tonemap/whitepoint"
TONEMAP_RESPONSIVITY_KEY = "/rtx/post/tonemap/responsivity"
TONEMAP_SRGB_KEY = "/rtx/post/tonemap/enableSrgbToGamma"
HISTOGRAM_KEY = "/rtx/post/histogram/enabled"
# manifest.tone_settings: the six keys every source records and hashes into lighting_state_sha256, in this order.
TONE_SETTINGS = (TONEMAP_OP_KEY, TONEMAP_EXPOSURE_TIME_KEY, TONEMAP_FILM_ISO_KEY, TONEMAP_FNUMBER_KEY,
                 TONEMAP_WHITEPOINT_KEY, HISTOGRAM_KEY)
# Two more tone keys a legacy-profile capture never changes; new sources record them under render_settings, outside
# the hash. A non-legacy capture.render_profile writes them per capture, so require_export_settings refuses one.
UNHASHED_TONE_KEYS = (TONEMAP_RESPONSIVITY_KEY, TONEMAP_SRGB_KEY)
CAMERA_EXPOSURE_ATTRIBUTES = ("exposure", "exposure:time", "exposure:iso", "exposure:fStop", "exposure:responsivity")
RENDER_PRODUCT_PREFIX = "omni:rtx:"
MATERIAL_VARIANT_SET = "materialModel"


# ========================================================================================================
# LAUNCH CHECK: REFUSE BEFORE ISAAC STARTS
# ========================================================================================================
def require_export_settings(args, run_config) -> None:
    """Refuse, in seconds and before Kit starts, a launch whose capture cannot produce an indexable source.

    run_autonomous calls this for --group2-source-export right after resolving the run configuration. A source needs a
    visualized flight with automatic Option B capture archived at its capture cadence, on JWST, by Scripted, in one
    episode, under the legacy render profile, with images written straight into <captures>/raw/<run id>/captures.
    FlightSourceExport checks the other facts again on the capture objects the flight created.
    """
    capture = (run_config or {}).get("capture") or {}
    problems = [problem for problem, failed in (
        ("a visualized flight (--livestream 2 --viz kit) with automatic capture",
         not (run_config and run_config.get("stream") and capture.get("enabled") and args.group2_factory_root)),
        ("--capture-archive", capture.get("archive") is not True),
        ("--group2-option B", capture.get("option") != "optionB"),
        ("the JWST Group 1 scene", (run_config or {}).get("scene") != "group1"
         or (run_config or {}).get("group1_scene_mode") != "jwst"),
        ("--controller scripted", args.controller != "scripted"),
        ("--episodes 1", args.episodes != 1),
        # a profile rewrites the tone keys and the denoiser per capture, which this source reads from carb and the Factory
        ("capture.render_profile legacy", capture.get("render_profile", "legacy") != "legacy"),
    ) if failed]
    try:
        _require_raw_layout(args.group2_storage_root, args.group2_retention_root, args.run_id)
    except ValueError as exc:
        problems.append(str(exc))
    if problems:
        raise ValueError("--group2-source-export needs " + "; ".join(problems))


# ========================================================================================================
# LIGHTING IDENTITY AND USD VALUES
# ========================================================================================================
def lighting_state_sha256(lights, tone_settings, camera_exposure, camera_calibration, *, inspector_prim) -> str:
    """Hash the L0 lighting state of one frame exactly as the 2026-10-22 sources did.

    Covers every light's attributes and world matrix except the world matrices of lamps under the Inspector (they ride
    on the body pose, which each row records), the six tone settings, the capture camera's exposure attributes and
    the frame's camera calibration.
    """
    fixed = [{key: value for key, value in light.items()
              if key != "world_transform" or not light["path"].startswith(inspector_prim + "/")} for light in lights]
    return value_sha256({"lights": fixed, "tone_settings": tone_settings, "camera_exposure": camera_exposure,
                         "camera_calibration": camera_calibration})


def usd_json(value):
    """Convert USD values (asset paths, Gf vectors and matrices, tokens) to plain JSON values."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "path") and hasattr(value, "resolvedPath"):
        return {"path": value.path, "resolved_path": value.resolvedPath}
    try:
        return [usd_json(item) for item in value]
    except TypeError:
        return str(value)


def render_product_attributes(prim) -> list:
    """The per-product omni:rtx attributes of a render product prim."""
    return [attribute for attribute in prim.GetAttributes() if attribute.GetName().startswith(RENDER_PRODUCT_PREFIX)]


def render_product_record(prim) -> dict:
    """Return a render product's camera, resolution, ordered AOVs and per-product omni:rtx settings."""
    record = {attribute.GetName(): usd_json(attribute.Get()) for attribute in render_product_attributes(prim)}
    for name in ("camera", "orderedVars"):
        relationship = prim.GetRelationship(name)
        record[name] = [str(path) for path in relationship.GetTargets()] if relationship else []
    resolution = prim.GetAttribute("resolution")
    record["resolution"] = usd_json(resolution.Get()) if resolution else None
    return record


# ========================================================================================================
# FLIGHT EXPORT: CONSTRUCT, ADD FRAMES, FIRST-FRAME SCENE AND MANIFEST
# ========================================================================================================
class FlightSourceExport:
    """Write one capture source beside a flying capture stream; the native adapter calls add_frame per frame.

    Each frame is appended and synced as it arrives, so the exporter owns no resource to close.
    """

    def __init__(self, root, capture, args):
        """Refuse a capture whose frames could not form an indexable source, then create DIR/<capture_run_id>/.

        capture is the flight's Group2Capture (None without automatic capture); args are the resolved launcher
        arguments. Raises ValueError for an unusable capture and FileExistsError for an existing export directory.
        """
        storage = getattr(capture, "storage", None)
        if storage is None:
            raise ValueError("A capture source needs automatic capture (a visualized flight with --capture)")
        scene = capture.scene
        if capture.delivery_option != "optionB":
            raise ValueError("A capture source needs Option B (--group2-option B); A and both drop the GT")
        if scene.get("scene_source") != "group1" or scene.get("group1_scene_mode") != "jwst":
            raise ValueError("A capture source needs the JWST Group 1 scene")
        if args.controller != "scripted" or args.episodes != 1:
            raise ValueError("A capture source is one Scripted episode")
        if not storage.archive_enabled or storage.cadence_steps != args.group2_capture_every:
            raise ValueError("A capture source needs every captured frame archived at the capture cadence")
        _require_raw_layout(storage.root, storage.retention_root, args.run_id)
        self.capture, self.stage = capture, capture.viewport.stage
        self.raw_root = Path(storage.root).parents[1]
        self.capture_run_id, self.source_flight_id = capture.output.name, args.run_id
        self.resolution = [int(value) for value in args.group2_resolution]
        self.inspector_prim = scene["inspector_prim"]
        self.root = Path(root).expanduser().resolve() / self.capture_run_id
        self.root.mkdir(parents=True, exist_ok=False)
        self.manifest = None
        self.light_paths = None      # the L0 light prims, found once on the first frame

    def add_frame(self, record) -> None:
        """Append one committed automatic frame; write the scene and manifest first when it is the first frame.

        Raises ValueError for a frame that is not a committed, frozen, archived automatic Option B frame of this
        capture run, and when the L0 lighting state differs from the first frame's; nothing is written for that frame.
        """
        frame = json_safe(record)
        where = f"frame {frame.get('frame_id')}"
        storage = frame.get("image_storage") or {}
        if (frame.get("capture_kind") != "automatic" or frame.get("freeze_check") != "passed"
                or frame.get("semantic_gt_verified") is not True or "component_gt" not in frame):
            raise ValueError(f"{where}: only committed, frozen automatic frames with verified component GT export")
        if storage.get("archive_selected") is not True or not storage.get("archive_record"):
            raise ValueError(f"{where}: the frame is not in the permanent archive")
        if (frame.get("capture_run_id"), frame.get("source_flight_id")) != (self.capture_run_id,
                                                                             self.source_flight_id):
            raise ValueError(f"{where}: the frame belongs to another capture run or flight")
        if list(frame.get("resolution") or []) != self.resolution:
            raise ValueError(f"{where}: rendered at {frame.get('resolution')}, not {self.resolution}")
        archived = archive_files(frame, self.raw_root)
        missing = [str(path) for path in archived.values() if not path.is_file()]
        if missing:
            raise ValueError(f"{where}: archived files are missing: {missing}")

        if self.manifest is None:
            lights = self._write_scene_and_manifest(frame)
        else:
            lights, tones, exposure = self._frame_lighting(frame)
            if lighting_state_sha256(lights, tones, exposure, frame["camera_calibration"],
                                     inspector_prim=self.inspector_prim) != self.manifest["lighting_state_sha256"]:
                raise ValueError(f"{where}: the L0 lights, tone settings or camera exposure changed during the flight")
        light_hash = self.manifest["lighting_state_sha256"]

        component_gt = self.root / SOURCE_FRAMES_DIR / f"{frame['frame_id']:06d}" / archived["archive_gt"].name
        component_gt.parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(archived["archive_gt"], component_gt)
        row = {"frame": frame, "source_component_gt": component_gt.relative_to(self.root).as_posix(),
               "source_component_gt_sha256": file_sha256(component_gt),
               "scene_sha256": self.manifest["scene_sha256"], "lighting_state_sha256": light_hash,
               "light_world_transforms": {light["path"]: light["world_transform"] for light in lights},
               "source_frame_sha256": value_sha256(frame)}
        row["source_record_sha256"] = value_sha256(row)
        with (self.root / FRAMES_FILE).open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _write_scene_and_manifest(self, frame) -> list[dict]:
        """Find the 12 L0 lights, flatten the scene with flight guides hidden and publish manifest.json.

        The flatten keeps the live MDL material selection, as the RTX calibration renders it; material_stage recovers
        the preview materials offline from the locked layers named in source_layers. Returns this frame's lights.
        """
        from pxr import Usd, UsdLux
        from interface.isaac.isaac_camera_display import hide_flight_guides

        paths = [str(prim.GetPath()) for prim in Usd.PrimRange(self.stage.GetPseudoRoot())
                 if prim.HasAPI(UsdLux.LightAPI)]
        light_paths_by_key(paths)            # exactly the 12 L0 lights; a 13th would fail every later tool
        self.light_paths = paths
        lights, tones, exposure = self._frame_lighting(frame)
        layers = _used_layers(self.stage)
        scene_path = self.root / SCENE_FILE
        # A session-layer visibility edit only; it is undone on exit and no Kit update runs inside.
        with hide_flight_guides(self.stage):
            self.stage.Flatten(addSourceFileComment=False).Export(str(scene_path))
        light_hash = lighting_state_sha256(lights, tones, exposure, frame["camera_calibration"],
                                           inspector_prim=self.inspector_prim)
        self.manifest = {
            "schema": SOURCE_SCHEMA, "lighting_condition": LIGHTING_CONDITION,
            "capture_run_id": self.capture_run_id, "source_flight_id": self.source_flight_id,
            "scene": json_safe(self.capture.scene), "scene_file": SCENE_FILE,
            "scene_sha256": file_sha256(scene_path), "source_layers": layers,
            "lights": lights, "tone_settings": tones, "camera_exposure": exposure,
            "camera_calibration": frame["camera_calibration"], "resolution": self.resolution,
            "lighting_state_sha256": light_hash, "render_settings": self._render_settings(),
            "material_variant_selections": _variant_selections(self.stage),
            # The flight manifest's source_sha256 covers autonomous/, interface/ and launchers/ only.
            "exporter": {"module": __name__, "sha256": file_sha256(Path(__file__))},
        }
        atomic_json(self.root / MANIFEST_FILE, self.manifest)
        return lights

    def _frame_lighting(self, frame) -> tuple[list, dict, dict]:
        """Read the L0 lights (fresh world matrices), the six tone settings and the capture camera's exposure."""
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        lights = []
        for path in self.light_paths:
            prim = self.stage.GetPrimAtPath(path)
            lights.append({"path": path, "type": prim.GetTypeName(),
                           "world_transform": [list(row) for row in cache.GetLocalToWorldTransform(prim)],
                           "attributes": {attribute.GetName(): usd_json(attribute.Get())
                                          for attribute in prim.GetAttributes()
                                          if not attribute.GetName().startswith(("xformOp:", "xformOpOrder"))}})
        tones = {key: json_safe(self.capture.settings.get(key)) for key in TONE_SETTINGS}
        camera = self.stage.GetPrimAtPath(frame["camera_prim"])
        exposure = {name: usd_json(camera.GetAttribute(name).Get()) for name in CAMERA_EXPOSURE_ATTRIBUTES}
        return lights, tones, exposure

    def _render_settings(self) -> dict:
        """Record the capture's renderer settings from the Factory and the sensor render product, outside the hash.

        At this boundary the capture guard has already restored the overview's render mode and path-tracing
        settings, so those come from the Factory that set them; only the tone keys a legacy-profile capture never
        touches are read from carb. That holds only under the legacy render profile, which require_export_settings
        demands.
        """
        factory, settings = self.capture.factory, self.capture.settings
        product = self.stage.GetPrimAtPath(str(factory.render_product_path))
        return {
            **{key: json_safe(settings.get(key)) for key in UNHASHED_TONE_KEYS},
            "realtime_renderer": factory.realtime_renderer, "pathtraced_renderer": factory.pathtraced_renderer,
            "pathtracing_spp": factory.pathtracing_spp, "pathtracing_denoiser": factory.pathtracing_denoiser,
            "pathtracing_max_bounces": factory.pathtracing_max_bounces,
            "sensor_render_product": ({"path": str(product.GetPath()), **render_product_record(product)}
                                      if product else None),
        }


# ========================================================================================================
# HELPERS: ARCHIVE LAYOUT, USED LAYERS AND MATERIAL VARIANTS
# ========================================================================================================
def _require_raw_layout(storage_root, retention_root, run_id) -> None:
    """Require images written straight into <captures>/raw/<run id>/captures, never a managed retention layout.

    source_index rebuilds each frame's archive path from that layout and compares it literally, and a managed root
    archives elsewhere and evicts older flights.
    """
    root = Path(storage_root).expanduser().resolve() if storage_root else None
    if (retention_root or root is None or not run_id or root.name != "captures" or root.parent.name != run_id
            or root.parent.parent.name != "raw"):
        raise ValueError(f"images in <captures>/raw/{run_id or '<run id>'}/captures (--run-id and "
                         f"--group2-storage-root) with no retention root; got {storage_root!r}, "
                         f"retention {retention_root or None!r}")


def _used_layers(stage) -> list[dict]:
    """List every used layer: a file layer with its path and bytes' hash, an anonymous layer with nulls.

    material_stage binds each layer by the bytes on disk, so it refuses a layer whose real path is not a plain file
    (a package member or resolver URL) and a file layer with unsaved edits (RTX rendered the edited layer).
    """
    layers = []
    for layer in stage.GetUsedLayers():
        path = Path(layer.realPath) if layer.realPath else None
        if path is not None and not path.is_file():
            raise ValueError(f"Used layer {layer.identifier} resolves to {layer.realPath}, not a plain file "
                             "(a package member or resolver layer) that material_stage can bind by its bytes")
        if path is not None and layer.dirty:
            raise ValueError(f"Used layer {layer.identifier} has unsaved edits; material_stage would bind the bytes "
                             "on disk, not the layer RTX rendered")
        layers.append({"identifier": layer.identifier, "path": str(path) if path else None,
                       "sha256": file_sha256(path) if path else None})
    return layers


def _variant_selections(stage) -> dict:
    """The materialModel selection of every prim carrying that variant set (Flatten bakes it into the scene)."""
    from pxr import Usd

    selections = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        variants = prim.GetVariantSets()
        if variants.HasVariantSet(MATERIAL_VARIANT_SET):
            selections[str(prim.GetPath())] = variants.GetVariantSet(MATERIAL_VARIANT_SET).GetVariantSelection()
    return selections
