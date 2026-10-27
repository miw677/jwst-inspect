"""Capture paired Group 2 RGB images from the Inspector's current physical state.

One hidden sensor viewport owns the render product; overview updates are suspended while RT/PT settings change.
The Isaac guard owns physics and saved display restoration; storage owns publication and retention.
Only the reviewed Factory renderer is reused: no dataset randomization, model inference or second app is started.
"""

from __future__ import annotations

import asyncio
import builtins
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np

from autonomous.evaluation.artifact_io import json_safe
from interface.group2.group2_adapter import serialize_inspector_state
from interface.group2.group2_storage import Group2Storage, selected_capture_option
from interface.group2.component_gt import GT_FIELDS, ComponentSemanticLayer, write_component_gt
from interface.group2.render_profiles import (
    CLAMP_SPP_SETTING, ENVIRONMENT_CHILD, LEGACY, PROGRESSION_KEY, PT_WAIT_CONVERGED, PT_WAIT_FRAMES,
    PT_WAIT_STALL_S_DEFAULT, TOTAL_SPP_SETTING, RenderProfileError, frame_progression, readback_rtol,
    resolve_render_profile, validate_capture_fields,
)
from interface.runtime_assets import canonical_group2_factory_root, runtime_asset_path, verify_runtime_assets
from interface.isaac.isaac_camera_display import (
    CaptureCamera, hide_flight_guides, pause_physics_for_rendering,
    wait_for_viewport_frames_steps, drive_updates,
)


# ========================================================================================================
# FACTORY REVISION AND CAPTURE WAIT LIMITS
# ========================================================================================================
# Private Factory hooks were reviewed at this exact revision; refuse silent API drift.
FACTORY_SHA256 = "e58267475ecbb9a2a659e3ccb6c381ff0793fc4ef389cd0cf1b1e94cedfcc213"
FACTORY_LABELS_SHA256 = "895377f8c69cc7b26388313dba8d26a134d8a7292028824e6c27fee9e6394f83"
GROUP2_SCHEMA_REFERENCE = runtime_asset_path("group2_schema").as_posix()
GROUP2_SCHEMA_SHA256 = "258ec398512967ffdf39b57ebb87d3f518480e96086699cce3c48c7ffd037d6b"
CAPTURE_MAX_UPDATES = 2000
PNG_WRITE_TIMEOUT_S = 30.0
# How a written PNG is proven complete while physics is frozen: "crc" reads the header and checks every chunk CRC
# through IEND without inflating pixels; "decode" inflates the whole image. Override with JWST_CAPTURE_PNG_CHECK.
PNG_CHECK_DEFAULT = "crc"
PNG_CHECK_MODES = ("crc", "decode")


# ========================================================================================================
# CAPTURE LIFECYCLE: INITIALIZE, BEGIN, CAPTURE, LINK TRANSITION, END AND CLOSE
# ========================================================================================================
class Group2Capture:
    """Own one sequential RT/PT capture stream; both images observe the same pre-action state k."""

    def __init__(
        self, *, factory_root, out_dir, scene_metadata, snapshot, storage_root,
        save_mode=0, keep_episodes=3, resolution=(2464, 2056), pt_spp=128,
        cadence_steps=None, archive_enabled=True, retention_root=None,
        automatic_enabled=True, manual_root=None, semantic_gt=False,
        source_flight_id=None, delivery_option=None,
        pt_wait=PT_WAIT_FRAMES, pt_wait_stall_s=PT_WAIT_STALL_S_DEFAULT, render_profile=LEGACY,
    ):
        """Create a hidden sensor, reviewed Factory renderer and storage; release acquired resources on failure.

        snapshot supplies uncached physical state for the Isaac guard. Application updates render each pair
        while the guard holds physical time and checks that the body state stays unchanged. pt_wait, its stall
        window and render_profile are the run-config capture fields of interface.group2.render_profiles.
        """
        # Validate output selection before allocating a renderer or creating any directories.
        selected_capture_option(storage_root, delivery_option)
        if manual_root:
            selected_capture_option(manual_root, delivery_option)
        self.delivery_option = delivery_option
        self.schema_reference = _verified_schema_path()
        # Native imports belong here: importing this module alone must not require a running Isaac app.
        import carb
        import omni.kit.app
        import omni.kit.viewport.utility as vp
        import omni.timeline
        from omni.kit.widget.viewport import ViewportWidget

        self.viewport = vp.get_active_viewport()
        if self.viewport is None:
            raise RuntimeError("Group 2 capture requires a viewport; use the WebRTC/--viz kit experience")
        self.settings = carb.settings.get_settings()
        self.timeline = omni.timeline.get_timeline_interface()
        self.app = omni.kit.app.get_app()
        self.snapshot = snapshot
        self.scene = scene_metadata
        self.output = Path(out_dir).expanduser().resolve() / f"capture_{uuid.uuid4().hex[:12]}"
        self.output.mkdir(parents=True, exist_ok=False)
        self.next_frame_id = 0
        self.source_flight_id = str(source_flight_id) if source_flight_id else ""

        base_factory = load_verified_factory_class(factory_root)
        self.sensor_camera = None
        self.sensor_widget = None
        self.storage = None
        self.manual_storage = None
        self.manual_root = manual_root
        self.semantic_gt = semantic_gt if delivery_option is None else delivery_option in {"optionB", "both"}
        self.semantic_layer = None
        self.factory = None
        try:
            if self.semantic_gt:
                if scene_metadata.get("scene_source") != "group1" or scene_metadata.get("group1_scene_mode") == "roman":
                    raise ValueError("Component GT requires the JWST or Solar scene")
                mount = scene_metadata["inspector_prim"].rsplit("/", 1)[0]
                self.semantic_layer = ComponentSemanticLayer(self.viewport.stage, mount)
            self._initialize_sensor_viewport(ViewportWidget, resolution)
            self._initialize_factory(base_factory, vp.capture_viewport_to_file, resolution, pt_spp)
            self._configure_capture_profile(pt_wait=pt_wait, pt_wait_stall_s=pt_wait_stall_s,
                                            render_profile=render_profile, pt_spp=pt_spp)
            if automatic_enabled:
                self.storage = Group2Storage(
                    storage_root, save_mode=save_mode, keep_episodes=keep_episodes,
                    cadence_steps=cadence_steps, archive_enabled=archive_enabled, retention_root=retention_root,
                    delivery_option=delivery_option,
                )
        except BaseException:
            self.close()
            raise

    # --- Public episode and frame operations --------------------------------------------------------------
    def begin_episode(self, *, episode: int, seed: int):
        """Open storage for one episode while retaining stream-wide frame numbering."""
        if self.storage is not None:
            self.storage.begin_episode(episode=episode, seed=seed, run_id=self.output.name)

    def capture(self, *, episode: int, seed: int, step: int, dt_s: float, true_state, phase="unknown",
                manual=False, context=None) -> dict:
        """Synchronously drive one paired capture and return its published frame record."""
        steps = self._capture_frame_steps(
            episode=episode, seed=seed, step=step, dt_s=dt_s, true_state=true_state, phase=phase,
            manual=manual, context=context,
        )
        return drive_updates(steps, self.app.update)

    def record_transition(self, frame: dict, *, action, telemetry: dict):
        """Link the captured frame, action and next-step telemetry; write unavailable measurements as JSON null."""
        with (self.output / "transitions.jsonl").open("a", encoding="utf-8") as stream:
            transition = {
                "frame_id": frame["frame_id"], "episode_id": frame["episode_id"],
                "control_step": frame["control_step"], "commanded_action": action,
                "next_telemetry": json_safe(telemetry),
            }
            stream.write(json.dumps(transition, allow_nan=False) + "\n")

    def end_episode(self, *, completed=True):
        """Finalize the current storage episode, preserving whether it completed or stopped early."""
        if self.storage is not None:
            self.storage.end_episode(completed=completed)

    def close(self):
        """Release the sensor widget, camera and storage; attempt later releases even if an earlier one fails."""
        try:
            factory = getattr(self, "factory", None)
            annotator = getattr(factory, "seg_annotator", None)
            layer = getattr(self, "semantic_layer", None)
            if annotator is not None or layer is not None or self.sensor_widget is not None or self.sensor_camera is not None:
                with self._freeze_physics():
                    try:
                        if annotator is not None:
                            annotator.detach([factory.render_product_path])
                            factory.seg_annotator = None
                    finally:
                        try:
                            if layer is not None:
                                layer.close()
                                self.semantic_layer = None
                        finally:
                            try:
                                if self.sensor_widget is not None:
                                    self.sensor_widget.destroy()
                                    self.sensor_widget = None
                            finally:
                                if self.sensor_camera is not None:
                                    self.sensor_camera.close()
                                    self.sensor_camera = None
        finally:
            try:
                if self.storage is not None:
                    self.storage.close()
            finally:
                if self.manual_storage is not None:
                    self.manual_storage.close()

    # --- Private initialization and the shared physics guard ----------------------------------------------
    def _initialize_sensor_viewport(self, widget_type, resolution):
        """Create/synchronize the sensor camera and bind a hidden, independent render product while frozen."""
        with self._freeze_physics() as paused:
            self.sensor_camera = CaptureCamera(self.viewport.stage, self.scene)
            self.camera_path = self.sensor_camera.path
            self.sensor_camera.sync_from_body_pose(paused.physical_snapshot["pose"][0])
            self.sensor_widget = widget_type(
                usd_context_name=self.viewport.usd_context_name,
                camera_path=self.camera_path, resolution=tuple(resolution),
                viewport_api=f"group2-sensor-{uuid.uuid4().hex}", visible=False,
            )
            self.sensor_viewport = self.sensor_widget.viewport_api
            self.sensor_viewport.lock_to_render_result = True
            self.sensor_viewport.updates_enabled = False
            if self.sensor_viewport.render_product_path == self.viewport.render_product_path:
                raise RuntimeError("Sensor capture must not share the overview render product")

    def _initialize_factory(self, base_factory, capture_to_file, resolution, pt_spp):
        """Configure the reviewed renderer to capture only paired RGB from the independent sensor viewport."""
        factory_class = build_viewport_factory_class(
            base_factory, viewport=self.sensor_viewport, capture_to_file=capture_to_file,
            validate_view=self.sensor_camera.validate_rendered_view,
        )
        self.factory = factory_class({
            "project": {"root": str(self.output)}, "output": {"directory": "."},
            "camera": {"resolution": {"width": resolution[0], "height": resolution[1]}},
            "dataset": {"sensors": {"semantic_segmentation": True} if self.semantic_gt else {}},
            "renderer": {"mode": "counterfactual", "pathtraced": {"samples_per_pixel": pt_spp}},
        })

    def _configure_capture_profile(self, *, pt_wait, pt_wait_stall_s, render_profile, pt_spp):
        """Give the renderer its path-traced wait and resolved render profile; legacy reads no stage or file."""
        validate_capture_fields({"pt_wait": pt_wait, "pt_wait_stall_s": pt_wait_stall_s,
                                 "render_profile": render_profile, "pt_spp": pt_spp})
        environment, inspector = "", ""
        if render_profile != LEGACY:
            inspector = (self.scene or {}).get("inspector_prim")
            if not inspector:
                raise RenderProfileError(f"render_profile {render_profile!r} needs the scene mount; the scene metadata names no inspector_prim")
            environment = f"{inspector.rsplit('/', 1)[0]}/{ENVIRONMENT_CHILD}"
        self.factory.pt_wait = pt_wait
        self.factory.pt_wait_stall_s = float(pt_wait_stall_s)
        self.factory.render_profile = resolve_render_profile(
            render_profile, stage=self.viewport.stage if render_profile != LEGACY else None,
            environment_path=environment, wrapper_paths=((self.scene or {}).get("source_usd"),), pt_spp=pt_spp,
            vehicle_path=inspector, vehicle_lamp_inputs=_pinned_lamp_inputs(inspector) if inspector else None,
        )
        print(f"group2_capture profile render_profile={render_profile} pt_wait={pt_wait} "
              f"pt_wait_stall_s={float(pt_wait_stall_s)} pt_spp={pt_spp} environment={environment or 'unused'}", flush=True)

    def _freeze_physics(self):
        """Return the shared Isaac physics/display guard and its synchronous restoration update."""
        return pause_physics_for_rendering(
            timeline=self.timeline, viewport=self.viewport, settings=self.settings,
            snapshot=self.snapshot, render_update=self.app.update,
        )

    # --- Private shared capture flow ----------------------------------------------------------------------
    def _capture_frame_steps(self, *, episode: int, seed: int, step: int, dt_s: float, true_state, phase="unknown",
                             manual=False, context=None):
        """Yield rendering updates, publish only after freeze validation, and record ordinary capture failures."""
        frame_id = self.next_frame_id
        record = self._build_frame_record(
            frame_id=frame_id, episode=episode, seed=seed, step=step, dt_s=dt_s, true_state=true_state,
        )
        record["phase"] = phase
        record["captured_at"] = datetime.now().astimezone().isoformat(timespec="microseconds")
        record["capture_kind"] = "manual" if manual else "automatic"
        record.update((context or {}).get("inspection", {}))
        if manual:
            from interface.group2.manual_capture import ManualCaptureStorage

            if not self.manual_root:
                raise ValueError("Manual photo output directory is not configured")
            if self.manual_storage is None:
                self.manual_storage = ManualCaptureStorage(
                    self.manual_root, delivery_option=getattr(self, "delivery_option", None),
                )
            record["flight_context"] = context or {}
        storage = self.manual_storage if manual else self.storage
        if storage is None:
            raise RuntimeError("Automatic capture is disabled")
        try:
            with self._freeze_physics() as paused:
                with hide_flight_guides(self.viewport.stage):
                    self._prepare_sensor_frame(record, true_state, paused.physical_snapshot["pose"][0], storage=storage)
                    try:
                        self.sensor_viewport.updates_enabled = True
                        yield from self.factory.capture_pair_steps(frame_id, self.camera_path)
                    finally:
                        self.sensor_viewport.updates_enabled = False
                # Guide visibility is restored first; Isaac owns settings restoration and the frozen frame wait.
                yield from paused.refresh_overview_steps()

            # Exiting the Isaac guard proves frozen physics and restores the overview before publication.
            record["freeze_check"] = "passed"
            gt_files = {}
            if getattr(self, "semantic_gt", False):
                gt_files = {key: Path(self.factory.output_dir) / filename for key, filename in GT_FIELDS.items()}
                record.update(schema_version="group3-live-capture-v3", semantic_gt_verified=True,
                              semantic_gt_renderer="realtime", semantic_gt_render_product=self.factory.render_product_path,
                              **self.factory.last_semantic_metadata)
            record.update(self._group2_alignment(record))
            cost = render_cost_record(self.factory)
            if cost is not None:
                record["render_cost"] = cost
            render_settings = render_settings_record(self.factory)
            if render_settings is not None:
                record["render_settings"] = render_settings
            record = storage.commit_pair(
                record,
                realtime_rgb=Path(self.factory.output_dir) / f"rgb_rt_{frame_id:04d}.png",
                pathtraced_rgb=Path(self.factory.output_dir) / f"rgb_pt_{frame_id:04d}.png",
                **gt_files,
            )
            with (self.output / "frames.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            self.next_frame_id += 1
            return record
        except Exception as exc:
            record.setdefault("freeze_check", "failed_or_incomplete")
            record.update(capture_status="failed", error=str(exc))
            (self.output / f"failed_{frame_id:04d}.json").write_text(
                json.dumps(record, indent=2, allow_nan=False), encoding="utf-8",
            )
            raise

    def _build_frame_record(self, *, frame_id: int, episode: int, seed: int, step: int, dt_s: float, true_state):
        """Build the pre-render record with capture identity and an isolated single-Inspector truth snapshot."""
        return {
            "schema_version": "group3-live-capture-v2", "frame_id": frame_id, "run_id": self.output.name,
            "capture_run_id": self.output.name, "source_flight_id": getattr(self, "source_flight_id", ""),
            "episode_id": episode, "seed": seed, "control_step": step,
            "sim_time_s": step * dt_s, "dt_s": dt_s, "state_source": "truth",
            "capture_backend": "independent_viewport_capture", "factory_sha256": FACTORY_SHA256,
            "camera_prim": self.camera_path, "scene": self.scene,
            "source_camera_prim": self.scene.get("inspection_camera_prim"),
            "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
            "flight_guides_in_rgb": False,
            "true_state": serialize_inspector_state(true_state), "coordinate_frame": "target",
            "units": "m-rad-s", "quaternion_order": "xyzw",
        }

    def _prepare_sensor_frame(self, record: dict, true_state, body_world_pose, *, storage=None):
        """Check truth/snapshot agreement, synchronize the camera and prepare staging/calibration while frozen."""
        body_world = np.asarray(body_world_pose)
        truth_position = np.asarray(true_state.position_m).reshape(-1, 3)[0]
        expected_world_position = truth_position + np.asarray(self.scene["mission_origin_m"])
        if not np.allclose(body_world[:3], expected_world_position, atol=1e-4, rtol=0):
            raise RuntimeError("Capture truth and PhysX camera snapshot refer to different body positions")
        truth_quaternion = np.asarray(true_state.quaternion_xyzw).reshape(-1, 4)[0]
        if not np.isclose(abs(np.dot(body_world[3:], truth_quaternion)), 1.0, atol=1e-4):
            raise RuntimeError("Capture truth and PhysX camera snapshot refer to different attitudes")

        record["camera_world_transform_gt"] = self.sensor_camera.sync_from_body_pose(body_world_pose)
        record["camera_in_body_transform"] = [list(row) for row in self.sensor_camera.camera_in_body]
        record["body_world_pose_xyzw_gt"] = body_world.tolist()
        self.factory.initialize(self.camera_path)
        self.factory.output_dir = str((storage or self.storage).prepare_frame())
        camera = self.sensor_camera.camera
        record["camera_calibration"] = {
            "projection": str(camera.GetProjectionAttr().Get()),
            "focal_length": camera.GetFocalLengthAttr().Get(),
            "horizontal_aperture": camera.GetHorizontalApertureAttr().Get(),
            "vertical_aperture": camera.GetVerticalApertureAttr().Get(),
            "clipping_range": list(camera.GetClippingRangeAttr().Get()),
            "usd_camera_convention": "-Z forward, +Y up",
        }

    def _group2_alignment(self, record: dict) -> dict:
        """Build the available schema-v2 camera/pair fields from actual frozen render state.

        This is a continuous-flight RGB subset, not the full randomized/semantic FrameRecord contract.
        Matrices retain USD row-vector layout; existing target-relative body columns stay untouched.
        """
        transform = np.asarray(record["camera_world_transform_gt"], dtype=float)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Camera world transform must be a finite 4x4 USD row-vector matrix")
        position = transform[3, :3]
        forward = -transform[2, :3]
        distance = float(np.linalg.norm(position - np.asarray(self.scene["visual_target_center_m"])))
        optics = record["camera_calibration"]
        width, height = self.factory.width, self.factory.height
        fx = width * optics["focal_length"] / optics["horizontal_aperture"]
        fy = height * optics["focal_length"] / optics["vertical_aperture"]
        inspector = self.scene.get("source_contract", {}).get("inspector", {})
        folder = f"step_{record['control_step']:08d}"
        return {
            "group2_schema_reference": self.schema_reference, "group2_schema_sha256": GROUP2_SCHEMA_SHA256,
            "group2_contract_scope": ("continuous_flight_rgb_semantic_gt_camera_and_pair_subset"
                                      if record.get("semantic_gt_verified") else
                                      "continuous_flight_rgb_camera_and_pair_subset"),
            "cameras": {self.camera_path: {
                "strategy": "continuous_physx_flight", "camera_path": self.camera_path,
                "position": position.tolist(), "look_at": (position + forward * distance).tolist(),
                "distance": distance,
                "intrinsics": {key: optics[key] for key in (
                    "projection", "focal_length", "horizontal_aperture", "vertical_aperture", "clipping_range",
                )},
            }},
            "counterfactual": True, "resolution": [width, height],
            "realtime": {"renderer": self.factory.realtime_renderer, "rgb": f"{folder}/rgb_rt.png"},
            "pathtraced": {"renderer": self.factory.pathtraced_renderer,
                           "samples_per_pixel": self.factory.pathtracing_spp, "rgb": f"{folder}/rgb_pt.png"},
            "controls": {"same_randomized_state": True, "same_camera": True, "same_render_product": True,
                         "same_resolution": True, "renderer_only_difference": True},
            "intrinsics_pixels": [[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]],
            "inspector_profile": inspector.get("profile"),
            "inspector_spec_sha256": inspector.get("source_sha256"),
            "matrix_convention": "USD row vectors; translation in row 3; camera -Z forward, +Y up",
            "camera_look_at_semantics": "point on actual optical axis at target-centre range; not a pose estimate",
        }


def render_cost_record(factory) -> dict | None:
    """Return the last pair's per-renderer wall seconds with the settings they were measured at, or None.

    Kept as a Group 3 key beside the Group 2 fields, so `flight_data.csv` and the `realtime`/`pathtraced`
    sections are unchanged; `frame.json` and `frames.jsonl` carry it. The D6 evidence follows the timings: the
    path-traced wait mode, the accumulated samples Kit reported when each wait ended and in the frame each capture
    saved (null when frame_info carries none), the updates each wait and capture drove, the accumulation restarts the
    converged wait saw, and the path tracer's totalSpp and clampSpp as read at the capture.
    """
    seconds = getattr(factory, "last_render_s", None)
    if not seconds or set(seconds) != {"realtime", "pathtraced"}:
        return None
    pt_wait = getattr(factory, "pt_wait", PT_WAIT_FRAMES)
    evidence = getattr(factory, "last_capture_evidence", None) or {}
    scope = "frame wait, accumulation wait" if pt_wait == PT_WAIT_CONVERGED else "frame wait"
    record = {
        "clock": "time.perf_counter",
        "scope": f"renderer switch, {scope}, readback and PNG {png_check_mode()} check with physics frozen",
        "realtime_s": seconds["realtime"], "pathtraced_s": seconds["pathtraced"],
        "realtime_renderer": factory.realtime_renderer, "pathtraced_renderer": factory.pathtraced_renderer,
        "samples_per_pixel": factory.pathtracing_spp, "resolution": [factory.width, factory.height],
        "pt_wait": pt_wait,
        "pt_wait_stall_s": getattr(factory, "pt_wait_stall_s", None) if pt_wait == PT_WAIT_CONVERGED else None,
    }
    for label in ("realtime", "pathtraced"):
        entry = evidence.get(label) or {}
        record[f"{label}_progression"] = entry.get("progression_at_capture")
        record[f"{label}_progression_wait_end"] = entry.get("progression_at_wait_end")
        waits = (entry.get("frame_wait_updates"), entry.get("converge_wait_updates"))
        record[f"{label}_wait_updates"] = None if None in waits else sum(waits)
        record[f"{label}_capture_updates"] = entry.get("capture_updates")
    pathtraced = evidence.get("pathtraced") or {}
    record["pathtraced_converge_updates"] = pathtraced.get("converge_wait_updates")
    record["pathtraced_converge_restarts"] = pathtraced.get("converge_restarts")
    record["pathtraced_total_spp"] = pathtraced.get("total_spp")
    record["pathtraced_clamp_spp"] = pathtraced.get("clamp_spp")
    return record


def render_settings_record(factory) -> dict | None:
    """Return the frame.json render_settings block of a non-legacy profile with both renderers' read-backs, or None.

    Legacy writes no block, so its frame.json stays as before; a profile frame without both read-backs is refused.
    """
    profile = getattr(factory, "render_profile", None)
    if profile is None:
        return None
    evidence = getattr(factory, "last_capture_evidence", None) or {}
    readback = {label: (evidence.get(label) or {}).get("readback") for label in ("realtime", "pathtraced")}
    missing = [label for label, values in readback.items() if not values]
    if missing:
        raise RuntimeError(f"Render profile {profile.name} has no settings read-back for {missing}; refusing the frame")
    return {**profile.record, "readback": readback, "readback_rtol": readback_rtol()}


# ========================================================================================================
# FACTORY ADAPTATION: VERIFIED SOURCE, PAIR ORDER AND SINGLE-RENDERER CAPTURE
# ========================================================================================================
def load_verified_factory_class(root: str):
    """Verify both executable files, isolate Factory imports and leave shared source/cache paths untouched."""
    factory_root = Path(canonical_group2_factory_root(root)).expanduser().resolve()
    if factory_root == runtime_asset_path("group2_factory").resolve():
        verify_runtime_assets("group2")
    path = factory_root / "factory" / "replicator.py"
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != FACTORY_SHA256:
        raise RuntimeError(f"Factory source changed; review capture adapter before use: {path} ({digest})")
    labels_path = path.with_name("class_labels.py")
    labels_source = labels_path.read_bytes()
    if hashlib.sha256(labels_source).hexdigest() != FACTORY_LABELS_SHA256:
        raise RuntimeError(f"Factory class_labels source changed; review adapter before use: {labels_path}")
    labels_spec = importlib.util.spec_from_file_location("_jwst_g2_class_labels", labels_path)
    labels = importlib.util.module_from_spec(labels_spec)
    exec(compile(labels_source, str(labels_path), "exec"), labels.__dict__)

    def capture_import(name, globals=None, locals=None, fromlist=(), level=0):
        """Resolve only the reviewed Factory dependency; never borrow a different installed factory package."""
        if name == "factory.class_labels" and fromlist and not level:
            return labels
        if name == "factory" or name.startswith("factory."):
            raise ImportError(f"Offline Factory hook is not part of the live capture adapter: {name}")
        return builtins.__import__(name, globals, locals, fromlist, level)

    spec = importlib.util.spec_from_file_location("_jwst_external_g2_capture", path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": capture_import}
    # Execute verified bytes without creating __pycache__ beside the external source.
    exec(compile(source, str(path), "exec"), module.__dict__)
    module.ReplicatorManager.canonicalize_semantic_mask = staticmethod(labels.canonicalize_colorized_mask)
    return module.ReplicatorManager


def _verified_schema_path() -> str:
    """Require the reviewed capture contract before recording its provenance on any new image pair."""
    path = Path(GROUP2_SCHEMA_REFERENCE).expanduser().resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != GROUP2_SCHEMA_SHA256:
        raise RuntimeError(f"Group 2 capture schema changed; restore its pinned bytes: {path}")
    return str(path)


def build_viewport_factory_class(base, *, viewport, capture_to_file, validate_view=None):
    """Create a Factory subclass bound to the sensor viewport, replacing the timeline-stopping movie backend."""

    class ViewportFactory(base):
        """Reuse Factory renderer parameters while capturing through the existing sensor render product."""

        def initialize(self, camera_path):
            """Bind the reviewed Factory interface to the sensor dimensions/product without creating another."""
            if getattr(self, "initialized", False):
                return
            resolution = self.config["camera"]["resolution"]
            self.width, self.height = int(resolution["width"]), int(resolution["height"])
            self.render_product_path = viewport.render_product_path
            # Keep the live sensor path explicit: upstream annotator generation advances its own orchestrator.
            self.capture_strategy = "viewport"
            if self.config.get("dataset", {}).get("sensors", {}).get("semantic_segmentation"):
                import omni.replicator.core as rep
                self.seg_annotator = rep.AnnotatorRegistry.get_annotator(
                    "semantic_segmentation", init_params={"colorize": True})
                self.seg_annotator.attach([self.render_product_path])
            self.initialized = True

        def capture_pair_steps(self, frame_id, camera_path):
            """Capture RT then PT for one frame ID; the outer Isaac guard owns display restoration.

            Each renderer's wall time (settings switch, frame wait, readback and PNG decode, physics frozen) is kept
            in `last_render_s` so the frame record can carry the per-frame cost at the configured settings (H.4), and
            its wait evidence in `last_capture_evidence` (D6).
            """
            self.last_render_s = {}
            self.last_capture_evidence = {}
            for label, mode, name, spp in (
                ("realtime", self.realtime_renderer, f"rgb_rt_{frame_id:04d}", None),
                ("pathtraced", self.pathtraced_renderer, f"rgb_pt_{frame_id:04d}", self.pathtracing_spp),
            ):
                started = time.perf_counter()
                self.last_wait_evidence = None
                yield from self._capture_renderer_steps(camera_path, mode, name, spp)
                if label == "realtime" and getattr(self, "seg_annotator", None) is not None:
                    data = self.seg_annotator.get_data()
                    pixels, mapping = self.canonicalize_semantic_mask(data["data"], data["info"]["idToLabels"])
                    semantic = write_component_gt(self.output_dir, pixels, mapping, frame_id=frame_id,
                                                  resolution=(self.width, self.height))
                    self.last_semantic_metadata = {key: value for key, value in semantic.items() if key != "files"}
                self.last_render_s[label] = time.perf_counter() - started
                self.last_capture_evidence[label] = self.last_wait_evidence

        def _capture_renderer_steps(self, camera_path, renderer_mode, output_name, path_trace_spp=None):
            """Apply one renderer's parameters, wait for its actual camera view and save a complete PNG.

            A non-legacy render profile writes its settings after these and reads each one back. Under pt_wait
            "converged" the path-traced wait continues past the frame notifications until the sensor viewport reports
            totalSpp accumulated samples, and the saved frame must report them too. The updates each wait drove and
            the accumulated samples Kit reported are kept in `last_wait_evidence`.
            """
            self.settings.set("/rtx/rendermode", renderer_mode)
            self.settings.set("/renderer/multiGpu/enabled", False)
            if path_trace_spp is not None:
                for key, value in (
                    ("optixDenoiser/enabled", self.pathtracing_denoiser),
                    ("spp", path_trace_spp), ("totalSpp", path_trace_spp),
                    ("maxBounces", self.pathtracing_max_bounces),
                ):
                    self.settings.set(f"/rtx/pathtracing/{key}", value)
            renderer = "realtime" if path_trace_spp is None else "pathtraced"
            profile = getattr(self, "render_profile", None)
            readback = profile.apply(self.settings, renderer) if profile is not None else None
            viewport.camera_path = camera_path
            resolution = (self.width, self.height)
            if resolution != getattr(self, "_last_viewport_resolution", None):
                viewport.set_texture_resolution(resolution)
                self._last_viewport_resolution = resolution
            tally, accumulation = {"frame_wait": 0, "converge_wait": 0}, {}
            yield from _counted_steps(wait_for_viewport_frames_steps(viewport), tally, "frame_wait")
            converged = path_trace_spp is not None and getattr(self, "pt_wait", PT_WAIT_FRAMES) == PT_WAIT_CONVERGED
            total_spp = self.settings.get(TOTAL_SPP_SETTING) if path_trace_spp is not None else None
            if converged:
                if total_spp != path_trace_spp:
                    raise RuntimeError(f"{TOTAL_SPP_SETTING} holds {total_spp!r} after it was set to {path_trace_spp}; cannot wait for convergence")
                stall_s = getattr(self, "pt_wait_stall_s", PT_WAIT_STALL_S_DEFAULT)
                yield from _counted_steps(_wait_for_accumulation_steps(viewport, total_spp, stall_s, accumulation), tally, "converge_wait")
            wait_end = frame_progression(getattr(viewport, "frame_info", None))
            self._validate_render_product(camera_path)
            if validate_view is not None:
                validate_view(viewport)
            path = Path(self.output_dir) / f"{output_name}.png"
            report = {}
            written = yield from _write_viewport_png_steps(
                viewport, path, (self.width, self.height), capture_to_file, report=report,
            )
            captured = frame_progression(report.get("frame_info"))
            if converged and (captured is None or captured < total_spp):
                raise RuntimeError(f"Path-traced capture {path.name} saved a frame reporting {captured} of {total_spp} samples after the converged wait")
            self.last_wait_evidence = {
                "renderer": renderer, "frame_wait_updates": tally["frame_wait"],
                "converge_wait_updates": tally["converge_wait"], "converge_restarts": accumulation.get("restarts") if converged else None,
                "capture_updates": report.get("updates"),
                "progression_at_wait_end": wait_end, "progression_at_capture": captured, "total_spp": total_spp,
                "clamp_spp": self.settings.get(CLAMP_SPP_SETTING) if path_trace_spp is not None else None,
                "readback": readback,
            }
            return written

    return ViewportFactory


# ========================================================================================================
# WAIT ACCOUNTING AND PATH-TRACED ACCUMULATION
# ========================================================================================================
def _counted_steps(steps, tally: dict, key: str):
    """Delegate to STEPS as `yield from` would, adding one to TALLY[KEY] for every update it requests."""
    pending = None
    try:
        while True:
            try:
                request = steps.throw(pending) if pending is not None else next(steps)
            except StopIteration as done:
                return done.value
            tally[key] = tally.get(key, 0) + 1
            try:
                yield request
                pending = None
            except GeneratorExit:
                raise
            except BaseException as exc:
                pending = exc
    finally:
        steps.close()


def _wait_for_accumulation_steps(viewport, total_spp: int, stall_s: float, report=None):
    """Yield updates until the sensor viewport's last delivered frame reports TOTAL_SPP accumulated samples.

    A liveness bound, not a deadline: only a count above the highest seen since the wait began is progress, so the
    wait fails once no new high has come for STALL_S seconds, even while accumulation keeps restarting below it, and
    at once when frame_info carries no progression, because convergence could then never be checked. A REPORT dict
    receives the restarts seen (a count below the previous one).
    """
    best, previous, restarts, changed_at = None, None, 0, time.monotonic()
    while True:
        info = getattr(viewport, "frame_info", None)
        progression = frame_progression(info)
        if progression is None:
            keys = sorted(info) if isinstance(info, dict) else type(info).__name__
            raise RuntimeError(f"Sensor viewport frame_info carries no {PROGRESSION_KEY!r} (detected {keys}); cannot wait for path-traced convergence")
        if previous is not None and progression < previous:
            restarts += 1
        previous = progression
        if report is not None:
            report["restarts"] = restarts
        if progression >= total_spp:
            return progression
        now = time.monotonic()
        if best is None or progression > best:
            best, changed_at = progression, now
        elif now - changed_at >= stall_s:
            raise TimeoutError(f"Path-traced accumulation stalled at {best} of {total_spp} samples for {now - changed_at:.1f} s "
                               f"(now {progression}, accumulation restarts {restarts}, stall window {stall_s} s)")
        yield


# ========================================================================================================
# PNG COMPLETION: GPU READBACK FUTURE, FILE DECODING AND DIMENSION CHECK
# ========================================================================================================
def _write_viewport_png_steps(viewport, path: Path, resolution, capture_to_file, *, report=None):
    """Request one new PNG, yield until readback/file completion and return its path once the file is proven complete.

    A completed Kit future can precede the PNG writer. Keep the caller's physics guard active until the completeness
    check succeeds; preserve the update-count/readback limit and the separate wall-clock file-write timeout. A REPORT
    dict receives the frame_info of the frame the capture saved and the updates driven until the file was complete.
    """
    if path.exists():
        raise FileExistsError(path)
    capture = capture_to_file(viewport, str(path))
    future = asyncio.ensure_future(capture.wait_for_result())
    updates = 0
    try:
        for _ in range(CAPTURE_MAX_UPDATES):
            if future.done():
                break
            updates += 1
            yield
        else:
            raise TimeoutError(f"Viewport capture did not complete: {path}")
        future.result()
    finally:
        if not future.done():
            future.cancel()
    if report is not None:
        info = getattr(capture, "frame_info", None)
        report["frame_info"] = dict(info) if isinstance(info, dict) else None

    from PIL import Image
    check = png_check_mode()
    deadline = time.monotonic() + PNG_WRITE_TIMEOUT_S
    while True:
        try:
            with Image.open(path) as image:
                if image.size != resolution:
                    raise RuntimeError(f"Incorrect capture dimensions: {image.size}")
                # Pillow reports an unfinished PNG as OSError while inflating and as SyntaxError while checking CRCs.
                image.load() if check == "decode" else image.verify()
            break
        except (OSError, SyntaxError) as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"PNG writer did not finish: {path}") from exc
            updates += 1
            yield
    if report is not None:
        report["updates"] = updates
    return path


def png_check_mode() -> str:
    """Return the PNG completeness check named by JWST_CAPTURE_PNG_CHECK, refusing an unknown value."""
    mode = os.environ.get("JWST_CAPTURE_PNG_CHECK", PNG_CHECK_DEFAULT).strip() or PNG_CHECK_DEFAULT
    if mode not in PNG_CHECK_MODES:
        raise ValueError(f"JWST_CAPTURE_PNG_CHECK={mode!r}; expected one of {PNG_CHECK_MODES}")
    return mode


def _pinned_lamp_inputs(inspector_prim: str) -> dict:
    """Map each Inspector lamp's stage path to the inputs the hash-pinned Inspector profile authors on it."""
    from interface.group1.group1_inspector import PROFILE

    return {f"{inspector_prim}/Visual/{lamp['path']}": dict(lamp["inputs"]) for lamp in PROFILE["lamps"]}
