"""Capture paired Group 2 RGB images from the Inspector's current physical state.

One hidden sensor viewport owns the render product. The overview holds its last frame while RT/PT settings change.
The existing Isaac guard freezes physics and restores display state; storage owns publication and retention.
Only the reviewed Factory renderer is reused: no dataset randomization, model inference or second app is started.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import uuid

import numpy as np

from interface.group2.group2_adapter import serialize_inspector_state
from interface.group2.group2_storage import Group2Storage
from interface.isaac.isaac_camera_display import (
    CaptureCamera, hide_flight_guides, pause_physics_for_rendering,
    wait_for_viewport_frames_steps, drive_updates, drive_updates_async,
    restore_overview_frames_steps,
)


# ========================================================================================================
# FACTORY REVISION AND CAPTURE WAIT LIMITS
# ========================================================================================================
# Private Factory hooks were reviewed at this exact revision; refuse silent API drift.
FACTORY_SHA256 = "202f7fdba1f357e4faeef06f57e50b765a3363a8e3c9ed70f50ad0adf71696ff"
CAPTURE_MAX_UPDATES = 2000
PNG_WRITE_TIMEOUT_S = 30.0


# ========================================================================================================
# CAPTURE LIFECYCLE: INITIALIZE, BEGIN, CAPTURE, LINK TRANSITION, END AND CLOSE
# ========================================================================================================
class Group2Capture:
    """Own one sequential RT/PT capture stream; both images observe the same pre-action state k."""

    def __init__(
        self, *, factory_root, out_dir, scene_metadata, snapshot, storage_root,
        save_mode=0, keep_episodes=3, resolution=(1920, 1080), pt_spp=128,
        cadence_steps=None, archive_enabled=True, retention_root=None, cooperative=False,
    ):
        """Create a hidden sensor, reviewed Factory renderer and storage; release acquired resources on failure.

        snapshot supplies uncached physical state for the Isaac guard. cooperative uses Kit's existing event
        loop; standalone capture uses synchronous application updates. Neither route advances flight physics.
        """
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
        self.cooperative = cooperative
        self.snapshot = snapshot
        self.scene = scene_metadata
        self.output = Path(out_dir).expanduser().resolve() / f"group2_capture_{uuid.uuid4().hex[:12]}"
        self.output.mkdir(parents=True, exist_ok=False)
        self.next_frame_id = 0

        base_factory = load_verified_factory_class(factory_root)
        self.sensor_camera = None
        self.sensor_widget = None
        self.storage = None
        try:
            self._initialize_sensor_viewport(ViewportWidget, resolution)
            self._initialize_factory(base_factory, vp.capture_viewport_to_file, resolution, pt_spp)
            self.storage = Group2Storage(
                storage_root, save_mode=save_mode, keep_episodes=keep_episodes,
                cadence_steps=cadence_steps, archive_enabled=archive_enabled, retention_root=retention_root,
            )
        except BaseException:
            self.close()
            raise

    # --- Public episode and frame operations --------------------------------------------------------------
    def begin_episode(self, *, episode: int, seed: int):
        """Open storage for one episode while retaining stream-wide frame numbering."""
        self.storage.begin_episode(episode=episode, seed=seed, run_id=self.output.name)

    def capture(self, *, episode: int, seed: int, step: int, dt_s: float, true_state, phase="unknown") -> dict:
        """Synchronously drive one paired capture and return its published frame record."""
        steps = self._capture_frame_steps(
            episode=episode, seed=seed, step=step, dt_s=dt_s, true_state=true_state, phase=phase,
        )
        return drive_updates(steps, self.app.update)

    async def capture_async(self, **options) -> dict:
        """Drive the same paired capture through the resident Kit event loop, without nested app.update calls."""
        return await drive_updates_async(self._capture_frame_steps(**options), self.app.next_update_async)

    def record_transition(self, frame: dict, *, action, telemetry: dict):
        """Append the captured s_k identity, commanded a_k and recorded next-step telemetry in their original order."""
        with (self.output / "transitions.jsonl").open("a", encoding="utf-8") as stream:
            transition = {
                "frame_id": frame["frame_id"], "episode_id": frame["episode_id"],
                "control_step": frame["control_step"], "commanded_action": action, "next_telemetry": telemetry,
            }
            stream.write(json.dumps(transition, allow_nan=False) + "\n")

    def end_episode(self, *, completed=True):
        """Finalize the current storage episode, preserving whether it completed or stopped early."""
        self.storage.end_episode(completed=completed)

    def close(self):
        """Release the sensor widget, camera and storage; attempt later releases even if an earlier one fails."""
        try:
            if self.sensor_widget is not None or self.sensor_camera is not None:
                with self._freeze_physics():
                    try:
                        if self.sensor_widget is not None:
                            self.sensor_widget.destroy()
                            self.sensor_widget = None
                    finally:
                        if self.sensor_camera is not None:
                            self.sensor_camera.close()
                            self.sensor_camera = None
        finally:
            if self.storage is not None:
                self.storage.close()

    # --- Private initialization and the shared physics guard ----------------------------------------------
    def _initialize_sensor_viewport(self, widget_type, resolution):
        """Create/synchronize the sensor camera and bind a hidden, independent render product while frozen."""
        with self._freeze_physics() as physical:
            self.sensor_camera = CaptureCamera(self.viewport.stage, self.scene)
            self.camera_path = self.sensor_camera.path
            self.sensor_camera.sync_from_body_pose(physical["pose"][0])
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
            "dataset": {"sensors": {}},
            "renderer": {"mode": "counterfactual", "pathtraced": {"samples_per_pixel": pt_spp}},
        })

    def _freeze_physics(self):
        """Return the existing Isaac physics/display guard with the appropriate standalone or seat update mode."""
        return pause_physics_for_rendering(
            timeline=self.timeline, viewport=self.viewport, settings=self.settings,
            snapshot=self.snapshot, render_update=None if self.cooperative else self.app.update,
        )

    # --- Private shared capture flow ----------------------------------------------------------------------
    def _capture_frame_steps(self, *, episode: int, seed: int, step: int, dt_s: float, true_state, phase="unknown"):
        """Yield rendering updates, publish only after freeze validation, and record ordinary capture failures."""
        frame_id = self.next_frame_id
        record = self._build_frame_record(
            frame_id=frame_id, episode=episode, seed=seed, step=step, dt_s=dt_s, true_state=true_state,
        )
        record["phase"] = phase
        overview_mode = self.settings.get("/rtx/rendermode")
        try:
            with self._freeze_physics() as physical:
                with hide_flight_guides(self.viewport.stage):
                    self._prepare_sensor_frame(record, true_state, physical["pose"][0])
                    try:
                        self.sensor_viewport.updates_enabled = True
                        yield from self.factory.capture_pair_steps(frame_id, self.camera_path)
                        if self.cooperative:
                            # Resident Kit writes owner-only PNGs; the member API reads through the shared group.
                            for renderer in ("rt", "pt"):
                                (Path(self.factory.output_dir) / f"rgb_{renderer}_{frame_id:04d}.png").chmod(0o660)
                    finally:
                        self.sensor_viewport.updates_enabled = False
                # Both drivers service the same frame wait while physics and the timeline remain frozen.
                yield from restore_overview_frames_steps(self.viewport, self.settings, overview_mode)

            # Exiting the Isaac guard proves frozen physics and restores the overview before publication.
            record["freeze_check"] = "passed"
            record = self.storage.commit_pair(
                record,
                realtime_rgb=Path(self.factory.output_dir) / f"rgb_rt_{frame_id:04d}.png",
                pathtraced_rgb=Path(self.factory.output_dir) / f"rgb_pt_{frame_id:04d}.png",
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
        """Build the pre-render record with unchanged fields/order and an isolated single-Inspector truth snapshot."""
        return {
            "schema_version": "group3-live-capture-v1", "frame_id": frame_id,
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

    def _prepare_sensor_frame(self, record: dict, true_state, body_world_pose):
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
        self.factory.output_dir = str(self.storage.prepare_frame())
        camera = self.sensor_camera.camera
        record["camera_calibration"] = {
            "focal_length": camera.GetFocalLengthAttr().Get(),
            "horizontal_aperture": camera.GetHorizontalApertureAttr().Get(),
            "vertical_aperture": camera.GetVerticalApertureAttr().Get(),
            "clipping_range": list(camera.GetClippingRangeAttr().Get()),
            "usd_camera_convention": "-Z forward, +Y up",
        }


# ========================================================================================================
# FACTORY ADAPTATION: VERIFIED SOURCE, PAIR ORDER AND SINGLE-RENDERER CAPTURE
# ========================================================================================================
def load_verified_factory_class(root: str):
    """Verify the external replicator.py hash before executing its bytes and returning ReplicatorManager."""
    path = Path(root).expanduser().resolve() / "factory" / "replicator.py"
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != FACTORY_SHA256:
        raise RuntimeError(f"Factory source changed; review capture adapter before use: {path} ({digest})")
    spec = importlib.util.spec_from_file_location("_jwst_external_g2_capture", path)
    module = importlib.util.module_from_spec(spec)
    # Execute verified bytes without creating __pycache__ beside the external source.
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.ReplicatorManager


def build_viewport_factory_class(base, *, viewport, capture_to_file, validate_view=None):
    """Create a Factory subclass bound to the sensor viewport, replacing the timeline-stopping movie backend."""

    class ViewportFactory(base):
        """Reuse Factory renderer parameters while capturing through the existing sensor render product."""

        def initialize(self, camera_path):
            """Bind the reviewed Factory interface to the sensor dimensions/product without creating another."""
            resolution = self.config["camera"]["resolution"]
            self.width, self.height = int(resolution["width"]), int(resolution["height"])
            self.render_product_path = viewport.render_product_path
            self.initialized = True

        def capture_pair_steps(self, frame_id, camera_path):
            """Capture RT then PT for one frame ID and select RT again after both images finish."""
            for mode, name, spp in (
                (self.realtime_renderer, f"rgb_rt_{frame_id:04d}", None),
                (self.pathtraced_renderer, f"rgb_pt_{frame_id:04d}", self.pathtracing_spp),
            ):
                yield from self._capture_renderer_steps(camera_path, mode, name, spp)
            self.settings.set("/rtx/rendermode", self.realtime_renderer)

        def _capture_renderer_steps(self, camera_path, renderer_mode, output_name, path_trace_spp=None):
            """Apply one renderer's parameters, wait for its actual camera view and save a complete PNG."""
            self.settings.set("/rtx/rendermode", renderer_mode)
            self.settings.set("/renderer/multiGpu/enabled", False)
            if path_trace_spp is not None:
                for key, value in (
                    ("optixDenoiser/enabled", self.pathtracing_denoiser),
                    ("spp", path_trace_spp), ("totalSpp", path_trace_spp),
                    ("maxBounces", self.pathtracing_max_bounces),
                ):
                    self.settings.set(f"/rtx/pathtracing/{key}", value)
            viewport.camera_path = camera_path
            viewport.set_texture_resolution((self.width, self.height))
            yield from wait_for_viewport_frames_steps(viewport)
            self._validate_render_product(camera_path)
            if validate_view is not None:
                validate_view(viewport)
            path = Path(self.output_dir) / f"{output_name}.png"
            return (yield from _write_viewport_png_steps(
                viewport, path, (self.width, self.height), capture_to_file,
            ))

    return ViewportFactory


# ========================================================================================================
# PNG COMPLETION: GPU READBACK FUTURE, FILE DECODING AND DIMENSION CHECK
# ========================================================================================================
def _write_viewport_png_steps(viewport, path: Path, resolution, capture_to_file):
    """Request one new PNG, yield until readback/file completion and return its path after full decoding.

    A completed Kit future can precede the PNG writer. Keep the caller's physics guard active until decoding
    succeeds; preserve the update-count/readback limit and the separate wall-clock file-write timeout.
    """
    if path.exists():
        raise FileExistsError(path)
    capture = capture_to_file(viewport, str(path))
    future = asyncio.ensure_future(capture.wait_for_result())
    try:
        for _ in range(CAPTURE_MAX_UPDATES):
            if future.done():
                break
            yield
        else:
            raise TimeoutError(f"Viewport capture did not complete: {path}")
        future.result()
    finally:
        if not future.done():
            future.cancel()

    from PIL import Image
    deadline = time.monotonic() + PNG_WRITE_TIMEOUT_S
    while True:
        try:
            with Image.open(path) as image:
                image.load()
                if image.size != resolution:
                    raise RuntimeError(f"Incorrect capture dimensions: {image.size}")
            break
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"PNG writer did not finish: {path}") from exc
            yield
    return path
