"""Call the external G2 Factory against the current Inspector camera.

Only RGB pairs are requested. No dataset entry point, randomizer, perception
weights, annotation orchestrator, or second SimulationApp is started here.
An independent hidden viewport owns the sensor render product. The overview
keeps its last rendered frame while the pair changes global renderer settings.
The Factory's movie-capture backend is replaced because it stops the timeline.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time
import uuid

import numpy as np

from autonomous.simulator.render_session import frozen_capture, wait_for_viewport_frames
from interface_group2.group2_state import state_record
from interface_group2.group2_storage import Group2Storage
from interface_group2.group2_camera import CaptureCamera, clean_sensor_view


# Private Factory hooks were read at this revision. Refuse silent API drift.
FACTORY_SHA256 = "202f7fdba1f357e4faeef06f57e50b765a3363a8e3c9ed70f50ad0adf71696ff"
def load_factory(root: str):
    path = Path(root).expanduser().resolve() / "factory" / "replicator.py"
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != FACTORY_SHA256:
        raise RuntimeError(f"Factory source changed; review capture adapter before use: {path} ({digest})")
    spec = importlib.util.spec_from_file_location("_jwst_external_g2_capture", path)
    module = importlib.util.module_from_spec(spec)
    # Execute the verified external file without writing __pycache__ beside it.
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.ReplicatorManager


def viewport_factory_class(base, *, viewport, capture_to_file, validate_view=None):
    """Reuse Factory pairs on an independent sensor viewport, never the UI one."""
    class ViewportFactory(base):
        def initialize(self, camera_path):
            # A native sensor viewport supplies a drawable RGBA render product.
            # Do not rebind the overview to a Replicator product (null drawable).
            resolution = self.config["camera"]["resolution"]
            self.width, self.height = int(resolution["width"]), int(resolution["height"])
            self.render_product_path = viewport.render_product_path
            self._initialize_capture_extension()
            self.initialized = True

        def _lock_viewport(self, camera_path):
            # The inherited method finds and switches the active UI viewport.
            # Only this explicitly owned sensor viewport may be changed here.
            viewport.camera_path = camera_path
            viewport.set_texture_resolution((self.width, self.height))
            wait_for_viewport_frames(viewport, self._update)
            return viewport

        def _initialize_capture_extension(self):
            # The inherited pair function uses only these two preset names.
            self.capture_render_preset_class = SimpleNamespace(
                REAL_TIME_PATHTRACING="realtime", PATH_TRACE="pathtraced")

        def _capture_renderer_side(self, frame_id, camera_path, label,
                                   renderer_mode, capture_preset, output_name,
                                   path_trace_spp=None):
            self.settings.set("/rtx/rendermode", renderer_mode)
            self.settings.set("/renderer/multiGpu/enabled", False)
            if path_trace_spp is not None:
                for key, value in (
                    ("optixDenoiser/enabled", self.pathtracing_denoiser),
                    ("spp", path_trace_spp), ("totalSpp", path_trace_spp),
                    ("maxBounces", self.pathtracing_max_bounces),
                ):
                    self.settings.set(f"/rtx/pathtracing/{key}", value)
            self._lock_viewport(camera_path)
            self._validate_render_product(camera_path)
            if validate_view is not None:
                validate_view(viewport)
            path = Path(self.output_dir) / f"{output_name}.png"
            if path.exists():
                raise FileExistsError(path)
            capture = capture_to_file(viewport, str(path))
            future = asyncio.ensure_future(capture.wait_for_result())
            try:
                for _ in range(2000):
                    if future.done():
                        break
                    self._update()
                else:
                    raise TimeoutError(f"Viewport capture did not complete: {path}")
                future.result()
            finally:
                if not future.done():
                    future.cancel()
            # Kit's future completes when the GPU readback is scheduled, before
            # its asynchronous PNG writer has necessarily finished on disk.
            # Keep the directory alive and physics frozen until decoding works.
            from PIL import Image
            deadline = time.monotonic() + 30.0
            while True:
                try:
                    with Image.open(path) as image:
                        image.load()
                        if image.size != (self.width, self.height):
                            raise RuntimeError(f"Incorrect capture dimensions: {image.size}")
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"PNG writer did not finish: {path}") from exc
                    self._update()
                    time.sleep(0.01)
            return path

    return ViewportFactory


class Group2Capture:
    """One sequential capture stream; each pair observes pre-action state k."""

    def __init__(self, *, factory_root, out_dir, scene_metadata, snapshot,
                 storage_root, save_mode=0, keep_episodes=3,
                 resolution=(1920, 1080), pt_spp=128, cadence_steps=None, archive_enabled=True,
                 retention_root=None):
        # Lazy imports: only capture runs create a sensor or load external G2 code.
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
        self.output = Path(out_dir).expanduser().resolve() / f"group2_capture_{uuid.uuid4().hex[:12]}"
        self.output.mkdir(parents=True, exist_ok=False)
        self.next_frame_id = 0
        base = load_factory(factory_root)
        self.sensor_camera = None
        self.sensor_widget = None
        self.storage = None
        # Construction and initial renderer updates must not advance physics.
        try:
            with self._guard() as physical:
                self.sensor_camera = CaptureCamera(self.viewport.stage, self.scene)
                self.camera_path = self.sensor_camera.path
                self.sensor_camera.sync(physical["pose"][0])
                self.sensor_widget = ViewportWidget(
                    usd_context_name=self.viewport.usd_context_name,
                    camera_path=self.camera_path, resolution=tuple(resolution),
                    viewport_api=f"group2-sensor-{uuid.uuid4().hex}", visible=False)
                self.sensor_viewport = self.sensor_widget.viewport_api
                self.sensor_viewport.lock_to_render_result = True
                self.sensor_viewport.updates_enabled = False
                if self.sensor_viewport.render_product_path == self.viewport.render_product_path:
                    raise RuntimeError("Sensor capture must not share the overview render product")
            self._initialize_manager(base, vp.capture_viewport_to_file, resolution, pt_spp)
            self.storage = Group2Storage(storage_root, save_mode=save_mode, keep_episodes=keep_episodes,
                                         cadence_steps=cadence_steps, archive_enabled=archive_enabled,
                                         retention_root=retention_root)
        except BaseException:
            self.close()
            raise

    def _initialize_manager(self, base, capture_to_file, resolution, pt_spp):
        factory = viewport_factory_class(base, viewport=self.sensor_viewport, capture_to_file=capture_to_file,
                                         validate_view=self.sensor_camera.validate_rendered_view)
        self.manager = factory({
            "project": {"root": str(self.output)}, "output": {"directory": "."},
            "camera": {"resolution": {"width": resolution[0], "height": resolution[1]}},
            "dataset": {"sensors": {}},
            "renderer": {"mode": "counterfactual", "pathtraced": {"samples_per_pixel": pt_spp}},
        })

    def begin_episode(self, *, episode: int, seed: int):
        self.storage.begin_episode(episode=episode, seed=seed, run_id=self.output.name)

    def end_episode(self, *, completed=True):
        self.storage.end_episode(completed=completed)

    def _guard(self):
        return frozen_capture(timeline=self.timeline, viewport=self.viewport,
                              settings=self.settings, snapshot=self.snapshot,
                              render_update=self.app.update)

    def capture(self, *, episode: int, seed: int, step: int, dt_s: float, true_state) -> dict:
        frame_id = self.next_frame_id
        record = {
            "schema_version": "group3-live-capture-v1", "frame_id": frame_id,
            "episode_id": episode, "seed": seed, "control_step": step,
            "sim_time_s": step * dt_s, "dt_s": dt_s, "state_source": "truth",
            "capture_backend": "independent_viewport_capture", "factory_sha256": FACTORY_SHA256,
            "camera_prim": self.camera_path, "scene": self.scene,
            "source_camera_prim": self.scene.get("inspection_camera_prim"),
            "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
            "flight_guides_in_rgb": False,
            "true_state": state_record(true_state), "coordinate_frame": "target",
            "units": "m-rad-s", "quaternion_order": "xyzw",
        }
        try:
            with self._guard() as physical, clean_sensor_view(self.viewport.stage):
                body = np.asarray(physical["pose"][0])
                truth = np.asarray(true_state.position_m).reshape(-1, 3)[0]
                if not np.allclose(body[:3], truth + np.asarray(self.scene["mission_origin_m"]), atol=1e-4, rtol=0):
                    raise RuntimeError("Capture truth and PhysX camera snapshot refer to different body positions")
                truth_q = np.asarray(true_state.quaternion_xyzw).reshape(-1, 4)[0]
                if not np.isclose(abs(np.dot(body[3:], truth_q)), 1.0, atol=1e-4):
                    raise RuntimeError("Capture truth and PhysX camera snapshot refer to different attitudes")
                record["camera_world_transform_gt"] = self.sensor_camera.sync(physical["pose"][0])
                record["camera_in_body_transform"] = [list(row) for row in self.sensor_camera.camera_in_body]
                record["body_world_pose_xyzw_gt"] = np.asarray(physical["pose"][0]).tolist()
                self.manager.initialize(self.camera_path)
                # Reuse the Factory renderer against one bounded staging directory.
                self.manager.output_dir = str(self.storage.prepare_frame())
                camera = self.sensor_camera.camera
                record["camera_calibration"] = {
                    "focal_length": camera.GetFocalLengthAttr().Get(),
                    "horizontal_aperture": camera.GetHorizontalApertureAttr().Get(),
                    "vertical_aperture": camera.GetVerticalApertureAttr().Get(),
                    "clipping_range": list(camera.GetClippingRangeAttr().Get()),
                    "usd_camera_convention": "-Z forward, +Y up",
                }
                # No generate_dataset, randomize, orchestrator.step or movie capture.
                try:
                    self.sensor_viewport.updates_enabled = True
                    self.manager._capture_counterfactual_pair(frame_id, self.camera_path)
                finally:
                    self.sensor_viewport.updates_enabled = False
            record["freeze_check"] = "passed"
            record = self.storage.commit_pair(
                record,
                realtime_rgb=Path(self.manager.output_dir) / f"rgb_rt_{frame_id:04d}.png",
                pathtraced_rgb=Path(self.manager.output_dir) / f"rgb_pt_{frame_id:04d}.png")
            with (self.output / "frames.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            self.next_frame_id += 1
            return record
        except Exception as exc:
            record.setdefault("freeze_check", "failed_or_incomplete")
            record.update(capture_status="failed", error=str(exc))
            (self.output / f"failed_{frame_id:04d}.json").write_text(
                json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
            raise

    def record_transition(self, frame: dict, *, action, telemetry: dict):
        """Link captured s_k to commanded a_k and the recorded true s_(k+1)."""
        with (self.output / "transitions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"frame_id": frame["frame_id"],
                                    "episode_id": frame["episode_id"],
                                    "control_step": frame["control_step"],
                                    "commanded_action": action,
                                    "next_telemetry": telemetry}, allow_nan=False) + "\n")

    def close(self):
        try:
            if self.sensor_widget is not None or self.sensor_camera is not None:
                with self._guard():
                    if self.sensor_widget is not None:
                        self.sensor_widget.destroy()
                        self.sensor_widget = None
                    if self.sensor_camera is not None:
                        self.sensor_camera.close()
                        self.sensor_camera = None
        finally:
            if self.storage is not None:
                self.storage.close()
