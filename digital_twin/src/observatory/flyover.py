"""Own continuous surface-camera motion independently of the physical-state service."""

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256
from .frames import look_rotation
from .surface_route import SurfaceRoute, prepare_route


def retain_preparation(terrain, future):
    """Retain running route work after its camera action is canceled or discarded."""
    active = [item for item in getattr(terrain, "route_preparation_futures", ()) if not item.done()]
    if future not in active:
        active.append(future)
    terrain.route_preparation_futures = active
    return future


class SurfaceFlyover:
    def __init__(self, runtime, body, longitude, latitude, heading, span, altitude, duration, selection=None):
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("flyover duration must be finite and positive")
        self.runtime = runtime
        self.route = SurfaceRoute(runtime.terrain.factory, body, longitude, latitude, heading, span, altitude)
        self.selection = selection or {"mode": "explicit coordinates"}
        self.id = uuid.uuid4().hex
        self.directory = runtime.root / "outputs/flyovers" / runtime.session / self.id
        self.future = asyncio.get_event_loop().create_future()
        self.cancel_event = threading.Event()
        self.started = time.perf_counter()
        self.duration = float(duration)
        self.phase = "approaching"
        self.motion_started = None
        self.last_progress = 0.0
        self.uploads = None
        self.uploaded = 0
        self.pending_upload = None
        self.prepared = None
        self.fraction = 0.0
        self.samples = []
        self.last_frame = runtime.view.frame_info.get("frame_number")
        self.last_frame_time = self.started
        runtime.focus = body
        self.approach = runtime.set_preset("surface", longitude=longitude, latitude=latitude, altitude_m=altitude).future
        eye, target, up = self.world_pose(0.0)
        runtime.transition.update(eye1=eye, target1=target, up0=runtime.rotation[:, 1].copy(), up1=up)
        horizontal = float(runtime.camera.GetHorizontalApertureAttr().Get())
        vertical = float(runtime.camera.GetVerticalApertureAttr().Get())
        focal = float(runtime.camera.GetFocalLengthAttr().Get())
        self.preparing = retain_preparation(
            runtime.terrain,
            runtime.terrain.pool.submit(
                prepare_route,
                self.route,
                runtime.view.resolution[0] * focal / horizontal,
                (horizontal / (2 * focal), vertical / (2 * focal)),
                self.directory / "preparation.json",
                self.cancel_event,
            ),
        )
        atomic_json(
            self.directory / "request.json",
            {
                "route": self.route.parameters,
                "selection": self.selection,
                "duration_s": duration,
                "start_et": runtime.snapshot["et"],
                "physical_branch": runtime.physics.branch,
                "camera_role": "free navigation; route speed is not spacecraft velocity",
                "physical_epoch_policy": "preserve current playback state",
            },
        )

    def world_pose(self, fraction):
        r = self.runtime
        pose = self.route.pose(fraction)
        i = r.ref.indices[self.route.body]
        center = r.snapshot["states"][i, :3]
        basis = r.snapshot["orientations"][self.route.body]
        return center + basis @ pose["eye"], center + basis @ pose["target"], basis @ pose["up"]

    def state(self):
        return {
            "id": self.id,
            "body": self.route.body,
            "phase": self.phase,
            "fraction": self.fraction,
            "elapsed_s": time.perf_counter() - self.started,
            "duration_s": self.duration,
            "uploaded_tiles": self.uploaded,
            "required_tiles": len(self.prepared["tiles"]) if self.prepared else None,
            "route": self.route.parameters,
            "selection": self.selection,
        }

    def release(self):
        self.runtime.terrain.route_release_started = time.perf_counter()
        self.runtime.terrain.last_plan = 0.0

    def cancel(self, reason):
        if self.future.done():
            return
        self.cancel_event.set()
        self.preparing.cancel()
        self.phase = "cancelled"
        self.future.cancel()
        self.release()
        atomic_json(self.directory / "result.json", {"status": "cancelled", "reason": reason, "state": self.state(), "samples": self.samples})
        self.runtime.activity.emit("flyover.cancelled", reason=reason, **self.state())

    def update(self, now):
        r = self.runtime
        if self.future.done():
            return
        try:
            if r.terrain.failure:
                raise RuntimeError(f"surface flyover terrain failed: {r.terrain.failure}")
            if now - self.last_progress >= knob("OBS_FLYOVER_PROGRESS_S", 1.0):
                self.last_progress = now
                state = self.state()
                path = self.directory / "preparation.json"
                if path.exists():
                    state["preparation"] = json.loads(path.read_text())
                r.activity.progress(self.future, **state)
                atomic_json(self.directory / "progress.json", state)
            if self.prepared is None and self.preparing.done():
                self.prepared = self.preparing.result()
                self.uploads = list(self.prepared["tiles"])
                r.terrain.route_tiles = {(self.route.body, tuple(row["tile"])) for row in self.uploads}
                r.terrain.route_body = self.route.body
                r.terrain.route_release_started = None
            if self.pending_upload is not None:
                if not self.pending_upload.done():
                    return
                self.pending_upload.result()
                self.pending_upload = None
            if self.uploads:
                self.phase = "loading terrain"
                while self.uploads and (self.route.body, tuple(self.uploads[0]["tile"])) in r.terrain.loaded:
                    self.uploads.pop(0)
                    self.uploaded += 1
                if self.uploads:
                    row = self.uploads[0]
                    key = tuple(row["tile"])
                    path = Path(row["path"])
                    if sha256(path) != row["sha256"]:
                        raise ValueError("prefetched terrain manifest changed")
                    self.pending_upload = r.terrain.queue_prepared(self.route.body, key, json.loads(path.read_text()))
                return
            if not self.approach.done():
                return
            self.approach.result()
            if self.prepared is None:
                self.phase = "preparing terrain"
                return
            desired = {(self.route.body, tuple(tile)) for tile in self.prepared["desired"]}
            r.terrain.route_desired = desired
            if not desired.issubset(r.terrain.visible):
                self.phase = "activating terrain"
                return
            frame = r.view.frame_info.get("frame_number")
            if frame != self.last_frame:
                self.last_frame = frame
                self.last_frame_time = now
            elif now - self.last_frame_time > knob("OBS_FLYOVER_RENDER_STALL_S", 30.0):
                raise RuntimeError("native viewport stopped rendering during surface flyover")
            if self.motion_started is None:
                self.motion_started = now
                r.activity.emit("flyover.motion.started", **self.state())
            self.phase = "flying"
            self.fraction = min(1.0, (now - self.motion_started) / self.duration)
            ease = self.fraction**2 * (3 - 2 * self.fraction)
            eye, target, up = self.world_pose(ease)
            r.eye = eye
            r.target = target
            r.rotation = look_rotation(eye, target, up)
            r.camera_owned = True
            pose = self.route.pose(ease)
            self.samples.append(
                {
                    "fraction": self.fraction,
                    "route_fraction": ease,
                    "et": r.snapshot["et"],
                    "eye_m": eye.tolist(),
                    "longitude_deg": pose["longitude_deg"],
                    "latitude_deg": pose["latitude_deg"],
                    "clearance_m": pose["clearance_m"],
                    "frame_number": frame,
                }
            )
            if self.fraction == 1:
                self.phase = "complete"
                result = {
                    "status": "completed",
                    "state": self.state(),
                    "samples": self.samples,
                    "terrain_manifest": str(Path(self.prepared["directory"]) / "manifest.json"),
                }
                atomic_json(self.directory / "result.json", result)
                self.release()
                self.future.set_result({"path": str(self.directory / "result.json"), "body": self.route.body})
                r.flyover = None
        except asyncio.CancelledError:
            self.cancel("surface approach was cancelled")
            r.flyover = None
        except Exception as exc:
            self.phase = "failed"
            self.cancel_event.set()
            self.preparing.cancel()
            r.cancel_transition()
            self.release()
            atomic_json(
                self.directory / "result.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "state": self.state(), "samples": self.samples}
            )
            self.future.set_exception(exc)
            r.flyover = None
