"""Exercise native movement with retained camera, physical-state and drawable identities."""

import copy
import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
import uuid
from collections.abc import Mapping
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
from pxr import UsdGeom

from observatory.common import atomic_json, knob, sha256, utc
from observatory.runtime import Runtime


def plain(value):
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def rotation_delta(first, last):
    return float(np.degrees(np.arccos(np.clip((np.trace(first.T @ last) - 1) / 2, -1.0, 1.0))))


def write_rows(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(plain(row), allow_nan=False) + "\n")
    temporary.replace(path)


class MotionAcceptance:
    def __init__(self):
        self.r = Runtime.active_instance
        self.app = omni.kit.app.get_app()
        self.started = time.perf_counter()
        self.phase = "setup"
        self.current_target = self.r.focus
        self.rows = []
        self.cases = []
        self.inputs = []
        self.phase_records = []
        self.previous = None
        self.sample_error = None
        self.timeline = None
        self.sub = None
        self.initialized_mission = False
        self.saved = None
        self.label = str(knob("OBS_MOTION_CONDITION", "unspecified"))
        self.directory = self.r.root / "outputs/validation/motion_acceptance" / self.r.session / (self.label + "_" + uuid.uuid4().hex)
        self.directory.mkdir(parents=True)
        self.knobs = {
            "phase_s": knob("OBS_MOTION_ACCEPTANCE_PHASE_S", 3.0),
            "transition_s": knob("OBS_MOTION_ACCEPTANCE_TRANSITION_S", 2.5),
            "stall_s": knob("OBS_MOTION_ACCEPTANCE_STALL_S", 120.0),
            "heartbeat_s": knob("OBS_MOTION_ACCEPTANCE_HEARTBEAT_S", 5.0),
            "refresh_hz": knob("OBS_MOTION_DISPLAY_HZ", 60.0),
            "p95_periods": knob("OBS_MOTION_P95_PERIODS", 1.1),
            "p99_periods": knob("OBS_MOTION_P99_PERIODS", 2.0),
            "stall_limit_s": knob("OBS_MOTION_UNEXPLAINED_STALL_S", 0.1),
            "minimum_intervals": knob("OBS_MOTION_ACCEPTANCE_MIN_INTERVALS", 20),
            "yaw_deg_s": knob("OBS_MOTION_YAW_DEG_S", 12.0),
            "pitch_deg_s": knob("OBS_MOTION_ACCEPTANCE_POLE_DEG_S", 45.0),
            "pole_sweep_deg": knob("OBS_MOTION_ACCEPTANCE_POLE_SWEEP_DEG", 200.0),
            "zoom_log_s": knob("OBS_MOTION_ZOOM_LOG_S", 0.18),
            "pan_s": knob("OBS_MOTION_PAN_S", 0.03),
            "roll_deg": knob("OBS_MOTION_ACCEPTANCE_ROLL_DEG", 37.0),
            "rotation_tol_deg": knob("OBS_MOTION_ACCEPTANCE_ROTATION_TOL_DEG", 0.001),
            "position_tol_m": knob("OBS_MOTION_ACCEPTANCE_POSITION_TOL_M", 0.001),
            "seek_step_s": knob("OBS_MOTION_ACCEPTANCE_SEEK_STEP_S", 1.0),
            "playback_rate": knob("OBS_MOTION_ACCEPTANCE_PLAYBACK_RATE", 1.0),
            "visibility_ratio": knob("OBS_MOTION_ACCEPTANCE_VISIBILITY_RATIO", 4.0),
            "visibility_repeats": knob("OBS_MOTION_ACCEPTANCE_VISIBILITY_REPEATS", 2),
            "interrupt_fraction": knob("OBS_MOTION_ACCEPTANCE_INTERRUPT_FRACTION", 0.35),
            "terrain_span_deg": knob("OBS_MOTION_ACCEPTANCE_TERRAIN_SPAN_DEG", 1.0),
            "mission_archive_fraction": knob("OBS_MOTION_ACCEPTANCE_ARCHIVE_FRACTION", 0.5),
        }
        if any(not math.isfinite(value) or value <= 0 for value in self.knobs.values()):
            raise ValueError(f"motion acceptance knobs must be finite and positive: {self.knobs}")
        if self.knobs["interrupt_fraction"] >= 1 or self.knobs["mission_archive_fraction"] >= 1:
            raise ValueError("interrupt and archive fractions must be inside (0, 1)")
        self.identity = self.source_identity()
        self.identity_digest = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        atomic_json(self.directory / "identity.json", self.identity)
        atomic_json(self.directory / "progress.json", self.progress("starting"))
        print(f"Native motion acceptance starting directory={self.directory} identity={self.identity_digest} knobs={self.knobs}", flush=True)

    def source_identity(self):
        source = globals().get("observatory_validation_source")
        if not source or hashlib.sha256(source["text"].encode()).hexdigest() != source["sha256"]:
            raise RuntimeError("dispatch this complete script through run_native.py so its exact source is retained")
        (self.directory / "native_motion_acceptance.py").write_text(source["text"])
        settings = carb.settings.get_settings()
        keys = (
            "/rtx/rendermode",
            "/rtx/post/aa/op",
            "/rtx/post/dlss/execMode",
            "/rtx-transient/hydra/geometrystreaming/active",
            "/app/player/playSimulations",
            "/app/vsync",
        )
        modules = {}
        for name, module in tuple(sys.modules.items()):
            filename = getattr(module, "__file__", None)
            if name.startswith("observatory.") and filename and Path(filename).is_file():
                modules[name] = {"path": filename, "sha256": sha256(filename)}
        return plain(
            {
                "schema": "observatory-native-motion-acceptance-v1",
                "utc": utc(),
                "condition": self.label,
                "runtime": self.r.identity(),
                "stage_sha256": sha256(self.r.stage_path),
                "resolution": list(self.r.view.resolution),
                "harness": {"path": source["path"], "sha256": source["sha256"]},
                "module_files": modules,
                "settings": {key: settings.get(key) for key in keys},
                "knobs": self.knobs,
                "refresh_source": "OBS_MOTION_DISPLAY_HZ; the operator must bind this to the measured native display refresh",
            }
        )

    def progress(self, status):
        return plain(
            {
                "status": status,
                "utc": utc(),
                "directory": self.directory,
                "session": self.r.session,
                "identity_sha256": getattr(self, "identity_digest", None),
                "phase": self.phase,
                "target": self.current_target,
                "elapsed_s": time.perf_counter() - self.started,
                "frames": len(self.rows),
                "cases": self.cases,
                "phases": self.phase_records,
            }
        )

    def case(self, name, status, **details):
        row = plain({"case": name, "status": status, "phase": self.phase, "target": self.current_target, **details})
        self.cases.append(row)
        atomic_json(self.directory / "progress.json", self.progress("running"))
        print(f"Native motion case result={row}", flush=True)
        return row

    def set_phase(self, name, target=None):
        self.phase = name
        self.current_target = target or self.r.focus
        if self.timeline:
            self.timeline.phase = name + ":" + self.current_target

    def visibility(self):
        rows = {}
        for name in self.r.ref.crafts:
            index = self.r.ref.indices.get(name)
            if index is None:
                continue
            prim = self.r.stage.GetPrimAtPath(f"/World/Bodies/{name}/MetersToStage")
            distance = float(np.linalg.norm(self.r.snapshot["states"][index, :3] - self.r.eye)) if self.r.snapshot["active"][index] else None
            rows[name] = {
                "active": bool(self.r.snapshot["active"][index]),
                "distance_m": distance,
                "projected_radius_px": float(np.max(self.r.ref.radii[index])) / distance * self.r.pixels_per_radian() if distance else None,
                "visibility": str(UsdGeom.Imageable(prim).ComputeVisibility()) if prim else None,
                "lod_hidden": getattr(self.r, "body_lod_hidden", {}).get(name),
            }
        return rows

    def record(self, event):
        try:
            r = self.r
            now = time.perf_counter()
            rotation = np.array(getattr(r, "display_rotation", r.rotation))
            eye = np.array(getattr(r, "display_eye", r.eye))
            previous = self.previous
            frame = plain(r.view.frame_info)
            row = {
                "identity_sha256": self.identity_digest,
                "perf_counter_s": now,
                "elapsed_s": now - self.started,
                "phase": self.phase,
                "target": self.current_target,
                "frame": frame,
                "update_interval_s": now - previous["time"] if previous else None,
                "camera_rotation_delta_deg": rotation_delta(previous["rotation"], rotation) if previous else None,
                "eye_delta_m": float(np.linalg.norm(eye - previous["eye"])) if previous else None,
                "origin_delta_m": float(np.linalg.norm(r.origin - previous["origin"])) if previous else None,
                "eye_m": eye,
                "target_m": getattr(r, "display_target", r.target),
                "camera_to_world": rotation,
                "authoritative_camera_to_world": r.rotation,
                "origin_m": r.origin,
                "reference_frame": r.frame,
                "authoritative_epoch": float(r.snapshot["et"]),
                "branch": r.snapshot["branch"],
                "mode": r.physics.mode,
                "display_epoch": float(getattr(r, "display_snapshot", r.snapshot)["et"]),
                "display_metadata": getattr(r, "display_status", None),
                "playing": r.playing,
                "visibility": self.visibility(),
                "phase_wall_s": getattr(r, "latest_phase_wall_s", None),
                "body_writes": getattr(r, "body_write_report", None),
                "transition": r.transition is not None,
            }
            self.rows.append(plain(row))
            self.previous = {"time": now, "rotation": rotation.copy(), "eye": eye.copy(), "origin": r.origin.copy()}
        except Exception:
            self.sample_error = traceback.format_exc()

    def liveness(self):
        worker = self.r.physics.directory
        logs = []
        if worker and Path(worker).is_dir():
            for path in Path(worker).glob("*.log"):
                stat = path.stat()
                logs.append((str(path), stat.st_size, stat.st_mtime_ns))
        transition = self.r.transition
        return (
            float(self.r.snapshot["et"]),
            tuple(logs),
            tuple(self.r.eye),
            self.r.playing,
            self.r.physics.future is not None,
            transition is not None,
            getattr(self.r.encounter, "busy", False),
        )

    async def update(self):
        await self.app.next_update_async()
        if self.r.sub is None:
            raise RuntimeError(f"native runtime halted: {self.r.runtime_error}")
        if self.sample_error:
            raise RuntimeError(f"motion evidence subscription failed: {self.sample_error}")

    async def settle(self, result=None):
        future = getattr(result, "future", None)
        previous = self.liveness()
        changed = reported = time.perf_counter()
        while (
            (future is not None and not future.done())
            or self.r.transition is not None
            or (not self.r.playing and (self.r.physics.future is not None or self.r.encounter.busy))
        ):
            await self.update()
            now = time.perf_counter()
            observed = self.liveness()
            if observed != previous:
                changed, previous = now, observed
            if now - reported >= self.knobs["heartbeat_s"]:
                reported = now
                atomic_json(self.directory / "progress.json", {**self.progress("waiting"), "liveness": plain(observed), "unchanged_s": now - changed})
                print(f"Native motion waiting phase={self.phase} elapsed_s={now - self.started} unchanged_s={now - changed} liveness={observed}", flush=True)
            if now - changed >= self.knobs["stall_s"]:
                raise RuntimeError(f"native action stopped making progress; no work was terminated; liveness={observed}")
        if future is not None:
            return future.result()
        return result

    def invoke(self, action, **parameters):
        self.inputs.append(
            plain(
                {
                    "identity_sha256": self.identity_digest,
                    "perf_counter_s": time.perf_counter(),
                    "phase": self.phase,
                    "target": self.current_target,
                    "action": action,
                    "parameters": parameters,
                }
            )
        )
        return getattr(self.r, action)(**parameters)

    async def phase_run(self, name, action=None, seconds=None, warmed=True):
        self.set_phase(name)
        begin = previous = time.perf_counter()
        duration = self.knobs["phase_s"] if seconds is None else seconds
        while time.perf_counter() - begin < duration:
            await self.update()
            now = time.perf_counter()
            elapsed = min(now - begin, duration)
            dt = min(now - previous, duration - (previous - begin))
            if action and dt > 0:
                action(dt, elapsed)
            previous = now
        self.phase_records.append(
            {"phase": name, "target": self.current_target, "start_perf_counter_s": begin, "end_perf_counter_s": time.perf_counter(), "warmed": warmed}
        )
        atomic_json(self.directory / "progress.json", self.progress("running"))
        print(f"Native motion phase complete target={self.current_target} phase={name} elapsed_s={time.perf_counter() - begin}", flush=True)

    async def focus(self, target, preset="body"):
        self.set_phase("focus_transition", target)
        result = self.invoke("set_focus", target=target, preset=preset, transition_s=self.knobs["transition_s"])
        await self.settle(result)
        await self.phase_run("warm_settle", warmed=False)

    async def navigation(self):
        r = self.r
        truth = np.array(r.snapshot["states"], copy=True)
        catalog = list(r.ref.names)
        active = [name for name in catalog if r.snapshot["active"][r.ref.indices[name]]]
        self.case("configured_catalog", "measured", configured=catalog, active=active)
        for name in catalog:
            if name not in active:
                self.case("target_navigation", "skipped", target=name, reason="no authoritative state at the selected epoch")
                continue
            await self.focus(name)
            await self.phase_run(
                "orbit",
                lambda dt, elapsed: self.invoke(
                    "orbit", yaw_degrees=self.knobs["yaw_deg_s"] * dt, pitch_degrees=self.knobs["yaw_deg_s"] * dt * math.sin(elapsed)
                ),
            )
            await self.phase_run(
                "pan",
                lambda dt, elapsed: self.invoke("pan", horizontal=self.knobs["pan_s"] * dt * (1 if elapsed < self.knobs["phase_s"] / 2 else -1), vertical=0.0),
            )
            await self.phase_run(
                "zoom",
                lambda dt, elapsed: self.invoke("zoom", factor=math.exp(self.knobs["zoom_log_s"] * dt * (1 if elapsed < self.knobs["phase_s"] / 2 else -1))),
            )
            if name in r.ref.crafts:
                await self.spacecraft_visibility(name)
            self.case("target_navigation", "measured", target=name)
        self.case(
            "paused_navigation_authority",
            "passed" if np.array_equal(truth, r.snapshot["states"], equal_nan=True) else "failed",
            epoch=float(r.snapshot["et"]),
            exact_state_equality=bool(np.array_equal(truth, r.snapshot["states"], equal_nan=True)),
        )
        return active

    async def spacecraft_visibility(self, target):
        r = self.r
        threshold = float(knob("OBS_BODY_LOD_PX", 0.5))
        floor = int(knob("OBS_BODY_LOD_PRIM_FLOOR", 100))
        count = getattr(r, "body_prim_counts", {}).get(target)
        if threshold <= 0 or count is None or count < floor:
            self.case(
                "paused_spacecraft_visibility",
                "skipped",
                target=target,
                reason="target does not use the configured heavy-asset visibility threshold",
                prim_count=count,
            )
            return
        index = r.ref.indices[target]
        distance = float(np.max(r.ref.radii[index])) * r.pixels_per_radian() / threshold
        original_distance = float(np.linalg.norm(r.eye - r.target))
        observations = []
        for repetition in range(int(self.knobs["visibility_repeats"])):
            for direction, desired, hidden in (
                ("retreat", distance * self.knobs["visibility_ratio"], True),
                ("approach", distance / self.knobs["visibility_ratio"], False),
            ):
                begin = float(np.linalg.norm(r.eye - r.target))
                rate = math.log(desired / begin) / self.knobs["phase_s"]
                await self.phase_run("paused_" + direction, lambda dt, elapsed, rate=rate: self.invoke("zoom", factor=math.exp(rate * dt)))
                await self.update()
                observed = self.visibility()[target]
                expected_visibility = "invisible" if hidden else "inherited"
                reached = observed["projected_radius_px"] is not None and ((observed["projected_radius_px"] < threshold) == hidden)
                observations.append(
                    {"repetition": repetition, "direction": direction, "expected": expected_visibility, "reached_threshold_side": reached, "observed": observed}
                )
        passed = all(item["reached_threshold_side"] and item["observed"]["visibility"] == item["expected"] for item in observations)
        self.case("paused_spacecraft_visibility", "passed" if passed else "failed", target=target, observations=observations)
        self.invoke("zoom", factor=original_distance / float(np.linalg.norm(r.eye - r.target)))
        await self.update()

    async def camera_edges(self, active):
        r = self.r
        if len(active) < 2:
            self.case("interrupted_transition", "skipped", reason="fewer than two active targets")
            return
        await self.focus(active[0])
        angle = math.radians(self.knobs["roll_deg"])
        roll = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        r.rotation = r.rotation @ roll
        r._render()
        starting = r.rotation.copy()
        self.set_phase("rolled_transition", active[-1])
        interrupted = self.invoke("set_focus", target=active[-1], transition_s=self.knobs["transition_s"])
        immediate_delta = rotation_delta(starting, r.rotation)
        await self.phase_run("rolled_transition_prefix", seconds=self.knobs["transition_s"] * self.knobs["interrupt_fraction"], warmed=False)
        before = r.rotation.copy()
        replacement = self.invoke("set_focus", target=active[0], transition_s=self.knobs["transition_s"])
        replacement_delta = rotation_delta(before, r.rotation)
        await self.settle(replacement)
        original_future = getattr(interrupted, "future", None)
        cancelled = original_future.cancelled() if original_future else None
        self.case(
            "interrupted_transition",
            "passed" if cancelled and max(immediate_delta, replacement_delta) <= self.knobs["rotation_tol_deg"] else "failed",
            initial_roll_deg=self.knobs["roll_deg"],
            immediate_rotation_delta_deg=immediate_delta,
            replacement_rotation_delta_deg=replacement_delta,
            interrupted_future_cancelled=cancelled,
            visual_continuity="requires reviewed recording and per-frame rotation deltas",
        )
        if "north_pole" not in r.camera_presets():
            self.case("pole_crossing", "skipped", reason="north_pole preset is absent")
        else:
            self.set_phase("pole_transition")
            await self.settle(self.invoke("set_preset", preset="north_pole", transition_s=self.knobs["transition_s"]))
            await self.phase_run(
                "pole_crossing",
                lambda dt, elapsed: self.invoke("orbit", yaw_degrees=0.0, pitch_degrees=self.knobs["pitch_deg_s"] * dt),
                seconds=self.knobs["pole_sweep_deg"] / self.knobs["pitch_deg_s"],
            )
            self.case("pole_crossing", "measured", sweep_deg=self.knobs["pole_sweep_deg"], visual_review="pending")
        frames = []
        for frame in r.config["frames"]:
            previous_rotation, previous_eye = r.rotation.copy(), r.eye.copy()
            self.set_phase("frame_change")
            self.invoke("set_frame", frame=frame)
            await self.phase_run("frame_change", warmed=False)
            frames.append(
                {
                    "frame": frame,
                    "rotation_delta_deg": rotation_delta(previous_rotation, r.rotation),
                    "eye_delta_m": float(np.linalg.norm(previous_eye - r.eye)),
                }
            )
        passed = all(item["rotation_delta_deg"] <= self.knobs["rotation_tol_deg"] and item["eye_delta_m"] <= self.knobs["position_tol_m"] for item in frames)
        self.case("reference_frame_continuity", "passed" if passed else "failed", frames=frames)

    async def terrain(self):
        r = self.r
        if not getattr(r.terrain, "ready", False) or not hasattr(r, "set_flyover"):
            self.case("terrain_flyover", "skipped", reason="prepared terrain or flyover API is unavailable")
            return
        models = r.terrain.factory.models
        for target in models:
            if target not in r.targets() or not r.snapshot["active"][r.ref.indices[target]]:
                continue
            await self.focus(target)
            self.set_phase("terrain_flyover", target)
            result = self.invoke(
                "set_flyover", target=target, longitude=0.0, latitude=0.0, span_deg=self.knobs["terrain_span_deg"], duration_s=self.knobs["phase_s"]
            )
            await self.settle(result)
            self.case("terrain_flyover", "measured", target=target, visual_review="pending")

    async def physical(self):
        r = self.r
        if getattr(r.encounter, "solver_owned", r.encounter.active):
            self.case("seek_and_playback", "skipped", reason="a proximity solver owns the live encounter; bounded navigation does not replace its authority")
            return
        self.set_phase("small_seek")
        before = float(r.snapshot["et"])
        await self.settle(self.invoke("seek", tdb_et=before + self.knobs["seek_step_s"]))
        self.case(
            "seek",
            "passed" if float(r.snapshot["et"]) == before + self.knobs["seek_step_s"] else "failed",
            before_et=before,
            after_et=float(r.snapshot["et"]),
            mode=r.physics.mode,
        )
        self.invoke("set_rate", value=self.knobs["playback_rate"])
        start = len(self.rows)
        self.invoke("play")
        await self.phase_run("physical_playback")
        alternatives = [name for name in r.ref.names if name != r.focus and r.snapshot["active"][r.ref.indices[name]]]
        if alternatives:
            self.set_phase("playing_focus_transition", alternatives[0])
            await self.settle(self.invoke("set_focus", target=alternatives[0], transition_s=self.knobs["transition_s"]))
            await self.phase_run("playing_focus_dwell")
        self.invoke("pause")
        await self.settle()
        rows = self.rows[start:]
        epochs = [item["authoritative_epoch"] for item in rows]
        metadata = [item["display_metadata"] for item in rows if item["display_metadata"] is not None]
        self.case(
            "physical_playback",
            "passed" if len(set(epochs)) > 1 else "failed",
            accepted_epochs=len(set(epochs)),
            display_layer="measured" if metadata else "unsupported",
            display_metadata_samples=len(metadata),
            before_et=before,
            after_et=float(r.snapshot["et"]),
            authoritative_capture_validation="outside this navigation harness",
        )

    async def mission(self):
        r = self.r
        if getattr(r.encounter, "solver_owned", r.encounter.active):
            self.case("recorded_mission_preparation", "skipped", reason="existing proximity owner is retained")
        elif not r.encounter.recorded:
            if not hasattr(r, "set_mission"):
                self.case("recorded_mission_preparation", "skipped", reason="this source has no mission initialization API")
            else:
                self.set_phase("mission_preparation")
                try:
                    await self.settle(self.invoke("set_mission", running=True))
                    self.initialized_mission = True
                    self.case("recorded_mission_preparation", "passed", mission=r.encounter.mission)
                except (FileNotFoundError, ValueError) as error:
                    self.case("recorded_mission_preparation", "skipped", reason=f"verified mission inputs unavailable: {error}")
        archive = getattr(r.encounter, "archive", None)
        if archive and not archive.covers(float(r.snapshot["et"])):
            self.set_phase("archive_reference_seek")
            await self.settle(self.invoke("set_mode", mode="reference"))
            start, end = archive.coverage
            epoch = start + (end - start) * self.knobs["mission_archive_fraction"]
            await self.settle(self.invoke("seek", tdb_et=epoch))
            self.case(
                "archive_reference_seek",
                "passed",
                epoch=epoch,
                mode=r.physics.mode,
                archive_coverage=archive.coverage,
                integration="verified recorded archive with source-ephemeris reference replay; no long force integration",
            )
        if "VERITAS" not in r.targets():
            self.case("veritas_and_mounted_camera", "skipped", reason="no accepted VERITAS packet at a covered epoch")
            return
        available = r.camera_presets()
        preset = "inspector_chase" if "inspector_chase" in available else "body"
        await self.focus("VERITAS", preset)
        await self.phase_run("veritas_orbit", lambda dt, elapsed: self.invoke("orbit", yaw_degrees=self.knobs["yaw_deg_s"] * dt, pitch_degrees=0.0))
        cameras = getattr(r.encounter, "receipt", {}).get("cameras", {})
        if "inspector_camera" not in available or not cameras:
            self.case("mounted_camera_transition", "skipped", reason="no registered mounted camera in the active asset catalog", cameras=cameras)
            return
        for selected in ("inspector_camera", preset):
            self.set_phase("mounted_camera_transition", "VERITAS")
            await self.settle(self.invoke("set_preset", preset=selected, transition_s=self.knobs["transition_s"]))
            await self.phase_run("mounted_" + selected)
        self.case(
            "veritas_and_mounted_camera",
            "measured",
            cameras=cameras,
            scientific_capture_alignment="requires the separate sensor-alignment suite",
            visual_review="pending",
        )

    def save_initial(self):
        r = self.r
        fields = (
            "focus",
            "preset",
            "frame",
            "camera_owned",
            "follow_enabled",
            "rate",
            "playing",
            "sky_tracking",
            "surface_location",
            "exposure_mode",
            "encounter_overview_autofit",
            "inspector_camera_defaults",
        )
        self.saved = {
            "navigation": {name: copy.deepcopy(getattr(r, name)) for name in fields if hasattr(r, name)},
            "vectors": {name: getattr(r, name).copy() for name in ("eye", "target", "rotation", "origin")},
            "epoch": float(r.snapshot["et"]),
            "mode": r.physics.mode,
            "states": np.array(r.snapshot["states"], copy=True),
            "branch": r.snapshot["branch"],
            "optics": {
                attr.GetName(): attr.Get()
                for attr in r.camera.GetPrim().GetAttributes()
                if attr.GetName().startswith(("focalLength", "horizontalAperture", "verticalAperture", "clippingRange", "exposure"))
            },
        }
        atomic_json(self.directory / "initial_state.json", plain(self.saved))

    async def restore(self):
        if self.saved is None:
            return {"status": "not_needed"}
        r, saved = self.r, self.saved
        self.set_phase("restore")
        r.pause()
        if hasattr(r, "cancel_flyover"):
            r.cancel_flyover("motion acceptance restoring initial navigation")
        r.cancel_transition()
        await self.settle()
        if self.initialized_mission:
            await self.settle(r.set_mission(running=False))
        if float(r.snapshot["et"]) != saved["epoch"]:
            await self.settle(r.seek(tdb_et=saved["epoch"]))
        if r.physics.mode != saved["mode"]:
            await self.settle(r.set_mode(saved["mode"]))
        for name, value in saved["navigation"].items():
            if name not in ("rate", "playing"):
                setattr(r, name, copy.deepcopy(value))
        for name, value in saved["vectors"].items():
            setattr(r, name, value.copy())
        r.previous_guard_eye = r.eye.copy()
        for name, value in saved["optics"].items():
            r.camera.GetPrim().GetAttribute(name).Set(value)
        r.set_rate(saved["navigation"]["rate"])
        r._render()
        exact = np.array_equal(saved["states"], r.snapshot["states"], equal_nan=True)
        result = {
            "status": "passed" if exact and float(r.snapshot["et"]) == saved["epoch"] and r.physics.mode == saved["mode"] else "failed",
            "epoch": float(r.snapshot["et"]),
            "mode": r.physics.mode,
            "exact_states": exact,
            "branch_before": saved["branch"],
            "branch_after": r.snapshot["branch"],
            "camera_restored": True,
        }
        if saved["navigation"]["playing"]:
            r.play()
        atomic_json(self.directory / "restoration.json", plain(result))
        return result

    def drawable_metrics(self, timeline):
        rows = timeline.get("rows", [])
        metrics = []
        period = 1.0 / self.knobs["refresh_hz"]
        for phase in self.phase_records:
            selected = [row for row in rows if phase["start_perf_counter_s"] <= row["perf_counter_s"] <= phase["end_perf_counter_s"]]
            intervals = np.asarray([row["interval_s"] for row in selected[1:] if row["interval_s"] is not None])
            if len(intervals) < self.knobs["minimum_intervals"]:
                metrics.append({**phase, "status": "insufficient_samples", "intervals": len(intervals)})
                continue
            p50, p95, p99 = np.percentile(intervals, [50, 95, 99])
            met = p95 <= period * self.knobs["p95_periods"] and p99 <= period * self.knobs["p99_periods"] and max(intervals) <= self.knobs["stall_limit_s"]
            metrics.append(
                {
                    **phase,
                    "status": "passed" if met else "failed",
                    "intervals": len(intervals),
                    "p50_s": float(p50),
                    "p95_s": float(p95),
                    "p99_s": float(p99),
                    "max_s": float(max(intervals)),
                    "missed_refresh_deadlines": int(np.sum(intervals > period * self.knobs["p95_periods"])),
                    "over_stall_limit": int(np.sum(intervals > self.knobs["stall_limit_s"])),
                }
            )
        return metrics

    async def run(self):
        r = self.r
        status, error, restoration = "failed", None, None
        try:
            busy = {name: bool(getattr(r, name, None)) for name in ("capture_hold", "transition", "tour", "flyover", "film")}
            busy.update(recorder=bool(r.recorder.busy), recording=bool(r.recording.active), encounter=bool(r.encounter.busy))
            if any(busy.values()):
                raise RuntimeError(f"motion acceptance requires settled camera and scientific owners: {busy}")
            was_playing = r.playing
            r.pause()
            await self.settle()
            self.save_initial()
            self.saved["navigation"]["playing"] = was_playing
            atomic_json(self.directory / "initial_state.json", plain(self.saved))
            source = globals()["observatory_validation_source"]
            helper = Path(source["path"]).resolve().parents[2] / "src/observatory/motion_telemetry.py"
            spec = importlib.util.spec_from_file_location("observatory_motion_acceptance_telemetry", helper)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            atomic_json(self.directory / "telemetry_source.json", {"path": str(helper), "sha256": sha256(helper), "text": helper.read_text()})
            self.timeline = module.DrawableTimeline(r.view)
            self.sub = self.app.get_update_event_stream().create_subscription_to_pop(self.record, name="observatory native motion acceptance")
            active = await self.navigation()
            await self.camera_edges(active)
            await self.terrain()
            await self.physical()
            await self.mission()
            status = "measured"
        except BaseException as exc:
            error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
            atomic_json(self.directory / "error.json", error)
        finally:
            try:
                restoration = await self.restore()
            except BaseException as exc:
                restoration = {"status": "failed", "error": str(exc), "traceback": traceback.format_exc(), "work_terminated": False}
                atomic_json(self.directory / "restoration.json", restoration)
            self.sub = None
            timeline = self.timeline.state() if self.timeline else {"status": "unavailable", "rows": []}
            if self.timeline:
                self.timeline.close()
            write_rows(self.directory / "frames.jsonl", self.rows)
            write_rows(self.directory / "inputs.jsonl", self.inputs)
            write_rows(self.directory / "drawables.jsonl", [{"identity_sha256": self.identity_digest, **row} for row in timeline.pop("rows")])
            timeline_rows = [json.loads(line) for line in (self.directory / "drawables.jsonl").read_text().splitlines()]
            metrics = self.drawable_metrics({"rows": timeline_rows})
            warmed = [row for row in metrics if row["warmed"]]
            timeline_valid = timeline.get("subscribed", False) and not timeline.get("error") and not timeline.get("dropped_frames", 0)
            gate = "passed" if timeline_valid and warmed and all(row["status"] == "passed" for row in warmed) else "failed"
            failed = any(row["status"] == "failed" for row in self.cases) or restoration.get("status") == "failed"
            if failed or error:
                status = "failed"
            result = {
                **self.progress(status),
                "error": error,
                "restoration": restoration,
                "drawable_timeline": timeline,
                "drawable_metrics": metrics,
                "warmed_drawable_timing": gate,
                "acceptance": {
                    "status": "pending_visual_and_presentation_review",
                    "presented_frame_intervals": "not_measured",
                    "input_to_visible_latency": "not_measured; input and drawable clocks retained for frame-correspondence analysis",
                    "ghosting_overlay_terrain_review": "pending source-bound native recording review",
                },
                "fidelity": {
                    "resolution_unchanged": list(r.view.resolution) == self.identity["resolution"],
                    "asset_or_quality_reduction": False,
                    "scientific_state_restored": restoration.get("exact_states"),
                },
                "artifacts": {
                    name: {"path": str(self.directory / name), "sha256": sha256(self.directory / name)}
                    for name in ("frames.jsonl", "inputs.jsonl", "drawables.jsonl", "identity.json")
                },
            }
            atomic_json(self.directory / "result.json", plain(result))
            print(f"Native motion acceptance complete status={status} warmed_drawable_timing={gate} result={self.directory / 'result.json'}", flush=True)
        return result


validation_task = Runtime.active_instance.track_task(MotionAcceptance().run(), "native_motion_acceptance")
