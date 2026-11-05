"""Native viewport, physical-state presentation and instrumented observatory actions."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
import uuid
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
import omni.ui as ui
import omni.usd
from omni.kit.viewport.utility import get_active_viewport, get_active_viewport_window
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

from .calendar_time import coordinate, day_epoch
from .camera_continuity import CameraOrientation, inverse_follow_pose
from .common import ActionRefused, Activity, PendingAction, atomic_json, knob, sha256, solver_owned, utc
from .display_pose import DisplayPoseBuffer
from .ephemeris import Reference
from .frames import camera_arc, ease_curve, frame_transform, look_rotation, rotation_quaternion, unit
from .kinematics import relative_state
from .lagrange import l2_fraction, l2_state
from .layout import scenario_path
from .physics_service import ProcessPropagator
from .presentation import VERITAS_TRANSFER_DISCLOSURE
from .provider_runtime import NativePhysics, immutable, serializable
from .readiness import startup_readiness_reason


def quat(matrix):
    w, x, y, z = rotation_quaternion(matrix)
    return Gf.Quatd(w, Gf.Vec3d(x, y, z))


def camera_matrix(rotation, position):
    m = np.eye(4)
    m[:3, :3] = rotation.T
    m[3, :3] = position
    return Gf.Matrix4d(*m.ravel().tolist())


def set_changed(attribute, value):
    if attribute.Get() != value:
        attribute.Set(value)


# RTX post antialiasing operator setting; 1 is plain temporal antialiasing, the mode held across an origin anchor jump
AA_SETTING = "/rtx/post/aa/op"
GEOMETRY_STREAMING_SETTING = "/rtx-transient/hydra/geometrystreaming/active"
GEOMETRY_SYNC_LOADS_SETTING = "/rtx/hydra/geometrySyncLoads"
PLAY_SIMULATIONS_SETTING = "/app/player/playSimulations"
# the renderer registers these once it initializes, which a cold shader cache delays past the stage opening
PHOTOMETRIC_SETTINGS = ("/rtx/pathtracing/radianceBias", "/rtx/pathtracing/optixDenoiser/enabled", "/rtx/post/tonemap/fNumber", "/rtx/post/tonemap/cameraShutter", "/rtx/post/tonemap/exposureTime")
TEMPORAL_AA = 1
EASE_CURVES = ("smoothstep", "rolling")


# Framing targets are camera destinations that are not bodies: each rides on an anchor body between snapshots and frames a region the ephemeris defines (D-293).
FRAMING_TARGETS = {
    "L2": {"anchor": "Earth", "bodies": ("JWST", "Roman")},
    "EarthTelescopes": {"anchor": "Earth", "bodies": ("Earth", "JWST", "Roman")},
}


class Runtime:
    # a film is absent until one is dispatched and the mission event table until the recorded mission starts; the class defaults keep every code path honest on partially built runtimes
    film = None
    mission = None
    last_ui_refresh = -np.inf

    def __init__(self, root):
        self.root = Path(root)
        self.config = json.loads((self.root / "outputs/config.json").read_text())
        self.activity = Activity(root)
        self.snapshot_applied = {}
        self.ref = Reference(root, self.config)
        from .design_paths import DesignPaths

        self.design_paths = DesignPaths(root)
        self.stage = omni.usd.get_context().get_stage()
        self.stage_path = self.stage.GetRootLayer().identifier
        self.units = UsdGeom.GetStageMetersPerUnit(self.stage)
        self.session = os.environ.get("OBS_SESSION_ID", uuid.uuid4().hex)
        from .solar import configure_solar_light_visibility

        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            solar_visibility = configure_solar_light_visibility(self.stage)
        self.activity.emit("solar.primary_visibility.configured", **solar_visibility)
        self.readiness = "waiting for requested physical epoch and rendered frame"
        self.first_frame = {}
        self.et = self.ref.epoch(self.config["epoch_utc"])
        seed_utc = knob("OBS_DYNAMICS_SEED_UTC", self.config["epoch_utc"])
        seed_et = self.ref.epoch(seed_utc)
        if seed_et > self.et:
            raise ValueError("dynamics branch initialization must not follow the requested startup epoch")
        self.provider_transition = None
        self.physics = NativePhysics.create(
            self.ref.names,
            self.ref.epoch,
            self.builtin_provider_identity(),
            lambda: ProcessPropagator(self.ref, root, self.activity),
            self.provider_provenance(),
            self.activity.emit,
        )
        self.calendar_worker_source_sha256 = sha256(Path(__file__).with_name("paths.py"))
        self.snapshot = self.physics.seed(seed_et)
        self.display_buffer = DisplayPoseBuffer()
        self.display_buffer.push(self.snapshot)
        self.display_source = (self.snapshot, None)
        self.activity.emit(
            "physics.startup_initialization",
            seed_epoch=self.ref.clock(seed_et),
            requested_epoch=self.ref.clock(self.et),
            policy="reference initial condition followed by active force integration; no unrequested calendar-year propagation",
            override="OBS_DYNAMICS_SEED_UTC" in os.environ,
        )
        self.physics.request(self.et)
        self.year = int(self.config["year"])
        self.frame = self.config["frame"]
        self.focus = "Sun"
        self.playing = False
        self.rate = knob("OBS_TIME_RATE_S_S", 1.0)
        self.preset = "solar_overview"
        self.paths_visible = True
        self.design_paths_visible = bool(knob("OBS_DESIGN_PATHS_VISIBLE", 1))
        self.sky_enhanced = False
        self.exposure_mode = "daylight"
        self.transition = None
        self.sub = None
        self.tour = None
        self.film = None
        self.layout_check = None
        self.flyover = None
        self.view = get_active_viewport()
        if self.view is None:
            raise RuntimeError("native viewport is unavailable")
        self.view.camera_path = "/ObservatoryCamera"
        self.view.resolution = (knob("OBS_RENDER_WIDTH", 2560), knob("OBS_RENDER_HEIGHT", 1440))
        self.hide_viewport_guides()
        self.configure_radiometry()
        self.navigation_tool()
        self.camera = UsdGeom.Camera(self.stage.GetPrimAtPath("/ObservatoryCamera"))
        self.camera.CreateExposureFStopAttr(knob("OBS_EXPOSURE_FNUMBER", 16.0))
        self.camera.CreateExposureIsoAttr(knob("OBS_EXPOSURE_ISO", 100.0))
        self.camera.CreateExposureTimeAttr(1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0))
        self.camera.CreateExposureResponsivityAttr(knob("OBS_EXPOSURE_RESPONSIVITY", 1.0))
        self.camera_op = UsdGeom.Xformable(self.camera).GetOrderedXformOps()[0]
        self.body_ops = {n: UsdGeom.Xformable(self.stage.GetPrimAtPath("/World/Bodies/" + n)).GetOrderedXformOps() for n in self.ref.names}
        self.target_colliders_removed = self.remove_target_colliders()
        self.kinematic_targets = self.declare_kinematic_targets()
        self.origin = self.snapshot["states"][self.ref.indices["Sun"], :3].copy()
        self.frame_r = np.eye(3)
        self.target = self.origin.copy()
        self.eye = self.origin + np.array([0, -2, 1.4]) * self.config["physical_constants"]["au_m"]
        self.rotation = look_rotation(self.eye, self.target, [0, 0, 1])
        self.last_camera = None
        self.camera_owned = True
        self.follow_enabled = True
        self.runtime_error = None
        self.last_update = time.perf_counter()
        self.last_telemetry = self.last_update
        self.last_ui_refresh = -np.inf
        self.elapsed_updates = []
        self.capture_tasks = set()
        self.capture_hold = None
        self.calendar_task = None
        self.calendar_prefetch = {}
        self.calendar_prefetch_year = None
        self.tool_windows = {}
        self.thermal_window = None
        self.initialize_transport()
        self.initialize_encounter()
        self.actions = {
            "focus": self.set_focus,
            "preset": self.set_preset,
            "frame": self.set_frame,
            "play": self.play,
            "pause": self.pause,
            "rate": self.set_rate,
            "seek": self.seek,
            "year": self.set_year,
            "mode": self.set_mode,
            "reseed": self.reseed,
            "step": self.step,
            "zoom": self.zoom,
            "paths": self.set_paths,
            "sky": self.set_sky,
            "exposure": self.set_exposure,
            "curtain": self.curtain,
            "warm_assets": self.warm_assets,
            "tour": self.set_tour,
            "film": self.set_film,
            "layout": self.set_layout,
            "director": self.show_director,
            "flyover": self.set_flyover,
            "terrain_preload": self.terrain_preload,
            "inspect": self.inspect,
            "capture": self.capture,
            "renderer": self.set_renderer,
            "script_editor": self.script_editor,
        }
        self.actions["design_paths"] = self.set_design_paths
        self.actions["record_sequence"] = self.set_recording
        self.actions["camera_calibration"] = self.repair_camera_calibration
        self.actions["navigation_tool"] = self.navigation_tool
        self.actions["inspector_geometry"] = self.inspector_geometry
        self.actions.update(orbit=self.orbit, pan=self.pan, follow=self.set_follow, ocean=self.set_ocean, load_targets=self.set_targets)
        self.actions.update(
            provider_offer=self.provider_offer,
            provider_handoff=self.provider_handoff,
            provider_publish=self.provider_publish,
            provider_release=self.provider_release,
        )
        self.actions["reset"] = self.reset
        self.actions["scene"] = self.set_scene
        self.actions.update(thermal_view=self.set_thermal_view, thermal_snapshot=self.thermal_snapshot)
        self.actions.update(
            encounter=self.set_encounter, encounter_abort=self.abort_encounter, encounter_recover=self.recover_encounter, mission=self.set_mission
        )
        self.actions.update(veritas_lamp=self.veritas_lamp, veritas_strobes=self.veritas_strobes, veritas_array=self.veritas_array, veritas_flight=self.veritas_flight)
        from .perf_monitor import PerfMonitor
        from .safety_overlay import SafetyOverlay
        from .sensor_wall import SensorWall
        from .tracking import TrackController

        self.tracker = TrackController(self)
        self.sensor_wall = SensorWall(self)
        self.safety_overlay = SafetyOverlay(self)
        self.perf_monitor = PerfMonitor(self)
        self.actions["track"] = self.set_track
        self.actions["sensor_wall"] = self.set_sensor_wall
        self.actions["zones"] = self.safety_overlay.show
        self.actions["performance"] = self.performance
        self.make_ui()
        # the Director is a permanent panel: it docks on the right with the Console beneath the viewport as soon as those windows exist
        self.startup_layout = knob("OBS_STARTUP_LAYOUT", "film_layout_v1") or None
        self.startup_layout_frames = 0
        self.install_director_menu()
        from .overlay import Overlay

        self.overlay = Overlay(self)
        from .sky import AstronomicalSky

        self.sky = AstronomicalSky(self)
        from .terrain_runtime import TerrainRuntime

        self.terrain = TerrainRuntime(self)
        from .recorder import ScientificRecorder

        self.recorder = ScientificRecorder(self)
        from .recording_sequence import RecordingSequence

        self.recording = RecordingSequence(self)
        if bool(knob("OBS_NAVIGATION_WARM_ASSETS", 1)):
            self.warm_assets()
        self._render()
        self.sky.update()
        self.sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self.update, name="observatory runtime")
        self.activity.emit("runtime.started", **self.identity())
        atomic_json(self.root / "session.json", self.identity())

    def remove_target_colliders(self):
        """Strip every composed target's disabled colliders in the session layer and report the count per target."""
        from .build import strip_target_colliders

        removed = {}
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for name in self.ref.names:
                root = self.stage.GetPrimAtPath(f"/World/Bodies/{name}/MetersToStage/GeometryAlignment")
                if root:
                    removed[name] = strip_target_colliders(Usd.PrimRange(root))
        print(f"Target colliders removed in the session layer: {removed}", flush=True)
        return removed

    def declare_kinematic_targets(self):
        """Bodies whose subtree carries colliders become one kinematic PhysX actor each, so the orbital transform moves one actor instead of re-syncing every static shape."""
        from pxr import UsdPhysics

        if not knob("OBS_KINEMATIC_TARGETS", 1):
            return {"enabled": False, "bodies": {}}
        bodies = {}
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for name in self.ref.names:
                root = self.stage.GetPrimAtPath("/World/Bodies/" + name)
                colliders = sum(1 for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI))
                if not colliders:
                    continue
                if any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in Usd.PrimRange(root) if prim != root):
                    raise RuntimeError(f"{name} already carries a rigid body below its root; a kinematic root would nest actors")
                body = UsdPhysics.RigidBodyAPI.Apply(root)
                body.CreateKinematicEnabledAttr(True)
                body.CreateRigidBodyEnabledAttr(True)
                bodies[name] = {"colliders": colliders, "kinematic": True}
        print(f"Kinematic PhysX targets declared: {bodies}", flush=True)
        return {
            "enabled": True,
            "bodies": bodies,
            "reason": "orbital transforms are authored, not simulated; one kinematic actor per target replaces per-shape static re-sync",
        }

    def configure_radiometry(self):
        settings = carb.settings.get_settings()
        values = (
            knob("OBS_PATH_RADIANCE_BIAS", 0.0),
            bool(knob("OBS_PATH_DENOISER", 0)),
            knob("OBS_EXPOSURE_FNUMBER", 16.0),
            knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0),
            1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0),
        )
        desired = dict(zip(PHOTOMETRIC_SETTINGS, values, strict=True))
        before = {key: settings.get(key) for key in desired}
        if any(value is None for value in before.values()):
            raise RuntimeError(f"installed renderer lacks a required photometric setting: {before}")
        for key, value in desired.items():
            settings.set(key, value)
        after = {key: settings.get(key) for key in desired}
        self.activity.emit("renderer.radiometry.configured", before=before, requested=desired, after=after)
        self.configure_antialiasing()
        return after

    def configure_antialiasing(self):
        """Pin the antialiasing operator when the environment names one; a film runs plain temporal antialiasing throughout so no upscaler history break or mode swap ever changes the picture."""
        requested = knob("OBS_ANTIALIASING_OP", -1)
        settings = carb.settings.get_settings()
        before = settings.get(AA_SETTING)
        if requested < 0:
            return before
        settings.set(AA_SETTING, int(requested))
        after = settings.get(AA_SETTING)
        self.activity.emit("renderer.antialiasing.configured", before=before, requested=int(requested), after=after)
        return after

    def navigation_tool(self):
        from omni.kit.manipulator.transform import Constants

        settings = carb.settings.get_settings()
        before = settings.get(Constants.TRANSFORM_OP_SETTING)
        settings.set(Constants.TRANSFORM_OP_SETTING, Constants.TRANSFORM_OP_SELECT)
        after = settings.get(Constants.TRANSFORM_OP_SETTING)
        if after != Constants.TRANSFORM_OP_SELECT:
            raise RuntimeError("native selection tool did not replace the object transform tool")
        result = {
            "before": before,
            "after": after,
            "physical_state_changed": False,
            "scope": "disable object move/rotate/scale handles; native camera gestures remain available",
            "limitation": "the native toolbar can explicitly re-enable object editing",
        }
        self.activity.emit("camera.navigation_tool", **result)
        return result

    def identity(self):
        return {
            "session": self.session,
            "pid": os.getpid(),
            "stage": self.stage_path,
            "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
            "physics_worker": {
                "session": self.physics.session,
                "pid": self.physics.process.pid if self.physics.process else None,
                "log_directory": str(self.physics.directory) if self.physics.directory else None,
            },
            "physical_provider": self.physics.provider.status(),
            "endpoint": {"host": "127.0.0.1", "port": int(os.environ["ISAAC_MCP_PORT"])},
            "source_revision": os.environ.get("OBS_SOURCE_REVISION", "unknown"),
            "source_sha256": os.environ.get("OBS_SOURCE_SHA256", "unknown"),
            "configuration": str(self.root / "outputs/config.json"),
            "live_source_modules": getattr(self, "live_source_refresh", {}).get("modules", {}),
            "live_source_assets": getattr(self, "live_source_refresh", {}).get("assets", {}),
            "live_asset_overrides": getattr(self, "live_asset_overrides", {}),
            "live_navigation_refresh": getattr(self, "live_navigation_refresh", None),
            "live_controls_refresh": getattr(self, "live_controls_refresh", None),
            "live_integrity_refresh": getattr(self, "live_integrity_refresh", None),
            "live_annotations_refresh": getattr(self, "live_annotations_refresh", None),
            "live_ocean_refresh": getattr(self, "live_ocean_refresh", None),
            "readiness": self.readiness,
            **self.first_frame,
        }

    def render_diagnostics(self):
        """Report the rendered frame rate and the wall time of the last frame's phases so a film receipt reads real throughput."""
        view = getattr(self, "view", None)
        fps = getattr(view, "fps", None)
        resolution = getattr(view, "resolution", None)
        return {
            "fps": float(fps) if fps is not None else None,
            "resolution": list(resolution) if resolution is not None else None,
            "phase_wall_s": getattr(self, "latest_phase_wall_s", None),
            "last_update_age_s": time.perf_counter() - self.last_update,
            "body_writes": getattr(self, "body_write_report", None),
            "lod_hidden": sorted(name for name, hidden in getattr(self, "body_lod_hidden", {}).items() if hidden),
            "origin_anchor": self.origin_anchor(),
            "history_resets": getattr(self, "history_resets", 0),
            "presentation": getattr(self, "display_status", None),
        }

    def origin_anchor(self):
        """Name the body the rendering origin currently rides on, or the camera when it rides on the eye."""
        index = getattr(self, "ref", None) and self.ref.indices.get(getattr(self, "focus", None))
        if index is not None and np.array_equal(self.origin, self.snapshot["states"][index, :3]):
            return self.focus
        return "camera"

    def state(self):
        from .capture_status import camera_check_status

        s = self.snapshot
        inspector = getattr(self, "encounter", None)
        state_vectors = s["states"]
        indices = self.ref.indices
        inspector_covered = True
        if self.focus == "VERITAS":
            # the recorded mission serves no packet outside its coverage; the focus then reads as inactive instead of failing the whole state
            packet = getattr(inspector, "packet", None)
            inspector_covered = packet is not None
            indices = {**indices, "VERITAS": len(state_vectors)}
            state_vectors = np.vstack((state_vectors, packet["body_state"] if inspector_covered else np.zeros(6)))
        elif self.focus in FRAMING_TARGETS:
            indices = {**indices, self.focus: len(state_vectors)}
            state_vectors = np.vstack((state_vectors, self.framing_state(self.focus)))
        selected = indices[self.focus]
        focus_active = (
            self.framing_active(self.focus) if self.focus in FRAMING_TARGETS else inspector_covered if self.focus == "VERITAS" else bool(s["active"][selected])
        )
        omega = s["frame_kinematics"]["sun_earth_rotating"]["angular_velocity_inertial_rad_s"]
        relative = relative_state(self.frame, state_vectors, indices, selected, omega) if focus_active else None
        seed = s.get("branch_seed_et")
        return serializable(
            {
                "session": self.session,
                "pid": os.getpid(),
                "stage": self.stage_path,
                "kinematic_targets": getattr(self, "kinematic_targets", None),
                "target_colliders_removed": getattr(self, "target_colliders_removed", None),
                "runtime_health": {
                    "update_active": self.sub is not None,
                    "last_update_age_s": time.perf_counter() - self.last_update,
                    "error": getattr(self, "runtime_error", None),
                },
                "primary_model": s.get("primary_model"),
                "mission_model": s.get("mission_model"),
                "physical_provider": self.provider_status(),
                "diagnostics": {**s.get("diagnostics", {}), "render": self.render_diagnostics()},
                "clock": s["clock"],
                "calendar": {**coordinate(self.ref, s["et"]), "path_year": self.year, "preparing": self.calendar_task is not None},
                "et": s["et"],
                "requested_et": self.et,
                "transport": self.transport_status(),
                "mode": self.physics.mode,
                "branch": s["branch"],
                "branch_seed": self.ref.clock(seed) if seed is not None else None,
                "propagated_span_s": s["et"] - seed if seed is not None else None,
                "focus": self.focus,
                "frame": self.frame,
                "playing": self.playing,
                "rate_s_s": self.rate,
                "preset": self.preset,
                "tour": self.tour.state() if self.tour else None,
                "film": self.film.state() if self.film else None,
                "flyover": self.flyover.state() if self.flyover else None,
                "busy": self.physics.future is not None,
                "camera_distance_m": float(np.linalg.norm(self.eye - state_vectors[selected, :3])) if relative is not None else None,
                "navigation": {
                    "camera_owned": self.camera_owned,
                    "following": getattr(self, "follow_enabled", True),
                    "transition": self.transition["name"] if self.transition else None,
                    "pivot_m": self.target.tolist(),
                    "surface_clearance_m": getattr(self, "camera_surface_clearance_m", None),
                },
                "position_m": relative[:3].tolist() if relative is not None else None,
                "relative_velocity_m_s": relative[3:].tolist() if relative is not None else None,
                "frame_kinematics": s["frame_kinematics"],
                "active": {
                    **{n: bool(s["active"][i]) for i, n in enumerate(self.ref.names)},
                    **{name: self.framing_active(name) for name in FRAMING_TARGETS},
                    **({"VERITAS": True} if inspector and inspector.packet else {}),
                },
                "encounter": inspector.state() if inspector else None,
                "camera_checks": camera_check_status(self),
                "reference_residual_m": s.get("reference_residual_m"),
                "sky_mode": "educational enhancement" if self.sky_enhanced else "physical exposure; measured and estimated catalog photometry",
                "paths": self.paths_visible,
                "design_paths": self.design_paths_visible,
                "last_activity": self.activity.last.get("event") if self.activity.last else None,
            }
        )

    def builtin_provider_identity(self):
        return ("observatory.orbital", sha256(Path(__file__).with_name("physics_service.py")), self.session)

    def initialize_transport(self):
        from .transport import KitTimeline, Transport

        if not hasattr(self, "transport"):
            previous_rate = self.rate
            self.transport = Transport(self.snapshot["et"], self.ref.epoch(self.config["epoch_utc"]), self.activity.emit, knob("OBS_TIME_RATE_S_S", 1.0))
            self.transport.playing = self.playing
            self.rate = self.transport.rate
            if self.physics.future is not None:
                self.transport.submitted(self.et)
            self.activity.emit("transport.initialized", previous_rate_s_s=previous_rate, **self.transport.state())
        else:
            self.transport.__class__ = Transport
            self.transport.emit = self.activity.emit
        self.configure_timeline_range()
        self.timeline = KitTimeline(self)

    def configure_timeline_range(self):
        year = coordinate(self.ref, self.snapshot["et"])["year"]
        # the stage timeline spans the loaded ephemeris coverage, not one calendar year: Kit clamps every requested time code to this range, and a one-year range turned
        # Set Year 2036 into a stop at 2027-01-01 (session 20e3367b); the calendar still prepares each displayed year's paths when the clock arrives there
        coverage_start, coverage_end = self.ref.kernel_coverage()
        start = coverage_start - self.transport.reset_epoch
        end = coverage_end - self.transport.reset_epoch
        rate = self.stage.GetTimeCodesPerSecond()
        self.stage.SetStartTimeCode(min(0.0, start) * rate)
        self.stage.SetEndTimeCode(max(0.0, end) * rate)
        self.activity.emit(
            "transport.timeline_range",
            year=year,
            start_time_code=self.stage.GetStartTimeCode(),
            end_time_code=self.stage.GetEndTimeCode(),
            time_codes_per_second=rate,
            origin_tdb_et=self.transport.reset_epoch,
        )

    def transport_status(self):
        from .director import encounter_action_reason
        from .inspectors import inspection_prerequisites

        encounter = getattr(getattr(self, "encounter", None), "packet", None) or {}
        return {
            **self.transport.state(),
            "encounter_prerequisites": {action: encounter_action_reason(action, {}, encounter) for action in ("play", "step", "record_sequence")},
            "inspection_prerequisites": inspection_prerequisites(self),
            "native_timeline": self.timeline.state(),
            "physical_owner": self.physics.provider.mode,
            "commands": ["play", "pause", "step", "reset", "seek", "rate"],
            "step_units": "TDB seconds; native frame step uses the stage timeCodesPerSecond",
            "calendar_worker_source_verified": getattr(self, "calendar_worker_source_verified", True),
        }

    def initialize_encounter(self):
        from .encounter_runtime import EncounterRuntime

        if not hasattr(self, "encounter"):
            self.encounter = EncounterRuntime(self)
        else:
            self.encounter.__class__ = EncounterRuntime
            self.encounter.initialize_missing_fields()

    def set_encounter(self, running=True, manifest=None, config=None, checkpoint=None, equivalence_receipt=None):
        if not running:
            return self.encounter.stop()
        selection = getattr(self.encounter, "selection", {})
        pointer = self.root / "outputs/assets/veritas/current.json"
        if manifest is None and config is None and checkpoint is None:
            if self.encounter.lifecycle == "initializing":
                return PendingAction(self.encounter.operation_task, {"phase": "existing encounter initialization", "reused": True})
            archive = getattr(self.encounter, "archive", None)
            station = archive.handover_target(float(self.snapshot["et"])) if getattr(self.encounter, "recorded", False) and archive is not None and not solver_owned(self.encounter) else None
            if station is not None and self.encounter.lifecycle is None:
                # inside a station dwell of the recorded mission the encounter starts at that station, from the arriving state, under the station's own scenario
                manifest = selection.get("manifest") or (json.loads(pointer.read_text())["manifest"] if pointer.is_file() else None)
                config = scenario_path(f"encounter_{station.lower()}.json")
                if manifest is None:
                    raise ValueError("the station encounter needs the verified inspector manifest; prepare the VERITAS adapter first")
                if not Path(config).is_file():
                    raise ValueError(f"no encounter scenario for the {station} station at {config}")
                return self.encounter.initialize(manifest, config)
            if self.encounter.active and self.encounter.lifecycle is None:
                return {
                    **self.encounter.state(),
                    "reused": True,
                    "message": "Encounter already active; Play continues the accepted state. Reset restarts the selected scenario.",
                }
            record = getattr(self.encounter, "selection_record", None)
            if record is not None:
                try:
                    selection = self.encounter._validated_selection(record, require_receipt=True)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self.encounter.selection = {}
                    self.encounter.selection_error = f"Saved VERITAS selection rejected: {type(exc).__name__}: {exc}. Initialize explicitly with reviewed manifest and config paths to replace the saved selection."
                    raise ValueError(self.encounter.selection_error) from exc
        manifest = manifest or selection.get("manifest") or (json.loads(pointer.read_text())["manifest"] if pointer.is_file() else None)
        config = scenario_path(config or selection.get("config"))
        if manifest is None or config is None:
            raise ValueError("encounter initialization requires a verified inspector manifest and explicit scenario configuration")
        if checkpoint is not None or equivalence_receipt is not None:
            return self.encounter.initialize(manifest, config, checkpoint=checkpoint, equivalence_receipt=equivalence_receipt)
        return self.encounter.initialize(manifest, config)

    def set_mission(self, running=True, manifest=None, config=None, archive=None):
        """Follow the recorded VERITAS mission archive from liftoff, or stop following it."""
        if not running:
            return self.encounter.stop()
        selection = getattr(self.encounter, "selection", {})
        record = getattr(self.encounter, "selection_record", None)
        if manifest is None and config is None and record is not None:
            selection = self.encounter._validated_selection(record, require_receipt=True)
        manifest = manifest or selection.get("manifest")
        config = config or selection.get("config")
        # a film script names no attempt path: the adapter pointer of this attempt and the configured scenario stand in when nothing was selected yet
        pointer = self.root / "outputs/assets/veritas/current.json"
        if manifest is None and pointer.is_file():
            manifest = json.loads(pointer.read_text())["manifest"]
        config = scenario_path(config or knob("OBS_MISSION_ENCOUNTER_CONFIG", "encounter_jwst.json"))
        if manifest is None:
            raise ValueError("the mission needs the verified inspector manifest; prepare the VERITAS adapter or pass manifest explicitly")
        return self.encounter.initialize_mission(manifest, config, archive)

    def abort_encounter(self, reason):
        return self.encounter.abort(reason)

    def veritas_lamp(self, lamp="selected", on=None, pan_deg=None, tilt_deg=None, pan_step_deg=None, tilt_step_deg=None, center=False, select=False):
        """Switch or aim one VERITAS H lamp, the selected lamp or all four; the stage shows it at once, every later capture records it, and the solver that owns VERITAS H carries the lamps that are on from the next interval."""
        actuators = self.encounter.actuators
        if actuators.composed is None:
            self.encounter.pose_now()
        if on not in (None, True, False, "toggle"):
            raise ValueError("on must be true, false or toggle")
        changed = actuators.command_lamps(
            lamp, on=on, pan_deg=pan_deg, tilt_deg=tilt_deg, pan_step_deg=pan_step_deg, tilt_step_deg=tilt_step_deg, center=bool(center), select=bool(select)
        )
        solver = self.encounter.command_lamps() if on is not None else None
        state = self.encounter.pose_now()
        self.activity.emit("veritas.lamps", changed=changed, selected=actuators.selected_lamp, solver=solver)
        return {
            "lamps": changed,
            "selected": actuators.selected_lamp,
            "actuators": state,
            "physical_state_changed": on is not None and solver is not None,
            "solver": solver,
            "power": state["lamp_power_model"],
        }

    def veritas_strobes(self, on=True, heads=None):
        """Switch the v3 strobe heads, all together or the named ones; the stage shows them at once, every later capture records them, and the solver that owns VERITAS H carries their average power from the next interval."""
        actuators = self.encounter.actuators
        if actuators.composed is None:
            self.encounter.pose_now()
        if on not in (True, False, "toggle"):
            raise ValueError("on must be true, false or toggle")
        changed = actuators.command_strobes(on, heads)
        solver = self.encounter.command_lamps()
        state = self.encounter.pose_now()
        self.activity.emit("veritas.strobes", changed=changed, solver=solver)
        return {"strobes": changed, "actuators": state, "physical_state_changed": solver is not None, "solver": solver, "power": state["lamp_power_model"]}

    def auto_lamps(self):
        """Automatic inspection light (OBS_LAMP_AUTO): the planner that chooses each light from what the cameras see (OBS_LAMP_PLANNER), or the earlier rule that follows the boresight point alone."""
        if not knob("OBS_LAMP_AUTO", 1):
            return None
        if knob("OBS_LAMP_PLANNER", 1):
            return self.plan_lamps()
        return self.legacy_auto_lamps()

    def legacy_auto_lamps(self):
        """Inspection light on while VERITAS H looks at the unlit side of the telescope it inspects and off in sunlight, the light chosen for the tracked view by lamp_purpose; edge-triggered with hysteresis, so an operator's own switch holds until the light or the view changes."""
        encounter = getattr(self, "encounter", None)
        packet = getattr(self, "display_packet", None) or getattr(encounter, "packet", None)
        target = getattr(encounter, "target", None)
        if encounter is None or packet is None or "body_state" not in packet or target not in self.ref.indices or not getattr(encounter, "active", False):
            self.lamp_auto_state = None
            return None
        states = self.display_snapshot["states"]
        view = np.asarray(packet["body_state"][:3], dtype=float) - states[self.ref.indices[target], :3]
        light = states[self.ref.indices["Sun"], :3] - states[self.ref.indices[target], :3]
        distance = float(np.linalg.norm(view))
        if not np.isfinite(distance) or distance > knob("OBS_LAMP_AUTO_RANGE_M", 1000.0):
            self.lamp_auto_state = None
            return None
        # the angle at the target between the Sun and VERITAS H: past a right angle the camera looks at the side the Sun does not light
        phase = math.degrees(math.acos(float(np.clip(np.dot(view, light) / (distance * np.linalg.norm(light)), -1.0, 1.0))))
        on_deg, off_deg = knob("OBS_LAMP_AUTO_ON_DEG", 100.0), knob("OBS_LAMP_AUTO_OFF_DEG", 80.0)
        state = getattr(self, "lamp_auto_state", None)
        wanted = phase >= (on_deg + off_deg) / 2 if state is None else True if phase >= on_deg else False if phase <= off_deg else state
        basis = "Sun phase angle at the target"
        # where the tracked sensor's boresight meets the target, the lamps follow that surface's own shadow: turned from the Sun or shaded by the telescope itself
        light = self.lamp_surface_light(encounter, target, states)
        self.lamp_auto_light = light
        if light is not None and light.get("hit"):
            basis = "shadow of the surface on the tracked boresight"
            dark = not light["lit"]
            streak = getattr(self, "lamp_shadow_streak", (None, 0))
            streak = (dark, streak[1] + 1) if streak[0] == dark else (dark, 1)
            self.lamp_shadow_streak = streak
            wanted = dark if state is None or streak[1] >= knob("OBS_LAMP_AUTO_SHADOW_SAMPLES", 3) else state
        kind, sensor = self.lamp_purpose(encounter)
        dark = wanted
        wanted = bool(wanted) and kind is not None
        held = getattr(self, "lamp_auto_kind", None)
        if wanted == state and (kind if wanted else None) == held:
            if held == "floodlights" and light is not None and light.get("hit"):
                self.aim_floodlights(target, light["point_body_m"])
            return None
        self.lamp_auto_state = wanted
        self.lamp_auto_kind = kind if wanted else None
        try:
            # the light that no longer serves the view goes off before the one that does comes on, so the solver never carries both loads
            result = None
            if held == "strobes" and self.lamp_auto_kind != "strobes":
                result = self.veritas_strobes(on=False)
            if held in ("floodlights", None) and self.lamp_auto_kind != "floodlights" and any(row["on"] for row in self.encounter.actuators.lamps.values()):
                result = self.veritas_lamp(lamp="all", on=False)
            if self.lamp_auto_kind == "strobes":
                result = self.veritas_strobes(on=True)
            elif self.lamp_auto_kind == "floodlights":
                result = self.veritas_lamp(lamp="all", on=True, center=True)
        except (RuntimeError, ValueError) as exc:
            self.activity.emit("veritas.lamps_auto.warning", target=target, phase_deg=phase, wanted=wanted, sensor=sensor, message=f"{type(exc).__name__}: {exc}")
            return None
        result = result or {}
        exposure = None
        # the lamp exposure is the floodlights' design exposure; the observatory declares none for the strobes, so the viewport keeps its own
        floods = self.lamp_auto_kind == "floodlights"
        if knob("OBS_LAMP_AUTO_EXPOSURE", 1):
            # the camera follows its light: the lamps' design exposure on the unlit side, daylight again once the Sun lights the view or the strobes take over; an operator's own exposure is left alone
            if floods and self.exposure_mode == "daylight":
                exposure = self.set_exposure("custom", **self.lamp_exposure())
                self.lamp_exposure_active = True
            elif not floods and getattr(self, "lamp_exposure_active", False) and self.exposure_mode == "custom":
                exposure = self.set_exposure("daylight")
                self.lamp_exposure_active = False
        if floods and light is not None and light.get("hit"):
            self.aim_floodlights(target, light["point_body_m"])
        self.activity.emit(
            "veritas.lamps_auto", target=target, phase_deg=phase, on=wanted, light=self.lamp_auto_kind, sensor=sensor, dark=bool(dark), distance_m=distance, solver=result.get("solver") is not None, exposure=exposure,
            basis=basis, surface=None if light is None else {key: light.get(key) for key in ("hit", "lit", "facing_sun", "occluded", "distance_m", "surface", "camera_path")},
        )
        return result

    def lamp_auto_strobes(self):
        return bool((getattr(getattr(getattr(self, "encounter", None), "actuators", None), "composed", None) or {}).get("strobes"))

    def lamp_purpose(self, encounter):
        """The light the tracked view calls for: none for a thermal sensor, which images emission; the strobes, fixed along the telephoto boresight and fired with its short exposure, for a narrow-field sensor on an inspection area; otherwise the aimed floodlights, which fill a navigation camera's wide field or the whole target."""
        track = ((getattr(encounter, "packet", None) or {}).get("tracking") or {}).get("track") or {}
        sensor = str(track.get("sensor") or knob("OBS_TRACK_SENSOR", "PortNavigation"))
        thermal = {str(path).rsplit("/", 1)[-1] for path in (getattr(encounter, "receipt", None) or {}).get("thermal_sensors", ())}
        if sensor in thermal:
            return None, sensor
        narrow = any(token and token in sensor for token in str(knob("OBS_LAMP_STROBE_SENSORS", "Telephoto,Zoom")).split(","))
        if narrow and track.get("area") and self.lamp_auto_strobes():
            return "strobes", sensor
        return "floodlights", sensor

    def lamp_surface_light(self, encounter, target, states):
        """The sunlight on the surface the tracked sensor sees, from the target's thermal-state mesh; None where no state or no mesh covers the target."""
        if not knob("OBS_LAMP_AUTO_SHADOW", 1):
            return None
        try:
            thermal = self.thermal()
            if target not in thermal.product["targets"]:
                return None
            track = ((getattr(encounter, "packet", None) or {}).get("tracking") or {}).get("track") or {}
            sensor = "/World/Inspector/Sensors/" + str(track.get("sensor") or knob("OBS_TRACK_SENSOR", "PortNavigation"))
            if not self.stage.GetPrimAtPath(sensor):
                sensor = "/World/Inspector/Sensors/" + str(knob("OBS_TRACK_SENSOR", "PortNavigation"))
            rotation = np.asarray(self.display_snapshot["orientations"][target], dtype=float)
            sun = rotation.T @ (states[self.ref.indices["Sun"], :3] - states[self.ref.indices[target], :3])
            return thermal.surface_light(sensor, target, sun)
        except (RuntimeError, ValueError, KeyError, FileNotFoundError) as exc:
            self.activity.emit("veritas.lamps_auto.surface_unavailable", target=target, message=f"{type(exc).__name__}: {exc}")
            return None

    def aim_floodlights(self, target, point_body_m):
        """Turn every floodlight gimbal onto a point of the target, inside each drive's travel; the beam rests on body +Y, pans about body +Z and tilts about the panned +X."""
        from pxr import Gf, Usd, UsdGeom

        from .inspector_aim import pan_tilt_for

        actuators = self.encounter.actuators
        lamps = (actuators.composed or {}).get("lamps") or {}
        if not lamps:
            return None
        previous = getattr(self, "lamp_aim_point", None)
        if previous is not None and previous[0] == target and np.linalg.norm(np.asarray(previous[1]) - np.asarray(point_body_m)) < knob("OBS_LAMP_AIM_STEP_M", 0.25):
            return None
        self.lamp_aim_point = (target, list(point_body_m))
        snapshot = self.display_snapshot
        world = np.asarray(snapshot["states"][self.ref.indices[target], :3], dtype=float) + np.asarray(snapshot["orientations"][target], dtype=float) @ np.asarray(point_body_m, dtype=float)
        aim = (world - np.asarray(self.origin)) @ np.asarray(self.frame_r) / float(self.units)
        vehicle = next((prim for prim in Usd.PrimRange(self.stage.GetPrimAtPath("/World/Inspector")) if prim.GetName() == "VeritasH"), None)
        if vehicle is None:
            return None
        body = UsdGeom.Xformable(vehicle).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        axes = np.asarray([np.asarray(body.TransformDir(Gf.Vec3d(*axis)), dtype=float) for axis in np.eye(3)])
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        applied = {}
        for name, row in lamps.items():
            pivot = UsdGeom.Xformable(self.stage.GetPrimAtPath(row["pan"].path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            pan, tilt = pan_tilt_for(axes @ (aim - np.asarray(pivot, dtype=float)))
            applied[name] = actuators.command_lamps(name, pan_deg=math.degrees(pan), tilt_deg=math.degrees(tilt))[name]
        self.encounter.pose_now()
        self.encounter.record_lamp_angles()
        self.activity.emit("veritas.lamps_aimed", target=target, point_body_m=list(point_body_m), lamps={name: {k: v for k, v in state.items() if k in ("pan_deg", "tilt_deg", "on")} for name, state in applied.items()})
        return applied

    def lamp_exposure(self):
        """The viewport exposure for a lamp-lit surface: the floodlights' design shadow exposure of the navigation camera (floodlight_requirement), scaled by the viewport's daylight exposure against the camera's, so a lamp-lit surface reads as a sunlit one does."""
        from .inspector_geometry import floodlight_requirement
        from .layout import config_dir

        design = json.loads((config_dir() / "inspector_design_v2.json").read_text())
        source = json.loads((config_dir() / "veritas_engineering.json").read_text())["camera"]
        width, height = (n * source["pixel_pitch_m"] for n in source["resolution_pixels"])
        camera = {
            **{key: source[key] for key in ("pixel_pitch_m", "focal_length_m", "source_f_number_range", "source_exposure_range_s", "mounts")},
            "resolved": {"f_number": source["f_number"]["value"], "exposure_s": source["exposure_s"]["value"]},
            "horizontal_fov_rad": 2 * math.atan(width / (2 * source["focal_length_m"])),
            "vertical_fov_rad": 2 * math.atan(height / (2 * source["focal_length_m"])),
        }
        # the solar illuminance scales the intensity the lamps need, not the exposure they are sized for
        requirement = floodlight_requirement(design, camera, 1.0)
        camera_daylight = source["exposure_s"]["value"] * source["iso"]["value"] / source["f_number"]["value"] ** 2
        viewport_daylight = knob("OBS_EXPOSURE_ISO", 100.0) / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0) / knob("OBS_EXPOSURE_FNUMBER", 16.0) ** 2
        return {"fstop": requirement["shadow_f_number"], "iso": source["iso"]["value"], "seconds": requirement["shadow_exposure_s"] * viewport_daylight / camera_daylight}

    def navigation_camera_record(self):
        """The reference navigation camera record the floodlight requirement is sized on, with its fields of view."""
        from .layout import config_dir

        source = json.loads((config_dir() / "veritas_engineering.json").read_text())["camera"]
        width, height = (n * source["pixel_pitch_m"] for n in source["resolution_pixels"])
        return {
            **{key: source[key] for key in ("pixel_pitch_m", "focal_length_m", "source_f_number_range", "source_exposure_range_s", "mounts")},
            "resolved": {"f_number": source["f_number"]["value"], "exposure_s": source["exposure_s"]["value"], "iso": source["iso"]["value"]},
            "horizontal_fov_rad": 2 * math.atan(width / (2 * source["focal_length_m"])),
            "vertical_fov_rad": 2 * math.atan(height / (2 * source["focal_length_m"])),
        }

    def lamp_power_record(self):
        """The composed vehicle's lamp power record (floodlights and strobe heads) from the engineering record its receipt names."""
        receipt = self.encounter.receipt
        if getattr(self, "lamp_power_key", None) != id(receipt):
            engineering = json.loads(Path(receipt["engineering"]["path"]).read_text())
            self.lamp_power = ((engineering.get("geometry_provenance") or {}).get("power") or {})
            self.lamp_power_key = id(receipt)
            self.lamp_modes_cache = None
        return self.lamp_power

    def lamp_exposure_modes(self):
        """Each mounted camera's light-matched exposure: the telephoto frame synchronised to the strobe pulse, the navigation camera's floodlight shadow exposure (capture_modes), and the declared exposure they leave."""
        power = self.lamp_power_record().get("strobes") or {}
        if getattr(self, "lamp_modes_cache", None) is None:
            from .inspector_exposure import capture_modes
            from .layout import config_dir
            from .sensor_wall import declared_exposure

            receipt = self.encounter.receipt
            design = json.loads((config_dir() / "inspector_design_v2.json").read_text())
            shadow = capture_modes(self.navigation_camera_record(), design, 1.0, hdr_step_stops=1.0)["shadow"]
            modes = {}
            for path in receipt.get("cameras", ()):
                if path in tuple(receipt.get("thermal_sensors", ())):
                    continue
                declared = declared_exposure(receipt, path)
                modes[path] = {"declared": declared}
                if power.get("pulse_s") and any(token and token in path for token in str(knob("OBS_LAMP_STROBE_SENSORS", "Telephoto,Zoom")).split(",")):
                    modes[path]["strobe"] = {**declared, "exposure:time": float(power["pulse_s"])}
                else:
                    modes[path]["flood"] = {"exposure:fStop": float(shadow["f_number"]), "exposure:iso": float(shadow["iso"]), "exposure:time": float(shadow["exposure_s"])}
            self.lamp_modes_cache = modes
        return self.lamp_modes_cache

    def camera_exposure(self, path):
        """The exposure mode a mounted camera is in and its three exposure fields: declared, or matched to the light that serves it."""
        modes = self.lamp_exposure_modes().get(path)
        if modes is None:
            raise ValueError(f"{path} is not a mounted RGB camera of the encounter")
        mode = (getattr(self, "lamp_camera_modes", None) or {}).get(path, "declared")
        return mode, modes.get(mode, modes["declared"])

    def solar_illuminance_lux(self, target, states):
        """Sunlight on the target from the Sun light's own photometry, scaled by the inverse square of the Sun-target distance."""
        light = self.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
        reference, at = (light.GetAttribute(name).Get() if light else None for name in ("photometric:illuminance", "photometric:illuminance:distance"))
        if reference is None or at is None:
            raise ValueError("the Sun light carries no photometric illuminance to scale the lamp requirement")
        distance = float(np.linalg.norm(states[self.ref.indices["Sun"], :3] - states[self.ref.indices[target], :3]))
        return float(reference) * (float(at) / distance) ** 2

    def lamp_scene(self, encounter, target, states, packet):
        """The planner's cameras, lights and Sun in the target's mesh frame, and the exposure gains that set each camera's need."""
        from pxr import UsdLux

        from .lamp_planner import Camera, LampPlanner, Light
        from .veritas_actuators import LAMPS

        thermal = self.thermal()
        lwir = next(iter(thermal.sensor_paths()), None)
        if lwir is None:
            raise ValueError("the vehicle mounts no thermal sensor, so no target surface mesh is loaded")
        _, cfg = thermal.optics(self.stage.GetPrimAtPath(lwir))
        mesh = thermal.view(target, lwir, cfg)
        key = (target, id(mesh))
        if getattr(self, "lamp_planner_key", None) != key:
            self.lamp_planner = LampPlanner(mesh.mesh, mesh.tri_n, mesh.meters_per_unit, mesh.device)
            self.lamp_planner_key = key
        frame = UsdGeom.Xformable(self.stage.GetPrimAtPath(f"/World/Bodies/{target}/MetersToStage/GeometryAlignment")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()

        def placed(prim):
            m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * frame
            return m, np.array(m.Transform(Gf.Vec3d(0, 0, 0)), dtype=float)

        rotation = np.asarray(self.display_snapshot["orientations"][target], dtype=float)
        alignment = np.asarray(self.telescope_geometry(target)["alignment_matrix"], dtype=float)
        sun = (rotation.T @ (states[self.ref.indices["Sun"], :3] - states[self.ref.indices[target], :3])) @ np.linalg.inv(alignment[:3, :3])
        sun = sun / np.linalg.norm(sun)
        solar = self.solar_illuminance_lux(target, states)
        visible = knob("OBS_LAMP_VISIBLE_SHARE", 0.25)
        gain = lambda f, iso, t: float(t) * float(iso) / float(f) ** 2  # noqa: E731
        modes = self.lamp_exposure_modes()

        def camera(path, role, kinds, weight, need_mode):
            prim = self.stage.GetPrimAtPath(path)
            if not prim:
                return None
            _, position, forward, up, _ = thermal.pose(path, target)
            cam = UsdGeom.Camera(prim)
            focal = float(cam.GetFocalLengthAttr().Get())
            if need_mode == "viewport":
                if getattr(self, "lamp_exposure_cache", None) is None:
                    self.lamp_exposure_cache = self.lamp_exposure()
                lamp = self.lamp_exposure_cache
                daylight = [knob("OBS_EXPOSURE_FNUMBER", 16.0), knob("OBS_EXPOSURE_ISO", 100.0), self.daylight_distance_au() ** 2 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0)]
                ratio = gain(*daylight) / gain(lamp["fstop"], lamp["iso"], lamp["seconds"])
            else:
                declared, matched = modes[path]["declared"], modes[path][need_mode]
                ratio = gain(*(declared[k] for k in ("exposure:fStop", "exposure:iso", "exposure:time"))) / gain(*(matched[k] for k in ("exposure:fStop", "exposure:iso", "exposure:time")))
            return Camera(name=path.rsplit("/", 1)[-1], role=role, position=position, forward=forward, up=up, tan_half_w=float(cam.GetHorizontalApertureAttr().Get()) / (2 * focal),
                          tan_half_h=float(cam.GetVerticalApertureAttr().Get()) / (2 * focal), need_lux=visible * solar * ratio, kinds=kinds, weight=weight)

        track = ((packet.get("tracking") or {}).get("track") or {})
        sensor = "/World/Inspector/Sensors/" + str(track.get("sensor") or knob("OBS_TRACK_SENSOR", "PortNavigation"))
        navigation = "/World/Inspector/Sensors/" + str(knob("OBS_TRACK_SENSOR", "PortNavigation"))
        cameras = []
        if sensor in modes and "strobe" in modes[sensor]:
            cameras.append(camera(sensor, "tracked", ("strobe", "flood"), knob("OBS_LAMP_WEIGHT_TRACKED", 1.0), "strobe"))
        elif sensor in modes:
            navigation = sensor
        if navigation in modes:
            cameras.append(camera(navigation, "navigation" if navigation != sensor else "tracked", ("flood",), knob("OBS_LAMP_WEIGHT_NAVIGATION", 1.0 if navigation == sensor else 0.5), "flood"))
        if knob("OBS_LAMP_WEIGHT_VIEWPORT", 1.0) > 0:
            cameras.append(camera(str(self.camera.GetPath()), "viewport", ("flood",), knob("OBS_LAMP_WEIGHT_VIEWPORT", 1.0), "viewport"))
        cameras = [c for c in cameras if c is not None]

        actuators = encounter.actuators
        composed = actuators.composed or {}
        lights = []
        vehicle = next((prim for prim in Usd.PrimRange(self.stage.GetPrimAtPath("/World/Inspector")) if prim.GetName() == "VeritasH"), None)
        if vehicle is None:
            raise ValueError("the composed inspector has no VeritasH body")
        body, _ = placed(vehicle)
        axes = np.array([np.asarray(body.TransformDir(Gf.Vec3d(*axis)), dtype=float) for axis in np.eye(3)])
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        for name in LAMPS:
            row = (composed.get("lamps") or {}).get(name)
            if row is None:
                continue
            light = self.stage.GetPrimAtPath(str(row["light"].GetPath()))
            shaping = UsdLux.ShapingAPI(light)
            cone = math.radians(float(shaping.GetShapingConeAngleAttr().Get()))
            flux = float(light.GetAttribute("inspector:luminousFluxLm").Get())
            _, pivot = placed(self.stage.GetPrimAtPath(row["pan"].path))
            lights.append(Light(name=name, kind="flood", position=pivot, on_axis_cd=knob("OBS_LAMP_FLOOD_PROFILE_FACTOR", 1.0) * flux / (2 * math.pi * (1 - math.cos(cone))), cone_half_rad=cone,
                                softness=float(shaping.GetShapingConeSoftnessAttr().Get()), power_w=float(light.GetAttribute("inspector:electricalPowerW").Get()), body_axes=axes,
                                pan_limits=tuple(row["pan"].limits), tilt_limits=tuple(row["tilt"].limits)))
        for name, imageable in sorted((composed.get("strobes") or {}).items()):
            light = imageable.GetPrim()
            shaping = UsdLux.ShapingAPI(light)
            m, position = placed(light)
            axis = np.array(m.TransformDir(Gf.Vec3d(0, 0, -1)), dtype=float)
            lights.append(Light(name=name, kind="strobe", position=position, axis=axis / np.linalg.norm(axis), on_axis_cd=float(light.GetAttribute("inspector:targetOnAxisCd").Get()),
                                cone_half_rad=math.radians(float(shaping.GetShapingConeAngleAttr().Get())), softness=float(shaping.GetShapingConeSoftnessAttr().Get()),
                                power_w=float((self.lamp_power_record().get("strobes") or {}).get("average_power_each_w", 0.0))))
        return cameras, lights, sun, solar

    def lamps_release(self, reason):
        """Every automatic light off and every camera back to its declared exposure, once, when no encounter is near enough to light."""
        if not getattr(self, "lamp_plan_active", False):
            return
        self.lamp_plan_active = False
        self.lamp_wants = {}
        self.apply_lamp_plan({"on": [], "aims": {}}, set(), "released")
        self.lamp_status = {"reason": reason, "on": [], "cameras": {}}
        self.activity.emit("veritas.lamp_plan", change="released", reason=reason)
        return

    def plan_lamps(self):
        """Choose each of VERITAS H's lights from what its cameras see (lamp_planner): shadowed view traced on the GPU, lights added by view made visible per watt inside the battery's budget, held on for a minimum time, and each served camera switched to its light's exposure."""
        from .lamp_planner import plan, power_budget, secondary_weight

        now = time.perf_counter()
        if now < getattr(self, "lamp_plan_due", 0.0):
            return None
        self.lamp_plan_due = now + 1.0 / knob("OBS_LAMP_PLAN_HZ", 4.0)
        encounter = getattr(self, "encounter", None)
        packet = getattr(self, "display_packet", None) or getattr(encounter, "packet", None)
        target = getattr(encounter, "target", None)
        if encounter is None or packet is None or "body_state" not in packet or target not in self.ref.indices or not getattr(encounter, "active", False):
            return self.lamps_release("no active encounter")
        states = self.display_snapshot["states"]
        distance = float(np.linalg.norm(np.asarray(packet["body_state"][:3], dtype=float) - states[self.ref.indices[target], :3]))
        if not np.isfinite(distance) or distance > knob("OBS_LAMP_AUTO_RANGE_M", 1000.0):
            return self.lamps_release(f"VERITAS H is {distance:.0f} m from {target}, beyond OBS_LAMP_AUTO_RANGE_M")
        started = time.perf_counter()
        try:
            cameras, lights, sun, solar = self.lamp_scene(encounter, target, states, packet)
        except (RuntimeError, ValueError, KeyError, FileNotFoundError) as exc:
            self.activity.emit("veritas.lamp_plan.warning", target=target, message=f"{type(exc).__name__}: {exc}")
            return None
        on_t, off_t, min_cover = knob("OBS_LAMP_DARK_ON", 0.35), knob("OBS_LAMP_DARK_OFF", 0.15), knob("OBS_LAMP_MIN_COVER", 0.02)
        wants = getattr(self, "lamp_wants", None) or {}

        def want(name, cover, dark):
            wanted = False if cover < min_cover else True if dark >= on_t else False if dark <= off_t else wants.get(name, False)
            wants[name] = wanted
            return wanted

        # the displayed pose is presentation-only and carries no resources; the charge is physical state, read from the encounter's accepted packet
        authoritative = getattr(encounter, "packet", None) or {}
        battery_source = "encounter" if "battery_fraction" in (authoritative.get("resources") or {}) else "display" if "battery_fraction" in (packet.get("resources") or {}) else "none"
        battery = float(((authoritative if battery_source == "encounter" else packet).get("resources") or {}).get("battery_fraction", float("nan")))
        for camera in cameras:
            if camera.role != "tracked":
                camera.weight *= secondary_weight(battery)
        strobe_w = sum(light.power_w for light in lights if light.kind == "strobe")
        floods = [light for light in lights if light.kind == "flood"]
        budget = power_budget(battery, strobe_w, floods[0].power_w if floods else 0.0, len(floods))
        result = plan(self.lamp_planner, cameras, lights, sun, budget["budget_w"], want)
        self.lamp_wants = wants
        self.lamp_plan_active = True
        # a light switched on stays on for the hold, so the view does not flicker as the shadow edge crosses the frame; the battery floor overrides the hold
        hold = knob("OBS_LAMP_MIN_HOLD_S", 3.0)
        since = getattr(self, "lamp_on_since", None) or {}
        chosen = set(result["on"])
        held = {name for name, at in since.items() if now - at < hold and budget["budget_w"] > 0} - chosen
        final = chosen | held
        self.lamp_on_since = {name: since.get(name, now) for name in final}
        changed = self.apply_lamp_plan(result, final, "planned")
        # the cameras the chosen lights serve take the light's exposure while most of their view is in shadow
        frame_dark = knob("OBS_LAMP_SHADOW_FRAME_DARK", 0.5)
        modes = {}
        report = result["cameras"]
        lamp_names = {light.name for light in floods}
        strobes_lit = bool(final - lamp_names)
        floods_lit = bool(final & lamp_names)
        for camera in cameras:
            row = report[camera.name]
            if camera.role == "viewport" or not row.get("wants_light") or row["dark_share"] < frame_dark:
                continue
            kind = "strobe" if "strobe" in camera.kinds and strobes_lit else "flood" if floods_lit else None
            if kind is None:
                continue
            for path, options in self.lamp_exposure_modes().items():
                # both cameras of a pair look at the same view through the same light
                if kind in options and path.rsplit("/", 1)[-1].replace("Starboard", "Port") == camera.name.replace("Starboard", "Port"):
                    modes[path] = kind
        exposure = None
        viewport = next((report[c.name] for c in cameras if c.role == "viewport"), None)
        if knob("OBS_LAMP_AUTO_EXPOSURE", 1) and viewport is not None:
            wanted = floods_lit and viewport.get("wants_light") and viewport["dark_share"] >= frame_dark
            if wanted and self.exposure_mode == "daylight":
                exposure = self.set_exposure("custom", **self.lamp_exposure())
                self.lamp_exposure_active = True
            elif not wanted and getattr(self, "lamp_exposure_active", False) and self.exposure_mode == "custom":
                exposure = self.set_exposure("daylight")
                self.lamp_exposure_active = False
        modes_changed = modes != (getattr(self, "lamp_camera_modes", None) or {})
        self.lamp_camera_modes = modes
        legacy = self.legacy_lamp_verdict(encounter, target, states)
        self.lamp_status = {"target": target, "on": sorted(final), "held": sorted(held), "floods": sorted(final & lamp_names), "strobes": sorted(final - lamp_names), "power_w": sum(light.power_w for light in lights if light.name in final),
                            "budget": budget, "battery_fraction": battery if math.isfinite(battery) else None, "battery_source": battery_source, "cameras": report, "served_share": result["served_share"], "camera_modes": modes, "viewport_exposure": "lamp" if getattr(self, "lamp_exposure_active", False) else self.exposure_mode,
                            "solar_lux": solar, "plan_s": time.perf_counter() - started, "legacy": legacy}
        if changed or modes_changed or exposure is not None:
            self.activity.emit("veritas.lamp_plan", change="changed", **{k: v for k, v in self.lamp_status.items() if k != "budget"}, budget_w=budget["budget_w"] if np.isfinite(budget["budget_w"]) else None,
                               tier=budget["tier"], aims=result["aims"], exposure=exposure)
        if now >= getattr(self, "lamp_log_due", 0.0):
            self.lamp_log_due = now + knob("OBS_LAMP_LOG_S", 2.0)
            self.activity.emit("veritas.lamp_plan.sample", **{k: v for k, v in self.lamp_status.items() if k != "budget"}, tier=budget["tier"], distance_m=distance)
        return result

    def apply_lamp_plan(self, result, final, reason):
        """Switch and aim the floodlights and switch each strobe head to the plan, then send the lamps to the solver once; returns whether any light changed."""
        from .veritas_actuators import LAMPS

        actuators = self.encounter.actuators
        composed = actuators.composed or {}
        changed = False
        step = math.radians(knob("OBS_LAMP_AIM_STEP_DEG", 2.0))
        for name in LAMPS:
            if name not in (composed.get("lamps") or {}):
                continue
            row = actuators.lamps[name]
            on = name in final
            aim = result["aims"].get(name)
            if on and aim and (not row["on"] or abs(aim["pan_rad"] - row["pan_rad"]) > step or abs(aim["tilt_rad"] - row["tilt_rad"]) > step):
                actuators.command_lamps(name, on=True, pan_deg=math.degrees(aim["pan_rad"]), tilt_deg=math.degrees(aim["tilt_rad"]))
                changed = True
            elif row["on"] != on:
                actuators.command_lamps(name, on=on)
                changed = True
        for head in sorted(composed.get("strobes") or {}):
            on = head in final
            if bool(actuators.strobe_heads.get(head)) != on:
                actuators.command_strobes(on, heads=[head])
                changed = True
        if changed:
            try:
                self.encounter.command_lamps()
                self.encounter.pose_now()
            except RuntimeError as exc:
                self.activity.emit("veritas.lamp_plan.warning", reason=reason, message=f"{type(exc).__name__}: {exc}")
        return changed

    def legacy_lamp_verdict(self, encounter, target, states):
        """What the earlier boresight-point rule would light now, for the plan's record: the tracked boresight's surface lit or in shadow and the light lamp_purpose names."""
        light = self.lamp_surface_light(encounter, target, states)
        kind, sensor = self.lamp_purpose(encounter)
        if light is None or not light.get("hit"):
            return {"hit": False, "would_light": None, "sensor": sensor}
        return {"hit": True, "lit": bool(light["lit"]), "surface": light.get("surface"), "would_light": None if light["lit"] else kind, "sensor": sensor}

    def veritas_array(self, wing="both", mode=None, angle_deg=None, step_deg=None):
        """Open (Sun tracking), close or hold one VERITAS H solar wing or both; the solver that owns VERITAS H takes the command into its power model from the next interval."""
        actuators = self.encounter.actuators
        if actuators.composed is None:
            self.encounter.pose_now()
        if not actuators.composed["wings"]:
            raise RuntimeError("the composed VERITAS H has no articulated wings; compose the v5 adapter (its v4 wing drive never moved the wings on screen)")
        limit = float((self.encounter.config or {}).get("parameters", {}).get("solar_array_drive_limit_rad", 0.0))
        if limit <= 0:
            raise RuntimeError("the encounter configuration declares no solar array drive authority")
        changed = actuators.command_wings(wing, mode=mode, angle_deg=angle_deg, step_deg=step_deg, limit_rad=limit)
        solver = self.encounter.command_arrays()
        state = self.encounter.pose_now()
        self.activity.emit("veritas.arrays", changed=changed, solver=solver, power_model=state["wing_power_model"])
        return {"wings": changed, "actuators": state, "solver": solver, "power_model": state["wing_power_model"]}

    def set_track(self, mode=None, area=None, sensor=None, view=None, target=None):
        """Track the live target: auto keeps the whole telescope centred and tours its visible areas during the survey, an area holds the chosen sensor's boresight on that part, off returns to the centroid law; view keeps the chase and orbit cameras aimed at the tracked point."""
        here = getattr(getattr(self, "encounter", None), "target", None)
        if target is not None and target != here:
            raise ValueError(f"those areas belong to {target}; VERITAS H is at {here or 'no telescope'}")
        return self.tracker.request(mode=mode, area=area, sensor=sensor, view=view)

    def tick_tracking(self):
        """Keep the solver's track equal to the tracker's request; a refusal is reported, never fatal to the frame."""
        tracker = getattr(self, "tracker", None)
        if tracker is None:
            return None
        try:
            return tracker.tick()
        except (RuntimeError, ValueError) as exc:
            self.activity.emit("veritas.track.warning", message=f"{type(exc).__name__}: {exc}")
            tracker.sent = ("refused", id(getattr(getattr(self, "encounter", None), "service", None)))
            return None

    def track_view(self, snapshot, eye, rotation):
        """Re-aim a transported chase or orbit camera at the tracked point, keeping its roll; the mounted-sensor view keeps the sensor's own pose."""
        tracker = getattr(self, "tracker", None)
        if tracker is None or self.preset in ("inspector_camera", "solar_overview", "solar_system") or getattr(self, "transition", None):
            return None
        # only a camera already about the encounter is aimed; a wide view of the solar system keeps its own pointing
        if self.focus not in ("VERITAS", getattr(getattr(self, "encounter", None), "target", None)):
            return None
        point = tracker.view_point(snapshot)
        if point is None:
            return None
        return point, look_rotation(eye, point, rotation[:, 1], previous_rotation=rotation)

    def veritas_flight(self, command, step_m=None, step_deg=None):
        """Fly VERITAS H by hand under its proximity controller: step the waypoint along the body axes, turn the pointing, hold, look back at the target or resume the survey; the controller flies it on its thrusters with its keep-out and abort rules from the next interval."""
        moves = {"forward": (0, 1, 0), "back": (0, -1, 0), "right": (1, 0, 0), "left": (-1, 0, 0), "up": (0, 0, 1), "down": (0, 0, -1)}
        # positive about +Z turns the boresight toward the left arm, about +X raises it, about +Y rolls the top toward the right arm
        turns = {
            "yaw_left": (0, 0, 1),
            "yaw_right": (0, 0, -1),
            "pitch_up": (1, 0, 0),
            "pitch_down": (-1, 0, 0),
            "roll_right": (0, 1, 0),
            "roll_left": (0, -1, 0),
        }
        if command in moves:
            step = float(knob("OBS_DIRECTOR_VERITAS_STEP_M", 1.0) if step_m is None else step_m)
            if not np.isfinite(step) or step <= 0:
                raise ValueError("a VERITAS H move step must be a positive number of metres")
            record = {"kind": "move", "delta_body_m": (np.array(moves[command], dtype=float) * step).tolist(), "label": command}
        elif command in turns:
            step = float(knob("OBS_DIRECTOR_VERITAS_TURN_DEG", 10.0) if step_deg is None else step_deg)
            if not np.isfinite(step) or step <= 0:
                raise ValueError("a VERITAS H turn step must be a positive number of degrees")
            record = {"kind": "turn", "rotation_body_rad": (np.array(turns[command], dtype=float) * math.radians(step)).tolist(), "label": command}
        elif command in ("hold", "look", "resume"):
            record = {"kind": command, "label": command}
        else:
            raise ValueError(f"unknown VERITAS H flight command {command!r}; use {sorted([*moves, *turns, 'hold', 'look', 'resume'])}")
        accepted = self.encounter.fly(record)
        self.activity.emit("veritas.flight", command=record, accepted=accepted)
        # a hand command is flown on the thrusters over physical time; paused, the press would queue and nothing would move, so time starts at the hand-flight rate
        started = None
        if not self.playing and knob("OBS_VERITAS_FLIGHT_PLAYS", 1):
            rate = float(knob("OBS_VERITAS_FLIGHT_RATE", 10.0))
            if not 0 < self.rate <= rate:
                self.set_rate(rate)
            started = self.play()
        return {
            "command": record,
            "accepted": accepted,
            "playback_started": started,
            "effect": "the proximity controller flies it from the next interval" + (f"; playback started at {self.rate:g}x" if started else ""),
        }

    def recover_encounter(self, reason):
        failure = getattr(self, "encounter_failure", None)
        if not failure or self.sub is not None:
            raise RuntimeError("recovery requires a retained rejected inspector interval and a paused halted update loop")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("encounter recovery requires an explicit recorded reason")
        if self.physics.future is not failure["future"] or self.physics.lease != failure["lease"]:
            raise RuntimeError("failed interval ownership changed; inspect the retained evidence before recovery")
        if getattr(self, "encounter_recovery_task", None) is not None and not self.encounter_recovery_task.done():
            raise RuntimeError("encounter recovery is already draining its owners")
        token = self.acquire_transport_hold("encounter_recovery", reason)

        async def recover():
            try:
                inspector = await self.encounter.recover_failed_interval(reason)
                world = self.physics.reject(failure["future"], failure["lease"], reason)
                self.snapshot_applied.pop(failure["future"], None)
                self.transport.rejected(reason)
                self.et = self.snapshot["et"]
                self.playing = False
                self.activity.emit(
                    "encounter.recovered",
                    reason=reason,
                    inspector=inspector,
                    world=world,
                    retained_error=self.runtime_error,
                    physical_epoch=self.snapshot["et"],
                )
                self.encounter_failure = None
                self.runtime_error = None
                self.timeline.sync()
                self.last_update = time.perf_counter()
                self.sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self.update, name="observatory runtime")
                return {"paused": True, "physical_epoch": self.snapshot["et"], "encounter_disabled": True, "world_snapshot_preserved": True}
            finally:
                self.release_transport_hold(token)

        coroutine = recover()
        try:
            self.encounter_recovery_task = self.track_task(coroutine, "encounter_recovery")
        except BaseException:
            coroutine.close()
            self.release_transport_hold(token)
            raise
        return PendingAction(self.encounter_recovery_task, {"phase": "draining and rejecting the unpublished composite interval", "reason": reason})

    def targets(self):
        return [*self.ref.names, *FRAMING_TARGETS, *(["VERITAS"] if getattr(self, "encounter", None) and self.encounter.packet else [])]

    def framing_targets(self):
        return list(FRAMING_TARGETS)

    def l2_fraction(self):
        """The circular L2 fraction of the Sun-Earth line, from the reference masses, computed once."""
        if not hasattr(self, "_l2_fraction"):
            self._l2_fraction = l2_fraction(self.ref.body_mu[self.ref.indices["Earth"]], self.ref.body_mu[self.ref.indices["Sun"]])
        return self._l2_fraction

    def framing_active(self, name, snapshot=None):
        """A framing target has state when its anchor body does."""
        snapshot = self.snapshot if snapshot is None else snapshot
        return bool(snapshot["active"][self.ref.indices[FRAMING_TARGETS[name]["anchor"]]])

    def framing_state(self, name, snapshot=None):
        """Barycentric position and velocity of a framing target at a snapshot: the L2 point itself, or the anchor body for a group framing."""
        snapshot = self.snapshot if snapshot is None else snapshot
        if name == "L2":
            return l2_state(snapshot["states"], self.ref.indices, self.l2_fraction())
        return np.asarray(snapshot["states"][self.ref.indices[FRAMING_TARGETS[name]["anchor"]], :6], dtype=float)

    def framing_pose(self, name):
        """Camera target, view direction and distance that frame a target region with the live field of view."""
        from .orbit_framing import fit_distance, point_bound, union_bound

        snapshot = self.snapshot
        indices = self.ref.indices
        width, height = self.view.resolution
        aspect = width / height
        fov = 2 * np.arctan(self.camera.GetHorizontalApertureAttr().Get() / self.camera.GetFocalLengthAttr().Get() / 2 / aspect)
        origin, basis = frame_transform("sun_earth_rotating", snapshot["states"], indices)
        margin = knob("OBS_FRAMING_MARGIN", 1.15)
        if name == "L2":
            point = self.framing_state(name)[:3]
            bound, framed = point_bound(
                basis.T @ (point - origin),
                FRAMING_TARGETS[name]["bodies"],
                snapshot["states"],
                indices,
                self.ref.radii,
                snapshot["active"],
                origin,
                lambda body: self.overlay.coordinates(body, "sun_earth_rotating"),
                minimum=knob("OBS_L2_FRAME_RADIUS_MIN_M", 1.0e9),
            )
            axes = [float(value) for value in str(knob("OBS_L2_VIEW_DIRECTION", "-0.6,-0.6,0.55")).split(",")]
            direction = basis @ unit(np.asarray(axes))
            target = point
        else:
            center, bound, framed = union_bound(FRAMING_TARGETS[name]["bodies"], snapshot["states"], indices, self.ref.radii, snapshot["active"])
            sun = snapshot["states"][indices["Sun"], :3]
            toward_sun = unit(sun - center)
            axes = [float(value) for value in str(knob("OBS_EARTH_TELESCOPES_VIEW_MIX", "0.75,0.45,0.45")).split(",")]
            direction = unit(axes[0] * toward_sun + axes[1] * basis[:, 1] + axes[2] * basis[:, 2])
            target = center
        distance = fit_distance(bound, fov, aspect, margin)
        self.activity.emit(
            "camera.region_framing",
            focus=name,
            framed=framed,
            bound_radius_m=float(bound),
            distance_m=float(distance),
            vertical_fov_rad=float(fov),
            aspect=aspect,
        )
        return {"target": np.asarray(target, dtype=float), "direction": direction, "distance": float(distance), "radius": float(bound), "framed": framed}

    def acquire_transport_hold(self, owner, reason):
        token = self.transport.hold(owner, reason)
        self.timeline.sync()
        return token

    def release_transport_hold(self, token):
        self.transport.release(token)
        self.timeline.sync()

    def provider_provenance(self):
        return {
            "source": "observatory.physics_service.ProcessPropagator",
            "configuration_sha256": sha256(self.root / "outputs/config.json"),
            "source_sha256": os.environ.get("OBS_SOURCE_SHA256"),
            "qualification": "existing orbital model and reference inputs; mission acceptance remains separately reported",
        }

    def provider_status(self):
        return {
            **self.physics.provider.status(),
            "transition_pending": getattr(self, "provider_transition", None) is not None,
            "native_required_active_bodies": ["Sun", "Earth", "Moon"],
            "native_required_kinematics": "sun_earth_rotating angular velocity",
            "external_transport": "packet_only; producer process is not supervised through MCP",
            "policy_access": "truth_label only; not a policy observation channel",
        }

    def require_builtin_owner(self, action):
        if self.physics.provider.mode != "builtin":
            raise RuntimeError(f"{action} requires the built-in orbital owner; explicitly release the external provider with a reseed epoch and reason")

    def check_provider_transition(self):
        if getattr(self, "provider_transition", None) is not None:
            raise RuntimeError("a physical ownership transition is already pending")
        if (
            self.playing
            or self.physics.future is not None
            or self.calendar_task is not None
            or self.capture_hold
            or self.transition
            or self.tour
            or self.flyover
            or getattr(self, "profiling_active", False)
        ):
            raise RuntimeError("pause and settle propagation, calendar, camera, tours and recording before changing physical ownership")
        if getattr(self, "recording", None) and self.recording.active:
            raise RuntimeError("stop the scientific sequence before changing physical ownership")
        current = asyncio.current_task()
        if any(not task.done() and task is not current for task in self.capture_tasks):
            raise RuntimeError("wait for other owned native operations before changing physical ownership")

    def validate_native_packet(self, packet):
        for name in ("Sun", "Earth", "Moon"):
            if packet.get("bodies", {}).get(name, {}).get("active") is not True:
                raise ValueError(f"native lighting, terrain and context require an active {name} state")
        if "angular_velocity_inertial_rad_s" not in packet.get("frame_kinematics", {}).get("sun_earth_rotating", {}):
            raise ValueError("native frame controls require explicit Sun-Earth rotating angular velocity")

    def apply_owner_snapshot(self):
        snapshot = self.physics.provider.snapshot()
        if snapshot["mode"] == "external":
            snapshot = immutable({**snapshot, "clock": self.ref.clock(snapshot["et"])})
        self.pause()
        self.apply_snapshot(snapshot)
        self.et = snapshot["et"]
        self.transport.accepted(self.et)
        self.timeline.sync()
        civil = coordinate(self.ref, self.et)
        self.day_slider.max = civil["days"]
        self.day_model.set_value(civil["day"])
        if "force_budget" not in snapshot and "forces" in self.tool_windows:
            self.force_panel.window.visible = False
        self._render()
        self.activity.emit("provider.native.applied", provider=self.provider_status(), epoch=serializable(snapshot["clock"]), scene_reopened=False)
        return {"provider": self.provider_status(), "epoch": serializable(snapshot["clock"]), "state_applied": True, "scene_reopened": False}

    def provider_offer(self, provider_id, version, session):
        return self.physics.provider.offer_external((provider_id, version, session))

    def provider_handoff(self, offer, packet):
        self.check_provider_transition()
        self.validate_native_packet(packet)

        async def transfer():
            try:
                receipt = await self.physics.provider.handoff(offer, packet, kind="packet_only")
                return {"receipt": receipt, **self.apply_owner_snapshot()}
            finally:
                self.provider_transition = None

        self.provider_transition = self.track_task(transfer(), "provider_handoff")
        return PendingAction(self.provider_transition, {"phase": "validating external state and draining the built-in owner"})

    def provider_publish(self, packet):
        self.validate_native_packet(packet)
        receipt = self.physics.provider.publish_external(packet)
        return {"receipt": receipt, **self.apply_owner_snapshot()}

    def provider_release(self, reason, utc=None, tdb_et=None):
        self.check_provider_transition()
        if sum(value is not None for value in (utc, tdb_et)) != 1:
            raise ValueError("release requires exactly one UTC or TDB reseed epoch")
        epoch = self.ref.epoch(utc) if utc is not None else float(tdb_et)
        if not np.isfinite(epoch) or not isinstance(reason, str) or not reason.strip():
            raise ValueError("release requires a finite epoch and an explicit reseed reason")

        async def reseed():
            try:
                receipt = await self.physics.provider.resume_builtin(
                    self.builtin_provider_identity(), lambda: ProcessPropagator(self.ref, self.root, self.activity), epoch, reason, self.provider_provenance()
                )
                return {"receipt": receipt, "continuity": False, **self.apply_owner_snapshot()}
            finally:
                self.provider_transition = None

        self.provider_transition = self.track_task(reseed(), "provider_release")
        return PendingAction(
            self.provider_transition,
            {"phase": "releasing external ownership and explicitly reseeding built-in dynamics", "continuity": False, "reason": reason},
        )

    def forces(self):
        from .force_panel import inspector_diagnostics

        budget = (
            serializable(self.snapshot["force_budget"])
            if "force_budget" in self.snapshot
            else {
                "available": False,
                "provider": self.provider_status(),
                "reason": "the active physical-state contract does not supply force diagnostics",
                "bodies": {},
            }
        )
        encounter = getattr(self, "encounter", None)
        if encounter:
            budget["inspector"] = inspector_diagnostics(encounter.packet, self.snapshot["et"], self.snapshot["branch"])
        return budget

    def dispatch(self, action, source="mcp", **params):
        def run(**values):
            from .inspectors import authoring_action_reason, physics_authoring_status

            reason = authoring_action_reason(action, values, physics_authoring_status(self))
            if reason:
                raise RuntimeError(reason)
            from .director import encounter_action_reason

            reason = encounter_action_reason(action, values, getattr(getattr(self, "encounter", None), "packet", None) or {})
            if reason:
                raise RuntimeError(reason)
            if solver_owned(getattr(self, "encounter", None)) and action in ("year", "mode", "reseed", "provider_handoff", "provider_release"):
                raise RuntimeError("stop the local encounter before replacing its world branch or selecting a different epoch scenario")
            if solver_owned(getattr(self, "encounter", None)) and action == "seek":
                raise RuntimeError("local encounter supports forward declared steps; stop it before an independent calendar seek")
            reason = startup_readiness_reason(self.first_frame, action, source)
            if reason:
                raise ActionRefused(reason)
            if self.calendar_task and not self.calendar_task.done() and action in ("seek", "year", "mode", "reseed", "step", "play"):
                raise RuntimeError("wait for the calendar trajectory update")
            if self.sub is None and action not in ("inspect", "script_editor", "encounter_recover"):
                raise RuntimeError(
                    "runtime update halted; inspect the Isaac console and use the applicable explicit recovery after correcting its reported error"
                )
            if (
                (self.capture_hold or self.recorder.busy)
                and source != "recorder"
                and action not in ("inspect", "script_editor", "record_sequence", "play", "pause", "reset")
            ):
                raise RuntimeError("wait for synchronized scientific capture to finish")
            if (
                getattr(self, "recording", None)
                and self.recording.active
                and source != "recorder"
                and action not in ("inspect", "script_editor", "record_sequence", "play", "pause", "reset")
            ):
                raise RuntimeError("stop the scientific sequence before changing its scene, epoch or camera")
            if getattr(self, "provider_transition", None) is not None and action not in ("inspect", "script_editor", "pause"):
                raise RuntimeError("wait for physical owner drainage and state application")
            if action not in self.actions:
                raise ValueError(f"unknown action {action}; available: {list(self.actions)}")
            if source not in ("film", "recorder") and self.film and action not in ("inspect", "script_editor", "film"):
                self.cancel_film(f"operator action: {action}")
            if source != "tour" and action in (
                "focus",
                "preset",
                "frame",
                "zoom",
                "orbit",
                "pan",
                "follow",
                "seek",
                "year",
                "mode",
                "reseed",
                "step",
                "flyover",
            ):
                self.cancel_tour(f"operator action: {action}")
            return self.actions[action](**values)

        return self.activity.action(action, source, params, run, self.state)

    def set_focus(self, target, preset="body", transition_s=None, ease=None, camera_path=None):
        Runtime.active_instance = self
        if target not in self.targets():
            if target == "VERITAS" and getattr(getattr(self, "encounter", None), "recorded", False):
                raise ValueError("VERITAS has no recorded state at this epoch; select an epoch between liftoff and the station arrival")
            raise ValueError(f"unknown or uninitialized focus {target}")
        if target in FRAMING_TARGETS:
            if not self.framing_active(target):
                raise ValueError(f"{target} frames {FRAMING_TARGETS[target]['anchor']}, which has no state at this epoch; select a covered epoch")
        elif target != "VERITAS" and not self.snapshot["active"][self.ref.indices[target]]:
            raise ValueError(f"{target} has no state at this epoch; select a covered epoch or propagate an initialized dynamics branch")
        previous = self.focus
        self.focus = target
        try:
            result = self.set_preset(preset, transition_s=transition_s, ease=ease, camera_path=camera_path)
        except Exception:
            self.focus = previous
            raise
        density = knob("OBS_SOLAR_FILTER_DENSITY", 4.0)
        if target == "Sun" and density > 0 and self.body_scale_view(target, preset) and getattr(self, "film", None) is None:
            # the photosphere clips white under any sunlit-surface exposure; a white-light solar filter attenuates sunny-sixteen by its optical density, independent of distance
            daylight_s = 1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0)
            exposure = self.set_exposure("custom", knob("OBS_EXPOSURE_FNUMBER", 16.0), knob("OBS_EXPOSURE_ISO", 100.0), daylight_s * 10.0 ** (-density))
            self.solar_filter_active = True
            renderer = str(knob("OBS_SUN_RENDERER", "pathtraced"))
            settings = carb.settings.get_settings()
            # RTX Real-Time renders the photosphere EDF as diffuse emission; only path tracing carries its limb law (D-302)
            if renderer in ("realtime", "pathtraced") and getattr(self, "solar_renderer_previous", None) is None:
                previous_mode = settings.get("/rtx/rendermode")
                self.set_renderer(renderer)
                if settings.get("/rtx/rendermode") != previous_mode:
                    self.solar_renderer_previous = previous_mode
            self.activity.emit(
                "camera.solar_filter", focus=target, preset=preset, optical_density=density, seconds=exposure["seconds"], linear_scale=exposure["linear_scale"], renderer=settings.get("/rtx/rendermode")
            )
            return result
        previous_mode = getattr(self, "solar_renderer_previous", None)
        if previous_mode is not None:
            self.solar_renderer_previous = None
            if carb.settings.get_settings().get("/rtx/rendermode") == {"realtime": "RealTimePathTracing", "pathtraced": "PathTracing"}.get(str(knob("OBS_SUN_RENDERER", "pathtraced"))):
                carb.settings.get_settings().set("/rtx/rendermode", previous_mode)
                self.invalidate_render_history("leaving the solar view")
                self.activity.emit("renderer.restored", mode=previous_mode, focus=target)
        if getattr(self, "solar_filter_active", False):
            self.solar_filter_active = False
            if self.exposure_mode == "custom":
                exposure = self.set_exposure("daylight")
                self.activity.emit("camera.daylight_exposure", focus=target, preset=preset, seconds=exposure["seconds"], focus_distance_au=exposure["focus_distance_au"], from_mode="solar_filter")
                return result
        # the daylight camera exposes for the sunlight at the body it looks at, so a new focus re-derives the shutter; the preset's own result (a pending blend) is returned untouched
        if getattr(self, "exposure_mode", "daylight") == "daylight" and target != previous:
            exposure = self.set_exposure("daylight")
            self.activity.emit("camera.daylight_exposure", focus=target, seconds=exposure["seconds"], focus_distance_au=exposure["focus_distance_au"])
        elif self.exposure_mode == "dark_sky" and self.body_scale_view(target, preset) and getattr(self, "film", None) is None and knob("OBS_FOCUS_DAYLIGHT_EXPOSURE", 1):
            # the star exposure clipped a sunlit spacecraft or planet to white (session d51090cf); a body-scale view exposes for its sunlight, films keep their own exposure
            exposure = self.set_exposure("daylight")
            self.activity.emit("camera.daylight_exposure", focus=target, preset=preset, seconds=exposure["seconds"], focus_distance_au=exposure["focus_distance_au"], from_mode="dark_sky")
        return result

    @staticmethod
    def body_scale_view(target, preset):
        """A view whose frame a sunlit body or spacecraft fills, as against the overviews, star views and orbit contexts the dark-sky camera serves."""
        return target not in FRAMING_TARGETS and preset not in ("solar_overview", "solar_system", "sky") and not str(preset).startswith("orbit_")

    def transition_duration(self, route, start_distance, end_distance, requested=None):
        """Scale a camera blend to the route it travels relative to the closer standoff, or honor an explicit request."""
        if requested is not None:
            requested = float(requested)
            if not np.isfinite(requested) or requested <= 0:
                raise ValueError("transition_s must be a positive number of seconds")
            return requested
        base = knob("OBS_CAMERA_TRANSITION_S", 2.5)
        floor = knob("OBS_CAMERA_TRANSITION_MIN_S", 1.0)
        ceiling = knob("OBS_CAMERA_TRANSITION_MAX_S", 10.0)
        if not 0 < floor <= base <= ceiling:
            raise ValueError("camera transition knobs must satisfy 0 < min <= base <= max")
        scale = max(min(float(start_distance), float(end_distance)), knob("OBS_CAMERA_ROUTE_SCALE_FLOOR_M", 1.0))
        stretch = 1.0 + knob("OBS_CAMERA_TRANSITION_DISTANCE_GAIN", 1.0) * math.log10(1.0 + route.length / scale)
        return float(min(max(base * stretch, floor), ceiling))

    def camera_presets(self):
        from .telescope_views import PRESETS

        return list(dict.fromkeys([*self.config["presets"], *PRESETS, "inspector_camera", "inspector_chase", "inspector_overview"]))

    def encounter_camera_pose(self, snapshot=None, packet=None):
        from .telescope_views import encounter_pose

        snapshot = self.snapshot if snapshot is None else snapshot
        packet = self.encounter.target_state() if packet is None else packet
        name = self.encounter.target
        index = self.ref.indices[name]
        if not snapshot["active"][index]:
            raise ValueError("the encounter overview requires an active inspection target")
        if packet["et"] != snapshot["et"] or packet["environment_branch"] != snapshot["branch"]:
            raise ValueError("the encounter overview requires one coherent physical epoch and branch")
        width, height = self.view.resolution
        aspect = width / height
        fov = 2 * np.arctan(self.camera.GetHorizontalApertureAttr().Get() / self.camera.GetFocalLengthAttr().Get() / 2 / aspect)
        pose = encounter_pose(self.telescope_geometry(name), snapshot["states"][index, :3], snapshot["orientations"][name], packet, fov, aspect)
        pose["metadata"].update(
            target=name,
            inspector=packet["name"],
            epoch_tdb_s=float(packet["et"]),
            surface_clearance_bound_m=packet.get("safety", {}).get("surface_clearance_bound_m"),
        )
        return pose

    def telescope_geometry(self, name):
        from .telescope_views import describe_target

        cache = getattr(self, "telescope_descriptors", {})
        if name not in cache:
            cache[name] = describe_target(self.stage, f"/World/Bodies/{name}/MetersToStage/GeometryAlignment")
            self.telescope_descriptors = cache
        return cache[name]

    def transition_start_pose(self, preset, sky_tracking):
        """Preserve the displayed pose when a route changes its delayed physical follow frame."""
        initial = (self.eye.copy(), self.target.copy(), self.rotation.copy())
        if not getattr(self, "display_status", {}).get("presentation_only", False):
            return initial
        before, after = self.snapshot, self.display_snapshot
        overview = preset == "inspector_overview"
        anchor = (
            self.encounter.target if overview
            else "Sun" if preset in ("solar_overview", "solar_system")
            else {"heliocentric": "Sun", "earth": "Earth", "moon": "Moon", "sun_earth_rotating": "Earth", "barycentric": None}[self.frame]
            if preset.startswith("orbit_") else self.focus
        )
        orientation = np.eye(3)
        if anchor is None:
            a = b = np.zeros(3)
        elif anchor == "VERITAS":
            source, destination = self.encounter.packet, self.display_packet
            if source is None or destination is None:
                return initial
            a, b = np.asarray(source["body_state"][:3]), np.asarray(destination["body_state"][:3])
            if preset.startswith("inspector_"):
                orientation = np.asarray(destination["body_to_inertial"]) @ np.asarray(source["body_to_inertial"]).T
        elif anchor in FRAMING_TARGETS:
            a, b = self.framing_state(anchor, before)[:3], self.framing_state(anchor, after)[:3]
        else:
            index = self.ref.indices[anchor]
            a, b = before["states"][index, :3], after["states"][index, :3]
            if overview or preset in ("surface", "north_pole", "south_pole") or (preset == "sky" and sky_tracking == "registered_boresight"):
                orientation = after["orientations"].get(anchor, np.eye(3)) @ before["orientations"].get(anchor, np.eye(3)).T
            from .telescope_views import PRESETS, tracking_basis

            if preset in PRESETS:
                solar = self.ref.indices["Sun"]
                old = before["states"][index] - before["states"][solar]
                new = after["states"][index] - after["states"][solar]
                orientation = (
                    tracking_basis(preset, after["orientations"][anchor], new[:3], new[3:])
                    @ tracking_basis(preset, before["orientations"][anchor], old[:3], old[3:]).T
                )
                geometry = self.telescope_geometry(anchor)
                offset = (np.asarray(geometry["minimum_m"]) + np.asarray(geometry["maximum_m"])) / 2
                a = a + before["orientations"][anchor] @ offset
                b = b + after["orientations"][anchor] @ offset
        return inverse_follow_pose(self.display_eye, self.display_target, self.display_rotation, a, b, orientation)

    def set_preset(self, preset, longitude=None, latitude=None, altitude_m=None, ra_deg=None, dec_deg=None, transition_s=None, ease=None, camera_path=None):
        from .telescope_views import PRESETS, telescope_pose

        if transition_s is not None and (not isinstance(transition_s, (int, float)) or isinstance(transition_s, bool) or transition_s <= 0):
            raise ValueError("transition_s must be a positive number of seconds")
        if camera_path is not None and preset not in ("inspector_camera", "inspector_chase"):
            raise ValueError("camera_path selects a mounted camera only for the inspector camera and chase views")
        if ease is not None and ease not in EASE_CURVES:
            raise ValueError(f"ease must be one of {EASE_CURVES}")
        if preset not in self.camera_presets():
            raise ValueError(f"unknown camera preset {preset}")
        if preset != "inspector_camera" and getattr(self, "inspector_camera_defaults", None):
            for getter, value in self.inspector_camera_defaults.items():
                getattr(self.camera, getter)().Set(value)
            self.inspector_camera_defaults = None
        if self.focus in self.ref.crafts and preset == "body":
            preset = "body_inspection"
        if preset in PRESETS and self.focus not in self.ref.crafts:
            raise ValueError("Select a reconstructed telescope before choosing its inspection view")
        inspector = self.focus == "VERITAS"
        framing = self.focus in FRAMING_TARGETS
        if preset.startswith("inspector_") and not inspector:
            raise ValueError("initialize and select VERITAS before choosing an inspector camera")
        if framing and preset not in ("body", "solar_overview", "solar_system"):
            raise ValueError(f"{self.focus} is a framing target; it offers its own framed view, the solar overview and the solar system view")
        packet = self.encounter.target_state() if inspector else None
        i = None if inspector or framing else self.ref.indices[self.focus]
        if framing and not self.framing_active(self.focus):
            raise ValueError(f"{self.focus} frames {FRAMING_TARGETS[self.focus]['anchor']}, which has no state at this epoch; select a covered epoch")
        if (
            not inspector
            and not framing
            and not self.snapshot["active"][i]
            and preset not in ("solar_overview", "solar_system")
            and not preset.startswith("orbit_")
        ):
            raise ValueError(f"{self.focus} has no state at this epoch; select a covered epoch before choosing this view")
        region = self.framing_pose(self.focus) if framing and preset == "body" else None
        center = np.array(packet["body_state"][:3]) if inspector else self.framing_state(self.focus)[:3] if framing else self.snapshot["states"][i, :3]
        radius = (
            max(np.linalg.norm(np.array(packet["body_bounds_m"]), axis=1))
            if inspector
            else region["radius"]
            if region is not None
            else max(self.ref.radii[self.ref.indices[FRAMING_TARGETS[self.focus]["anchor"]]])
            if framing
            else max(self.ref.radii[i])
        )
        if self.focus in self.ref.crafts:
            from .telescope_views import bounds_corners

            radius = float(np.max(np.linalg.norm(bounds_corners(self.telescope_geometry(self.focus)), axis=1)))
        basis = np.array(packet["body_to_inertial"]) if inspector else self.snapshot["orientations"].get(self.focus, np.eye(3))
        sun = self.snapshot["states"][self.ref.indices["Sun"], :3]
        toward_sun = unit(sun - center) if self.focus != "Sun" else np.array([1.0, 0, 0])
        direction = unit(toward_sun + np.array([0, 0, 0.5]))
        distance = radius * knob("OBS_BODY_CAMERA_RADII", 3.5)
        target = center.copy()
        telescope = None
        sky_tracking = None
        if region is not None:
            target = region["target"].copy()
            center = region["target"].copy()
            direction = region["direction"]
            distance = region["distance"]
        elif preset == "inspector_overview":
            telescope = self.encounter_camera_pose(packet=packet)
            end_eye = telescope["eye"]
            target = telescope["target"]
            distance = telescope["distance_m"]
            self.activity.emit("camera.encounter_framing", **telescope["metadata"])
        elif preset in ("inspector_camera", "inspector_chase"):
            from .veritas_asset import camera_engineering

            cameras = list((getattr(self.encounter, "receipt", None) or {}).get("cameras") or [])
            if camera_path is not None and str(camera_path) not in cameras:
                raise ValueError(f"camera_path must name a mounted camera of the composed inspector: {cameras}")
            sensor_path = str(camera_path) if camera_path is not None else cameras[0] if cameras else None
            engineering = self.encounter.mounted_engineering()
            mount = engineering["camera"]["mounts"][0]
            if sensor_path is not None:
                engineering = camera_engineering(engineering, sensor_path)
                mount = next(row for row in engineering["camera"]["mounts"] if row["name"] == sensor_path.rsplit("/", 1)[-1])
            sensor_rotation = basis @ np.array(mount["camera_to_body_rotation"])
            end_eye = center + basis @ np.array(mount["position_body_m"])
            if preset == "inspector_chase":
                end_eye -= basis[:, 1] * radius * knob("OBS_INSPECTOR_CHASE_RADII", 6.0)
            target = end_eye - sensor_rotation[:, 2] * engineering["camera"]["resolved"]["focus_distance_m"]
            telescope = {"eye": end_eye, "target": target, "up": sensor_rotation[:, 1], "distance_m": float(np.linalg.norm(target - end_eye))}
            if preset == "inspector_camera":
                if sensor_path is None:
                    raise RuntimeError("compose the inspector before choosing a mounted camera view")
                if not getattr(self, "inspector_camera_defaults", None):
                    self.inspector_camera_defaults = {
                        getter: getattr(self.camera, getter)().Get()
                        for getter in (
                            "GetFocalLengthAttr",
                            "GetHorizontalApertureAttr",
                            "GetVerticalApertureAttr",
                            "GetExposureFStopAttr",
                            "GetExposureIsoAttr",
                            "GetExposureTimeAttr",
                        )
                    }
                sensor = UsdGeom.Camera(self.stage.GetPrimAtPath(sensor_path))
                self.camera.GetFocalLengthAttr().Set(sensor.GetFocalLengthAttr().Get())
                self.camera.GetHorizontalApertureAttr().Set(sensor.GetHorizontalApertureAttr().Get())
                self.camera.GetVerticalApertureAttr().Set(sensor.GetVerticalApertureAttr().Get())
                for getter in ("GetExposureFStopAttr", "GetExposureIsoAttr", "GetExposureTimeAttr"):
                    getattr(self.camera, getter)().Set(getattr(sensor, getter)().Get())
            self.activity.emit(
                "camera.inspector",
                preset=preset,
                camera_path=sensor_path,
                mount=mount,
                qualification="mounted geometric camera view; calibrated sensor outputs require the sensor recorder",
            )
        elif preset in PRESETS:
            width, height = self.view.resolution
            aspect = width / height
            fov = 2 * np.arctan(self.camera.GetHorizontalApertureAttr().Get() / self.camera.GetFocalLengthAttr().Get() / 2 / aspect)
            relative = self.snapshot["states"][i] - self.snapshot["states"][self.ref.indices["Sun"]]
            telescope = telescope_pose(preset, self.telescope_geometry(self.focus), center, basis, relative[:3], relative[3:], fov, aspect)
            end_eye = telescope["eye"]
            target = telescope["target"]
            distance = telescope["distance_m"]
            self.activity.emit("camera.telescope_framing", focus=self.focus, **telescope["metadata"])
        elif preset in ("solar_overview", "solar_system"):
            target = sun.copy()
            distance = self.config["physical_constants"]["au_m"] * knob("OBS_SOLAR_OVERVIEW_AU", 2.7)
            if preset == "solar_system":
                # the outermost active body's orbit is fitted to the working window aspect, so the whole system reads on a wide or a tall viewport alike
                from .orbit_framing import fit_distance

                outermost = float(max(np.linalg.norm(self.snapshot["states"][self.snapshot["active"], :3] - sun, axis=1)))
                width, height = self.view.resolution
                aspect = width / height
                fov = 2 * np.arctan(self.camera.GetHorizontalApertureAttr().Get() / self.camera.GetFocalLengthAttr().Get() / 2 / aspect)
                distance = fit_distance(outermost, fov, aspect, knob("OBS_SOLAR_SYSTEM_MARGIN", 1.15))
                self.activity.emit(
                    "camera.solar_system_framing", outermost_m=outermost, distance_m=float(distance), vertical_fov_rad=float(fov), aspect=float(aspect)
                )
            direction = unit([0, -1, 0.7])
        elif preset.startswith("orbit_"):
            from .orbit_framing import context_bound, fit_distance

            target, frame_basis = frame_transform(self.frame, self.snapshot["states"], self.ref.indices)
            designs = (
                [{"body": record["body"], "points": record["data"][self.frame]} for record in self.design_paths.records] if self.design_paths_visible else []
            )
            bound, targets = context_bound(
                self.encounter.target if inspector else self.focus,
                self.snapshot["states"],
                self.ref.indices,
                self.ref.radii,
                self.snapshot["active"],
                target,
                self.overlay.coordinates,
                designs,
            )
            width, height = self.view.resolution
            aspect = width / height
            fov = 2 * np.arctan(self.camera.GetHorizontalApertureAttr().Get() / self.camera.GetFocalLengthAttr().Get() / 2 / aspect)
            distance = fit_distance(bound, fov, aspect, knob("OBS_ORBIT_CONTEXT_MARGIN", 1.05))
            self.activity.emit(
                "camera.orbit_framing",
                focus=self.focus,
                frame=self.frame,
                targets=targets,
                bound_radius_m=bound,
                distance_m=distance,
                vertical_fov_rad=fov,
                aspect=aspect,
                complete_retained_paths=True,
            )
            direction = frame_basis @ unit({"orbit_top": [0, 0, 1], "orbit_side": [0, -1, 0], "orbit_oblique": [0, -1, 0.7]}[preset])
        elif preset == "north_pole":
            direction = basis[:, 2]
        elif preset == "south_pole":
            direction = -basis[:, 2]
        elif preset == "limb":
            distance = radius * knob("OBS_LIMB_CAMERA_RADII", 1.35)
            target = center + basis[:, 2] * radius * knob("OBS_LIMB_TARGET_RADII", 0.75)
        elif preset == "terminator":
            direction = unit(np.cross(toward_sun, basis[:, 2]))
        elif preset == "surface":
            if self.focus not in ("Earth", "Moon"):
                raise ValueError("measured terrain flyover requires Earth or Moon")
            if not self.terrain.ready:
                raise RuntimeError("wait for measured terrain readiness before selecting a surface view")
            local_sun = basis.T @ toward_sun
            lon = float(np.degrees(np.arctan2(local_sun[1], local_sun[0]))) if longitude is None else float(longitude)
            lat = float(np.degrees(np.arctan2(local_sun[2], np.hypot(local_sun[0], local_sun[1])))) if latitude is None else float(latitude)
            altitude = knob("OBS_SURFACE_ALTITUDE_M", 100000.0) if altitude_m is None else float(altitude_m)
            if not np.isfinite([lon, lat, altitude]).all() or not -90 <= lat <= 90 or altitude <= 0:
                raise ValueError("surface view requires finite longitude, latitude within the poles and positive altitude")
            model = self.terrain.factory.models[self.focus]
            point = model.coordinates(lon, lat)
            if self.focus == "Earth" and self.terrain.factory.classify(lon, lat) == 0:
                from .terrain import geodetic_xyz

                point = geodetic_xyz(lon, lat, model.geoid.sample(lon, lat), model.a, model.inverse_flattening)
            normal = unit(
                np.array([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))])
            )
            target = center + basis @ point
            surface_eye = target + basis @ normal * altitude
            direction = unit(surface_eye - center)
            distance = np.linalg.norm(surface_eye - center)
            self.surface_location = {"body": self.focus, "longitude": lon, "latitude": lat, "altitude_m": altitude}
            self.activity.emit(
                "camera.surface_target",
                body=self.focus,
                longitude_deg=lon,
                latitude_deg=lat,
                altitude_above_source_m=altitude,
                selection="subsolar measured surface" if longitude is None and latitude is None else "explicit surface coordinates",
            )
        elif preset == "sky":
            from .frames import sky_pose, source_directions

            if (ra_deg is None) != (dec_deg is None):
                raise ValueError("sky pointing requires both ICRS right ascension and declination")
            if ra_deg is not None:
                if not np.isfinite([ra_deg, dec_deg]).all() or abs(dec_deg) > 90:
                    raise ValueError("sky coordinates must be finite with declination inside the celestial poles")
                direction = self.ref.sky_rotation() @ source_directions([ra_deg], [dec_deg])[0]
            elif self.focus in self.ref.crafts:
                from .telescope_views import telescope_sky_pose

                telescope = telescope_sky_pose(self.telescope_geometry(self.focus), center, basis)
                direction = -telescope["rotation"][:, 2]
                sky_tracking = "registered_boresight"
                self.activity.emit("camera.telescope_boresight", focus=self.focus, **telescope["metadata"])
            else:
                direction = -toward_sun
            if telescope is None:
                end_eye, target = sky_pose(center, radius, direction, knob("OBS_SKY_OBSERVER_RADII", 3.0), radius * knob("OBS_SKY_LOOK_RADII", 3.0))
            else:
                end_eye, target = telescope["eye"], telescope["target"]
            distance = float(np.linalg.norm(end_eye - center))
            icrs = self.ref.sky_rotation().T @ direction
            self.activity.emit(
                "camera.sky_target",
                body=self.focus,
                ra_deg=float(np.degrees(np.arctan2(icrs[1], icrs[0])) % 360),
                dec_deg=float(np.degrees(np.arcsin(icrs[2]))),
                observer="geometric navigation camera",
                pointing=sky_tracking or "inertial direction",
                body_behind_camera=True,
            )
        if preset != "sky" and telescope is None:
            end_eye = (
                center + direction * distance
                if preset not in ("solar_overview", "solar_system", "orbit_top", "orbit_side", "orbit_oblique")
                else target + direction * distance
            )
        from .camera_guard import surface_radius_bound
        from .camera_route import CameraRoute

        models = self.terrain.factory.models if self.terrain.ready else {}
        obstacles = [
            {
                "name": body["name"],
                "center": self.snapshot["states"][index, :3],
                "radius": surface_radius_bound(self.ref.radii[index], models.get(body["name"])),
            }
            for index, body in enumerate(self.ref.bodies)
            if "spice_id" in body and self.snapshot["active"][index]
        ]
        if self.focus in self.ref.crafts:
            from .telescope_views import bounds_corners

            corners = bounds_corners(self.telescope_geometry(self.focus))
            bound_center = (corners.min(axis=0) + corners.max(axis=0)) / 2
            obstacles.append(
                {"name": self.focus, "center": center + basis @ bound_center, "radius": float(np.max(np.linalg.norm(corners - bound_center, axis=1)))}
            )
        if preset == "inspector_overview":
            from .telescope_views import bounds_corners

            name = self.encounter.target
            index = self.ref.indices[name]
            for label, description, position, attitude in (
                (name, self.telescope_geometry(name), self.snapshot["states"][index, :3], self.snapshot["orientations"][name]),
                ("VERITAS", {"minimum_m": packet["body_bounds_m"][0], "maximum_m": packet["body_bounds_m"][1]}, center, basis),
            ):
                corners = bounds_corners(description)
                bound_center = (corners.min(axis=0) + corners.max(axis=0)) / 2
                obstacles.append(
                    {"name": label, "center": position + attitude @ bound_center, "radius": float(np.max(np.linalg.norm(corners - bound_center, axis=1)))}
                )
        start_eye, start_target, start_rotation = self.transition_start_pose(preset, sky_tracking)
        route = CameraRoute(start_eye, end_eye, obstacles)
        duration = self.transition_duration(route, np.linalg.norm(start_eye - start_target), np.linalg.norm(end_eye - target), transition_s)
        orientation = CameraOrientation(route, start_target, target, start_rotation, telescope["up"] if telescope is not None else [0, 0, 1])
        superseded = self.transition["name"] if getattr(self, "transition", None) else None
        self.cancel_transition()
        self.eye, self.target, self.rotation = start_eye, start_target, start_rotation
        self.previous_guard_eye = start_eye.copy()
        self.camera_owned = True
        self.follow_enabled = True
        self.encounter_overview_autofit = preset == "inspector_overview"
        future = asyncio.get_event_loop().create_future()
        arc_center = (
            target.copy() if preset in ("solar_overview", "solar_system", "orbit_top", "orbit_side", "orbit_oblique", "inspector_overview") else center.copy()
        )
        self.transition = {
            "start": time.perf_counter(),
            "duration": duration,
            "eye0": self.eye.copy(),
            "target0": self.target.copy(),
            "eye1": end_eye,
            "target1": target,
            "arc_center": arc_center,
            "name": preset,
            "future": future,
            "ease": ease or knob("OBS_CAMERA_EASE", "smoothstep"),
        }
        self.transition["route"] = route
        self.transition["route_fraction"] = 0.0
        self.transition["orientation"] = orientation
        if telescope is not None:
            self.transition.update(up0=self.rotation[:, 1].copy(), up1=telescope["up"])
        self.activity.emit(
            "camera.route",
            preset=preset,
            focus=self.focus,
            segments=len(self.transition["route"].segments),
            detours=self.transition["route"].detours,
            route_length_m=float(route.length),
            duration_s=duration,
            blend_from="current displayed pose",
            superseded_transition=superseded,
            physical_state_changed=False,
        )
        self.preset = preset
        self.sky_tracking = sky_tracking
        return PendingAction(future, {"target": self.focus, "preset": preset, "distance_m": float(distance), "duration_s": duration})

    def cancel_transition(self):
        if getattr(self, "transition", None):
            future = self.transition.get("future")
            if future and not future.done():
                future.cancel()
        self.transition = None

    def set_frame(self, frame):
        if frame not in self.config["frames"]:
            raise ValueError(f"unknown frame {frame}")
        self.frame = frame
        return {"frame": frame, "camera_pose_preserved": True}

    def play(self):
        encounter = getattr(self, "encounter", None)
        if encounter and encounter.packet and encounter.packet["status"] != "running":
            raise RuntimeError("encounter has reached a terminal condition; reset or stop it before advancing the world")
        if encounter is not None:
            encounter.verify_geometry()
        self.require_builtin_owner("play")
        if not self.playing and not getattr(self, "display_draining", False):
            packet = getattr(encounter, "packet", None)
            self.display_buffer.push(self.snapshot, packet, discontinuity="playback resumed after pause")
            self.display_source = (self.snapshot, packet)
        self.display_draining = False
        self.playing = True
        self.transport.set_playing(True, "operator")
        self.timeline.sync()
        return self.transport_status()

    def pause(self):
        status = getattr(self, "display_status", {})
        delayed = bool(status.get("presentation_only") and float(status.get("epoch_age_s", 0.0)) > 0.0)
        pending = self.physics.future is not None or bool(getattr(getattr(self, "encounter", None), "busy", False))
        self.display_draining = bool((self.playing or getattr(self, "display_draining", False)) and (delayed or pending))
        self.playing = False
        self.transport.set_playing(False, "operator")
        self.timeline.sync()
        return self.transport_status()

    def set_rate(self, value):
        if solver_owned(getattr(self, "encounter", None)) and float(value) < 0:
            raise ValueError("local encounter reverse playback requires recorded composed checkpoints; no backward force integration is permitted")
        result = self.transport.set_rate(value)
        self.rate = self.transport.rate
        return result

    def require_calendar(self, epoch):
        if coordinate(self.ref, epoch)["year"] != self.year and not getattr(self, "calendar_worker_source_verified", True):
            raise RuntimeError(
                "this preserved worker has an older trajectory generator; prepare and explicitly adopt a verified v2 manifest for the selected year before seeking across years; the current physical state is retained"
            )

    def seek(self, day=None, utc=None, tdb_et=None):
        self.require_builtin_owner("seek")
        if sum(value is not None for value in (day, utc, tdb_et)) != 1:
            raise ValueError("provide exactly one UTC epoch, calendar day offset or TDB ephemeris second")
        if self.physics.future is not None:
            raise RuntimeError("wait for the pending physical snapshot to be applied before seeking")
        if tdb_et is not None:
            et = float(tdb_et)
            if not np.isfinite(et):
                raise ValueError("TDB ephemeris seconds must be finite")
        elif utc is not None:
            et = self.ref.epoch(utc)
        else:
            et = day_epoch(self.ref, self.year, day)
        return self._seek_epoch(et)

    def _seek_epoch(self, et, via=None):
        """Request the world at et, passing through the strictly increasing via epochs first within the same worker exchange."""
        self.require_calendar(et)
        if not any(hold["owner"] == "scientific_sequence" for hold in self.transport.holds.values()):
            self.pause()
        self.et = et
        self.pending_display_discontinuity = "operator seek"
        span = abs(et - float(self.snapshot["et"]))
        limit = float(knob("OBS_SEEK_REFERENCE_SPAN_S", 31557600.0))
        if self.physics.mode == "dynamics" and span > limit:
            # a calendar jump is navigation, not physics: integrating years of force model to reach it would hold the session (a 9.5 year jump on session af1ea420 never
            # returned), and the bodies a jump shows are on their reference anyway (planets always, spacecraft while covered, D-344); the jump lands in reference mode and says so
            self.physics.mode = "reference"
            self.activity.emit(
                "physics.reference_jump",
                requested_epoch=self.ref.clock(et),
                span_s=span,
                limit_s=limit,
                reason="a seek longer than the reference-jump span switches the solver owner to labeled source-ephemeris replay; Dynamics restores active integration",
            )
        if self.physics.mode == "dynamics" and et < self.physics.seed_et:
            self.activity.emit(
                "physics.branch.warning",
                previous_branch=self.snapshot["branch"],
                previous_seed=self.ref.clock(self.snapshot["branch_seed_et"]),
                requested_epoch=self.ref.clock(et),
                reason="requested epoch precedes this branch; initialize a separate reference-seeded branch at the selected epoch, not reverse physical integration",
            )
            if via:
                raise ValueError("a chained step cannot cross the branch seed; reseed at the earlier epoch first")
            future = self.physics.initialize(et, reason="operator seek precedes current branch seed")
        else:
            self.physics.request(et, via)
            future = self.physics.future
        self.transport.submitted(et)
        details = {"epoch": self.ref.clock(et)}
        if via:
            details["chained_substeps"] = len(via) + 1
        return self.pending_snapshot(future, "seek", details)

    def pending_snapshot(self, future, action, details):
        applied_event = asyncio.Event()
        self.snapshot_applied[future] = applied_event

        async def applied():
            app = omni.kit.app.get_app()
            reported = time.perf_counter()
            while not applied_event.is_set():
                if self.sub is None:
                    raise RuntimeError("runtime halted before applying the requested physical state")
                if future.done():
                    future.result()
                await app.next_update_async()
                if time.perf_counter() - reported >= knob("OBS_ACTION_PROGRESS_INTERVAL_S", 0.5):
                    reported = time.perf_counter()
                    self.activity.progress(
                        asyncio.current_task(),
                        phase="preparing calendar trajectories" if self.calendar_task else "waiting for physical snapshot",
                        requested_epoch=details.get("epoch", details.get("seed_epoch")),
                        worker_pid=self.physics.process.pid,
                    )
            result = future.result()
            civil = coordinate(self.ref, result["et"])
            self.day_model.set_value(civil["day"])
            return {
                "epoch": result["clock"],
                "calendar": civil,
                "branch": result["branch"],
                "branch_seed": self.ref.clock(result["branch_seed_et"]),
                "state_applied": True,
            }

        task = self.track_task(applied(), action)
        task.add_done_callback(lambda _: self.snapshot_applied.pop(future, None))
        return PendingAction(task, details)

    def prefetch_calendar(self):
        """Ask the worker for the neighbouring years' path bundles while the current year plays, so a crossing applies a bundle already in hand instead of holding the snapshot for one (OBS_CALENDAR_PREFETCH)."""
        self.calendar_prefetch_year = self.year
        if not knob("OBS_CALENDAR_PREFETCH", 1):
            return
        for year, future in list(self.calendar_prefetch.items()):
            if abs(year - self.year) > 1 and future.done():
                self.calendar_prefetch.pop(year)
                if future.exception() is not None:
                    self.activity.emit("calendar.prefetch.warning", year=year, error=f"{type(future.exception()).__name__}: {future.exception()}")
        start, end = self.ref.kernel_coverage()
        for year in (self.year + 1, self.year - 1):
            if year in self.calendar_prefetch or not (start <= self.ref.epoch(f"{year}-01-01T00:00:00") and self.ref.epoch(f"{year + 1}-01-01T00:00:00") <= end):
                continue
            try:
                self.calendar_prefetch[year] = self.physics.prefetch_paths(year)
            except RuntimeError as exc:
                self.activity.emit("calendar.prefetch.warning", year=year, error=str(exc))
                return
        self.activity.emit("calendar.prefetch", year=self.year, neighbours=sorted(self.calendar_prefetch))

    def set_year(self, value):
        self.require_builtin_owner("year")
        if isinstance(value, bool) or int(value) != value:
            raise ValueError("calendar year must be an integer")
        value = int(value)
        candidate = self.ref.epoch(f"{value}-01-01T00:00:00")
        # a year outside the loaded kernels is refused with the covered span named, not with the kernel's own traceback (owner typed 20267 on 2026-09-22)
        start, end = self.ref.kernel_coverage()
        if not start <= candidate <= end:
            raise ValueError(
                f"year {value} is outside the loaded ephemeris coverage {self.ref.clock(start)['utc'][:10]} to {self.ref.clock(end)['utc'][:10]}; the clock is unchanged"
            )
        self.ref.states(candidate)
        self.ref.orientations(candidate)
        if self.physics.future is not None:
            raise RuntimeError("wait for the pending physical snapshot before changing the calendar")
        return self.seek(tdb_et=candidate)

    def poll_snapshot(self):
        future = self.physics.future
        if future is None or not future.done():
            return
        snapshot = future.result()
        lease = self.physics.lease
        civil = coordinate(self.ref, snapshot["et"])
        if getattr(self, "encounter", None):
            try:
                if not self.encounter.prepare_snapshot(snapshot):
                    return
            except BaseException as exc:
                self.encounter_failure = {"future": future, "lease": lease, "error": f"{type(exc).__name__}: {exc}", "candidate_et": snapshot["et"]}
                raise
        # the intermediate worlds of a chained step were consumed by the solver above; the accepted world records only their epochs
        chain = snapshot.pop("intermediate_snapshots", None)
        if chain:
            snapshot["chained_epochs_tdb_s"] = [float(row["et"]) for row in chain]
        if civil["year"] != self.year:
            if self.calendar_task is None:
                prefetched = self.calendar_prefetch.pop(civil["year"], None)
                if prefetched is not None and not (prefetched.done() and prefetched.exception() is not None):
                    self.calendar_task = self.physics.adopt_auxiliary(prefetched)
                    self.activity.emit("calendar.prefetch_used", year=civil["year"], ready=prefetched.done())
                else:
                    self.calendar_task = self.physics.paths(civil["year"])
                self.activity.emit(
                    "calendar.preparing",
                    current_year=self.year,
                    requested_year=civil["year"],
                    displayed_epoch=serializable(self.snapshot["clock"]),
                    requested_epoch=serializable(snapshot["clock"]),
                    worker_pid=self.physics.process.pid,
                )
            if not self.calendar_task.done():
                return
            manifest = self.physics.complete_auxiliary(self.calendar_task)
            if manifest.get("schema") != "observatory-reference-paths-v2":
                raise ValueError(
                    "trajectory generator did not return the required v2 frame-aware contract; retain the current state and prepare a verified trajectory artifact"
                )
            if manifest["year"] != civil["year"]:
                raise ValueError("prepared calendar does not match the pending physical epoch")
            self.overlay.load_paths(manifest)
            self.year = civil["year"]
            self.year_model.set_value(self.year)
            self.day_slider.max = civil["days"]
            self.day_model.set_value(civil["day"])
            self.calendar_task = None
            self.activity.emit("calendar.applied", year=self.year, trajectory_manifest=manifest, epoch=serializable(snapshot["clock"]))
        encounter = getattr(self, "encounter", None)
        token = encounter.commit_snapshot(snapshot) if encounter else None
        try:
            accepted = self.physics.accept(snapshot, lease, future)
        except BaseException:
            if encounter:
                encounter.restore_committed(token)
            raise
        try:
            self.apply_snapshot(accepted)
            reason = getattr(self, "pending_display_discontinuity", False)
            self.display_buffer.push(accepted, encounter.packet if encounter else None, discontinuity=reason)
            self.display_source = (accepted, encounter.packet if encounter else None)
            if reason:
                self.invalidate_render_history(reason)
                self.pending_display_discontinuity = False
        except BaseException:
            self.snapshot = accepted
            self.transport.accepted(accepted["et"])
            self.et = accepted["et"]
            raise
        if encounter and encounter.packet and token[0] and (token[0]["phase"] != encounter.packet["phase"] or encounter.packet["status"] != "running"):
            self.activity.emit("encounter.phase", previous=token[0]["phase"], state=encounter.state())
        if civil["year"] != coordinate(self.ref, self.transport.epoch)["year"]:
            self.configure_timeline_range()
        self.transport.accepted(self.snapshot["et"])
        self.et = self.snapshot["et"]
        self.timeline.sync()
        applied_event = self.snapshot_applied.pop(future, None)
        if applied_event is not None:
            applied_event.set()
        if self.calendar_prefetch_year != self.year:
            self.prefetch_calendar()
        self.activity.emit("physics.snapshot", et=self.snapshot["et"], branch=self.snapshot["branch"], solver_elapsed_s=self.snapshot["elapsed_s"])
        if encounter and encounter.packet and encounter.packet["status"] != "running":
            self.pause()

    def set_mode(self, mode):
        if mode not in ("dynamics", "reference"):
            raise ValueError("mode must be dynamics or reference")
        if self.physics.future is not None:
            raise RuntimeError("wait for the pending physical snapshot before changing the solver owner")
        self.physics.mode = mode
        return self.seek(tdb_et=self.snapshot["et"])

    def reseed(self):
        self.require_builtin_owner("reseed")
        if self.physics.future is not None:
            raise RuntimeError("wait for the pending physical snapshot before reseeding")
        self.et = self.snapshot["et"]
        self.pause()
        # the recorder replaces an idle capture writer built before this reseed
        self.scene_generation = getattr(self, "scene_generation", 0) + 1
        future = self.physics.initialize(self.et, reason="operator explicitly reseeded the built-in dynamics branch")
        self.transport.submitted(self.et)
        return self.pending_snapshot(future, "reseed", {"seed_epoch": serializable(self.snapshot["clock"])})

    def step(self, seconds=None, num_steps=None, observe_prims=None, observe_joints=None):
        if observe_prims or observe_joints:
            raise ValueError("native orbital step returns a coherent world state; query physical_state or the local PhysX diagnostics separately")
        if seconds is not None and num_steps is not None:
            raise ValueError("provide seconds or native frame count, not both")
        if seconds is None:
            count = 1 if num_steps is None else num_steps
            if isinstance(count, bool) or int(count) != count or count < 1:
                raise ValueError("native frame count must be a positive integer")
            seconds = count / self.timeline.timeline.get_time_codes_per_second()
        seconds = float(seconds)
        via = None
        if solver_owned(getattr(self, "encounter", None)):
            via = self.encounter_chain_epochs(seconds)
        if getattr(self, "encounter", None) is not None:
            self.encounter.verify_geometry()
        return self._seek_epoch(self.snapshot["et"] + seconds, via)

    def encounter_chain_epochs(self, seconds):
        """Intermediate epochs of a solver-owned step longer than one environment interval, as equal sub-steps within that interval."""
        # every worker exchange also waits on Kit frames, so a step longer than one environment interval is answered in one exchange of equal sub-steps
        maximum = float(self.encounter.maximum_step_s)
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("encounter step must be positive")
        if seconds <= maximum:
            return None
        count = int(np.ceil(seconds / maximum - knob("OBS_ENCOUNTER_CHAIN_ROUNDING", 1e-9)))
        limit = int(knob("OBS_ENCOUNTER_CHAIN_MAX_SUBSTEPS", 64))
        if count > limit:
            raise ValueError(
                f"encounter step of {seconds} s needs {count} sub-steps of at most {maximum} s, above the chain limit {limit} (OBS_ENCOUNTER_CHAIN_MAX_SUBSTEPS); step in smaller pieces"
            )
        start = float(self.snapshot["et"])
        substep = seconds / count
        epochs = [start + substep * index for index in range(1, count)]
        if any(
            later - earlier > maximum * (1 + knob("OBS_ENCOUNTER_CHAIN_ROUNDING", 1e-9))
            for earlier, later in zip([start, *epochs], [*epochs, start + seconds], strict=False)
        ):
            raise ValueError("chained sub-steps exceed the validated environment interval")
        return epochs

    def reset(self):
        self.require_builtin_owner("reset")
        if getattr(self, "reset_task", None) is not None and not self.reset_task.done():
            raise RuntimeError("a reset is already waiting for owned work to finish")
        self.pause()
        if getattr(self, "recording", None) and self.recording.active:
            self.recording.stop("operator reset")
        # the traveled paths start over at the epoch the reset lands on
        self.path_origin_clear = True
        # only a solver-owned proximity encounter is torn down and reseeded; a recorded mission follows the clock and simply seeks with it
        encounter = getattr(self, "encounter", None)
        encounter_selection = dict(encounter.selection) if solver_owned(encounter) else None
        reset_epoch = self.transport.reset_epoch
        if encounter_selection:
            seeded = getattr(encounter, "seed_epoch", None)
            if seeded is None:
                record = getattr(encounter, "selection_record", None) or {}
                seeded = record.get("seed_epoch_tdb_s")
            if seeded is None:
                raise RuntimeError("the active proximity encounter has no seed epoch to reset to; stop it explicitly before resetting")
            reset_epoch = float(seeded)
        # acquire the hold only once every input is validated so a failure above cannot orphan it
        token = self.acquire_transport_hold("reset", "finish the current physical snapshot and scientific frame before returning to the session start")

        async def restore():
            try:
                app = omni.kit.app.get_app()
                while self.physics.future is not None or self.capture_hold or self.recorder.busy or self.recording.active or self.calendar_task is not None:
                    if self.sub is None:
                        raise RuntimeError("runtime halted while waiting to reset")
                    await app.next_update_async()
                if encounter_selection:
                    await encounter.stop().future
                request = self.seek(tdb_et=reset_epoch)
                result = await request.future
                if encounter_selection:
                    await encounter.initialize(**encounter_selection).future
                return result
            finally:
                self.release_transport_hold(token)

        coroutine = restore()
        try:
            self.reset_task = self.track_task(coroutine, "reset")
        except Exception:
            coroutine.close()
            self.release_transport_hold(token)
            raise
        return PendingAction(
            self.reset_task, {"phase": "draining current work before reset", "epoch": self.ref.clock(reset_epoch), "camera_pose_preserved": True}
        )

    def zoom(self, factor):
        factor = float(factor)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("zoom factor must be finite and positive")
        self.cancel_transition()
        self.camera_owned = True
        self.encounter_overview_autofit = False
        pivot = self.target - self.eye
        displacement, constraints = self.surface_zoom(self.eye, pivot, pivot * (1 - factor))
        self.eye = self.eye + displacement
        self.guard_camera()
        self.rebase_camera()
        self._render()
        return {
            "distance_m": float(np.linalg.norm(self.eye - self.target)),
            "surface_clearance_m": self.camera_surface_clearance_m,
            "zoom_reference": constraints,
            "physical_state_changed": False,
        }

    def surface_zoom(self, eye, pivot, requested):
        from .camera_guard import surface_zoom_displacement

        factory = self.terrain.factory if self.terrain.ready else None
        bodies = []
        for i, body in enumerate(self.ref.bodies):
            if "spice_id" not in body or not self.snapshot["active"][i]:
                continue
            model = factory.models.get(body["name"]) if factory else None
            bodies.append(
                {
                    "name": body["name"],
                    "center": self.snapshot["states"][i, :3],
                    "basis": self.snapshot["orientations"][body["name"]],
                    "radii": self.ref.radii[i],
                    "model": model,
                    "classify": factory.classify if model and body["name"] == "Earth" else None,
                    "ocean_mask": factory.water if model and body["name"] == "Earth" else None,
                }
            )
        return surface_zoom_displacement(eye, pivot, requested, bodies)

    def constrain_native_zoom(self, transform, pivot, requested):
        matrix = np.asarray(transform, dtype=float).reshape(4, 4)
        basis = self.frame_r @ matrix[:3, :3].T
        eye = self.origin + self.frame_r @ matrix[3, :3] * self.units
        moved, _ = self.surface_zoom(eye, basis @ pivot * self.units, basis @ requested * self.units)
        return basis.T @ moved / self.units

    def orbit(self, yaw_degrees=0.0, pitch_degrees=0.0):
        from .frames import orbit_pose

        eye, target, rotation = orbit_pose(self.eye, self.target, self.rotation, yaw_degrees, pitch_degrees)
        self.cancel_transition()
        self.camera_owned = True
        self.encounter_overview_autofit = False
        self.eye, self.target, self.rotation = eye, target, rotation
        self.guard_camera()
        self.rebase_camera()
        self._render()
        return {
            "yaw_degrees": float(yaw_degrees),
            "pitch_degrees": float(pitch_degrees),
            "distance_m": float(np.linalg.norm(self.eye - self.target)),
            "physical_state_changed": False,
        }

    def pan(self, horizontal=0.0, vertical=0.0):
        from .frames import pan_pose

        width, height = self.view.resolution
        aspect = width / height
        fov = 2 * np.arctan(self.camera.GetHorizontalApertureAttr().Get() / self.camera.GetFocalLengthAttr().Get() / 2 / aspect)
        eye, target, rotation = pan_pose(self.eye, self.target, self.rotation, horizontal, vertical, fov, aspect)
        self.cancel_transition()
        self.camera_owned = True
        self.encounter_overview_autofit = False
        self.eye, self.target, self.rotation = eye, target, rotation
        self.guard_camera()
        self.rebase_camera()
        self._render()
        return {
            "horizontal": float(horizontal),
            "vertical": float(vertical),
            "units": "fraction of visible span at the navigation pivot",
            "physical_state_changed": False,
        }

    def set_follow(self, enabled=True):
        if not isinstance(enabled, bool):
            raise ValueError("follow enabled must be a boolean")
        self.follow_enabled = enabled
        self.camera_owned = True
        return {"following": enabled, "target": self.focus, "camera_pose_preserved": True, "physical_state_changed": False}

    def set_paths(self, visible):
        self.paths_visible = bool(visible)
        return {"paths": self.paths_visible}

    def set_design_paths(self, visible):
        self.design_paths_visible = bool(visible)
        return {
            "design_paths": self.design_paths_visible,
            "effective_visibility": self.paths_visible and self.design_paths_visible,
            **self.design_paths.state(),
        }

    def set_sky(self, enhanced):
        self.sky_enhanced = bool(enhanced)
        return {"enhanced": self.sky_enhanced, "sky": self.sky.state()}

    def daylight_distance_au(self):
        """Heliocentric distance of the focus body in astronomical units; the Sun itself and an uninitialized inspector read as Earth's distance."""
        au_m = float(knob("OBS_ASTRONOMICAL_UNIT_M", 149597870700.0))
        name = self.focus if self.focus in self.ref.indices and self.focus != "Sun" else "Earth"
        index = self.ref.indices[name]
        if not self.snapshot["active"][index]:
            return 1.0
        sun = self.snapshot["states"][self.ref.indices["Sun"], :3]
        return float(np.linalg.norm(self.snapshot["states"][index, :3] - sun) / au_m)

    def set_exposure(self, mode="daylight", fstop=None, iso=None, seconds=None):
        if mode not in ("daylight", "dark_sky", "custom"):
            raise ValueError("exposure mode must be daylight, dark_sky or custom")
        values = [knob("OBS_EXPOSURE_FNUMBER", 16.0), knob("OBS_EXPOSURE_ISO", 100.0), 1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0)]
        distance_au = None
        if mode == "daylight" and bool(int(knob("OBS_DAYLIGHT_EXPOSURE_DISTANCE_SCALING", 1))):
            # sunny-sixteen holds at one astronomical unit; sunlight falls with the square of the distance, so the shutter grows with it (Jupiter about 27 times, Neptune about 900 times Earth's)
            distance_au = self.daylight_distance_au()
            values[2] *= distance_au**2
        if mode == "dark_sky":
            values = [knob("OBS_DARK_SKY_FNUMBER", 2.8), knob("OBS_DARK_SKY_ISO", 1600.0), knob("OBS_DARK_SKY_EXPOSURE_S", 1.0)]
        supplied = [fstop, iso, seconds]
        if mode == "custom" and any(value is None for value in supplied):
            raise ValueError("custom exposure requires fstop, iso and seconds")
        values = [float(default if value is None else value) for value, default in zip(supplied, values, strict=False)]
        if any(not np.isfinite(value) or value <= 0 for value in values):
            raise ValueError("physical exposure values must be finite and positive")
        for attr, value in zip((self.camera.GetExposureFStopAttr(), self.camera.GetExposureIsoAttr(), self.camera.GetExposureTimeAttr()), values, strict=False):
            attr.Set(value)
        self.exposure_mode = mode
        return {
            "mode": mode,
            "fstop": values[0],
            "iso": values[1],
            "seconds": values[2],
            "focus_distance_au": distance_au,
            "linear_scale": self.camera.ComputeLinearExposureScale(),
            "note": "exposure response only; time-integrated motion blur is a separate sensor model",
        }

    def cancel_flyover(self, reason):
        if self.flyover:
            self.flyover.cancel(reason)
            self.cancel_transition()
        self.flyover = None

    def set_flyover(self, running=True, target=None, longitude=None, latitude=None, heading_deg=None, span_deg=None, altitude_m=None, duration_s=None):
        self.cancel_flyover("operator changed surface navigation")
        if not running:
            return {"flyover_running": False}
        body = target or self.focus
        if body not in ("Earth", "Moon") or not self.terrain.ready:
            raise ValueError("surface flyover requires Earth or Moon and ready source terrain")
        i = self.ref.indices[body]
        sun = self.snapshot["states"][self.ref.indices["Sun"], :3]
        local = self.snapshot["orientations"][body].T @ (sun - self.snapshot["states"][i, :3])
        lon = float(np.degrees(np.arctan2(local[1], local[0]))) if longitude is None else float(longitude)
        lat = float(np.degrees(np.arctan2(local[2], np.hypot(local[0], local[1])))) if latitude is None else float(latitude)
        heading = knob("OBS_FLYOVER_HEADING_DEG", 90.0) if heading_deg is None else float(heading_deg)
        span = knob("OBS_FLYOVER_SPAN_DEG", 10.0) if span_deg is None else float(span_deg)
        selection = {"mode": "explicit coordinates" if longitude is not None or latitude is not None else "subsolar point"}
        if body == "Earth" and longitude is None and latitude is None:
            if not self.terrain.coastal_future.done():
                raise RuntimeError("source-derived coastal navigation is still preparing; inspect terrain progress before starting the Earth flyover")
            requested_heading = heading_deg if heading_deg is not None else (heading if "OBS_FLYOVER_HEADING_DEG" in os.environ else None)
            coast = self.terrain.coastal_future.result().select(local, span, requested_heading)
            lon = coast["longitude_deg"]
            lat = coast["latitude_deg"]
            heading = coast["heading_deg"]
            selection = coast["selection"]
        altitude = knob("OBS_SURFACE_ALTITUDE_M", 100000.0) if altitude_m is None else float(altitude_m)
        duration = knob("OBS_FLYOVER_DURATION_S", 20.0) if duration_s is None else float(duration_s)
        from .flyover import SurfaceFlyover

        self.flyover = SurfaceFlyover(self, body, lon, lat, heading, span, altitude, duration, selection)
        return PendingAction(self.flyover.future, {"flyover_running": True, **self.flyover.state()})

    def cancel_tour(self, reason):
        self.cancel_flyover(reason)
        if self.tour:
            self.tour.cancel(reason)
            self.cancel_transition()
        self.tour = None

    def cancel_film(self, reason):
        if self.film:
            self.film.cancel(reason)
            self.cancel_transition()
        self.film = None

    def set_film(self, running=True, script="film_mission_v1"):
        """Start or stop a scripted film; chapters dispatch through the same observable actions and wait for each to complete."""
        if not isinstance(running, bool):
            raise ValueError("film running must be a boolean")
        self.cancel_film("operator changed film playback")
        if not running:
            return {"film_running": False}
        if not isinstance(script, str) or not script:
            raise ValueError("film script must name a configuration file")
        if self.tour:
            raise RuntimeError("stop the guided tour before starting a film")
        if self.flyover:
            raise RuntimeError("stop the surface flyover before starting a film")
        from .film import Film

        self.film = Film(self, script)
        return PendingAction(self.film.future, {"film_running": True, **self.film.state()})

    def set_scene(self, name):
        """Run one Director demo scene: pause, release whatever owns VERITAS H, then play the scene's film script through the same observable actions a film uses."""
        scripts = {
            "day_zero": "scene_day_zero_v1",
            "demo_day": "scene_demo_day_v1",
            "inspect_jwst": "scene_inspect_jwst_v1",
            "inspect_roman": "scene_inspect_roman_v1",
        }
        if name not in scripts:
            raise ValueError(f"unknown scene {name!r}; scenes are {sorted(scripts)}")
        from .film import Film, load_script

        script = scripts[name]
        load_script(script)
        self.cancel_film("operator selected a demo scene")
        if self.tour:
            self.set_tour(False)
        if self.flyover:
            self.set_flyover(False)
        self.pause()

        async def run():
            app = omni.kit.app.get_app()
            encounter = self.encounter
            while self.physics.future is not None or encounter.busy or self.calendar_task is not None or self.capture_hold or self.recorder.busy:
                if self.sub is None:
                    raise RuntimeError("runtime halted while preparing the scene")
                await app.next_update_async()
            # a scene starts from the recorded mission, so whoever owns VERITAS H now (solver or archive) releases it first
            if encounter.active:
                released = encounter.stop()
                if isinstance(released, PendingAction):
                    await released.future
            self.activity.emit("scene.started", scene=name, script=script)
            self.film = Film(self, script)
            operation = getattr(task, "observatory_operation", None)
            if operation:
                # the film's progress reports on the scene's operation, so a client waiting on the scene on a stall window sees it advance
                self.film.future.observatory_operation = operation
            result = await self.film.future
            self.activity.emit("scene.completed", scene=name, script=script)
            return {"scene": name, "script": script, "film": result}

        task = self.track_task(run(), "scene")
        return PendingAction(task, {"scene": name, "script": script, "phase": "releasing the current owner of VERITAS H, then playing the scene"})

    def install_director_menu(self):
        """Register the Director as a Kit action and a Window menu entry so the panel can be found and relaunched from the application UI."""
        import omni.kit.actions.core
        from omni.kit.menu.utils import MenuItemDescription, add_menu_items

        registry = omni.kit.actions.core.get_action_registry()
        self.director_action_id = ("observatory.runtime", "show_director")
        registry.deregister_action(*self.director_action_id)
        registry.register_action(
            *self.director_action_id,
            lambda: self.show_director(),
            display_name="Solar System Observatory Director",
            description="Show the Observatory Director on the right dock with the Console beneath the viewport",
            tag="Observatory",
        )
        self.director_menu = [MenuItemDescription(name="Solar System Observatory Director", onclick_action=self.director_action_id, hotkey=None)]
        add_menu_items(self.director_menu, "Window")
        self.activity.emit("director.menu_installed", menu="Window", item=self.director_menu[0].name, action=list(self.director_action_id))

    def remove_director_menu(self):
        """Take the Window menu entry and its action down with the runtime so a stale entry cannot reach a closed session."""
        menu = getattr(self, "director_menu", None)
        if menu is None:
            return
        import omni.kit.actions.core
        from omni.kit.menu.utils import remove_menu_items

        remove_menu_items(menu, "Window")
        omni.kit.actions.core.get_action_registry().deregister_action(*self.director_action_id)
        self.director_menu = None

    def show_director(self, layout=None):
        """Bring the Director back: show and focus its window and re-apply the film layout so the Console stays visible beneath the viewport."""
        # the Window menu relaunches whichever layout the session started under, so a demo layout keeps its HUD and dock sizes
        name = layout or getattr(self, "startup_layout", None) or getattr(self, "director_layout", None) or "film_layout_v1"
        self.window.visible = True
        self.window.focus()
        if getattr(self, "layout_check", None) is not None:
            return {"layout": "settling", "window": self.window.title, "visible": True}
        pending = self.set_layout(name, require_contract=False)
        pending.future.add_done_callback(self._report_layout_outcome)
        return {"layout": pending.details["layout"], "window": self.window.title, "visible": True}

    def _report_layout_outcome(self, future):
        """A layout applied without a caller awaiting it still reports its failure to the Console instead of dying silently."""
        if future.cancelled():
            return
        error = future.exception()
        if error is not None:
            carb.log_error(f"observatory director layout failed: {error}")
            self.activity.emit("layout.failed", error=str(error))

    def apply_startup_layout(self):
        """Apply the startup layout once the native Viewport and Console windows exist; report a frame-bounded wait that never finds them."""
        name = getattr(self, "startup_layout", None)
        if name is None or getattr(self, "layout_check", None) is not None:
            return
        self.startup_layout_frames += 1
        if ui.Workspace.get_window("Viewport") is None or ui.Workspace.get_window("Console") is None:
            if self.startup_layout_frames >= knob("OBS_STARTUP_LAYOUT_MAX_FRAMES", 600):
                self.startup_layout = None
                message = f"startup layout {name!r} skipped: Viewport or Console window absent after {self.startup_layout_frames} frames"
                carb.log_error(message)
                self.activity.emit("layout.failed", error=message)
            return
        # the dock nodes settle a few frames after the windows appear; a dock_in issued before that lands the Director floating
        if not hasattr(self, "startup_layout_ready_frame"):
            self.startup_layout_ready_frame = self.startup_layout_frames
        if self.startup_layout_frames < self.startup_layout_ready_frame + knob("OBS_STARTUP_LAYOUT_SETTLE_FRAMES", 30):
            return
        self.startup_layout = None
        self.director_layout = name
        self.activity.emit("layout.startup", layout=name, frames_waited=self.startup_layout_frames)
        self.set_layout(name, require_contract=False).future.add_done_callback(self._report_layout_outcome)

    def set_layout(self, name="film_layout_v1", require_contract=True):
        """Apply the film screen layout and resolve once the UI settled; a film caller requires the contract, the permanent Director reports findings and keeps the panel."""
        from .film_layout import apply_film_layout, load_layout

        if not isinstance(name, str) or not name:
            raise ValueError("layout name must be a nonempty string")
        if getattr(self, "layout_check", None) is not None:
            raise RuntimeError("a film layout is still settling; wait for its receipt")
        loaded = load_layout(name)
        applied = apply_film_layout(self, loaded["spec"], ui.Workspace, ui.DockPosition, carb.settings.get_settings())
        future = asyncio.get_event_loop().create_future()
        self.layout_check = {
            "future": future,
            "spec": loaded["spec"],
            "path": loaded["path"],
            "applied": applied,
            "frames": 0,
            "require_contract": bool(require_contract),
        }
        self.activity.emit("layout.applied", layout=loaded["path"], **{key: value for key, value in applied.items() if key != "hud"})
        return PendingAction(future, {"layout": loaded["path"], "settle_frames": loaded["spec"].get("settle_frames", 3)})

    def settle_layout(self):
        """Measure the applied layout every frame until its geometry holds steady and meets the contract, or the frame budget runs out."""
        check = getattr(self, "layout_check", None)
        if check is None:
            return
        check["frames"] += 1
        if check["frames"] < check["spec"].get("settle_frames", 3):
            return
        from .film_layout import layout_signature, measure_film_layout, redock_film_layout

        try:
            redocked = redock_film_layout(self, check["spec"], ui.Workspace, ui.DockPosition)
            if redocked:
                check["redocked"] = check.get("redocked", 0) + 1
                self.activity.emit("layout.redocked", layout=check["path"], frame=check["frames"], **redocked)
                return
            receipt = measure_film_layout(self, check["spec"], ui.Workspace, carb.settings.get_settings(), check["applied"], strict=False)
        except Exception as exc:
            self.layout_check = None
            if not check["future"].done():
                check["future"].set_exception(exc)
            return
        signature = layout_signature(receipt)
        stable = signature == check.get("signature")
        check["signature"] = signature
        if receipt["problems"] or not stable:
            if check["frames"] < knob("OBS_FILM_LAYOUT_MAX_FRAMES", 600):
                return
            findings = "; ".join(receipt["problems"] or ["geometry never held steady"])
            if check.get("require_contract", True):
                self.layout_check = None
                if not check["future"].done():
                    check["future"].set_exception(RuntimeError(f"film layout contract not met after {check['frames']} frames: {findings}"))
                return
            # the permanent panel stays up with its findings on record; only a film take refuses the layout
            carb.log_warn(f"observatory director layout settled with findings after {check['frames']} frames: {findings}")
            self.activity.emit("layout.findings", layout=check["path"], frames=check["frames"], problems=list(receipt["problems"]), stable=stable)
        self.layout_check = None
        receipt.update(layout=check["path"], applied=check["applied"], settled_frames=check["frames"])
        self.layout_receipt = receipt
        atomic_json(self.root / "logs" / self.session / "film_layout.json", receipt)
        self.activity.emit("layout.settled", layout=check["path"], frames=check["frames"], scroll_y_max_px=receipt["director"]["scroll_y_max_px"])
        if not check["future"].done():
            check["future"].set_result(receipt)

    def set_tour(self, running, start_index=0):
        self.cancel_tour("operator changed tour playback")
        if not running:
            return {"tour_running": False}
        from .tour import GuidedTour

        renderer = "pathtraced" if carb.settings.get_settings().get("/rtx/rendermode") == "PathTracing" else "realtime"
        self.tour = GuidedTour(self, renderer, start_index)
        return PendingAction(self.tour.future, {"tour_running": True, **self.tour.state()})

    def thermal(self):
        """The LWIR camera chains behind the Sensor Wall's thermal feeds, created on first use."""
        if self.thermal_window is None:
            from .thermal_view import ThermalView

            self.thermal_window = ThermalView(self)
        return self.thermal_window

    def set_thermal_view(self, camera_path=None, visible=True):
        """Show one mounted thermal sensor large in the Sensor Wall docked in the Director, or hide the wall."""
        view = self.thermal()
        if not visible:
            self.sensor_wall.show(False)
            return view.state()
        if not self.sensor_wall.visible:
            self.sensor_wall.show(True)
        return view.select(camera_path or view.sensor_paths()[0])

    def thermal_snapshot(self, camera_path=None):
        """Write the selected thermal sensor's current frame as apparent temperature, false colour and a sidecar."""
        return self.thermal().snapshot(camera_path)

    def set_sensor_wall(self, visible=None, select=None, track=True):
        """Show or hide the Sensor Wall in the Director, or make one sensor its large feed (and, with track, the sensor the tracker centres)."""
        result = {}
        if visible is not None:
            result.update(self.sensor_wall.show(bool(visible)))
        if select is not None:
            result.update(self.sensor_wall.select(select, track=bool(track)))
        return {**result, "wall": self.sensor_wall.state(), "physical_state_changed": bool(result.get("tracking"))}

    def update_wall(self):
        """Advance the Sensor Wall: the next RGB render product and the next thermal feed."""
        self.sensor_wall.update()

    def performance(self):
        """The live frame rate, frame-phase times and granted-GPU telemetry the performance strip shows, with the heartbeat path."""
        return {**self.perf_monitor.summary(), "heartbeat": str(self.perf_monitor.path), "wall": self.sensor_wall.state(), "zones": dict(self.safety_overlay.metrics), "physical_state_changed": False}

    def inspect(self, tool="state"):
        if tool == "state":
            payload = {
                "state": self.state(),
                "physics_owner": self.physics.provider.status(),
                "physx_owner": "local contacts; orbital transforms excluded",
                "coverage": self.ref.coverage(),
            }
            path = self.root / "outputs/inspection.json"
            atomic_json(path, payload)
            return {"path": str(path), **payload}
        if tool == "sky":
            return self.sky.state()
        if tool == "annotations":
            return self.overlay.state()
        if tool == "director":
            from .director import director_geometry

            return director_geometry(self)
        if tool == "overlay_depth":
            return {"state": self.overlay.state(), "dump": self.overlay.dump_depth()}
        if tool == "terrain":
            terrain = self.terrain.state()
            terrain["cache_key"] = self.terrain.factory.key if self.terrain.factory else None
            terrain["loaded"] = sorted(f"{body}:{'_'.join(map(str, key))}" for body, key in self.terrain.loaded)
            terrain["visible"] = sorted(f"{body}:{'_'.join(map(str, key))}" for body, key in self.terrain.visible)
            return terrain
        if tool == "trajectories":
            return {"reference_coverage": self.ref.coverage(), "design_visible": self.design_paths_visible, **self.design_paths.state()}
        if tool == "lwir":
            return self.thermal().state()
        if tool == "forces":
            from .force_panel import ForcePanel

            if "forces" not in self.tool_windows:
                self.force_panel = ForcePanel()
                self.tool_windows["forces"] = self.force_panel.window
            budget = self.forces()
            self.force_panel.update(budget)
            self.force_panel.window.visible = True
            return budget
        from .inspectors import INSPECTORS, open_inspector, physics_inspector_open_reason

        if tool not in INSPECTORS:
            raise ValueError(f"unknown inspector {tool}")
        if tool == "physics_inspector":
            reason = physics_inspector_open_reason(self)
            if reason:
                raise RuntimeError(reason)
        task = self.track_task(open_inspector(self, tool), "inspector")
        if tool == "physics_inspector":
            self.physics_inspector_task = task
        return PendingAction(task, {"tool": tool})

    def set_ocean(self, reference_utc=None, color_manifest=None):
        return self.terrain.set_ocean(reference_utc, color_manifest=color_manifest)

    def set_targets(self, assets_directory):
        if self.playing or self.physics.future or self.transition or self.tour or self.flyover or getattr(self, "profiling_active", False):
            raise RuntimeError("Pause and settle the scene before replacing verified target assets")
        from .build import apply_target_assets, verified_assets

        async def replace():
            records, receipt = await asyncio.to_thread(verified_assets, Path(assets_directory), self.config)
            if self.capture_hold or self.recording.active:
                raise RuntimeError("Scientific capture started during asset verification; retain the current targets and retry after it completes")
            result = apply_target_assets(self.stage, records, receipt)
            out = self.root / "outputs/validation/native_assets" / self.session / uuid.uuid4().hex
            out.mkdir(parents=True)
            session_layer = out / "target_overrides.usda"
            self.stage.GetSessionLayer().Export(str(session_layer))
            self.live_asset_overrides = result
            self.telescope_descriptors = {}
            atomic_json(
                out / "result.json",
                {
                    "utc": utc(),
                    "identity": self.identity(),
                    "status": "composed; native visual acceptance pending",
                    "result": result,
                    "session_layer": str(session_layer),
                },
            )
            self.activity.emit("assets.replaced", path=str(out / "result.json"), **result)
            return {"path": str(out / "result.json"), **result}

        return PendingAction(self.track_task(replace(), "load_targets"), {"assets_directory": assets_directory})

    def script_editor(self):
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("omni.kit.window.script_editor", True)
        from omni.kit.window.script_editor.script_editor_window import ScriptEditorWindow

        if "script" not in self.tool_windows:
            self.tool_windows["script"] = ScriptEditorWindow("omni.kit.window.script_editor")
        window = self.tool_windows["script"]
        window.visible = True
        path = self.root / "outputs/diagnostics.py"
        path.write_text(
            "import json, os\nfrom pathlib import Path\nimport omni.usd\nfrom pxr import UsdGeom, UsdPhysics\nroot = Path(os.environ['OBS_ATTEMPT'])\nstage = omni.usd.get_context().get_stage()\nprint(f'Stage: {stage.GetRootLayer().identifier}')\nprint(f'Meters per unit: {UsdGeom.GetStageMetersPerUnit(stage)}')\nprint(f'Physical state: {json.loads((root / \"heartbeats/runtime.json\").read_text())}')\nfor prim in stage.Traverse():\n    if prim.HasAPI(UsdPhysics.RigidBodyAPI):\n        print(f'Local PhysX body: {prim.GetPath()} enabled={UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()}')\n"
        )

        async def populate():
            started = time.perf_counter()
            while window._script_editor_widget is None or window._script_editor_widget.current_editor is None:
                if time.perf_counter() - started > knob("OBS_EDITOR_READY_STALL_S", 30.0):
                    raise RuntimeError("Script Editor did not create its text document")
                await omni.kit.app.get_app().next_update_async()
            window._script_editor_widget.load_script(str(path))
            if window._script_editor_widget.current_editor.text.rstrip("\n") != path.read_text().rstrip("\n"):
                raise RuntimeError("Script Editor document did not match the diagnostic source")
            self.activity.emit("script_editor.populated", path=str(path), bytes=path.stat().st_size)
            return {"window": "Script Editor", "diagnostic_script": str(path), "populated": True}

        return PendingAction(self.track_task(populate(), "script_editor"), {"window": "Script Editor", "diagnostic_script": str(path)})

    def track_task(self, coroutine, action):
        task = asyncio.ensure_future(coroutine)
        self.capture_tasks.add(task)

        def completed(value):
            self.capture_tasks.discard(value)
            if getattr(value, "observatory_operation", None):
                return
            if value.cancelled():
                self.activity.emit("task.cancelled", task=action)
                return
            exception = value.exception()
            if exception:
                import traceback

                self.activity.emit(
                    "task.failed", task=action, message=f"{type(exception).__name__}: {exception}", traceback="".join(traceback.format_exception(exception))
                )

        task.add_done_callback(completed)
        return task

    def capture(self, camera_path=None):
        return self.recorder.start(camera_path=camera_path)

    def repair_camera_calibration(self, camera_path, restore_mount=False):
        from .capture_contract import repair_mounted_camera

        return repair_mounted_camera(self, camera_path, restore_mount=restore_mount)

    def inspector_geometry(self, restore=False):
        return self.encounter.restore_geometry() if restore else self.encounter.verify_geometry()

    def begin_capture_origin(self, eye_m, pixels_per_radian=None):
        """Rebase the render origin onto the sensor; the body write gate then judges apparent size from the sensor eye and its pixel scale, so a target the operator viewport cannot resolve is still posed and shown for the frame."""
        if not self.capture_hold:
            raise RuntimeError("sensor origin requires the scientific capture hold")
        if getattr(self, "capture_origin_token", None) is not None:
            raise RuntimeError("a sensor render origin is already owned")
        if str(self.view.camera_path) not in (str(self.camera.GetPath()), getattr(self, "sensor_viewport_binding", None)):
            raise RuntimeError("rebase the sensor origin before changing the operator viewport camera")
        eye = np.asarray(eye_m, dtype=float)
        if eye.shape != (3,) or not np.isfinite(eye).all():
            raise ValueError("sensor eye must be a finite inertial position")
        if pixels_per_radian is not None and not (np.isfinite(pixels_per_radian) and pixels_per_radian > 0):
            raise ValueError("sensor pixel scale must be finite and positive")
        token = {
            "origin": self.origin.copy(),
            "snapshot": self.snapshot,
            "camera_path": str(self.view.camera_path),
            "eye": eye.copy(),
            "pixels_per_radian": pixels_per_radian,
        }
        self.capture_origin_token = token
        try:
            self.origin = eye.copy()
            self.camera_rebased = True
            # a photograph poses every body exactly at the sensor origin; the screen-error gate only spares the live view
            self.__dict__.get("body_written", {}).clear()
            self._render()
            self.capture_hold["matrix"] = Gf.Matrix4d(self.camera_op.Get())
        except BaseException:
            self.end_capture_origin(token)
            raise
        return token

    def end_capture_origin(self, token):
        if token is not getattr(self, "capture_origin_token", None):
            raise ValueError("sensor origin token does not own the current render origin")
        # the recorder may keep the viewport bound to the sensor across a sequence; any other camera means the operator view was not restored first
        if str(self.view.camera_path) not in (token["camera_path"], getattr(self, "sensor_viewport_binding", None)):
            raise RuntimeError("restore the operator viewport before releasing the sensor render origin")
        if self.snapshot is not token["snapshot"]:
            raise RuntimeError("accepted physical state changed while the sensor owned its render origin")
        # while a sequence keeps the viewport on the sensor, the next photograph rebases onto an eye metres from this one; restoring the operator origin in between moved every stage coordinate by their separation twice per photograph and broke the temporal upscaler's history each time (D-384)
        if getattr(self, "sensor_viewport_binding", None) != str(self.view.camera_path):
            self.origin = token["origin"].copy()
            self.camera_rebased = True
            self._render()
        if self.capture_hold:
            self.capture_hold["matrix"] = Gf.Matrix4d(self.camera_op.Get())
        self.capture_origin_token = None

    def set_recording(
        self, running=True, frames=None, step_seconds=None, resume=None, camera_path=None, sampling="epochs", capture_phases=None, require_target_in_frame=None
    ):
        if running:
            self.require_builtin_owner("recorded sequence epoch controls")
        return (
            self.recording.start(
                frames,
                step_seconds,
                resume,
                camera_path=camera_path,
                sampling=sampling,
                capture_phases=capture_phases,
                require_target_in_frame=require_target_in_frame,
            )
            if running
            else self.recording.stop("operator stop")
        )

    def enforce_antialiasing(self):
        """Hold the antialiasing operator the environment pinned; a viewport re-dock or a render-settings preset can put the upscaler back, and that is restored and reported, not accepted."""
        requested = knob("OBS_ANTIALIASING_OP", -1)
        if requested < 0:
            return False
        settings = carb.settings.get_settings()
        detected = settings.get(AA_SETTING)
        if detected == int(requested) or getattr(self, "aa_hold_frames", 0):
            return False
        settings.set(AA_SETTING, int(requested))
        self.activity.emit("renderer.antialiasing.restored", detected=detected, configured=int(requested))
        return True

    def enforce_frame_budget(self):
        """Hold the renderer's geometry streamer and PhysX stepping at the launch environment's values; both are transient settings the renderer rewrites at startup, so a launch flag alone does not hold them."""
        settings = carb.settings.get_settings()
        restored = []
        streaming = bool(int(knob("OBS_GEOMETRY_STREAMING", 1)))
        for key, wanted in (
            (GEOMETRY_STREAMING_SETTING, streaming),
            (GEOMETRY_SYNC_LOADS_SETTING, not streaming),
            (PLAY_SIMULATIONS_SETTING, bool(int(knob("OBS_PLAY_SIMULATIONS", 0)))),
        ):
            detected = settings.get(key)
            if detected is not None and bool(detected) != wanted:
                settings.set(key, wanted)
                restored.append({"setting": key, "detected": detected, "configured": wanted})
        if restored:
            self.activity.emit("renderer.frame_budget.restored", restored=restored)
        return restored

    def enforce_render_resolution(self):
        """Hold the viewport at the configured render resolution; a window-manager resize can reset it to Kit's default and that is reported, not accepted."""
        # a bound sensor owns the viewport between the frames of a sequence; restoring the operator resolution here would toggle the render targets every frame (session d691f44a: black frames from the third capture on)
        if getattr(self, "sensor_viewport_binding", None) is not None:
            return False
        wanted = (int(knob("OBS_RENDER_WIDTH", 2560)), int(knob("OBS_RENDER_HEIGHT", 1440)))
        detected = tuple(int(v) for v in self.view.resolution)
        if detected == wanted:
            return False
        self.view.resolution = wanted
        self.activity.emit("viewport.resolution.restored", detected=list(detected), configured=list(wanted))
        return True

    def set_renderer(self, mode):
        modes = {"realtime": "RealTimePathTracing", "pathtraced": "PathTracing"}
        if mode not in modes:
            raise ValueError("renderer must be realtime or pathtraced")
        carb.settings.get_settings().set("/rtx/rendermode", modes[mode])
        self.invalidate_render_history("renderer switch")
        return {"requested": mode, "setting": carb.settings.get_settings().get("/rtx/rendermode")}

    def hide_viewport_guides(self):
        """Turn off Kit's camera and light manipulator drawings and its editor grid in the observatory viewport: the mounted inspector cameras are scene objects, not gizmos to draw over the vehicle."""
        from .film_layout import PHYSX_MASS_DISPLAY_SETTING, PHYSX_MASS_MANIPULATOR_SETTING, grid_setting_key, guide_setting_key

        settings = carb.settings.get_settings()
        applied = {}
        for kind, wanted in (("cameras", bool(knob("OBS_VIEWPORT_SHOW_CAMERAS", 0))), ("lights", bool(knob("OBS_VIEWPORT_SHOW_LIGHTS", 0)))):
            key = guide_setting_key(self.view.id, kind)
            settings.set(key, wanted)
            applied[kind] = {"key": key, "visible": bool(settings.get(key))}
        # the editor grid is a persisted per-viewport preference, so a session that once showed it would draw it over the solar system again
        key = grid_setting_key(self.view.id)
        settings.set(key, bool(knob("OBS_VIEWPORT_SHOW_GRID", 0)))
        applied["grid"] = {"key": key, "visible": bool(settings.get(key))}
        # the PhysX mass gizmos are persisted user preferences: with mass display on, selecting a body queries PhysX for properties the observatory's own
        # propagator owns, and the query times out as an error every time; the observatory turns them off and reports what it found
        for kind, key, wanted in (
            ("mass_properties", PHYSX_MASS_DISPLAY_SETTING, int(knob("OBS_VIEWPORT_PHYSX_MASS_DISPLAY", 0))),
            ("mass_manipulator", PHYSX_MASS_MANIPULATOR_SETTING, bool(knob("OBS_VIEWPORT_PHYSX_MASS_MANIPULATOR", 0))),
        ):
            before = settings.get(key)
            settings.set(key, wanted)
            applied[kind] = {"key": key, "before": before, "value": settings.get(key)}
            if before not in (None, wanted):
                self.activity.emit("viewport.physx_gizmo_disabled", setting=key, persisted_value=before, applied=wanted)
        self.activity.emit("viewport.guides", **applied)
        return applied

    def make_ui(self):
        from .director import build_director
        from .inspectors import enable_console_activity, inspector_capabilities

        self.activity.emit("console.activity_enabled", **enable_console_activity())
        self.unavailable_inspectors = {name: value["reason"] for name, value in inspector_capabilities().items() if value["reason"]}
        build_director(self)
        self.sensor_wall.build()

    def prepare_display_pose(self, force_authoritative=False):
        """Derive visual poses while authoritative owners retain accepted physical state."""
        self.display_snapshot = self.snapshot
        self.display_packet = getattr(getattr(self, "encounter", None), "packet", None)
        source = getattr(self, "display_source", (None, None))
        if source[0] is not self.snapshot or source[1] is not self.display_packet:
            self.display_buffer.push(self.snapshot, self.display_packet, discontinuity="authoritative owner changed")
            self.display_source = (self.snapshot, self.display_packet)
        self.display_eye, self.display_target, self.display_rotation = self.eye.copy(), self.target.copy(), self.rotation.copy()
        blocked = force_authoritative or self.capture_hold or self.recording.active or getattr(self, "capture_origin_token", None) is not None
        self.display_status = {"presentation_only": False, "status": "authoritative", "display_et": float(self.snapshot["et"])}
        if blocked:
            self.display_suspended = True
            self.display_draining = False
            return
        if getattr(self, "display_suspended", False):
            self.display_buffer.push(self.snapshot, self.display_packet, discontinuity="presentation resumed after authoritative hold")
            self.display_source = (self.snapshot, self.display_packet)
            self.display_suspended = False
        draining = bool(getattr(self, "display_draining", False))
        eligible = self.playing and self.transport.effective_playing or draining
        if not eligible or not bool(knob("OBS_DISPLAY_POSE_ENABLED", 1)):
            return
        pose = self.display_buffer.sample()
        if pose is None:
            return
        if draining:
            pending = self.physics.future is not None or bool(getattr(getattr(self, "encounter", None), "busy", False))
            pending = pending or self.calendar_task is not None and not self.calendar_task.done()
            if pose.metadata["epoch_age_s"] == 0.0 and not pending:
                self.display_draining = False
                return
        self.display_snapshot = {**pose.snapshot, "clock": self.ref.clock(pose.snapshot["et"])}
        self.display_packet = pose.packet
        self.display_status = {**pose.metadata, "draining": draining}
        if not self.camera_owned or not getattr(self, "follow_enabled", True):
            return
        overview = self.preset == "inspector_overview"
        anchor = (
            self.encounter.target
            if overview
            else "Sun"
            if self.preset in ("solar_overview", "solar_system")
            else {"heliocentric": "Sun", "earth": "Earth", "moon": "Moon", "sun_earth_rotating": "Earth", "barycentric": None}[self.frame]
            if self.preset.startswith("orbit_")
            else self.focus
        )
        if anchor is None:
            return
        before, after, orientation = self.snapshot, self.display_snapshot, np.eye(3)
        if anchor == "VERITAS":
            source, destination = self.encounter.packet, self.display_packet
            if source is None or destination is None:
                return
            a, b = np.asarray(source["body_state"][:3]), np.asarray(destination["body_state"][:3])
            if self.preset.startswith("inspector_"):
                orientation = np.asarray(destination["body_to_inertial"]) @ np.asarray(source["body_to_inertial"]).T
        elif anchor in FRAMING_TARGETS:
            a, b = self.framing_state(anchor, before)[:3], self.framing_state(anchor, after)[:3]
        else:
            index = self.ref.indices[anchor]
            a, b = before["states"][index, :3], after["states"][index, :3]
            if overview or self.preset in ("surface", "north_pole", "south_pole") or (self.preset == "sky" and self.sky_tracking == "registered_boresight"):
                orientation = after["orientations"].get(anchor, np.eye(3)) @ before["orientations"].get(anchor, np.eye(3)).T
            from .telescope_views import PRESETS, tracking_basis

            if self.preset in PRESETS:
                solar = self.ref.indices["Sun"]
                old = before["states"][index] - before["states"][solar]
                new = after["states"][index] - after["states"][solar]
                orientation = (
                    tracking_basis(self.preset, after["orientations"][anchor], new[:3], new[3:])
                    @ tracking_basis(self.preset, before["orientations"][anchor], old[:3], old[3:]).T
                )
                geometry = self.telescope_geometry(anchor)
                offset = (np.asarray(geometry["minimum_m"]) + np.asarray(geometry["maximum_m"])) / 2
                a = a + before["orientations"][anchor] @ offset
                b = b + after["orientations"][anchor] @ offset
        self.display_eye = b + orientation @ (self.eye - a)
        self.display_target = b + orientation @ (self.target - a)
        self.display_rotation = orientation @ self.rotation
        aimed = self.track_view(after, self.display_eye, self.display_rotation)
        if aimed is not None:
            self.display_target, self.display_rotation = aimed

    def materialize_authoritative_display(self):
        """Pose the complete authoritative scene before sampling a scientific camera."""
        delayed = getattr(self, "display_status", {}).get("presentation_only", False)
        self.__dict__.get("body_written", {}).clear()
        self._render(force_authoritative=True)
        self.terrain.update()
        self.sky.update(force=True)
        self.overlay.update()
        if delayed:
            self.invalidate_render_history("authoritative scientific capture")

    def _render(self, force_authoritative=False):
        self.prepare_display_pose(force_authoritative=force_authoritative)
        if getattr(self, "capture_origin_token", None) is None:
            self.rebase_camera()
        s = self.display_snapshot
        Runtime.active_instance = self
        self.frame_r = np.eye(3)
        owned = getattr(self, "camera_owned", True)
        previous_origin = getattr(self, "rendered_origin", self.origin).copy()
        dirty = getattr(self, "rendered_snapshot", None) is not s or not np.array_equal(previous_origin, self.origin)
        if dirty and not np.array_equal(previous_origin, self.origin):
            self.body_written = {}
        self.write_bodies(s)
        self.rendered_snapshot = s
        self.rendered_origin = self.origin.copy()
        if getattr(self, "encounter", None):
            self.encounter.render(display=(s, self.display_packet))
        if owned or getattr(self, "camera_rebased", False):
            matrix = camera_matrix(self.frame_r.T @ self.display_rotation, (self.display_eye - self.origin) @ self.frame_r / self.units)
            coi = (self.display_target - self.display_eye) @ self.display_rotation / self.units
            self.hold_antialiasing_across_jump(self.eye - self.origin, self.origin - previous_origin)
            self.write_camera(matrix, coi, (self.origin - previous_origin) @ self.frame_r / self.units)
            self.camera_rebased = False
        if getattr(self, "asset_warm_frames", 0) > 0:
            self.asset_warm_frames -= 1
            if self.asset_warm_frames == 0:
                self.activity.emit("assets.warm_finished", crafts=sorted(self.ref.crafts))
        near = max(
            knob("OBS_CAMERA_NEAR_M", 0.01),
            min(np.linalg.norm(self.eye - self.target) * knob("OBS_CAMERA_NEAR_FRACTION", 1e-5), knob("OBS_CAMERA_MAX_NEAR_M", 1e8)),
        )
        clearance = getattr(self, "camera_surface_clearance_m", None)
        if clearance is not None:
            near = max(knob("OBS_CAMERA_NEAR_M", 0.01), min(near, clearance * knob("OBS_CAMERA_NEAR_CLEARANCE_FRACTION", 0.1)))
        set_changed(self.camera.GetClippingRangeAttr(), Gf.Vec2f(near / self.units, knob("OBS_CAMERA_FAR_M", 1e14) / self.units))
        sky = UsdGeom.Xformable(self.stage.GetPrimAtPath("/World/Environment/Sky"))
        # The panorama uses equatorial longitude; the inherited alignment is revalidated by sky tests.
        set_changed(
            sky.GetOrderedXformOps()[0],
            quat(
                self.frame_r.T
                @ self.ref.sky_rotation()
                @ Rotation.from_euler("x", 90, degrees=True).as_matrix()
                @ Rotation.from_euler("y", self.config["star_ra_offset_deg"], degrees=True).as_matrix()
            ),
        )

    def terrain_preload(self, requests):
        """Author the named terrain tiles now, before a film records, and keep them resident for its whole run."""
        if not isinstance(requests, dict) or not requests:
            raise ValueError("terrain_preload needs a mapping of surface model to tile keys")
        return self.terrain.preload(requests)

    def pixels_per_radian(self):
        """Vertical pixels per radian of the live viewport camera, the scale every screen-error gate shares."""
        width, height = self.view.resolution
        aspect = width / max(1, height)
        fov = 2 * np.arctan(self.camera.GetHorizontalApertureAttr().Get() / self.camera.GetFocalLengthAttr().Get() / 2 / aspect)
        return height / (2 * np.tan(fov / 2))

    def write_bodies(self, s):
        """Author each body's transform only when the change would move or turn it by more than the screen-error knob, and hide heavy assets that cannot fill a pixel."""
        written = self.__dict__.setdefault("body_written", {})
        lod = self.__dict__.setdefault("body_lod_hidden", {})
        error_px = knob("OBS_BODY_SCREEN_ERROR_PX", 0.25)
        lod_px = knob("OBS_BODY_LOD_PX", 0.5)
        lod_floor = int(knob("OBS_BODY_LOD_PRIM_FLOOR", 100))
        hysteresis = knob("OBS_BODY_LOD_HYSTERESIS", 0.2)
        if not 0 <= hysteresis < 1:
            raise ValueError("body LOD hysteresis must be in [0, 1)")
        if error_px < 0 or lod_px < 0:
            raise ValueError("body screen-error and LOD thresholds must be nonnegative pixels")
        # a sensor-owned frame judges apparent size from the sensor, not from the operator eye: the first mounted capture from the heliocentric overview hid JWST as a sub-pixel asset and returned an empty frame (session 458cdce1)
        sensor = getattr(self, "capture_origin_token", None)
        eye = getattr(self, "display_eye", self.eye) if sensor is None else sensor["eye"]
        scale = self.pixels_per_radian() if sensor is None or sensor.get("pixels_per_radian") is None else float(sensor["pixels_per_radian"])
        counts = self.__dict__.setdefault("body_prim_counts", {})
        report = {"written": 0, "skipped": 0, "hidden": 0, "viewer": "operator" if sensor is None else "sensor"}
        # one change block: every authored transform lands in a single notice so the renderer and PhysX re-sync once per frame
        with Sdf.ChangeBlock():
            for i, name in enumerate(self.ref.names):
                prim = self.stage.GetPrimAtPath("/World/Bodies/" + name)
                active = bool(s["active"][i])
                set_changed(UsdGeom.Imageable(prim).GetVisibilityAttr(), "inherited" if active else "invisible")
                if not active:
                    written.pop(name, None)
                    continue
                position = s["states"][i, :3]
                attitude = np.asarray(s["orientations"].get(name, np.eye(3)), dtype=np.float64)
                distance = max(float(np.linalg.norm(position - eye)), knob("OBS_CAMERA_NEAR_M", 0.01))
                radius = float(np.max(self.ref.radii[i]))
                if name not in counts:
                    counts[name] = sum(1 for _ in Usd.PrimRange(prim))
                # only spacecraft hierarchies take the LOD; a planet or moon stays a sub-pixel point of light; a warm-up keeps every heavy hierarchy visible so the renderer builds its geometry once before a film
                heavy = name in self.ref.crafts and counts[name] >= lod_floor
                warming = getattr(self, "asset_warm_frames", 0) > 0
                threshold = lod_px * (1 + hysteresis if lod.get(name, False) else 1 - hysteresis)
                hide = heavy and not warming and radius / distance * scale < threshold
                asset = self.stage.GetPrimAtPath(f"/World/Bodies/{name}/MetersToStage")
                if asset and lod.get(name) != hide:
                    set_changed(UsdGeom.Imageable(asset).GetVisibilityAttr(), "invisible" if hide else "inherited")
                    lod[name] = hide
                if hide:
                    # a hidden hierarchy is not re-posed; it is written again the moment it can fill a pixel
                    written.pop(name, None)
                    report["hidden"] += 1
                    continue
                translate = (position - self.origin) @ self.frame_r / self.units
                rotation = self.frame_r.T @ attitude
                previous = written.get(name)
                if previous is not None:
                    shift_px = float(np.linalg.norm(translate - previous[0])) * self.units / distance * scale
                    cosine = np.clip((np.trace(previous[1].T @ rotation) - 1) / 2, -1.0, 1.0)
                    turn_px = float(np.arccos(cosine)) * radius / distance * scale
                    if shift_px <= error_px and turn_px <= error_px:
                        report["skipped"] += 1
                        continue
                ops = self.body_ops[name]
                ops[0].Set(Gf.Vec3d(*translate))
                ops[1].Set(quat(rotation))
                written[name] = (np.array(translate, dtype=np.float64), rotation.copy())
                report["written"] += 1
        self.body_write_report = report
        return report

    def operator_model_ready(self, manipulator):
        path = self.camera.GetPath()
        view = self.view
        model = manipulator.model
        if str(view.camera_path) != str(path):
            return False
        if not hasattr(manipulator, "_UsdCameraManipulator__prim_path") or not hasattr(manipulator, "_UsdCameraManipulator__usd_context_name"):
            raise RuntimeError("native camera manipulator ownership API differs from the pinned runtime")
        previous = manipulator._UsdCameraManipulator__prim_path
        context = manipulator._UsdCameraManipulator__usd_context_name
        if str(previous) == str(path) and context == view.usd_context_name:
            return True
        adapter = getattr(self, "camera_adapter", None)
        if (adapter and adapter.pending) or any(
            model.get_as_ints(name) and model.get_as_ints(name)[0] for name in ("interaction_active", "interaction_animating")
        ):
            return False
        manipulator._restart_undoable_commands()
        manipulator._set_context(view.usd_context_name, path)
        if str(manipulator._UsdCameraManipulator__prim_path) != str(path) or manipulator._UsdCameraManipulator__usd_context_name != view.usd_context_name:
            raise RuntimeError("native manipulator refused the operator camera context")
        self.activity.emit("camera.operator_context_restored", previous=str(previous), camera_path=str(path), physical_state_modified=False)
        return True

    def invalidate_render_history(self, reason):
        """Invalidate accumulation through the installed renderer API at a discontinuity."""
        omni.usd.get_context().reset_renderer_accumulation()
        self.history_resets = getattr(self, "history_resets", 0) + 1
        self.activity.emit("renderer.history_reset", reason=reason, count=self.history_resets, api="UsdContext.reset_renderer_accumulation")

    def hold_antialiasing_across_jump(self, usd_eye, origin_shift=None):
        """Keep the renderer mode stable and invalidate history for large scene-coordinate jumps."""
        previous = getattr(self, "last_usd_eye", None)
        self.last_usd_eye = np.asarray(usd_eye, dtype=float).copy()
        if previous is None:
            return
        jump = max(float(np.linalg.norm(self.last_usd_eye - previous)), float(np.linalg.norm(origin_shift)) if origin_shift is not None else 0.0)
        if jump > knob("OBS_CAMERA_HISTORY_RESET_JUMP_M", 1e9):
            self.invalidate_render_history(f"scene-coordinate jump {jump:g} m")

    def warm_assets(self, frames=None):
        """Show every heavy spacecraft hierarchy for a number of frames so its render geometry and materials are built before the film, then let the apparent-size LOD rule resume; the first switch-in of a hidden hierarchy cost a half-second stall on take 24."""
        count = int(frames if frames is not None else knob("OBS_ASSET_WARM_FRAMES", 45))
        if count < 1:
            raise ValueError("asset warm-up needs at least one frame")
        self.asset_warm_frames = count
        self.activity.emit("assets.warm_started", frames=count, crafts=sorted(self.ref.crafts))
        return {"frames": count, "crafts": sorted(self.ref.crafts)}

    def curtain(self, fade_frames=None, hold_frames=None):
        """Dip the viewport to black over a few frames, hold, and lift it while the world and the camera keep moving: the film covers the frames a long dark-sky exposure blows out at a large scene change; the real-time path tracer ignores the antialiasing hold (D-251)."""
        import omni.ui as ui

        fade = int(fade_frames if fade_frames is not None else knob("OBS_CURTAIN_FADE_FRAMES", 5))
        hold = int(hold_frames if hold_frames is not None else knob("OBS_CURTAIN_HOLD_FRAMES", 14))
        if fade < 1 or hold < 0:
            raise ValueError("curtain needs at least one fade frame and a non-negative hold")
        if getattr(self, "curtain_rect", None) is None:
            import omni.kit.app

            window = get_active_viewport_window()
            self.curtain_frame = window.get_frame("Solar Observatory Curtain")
            with self.curtain_frame:
                self.curtain_rect = ui.Rectangle(style={"background_color": ui.color(0.0, 0.0, 0.0, 0.0)}, visible=False)
            # the lift runs on the application's own frame stream so it never depends on the camera path, a film, or a transition being alive
            self.curtain_subscription = (
                omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(lambda _event: self.advance_curtain(), name="observatory.curtain")
            )
        from .film import curtain_plan

        self.curtain_plan = curtain_plan(fade, hold, getattr(self, "curtain_plan", None))
        self.curtain_count = getattr(self, "curtain_count", 0) + 1
        self.activity.emit("camera.curtain", fade_frames=fade, hold_frames=hold)
        return {"fade_frames": fade, "hold_frames": hold, "frames": self.curtain_plan["total"]}

    def advance_curtain(self):
        """Step the curtain alpha once per application frame; without a plan the rectangle is hidden and fully transparent."""
        import omni.ui as ui

        rect = getattr(self, "curtain_rect", None)
        if rect is None:
            return
        plan = getattr(self, "curtain_plan", None)
        if not plan:
            if rect.visible:
                rect.set_style({"background_color": ui.color(0.0, 0.0, 0.0, 0.0)})
                rect.visible = False
            return
        from .film import curtain_alpha

        i = plan["frame"]
        alpha = curtain_alpha(plan, i)
        rect.visible = True
        rect.set_style({"background_color": ui.color(0.0, 0.0, 0.0, float(alpha))})
        plan["frame"] = i + 1
        if plan["frame"] >= plan["total"]:
            self.curtain_plan = None

    def lift_curtain(self):
        """Drop any planned curtain at once; a film that ends for any reason calls this so the viewport is never left dark."""
        self.curtain_plan = None
        self.advance_curtain()

    def write_camera(self, matrix, coi, origin_shift):
        from .frames import controller_rebase_state

        window = get_active_viewport_window()
        item = window._find_viewport_layer("Camera", "manipulator")
        manipulator = item.layer.manipulator
        model = manipulator.model
        adapter = self.ensure_camera_adapter(manipulator)
        model_ready = self.operator_model_ready(manipulator)
        active = (
            model_ready
            and not self.camera_owned
            and any(model.get_as_ints(name) and model.get_as_ints(name)[0] for name in ("interaction_active", "interaction_animating"))
        )
        values = {name: model.get_as_floats(name) for name in ("initial_transform", "center_of_interest_picked")}
        updates = controller_rebase_state(values, np.asarray(matrix), origin_shift, coi, active)
        tracker = getattr(manipulator, "_UsdCameraManipulator__external_change_tracker", None)
        if tracker and active:
            tracker.pause_tracking()
        try:
            if model_ready and np.any(origin_shift):
                adapter.before_rebase(origin_shift)
            if model_ready:
                for name, value in updates.items():
                    model.set_floats(name, value)
            set_changed(self.camera_op, matrix)
            self.last_camera = np.array(matrix)
            set_changed(self.camera.GetPrim().CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d), Gf.Vec3d(*coi))
            set_changed(self.camera.GetFocusDistanceAttr(), float(np.float32(np.linalg.norm(coi))))
        finally:
            if tracker and active:
                tracker.start_tracking()

    def ensure_camera_adapter(self, manipulator=None):
        from .camera_adapter import CameraFrameAdapter

        if manipulator is None:
            manipulator = get_active_viewport_window()._find_viewport_layer("Camera", "manipulator").layer.manipulator
        adapter = getattr(self, "camera_adapter", None)
        if adapter is None or adapter.manipulator is not manipulator:
            if adapter:
                adapter.close()
            adapter = CameraFrameAdapter(
                manipulator,
                str(self.camera.GetPath()),
                self.session,
                frame=lambda: {"origin_m": self.origin, "rotation": self.frame_r, "units": self.units},
                is_current=lambda: Runtime.active_instance is self and omni.usd.get_context().get_stage() == self.stage,
                emit=self.activity.emit,
                on_gesture=lambda mode: self.take_camera_control(reason=f"native {mode} gesture"),
                zoom_constraint=lambda transform, pivot, requested: self.constrain_native_zoom(transform, pivot, requested),
            )
            adapter.install()
            self.camera_adapter = adapter
            self.activity.emit("camera.adapter.ready", **adapter.capabilities())
        return adapter

    def take_camera_control(self, actual=None, reason="native camera change"):
        actual = np.asarray(self.camera_op.Get()) if actual is None else actual
        self.eye = self.origin + self.frame_r @ (actual[3, :3] * self.units)
        self.rotation = self.frame_r @ actual[:3, :3].T
        coi = self.camera.GetPrim().GetAttribute("omni:kit:centerOfInterest").Get()
        if coi is None:
            raise RuntimeError("native camera center of interest is missing")
        self.target = self.eye + self.rotation @ (np.asarray(coi) * self.units)
        self.last_camera = actual.copy()
        was_owned = getattr(self, "camera_owned", True)
        self.camera_owned = False
        self.follow_enabled = False
        self.cancel_transition()
        self.cancel_tour(reason)
        if self.recording.active:
            self.recording.stop(reason)
        if was_owned:
            self.activity.emit("camera.manual_takeover", reason=reason, camera_distance_m=float(np.linalg.norm(self.eye - self.target)))

    def apply_snapshot(self, snapshot):
        if self.camera_owned and getattr(self, "follow_enabled", True):
            overview = self.preset == "inspector_overview"
            anchor = (
                self.encounter.target
                if overview
                else "Sun"
                if self.preset in ("solar_overview", "solar_system")
                else {"heliocentric": "Sun", "earth": "Earth", "moon": "Moon", "sun_earth_rotating": "Earth", "barycentric": None}[self.frame]
                if self.preset.startswith("orbit_")
                else self.focus
            )
            if anchor is None:
                self.snapshot = snapshot
                if hasattr(getattr(self, "overlay", None), "observe_snapshot"):
                    self.overlay.observe_snapshot(snapshot)
                return
            inspector = anchor == "VERITAS"
            framing = anchor in FRAMING_TARGETS
            index = None if inspector or framing else self.ref.indices[anchor]
            if framing and not (self.framing_active(anchor, snapshot) and self.framing_active(anchor)):
                self.cancel_transition()
                self.follow_enabled = False
                self.activity.emit(
                    "camera.follow.warning",
                    focus=anchor,
                    reason="Framing anchor crossed its state coverage boundary; camera pose retained and follow disabled.",
                )
                self.snapshot = snapshot
                if hasattr(getattr(self, "overlay", None), "observe_snapshot"):
                    self.overlay.observe_snapshot(snapshot)
                return
            # the recorded mission serves VERITAS only inside its archive coverage; outside it the follow stops like any body without state
            inspector_uncovered = inspector and (self.encounter.packet is None or self.encounter.previous_packet is None)
            if inspector_uncovered or (not inspector and not framing and (not snapshot["active"][index] or not self.snapshot["active"][index])):
                self.cancel_transition()
                self.follow_enabled = False
                self.activity.emit(
                    "camera.follow.warning", focus=anchor, reason="Target crossed its state coverage boundary; camera pose retained and follow disabled."
                )
                self.snapshot = snapshot
                if hasattr(getattr(self, "overlay", None), "observe_snapshot"):
                    self.overlay.observe_snapshot(snapshot)
                return
            before = (
                np.array(self.encounter.previous_packet["body_state"][:3])
                if inspector
                else self.framing_state(anchor, self.snapshot)[:3]
                if framing
                else self.snapshot["states"][index, :3]
            )
            after = (
                np.array(self.encounter.packet["body_state"][:3])
                if inspector
                else self.framing_state(anchor, snapshot)[:3]
                if framing
                else snapshot["states"][index, :3]
            )
            orientation = np.eye(3)
            if overview:
                orientation = snapshot["orientations"][anchor] @ self.snapshot["orientations"][anchor].T
            if inspector and self.preset.startswith("inspector_"):
                orientation = np.array(self.encounter.packet["body_to_inertial"]) @ np.array(self.encounter.previous_packet["body_to_inertial"]).T
            if self.preset in ("surface", "north_pole", "south_pole"):
                orientation = snapshot["orientations"].get(anchor, np.eye(3)) @ self.snapshot["orientations"].get(anchor, np.eye(3)).T
            if self.preset == "sky" and getattr(self, "sky_tracking", None) == "registered_boresight":
                orientation = snapshot["orientations"][anchor] @ self.snapshot["orientations"][anchor].T
            from .telescope_views import PRESETS, tracking_basis

            if self.preset in PRESETS:
                solar = self.ref.indices["Sun"]
                current_relative = snapshot["states"][index] - snapshot["states"][solar]
                previous_relative = self.snapshot["states"][index] - self.snapshot["states"][solar]
                current_basis = tracking_basis(self.preset, snapshot["orientations"][anchor], current_relative[:3], current_relative[3:])
                previous_basis = tracking_basis(self.preset, self.snapshot["orientations"][anchor], previous_relative[:3], previous_relative[3:])
                orientation = current_basis @ previous_basis.T
                geometry = self.telescope_geometry(anchor)
                offset = (np.asarray(geometry["minimum_m"]) + np.asarray(geometry["maximum_m"])) / 2
                before = before + self.snapshot["orientations"][anchor] @ offset
                after = after + snapshot["orientations"][anchor] @ offset

            def transport(point):
                return after + orientation @ (point - before)

            self.eye = transport(self.eye)
            self.target = transport(self.target)
            if not getattr(self, "camera_adapter", None) or self.camera_adapter.can_rebase():
                # the origin is a precision anchor up to the rebase threshold away: turned with the anchor it swings every stage coordinate on that lever arm (about 100 m per inspector update, session ee1960f4), so it takes the translation only
                self.origin = self.origin + (after - before)
            self.rotation = orientation @ self.rotation
            aimed = self.track_view(snapshot, self.eye, self.rotation)
            if aimed is not None:
                self.target, self.rotation = aimed
            if hasattr(self, "previous_guard_eye"):
                self.previous_guard_eye = transport(self.previous_guard_eye)
            if self.transition:
                for key in ("eye0", "target0", "eye1", "target1"):
                    self.transition[key] = transport(self.transition[key])
                if "arc_center" in self.transition:
                    self.transition["arc_center"] = transport(self.transition["arc_center"])
                for key in ("up0", "up1"):
                    if key in self.transition:
                        self.transition[key] = orientation @ self.transition[key]
                if "route" in self.transition:
                    self.transition["route"].transport(transport, orientation)
                if "orientation" in self.transition:
                    self.transition["orientation"].transport(orientation)
            elif overview and getattr(self, "encounter_overview_autofit", False):
                pose = self.encounter_camera_pose(snapshot, self.encounter.packet)
                self.eye = pose["eye"]
                self.target = pose["target"]
                self.rotation = pose["rotation"]
        self.snapshot = snapshot
        if hasattr(getattr(self, "overlay", None), "observe_snapshot"):
            self.overlay.observe_snapshot(snapshot)

    def guard_camera(self):
        from .camera_guard import arc_shell_clearance, constrain_segment, surface_point, surface_radius_bound

        previous = getattr(self, "previous_guard_eye", self.eye.copy())
        original = self.eye.copy()
        reports = []
        clearances = []
        for i, body in enumerate(self.ref.bodies):
            if "spice_id" not in body or not self.snapshot["active"][i]:
                continue
            center = self.snapshot["states"][i, :3]
            basis = self.snapshot["orientations"][body["name"]]
            a = basis.T @ (previous - center)
            b = basis.T @ (self.eye - center)
            delta = b - a
            denominator = np.dot(delta, delta)
            closest = a + np.clip(-np.dot(a, delta) / denominator, 0.0, 1.0) * delta if denominator else b
            radius = max(self.ref.radii[i])
            route = getattr(self, "guard_route", None)
            if route and np.array_equal(previous, route["start"]) and np.array_equal(self.eye, route["end"]):
                factory = self.terrain.factory if self.terrain.ready else None
                model = factory.models.get(body["name"]) if factory else None
                clearance = route["route"].minimum_distance(center, route["lo"], route["hi"]) - surface_radius_bound(self.ref.radii[i], model)
                if clearance > knob("OBS_CAMERA_CLEARANCE_M", 1.0) + knob("OBS_CAMERA_GUARD_POSITION_TOL_M", 0.001):
                    clearances.append(clearance)
                    continue
            if np.linalg.norm(closest) > radius * knob("OBS_CAMERA_GUARD_BROAD_RADII", 1.05):
                continue
            factory = self.terrain.factory if self.terrain.ready else None
            model = factory.models.get(body["name"]) if factory else None
            classify = factory.classify if model and body["name"] == "Earth" else None
            arc = getattr(self, "guard_arc", None)
            if arc and np.array_equal(previous, arc["start"]) and np.array_equal(self.eye, arc["end"]):
                bound = arc_shell_clearance(previous, self.eye, arc["center"], center, surface_radius_bound(self.ref.radii[i], model))
                if bound > knob("OBS_CAMERA_CLEARANCE_M", 1.0) + knob("OBS_CAMERA_GUARD_POSITION_TOL_M", 0.001):
                    clearances.append(bound)
                    self.activity.emit(
                        "camera.arc_clearance",
                        body=body["name"],
                        minimum_clearance_bound_m=bound,
                        interval_start_m=previous.tolist(),
                        interval_end_m=self.eye.tolist(),
                        arc_center_m=arc["center"].tolist(),
                        method="monotone logarithmic radius and reverse triangle inequality",
                    )
                    continue
            corrected, report = constrain_segment(
                a, b, self.ref.radii[i], model, classify, ocean_mask=factory.water if model and body["name"] == "Earth" else None
            )
            if report:
                self.eye = center + basis @ corrected
                reports.append({"body": body["name"], **report})
            surface, normal = surface_point(corrected, self.ref.radii[i], model, classify)
            clearances.append(float(np.dot(corrected - surface, normal)))
        if reports:
            if not self.camera_owned:
                self.target += self.eye - original
            else:
                self.rotation = look_rotation(self.eye, self.target, self.rotation[:, 1], previous_rotation=self.rotation)
            self.cancel_transition()
            self.cancel_tour("camera surface-clearance constraint")
            self.camera_rebased = True
            self.activity.emit("camera.clearance.warning", constraints=reports, camera_only=True)
        self.previous_guard_eye = self.eye.copy()
        self.camera_surface_clearance_m = min(clearances) if clearances else None

    def rebase_camera(self):
        snapshot = getattr(self, "display_snapshot", self.snapshot)
        eye = getattr(self, "display_eye", self.eye)
        allowance = knob("OBS_ORIGIN_POSITION_ERROR_M", 0.01)
        if allowance <= 0:
            raise ValueError("camera-relative position allowance must be positive")
        threshold = allowance / np.finfo(np.float32).eps
        # the origin rides on the focus body whenever the camera's own float32 error, seen against the nearest surface, stays under the screen-error knob;
        # near a surface (a flyover) that test fails and the origin rides the camera under the absolute allowance as before
        desired = None
        index = self.ref.indices.get(self.focus)
        packet = getattr(self, "display_packet", getattr(getattr(self, "encounter", None), "packet", None))
        inspector_visible = packet is not None and bool(packet.get("active", False))
        position = np.asarray(packet["body_state"][:3]) if self.focus == "VERITAS" and inspector_visible else None
        if index is not None and bool(snapshot["active"][index]):
            position = snapshot["states"][index, :3]
        precision_rebase = False
        self.origin_precision_report = None
        # a camera blend keeps whatever anchor it started with: the clearance guard measures the flight in one frame of reference
        blending = getattr(self, "transition", None) is not None
        if bool(knob("OBS_ORIGIN_FOLLOWS_FOCUS", 1)) and not blending and position is not None:
            active = np.asarray(snapshot["active"], dtype=bool)
            clearance = np.linalg.norm(snapshot["states"][active, :3] - eye, axis=1) - np.max(self.ref.radii[active], axis=1)
            nearest = float(np.min(clearance)) if len(clearance) else np.inf
            inspector_clearance = None
            if inspector_visible:
                bounds = np.asarray(packet["body_bounds_m"], dtype=float)
                local_eye = (eye - np.asarray(packet["body_state"][:3])) @ np.asarray(packet["body_to_inertial"])
                outside = np.maximum(np.maximum(bounds[0] - local_eye, local_eye - bounds[1]), 0.0)
                inspector_clearance = float(np.linalg.norm(outside))
                nearest = min(nearest, inspector_clearance)
            nearest = max(nearest, knob("OBS_CAMERA_NEAR_M", 0.01))
            scale = np.finfo(np.float32).eps * self.pixels_per_radian() / nearest
            precision_px = float(np.linalg.norm(eye - position)) * scale
            current_precision_px = float(np.linalg.norm(eye - self.origin)) * scale
            budget = knob("OBS_BODY_SCREEN_ERROR_PX", 0.25)
            if precision_px <= budget:
                desired = position
            elif self.focus == "VERITAS":
                precision_rebase = current_precision_px > budget
            self.origin_precision_report = {"anchor": self.focus, "nearest_surface_bound_m": nearest, "inspector_surface_bound_m": inspector_clearance, "anchor_error_px": precision_px, "current_origin_error_px": current_precision_px, "budget_px": budget}
        displacement = float(np.linalg.norm(eye - self.origin))
        if desired is None and displacement <= threshold and not precision_rebase:
            return
        if desired is not None and np.array_equal(desired, self.origin):
            return
        if getattr(self, "camera_adapter", None) and not self.camera_adapter.can_rebase():
            return
        shift = float(np.linalg.norm((eye if desired is None else desired) - self.origin))
        self.origin = (eye if desired is None else desired).copy()
        self.camera_rebased = True
        # the Sensor Wall's render products read one frame across a shift this large as garbage; under the history-reset jump it resets nothing, so the wall counts it and holds its read
        if shift > knob("OBS_WALL_REBASE_HOLD_M", 1e7):
            self.origin_jumps = getattr(self, "origin_jumps", 0) + 1
        if time.perf_counter() - getattr(self, "last_rebase_report", 0.0) >= knob("OBS_ORIGIN_LOG_INTERVAL_S", 1.0):
            self.last_rebase_report = time.perf_counter()
            self.activity.emit(
                "camera.origin_rebased",
                displacement_m=displacement,
                threshold_m=threshold,
                anchor=self.focus if desired is not None else "camera",
                manual_control_preserved=not self.camera_owned,
            )

    def refresh_activity_display(self):
        from .capture_status import camera_check_status
        from .presentation import action_status, encounter_status

        label = getattr(self, "telemetry_label", None)
        if label is not None:
            text = label.text
            for marker in ("\nVERITAS encounter test:", "\nVERITAS local encounter test |", "\nVERITAS mission |"):
                text = text.split(marker, 1)[0]
            packet = getattr(getattr(self, "encounter", None), "packet", None)
            label.text = text + ("\n" + encounter_status(packet, self.snapshot["et"], self.playing, camera_check_status(self)) if packet else "")
        if self.activity.last_action:
            action = self.activity.last_action
            record = self.activity.operations.get(action.get("operation"), action)
            self.activity_label.text = action_status(record)
        from .director import update_director

        update_director(self)

    def update(self, event):
        now = time.perf_counter()
        dt = now - self.last_update
        self.last_update = now
        try:
            if omni.usd.get_context().get_stage() != self.stage:
                raise RuntimeError("stage changed; this observatory session is stale")
            self.timeline.drain()
            if self.capture_hold:
                self.refresh_activity_display()
                set_changed(self.camera_op, self.capture_hold["matrix"])
                self.last_camera = np.asarray(self.capture_hold["matrix"]).copy()
                if now - self.last_telemetry >= knob("OBS_TELEMETRY_INTERVAL_S", 5.0):
                    self.last_telemetry = now
                    atomic_json(
                        self.root / "heartbeats/runtime.json",
                        {
                            "utc": utc(),
                            "state": self.state(),
                            "phase": "synchronized scientific capture",
                            "capture_elapsed_s": now - self.capture_hold["started"],
                            "render_fps": float(self.view.fps),
                        },
                    )
                return
            actual = np.array(self.camera_op.Get())
            if self.last_camera is not None and not np.allclose(actual, self.last_camera, rtol=0, atol=knob("OBS_CAMERA_TAKEOVER_TOLERANCE", 1e-10)):
                self.take_camera_control(actual)
            poll_started = time.perf_counter()
            self.poll_snapshot()
            poll_elapsed = time.perf_counter() - poll_started
            # interactive playback carries the wall time spent waiting on the solver into the next request; captures and recordings keep one frame per step
            stepped = self.capture_hold or getattr(getattr(self, "recorder", None), "busy", False) or getattr(getattr(self, "recording", None), "active", False)
            carry_s = 0.0 if stepped else knob("OBS_TRANSPORT_CARRY_S", 0.5)
            target = self.transport.next_target(
                dt, busy=self.physics.future is not None or self.calendar_task is not None or self.physics.provider.mode != "builtin", carry_s=carry_s
            )
            via = None
            if target is not None:
                if solver_owned(getattr(self, "encounter", None)):
                    # a step past the solver's longest interval is flown as a chain of intervals within the limit in one exchange, up to the knob's count
                    # a microsecond inside the limit: epoch differences near 8e8 s carry about 1e-7 s of rounding, and the solver refuses an interval past its limit
                    limit = self.encounter.maximum_step_s - 1e-6
                    pieces = max(1, min(int(np.ceil((target - self.snapshot["et"]) / limit)), int(knob("OBS_ENCOUNTER_CHAIN_MAX", 2))))
                    target = min(target, self.snapshot["et"] + pieces * limit)
                    step = (target - self.snapshot["et"]) / pieces
                    via = [self.snapshot["et"] + step * index for index in range(1, pieces)] or None
                if coordinate(self.ref, target)["year"] != self.year and not getattr(self, "calendar_worker_source_verified", True):
                    self.pause()
                    self.activity.emit(
                        "transport.calendar.warning",
                        reason="preserved worker trajectory source is older; a verified v2 calendar manifest must be prepared before crossing this year",
                    )
                elif self.physics.mode == "dynamics" and target < self.physics.seed_et:
                    self.pause()
                    self.activity.emit("physics.boundary", reason="reached dynamics branch seed; select an earlier branch to continue backward")
                elif self.physics.request(target, via):
                    self.transport.submitted(target)
                    self.et = target
            self.timeline.sync()
            self.guard_arc = None
            self.guard_route = None
            completed_transition = None
            if self.transition:
                tr = self.transition
                t = min(1.0, (now - tr["start"]) / tr["duration"])
                ease = ease_curve(t, tr.get("ease", "smoothstep"), knob("OBS_CAMERA_ROLLING_EASE_SMOOTHNESS", 0.6))
                if now - tr.get("last_progress", tr["start"]) >= knob("OBS_ACTION_PROGRESS_INTERVAL_S", 0.5):
                    tr["last_progress"] = now
                    self.activity.progress(tr.get("future"), fraction=t, preset=tr["name"], focus=self.focus)
                target = (1 - ease) * tr["target0"] + ease * tr["target1"]
                start_eye = self.eye.copy()
                self.target = target
                if "route" in tr:
                    self.eye = tr["route"].position(ease)
                    self.guard_route = {"route": tr["route"], "start": start_eye, "end": self.eye.copy(), "lo": tr["route_fraction"], "hi": ease}
                    tr["route_fraction"] = ease
                else:
                    self.eye = camera_arc(tr["eye0"], tr["eye1"], tr["arc_center"], ease)
                    self.guard_arc = {"start": start_eye, "end": self.eye.copy(), "center": tr["arc_center"].copy()}
                distance = float(np.linalg.norm(self.eye - self.target))
                up = camera_arc(tr["up0"], tr["up1"], np.zeros(3), ease) if "up1" in tr else [0, 0, 1]
                self.rotation = (
                    tr["orientation"].position(self.eye, self.target, ease)
                    if "orientation" in tr
                    else look_rotation(self.eye, self.target, up, previous_rotation=self.rotation)
                )
                if t == 1:
                    completed_transition = tr
            if self.flyover:
                self.flyover.update(now)
            if self.tour:
                self.tour.update(now)
            if self.film:
                self.film.update(now)
            self.apply_startup_layout()
            self.settle_layout()
            self.guard_camera()
            phases = {"physical_poll": poll_elapsed, "camera_and_controls": time.perf_counter() - now - poll_elapsed}
            for name, fn in [("scene", self._render), ("terrain", self.terrain.update), ("sky", self.sky.update), ("annotations", self.overlay.update), ("sensor_wall", self.update_wall)]:
                started = time.perf_counter()
                fn()
                phases[name] = time.perf_counter() - started
            phases["frame_callback"] = time.perf_counter() - now
            self.latest_phase_wall_s = phases
            if getattr(self, "perf_monitor", None) is not None:
                self.perf_monitor.tick({**phases, **{f"wall_{key[:-2]}": value for key, value in getattr(self.sensor_wall, "timing", {}).items()}})
            if completed_transition is not None and self.transition is completed_transition:
                distance = float(np.linalg.norm(self.eye - self.target))
                self.transition = None
                self.activity.emit("camera.arrived", preset=completed_transition["name"], focus=self.focus, distance_m=distance)
                future = completed_transition.get("future")
                if future and not future.done():
                    future.set_result({"preset": completed_transition["name"], "focus": self.focus, "distance_m": distance, "camera_applied": True})
            # labels, the force panel and Director enablement are human-rate surfaces; a full state export every render frame is not
            if now - self.last_ui_refresh < 1 / knob("OBS_UI_REFRESH_HZ", 10.0):
                return
            self.last_ui_refresh = now
            self.enforce_render_resolution()
            self.enforce_frame_budget()
            self.enforce_antialiasing()
            self.tick_tracking()
            try:
                self.auto_lamps()
            except Exception as exc:  # noqa: BLE001 - a failed light plan is reported with its traceback in the activity log; the Director keeps running and the lights keep their last state
                import traceback

                self.activity.emit("veritas.lamp_plan.error", message=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            try:
                self.sensor_wall.refresh()
            except Exception as exc:  # noqa: BLE001 - a failed readout is reported in the Console and the activity log; the Director keeps refreshing
                self.activity.emit("sensor_wall.refresh.warning", message=f"{type(exc).__name__}: {exc}")
            state = self.state()
            civil = state["calendar"]
            self.clock_label.text = f"{self.snapshot['clock']['utc']} UTC\n{self.snapshot['clock']['tdb']} TDB\n{self.physics.mode} | {self.focus} | {self.frame} | {'playing' if self.playing else 'paused'} | requested {self.rate:g}×\nUTC day {civil['day']:.6f} of {civil['days']} in {civil['year']}"
            self.paths_label.text = (
                "Paths: full dated planetary cycles, spacecraft source coverage and sampled active branches. Dashed segments follow the displayed epoch. "
                + VERITAS_TRANSFER_DISCLOSURE
                + ("\n" + self.design_paths.legend() if self.paths_visible and self.design_paths_visible else "\nSeparate mission-design paths are hidden.")
            )
            distance = "unavailable" if state["camera_distance_m"] is None else f"{state['camera_distance_m']:.6g} m"
            owner = state["physical_provider"]
            provider = owner["provider"]
            self.telemetry_label.text = f"Rendered FPS: {self.view.fps:.2f} | native output {self.view.resolution}\nPosition (m): {state['position_m']}\nRelative velocity (m/s): {state['relative_velocity_m_s']}\nCamera distance: {distance}\nPhysical owner: {provider['id']} | {owner['mode']}.\nPhysX owns applicable local contacts only."
            if state["branch_seed"] is not None:
                self.telemetry_label.text += f"\nBranch start: {state['branch_seed']['utc']} UTC; propagated span {state['propagated_span_s']:.6g} s.\nReference position residual: {state['reference_residual_m'].get(self.focus, 'unavailable')} m."
            else:
                self.telemetry_label.text += f"\nExternal branch: {state['branch']}; force model and reference residuals unavailable.\nProducer process: {owner['external_process']['status']}; packets are truth, not sensor observations."
            force_budget = self.forces()
            budget = force_budget.get("bodies", {}).get(self.focus)
            if "forces" in self.tool_windows and self.force_panel.window.visible and "force_budget" in self.snapshot:
                self.force_panel.update(force_budget)
            if budget:
                self.telemetry_label.text += f"\nModeled orbital acceleration: {budget['total_magnitude_m_s2']:.6g} m/s²; illuminated solar fraction {budget['illuminated_solar_fraction']}.\nForces opens the complete orbital budget; Physics opens local PhysX diagnostics."
            if self.focus == "Earth" and self.terrain.ready:
                ocean = self.terrain.factory.ocean
                ocean_state = self.terrain.ocean_state()
                water = ocean_state.get("water_leaving")
                reference = water["reference_period"] if water else ocean.manifest["reference_period"]
                provider = water.get("provider", "source manifest") if water else ocean.manifest.get("provider", "source manifest")
                self.telemetry_label.text += f"\nOcean color: {provider} | reference {reference}.\nWind: {ocean_state['wind_utc']} | {ocean_state['epoch_mode']}.\nReference observations do not follow the simulated date."
                layers = self.terrain.factory.earth_layers["layers"]
                self.telemetry_label.text += f"\nClouds: {layers['clouds']['product']}.\nNight lights: {layers['night_lights']['product']}.\n{self.terrain.factory.earth_layers['qualification']}."
            if self.flyover:
                self.telemetry_label.text += f"\nSurface flight: {self.flyover.route.body} | {self.flyover.phase}"
            if self.tour:
                self.telemetry_label.text += f"\nTour: {self.tour.state()['title']} | {self.tour.phase}"
            if self.film:
                self.telemetry_label.text += f"\nFilm: {self.film.state()['chapter_title']} | {self.film.phase}"
            self.refresh_activity_display()
            if now - self.last_telemetry >= knob("OBS_TELEMETRY_INTERVAL_S", 5.0):
                self.last_telemetry = now
                atomic_json(
                    self.root / "heartbeats/runtime.json",
                    {
                        "utc": utc(),
                        "state": state,
                        "update_interval_s": dt,
                        "phase_wall_s": phases,
                        "render_fps": float(self.view.fps),
                        "render_frame_info": {k: v for k, v in self.view.frame_info.items() if k != "metadata"},
                    },
                )
        except Exception as exc:
            self.pause()
            if self.transition and self.transition.get("future") and not self.transition["future"].done():
                self.transition["future"].set_exception(exc)
            self.cancel_tour(f"runtime error: {exc}")
            import traceback

            self.runtime_error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(), "utc": utc()}
            self.activity.emit("runtime.error", **self.runtime_error)
            atomic_json(self.root / "logs" / self.session / "runtime_error.json", self.runtime_error)
            if hasattr(self, "activity_label"):
                self.activity_label.text = f"Runtime halted: {type(exc).__name__}: {exc}\nFull traceback: Isaac console and runtime_error.json."
            self.transition = None
            self.sub = None
            from .director import update_director

            update_director(self)

    def close(self):
        existing = getattr(self, "_close_task", None)
        if existing is not None:
            return existing
        interval = knob("OBS_CAPTURE_PROGRESS_S", 2.0)
        if not np.isfinite(interval) or interval <= 0:
            raise ValueError("OBS_CAPTURE_PROGRESS_S must be finite and positive")
        try:
            caller = asyncio.current_task()
        except RuntimeError:
            caller = None
        if caller is not None and caller in getattr(self, "capture_tasks", set()):
            raise RuntimeError("request runtime shutdown from outside its owned action tasks")
        self.readiness = "runtime closing"
        self.playing = False
        self.sub = None
        if getattr(self, "transport", None):
            self.transport.playing = False
            self.transport.closed = True
        if getattr(self, "timeline", None):
            self.timeline.close()
        if getattr(self, "director_menu", None):
            self.remove_director_menu()
        if getattr(self, "transition", None):
            self.cancel_transition()
        if getattr(self, "tour", None):
            self.cancel_tour("runtime closing")
        if getattr(self, "perf_monitor", None) is not None:
            self.perf_monitor.close()
        if getattr(self, "sensor_wall", None) is not None:
            self.sensor_wall.release()
        started = time.perf_counter()
        owned = set()
        failures = []

        def emit(event, **values):
            try:
                if getattr(self, "activity", None):
                    self.activity.emit(event, session=getattr(self, "session", "initialization incomplete"), **values)
            except Exception as exc:
                carb.log_error(f"Runtime shutdown reporting failed: {exc}")

        def collect():
            candidates = set(getattr(self, "capture_tasks", set()))
            calendar_task = getattr(self, "calendar_task", None)
            if calendar_task is not None and not getattr(getattr(self, "physics", None), "provider", None):
                candidates.add(calendar_task)
            for task in candidates - owned:
                if not task.done():
                    task.cancel()
            owned.update(candidates)
            return {task for task in owned if not task.done()}

        def report(pending):
            try:
                frame_info = self.view.frame_info
            except Exception:
                frame_info = {}
            values = {
                "phase": "waiting for owned asynchronous cleanup",
                "elapsed_s": time.perf_counter() - started,
                "pending_tasks": [{"name": task.get_name(), "operation": getattr(task, "observatory_operation", None)} for task in pending],
                "completed_tasks": sum(task.done() for task in owned),
                "frame_number": frame_info.get("frame_number"),
                "render_samples": frame_info.get("progression"),
            }
            emit("runtime.close.progress", **values)
            try:
                if getattr(self, "activity_label", None):
                    self.activity_label.text = f"Closing: waiting for {len(pending)} owned tasks; renderer frame {values['frame_number']}."
            except Exception as exc:
                carb.log_error(f"Runtime shutdown display failed: {exc}")

        collect()

        async def drain():
            try:

                async def wait_owned():
                    pending = collect()
                    while pending:
                        report(pending)
                        try:
                            await asyncio.wait(pending, timeout=interval)
                        except asyncio.CancelledError:
                            emit("runtime.close.cancelled", message="shutdown cancellation deferred until owned cleanup finishes")
                        pending = collect()

                await wait_owned()
                recorder = getattr(self, "recorder", None)
                if recorder and getattr(recorder, "attached", False):
                    owned.add(asyncio.ensure_future(recorder.release()))
                    await wait_owned()
                for task in owned:
                    if not task.cancelled():
                        failure = task.exception()
                        if failure is not None:
                            failures.append({"resource": task.get_name(), "error": f"{type(failure).__name__}: {failure}"})
                resources = [
                    (name, getattr(self, name, None), "close") for name in ("encounter", "physics", "recorder", "camera_adapter", "overlay", "sky", "terrain")
                ]
                resources.extend((f"tool window {name}", window, "destroy") for name, window in getattr(self, "tool_windows", {}).items())
                resources.append(("director window", getattr(self, "window", None), "destroy"))
                for name, resource, method in resources:
                    if resource is not None:
                        try:
                            from inspect import isawaitable

                            completion = getattr(resource, method)()
                            if isawaitable(completion):
                                task = asyncio.ensure_future(completion)
                                while not task.done():
                                    try:
                                        await asyncio.wait([task], timeout=interval)
                                    except asyncio.CancelledError:
                                        emit("runtime.close.cancelled", message="resource cleanup cancellation deferred until owned drainage finishes")
                                task.result()
                        except Exception as exc:
                            failures.append({"resource": name, "error": f"{type(exc).__name__}: {exc}"})
                if failures:
                    raise RuntimeError(f"Runtime cleanup failed: {failures}")
                self.readiness = "runtime closed"
                emit("runtime.closed", elapsed_s=time.perf_counter() - started, drained_tasks=len(owned))
            except Exception as exc:
                self.readiness = "runtime cleanup failed"
                emit("runtime.close.failed", message=f"{type(exc).__name__}: {exc}", failures=failures, elapsed_s=time.perf_counter() - started)
                raise

        self._close_task = asyncio.ensure_future(drain())
        self._close_task.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)
        return self._close_task
