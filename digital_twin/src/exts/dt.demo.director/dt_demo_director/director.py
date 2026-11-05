"""Demo director model: stage discovery, mission clock with labelled rates, telemetry lookup from the validated csv tables, camera presets from the calibrated body frame, bookmarks, readiness, and the rehearsal scripts. No UI here; the HUD and the MCP handlers read this object."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import carb
import carb.settings
import numpy as np
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom

SECONDS_PER_DAY = 86400.0
READINESS_ROOT = "/jwst/readiness"


def knob(name: str, default: str) -> str:
    """Environment knob with a documented inline default."""
    return os.environ.get(name, default)


# the director drives the viewport's own session camera: the viewport manipulator authors that prim in the session
# layer, so a mouse orbit or zoom lands in the same layer the director writes and is never masked (a camera the
# director defined itself was navigable in name only: Kit wrote the mouse pose to the root layer under the stronger
# session opinion, measured 2026-09-17)
DIRECTOR_CAMERA = knob("DT_DEMO_CAMERA_PATH", "/OmniverseKit_Persp")
CENTER_OF_INTEREST_ATTR = "omni:kit:centerOfInterest"
LIGHTING_MODE_KEY_ROOT = "/exts/omni.kit.viewport.menubar.lighting/lightingMode"


def _load_geometry():
    """The numpy-only preset geometry from the same source tree this extension lives in, loaded by path so the dtlib package (pandas) is never imported inside Kit."""
    candidate = Path(knob("DT_DEMO_GEOMETRY_PATH", str(Path(__file__).resolve().parents[3] / "dtlib" / "demogeometry.py")))
    module = types.ModuleType("dt_demogeometry")
    module.__file__ = str(candidate)
    # dataclasses resolve string annotations through sys.modules, so the module is registered before it runs
    sys.modules["dt_demogeometry"] = module
    exec(compile(candidate.read_text(encoding="utf-8"), str(candidate), "exec"), module.__dict__)
    return module


GEOMETRY = _load_geometry()

# mission seconds per presentation second and the label the HUD shows; the "real time" key is exact 1:1
RATE_PRESETS = {
    "real_time": (1.0, "1x real time (1 mission s / s)"),
    "1h_per_s": (3600.0, "1 mission hour / second"),
    "6h_per_s": (21600.0, "6 mission hours / second (one source sample / second)"),
    "1d_per_s": (86400.0, "1 mission day / second"),
    "6d_per_s": (518400.0, "6 mission days / second"),
    "15d_per_s": (1296000.0, "15 mission days / second"),
    "30d_per_s": (2592000.0, "30 mission days / second (a year in twelve seconds)"),
    "90d_per_s": (7776000.0, "90 mission days / second (a year in four seconds)"),
}
MODES = ("Reference Replay", "Epoch Inspection", "Live Maneuver", "Recorded History")


def read_csv_table(path: Path) -> dict[str, np.ndarray]:
    """A csv as a dict of numpy columns; numeric columns become float64, others stay strings."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    table: dict[str, np.ndarray] = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        try:
            table[key] = np.array([float(v) if v not in ("", "True", "False") else (1.0 if v == "True" else (0.0 if v == "False" else np.nan)) for v in values], dtype=np.float64)
        except ValueError:
            table[key] = np.array(values, dtype=object)
    return table


class Director:
    """One instance per Kit process; reconfigures itself on every stage open."""

    GEOMETRY = GEOMETRY

    def __init__(self) -> None:
        from . import truescale as _truescale
        self._truescale_module = _truescale
        self.truescale = None
        self.settings = carb.settings.get_settings()
        self.timeline = omni.timeline.get_timeline_interface()
        self.data_dir = Path(self.settings.get("/jwst/demo/dataDir") or knob("DT_DEMO_DATA_DIR", "/data/scratch/ov-pool/demo_data"))
        self.fov_deg = float(knob("DT_DEMO_FOV_DEG", "40"))
        self.occupancy = float(knob("DT_DEMO_OCCUPANCY", "0.7"))
        self.alpha_deg = float(knob("DT_DEMO_SUNWARD_ALPHA_DEG", "45"))
        self.inspection_deg_per_s = float(knob("DT_DEMO_INSPECTION_DEG_PER_S", "12"))
        self.max_event_bookmarks = int(knob("DT_DEMO_MAX_EVENT_BOOKMARKS", "6"))
        self.max_frame_dt_s = float(knob("DT_DEMO_MAX_FRAME_DT_S", "0.5"))
        self._last_tick = 0.0
        self.kind = "none"
        self.crafts: list[str] = []
        self.focus: str = ""
        self.jd_first = 0.0
        self.jd_last = 0.0
        self.samples = 0
        self.seconds_per_code = 21600.0
        self.tcps = 24.0
        self.jd = 0.0
        self.playing = False
        self.direction = 1
        self.rate_key = "1d_per_s"
        self.hold_epoch = False
        self.mode = "Reference Replay"
        self.preset = ""
        self.camera_path = ""
        self.inspection_azimuth_deg = 0.0
        self.telemetry: dict[str, dict[str, np.ndarray]] = {}
        self.states: dict[str, dict[str, np.ndarray]] = {}
        self.dual: dict[str, np.ndarray] = {}
        self.sidecars: dict[str, dict] = {}
        self.maneuvers: list[dict] = []
        self.validation: dict = {}
        self.bookmarks: list[dict] = []
        self.stage_path = ""
        self.last_error = ""
        self.configured_at = 0.0
        self.pilot = None
        self.dynamics = None
        self.inspector = None
        self._frame_dt: list[float] = []
        # the last camera matrix the director wrote (rows: right, up, back, eye); a live matrix that differs from
        # it is the operator's mouse, and a write that equals it is skipped so a paused scene costs no Hydra sync
        self._last_cam_matrix: np.ndarray | None = None
        self._last_clipping: tuple[float, float] | None = None
        self._camera_intrinsics_done = False
        self._lighting_checked = 0.0
        self.lighting_check_s = float(knob("DT_DEMO_LIGHTING_CHECK_S", "1.0"))

    # ------------------------------------------------------------------ configuration
    def configure(self) -> dict:
        """Read the open stage and the data dir; publish DEMO_READY with what was found."""
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        self.stage_path = ctx.get_stage_url() or ""
        self.last_error = ""
        if stage is None:
            self.kind = "none"
            return self.state()
        world = stage.GetPrimAtPath("/World")
        self.tcps = float(stage.GetTimeCodesPerSecond() or 24.0)
        jd_first = world.GetAttribute("astro:jdTdbFirst").Get() if world else None
        jd_last = world.GetAttribute("astro:jdTdbLast").Get() if world else None
        samples = world.GetAttribute("astro:sampleCount").Get() if world else None
        if jd_first is None or samples is None:
            self.kind = "unknown"
            self.crafts = []
            self._publish_ready(False, "stage carries no astro:jdTdbFirst / astro:sampleCount; not a flight or overview stage")
            return self.state()
        self.jd_first, self.jd_last, self.samples = float(jd_first), float(jd_last), int(samples)
        self.seconds_per_code = float(world.GetAttribute("astro:secondsPerTimeCode").Get() or ((self.jd_last - self.jd_first) * SECONDS_PER_DAY / max(self.samples - 1, 1)))
        scene_kind = str(world.GetAttribute("demo:sceneKind").Get() or "") if world.GetAttribute("demo:sceneKind") else ""
        self.truescale = None
        if scene_kind == "truescale":
            # one physical scene: overview and close presets both apply, the camera flies between them
            self.kind = "truescale"
            self.crafts = [c for c in str(world.GetAttribute("demo:crafts").Get() or "").split(",") if c]
            self.truescale = self._truescale_module.TrueScale(self)
        elif stage.GetPrimAtPath("/World/Overview"):
            self.kind = "overview"
            self.crafts = [c for c in str(world.GetAttribute("demo:crafts").Get() or "").split(",") if c]
        else:
            self.kind = "close"
            self.crafts = [p.GetName() for p in stage.GetPrimAtPath("/World/Spacecraft").GetChildren()] if stage.GetPrimAtPath("/World/Spacecraft") else []
        self.focus = self.crafts[0] if self.crafts else ""
        self.mode = "Epoch Inspection" if self.samples <= 1 else "Reference Replay"
        self._load_data()
        self.jd = float(np.clip(self.jd, self.jd_first, self.jd_last)) if self.jd else self.jd_first
        epoch_attr = world.GetAttribute("astro:epochTdb").Get() if world else None
        if self.samples <= 1 or not self.jd:
            self.jd = self.jd_first
        self.playing = False
        self._apply_clock()
        self.bookmarks = self._build_bookmarks(epoch_attr)
        # the warm-up clock starts before the first pose: a reconfigure used to pose with configured_at still at
        # zero, so every bank re-sync toggle fired on a stage RTX was still loading (crashes 5035, 5088, 5091)
        self.configured_at = time.time()
        self._last_cam_matrix = None
        self._last_clipping = None
        self._camera_intrinsics_done = False
        self.ensure_stage_lighting(force=True)
        if self.truescale is not None and self.focus:
            flagged = self.truescale.flag_representative_prims()
            carb.log_warn(f"[dt.demo.director] {flagged} path and glyph prims flagged camera-only (no shadows, no secondary rays)")
            self.truescale.apply_shift(self.focus)
            self.preset = self.preset if self.preset in GEOMETRY.OVERVIEW_PRESETS or self.preset in GEOMETRY.CLOSE_PRESETS else "orbit_oblique"
            self._pose_truescale(cut=True)
        self._publish_ready(True, f"{self.kind} stage with crafts {self.crafts}")
        carb.log_warn(f"[dt.demo.director] configured kind={self.kind} crafts={self.crafts} samples={self.samples} seconds_per_code={self.seconds_per_code} data={self.data_dir}")
        return self.state()

    def detach(self, reason: str) -> dict:
        """Stop presenting: the stage is closing or the extension is going away, so no prim of it may be touched again."""
        self.kind = "none"
        if self.truescale is not None:
            self.truescale.overlay.clear()
        self.truescale = None
        self.pilot = None
        if self.dynamics is not None:
            self.dynamics.enabled = False
            self.dynamics = None
        self.playing = False
        carb.log_warn(f"[dt.demo.director] detached ({reason})")
        return self.state()

    def lighting_mode(self) -> str | None:
        """The viewport lighting menu's mode for the open stage: '' or 'stage' is stage lights, 'camera' hides them."""
        from pxr import UsdUtils
        stage = self._stage()
        if stage is None:
            return None
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        return self.settings.get(f"{LIGHTING_MODE_KEY_ROOT}/{stage_id}") or ""

    def ensure_stage_lighting(self, force: bool = False) -> dict:
        """Keep the Sun and the star dome lit: Kit 110 ships /rtx/useViewLightingMode on, which flips the viewport
        lighting menu to Camera Light and authors every stage light invisible in the session layer, so the sunward
        exposures saw a black telescope (2026-09-17). The menu carries that mode across stage opens, so this runs on
        configure and on a cadence."""
        now = time.time()
        if not force and now - self._lighting_checked < self.lighting_check_s:
            return {}
        self._lighting_checked = now
        s = self.settings
        report = {"use_view_lighting_mode": s.get("/rtx/useViewLightingMode"), "mode": self.lighting_mode()}
        if report["use_view_lighting_mode"]:
            s.set("/rtx/useViewLightingMode", False)
        if report["mode"] in ("camera", "off"):
            try:
                import omni.kit.actions.core as actions
                action = actions.get_action_registry().get_action("omni.kit.viewport.menubar.lighting", "set_lighting_mode_stage")
                if action is not None:
                    action.execute()
                report["reset_to"] = self.lighting_mode()
                carb.log_warn(f"[dt.demo.director] viewport lighting was {report['mode']!r}; stage lights restored (mode now {report['reset_to']!r})")
            except Exception as exc:  # noqa: BLE001 - reported, never fatal for the frame
                report["error"] = f"{type(exc).__name__}: {exc}"
                self.last_error = f"stage lighting: {exc!r}"
        return report

    def _load_data(self) -> None:
        self.telemetry, self.states, self.sidecars = {}, {}, {}
        for craft in self.crafts:
            low = craft.lower()
            for label, store in (("telemetry", self.telemetry), ("states", self.states)):
                path = self.data_dir / f"{label}_{low}.csv"
                if path.exists():
                    store[craft] = read_csv_table(path)
            sidecar = self.data_dir / f"flight_state_{low}.json"
            if sidecar.exists():
                self.sidecars[craft] = json.loads(sidecar.read_text(encoding="utf-8"))
        dual = self.data_dir / "dual_geometry.csv"
        self.dual = read_csv_table(dual) if dual.exists() and len(self.crafts) > 1 else {}
        maneuvers = self.data_dir / "maneuver_events.csv"
        self.maneuvers = []
        if maneuvers.exists():
            with maneuvers.open(newline="") as handle:
                self.maneuvers = list(csv.DictReader(handle))
        validation = self.data_dir / "validation.json"
        self.validation = json.loads(validation.read_text(encoding="utf-8")) if validation.exists() else {}

    def _build_bookmarks(self, epoch_attr) -> list[dict]:
        marks = [{"name": "coverage start", "jd": self.jd_first}, {"name": "coverage end", "jd": self.jd_last}]
        if epoch_attr:
            marks.append({"name": f"configured epoch {epoch_attr}", "jd": self._jd_from_tdb_string(str(epoch_attr))})
        for craft in self.crafts:
            tel = self.telemetry.get(craft)
            if tel and "rot_z_km" in tel:
                index = int(np.nanargmax(np.abs(tel["rot_z_km"])))
                marks.append({"name": f"{craft} largest vertical excursion", "jd": float(tel["jd_tdb"][index])})
            kept = 0
            for event in self.maneuvers:
                if event.get("craft") == craft and kept < self.max_event_bookmarks:
                    jd = self._jd_from_tdb_string(event["datetime_tdb"])
                    if self.jd_first <= jd <= self.jd_last:
                        marks.append({"name": f"{craft} maneuver-like event {event['datetime_tdb'][:16]}", "jd": jd})
                        kept += 1
        return [m for m in marks if self.jd_first - 1e-9 <= m["jd"] <= self.jd_last + 1e-9]

    @staticmethod
    def _jd_from_tdb_string(text: str) -> float:
        # the ephemeris grid is TDB; the string is "YYYY-MM-DD HH:MM:SS" on that scale, converted with the standard JD epoch
        parts = text.strip().replace("T", " ")
        date, _, clock = parts.partition(" ")
        y, m, d = (int(v) for v in date.split("-"))
        hh, mm, ss = (int(float(v)) for v in (clock.split(":") + ["0", "0"])[:3]) if clock else (0, 0, 0)
        a = (14 - m) // 12
        yy = y + 4800 - a
        mo = m + 12 * a - 3
        jdn = d + (153 * mo + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
        return jdn + (hh - 12) / 24.0 + mm / 1440.0 + ss / 86400.0

    @staticmethod
    def _tdb_string_from_jd(jd: float) -> str:
        j = jd + 0.5
        z = int(math.floor(j))
        f = j - z
        alpha = int((z - 1867216.25) / 36524.25)
        a = z + 1 + alpha - alpha // 4
        b = a + 1524
        c = int((b - 122.1) / 365.25)
        d = int(365.25 * c)
        e = int((b - d) / 30.6001)
        day = b - d - int(30.6001 * e)
        month = e - 1 if e < 14 else e - 13
        year = c - 4716 if month > 2 else c - 4715
        seconds = int(round(f * 86400.0))
        hh, rem = divmod(seconds, 3600)
        mm, ss = divmod(rem, 60)
        return f"{year:04d}-{month:02d}-{day:02d} {hh:02d}:{mm:02d}:{ss:02d}"

    # ------------------------------------------------------------------ clock
    def _apply_clock(self) -> None:
        code = (self.jd - self.jd_first) * SECONDS_PER_DAY / self.seconds_per_code if self.seconds_per_code else 0.0
        code = float(np.clip(code, 0.0, max(self.samples - 1, 0)))
        self.timeline.set_current_time(code / self.tcps)

    def tick(self, dt_s: float) -> None:
        """Advance the mission clock by one presentation frame of wall time; the timeline stays paused and follows the clock, so a labelled rate means wall seconds a viewer experiences."""
        if self.kind not in ("overview", "close", "truescale"):
            return
        now = time.time()
        wall_dt = min(now - self._last_tick, self.max_frame_dt_s) if self._last_tick else 0.0
        self._last_tick = now
        self.ensure_stage_lighting()
        if self.playing and not self.hold_epoch and self.mode in ("Reference Replay", "Recorded History"):
            rate_s = RATE_PRESETS[self.rate_key][0]
            self.jd += self.direction * rate_s * wall_dt / SECONDS_PER_DAY
            if self.jd >= self.jd_last:
                self.jd, self.playing = self.jd_last, False
            elif self.jd <= self.jd_first:
                self.jd, self.playing = self.jd_first, False
            self._apply_clock()
        if self.preset == "body_inspection" and self.kind in ("close", "truescale"):
            self.inspection_azimuth_deg = (self.inspection_azimuth_deg + self.inspection_deg_per_s * wall_dt) % 360.0
            if self.kind == "close":
                self._pose_close_camera(self.preset)
        if self.kind == "truescale" and self.truescale is not None:
            if self.dynamics is not None and self.dynamics.enabled:
                try:
                    self.dynamics.tick()
                except Exception as exc:  # noqa: BLE001 - the integrator reports, the frame goes on
                    self.dynamics.enabled = False
                    self.dynamics.last_error = f"{type(exc).__name__}: {exc}"
                    self.last_error = f"dynamics tick: {exc!r}"
            try:
                self._pose_truescale()
            except Exception as exc:  # noqa: BLE001 - one bad frame must not stop the update loop
                self.last_error = f"truescale tick: {exc!r}"
        if self.pilot is not None:
            self.pilot.tick(dt_s)
        if self.inspector is not None:
            try:
                self.inspector.tick()
            except Exception as exc:  # noqa: BLE001 - the log is evidence, not a dependency
                self.last_error = f"inspect log: {exc!r}"
        if wall_dt > 0.0:
            self._frame_dt.append(wall_dt)
            if len(self._frame_dt) > int(knob("DT_DEMO_FPS_WINDOW_FRAMES", "120")):
                self._frame_dt = self._frame_dt[-int(knob("DT_DEMO_FPS_WINDOW_FRAMES", "120")):]

    # ------------------------------------------------------------------ true-scale presentation
    @staticmethod
    def _pose_matrix(pose: dict) -> np.ndarray:
        """Row-vector camera matrix from a pose: rows are right, up, back, eye (the USD convention)."""
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = np.asarray(pose["rotation_columns"], dtype=np.float64)
        m[3, :3] = np.asarray(pose["eye_m"], dtype=np.float64)
        return m

    def _camera_matrix_live(self) -> np.ndarray | None:
        """The camera's local matrix as composed now, in the same row layout as _pose_matrix."""
        stage = self._stage()
        prim = stage.GetPrimAtPath(DIRECTOR_CAMERA) if stage else None
        if not prim:
            return None
        g = UsdGeom.Xformable(prim).GetLocalTransformation()
        return np.array([[g[i][j] for j in range(4)] for i in range(4)], dtype=np.float64)

    def _camera_moved_by_operator(self) -> np.ndarray | None:
        """The live matrix when it differs from the one the director last wrote, else None."""
        if self._last_cam_matrix is None:
            return None
        live = self._camera_matrix_live()
        if live is None:
            return None
        scale = max(1.0, float(np.max(np.abs(self._last_cam_matrix[3, :3]))))
        if np.allclose(live[:3, :3], self._last_cam_matrix[:3, :3], rtol=0.0, atol=1e-7) and np.allclose(live[3, :3], self._last_cam_matrix[3, :3], rtol=0.0, atol=1e-9 * scale + 1e-3):
            return None
        return live

    def _write_camera(self, pose: dict, clipping: Gf.Vec2f) -> None:
        """Author the camera in the session layer; a matrix equal to the last write is skipped, and the manipulator's
        center of interest is kept on the look target so a mouse orbit or zoom pivots about the focus."""
        matrix_np = self._pose_matrix(pose)
        clip = (float(clipping[0]), float(clipping[1]))
        if self._last_cam_matrix is not None and np.array_equal(matrix_np, self._last_cam_matrix) and self._last_clipping == clip:
            return
        camera = self._ensure_camera()
        stage = self._stage()
        matrix = Gf.Matrix4d(*[float(v) for v in matrix_np.flatten()])
        eye = np.asarray(pose["eye_m"], dtype=np.float64)
        target = np.asarray(pose.get("target_m") or eye - np.asarray(pose["rotation_columns"][2]) * float(pose.get("distance_m") or 1.0), dtype=np.float64)
        coi = float(np.linalg.norm(target - eye))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            prim = camera.GetPrim()
            xf = UsdGeom.Xformable(prim)
            ops = [o for o in xf.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTransform]
            if len(ops) != 1 or len(xf.GetOrderedXformOps()) != 1:
                # one matrix op, once: Kit's set_local_transform_matrix (the mouse) and this method then share it
                xf.ClearXformOpOrder()
                ops = [xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)]
            ops[0].Set(matrix)
            prim.CreateAttribute(CENTER_OF_INTEREST_ATTR, Sdf.ValueTypeNames.Vector3d).Set(Gf.Vec3d(0.0, 0.0, -max(coi, 1e-3)))
            if self._last_clipping != clip:
                camera.CreateClippingRangeAttr(clipping)
        self._last_cam_matrix = matrix_np
        self._last_clipping = clip

    def _adopt_operator_camera(self) -> bool:
        """If the mouse moved the camera since the director's last write, take that pose as the current one."""
        ts = self.truescale
        if ts is None or not ts.last_camera:
            return False
        live = self._camera_moved_by_operator()
        if live is None:
            return False
        # the operator took the camera: adopt the pose (the next preset flies from it) and stop applying the
        # preset rule until a preset, focus or reset asks for the camera again; a clamp inside adopt_camera
        # rewrites the camera and records that matrix itself
        self._last_cam_matrix = live
        ts.adopt_camera(live, self.focus)
        self.camera_path = DIRECTOR_CAMERA
        return True

    def _pose_truescale(self, cut: bool = False) -> dict:
        """One frame of the true-scale scene: shift the root to the focus, pose the camera (flight or preset), size markers and paths."""
        ts = self.truescale
        if not cut and not ts.flight:
            self._adopt_operator_camera()
        if (ts.hold or ts.user_nav) and ts.last_camera and not cut:
            if ts.flight and ts.hold:
                ts.flight["t0"] += 1.0 / 60.0  # a held flight does not age
            ts.apply_shift(self.focus)
            moved = ts.follow_step(self.focus)
            if moved is not None:
                body_radius = ts.focus_radius(self.focus)
                self._write_camera(moved, ts.clipping(float(moved.get("distance_m") or 1.0), body_radius if body_radius is not None else ts.craft_body_radius_m))
            eye = np.asarray(ts.last_camera["eye_m"], dtype=np.float64)
            self.presentation = ts.present(eye, self.focus)
            return ts.last_camera
        ts.apply_shift(self.focus)
        pose = None if cut else ts.flight_pose()
        if pose is None:
            if cut:
                ts.flight = None
            pose = ts.target_pose(self.preset) if (self.preset in GEOMETRY.OVERVIEW_PRESETS or self.preset in GEOMETRY.CLOSE_PRESETS) else ts.overview_pose("orbit_oblique")
        body_radius = ts.focus_radius(self.focus)
        if body_radius is None:
            body_radius = float(self.sidecars.get(self.focus, {}).get("body_bound_m") and 0.5 * np.linalg.norm(np.asarray(self.sidecars[self.focus]["body_bound_m"][1]) - np.asarray(self.sidecars[self.focus]["body_bound_m"][0])) or 15.0)
        eye = np.asarray(pose["eye_m"], dtype=np.float64)
        focus_w = ts.to_world(ts.craft_scene_pos(self.focus))
        self._write_camera(pose, ts.clipping(float(np.linalg.norm(eye - focus_w)), body_radius))
        ts.last_camera = pose
        self.camera_path = DIRECTOR_CAMERA
        self.presentation = ts.present(eye, self.focus)
        return pose

    def reset(self) -> dict:
        """Back to day one with the Sun centred: coverage start, paused, hold released, the Sun-centred overview cut in, sunward exposure."""
        self.playing = False
        self.hold_epoch = False
        self.direction = 1
        self.jd = self.jd_first
        self._apply_clock()
        if self.kind == "truescale" and self.truescale is not None:
            self.truescale.hold = False
            self.truescale.user_nav = False
            self.focus = "Sun" if self.truescale.stage().GetPrimAtPath("/World/Heliocentric") else (self.crafts[0] if self.crafts else self.focus)
            self.set_preset("solar_overview", duration_s=0.0)
            self.set_exposure("sunward")
        return self.state()

    def transport(self, action: str, rate_key: str | None = None) -> dict:
        """play, reverse, pause, stop, reset, step_forward, step_back, and rate changes, with coverage clamps."""
        if rate_key:
            if rate_key not in RATE_PRESETS:
                raise ValueError(f"unknown rate {rate_key!r}; known: {sorted(RATE_PRESETS)}")
            self.rate_key = rate_key
        if self.mode == "Epoch Inspection" and action in ("play", "reverse"):
            raise ValueError("epoch stage holds one sample; mission time cannot advance, move the camera or open the replay stage")
        if action == "play":
            self.direction, self.playing = 1, True
        elif action == "reverse":
            self.direction, self.playing = -1, True
        elif action == "pause":
            self.playing = False
        elif action == "stop":
            self.playing = False
            self.jd = self.jd_first
            self._apply_clock()
        elif action == "step_forward":
            self.playing = False
            self.jd = min(self.jd + self.seconds_per_code / SECONDS_PER_DAY, self.jd_last)
            self._apply_clock()
        elif action == "step_back":
            self.playing = False
            self.jd = max(self.jd - self.seconds_per_code / SECONDS_PER_DAY, self.jd_first)
            self._apply_clock()
        elif action == "hold":
            self.hold_epoch = not self.hold_epoch
        elif action == "reset":
            return self.reset()
        elif action == "rate":
            pass
        else:
            raise ValueError(f"unknown transport action {action!r}")
        return self.state()

    def seek(self, *, jd: float | None = None, epoch_tdb: str | None = None, code: float | None = None, bookmark: str | None = None) -> dict:
        """Move the mission clock; requests outside coverage are refused with the coverage stated."""
        if bookmark is not None:
            matches = [m for m in self.bookmarks if bookmark.lower() in m["name"].lower()]
            if not matches:
                raise ValueError(f"no bookmark matches {bookmark!r}; bookmarks: {[m['name'] for m in self.bookmarks]}")
            jd = matches[0]["jd"]
        if epoch_tdb is not None:
            jd = self._jd_from_tdb_string(epoch_tdb)
        if code is not None:
            jd = self.jd_first + float(code) * self.seconds_per_code / SECONDS_PER_DAY
        if jd is None:
            raise ValueError("seek needs jd, epoch_tdb, code, or bookmark")
        if jd < self.jd_first - 1e-9 or jd > self.jd_last + 1e-9:
            raise ValueError(f"epoch {self._tdb_string_from_jd(jd)} is outside coverage {self._tdb_string_from_jd(self.jd_first)} .. {self._tdb_string_from_jd(self.jd_last)}")
        self.jd = float(np.clip(jd, self.jd_first, self.jd_last))
        self.playing = False
        self._apply_clock()
        return self.state()

    # ------------------------------------------------------------------ telemetry
    def _row(self, table: dict[str, np.ndarray], jd: float) -> dict:
        if not table or "jd_tdb" not in table:
            return {}
        grid = table["jd_tdb"]
        index = int(np.clip(np.searchsorted(grid, jd), 0, len(grid) - 1))
        if index > 0 and abs(grid[index - 1] - jd) < abs(grid[index] - jd):
            index -= 1
        return {key: (float(col[index]) if isinstance(col[index], float | np.floating) else str(col[index])) for key, col in table.items()}

    def telemetry_snapshot(self) -> dict:
        """Every displayed quantity for the current epoch, per craft, from the validated tables, plus provenance."""
        snapshot = {"epoch_tdb": self._tdb_string_from_jd(self.jd), "jd_tdb": self.jd, "mode": self.mode, "rate": RATE_PRESETS[self.rate_key][1], "direction": "forward" if self.direction > 0 else "reverse", "playing": self.playing, "hold_epoch": self.hold_epoch, "camera": self.camera_path, "preset": self.preset, "focus": self.focus, "kind": self.kind, "crafts": {}}
        for craft in self.crafts:
            row = self._row(self.telemetry.get(craft, {}), self.jd)
            state = self._row(self.states.get(craft, {}), self.jd)
            sidecar = self.sidecars.get(craft, {})
            snapshot["crafts"][craft] = {"telemetry": row, "state": state, "attitude_kind": sidecar.get("attitude", {}).get("kind", "unknown"), "trajectory_kind": sidecar.get("trajectory_kind", "unknown"), "alignment": sidecar.get("alignment", {}).get("method", "unknown")}
        if self.dual:
            snapshot["dual"] = self._row(self.dual, self.jd)
        snapshot["validation"] = self.validation
        return snapshot

    # ------------------------------------------------------------------ cameras
    def _stage(self) -> Usd.Stage | None:
        return omni.usd.get_context().get_stage()

    def camera_prim(self) -> Usd.Prim | None:
        stage = self._stage()
        return stage.GetPrimAtPath(DIRECTOR_CAMERA) if stage else None

    def _viewport(self):
        from omni.kit.viewport.utility import get_active_viewport
        return get_active_viewport()

    def viewport_aspect(self) -> float:
        """Width over height of the active viewport's render resolution; 16:9 when no viewport answers."""
        try:
            w, h = self._viewport().resolution
            return float(w) / float(h) if w and h else 16.0 / 9.0
        except Exception:  # noqa: BLE001 - the framing rule still has a sane aspect
            return 16.0 / 9.0

    def close_frame(self, craft: str):
        """The CloseFrame at the current time: body bound from the sidecar, sun direction and body axes from the composed stage."""
        stage = self._stage()
        sidecar = self.sidecars.get(craft, {})
        bound = sidecar.get("body_bound_m")
        code = Usd.TimeCode(self.timeline.get_current_time() * self.tcps)
        state = stage.GetPrimAtPath(f"/World/Spacecraft/{craft}/State")
        if not state:
            raise ValueError(f"no state root for {craft}")
        m = UsdGeom.Xformable(state).ComputeLocalToWorldTransform(code)
        boresight = np.array(m.TransformDir(Gf.Vec3d(0, 0, 1)))
        sunward = np.array(m.TransformDir(Gf.Vec3d(1, 0, 0)))
        origin = np.array(m.ExtractTranslation())
        if bound:
            lo, hi = np.asarray(bound[0]), np.asarray(bound[1])
            center_body = 0.5 * (lo + hi)
            radius = 0.5 * float(np.linalg.norm(hi - lo))
            center = origin + np.array(m.TransformDir(Gf.Vec3d(*center_body)))
        else:
            cache = UsdGeom.BBoxCache(code, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            r = cache.ComputeWorldBound(stage.GetPrimAtPath(f"/World/Spacecraft/{craft}/State/GeometryAlignment")).ComputeAlignedRange()
            lo, hi = np.asarray(r.GetMin()), np.asarray(r.GetMax())
            center, radius = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
        sun = stage.GetPrimAtPath("/World/Environment/Sun")
        sun_dir = np.array(UsdGeom.Xformable(sun).ComputeLocalToWorldTransform(code).TransformDir(Gf.Vec3d(0, 0, 1))) if sun else np.array([1.0, 0.0, 0.0])
        state_row = self._row(self.states.get(craft, {}), self.jd)
        velocity = np.array([state_row.get("vel_dir_x", 1.0), state_row.get("vel_dir_y", 0.0), state_row.get("vel_dir_z", 0.0)]) if state_row else np.array([1.0, 0.0, 0.0])
        return GEOMETRY.CloseFrame(center_m=center, radius_m=radius, sun_dir=GEOMETRY.unit(sun_dir), boresight=GEOMETRY.unit(boresight), sunward_axis=GEOMETRY.unit(sunward), orbit_normal=np.array([0.0, 0.0, 1.0]), velocity_dir=GEOMETRY.unit(velocity))

    def _ensure_camera(self) -> UsdGeom.Camera:
        """The session camera with the director's field of view; intrinsics are authored once per stage."""
        stage = self._stage()
        camera = UsdGeom.Camera(stage.GetPrimAtPath(DIRECTOR_CAMERA))
        if camera and self._camera_intrinsics_done:
            return camera
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            camera = UsdGeom.Camera.Define(stage, DIRECTOR_CAMERA)
            meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
            horizontal_mm = 20.955
            focal_mm = horizontal_mm / (2.0 * math.tan(math.radians(self.fov_deg) / 2.0))
            camera.CreateFocalLengthAttr(focal_mm / (100.0 * meters_per_unit))
            camera.CreateHorizontalApertureAttr(horizontal_mm / (100.0 * meters_per_unit))
            camera.CreateVerticalApertureAttr(horizontal_mm * 9.0 / 16.0 / (100.0 * meters_per_unit))
            camera.GetPrim().CreateAttribute("demo:owner", Sdf.ValueTypeNames.String).Set("dt.demo.director drives this session camera; never part of the published asset")
        self._camera_intrinsics_done = True
        return camera

    def _pose_close_camera(self, preset: str) -> dict:
        frame = self.close_frame(self.focus)
        pose = GEOMETRY.close_preset(preset, frame, fov_deg=self.fov_deg, occupancy=self.occupancy, alpha_deg=self.alpha_deg, inspection_azimuth_deg=self.inspection_azimuth_deg)
        self._write_camera(pose, Gf.Vec2f(max(0.05, frame.radius_m * 0.02), max(5.0e5, pose["distance_m"] * 50.0)))
        return pose

    def set_preset(self, preset: str, duration_s: float | None = None) -> dict:
        """Bind the viewport to an overview camera or pose the director camera by a close-view construction; in the true-scale scene every preset is reached by a continuous flight (duration_s, 0 = cut)."""
        viewport = self._viewport()
        if self.kind == "truescale" and self.truescale is not None:
            if preset not in GEOMETRY.OVERVIEW_PRESETS and preset not in GEOMETRY.CLOSE_PRESETS:
                raise ValueError(f"unknown preset {preset!r}; overview {sorted(GEOMETRY.OVERVIEW_PRESETS)} close {list(GEOMETRY.CLOSE_PRESETS)}")
            if preset in GEOMETRY.CLOSE_PRESETS and self.focus not in self.crafts:
                # a close preset is built from a spacecraft's body frame; a body focus has none
                self.focus = self.crafts[0] if self.crafts else self.focus
                if self.focus not in self.crafts:
                    raise ValueError(f"{preset} needs a spacecraft focus; this stage has none")
            if preset in ("solar_system", "solar_system_outer") and not self.truescale.stage().GetPrimAtPath("/World/Heliocentric"):
                raise ValueError(f"{preset} needs the heliocentric group; rebuild the stage with tools/build_demo_stages.py")
            if preset == "body_inspection" and self.preset != "body_inspection":
                self.inspection_azimuth_deg = 0.0
            # a mouse pose is the flight's start, then the preset rule owns the camera again
            self._adopt_operator_camera()
            self.truescale.user_nav = False
            flight = self.truescale.start_flight(preset, duration_s)
            self.preset = preset
            pose = self._pose_truescale(cut=not flight.get("flight"))
            viewport.camera_path = DIRECTOR_CAMERA
            return {**self.state(), "pose": pose, **flight}
        if preset in GEOMETRY.OVERVIEW_PRESETS:
            if self.kind != "overview":
                raise ValueError(f"{preset} is an overview camera; the open stage is {self.kind}" + (" (open a truescale_*.usdc or flight stage first)" if self.kind in ("none", "unknown") else ""))
            if not GEOMETRY.OVERVIEW_PRESETS[preset]:
                raise ValueError(f"{preset} exists only in the true-scale scene")
            self.camera_path = GEOMETRY.OVERVIEW_PRESETS[preset]
            viewport.camera_path = self.camera_path
            self.preset = preset
        elif preset in GEOMETRY.CLOSE_PRESETS:
            if self.kind != "close":
                raise ValueError(f"{preset} is a close-view preset; the open stage is {self.kind}")
            if preset == "body_inspection" and self.preset != "body_inspection":
                self.inspection_azimuth_deg = 0.0
            self.preset = preset
            pose = self._pose_close_camera(preset)
            self.camera_path = DIRECTOR_CAMERA
            viewport.camera_path = DIRECTOR_CAMERA
            return {**self.state(), "pose": pose}
        else:
            raise ValueError(f"unknown preset {preset!r}; overview {sorted(GEOMETRY.OVERVIEW_PRESETS)} close {list(GEOMETRY.CLOSE_PRESETS)}")
        return self.state()

    def focus_targets(self) -> list[str]:
        """Everything the camera can follow: the crafts, and in the true-scale scene the Sun, Earth and Moon when present."""
        targets = list(self.crafts)
        if self.kind == "truescale" and self.truescale is not None:
            stage = self._stage()
            targets += [name for name, path in self._truescale_module.FOCUS_BODIES.items() if stage and stage.GetPrimAtPath(path)]
        return targets

    def focus_craft(self, craft: str) -> dict:
        targets = self.focus_targets()
        if craft not in targets:
            raise ValueError(f"{craft!r} is not in this stage; focus targets: {targets}")
        self.focus = craft
        if self.kind == "truescale" and self.truescale is not None and craft not in self.crafts and self.preset in GEOMETRY.CLOSE_PRESETS:
            self.preset = "orbit_oblique"
        if self.kind == "close" and self.preset in GEOMETRY.CLOSE_PRESETS:
            self._pose_close_camera(self.preset)
        elif self.kind == "truescale" and self.truescale is not None:
            self.truescale.user_nav = False
            self._pose_truescale(cut=True)
        return self.state()

    # fixed exposure per shot on the same /rtx/post/tonemap keys programs.exposure applies; auto exposure stays off
    EXPOSURE_PRESETS = {
        "evidence": {"op": 0, "film_iso": 100.0, "f_number": 5.0, "exposure_time_s": 0.02, "note": "the flight_epoch_replay evidence contract: Clamp, ISO 100, f/5, 1/50 s"},
        "sunward": {"op": 6, "film_iso": 100.0, "f_number": 8.0, "exposure_time_s": 0.002, "note": "sunlit shield and bus with structure retained: Aces, ISO 100, f/8, 1/500 s"},
        "dark_side": {"op": 6, "film_iso": 800.0, "f_number": 4.0, "exposure_time_s": 0.05, "note": "optics side under one sun: Aces, ISO 800, f/4, 1/20 s; the anti-sun side is genuinely dark"},
        "overview": {"op": 6, "film_iso": 200.0, "f_number": 5.0, "exposure_time_s": 0.02, "note": "display-lit glyphs of the overview stage: Aces, ISO 200, f/5, 1/50 s"},
    }

    def set_exposure(self, preset: str | None = None, **overrides) -> dict:
        """Apply a named fixed exposure (or explicit values) and read the live settings back."""
        values = dict(self.EXPOSURE_PRESETS.get(preset or "", {}))
        if preset and not values:
            raise ValueError(f"unknown exposure preset {preset!r}; known: {sorted(self.EXPOSURE_PRESETS)}")
        values.update({k: v for k, v in overrides.items() if v is not None})
        s = self.settings
        s.set("/rtx/post/histogram/enabled", False)
        if "op" in values:
            s.set("/rtx/post/tonemap/op", int(values["op"]))
        if "film_iso" in values:
            s.set("/rtx/post/tonemap/filmIso", float(values["film_iso"]))
        if "f_number" in values:
            s.set("/rtx/post/tonemap/fNumber", float(values["f_number"]))
        if "exposure_time_s" in values:
            s.set("/rtx/post/tonemap/exposureTime", float(values["exposure_time_s"]))
        self.exposure = preset or "custom"
        return self.read_exposure()

    def read_exposure(self) -> dict:
        s = self.settings
        return {"preset": getattr(self, "exposure", "unset"), "tonemap_op": s.get("/rtx/post/tonemap/op"), "film_iso": s.get("/rtx/post/tonemap/filmIso"), "f_number": s.get("/rtx/post/tonemap/fNumber"), "exposure_time_s": s.get("/rtx/post/tonemap/exposureTime"), "auto_exposure": s.get("/rtx/post/histogram/enabled")}

    # renderer modes as the viewport render menu names them (omni.kit.viewport.menubar.render, read off the 6.0.1 build)
    RENDERERS = {"rtx_realtime": ("RaytracedLighting", "RTX - Real-Time"), "rtx_realtime2": ("RealTimePathTracing", "RTX - Real-Time 2.0"), "rtx_pathtracing": ("PathTracing", "RTX - Interactive (Path Tracing)")}

    def set_renderer(self, name: str, **overrides) -> dict:
        """Switch /rtx/rendermode and optional quality knobs (path-tracing spp, DLSS mode); the choice is read back."""
        if name not in self.RENDERERS:
            raise ValueError(f"unknown renderer {name!r}; known: {sorted(self.RENDERERS)}")
        mode, label = self.RENDERERS[name]
        s = self.settings
        s.set("/renderer/active", "rtx")
        s.set("/rtx/rendermode", mode)
        # the setting alone no longer switches the viewport on Kit 110: the render menu also binds the engine and
        # mode to the viewport's backing texture, so the director does the same (2026-09-17)
        try:
            self._viewport().set_hd_engine("rtx", mode)
        except Exception as exc:  # noqa: BLE001 - the setting stays authored; the refusal is reported
            self.last_error = f"renderer switch: {exc!r}"
        if overrides.get("spp") is not None:
            s.set("/rtx/pathtracing/spp", int(overrides["spp"]))
        if overrides.get("total_spp") is not None:
            s.set("/rtx/pathtracing/totalSpp", int(overrides["total_spp"]))
        if overrides.get("dlss_mode") is not None:
            s.set("/rtx/post/dlss/execMode", int(overrides["dlss_mode"]))
        self.renderer = name
        return self.read_renderer()

    def read_renderer(self) -> dict:
        s = self.settings
        mode = s.get("/rtx/rendermode")
        try:
            mode = self._viewport().render_mode or mode  # what the viewport actually renders with
        except Exception:  # noqa: BLE001 - no viewport yet: the setting stands in
            pass
        labels = {v[0]: v[1] for v in self.RENDERERS.values()}
        return {"rendermode": mode, "label": labels.get(mode, mode), "pt_spp": s.get("/rtx/pathtracing/spp"), "pt_total_spp": s.get("/rtx/pathtracing/totalSpp"), "dlss_mode": s.get("/rtx/post/dlss/execMode"), "aa_op": s.get("/rtx/post/aa/op")}

    def fps(self) -> float | None:
        if not self._frame_dt:
            return None
        return float(len(self._frame_dt) / sum(self._frame_dt))

    def status_line(self) -> str:
        """One line the panel shows: renderer, fps, instance VRAM, PhysX state."""
        parts = [f"renderer {self.read_renderer()['label']}"]
        fps = self.fps()
        if fps is not None:
            parts.append(f"{fps:.1f} fps (update loop)")
        if self.inspector is not None:
            gpu = self.inspector.gpu_memory()
            if "used_mib" in gpu:
                parts.append(f"instance VRAM {gpu['used_mib']} / {gpu['total_mib']} MiB")
        parts.append("physics " + ("playing" if self.timeline.is_playing() else "stopped (replay poses the craft)"))
        return " | ".join(parts)

    def dynamics_command(self, params: dict) -> dict:
        from . import dynamics as dynamics_module
        if self.kind != "truescale":
            raise ValueError("forward dynamics runs in the true-scale scene only")
        if self.dynamics is None:
            self.dynamics = dynamics_module.ForwardDynamics(self)
        if params.get("enable") is True:
            if self.pilot is not None:
                raise ValueError("release the PhysX pilot before enabling forward dynamics; the two branches would both own the craft")
            return self.dynamics.enable(params.get("craft"))
        if params.get("enable") is False:
            return self.dynamics.disable()
        if params.get("reseed"):
            return self.dynamics.reseed()
        return self.dynamics.status()

    def inspect_command(self, params: dict) -> dict:
        from . import inspect as inspect_module
        return inspect_module.command(self, params)

    def set_viewport_options(self, *, grid: bool | None = None, gizmos: bool | None = None, bank_resync: bool | None = None) -> dict:
        """Presentation overlays: the grid (the viewport grid, and the ecliptic reference grid of the true-scale scene), the camera/light gizmos, and the bank re-sync switch."""
        s = self.settings
        scene_grid = None
        if bank_resync is not None and self.truescale is not None:
            self.truescale.bank_resync = bool(bank_resync)
            self.truescale._bank_state.clear()
        if grid is not None:
            s.set("/app/viewport/grid/enabled", bool(grid))
            s.set("/persistent/app/viewport/grid/enabled", bool(grid))
            if self.kind == "truescale" and self.truescale is not None:
                scene_grid = self.truescale.set_grid(bool(grid))
        if gizmos is not None:
            if not hasattr(self, "_display_options_default"):
                # remember the editor's own display options once, so gizmos can come back exactly as they were
                self._display_options_default = s.get("/persistent/app/viewport/displayOptions") or 0
            s.set("/app/viewport/show/camera", bool(gizmos))
            s.set("/app/viewport/show/lights", bool(gizmos))
            s.set("/persistent/app/viewport/displayOptions", self._display_options_default if gizmos else 0)
        return {"grid": s.get("/app/viewport/grid/enabled"), "scene_grid": scene_grid if scene_grid is not None else (self.truescale.grid_visible if self.truescale is not None else None), "camera_gizmos": s.get("/app/viewport/show/camera"), "display_options": s.get("/persistent/app/viewport/displayOptions"), "bank_resync": (self.truescale.bank_resync if self.truescale is not None else None)}

    # ------------------------------------------------------------------ readiness and state
    def _publish_ready(self, ok: bool, note: str) -> None:
        row = {"milestone": "DEMO_READY", "ok": bool(ok), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "owner": "dt.demo.director", "kind": self.kind, "crafts": self.crafts, "samples": self.samples, "note": note}
        self.settings.set(f"{READINESS_ROOT}/DEMO_READY", json.dumps(row))
        self.settings.set(f"{READINESS_ROOT}/last", "DEMO_READY")
        print(f"DEMO_READY {json.dumps(row)}", flush=True)

    def state(self) -> dict:
        return {"stage": self.stage_path, "kind": self.kind, "crafts": self.crafts, "focus": self.focus, "focus_targets": self.focus_targets(), "mode": self.mode, "epoch_tdb": self._tdb_string_from_jd(self.jd) if self.jd else None, "jd_tdb": self.jd, "coverage_tdb": [self._tdb_string_from_jd(self.jd_first), self._tdb_string_from_jd(self.jd_last)] if self.samples else None, "samples": self.samples, "seconds_per_code": self.seconds_per_code, "timeline_time_s": self.timeline.get_current_time(), "playing": self.playing, "direction": "forward" if self.direction > 0 else "reverse", "rate_key": self.rate_key, "rate_label": RATE_PRESETS[self.rate_key][1], "hold_epoch": self.hold_epoch, "preset": self.preset, "camera": self.camera_path, "bookmarks": [m["name"] for m in self.bookmarks], "data_dir": str(self.data_dir), "exposure": self.read_exposure(), "validation": self.validation, "pilot": self.pilot.state() if self.pilot is not None else None, "renderer": self.read_renderer(), "fps": self.fps(), "dynamics": (self.dynamics.status() if self.dynamics is not None else None), "inspect": (self.inspector.status() if self.inspector is not None else None), "truescale": ({"shift_m": self.truescale.shift.tolist(), "flight": ({"to": self.truescale.flight["preset"], "elapsed_s": round(time.time() - self.truescale.flight["t0"], 2), "duration_s": self.truescale.flight["duration"]} if self.truescale.flight else None), "flights_done": self.truescale.flights_done, "hold": self.truescale.hold, "mouse_camera": self.truescale.user_nav, "shift_rewrites": self.truescale.shift_rewrites, "presentation": getattr(self, "presentation", {})} if self.truescale is not None else None), "lighting_mode": self.lighting_mode(), "last_error": self.last_error}
