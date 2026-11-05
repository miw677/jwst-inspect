"""True-scale scene support for the director: camera-relative rendering, computed overview poses, constant-pixel paths and markers, and continuous camera flights.

The scene (dtlib.demoscene.build_truescale_stage) is Earth-centred in the rotating Sun-Earth frame with every radius and
position physical. Two facts drive this module: a 20 m telescope 1.5e9 m from the origin cannot survive float32 on the
GPU, so the root carries a per-frame translate of minus the focus position (composed in double by USD, so the focus
lands at the origin exactly); and bodies smaller than a pixel would vanish, so emissive markers are sized per frame to a
fixed screen radius and hidden the moment the true body resolves. Camera flights interpolate the eye in log distance
about the look target, so one motion carries from the Sun-Earth scale to the spacecraft without a cut.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

FLOATING_OP_SUFFIX = "floating"
NUDGE_OP_SUFFIX = "nudge"
PATHS_ROOT = "/World/Paths"
MARKERS_ROOT = "/World/Markers"
BODIES_ROOT = "/World/Bodies"
SPACECRAFT_ROOT = "/World/Spacecraft"

# computed overview framings: what the look target is, from which direction, and what half-extent must fit the width.
# An inertial rule states its direction in the Sun-centred J2000 ecliptic frame (the /World/Heliocentric group), so the
# camera holds still against the stars while Earth visibly circles the Sun; a rotating rule co-rotates with the
# Sun-Earth line so the L2 geometry holds still.
HELIO_ROOT = "/World/Heliocentric"
OVERVIEW_RULES = {
    "solar_overview": {"target": "sun", "direction": (0.0, -0.35, 0.94), "extent": "earth_orbit", "up": (0.0, 0.0, 1.0), "inertial": True, "note": "the Sun at the centre with Earth's orbit filling the frame, seen from above the ecliptic; Earth, the Moon and both observatories are one speck on the blue ring"},
    "solar_system": {"target": "sun", "direction": (0.0, -0.35, 0.94), "extent": "inner_planets", "up": (0.0, 0.0, 1.0), "inertial": True, "note": "the inner solar system out to the orbit of Mars, Sun-centred, inertial"},
    "solar_system_outer": {"target": "sun", "direction": (0.0, -0.35, 0.94), "extent": "outer_planets", "up": (0.0, 0.0, 1.0), "inertial": True, "note": "the planetary system out to Jupiter, Sun-centred, inertial; Saturn and beyond lie outside the renderer's 2^40 m envelope at true scale"},
    "orbit_oblique": {"target": "earth_l2_mid", "direction": (-0.55, -0.7, 0.45), "extent": "l2", "up": (0.0, 0.0, 1.0), "inertial": False, "note": "Earth, the Moon's orbit, L2 and the halo loop from an elevated oblique angle"},
    "orbit_top": {"target": "earth_l2_mid", "direction": (0.0, 0.0, 1.0), "extent": "l2", "up": (0.0, 1.0, 0.0), "inertial": False, "note": "the Earth-L2 system viewed along the orbit normal"},
    "orbit_side": {"target": "earth_l2_mid", "direction": (0.0, -1.0, 0.0), "extent": "l2", "up": (0.0, 0.0, 1.0), "inertial": False, "note": "the Earth-L2 system viewed across the ecliptic; vertical halo excursions visible"},
}
# half-extents of the Sun-centred framings in au: Earth's orbit with margin, Mars' aphelion with margin, Neptune's orbit
EXTENT_AU = {"earth_orbit": 1.08, "inner_planets": 1.75, "outer_planets": 5.8}
# bodies the camera may focus on besides the crafts; their radii come from the stage (astro:radiusM)
FOCUS_BODIES = {"Sun": f"{BODIES_ROOT}/Sun", "Earth": f"{BODIES_ROOT}/Earth", "Moon": f"{BODIES_ROOT}/Moon"}


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def smoothstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def look_at(eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Rotation columns (right, up, back): local -Z toward the target, +Y as near the hint as possible."""
    forward = unit(np.asarray(target) - np.asarray(eye))
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(forward, unit(up)))) > 0.999:
        up = np.array([0.0, 1.0, 0.0]) if abs(forward[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    right = unit(np.cross(forward, up))
    true_up = np.cross(right, forward)
    return np.column_stack((right, true_up, -forward))


def matrix_from_columns(columns: np.ndarray, eye: np.ndarray) -> Gf.Matrix4d:
    m = Gf.Matrix4d(1.0)
    for i in range(3):
        for j in range(3):
            m[i, j] = float(columns[j, i])
    m.SetTranslateOnly(Gf.Vec3d(*[float(v) for v in eye]))
    return m


def quat_from_columns(columns: np.ndarray) -> Gf.Quatd:
    m = Gf.Matrix3d(*[float(columns[j, i]) for i in range(3) for j in range(3)])
    return Gf.Matrix4d(m, Gf.Vec3d(0, 0, 0)).ExtractRotationQuat()


def columns_from_quat(q: Gf.Quatd) -> np.ndarray:
    m = Gf.Matrix4d(1.0).SetRotate(q)
    return np.array([[m[j, i] for j in range(3)] for i in range(3)], dtype=np.float64).T


class PathOverlay:
    """Orbit paths drawn as a viewport overlay through the debug-draw interface: constant pixel width at any distance,
    no emission and no shadow (an overlay is not scene geometry, so it can never light a sunshield), no dashing at
    sub-pixel widths, and no per-frame USD writes or width banks. Lines are world-space about the focus origin, so
    a paused scene draws once and only the mission clock, the focus shift or a level-of-detail step redraws them."""

    def __init__(self, ts) -> None:
        self.ts = ts
        self.draw = None
        self.signature: tuple | None = None
        self.centres: dict[str, np.ndarray] = {}
        self.segments_drawn = 0
        self.last_submit_ms = 0.0
        self.submits = 0
        self.error = ""
        # target on-screen spacing of the decimated polyline samples; a stride is a power of two so a slow zoom
        # does not resubmit every frame, and no path is thinned below this many samples
        # eight-pixel chords on the largest visible ring bow less than a twentieth of a pixel; the solar-system
        # flights resend seven year orbits per frame and this halves that cost (16 fps at 3 px, 2026-09-17)
        self.target_px = float(knob("DT_DEMO_OVERLAY_SEGMENT_PX", "8.0"))
        self.min_samples = int(knob("DT_DEMO_OVERLAY_MIN_SAMPLES", "64"))
        # while the clock runs the whole scene slides past the focus; the lines are resent once they have moved
        # this far on screen (sub-pixel motion is invisible, and a resend of a 7000-sample path costs ~10 ms)
        self.resend_px = float(knob("DT_DEMO_OVERLAY_RESEND_PX", "0.5"))
        # the overlay pass draws nothing beyond about 1e10 m from the eye (crosses at 1e10 m drew, at 3e10 m did
        # not, measured 2026-09-17); a farther sample is slid along its own line of sight to this depth, which
        # leaves its screen position, and so the drawn line, exactly where it was
        self.max_depth_m = float(knob("DT_DEMO_OVERLAY_MAX_DEPTH_M", "8.0e9"))
        # a ring around the camera keeps its full angular detail only inside the view: samples whose line of sight
        # lies more than acos(view_cos) off the camera axis are thinned this many times more
        self.off_screen_factor = float(knob("DT_DEMO_OVERLAY_OFFSCREEN_FACTOR", "6.0"))
        self.view_cos = float(knob("DT_DEMO_OVERLAY_VIEW_COS", "0.8"))

    def acquire(self) -> bool:
        if self.draw is not None:
            return True
        try:
            from isaacsim.util.debug_draw import _debug_draw
            self.draw = _debug_draw.acquire_debug_draw_interface()
            return True
        except Exception as exc:  # noqa: BLE001 - reported; the director falls back to the curve banks
            self.error = f"{type(exc).__name__}: {exc}"
            return False

    @staticmethod
    def stride_for(n: int, screen_len_px: float, target_px: float, min_samples: int) -> int:
        if screen_len_px <= 0.0 or n <= min_samples:
            return 1
        want = max(1.0, n * target_px / screen_len_px)
        stride = 1
        while stride * 2 <= want and n // (stride * 2) >= min_samples:
            stride *= 2
        return stride

    @staticmethod
    def decimate_angular(world: np.ndarray, rel: np.ndarray, dist: np.ndarray, theta: float, min_samples: int, forward: np.ndarray | None = None, off_screen_factor: float = 6.0, view_cos: float = 0.8) -> np.ndarray:
        """Keep a sample each time the line of sight has swept theta radians since the last kept one, so a ring
        passing the lens keeps its detail where it is large on screen and thins where it is small; a stretch outside
        the field of view (line of sight more than acos(view_cos) off the camera axis) is thinned off_screen_factor
        times more, since only the crossing of the frame edge is drawn; the first and last samples always stay."""
        n = len(world)
        if n <= min_samples or theta <= 0.0:
            return world
        u = rel / np.maximum(dist, 1e-9)[:, None]
        step = np.linalg.norm(np.diff(u, axis=0), axis=1)
        if forward is not None:
            outside = (u[1:] @ forward) < view_cos
            step = np.where(outside, step / off_screen_factor, step)
        bucket = np.floor(np.cumsum(step) / theta)
        keep = np.ones(n, dtype=bool)
        keep[1:-1] = bucket[1:] != bucket[:-1]
        if keep.sum() < min_samples:
            return world[:: max(1, n // min_samples)]
        return world[keep]

    def submit(self, polylines: list[tuple[str, np.ndarray, tuple, float]], centres: dict[str, np.ndarray]) -> None:
        """Replace every overlay line: polylines are (label, world points Nx3, rgba, width_px). One carb.Float3 list
        per path serves as both segment starts and ends, which is the cheap half of the binding's conversion. The
        centres are the collector's own values, so the resend test compares like with like."""
        if not self.acquire():
            return
        import carb
        t0 = time.time()
        self.draw.clear_lines()
        count = 0
        for label, pts, rgba, px in polylines:
            if len(pts) < 2:
                continue
            # float32 rows go straight to the binding: no per-point Python objects, so the cyclic collector has
            # nothing to sweep (a generation-2 pass in this process costs half a second, measured 2026-09-17)
            f32 = np.ascontiguousarray(pts, dtype=np.float32)
            n = len(f32) - 1
            self.draw.draw_lines(f32[:-1], f32[1:], [carb.ColorRgba(*rgba)] * n, [float(px)] * n)
            count += n
        self.centres = {k: np.array(v, dtype=np.float64) for k, v in centres.items()}
        self.segments_drawn = count
        self.submits += 1
        self.last_submit_ms = (time.time() - t0) * 1000.0

    def needs_resend(self, eye_w: np.ndarray, centres: dict[str, np.ndarray], pixel_scale) -> bool:
        """True once any visible path has slid further than resend_px across the screen since the last send."""
        if set(centres) != set(self.centres):
            return True
        for label, centre in centres.items():
            moved = float(np.linalg.norm(centre - self.centres[label]))
            if moved > self.resend_px * pixel_scale(float(np.linalg.norm(eye_w - centre))):
                return True
        return False

    def clear(self) -> None:
        if self.draw is not None:
            self.draw.clear_lines()
        self.signature = None
        self.centres = {}
        self.segments_drawn = 0


class TrueScale:
    """Per-stage helper owned by the director; all positions in scene metres unless named world."""

    def __init__(self, director) -> None:
        self.d = director
        self.path_hide_m = float(knob("DT_DEMO_PATH_HIDE_M", "3.0e6"))
        # a heliocentric path is float32 at 1.5e11 m (16 km quantisation), so it is hidden once the eye is closer to
        # it than this: at 2e8 m one pixel spans 135 km at the default field, and the quantisation is a tenth of it
        self.helio_path_hide_m = float(knob("DT_DEMO_HELIO_PATH_HIDE_M", "2.0e8"))
        # the year orbits and the ecliptic grid are Sun-scale context: inside this eye-to-focus distance (0.1 au) a
        # rotating-frame view is looking at the L2 region and Earth's own orbit would cross it as a dotted line
        self.helio_context_m = float(knob("DT_DEMO_HELIO_CONTEXT_M", "1.5e10"))
        # a spacecraft mesh is thousands of prims (JWST is 5582); transforming it every frame while it is sub-pixel
        # cost the session its frame rate (3.4 fps against 20.7 with it hidden, measured 2026-09-17), so the full mesh
        # is shown only once the body resolves past this many pixels and the constant-pixel craft marker carries it
        # otherwise. The marker hides at marker_hide_body_px, so the two hand off with an overlap, never a gap; the
        # mesh is shown at one pixel so RTX has populated its meshes by the time the marker leaves (a black second
        # at 1 to 3 km otherwise, 2026-09-17), and the world no longer moves under it every frame.
        self.craft_mesh_show_px = float(knob("DT_DEMO_CRAFT_MESH_SHOW_PX", "1.0"))
        self.craft_body_radius_m = float(knob("DT_DEMO_CRAFT_BODY_RADIUS_M", "10.0"))
        self._path_points: dict[str, np.ndarray] = {}
        self._bank_meta: dict[str, dict] = {}
        self.grid_visible = False
        self.path_fade_span = float(knob("DT_DEMO_PATH_FADE_SPAN", "3.0"))
        self.marker_hide_body_px = float(knob("DT_DEMO_MARKER_HIDE_BODY_PX", "4"))
        self.halo_half_extent_m = float(knob("DT_DEMO_HALO_HALF_EXTENT_M", "8.5e8"))
        self.frame_margin = float(knob("DT_DEMO_TS_FRAME_MARGIN", "1.25"))
        self.default_fly_s = float(knob("DT_DEMO_FLY_S", "7.0"))
        # presentation choice, declared: the star map has no radiometric scale, so it is shown at a level the eye
        # expects for a wide view and dimmed toward the calibrated background as the camera closes on the spacecraft
        self.dome_far = float(knob("DT_DEMO_DOME_FAR_INTENSITY", "6000"))
        self.dome_near = float(knob("DT_DEMO_DOME_NEAR_INTENSITY", "300"))
        # the dimming ramp sits just outside the distance where the craft mesh resolves, so the star field stays
        # in frame through a flight and fades only as the spacecraft grows (black frames mid-flight, 2026-09-17)
        self.dome_near_m = float(knob("DT_DEMO_DOME_NEAR_M", "1.0e3"))
        self.dome_far_m = float(knob("DT_DEMO_DOME_FAR_M", "1.0e5"))
        self.shift = np.zeros(3)
        self._shift_written: np.ndarray | None = None
        self.shift_drift_frac = float(knob("DT_DEMO_SHIFT_DRIFT_FRAC", "100"))
        self.shift_rewrites = 0
        self.last_d_focus = 0.0
        # the focus position at the last follow step; a held or mouse camera moves with the focus from here
        self.follow_focus_w: np.ndarray | None = None
        self.flight: dict | None = None
        self.flights_done = 0
        self.last_camera: dict = {}
        self._bank_state: dict[str, tuple] = {}
        self._bank_pending: dict[str, tuple] = {}
        self._frames = 0
        self.resync_warmup_s = float(knob("DT_DEMO_RESYNC_WARMUP_S", "4.0"))
        self.resync_gap_frames = int(knob("DT_DEMO_RESYNC_GAP_FRAMES", "3"))
        # RTX never populates a prim that was invisible when the stage loaded, and a later visibility flip alone does
        # not draw it (measured 2026-09-17: with re-sync off no path rendered at all); a deactivate/activate pair makes
        # RTX build the geometry with its widths. That pair is a structural change the scene database handled badly in
        # bursts (segfaults 5035, 5088, 5091, 5092), so each copy is re-synced once, the first time it is shown, and at
        # most DT_DEMO_RESYNC_PER_FRAME banks start a re-sync in one frame; afterwards visibility flips suffice
        self.bank_resync = knob("DT_DEMO_BANK_RESYNC", "1") == "1"
        self.resync_per_frame = int(knob("DT_DEMO_RESYNC_PER_FRAME", "6"))
        self._populated: set[str] = set()
        self._resyncs_this_frame = 0
        self.hold = False  # freeze the camera where it is (flights pause too); markers and paths keep updating
        # the operator moved the camera with the mouse: the pose is theirs until the next preset, focus or reset
        self.user_nav = False
        # a path whose nearest sample comes closer to the eye than this fraction of the eye-to-focus distance is
        # foreground clutter (a loop of the halo sweeping past the lens on the way in); it is hidden until it recedes
        self.path_foreground_frac = float(knob("DT_DEMO_PATH_FOREGROUND_FRAC", "0.3"))
        # the focus craft's own path stays in frame through the approach until the body itself is this many pixels
        # across; the other paths hide at path_hide_m as before (a distant path in a close view reads as an artifact)
        self.own_path_hide_body_px = float(knob("DT_DEMO_OWN_PATH_HIDE_BODY_PX", "1.0"))
        # a path is drawn at least this wide on screen: as scene curves anything narrower rendered as a dotted trail
        # under the real-time denoiser (the year and lunation rings from the Sun view, 2026-09-17), and as an
        # overlay this is simply the line weight a viewer reads as a thin, deliberate orbit
        self.path_min_px = float(knob("DT_DEMO_PATH_MIN_PX", "2.0"))
        # the mouse may zoom no further out than the renderer's float32 envelope about the focus (2^40 m, the RTX
        # extent limit; beyond it nothing renders) and no nearer than a body's surface or a metre from a craft
        self.eye_max_m = float(knob("DT_DEMO_EYE_MAX_M", str(2.0**40)))
        self.eye_min_m = float(knob("DT_DEMO_EYE_MIN_M", "1.0"))
        self.eye_min_body_radii = float(knob("DT_DEMO_EYE_MIN_BODY_RADII", "1.05"))
        # prims shown last frame whose transform RTX must be told again, and the alternating nudge value
        self._nudge_pending: dict[str, int] = {}
        self._nudge_phase: dict[str, bool] = {}
        self.nudge_m = float(knob("DT_DEMO_NUDGE_M", "1.0e-9"))
        # a nudge the frame after the show landed in the same Hydra sync as the visibility change and was lost; a
        # few frames later it is honoured, and a craft still populating its meshes needs it again (2026-09-17)
        self.nudge_delays = [int(v) for v in knob("DT_DEMO_NUDGE_DELAY_FRAMES", "6,30,120").split(",") if v.strip()]
        self.nudge_period_s = float(knob("DT_DEMO_NUDGE_PERIOD_S", "2.0"))
        self._last_periodic_nudge = 0.0
        self.nudges = 0
        # authored values already written this session, so a frame that changes nothing writes nothing
        self._vis_state: dict[str, bool] = {}
        self._radius_state: dict[str, float] = {}
        self._dome_intensity: float | None = None
        # overlay (default): paths are debug-draw lines of constant pixel width; curves: the authored width banks
        self.path_mode = knob("DT_DEMO_PATH_MODE", "overlay")
        self.overlay = PathOverlay(self)
        self._overlay_roots_hidden = False
        self._path_color: dict[str, tuple] = {}

    # ------------------------------------------------------------------ scene queries
    def stage(self) -> Usd.Stage:
        return self.d._stage()

    def code(self) -> Usd.TimeCode:
        return Usd.TimeCode(self.d.timeline.get_current_time() * self.d.tcps)

    def craft_scene_pos(self, craft: str) -> np.ndarray:
        """Scene position of a focus: a craft under /World/Spacecraft, or a body (Sun, Earth, Moon) under /World/Bodies."""
        if craft in FOCUS_BODIES:
            return self.scene_pos(FOCUS_BODIES[craft])
        prim = self.stage().GetPrimAtPath(f"{SPACECRAFT_ROOT}/{craft}")
        value = prim.GetAttribute("xformOp:translate").Get(self.code()) if prim else None
        return np.array(value, dtype=np.float64) if value is not None else np.zeros(3)

    def focus_radius(self, focus: str) -> float | None:
        """Physical radius of a body focus from the stage; None for a craft (the sidecar bound applies)."""
        if focus in FOCUS_BODIES:
            prim = self.stage().GetPrimAtPath(FOCUS_BODIES[focus])
            value = prim.GetAttribute("astro:radiusM").Get() if prim else None
            return float(value) if value is not None else None
        return None

    def helio_rotation(self) -> np.ndarray:
        """Rotation taking Sun-centred J2000 ecliptic axes into the rotating scene at the current epoch (the group's orient)."""
        prim = self.stage().GetPrimAtPath(HELIO_ROOT)
        if not prim:
            return np.eye(3)
        q = prim.GetAttribute("xformOp:orient").Get(self.code())
        if q is None:
            return np.eye(3)
        return columns_from_quat(Gf.Quatd(q))

    def scene_pos(self, path: str) -> np.ndarray:
        prim = self.stage().GetPrimAtPath(path)
        if not prim:
            return np.zeros(3)
        attr = prim.GetAttribute("xformOp:translate")
        value = attr.Get(self.code()) if attr else None
        return np.array(value, dtype=np.float64) if value is not None else np.zeros(3)

    def l2_distance(self) -> float:
        world = self.stage().GetPrimAtPath("/World")
        value = world.GetAttribute("demo:l2DistanceMeanM").Get() if world else None
        l2 = self.scene_pos(f"{MARKERS_ROOT}/L2")
        return float(l2[0]) if l2[0] > 0 else float(value or 1.5e9)

    def au(self) -> float:
        world = self.stage().GetPrimAtPath("/World")
        return float(world.GetAttribute("demo:auM").Get() or 1.495978707e11)

    # ------------------------------------------------------------------ camera-relative rendering
    def apply_shift(self, focus: str) -> None:
        """Root translate = minus the focus position, so the focus composes near the origin in double precision.

        The translate is rewritten only when the focus has drifted from the origin by more than shift_drift_frac
        times the eye-to-focus distance: float32 keeps about seven digits, so a focus offset a hundred times the
        viewing distance still lands a hundredth of a pixel from where it belongs, while every rewrite dirties the
        transform of all six thousand prims under /World (the frame rate fell from 80 to 20 with a rewrite per
        frame, measured 2026-09-17). Between rewrites the camera follows the focus instead."""
        if self.d.pilot is not None:
            return  # the pilot body lives in PhysX world space; the shift is frozen while it is armed
        pos = self.craft_scene_pos(focus) if focus else np.zeros(3)
        if self._shift_written is not None:
            offset = float(np.linalg.norm(pos + self._shift_written))
            allowed = self.shift_drift_frac * max(self.last_d_focus, 1.0)
            if offset <= allowed:
                self.shift = self._shift_written
                return
        stage = self.stage()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World"))
            ops = [o for o in xf.GetOrderedXformOps() if o.GetOpName() == f"xformOp:translate:{FLOATING_OP_SUFFIX}"]
            op = ops[0] if ops else xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, FLOATING_OP_SUFFIX)
            op.Set(Gf.Vec3d(*[-float(v) for v in pos]))
        self.shift = -pos
        self._shift_written = -pos
        self.shift_rewrites += 1

    def to_world(self, scene: np.ndarray) -> np.ndarray:
        return np.asarray(scene, dtype=np.float64) + self.shift

    def begin_follow(self) -> None:
        """A held or mouse camera keeps its offset from the focus from the next frame on."""
        self.follow_focus_w = None

    def follow_step(self, focus: str) -> dict | None:
        """Move the remembered camera with the focus; returns the pose to write when the focus moved, else None."""
        focus_w = self.to_world(self.craft_scene_pos(focus))
        if self.follow_focus_w is None or not self.last_camera:
            self.follow_focus_w = focus_w
            return None
        delta = focus_w - self.follow_focus_w
        if not np.any(delta):
            return None
        cam = dict(self.last_camera)
        cam["eye_m"] = (np.asarray(cam["eye_m"], dtype=np.float64) + delta).tolist()
        cam["target_m"] = (np.asarray(cam["target_m"], dtype=np.float64) + delta).tolist()
        self.last_camera = cam
        self.follow_focus_w = focus_w
        return cam

    # prims that stand for something (orbit paths, body glyphs, the ecliptic grid) are drawn for the camera only:
    # they cast no shadow and no secondary ray sees them, so an emissive path never lights a sunshield
    REPRESENTATIVE_ROOTS = (PATHS_ROOT, MARKERS_ROOT, f"{HELIO_ROOT}/Paths", f"{HELIO_ROOT}/Markers", f"{HELIO_ROOT}/Grid")

    def flag_representative_prims(self) -> int:
        """Author primvars:invisibleToSecondaryRays and primvars:doNotCastShadows on every glyph and path gprim in the
        session layer, so a stage built before the rule carries it too; returns the count flagged."""
        stage = self.stage()
        count = 0
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for root in self.REPRESENTATIVE_ROOTS:
                prim = stage.GetPrimAtPath(root)
                if not prim:
                    continue
                for gprim in Usd.PrimRange(prim):
                    if gprim.IsA(UsdGeom.Gprim):
                        gprim.CreateAttribute("primvars:invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(True)
                        gprim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
                        count += 1
        return count

    def adopt_camera(self, matrix: np.ndarray, focus: str) -> dict:
        """Take the live camera matrix (rows right, up, back, eye) as the current pose; the look target keeps the
        manipulator's center of interest when it has one, else the previous look distance. The eye is kept inside
        the renderer's envelope about the focus and outside the focus body, so a wheel cannot zoom into nothing."""
        right, up, back, eye = (np.asarray(matrix[i, :3], dtype=np.float64) for i in range(4))
        prim = self.d.camera_prim()
        coi = prim.GetAttribute("omni:kit:centerOfInterest").Get() if prim and prim.HasAttribute("omni:kit:centerOfInterest") else None
        distance = float(np.linalg.norm(np.asarray(coi))) if coi is not None else float(self.last_camera.get("distance_m") or 1.0)
        target = eye - unit(back) * max(distance, 1e-3)
        focus_w = self.to_world(self.craft_scene_pos(focus))
        radial = eye - focus_w
        r = float(np.linalg.norm(radial))
        body_r = self.focus_radius(focus)
        floor = max(self.eye_min_m, (body_r or 0.0) * self.eye_min_body_radii)
        clamped = None
        if r > self.eye_max_m or (r < floor and r > 0.0):
            clamped = min(max(r, floor), self.eye_max_m)
            eye = focus_w + unit(radial) * clamped
            target = eye - unit(back) * min(max(distance, 1e-3), clamped)
            distance = float(np.linalg.norm(target - eye))
        columns = np.column_stack((unit(right), unit(up), unit(back)))
        self.last_camera = {"preset": "mouse", "eye_m": eye.tolist(), "target_m": target.tolist(), "up": unit(up).tolist(), "distance_m": float(distance), "rotation_columns": columns.T.tolist(), "fov_deg": self.d.fov_deg, "note": f"operator camera about {focus}" + (f", eye clamped to {clamped:.3g} m from the focus" if clamped else "")}
        self.user_nav = True
        self.flight = None
        self.begin_follow()
        if clamped is not None:
            self.d._write_camera(self.last_camera, self.clipping(distance, body_r if body_r is not None else self.craft_body_radius_m))
        return self.last_camera

    # ------------------------------------------------------------------ poses
    def overview_pose(self, preset: str) -> dict:
        """Eye, target, up, and rotation columns (world) for a computed overview framing at the current epoch."""
        rule = OVERVIEW_RULES[preset]
        d_l2 = self.l2_distance()
        direction = unit(np.array(rule["direction"], dtype=np.float64))
        if rule["target"] == "sun":
            target = self.scene_pos(f"{BODIES_ROOT}/Sun")
            half_extent = EXTENT_AU[rule["extent"]] * self.au()
        elif rule["target"] == "sun_earth_mid":
            sun = self.scene_pos(f"{BODIES_ROOT}/Sun")
            target = 0.5 * sun
            half_extent = 0.5 * float(np.linalg.norm(sun)) * 1.15 + 6.957e8
        else:
            target = np.array([0.5 * d_l2, 0.0, 0.0])
            half_extent = 0.5 * d_l2 + self.halo_half_extent_m
        if rule.get("inertial"):
            # the direction is stated in the ecliptic frame; express it in the rotating scene at this epoch
            direction = unit(self.helio_rotation() @ direction)
        # the field of view is horizontal; a landscape viewport shows less of the extent vertically, so the fit
        # uses the smaller half-angle (Earth's orbit was cut off top and bottom at 16:9, 2026-09-17)
        tan_h = math.tan(math.radians(self.d.fov_deg) / 2.0)
        tan_fit = min(tan_h, tan_h / max(self.d.viewport_aspect(), 1e-3))
        distance = half_extent * self.frame_margin / tan_fit
        eye = target + direction * distance
        eye_w, target_w = self.to_world(eye), self.to_world(target)
        columns = look_at(eye_w, target_w, np.array(rule["up"]))
        return {"preset": preset, "eye_m": eye_w.tolist(), "target_m": target_w.tolist(), "up": list(rule["up"]), "distance_m": float(distance), "rotation_columns": columns.T.tolist(), "fov_deg": self.d.fov_deg, "note": rule["note"]}

    def target_pose(self, preset: str) -> dict:
        if preset in OVERVIEW_RULES:
            return self.overview_pose(preset)
        frame = self.d.close_frame(self.d.focus)
        return self.d.GEOMETRY.close_preset(preset, frame, fov_deg=self.d.fov_deg, occupancy=self.d.occupancy, alpha_deg=self.d.alpha_deg, inspection_azimuth_deg=self.d.inspection_azimuth_deg)

    # ------------------------------------------------------------------ flights
    def start_flight(self, preset: str, duration_s: float | None) -> dict:
        duration = self.default_fly_s if duration_s is None else float(duration_s)
        current = self.last_camera
        if duration <= 0.0 or not current:
            self.flight = None
            return {"flight": None}
        focus_w = self.to_world(self.craft_scene_pos(self.d.focus))
        columns = np.asarray(current["rotation_columns"]).T
        up0 = np.asarray(current.get("up") or columns[:, 1].tolist(), dtype=np.float64)
        self.flight = {"preset": preset, "t0": time.time(), "duration": duration, "eye_rel": np.asarray(current["eye_m"]) - focus_w, "target_rel": np.asarray(current["target_m"]) - focus_w, "up": unit(up0)}
        return {"flight": {"to": preset, "duration_s": duration}}

    def flight_pose(self) -> dict | None:
        """Blend the stored start pose (focus-relative) toward the live target pose; None once the flight has landed."""
        if not self.flight:
            return None
        f = self.flight
        raw = min(max((time.time() - f["t0"]) / f["duration"], 0.0), 1.0)
        s = smoothstep(raw)
        target_pose = self.target_pose(f["preset"])
        focus_w = self.to_world(self.craft_scene_pos(self.d.focus))
        eye1_rel = np.asarray(target_pose["eye_m"]) - focus_w
        tgt1_rel = np.asarray(target_pose["target_m"]) - focus_w
        o0, o1 = f["eye_rel"] - f["target_rel"], eye1_rel - tgt1_rel
        r0, r1 = max(float(np.linalg.norm(o0)), 1e-3), max(float(np.linalg.norm(o1)), 1e-3)
        # the look target settles first on a zoom-in (so the craft is centred while it grows) and leaves last on a zoom-out
        share = 0.35
        s_t = smoothstep(raw / share) if r1 <= r0 else smoothstep((raw - (1.0 - share)) / share)
        tgt_rel = (1.0 - s_t) * f["target_rel"] + s_t * tgt1_rel
        r = math.exp((1.0 - s) * math.log(r0) + s * math.log(r1))
        d0, d1 = unit(o0), unit(o1)
        dot = float(np.clip(np.dot(d0, d1), -1.0, 1.0))
        if dot > 0.9995:
            direction = unit((1.0 - s) * d0 + s * d1)
        else:
            theta = math.acos(dot)
            direction = unit((math.sin((1.0 - s) * theta) * d0 + math.sin(s * theta) * d1) / math.sin(theta))
        eye_rel = tgt_rel + direction * r
        up1 = np.asarray(target_pose.get("up") or [0.0, 0.0, 1.0], dtype=np.float64)
        up = unit((1.0 - s) * f["up"] + s * unit(up1)) if float(np.dot(f["up"], unit(up1))) > -0.99 else unit(up1)
        columns = look_at(focus_w + eye_rel, focus_w + tgt_rel, up)
        pose = {"preset": f["preset"], "eye_m": (focus_w + eye_rel).tolist(), "target_m": (focus_w + tgt_rel).tolist(), "up": up.tolist(), "distance_m": float(r), "rotation_columns": columns.T.tolist(), "fov_deg": self.d.fov_deg, "flight_s": s}
        if raw >= 1.0:
            self.flight = None
            self.flights_done += 1
            return target_pose
        return pose

    # ------------------------------------------------------------------ per-frame presentation
    def pixel_scale(self, distance_m: float) -> float:
        return 2.0 * max(distance_m, 1e-3) * math.tan(math.radians(self.d.fov_deg) / 2.0) / 1080.0

    def _eye_forward(self) -> np.ndarray | None:
        """Unit view direction of the current camera pose (minus its back column), None before the first pose."""
        cam = self.last_camera
        if not cam:
            return None
        return -unit(np.asarray(cam["rotation_columns"][2], dtype=np.float64))

    def _set_visible(self, prim: Usd.Prim, visible: bool) -> None:
        """Author visibility only on a change; the same opinion every frame is a Hydra sync for nothing. A prim that
        becomes visible is nudged on the next frame: RTX keeps the transform a prim had when it was hidden, so a
        craft shown after the focus shift moved under it rendered a hundred thousand kilometres from where USD
        composed it (a black arrival after playback, measured 2026-09-17); a changed op on the prim resends it."""
        key = str(prim.GetPath())
        prev = self._vis_state.get(key)
        if prev is None:
            prev = UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
        if prev == visible:
            self._vis_state[key] = visible
            return
        UsdGeom.Imageable(prim).MakeVisible() if visible else UsdGeom.Imageable(prim).MakeInvisible()
        if visible:
            self._nudge_pending[key] = [self._frames + delay for delay in self.nudge_delays]
        self._vis_state[key] = visible

    def _apply_nudges(self) -> None:
        """Resend the transform of every recently shown prim by toggling a session-layer nudge op between two
        sub-nanometre values, on each of the scheduled frames (a craft of 1600 meshes is still populating when the
        first one lands, so the schedule repeats it), and once a period for every craft that stays visible."""
        due = []
        for key, frames in list(self._nudge_pending.items()):
            ready = [f for f in frames if self._frames >= f]
            if ready:
                due.append(key)
                remaining = [f for f in frames if self._frames < f]
                if remaining:
                    self._nudge_pending[key] = remaining
                else:
                    self._nudge_pending.pop(key, None)
        now = time.time()
        if now - self._last_periodic_nudge >= self.nudge_period_s:
            self._last_periodic_nudge = now
            for key, visible in self._vis_state.items():
                if visible and key.startswith(SPACECRAFT_ROOT + "/") and key not in due:
                    due.append(key)
        if not due:
            return
        stage = self.stage()
        for key in due:
            prim = stage.GetPrimAtPath(key)
            if not prim:
                continue
            xf = UsdGeom.Xformable(prim)
            ops = [o for o in xf.GetOrderedXformOps() if o.GetOpName() == f"xformOp:translate:{NUDGE_OP_SUFFIX}"]
            op = ops[0] if ops else xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, NUDGE_OP_SUFFIX)
            self._nudge_phase[key] = not self._nudge_phase.get(key, False)
            op.Set(Gf.Vec3d(self.nudge_m if self._nudge_phase[key] else 0.0, 0.0, 0.0))
            self.nudges += 1

    def _set_radius(self, prim: Usd.Prim, radius: float) -> None:
        """Marker radius, rewritten only when it moves by more than a percent of itself."""
        key = str(prim.GetPath())
        last = self._radius_state.get(key)
        if last is not None and abs(radius - last) <= 0.01 * last:
            return
        UsdGeom.Sphere(prim).GetRadiusAttr().Set(float(radius))
        self._radius_state[key] = radius

    def _path_local_points(self, prim: Usd.Prim) -> np.ndarray | None:
        """Cached float32 points of a static path bank (its w00 copy) in the bank's local frame."""
        key = str(prim.GetPath())
        pts = self._path_points.get(key)
        if pts is None:
            child = prim.GetChild("w00")
            value = child.GetAttribute("points").Get() if child else None
            if value is None or child.GetAttribute("points").GetNumTimeSamples() > 0:
                return None  # time-sampled paths (the lunation window) keep the owner-distance rule
            pts = np.asarray([[v[0], v[1], v[2]] for v in value], dtype=np.float64)
            self._path_points[key] = pts
        return pts

    def _nearest_path_distance(self, prim: Usd.Prim, eye_w: np.ndarray, code: Usd.TimeCode) -> float | None:
        """Distance from the eye to the nearest sample of a static path, computed in the bank's local frame in double."""
        pts = self._path_local_points(prim)
        if pts is None or len(pts) == 0:
            return None
        to_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(code)
        eye_local = np.array(to_world.GetInverse().Transform(Gf.Vec3d(*[float(v) for v in eye_w])), dtype=np.float64)
        return float(np.sqrt(np.min(np.sum((pts - eye_local) ** 2, axis=1))))

    def _present_crafts(self, eye_w: np.ndarray, code: Usd.TimeCode, report: dict) -> None:
        """Show a craft's full mesh only when it resolves past a few pixels; below that its marker carries it and the
        thousands-of-prims asset stays hidden so its per-frame transform does not force an acceleration-structure refit."""
        stage = self.stage()
        root = stage.GetPrimAtPath(SPACECRAFT_ROOT)
        markers = stage.GetPrimAtPath(MARKERS_ROOT)
        code_value = float(code.GetValue())
        for prim in (root.GetChildren() if root else []):
            craft = prim.GetName()
            mk = markers.GetChild(craft) if markers else None
            first = mk.GetAttribute("demo:firstCode").Get() if mk and mk.HasAttribute("demo:firstCode") else None
            last = mk.GetAttribute("demo:lastCode").Get() if mk and mk.HasAttribute("demo:lastCode") else None
            if first is not None and last is not None and not (float(first) <= code_value <= float(last)):
                self._set_visible(prim, False)
                report["markers"][f"{craft}Mesh"] = {"visible": False, "reason": "outside coverage"}
                continue
            pos_w = self.to_world(self.craft_scene_pos(craft))
            dist = float(np.linalg.norm(eye_w - pos_w))
            body_r = float(mk.GetAttribute("demo:bodyRadiusM").Get()) if mk and mk.HasAttribute("demo:bodyRadiusM") else self.craft_body_radius_m
            body_px = body_r / self.pixel_scale(dist) if dist > 0.0 else 1e9
            show = body_px >= self.craft_mesh_show_px
            self._set_visible(prim, show)
            report["markers"][f"{craft}Mesh"] = {"visible": show, "body_px": round(body_px, 2), "distance_km": round(dist / 1e3)}

    def _present_markers(self, root: str, eye_w: np.ndarray, d_focus: float, code: Usd.TimeCode, report: dict) -> None:
        stage = self.stage()
        markers = stage.GetPrimAtPath(root)
        code_value = float(code.GetValue())
        for prim in (markers.GetChildren() if markers else []):
            # a session-layer visibility opinion would override the authored coverage window, so the window is honoured here
            first = prim.GetAttribute("demo:firstCode").Get() if prim.HasAttribute("demo:firstCode") else None
            last = prim.GetAttribute("demo:lastCode").Get() if prim.HasAttribute("demo:lastCode") else None
            if first is not None and last is not None and not (float(first) <= code_value <= float(last)):
                self._set_visible(prim, False)
                report["markers"][prim.GetName()] = {"visible": False, "reason": "outside coverage"}
                continue
            pos_w = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(code).ExtractTranslation())
            dist = float(np.linalg.norm(eye_w - pos_w))
            px_scale = self.pixel_scale(dist)
            body_px = float(prim.GetAttribute("demo:bodyRadiusM").Get() or 0.0) / px_scale
            want_px = float(prim.GetAttribute("demo:screenRadiusPx").Get() or 3.0)
            visible = body_px < self.marker_hide_body_px and dist > 0.0
            if prim.GetName() == "L2" and d_focus < self.path_hide_m:
                visible = False
            if visible:
                self._set_radius(prim, float(want_px * px_scale))
            self._set_visible(prim, visible)
            report["markers"][prim.GetName()] = {"visible": visible, "body_px": round(body_px, 2), "distance_km": round(dist / 1e3)}

    def _present_paths(self, root: str, eye_w: np.ndarray, d_focus: float, code: Usd.TimeCode, report: dict, *, hide_m: float, enabled: bool = True) -> None:
        stage = self.stage()
        paths = stage.GetPrimAtPath(root)
        if not paths:
            return
        for prim in paths.GetChildren():
            name = prim.GetName()
            owner = str(prim.GetAttribute("demo:owner").Get() or (name[:-4] if name.endswith("Path") else name))
            # a long path is cut into chunk pivots c00.. each holding its own bank; a short one holds the bank itself
            banks = [prim] if prim.GetChild("w00") else [c for c in prim.GetChildren() if c.GetChild("w00")]
            for bank_prim in banks:
                self._present_bank(prim, bank_prim, owner, name if bank_prim is prim else f"{name}/{bank_prim.GetName()}", eye_w, d_focus, code, report, hide_m=hide_m, enabled=enabled)

    def _present_bank(self, prim: Usd.Prim, bank_prim: Usd.Prim, owner: str, label: str, eye_w: np.ndarray, d_focus: float, code: Usd.TimeCode, report: dict, *, hide_m: float, enabled: bool = True) -> None:
        """One width bank (a whole path or one chunk of it): pick the copy nearest the wanted screen width and show it."""
        stage = self.stage()
        near = self._nearest_path_distance(bank_prim, eye_w, code)
        if near is None:
            # the lunation window animates its points, so the owner body stands in for the nearest point
            if owner == "Moon":
                ref_w = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(f"{BODIES_ROOT}/Moon")).ComputeLocalToWorldTransform(code).ExtractTranslation())
                near = float(np.linalg.norm(eye_w - ref_w))
            else:
                near = float(np.linalg.norm(eye_w - self.to_world(self.craft_scene_pos(owner))))
        ref_dist = near
        # the bank's authored parameters never change while the stage is open; read them once per bank
        meta = self._bank_meta.get(str(prim.GetPath()))
        if meta is None:
            per_path_hide = prim.GetAttribute("demo:hideRadiusM").Get() if prim.HasAttribute("demo:hideRadiusM") else None
            meta = {"px": float(prim.GetAttribute("demo:screenWidthPx").Get() or 1.5), "hide": float(per_path_hide) if per_path_hide is not None else None, "base": float(prim.GetAttribute("demo:widthBaseM").Get() or 2.0e3), "factor": float(prim.GetAttribute("demo:widthFactor").Get() or 2.0), "count": int(prim.GetAttribute("demo:widthCount").Get() or 1)}
            self._bank_meta[str(prim.GetPath())] = meta
        px = max(meta["px"], self.path_min_px)
        hide = meta["hide"] if meta["hide"] is not None else hide_m
        # a path is orbital-scale context: hidden inside its own precision radius, in a close view of the focus (a
        # 1 px line 1.5 million km away reads as an artifact, not as an orbit), and while it sweeps past the lens
        # much nearer than the subject (a foreground band would cover the telescope)
        visible = enabled and near > hide and d_focus > self.path_hide_m and near > self.path_foreground_frac * d_focus
        want = px * self.pixel_scale(ref_dist)
        # RTX keeps a curve's loaded width, so the path is a bank of copies and one is shown per frame
        base, factor, count = meta["base"], meta["factor"], meta["count"]
        k = int(min(max(round(math.log(max(want, base) / base) / math.log(factor)), 0), count - 1))
        key = (str(bank_prim.GetPath()), k, visible)
        bank = str(bank_prim.GetPath())
        pending = self._bank_pending.get(bank)
        if pending is not None:
            child, frame_set = pending
            if self._frames - frame_set >= self.resync_gap_frames and child.IsValid():
                # second half of the switch: the copy re-syncs active, which is when RTX reads its vertex widths
                child.SetActive(True)
                self._bank_pending.pop(bank, None)
        elif self._bank_state.get(bank) != key:
            # no re-sync toggles while RTX is still loading a freshly opened stage (seat crash 2026-09-16, job 5035)
            warm = (time.time() - self.d.configured_at) > self.resync_warmup_s
            target = bank_prim.GetChild(f"w{k:02d}")
            if target and str(target.GetPath()) not in self._populated and UsdGeom.Imageable(target).ComputeVisibility(code) == UsdGeom.Tokens.inherited:
                self._populated.add(str(target.GetPath()))  # visible at load: RTX built it already
            needs_resync = visible and self.bank_resync and target and str(target.GetPath()) not in self._populated
            if needs_resync and (not warm or self._resyncs_this_frame >= self.resync_per_frame):
                return  # try again next frame; the bank keeps its previous copy meanwhile
            for child in bank_prim.GetChildren():
                show = visible and child.GetName() == f"w{k:02d}"
                if show:
                    self._set_visible(child, True)
                    if needs_resync:
                        child.SetActive(False)
                        self._bank_pending[bank] = (child, self._frames)
                        self._populated.add(str(child.GetPath()))
                        self._resyncs_this_frame += 1
                else:
                    self._set_visible(child, False)
            self._bank_state[bank] = key
        report["paths"][label] = {"visible": visible, "width_km": round(base * factor**k / 1e3, 1), "wanted_km": round(want / 1e3, 1), "copy": k, "eye_to_path_km": round(near / 1e3), "hide_km": round(hide / 1e3)}

    # ------------------------------------------------------------------ overlay paths
    def _bank_color(self, prim: Usd.Prim, bank_prim: Usd.Prim) -> tuple:
        key = str(bank_prim.GetPath())
        rgba = self._path_color.get(key)
        if rgba is None:
            child = bank_prim.GetChild("w00")
            value = child.GetAttribute("primvars:displayColor").Get() if child else None
            c = value[0] if value else (0.8, 0.8, 0.8)
            rgba = (float(c[0]), float(c[1]), float(c[2]), 1.0)
            self._path_color[key] = rgba
        return rgba

    def _hide_curve_banks(self) -> None:
        """The authored width banks stay in the stage for the curves mode; the overlay mode hides their roots once."""
        if self._overlay_roots_hidden:
            return
        stage = self.stage()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for root in (PATHS_ROOT, f"{HELIO_ROOT}/Paths", f"{HELIO_ROOT}/Grid"):
                prim = stage.GetPrimAtPath(root)
                if prim:
                    UsdGeom.Imageable(prim).MakeInvisible()
        self._overlay_roots_hidden = True

    def _collect_overlay(self, root: str, eye_w: np.ndarray, d_focus: float, code: Usd.TimeCode, report: dict, polylines: list, sig: list, centres: dict, *, hide_m: float, enabled: bool = True) -> None:
        """Visibility, level of detail and world points for every bank under root, appended to the overlay batch."""
        stage = self.stage()
        paths = stage.GetPrimAtPath(root)
        if not paths:
            return
        for prim in paths.GetChildren():
            name = prim.GetName()
            owner = str(prim.GetAttribute("demo:owner").Get() or (name[:-4] if name.endswith("Path") else name))
            meta = self._bank_meta.get(str(prim.GetPath()))
            if meta is None:
                per_path_hide = prim.GetAttribute("demo:hideRadiusM").Get() if prim.HasAttribute("demo:hideRadiusM") else None
                meta = {"px": float(prim.GetAttribute("demo:screenWidthPx").Get() or 1.5), "hide": float(per_path_hide) if per_path_hide is not None else None}
                self._bank_meta[str(prim.GetPath())] = meta
            hide = meta["hide"] if meta["hide"] is not None else hide_m
            px = max(meta["px"], self.path_min_px)
            banks = [prim] if prim.GetChild("w00") else [c for c in prim.GetChildren() if c.GetChild("w00")]
            for bank_prim in banks:
                label = name if bank_prim is prim else f"{name}/{bank_prim.GetName()}"
                to_world = UsdGeom.Xformable(bank_prim).ComputeLocalToWorldTransform(code)
                local = self._path_local_points(bank_prim)
                if local is None:
                    # the lunation window animates its points: read this frame's samples
                    child = bank_prim.GetChild("w00")
                    value = child.GetAttribute("points").Get(code) if child else None
                    if value is None:
                        continue
                    local = np.asarray([[v[0], v[1], v[2]] for v in value], dtype=np.float64)
                m = np.array([[to_world[i][j] for j in range(4)] for i in range(4)], dtype=np.float64)
                world = local @ m[:3, :3] + m[3, :3]
                rel = world - eye_w
                dist = np.sqrt(np.sum(rel ** 2, axis=1))
                near = float(np.min(dist)) if len(world) else 0.0
                own = owner == self.d.focus
                if own:
                    body_r = self.focus_radius(owner) or self.craft_body_radius_m
                    context_ok = body_r / self.pixel_scale(d_focus) < self.own_path_hide_body_px or d_focus > self.path_hide_m
                else:
                    context_ok = d_focus > self.path_hide_m
                # the own path is authored about the focus, so its samples near the eye are small numbers and the
                # precision radius does not apply to it
                visible = enabled and (own or near > hide) and context_ok and near > self.path_foreground_frac * d_focus
                stride = 1
                if visible:
                    centre = world.mean(axis=0)
                    far = dist > self.overlay.max_depth_m
                    if far.any():
                        world = world.copy()
                        world[far] = eye_w + rel[far] * (self.overlay.max_depth_m / dist[far])[:, None]
                        # the slid samples depend on the eye; a camera that moved less than resend_px at the
                        # nearest slid sample's true distance leaves them where they are
                        quantum = self.overlay.resend_px * self.pixel_scale(float(np.min(dist[far])))
                        sig.append(("eye", *[round(float(v) / quantum) for v in eye_w]))
                    theta = self.overlay.target_px * 2.0 * math.tan(math.radians(self.d.fov_deg) / 2.0) / 1080.0
                    pts = self.overlay.decimate_angular(world, rel, dist, theta, self.overlay.min_samples, forward=self._eye_forward(), off_screen_factor=self.overlay.off_screen_factor, view_cos=self.overlay.view_cos)
                    stride = int(round(math.log2(max(len(world) / max(len(pts), 1), 1.0))))
                    polylines.append((label, pts, self._bank_color(prim, bank_prim), px))
                    sig.append((label, stride))
                    centres[label] = centre
                report["paths"][label] = {"visible": visible, "px": px, "stride": stride, "samples": int(len(world)), "eye_to_path_km": round(near / 1e3), "hide_km": round(hide / 1e3)}

    def present(self, eye_w: np.ndarray, focus: str) -> dict:
        """Size every marker and path for the current camera; hide markers over resolved bodies and paths near the eye."""
        stage = self.stage()
        code = self.code()
        self._frames += 1
        report = {"markers": {}, "paths": {}}
        focus_w = self.to_world(self.craft_scene_pos(focus))
        d_focus = float(np.linalg.norm(eye_w - focus_w))
        self.last_d_focus = d_focus
        self._resyncs_this_frame = 0
        helio_context = d_focus > self.helio_context_m
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            self._apply_nudges()
            self._present_crafts(eye_w, code, report)
            self._present_markers(MARKERS_ROOT, eye_w, d_focus, code, report)
            self._present_markers(f"{HELIO_ROOT}/Markers", eye_w, d_focus, code, report)
            if self.path_mode == "overlay" and self.overlay.acquire():
                self._hide_curve_banks()
                polylines: list = []
                sig: list = []
                centres: dict = {}
                self._collect_overlay(PATHS_ROOT, eye_w, d_focus, code, report, polylines, sig, centres, hide_m=self.path_hide_m)
                self._collect_overlay(f"{HELIO_ROOT}/Paths", eye_w, d_focus, code, report, polylines, sig, centres, hide_m=self.helio_path_hide_m, enabled=helio_context)
                self._collect_overlay(f"{HELIO_ROOT}/Grid", eye_w, d_focus, code, report, polylines, sig, centres, hide_m=self.helio_path_hide_m, enabled=self.grid_visible and helio_context)
                signature = tuple(sig)
                if signature != self.overlay.signature or self.overlay.needs_resend(eye_w, centres, self.pixel_scale):
                    self.overlay.submit(polylines, centres)
                    self.overlay.signature = signature
                report["overlay"] = {"segments": self.overlay.segments_drawn, "submits": self.overlay.submits, "last_submit_ms": round(self.overlay.last_submit_ms, 2), "polylines": len(polylines), "error": self.overlay.error}
            else:
                self._present_paths(PATHS_ROOT, eye_w, d_focus, code, report, hide_m=self.path_hide_m)
                self._present_paths(f"{HELIO_ROOT}/Paths", eye_w, d_focus, code, report, hide_m=self.helio_path_hide_m, enabled=helio_context)
                self._present_paths(f"{HELIO_ROOT}/Grid", eye_w, d_focus, code, report, hide_m=self.helio_path_hide_m, enabled=self.grid_visible and helio_context)
            dome = stage.GetPrimAtPath("/World/Environment/StarDome")
            if dome:
                f = (math.log10(max(d_focus, 1.0)) - math.log10(self.dome_near_m)) / (math.log10(self.dome_far_m) - math.log10(self.dome_near_m))
                f = min(max(f, 0.0), 1.0)
                intensity = float(self.dome_near + (self.dome_far - self.dome_near) * f)
                if self._dome_intensity is None or abs(intensity - self._dome_intensity) > 0.01 * max(self._dome_intensity, 1.0):
                    dome.GetAttribute("inputs:intensity").Set(intensity)
                    self._dome_intensity = intensity
                report["dome_intensity"] = round(intensity)
        report["eye_to_focus_km"] = round(d_focus / 1e3, 3)
        return report

    def set_grid(self, visible: bool) -> bool:
        """Show or hide the ecliptic reference grid: the copies are toggled by the per-frame bank logic (an ancestor authored invisible is never populated by Hydra, so the root is left alone)."""
        stage = self.stage()
        prim = stage.GetPrimAtPath(f"{HELIO_ROOT}/Grid") if stage else None
        if not prim:
            return False
        self.grid_visible = bool(visible)
        return self.grid_visible

    def clipping(self, distance_m: float, body_radius_m: float) -> Gf.Vec2f:
        near = max(0.05, min(distance_m * 1e-3, body_radius_m * 0.02))
        return Gf.Vec2f(float(near), float(max(1.0e13, distance_m * 1e3)))
