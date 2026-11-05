"""Forward dynamics for the true-scale scene: the focus craft is integrated from its Horizons state instead of replayed.

The state is seeded from the validated state table at the current epoch and propagated with DOP853 in double precision
on the CPU (the same right-hand side dtlib.dynamics.heliocentric_rhs uses in the validation notebook: Sun point mass,
Earth, Moon and planet point masses with their indirect terms, and a cannonball radiation-pressure term away from the
Sun). The perturbing bodies come from bodies_heliocentric.csv, cubic-splined on the 6 h grid. Every wall frame advances
the integration by the mission time the transport moved, capped per substep, so a fast playback rate costs more
substeps rather than accuracy. The integrated position poses the craft, an integrated track is drawn beside the
Horizons track, and the residual against Horizons is shown on the HUD: that residual is the physics claim.
"""
from __future__ import annotations

import csv
import math
import os
import time
from pathlib import Path

import numpy as np
from pxr import Vt, Gf, Sdf, Usd, UsdGeom
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

SECONDS_PER_DAY = 86400.0
SPEED_OF_LIGHT = 299792458.0


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


class BodyTable:
    """Sun-centred body positions on the mission grid with cubic-spline evaluation at any epoch inside coverage."""

    def __init__(self, path: Path) -> None:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"{path} is empty")
        self.jd = np.array([float(r["jd_tdb"]) for r in rows])
        self.t_s = (self.jd - self.jd[0]) * SECONDS_PER_DAY
        names = sorted({k.rsplit("_", 2)[0] for k in rows[0] if k.endswith("_x_m")})
        self.bodies: dict[str, CubicSpline] = {}
        for name in names:
            xyz = np.array([[float(r[f"{name}_x_m"]), float(r[f"{name}_y_m"]), float(r[f"{name}_z_m"])] for r in rows])
            if np.isnan(xyz).any():
                continue
            self.bodies[name] = CubicSpline(self.t_s, xyz, axis=0)
        vel_keys = [f"earth_v{a}_m_s" for a in "xyz"]
        self.earth_velocity = CubicSpline(self.t_s, np.array([[float(r[k]) for k in vel_keys] for r in rows]), axis=0) if all(k in rows[0] for k in vel_keys) else None

    def seconds(self, jd: float) -> float:
        return (jd - self.jd[0]) * SECONDS_PER_DAY

    def position(self, name: str, t_s: float) -> np.ndarray:
        if t_s < self.t_s[0] - 1e-6 or t_s > self.t_s[-1] + 1e-6:
            raise ValueError(f"epoch {t_s:.0f} s lies outside the body table coverage; the integrator never extrapolates a perturber")
        return np.asarray(self.bodies[name](t_s), dtype=np.float64)


class ForwardDynamics:
    """Owns the integrated state of one craft and its scene artefacts (integrated marker and track)."""

    def __init__(self, director) -> None:
        self.d = director
        self.gm = {"sun": float(knob("DT_GM_SUN_M3_S2", "1.32712440041279419e20")), "earth": float(knob("DT_GM_EARTH_M3_S2", "3.98600435507e14")), "moon": float(knob("DT_GM_MOON_M3_S2", "4.902800118e12"))}
        # planet GM values keyed by Horizons id, the same set the validation scores (PERTURBERS knob)
        self.gm_planets = {pair.split(":")[0]: float(pair.split(":")[1]) for pair in knob("DT_PERTURBERS", "199:2.203186855e13,299:3.24858592e14,499:4.2828375662e13,599:1.266865319e17,699:3.7931206234e16,799:5.7939506103e15,899:6.83509997e15").split(",")}
        self.solar_constant = float(knob("DT_SOLAR_CONSTANT_REFERENCE_W_M2", "1361.0"))
        self.au_m = float(knob("DT_AU_IN_METRES", "149597870700.0"))
        self.cr_am = {"JWST": float(knob("DT_SRP_CR_AREA_OVER_MASS_JWST_M2_KG", "0.0633")), "Roman": float(knob("DT_SRP_CR_AREA_OVER_MASS_ROMAN_M2_KG", "0.01"))}
        self.max_step_s = float(knob("DT_DYN_MAX_STEP_S", "600"))
        self.rtol = float(knob("DT_DYN_RTOL", "1e-10"))
        self.atol_pos_m = float(knob("DT_DYN_ATOL_POS_M", "1e-3"))
        self.atol_vel_m_s = float(knob("DT_DYN_ATOL_VEL_M_S", "1e-9"))
        self.track_stride_s = float(knob("DT_DYN_TRACK_STRIDE_S", "21600"))
        self.track_max_points = int(knob("DT_DYN_TRACK_MAX_POINTS", "4000"))
        self.drive_craft = knob("DT_DYN_DRIVE_CRAFT", "1") == "1"
        self.track_dirty = False
        self.track_width_m = 0.0
        self.enabled = False
        self.craft = ""
        self.bodies: BodyTable | None = None
        self.t_s = 0.0
        self.state = np.zeros(6)
        self.seed_jd = 0.0
        self.steps = 0
        self.substeps = 0
        self.terms: dict[str, float] = {}
        self.residual_m = float("nan")
        self.track: list[np.ndarray] = []
        self.last_track_t = -1e30
        self.cpu_ms = 0.0
        self.last_error = ""

    # ------------------------------------------------------------------ data
    def _load_bodies(self) -> None:
        path = Path(self.d.data_dir) / "bodies_heliocentric.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; rebuild the demo data with tools/build_demo_stages.py")
        self.bodies = BodyTable(path)

    def _horizons_state(self, craft: str, jd: float) -> tuple[np.ndarray, np.ndarray]:
        table = self.d.states.get(craft)
        if not table:
            raise ValueError(f"no state table for {craft}")
        grid = table["jd_tdb"]
        i = int(np.clip(np.searchsorted(grid, jd), 1, len(grid) - 1))
        i0, i1 = i - 1, i
        s = float((jd - grid[i0]) / (grid[i1] - grid[i0])) if grid[i1] != grid[i0] else 0.0
        h = float((grid[i1] - grid[i0]) * SECONDS_PER_DAY)
        r0 = np.array([table[f"sc_sun_{a}_km"][i0] for a in "xyz"]) * 1e3
        r1 = np.array([table[f"sc_sun_{a}_km"][i1] for a in "xyz"]) * 1e3
        v0 = np.array([table[f"v_sun_{a}_km_s"][i0] for a in "xyz"]) * 1e3
        v1 = np.array([table[f"v_sun_{a}_km_s"][i1] for a in "xyz"]) * 1e3
        # cubic Hermite between the two bracketing Horizons states, the same interpolant the validation scores (PV-04)
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        r = h00 * r0 + h10 * h * v0 + h01 * r1 + h11 * h * v1
        d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
        v = (d00 * r0 + d10 * h * v0 + d01 * r1 + d11 * h * v1) / h
        return r, v

    # ------------------------------------------------------------------ physics
    def _acceleration_terms(self, t_s: float, r: np.ndarray) -> dict[str, np.ndarray]:
        assert self.bodies is not None
        terms = {"sun": -self.gm["sun"] * r / np.linalg.norm(r) ** 3}
        for name, key in (("earth", "earth"), ("moon", "moon")):
            if key in self.bodies.bodies:
                body = self.bodies.position(key, t_s)
                delta = body - r
                terms[name] = self.gm[name] * (delta / np.linalg.norm(delta) ** 3 - body / np.linalg.norm(body) ** 3)
        planets = np.zeros(3)
        for body_id, mu in self.gm_planets.items():
            key = f"planet_{body_id}"
            if key in self.bodies.bodies:
                body = self.bodies.position(key, t_s)
                delta = body - r
                planets = planets + mu * (delta / np.linalg.norm(delta) ** 3 - body / np.linalg.norm(body) ** 3)
        terms["planets"] = planets
        distance = float(np.linalg.norm(r))
        pressure = self.solar_constant / SPEED_OF_LIGHT * (self.au_m / distance) ** 2
        terms["srp"] = pressure * self.cr_am.get(self.craft, 0.0) * r / distance
        return terms

    def _rhs(self, t_s: float, state: np.ndarray) -> np.ndarray:
        terms = self._acceleration_terms(t_s, state[:3])
        return np.concatenate((state[3:], sum(terms.values())))

    # ------------------------------------------------------------------ control
    def enable(self, craft: str | None = None) -> dict:
        craft = craft or self.d.focus
        if craft not in self.d.crafts:
            raise ValueError(f"forward dynamics needs a spacecraft focus; {craft!r} is not in {self.d.crafts}")
        if self.bodies is None:
            self._load_bodies()
        self.craft = craft
        self.reseed()
        self.enabled = True
        return self.status()

    def disable(self) -> dict:
        self.enabled = False
        self._release_craft()
        return self.status()

    def reseed(self) -> dict:
        r, v = self._horizons_state(self.craft, self.d.jd)
        assert self.bodies is not None
        self.t_s = self.bodies.seconds(self.d.jd)
        self.state = np.concatenate((r, v))
        self.seed_jd = float(self.d.jd)
        self.steps = 0
        self.substeps = 0
        self.residual_m = 0.0
        self.track = [r.copy()]
        self.last_track_t = self.t_s
        self.track_dirty = True
        self.track_width_m = 0.0
        self.terms = {k: float(np.linalg.norm(v_)) for k, v_ in self._acceleration_terms(self.t_s, r).items()}
        return self.status()

    def tick(self) -> None:
        """Integrate to the director's current epoch, then pose the craft and the track from the integrated state."""
        if not self.enabled or self.bodies is None:
            return
        target_t = self.bodies.seconds(self.d.jd)
        if target_t < self.t_s - 1e-6:
            # the clock ran backwards (reverse play, seek, reset): the physics is re-seeded from Horizons there
            self.reseed()
            target_t = self.t_s
        if target_t - self.t_s > 1e-6:
            t0 = time.perf_counter()
            solution = solve_ivp(self._rhs, (self.t_s, target_t), self.state, method="DOP853", rtol=self.rtol, atol=[self.atol_pos_m] * 3 + [self.atol_vel_m_s] * 3, max_step=self.max_step_s)
            self.cpu_ms = (time.perf_counter() - t0) * 1e3
            if not solution.success:
                self.last_error = f"DOP853: {solution.message}"
                self.enabled = False
                return
            self.state = solution.y[:, -1]
            self.t_s = target_t
            self.steps += 1
            self.substeps += int(len(solution.t) - 1)
            if self.t_s - self.last_track_t >= self.track_stride_s:
                self.track.append(self.state[:3].copy())
                self.last_track_t = self.t_s
                self.track_dirty = True
                if len(self.track) > self.track_max_points:
                    self.track = self.track[-self.track_max_points :]
        r_h, _ = self._horizons_state(self.craft, self.d.jd)
        self.residual_m = float(np.linalg.norm(self.state[:3] - r_h))
        self.terms = {k: float(np.linalg.norm(v)) for k, v in self._acceleration_terms(self.t_s, self.state[:3]).items()}
        self._pose_scene()

    # ------------------------------------------------------------------ scene
    def _rotating_axes(self, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Rotating Sun-Earth axes (columns x, y, z in ecliptic components) and Earth's heliocentric position at t."""
        assert self.bodies is not None
        earth = self.bodies.position("earth", t_s)
        if self.bodies.earth_velocity is not None:
            vel = np.asarray(self.bodies.earth_velocity(t_s), dtype=np.float64)
        else:
            vel = (self.bodies.position("earth", t_s + 1.0) - self.bodies.position("earth", t_s - 1.0)) / 2.0
        x = earth / np.linalg.norm(earth)
        z = np.cross(earth, vel)
        z = z / np.linalg.norm(z)
        y = np.cross(z, x)
        return np.column_stack((x, y, z)), earth

    def to_scene(self, r_helio: np.ndarray, t_s: float) -> np.ndarray:
        axes, earth = self._rotating_axes(t_s)
        return axes.T @ (r_helio - earth)

    def _pose_scene(self) -> None:
        stage = self.d._stage()
        if stage is None:
            return
        scene_pos = self.to_scene(self.state[:3], self.t_s)
        color = {"JWST": (1.0, 0.45, 0.75), "Roman": (0.95, 0.2, 0.2)}.get(self.craft, (0.9, 0.9, 0.9))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            marker_path = f"/World/Markers/{self.craft}Integrated"
            marker = stage.GetPrimAtPath(marker_path)
            if not marker:
                sphere = UsdGeom.Sphere.Define(stage, marker_path)
                sphere.CreateDisplayColorAttr([Gf.Vec3f(*[min(1.0, c * 1.2) for c in color])])
                prim = sphere.GetPrim()
                prim.CreateAttribute("demo:markerFor", Sdf.ValueTypeNames.String).Set(f"integrated {self.craft}")
                prim.CreateAttribute("demo:bodyRadiusM", Sdf.ValueTypeNames.Double).Set(1.0)
                prim.CreateAttribute("demo:screenRadiusPx", Sdf.ValueTypeNames.Double).Set(2.5)
                prim.CreateAttribute("demo:hideAboveBodyPx", Sdf.ValueTypeNames.Double).Set(1e9)
                marker = prim
            xf = UsdGeom.Xformable(marker)
            ops = xf.GetOrderedXformOps()
            op = ops[0] if ops else xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            op.Set(Gf.Vec3d(*[float(v) for v in scene_pos]))
            # the track curve is rewritten only when a point was appended or the wanted width moved by a fifth: a
            # points rewrite makes RTX rebuild the curve, and doing that every frame cost the session most of its fps
            # (35 to 5.5 fps measured 2026-09-17 at 6 h per second)
            width = float(self.d.truescale.pixel_scale(float(np.linalg.norm(np.asarray(self.d.truescale.last_camera.get("eye_m", [0, 0, 0])) - self.d.truescale.to_world(scene_pos)))) * 1.5) if self.d.truescale is not None and self.d.truescale.last_camera else 2.0e3
            width_moved = self.track_width_m <= 0.0 or not (0.8 < width / self.track_width_m < 1.25)
            if len(self.track) >= 2 and (self.track_dirty or width_moved):
                self.track_dirty = False
                self.track_width_m = width
                track_path = f"/World/Paths/{self.craft}Integrated"
                parent = stage.GetPrimAtPath(track_path)
                if not parent:
                    parent = UsdGeom.Xform.Define(stage, track_path).GetPrim()
                    parent.CreateAttribute("demo:owner", Sdf.ValueTypeNames.String).Set(self.craft)
                    parent.CreateAttribute("demo:screenWidthPx", Sdf.ValueTypeNames.Double).Set(1.5)
                    parent.CreateAttribute("demo:widthBaseM", Sdf.ValueTypeNames.Double).Set(2.0e3)
                    parent.CreateAttribute("demo:widthFactor", Sdf.ValueTypeNames.Double).Set(2.0)
                    parent.CreateAttribute("demo:widthCount", Sdf.ValueTypeNames.Int).Set(1)
                    curve = UsdGeom.BasisCurves.Define(stage, f"{track_path}/w00")
                    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
                    curve.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.95, 0.95)])
                curve = UsdGeom.BasisCurves(stage.GetPrimAtPath(f"{track_path}/w00"))
                # the track is drawn in the rotating frame at the current epoch, so every stored heliocentric point is re-expressed
                axes, earth = self._rotating_axes(self.t_s)
                pts = (np.asarray(self.track, dtype=np.float64) - earth) @ axes
                curve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
                curve.CreateCurveVertexCountsAttr([int(len(pts))])
                curve.CreateWidthsAttr([width] * len(pts))
                curve.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                curve.CreateExtentAttr([Gf.Vec3f(*[float(v) for v in lo]), Gf.Vec3f(*[float(v) for v in hi])])
            if self.drive_craft:
                craft = stage.GetPrimAtPath(f"/World/Spacecraft/{self.craft}")
                if craft:
                    # a session default outranks the authored time samples, so the craft follows the integration
                    craft.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[float(v) for v in scene_pos]))

    def _release_craft(self) -> None:
        stage = self.d._stage()
        if stage is None or not self.craft:
            return
        layer = stage.GetSessionLayer()
        for path in (f"/World/Spacecraft/{self.craft}", f"/World/Markers/{self.craft}Integrated", f"/World/Paths/{self.craft}Integrated"):
            spec = layer.GetPrimAtPath(path)
            if spec is None:
                continue
            if path.endswith(self.craft):
                # drop only the session translate; the authored Horizons samples take over again
                attr = spec.attributes.get("xformOp:translate")
                if attr is not None:
                    spec.RemoveProperty(attr)
            else:
                stage.RemovePrim(path)

    # ------------------------------------------------------------------ reporting
    def status(self) -> dict:
        return {"enabled": self.enabled, "craft": self.craft, "seed_epoch_tdb": self.d._tdb_string_from_jd(self.seed_jd) if self.seed_jd else None, "integrated_epoch_tdb": self.d._tdb_string_from_jd(self.bodies.jd[0] + self.t_s / SECONDS_PER_DAY) if self.bodies is not None else None, "elapsed_mission_days": (self.t_s - self.bodies.seconds(self.seed_jd)) / SECONDS_PER_DAY if self.bodies is not None and self.seed_jd else 0.0, "residual_km": self.residual_m / 1e3 if self.residual_m == self.residual_m else None, "terms_m_s2": self.terms, "steps": self.steps, "substeps": self.substeps, "max_step_s": self.max_step_s, "rtol": self.rtol, "cpu_ms_last": round(self.cpu_ms, 2), "track_points": len(self.track), "drive_craft": self.drive_craft, "heliocentric_position_m": self.state[:3].tolist(), "heliocentric_velocity_m_s": self.state[3:].tolist(), "last_error": self.last_error}

    def hud_text(self) -> str:
        if not self.enabled:
            return "forward dynamics off: positions are the Horizons replay" + (f" ({self.last_error})" if self.last_error else "")
        s = self.status()
        terms = " ".join(f"{k} {v:.2e}" for k, v in self.terms.items())
        return f"forward dynamics ON for {self.craft}: seeded {s['seed_epoch_tdb']}, integrated {s['elapsed_mission_days']:.2f} d in {self.substeps} DOP853 substeps (max {self.max_step_s:.0f} s)\nresidual against Horizons {s['residual_km']:.3f} km | last frame {self.cpu_ms:.1f} ms CPU\naccelerations m/s^2: {terms}"
