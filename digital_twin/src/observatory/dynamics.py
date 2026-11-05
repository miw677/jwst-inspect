"""Active n-body propagation with asynchronous snapshots and immutable checkpoints."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .common import atomic_json, knob, sha256
from .harmonics import EarthHarmonics
from .mission import MissionForces


def gravity(positions, mu):
    delta = positions[None, :, :] - positions[:, None, :]
    radius = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(radius, np.inf)
    if np.any(radius == 0):
        raise ValueError("coincident gravitational centers")
    return np.sum(delta * (mu[None, :] / radius**3)[:, :, None], axis=1)


def shadow_fraction(position, sun, occulter, sun_radius, occulter_radius):
    s, b = sun - position, occulter - position
    ds, db = np.linalg.norm(s), np.linalg.norm(b)
    if db >= ds or db <= occulter_radius:
        return 0.0 if db <= occulter_radius else 1.0
    a, c = np.arcsin(min(1, sun_radius / ds)), np.arcsin(min(1, occulter_radius / db))
    d = np.arccos(np.clip(np.dot(s, b) / (ds * db), -1, 1))
    if d >= a + c:
        return 1.0
    if d <= abs(a - c):
        return max(0.0, 1 - (c / a) ** 2) if a > c else 0.0
    x = (d * d + a * a - c * c) / (2 * d * a)
    y = (d * d + c * c - a * a) / (2 * d * c)
    overlap = (
        a * a * np.arccos(np.clip(x, -1, 1))
        + c * c * np.arccos(np.clip(y, -1, 1))
        - 0.5 * np.sqrt(max(0, (-d + a + c) * (d + a - c) * (d - a + c) * (d + a + c)))
    )
    return 1 - overlap / (np.pi * a * a)


class Propagator:
    def __init__(self, reference, root, activity, load_maneuvers=True):
        self.ref, self.root, self.activity = reference, Path(root), activity
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observatory-physics")
        self.future = None
        self.lock = threading.RLock()
        self.checkpoints = {}
        self.generation = 0
        self.mode = "dynamics"
        self.burns = []
        self.cancel_path = None
        self.last_cancel_check = 0.0
        self.earth_harmonics = EarthHarmonics(root)
        self.mission = MissionForces(reference, root, load_maneuvers)
        self.primary_model = reference.config.get("primary_dynamics", "ephemeris")
        if self.primary_model not in ("ephemeris", "newtonian"):
            raise ValueError("primary_dynamics must be ephemeris or newtonian")
        self.primary_indices = np.flatnonzero(reference.mu > 0)
        # controlled spacecraft: while an official ephemeris covers the epoch it is the flown truth, stationkeeping and insertion burns included, none of which this
        # force model has a source for; a free ballistic coast from a libration orbit leaves it within weeks, so the vehicle follows its reference while covered
        self.craft_indices = np.array([reference.indices[name] for name in reference.crafts], dtype=int)
        self.spacecraft_follow_reference = bool(knob("OBS_SPACECRAFT_FOLLOW_REFERENCE", 1))
        self.coast_started = {}
        self.branch = ""
        self.max_step = knob("OBS_INTEGRATOR_MAX_STEP_S", 1800.0)
        self.rtol = knob("OBS_INTEGRATOR_RTOL", 1e-11)
        self.atol = np.tile([knob("OBS_POSITION_ATOL_M", 0.001)] * 3 + [knob("OBS_VELOCITY_ATOL_M_S", 1e-9)] * 3, len(reference.names))

    def seed(self, et):
        if self.future and not self.future.done():
            raise RuntimeError("wait for the current propagation before reseeding")
        states, active = self.ref.states(et)
        signature = {
            "seed_et": et,
            "source_config": self.ref.config,
            "rtol": self.rtol,
            "atol": self.atol.tolist(),
            "max_step": self.max_step,
            "burns": self.burns,
            "solver_sha256": sha256(__file__),
            "reference_sha256": sha256(Path(__file__).with_name("ephemeris.py")),
            "harmonics_sha256": sha256(Path(__file__).with_name("harmonics.py")),
            "earth_gravity_degree": self.earth_harmonics.degree,
            "earth_gravity_source": self.earth_harmonics.metadata,
            # attempt inputs key by their relative path so a relocated attempt keeps its signature; a shared raw dataset keys by its fixed path
            "input_hashes": {
                str(p.relative_to(self.root) if p.is_relative_to(self.root) else p): sha256(p)
                for p in [
                    *self.ref.kernel_paths,
                    *[p for folder in ("predecessor", "horizons") for p in sorted((self.root / "inputs" / folder).iterdir()) if p.is_file()],
                ]
            },
        }
        signature["mission_forces"] = self.mission.signature()
        import platform

        import scipy
        import spiceypy

        signature["runtime"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "spiceypy": spiceypy.__version__}
        self.branch = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        atomic_json(self.root / "checkpoints" / self.branch / "identity.json", signature)
        self.generation += 1
        self.seed_et = et
        self.checkpoints = {et: (states, active)}
        self._save(et, states, active)
        for path in sorted((self.root / "checkpoints" / self.branch).glob("*.json")):
            if path.name == "identity.json":
                continue
            saved = json.loads(path.read_text())
            if saved["branch"] == self.branch:
                self.checkpoints[saved["et"]] = (np.asarray(saved["states"]), np.asarray(saved["active"], dtype=bool))
        self.activity.emit("physics.branch", branch=self.branch, seed_et=et, checkpoints=len(self.checkpoints), mode=self.mode)
        return self.snapshot(et, states, active, 0, 0)

    def _save(self, et, states, active):
        out = self.root / "checkpoints" / self.branch
        out.mkdir(parents=True, exist_ok=True)
        name = out / f"{et:.6f}.json"
        if not name.exists():
            atomic_json(
                name, {"et": et, "states": states.tolist(), "active": active.tolist(), "branch": self.branch, "frame": "ECLIPJ2000 SSB", "units": "m,m/s"}
            )

    def acceleration(self, positions, active, et=None):
        mu = (self.ref.mu if self.primary_model == "ephemeris" else self.ref.body_mu).copy()
        mu[~active] = 0
        safe = positions.copy()
        for i in np.flatnonzero(~active):
            safe[i] = [float(i + 1) * 1e20, 0, 0]
        sources = safe.copy()
        if self.primary_model == "ephemeris" and et is not None:
            sources = self.ref.gravity_centers(et, np.c_[safe, np.zeros_like(safe)])
        delta = sources[None, :, :] - safe[:, None, :]
        radius = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(radius, np.inf)
        if np.any(radius == 0):
            raise ValueError("coincident gravitational centers")
        accelerations = np.sum(delta * (mu[None, :] / radius**3)[:, :, None], axis=1)
        config = self.ref.config
        sun_index = self.ref.indices["Sun"]
        sun = positions[sun_index]
        constants = config["physical_constants"]
        earth_index = self.ref.indices["Earth"]
        earth_rotation = self.ref.body_orientation("Earth", et) if et is not None else None
        for name, param in config["srp"].items():
            i = self.ref.indices[name]
            if not active[i]:
                continue
            r = positions[i] - sun
            distance = np.linalg.norm(r)
            illumination = 1.0
            for occ in ["Earth", "Moon"]:
                j = self.ref.indices[occ]
                illumination = min(illumination, shadow_fraction(positions[i], sun, positions[j], self.ref.radii[sun_index, 0], max(self.ref.radii[j])))
            pressure = constants["solar_irradiance_w_m2"] / constants["speed_of_light_m_s"] * (constants["au_m"] / distance) ** 2
            coefficient = self.mission.srp_coefficient(name, et, param["cr_area_over_mass_m2_kg"]) if et is not None else param["cr_area_over_mass_m2_kg"]
            accelerations[i] += illumination * pressure * coefficient * r / distance
            if et is not None:
                accelerations[i] += self.mission.thrust_acceleration(name, et)
            if earth_rotation is not None:
                local = earth_rotation.T @ (positions[i] - positions[earth_index])
                accelerations[i] += earth_rotation @ self.earth_harmonics.acceleration(local)
        accelerations[~active] = 0
        return accelerations

    def rhs(self, t, y, active):
        now = time.perf_counter()
        if self.cancel_path is not None and now - self.last_cancel_check >= knob("OBS_PHYSICS_CANCEL_POLL_S", 0.5):
            self.last_cancel_check = now
            if self.cancel_path.exists():
                raise CancelledError("orbital propagation cancelled by its owning session")
        state = y.reshape(-1, 6).copy()
        if self.primary_model == "ephemeris":
            reference, _ = self.ref.states(t)
            state[self.primary_indices] = reference[self.primary_indices]
        derivative = np.c_[state[:, 3:], self.acceleration(state[:, :3], active, t)]
        derivative[~active] = 0
        if self.primary_model == "ephemeris":
            derivative[self.primary_indices] = 0
        return derivative.ravel()

    def hold_spacecraft(self, state, active, known, reference, et):
        """Pin every active spacecraft to its official ephemeris while it is covered; past coverage the vehicle coasts uncontrolled and that coast is named from its first epoch."""
        if not self.spacecraft_follow_reference:
            return
        for i in self.craft_indices:
            if not active[i]:
                continue
            name = self.ref.names[i]
            if known[i]:
                state[i] = reference[i]
                self.coast_started.pop(name, None)
            elif name not in self.coast_started:
                self.coast_started[name] = float(et)
                self.activity.emit(
                    "physics.uncontrolled_coast",
                    body=name,
                    et=float(et),
                    reason="official ephemeris coverage ended; no stationkeeping source exists past it, so the vehicle coasts ballistically from its last covered state",
                )

    def spacecraft_control(self, active, known):
        """Per spacecraft: official_ephemeris while covered, uncontrolled_coast with its start epoch after coverage, inactive before its first state."""
        record = {}
        for i in self.craft_indices:
            name = self.ref.names[i]
            if not active[i]:
                record[name] = {"control": "inactive"}
            elif known[i] and self.spacecraft_follow_reference:
                record[name] = {"control": "official_ephemeris"}
            elif name in self.coast_started:
                record[name] = {"control": "uncontrolled_coast", "since_et": self.coast_started[name]}
            else:
                record[name] = {"control": "ballistic"}
        return record

    def snapshot(self, et, state, active, elapsed, evaluations):
        expected, known = self.ref.states(et)
        residual = {name: float(np.linalg.norm(state[i, :3] - expected[i, :3])) for i, name in enumerate(self.ref.names) if active[i] and known[i]}
        return {
            "spacecraft_control": self.spacecraft_control(active, known),
            "et": et,
            "states": state,
            "active": active,
            "orientations": self.ref.orientations(et, state),
            "clock": self.ref.clock(et),
            "mode": self.mode,
            "branch": self.branch,
            "elapsed_s": elapsed,
            "evaluations": evaluations,
            "reference_residual_m": residual,
            "primary_model": self.primary_model,
            "mission_events": self.mission.events(et),
            "gravity_convention": self.ref.config.get("gravity_convention")
            if self.primary_model == "ephemeris"
            else "physical planet point masses; unresolved planetary satellites excluded; Earth and Moon resolved",
            "mission_model": f"planetary point masses, Earth EGM96 {self.earth_harmonics.degree}/{self.earth_harmonics.degree}, estimated deployment SRP, {len(self.mission.burns)} reconstructed finite burns; trajectory acceptance is reported separately",
        }

    def request(self, et):
        if self.future and not self.future.done():
            return False
        self.future = self.pool.submit(self.propagate, float(et))
        return True

    def propagate(self, et):
        started = time.perf_counter()
        if self.mode == "reference":
            state, active = self.ref.states(et)
            return self.snapshot(et, state, active, time.perf_counter() - started, 0)
        earlier = [t for t in self.checkpoints if t <= et]
        if not earlier:
            raise ValueError("requested time precedes this dynamics branch; explicitly reseed at an earlier epoch or use reference mode")
        t = max(earlier)
        state, active = (v.copy() for v in self.checkpoints[t])
        evaluations = 0
        events = sorted(
            {
                et,
                *[float(d["et"][0]) for d in self.ref.crafts.values() if t < d["et"][0] <= et],
                *[float(b["et"]) for b in self.burns if t < b["et"] <= et],
                *self.mission.boundaries(t, et),
            }
        )
        stride = knob("OBS_CHECKPOINT_INTERVAL_S", 86400.0)
        for end in events:
            while t < end:
                target = min(end, t + stride)
                left_limit = np.nextafter(target, -np.inf)
                sol = solve_ivp(
                    lambda ts, y: self.rhs(min(ts, left_limit), y, active),
                    (t, target),
                    state.ravel(),
                    method="DOP853",
                    rtol=self.rtol,
                    atol=self.atol,
                    max_step=self.max_step,
                )
                if not sol.success:
                    raise RuntimeError(sol.message)
                state = sol.y[:, -1].reshape(-1, 6)
                reference, known = self.ref.states(target)
                if self.primary_model == "ephemeris":
                    state[self.primary_indices] = reference[self.primary_indices]
                self.hold_spacecraft(state, active, known, reference, target)
                evaluations += sol.nfev
                t = target
                if t < end:
                    self.checkpoints[t] = (state.copy(), active.copy())
                    self._save(t, state, active)
                self.activity.emit("physics.progress", branch=self.branch, et=t, target_et=et, evaluations=evaluations, elapsed_s=time.perf_counter() - started)
            reference, known = self.ref.states(end)
            for i in np.flatnonzero(known & ~active):
                state[i] = reference[i]
                active[i] = True
                self.activity.emit(
                    "physics.reference_initialization",
                    body=self.ref.names[i],
                    et=end,
                    reason="first available spacecraft state; this event is not an ascent reconstruction",
                )
            for burn in self.burns:
                if burn["et"] == end:
                    state[self.ref.indices[burn["body"]], 3:] += burn["delta_v_m_s"]
            self.checkpoints[end] = (state.copy(), active.copy())
            self._save(end, state, active)
        return self.snapshot(et, state, active, time.perf_counter() - started, evaluations)

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
