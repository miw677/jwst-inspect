"""Finite-burn rendezvous legs for the VERITAS mission: one force model, burn and coast sequencing, Newton targeting, and an independent replay."""

import hashlib
import json
import os
import time
from itertools import product
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .common import atomic_json, knob, sha256, utc
from .dynamics import shadow_fraction
from .harmonics import EarthHarmonics

SCHEMA = "observatory-mission-leg-v1"
STANDARD_GRAVITY_M_S2 = 9.80665


def numerics():
    """Every integrator control the legs use, read once so a record can cite them."""
    values = {
        "sample_s": knob("OBS_LEG_SAMPLE_S", 600.0),
        "rtol": knob("OBS_LEG_RTOL", 1e-12),
        "position_atol_m": knob("OBS_LEG_POSITION_ATOL_M", 1e-4),
        "velocity_atol_m_s": knob("OBS_LEG_VELOCITY_ATOL_M_S", 1e-10),
        "mass_atol_kg": knob("OBS_LEG_MASS_ATOL_KG", 1e-9),
        "max_step_s": knob("OBS_LEG_MAX_STEP_S", 3600.0),
        "harmonics_radius_m": knob("OBS_LEG_HARMONICS_RADIUS_M", 2.0e8),
        "heartbeat_s": knob("OBS_LEG_HEARTBEAT_S", 30.0),
    }
    if any(not np.isfinite(value) or value <= 0 for value in values.values()):
        raise ValueError("leg numerical controls must be positive and finite")
    return values


class LegDynamics:
    """Barycentric ECLIPJ2000 translation dynamics: every pinned gravitating body, Earth harmonics near Earth, cannonball radiation pressure with Earth and Moon shadows, and the engine."""

    def __init__(self, reference, root, vehicle):
        self.reference = reference
        self.vehicle = vehicle
        self.sources = np.flatnonzero(reference.mu > 0)
        self.sun = reference.indices["Sun"]
        self.earth = reference.indices["Earth"]
        self.moon = reference.indices["Moon"]
        self.harmonics = EarthHarmonics(root)
        self.controls = numerics()
        constants = reference.config["physical_constants"]
        self.pressure_1au = constants["solar_irradiance_w_m2"] / constants["speed_of_light_m_s"]
        self.au = constants["au_m"]
        self.area = float(vehicle["srp_area_m2"])
        self.reflectivity = float(vehicle["srp_reflectivity"])
        self.evaluations = 0

    def acceleration(self, et, position, mass, thrust_vector):
        self.evaluations += 1
        ref = self.reference
        states, _ = ref.states(et)
        centers = ref.gravity_centers(et, states)[self.sources]
        difference = centers - position[None, :]
        distance = np.linalg.norm(difference, axis=1)
        if np.any(distance <= np.max(ref.radii[self.sources], axis=1)):
            raise ValueError("leg trajectory intersected a modeled body")
        gravity = np.sum(difference * (ref.mu[self.sources] / distance**3)[:, None], axis=0)
        earth_relative = position - states[self.earth, :3]
        if np.linalg.norm(earth_relative) < self.controls["harmonics_radius_m"]:
            rotation = ref.body_orientation("Earth", et)
            gravity = gravity + rotation @ self.harmonics.acceleration(rotation.T @ earth_relative)
        radial = position - states[self.sun, :3]
        radius = np.linalg.norm(radial)
        illumination = min(
            shadow_fraction(position, states[self.sun, :3], states[occulter, :3], ref.radii[self.sun, 0], max(ref.radii[occulter]))
            for occulter in (self.earth, self.moon)
        )
        srp = illumination * self.pressure_1au * (self.au / radius) ** 2 * self.reflectivity * self.area / mass * radial / radius
        return gravity + srp + thrust_vector / mass

    def body_state(self, name, et):
        states, active = self.reference.states(et)
        index = self.reference.indices[name]
        if not active[index]:
            raise ValueError(f"{name} has no pinned state at et={et}")
        return states[index].copy()


def burn_thrust(burn, et):
    """Constant inertial thrust while the burn is active, zero otherwise."""
    if burn["start_et"] <= et < burn["start_et"] + burn["duration_s"]:
        return float(burn["thrust_n"]) * np.asarray(burn["direction"], dtype=float)
    return np.zeros(3)


def propagate(dynamics, start_et, state, mass, burns, end_et, method="DOP853", refinement=1.0, heartbeat=None):
    """Integrate between every burn edge so the engine switches land on step boundaries; returns sampled epochs, seven-states and the evaluation count."""
    controls = dynamics.controls
    edges = {float(start_et), float(end_et)}
    for burn in burns:
        for edge in (burn["start_et"], burn["start_et"] + burn["duration_s"]):
            if start_et < edge < end_et:
                edges.add(float(edge))
    edges = sorted(edges)
    current = np.r_[np.asarray(state, dtype=float), float(mass)]
    epochs = [float(start_et)]
    samples = [current.copy()]
    atol = np.r_[[controls["position_atol_m"] * refinement] * 3, [controls["velocity_atol_m_s"] * refinement] * 3, controls["mass_atol_kg"] * refinement]
    began = time.perf_counter()
    last = began
    evaluations = 0
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        active = [burn for burn in burns if burn["start_et"] < right and burn["start_et"] + burn["duration_s"] > left]
        flow = sum(float(burn["thrust_n"]) / (float(burn["specific_impulse_s"]) * STANDARD_GRAVITY_M_S2) for burn in active)
        thrust = sum((float(burn["thrust_n"]) * np.asarray(burn["direction"], dtype=float) for burn in active), np.zeros(3))

        def rhs(t, y):
            nonlocal last
            if y[6] <= dynamics.vehicle["dry_mass_kg"]:
                raise ValueError("leg propellant exhausted")
            now = time.perf_counter()
            if heartbeat is not None and now - last >= controls["heartbeat_s"]:
                heartbeat(t, right - start_et, now - began)
                last = now
            return np.r_[y[3:6], dynamics.acceleration(t, y[:3], y[6], thrust), -flow]

        grid = np.arange(left, right, controls["sample_s"])[1:]
        t_eval = np.r_[grid, right]
        solution = solve_ivp(
            rhs, (left, right), current, method=method, rtol=controls["rtol"] * refinement, atol=atol, max_step=controls["max_step_s"], t_eval=t_eval
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        evaluations += solution.nfev
        epochs.extend(solution.t.tolist())
        samples.extend(solution.y.T)
        current = solution.y[:, -1].copy()
    return np.array(epochs), np.array(samples), evaluations


def station_state(dynamics, target, et, clearance_m):
    """The rendezvous station: the target body's barycentric state displaced sunward by the clearance, moving with the body."""
    body = dynamics.body_state(target, et)
    sun = dynamics.body_state("Sun", et)
    outward = sun[:3] - body[:3]
    outward /= np.linalg.norm(outward)
    return np.r_[body[:3] + outward * clearance_m, body[3:]]


def capture_orbit(reference, arrival):
    """The declared Earth capture orbit of a leg: perigee and apogee radii from the declared altitudes, the perigee speed, and Earth's GM."""
    earth = reference.indices["Earth"]
    mu = float(reference.mu[earth])
    equatorial = float(np.max(reference.radii[earth]))
    perigee = equatorial + float(arrival["perigee_altitude_m"])
    apogee = equatorial + float(arrival["apogee_altitude_m"])
    if not 0 < perigee < apogee:
        raise ValueError("the capture orbit needs a positive perigee below its apogee")
    semi_major = 0.5 * (perigee + apogee)
    return {"mu_m3_s2": mu, "perigee_radius_m": perigee, "apogee_radius_m": apogee, "semi_major_axis_m": semi_major, "perigee_speed_m_s": float(np.sqrt(mu * (2.0 / perigee - 1.0 / semi_major)))}


def capture_station(dynamics, arrival, et):
    """The Earth capture station: the declared perigee point in the declared orbit plane, moving at the capture orbit's perigee speed along the declared sense, added to Earth's barycentric state."""
    orbit = capture_orbit(dynamics.reference, arrival)
    earth = dynamics.body_state("Earth", et)
    direction = np.asarray(arrival["perigee_direction"], dtype=float)
    normal = np.asarray(arrival["orbit_normal"], dtype=float)
    direction /= np.linalg.norm(direction)
    normal /= np.linalg.norm(normal)
    tangent = np.cross(normal, direction)
    tangent /= np.linalg.norm(tangent)
    return np.r_[earth[:3] + direction * orbit["perigee_radius_m"], earth[3:] + tangent * orbit["perigee_speed_m_s"]]


def capture_target_state(dynamics, arrival, et, mass):
    """The capture station carried from the perigee to the leg's arrival epoch along the captured orbit in the full model, so the capture burn can be centred on the perigee and the leg still ends after it."""
    perigee_et = float(arrival.get("perigee_et", et))
    station = capture_station(dynamics, arrival, perigee_et)
    if et <= perigee_et + 1e-9:
        return station
    _, samples, _ = propagate(dynamics, perigee_et, station, mass, [], float(et))
    return samples[-1, :6]


def target_residual(dynamics, leg, state, mass=None):
    """What the leg must null at its arrival epoch: the full state gap to a rendezvous station or to the Earth capture station carried past the perigee."""
    arrival = leg["arrival"]
    et = float(arrival["tdb_et_s"])
    if arrival.get("kind", "station") == "station":
        return np.asarray(state, dtype=float)[:6] - station_state(dynamics, arrival["target"], et, float(arrival["clearance_m"]))
    if arrival["kind"] == "earth_capture":
        return np.asarray(state, dtype=float)[:6] - capture_target_state(dynamics, arrival, et, float(leg["start"]["mass_kg"]) if mass is None else float(mass))
    raise ValueError(f"unknown leg arrival kind {arrival['kind']}")


def arrival_target(dynamics, leg):
    """The arrival description a record keeps: the station state for a rendezvous, the capture orbit, its perigee station and the carried arrival station for an Earth return."""
    arrival = leg["arrival"]
    et = float(arrival["tdb_et_s"])
    if arrival.get("kind", "station") == "station":
        return {"station_state_ssb_eclipj2000_m_m_s": station_state(dynamics, arrival["target"], et, float(arrival["clearance_m"])).tolist()}
    return {
        "capture_orbit": capture_orbit(dynamics.reference, arrival),
        "perigee_station_state_ssb_eclipj2000_m_m_s": capture_station(dynamics, arrival, float(arrival.get("perigee_et", et))).tolist(),
        "station_state_ssb_eclipj2000_m_m_s": capture_target_state(dynamics, arrival, et, float(leg["start"]["mass_kg"])).tolist(),
    }


def _stumpff(z):
    if z > 1e-8:
        root = np.sqrt(z)
        return (1 - np.cos(root)) / z, (root - np.sin(root)) / root**3
    if z < -1e-8:
        root = np.sqrt(-z)
        return (np.cosh(root) - 1) / -z, (np.sinh(root) - root) / root**3
    return 0.5, 1 / 6


def lambert_velocities(r1, r2, tof_s, mu, prograde=True):
    """Two-body Lambert (universal variables, single revolution): the departure and arrival velocities that join r1 to r2 in tof_s; prograde means counter-clockwise about +Z of the frame."""
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
    cos_theta = float(np.clip(np.dot(r1, r2) / (n1 * n2), -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if (np.cross(r1, r2)[2] < 0) == prograde:
        theta = 2 * np.pi - theta
    a = np.sin(theta) * np.sqrt(n1 * n2 / (1 - np.cos(theta)))
    if abs(a) < 1e-9:
        raise ValueError("Lambert geometry is degenerate: the two positions are collinear")

    def y(z):
        c, s = _stumpff(z)
        if c <= 0:
            return -np.inf
        return n1 + n2 + a * (z * s - 1) / np.sqrt(c)

    def residual(z):
        c, s = _stumpff(z)
        yz = y(z)
        if not np.isfinite(yz) or yz < 0 or c <= 0:
            return -np.inf
        return (yz / c) ** 1.5 * s + a * np.sqrt(yz) - np.sqrt(mu) * tof_s

    # F is monotonic in z on the elliptic-hyperbolic bracket; bisect from a hyperbolic lower bound to the single-revolution ceiling
    lo, hi = -4 * np.pi, 4 * np.pi**2
    while residual(lo) > 0:
        lo *= 2
        if lo < -1e6:
            raise ValueError("Lambert bracket failed on the hyperbolic side")
    while not np.isfinite(residual(hi)) or residual(hi) < 0:
        hi = 0.5 * (lo + hi) if not np.isfinite(residual(hi)) else hi * 1.5
        if hi > 1e4:
            raise ValueError("Lambert bracket failed on the elliptic side")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = residual(mid)
        if not np.isfinite(value) or value < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, abs(hi)):
            break
    z = 0.5 * (lo + hi)
    yz = y(z)
    f = 1 - yz / n1
    g = a * np.sqrt(yz / mu)
    gdot = 1 - yz / n2
    v1 = (r2 - f * r1) / g
    v2 = (gdot * r2 - r1) / g
    return v1, v2


def osculating_perigee(mu, relative):
    """The perigee of the Earth-centered two-body orbit through an Earth-relative state: radius, time to perigee, perigee direction, orbit normal and perigee speed. Near Earth the Sun's tide is negligible over the minutes involved, so this locates the true perigee between coarse samples."""
    position = np.asarray(relative[:3], dtype=float)
    velocity = np.asarray(relative[3:], dtype=float)
    radius = float(np.linalg.norm(position))
    h = np.cross(position, velocity)
    eccentricity_vector = np.cross(velocity, h) / mu - position / radius
    e = float(np.linalg.norm(eccentricity_vector))
    if e < 1e-12:
        raise ValueError("a circular osculating orbit has no perigee direction")
    direction = eccentricity_vector / e
    normal = h / np.linalg.norm(h)
    semi_latus = float(np.dot(h, h)) / mu
    perigee_radius = semi_latus / (1 + e)
    cos_nu = float(np.clip(np.dot(direction, position) / radius, -1.0, 1.0))
    nu = float(np.arccos(cos_nu))
    if np.dot(position, velocity) < 0:
        nu = 2 * np.pi - nu
    if e < 1:
        # signed time to the nearest perigee: negative when the state is already outbound from it
        a = semi_latus / (1 - e**2)
        eccentric = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
        eccentric = (eccentric + np.pi) % (2 * np.pi) - np.pi
        mean = eccentric - e * np.sin(eccentric)
        time_to_perigee = -mean * np.sqrt(a**3 / mu)
    else:
        a = semi_latus / (e**2 - 1)
        hyperbolic = 2 * np.arctanh(np.sqrt((e - 1) / (e + 1)) * np.tan(nu / 2))
        mean = e * np.sinh(hyperbolic) - hyperbolic
        time_to_perigee = -mean * np.sqrt(a**3 / mu)
    return {
        "radius_m": float(perigee_radius),
        "time_to_perigee_s": float(time_to_perigee),
        "direction": direction.tolist(),
        "normal": normal.tolist(),
        "speed_m_s": float(np.linalg.norm(h) / perigee_radius),
        "eccentricity": e,
    }


def return_survey(dynamics, start_et, start_state, mass, arrival, window_s, burn_et=None, engine=None):
    """Coast candidate departure burns from the station through the return window in the full model and keep the one whose closest approach to Earth lands nearest the declared capture perigee; the perigee direction, orbit plane and arrival epoch of the return leg come from that ballistic pass, so the Newton starts near the answer. The fall from the L2 region is a three-body motion, which is why a two-body arc cannot seed it. Each candidate impulse sits at the centroid of the finite burn it stands for, which starts at burn_et, exactly as the impulsive pass places it."""
    orbit = capture_orbit(dynamics.reference, arrival)
    refinement = knob("OBS_LEG_SURVEY_REFINEMENT", 100.0)
    origin_et = float(start_et)
    origin_state = np.asarray(start_state, dtype=float).copy()
    burn_et = origin_et if burn_et is None else float(burn_et)
    if engine is not None:
        exhaust = float(engine["specific_impulse_s"]) * STANDARD_GRAVITY_M_S2
        flow = float(engine["thrust_n"]) / exhaust

    def impulse_epoch(delta_v):
        if engine is None:
            return burn_et
        speed = float(np.linalg.norm(delta_v))
        return burn_et + 0.5 * float(mass) * (1.0 - np.exp(-speed / exhaust)) / flow

    def coast_and_kick(delta_v):
        epoch = impulse_epoch(delta_v)
        state = origin_state.copy()
        if epoch > origin_et:
            _, samples, _ = propagate(dynamics, origin_et, origin_state, mass, [], epoch, refinement=refinement)
            state = samples[-1, :6].copy()
        state[3:] += delta_v
        return epoch, state

    # the burn geometry is read at the burn epoch itself
    _, samples, _ = propagate(dynamics, origin_et, origin_state, mass, [], burn_et, refinement=refinement) if burn_et > origin_et else (None, origin_state[None, :], None)
    start_et = burn_et
    earth = dynamics.body_state("Earth", float(start_et))
    relative = np.asarray(samples[-1, :6], dtype=float) - earth
    inward = -relative[:3] / np.linalg.norm(relative[:3])
    tangential = relative[3:] - np.dot(relative[3:], inward) * inward
    tangential /= np.linalg.norm(tangential)
    magnitudes = [float(value) for value in str(knob("OBS_LEG_RETURN_SURVEY_MAGNITUDES_M_S", "0,50,100,200,300")).split(",")]
    angles = int(knob("OBS_LEG_RETURN_SURVEY_ANGLES", 8))
    candidates = [-relative[3:]]
    for magnitude in magnitudes:
        if magnitude <= 0:
            continue
        for k in range(angles):
            phi = 2 * np.pi * k / angles
            candidates.append(-relative[3:] + magnitude * (np.cos(phi) * inward + np.sin(phi) * tangential))
    best = None
    end_et = float(start_et) + float(window_s)
    for index, delta_v in enumerate(candidates):
        epoch, state = coast_and_kick(delta_v)
        try:
            epochs, samples, _ = propagate(dynamics, epoch, state, mass, [], end_et, refinement=refinement)
        except ValueError as exc:
            # a coast that hits Earth is the branch we are looking for, only too deep; keep its cost signal and move on
            print(f"Return survey candidate {index} rejected: {exc}", flush=True)
            continue
        earth_states = np.array([dynamics.body_state("Earth", float(et)) for et in epochs])
        radii = np.linalg.norm(samples[:, :3] - earth_states[:, :3], axis=1)
        closest = int(np.argmin(radii))
        if closest in (0, len(radii) - 1):
            continue
        sampled = float(radii[closest])
        # inside Earth's near field the osculating perigee is a better figure than the nearest coarse sample
        if sampled < knob("OBS_LEG_RETURN_OSCULATING_RADIUS_M", 1.0e8):
            sampled = osculating_perigee(orbit["mu_m3_s2"], samples[closest, :6] - earth_states[closest])["radius_m"]
        miss = abs(sampled - orbit["perigee_radius_m"])
        if best is None or miss < best["miss_m"]:
            arriving = samples[closest, :6] - earth_states[closest]
            normal = np.cross(arriving[:3], arriving[3:])
            best = {
                "candidate": index,
                "departure_m_s": delta_v.tolist(),
                "departure_cost_m_s": float(np.linalg.norm(delta_v)),
                "closest_approach_radius_m": float(radii[closest]),
                "closest_approach_et": float(epochs[closest]),
                "miss_m": miss,
                "perigee_direction": (arriving[:3] / np.linalg.norm(arriving[:3])).tolist(),
                "orbit_normal": (normal / np.linalg.norm(normal)).tolist(),
                "arrival_speed_m_s": float(np.linalg.norm(arriving[3:])),
                "earth_relative_departure_m_m_s": relative.tolist(),
            }
        print(
            f"Return survey candidate {index}/{len(candidates)} delta_v_m_s={np.linalg.norm(delta_v):.1f} closest_approach_km={sampled / 1e3:.0f} at {dynamics.reference.clock(float(epochs[closest]))['utc']} best_miss_km={best['miss_m'] / 1e3 if best else float('nan'):.0f}",
            flush=True,
        )
    if best is None:
        raise ValueError("no surveyed departure burn brings the coast to a closest approach inside the return window")
    best["grid"] = {"magnitudes_m_s": magnitudes, "angles": angles, "window_s": float(window_s)}
    # refine the burn magnitude along the best direction until the closest approach sits on the declared perigee radius: the capture seed is only meaningful there
    added = np.asarray(best["departure_m_s"]) + relative[3:]
    magnitude = float(np.linalg.norm(added))
    unit = added / magnitude if magnitude > 0 else inward
    def closest_approach(m):
        epoch, state = coast_and_kick(-relative[3:] + m * unit)
        try:
            epochs, samples, _ = propagate(dynamics, epoch, state, mass, [], end_et, refinement=refinement)
        except ValueError:
            return -orbit["perigee_radius_m"], None
        earth_states = np.array([dynamics.body_state("Earth", float(et)) for et in epochs])
        radii = np.linalg.norm(samples[:, :3] - earth_states[:, :3], axis=1)
        closest = int(np.argmin(radii))
        # the sample grid is coarse against a 10 km/s perigee pass; the osculating two-body orbit through the nearest sample locates the perigee itself
        perigee = osculating_perigee(orbit["mu_m3_s2"], samples[closest, :6] - earth_states[closest])
        return perigee["radius_m"] - orbit["perigee_radius_m"], (float(epochs[closest]) + perigee["time_to_perigee_s"], perigee)
    tolerance = float(knob("OBS_LEG_RETURN_SURVEY_TOL_M", 2000.0))
    lower = upper = None
    f0, pass0 = closest_approach(magnitude)
    step = float(knob("OBS_LEG_RETURN_SURVEY_STEP_M_S", 25.0))
    probes = [(magnitude, f0, pass0)]
    for attempt in range(int(knob("OBS_LEG_RETURN_SURVEY_BRACKET_STEPS", 12))):
        m = magnitude + step * (attempt + 1) * (1 if f0 > 0 else -1)
        f, passage = closest_approach(m)
        probes.append((m, f, passage))
        print(f"Return survey bracket magnitude_m_s={m:.1f} closest_approach_km={(f + orbit['perigee_radius_m']) / 1e3:.0f}", flush=True)
        if np.sign(f) != np.sign(f0):
            lower, upper = sorted(((magnitude + step * attempt * (1 if f0 > 0 else -1), None), (m, f)), key=lambda pair: pair[0])
            break
    if lower is None:
        raise ValueError("the return survey could not bracket the declared perigee radius along the best departure direction")
    values = {m: (f, passage) for m, f, passage in probes}
    a, b = lower[0], upper[0]
    fa = values[a][0] if a in values else closest_approach(a)[0]
    fb = values[b][0] if b in values else closest_approach(b)[0]
    chosen = None
    for _ in range(int(knob("OBS_LEG_RETURN_SURVEY_BISECTIONS", 40))):
        m = 0.5 * (a + b)
        f, passage = closest_approach(m)
        print(f"Return survey bisection magnitude_m_s={m:.3f} closest_approach_km={(f + orbit['perigee_radius_m']) / 1e3:.1f}", flush=True)
        if passage is not None and abs(f) <= tolerance:
            chosen = (m, passage)
            break
        if np.sign(f) == np.sign(fa):
            a, fa = m, f
        else:
            b, fb = m, f
    if chosen is None:
        raise ValueError(f"the return survey did not reach the perigee radius within {tolerance} m")
    m, (perigee_et, perigee) = chosen
    tangent = np.cross(np.asarray(perigee["normal"]), np.asarray(perigee["direction"]))
    best.update(
        {
            "departure_m_s": (-relative[3:] + m * unit).tolist(),
            "departure_cost_m_s": float(np.linalg.norm(-relative[3:] + m * unit)),
            "closest_approach_radius_m": perigee["radius_m"],
            "closest_approach_et": perigee_et,
            "miss_m": abs(perigee["radius_m"] - orbit["perigee_radius_m"]),
            "perigee_direction": perigee["direction"],
            "orbit_normal": perigee["normal"],
            "arrival_speed_m_s": perigee["speed_m_s"],
            "arriving_velocity_m_s": (tangent * perigee["speed_m_s"]).tolist(),
            "osculating_eccentricity": perigee["eccentricity"],
            "refined_magnitude_m_s": m,
        }
    )
    best["model"] = "full-model ballistic coast survey over departure burns, the best direction refined by bisection until the closest approach sits on the declared perigee radius; fixes the return geometry and seeds the Newton"
    return best


def lambert_injection(dynamics, start_et, start_state, target, arrival_et, clearance_m):
    """The injection correction a two-body Earth-centered Lambert arc asks of the upper stage: the seed of the full-model Newton, and the cheap figure a launch scan ranks by."""
    earth_start = dynamics.body_state("Earth", start_et)
    earth_end = dynamics.body_state("Earth", arrival_et)
    station = station_state(dynamics, target, arrival_et, clearance_m)
    r1 = np.asarray(start_state[:3], dtype=float) - earth_start[:3]
    r2 = station[:3] - earth_end[:3]
    mu = float(dynamics.reference.mu[dynamics.reference.indices["Earth"]])
    v1_needed, v2 = lambert_velocities(r1, r2, arrival_et - start_et, mu)
    v1_have = np.asarray(start_state[3:6], dtype=float) - earth_start[3:]
    injection = v1_needed - v1_have
    arrival_relative = (v2 + earth_end[3:]) - station[3:]
    return {
        "injection_m_s": injection.tolist(),
        "injection_magnitude_m_s": float(np.linalg.norm(injection)),
        "arrival_relative_speed_m_s": float(np.linalg.norm(arrival_relative)),
        "arrival_relative_velocity_m_s": arrival_relative.tolist(),
        "flight_s": float(arrival_et - start_et),
        "model": "Earth-centered two-body Lambert, prograde single revolution; the Sun's tide over the arc is what the full-model Newton removes",
    }


def lambert_survey(dynamics, start_et, state, target, clearance_m, arrival_window_s, step_s):
    """Every arrival epoch on the window grid by its Lambert cost: the injection the stage must add plus the relative speed the inspector must null."""
    rows = []
    for offset in np.arange(float(arrival_window_s[0]), float(arrival_window_s[1]) + 1e-9, float(step_s)):
        arrival_et = float(start_et + offset)
        try:
            row = lambert_injection(dynamics, start_et, state, target, arrival_et, clearance_m)
        except ValueError as exc:
            rows.append({"epoch_et": arrival_et, "time_to_go_s": float(offset), "status": f"failed: {exc}"})
            continue
        rows.append({"epoch_et": arrival_et, "time_to_go_s": float(offset), "status": "solved", **row})
    solved = [row for row in rows if row["status"] == "solved"]
    if not solved:
        raise ValueError("no arrival epoch admits a Lambert arc")
    # the stage pays the injection; the inspector pays the arrival, so the ranking weights the inspector's metre per second by the knob (its propellant is the mission's)
    weight = float(knob("OBS_LAUNCH_WINDOW_INSPECTOR_DV_WEIGHT", 10.0))
    best = min(solved, key=lambda row: row["injection_magnitude_m_s"] + weight * row["arrival_relative_speed_m_s"])
    return {**best, "delta_v_estimate_m_s": best["injection_magnitude_m_s"] + weight * best["arrival_relative_speed_m_s"], "grid": rows}


UPPER_STAGE = "upper_stage"


def upper_stage_burn(burn):
    """An injection correction the launch vehicle's upper stage flies at separation: impulsive, and its propellant is the stage's, not the inspector's."""
    return burn.get("owner") == UPPER_STAGE


def apply_impulses(state, schedule, et):
    """Apply every impulsive burn scheduled at the epoch to the state; finite burns are the integrator's business."""
    current = np.asarray(state, dtype=float).copy()
    for burn in schedule:
        if burn.get("impulsive") and abs(float(burn["start_et"]) - float(et)) <= knob("OBS_LEG_IMPULSE_EPOCH_TOL_S", 1e-6):
            current[3:6] += np.asarray(burn["delta_v_vector_m_s"], dtype=float)
    return current


def impulsive_refinement(leg):
    """The integrator relaxation the impulsive pass may use for this leg: a rendezvous at a slow station tolerates the coarse setting, an Earth capture measured past a 10 km/s perigee does not (a 0.2 s phase error there is 2 km of residual, above the pass's own line)."""
    if leg["arrival"].get("kind", "station") == "earth_capture":
        return float(knob("OBS_LEG_IMPULSIVE_CAPTURE_REFINEMENT", 1.0))
    return float(knob("OBS_LEG_IMPULSIVE_REFINEMENT", 100.0))


def impulsive_shoot(dynamics, start_et, state, mass, burns, arrival_et, delta_vs, engine, refinement=None):
    """Apply each candidate correction as an instantaneous velocity change and coast between; the fast inner model for the first Newton pass. An inspector burn's impulse sits at the centroid of the finite burn it stands for, so a burn of hours anchored at its start or end is seeded where its thrust actually acts."""
    refinement = float(knob("OBS_LEG_IMPULSIVE_REFINEMENT", 100.0)) if refinement is None else float(refinement)
    current = np.asarray(state, dtype=float).copy()
    current_mass = float(mass)
    et = float(start_et)
    schedule = {burn["name"]: burn for burn in finite_burns(burns, delta_vs, mass, engine)}
    for burn, delta_v in zip(burns, delta_vs, strict=True):
        planned = schedule.get(burn["name"])
        epoch = float(burn["epoch_et"]) if planned is None or planned.get("impulsive") else float(planned["start_et"]) + 0.5 * float(planned["duration_s"])
        if epoch > et:
            _, samples, _ = propagate(dynamics, et, current, current_mass, [], epoch, method="DOP853", refinement=refinement)
            current = samples[-1, :6]
            et = epoch
        speed = np.linalg.norm(delta_v)
        current[3:] += delta_v
        if not upper_stage_burn(burn):
            # the impulsive pass may explore beyond the load; the mass only shapes the coast's radiation pressure here, and the finite pass enforces the real store
            current_mass = max(current_mass * np.exp(-speed / (engine["specific_impulse_s"] * STANDARD_GRAVITY_M_S2)), dynamics.vehicle["dry_mass_kg"] * (1.0 + 1e-6))
    _, samples, _ = propagate(dynamics, et, current, current_mass, [], arrival_et, method="DOP853", refinement=refinement)
    return samples[-1, :6], current_mass


def burn_duration(speed, mass, engine):
    """Seconds a constant-thrust burn of this speed change takes from this mass, by the rocket equation."""
    flow = engine["thrust_n"] / (engine["specific_impulse_s"] * STANDARD_GRAVITY_M_S2)
    final = float(mass) * np.exp(-float(speed) / (engine["specific_impulse_s"] * STANDARD_GRAVITY_M_S2))
    return (float(mass) - final) / flow


def finite_burns(burns, delta_vs, mass, engine):
    """Turn impulsive corrections into constant-thrust burns centred on their epochs, charging mass burn by burn."""
    result = []
    current = float(mass)
    for burn, delta_v in zip(burns, delta_vs, strict=True):
        speed = float(np.linalg.norm(delta_v))
        if speed == 0:
            continue
        if upper_stage_burn(burn):
            result.append(
                {
                    "name": burn["name"],
                    "owner": UPPER_STAGE,
                    "impulsive": True,
                    "start_et": float(burn["epoch_et"]),
                    "duration_s": 0.0,
                    "direction": (delta_v / speed).tolist(),
                    "delta_v_vector_m_s": np.asarray(delta_v, dtype=float).tolist(),
                    "thrust_n": 0.0,
                    "specific_impulse_s": None,
                    "delta_v_m_s": speed,
                    "propellant_kg": 0.0,
                }
            )
            continue
        final = current * np.exp(-speed / (engine["specific_impulse_s"] * STANDARD_GRAVITY_M_S2))
        duration = burn_duration(speed, current, engine)
        # a burn is centred on its epoch unless the leg anchors it: a departure burn starts at its epoch, a capture burn ends at it
        anchor = burn.get("anchor", "center")
        start = {"center": burn["epoch_et"] - duration / 2, "start": burn["epoch_et"], "end": burn["epoch_et"] - duration}[anchor]
        result.append(
            {
                "name": burn["name"],
                "anchor": anchor,
                "start_et": float(start),
                "duration_s": float(duration),
                "direction": (delta_v / speed).tolist(),
                "thrust_n": float(engine["thrust_n"]),
                "specific_impulse_s": float(engine["specific_impulse_s"]),
                "delta_v_m_s": speed,
                "propellant_kg": float(current - final),
            }
        )
        current = final
    return result


def check_schedule(schedule, start_et, arrival_et):
    """Every finite burn must lie inside the leg; a window clipped by the leg boundary would deliver less impulse than its record claims."""
    for burn in schedule:
        if burn.get("impulsive"):
            continue
        if burn["start_et"] < start_et - 1e-6 or burn["start_et"] + burn["duration_s"] > arrival_et + 1e-6:
            raise ValueError(
                f"burn {burn['name']} of {burn['duration_s']:.0f} s runs outside the leg; move its epoch or anchor so the whole window lies between the start and the arrival"
            )


def finite_shoot(dynamics, start_et, state, mass, burns, delta_vs, arrival_et, engine):
    schedule = finite_burns(burns, delta_vs, mass, engine)
    check_schedule(schedule, start_et, arrival_et)
    _, samples, evaluations = propagate(dynamics, start_et, apply_impulses(state, schedule, start_et), mass, schedule, arrival_et)
    return samples[-1, :6], float(samples[-1, 6]), schedule, evaluations


def burn_weights(burns):
    """Least-norm weights per parameter: an upper-stage injection change is cheap, an inspector burn is dear, so an underdetermined step lands on the stage."""
    weights = []
    for burn in burns:
        weight = knob("OBS_LEG_UPPER_STAGE_DV_WEIGHT", 1.0) if upper_stage_burn(burn) else knob("OBS_LEG_VEHICLE_DV_WEIGHT", 100.0)
        weights.extend([float(weight)] * 3)
    return np.asarray(weights, dtype=float)


def burn_step_limits(burns):
    """Trust radius per burn parameter and iteration: a perigee injection moves the arrival by tens of thousands of kilometres per metre per second, so its linearization holds for a few metres per second only, while a near-arrival burn is nearly linear."""
    limits = []
    for burn in burns:
        limit = knob("OBS_LEG_STAGE_STEP_M_S", 50.0) if upper_stage_burn(burn) else knob("OBS_LEG_NEWTON_MAX_STEP_M_S", 200.0)
        limits.extend([float(limit)] * 3)
    return np.asarray(limits, dtype=float)


def residual_measure(residual, tolerance):
    """One number for a line search: the position and velocity residuals each in units of their tolerance."""
    floors = [max(float(value), np.finfo(float).tiny) for value in tolerance]
    return float(np.hypot(np.linalg.norm(residual[:3]) / floors[0], np.linalg.norm(residual[3:]) / floors[1]))


def shot_residual(dynamics, leg, kind, x):
    """The leg's miss at its arrival target for one set of burn corrections: the impulsive shot on the refined integrator or the finite-burn shot."""
    start_et = float(leg["start"]["tdb_et_s"])
    state = np.asarray(leg["start"]["state_ssb_eclipj2000_m_m_s"], dtype=float)
    mass = float(leg["start"]["mass_kg"])
    arrival_et = float(leg["arrival"]["tdb_et_s"])
    vectors = np.asarray(x, dtype=float).reshape(-1, 3)
    if kind == "impulsive":
        arrival, _ = impulsive_shoot(dynamics, start_et, state, mass, leg["burns"], arrival_et, vectors, leg["engine"], refinement=impulsive_refinement(leg))
    else:
        arrival, _, _, _ = finite_shoot(dynamics, start_et, state, mass, leg["burns"], vectors, arrival_et, leg["engine"])
    return target_residual(dynamics, leg, arrival)


_LEG_WORKER: dict = {}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def leg_worker_init(root, vehicle, leg):
    """Open this worker's own ephemeris and dynamics; SPICE kernels shared through a fork corrupt their file offsets, so every worker starts fresh."""
    from observatory.ephemeris import Reference

    root = Path(root)
    reference = Reference(root, json.loads((root / "outputs/config.json").read_text()))
    _LEG_WORKER.update(dynamics=LegDynamics(reference, root, vehicle), leg=leg, pid=os.getpid())


def leg_worker_residual(task):
    """One shot in a worker; an infeasible shot comes back as its ValueError so the caller decides, as the serial path does."""
    kind, x = task
    try:
        return _LEG_WORKER["pid"], shot_residual(_LEG_WORKER["dynamics"], _LEG_WORKER["leg"], kind, x)
    except ValueError as exc:
        return _LEG_WORKER["pid"], exc


class ShotPool:
    """Worker processes that evaluate a leg's independent shots together: the Newton Jacobian columns and the line-search trials."""

    def __init__(self, root, vehicle, leg, workers, log):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        self.workers = int(workers)
        self.log = log
        self.pids: set[int] = set()
        began = time.perf_counter()
        # a shot is small-vector arithmetic: library thread pools in every worker only oversubscribe the granted cores, and a spawned child reads these at import
        threads = str(int(knob("OBS_LEG_WORKER_THREADS", 1)))
        self.saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
        os.environ.update(dict.fromkeys(THREAD_VARIABLES, threads))
        self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"), initializer=leg_worker_init, initargs=(str(root), vehicle, leg))
        self.log(f"shot pool requested_workers={self.workers} threads_per_worker={threads} start_s={time.perf_counter() - began:.1f}")

    def evaluate(self, kind, points):
        """Residuals for every point, in order; infeasible shots come back as their ValueError."""
        results = list(self.pool.map(leg_worker_residual, [(kind, np.asarray(p, dtype=float)) for p in points]))
        self.pids.update(pid for pid, _ in results)
        return [value for _, value in results]

    def close(self):
        self.pool.shutdown()
        for name, value in self.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.log(f"shot pool closed requested_workers={self.workers} effective_workers={len(self.pids)}")


def newton(residual_fn, guess, tolerance, max_iterations, perturbation, log, weights=None, step_limits=None, evaluate=None):
    """Finite-difference Newton with a weighted least-norm step, per-group trust radii, Levenberg-Marquardt damping that escalates when a line search stalls, and a backtracking line search on the tolerance-scaled residual; every iteration is printed and kept in the record. With evaluate, the Jacobian columns and the line-search trials of an iteration are shot together and the first acceptable trial is taken in the serial order, so the result is the serial one."""
    x = np.asarray(guess, dtype=float).copy()
    weights = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    scale = 1.0 / np.sqrt(weights)
    limits = np.full(len(x), knob("OBS_LEG_NEWTON_MAX_STEP_M_S", 200.0)) if step_limits is None else np.asarray(step_limits, dtype=float)
    backtracks = int(knob("OBS_LEG_NEWTON_BACKTRACKS", 4))
    # rows in units of their tolerance so metres and metres per second weigh alike; an exact-null direction is dropped, a nearly null one is damped rather than followed
    rcond = float(knob("OBS_LEG_NEWTON_RCOND", 1e-12))
    lm_seed = float(knob("OBS_LEG_NEWTON_LM_SEED", 1e-6))
    lm_growth = float(knob("OBS_LEG_NEWTON_LM_GROWTH", 100.0))
    lm_escalations = int(knob("OBS_LEG_NEWTON_LM_ESCALATIONS", 4))
    damping_lm = 0.0
    history = []
    residual = residual_fn(x)
    row_scale = np.array([1.0 / float(tolerance[0 if row < 3 else 1]) if float(tolerance[0 if row < 3 else 1]) > 0 else 1.0 for row in range(len(residual))])
    groups = [slice(i, i + 3) for i in range(0, len(x), 3)]
    for iteration in range(max_iterations):
        norm = float(np.linalg.norm(residual[:3])), float(np.linalg.norm(residual[3:]))
        history.append({"iteration": iteration, "position_residual_m": norm[0], "velocity_residual_m_s": norm[1], "parameters": x.tolist(), "lm_lambda": damping_lm})
        log(f"iteration={iteration} position_residual_m={norm[0]:.3f} velocity_residual_m_s={norm[1]:.6f}")
        if norm[0] <= tolerance[0] and norm[1] <= tolerance[1]:
            return x, history, True
        jacobian = np.zeros((len(residual), len(x)))
        steps = [x + perturbation * np.eye(len(x))[column] for column in range(len(x))]
        shots = evaluate(steps) if evaluate is not None else [residual_fn(point) for point in steps]
        for column, shot in enumerate(shots):
            if isinstance(shot, Exception):
                raise shot
            jacobian[:, column] = (shot - residual) / perturbation
        # minimum weighted-norm step in the SVD basis: the substitution dx = scale * y makes the minimum-norm solution the weighted one, and the damped gain s / (s^2 + lambda) is Newton at lambda 0
        left, singular, right_t = np.linalg.svd(jacobian * row_scale[:, None] * scale[None, :], full_matrices=False)
        projected = left.T @ (-residual * row_scale)
        measure = residual_measure(residual, tolerance)
        damping = knob("OBS_LEG_NEWTON_DAMPING", 1.0)
        chosen = None
        escalations = 0
        while chosen is None:
            gain = np.where(singular > rcond * singular.max(), singular / (singular**2 + damping_lm), 0.0)
            correction = scale * (right_t.T @ (gain * projected))
            # each burn keeps its own trust radius; the whole step is scaled by the tightest one so the direction survives
            factor = min(1.0, *(limits[g][0] / max(float(np.linalg.norm(correction[g])), 1e-12) for g in groups))
            if factor < 1.0 - 1e-6:
                log(f"iteration={iteration} step scaled by {factor:.4f} to the per-burn trust radii")
                correction *= factor
            factors = [damping * 0.5**attempt for attempt in range(backtracks + 1)]
            trials = evaluate([x + f * correction for f in factors]) if evaluate is not None else None
            for attempt, factor in enumerate(factors):
                try:
                    if trials is None:
                        trial = residual_fn(x + factor * correction)
                    elif isinstance(trials[attempt], Exception):
                        raise trials[attempt]
                    else:
                        trial = trials[attempt]
                except ValueError as exc:
                    # a trial whose burns spill outside the leg or whose coast meets a body is infeasible, which is worse than any residual, so the line search shortens the step
                    log(f"iteration={iteration} step factor {factor:.4f} infeasible ({exc}); backtracking")
                    continue
                if residual_measure(trial, tolerance) < measure:
                    chosen = (factor, trial)
                    break
                log(f"iteration={iteration} step factor {factor:.4f} did not reduce the residual; backtracking")
            if chosen is None:
                if escalations >= lm_escalations:
                    # the damping ladder is exhausted: leave the search loop so the stall below is final (an unbounded retry here once filled a 121 million line log)
                    break
                # no fraction of the step helps: a nearly null direction is dictating it, so the same Jacobian is reused with more damping before the stall is final
                escalations += 1
                damping_lm = lm_seed if damping_lm == 0.0 else damping_lm * lm_growth
                log(f"iteration={iteration} line search stalled; damping the step with lambda={damping_lm:.3g} on the same Jacobian")
        if chosen is None:
            # no fraction of any damped step reduces the residual: the linearization no longer describes the problem here, and walking on would only wander
            log(f"iteration={iteration} line search stalled; stopping at the last accepted parameters")
            history.append(
                {"iteration": iteration + 1, "position_residual_m": norm[0], "velocity_residual_m_s": norm[1], "parameters": x.tolist(), "stalled": True}
            )
            return x, history, False
        if escalations == 0 and damping_lm > 0.0:
            # a step that worked without escalating relaxes the damping again so the pass returns to Newton convergence
            damping_lm = 0.0 if damping_lm <= lm_seed else damping_lm / lm_growth
        x = x + chosen[0] * correction
        residual = chosen[1]
        stage_cap = float(knob("OBS_LEG_STAGE_DV_CAP_M_S", 4000.0))
        if step_limits is not None and any(
            float(np.linalg.norm(x[g])) > stage_cap
            for g, limit in zip(groups, limits[::3], strict=True)
            if limit == limits.min() and limits.min() < limits.max()
        ):
            log(f"iteration={iteration} stage correction over the {stage_cap:.0f} m/s cap; this arrival epoch is not a launch-vehicle-sized correction")
            history.append(
                {
                    "iteration": iteration + 1,
                    "position_residual_m": float(np.linalg.norm(residual[:3])),
                    "velocity_residual_m_s": float(np.linalg.norm(residual[3:])),
                    "parameters": x.tolist(),
                    "stage_cap_exceeded": True,
                }
            )
            return x, history, False
    norm = float(np.linalg.norm(residual[:3])), float(np.linalg.norm(residual[3:]))
    history.append({"iteration": max_iterations, "position_residual_m": norm[0], "velocity_residual_m_s": norm[1], "parameters": x.tolist()})
    return x, history, norm[0] <= tolerance[0] and norm[1] <= tolerance[1]


def impulsive_pass(dynamics, leg, log=lambda text: None, pool=None):
    """The impulsive Newton pass alone: the seed of a full solve and the unit of an arrival-epoch scan; returns the parameters, the history, convergence and the split of the correction between the stage and the inspector."""
    engine = leg["engine"]
    start_et = float(leg["start"]["tdb_et_s"])
    state = np.asarray(leg["start"]["state_ssb_eclipj2000_m_m_s"], dtype=float)
    mass = float(leg["start"]["mass_kg"])
    arrival_et = float(leg["arrival"]["tdb_et_s"])
    burns = leg["burns"]
    target = arrival_target(dynamics, leg)
    # the impulsive pass runs on relaxed integrator tolerances and only seeds the finite pass, so it stops at the noise floor those tolerances leave
    tolerance = (knob("OBS_LEG_IMPULSIVE_POSITION_TOL_M", 1000.0), knob("OBS_LEG_IMPULSIVE_VELOCITY_TOL_M_S", 1e-2))

    refinement = impulsive_refinement(leg)
    log(f"impulsive pass integrator refinement={refinement:g} for arrival kind {leg['arrival'].get('kind', 'station')}")

    def residual(x):
        return shot_residual(dynamics, leg, "impulsive", x)

    guess = np.asarray(leg.get("initial_delta_v_m_s", np.zeros(3 * len(burns))), dtype=float).ravel()
    x, history, converged = newton(
        residual,
        guess,
        tolerance,
        knob("OBS_LEG_NEWTON_ITERATIONS", 24),
        knob("OBS_LEG_NEWTON_PERTURBATION_M_S", 1e-2),
        log,
        burn_weights(burns),
        burn_step_limits(burns),
        evaluate=None if pool is None else lambda points: pool.evaluate("impulsive", points),
    )
    vectors = x.reshape(-1, 3)
    stage = float(sum(np.linalg.norm(v) for burn, v in zip(burns, vectors, strict=True) if upper_stage_burn(burn)))
    inspector = float(sum(np.linalg.norm(v) for burn, v in zip(burns, vectors, strict=True) if not upper_stage_burn(burn)))
    return {"parameters": x, "history": history, "converged": converged, "stage_delta_v_m_s": stage, "inspector_delta_v_m_s": inspector, "target": target}


def solve_leg(dynamics, leg, directory, root=None):
    """Target the leg's station with its correction burns: impulsive Newton, then finite-burn Newton, then an independent RK45 replay; every stage is a receipt. Given the attempt root, the independent shots of each Newton iteration run on a worker pool."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    engine = leg["engine"]
    start_et = float(leg["start"]["tdb_et_s"])
    state = np.asarray(leg["start"]["state_ssb_eclipj2000_m_m_s"], dtype=float)
    mass = float(leg["start"]["mass_kg"])
    arrival_et = float(leg["arrival"]["tdb_et_s"])
    burns = leg["burns"]
    weights = burn_weights(burns)
    # the encounter's approach controller closes the last tens of metres and millimetres per second under cold gas and its handover window is 100 m; the leg delivers within that authority, and a 35-day finite-burn propagation carries tens of metres of integration noise below which a Newton step is chasing round-off (leg_a run 2026-06-21T11:00, 27 to 142 m floor; the 62 kg load run stalled at 59 m against a 50 m line)
    tolerance = (knob("OBS_LEG_POSITION_TOL_M", 80.0), knob("OBS_LEG_VELOCITY_TOL_M_S", 5e-3))
    began = time.perf_counter()
    log_lines = []

    def log(text):
        line = f"Leg {leg['name']} {text} elapsed_s={time.perf_counter() - began:.1f}"
        log_lines.append(line)
        print(line, flush=True)

    log(f"impulsive pass start burns={[burn['name'] for burn in burns]} target={leg['arrival']['target']} arrival_utc={leg['arrival']['utc']}")
    # one Jacobian column per burn component and one trial per backtrack are independent shots; more workers than that never run together
    columns = 3 * len(burns)
    workers = min(int(knob("OBS_LEG_NEWTON_WORKERS", len(os.sched_getaffinity(0)))), max(columns, int(knob("OBS_LEG_NEWTON_BACKTRACKS", 4)) + 1))
    log(f"newton shots columns={columns} workers={workers} granted_cpus={len(os.sched_getaffinity(0))}")
    pool = ShotPool(root, dynamics.vehicle, leg, workers, log) if root is not None and workers > 1 else None
    try:
        seed = impulsive_pass(dynamics, leg, lambda t: log("impulsive " + t), pool=pool)
        x, impulsive_history, target = seed["parameters"], seed["history"], seed["target"]
        if not seed["converged"]:
            raise RuntimeError(f"leg {leg['name']} impulsive targeting did not converge: {impulsive_history[-1]}")

        def finite_residual(x):
            return shot_residual(dynamics, leg, "finite", x)

        log("finite-burn pass start")
        x, finite_history, converged = newton(
            finite_residual,
            x,
            tolerance,
            knob("OBS_LEG_NEWTON_ITERATIONS", 24),
            knob("OBS_LEG_NEWTON_PERTURBATION_M_S", 1e-2),
            lambda t: log("finite " + t),
            weights,
            burn_step_limits(burns),
            evaluate=None if pool is None else lambda points: pool.evaluate("finite", points),
        )
    finally:
        if pool is not None:
            pool.close()
    if not converged:
        raise RuntimeError(f"leg {leg['name']} finite-burn targeting did not converge: {finite_history[-1]}")
    schedule = finite_burns(burns, x.reshape(-1, 3), mass, engine)
    injected = apply_impulses(state, schedule, start_et)
    epochs, samples, evaluations = propagate(
        dynamics,
        start_et,
        injected,
        mass,
        schedule,
        arrival_et,
        heartbeat=lambda t, span, wall: log(f"primary propagation t_s={t - start_et:.0f} of {span:.0f} wall_s={wall:.1f}"),
    )
    arrival = samples[-1]
    residual = target_residual(dynamics, leg, arrival[:6])
    replay = replay_leg(dynamics, start_et, injected, mass, schedule, arrival_et, log)
    replay_gap = np.abs(replay["final_state"] - arrival[:6])
    # the fifth-order replay accumulates round-off over a 35-day arc in proportion to the thrusting time: 0.005 m for the 57 kg vehicle's 4.5 h arrival burn, 19.9 m at 115 kg, 107.8 m at 117 kg with a 9.7 h burn; the line sits above that floor and under the encounter's handover window doubled
    replay_tolerance = (knob("OBS_LEG_REPLAY_POSITION_TOL_M", 200.0), knob("OBS_LEG_REPLAY_VELOCITY_TOL_M_S", 1e-3))
    replay_ok = bool(np.linalg.norm(replay_gap[:3]) <= replay_tolerance[0] and np.linalg.norm(replay_gap[3:]) <= replay_tolerance[1])
    npz = directory / "states.npz"
    with npz.open("wb") as stream:
        np.savez(stream, et=epochs, state_ssb_eclipj2000_m_m_s_kg=samples, replay_et=replay["et"], replay_state=replay["samples"])
    total_dv = float(sum(burn["delta_v_m_s"] for burn in schedule if not upper_stage_burn(burn)))
    injection = [burn for burn in schedule if upper_stage_burn(burn)]
    record = {
        "schema": SCHEMA,
        "name": leg["name"],
        "status": "passed" if replay_ok else "replay_disagreement",
        "start": leg["start"],
        "arrival": {
            **leg["arrival"],
            **target,
            "state_ssb_eclipj2000_m_m_s": arrival[:6].tolist(),
            "mass_kg": float(arrival[6]),
        },
        "residual": {
            "position_m": float(np.linalg.norm(residual[:3])),
            "velocity_m_s": float(np.linalg.norm(residual[3:])),
            "tolerance": {"position_m": tolerance[0], "velocity_m_s": tolerance[1]},
        },
        "burns": schedule,
        "delta_v_total_m_s": total_dv,
        "upper_stage_delta_v_m_s": float(sum(burn["delta_v_m_s"] for burn in injection)),
        "injection": injection[0] if injection else None,
        "propellant_used_kg": float(mass - arrival[6]),
        "targeting": {"impulsive": impulsive_history, "finite": finite_history},
        "primary": {"method": "DOP853", "evaluations": int(evaluations), "samples": int(len(epochs))},
        "replay": {
            "method": "RK45",
            "evaluations": int(replay["evaluations"]),
            "final_gap_position_m": float(np.linalg.norm(replay_gap[:3])),
            "final_gap_velocity_m_s": float(np.linalg.norm(replay_gap[3:])),
            "tolerance": {"position_m": replay_tolerance[0], "velocity_m_s": replay_tolerance[1]},
            "agreement": replay_ok,
        },
        "states": {"path": str(npz), "sha256": sha256(npz)},
        "numerics": dynamics.controls,
        "vehicle": dynamics.vehicle,
        "log": log_lines,
        "elapsed_s": time.perf_counter() - began,
        "utc": utc(),
        "identity": {"implementation_sha256": sha256(__file__), "leg_sha256": hashlib.sha256(json.dumps(leg, sort_keys=True).encode()).hexdigest()},
    }
    atomic_json(directory / "leg.json", record)
    log(
        f"done status={record['status']} delta_v_total_m_s={total_dv:.3f} upper_stage_delta_v_m_s={record['upper_stage_delta_v_m_s']:.3f} propellant_kg={record['propellant_used_kg']:.4f} replay_gap_m={record['replay']['final_gap_position_m']:.3f}"
    )
    if not replay_ok:
        raise RuntimeError(f"leg {leg['name']} independent replay disagreed: {record['replay']}")
    return record


def replay_leg(dynamics, start_et, state, mass, schedule, arrival_et, log):
    """Re-integrate the solved leg with RK45 and an independently written right-hand side; the primary and the replay must agree or the leg is not solved."""
    ref = dynamics.reference
    sources = np.flatnonzero(ref.mu > 0)
    evaluations = 0

    def independent_acceleration(et, position, mass_kg, thrust):
        nonlocal evaluations
        evaluations += 1
        states, _ = ref.states(et)
        centers = ref.gravity_centers(et, states)
        total = np.zeros(3)
        for index in sources:
            offset = centers[index] - position
            total += ref.mu[index] * offset / np.dot(offset, offset) ** 1.5
        earth = position - states[ref.indices["Earth"], :3]
        if np.sqrt(earth @ earth) < dynamics.controls["harmonics_radius_m"]:
            rotation = ref.body_orientation("Earth", et)
            total += rotation @ dynamics.harmonics.acceleration(rotation.T @ earth)
        sun = states[ref.indices["Sun"], :3]
        ray = position - sun
        span = np.sqrt(ray @ ray)
        lit = 1.0
        for occulter in ("Earth", "Moon"):
            index = ref.indices[occulter]
            lit = min(lit, shadow_fraction(position, sun, states[index, :3], ref.radii[ref.indices["Sun"], 0], max(ref.radii[index])))
        total += lit * dynamics.pressure_1au * (dynamics.au / span) ** 2 * dynamics.reflectivity * dynamics.area / mass_kg * ray / span
        return total + thrust / mass_kg

    edges = sorted({float(start_et), float(arrival_et)} | {float(b["start_et"]) for b in schedule} | {float(b["start_et"] + b["duration_s"]) for b in schedule})
    edges = [edge for edge in edges if start_et <= edge <= arrival_et]
    current = np.r_[np.asarray(state, dtype=float), float(mass)]
    epochs = [float(start_et)]
    samples = [current.copy()]
    controls = dynamics.controls
    refinement = knob("OBS_LEG_REPLAY_REFINEMENT", 1.0)
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        active = [b for b in schedule if b["start_et"] < right and b["start_et"] + b["duration_s"] > left]
        thrust = sum((b["thrust_n"] * np.asarray(b["direction"]) for b in active), np.zeros(3))
        flow = sum(b["thrust_n"] / (b["specific_impulse_s"] * STANDARD_GRAVITY_M_S2) for b in active)

        def rhs(t, y):
            return np.r_[y[3:6], independent_acceleration(t, y[:3], y[6], thrust), -flow]

        solution = solve_ivp(
            rhs,
            (left, right),
            current,
            method="RK45",
            rtol=controls["rtol"] * refinement,
            atol=np.r_[[controls["position_atol_m"]] * 3, [controls["velocity_atol_m_s"]] * 3, controls["mass_atol_kg"]] * refinement,
            max_step=controls["max_step_s"],
            t_eval=np.r_[np.arange(left, right, controls["sample_s"])[1:], right],
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        epochs.extend(solution.t.tolist())
        samples.extend(solution.y.T)
        current = solution.y[:, -1].copy()
    log(f"replay done method=RK45 evaluations={evaluations}")
    return {"et": np.array(epochs), "samples": np.array(samples), "final_state": current[:6], "evaluations": evaluations}


def vehicle_from_engineering(engineering, specification):
    """The leg solver's vehicle: everything but hydrazine is dry for the legs, the engine is the transfer thruster, and radiation pressure follows the documented assumption block."""
    stores = engineering["stores"]
    hydrazine = float(stores["hydrazine_kg"]["initial_kg"])
    wet = float(engineering["initial_wet"]["mass_kg"])
    # a sizing pass flies an assumed load so the legs can be estimated before the specification declares the load they need; every record names it
    sizing_load = float(knob("OBS_LEG_SIZING_HYDRAZINE_KG", 0.0))
    if sizing_load > 0:
        wet = wet - hydrazine + sizing_load
        hydrazine = sizing_load
    engine = engineering["transfer_propulsion"]["engine"]
    radiation = specification["radiation_pressure"]
    bounds = np.asarray(engineering["body_bounds_m"], dtype=float)
    size = np.diff(bounds, axis=0)[0]
    if np.any(size <= 0):
        raise ValueError("vehicle body bounds must be a positive box")
    # Cauchy: the mean projected area of a convex body is a quarter of its surface area
    area = float(2 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2]) / 4)
    return {
        "dry_mass_kg": wet - hydrazine,
        "initial_mass_kg": wet,
        "hydrazine_kg": hydrazine,
        "srp_area_m2": area,
        "srp_reflectivity": float(radiation["reflectivity_coefficient"]),
        "radiation_basis": radiation["basis"],
        "area_basis": radiation["area_basis"],
        "engine": {"thrust_n": float(engine["maximum_thrust_n"]), "specific_impulse_s": float(engine["specific_impulse_s"]), "name": engine["name"]},
        "delta_v_allocation_m_s": engineering["transfer_propulsion"]["delta_v_allocation_m_s"],
        "delta_v_capability_m_s": float(engineering["transfer_propulsion"]["delta_v_capability_m_s"]),
        "sizing_load_kg": sizing_load if sizing_load > 0 else None,
    }


def station_clearance(reference, target, engineering, encounter_config):
    """Where the encounter controller starts: the target's bounding radius plus the inspector's plus the encounter's initial surface clearance, sunward of the target."""
    inspector_corners = np.array(list(product(*np.asarray(engineering["body_bounds_m"]).T)))
    center = np.asarray(engineering["initial_wet"]["center_of_mass_body_m"], dtype=float)
    inspector_radius = float(max(np.linalg.norm(inspector_corners - center, axis=1)))
    clearance = float(knob("OBS_ENCOUNTER_INITIAL_SURFACE_CLEARANCE_M", encounter_config["parameters"]["initial_surface_clearance_m"]))
    target_radius = float(max(reference.radii[reference.indices[target]]))
    return {
        "clearance_m": target_radius + inspector_radius + clearance,
        "target_radius_m": target_radius,
        "inspector_radius_m": inspector_radius,
        "surface_clearance_m": clearance,
    }


def leg_definition(name, reference, start_et, start_state, mass, target, arrival_et, clearance, engine, burn_offsets_s, initial_delta_v=None, injection=False):
    """One leg: a barycentric start, the arrival (a target station from its clearance record, or an Earth capture record carrying kind earth_capture), the correction burns placed at offsets from the start (positive) or before arrival (negative), and optionally an upper-stage injection correction at the start the launch vehicle owns."""
    burns = []
    if injection:
        burns.append({"name": "injection", "owner": UPPER_STAGE, "epoch_et": float(start_et), "utc": reference.clock(float(start_et))["utc"]})
    for label, placement in burn_offsets_s.items():
        # a placement is an offset in seconds (centred burn) or an (offset, anchor) pair; positive offsets count from the start, negative ones back from the arrival
        offset, anchor = placement if isinstance(placement, (tuple, list)) else (placement, "center")
        epoch = start_et + offset if offset >= 0 else arrival_et + offset
        if not start_et <= epoch <= arrival_et:
            raise ValueError(f"burn {label} at offset {offset} s falls outside the leg")
        burns.append({"name": label, "epoch_et": float(epoch), "utc": reference.clock(float(epoch))["utc"], "anchor": anchor})
    burns.sort(key=lambda burn: burn["epoch_et"])
    leg = {
        "schema": "observatory-mission-leg-definition-v1",
        "name": name,
        "start": {
            "tdb_et_s": float(start_et),
            "utc": reference.clock(float(start_et))["utc"],
            "state_ssb_eclipj2000_m_m_s": np.asarray(start_state, dtype=float).tolist(),
            "mass_kg": float(mass),
        },
        "arrival": {"tdb_et_s": float(arrival_et), "utc": reference.clock(float(arrival_et))["utc"], "target": target, **clearance},
        "burns": burns,
        "engine": {"thrust_n": float(engine["thrust_n"]), "specific_impulse_s": float(engine["specific_impulse_s"]), "name": engine.get("name")},
    }
    if initial_delta_v is not None:
        leg["initial_delta_v_m_s"] = np.asarray(initial_delta_v, dtype=float).reshape(-1).tolist()
    return leg


def ballistic_survey(dynamics, start_et, state, mass, target, clearance_m, arrival_window_s, sample_s):
    """Coast the separation state without burns through the arrival window and report the closest station pass: miss distance, relative velocity and the epoch."""
    end_et = start_et + arrival_window_s[1]
    epochs, samples, evaluations = propagate(dynamics, start_et, state, mass, [], end_et, refinement=knob("OBS_LEG_SURVEY_REFINEMENT", 100.0))
    keep = epochs >= start_et + arrival_window_s[0]
    best = None
    for et, row in zip(epochs[keep], samples[keep], strict=True):
        station = station_state(dynamics, target, float(et), clearance_m)
        miss = float(np.linalg.norm(row[:3] - station[:3]))
        if best is None or miss < best["miss_m"]:
            best = {
                "epoch_et": float(et),
                "miss_m": miss,
                "relative_speed_m_s": float(np.linalg.norm(row[3:6] - station[3:])),
                "time_to_go_s": float(et - start_et),
            }
    if best is None:
        raise ValueError("arrival window holds no propagated sample")
    # a midcourse burn a day out corrects the miss at roughly miss over time-to-go; the arrival burn nulls the relative speed
    best["delta_v_estimate_m_s"] = best["miss_m"] / max(best["time_to_go_s"] - knob("OBS_LEG_MIDCOURSE_OFFSET_S", 86400.0), 1.0) + best["relative_speed_m_s"]
    best["evaluations"] = int(evaluations)
    return best
