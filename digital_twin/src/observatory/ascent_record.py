"""Reconstruct the recorded launch ascent from a published event table and reconcile it to an Earth to L2 injection state at upper-stage separation."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

from .common import atomic_json, knob, sha256
from .layout import package_root

SCHEMA = "observatory-ascent-record-v1"
STANDARD_GRAVITY_M_S2 = 9.80665


def launch_sources():
    return json.loads((package_root() / "config/observatory/mission_sources.json").read_text())["VERITAS"]["launch"]


def load_profile(root):
    """The retained launch profile manifest, refused when its pins no longer match the configured sources."""
    launch = launch_sources()
    path = Path(root) / "inputs/veritas/launch/manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"launch profile not retained at {path}; run python -m observatory.data fetch launch_profile --attempt {root}")
    manifest = json.loads(path.read_text())
    if (
        manifest["profile"]["source"]["record"]["sha256"] != launch["profile"]["source"]["sha256"]
        or manifest["profile"]["events"] != launch["profile"]["events"]
    ):
        raise ValueError("retained launch profile differs from the configured pin")
    if {key: manifest["site"][key] for key in ("latitude_deg", "longitude_deg")} != {key: launch["site"][key] for key in ("latitude_deg", "longitude_deg")}:
        raise ValueError("retained pad coordinates differ from the configured pin")
    return manifest


def interpolants(events):
    """Monotone cubic interpolants of altitude and inertial speed between the published events; the table is the only data, the curve is the reconstruction."""
    t = np.array([row["time_s"] for row in events], dtype=float)
    h = np.array([row["altitude_km"] for row in events], dtype=float) * 1e3
    v = np.array([row["velocity_km_s"] for row in events], dtype=float) * 1e3
    if np.any(np.diff(t) <= 0):
        raise ValueError("event times must increase")
    return PchipInterpolator(t, h), PchipInterpolator(t, v)


def ground_track(events, site, azimuth_deg, earth_radius_m, rotation_rad_s, step_s):
    """Integrate the pad-relative track: the inertial speed splits into the published climb rate and a horizontal part along the azimuth, less the pad's rotation."""
    altitude, speed = interpolants(events)
    climb = altitude.derivative()
    t_end = events[-1]["time_s"]
    times = np.arange(0.0, t_end + step_s / 2, step_s)
    times[-1] = min(times[-1], t_end)
    lat = np.radians(site["latitude_deg"])
    lon = np.radians(site["longitude_deg"])
    az = np.radians(azimuth_deg)
    lats, lons = [lat], [lon]
    for index in range(1, len(times)):
        t0, t1 = times[index - 1], times[index]
        dt = t1 - t0
        # midpoint rule on the published curves; the horizontal inertial speed points along the azimuth and the pad rotation is removed from its east part
        tm = t0 + dt / 2
        h = float(altitude(tm))
        v = float(speed(tm))
        hdot = float(climb(tm))
        horizontal = np.sqrt(max(v * v - hdot * hdot, 0.0))
        radius = earth_radius_m + h
        east = horizontal * np.sin(az) - rotation_rad_s * radius * np.cos(lat)
        north = horizontal * np.cos(az)
        lat = lat + north / radius * dt
        lon = lon + east / (radius * np.cos(lat)) * dt
        lats.append(lat)
        lons.append(lon)
    lats = np.array(lats)
    lons = np.array(lons)
    heights = altitude(times)
    radii = earth_radius_m + heights
    fixed = np.column_stack((radii * np.cos(lats) * np.cos(lons), radii * np.cos(lats) * np.sin(lons), radii * np.sin(lats)))
    return {"time_s": times, "latitude_rad": lats, "longitude_rad": lons, "altitude_m": heights, "fixed_m": fixed, "speed_table_m_s": speed(times)}


def inertial_states(reference, launch_et, track, fixed_frame):
    """Rotate the Earth-fixed track into ECLIPJ2000 with the pinned Earth orientation; velocities come from the fixed-frame finite differences plus the frame rotation."""
    import spiceypy as spice

    from .ephemeris import SPICE_LOCK

    times = track["time_s"]
    fixed = track["fixed_m"]
    fixed_velocity = np.gradient(fixed, times, axis=0)
    states = np.zeros((len(times), 6))
    with SPICE_LOCK:
        for index, t in enumerate(times):
            xform = np.asarray(spice.sxform(fixed_frame, "ECLIPJ2000", launch_et + t))
            states[index] = xform @ np.r_[fixed[index], fixed_velocity[index]]
    return states


def osculating(state, mu, equator_rotation=None):
    r = state[:3]
    v = state[3:]
    distance = np.linalg.norm(r)
    energy = v @ v / 2 - mu / distance
    h = np.cross(r, v)
    e_vector = np.cross(v, h) / mu - r / distance
    e = np.linalg.norm(e_vector)
    a = -mu / (2 * energy) if energy < 0 else np.inf
    return {
        "energy_j_kg": float(energy),
        "semi_major_axis_m": float(a),
        "eccentricity": float(e),
        "periapsis_radius_m": float(a * (1 - e)) if np.isfinite(a) else float(np.linalg.norm(h) ** 2 / (mu * (1 + e))),
        "apoapsis_radius_m": float(a * (1 + e)) if np.isfinite(a) else float("inf"),
        "inclination_ecliptic_deg": float(np.degrees(np.arccos(np.clip(h[2] / np.linalg.norm(h), -1, 1)))),
        **(
            {"inclination_equatorial_deg": float(np.degrees(np.arccos(np.clip((equator_rotation @ h)[2] / np.linalg.norm(h), -1, 1))))}
            if equator_rotation is not None
            else {}
        ),
    }


def extend_injection(state, mu, earth_radius_m, target, stage, stack_mass_kg, step_s, max_burn_s):
    """Keep the second stage firing along the velocity from the recorded cutoff until the osculating apoapsis reaches the target; two-body gravity, published thrust and impulse."""
    thrust = float(stage["thrust_n"])
    flow = thrust / (float(stage["specific_impulse_s"]) * STANDARD_GRAVITY_M_S2)
    target_apoapsis = earth_radius_m + float(target["target_apogee_altitude_km"]) * 1e3
    current = np.asarray(state, dtype=float).copy()
    mass = float(stack_mass_kg)
    elapsed = 0.0
    samples = [np.r_[elapsed, current, mass]]

    def rhs(_, y):
        r, v = y[:3], y[3:6]
        direction = v / np.linalg.norm(v)
        return np.r_[v, -mu * r / np.linalg.norm(r) ** 3 + thrust / y[6] * direction, -flow]

    def burn_from(start, duration):
        solution = solve_ivp(rhs, (0.0, duration), start, method="DOP853", rtol=1e-12, atol=1e-9)
        return solution.y[:, -1]

    while osculating(current, mu)["apoapsis_radius_m"] < target_apoapsis:
        if elapsed >= max_burn_s:
            raise RuntimeError(f"injection extension did not reach the target apoapsis within {max_burn_s} s")
        start = np.r_[current, mass]
        end = burn_from(start, step_s)
        if osculating(end[:6], mu)["apoapsis_radius_m"] >= target_apoapsis:
            # near-escape apoapsis moves by hundreds of thousands of kilometres per second of burn, so the cutoff is bisected inside the last step
            low, high = 0.0, step_s
            for _ in range(knob("OBS_ASCENT_CUTOFF_BISECTIONS", 40)):
                mid = (low + high) / 2
                if osculating(burn_from(start, mid)[:6], mu)["apoapsis_radius_m"] >= target_apoapsis:
                    high = mid
                else:
                    low = mid
            end = burn_from(start, high)
            elapsed += high
        else:
            elapsed += step_s
        current = end[:6]
        mass = float(end[6])
        samples.append(np.r_[elapsed, current, mass])
    burn = np.array(samples)
    delta_v = float(stage["specific_impulse_s"] * STANDARD_GRAVITY_M_S2 * np.log(stack_mass_kg / mass))
    return {
        "burn_s": elapsed,
        "delta_v_m_s": delta_v,
        "propellant_kg": float(stack_mass_kg - mass),
        "final_state_m_m_s": current.tolist(),
        "osculating": osculating(current, mu),
        "samples": burn,
    }


def coast(state, mu, duration_s, step_s):
    """Two-body coast from cutoff to separation, sampled for the record."""

    def rhs(_, y):
        r = y[:3]
        return np.r_[y[3:], -mu * r / np.linalg.norm(r) ** 3]

    times = np.arange(0.0, duration_s + step_s / 2, step_s)
    times[-1] = min(times[-1], duration_s)
    solution = solve_ivp(rhs, (0.0, duration_s), np.asarray(state, dtype=float), method="DOP853", rtol=1e-12, atol=1e-9, t_eval=times)
    return times, solution.y.T


def reconstruct(root, reference, launch_utc, azimuth_deg, payload_mass_kg, quiet=False):
    """Reconstruct one ascent in memory: recorded track, injection extension, coast and separation; the launch-window scan calls this many times and only the chosen epoch is written by build."""
    root = Path(root)
    launch = launch_sources()
    manifest = load_profile(root)
    events = manifest["profile"]["events"]
    site = manifest["site"]
    import spiceypy as spice

    from .ephemeris import SPICE_LOCK

    earth = next(body for body in reference.bodies if body["name"] == "Earth")
    with SPICE_LOCK:
        radii = np.asarray(spice.bodvrd(str(earth["radii_id"]), "RADII", 3)[1]) * 1e3
        mu = float(spice.bodvrd(str(earth["spice_id"]), "GM", 1)[1][0]) * 1e9
        # the PCK prime meridian rate is degrees per day; it is the rotation the pad carries into the inertial liftoff speed
        rotation = float(np.radians(spice.bodvrd(str(earth["spice_id"]), "PM", 3)[1][1])) / 86400.0
    earth_radius = float(radii[0])
    launch_et = reference.epoch(launch_utc)
    step = knob("OBS_ASCENT_STEP_S", 1.0)
    if not quiet:
        print(
            f"Ascent record start launch_utc={launch_utc} site=({site['latitude_deg']}, {site['longitude_deg']}) azimuth_deg={azimuth_deg} events={len(events)} step_s={step}",
            flush=True,
        )
    track = ground_track(events, site, azimuth_deg, earth_radius, rotation, step)
    states = inertial_states(reference, launch_et, track, earth["frame"])
    speeds = np.linalg.norm(states[:, 3:], axis=1)
    residuals = []
    for row in events:
        index = int(np.argmin(np.abs(track["time_s"] - row["time_s"])))
        residuals.append({**row, "reconstructed_speed_m_s": float(speeds[index]), "speed_residual_m_s": float(speeds[index] - row["velocity_km_s"] * 1e3)})
    worst = max(abs(row["speed_residual_m_s"]) for row in residuals)
    tolerance = knob("OBS_ASCENT_SPEED_RESIDUAL_TOL_M_S", 60.0)
    if worst > tolerance:
        raise ValueError(f"reconstructed speeds miss the published table by {worst:.1f} m/s, over the {tolerance} m/s tolerance")
    stage = launch["stage"]
    stack_mass = (
        float(knob("OBS_ASCENT_STAGE_INERT_MASS_KG", stage["inert_mass_kg"]["value"])) + float(payload_mass_kg) + knob("OBS_ASCENT_STAGE_RESIDUAL_KG", 0.0)
    )
    extension = extend_injection(
        states[-1], mu, earth_radius, launch["injection"], stage, stack_mass, knob("OBS_ASCENT_BURN_STEP_S", 0.5), knob("OBS_ASCENT_MAX_EXTENSION_S", 600.0)
    )
    separation_delay = float(knob("OBS_ASCENT_SEPARATION_DELAY_S", launch["injection"]["separation_delay_s"]["value"]))
    coast_times, coast_states = coast(extension["final_state_m_m_s"], mu, separation_delay, step)
    cutoff_et = launch_et + track["time_s"][-1] + extension["burn_s"]
    separation_et = cutoff_et + separation_delay
    separation_state = coast_states[-1]
    with SPICE_LOCK:
        to_equator = np.asarray(spice.pxform("ECLIPJ2000", "J2000", separation_et))
    elements = osculating(separation_state, mu, to_equator)
    perigee_altitude = elements["periapsis_radius_m"] - earth_radius
    floor = float(launch["injection"]["target_perigee_altitude_km"]) * 1e3 * knob("OBS_ASCENT_PERIGEE_FLOOR_FRACTION", 0.5)
    if perigee_altitude < floor:
        raise ValueError(f"injection perigee altitude {perigee_altitude / 1e3:.1f} km is under the {floor / 1e3:.1f} km floor")
    recorded_end = int(len(track["time_s"]))
    all_times = np.r_[track["time_s"], track["time_s"][-1] + extension["samples"][1:, 0], track["time_s"][-1] + extension["burn_s"] + coast_times[1:]]
    all_states = np.vstack((states, extension["samples"][1:, 1:7], coast_states[1:]))
    kinds = np.array(["recorded"] * recorded_end + ["propagated"] * (len(all_times) - recorded_end))
    return {
        "launch": launch,
        "manifest": manifest,
        "site": site,
        "earth": earth,
        "earth_radius": earth_radius,
        "rotation": rotation,
        "launch_utc": launch_utc,
        "launch_et": launch_et,
        "azimuth_deg": float(azimuth_deg),
        "step": step,
        "track": track,
        "residuals": residuals,
        "worst": worst,
        "stage": stage,
        "stack_mass": stack_mass,
        "payload_mass_kg": float(payload_mass_kg),
        "extension": extension,
        "separation_delay": separation_delay,
        "cutoff_et": cutoff_et,
        "separation_et": separation_et,
        "separation_state": separation_state,
        "elements": elements,
        "perigee_altitude": perigee_altitude,
        "recorded_end": recorded_end,
        "all_times": all_times,
        "all_states": all_states,
        "kinds": kinds,
    }


def separation_barycentric(reference, reconstruction):
    """The separation state moved from Earth-relative to barycentric ECLIPJ2000 coordinates at the separation epoch, the frame the leg solver integrates in."""
    states, active = reference.states(reconstruction["separation_et"])
    earth = reference.indices["Earth"]
    if not active[earth]:
        raise ValueError("Earth has no pinned state at the separation epoch")
    return np.asarray(reconstruction["separation_state"], dtype=float) + states[earth]


def build(root, reference, launch_utc, azimuth_deg, payload_mass_kg, output):
    """Write the ascent record: reconstructed recorded samples, the injection extension, the separation state and every source and knob behind them."""
    root = Path(root)
    r = reconstruct(root, reference, launch_utc, azimuth_deg, payload_mass_kg)
    launch, manifest, site, earth, earth_radius, rotation = r["launch"], r["manifest"], r["site"], r["earth"], r["earth_radius"], r["rotation"]
    launch_et, step, track, residuals, worst, stage, stack_mass = r["launch_et"], r["step"], r["track"], r["residuals"], r["worst"], r["stage"], r["stack_mass"]
    extension, separation_delay, cutoff_et, separation_et = r["extension"], r["separation_delay"], r["cutoff_et"], r["separation_et"]
    separation_state, elements, perigee_altitude = r["separation_state"], r["elements"], r["perigee_altitude"]
    recorded_end, all_times, all_states, kinds = r["recorded_end"], r["all_times"], r["all_states"], r["kinds"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    npz = output / "ascent_states.npz"
    with npz.open("wb") as stream:
        np.savez(
            stream,
            elapsed_s=all_times,
            earth_relative_eclipj2000_m_m_s=all_states,
            state_kind=kinds,
            latitude_rad=track["latitude_rad"],
            longitude_rad=track["longitude_rad"],
            altitude_m=track["altitude_m"],
        )
    record = {
        "schema": SCHEMA,
        "qualification": "published nominal event table reconstructed between events with monotone cubic curves along a chosen azimuth; the second burn is extended past the recorded GTO cutoff by two-body propagation with the published thrust and specific impulse; not a flown trajectory",
        "sources": {
            "profile": manifest["profile"]["source"],
            "site": manifest["site"]["source"],
            "stage": stage["source"],
            "injection_target": launch["injection"]["source"],
        },
        "launch": {
            "utc": launch_utc,
            "tdb_et_s": launch_et,
            "site": {key: site[key] for key in ("latitude_deg", "longitude_deg")},
            "azimuth_deg": float(azimuth_deg),
        },
        "frames": {
            "fixed": earth["frame"],
            "inertial": "ECLIPJ2000",
            "origin": "Earth center",
            "earth_radius_m": earth_radius,
            "earth_rotation_rad_s": rotation,
        },
        "events": residuals,
        "worst_speed_residual_m_s": worst,
        "recorded": {"samples": recorded_end, "elapsed_s": [0.0, float(track["time_s"][-1])], "step_s": step},
        "injection_extension": {key: value for key, value in extension.items() if key != "samples"}
        | {"stack_mass_kg": stack_mass, "payload_mass_kg": float(payload_mass_kg)},
        "cutoff": {
            "tdb_et_s": cutoff_et,
            "utc": reference.clock(cutoff_et)["utc"],
            "earth_relative_eclipj2000_m_m_s": list(map(float, extension["final_state_m_m_s"])),
        },
        "separation": {
            "delay_s": separation_delay,
            "tdb_et_s": separation_et,
            "utc": reference.clock(separation_et)["utc"],
            "earth_relative_eclipj2000_m_m_s": separation_state.tolist(),
            "osculating": elements,
            "perigee_altitude_m": float(perigee_altitude),
            "apogee_altitude_m": float(elements["apoapsis_radius_m"] - earth_radius),
        },
        "states": {"path": str(npz), "sha256": sha256(npz), "samples": int(len(all_times))},
        "knobs": {
            name: knob(name, default)
            for name, default in (
                ("OBS_ASCENT_STEP_S", 1.0),
                ("OBS_ASCENT_BURN_STEP_S", 0.5),
                ("OBS_ASCENT_MAX_EXTENSION_S", 600.0),
                ("OBS_ASCENT_SPEED_RESIDUAL_TOL_M_S", 60.0),
                ("OBS_ASCENT_PERIGEE_FLOOR_FRACTION", 0.5),
                ("OBS_ASCENT_STAGE_RESIDUAL_KG", 0.0),
                ("OBS_ASCENT_CUTOFF_BISECTIONS", 40),
            )
        },
        "identity": {
            "implementation_sha256": sha256(__file__),
            "profile_manifest_sha256": sha256(root / "inputs/veritas/launch/manifest.json"),
            "mission_sources_sha256": sha256(package_root() / "config/observatory/mission_sources.json"),
        },
    }
    record["identity"]["record_sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    atomic_json(output / "ascent.json", record)
    print(
        f"Ascent record done recorded_samples={recorded_end} worst_speed_residual_m_s={worst:.1f} extension_burn_s={extension['burn_s']:.1f} extension_dv_m_s={extension['delta_v_m_s']:.1f} separation_utc={record['separation']['utc']} perigee_km={perigee_altitude / 1e3:.1f} apogee_km={record['separation']['apogee_altitude_m'] / 1e3:.0f} inclination_equatorial_deg={elements['inclination_equatorial_deg']:.2f} path={output / 'ascent.json'}",
        flush=True,
    )
    return record
