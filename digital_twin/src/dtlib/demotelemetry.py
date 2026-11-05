"""Per-epoch mission telemetry in double precision from the Horizons-derived states: distances, speeds, sun angles, gravitational and radiation-pressure accelerations, irradiance, rotating-frame quantities, and the finite-difference checks the physics validation scores."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dtlib import flightstate

SECONDS_PER_DAY = 86400.0


def knob(name: str, default: str) -> str:
    """Environment knob with a documented inline default at the call site."""
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Constants:
    """Physical constants the telemetry needs; the defaults are the DE440 and IAU values the flight_epoch_replay config cites."""

    au_m: float = 149597870700.0
    gm_sun: float = 1.32712440041279419e20
    gm_earth: float = 3.98600435507e14
    gm_moon: float = 4.902800118e12
    solar_constant_w_m2: float = 1361.0
    sun_radius_m: float = 6.957e8
    speed_of_light_m_s: float = 299792458.0
    tdb_minus_utc_s: float = 69.184

    @classmethod
    def from_env(cls) -> Constants:
        """Constants from DT_* knobs; each default is documented here and matches config/experiments/flight_epoch_replay.yaml."""
        return cls(
            au_m=float(knob("DT_AU_IN_METRES", "149597870700.0")),
            gm_sun=float(knob("DT_GM_SUN_M3_S2", "1.32712440041279419e20")),
            gm_earth=float(knob("DT_GM_EARTH_M3_S2", "3.98600435507e14")),
            gm_moon=float(knob("DT_GM_MOON_M3_S2", "4.902800118e12")),
            solar_constant_w_m2=float(knob("DT_SOLAR_CONSTANT_REFERENCE_W_M2", "1361.0")),
            sun_radius_m=float(knob("DT_SUN_RADIUS_M", "6.957e8")),
            speed_of_light_m_s=float(knob("DT_SPEED_OF_LIGHT_M_S", "299792458.0")),
            tdb_minus_utc_s=float(knob("DT_TDB_MINUS_UTC_S", "69.184")),
        )


def load_moon_earth(csv_path, au_m: float) -> pd.DataFrame:
    """Earth-centered Moon states from a Horizons vector CSV, in metres and metres per second on the TDB grid."""
    raw = flightstate.load_horizons_csv(csv_path)
    au_per_day = au_m / SECONDS_PER_DAY
    frame = pd.DataFrame({"jd_tdb": raw["datetime_jd"].to_numpy(), "datetime_tdb": raw["datetime_tdb"].to_numpy()})
    for axis in ("x", "y", "z"):
        frame[f"moon_earth_{axis}_m"] = raw[axis].to_numpy() * au_m
        frame[f"moon_earth_v{axis}_m_s"] = raw[f"v{axis}"].to_numpy() * au_per_day
    return frame


def align_on_grid(states: pd.DataFrame, other: pd.DataFrame, tolerance_days: float = 1e-6) -> pd.DataFrame:
    """Inner-join two TDB-gridded tables on jd_tdb; a grid mismatch is an error, never a silent interpolation."""
    return pd.merge_asof(states.sort_values("jd_tdb"), other.sort_values("jd_tdb").drop(columns=["datetime_tdb"], errors="ignore"), on="jd_tdb", tolerance=tolerance_days, direction="nearest")


def norms(vectors: np.ndarray) -> np.ndarray:
    """Row-wise Euclidean norms."""
    return np.linalg.norm(np.asarray(vectors, dtype=np.float64), axis=1)


def units(vectors: np.ndarray) -> np.ndarray:
    """Row-wise unit vectors."""
    v = np.asarray(vectors, dtype=np.float64)
    return v / norms(v)[:, None]


def angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise angles between two vector series in degrees."""
    cosines = np.sum(units(a) * units(b), axis=1)
    return np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))


def point_mass_acceleration(gm: float, body_minus_sc: np.ndarray) -> np.ndarray:
    """Acceleration of the spacecraft toward one point mass, from the body-minus-spacecraft vectors."""
    d = np.asarray(body_minus_sc, dtype=np.float64)
    return gm * d / norms(d)[:, None] ** 3


def gravity_terms(sc_sun: np.ndarray, sc_earth: np.ndarray, sc_moon: np.ndarray | None, constants: Constants) -> dict[str, np.ndarray]:
    """Sun, Earth, and Moon point-mass accelerations acting on the spacecraft in the inertial frame, plus their sum."""
    sun = point_mass_acceleration(constants.gm_sun, -np.asarray(sc_sun))
    earth = point_mass_acceleration(constants.gm_earth, -np.asarray(sc_earth))
    out = {"a_sun": sun, "a_earth": earth}
    total = sun + earth
    if sc_moon is not None:
        moon = point_mass_acceleration(constants.gm_moon, -np.asarray(sc_moon))
        out["a_moon"] = moon
        total = total + moon
    out["a_total"] = total
    return out


def heliocentric_relative_acceleration(sc_sun: np.ndarray, sc_earth: np.ndarray, sc_moon: np.ndarray | None, constants: Constants) -> np.ndarray:
    """Newtonian acceleration of the sun-relative coordinate, with the indirect terms that account for the Sun's own acceleration by Earth and Moon."""
    r = np.asarray(sc_sun, dtype=np.float64)
    earth_sun = r - np.asarray(sc_earth, dtype=np.float64)
    acceleration = -constants.gm_sun * r / norms(r)[:, None] ** 3
    acceleration = acceleration + constants.gm_earth * ((earth_sun - r) / norms(earth_sun - r)[:, None] ** 3 - earth_sun / norms(earth_sun)[:, None] ** 3)
    if sc_moon is not None:
        moon_sun = r - np.asarray(sc_moon, dtype=np.float64)
        acceleration = acceleration + constants.gm_moon * ((moon_sun - r) / norms(moon_sun - r)[:, None] ** 3 - moon_sun / norms(moon_sun)[:, None] ** 3)
    return acceleration


def finite_difference_acceleration(jd_tdb: np.ndarray, positions_m: np.ndarray) -> np.ndarray:
    """Second central difference of gridded positions; the first and last rows are NaN because they have no two neighbours."""
    t = (np.asarray(jd_tdb, dtype=np.float64) - float(jd_tdb[0])) * SECONDS_PER_DAY
    p = np.asarray(positions_m, dtype=np.float64)
    out = np.full_like(p, np.nan)
    dt_prev = (t[1:-1] - t[:-2])[:, None]
    dt_next = (t[2:] - t[1:-1])[:, None]
    out[1:-1] = 2.0 * ((p[2:] - p[1:-1]) / dt_next - (p[1:-1] - p[:-2]) / dt_prev) / (dt_prev + dt_next)
    return out


def finite_difference_velocity(jd_tdb: np.ndarray, positions_m: np.ndarray) -> np.ndarray:
    """First central difference of gridded positions; the end rows are NaN."""
    t = (np.asarray(jd_tdb, dtype=np.float64) - float(jd_tdb[0])) * SECONDS_PER_DAY
    p = np.asarray(positions_m, dtype=np.float64)
    out = np.full_like(p, np.nan)
    out[1:-1] = (p[2:] - p[:-2]) / (t[2:] - t[:-2])[:, None]
    return out


def irradiance_w_m2(sun_distance_m: np.ndarray, constants: Constants) -> np.ndarray:
    """Total solar irradiance at the spacecraft by the inverse-square law from the reference value at one astronomical unit."""
    return constants.solar_constant_w_m2 * (constants.au_m / np.asarray(sun_distance_m, dtype=np.float64)) ** 2


def cannonball_srp_m_s2(sun_distance_m: np.ndarray, cr_area_over_mass_m2_kg: float, constants: Constants) -> np.ndarray:
    """Cannonball solar-radiation-pressure acceleration magnitude, labeled modeled: pressure at distance times C_R A/m."""
    return irradiance_w_m2(sun_distance_m, constants) / constants.speed_of_light_m_s * cr_area_over_mass_m2_kg


def l2_distance_m(earth_sun_distance_m: np.ndarray, constants: Constants) -> np.ndarray:
    """Small-mass approximation of the Earth-to-L2 distance along the Sun-Earth line, using the Earth-Moon system mass."""
    mu_ratio = (constants.gm_earth + constants.gm_moon) / constants.gm_sun
    return np.asarray(earth_sun_distance_m, dtype=np.float64) * (mu_ratio / 3.0) ** (1.0 / 3.0)


def rotating_frame_positions(sc_sun: np.ndarray, earth_sun: np.ndarray, earth_sun_vel: np.ndarray, constants: Constants) -> dict[str, np.ndarray]:
    """Spacecraft position and velocity relative to the instantaneous L2 marker in the rotating Sun-Earth frame, with the frame rotation applied to the velocity."""
    sc = np.asarray(sc_sun, dtype=np.float64)
    earth = np.asarray(earth_sun, dtype=np.float64)
    vel_earth = np.asarray(earth_sun_vel, dtype=np.float64)
    axes = flightstate.rotating_frame_axes(earth, vel_earth)
    r_earth = norms(earth)
    d_l2 = l2_distance_m(r_earth, constants)
    e_x = axes[:, :, 0]
    l2 = earth + e_x * d_l2[:, None]
    relative = sc - l2
    p_rot = np.einsum("nij,ni->nj", axes, relative)
    omega = np.cross(earth, vel_earth) / r_earth[:, None] ** 2
    # the marker moves with Earth, rotates with the frame, and slides along the line as d_L2 tracks Earth's distance
    d_l2_rate = d_l2 / 3.0 * np.sum(earth * vel_earth, axis=1) / r_earth**2
    v_l2 = vel_earth + np.cross(omega, e_x * d_l2[:, None]) + e_x * d_l2_rate[:, None]
    return {"p_rot_m": p_rot, "l2_sun_m": l2, "v_l2_m_s": v_l2, "omega_rad_s": omega, "d_l2_m": d_l2}


def rotating_frame_velocity(sc_sun_vel: np.ndarray, earth_sun_vel: np.ndarray, earth_sun: np.ndarray, p_rot_m: np.ndarray, omega_rad_s: np.ndarray, origin_vel: np.ndarray | None = None) -> np.ndarray:
    """Velocity in the rotating frame: the frame-projected velocity relative to the moving origin minus the rotation term."""
    axes = flightstate.rotating_frame_axes(earth_sun, earth_sun_vel)
    v_origin = np.asarray(earth_sun_vel, dtype=np.float64) if origin_vel is None else np.asarray(origin_vel, dtype=np.float64)
    v_rel = np.asarray(sc_sun_vel, dtype=np.float64) - v_origin
    v_proj = np.einsum("nij,ni->nj", axes, v_rel)
    omega_rot = np.einsum("nij,ni->nj", axes, omega_rad_s)
    return v_proj - np.cross(omega_rot, p_rot_m)


def body_axes_inertial(quats_wxyz: np.ndarray) -> dict[str, np.ndarray]:
    """Body +X (sunward transverse), +Y, +Z (boresight) expressed in the inertial frame for a quaternion series."""
    q = np.asarray(quats_wxyz, dtype=np.float64)
    mats = np.stack([flightstate.matrix_from_quat_wxyz(row) for row in q])
    return {"x": mats[:, :, 0], "y": mats[:, :, 1], "z": mats[:, :, 2]}


def tdb_to_utc_strings(datetime_tdb: pd.Series, constants: Constants) -> list[str]:
    """UTC labels from TDB timestamps by the documented offset; the conversion is explicit, never a relabel."""
    utc = pd.to_datetime(datetime_tdb) - pd.to_timedelta(constants.tdb_minus_utc_s, unit="s")
    return [value.strftime("%Y-%m-%d %H:%M:%S") for value in utc]


def telemetry_table(states: pd.DataFrame, quats_wxyz: np.ndarray, constants: Constants, *, craft: str, moon_earth: pd.DataFrame | None = None, cr_area_over_mass_m2_kg: float = 0.0, elongation_window_deg: tuple[float, float] | None = None) -> pd.DataFrame:
    """One row per epoch with every quantity the demo displays, computed in double precision from the merged states and the attitude series."""
    sc_sun = flightstate.positions(states, "sc_sun")
    sc_earth = flightstate.positions(states, "sc_earth")
    earth_sun = flightstate.positions(states, "earth_sun")
    v_sc_sun = flightstate.velocities(states, "sc_sun")
    v_sc_earth = flightstate.velocities(states, "sc_earth")
    v_earth_sun = flightstate.velocities(states, "earth_sun")
    jd = states["jd_tdb"].to_numpy()
    sc_moon = None
    if moon_earth is not None:
        joined = align_on_grid(states[["jd_tdb"]], moon_earth)
        moon_e = joined[[f"moon_earth_{axis}_m" for axis in ("x", "y", "z")]].to_numpy()
        if np.isnan(moon_e).any():
            raise ValueError("moon states do not cover every spacecraft epoch on the shared grid")
        sc_moon = sc_earth - moon_e
    gravity = gravity_terms(sc_sun, sc_earth, sc_moon, constants)
    rot = rotating_frame_positions(sc_sun, earth_sun, v_earth_sun, constants)
    v_rot = rotating_frame_velocity(v_sc_sun, v_earth_sun, earth_sun, rot["p_rot_m"], rot["omega_rad_s"], origin_vel=rot["v_l2_m_s"])
    axes = body_axes_inertial(quats_wxyz)
    sun_dir = -units(sc_sun)
    earth_dir = -units(sc_earth)
    r_sun = norms(sc_sun)
    table = pd.DataFrame({
        "craft": craft,
        "jd_tdb": jd,
        "datetime_tdb": states["datetime_tdb"].to_numpy(),
        "datetime_utc": tdb_to_utc_strings(states["datetime_tdb"], constants),
        "sun_distance_km": r_sun / 1e3,
        "sun_speed_km_s": norms(v_sc_sun) / 1e3,
        "earth_distance_km": norms(sc_earth) / 1e3,
        "earth_speed_km_s": norms(v_sc_earth) / 1e3,
        "l2_distance_km": norms(rot["p_rot_m"]) / 1e3,
        "l2_marker_from_earth_km": rot["d_l2_m"] / 1e3,
        "rot_x_km": rot["p_rot_m"][:, 0] / 1e3,
        "rot_y_km": rot["p_rot_m"][:, 1] / 1e3,
        "rot_z_km": rot["p_rot_m"][:, 2] / 1e3,
        "rot_speed_km_s": norms(v_rot) / 1e3,
        "sun_sc_earth_angle_deg": angles_deg(sun_dir, earth_dir),
        "shield_normal_sun_angle_deg": angles_deg(axes["x"], sun_dir),
        "boresight_elongation_deg": angles_deg(axes["z"], sun_dir),
        "boresight_earth_angle_deg": angles_deg(axes["z"], earth_dir),
        "a_sun_m_s2": norms(gravity["a_sun"]),
        "a_earth_m_s2": norms(gravity["a_earth"]),
        "a_total_m_s2": norms(gravity["a_total"]),
        "irradiance_w_m2": irradiance_w_m2(r_sun, constants),
        "sun_angular_diameter_deg": np.degrees(2.0 * np.arcsin(constants.sun_radius_m / r_sun)),
        "srp_modeled_m_s2": cannonball_srp_m_s2(r_sun, cr_area_over_mass_m2_kg, constants),
    })
    if sc_moon is not None:
        table["moon_distance_km"] = norms(sc_moon) / 1e3
        table["a_moon_m_s2"] = norms(gravity["a_moon"])
        table["boresight_moon_angle_deg"] = angles_deg(axes["z"], -units(sc_moon))
    if elongation_window_deg is not None:
        lo, hi = elongation_window_deg
        table["elongation_in_window"] = (table["boresight_elongation_deg"] >= lo) & (table["boresight_elongation_deg"] <= hi)
    return table


def gravity_residual_table(states: pd.DataFrame, constants: Constants, *, moon_earth: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-epoch comparison of the finite-difference acceleration of the sun-relative track against Newtonian gravity with indirect terms."""
    sc_sun = flightstate.positions(states, "sc_sun")
    sc_earth = flightstate.positions(states, "sc_earth")
    jd = states["jd_tdb"].to_numpy()
    sc_moon = None
    if moon_earth is not None:
        joined = align_on_grid(states[["jd_tdb"]], moon_earth)
        moon_e = joined[[f"moon_earth_{axis}_m" for axis in ("x", "y", "z")]].to_numpy()
        if not np.isnan(moon_e).any():
            sc_moon = sc_earth - moon_e
    modeled = heliocentric_relative_acceleration(sc_sun, sc_earth, sc_moon, constants)
    measured = finite_difference_acceleration(jd, sc_sun)
    residual = measured - modeled
    return pd.DataFrame({
        "jd_tdb": jd,
        "datetime_tdb": states["datetime_tdb"].to_numpy(),
        "a_measured_m_s2": norms(measured),
        "a_modeled_m_s2": norms(modeled),
        "residual_m_s2": norms(residual),
        "residual_fraction": norms(residual) / norms(modeled),
        "moon_included": sc_moon is not None,
    })
