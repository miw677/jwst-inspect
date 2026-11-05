"""Telemetry math on synthetic two-body data: finite differences recover Kepler gravity, the rotating frame pins L2 on the Sun-Earth line, angles and irradiance follow their definitions."""

import numpy as np
import pandas as pd

from dtlib import demotelemetry, flightstate

C = demotelemetry.Constants()


def circular_orbit(gm: float, radius_m: float, jd0: float, hours: int, step_h: float = 6.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    omega = np.sqrt(gm / radius_m**3)
    t = np.arange(hours / step_h + 1) * step_h * 3600.0
    pos = np.column_stack((radius_m * np.cos(omega * t), radius_m * np.sin(omega * t), np.zeros_like(t)))
    vel = np.column_stack((-radius_m * omega * np.sin(omega * t), radius_m * omega * np.cos(omega * t), np.zeros_like(t)))
    return jd0 + t / 86400.0, pos, vel


def states_frame(jd: np.ndarray, sc_sun: np.ndarray, v_sc_sun: np.ndarray, earth_sun: np.ndarray, v_earth_sun: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"jd_tdb": jd, "datetime_tdb": pd.to_datetime("2026-01-01") + pd.to_timedelta((jd - jd[0]) * 86400.0, unit="s")})
    for prefix, p, v in (("sc_sun", sc_sun, v_sc_sun), ("earth_sun", earth_sun, v_earth_sun), ("sc_earth", sc_sun - earth_sun, v_sc_sun - v_earth_sun)):
        for i, axis in enumerate("xyz"):
            frame[f"{prefix}_{axis}_m"] = p[:, i]
            frame[f"{prefix}_v{axis}_m_s"] = v[:, i]
    return frame


def test_finite_difference_recovers_kepler_gravity():
    jd, pos, vel = circular_orbit(C.gm_sun, C.au_m, 2461000.5, hours=24 * 10)
    measured = demotelemetry.finite_difference_acceleration(jd, pos)
    expected = -C.gm_sun * pos / np.linalg.norm(pos, axis=1)[:, None] ** 3
    inner = slice(1, -1)
    rel = np.linalg.norm(measured[inner] - expected[inner], axis=1) / np.linalg.norm(expected[inner], axis=1)
    # the second central difference of a 6 h grid on a one-year orbit carries a truncation error of order (omega h)^2 / 12
    omega_h = np.sqrt(C.gm_sun / C.au_m**3) * 21600.0
    assert rel.max() < omega_h**2
    assert np.isnan(measured[0]).all() and np.isnan(measured[-1]).all()
    fd_vel = demotelemetry.finite_difference_velocity(jd, pos)
    assert np.allclose(fd_vel[inner], vel[inner], rtol=omega_h**2)


def test_heliocentric_relative_acceleration_matches_direct_sum_without_perturbers():
    jd, pos, _ = circular_orbit(C.gm_sun, C.au_m, 2461000.5, hours=48)
    earth = pos.copy()
    sc = pos + np.array([1.5e9, 0.0, 0.0])
    modeled = demotelemetry.heliocentric_relative_acceleration(sc, sc - earth, None, C)
    direct = -C.gm_sun * sc / np.linalg.norm(sc, axis=1)[:, None] ** 3
    indirect_earth = C.gm_earth * ((earth - sc) / np.linalg.norm(earth - sc, axis=1)[:, None] ** 3 - earth / np.linalg.norm(earth, axis=1)[:, None] ** 3)
    assert np.allclose(modeled, direct + indirect_earth, rtol=1e-12, atol=1e-20)


def test_gravity_terms_magnitudes_near_l2():
    sc_sun = np.array([[C.au_m + 1.5e9, 0.0, 0.0]])
    sc_earth = np.array([[1.5e9, 0.0, 0.0]])
    terms = demotelemetry.gravity_terms(sc_sun, sc_earth, None, C)
    assert np.isclose(np.linalg.norm(terms["a_sun"][0]), C.gm_sun / (C.au_m + 1.5e9) ** 2)
    assert np.isclose(np.linalg.norm(terms["a_earth"][0]), C.gm_earth / 1.5e9**2)
    assert terms["a_sun"][0, 0] < 0 and terms["a_earth"][0, 0] < 0


def test_rotating_frame_places_l2_on_the_sun_earth_line():
    jd, earth, v_earth = circular_orbit(C.gm_sun, C.au_m, 2461000.5, hours=24)
    d_l2 = demotelemetry.l2_distance_m(np.linalg.norm(earth, axis=1), C)
    sc = earth * (1.0 + d_l2[:, None] / np.linalg.norm(earth, axis=1)[:, None])
    rot = demotelemetry.rotating_frame_positions(sc, earth, v_earth, C)
    assert np.allclose(rot["p_rot_m"], 0.0, atol=1e-3)
    assert np.allclose(rot["d_l2_m"], C.au_m * ((C.gm_earth + C.gm_moon) / C.gm_sun / 3.0) ** (1.0 / 3.0))
    assert np.isclose(np.linalg.norm(rot["omega_rad_s"][0]), np.sqrt(C.gm_sun / C.au_m**3), rtol=1e-9)
    # a spacecraft riding exactly on L2 of a circular orbit has no rotating-frame velocity
    v_sc = v_earth * (1.0 + d_l2[:, None] / np.linalg.norm(earth, axis=1)[:, None])
    v_rot = demotelemetry.rotating_frame_velocity(v_sc, v_earth, earth, rot["p_rot_m"], rot["omega_rad_s"], origin_vel=rot["v_l2_m_s"])
    assert np.allclose(v_rot, 0.0, atol=1e-6)
    # subtracting Earth's velocity instead of the marker's leaves exactly omega times d_L2 along track
    v_wrong = demotelemetry.rotating_frame_velocity(v_sc, v_earth, earth, rot["p_rot_m"], rot["omega_rad_s"])
    assert np.allclose(np.linalg.norm(v_wrong, axis=1), np.linalg.norm(rot["omega_rad_s"], axis=1) * rot["d_l2_m"], rtol=1e-9)


def test_angles_irradiance_and_srp():
    a = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    b = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    assert np.allclose(demotelemetry.angles_deg(a, b), [90.0, 45.0])
    assert np.isclose(demotelemetry.irradiance_w_m2(np.array([C.au_m]), C)[0], C.solar_constant_w_m2)
    assert np.isclose(demotelemetry.irradiance_w_m2(np.array([2.0 * C.au_m]), C)[0], C.solar_constant_w_m2 / 4.0)
    srp = demotelemetry.cannonball_srp_m_s2(np.array([C.au_m]), 1.5 * 200.0 / 6000.0, C)[0]
    assert np.isclose(srp, C.solar_constant_w_m2 / C.speed_of_light_m_s * 0.05)


def test_telemetry_table_rows_and_sun_angles():
    jd, earth, v_earth = circular_orbit(C.gm_sun, C.au_m, 2461000.5, hours=24)
    offset = np.array([1.5e9, 0.0, 0.0])
    sc = earth + offset
    v_sc = v_earth.copy()
    states = states_frame(jd, sc, v_sc, earth, v_earth)
    sun_dirs = -sc / np.linalg.norm(sc, axis=1)[:, None]
    target = flightstate.radec_unit(270.0, 66.5607206)
    quats, elongations = flightstate.attitude_series(sun_dirs, flightstate.equatorial_to_ecliptic_matrix(23.4392794444) @ target, 0.0)
    table = demotelemetry.telemetry_table(states, quats, C, craft="Test", cr_area_over_mass_m2_kg=0.05, elongation_window_deg=(85.0, 135.0))
    assert len(table) == len(jd) and set(table["craft"]) == {"Test"}
    assert np.allclose(table["boresight_elongation_deg"], elongations, atol=1e-9)
    # the constructed frame puts the sunward body axis in the sun-target plane on the sun side, so its sun angle is elongation minus 90
    assert np.allclose(table["shield_normal_sun_angle_deg"], np.abs(elongations - 90.0), atol=1e-9)
    assert np.allclose(table["sun_distance_km"], np.linalg.norm(sc, axis=1) / 1e3)
    assert (table["a_sun_m_s2"] > table["a_earth_m_s2"]).all()
    assert table["datetime_utc"].iloc[0] == "2025-12-31 23:58:50"
