"""Predictive dynamics: interpolation, propagation, radiation pressure, and the wheel-bus integrator."""

import numpy as np
import pytest

from dtlib import dynamics, flightstate


def test_hermite_reproduces_a_cubic_and_refuses_extrapolation():
    jd = np.linspace(2461293.5, 2461294.5, 9)
    t = (jd - jd[0]) * dynamics.SECONDS_PER_DAY
    coefficients = np.array([[1e3, -2e2, 3e-3, -1e-8], [5e2, 1e2, -2e-3, 2e-8], [0.0, 50.0, 1e-3, -3e-8]])
    positions = np.stack([c[0] + c[1] * t + c[2] * t**2 + c[3] * t**3 for c in coefficients], axis=1)
    velocities = np.stack([c[1] + 2 * c[2] * t + 3 * c[3] * t**2 for c in coefficients], axis=1)
    ephemeris = dynamics.HermiteEphemeris(jd, positions, velocities)
    probe = 0.37 * t[-1]
    truth = np.array([c[0] + c[1] * probe + c[2] * probe**2 + c[3] * probe**3 for c in coefficients])
    assert np.allclose(ephemeris(probe), truth, rtol=1e-12, atol=1e-6)
    with pytest.raises(ValueError, match="coverage"):
        ephemeris(t[-1] + 10.0)


def test_two_body_circular_orbit_stays_circular():
    mu = 1.32712440041279419e20
    radius = 1.496e11
    speed = np.sqrt(mu / radius)
    period = 2 * np.pi * radius / speed
    rhs = dynamics.heliocentric_rhs(mu, [])
    times = np.linspace(0.0, period, 25)
    states = dynamics.propagate(rhs, [radius, 0, 0, 0, speed, 0], (0.0, period), times, rtol=1e-12, atol_pos_m=1e-3, atol_vel_m_s=1e-9, max_step_s=period / 50)
    radii = np.linalg.norm(states[:, :3], axis=1)
    assert np.max(np.abs(radii - radius)) < 1.0
    # After one period the craft returns to its start within metres.
    assert np.linalg.norm(states[-1, :3] - np.array([radius, 0, 0])) < 50.0


def test_vanishing_perturber_matches_two_body():
    mu = 1.0
    rhs_clean = dynamics.heliocentric_rhs(mu, [])
    jd = np.linspace(2461293.5, 2461294.5, 5)
    body = dynamics.HermiteEphemeris(jd, np.tile([10.0, 0.0, 0.0], (5, 1)), np.zeros((5, 3)))
    rhs_perturbed = dynamics.heliocentric_rhs(mu, [(1e-30, body)])
    state = np.array([1.0, 0.2, -0.1, 0.05, 1.0, 0.0])
    assert np.allclose(rhs_clean(100.0, state), rhs_perturbed(100.0, state), atol=1e-25)


def test_cannonball_srp_points_away_from_the_sun():
    au = 149597870700.0
    acceleration = dynamics.cannonball_srp(1361.0, au, cr_area_over_mass_m2_kg=1.5 * 200.0 / 6161.0)
    a = acceleration(0.0, np.array([au, 0.0, 0.0]), np.zeros(3))
    assert a[0] > 0 and abs(a[1]) < 1e-20 and abs(a[2]) < 1e-20
    # The magnitude is pressure times the effective area over mass: order 2e-7 m/s^2 for these illustrative values.
    assert np.isclose(np.linalg.norm(a), 1361.0 / 299792458.0 * 1.5 * 200.0 / 6161.0, rtol=1e-12)


def test_faceted_srp_absorber_and_mirror_limits():
    sun = np.array([0.0, 0.0, 1.0])
    facet = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    pressure = 4.54e-6
    absorber = dynamics.faceted_srp(facet, sun, pressure_pa=pressure, specular=0.0, diffuse=0.0, com_m=np.zeros(3))
    assert np.allclose(absorber["force_n"], [0.0, 0.0, -pressure * 0.5], atol=1e-18)
    mirror = dynamics.faceted_srp(facet, sun, pressure_pa=pressure, specular=1.0, diffuse=0.0, com_m=np.zeros(3))
    assert np.allclose(mirror["force_n"], [0.0, 0.0, -2.0 * pressure * 0.5], atol=1e-18)
    # A facet whose winding normal faces away from the sun is unlit.
    flipped = facet[:, ::-1]
    dark = dynamics.faceted_srp(flipped, sun, pressure_pa=pressure, specular=0.0, diffuse=0.0, com_m=np.zeros(3))
    assert dark["lit_facets"] == 0 and np.allclose(dark["force_n"], 0.0)


def test_faceted_srp_torque_about_offset_com():
    sun = np.array([0.0, 0.0, 1.0])
    facet = np.array([[[1.0, -0.05, 0.0], [1.1, -0.05, 0.0], [1.05, 0.05, 0.0]]])
    result = dynamics.faceted_srp(facet, sun, pressure_pa=1.0, specular=0.0, diffuse=0.0, com_m=np.zeros(3))
    lever = facet[0].mean(axis=0)
    expected = np.cross(lever, result["force_n"])
    assert np.allclose(result["torque_nm"], expected, atol=1e-15)


def test_principal_inertia_orders_and_guards():
    values, axes = dynamics.principal_inertia(np.diag([44188.0, 65969.0, 47500.0]))
    assert np.allclose(sorted(values), values)
    assert np.isclose(np.linalg.det(axes), 1.0, atol=1e-12)
    with pytest.raises(ValueError, match="principal-moment"):
        dynamics.principal_inertia(np.diag([1.0, 1.0, 5.0]))


def test_wheel_bus_conserves_momentum_without_external_torque():
    inertia = np.diag([44188.0, 65969.0, 47500.0])
    axes = np.eye(3)
    wheel_inertias = np.array([0.15, 0.15, 0.15])
    state = {"q_ib": np.array([1.0, 0.0, 0.0, 0.0]), "omega_body": np.array([0.002, -0.001, 0.0015]), "wheel_rates": np.array([50.0, -30.0, 10.0])}
    h0 = dynamics.total_angular_momentum_inertial(state, inertia=inertia, wheel_axes=axes, wheel_inertias=wheel_inertias)
    motor = np.array([0.05, -0.02, 0.01])
    for _ in range(2000):
        state = dynamics.wheel_bus_step(state, inertia=inertia, wheel_axes=axes, wheel_inertias=wheel_inertias, motor_torque_nm=motor, external_torque_nm=np.zeros(3), dt_s=0.05)
    h1 = dynamics.total_angular_momentum_inertial(state, inertia=inertia, wheel_axes=axes, wheel_inertias=wheel_inertias)
    # Wheel motor torque is internal: total inertial angular momentum survives 100 seconds of actuation.
    assert np.linalg.norm(h1 - h0) / np.linalg.norm(h0) < 1e-6


def test_wheel_acceleration_produces_opposite_bus_response():
    inertia = np.diag([1000.0, 1200.0, 900.0])
    axes = np.eye(3)
    wheel_inertias = np.array([0.2, 0.2, 0.2])
    state = {"q_ib": np.array([1.0, 0.0, 0.0, 0.0]), "omega_body": np.zeros(3), "wheel_rates": np.zeros(3)}
    motor = np.array([0.1, 0.0, 0.0])
    for _ in range(200):
        state = dynamics.wheel_bus_step(state, inertia=inertia, wheel_axes=axes, wheel_inertias=wheel_inertias, motor_torque_nm=motor, external_torque_nm=np.zeros(3), dt_s=0.05)
    h_wheel = wheel_inertias[0] * state["wheel_rates"][0]
    h_bus = inertia[0, 0] * state["omega_body"][0]
    assert state["wheel_rates"][0] > 0
    assert state["omega_body"][0] < 0
    # Total momentum I w + G D Omega started at zero and must stay there through pure wheel actuation.
    assert np.isclose(h_bus + h_wheel, 0.0, atol=1e-8)


def test_pd_slew_converges_to_target():
    inertia = np.diag([44188.0, 65969.0, 47500.0])
    axes = np.eye(3)
    wheel_inertias = np.array([0.15, 0.15, 0.15])
    target_matrix = flightstate.matrix_from_quat_wxyz(flightstate.quat_wxyz_from_matrix(np.array([[np.cos(0.2), -np.sin(0.2), 0], [np.sin(0.2), np.cos(0.2), 0], [0, 0, 1.0]])))
    q_target = flightstate.quat_wxyz_from_matrix(target_matrix)
    controller = dynamics.pd_slew(q_target, kp=80.0, kd=4000.0, max_torque_nm=0.2)
    state = {"q_ib": np.array([1.0, 0.0, 0.0, 0.0]), "omega_body": np.zeros(3), "wheel_rates": np.zeros(3)}
    for _ in range(12000):
        state = dynamics.wheel_bus_step(state, inertia=inertia, wheel_axes=axes, wheel_inertias=wheel_inertias, motor_torque_nm=controller(state), external_torque_nm=np.zeros(3), dt_s=0.25)
    error_deg = np.degrees(np.linalg.norm(dynamics.quat_error_vector(state["q_ib"], q_target)))
    assert error_deg < 0.05
    assert np.linalg.norm(state["omega_body"]) < 1e-5
