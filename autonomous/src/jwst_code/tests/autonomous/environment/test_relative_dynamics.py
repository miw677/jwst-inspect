"""Tests corresponding to autonomous/environment/relative_dynamics.py."""

from autonomous.environment.relative_dynamics import compare_trajectories
from autonomous.environment.relative_dynamics import cw_acceleration
from autonomous.environment.relative_dynamics import cw_closed_form
from autonomous.environment.relative_dynamics import mean_motion_from_period
from autonomous.environment.relative_dynamics import rk4_trajectory
from autonomous.environment.relative_dynamics import SUN_EARTH_L2_C2
from autonomous.environment.relative_dynamics import SUN_EARTH_L2_MEAN_MOTION_RADPS
from autonomous.environment.relative_dynamics import l2_coefficient
from autonomous.environment.relative_dynamics import linear_closed_form
from autonomous.environment.relative_dynamics import stiffness
from autonomous.environment.relative_dynamics import system_matrix
import numpy as np
import pytest

LEO_N = mean_motion_from_period(5554.0)  # ~92.6 min orbit: strong CW coupling, a demanding check
L2_N = mean_motion_from_period(182.6 * 86400)  # ~6-month halo period, recorded here only as a test value


def test_cw_terms_match_the_textbook_equations():
    n = 0.001
    state = np.array([10.0, -4.0, 3.0, 0.2, -0.1, 0.05])
    expected = [3 * n * n * 10 + 2 * n * -0.1, -2 * n * 0.2, -n * n * 3]
    np.testing.assert_allclose(cw_acceleration(state, n), expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(cw_acceleration(state, 0.0), 0.0)
    for bad in (np.zeros(5), np.full(6, np.nan)):
        with pytest.raises(ValueError):
            cw_acceleration(bad, n)
    with pytest.raises(ValueError):
        cw_acceleration(state, -1.0)


@pytest.mark.parametrize("n", [LEO_N, L2_N])
def test_rk4_matches_the_closed_form_cw_solution(n):
    state0 = np.array([25.0, 5.0, -3.0, -0.05, 0.02, 0.01])
    dt, steps = 1.0, 3000
    trajectory = rk4_trajectory(state0, n=n, dt_s=dt, steps=steps)
    assert trajectory.shape == (steps + 1, 6)
    for index in (0, 777, steps):
        np.testing.assert_allclose(trajectory[index], cw_closed_form(state0, n, index * dt), rtol=0, atol=1e-8)


def test_closed_form_is_periodic_for_the_drift_free_initial_condition():
    x0 = 25.0
    state0 = np.array([x0, 0.0, 0.0, 0.0, -2 * LEO_N * x0, 0.0])  # y' = -2 n x removes secular drift
    period = 2 * np.pi / LEO_N
    np.testing.assert_allclose(cw_closed_form(state0, LEO_N, period), state0, atol=1e-9)


def test_zero_rate_with_constant_thrust_is_exact_ballistic_motion():
    state0 = np.array([30.0, 0.0, 0.0, -0.1, 0.0, 0.0])
    accel = np.array([0.002, -0.001, 0.0])
    trajectory = rk4_trajectory(state0, n=0.0, dt_s=0.1, steps=500, control=lambda t, s: accel)
    t = 50.0
    np.testing.assert_allclose(trajectory[-1, :3], state0[:3] + state0[3:] * t + 0.5 * accel * t * t, atol=1e-10)
    np.testing.assert_allclose(cw_closed_form(state0, 0.0, t)[:3], state0[:3] + state0[3:] * t)


def test_drift_comparison_reports_final_rms_max_and_path_length():
    reference = np.column_stack([np.linspace(0, 55.5, 556), np.zeros(556), np.zeros(556)])
    measured = reference + np.column_stack([np.zeros(556), np.linspace(0, 0.29, 556), np.zeros(556)])
    result = compare_trajectories(measured, reference)
    assert result["final_drift_m"] == pytest.approx(0.29)
    assert result["max_error_m"] == pytest.approx(0.29)
    assert result["reference_path_length_m"] == pytest.approx(55.5)
    assert 0 < result["rms_error_m"] < 0.29 and result["samples"] == 556
    with pytest.raises(ValueError):
        compare_trajectories(measured[:-1], reference)


def test_invalid_integrator_settings_are_rejected():
    for kwargs in ({"dt_s": 0.0, "steps": 1}, {"dt_s": 1.0, "steps": -1}, {"dt_s": 1.0, "steps": 1.5}):
        with pytest.raises(ValueError):
            rk4_trajectory(np.zeros(6), n=LEO_N, **kwargs)
    with pytest.raises(ValueError):
        mean_motion_from_period(0.0)


def test_control_callback_receives_stage_times_and_states():
    """RK4 evaluates the applied acceleration at t, t + dt/2 and t + dt; a ramp a = c t is integrated exactly."""
    c, dt, steps = 0.003, 0.5, 40
    calls = []

    def ramp(t, value):
        calls.append((t, value.copy()))
        return np.array([c * t, 0.0, 0.0])

    trajectory = rk4_trajectory(np.zeros(6), n=0.0, dt_s=dt, steps=steps, control=ramp)
    t_end = dt * steps
    np.testing.assert_allclose(trajectory[-1, [0, 3]], [c * t_end ** 3 / 6, c * t_end ** 2 / 2], rtol=1e-12)
    assert len(calls) == 4 * steps
    assert [t for t, _ in calls[:4]] == [0.0, dt / 2, dt / 2, dt]
    assert all(state.shape == (6,) for _, state in calls)


# --- Sun-Earth L2 linearisation --------------------------------------------------------------------------------
def test_l2_coefficient_and_rate_match_the_published_values():
    """c2 from the mass ratio reproduces Richardson (1980): 3.9405 at Sun-Earth L2, 3.1904 at Earth-Moon L2."""
    assert SUN_EARTH_L2_C2 == pytest.approx(3.9405, abs=1e-4)
    assert l2_coefficient(0.012150585) == pytest.approx(3.1904, abs=1e-3)
    assert SUN_EARTH_L2_MEAN_MOTION_RADPS == pytest.approx(1.99099e-7, rel=1e-5)
    for bad in (0.0, 0.5, float("nan")):
        with pytest.raises(ValueError):
            l2_coefficient(bad)


def test_c2_of_one_is_exactly_cw_and_l2_terms_match_the_equations():
    n, c2 = 0.001, SUN_EARTH_L2_C2
    state = np.array([10.0, -4.0, 3.0, 0.2, -0.1, 0.05])
    assert stiffness(1.0) == (3.0, 0.0, -1.0)
    np.testing.assert_array_equal(cw_acceleration(state, n, 1.0), cw_acceleration(state, n))
    expected = [(1 + 2 * c2) * n * n * 10 + 2 * n * -0.1, (1 - c2) * n * n * -4 - 2 * n * 0.2, -c2 * n * n * 3]
    np.testing.assert_allclose(cw_acceleration(state, n, c2), expected, rtol=0, atol=1e-15)
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            cw_acceleration(state, n, bad)


def test_l2_eigenvalues_are_a_saddle_and_two_oscillations():
    """In units of n: in-plane roots of l^4 + (2 - c2) l^2 + (1 + 2 c2)(1 - c2) = 0, out-of-plane frequency sqrt(c2)."""
    c2 = SUN_EARTH_L2_C2
    values = np.linalg.eigvals(system_matrix(1.0, c2))
    for value in values:
        in_plane = value ** 4 + (2 - c2) * value ** 2 + (1 + 2 * c2) * (1 - c2)
        out_of_plane = value ** 2 + c2
        assert min(abs(in_plane), abs(out_of_plane)) < 1e-9
    real = sorted(v.real for v in values if abs(v.imag) < 1e-12)
    assert len(real) == 2 and real[0] == pytest.approx(-real[1]) and real[1] > 2.0  # unstable, about 2.53 n
    frequencies = [abs(v.imag) for v in values if abs(v.real) < 1e-12]
    assert len(frequencies) == 4 and min(abs(f - np.sqrt(c2)) for f in frequencies) < 1e-12


@pytest.mark.parametrize("n", [LEO_N, SUN_EARTH_L2_MEAN_MOTION_RADPS])
def test_rk4_matches_the_l2_closed_form(n):
    state0 = np.array([25.0, 5.0, -3.0, -0.05, 0.02, 0.01])
    dt, steps = 1.0, 3000
    trajectory = rk4_trajectory(state0, n=n, c2=SUN_EARTH_L2_C2, dt_s=dt, steps=steps)
    for index in (0, 777, steps):
        exact = linear_closed_form(state0, n, index * dt, SUN_EARTH_L2_C2)
        np.testing.assert_allclose(trajectory[index], exact, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(linear_closed_form(state0, LEO_N, 600.0), cw_closed_form(state0, LEO_N, 600.0))
    scipy_linalg = pytest.importorskip("scipy.linalg")
    expm = scipy_linalg.expm(system_matrix(n, SUN_EARTH_L2_C2) * 1234.0) @ state0
    np.testing.assert_allclose(linear_closed_form(state0, n, 1234.0, SUN_EARTH_L2_C2), expm, rtol=1e-9, atol=1e-9)


def test_l2_forces_are_tiny_at_the_true_rate():
    """At L2 the gradient at 30 m is about 1e-11 m/s^2: a few tenths of a millimetre over an 800 s flight."""
    n = SUN_EARTH_L2_MEAN_MOTION_RADPS
    acceleration = cw_acceleration(np.array([30.0, 0, 0, 0, 0, 0]), n, SUN_EARTH_L2_C2)
    assert 1e-11 < acceleration[0] < 1.2e-11
    drift = linear_closed_form(np.array([30.0, 0, 0, 0, 0, 0]), n, 800.0, SUN_EARTH_L2_C2)[0] - 30.0
    assert 1e-6 < drift < 1e-5
