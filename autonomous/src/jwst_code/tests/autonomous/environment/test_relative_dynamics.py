"""Tests corresponding to autonomous/environment/relative_dynamics.py."""

from autonomous.environment.relative_dynamics import compare_trajectories
from autonomous.environment.relative_dynamics import cw_acceleration
from autonomous.environment.relative_dynamics import cw_closed_form
from autonomous.environment.relative_dynamics import mean_motion_from_period
from autonomous.environment.relative_dynamics import rk4_trajectory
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
