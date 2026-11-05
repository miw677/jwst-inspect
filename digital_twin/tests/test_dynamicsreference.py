"""G1-22 dynamics reference arithmetic: the cancellation-free gravity difference, analytic limits, burns, torque-free rotation, frame-rate terms, the scorer and the leapseconds formula."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from dtlib import dynamicsreference as dr

AU = 149597870700.0
GM_SUN = 1.32712440041279419e20
GM_EARTH = 3.98600435507e14
LSK_SNIPPET = """
\\begindata
DELTET/DELTA_T_A       =   32.184
DELTET/K               =    1.657D-3
DELTET/EB              =    1.671D-2
DELTET/M               = (  6.239996D0   1.99096871D-7 )
DELTET/DELTA_AT        = ( 10,   @1972-JAN-1
                           36,   @2015-JUL-1
                           37,   @2017-JAN-1 )
\\begintext
"""


def l2_window(knots: int = 13, step_s: float = 600.0) -> dr.Window:
    """A synthetic window near L2: the Sun at the origin, the target 1.01 AU out moving along +y, the Earth 1.5e6 km sunward of it."""
    t = (np.arange(knots) - knots // 2) * step_s
    target_v = np.array([0.0, 29.8e3, 0.0])
    target = np.array([1.01 * AU, 0.0, 0.0])[None] + t[:, None] * target_v[None]
    earth = target - np.array([1.5e9, 0.0, 0.0])[None]
    earth_v = np.repeat(np.array([[0.0, 29.5e3, 0.0]]), knots, axis=0)
    pos = np.stack([np.zeros((knots, 3)), earth])
    vel = np.stack([np.zeros((knots, 3)), earth_v])
    return dr.Window(craft="TEST", epoch_jd_tdb=2461300.5, t_knots_s=t, target_pos=target, target_vel=np.repeat(target_v[None], knots, axis=0), bodies=("Sun", "Earth"),
                     gm=np.array([GM_SUN, GM_EARTH]), body_pos=pos, body_vel=vel, earth_index=1, sun_index=0)


def case(**kw) -> dr.Case:
    base = {"case_id": "c0", "craft": "TEST", "window": 0, "rho0_m": (25.0, -10.0, 4.0), "v0_m_s": (0.01, 0.02, -0.005), "mass0_kg": 162.0, "k_srp": 0.0, "a_ng_target_m_s2": (0.0, 0.0, 0.0)}
    base.update(kw)
    return dr.Case(**base)


def test_battin_f_is_the_exact_power_without_cancellation() -> None:
    q = np.array([-0.5, -1e-3, 0.3, 2.0])
    assert np.allclose(dr.battin_f(q), (1.0 + q) ** 1.5 - 1.0, rtol=1e-14)
    tiny = 1e-15
    assert dr.battin_f(np.array([tiny]))[0] == pytest.approx(1.5 * tiny, rel=1e-12)


def test_the_closed_form_difference_matches_extended_precision_and_the_tidal_tensor() -> None:
    d = np.array([[-1.51e11, 2.0e8, -1.0e7], [-1.5e9, 3.0e7, 1.0e6]])
    gm = np.array([GM_SUN, GM_EARTH])
    rho = np.array([30.0, -12.0, 5.0])
    exact = dr.differential_gravity(rho, d, gm)
    assert np.allclose(exact, dr.differential_gravity_longdouble(rho, d, gm), rtol=1e-9, atol=0.0)
    linear = dr.tidal_tensor(d, gm) @ rho
    assert np.linalg.norm(exact - linear) < 1e-6 * np.linalg.norm(exact)


def test_forces_off_is_a_straight_line_and_zero_input_stays_zero() -> None:
    w = l2_window()
    t = np.linspace(0.0, 3000.0, 31)
    y = dr.propagate_relative(w, case(gravity=False, srp=False), t, rtol=1e-12, atol_pos_m=1e-12, atol_vel_m_s=1e-15, max_step_s=600.0)
    expected = np.array((25.0, -10.0, 4.0))[None] + t[:, None] * np.array((0.01, 0.02, -0.005))[None]
    assert np.abs(y[:, :3] - expected).max() < 1e-12
    still = dr.propagate_relative(w, case(gravity=False, srp=False, rho0_m=(0.0, 0.0, 0.0), v0_m_s=(0.0, 0.0, 0.0)), t, rtol=1e-12, atol_pos_m=1e-12, atol_vel_m_s=1e-15, max_step_s=600.0)
    assert np.abs(still[:, :6]).max() == 0.0


def test_a_finite_burn_follows_the_rocket_equation_and_an_impulse_adds_its_delta_v() -> None:
    w = l2_window()
    exhaust = 60.0 * 9.80665
    burn = dr.Burn(kind="finite", t_on_s=300.0, duration_s=400.0, force_n=(0.0, 0.1, 0.0), exhaust_speed_m_s=exhaust)
    t = np.array([0.0, 300.0, 700.0, 1500.0])
    y = dr.propagate_relative(w, case(gravity=False, srp=False, v0_m_s=(0.0, 0.0, 0.0), burn=burn), t, rtol=1e-13, atol_pos_m=1e-12, atol_vel_m_s=1e-15, max_step_s=60.0)
    speed, distance = dr.tsiolkovsky(0.1, 162.0, exhaust, np.array([400.0]))
    assert y[2, 4] == pytest.approx(speed[0], rel=1e-10)
    assert y[2, 1] - y[1, 1] == pytest.approx(distance[0], rel=1e-9)
    assert y[3, 6] == pytest.approx(162.0 - 0.1 / exhaust * 400.0, rel=1e-12)
    assert dr.burn_duration_for(float(speed[0]), 0.1, 162.0, exhaust) == pytest.approx(400.0, rel=1e-10)
    kick = dr.Burn(kind="impulsive", t_on_s=600.0, duration_s=0.0, delta_v_m_s=(0.0, 0.0, 0.01))
    z = dr.propagate_relative(w, case(gravity=False, srp=False, v0_m_s=(0.0, 0.0, 0.0), burn=kick), np.array([0.0, 600.0, 1600.0]), rtol=1e-12, atol_pos_m=1e-12, atol_vel_m_s=1e-15, max_step_s=60.0)
    assert z[2, 2] - z[1, 2] == pytest.approx(10.0, rel=1e-12)


def test_the_numpy_fixed_step_twin_converges_to_the_adaptive_reference() -> None:
    w = l2_window()
    c = case(k_srp=dr.srp_coefficient(1361.0, AU, 1.3, 4.5, 162.0), a_ng_target_m_s2=(1e-7, 0.0, 0.0))
    t = np.arange(0.0, 1201.0, 60.0)
    ref = dr.propagate_relative(w, c, t, rtol=1e-13, atol_pos_m=1e-12, atol_vel_m_s=1e-15, max_step_s=600.0)
    batch = dr.Batch.build([w], [c])
    rk4 = dr.fixed_step_numpy(batch, 10.0, 120, 6, "rk4")
    assert np.abs(rk4[:, 0, :3] - ref[:, :3]).max() < 1e-9
    euler = [np.abs(dr.fixed_step_numpy(dr.Batch.build([w], [c]), step, int(1200 / step), int(60 / step), "symplectic_euler")[-1, 0, :3] - ref[-1, :3]).max() for step in (20.0, 10.0, 5.0)]
    order = dr.observed_order(np.array(euler), np.array([20.0, 10.0, 5.0]))
    assert np.all(np.abs(order - 1.0) < 0.2)


def test_a_thrust_held_over_whole_steps_is_exact_for_rk4_and_first_order_when_an_edge_falls_inside() -> None:
    w = l2_window()
    exhaust = 60.0 * 9.80665
    t = np.arange(0.0, 1201.0, 60.0)
    for duration, aligned in ((120.0, True), (123.7, False)):
        c = case(gravity=False, srp=False, v0_m_s=(0.0, 0.0, 0.0), burn=dr.Burn(kind="finite", t_on_s=300.0, duration_s=duration, force_n=(0.0, 0.1, 0.0), exhaust_speed_m_s=exhaust))
        ref = dr.propagate_relative(w, c, t, rtol=1e-13, atol_pos_m=1e-12, atol_vel_m_s=1e-15, max_step_s=60.0)
        rk4 = dr.fixed_step_numpy(dr.Batch.build([w], [c]), 10.0, 120, 6, "rk4")
        error = np.abs(rk4[:, 0, :3] - ref[:, :3]).max()
        bound = 0.1 / (162.0 - 0.1 / exhaust * duration) * 10.0 * (2 * 1200.0)
        assert (error < 1e-9) if aligned else (1e-6 < error <= bound)


def test_the_closed_form_torque_free_rates_match_euler_integration_on_both_branches() -> None:
    moments = np.array([28.39, 47.78, 70.69])
    inertia = np.diag(moments)
    t = np.linspace(0.0, 1800.0, 61)
    for w0 in (np.array([0.004, 0.0, 0.02]), np.array([0.02, 0.0, 0.004])):
        y = dr.propagate_attitude(inertia, np.array([1.0, 0.0, 0.0, 0.0]), w0, lambda _t, _q: np.zeros(3), t, rtol=1e-12, atol=1e-14, max_step_s=10.0)
        assert np.abs(y[:, 4:] - dr.jacobi_torque_free(moments, w0, t)).max() < 1e-10
        energy = np.einsum("ij,j,ij->i", y[:, 4:], moments, y[:, 4:])
        assert np.ptp(energy) / energy[0] < 1e-11


def test_rotating_frame_velocity_carries_the_rate_term() -> None:
    omega = np.array([0.0, 0.0, 2e-7])

    def axes(t: float) -> np.ndarray:
        c, s = np.cos(omega[2] * t), np.sin(omega[2] * t)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    w_i, w_f = dr.frame_rate(axes, 100.0, 10.0)
    assert np.allclose(w_i, omega, rtol=1e-6, atol=0.0) and np.allclose(w_f, omega, rtol=1e-6, atol=0.0)
    rho, v = np.array([25.0, 3.0, -1.0]), np.array([0.01, 0.0, 0.02])
    rho_f, v_f = dr.to_frame(rho, v, axes(100.0), w_i)
    back = dr.from_frame(rho_f, v_f, axes(100.0), w_i)
    assert np.allclose(back[0], rho, atol=1e-13) and np.allclose(back[1], v, atol=1e-16)
    assert np.linalg.norm(v_f - axes(100.0).T @ v) == pytest.approx(np.linalg.norm(np.cross(omega, rho)), rel=1e-6)


def test_the_scorer_accepts_the_reference_and_flags_an_offset() -> None:
    t = np.arange(0.0, 1801.0, 300.0)
    ref = dr.trajectory_frame(["a", "b"], t, [np.zeros((len(t), 6)), np.ones((len(t), 6))])
    same = dr.score(ref, ref.copy(), horizon_s=1800.0, position_target_m=0.1, velocity_target_m_s=0.001, percentile=95.0)
    assert same["passed"] and same["position_max_m"] == 0.0 and same["exceeded_cases"] == []
    shifted = ref.copy()
    shifted.loc[shifted["case_id"] == "b", "rho_x_m"] += 0.2
    flagged = dr.score(ref, shifted, horizon_s=1800.0, position_target_m=0.1, velocity_target_m_s=0.001, percentile=95.0)
    assert not flagged["passed"] and flagged["exceeded_cases"] == ["b"]
    with pytest.raises(ValueError):
        dr.score(ref, ref[ref["t_s"] < 1800.0], horizon_s=1800.0, position_target_m=0.1, velocity_target_m_s=0.001, percentile=95.0)


def test_the_leapseconds_formula_matches_sofa_and_the_offset_chain() -> None:
    lsk = dr.parse_lsk(LSK_SNIPPET)
    assert lsk["delta_t_a"] == 32.184 and lsk["delta_at"][-1] == (dt.datetime(2017, 1, 1, tzinfo=dt.UTC), 37.0)
    epoch = dt.datetime(2026, 10, 2, 12, 0, 0, tzinfo=dt.UTC)
    assert dr.lsk_delta_at(lsk, epoch) == 37.0
    sofa = dr.sofa_scales([epoch.strftime("%Y-%m-%d %H:%M:%S")]).iloc[0]
    assert sofa["tai_minus_utc_s"] == pytest.approx(37.0, abs=1e-6) and sofa["tt_minus_tai_s"] == pytest.approx(32.184, abs=1e-6)
    assert abs(dr.lsk_tdb_minus_tt(lsk, epoch) - sofa["tdb_minus_tt_s"]) < 1e-4


def test_pure_force_allocation_cancels_torque_on_a_symmetric_set() -> None:
    thrusters = [{"thrust_direction_body": (0.0, 1.0, 0.0), "position_body_m": (x, 0.0, z)} for x in (-0.6, 0.6) for z in (-0.8, 0.8)]
    matrix = dr.thruster_matrix(thrusters, np.zeros(3))
    alloc = dr.allocate_pure_force(matrix, np.full(4, 0.025), np.array([0.0, 1.0, 0.0]))
    assert alloc["feasible"] and np.abs(alloc["torque_body_nm"]).max() < 1e-12
    assert alloc["force_body_n"][1] == pytest.approx(0.1, rel=1e-9)
    assert not dr.allocate_pure_force(matrix, np.full(4, 0.025), np.array([0.0, -1.0, 0.0]))["feasible"]


def test_window_epochs_snap_inside_one_interval_and_avoid_blocked_windows() -> None:
    grid = 2461283.5 + np.arange(40) * 0.25
    picks = dr.window_epochs(grid, grid[0], grid[-1], [0.0, 0.5, 1.0], 3600.0, 3600.0, [(grid[0], grid[1] + 0.01)])
    assert len(picks) == 3 and all(((p - grid[0]) * 86400.0) % 21600.0 == pytest.approx(3600.0) for p in picks)
    assert picks[0] > grid[1] + 0.01
    with pytest.raises(ValueError):
        dr.window_epochs(grid, grid[0], grid[-1], [0.5], 3600.0, 20000.0, [])


def test_fixture_states_are_seeded_and_cover_the_grid() -> None:
    a = dr.fixture_states([5.0, 25.0], [0.0, 0.1], 3, 50)
    assert len(a) == 12 and a == dr.fixture_states([5.0, 25.0], [0.0, 0.1], 3, 50)
    assert all(np.linalg.norm(s["rho0_m"]) == pytest.approx(s["range_m"]) and np.linalg.norm(s["v0_m_s"]) == pytest.approx(s["speed_m_s"]) for s in a)
    assert pd.DataFrame(a).groupby(["range_m", "speed_m_s"]).size().eq(3).all()
