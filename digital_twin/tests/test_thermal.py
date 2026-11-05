"""Thermal stack solver against its closed form, plus the coupling's exact linearity."""

import numpy as np
import pytest

from dtlib import thermal


def test_stack_matches_closed_form_and_closes_energy():
    result = thermal.solve_shield_stack(absorbed_flux_w_m2=476.0, layers=5, emissivity=0.45, sink_k=3.0)
    analytic = thermal.analytic_stack(absorbed_flux_w_m2=476.0, layers=5, emissivity=0.45, sink_k=3.0)
    assert np.allclose(result["temperatures_k"], analytic, rtol=1e-9)
    assert result["closure_fraction"] < 1e-9
    # Sun side hottest, monotonic fall through the stack.
    assert (np.diff(result["temperatures_k"]) < 0).all()


def test_vented_stack_conserves_energy_and_cools_the_cold_side():
    closed = thermal.solve_shield_stack(absorbed_flux_w_m2=476.0, layers=5, emissivity=0.45, sink_k=3.0, inner_emissivity=0.02, vent_fraction=0.0)
    vented = thermal.solve_shield_stack(absorbed_flux_w_m2=476.0, layers=5, emissivity=0.45, sink_k=3.0, inner_emissivity=0.02, vent_fraction=0.35)
    assert vented["closure_fraction"] < 1e-9
    assert vented["vented_w_m2"] > 0
    assert vented["temperatures_k"][-1] < closed["temperatures_k"][-1]
    assert (np.diff(vented["temperatures_k"]) < 0).all()


def test_stack_guards_degenerate_inputs():
    with pytest.raises(ValueError, match="two layers"):
        thermal.solve_shield_stack(absorbed_flux_w_m2=476.0, layers=1, emissivity=0.45, sink_k=3.0)


def test_pointing_shift_is_exactly_linear():
    steps = np.array([0.5, 1.0, 2.0, 4.0])
    shifts = thermal.pointing_shift_rad(delta_t_k=steps, cte_per_k=2e-8, lever_m=2.0, baseline_m=6.5)
    ratios = shifts / steps
    assert np.allclose(ratios, ratios[0], rtol=1e-12)
    assert shifts[0] > 0


def two_node(**overrides) -> thermal.TwoNodeParams:
    base = dict(solar_flux_w_m2=1361.0, sink_k=2.7, area_sunshield_m2=211.0, emissivity_sunshield=0.8, capacity_sunshield_j_k=272500.0, absorptivity_sunshield=0.0, area_telescope_m2=25.0, emissivity_telescope=0.9, capacity_telescope_j_k=3.5e6, leak_w_k=0.0)
    base.update(overrides)
    return thermal.TwoNodeParams(**base)


def calibrated() -> thermal.TwoNodeParams:
    return thermal.calibrate_two_node(two_node(), target_sunshield_k=358.15, target_telescope_k=40.15)["params"]


def test_calibration_makes_the_targets_the_exact_steady_state():
    steady = thermal.two_node_steady_state(calibrated())
    assert steady["t_sunshield_k"] == pytest.approx(358.15, abs=1e-9)
    assert steady["t_telescope_k"] == pytest.approx(40.15, abs=1e-9)
    assert steady["closure_fraction"] < 1e-12


def test_calibration_refuses_unreachable_or_misordered_targets():
    with pytest.raises(ValueError, match="order"):
        thermal.calibrate_two_node(two_node(), target_sunshield_k=40.0, target_telescope_k=358.0)
    with pytest.raises(ValueError, match="outside"):
        thermal.calibrate_two_node(two_node(), target_sunshield_k=600.0, target_telescope_k=40.0)


HORIZON_S, CADENCE_S, WINDOW_S = 2.0 * 86400.0, 3600.0, 12800.0


def resolved_pair(params, dt_s):
    """Euler at one step and the reference at its rows, recorded every step through the sunshield transient."""
    euler = thermal.integrate_two_node_euler(params, initial_k=(2.7, 2.7), dt_s=dt_s, horizon_s=HORIZON_S, record_every_s=CADENCE_S, dense_until_s=WINDOW_S)
    reference = thermal.integrate_two_node_reference(params, initial_k=(2.7, 2.7), horizon_s=HORIZON_S, sample_time_s=euler["time_s"], rtol=1e-10, atol_k=1e-9)
    return euler, reference


def test_the_recorded_rows_are_the_predicted_times():
    params = calibrated()
    euler = thermal.integrate_two_node_euler(params, initial_k=(2.7, 2.7), dt_s=4.0, horizon_s=HORIZON_S, record_every_s=CADENCE_S, dense_until_s=WINDOW_S, dense_record_s=8.0)
    expected = thermal.record_times(dt_s=4.0, horizon_s=HORIZON_S, record_every_s=CADENCE_S, dense_until_s=WINDOW_S, dense_record_s=8.0)
    assert np.array_equal(euler["time_s"], expected)
    assert np.all(np.diff(expected[expected <= WINDOW_S]) == 8.0) and expected[-1] == HORIZON_S


def test_euler_converges_first_order_on_a_grid_that_resolves_the_sunshield_transient():
    params = calibrated()
    fine, reference = resolved_pair(params, 10.0)
    coarse = thermal.integrate_two_node_euler(params, initial_k=(2.7, 2.7), dt_s=40.0, horizon_s=HORIZON_S, record_every_s=CADENCE_S, dense_until_s=WINDOW_S)
    scale = thermal.characteristic_energy_j(params, reference)
    e_fine = thermal.departure_profile(params, fine, reference, characteristic_j=scale)
    e_coarse = thermal.departure_profile(params, coarse, thermal.sample_at(reference, coarse["time_s"]), characteristic_j=scale)
    assert e_coarse["max_fraction"] / e_fine["max_fraction"] == pytest.approx(4.0, rel=0.05)
    # the error lives in the transient: the peak falls inside the window, and the hourly grid alone sees a small fraction of it
    tau = thermal.two_node_conductances(params, 358.15, 40.15)["tau_sunshield_s"]
    assert tau < e_fine["peak_time_s"] < WINDOW_S
    hourly = np.arange(0.0, HORIZON_S + 1.0, CADENCE_S)
    sparse = thermal.departure_profile(params, thermal.sample_at(fine, hourly), thermal.sample_at(reference, hourly), characteristic_j=scale)["max_fraction"]
    assert sparse < 1e-2 * e_fine["max_fraction"]


def test_the_exchange_residual_sees_truncation_that_the_euler_ledger_cannot():
    params = calibrated()
    fine, reference = resolved_pair(params, 10.0)
    coarse = thermal.integrate_two_node_euler(params, initial_k=(2.7, 2.7), dt_s=40.0, horizon_s=HORIZON_S, record_every_s=CADENCE_S, dense_until_s=WINDOW_S)
    x_fine = thermal.exchange_residual_fraction(params, fine, reference)
    x_coarse = thermal.exchange_residual_fraction(params, coarse, thermal.sample_at(reference, coarse["time_s"]))
    assert x_coarse / x_fine == pytest.approx(4.0, rel=0.05)
    # the discrete ledger is an identity of the Euler update, so it stays at roundoff whatever the step
    assert thermal.energy_ledger(params, coarse)["max_residual_fraction"] < 1e-9
    assert thermal.energy_ledger(params, reference)["max_residual_fraction"] < 1e-9


def test_a_scoring_cadence_too_coarse_for_a_time_constant_is_refused():
    params = calibrated()
    grid = thermal.scoring_grid_check(params, dense_record_s=1.0, long_record_s=6400.0, resolve_fraction=0.1)
    assert grid["dense_limit_s"] == pytest.approx(0.1 * grid["tau_sunshield_s"])
    with pytest.raises(ValueError, match="sunshield time constant"):
        thermal.scoring_grid_check(params, dense_record_s=6400.0, long_record_s=6400.0, resolve_fraction=0.1)
    with pytest.raises(ValueError, match="telescope time constant"):
        thermal.scoring_grid_check(params, dense_record_s=1.0, long_record_s=0.5 * grid["tau_telescope_s"], resolve_fraction=0.1)
    with pytest.raises(ValueError, match="not recorded"):
        thermal.sample_at({"time_s": np.array([0.0, 10.0])}, np.array([5.0]))


def test_euler_refuses_a_step_beyond_its_stability_limit():
    params = calibrated()
    limit = thermal.two_node_conductances(params, 358.15, 40.15)["euler_limit_s"]
    with pytest.raises(ValueError, match="stability"):
        thermal.integrate_two_node_euler(params, initial_k=(2.7, 2.7), dt_s=limit * 1.01, horizon_s=limit * 101.0 * 1.01, record_every_s=limit * 1.01)


def test_isolated_node_matches_the_radiative_cooling_closed_form():
    params = two_node(solar_flux_w_m2=0.0, sink_k=0.0, leak_w_k=0.0)
    times = np.linspace(0.0, 30 * 86400.0, 31)
    reference = thermal.integrate_two_node_reference(params, initial_k=(300.0, 300.0), horizon_s=times[-1], sample_time_s=times, rtol=1e-11, atol_k=1e-10)
    closed = thermal.radiative_cooling_closed_form(initial_k=300.0, emissivity=0.9, area_m2=25.0, capacity_j_k=3.5e6, time_s=times)
    assert np.allclose(reference["t_telescope_k"], closed, rtol=1e-8)


def test_small_offset_follows_the_linearised_response():
    params = calibrated()
    times = np.linspace(0.0, 3600.0, 13)
    offset = (0.01, 0.01)
    reference = thermal.integrate_two_node_reference(params, initial_k=(358.15 + offset[0], 40.15 + offset[1]), horizon_s=times[-1], sample_time_s=times, rtol=1e-12, atol_k=1e-12)
    linear = thermal.linear_response(params, equilibrium_k=(358.15, 40.15), offset_k=offset, time_s=times)
    assert np.allclose(reference["t_sunshield_k"], linear[:, 0], atol=1e-6)
    assert np.allclose(reference["t_telescope_k"], linear[:, 1], atol=1e-6)


def test_steady_state_closes_for_parameters_away_from_calibration():
    params = thermal.TwoNodeParams(**{**calibrated().as_dict(), "solar_flux_w_m2": 1334.0, "leak_w_k": 0.5})
    steady = thermal.two_node_steady_state(params)
    flows = thermal.two_node_flows(params, steady["t_sunshield_k"], steady["t_telescope_k"])
    assert steady["closure_fraction"] < 1e-12
    assert float(flows["q_leak_w"]) == pytest.approx(float(flows["q_rad_telescope_w"]), rel=1e-10)
    assert steady["t_sunshield_k"] > steady["t_telescope_k"] > params.sink_k
