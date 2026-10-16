"""D.6 follow-up: coasting orbit settings of the Scripted controller (standoff hold band, sightline-rate feedforward)."""

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import ScriptedControllerConfig
from autonomous.environment.definitions import build_observation
import math
import pytest
import torch

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)


def _observation(*, position=(26.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0)):
    return build_observation(
        position_m=torch.tensor((position,), dtype=torch.float64), quaternion_xyzw=IDENTITY.clone(),
        linear_velocity_mps=torch.tensor((velocity,), dtype=torch.float64),
        angular_velocity_radps=torch.tensor((angular_velocity,), dtype=torch.float64),
        coverage_fraction=torch.zeros(1, dtype=torch.float64), abort_requested=torch.zeros(1, dtype=torch.bool),
        cfg=FreeFlyerConfig(),
    )


def _force(policy, monkeypatch, *, position=(26.0, 0.0, 0.0), inspect=True):
    """Force for a fixed desired velocity (0, 0.02, 0) while drifting outward at 0.01 m/s."""
    controller = ScriptedFlightController(FreeFlyerConfig(), policy)
    monkeypatch.setattr(controller, "_compute_target_velocity",
                        lambda *a, **k: torch.tensor([[0.0, 0.02, 0.0]], dtype=torch.float64))
    return controller.act(_observation(position=position, velocity=(0.01, 0.0, 0.0)), inspection_enabled=inspect)[0, :3]


def test_hold_band_ignores_the_radial_error_only_inside_the_band_during_inspection(monkeypatch):
    # FreeFlyerConfig standoff is 25 m, so 25.5 m is 0.5 m out; the band may not exceed the 1 m standoff tolerance.
    band = ScriptedControllerConfig(standoff_hold_band_m=0.8)
    coasting = _force(band, monkeypatch, position=(25.5, 0.0, 0.0))
    assert coasting[0] == 0 and coasting[1] > 0                      # tangential kept, radial left to coast
    assert _force(ScriptedControllerConfig(), monkeypatch, position=(25.5, 0.0, 0.0))[0] < 0   # default corrects
    assert _force(ScriptedControllerConfig(standoff_hold_band_m=0.3), monkeypatch,
                  position=(25.5, 0.0, 0.0))[0] < 0                  # outside the band
    assert _force(band, monkeypatch, position=(25.5, 0.0, 0.0), inspect=False)[0] < 0   # approach and holds


def test_hold_band_never_covers_the_keep_out_escape_buffer(monkeypatch):
    # keepout 20 m: the escape kick fires below 25 m, inside the inner half of any band around the 25 m standoff.
    band = ScriptedControllerConfig(standoff_hold_band_m=0.8)
    assert _force(band, monkeypatch, position=(24.8, 0.0, 0.0))[0] < 0   # radial correction kept in the buffer
    assert _force(band, monkeypatch, position=(25.2, 0.0, 0.0))[0] == 0  # coasting just outside it


def test_hold_band_is_validated_against_the_standoff_tolerance():
    mission = FreeFlyerConfig()
    ScriptedFlightController(mission, ScriptedControllerConfig(standoff_hold_band_m=mission.standoff_tolerance_m))
    with pytest.raises(ValueError, match="standoff_hold_band_m"):
        ScriptedFlightController(mission, ScriptedControllerConfig(standoff_hold_band_m=mission.standoff_tolerance_m + 0.1))


def test_feedforward_sum_stays_within_the_angular_speed_limit():
    mission = FreeFlyerConfig()
    controller = ScriptedFlightController(mission, ScriptedControllerConfig(pointing_rate_feedforward=1.0))
    requests = []
    original = controller.torque_for_angular_velocity
    controller.torque_for_angular_velocity = (
        lambda obs, request, **kw: requests.append(request.clone()) or original(obs, request, **kw))
    quarter_turn = torch.tensor([[0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]], dtype=torch.float64)
    controller.torque_for_attitude(_observation(), quarter_turn)                                  # capped PD request
    controller.torque_for_attitude(_observation(), quarter_turn,
                                   feedforward=torch.tensor([[0.0, 0.0, 0.1]], dtype=torch.float64))
    capped, summed = (torch.linalg.norm(r, dim=1)[0] for r in requests)
    assert capped <= mission.angular_velocity_limit_radps + 1e-12
    assert summed <= mission.angular_velocity_limit_radps + 1e-12
    assert summed > capped - 1e-12                                     # the feedforward was not simply dropped


def test_feedforward_requests_the_sightline_turn_rate():
    # At r = (26, 0, 0) moving (0, 0.26, 0) the sightline turns at (r x v) / |r|^2 = 0.01 rad/s about +Z.
    controller = ScriptedFlightController(FreeFlyerConfig(), ScriptedControllerConfig(pointing_rate_feedforward=1.0))
    captured = {}
    original = controller.torque_for_attitude

    def capture(observation, desired, **kwargs):
        captured["feedforward"] = kwargs.get("feedforward")
        return original(observation, desired, **kwargs)

    controller.torque_for_attitude = capture
    controller._compute_torque_command(_observation(velocity=(0.0, 0.26, 0.0)), torch.tensor([[-1.0, 0.0, 0.0]]))
    torch.testing.assert_close(captured["feedforward"], torch.tensor([[0.0, 0.0, 0.01]], dtype=torch.float64))
    off = ScriptedFlightController(FreeFlyerConfig())
    off.torque_for_attitude = capture
    off._compute_torque_command(_observation(velocity=(0.0, 0.26, 0.0)), torch.tensor([[-1.0, 0.0, 0.0]]))
    assert captured["feedforward"] is None


def test_feedforward_spins_the_body_up_then_lets_it_coast_with_the_orbit():
    policy = ScriptedControllerConfig(pointing_rate_feedforward=1.0, attitude_deadband_deg=1.0,
                                      angular_rate_deadband_radps=0.002)
    controller = ScriptedFlightController(FreeFlyerConfig(), policy)
    rate = torch.tensor([[0.0, 0.0, 0.01]], dtype=torch.float64)
    at_rest = controller.torque_for_attitude(_observation(), IDENTITY, feedforward=rate)[0]
    assert at_rest[2] > 0                                    # not yet turning with the sightline: spin up
    turning = controller.torque_for_attitude(_observation(angular_velocity=(0.0, 0.0, 0.01)), IDENTITY,
                                             feedforward=rate)[0]
    assert torch.count_nonzero(turning) == 0                 # turning with it: coast, no torque


def test_coasting_settings_are_validated_and_reach_the_run_config():
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    for bad in ({"standoff_hold_band_m": -1.0}, {"pointing_rate_feedforward": 1.5},
                {"pointing_rate_feedforward": -0.1}, {"standoff_hold_band_m": float("nan")}):
        with pytest.raises(ValueError):
            ScriptedControllerConfig(**bad)
    config = apply_to_args(build_parser().parse_args([
        "--set", "scripted.standoff_hold_band_m=0.8", "--set", "scripted.pointing_rate_feedforward=1.0"]))
    policy = ScriptedControllerConfig(**config["scripted"])
    assert (policy.standoff_hold_band_m, policy.pointing_rate_feedforward) == (0.8, 1.0)
    with pytest.raises(ValueError, match="standoff_hold_band_m"):
        apply_to_args(build_parser().parse_args(["--set", "scripted.standoff_hold_band_m=6"]))


@pytest.mark.parametrize("settings", [
    {"standoff_hold_band_m": 0.8},
    {"velocity_deadband_mps": 0.01, "attitude_deadband_deg": 1.0, "angular_rate_deadband_radps": 0.002},
    {"pointing_rate_feedforward": 1.0},
    {"standoff_hold_band_m": 0.8, "velocity_deadband_mps": 0.01, "attitude_deadband_deg": 1.0,
     "angular_rate_deadband_radps": 0.002, "pointing_rate_feedforward": 1.0},
])
def test_coasting_actions_match_scalar_controllers_with_heterogeneous_limits(settings):
    """New shared coasting rules use each GPU search row's physical units and limits."""
    from dataclasses import replace
    from autonomous.environment.parameter_settings import BatchedFlightConfig, CONTROLLER_NAMES

    missions = [replace(FreeFlyerConfig(), velocity_limit_mps=0.4 + 0.1 * i,
                        angular_velocity_limit_radps=0.09 + 0.01 * i,
                        max_thrust_n=0.5 + 0.1 * i, max_torque_nm=0.05 + 0.01 * i) for i in range(4)]
    policies = [replace(ScriptedControllerConfig(**settings), velocity_gain_per_s=0.5 + 0.2 * i,
                        orbit_speed_mps=0.2 + 0.03 * i, attitude_gain_per_s2=0.6 + 0.2 * i,
                        angular_velocity_gain_per_s=0.8 + 0.1 * i) for i in range(4)]
    runtime = BatchedFlightConfig(missions, ("velocity_limit_mps", "angular_velocity_limit_radps",
                                            "max_thrust_n", "max_torque_nm", "angular_braking_angle_rad"), "cpu")
    policy = BatchedFlightConfig(policies, (*CONTROLLER_NAMES, "braking_distance_m", "safety_speed_fraction"), "cpu")
    observations = torch.cat([build_observation(
        position_m=torch.tensor([[25.2 + 0.1 * i, 0.0, 0.0]], dtype=torch.float64),
        quaternion_xyzw=IDENTITY.clone(), linear_velocity_mps=torch.tensor([[0.01, 0.2 + 0.02 * i, 0.01]],
                                                                          dtype=torch.float64),
        angular_velocity_radps=torch.tensor([[0.001, 0.002, 0.01]], dtype=torch.float64),
        coverage_fraction=torch.zeros(1), abort_requested=torch.zeros(1, dtype=torch.bool), cfg=mission,
    ) for i, mission in enumerate(missions)])
    pointing = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64).expand(4, -1)
    actual = ScriptedFlightController(runtime, policy).act(
        observations, pointing_direction=pointing, inspection_enabled=True)
    expected = torch.cat([ScriptedFlightController(mission, scalar_policy).act(
        observations[i:i + 1], pointing_direction=pointing[i:i + 1], inspection_enabled=True,
    ) for i, (mission, scalar_policy) in enumerate(zip(missions, policies))])
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
