"""D.6 follow-up: the Scripted controller's pointing-rate feedforward, and the settings the variation matrix removed."""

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


def test_feedforward_turns_the_body_with_the_sightline():
    # Already pointed and turning with the sightline: no torque is needed to keep up. At rest: torque to spin up.
    controller = ScriptedFlightController(FreeFlyerConfig(), ScriptedControllerConfig(pointing_rate_feedforward=1.0))
    rate = torch.tensor([[0.0, 0.0, 0.01]], dtype=torch.float64)
    at_rest = controller.torque_for_attitude(_observation(), IDENTITY, feedforward=rate)[0]
    assert at_rest[2] > 0
    turning = controller.torque_for_attitude(_observation(angular_velocity=(0.0, 0.0, 0.01)), IDENTITY,
                                             feedforward=rate)[0]
    torch.testing.assert_close(turning, torch.zeros_like(turning), atol=1e-12, rtol=0)


def test_feedforward_setting_is_validated_and_reaches_the_run_config():
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    for bad in ({"pointing_rate_feedforward": 1.5}, {"pointing_rate_feedforward": -0.1},
                {"pointing_rate_feedforward": float("nan")}):
        with pytest.raises(ValueError):
            ScriptedControllerConfig(**bad)
    config = apply_to_args(build_parser().parse_args(["--set", "scripted.pointing_rate_feedforward=1.0"]))
    assert ScriptedControllerConfig(**config["scripted"]).pointing_rate_feedforward == 1.0


@pytest.mark.parametrize("field", ["attitude_deadband_deg", "angular_rate_deadband_radps", "standoff_hold_band_m",
                                   "standoff_hold_band_reentry_fraction", "velocity_deadband_mps"])
def test_removed_settings_are_refused_with_the_reason_when_switched_on(field):
    from interface.run_config import apply_to_args, defaults, validate_config
    from launchers.run_autonomous import build_parser

    with pytest.raises(ValueError, match="was removed after"):
        apply_to_args(build_parser().parse_args(["--set", f"scripted.{field}=0.9"]))
    config = defaults()
    on = {**config, "scripted": {**config["scripted"], field: 0.9}}
    with pytest.raises(ValueError, match="was removed after"):
        validate_config(on)
    off_value = 0.5 if field == "standoff_hold_band_reentry_fraction" else 0.0
    off = {**config, "scripted": {**config["scripted"], field: off_value}}
    assert field not in validate_config(off)["scripted"]          # a saved file with it switched off still loads
