"""D.6 follow-up: coasting orbit settings of the Scripted controller (standoff hold band, sightline-rate feedforward)."""

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import ScriptedControllerConfig
from autonomous.environment.definitions import build_observation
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
    # FreeFlyerConfig standoff is 25 m, so 26 m is 1 m out.
    band = ScriptedControllerConfig(standoff_hold_band_m=1.5)
    coasting = _force(band, monkeypatch)
    assert coasting[0] == 0 and coasting[1] > 0                      # tangential kept, radial left to coast
    assert _force(ScriptedControllerConfig(), monkeypatch)[0] < 0      # default corrects the outward drift
    assert _force(ScriptedControllerConfig(standoff_hold_band_m=0.5), monkeypatch)[0] < 0   # outside the band
    assert _force(band, monkeypatch, inspect=False)[0] < 0            # approach and holds keep full control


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
