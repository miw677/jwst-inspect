"""Manual commands must produce bounded wrenches, brake on release and preserve automatic state."""
import time

import pytest
import torch

from autonomous.controllers.manual_controller import ManualFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from tests.autonomous.controllers.test_scripted_controller import _observation


def inputs(cfg, **state):
    state = {key: value.tolist() if isinstance(value, torch.Tensor) else value for key, value in state.items()}
    return {"observation": _observation(cfg=cfg, **state), "flight_phase": torch.tensor([MissionPhase.INSPECT]),
            "pointing_direction": torch.tensor([[-1., 0., 0.]], dtype=torch.float64)}


def lease(controller, **parameters):
    now = time.time()
    return {"session": controller.session, "episode_id": 1, "at": now, "expires_at": now + .4,
            "parameters": parameters}


@pytest.mark.parametrize("up_axis", ["y", "z"])
@pytest.mark.parametrize("axis", range(3))
def test_target_relative_translation_and_camera_relative_turn_signs(up_axis, axis):
    cfg = FreeFlyerConfig(camera_up_axis_body=up_axis)
    controller = ManualFlightController(cfg)
    data = inputs(cfg)
    controller.handle("manual", {}, data)
    vector = [0., 0., 0.]
    vector[axis] = 1
    forward, right, up = controller.camera_axes(data["observation"])
    original = data["observation"].clone()
    action = controller.manual_action(data, lease(controller, move=vector), episode=1)
    position = data["observation"][:, :3] * cfg.max_range_m
    tangent_front, tangent_right = controller.movement_axes(position)
    inward = -position / position.norm(dim=1, keepdim=True)
    assert torch.dot(action[0, :3], (tangent_front, tangent_right, inward)[axis][0]) > 0
    turn = controller.manual_action(data, lease(controller, turn=vector), episode=1)
    assert torch.dot(turn[0, 3:], (right, up, forward)[axis][0]) > 0
    assert action.abs().max() <= 1 and turn.abs().max() <= 1
    torch.testing.assert_close(data["observation"], original)  # No physical state writes.


def test_held_input_expires_brakes_and_recovers_with_finite_force():
    cfg = FreeFlyerConfig()
    controller = ManualFlightController(cfg)
    position = torch.tensor([35., 0., 0.], dtype=torch.float64)
    velocity = torch.zeros(3, dtype=torch.float64)
    controller.handle("manual", {}, inputs(cfg, position=position, velocity=velocity))
    held = lease(controller, move=[1, 0, 0])
    for _ in range(80):
        action = controller.manual_action(inputs(cfg, position=position, velocity=velocity), held,
                                          episode=1, now=held["at"] + .1)
        velocity += action[0, :3] * cfg.max_thrust_n / cfg.mass_kg * cfg.dt_s
        position += velocity * cfg.dt_s
    anchor = position.clone()
    assert velocity[1] > .03
    drift = 0.
    for _ in range(600):
        before = velocity.clone()
        action = controller.manual_action(inputs(cfg, position=position, velocity=velocity), held,
                                          episode=1, now=held["expires_at"] + 1)
        velocity += action[0, :3] * cfg.max_thrust_n / cfg.mass_kg * cfg.dt_s
        position += velocity * cfg.dt_s
        assert (velocity - before).abs().max() <= cfg.max_thrust_n / cfg.mass_kg * cfg.dt_s + 1e-10
        drift = max(drift, float((position - anchor).norm()))
    assert drift > .01  # Braking takes time, rather than teleporting to the anchor.
    assert (position - anchor).norm() < .03 and velocity.norm() < .01
    assert controller.active


def test_old_session_and_episode_cannot_move_resumed_manual_flight():
    cfg = FreeFlyerConfig()
    controller = ManualFlightController(cfg)
    data = inputs(cfg)
    controller.handle("manual", {}, data)
    old = lease(controller, move=[1, 0, 0])
    assert controller.handle("automatic", {}, data)
    assert controller.assisted and not controller.active
    controller.handle("manual", {}, data)
    assert controller.session != old["session"]
    assert not controller.manual_action(data, old, episode=1)[:, :3].any()
    fresh = lease(controller, move=[1, 0, 0])
    assert not controller.manual_action(data, fresh, episode=2)[:, :3].any()
    controller.reset()
    assert not controller.assisted and not controller.active


def test_maneuver_ownership_and_speed_limits():
    cfg = FreeFlyerConfig()
    controller = ManualFlightController(cfg)
    data = inputs(cfg)
    data["flight_phase"][:] = MissionPhase.ABORT
    with pytest.raises(ValueError, match="maneuver"):
        controller.handle("manual", {}, data)
    for parameters in ({"speed_mps": 100}, {"turn_degps": float("nan")}, {"speed_mps": 0}):
        with pytest.raises(ValueError, match="limits"):
            controller.handle("manual_speed", parameters, data)


def test_translation_axes_survive_camera_rotation_and_tangential_motion_holds_radius():
    cfg = FreeFlyerConfig()
    controller = ManualFlightController(cfg)
    position = torch.tensor([30., 0., 0.], dtype=torch.float64)
    velocity = torch.zeros(3, dtype=torch.float64)
    original = inputs(cfg, position=position, velocity=velocity)
    controller.handle("manual", {}, original)
    held = lease(controller, move=[0, 1, 0])
    action = controller.manual_action(original, held, episode=1)
    rotated = inputs(cfg, position=position, velocity=velocity)
    rotated['observation'][:, 3:7] = torch.tensor([[0., 0., .70710678, .70710678]])
    torch.testing.assert_close(controller.manual_action(rotated, held, episode=1)[:, :3], action[:, :3])
    for _ in range(1600):
        state = inputs(cfg, position=position, velocity=velocity)
        state['observation'][:, 3:7] = rotated['observation'][:, 3:7]
        action = controller.manual_action(state, held, episode=1, now=held['at'] + .1)
        velocity += action[0, :3] * cfg.max_thrust_n / cfg.mass_kg * cfg.dt_s
        position += velocity * cfg.dt_s
        assert abs(float(position.norm()) - 30.) < .02
    assert float((position - torch.tensor([30., 0., 0.])).norm()) > 10
    assert controller.status()['commanded_move'] == [0., 1., 0.]
    controller.manual_action(inputs(cfg, position=position, velocity=velocity), held,
                             episode=1, now=held['expires_at'] + 1)
    assert controller.status()['input_state'] == 'expired'
    assert controller.status()['commanded_move'] == [0., 0., 0.]
