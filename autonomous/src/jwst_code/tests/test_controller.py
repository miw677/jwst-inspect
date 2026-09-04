import math

import pytest

torch = pytest.importorskip("torch")

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.mission.definitions import FreeFlyerConfig, build_observation


def _observation(
    *,
    position=(26.0, 0.0, 0.0),
    velocity=(0.0, 0.0, 0.0),
    quaternion=(0.0, 0.0, 0.0, 1.0),
    abort_requested=False,
):
    return build_observation(
        position_m=torch.tensor((position,), dtype=torch.float64),
        quaternion_xyzw=torch.tensor((quaternion,), dtype=torch.float64),
        linear_velocity_mps=torch.tensor((velocity,), dtype=torch.float64),
        angular_velocity_radps=torch.zeros((1, 3), dtype=torch.float64),
        coverage_fraction=torch.zeros(1, dtype=torch.float64),
        abort_requested=torch.tensor((abort_requested,), dtype=torch.bool),
        cfg=FreeFlyerConfig(),
    )


def test_scripted_controller_approaches_and_aborts_in_opposite_directions():
    controller = ScriptedFlightController()

    approach_action = controller.act(_observation())
    abort_action = controller.act(_observation(abort_requested=True))

    assert approach_action.shape == (1, 6)
    assert approach_action[0, 0] < 0.0
    assert abort_action[0, 0] > 0.0
    assert torch.max(torch.abs(abort_action)) <= 1.0


def test_scripted_controller_stabilizes_attitude():
    controller = ScriptedFlightController()
    observation = _observation(
        quaternion=(0.3, 0.0, 0.0, math.sqrt(0.91))
    )

    action = controller.act(observation)

    assert action[0, 3] < 0.0
    torch.testing.assert_close(action[0, 4:], torch.zeros(2, dtype=action.dtype))


def test_scripted_controller_brakes_smoothly_before_standoff():
    cfg = FreeFlyerConfig(max_thrust_n=6.0)
    controller = ScriptedFlightController(cfg)
    radial = torch.tensor(((1.0, 0.0, 0.0),), dtype=torch.float64)
    no_abort = torch.tensor((False,))
    no_inspect = torch.tensor((False,))

    far = controller._desired_velocity(
        radial,
        torch.tensor((cfg.standoff_m + 6.0,)),
        torch.tensor((6.0,)),
        no_abort,
        no_inspect,
    )
    braking = controller._desired_velocity(
        radial,
        torch.tensor((cfg.standoff_m + 2.5,)),
        torch.tensor((2.5,)),
        no_abort,
        no_inspect,
    )

    torch.testing.assert_close(
        far[0], torch.tensor((-0.6, 0.0, 0.0), dtype=far.dtype)
    )
    torch.testing.assert_close(
        braking[0], torch.tensor((-0.3, 0.0, 0.0), dtype=braking.dtype)
    )


def test_scripted_inspection_follows_a_3d_navigation_goal():
    cfg = FreeFlyerConfig()
    controller = ScriptedFlightController(cfg)
    radial = torch.tensor(((1.0, 0.0, 0.0),), dtype=torch.float64)

    desired = controller._desired_velocity(
        radial,
        torch.tensor((cfg.standoff_m,)),
        torch.tensor((0.0,)),
        torch.tensor((False,)),
        torch.tensor((True,)),
        torch.tensor(((0.0, 0.0, 1.0),)),
    )

    torch.testing.assert_close(
        desired[0], torch.tensor((0.0, 0.0, 0.5), dtype=desired.dtype)
    )


def test_public_controller_uses_environment_owned_inspection_state():
    controller = ScriptedFlightController()

    action = controller.act(
        _observation(position=(25.0, 0.0, 0.0)),
        navigation_goal=torch.tensor(((0.0, 0.0, 1.0),), dtype=torch.float64),
        inspection_enabled=True,
    )

    assert action[0, 2] > 0.0
    assert not hasattr(controller, "_hold_steps")


def test_inspection_state_shape_must_match_environment_batch():
    controller = ScriptedFlightController()

    with pytest.raises(ValueError, match="scalar or have shape"):
        controller.act(
            _observation(),
            inspection_enabled=torch.tensor((True, False)),
        )


def test_camera_pointing_keeps_aligned_body_stable_without_mutating_state():
    controller = ScriptedFlightController()
    observation = _observation()
    original = observation.clone()

    action = controller.act(
        observation,
        pointing_direction=torch.tensor(((-1.0, 0.0, 0.0),)),
    )

    torch.testing.assert_close(action[0, 3:], torch.zeros(3, dtype=action.dtype))
    torch.testing.assert_close(observation, original)


def test_camera_pointing_commands_torque_toward_visual_target():
    controller = ScriptedFlightController()
    diagonal = 1.0 / math.sqrt(2.0)

    action = controller.act(
        _observation(),
        pointing_direction=torch.tensor(((-diagonal, -diagonal, 0.0),)),
    )

    torch.testing.assert_close(action[0, 3:5], torch.zeros(2, dtype=action.dtype))
    assert action[0, 5] > 0.0


def test_minimum_roll_up_direction_stays_continuous_near_a_pole():
    controller = ScriptedFlightController()
    observation = _observation()
    directions = torch.tensor(
        ((-0.10, 0.995, 0.0), (0.10, 0.995, 0.0)),
        dtype=observation.dtype,
    )
    directions /= torch.linalg.norm(directions, dim=1, keepdim=True)

    controller.act(observation, pointing_direction=directions[0])
    first_up = controller._camera_up.clone()[0]
    controller.act(observation, pointing_direction=directions[1])
    second_up = controller._camera_up.clone()[0]

    torch.testing.assert_close(
        torch.dot(first_up, directions[0]), first_up.new_tensor(0.0)
    )
    torch.testing.assert_close(
        torch.dot(second_up, directions[1]), second_up.new_tensor(0.0)
    )
    assert torch.dot(first_up, second_up) > 0.9
