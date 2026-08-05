import numpy as np

from environment.mission_common import FreeFlyerConfig, TerminationCode
from policy.pilot_policy_adapter import PilotKinematicState, PilotPolicyAdapter
from policy.scripted_policy import ScriptedPolicy


def _state(
    *,
    position=(26.0, 0.0, 0.0),
    velocity=(0.0, 0.0, 0.0),
    quaternion=(0.0, 0.0, 0.0, 1.0),
) -> PilotKinematicState:
    return PilotKinematicState(
        position_m=np.asarray(position, dtype=np.float64),
        quaternion_xyzw=np.asarray(quaternion, dtype=np.float64),
        linear_velocity_mps=np.asarray(velocity, dtype=np.float64),
        angular_velocity_radps=np.zeros(3, dtype=np.float64),
    )


def test_scripted_policy_approaches_and_aborts_in_opposite_directions():
    cfg = FreeFlyerConfig()
    policy = ScriptedPolicy(cfg)
    adapter = PilotPolicyAdapter(cfg)

    observation = adapter.reset(_state(), seed=1)
    approach_action = policy.act(observation)
    assert approach_action.shape == (1, 6)
    assert approach_action[0, 0] < 0.0

    adapter.abort_requested[:] = True
    abort_action = policy.act(adapter.observation(_state()))
    assert abort_action[0, 0] > 0.0
    assert np.max(np.abs(abort_action)) <= 1.0


def test_adapter_applies_native_state_to_mission_success_rules():
    cfg = FreeFlyerConfig(
        hold_min_steps=1,
        coverage_target=1.0,
        coverage_half_angle_deg=180.0,
        latency_steps=0,
    )
    adapter = PilotPolicyAdapter(cfg)
    state = _state(position=(cfg.standoff_m, 0.0, 0.0))
    adapter.reset(state, seed=2)
    adapter.queue_action(np.zeros((1, 6)))

    result = adapter.advance(state)

    assert result.telemetry["task_success"][0]
    assert result.telemetry["termination_code"][0] == int(
        TerminationCode.MISSION_SUCCESS
    )


def test_adapter_applies_native_state_to_abort_success_rules():
    cfg = FreeFlyerConfig(latency_steps=0)
    adapter = PilotPolicyAdapter(cfg)
    state = _state(position=(33.0, 0.0, 0.0), velocity=(0.1, 0.0, 0.0))
    adapter.reset(state, seed=3, abort_trigger_step=1)
    adapter.queue_action(np.zeros((1, 6)))

    result = adapter.advance(state)

    assert result.telemetry["abort_success"][0]
    assert result.telemetry["termination_code"][0] == int(
        TerminationCode.ABORT_SUCCESS
    )


def test_scripted_policy_stabilizes_cube_attitude():
    cfg = FreeFlyerConfig()
    policy = ScriptedPolicy(cfg)
    adapter = PilotPolicyAdapter(cfg)
    initial = _state(quaternion=(0.2, 0.0, 0.0, np.sqrt(0.96)))
    drifted = _state(quaternion=(0.3, 0.0, 0.0, np.sqrt(0.91)))
    adapter.reset(initial, seed=4)

    action = policy.act(adapter.observation(drifted))

    assert action[0, 3] < 0.0
    assert np.allclose(action[0, 4:], 0.0)


def test_scripted_policy_brakes_smoothly_before_standoff():
    cfg = FreeFlyerConfig(max_thrust_n=6.0)
    policy = ScriptedPolicy(cfg)
    radial = np.asarray(((1.0, 0.0, 0.0),))
    no_abort = np.asarray((False,))
    no_inspect = np.asarray((False,))

    far = policy._desired_velocity(
        radial,
        np.asarray((cfg.standoff_m + 6.0,)),
        np.asarray((6.0,)),
        no_abort,
        no_inspect,
    )
    braking = policy._desired_velocity(
        radial,
        np.asarray((cfg.standoff_m + 2.5,)),
        np.asarray((2.5,)),
        no_abort,
        no_inspect,
    )

    np.testing.assert_allclose(far[0], (-0.6, 0.0, 0.0))
    np.testing.assert_allclose(braking[0], (-0.3, 0.0, 0.0))
