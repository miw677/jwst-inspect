import numpy as np

from environment.mission_common import FreeFlyerConfig
from policy.pilot_policy_adapter import (
    PilotKinematicState,
    PilotPolicyAdapter,
)


def _state(
    position=(26.0, 0.0, 0.0),
    quaternion=(0.0, 0.0, 0.0, 1.0),
) -> PilotKinematicState:
    return PilotKinematicState(
        position_m=np.asarray(position, dtype=np.float64),
        quaternion_xyzw=np.asarray(quaternion, dtype=np.float64),
        linear_velocity_mps=np.zeros(3, dtype=np.float64),
        angular_velocity_radps=np.zeros(3, dtype=np.float64),
    )


def test_adapter_preserves_action_latency_and_telemetry_contract():
    cfg = FreeFlyerConfig(latency_steps=1)
    adapter = PilotPolicyAdapter(cfg)
    observation = adapter.reset(_state(), seed=7)
    assert observation.shape == (1, 18)

    command = np.asarray([[1.0, -0.5, 0.25, 0.0, 0.0, 0.0]])
    first_applied = adapter.queue_action(command)
    np.testing.assert_allclose(first_applied, 0.0)

    first = adapter.advance(_state())
    assert first.telemetry["step"].tolist() == [1]
    np.testing.assert_allclose(first.telemetry["commanded_action"], command)
    np.testing.assert_allclose(first.telemetry["applied_action"], 0.0)

    second_applied = adapter.queue_action(np.zeros((1, 6)))
    np.testing.assert_allclose(second_applied, command)


def test_adapter_uses_native_state_for_shared_observation():
    cfg = FreeFlyerConfig()
    adapter = PilotPolicyAdapter(cfg)
    observation = adapter.reset(_state((20.0, 0.0, 0.0)), seed=11)
    np.testing.assert_allclose(
        observation[0, :3], np.asarray((0.4, 0.0, 0.0)), atol=1e-7
    )


def test_adapter_makes_native_initial_attitude_the_policy_reference():
    cfg = FreeFlyerConfig()
    adapter = PilotPolicyAdapter(cfg)
    observation = adapter.reset(
        _state(quaternion=(0.2, 0.0, 0.0, np.sqrt(0.96))), seed=12
    )

    np.testing.assert_allclose(observation[0, 3:7], (0.0, 0.0, 0.0, 1.0))
