from pathlib import Path

import numpy as np

from environment.mission_common import FreeFlyerConfig
from policy.pilot_policy import (
    PilotKinematicState,
    PilotPolicyAdapter,
    create,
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


def _native_state(position=(37.5, 0.0, 0.0)) -> dict:
    return {
        "t_s": 0.0,
        "dt": 0.1,
        "position_m": np.asarray(position, dtype=np.float64),
        "quaternion_xyzw": np.asarray((0.0, 0.0, 0.0, 1.0)),
        "linear_velocity_mps": np.zeros(3, dtype=np.float64),
        "angular_velocity_radps": np.zeros(3, dtype=np.float64),
        "sensors": {},
    }


def test_native_hook_contract_and_artifact_output(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PILOT_SCRIPTED_MODE", "headless")
    monkeypatch.setenv("PILOT_SCRIPTED_MAX_STEPS", "2")
    monkeypatch.setenv("PILOT_SCRIPTED_GATE_MIN_EPISODES", "1")
    monkeypatch.setenv("PILOT_SCRIPTED_OUT_DIR", str(tmp_path))
    session = create(
        {
            "SEED": 17,
            "PILOT_OUT": str(tmp_path / "pilot_native"),
            "PILOT_THRUST_N": 6.0,
            "PILOT_TORQUE_NM": 0.6,
            "FF_MASS_KG": 12.0,
            "JWST_KEEPOUT_M": 20.0,
            "PILOT_CONTROL_DT": 0.1,
            "PILOT_POLICY_EPISODES": 1,
            "PILOT_START": "37.5,0,0",
        }
    )
    state = _native_state()
    session.reset(state)

    first_action, first_info = session.act(state)
    assert first_action.shape == (6,)
    assert np.all(np.abs(first_action) <= 1.0)
    assert not first_info["terminated"]
    assert not first_info["truncated"]

    session.act(state)
    final_action, final_info = session.act(state)
    np.testing.assert_allclose(final_action, 0.0)
    assert not final_info["terminated"]
    assert final_info["truncated"]
    assert session.benchmark_result is not None
    assert list((tmp_path / "telemetry").glob("*.csv"))
    assert list((tmp_path / "metrics").glob("*_episodes.csv"))
    assert list((tmp_path / "metrics").glob("*_gate.json"))
