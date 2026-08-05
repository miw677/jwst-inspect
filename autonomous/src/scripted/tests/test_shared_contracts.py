import numpy as np

from benchmark.benchmark_common import json_safe, telemetry_row
from environment.mission_common import (
    OBS_ABORT_REQUESTED,
    OBS_COVERAGE,
    OBS_POSITION,
    OBS_RANGE,
    OBS_SPEED,
    FreeFlyerConfig,
    build_observation,
)
from policy.pilot_policy_adapter import PilotKinematicState, PilotPolicyAdapter


def test_shared_observation_builder_preserves_layout_and_scales():
    cfg = FreeFlyerConfig()
    observation = build_observation(
        position_m=np.asarray(((20.0, 0.0, 0.0),)),
        quaternion_xyzw=np.asarray(((0.0, 0.0, 0.0, 1.0),)),
        linear_velocity_mps=np.asarray(((0.25, 0.0, 0.0),)),
        angular_velocity_radps=np.asarray(((0.0, 0.0, 0.0),)),
        coverage_fraction=np.asarray((0.25,)),
        abort_requested=np.asarray((True,)),
        cfg=cfg,
    )

    assert np.allclose(observation[0, OBS_POSITION], (0.4, 0.0, 0.0))
    assert observation[0, OBS_COVERAGE] == 0.25
    assert observation[0, OBS_SPEED] == 0.25
    assert observation[0, OBS_RANGE] == 0.4
    assert observation[0, OBS_ABORT_REQUESTED] == 1.0


def test_benchmark_common_flattens_environment_telemetry():
    cfg = FreeFlyerConfig()
    adapter = PilotPolicyAdapter(cfg)
    state = PilotKinematicState(
        position_m=np.asarray((30.0, 0.0, 0.0)),
        quaternion_xyzw=np.asarray((0.0, 0.0, 0.0, 1.0)),
        linear_velocity_mps=np.zeros(3),
        angular_velocity_radps=np.zeros(3),
    )
    adapter.reset(state, seed=4)
    adapter.queue_action(np.zeros((1, 6)))
    telemetry = adapter.advance(state).telemetry

    row = telemetry_row(telemetry, backend="pilot")

    assert row["backend"] == "pilot"
    assert row["phase"] == "approach"
    assert row["position_x_m"] == telemetry["position_m"][0, 0]
    assert row["quaternion_w"] == 1.0
    assert "commanded_force_x_normalized" in row


def test_json_safe_replaces_non_finite_values():
    assert json_safe({"value": float("nan")}) == {"value": None}
