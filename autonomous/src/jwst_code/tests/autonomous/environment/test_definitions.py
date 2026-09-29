"""Tests corresponding to autonomous/environment/test_definitions.py."""
import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import OBS_ABORT_REQUESTED
from autonomous.environment.definitions import OBS_COVERAGE
from autonomous.environment.definitions import OBS_POSITION
from autonomous.environment.definitions import OBS_RANGE
from autonomous.environment.definitions import OBS_SPEED
from autonomous.environment.definitions import build_observation
import numpy as np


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

def test_nbv_defaults_use_one_256_point_mode():
    cfg = FreeFlyerConfig()

    assert cfg.coverage_patches == 256
    assert cfg.view_candidates == 256


def test_latency_steps_rejects_negative_values():
    with pytest.raises(ValueError, match="latency_steps cannot be negative"):
        FreeFlyerConfig(latency_steps=-1)
    assert FreeFlyerConfig(latency_steps=0).latency_steps == 0
