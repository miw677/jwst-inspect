"""Tests corresponding to autonomous/environment/test_flight_math.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.flight_math import camera_world_transform
from dataclasses import replace
import math
import numpy as np
import pytest


def test_camera_transform_uses_mount_and_true_xyzw_pose_without_usd():
    mount = np.eye(4)
    mount[:3, 3] = [2, 0, 0]
    pose = [5, 6, 7, 0, 0, np.sqrt(.5), np.sqrt(.5)]
    matrix = camera_world_transform(pose, mount)
    np.testing.assert_allclose(matrix[:3, 3], [5, 8, 7], atol=1e-12)
    np.testing.assert_allclose(matrix[:3, :3] @ [-1, 0, 0], [0, -1, 0], atol=1e-12)
    with pytest.raises(ValueError):
        camera_world_transform([5, 6, 7, 0, 0, 0, 0], mount)


def test_braking_angle_uses_runtime_inertia_torque_and_fixed_allowance():
    cfg=FreeFlyerConfig(inertia_kgm2=1.6,max_torque_nm=.1,
                       angular_velocity_limit_radps=.3,dt_s=.2,latency_steps=2)
    assert cfg.angular_braking_angle_rad==pytest.approx(.72+math.radians(2))
    assert replace(cfg,latency_steps=0).angular_braking_angle_rad==pytest.approx(cfg.angular_braking_angle_rad)
