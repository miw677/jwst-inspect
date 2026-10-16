"""Regional pole guidance stays solvable without changing ordinary calibrated candidate roll."""

from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.environment.definitions import MissionPhase
from autonomous.environment.segment_nbv_planner import SegmentNBVPlanner
from autonomous.environment.surface_survey import aim_camera_rotation


# Frozen native MLI seed-51 failure at step 4704, original candidate 295.
POSITION = np.array([-.33185672760009766, .8566219806671143, 27.412050247192383])
GOAL = np.array([21.4770905972762, -16.300346048033365, 4.851247292585012])
AIM = np.array([.38898125278237206, .012156602798743553, 3.9365400661502834])
ROTATION = np.array([[.783272937599075, .6210645626108457, -.027610039730402353],
                     [-.6206790753016741, .7837594076430592, .02187867486069118],
                     [.035227698016961545, 0., .9993793120194283]])
CURRENT_QUATERNION = np.array([-.6065817475318909, .24045144021511078,
                               -.6968351006507874, -.2977631688117981])
CURRENT_QUATERNION /= np.linalg.norm(CURRENT_QUATERNION)


def planner_fixture():
    """Retain the real calibration/candidate while avoiding unrelated mesh construction in these tests."""
    planner = SegmentNBVPlanner.__new__(SegmentNBVPlanner)
    planner.geometry = SimpleNamespace(
        camera_rotation=np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]),
        camera_offset_m=np.array([-.27449999547004467, -.31199999153614044, .02499999984866008]))
    planner.cfg = SimpleNamespace(standoff_m=np.linalg.norm(GOAL))
    planner.active = np.array([True])
    planner.goal = np.array([0])
    planner.viewpoints, planner.aim_points = GOAL[None].copy(), AIM[None].copy()
    planner.rotation_cache = {0: ROTATION.copy()}
    return planner


def assert_calibrated_aim(planner, position, rotation):
    """Check the independently reconstructed optical centre and boresight, not solver iteration count."""
    optical = rotation @ planner.geometry.camera_rotation
    origin = position + rotation @ planner.geometry.camera_offset_m
    direction = AIM - origin
    direction /= np.linalg.norm(direction)
    np.testing.assert_allclose(-optical[:, 2], direction, atol=1e-10)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.)


def test_native_mli_pose_uses_solvable_transit_up_without_changing_shared_solver():
    planner = planner_fixture()
    fixed_up = (ROTATION @ planner.geometry.camera_rotation)[:, 1]
    with pytest.raises(ValueError, match="did not converge"):
        aim_camera_rotation(planner.geometry, POSITION, AIM, up=fixed_up)
    active, rotations = planner.attitude_guidance(
        POSITION[None], [MissionPhase.INSPECT], CURRENT_QUATERNION[None])
    assert active.tolist() == [True]
    assert_calibrated_aim(planner, POSITION, rotations[0])
    np.testing.assert_array_equal(planner.rotation_cache[0], ROTATION)


@pytest.mark.parametrize('phase', [MissionPhase.INSPECT, MissionPhase.HOVER])
def test_candidate_endpoint_preserves_exact_witness_rotation_after_transit(phase):
    planner = planner_fixture()
    planner.attitude_guidance(POSITION[None], [phase], CURRENT_QUATERNION[None])
    active, rotations = planner.attitude_guidance(GOAL[None], [phase])
    assert active[0]
    np.testing.assert_allclose(rotations[0], ROTATION, atol=1e-12, rtol=0)
    assert_calibrated_aim(planner, GOAL, rotations[0])


def test_near_parallel_up_transit_is_continuous():
    planner = planner_fixture()
    fixed_up = (ROTATION @ planner.geometry.camera_rotation)[:, 1]
    previous = None
    for offset in np.linspace(-.1, .1, 101):
        position = AIM + 25 * fixed_up + np.array([offset, 0., 0.])
        _, rotations = planner.attitude_guidance(
            position[None], [MissionPhase.INSPECT], CURRENT_QUATERNION[None])
        assert_calibrated_aim(planner, position, rotations[0])
        if previous is not None:
            assert np.linalg.norm(rotations[0] - previous) < .001
        previous = rotations[0]


def test_original_candidate_antipode_remains_continuous_on_safe_shell():
    planner = planner_fixture()
    radius = np.linalg.norm(GOAL)
    direction = (AIM - GOAL) / np.linalg.norm(AIM - GOAL)
    projection = AIM @ direction
    distance = -projection + np.sqrt(projection ** 2 + radius ** 2 - AIM @ AIM)
    opposite = AIM + distance * direction
    for axis in np.eye(3):
        previous = None
        for offset in np.linspace(-.001, .001, 201):
            position = opposite + offset * axis
            position *= radius / np.linalg.norm(position)
            _, rotations = planner.attitude_guidance(
                position[None], [MissionPhase.INSPECT], CURRENT_QUATERNION[None])
            assert_calibrated_aim(planner, position, rotations[0])
            if previous is not None:
                assert np.linalg.norm(rotations[0] - previous) < 1e-5
            previous = rotations[0]


def test_pole_cap_edge_restores_original_fixed_up_continuously():
    planner = planner_fixture()
    up = (ROTATION @ planner.geometry.camera_rotation)[:, 1]
    side = np.cross(up, [1., 0., 0.])
    side /= np.linalg.norm(side)
    previous = None
    for sine in np.linspace(.09999, .10001, 101):
        position = AIM + 25 * (up * np.sqrt(1 - sine * sine) + side * sine)
        _, rotations = planner.attitude_guidance(
            position[None], [MissionPhase.INSPECT], CURRENT_QUATERNION[None])
        assert_calibrated_aim(planner, position, rotations[0])
        if sine >= .1:
            np.testing.assert_array_equal(rotations[0], aim_camera_rotation(planner.geometry, position, AIM, up))
        if previous is not None:
            assert np.linalg.norm(rotations[0] - previous) < 1e-4
        previous = rotations[0]


def test_total_and_other_maneuvers_do_not_enter_regional_aim_solver():
    planner = planner_fixture()
    # This position would be invalid for regional aiming, so unchanged inactive rows must bypass it.
    for phase in (MissionPhase.ABORT, MissionPhase.RETURN, MissionPhase.OUTER_ORBIT):
        active, rotations = planner.attitude_guidance(AIM[None], [phase])
        assert not active.any()
        np.testing.assert_array_equal(rotations[0], np.eye(3))
    planner.active[:] = False
    active, _ = planner.attitude_guidance(AIM[None], [MissionPhase.INSPECT])
    assert not active.any()
    planner.active[:] = True
    with pytest.raises(ValueError, match="finite body position"):
        planner.attitude_guidance(AIM[None], [MissionPhase.INSPECT])


@pytest.mark.parametrize('quaternions', [None, np.empty((0, 4)), np.zeros(4), np.zeros((1, 4)),
                                      np.ones((1, 4)), np.full((1, 4), np.nan), np.zeros((1, 3))])
def test_invalid_actual_attitudes_fail_closed_at_the_pole(quaternions):
    with pytest.raises(ValueError, match="Regional pole guidance requires"):
        planner_fixture().attitude_guidance(POSITION[None], [MissionPhase.INSPECT], quaternions)


def test_nonfinite_actual_position_is_rejected_before_pole_guidance():
    with pytest.raises(ValueError, match="finite body position"):
        planner_fixture().attitude_guidance(np.full((1, 3), np.nan), [MissionPhase.INSPECT],
                                           CURRENT_QUATERNION[None])
