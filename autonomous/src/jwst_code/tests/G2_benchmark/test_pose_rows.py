"""Capture rows for never-flown poses: quaternions reproduce the body rotation, the camera and lamps ride on the
template's mounts, fixed lights stay put, and every row passes the renderers' own pose reader."""
import numpy as np
import pytest

from G2_benchmark.capture.pose_restore import body_matrix, frame_pose
from G2_benchmark.capture.pose_rows import pose_rows, quaternion_xyzw
from tests.G2_benchmark.test_render_flight_cpu import LAMP, SUN, _row


def _random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_quaternions_reproduce_the_body_rotation_through_body_matrix():
    rng = np.random.default_rng(4)
    for rotation in [np.eye(3), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]),
                     *(_random_rotation(rng) for _ in range(50))]:
        q = quaternion_xyzw(rotation)
        assert q[3] >= 0 and np.linalg.norm(q) == pytest.approx(1.0)
        assert np.allclose(body_matrix([0, 0, 0, *q])[:3, :3], rotation.T, atol=1e-9)
    with pytest.raises(ValueError):
        quaternion_xyzw(np.diag([1.0, 1.0, -1.0]))


def test_rows_place_the_camera_and_lamps_on_the_template_mounts():
    template = [_row(0), _row(1)]
    reference = frame_pose(template[0])
    rng = np.random.default_rng(2)
    positions = rng.normal(size=(5, 3)) * 30
    rotations = np.stack([_random_rotation(rng) for _ in range(5)])
    rows = pose_rows(template, positions, rotations, capture_run_id="atlas_test")
    assert [row["frame"]["frame_id"] for row in rows] == list(range(5))
    camera_in_body = np.asarray(template[0]["frame"]["camera_in_body_transform"])
    for row, position, rotation in zip(rows, positions, rotations):
        pose = frame_pose(row)
        assert np.allclose(pose["body_world"][3, :3], position) and np.allclose(pose["body_world"][:3, :3],
                                                                                rotation.T)
        assert np.allclose(pose["camera_world"], camera_in_body @ pose["body_world"])
        assert np.allclose(pose["lights"][SUN], reference["lights"][SUN])          # fixed lights stay put
        assert np.allclose(pose["lights"][LAMP], reference["lamps_in_body"][LAMP] @ pose["body_world"])
        assert row["frame"]["capture_run_id"] == "atlas_test"
        assert row["lighting_state_sha256"] == template[0]["lighting_state_sha256"]
    with pytest.raises(ValueError, match="positions"):
        pose_rows(template, positions[:, :2], rotations, capture_run_id="x")
