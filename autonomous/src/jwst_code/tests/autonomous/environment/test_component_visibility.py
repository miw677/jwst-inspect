"""Optional visible-surface observations retain real occlusion, sidedness and calibration limits."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.surface_survey import (
    COMPONENT_VISIBILITY_PROFILE, DETAIL_VISIBILITY_PROFILE, SurveyGeometry,
    SurfaceSurvey, TensorSurfaceSurvey, TriangleVisibility, aim_camera_rotation,
)


def point_geometry(profile, *, double_sided=False, blocker=False):
    triangles = np.array([[[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]])
    if blocker:
        # A wall halfway along the oblique ray; the rear surface must remain unobserved.
        triangles = np.concatenate((triangles, [[[5., -2., -2.], [5., 2., -2.], [5., 0., 3.]]]))
    return SurveyGeometry(np.zeros((1, 3)), np.array([[0., 0., 1.]]), np.array([0]), np.array([1.]),
        np.array([double_sided]), TriangleVisibility(triangles), np.eye(3), np.zeros(3),
        np.array([1., 1.]), np.array([5000., 5000.]), {}, ('part',), np.array([0]),
        np.array([[.25, .25, .5]]), profile)


def pointing(position):
    forward = -np.asarray(position, dtype=float)
    forward /= np.linalg.norm(forward)
    up = np.array([0., 0., 1.]) if abs(forward[2]) < .9 else np.array([0., 1., 0.])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(right, forward), -forward))


def test_component_surface_requires_allowed_angle_and_resolved_detail():
    visible = point_geometry(COMPONENT_VISIBILITY_PROFILE)
    detail = point_geometry(DETAIL_VISIBILITY_PROFILE)
    for position, expected in [([10., 0., 3.], True), ([10., 0., 1.], False),
                               ([50., 0., 15.], False)]:
        # The last pose passes raw range/pixel scale but fails projected surface resolution.
        assert visible.visible_samples(position, pointing(position)).tolist() == [expected]
        assert detail.visible_samples(position, pointing(position)).tolist() == [expected]
    assert detail.visibility_profile == 'surface_detail_v1'
    assert 'visibility_profile' not in detail.provenance
    assert visible.provenance['incidence_max_deg'] == 75
    assert visible.provenance['maximum_surface_m_per_pixel'] == .02
    assert visible.visibility_profile == 'component_clear_v2'


@pytest.mark.parametrize('position,double_sided,blocker,expected', [
    ([10., 0., 1.], False, True, False),
    ([10., 0., -1.], False, False, False),
    ([10., 0., -3.], True, False, True),
    ([10., 0., 0.], True, False, False),
    ([110., 0., 11.], False, False, False),
])
def test_visible_surface_keeps_occlusion_face_edge_and_range_checks(position, double_sided, blocker, expected):
    g = point_geometry(COMPONENT_VISIBILITY_PROFILE, double_sided=double_sided, blocker=blocker)
    assert g.visible_samples(position, pointing(position)).tolist() == [expected]


def test_visible_surface_does_not_credit_a_point_outside_the_actual_camera_frame():
    g = point_geometry(COMPONENT_VISIBILITY_PROFILE)
    assert not g.visible_samples([10., 0., 1.], np.eye(3)).any()
    with pytest.raises(ValueError, match='visibility profile'):
        point_geometry('unknown')


def test_measurement_flag_distinguishes_empty_camera_view_from_no_camera_frame():
    g = point_geometry(COMPONENT_VISIBILITY_PROFILE, blocker=True)
    survey = SurfaceSurvey(g, FreeFlyerConfig(), 1)
    positions = np.array([[10., 0., 3.]])
    rotations = pointing(positions[0])[None]
    requested = np.ones((1, 1), dtype=bool)
    for time, phase, measured in [(0., MissionPhase.INSPECT, True),
                                  (.1, MissionPhase.INSPECT, False),
                                  (1., MissionPhase.INSPECT, True),
                                  (2., MissionPhase.APPROACH, False)]:
        observed = survey.observe(positions, rotations, np.array([phase]), np.array([time]),
                                  requested=requested, track_history=False)
        assert not observed.any()  # The full wall blocks every actual camera frame.
        assert survey.last_measured.tolist() == [measured]
    assert not survey.covered.any()
    survey.reset([0])
    assert survey.last_measured.tolist() == [False]


@pytest.mark.parametrize('profile', [COMPONENT_VISIBILITY_PROFILE, DETAIL_VISIBILITY_PROFILE])
def test_cpu_and_tensor_optical_masks_agree_with_real_cpu_rays(monkeypatch, profile):
    """Exercise both optical implementations; GPU ray execution is a separate native test."""
    torch = pytest.importorskip('torch')

    class CpuRayAdapter:
        def __init__(self, bvh, device):
            self.bvh, self.device = bvh, device

        def clear(self, origins, points, eligible):
            result = torch.zeros_like(eligible)
            for i in range(len(origins)):
                mask = eligible[i].cpu().numpy()
                result[i, eligible[i]] = torch.as_tensor(
                    self.bvh.clear(origins[i].cpu().numpy(), points.cpu().numpy()[mask]), device=self.device)
            return result

    monkeypatch.setitem(sys.modules, 'autonomous.environment.surface_visibility_gpu',
                        SimpleNamespace(TensorTriangleVisibility=CpuRayAdapter))
    g, cfg = point_geometry(profile), FreeFlyerConfig()
    cpu, tensor = SurfaceSurvey(g, cfg, 1), TensorSurfaceSurvey(g, cfg, 1, 'cpu')
    positions = np.array([[10., 0., 3.]])
    rotations = pointing(positions[0])[None]
    phases, times = np.array([MissionPhase.INSPECT]), np.array([0.])
    expected = cpu.observe(positions, rotations, phases, times)
    actual = tensor.observe(*[torch.as_tensor(x) for x in (positions, rotations, phases, times)])
    np.testing.assert_array_equal(actual.numpy(), expected)
    np.testing.assert_array_equal(tensor.last_measured.numpy(), cpu.last_measured)
    assert bool(expected.any())
    for phase, time in [(MissionPhase.INSPECT, .1), (MissionPhase.INSPECT, 1.), (MissionPhase.APPROACH, 2.)]:
        phases, times = np.array([phase]), np.array([time])
        expected = cpu.observe(positions, rotations, phases, times)
        actual = tensor.observe(*[torch.as_tensor(x) for x in (positions, rotations, phases, times)])
        np.testing.assert_array_equal(actual.numpy(), expected)
        np.testing.assert_array_equal(tensor.last_measured.numpy(), cpu.last_measured)
    cpu.reset([0])
    tensor.reset([0])
    np.testing.assert_array_equal(tensor.last_measured.numpy(), cpu.last_measured)


def test_paired_witnesses_match_scalar_measurements():
    g = point_geometry(COMPONENT_VISIBILITY_PROFILE)
    positions = np.array([[10., 0., 3.], [10., 0., 1.], [50., 0., 15.], [0., 0., -10.]])
    rotations = np.array([pointing(p) for p in positions])
    scalar = [bool(g.visible_samples(p, r)[0]) for p, r in zip(positions, rotations)]
    np.testing.assert_array_equal(g.visible_sample_pairs(positions, rotations, [0] * 4), scalar)
    assert not g.visible_sample_pairs(positions[:0], rotations[:0], []).any()


def test_calibrated_aim_accounts_for_camera_mount_and_fixed_optical_up():
    g = point_geometry(COMPONENT_VISIBILITY_PROFILE)
    g.camera_rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    g.camera_offset_m = np.array([.3, .2, -.1])
    position = np.array([10., 0., 3.])
    up = np.array([0., 0., 1.])
    rotation = aim_camera_rotation(g, position, g.points[0], up=up)
    optical = rotation @ g.camera_rotation
    origin = position + rotation @ g.camera_offset_m
    forward = g.points[0] - origin
    forward /= np.linalg.norm(forward)
    np.testing.assert_allclose(-optical[:, 2], forward, atol=1e-11)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1)
    assert g.visible_samples(position, rotation)[0]
    assert g.visible_sample_pairs(position, rotation, [0])[0]
    with pytest.raises(ValueError):
        aim_camera_rotation(g, [0., 0., 0.], [0., 0., 0.])
