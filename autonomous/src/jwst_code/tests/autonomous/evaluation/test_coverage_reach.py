"""Camera-aware coverage: the whole-target combination of the regional fractions, and the reach analysis."""

from autonomous.environment.surface_survey import SurveyGeometry
from autonomous.evaluation.coverage_reach import camera_coverage_fraction, reach, shell_viewpoints, summarize
import math
import numpy as np
import pytest


def _plate(centre, u, v):
    centre, u, v = (np.asarray(x, dtype=float) for x in (centre, u, v))
    a, b, c, d = centre - u - v, centre + u - v, centre + u + v, centre - u + v
    return [[a, b, c], [a, c, d]]


def _geometry():
    # Mirror: a 1 m plate facing +X. Sunshield: two stacked 2 m plates facing +Z, 1 mm apart; the lower one is
    # covered from above and faces away from every viewpoint below, so it can never be seen (a wider gap would let a
    # viewpoint 15 degrees above the edge see a strip of it between the plates: 0.1 m shows about 60 % of it).
    mirror = _plate((1.0, 0.0, 0.0), (0, 0.5, 0), (0, 0, 0.5))
    upper = _plate((0.0, 0.0, 0.001), (1, 0, 0), (0, 1, 0))
    lower = _plate((0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0))
    triangles = np.asarray(mirror + upper + lower)
    return SurveyGeometry.from_triangles(
        triangles, [0, 0, 1, 1, 1, 1], [False] * 6, camera_rotation=np.eye(3), camera_offset_m=np.zeros(3),
        tan_half_fov=np.array([0.27, 0.22]), focal_pixels=np.array([4638.0, 4638.0]), provenance={}, samples_per_region=256)


def test_whole_target_camera_coverage_is_the_area_weighted_regional_coverage():
    episode = {"mirror_coverage_fraction": "0.98", "sunshield_coverage_fraction": "0.25"}
    assert camera_coverage_fraction(episode, {"mirror": 28.0, "sunshield": 1142.0}) == pytest.approx(
        (0.98 * 28 + 0.25 * 1142) / 1170)
    assert math.isnan(camera_coverage_fraction({"mirror_coverage_fraction": ""}, {"mirror": 1.0}))
    assert math.isnan(camera_coverage_fraction(episode, {}))                 # no surface survey on this scene


def test_reach_finds_what_any_viewpoint_on_the_shell_can_see_and_what_centre_pointing_needs():
    geometry = _geometry()
    summary = summarize(geometry, reach(geometry, shell_viewpoints(400, 6.0)), half_angles_deg=(5.0, 90.0))
    assert summary["mirror"]["reachable_fraction"] == pytest.approx(1.0)
    assert summary["sunshield"]["reachable_fraction"] == pytest.approx(0.5, abs=0.02)   # the hidden lower plate
    whole = summary["whole"]
    assert whole["area_m2"] == pytest.approx(summary["mirror"]["area_m2"] + summary["sunshield"]["area_m2"])
    # With viewpoints all around, every reachable sample lies near the centre line of some view, so even a narrow
    # camera pointed at the centre reaches it eventually.
    assert whole["centre_pointing_fraction"]["90"] == pytest.approx(whole["reachable_fraction"])
    assert whole["centre_pointing_fraction"]["5"] == pytest.approx(whole["reachable_fraction"])
    # From one viewpoint on +X, 5 m in front of the 1 m mirror, its corners sit about 8 degrees off the centre line:
    # a 5 degree camera pointed at the centre sees only its middle, a wide one all of it.
    one = summarize(geometry, reach(geometry, np.array([[6.0, 0.0, 0.0]])), half_angles_deg=(5.0, 90.0))["mirror"]
    assert one["reachable_fraction"] == pytest.approx(1.0)
    assert 0.2 < one["centre_pointing_fraction"]["5"] < 0.9 and one["centre_pointing_fraction"]["90"] == pytest.approx(1.0)
    assert 5.0 < one["half_angle_for_all_reachable_deg"] < 10.0


def test_pixel_size_limit_hides_a_surface_seen_from_too_far():
    geometry = _geometry()
    near = summarize(geometry, reach(geometry, shell_viewpoints(200, 6.0)))
    far = summarize(geometry, reach(geometry, shell_viewpoints(200, 200.0)))   # 200 m: about 4 cm per pixel
    assert near["mirror"]["reachable_fraction"] == pytest.approx(1.0) and far["mirror"]["reachable_fraction"] == 0.0
