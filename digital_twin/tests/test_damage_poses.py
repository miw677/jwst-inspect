"""Geometry of the damage-site pose rule: sphere exit, rotation about the normal and the off-specular tilt."""

import math

import numpy as np
import pytest

from observatory import damage_poses as dp


def test_shell_point_lands_on_sphere_along_direction():
    centre = np.array([-3.97, 0.0, 5.24])
    site = centre + np.array([5.0, 1.0, -0.5])
    direction = np.array([0.94, 0.02, 0.34])
    eye, t = dp.shell_point(site, direction, centre, 26.69)
    assert np.linalg.norm(eye - centre) == pytest.approx(26.69, abs=1e-9)
    assert t > 0
    assert np.allclose((eye - site) / t, direction / np.linalg.norm(direction))


def test_shell_point_refuses_site_outside_sphere():
    with pytest.raises(ValueError):
        dp.shell_point(np.array([30.0, 0, 0]), np.array([1.0, 0, 0]), np.zeros(3), 26.0)


def test_rotate_keeps_angle_to_axis():
    axis = np.array([0.0, 0.0, 1.0])
    v = np.array([math.sin(0.3), 0.0, math.cos(0.3)])
    r = dp.rotate(v, axis, math.radians(90))
    assert r @ axis == pytest.approx(v @ axis)
    assert np.allclose(r, [0.0, math.sin(0.3), math.cos(0.3)])


def test_off_specular_tilts_only_below_floor():
    normal = np.array([0.0, 0.0, 1.0])
    tangent = np.array([1.0, 0.0, 0.0])
    steep = np.array([math.sin(math.radians(2)), 0.0, math.cos(math.radians(2))])
    u, out, angle, tilt = dp.off_specular(steep, normal, tangent, math.radians(6))
    assert math.degrees(math.acos(u @ out)) == pytest.approx(6.0)
    assert math.degrees(angle) == pytest.approx(2.0)
    assert math.degrees(tilt) == pytest.approx(4.0)
    wide = np.array([math.sin(math.radians(20)), 0.0, math.cos(math.radians(20))])
    u2, _, _, tilt2 = dp.off_specular(wide, normal, tangent, math.radians(6))
    assert tilt2 == 0.0 and np.allclose(u2, wide)


def test_range_point_sits_at_the_range_along_the_direction():
    site = np.array([1.0, -2.0, 3.0])
    direction = np.array([0.0, 3.0, 4.0])
    eye = dp.range_point(site, direction, 22.5)
    assert np.linalg.norm(eye - site) == pytest.approx(22.5)
    assert np.allclose((eye - site) / 22.5, direction / 5.0)
    with pytest.raises(ValueError):
        dp.range_point(site, direction, 0.0)


def test_candidate_directions_start_on_the_line_and_keep_the_normal_angle():
    record = {"centroid_world_m": [0.0, 0.0, 0.0], "surface_normal_world": [0.0, 0.0, 1.0], "surface_tangent_world": [1.0, 0.0, 0.0]}
    view = np.array([math.sin(math.radians(30)), 0.0, math.cos(math.radians(30))]) * 25.0
    directions, out, angle, tilt, azimuths = dp.candidate_directions(record, view, min_off_specular_rad=math.radians(6), azimuth_step_rad=math.radians(45))
    assert len(directions) == len(azimuths) == 1 + 2 * 4
    assert np.allclose(directions[0], view / 25.0) and tilt == 0.0 and math.degrees(angle) == pytest.approx(30.0)
    assert np.allclose(directions @ out, math.cos(math.radians(30)))


def test_pick_candidate_needs_both_clear_and_outside():
    assert dp.pick_candidate(np.array([True, True, False]), np.array([False, True, True])) == 1
    assert dp.pick_candidate(np.array([True, False]), np.array([False, True])) is None


def test_off_specular_uses_the_side_the_line_lies_on():
    normal = np.array([0.0, 0.0, 1.0])
    below = np.array([0.0, math.sin(math.radians(50)), -math.cos(math.radians(50))])
    u, out, angle, tilt = dp.off_specular(below, normal, np.array([1.0, 0, 0]), math.radians(6))
    assert np.allclose(out, [0, 0, -1]) and tilt == 0.0 and math.degrees(angle) == pytest.approx(50.0)
