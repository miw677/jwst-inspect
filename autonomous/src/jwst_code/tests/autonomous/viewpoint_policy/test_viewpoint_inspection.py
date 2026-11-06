"""Christian's inspection rule on our atlas (inspection.py): the geometric rule on a small scene, the external
samples, and, where his camera-nav kit is on the machine, agreement with his own visibility rule and RGB assessor."""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

from autonomous.environment.surface_survey import TriangleVisibility
from autonomous.viewpoint_policy import inspection  # noqa: E402
from autonomous.viewpoint_policy.inspection import (
    ASSESSOR, InspectionRule, accepted_mask, assign_components, external_mask, geometric_mask, intrinsics,
    load_assessor)


KIT = Path(os.environ.get("CAMERA_NAV_KIT", "/data/groups/autonomous/runs/camera-nav-kit/v2/o2"))
needs_kit = pytest.mark.skipif(not (KIT / ASSESSOR).is_file(), reason="Christian's camera-nav kit is not here")
RULE = InspectionRule(min_incidence_cos=math.cos(math.radians(75)), max_gsd_m=0.02, min_dwell_s=4.0,
                      edge_margin_fraction=0.04, ray_tolerance_m=0.003, external_directions=42,
                      components=("a", "b"), targets={"a": {}, "b": {}},
                      prefixes={"a": ("/World/Mirror/",), "b": ("/World/Bus/", "/World/Boom/")})
CAMERA = {"fx": 2000.0, "fy": 2000.0, "width": 640, "height": 480}
DOWN = np.eye(3)                     # camera-to-world: camera axes are the world's, so it looks down -Z, +Y up
ABOVE = np.array([0.0, 0.0, 20.0])


def square(x0, x1, y0, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return [(a, b, c), (a, c, d)]


def small_scene():
    """A ground plate under the camera, an occluder 1 m above part of it, and decals 2 mm and 5 mm above it."""
    triangles = (square(-3, 3, -3, 3, 0.0) + square(0.5, 1.5, 0.5, 1.5, 1.0)
                 + square(-1.5, -0.5, -1.5, -0.5, 0.002) + square(-1.5, -0.5, 0.5, 1.5, 0.005))
    return np.asarray(triangles, dtype=float)


def test_the_geometric_rule_on_a_small_scene():
    tilted = np.array([math.sin(math.radians(70)), 0.0, math.cos(math.radians(70))])
    cases = [  # (point, normal, external, counts, why)
        ((0.0, 0.0, 0.0), (0, 0, 1), True, True, "straight below, 1 cm per pixel"),
        ((1.0, 1.0, 0.0), (0, 0, 1), True, False, "under the occluder"),
        ((-1.0, -1.0, 0.0), (0, 0, 1), True, True, "under a decal 2 mm above: within the 3 mm tolerance"),
        ((-1.0, 1.0, 0.0), (0, 0, 1), True, False, "under a decal 5 mm above: hidden"),
        ((2.98, 0.0, 0.0), (0, 0, 1), True, False, "inside the 4 % edge margin"),
        ((2.90, 0.0, 0.0), (0, 0, 1), True, True, "just inside the margin"),
        ((0.2, -1.8, 0.0), (1, 0, 0), True, False, "seen edge-on: beyond 75 degrees"),
        ((0.3, 0.3, 0.0), tuple(tilted), True, False, "about 71 degrees: within the angle, but 3 cm per pixel"),
        ((-0.3, 0.3, 0.0), (0, 0, -1), True, True, "either face counts"),
        ((0.6, -0.6, 0.0), (0, 0, 1), False, False, "not external"),
    ]
    points = np.array([c[0] for c in cases], dtype=float)
    normals = np.array([c[1] for c in cases], dtype=float)
    external = np.array([c[2] for c in cases])
    clear = TriangleVisibility(small_scene()).clear
    mask = geometric_mask(points, normals, external, ABOVE, DOWN, CAMERA, RULE, clear)
    for (_, _, _, expected, why), got in zip(cases, mask):
        assert bool(got) == expected, why


def test_external_samples_have_a_free_ray_out_of_the_target():
    cube = []
    for axis in range(3):
        for side in (-1.0, 1.0):
            for tri in square(-1, 1, -1, 1, side):
                cube.append([np.roll(np.asarray(v), axis - 2) for v in tri])
    inner = square(-0.5, 0.5, -0.5, 0.5, 0.0)
    clear = TriangleVisibility(np.asarray(cube + inner, dtype=float)).clear
    on_faces = np.array([[1.0, 0.2, -0.3], [-0.4, -1.0, 0.1], [0.3, 0.6, 1.0]])
    inside = np.array([[0.1, 0.2, 0.0], [-0.3, 0.0, 0.0]])
    found = external_mask(np.concatenate([on_faces, inside]), clear, RULE.external_directions)
    assert found.tolist() == [True, True, True, False, False]


def well(half=0.1, depth=2.0):
    """An open-topped square well in the ground: a floor at -depth, four walls up to 0 and, just under the floor, a
    plate wider than the external test's reach, so nothing leaves the floor downward."""
    walls = []
    for x in (-half, half):
        walls += [((x, -half, -depth), (x, half, -depth), (x, half, 0.0)), ((x, -half, -depth), (x, half, 0.0),
                                                                             (x, -half, 0.0))]
    for y in (-half, half):
        walls += [((-half, y, -depth), (half, y, -depth), (half, y, 0.0)), ((-half, y, -depth), (half, y, 0.0),
                                                                             (-half, y, 0.0))]
    ground = square(-600, 600, -600, 600, -depth - 0.05)
    return np.asarray(square(-half, half, -half, half, -depth) + walls + ground, dtype=float)


def test_a_finer_external_test_finds_the_floor_of_a_narrow_well():
    """--external-directions: the floor of a deep narrow well has a free ray out only within 3 degrees of straight
    up, which his 42 directions (and 168) miss and 4,096 find; a sample outside the well is external either way. A
    command with a count below 1 is refused before anything is built."""
    clear = TriangleVisibility(well()).clear
    samples = np.array([[0.0, 0.0, -2.0], [0.1, 0.0, -1.0]])        # the well's floor; the outside of a wall
    assert external_mask(samples, clear, RULE.external_directions).tolist() == [False, True]
    assert external_mask(samples, clear, 4 * RULE.external_directions).tolist() == [False, True]
    assert external_mask(samples, clear, 4096).tolist() == [True, True]
    with pytest.raises(SystemExit):
        inspection.main(["build", "out.npz", "--truth", "t.npz", "--atlas-dir", ".", "--kit", ".",
                         "--external-directions", "0"])


def test_components_follow_his_part_prefixes_and_leave_other_parts_out():
    paths = ["Mirror/Segment_00/Geom", "Bus/Panel_002/Geom", "Boom/Segment_1/Geom", "ThermalBlanket/B/Geom",
             "MirrorBackplane/S/Geom"]
    assert assign_components(paths, RULE).tolist() == [0, 1, 1, -1, -1]


# ========================================================================================================
# AGAINST HIS OWN CODE (his kit)
# ========================================================================================================
def brute_force_raycast(triangles):
    """His raycast contract: (first hit distance per ray, inf when none, ...)."""
    def raycast(origins, directions):
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        e1, e2 = b - a, c - a
        hits = np.full(len(origins), np.inf)
        for k, (o, d) in enumerate(zip(origins, directions)):
            p = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, p)
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            s = o - a
            u = np.einsum("ij,ij->i", s, p) * inv
            q = np.cross(s, e1)
            v = (q @ d) * inv
            t = np.einsum("ij,ij->i", e2, q) * inv
            valid = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9)
            if valid.any():
                hits[k] = t[valid].min()
        return hits, None
    return raycast


def his_module(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, KIT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_kit
def test_our_geometric_rule_is_his_visibility_rule():
    his = his_module("runtime/native63-working-v1/campaign/task/geometry.py", "christian_geometry")
    rng = np.random.default_rng(50)
    centres = rng.uniform(-2.5, 2.5, size=(40, 3)) * [1, 1, 0.4]
    triangles = np.asarray([c + rng.normal(scale=0.6, size=(3, 3)) for c in centres] + small_scene().tolist())
    pick = rng.integers(len(triangles), size=600)
    w = rng.dirichlet(np.ones(3), size=600)
    points = np.einsum("ni,nij->nj", w, triangles[pick])
    cross = np.cross(triangles[pick, 1] - triangles[pick, 0], triangles[pick, 2] - triangles[pick, 0])
    normals = cross / np.linalg.norm(cross, axis=1, keepdims=True)
    quality = {"min_incidence_cos": RULE.min_incidence_cos, "max_ground_sample_distance_m": RULE.max_gsd_m,
               "ray_tolerance_m": RULE.ray_tolerance_m, "edge_margin_fraction": RULE.edge_margin_fraction}
    clear = TriangleVisibility(triangles).clear
    for origin in (ABOVE, np.array([3.0, -2.0, 18.0])):
        forward = -origin / np.linalg.norm(origin)
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        rotation = np.column_stack([right, np.cross(right, forward), -forward])     # camera-to-world, -Z forward
        theirs = his.visibility_mask(points, normals, origin, rotation, CAMERA, quality, brute_force_raycast(triangles))
        ours = geometric_mask(points, normals, np.ones(len(points), dtype=bool), origin, rotation, CAMERA, RULE, clear)
        assert theirs.sum() > 50
        assert np.array_equal(ours, theirs)


@needs_kit
def test_accepted_is_his_assessor_on_the_capture():
    assessor = load_assessor(KIT)
    x = np.arange(CAMERA["width"])
    stripes = (128 + 100 * np.sin(2 * np.pi * x / 10.0))[None, :].repeat(CAMERA["height"], 0)
    gray = np.where(x[None, :] < CAMERA["width"] // 2, stripes, 128.0)
    rgb = np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=2)    # as our RTX images
    xs = np.linspace(-2.6, 2.6, 12)
    points = np.array([(px, py, 0.0) for px in xs for py in (-1.0, 0.0, 1.0)])
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    groups = np.zeros(len(points), dtype=np.int64)
    weights = np.ones(len(points))
    clear = TriangleVisibility(np.asarray(square(-3, 3, -3, 3, 0.0), dtype=float)).clear
    geometric = geometric_mask(points, normals, np.ones(len(points), dtype=bool), ABOVE, DOWN, CAMERA, RULE, clear)
    ours, _ = accepted_mask(assessor, rgba, ABOVE, DOWN, CAMERA, points, normals, groups, weights, geometric, ("a",),
                            capture_id="test", view=0)
    direct = assessor.assess_capture_detailed(
        rgb, camera_position_m=ABOVE, camera_rotation=DOWN, intrinsics=intrinsics(CAMERA), sample_positions_m=points,
        sample_groups=groups, sample_weights_m2=weights, geometric_mask=geometric, component_ids=["a"],
        capture_id="test", t_s=0.0, view_id=0, sample_normals=normals)["arrays"]["accepted_mask"]
    assert np.array_equal(ours, direct)
    striped = points[:, 0] < 0                       # the image's left half: x < 0 on the ground
    assert ours[striped & geometric].any() and not ours[~striped].any()
    assert not (ours & ~geometric).any()
