"""The orbit-path ribbons keep their centre line across camera moves, hold a constant pixel width, face the camera, follow the exposure, ride their frame by one transform and reach their bodies through the open-end tips."""

import math
import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from observatory.overlay_usd import ROOT, TIPS, UsdPathCurves, decimate, densify, ribbon_points

FOV = np.radians(60.0)
CANVAS = 1080.0
UNITS = 1000.0
EARTH = np.array([1.5e11 + 2e9, 0.0, 0.0])


def color(r, g, b, a=1.0):
    return int(a * 255) << 24 | int(b * 255) << 16 | int(g * 255) << 8 | int(r * 255)


def circles(count, points):
    theta = np.linspace(0, 2 * np.pi, points)
    return [(np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta))) * 1.5e11 * (i + 1), color(0.2, 0.5, 1.0), "reference", False, "heliocentric", None) for i in range(count)]


def traveled(count, length=1e9):
    part = np.column_stack((np.linspace(0, length, count), np.zeros(count), np.zeros(count)))
    # the overlay repeats the last sample as the open end the body position replaces
    return (np.vstack((part, part[-1])), color(1.0, 0.0, 0.0, 0.5), "active", True, "sun_earth_rotating", None)


def stage_with_paths(count=3, points=500, samples=2):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    paths = UsdPathCurves(stage)
    gathered = circles(count, points) + [traveled(samples)]
    paths.set_geometry(gathered, {count: "Earth"}, {"default": 3.0, "active": 4.0})
    return stage, paths, gathered


def update(paths, eye, scale=2e-5, rotating_origin=(1.5e11, 0, 0)):
    transforms = {"heliocentric": (np.zeros(3), np.eye(3)), "sun_earth_rotating": (np.asarray(rotating_origin, dtype=float), np.eye(3))}
    paths.update(transforms, {"Earth": EARTH}, np.asarray(eye, dtype=float), np.zeros(3), np.eye(3), UNITS, FOV, CANVAS, scale)


def stage_points(mesh):
    local = np.array(mesh.GetPointsAttr().Get(), dtype=float)
    matrix = np.array(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    return np.c_[local, np.ones(len(local))] @ matrix[:, :3]


def slot(paths, index):
    curve = paths.curves[index]
    points = stage_points(curve["group"].mesh)
    edges = points[2 * curve["offset"] : 2 * (curve["offset"] + curve["count"])]
    return (edges[0::2] + edges[1::2]) / 2, np.linalg.norm(edges[0::2] - edges[1::2], axis=1)


def tip(stage, index=0):
    edges = np.array(UsdGeom.Mesh(stage.GetPrimAtPath(TIPS)).GetPointsAttr().Get(), dtype=float)[4 * index : 4 * index + 4]
    return (edges[0::2] + edges[1::2]) / 2


def test_centre_line_stays_fixed_while_the_camera_moves():
    stage, paths, _ = stage_with_paths()
    update(paths, [0, 0, 3e11])
    before, _ = slot(paths, 0)
    update(paths, [1e11, 2e11, 1e11])
    after, _ = slot(paths, 0)
    assert paths.metrics["faced_last"] >= 1
    # eye-relative float32 points a few hundred million stage units out round to tens of units; the centre line itself does not move
    assert np.allclose(before, after, rtol=0, atol=64)
    assert len(paths.curves) == 4 and paths.metrics["curves"] == 4 and paths.metrics["meshes"] == 3


def test_width_subtends_the_requested_pixels():
    stage, paths, _ = stage_with_paths()
    eye = np.array([0, 0, 3e11])
    update(paths, eye)
    centre, width = slot(paths, 0)
    distance = np.linalg.norm(centre - eye / UNITS, axis=1)
    pixels = width / (distance * 2 * np.tan(FOV / 2) / CANVAS)
    assert np.allclose(pixels, 3.0, rtol=1e-3)


def test_ribbon_faces_the_camera():
    centre = np.column_stack((np.linspace(0, 10, 50), np.zeros(50), np.zeros(50)))
    eye = np.array([5.0, -20.0, 3.0])
    points = ribbon_points(centre, eye, np.full(50, 0.1))
    across = points[0::2] - points[1::2]
    assert np.allclose(np.einsum("ij,ij->i", across, centre - eye), 0, atol=1e-9)
    assert np.allclose(across[:, 0], 0, atol=1e-12)


def test_every_quad_shows_its_front_face_to_the_camera():
    stage, paths, _ = stage_with_paths()
    eye = np.array([1e10, -2e11, 3e11])
    update(paths, eye)
    for group in paths.groups.values():
        points = stage_points(group.mesh)
        quads = np.array(group.mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
        a, b, d = points[quads[:, 0]], points[quads[:, 1]], points[quads[:, 3]]
        # a right-handed mesh's front face is counter-clockwise, so its normal points from the face to the viewer; padding quads have no area
        normal = np.cross(b - a, d - a)
        area = np.linalg.norm(normal, axis=1)
        facing = np.einsum("ij,ij->i", normal, eye / UNITS - a)
        assert np.all(facing[area > 1e-6 * area.max()] > 0)


def test_facing_waits_for_the_eye_to_move_and_the_frame_rides_its_transform():
    stage, paths, _ = stage_with_paths()
    update(paths, [0, 0, 3e11])
    faced = paths.metrics["facings"]
    update(paths, [1e7, 0, 3e11])
    assert paths.metrics["facings"] == faced
    before, _ = slot(paths, 3)
    update(paths, [1e7, 0, 3e11], rotating_origin=(1.5e11 + 5e8, 0, 0))
    after, _ = slot(paths, 3)
    assert paths.metrics["facings"] == faced
    assert np.allclose(after - before, [5e8 / UNITS, 0, 0], rtol=0, atol=1e-2)
    update(paths, [0, 2e11, 3e11])
    assert paths.metrics["facings"] > faced


def test_open_end_reaches_the_body_and_emission_follows_exposure():
    stage, paths, _ = stage_with_paths()
    update(paths, [0, 0, 3e11])
    ends = tip(stage)
    assert np.allclose(ends[-1] * UNITS, EARTH, rtol=1e-6)
    centre, _ = slot(paths, 3)
    assert np.allclose(ends[0], centre[-1], rtol=1e-6)
    first = paths.metrics["emission_scale"]
    update(paths, [0, 0, 3e11], scale=4e-5)
    assert math.isclose(paths.metrics["emission_scale"], first / 2, rel_tol=1e-6)


def test_emission_is_the_linear_palette_colour_at_the_display_level():
    stage, paths, _ = stage_with_paths()
    update(paths, [0, 0, 3e11], scale=2.0)
    look = paths.curves[3]["look"]
    # the packed colour carries alpha as a byte
    srgb, alpha = np.array([1.0, 0.0, 0.0]), 127 / 255
    expected = srgb * alpha * paths._level() / 2.0
    # looks are shared by colour rounded to four decimals and stored as float32
    assert np.allclose(np.array(look["emissive"].Get()), expected, rtol=2e-4)
    blue = np.array(paths.curves[0]["look"]["emissive"].Get()) * 2.0 / paths._level()
    # sRGB bytes 51 and 127 decode to 0.0331 and 0.2122 linear
    assert np.allclose(blue, [0.0331, 0.2122, 1.0], atol=5e-4)


def test_each_colour_binds_through_a_face_subset():
    stage, paths, _ = stage_with_paths()
    # a mesh's topology and subsets arrive with its first swap, on the first update
    update(paths, [0, 0, 3e11])
    bound = set()
    for group in paths.groups.values():
        subsets = UsdGeom.Subset.GetGeomSubsets(group.mesh)
        faces = sorted(int(i) for s in subsets for i in s.GetIndicesAttr().Get())
        assert faces == list(range(len(group.mesh.GetFaceVertexCountsAttr().Get())))
        bound |= {str(UsdShade.MaterialBindingAPI(s.GetPrim()).GetDirectBindingRel().GetTargets()[0]) for s in subsets if len(s.GetIndicesAttr().Get())}
    assert bound == {str(c["look"]["material"].GetPath()) for c in paths.curves}


def test_a_growing_path_keeps_its_slot_and_topology():
    stage, paths, gathered = stage_with_paths(samples=300)
    topology = paths.metrics["topology_updates"]
    grown = list(gathered)
    grown[-1] = traveled(400, 1.2e9)
    paths.set_geometry(grown, {3: "Earth"}, {"default": 3.0, "active": 4.0})
    assert paths.metrics["topology_updates"] == topology and paths.curves[3]["count"] == 400
    update(paths, [0, 0, 3e11])
    centre, _ = slot(paths, 3)
    assert len(centre) == 400 and np.allclose(centre[-1] * UNITS, [1.5e11 + 1.2e9, 0, 0], rtol=1e-6)
    assert np.allclose(tip(stage)[-1] * UNITS, EARTH, rtol=1e-6)


def test_a_growing_traveled_path_leaves_the_fixed_paths_faced():
    stage, paths, gathered = stage_with_paths(samples=300)
    update(paths, [0, 0, 3e11])
    fixed = paths.curves[0]["group"]
    faced = fixed.faced
    grown = list(gathered)
    grown[-1] = traveled(320, 1.1e9)
    paths.set_geometry(grown, {3: "Earth"}, {"default": 3.0, "active": 4.0})
    update(paths, [0, 0, 3e11])
    assert fixed.faced is faced and paths.metrics["faced_last"] == 1


def test_facing_again_keeps_the_anchor_so_the_transform_stays_put():
    stage, paths, _ = stage_with_paths()
    update(paths, [0, 0, 3e11])
    group = paths.curves[0]["group"]
    index = group.meshes.index(group.mesh)
    anchor, transform = group.anchors[index].copy(), np.array(group.transforms[index].Get())
    centre, _ = slot(paths, 0)
    # far enough to face again, well inside the re-anchor distance
    update(paths, [4e10, 0, 3e11])
    assert paths.metrics["faced_last"] >= 1 and np.array_equal(group.anchors[index], anchor)
    assert np.array_equal(np.array(group.transforms[index].Get()), transform)
    after, _ = slot(paths, 0)
    assert np.allclose(centre, after, rtol=0, atol=64)


def test_a_new_anchor_reaches_the_screen_only_through_the_hidden_mesh():
    stage, paths, _ = stage_with_paths()
    group = paths.curves[0]["group"]
    visible = lambda i: UsdGeom.Imageable(group.meshes[i].GetPrim()).ComputeVisibility() == UsdGeom.Tokens.inherited  # noqa: E731
    eye = np.array([0, 0, 3e11])
    for _ in range(8):
        update(paths, eye)
    assert group.shown == 0 and group.swap is None and visible(0) and not visible(1)
    anchor = group.anchors[0].copy()
    # close to the innermost path, so the anchor left behind is many times the nearest vertex distance away
    eye = np.array([1.5e11, 0, 1e9])
    shown_on = []
    for _ in range(6):
        update(paths, eye)
        # the mesh on screen never takes a new anchor; its replacement carries it
        assert np.array_equal(group.anchors[0], anchor)
        shown_on.append((visible(0), visible(1)))
        for i in group.live():
            points = np.array(group.meshes[i].GetPointsAttr().Get(), dtype=float)
            matrix = np.array(UsdGeom.Xformable(group.meshes[i]).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            world = np.c_[points, np.ones(len(points))] @ matrix[:, :3]
            curve = paths.curves[0]
            edges = world[2 * curve["offset"] : 2 * (curve["offset"] + curve["count"])]
            # eye-relative float32 points a few hundred million stage units out round to tens of units
            assert np.allclose((edges[0::2] + edges[1::2]) / 2, curve["points"] / UNITS, rtol=0, atol=64)
    # the replacement shows before the old mesh hides, so no update leaves the path off screen
    assert shown_on[0] == (True, False) and (True, True) in shown_on and shown_on[-1] == (False, True)
    assert group.shown == 1 and group.metrics_reanchored == 1 and not np.array_equal(group.anchors[1], anchor)


def test_a_new_centre_line_reaches_the_screen_only_through_the_hidden_mesh():
    stage, paths, gathered = stage_with_paths(samples=300)
    eye = np.array([0, 0, 3e11])
    for _ in range(8):
        update(paths, eye)
    group = paths.curves[3]["group"]
    shown = group.shown
    old = group.held[shown]
    grown = list(gathered)
    grown[-1] = traveled(320, 1.1e9)
    paths.set_geometry(grown, {3: "Earth"}, {"default": 3.0, "active": 4.0})
    seen = []
    for _ in range(6):
        update(paths, eye)
        # whatever is on screen still draws the centre line it was written with
        visible = [i for i in (0, 1) if UsdGeom.Imageable(group.meshes[i].GetPrim()).ComputeVisibility() == UsdGeom.Tokens.inherited]
        seen.append({i: group.held[i] is old for i in visible})
    assert seen[0] == {shown: True}
    assert any(len(row) == 2 for row in seen)
    assert seen[-1] == {1 - shown: False} and group.held[group.shown] is group.buffers


def test_decimating_a_growing_path_keeps_the_vertices_it_had():
    samples = np.random.default_rng(50).normal(size=(20000, 3))
    before = decimate(samples[:9000], 4096)
    after = decimate(samples[:9003], 4096)
    # every interior vertex survives the growth; only the open end moves to the new last sample
    assert len(before) <= 4096 and len(after) <= 4096
    assert np.array_equal(before[:-1], after[: len(before) - 1])
    assert np.array_equal(after[-1], samples[9002])


def test_capture_suspension_hides_and_restores_in_order():
    stage, paths, _ = stage_with_paths()
    root = UsdGeom.Imageable(stage.GetPrimAtPath(ROOT))
    token = paths.suspend()
    assert root.ComputeVisibility() == UsdGeom.Tokens.invisible
    paths.restore(token)
    assert root.ComputeVisibility() == UsdGeom.Tokens.inherited
    with unittest.TestCase().assertRaises(RuntimeError):
        paths.restore(token)


def test_resting_hides_the_paths_but_keeps_them_faced():
    stage, paths, _ = stage_with_paths()
    root = UsdGeom.Imageable(stage.GetPrimAtPath(ROOT))
    update(paths, [0, 0, 3e11])
    paths.rest(True)
    assert root.ComputeVisibility() == UsdGeom.Tokens.invisible
    faced = paths.metrics["facings"]
    update(paths, [1e11, 2e11, 1e11])
    # the route's arrival point is faced while the paths rest, so they return faced for it
    assert paths.metrics["facings"] > faced
    paths.rest(False)
    assert root.ComputeVisibility() == UsdGeom.Tokens.inherited


def test_shrinking_geometry_hides_the_meshes_and_sampling_is_stable():
    stage, paths, _ = stage_with_paths(count=3)
    paths.set_geometry([], {}, {"default": 3.0, "active": 4.0})
    assert all(UsdGeom.Imageable(m.GetPrim()).ComputeVisibility() == UsdGeom.Tokens.invisible for g in paths.groups.values() for m in g.meshes)
    assert UsdGeom.Imageable(stage.GetPrimAtPath(TIPS)).ComputeVisibility() == UsdGeom.Tokens.invisible
    update(paths, [0, 0, 3e11])
    points = np.random.default_rng(50).normal(size=(10000, 3))
    assert np.array_equal(decimate(points, 4096), decimate(points, 4096)) and len(decimate(points, 4096)) <= 4096
    assert np.array_equal(decimate(points, 4096)[-1], points[-1])
    sparse = np.random.default_rng(50).normal(size=(83, 3))
    dense = densify(sparse, 1024)
    assert len(dense) >= 1024 and all(any(np.array_equal(p, q) for q in dense) for p in sparse)
    assert np.linalg.norm(np.diff(dense, axis=0), axis=1).min() > 0


def load_tests(loader, tests, pattern):
    """Collect the module's test functions for the unittest runner the component suite lanes use."""
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn))
