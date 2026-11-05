"""Frame transforms, principal frames, hull volumes and inertia, against analytic answers.

Every geometric claim in the run stands on these six functions: the observatory frame the V1/V2/V3 axes are
measured in, the principal frame each component's box is built from, the hull volume the mass model divides,
and the inertia tensor the physics checks compare against. Analytic ground truth exists for all of them on
shapes a test can construct, which makes this the one part of the pipeline where a numerical error has nowhere
to hide.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull

import nbsource


@pytest.fixture(scope="module")
def frames():
    return nbsource.load_functions(
        ["rotation_matrix_axis_angle", "rotation_quaternion_axis_angle", "frame_fit_plane", "ecliptic_to_stage"],
        {"np": np, "math": math})


@pytest.fixture(scope="module")
def geometry():
    return nbsource.load_functions(["cloud_principal_frame", "hull_measure", "box_inertia"],
                                  {"np": np, "ConvexHull": ConvexHull})


def test_the_two_rotation_implementations_agree_everywhere(frames):
    """Rodrigues and the quaternion form are the notebook's independent paths, and the frame check reports their gap.

    That reported agreement is only evidence if the two are genuinely different code, so this walks a grid of
    axes and angles including the degenerate ones (zero, pi, and past a full turn) where the two forms are most
    likely to diverge.
    """
    rng = np.random.default_rng(7)
    axes = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([1.0, 1.0, 1.0]), np.array([-3.0, 0.5, 2.0])]
    axes += [rng.normal(size=3) for _ in range(12)]
    angles = [0.0, 1e-9, 0.1, math.pi / 4, math.pi / 2, math.pi - 1e-7, math.pi, 2.5 * math.pi, -1.3]
    worst = 0.0
    for axis in axes:
        for angle in angles:
            rodrigues = frames["rotation_matrix_axis_angle"](axis, angle)
            quaternion = frames["rotation_quaternion_axis_angle"](axis, angle)
            worst = max(worst, float(np.abs(rodrigues - quaternion).max()))
    assert worst < 1e-12, f"the two rotation paths disagree by {worst:.2e}, so their agreement proves nothing"


def test_a_rotation_is_orthonormal_right_handed_and_invertible_by_its_negation(frames):
    """The three properties the frame report asserts on the measured observatory rotation."""
    rng = np.random.default_rng(11)
    for _ in range(25):
        axis, angle = rng.normal(size=3), rng.uniform(-4, 4)
        R = frames["rotation_matrix_axis_angle"](axis, angle)
        assert np.abs(R @ R.T - np.eye(3)).max() < 1e-13
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-13)
        back = frames["rotation_matrix_axis_angle"](axis, -angle)
        assert np.abs(R @ back - np.eye(3)).max() < 1e-13
        assert np.abs(R @ np.asarray(axis, dtype=float) - np.asarray(axis, dtype=float)).max() < 1e-12, "the axis is fixed by its own rotation"


def test_a_quarter_turn_maps_the_axes_the_way_the_right_hand_rule_says(frames):
    """One case with an answer nobody has to compute: z by 90 degrees sends x to y."""
    R = frames["rotation_matrix_axis_angle"]([0, 0, 1], math.pi / 2)
    assert np.allclose(R @ np.array([1.0, 0, 0]), [0, 1, 0], atol=1e-15)
    assert np.allclose(R @ np.array([0, 1.0, 0]), [-1, 0, 0], atol=1e-15)


def test_the_plane_fit_recovers_a_known_normal_through_noise(frames):
    """The sunshield stack and the aperture plane are both read off this fit."""
    rng = np.random.default_rng(3)
    normal = np.array([1.0, 2.0, -0.5])
    normal /= np.linalg.norm(normal)
    basis = np.linalg.svd(np.eye(3) - np.outer(normal, normal))[0][:, :2]
    centre_true = np.array([4.0, -1.0, 2.0])
    points = centre_true + (rng.uniform(-5, 5, size=(400, 2)) @ basis.T) + rng.normal(scale=1e-3, size=(400, 3)) * normal

    centre, fitted, singular = frames["frame_fit_plane"](points)
    assert np.allclose(centre, centre_true, atol=0.3)
    assert abs(abs(float(fitted @ normal)) - 1.0) < 1e-4, "the fitted normal is not the plane's"
    assert float(np.linalg.norm(fitted)) == pytest.approx(1.0, abs=1e-12)
    assert singular[2] < singular[1] / 100, "the out-of-plane singular value must be the small one, or the fit found a different plane"


def test_a_thin_stack_is_still_planar_but_a_ball_is_not(frames):
    """The third singular value is what separates a membrane stack from a solid, and the report reads it."""
    rng = np.random.default_rng(5)
    sheet = np.column_stack([rng.uniform(-10, 10, 300), rng.uniform(-10, 10, 300), rng.normal(scale=0.01, size=300)])
    ball = rng.normal(size=(300, 3))
    _, _, sheet_sv = frames["frame_fit_plane"](sheet)
    _, _, ball_sv = frames["frame_fit_plane"](ball)
    assert sheet_sv[2] / sheet_sv[0] < 0.01
    assert ball_sv[2] / ball_sv[0] > 0.5


def test_chaining_two_frames_is_the_product_of_the_two_rotations(frames):
    """Ecliptic to observatory to stage: composition order is the whole content of this function."""
    rng = np.random.default_rng(17)
    ecl_to_obs = frames["rotation_matrix_axis_angle"](rng.normal(size=3), 0.7)
    obs_to_stage = frames["rotation_matrix_axis_angle"](rng.normal(size=3), -1.9)
    vector = rng.normal(size=3)
    chained = frames["ecliptic_to_stage"](vector, ecl_to_obs, obs_to_stage)
    assert np.allclose(chained, (obs_to_stage @ ecl_to_obs) @ vector, atol=1e-14)
    assert float(np.linalg.norm(chained)) == pytest.approx(float(np.linalg.norm(vector)), rel=1e-12), "a frame change cannot change a length"
    assert not np.allclose(chained, (ecl_to_obs @ obs_to_stage) @ vector), "the two orders must differ, or the test cannot see an order bug"


def test_the_principal_frame_recovers_a_rotated_box(geometry, frames):
    """Component extents are measured in this frame, so a wrong basis mis-sizes every bounding box."""
    rng = np.random.default_rng(23)
    half = np.array([3.0, 1.0, 0.25])
    corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T * half
    dense = np.vstack([corners] + [rng.uniform(-1, 1, size=(500, 3)) * half])
    R = frames["rotation_matrix_axis_angle"]([0.3, -1.0, 0.6], 0.9)
    cloud = (dense @ R.T) + np.array([10.0, -4.0, 7.0])

    centre, axes, extents = geometry["cloud_principal_frame"](cloud)
    assert np.allclose(centre, [10.0, -4.0, 7.0], atol=0.2)
    assert np.abs(axes.T @ axes - np.eye(3)).max() < 1e-12, "the principal axes must be orthonormal"
    assert sorted(np.round(extents, 3)) == pytest.approx(sorted(np.round(2 * half, 3)), abs=0.05), \
        f"extents {sorted(np.round(extents, 3))} do not recover the box's {sorted(2 * half)}"


def test_a_degenerate_cloud_falls_back_to_the_world_axes(geometry):
    """Three points have no volume to describe, and the caller still needs a box rather than an exception."""
    cloud = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 2.0, 0]])
    centre, axes, extents = geometry["cloud_principal_frame"](cloud)
    assert np.allclose(axes, np.eye(3))
    assert np.allclose(extents, [1.0, 2.0, 0.0])


@pytest.mark.parametrize("shape,expected", [("cube", 8.0), ("tetrahedron", 1.0 / 6.0), ("prism", 6.0)])
def test_hull_volumes_match_the_closed_form(geometry, shape, expected):
    """The mass model divides mass by these volumes, so a factor-of-two error becomes a density claim."""
    if shape == "cube":
        cloud = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T.astype(float)
    elif shape == "tetrahedron":
        cloud = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1.0, 0], [0.0, 0, 1.0]])
    else:
        cloud = np.array([[0.0, 0, 0], [3.0, 0, 0], [0.0, 2.0, 0], [0.0, 0, 0], [0.0, 0, 2.0], [3.0, 0, 2.0], [0.0, 2.0, 2.0]])
        expected = 0.5 * 3 * 2 * 2
    measured = geometry["hull_measure"](cloud)
    assert measured["method"] == "convex_hull", measured.get("reason")
    assert measured["volume"] == pytest.approx(expected, rel=1e-9)
    assert measured["volume_agreement"] < 1e-9, "the tetrahedral decomposition must agree with qhull's own volume"


def test_a_flat_cloud_reports_no_volume_and_says_why(geometry):
    """A coplanar component is a real finding (a membrane), and it must degrade to the oriented box, not crash."""
    grid = np.array(np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6))).reshape(2, -1).T
    cloud = np.column_stack([grid, np.zeros(len(grid))])
    measured = geometry["hull_measure"](cloud)
    assert measured["method"] == "oriented_box"
    assert math.isnan(measured["volume"])
    assert measured["reason"], "a fallback with no reason is untraceable in the report"


def test_the_hull_centroid_is_the_volume_centroid_not_the_vertex_mean(geometry):
    """A cone's centroid sits a quarter of the way up, which the mean of its vertices does not.

    This is the difference the mass model depends on: centre of mass drives every torque and inertia check in
    the physics tier, and a vertex mean is biased toward whichever end of a component carries more geometry.
    """
    height = 4.0
    base_angles = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    base = np.column_stack([np.cos(base_angles), np.sin(base_angles), np.zeros_like(base_angles)])
    cloud = np.vstack([base, [[0.0, 0.0, height]]])
    measured = geometry["hull_measure"](cloud)
    assert measured["centroid"][2] == pytest.approx(height / 4.0, rel=0.02)
    assert float(np.mean(cloud[:, 2])) < height / 4.0, "the vertex mean is the biased quantity this avoids"
    assert measured["volume"] == pytest.approx(math.pi * height / 3.0, rel=0.01)


def test_box_inertia_matches_the_textbook_tensor_and_rotates_with_its_frame(geometry, frames):
    """A uniform box's inertia is closed-form, and expressing it in world axes must be a similarity transform."""
    mass, extents = 12.0, (2.0, 3.0, 4.0)
    body = geometry["box_inertia"](mass, extents, np.eye(3))
    a, b, c = extents
    assert np.allclose(np.diag(body), [mass * (b * b + c * c) / 12, mass * (a * a + c * c) / 12, mass * (a * a + b * b) / 12])
    assert np.allclose(body, body.T), "an inertia tensor is symmetric"
    assert np.all(np.linalg.eigvalsh(body) > 0), "and positive definite"
    principal = np.sort(np.linalg.eigvalsh(body))
    assert principal[0] + principal[1] >= principal[2] - 1e-9, "the triangle inequality on principal moments must hold"

    R = frames["rotation_matrix_axis_angle"]([1.0, -2.0, 0.5], 1.1)
    rotated = geometry["box_inertia"](mass, extents, R)
    assert np.allclose(rotated, R @ body @ R.T, atol=1e-12)
    assert float(np.trace(rotated)) == pytest.approx(float(np.trace(body)), rel=1e-12), "trace is frame invariant"
    assert np.allclose(np.sort(np.linalg.eigvalsh(rotated)), principal, atol=1e-10), "and so is the spectrum"


def test_inertia_scales_as_mass_times_length_squared(geometry):
    """The dimensional check that catches a units error in the mass model."""
    base = geometry["box_inertia"](1.0, (1.0, 1.0, 1.0), np.eye(3))
    heavier = geometry["box_inertia"](5.0, (1.0, 1.0, 1.0), np.eye(3))
    bigger = geometry["box_inertia"](1.0, (2.0, 2.0, 2.0), np.eye(3))
    assert np.allclose(heavier, 5.0 * base)
    assert np.allclose(bigger, 4.0 * base)


def test_no_stage_is_opened_inside_the_expression_that_reads_through_it():
    """A USD range borrows its stage, so a stage with no name is free to be collected while the loop still runs.

    `Usd.Stage.Open(path).TraverseAll()` is two objects with different lifetimes wearing one expression. The prims
    the range yields after the collector takes the stage are expired, the failure depends on when that happens, and
    it surfaced twenty-six steps into a run as `Invalid range starting with expired 'Xform' prim </root>`. Holding
    the stage in a name is the whole fix, and it is invisible unless something looks for the shape.
    """
    import re

    offenders = []
    for index, _kind, source in nbsource.cells():
        for number, line in enumerate(source.splitlines(), start=1):
            if re.search(r"Usd\.Stage\.(?:Open|CreateNew|CreateInMemory)\(.*?\)\s*\.", line):
                offenders.append(f"cell {index} line {number}: {line.strip()[:120]}")
    assert not offenders, ("a stage is opened into a name, then read through that name; these read through the open "
                           "call itself and the stage can be collected mid-traversal:\n  " + "\n  ".join(offenders))


def test_stage_metadata_does_not_compose_up_from_a_sublayer():
    """The USD fact the level-of-detail overlays were written against, checked rather than assumed.

    A root layer that sublayers a metre stage is not a metre stage. It takes the USD fallbacks, which are
    centimetres, and nothing in composition corrects that: `metersPerUnit` is layer metadata on the root, not a
    property that resolves through the layer stack. Every collider level of detail is such a root layer, so all of
    them opened as centimetre stages over metre geometry until they declared their own.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    metres = Usd.Stage.CreateInMemory("base.usda")
    UsdGeom.SetStageMetersPerUnit(metres, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(metres, 1.0)

    overlay = Usd.Stage.CreateInMemory("overlay.usda")
    overlay.GetRootLayer().subLayerPaths = [metres.GetRootLayer().identifier]
    assert float(overlay.GetMetadata("metersPerUnit")) == pytest.approx(0.01), \
        "if a sublayer's units did compose up, the overlays never needed the fix and this test is the wrong shape"

    overlay.SetMetadata("metersPerUnit", metres.GetMetadata("metersPerUnit"))
    UsdPhysics.SetStageKilogramsPerUnit(overlay, UsdPhysics.GetStageKilogramsPerUnit(metres))
    assert float(overlay.GetMetadata("metersPerUnit")) == pytest.approx(1.0)
    assert float(UsdPhysics.GetStageKilogramsPerUnit(overlay)) == pytest.approx(1.0)


def test_every_collider_level_of_detail_declares_the_units_of_what_it_modifies():
    """A level of detail differs from the overlay it modifies in the approximation and in nothing else."""
    authoring = nbsource.cell_containing("collider levels of detail authored:")[1]
    for declaration in ('lod_stage.SetMetadata("metersPerUnit", physics_overlay_stage.GetMetadata("metersPerUnit"))',
                        'lod_stage.SetMetadata("upAxis", physics_overlay_stage.GetMetadata("upAxis"))',
                        "UsdPhysics.SetStageKilogramsPerUnit(lod_stage, UsdPhysics.GetStageKilogramsPerUnit(physics_overlay_stage))"):
        assert declaration in authoring, \
            (f"a level-of-detail overlay is authored without {declaration.split('(')[1].split(',')[0]}; the overlay "
             "takes the USD centimetre fallback and the physics runtime refuses it a container launch later")
    assert "_lod_units == _physics_units" in authoring, \
        "the overlays are checked where they are written, not where they are loaded three steps and one container later"
