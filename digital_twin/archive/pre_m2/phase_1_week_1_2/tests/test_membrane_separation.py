"""The repair that makes a governed frame reproducible: a membrane authored twice is given the thickness it has.

The delivered sunshield authors layers 1 and 2 as two meshes each, with the same points, the same face indices,
the same transform and the same normals, one bound to the silicon-doped Sun side and one to the aluminium back.
A camera ray reaches both at one distance, and the tie is broken on whatever order the acceleration structure
was built in, which changes between processes and appears in no log. Measured over sequential launches of one
specification, one container, one cache and one camera, the membrane came back silicon three times and
aluminium twice, 0.126 decades of log radiance apart. Four launches of the separated stage agreed to six digits.

So the properties under test are the ones that decide whether a run measures a scene or measures a coin toss:
the copy that moves is the aluminium one and not the silicon one, it moves away from the Sun and not toward it,
it moves by the membrane's own thickness, and what is left holds no surface in two places under two materials.
The direction is the one the repair gets wrong most quietly: an experiment that read it off the authored
normals produced a perfectly stable render of the wrong surface, which is worse than the defect it replaced
because nothing about it looks unstable.
"""
from __future__ import annotations

import collections

import pytest

import nbsource

pytest.importorskip("pxr", reason="OpenUSD is absent from this interpreter")

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

BACK = "back_aluminium"
FRONT = "front_silicon"
THICKNESS_M = 50.8e-6
TOLERANCE_M = 1e-6


@pytest.fixture(scope="module")
def separation():
    """The notebook's own coincidence scan and separation, compiled out of the cell that maintains them."""
    # author_new_layer comes with them: the separation writes its overlay through it, so that a second pass in
    # one kernel replaces the layer the first pass left open instead of stopping on it.
    return nbsource.load_functions(
        ["author_new_layer", "coincident_mesh_groups", "separate_membrane_backs"],
        {"np": np, "collections": collections, "Usd": Usd, "UsdGeom": UsdGeom, "UsdShade": UsdShade,
         "Sdf": Sdf, "Gf": Gf})


def membrane(stage, path, material, normal=(0.0, 0.0, 1.0), offset=(0.0, 0.0, 0.0)):
    """A one-quad membrane with authored per-point normals and a bound material, at the given offset."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    corners = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
    mesh.CreatePointsAttr([Gf.Vec3f(*(c + np.asarray(offset, dtype=float))) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(*normal)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateExtentAttr([Gf.Vec3f(*corners.min(axis=0)), Gf.Vec3f(*corners.max(axis=0))])
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
    return mesh


def shield_stage(tmp_path, name, normal=(0.0, 0.0, 1.0), face_varying=False):
    """A stage carrying one doubled membrane and one undoubled neighbour, in the shape the delivered asset has.

    The authored normals point along `normal` on both copies, because that is the delivered arrangement: the two
    surfaces are a duplicate rather than a front and a back, and neither of them is turned around.
    """
    path = tmp_path / name
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    front_material = UsdShade.Material.Define(stage, f"/root/_materials/{FRONT}")
    back_material = UsdShade.Material.Define(stage, f"/root/_materials/{BACK}")
    membrane(stage, "/root/layer1_bot", front_material, normal)
    doubled = membrane(stage, "/root/layer1", back_material, normal)
    if face_varying:
        doubled.CreateNormalsAttr([Gf.Vec3f(*normal)] * 4)
        doubled.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    # A layer further in, not doubled, so the scan has something it must leave alone.
    membrane(stage, "/root/layer3", back_material, normal, offset=(0.0, 0.0, 0.5))
    stage.GetRootLayer().Save()
    return stage, path


def world_points(stage, path):
    prim = stage.GetPrimAtPath(path)
    local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=np.float64)
    return local @ matrix[:3, :3] + matrix[3, :3]


def compose(tmp_path, source, overlay, name="composed.usda"):
    """The check-stage wrapper's composition: the asset referenced under /World/Target with the overlay sublayered."""
    path = tmp_path / name
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.DefinePrim("/World/Target").GetReferences().AddReference(str(source), "/root")
    stage.GetRootLayer().subLayerPaths.append(str(overlay))
    stage.Save()
    return Usd.Stage.Open(str(path))


def separate(separation, tmp_path, stage, source, sun_side, name="overlay.usdc"):
    return separation["separate_membrane_backs"](
        tmp_path / name, stage, "/root", "/World/Target", np.asarray(sun_side, dtype=np.float64),
        THICKNESS_M, TOLERANCE_M, BACK)


def test_the_scan_finds_a_surface_authored_twice_and_leaves_a_lone_surface_alone(separation, tmp_path):
    """A group is two meshes in one place, and a mesh with no twin is not a group however ordinary it looks."""
    stage, _ = shield_stage(tmp_path, "scan.usda")
    groups = separation["coincident_mesh_groups"](stage, TOLERANCE_M)
    assert len(groups) == 1, [[str(p.GetPath()) for p, _ in g] for g in groups]
    assert {str(prim.GetPath()) for prim, _ in groups[0]} == {"/root/layer1", "/root/layer1_bot"}
    assert {material for _, material in groups[0]} == {FRONT, BACK}


def test_one_mesh_repeated_at_several_places_is_not_coincident(separation, tmp_path):
    """The mid-boom tubes repeat one mesh a dozen times and are in nobody's way; the test has to agree.

    Keying on the authored points alone would call them copies, which would turn a scan meant to find two
    surfaces at one distance into a scan that finds every reused mesh in the asset.
    """
    stage, _ = shield_stage(tmp_path, "repeated.usda")
    material = UsdShade.Material(stage.GetPrimAtPath(f"/root/_materials/{FRONT}"))
    for index, offset in enumerate([(3.0, 0, 0), (6.0, 0, 0), (9.0, 0, 0)]):
        membrane(stage, f"/root/tube_{index}", material, offset=offset)
    stage.GetRootLayer().Save()
    groups = separation["coincident_mesh_groups"](stage, TOLERANCE_M)
    assert len(groups) == 1, "repeating a mesh at different places must not read as one surface authored twice"


def test_only_the_aluminium_back_moves_and_it_moves_away_from_the_sun(separation, tmp_path):
    """The whole repair in one property: the lit surface stays put and the surface behind it goes further behind.

    Moving the silicon face instead would be just as deterministic and would render the wrong material, which is
    why the direction is taken from the shield's measured Sun side rather than from the authored normals.
    """
    stage, source = shield_stage(tmp_path, "asset.usda")
    sun_side = (0.0, 0.0, 1.0)
    before_front = world_points(stage, "/root/layer1_bot")
    overlay, rows = separate(separation, tmp_path, stage, source, sun_side)
    assert [row["material"] for row in rows] == [BACK], "the silicon face is the one the camera sees; it must not move"

    composed = compose(tmp_path, source, overlay)
    after_front = world_points(composed, "/World/Target/layer1_bot")
    after_back = world_points(composed, "/World/Target/layer1")
    assert np.allclose(after_front, before_front, atol=0.0), "the surface the Sun sees was displaced"
    displacement = after_back - after_front
    assert np.allclose(np.linalg.norm(displacement, axis=1), THICKNESS_M, rtol=1e-6)
    assert (displacement @ np.asarray(sun_side) < 0).all(), "the aluminium was moved onto the lit side"


def test_the_direction_follows_the_sun_and_not_the_authored_normals(separation, tmp_path):
    """The failure mode that hides: read the direction off the normals and the wrong surface renders, stably.

    The delivered membranes carry normals pointing away from the Sun, so a repair that trusts them puts the
    aluminium in front. The stage here turns the Sun around without touching the normals, and the displacement
    has to turn with it.
    """
    for sun_side in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
        name = f"sun_{'up' if sun_side[2] > 0 else 'down'}"
        stage, source = shield_stage(tmp_path, f"{name}.usda", normal=(0.0, 0.0, 1.0))
        overlay, _ = separate(separation, tmp_path, stage, source, sun_side, name=f"{name}.usdc")
        composed = compose(tmp_path, source, overlay, name=f"{name}_composed.usda")
        displacement = world_points(composed, "/World/Target/layer1") - world_points(composed, "/World/Target/layer1_bot")
        assert (displacement @ np.asarray(sun_side) < 0).all(), (
            f"with the Sun at {sun_side} the aluminium ended up on the lit side, which renders stably and wrongly")


def test_a_membrane_whose_normals_are_per_face_vertex_is_displaced_as_one_surface(separation, tmp_path):
    """The delivered membranes carry a normal per face-vertex, so the displacement has to be averaged onto points.

    Displacing each face-vertex separately would part the surface along every crease it has, which is a worse
    defect than the one being repaired and would not be visible in a single flat test quad.
    """
    stage, source = shield_stage(tmp_path, "face_varying.usda", face_varying=True)
    overlay, rows = separate(separation, tmp_path, stage, source, (0.0, 0.0, 1.0))
    composed = compose(tmp_path, source, overlay)
    displacement = world_points(composed, "/World/Target/layer1") - world_points(composed, "/World/Target/layer1_bot")
    assert np.allclose(np.linalg.norm(displacement, axis=1), THICKNESS_M, rtol=1e-6)
    assert rows[0]["points"] == 4


def test_the_separated_stage_holds_no_surface_in_two_places(separation, tmp_path):
    """What the contract rule will be asked, asked of the thing the repair produces."""
    stage, source = shield_stage(tmp_path, "clean.usda")
    overlay, _ = separate(separation, tmp_path, stage, source, (0.0, 0.0, 1.0))
    composed = compose(tmp_path, source, overlay)
    left = [g for g in separation["coincident_mesh_groups"](composed, TOLERANCE_M) if len({m for _, m in g}) > 1]
    assert not left, [[str(p.GetPath()) for p, _ in g] for g in left]


def test_a_coincident_pair_that_is_not_a_membrane_is_refused_rather_than_guessed_at(separation, tmp_path):
    """The repair knows one kind of surface-in-two-places and must say so instead of applying itself to another.

    Two coplanar surfaces under some other pair of materials is a different modelling question with a different
    answer, and moving one of them by a sunshield membrane's thickness would be an invention.
    """
    stage, source = shield_stage(tmp_path, "unknown_pair.usda")
    other = UsdShade.Material.Define(stage, "/root/_materials/paint")
    membrane(stage, "/root/panel_a", other, offset=(20.0, 0.0, 0.0))
    membrane(stage, "/root/panel_b", UsdShade.Material(stage.GetPrimAtPath(f"/root/_materials/{FRONT}")),
             offset=(20.0, 0.0, 0.0))
    stage.GetRootLayer().Save()
    with pytest.raises(AssertionError, match="not the.*membrane this knows how to give a thickness to"):
        separate(separation, tmp_path, stage, source, (0.0, 0.0, 1.0), name="unknown_pair.usdc")


def test_the_thickness_and_the_bars_are_ratified_knobs(separation):
    """The numbers the repair and the rule turn on are registry entries with sources, not literals in a cell."""
    assert nbsource.knob_default("MEMBRANE_THICKNESS_M") == pytest.approx(50.8e-6)
    assert nbsource.knob_default("COINCIDENT_MATERIAL_PAIRS_ALLOWED") == 0
    _, thickness = nbsource.knob_call("MEMBRANE_THICKNESS_M")
    note = next(kw.value.value for kw in thickness.keywords if kw.arg == "source_note")
    assert "Menzel" in note and "0.002 in" in note, "the membrane thickness must cite the measurement it comes from"
    units = next(kw.value.value for kw in thickness.keywords if kw.arg == "units")
    assert units == "m"
    back = nbsource.knob_default("MEMBRANE_BACK_MATERIAL")
    assert back.endswith("shld_silv1"), back


def test_both_check_stages_compose_the_separation(separation):
    """A repair only one of the two rendered stages composes is a repair the annotated views do not get."""
    _, cell = nbsource.cell_containing("def author_wrapper(")
    for wrapper in ("scene_check_model_a = author_wrapper(", "scene_check_model_a_annotated = author_wrapper("):
        line = next(l for l in cell.split("\n") if l.startswith(wrapper))
        assert "membrane_separation_path.name" in line, line
    assert "assert float(np.asarray(hero_sun_dir_stage) @ frame_sun_side) > 0" in cell, (
        "the measured Sun side and the epoch Sun must be checked against each other before either is trusted")
