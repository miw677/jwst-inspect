"""The scene-contract rules, run by the real validation engine over stages the tests author.

The contract rules are the notebook's own OpenUSD Asset Validator rules, and the release pass reports three of
them failing on the delivered asset: handedness (meshes under mirroring transforms), label coverage (renderable
geometry with no labeled ancestor), and texture-coordinate presence (bound meshes with no UV primvar). Those
three failures are the Phase 1 finding the week 3 rebuild queue is scoped from, so they are exactly the results
a future edit must not quietly turn green, and the allowlist that governs them on the smoke pass must demote
them rather than hide them.

A run over the delivered asset takes minutes and needs the asset present, so each rule is exercised here on a
micro-stage authored in the test: one stage that satisfies the whole contract, then one stage per defect, all
through the same `usd_validation_nvidia` engine and the same rule code a run executes. The rule module is read
out of the notebook cell that maintains it rather than out of a run tree, so the test cannot pass against a copy
the notebook no longer writes.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import sys

import pytest

import nbsource

pytest.importorskip("usd_validation_nvidia", reason="the NVIDIA Asset Validator engine is absent from this interpreter")
pytest.importorskip("pxr", reason="OpenUSD is absent from this interpreter")

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# The contract configuration the tests measure against. It is the same shape the notebook builds from its knobs
# (up axis Z, metres, a zero-gravity physics contract, full label coverage, no mirroring transforms tolerated),
# reduced to the component classes and zones the micro-stages author.
CONFIG = {
    "up_axis": "Z",
    "meters_per_unit": 1.0,
    "component_min_instances": {"primary_mirror_segment": 2, "sunshield_layer": 1},
    "taxonomy_classes": ["primary_mirror_segment", "sunshield_layer", "spacecraft_bus", "safety_zone"],
    "label_coverage_floor": 1.0,
    "uv_primvar_names": ["st", "st0", "uv", "map1"],
    "file_colorspace": {"gold.png": "raw", "albedo.png": "sRGB"},
    "handedness_flips_allowed": 0,
    "zone_order": ["keepout", "standoff", "abort"],
    "physics_gravity": 0.0,
    "physics_collider_coverage_floor": 1.0,
    "instance_roots": ["/root/bus"],
    "coincident_tolerance_m": 1e-6,
    "coincident_material_pairs_allowed": 0,
}
ALLOW_RULES = ("ContractLabelCoverageChecker", "ContractHandednessChecker", "ContractUvPresenceChecker")
DELIVERED_FAILURES = set(ALLOW_RULES)


@pytest.fixture(scope="module")
def rules(tmp_path_factory):
    """The notebook's contract-rule script, imported from the bytes a run would write to src/contract_rules.py.

    The rules register themselves on the engine at import, so this is module-scoped: importing twice would
    register each rule name twice.
    """
    _, text = nbsource.embedded_script("CONTRACT_RULES_SCRIPT")
    path = tmp_path_factory.mktemp("contract") / "notebook_contract_rules.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location("notebook_contract_rules", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["notebook_contract_rules"] = module
    spec.loader.exec_module(module)
    module.configure(CONFIG)
    assert len(module.ALL_RULES) == 11, "the contract has eleven rules; a rule was added or removed without a test"
    return module


def verdicts(module, path, profile="release"):
    """Every rule's verdict and every measurement it recorded, through the notebook's own runner."""
    rows, measured = module.run(path, profile=profile, allow_rules=ALLOW_RULES)
    return {row["rule"]: row for row in rows}, measured


def failed(results):
    return {rule for rule, row in results.items() if row["result"].startswith("fail")}


_PLACEMENT = itertools.count()


def add_mesh(stage, path, uvs=True, material=None, at=None):
    """A one-quad mesh, optionally carrying a texture-coordinate primvar and a bound material.

    Every mesh lands at an offset of its own unless the caller names one. Two meshes occupying one surface under
    two materials is itself a contract failure, so micro-stages that stacked their quads at the origin would trip
    the coincidence rule in every test rather than in the one test that is about it.
    """
    origin = 10.0 * next(_PLACEMENT) if at is None else float(at)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(origin, 0, 0), Gf.Vec3f(origin + 1, 0, 0),
                           Gf.Vec3f(origin + 1, 1, 0), Gf.Vec3f(origin, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    if uvs:
        primvar = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        primvar.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    if material is not None:
        UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
    return mesh


def label(prim, value, instance_id=None):
    prim.CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(value)
    if instance_id is not None:
        prim.CreateAttribute("component_instance_id", Sdf.ValueTypeNames.String).Set(instance_id)


def add_material(stage, path="/root/materials/gold", file_name="gold.png", colorspace="raw"):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/texture")
    shader.CreateIdAttr("UsdUVTexture")
    shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./textures/{file_name}")
    shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def conforming_stage(tmp_path, name):
    """A stage that satisfies every contract rule: the control every defect below is measured against."""
    path = tmp_path / name
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    material = add_material(stage)
    for index in (1, 2):
        segment = UsdGeom.Xform.Define(stage, f"/root/segment_{index}")
        label(segment.GetPrim(), "primary_mirror_segment", f"primary_mirror_segment_{index}")
        add_mesh(stage, f"/root/segment_{index}/mesh", material=material)
    shield = UsdGeom.Xform.Define(stage, "/root/shield_1")
    label(shield.GetPrim(), "sunshield_layer", "sunshield_layer_1")
    add_mesh(stage, "/root/shield_1/mesh", material=material)
    bus = UsdGeom.Xform.Define(stage, "/root/bus")
    label(bus.GetPrim(), "spacecraft_bus")
    add_mesh(stage, "/root/bus/mesh", material=material)
    # The zones are guide-purpose spheres, so they are renderable gprims the coverage rule counts and need a
    # labeled root of their own, exactly as the authored check scene gives them.
    zones = UsdGeom.Xform.Define(stage, "/root/zones")
    label(zones.GetPrim(), "safety_zone")
    for token, radius in zip(CONFIG["zone_order"], (1.0, 2.0, 3.0)):
        sphere = UsdGeom.Sphere.Define(stage, f"/root/zones/{token}_zone")
        sphere.GetRadiusAttr().Set(float(radius))
        UsdGeom.Imageable(sphere).CreatePurposeAttr(UsdGeom.Tokens.guide)
    stage.GetRootLayer().Save()
    return stage, path


def test_a_conforming_stage_passes_every_contract_rule(rules, tmp_path):
    """The control. Without it, every failure below could be a rule that fails on anything at all."""
    _, path = conforming_stage(tmp_path, "conforming.usda")
    results, measured = verdicts(rules, path)
    assert not failed(results), f"the control stage fails {failed(results)}: {[results[r]['messages'] for r in failed(results)]}"
    assert len(results) == 11
    assert measured["label_coverage"] == 1.0 and measured["flipped_meshes"] == 0
    assert measured["coincident_material_pairs"] == 0


def test_the_handedness_failure_the_delivered_asset_carries_is_reproduced(rules, tmp_path):
    """The first of the three delivered failures: a mesh under a mirroring transform.

    A negative-determinant transform flips surface orientation, so normals face into the surface and no render
    setting recovers the lighting. The rule counts the flipped meshes rather than reporting a boolean, because
    the count is what the rebuild queue is sized from.
    """
    stage, path = conforming_stage(tmp_path, "mirrored.usda")
    UsdGeom.Xformable(stage.GetPrimAtPath("/root/segment_1")).AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert failed(results) == {"ContractHandednessChecker"}, "a mirroring transform must fail handedness alone"
    assert measured["flipped_meshes"] == 1
    assert "/root/segment_1/mesh" in results["ContractHandednessChecker"]["messages"][0]


def test_the_label_coverage_failure_the_delivered_asset_carries_is_reproduced(rules, tmp_path):
    """The second delivered failure: renderable geometry with no labeled ancestor.

    Unlabeled geometry is invisible to every consumer of the taxonomy, so the measured coverage fraction is the
    measure of how much of the asset the semantics do not describe yet, and it has to stay a fraction.
    """
    stage, path = conforming_stage(tmp_path, "uncovered.usda")
    add_mesh(stage, "/root/loose_mesh", material=add_material(stage, "/root/materials/albedo", "albedo.png", "sRGB"))
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert failed(results) == {"ContractLabelCoverageChecker"}
    assert 0.5 < measured["label_coverage"] < CONFIG["label_coverage_floor"], "the measurement must be the covered fraction"


def test_the_uv_failure_the_delivered_asset_carries_is_reproduced(rules, tmp_path):
    """The third delivered failure: a bound mesh with no texture-coordinate primvar.

    A material bound to a mesh without UVs samples its textures at an undefined coordinate, which is why this is
    a failure and not a warning: the frame renders, and what it shows is not the authored material.
    """
    stage, path = conforming_stage(tmp_path, "no_uv.usda")
    add_mesh(stage, "/root/bus/extra_mesh", uvs=False,
             material=UsdShade.Material(stage.GetPrimAtPath("/root/materials/gold")))
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path)
    assert failed(results) == {"ContractUvPresenceChecker"}

    stage, path = conforming_stage(tmp_path, "no_uv_unbound.usda")
    add_mesh(stage, "/root/bus/unbound_mesh", uvs=False)
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path)
    assert not failed(results), "an unbound mesh has no texture to sample, so it is not a UV failure"


def test_the_three_delivered_failures_are_reproduced_together(rules, tmp_path):
    """All three at once, which is the delivered asset's release verdict: three failing rules, named."""
    stage, path = conforming_stage(tmp_path, "delivered.usda")
    UsdGeom.Xformable(stage.GetPrimAtPath("/root/segment_1")).AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))
    add_mesh(stage, "/root/bus/extra_mesh", uvs=False,
             material=UsdShade.Material(stage.GetPrimAtPath("/root/materials/gold")))
    add_mesh(stage, "/root/loose_mesh")
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path)
    assert failed(results) == DELIVERED_FAILURES


def test_the_smoke_profile_demotes_the_allowlisted_rules_without_passing_them(rules, tmp_path):
    """The allowlist governs known Phase 1 gaps so they cannot mask a new defect, and it must never read as a pass.

    On the smoke profile an allowlisted failure comes back as fail_allowlisted: the verdict still says the rule
    failed and still carries the failure count and messages, which is what keeps the allowlist from being a way
    to make a finding disappear.
    """
    stage, path = conforming_stage(tmp_path, "smoke.usda")
    UsdGeom.Xformable(stage.GetPrimAtPath("/root/segment_1")).AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))
    add_mesh(stage, "/root/bus/extra_mesh", uvs=False,
             material=UsdShade.Material(stage.GetPrimAtPath("/root/materials/gold")))
    stage.GetRootLayer().Save()
    release, _ = verdicts(rules, path, profile="release")
    smoke, _ = verdicts(rules, path, profile="smoke")
    for rule in ("ContractHandednessChecker", "ContractUvPresenceChecker"):
        assert release[rule]["result"] == "fail"
        assert smoke[rule]["result"] == "fail_allowlisted"
        assert smoke[rule]["failures"] == release[rule]["failures"] >= 1
        assert smoke[rule]["messages"] == release[rule]["messages"]
    assert failed(smoke) == failed(release), "demotion must not change which rules failed"


def test_an_unallowlisted_failure_still_fails_the_smoke_pass(rules, tmp_path):
    """The allowlist is per rule, so a rule outside it fails both profiles: that is the point of the smoke pass."""
    stage, path = conforming_stage(tmp_path, "metadata.usda")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path, profile="smoke")
    assert results["ContractStageMetadataChecker"]["result"] == "fail"


@pytest.mark.parametrize("defect", ["compound_label", "unknown_label", "nested_label"])
def test_the_canonical_class_rule_catches_each_way_a_label_can_be_wrong(rules, tmp_path, defect):
    """Exactly one class per prim, drawn from the taxonomy, never nested under another labeled prim."""
    stage, path = conforming_stage(tmp_path, f"{defect}.usda")
    if defect == "compound_label":
        label(stage.GetPrimAtPath("/root/bus"), "spacecraft_bus, sunshield_layer")
    elif defect == "unknown_label":
        label(stage.GetPrimAtPath("/root/bus"), "warp_nacelle")
    else:
        label(stage.GetPrimAtPath("/root/bus/mesh"), "spacecraft_bus")
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path)
    assert "ContractCanonicalClassChecker" in failed(results), f"{defect} was accepted"


def test_the_component_count_rule_reports_how_short_the_stage_is(rules, tmp_path):
    """A class under its contract minimum is a missing component, and the measurement says by how much."""
    stage, path = conforming_stage(tmp_path, "short.usda")
    stage.RemovePrim("/root/segment_2")
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert "ContractComponentCountChecker" in failed(results)
    assert measured["class_count/primary_mirror_segment"] == 1


def test_a_repeated_component_instance_id_is_a_failure(rules, tmp_path):
    """Instance identity is what separates one segment from another, so a repeated id erases a component."""
    stage, path = conforming_stage(tmp_path, "duplicate_id.usda")
    label(stage.GetPrimAtPath("/root/segment_2"), "primary_mirror_segment", "primary_mirror_segment_1")
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path)
    assert "ContractInstanceIdChecker" in failed(results)
    assert "duplicate" in results["ContractInstanceIdChecker"]["messages"][0]


def test_the_zones_must_exist_and_nest_outward_by_measured_radius(rules, tmp_path):
    """Zone order is read from world bounds, so it is a measurement rather than a claim about prim names."""
    stage, path = conforming_stage(tmp_path, "zones_inverted.usda")
    UsdGeom.Sphere(stage.GetPrimAtPath("/root/zones/standoff_zone")).GetRadiusAttr().Set(0.5)
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert "ContractZoneOrderChecker" in failed(results)
    assert measured["zone_radius/standoff"] < measured["zone_radius/keepout"]

    stage, path = conforming_stage(tmp_path, "zones_missing.usda")
    stage.RemovePrim("/root/zones/abort_zone")
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path)
    assert "ContractZoneOrderChecker" in failed(results)
    assert "missing" in results["ContractZoneOrderChecker"]["messages"][0]


def test_a_texture_colour_space_that_contradicts_its_recorded_role_is_a_failure(rules, tmp_path):
    """Colour space is not cosmetic: reading a raw map as sRGB changes the surface the material describes."""
    stage, path = conforming_stage(tmp_path, "colorspace.usda")
    UsdShade.Shader(stage.GetPrimAtPath("/root/materials/gold/texture")).GetInput("sourceColorSpace").Set("sRGB")
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path)
    assert failed(results) == {"ContractTextureColorSpaceChecker"}


def test_the_physics_rule_is_silent_without_a_scene_and_strict_with_one(rules, tmp_path):
    """A validation stage carries no physics; a physics stage must carry the contract gravity, mass and colliders."""
    _, path = conforming_stage(tmp_path, "no_physics.usda")
    results, _ = verdicts(rules, path)
    assert results["ContractPhysicsChecker"]["result"] == "pass", "the rule must not fire on a stage with no physics scene"

    stage, path = conforming_stage(tmp_path, "planetary_gravity.usda")
    UsdPhysics.Scene.Define(stage, "/root/physicsScene").CreateGravityMagnitudeAttr(9.81)
    stage.GetRootLayer().Save()
    results, _ = verdicts(rules, path)
    assert "ContractPhysicsChecker" in failed(results), "a zero-gravity contract must reject a planetary gravity"

    stage, path = conforming_stage(tmp_path, "physics_ok.usda")
    UsdPhysics.Scene.Define(stage, "/root/physicsScene").CreateGravityMagnitudeAttr(0.0)
    root = stage.GetPrimAtPath("/root")
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(6500.0)
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath("/root/bus/mesh"))
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert results["ContractPhysicsChecker"]["result"] == "pass", results["ContractPhysicsChecker"]["messages"]
    assert measured["physics_mass"] == 6500.0 and measured["physics_collider_coverage"] == 1.0

    stage, path = conforming_stage(tmp_path, "physics_no_collider.usda")
    UsdPhysics.Scene.Define(stage, "/root/physicsScene").CreateGravityMagnitudeAttr(0.0)
    root = stage.GetPrimAtPath("/root")
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(6500.0)
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert "ContractPhysicsChecker" in failed(results)
    assert measured["physics_collider_coverage"] == 0.0, "an instance root with no collider is uncovered, not absent"


def test_two_surfaces_in_one_place_under_two_materials_is_a_failure(rules, tmp_path):
    """The defect that made every governed frame a coin toss: one surface authored twice under two materials.

    A ray reaches both at the same distance, so which one shades the pixel is a tie the renderer breaks on
    whatever order its acceleration structure was built in. That order varies between processes and is recorded
    nowhere, which is how the delivered sunshield rendered silicon in three launches of five and aluminium in the
    other two, 0.126 decades of log radiance apart, with byte-identical logs.
    """
    stage, path = conforming_stage(tmp_path, "coincident.usda")
    silver = add_material(stage, "/root/materials/silver", "albedo.png", "sRGB")
    front = UsdGeom.Mesh(stage.GetPrimAtPath("/root/shield_1/mesh"))
    behind = add_mesh(stage, "/root/shield_1/mesh_bot", material=silver,
                      at=front.GetPointsAttr().Get()[0][0])
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert "ContractCoincidentGeometryChecker" in failed(results), "a surface in two places at once was accepted"
    assert measured["coincident_material_pairs"] == 1
    message = results["ContractCoincidentGeometryChecker"]["messages"][0]
    assert "/root/shield_1/mesh" in message and ("gold" in message and "silver" in message), message
    assert behind.GetPrim().IsValid()


def test_one_surface_authored_twice_under_one_material_is_not_the_failure(rules, tmp_path):
    """Two copies bound alike shade a pixel the same way whichever wins, so the tie decides nothing measurable.

    The rule is about a ray having two answers, not about a mesh being duplicated: a duplicate is wasteful and
    the geometry audit already counts it, but it cannot make one scene render as two.
    """
    stage, path = conforming_stage(tmp_path, "coincident_same_material.usda")
    front = UsdGeom.Mesh(stage.GetPrimAtPath("/root/shield_1/mesh"))
    add_mesh(stage, "/root/shield_1/mesh_copy",
             material=UsdShade.Material(stage.GetPrimAtPath("/root/materials/gold")),
             at=front.GetPointsAttr().Get()[0][0])
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert not failed(results), failed(results)
    assert measured["coincident_material_pairs"] == 0


def test_surfaces_parted_by_more_than_the_tolerance_are_two_surfaces(rules, tmp_path):
    """Separation is what turns a tie into an ordering, and the rule has to agree with that or the repair reads as a defect.

    The membrane repair moves the aluminium back behind the silicon face by the membrane's own thickness, which
    is far above the tolerance this rule compares against, so a repaired stage must come back clean.
    """
    stage, path = conforming_stage(tmp_path, "coincident_parted.usda")
    silver = add_material(stage, "/root/materials/silver", "albedo.png", "sRGB")
    front = UsdGeom.Mesh(stage.GetPrimAtPath("/root/shield_1/mesh"))
    origin = front.GetPointsAttr().Get()[0][0]
    behind = add_mesh(stage, "/root/shield_1/mesh_bot", material=silver, at=origin)
    behind.GetPointsAttr().Set([Gf.Vec3f(p[0], p[1], p[2] - 50.8e-6) for p in behind.GetPointsAttr().Get()])
    stage.GetRootLayer().Save()
    results, measured = verdicts(rules, path)
    assert not failed(results), failed(results)
    assert measured["coincident_material_pairs"] == 0


def test_the_rule_record_is_serialisable_and_names_every_rule(rules, tmp_path):
    """The verdicts are written to the sidecar the acceptance rows read, so they must survive JSON round-tripping."""
    _, path = conforming_stage(tmp_path, "record.usda")
    rows, measured = rules.run(path, profile="release", allow_rules=ALLOW_RULES)
    record = json.loads(json.dumps({"stage": str(path), "profile": "release", "rows": rows, "measurements": measured}))
    assert [row["rule"] for row in record["rows"]] == [rule.__name__ for rule in rules.ALL_RULES]
    for row in record["rows"]:
        assert set(row) == {"rule", "result", "failures", "messages"}
        assert row["result"] in {"pass", "fail", "fail_allowlisted"}
