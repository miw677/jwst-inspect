"""Tests for scene_compose on a synthetic deep-reference source: retired copies, binding order, labels three ways, clean targets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSemantics, UsdShade, Vt

from programs import scene_compose

CLASS = "primary_mirror_segment"


def _cube(stage: Usd.Stage, path: str, offset: float, material: str) -> None:
    mesh = UsdGeom.Mesh.Define(stage, path)
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(x + offset, y + offset, z + offset) for x, y, z in corners]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4] * 6))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]))
    mesh.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path(material)])


def _material(stage: Usd.Stage, path: str, **attrs: str) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    for name, value in attrs.items():
        material.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.String).Set(value)
    return material


@pytest.fixture
def fixture(tmp_path: Path) -> dict[str, Path]:
    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    _material(stage, "/root/_materials/M")
    _material(stage, "/root/_materials/N")
    UsdGeom.Xform.Define(stage, "/root/grp")
    _cube(stage, "/root/grp/meshA", 0.0, "/root/_materials/M")
    _cube(stage, "/root/grp/meshB", 5.0, "/root/_materials/N")
    _cube(stage, "/root/Cube", -5.0, "/root/_materials/M")
    # A face subset with its own binding, as the delivered export carries on its MLI blankets.
    subset = UsdGeom.Subset.Define(stage, "/root/grp/meshA/Sub")
    subset.CreateElementTypeAttr("face")
    subset.CreateIndicesAttr(Vt.IntArray([0, 1]))
    subset.CreateFamilyNameAttr("materialBind")
    subset.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path("/root/_materials/N")])
    stage.GetRootLayer().Save()

    overlay = tmp_path / "segments.usda"
    out = Usd.Stage.CreateNew(str(overlay))
    world = UsdGeom.Xform.Define(out, "/World")
    out.SetDefaultPrim(world.GetPrim())
    group = UsdGeom.Xform.Define(out, "/World/PrimaryMirror")
    group.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(CLASS)
    wrapper = UsdGeom.Xform.Define(out, "/World/PrimaryMirror/Segment_00")
    wrapper.GetPrim().CreateAttribute("segment:sourcePath", Sdf.ValueTypeNames.String).Set("/root/grp/meshA")
    wrapper.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(CLASS)
    geom = out.DefinePrim("/World/PrimaryMirror/Segment_00/Geom")
    geom.GetReferences().AddReference(str(source), Sdf.Path("/root/grp/meshA"))
    geom.CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(CLASS)
    out.GetRootLayer().Save()

    library = tmp_path / "library.usda"
    lib = Usd.Stage.CreateNew(str(library))
    lib_world = UsdGeom.Xform.Define(lib, "/World")
    lib.SetDefaultPrim(lib_world.GetPrim())
    UsdGeom.Scope.Define(lib, "/World/Looks")
    UsdGeom.Scope.Define(lib, "/World/Looks/MaterialLibrary")
    _material(lib, "/World/Looks/MaterialLibrary/M")
    lib.GetRootLayer().Save()

    measured = tmp_path / "measured.usda"
    meas = Usd.Stage.CreateNew(str(measured))
    UsdGeom.Scope.Define(meas, "/World/Looks/MeasuredMaterials")
    _material(meas, "/World/Looks/MeasuredMaterials/gold", **{"material:appliesToClass": CLASS})
    meas.GetRootLayer().Save()

    scene = tmp_path / "scene.usda"
    composed = Usd.Stage.CreateNew(str(scene))
    composed.GetRootLayer().subLayerPaths = [str(overlay), str(library), str(measured)]
    world = UsdGeom.Xform.Define(composed, "/World")
    composed.SetDefaultPrim(world.GetPrim())
    target = composed.DefinePrim("/World/Target", "Xform")
    target.GetReferences().AddReference(str(source))
    UsdGeom.SetStageUpAxis(composed, "Z")
    composed.GetRootLayer().Save()
    return {"source": source, "overlay": overlay, "library": library, "measured": measured, "scene": scene, "dir": tmp_path}


def _argv(fx: dict[str, Path], *, measured: bool = True, library_root: str = "/World/Looks/MaterialLibrary", exclude: str = "/root/Cube") -> list[str]:
    argv = [
        "--scene", str(fx["scene"]), "--source", str(fx["source"]), "--overlay", str(fx["overlay"]),
        "--material-library-root", library_root, "--exclude-source-paths", exclude,
        "--out", str(fx["dir"] / "compose.usda"), "--report", str(fx["dir"] / "compose.json"),
    ]
    if measured:
        argv += ["--measured-material-layer", str(fx["measured"])]
    return argv


def _composed(fx: dict[str, Path]) -> Usd.Stage:
    root = Sdf.Layer.CreateAnonymous("composed.usda")
    root.subLayerPaths = [str(fx["dir"] / "compose.usda"), str(fx["scene"])]
    return Usd.Stage.Open(root)


class TestSceneCompose:
    def test_source_copy_and_artifact_are_retired_and_labels_are_authored_three_ways(self, fixture: dict[str, Path]) -> None:
        assert scene_compose.main(_argv(fixture)) == 0
        stage = _composed(fixture)
        assert not stage.GetPrimAtPath("/World/Target/grp/meshA").IsActive()
        assert not stage.GetPrimAtPath("/World/Target/Cube").IsActive()
        assert stage.GetPrimAtPath("/World/Target/grp/meshB").IsActive()
        meshes = sorted(str(p.GetPath()) for p in stage.Traverse() if UsdGeom.Mesh(p))
        assert meshes == ["/World/PrimaryMirror/Segment_00/Geom", "/World/Target/grp/meshB"]
        for path in ("/World/PrimaryMirror/Segment_00/Geom", "/World/PrimaryMirror/Segment_00", "/World/PrimaryMirror"):
            prim = stage.GetPrimAtPath(path)
            assert "SemanticsLabelsAPI:class" in prim.GetAppliedSchemas(), path
            assert list(UsdSemantics.LabelsAPI(prim, "class").GetLabelsAttr().Get()) == [CLASS]
            assert prim.GetAttribute("semanticClass").Get() == CLASS
            assert prim.GetAttribute("semanticClass").GetTypeName() == Sdf.ValueTypeNames.Token
            assert prim.GetAttribute("semantic:class").Get() == CLASS
        report = json.loads((fixture["dir"] / "compose.json").read_text(encoding="utf-8"))
        assert report["passed"] is True
        assert report["verification"]["source_copies_active"] == 0
        assert report["verification"]["meshes_active"] == 2

    def test_measured_beats_library_beats_source_and_targets_are_clean(self, fixture: dict[str, Path]) -> None:
        assert scene_compose.main(_argv(fixture)) == 0
        stage = _composed(fixture)
        geom = stage.GetPrimAtPath("/World/PrimaryMirror/Segment_00/Geom")
        assert geom.HasAPI(UsdShade.MaterialBindingAPI)
        assert str(UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()[0].GetPath()) == "/World/Looks/MeasuredMaterials/gold"
        assert scene_compose.binding_diagnostics(geom) == 0
        subset = geom.GetChild("Sub")
        assert str(UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()[0].GetPath()) == "/World/Looks/MeasuredMaterials/gold"

        assert scene_compose.main(_argv(fixture, measured=False)) == 0
        stage = _composed(fixture)
        geom = stage.GetPrimAtPath("/World/PrimaryMirror/Segment_00/Geom")
        assert str(UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()[0].GetPath()) == "/World/Looks/MaterialLibrary/M"
        report = json.loads((fixture["dir"] / "compose.json").read_text(encoding="utf-8"))
        assert report["bindings"] == {"measured": 0, "library": 1, "source": 0, "unbound": 0}
        assert report["subsets_rebound"] == 1
        assert report["verification"]["bound_by_kind"]["library"] == 1

        assert scene_compose.main(_argv(fixture, measured=False, library_root="/World/Looks/Absent")) == 0
        stage = _composed(fixture)
        geom = stage.GetPrimAtPath("/World/PrimaryMirror/Segment_00/Geom")
        assert str(UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()[0].GetPath()) == "/World/Target/_materials/M"
        assert scene_compose.binding_diagnostics(geom) == 0
        report = json.loads((fixture["dir"] / "compose.json").read_text(encoding="utf-8"))
        assert report["library_root_present"] is False
        assert report["bindings"]["source"] == 1

    def test_a_labelled_residual_mesh_takes_its_class_family_and_an_unmatched_one_keeps_its_source(self, fixture: dict[str, Path]) -> None:
        scene = Usd.Stage.Open(str(fixture["scene"]))
        scene.OverridePrim("/World/Target/grp/meshB").CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set("unclassified_structure")
        scene.GetRootLayer().Save()
        meas = Usd.Stage.Open(str(fixture["measured"]))
        silver = _material(meas, "/World/Looks/MeasuredMaterials/silver_mli")
        silver.GetPrim().CreateAttribute("material:appliesTo", Sdf.ValueTypeNames.StringArray).Set(["unclassified_structure|*"])
        meas.GetRootLayer().Save()
        assert scene_compose.main(_argv(fixture)) == 0
        stage = _composed(fixture)
        residual = stage.GetPrimAtPath("/World/Target/grp/meshB")
        assert str(UsdShade.MaterialBindingAPI(residual).ComputeBoundMaterial()[0].GetPath()) == "/World/Looks/MeasuredMaterials/silver_mli"
        report = json.loads((fixture["dir"] / "compose.json").read_text(encoding="utf-8"))
        assert report["residual_bindings"]["measured"] == 1
        # the claim-based coverage is unchanged by residual meshes
        assert report["bindings"] == {"measured": 1, "library": 0, "source": 0, "unbound": 0}

        silver.GetPrim().GetAttribute("material:appliesTo").Set(["spacecraft_bus|*"])
        meas.GetRootLayer().Save()
        assert scene_compose.main(_argv(fixture)) == 0
        stage = _composed(fixture)
        residual = stage.GetPrimAtPath("/World/Target/grp/meshB")
        assert str(UsdShade.MaterialBindingAPI(residual).ComputeBoundMaterial()[0].GetPath()) == "/World/Target/_materials/N"
        report = json.loads((fixture["dir"] / "compose.json").read_text(encoding="utf-8"))
        assert report["residual_bindings"]["source"] == 1

    def test_the_unmodified_scene_shows_the_elided_binding_the_overlay_repairs(self, fixture: dict[str, Path]) -> None:
        stage = Usd.Stage.Open(str(fixture["scene"]))
        geom = stage.GetPrimAtPath("/World/PrimaryMirror/Segment_00/Geom")
        assert scene_compose.binding_diagnostics(geom) >= 1
        assert not UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()[0]

    def test_unbound_mesh_fails_the_floor(self, fixture: dict[str, Path]) -> None:
        source = Usd.Stage.Open(str(fixture["source"]))
        source.GetPrimAtPath("/root/grp/meshA").GetRelationship("material:binding").ClearTargets(True)
        source.GetRootLayer().Save()
        code = scene_compose.main(_argv(fixture, measured=False, library_root="/World/Looks/Absent"))
        assert code == 1
        report = json.loads((fixture["dir"] / "compose.json").read_text(encoding="utf-8"))
        assert report["bindings"]["unbound"] == 1
        assert report["unbound_paths"] == ["/World/PrimaryMirror/Segment_00/Geom"]
        assert any("bound_fraction" in f for f in report["verification"]["failures"])

    def test_missing_exclude_path_is_an_error(self, fixture: dict[str, Path]) -> None:
        with pytest.raises(RuntimeError, match="excluded source path missing"):
            scene_compose.main(_argv(fixture, exclude="/root/Cube,/root/NoSuchLight"))

    def test_claim_on_an_excluded_path_is_refused(self, fixture: dict[str, Path]) -> None:
        with pytest.raises(RuntimeError, match="excluded source paths"):
            scene_compose.main(_argv(fixture, exclude="/root/grp/meshA"))

    def test_duplicate_claims_are_refused(self, fixture: dict[str, Path]) -> None:
        overlay = Usd.Stage.Open(str(fixture["overlay"]))
        twin = UsdGeom.Xform.Define(overlay, "/World/PrimaryMirror/Segment_01")
        twin.GetPrim().CreateAttribute("segment:sourcePath", Sdf.ValueTypeNames.String).Set("/root/grp/meshA")
        twin.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(CLASS)
        overlay.DefinePrim("/World/PrimaryMirror/Segment_01/Geom")
        overlay.GetRootLayer().Save()
        with pytest.raises(RuntimeError, match="duplicate claim"):
            scene_compose.read_claims([fixture["overlay"]], ["segment:sourcePath"], label_attribute="semantic:class")

    def test_composed_path_mapping(self) -> None:
        assert scene_compose.composed_path("/root/a/b", "/root", "/World/Target") == "/World/Target/a/b"
        assert scene_compose.composed_path("/root", "/root", "/World/Target") == "/World/Target"
        with pytest.raises(ValueError, match="not under"):
            scene_compose.composed_path("/other/a", "/root", "/World/Target")
