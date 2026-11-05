"""Tests for the acceptance report's materials and renders dimensions: dangling bindings, per-subtree tallies, recursive sidecars."""

from __future__ import annotations

import json
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdShade

from programs import acceptance_report


def _material(stage: Usd.Stage, path: str) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material


def _stage() -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    material = _material(stage, "/World/Looks/M")
    bound = UsdGeom.Mesh.Define(stage, "/World/PrimaryMirror/Segment_00/Geom")
    UsdShade.MaterialBindingAPI.Apply(bound.GetPrim()).Bind(material)
    dangling = UsdGeom.Mesh.Define(stage, "/World/Bus/Panel_000/Geom")
    UsdShade.MaterialBindingAPI.Apply(dangling.GetPrim())
    dangling.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path("/World/Looks/Missing")])
    UsdGeom.Mesh.Define(stage, "/World/Target/loose/Geom")
    inactive = UsdGeom.Mesh.Define(stage, "/World/Target/retired/Geom")
    inactive.GetPrim().SetActive(False)
    return stage


class TestMaterials:
    def test_dangling_unbound_and_bound_are_told_apart_per_subtree(self) -> None:
        dimension = acceptance_report.check_materials(_stage(), 1.0)
        assert not dimension.passed
        assert "1/3 active meshes bound" in dimension.measured
        assert "1 dangling" in dimension.measured
        assert any(line.startswith("binding does not resolve: /World/Bus/Panel_000/Geom -> /World/Looks/Missing") for line in dimension.detail)
        assert "unbound: /World/Target/loose/Geom" in dimension.detail
        assert "subtree=/World/PrimaryMirror meshes=1 bound=1 dangling=0 unbound=0" in dimension.detail
        assert "subtree=/World/Bus meshes=1 bound=0 dangling=1 unbound=0" in dimension.detail
        assert "subtree=/World/Target meshes=1 bound=0 dangling=0 unbound=1" in dimension.detail

    def test_a_fully_bound_stage_passes(self) -> None:
        stage = _stage()
        material = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/M"))
        for path in ("/World/Bus/Panel_000/Geom", "/World/Target/loose/Geom"):
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material)
        dimension = acceptance_report.check_materials(stage, 1.0)
        assert dimension.passed, dimension.detail
        assert "3/3 active meshes bound" in dimension.measured

    def test_dangling_targets_are_read_from_the_relationship(self) -> None:
        stage = _stage()
        assert acceptance_report.dangling_binding_targets(stage.GetPrimAtPath("/World/Bus/Panel_000/Geom")) == ["/World/Looks/Missing"]
        assert acceptance_report.dangling_binding_targets(stage.GetPrimAtPath("/World/PrimaryMirror/Segment_00/Geom")) == []


class TestRenders:
    def test_sidecars_are_found_in_preset_subdirectories_and_need_exposure(self, tmp_path: Path) -> None:
        complete = dict.fromkeys(acceptance_report.SIDECAR_REQUIRED, "x")
        (tmp_path / "sun_only").mkdir()
        (tmp_path / "sun_only" / "view_a.sidecar.json").write_text(json.dumps(complete), encoding="utf-8")
        incomplete = {key: value for key, value in complete.items() if key != "exposure"}
        (tmp_path / "dome").mkdir()
        (tmp_path / "dome" / "view_b.sidecar.json").write_text(json.dumps(incomplete), encoding="utf-8")
        dimension = acceptance_report.check_renders(tmp_path, 2, acceptance_report.SIDECAR_REQUIRED)
        assert not dimension.passed
        assert dimension.detail == ["view_b.sidecar.json: missing exposure"]
        assert "exposure" in acceptance_report.SIDECAR_REQUIRED
        (tmp_path / "dome" / "view_b.sidecar.json").write_text(json.dumps(complete), encoding="utf-8")
        assert acceptance_report.check_renders(tmp_path, 2, acceptance_report.SIDECAR_REQUIRED).passed
