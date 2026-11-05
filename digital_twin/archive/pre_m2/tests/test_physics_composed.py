"""Tests for physics_overlay on a composed stage: watertight against open references, real level de-duplication, the padding floor, and the cited mass budget with hull-integrated inertia."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics, Vt
from scipy.spatial import ConvexHull

from programs import physics_overlay

CUBE_INDICES = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]

BUDGET_TEXT = """
schema: 1
total_mass_kg: 100.0
total_citation: test observatory total
tolerance_kg: 0.5
groups:
  bus:
    mass_kg: 60.0
    citation: test bus mass
    method: hull share
    classes: [spacecraft_bus, unlabelled]
  shield:
    mass_kg: 10.0
    citation: test shield mass
    classes: [sunshield_membrane]
  dish:
    mass_kg: 30.0
    citation: test dish mass
    classes: [antenna_dish]
"""


def _box(stage: Usd.Stage, path: str, size: tuple[float, float, float], label: str, *, rotate_z_deg: float = 0.0) -> UsdGeom.Mesh:
    sx, sy, sz = size
    xform = UsdGeom.Xform.Define(stage, path)
    if rotate_z_deg:
        xform.AddRotateZOp().Set(rotate_z_deg)
    mesh = UsdGeom.Mesh.Define(stage, f"{path}/Geom")
    corners = [(0, 0, 0), (sx, 0, 0), (sx, sy, 0), (0, sy, 0), (0, 0, sz), (sx, 0, sz), (sx, sy, sz), (0, sy, sz)]
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in corners]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4] * 6))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(CUBE_INDICES))
    UsdSemantics.LabelsAPI.Apply(mesh.GetPrim(), "class").CreateLabelsAttr([label])
    return mesh


def _plate(stage: Usd.Stage, path: str, side: float, label: str) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 0), Gf.Vec3f(side, 0, 0), Gf.Vec3f(side, side, 0), Gf.Vec3f(0, side, 0)]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([0, 1, 2, 3]))
    mesh.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(label)
    return mesh


@pytest.fixture
def scene(tmp_path: Path) -> Path:
    path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    _box(stage, "/World/Bus/Part_000", (1.0, 1.0, 1.0), "spacecraft_bus")
    _plate(stage, "/World/Sunshield/Layer_000/Geom", 2.0, "sunshield_membrane")
    _box(stage, "/World/Antenna/Dish_000", (10.0, 10.0, 0.1), "antenna_dish", rotate_z_deg=45.0)
    UsdGeom.Mesh.Define(stage, "/World/Structure/Part_000/Geom")
    stage.GetRootLayer().Save()
    return path


@pytest.fixture
def budget(tmp_path: Path) -> Path:
    path = tmp_path / "mass_budget.yaml"
    path.write_text(BUDGET_TEXT, encoding="utf-8")
    return path


def _argv(scene: Path, budget: Path, tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--scene", str(scene), "--out", str(tmp_path / "physics.usda"), "--report", str(tmp_path / "physics.json"),
        "--mass-budget", str(budget), "--physics-device", "cpu", *extra,
    ]


class TestMeasurement:
    def test_watertight_cube_uses_its_mesh_volume_and_the_open_plate_uses_its_hull(self, scene: Path) -> None:
        stage = Usd.Stage.Open(str(scene))
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        cube = physics_overlay.measure_mesh(stage.GetPrimAtPath("/World/Bus/Part_000/Geom"), "spacecraft_bus", cache, qhull_options="QJ", digest_decimals=4)
        assert cube.watertight and cube.reference_kind == "mesh"
        assert cube.mesh_volume == pytest.approx(1.0)
        assert cube.hull_volume == pytest.approx(1.0, rel=1e-6)
        assert cube.aabb_volume == pytest.approx(1.0)
        assert cube.digests["convexHull"] == cube.digests["boundingCube"]
        assert cube.digests["boundingSphere"] not in (cube.digests["convexHull"],)
        assert cube.hull_com == pytest.approx([0.5, 0.5, 0.5], abs=1e-6)
        assert np.allclose(np.diag(cube.hull_unit_inertia), 1 / 6, atol=1e-6)
        plate = physics_overlay.measure_mesh(stage.GetPrimAtPath("/World/Sunshield/Layer_000/Geom"), "sunshield_membrane", cache, qhull_options="QJ", digest_decimals=4)
        assert not plate.watertight and plate.reference_kind == "hull"
        assert plate.hull_area == pytest.approx(8.0, rel=1e-3)
        assert plate.aabb_volume == 0.0

    def test_world_space_points_follow_the_xform(self, scene: Path) -> None:
        stage = Usd.Stage.Open(str(scene))
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        dish = physics_overlay.measure_mesh(stage.GetPrimAtPath("/World/Antenna/Dish_000/Geom"), "antenna_dish", cache, qhull_options="QJ", digest_decimals=4)
        assert dish.mesh_volume == pytest.approx(10.0, rel=1e-6)
        assert dish.aabb_volume == pytest.approx(10.0 * math.sqrt(2) * 10.0 * math.sqrt(2) * 0.1, rel=1e-3)

    def test_edge_rules(self) -> None:
        counts = np.array([4] * 6)
        assert physics_overlay.is_watertight(counts, np.array(CUBE_INDICES))
        assert not physics_overlay.is_watertight(np.array([4]), np.array([0, 1, 2, 3]))
        flipped = list(CUBE_INDICES)
        flipped[0:4] = reversed(flipped[0:4])
        assert not physics_overlay.is_watertight(counts, np.array(flipped))


class TestMassProperties:
    def test_unit_cube_matches_the_closed_form(self) -> None:
        corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64) + np.array([1.5, 2.5, 3.5])
        volume, com, inertia = physics_overlay.hull_mass_properties(corners, ConvexHull(corners))
        assert volume == pytest.approx(1.0, abs=1e-9)
        assert com == pytest.approx([2.0, 3.0, 4.0], abs=1e-9)
        assert np.allclose(np.diag(inertia), 1 / 6, atol=1e-9)
        assert np.allclose(inertia - np.diag(np.diag(inertia)), 0.0, atol=1e-9)

    def test_two_cubes_combine_into_one_box_by_the_parallel_axis_theorem(self) -> None:
        left = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64)
        right = left + np.array([1.0, 0.0, 0.0])
        entries = []
        for pts in (left, right):
            volume, com, inertia = physics_overlay.hull_mass_properties(pts, ConvexHull(pts))
            entries.append((1.0, com, inertia, volume))
        mass, com, inertia = physics_overlay.combine_mass_properties(entries)
        assert mass == pytest.approx(2.0)
        assert com == pytest.approx([1.0, 0.5, 0.5], abs=1e-9)
        assert np.allclose(np.diag(inertia), [2 * (1 + 1) / 12, 2 * (4 + 1) / 12, 2 * (4 + 1) / 12], atol=1e-9)

    def test_principal_axes_recover_a_rotated_box(self) -> None:
        box = np.array([[x, y, z] for x in (-2, 2) for y in (-1, 1) for z in (-0.5, 0.5)], dtype=np.float64)
        angle = np.radians(30.0)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        volume, _, inertia = physics_overlay.hull_mass_properties(box @ rot.T, ConvexHull(box @ rot.T))
        moments, quat = physics_overlay.principal_axes(inertia)
        assert np.allclose(moments, np.sort(volume * np.array([(2**2 + 1**2) / 12, (4**2 + 1**2) / 12, (4**2 + 2**2) / 12])), atol=1e-9)
        for axis_index in range(3):
            world = [0.0, 0.0, 0.0]
            world[axis_index] = 1.0
            carried = np.asarray(quat.Transform(Gf.Vec3d(*world)), dtype=np.float64)
            assert float(carried @ inertia @ carried) == pytest.approx(moments[axis_index], abs=1e-9)

    def test_zero_mass_combines_to_zero(self) -> None:
        mass, com, inertia = physics_overlay.combine_mass_properties([])
        assert mass == 0.0 and np.allclose(com, 0.0) and np.allclose(inertia, 0.0)


class TestMassBudget:
    def test_the_fixture_budget_loads(self, budget: Path) -> None:
        loaded = physics_overlay.load_mass_budget(budget)
        assert loaded["total_mass_kg"] == 100.0
        assert physics_overlay.class_owners(loaded) == {"spacecraft_bus": "bus", "unlabelled": "bus", "sunshield_membrane": "shield", "antenna_dish": "dish"}

    def test_group_drift_beyond_tolerance_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "drift.yaml"
        path.write_text(BUDGET_TEXT.replace("mass_kg: 60.0", "mass_kg: 58.0"), encoding="utf-8")
        with pytest.raises(ValueError, match="drift"):
            physics_overlay.load_mass_budget(path)

    def test_a_class_claimed_twice_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "double.yaml"
        path.write_text(BUDGET_TEXT.replace("classes: [antenna_dish]", "classes: [antenna_dish, spacecraft_bus]"), encoding="utf-8")
        with pytest.raises(ValueError, match="claimed by both"):
            physics_overlay.load_mass_budget(path)

    def test_a_scene_class_missing_from_the_budget_is_refused(self, scene: Path, tmp_path: Path) -> None:
        path = tmp_path / "partial.yaml"
        path.write_text(BUDGET_TEXT.replace("classes: [antenna_dish]", "classes: []").replace("mass_kg: 30.0", "mass_kg: 30.0"), encoding="utf-8")
        with pytest.raises(RuntimeError, match="absent from the mass budget"):
            physics_overlay.main(_argv(scene, path, tmp_path))


class TestOverlay:
    def test_levels_dedup_and_the_padding_floor_choose_the_colliders(self, scene: Path, budget: Path, tmp_path: Path) -> None:
        code = physics_overlay.main(_argv(scene, budget, tmp_path))
        report = json.loads((tmp_path / "physics.json").read_text(encoding="utf-8"))
        assert code == 0, report["failures"]
        verdicts = {v["component_class"]: v for v in report["class_verdicts"]}
        assert verdicts["spacecraft_bus"]["levels_after_dedup"] == 2
        assert verdicts["spacecraft_bus"]["levels"][1]["duplicate_of"] == "convexHull"
        assert verdicts["spacecraft_bus"]["chosen"] == "boundingCube"
        dish = verdicts["antenna_dish"]
        cube_row = next(r for r in dish["levels"] if r["level"] == "boundingCube")
        assert cube_row["excess_fraction"] > 0.5
        assert cube_row["padding_m"] < 0.25
        assert cube_row["passes"] and dish["chosen"] == "boundingCube"
        assert verdicts["sunshield_membrane"]["chosen"] == "boundingCube"
        assert verdicts["unlabelled"]["meshes"] == 1
        assert report["unlabelled_meshes"] == 1
        assert report["collider_coverage"] == 1.0 and report["colliders"] == 4

        stage = Usd.Stage.Open(str(tmp_path / "physics.usda"))
        dish_prim = stage.GetPrimAtPath("/World/Antenna/Dish_000/Geom")
        assert dish_prim.GetSpecifier() == Sdf.SpecifierOver
        assert dish_prim.HasAPI(UsdPhysics.CollisionAPI) and dish_prim.HasAPI(UsdPhysics.MeshCollisionAPI)
        assert UsdPhysics.MeshCollisionAPI(dish_prim).GetApproximationAttr().Get() == "boundingCube"
        assert dish_prim.GetAttribute("physics:componentClass").Get() == "antenna_dish"
        assert dish_prim.GetAttribute("physics:referenceKind").Get() == "mesh"
        assert dish_prim.GetAttribute("physics:fidelityExcessFraction").Get() == pytest.approx(cube_row["excess_fraction"], rel=1e-5)
        assert dish_prim.GetAttribute("physics:fidelityPaddingMeters").Get() == pytest.approx(cube_row["padding_m"], rel=1e-5)
        assert stage.GetPrimAtPath("/World/PhysicsScene").IsValid()
        holder = stage.GetPrimAtPath("/World/MassByClass/antenna_dish")
        assert not holder.HasAPI(UsdPhysics.MassAPI) and holder.GetAttribute("physics:classMassKilograms").Get() > 0
        composed = Sdf.Layer.CreateAnonymous("composed.usda")
        composed.subLayerPaths = [str(tmp_path / "physics.usda"), str(scene)]
        composed_stage = Usd.Stage.Open(composed)
        assert UsdGeom.Mesh(composed_stage.GetPrimAtPath("/World/Antenna/Dish_000/Geom"))
        assert composed_stage.GetPrimAtPath("/World/Antenna/Dish_000/Geom").HasAPI(UsdPhysics.CollisionAPI)

    def test_the_budget_distributes_by_hull_share_and_groups_carry_hull_integrated_inertia(self, scene: Path, budget: Path, tmp_path: Path) -> None:
        assert physics_overlay.main(_argv(scene, budget, tmp_path)) == 0
        report = json.loads((tmp_path / "physics.json").read_text(encoding="utf-8"))
        assert report["total_mass_kg"] == 100.0 and report["mass_tolerance_kg"] == 0.5
        groups = {row["group"]: row for row in report["mass_by_group"]}
        # The empty structure mesh has no hull, so the cube carries the whole bus group and one mesh reads massless.
        assert groups["bus"]["distributed_mass_kg"] == pytest.approx(60.0)
        assert groups["bus"]["massless_prims"] == 1 and report["massless_meshes"] == 1
        # The flat plate's hull integration degenerates, so its 10 kg enters the shield aggregate as a point mass at the vertex centroid.
        assert groups["shield"]["distributed_mass_kg"] == pytest.approx(10.0)
        assert groups["shield"]["point_mass_prims"] == 1
        assert groups["shield"]["com_m"] == pytest.approx([1.0, 1.0, 0.0], abs=1e-3)
        assert groups["dish"]["distributed_mass_kg"] == pytest.approx(30.0)
        assert groups["dish"]["point_mass_prims"] == 0
        assert sum(g["distributed_mass_kg"] for g in groups.values()) == pytest.approx(100.0)
        # The dish group is one 10 x 10 x 0.1 box of 30 kg rotated about z: principal moments are frame independent.
        expected = np.sort(30.0 * np.array([(10**2 + 0.1**2) / 12, (10**2 + 0.1**2) / 12, (10**2 + 10**2) / 12]))
        assert np.allclose(groups["dish"]["principal_inertia_kg_m2"], expected, rtol=1e-3)
        assert groups["dish"]["com_m"] == pytest.approx([0.0, 5.0 * math.sqrt(2), 0.05], abs=1e-3)

        stage = Usd.Stage.Open(str(tmp_path / "physics.usda"))
        cube_prim = stage.GetPrimAtPath("/World/Bus/Part_000/Geom")
        assert cube_prim.HasAPI(UsdPhysics.MassAPI) and UsdPhysics.MassAPI(cube_prim).GetMassAttr().Get() == pytest.approx(60.0)
        assert cube_prim.GetAttribute("physics:massGroup").Get() == "bus"
        holder = stage.GetPrimAtPath("/World/MassByGroup/dish")
        assert holder.GetAttribute("physics:groupMassKilograms").Get() == pytest.approx(30.0)
        assert holder.GetAttribute("physics:massCitation").Get() == "test dish mass"
        assert holder.GetAttribute("physics:memberPrims").Get() == 1
        moments = holder.GetAttribute("physics:principalInertiaKgM2").Get()
        assert np.allclose(list(moments), expected, rtol=1e-3)
        assert holder.GetAttribute("physics:principalAxes").Get() is not None
        scene_prim = stage.GetPrimAtPath("/World/PhysicsScene")
        assert scene_prim.GetAttribute("physics:massBudgetPath").Get() == str(budget)

    def test_a_tighter_floor_drops_the_cube_and_the_gate_is_honoured(self, scene: Path, budget: Path, tmp_path: Path) -> None:
        code = physics_overlay.main(_argv(scene, budget, tmp_path, "--fidelity-floor-m", "0.01", "--class-fidelity-limit", "antenna_dish=0.1"))
        assert code == 0
        report = json.loads((tmp_path / "physics.json").read_text(encoding="utf-8"))
        dish = next(v for v in report["class_verdicts"] if v["component_class"] == "antenna_dish")
        assert dish["chosen"] == "convexHull" and dish["passed"]

        code = physics_overlay.main(_argv(scene, budget, tmp_path, "--min-levels", "3", "--class-fidelity-limit", "spacecraft_bus=0.1"))
        assert code == 1
        report = json.loads((tmp_path / "physics.json").read_text(encoding="utf-8"))
        assert "spacecraft_bus" in report["classes_failed_configured_limit"]

        code = physics_overlay.main(_argv(scene, budget, tmp_path, "--min-levels", "3"))
        assert code == 0
        report = json.loads((tmp_path / "physics.json").read_text(encoding="utf-8"))
        assert "spacecraft_bus" in report["classes_failed"] and report["classes_failed_configured_limit"] == []
        assert physics_overlay.main(_argv(scene, budget, tmp_path, "--min-levels", "3", "--gate-classes", "all")) == 1

    def test_require_labelled_refuses_an_unlabelled_mesh(self, scene: Path, budget: Path, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="carry no class"):
            physics_overlay.main(_argv(scene, budget, tmp_path, "--require-labelled"))
