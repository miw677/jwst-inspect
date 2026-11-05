"""Check vehicle preservation and independently constrained encounter geometry."""

import copy
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils
from scipy.optimize import linprog

from observatory.common import sha256
from observatory.veritas_asset import (
    author_cameras,
    author_face_varying_normals,
    box_inertia,
    build_adapter,
    combine_mass,
    compose_veritas,
    mass_ledger,
    mass_properties,
    payload_camera_names,
    propellant_stores,
    rigid_body_from_dry,
    wrench_matrix,
)

STUDY = Path(__file__).resolve().parents[2]
SPEC = STUDY / "config/observatory/veritas_engineering.json"


def same(left, right):
    try:
        return bool(np.array_equal(np.asarray(left), np.asarray(right)))
    except (ValueError, TypeError):
        return left == right


def asset_hash(value):
    path = value.resolvedPath or value.path
    if "[" in path:
        package, member = path.split("[", 1)
        with ZipFile(package) as archive:
            return hashlib.sha256(archive.read(member[:-1])).hexdigest()
    return sha256(path)


class VeritasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="veritas-check-", dir=os.environ.get("OBS_VERITAS_TEST_ROOT"))
        cls.directory = Path(cls.temp.name)
        cls.spec = json.loads(SPEC.read_text())
        cls.result = build_adapter(cls.spec["source"]["path"], cls.directory / "adapter", SPEC)
        cls.source = Usd.Stage.Open(cls.spec["source"]["path"])
        cls.output = Usd.Stage.Open(cls.result["stage"])
        cls.engineering = json.loads(Path(cls.result["engineering"]).read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_every_vehicle_attribute_relationship_and_material_preserved(self):
        root = self.spec["source"]["vehicle_root"]
        source = {str(p.GetPath()): p for base in (root, "/World/Looks") for p in Usd.PrimRange(self.source.GetPrimAtPath(base))}
        result = {str(p.GetPath()): p for base in (root, "/World/Looks") for p in Usd.PrimRange(self.output.GetPrimAtPath(base))}
        self.assertEqual(set(source), set(result))
        for path, left in source.items():
            right = result[path]
            self.assertEqual(left.GetTypeName(), right.GetTypeName(), path)
            self.assertEqual(left.GetAppliedSchemas(), right.GetAppliedSchemas(), path)
            self.assertEqual([a.GetName() for a in left.GetAttributes()], [a.GetName() for a in right.GetAttributes()], path)
            for attr in left.GetAttributes():
                peer = right.GetAttribute(attr.GetName())
                a = attr.Get()
                b = peer.Get()
                self.assertEqual(attr.GetTypeName(), peer.GetTypeName(), str(attr.GetPath()))
                if isinstance(a, Sdf.AssetPath):
                    self.assertEqual(asset_hash(a), asset_hash(b), str(attr.GetPath()))
                else:
                    self.assertTrue(same(a, b), str(attr.GetPath()))
                self.assertEqual(attr.GetTimeSamples(), peer.GetTimeSamples(), str(attr.GetPath()))
                self.assertEqual(attr.GetConnections(), peer.GetConnections(), str(attr.GetPath()))
                for key in ("interpolation", "elementSize", "unauthoredValuesIndex", "colorSpace"):
                    self.assertTrue(same(attr.GetMetadata(key), peer.GetMetadata(key)), str(attr.GetPath()))
            for rel in left.GetRelationships():
                self.assertEqual(rel.GetTargets(), right.GetRelationship(rel.GetName()).GetTargets(), str(rel.GetPath()))
            if left.IsA(UsdGeom.Mesh):
                self.assertEqual(
                    UsdShade.MaterialBindingAPI(left).ComputeBoundMaterial()[0].GetPath(),
                    UsdShade.MaterialBindingAPI(right).ComputeBoundMaterial()[0].GetPath(),
                    path,
                )

    def test_no_studio_animation_or_overlapping_physics_owner(self):
        self.assertEqual({p.GetName() for p in self.output.GetDefaultPrim().GetChildren()}, {"VeritasH", "Looks"})
        for prim in self.output.Traverse():
            self.assertFalse(prim.IsA(UsdGeom.Camera))
            self.assertFalse(prim.HasAPI(UsdLux.LightAPI))
            self.assertFalse(prim.HasAPI(UsdPhysics.RigidBodyAPI))
            for attr in prim.GetAttributes():
                self.assertFalse(attr.GetTimeSamples())
            if prim.IsA(UsdPhysics.Joint):
                self.assertFalse(prim.GetAttribute("physics:jointEnabled").Get())

    def test_every_mesh_has_valid_topology_and_authored_normal_cardinality(self):
        for stage in (self.source, self.output):
            for prim in stage.Traverse():
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get())
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                normals = np.asarray(mesh.GetNormalsAttr().Get())
                self.assertEqual(points.shape[1], 3, str(prim.GetPath()))
                self.assertTrue(np.isfinite(points).all())
                self.assertEqual(counts.sum(), len(indices))
                self.assertTrue(np.all(counts >= 3))
                self.assertGreaterEqual(indices.min(), 0)
                self.assertLess(indices.max(), len(points))
                expected = {"constant": 1, "uniform": len(counts), "vertex": len(points), "varying": len(points), "faceVarying": len(indices)}[
                    mesh.GetNormalsInterpolation()
                ]
                self.assertEqual(normals.shape, (expected, 3), str(prim.GetPath()))
                self.assertTrue(np.isfinite(normals).all())
                referenced = normals[np.unique(indices)] if mesh.GetNormalsInterpolation() in ("vertex", "varying") else normals
                self.assertTrue(np.all(np.linalg.norm(referenced, axis=1) > 0), str(prim.GetPath()))
                self.assertFalse(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("normals"))

    def test_composition_preserves_every_source_corner_normal_and_non_normal_property(self):
        source_hash = sha256(self.spec["source"]["path"])
        adapter_hash = sha256(self.result["stage"])
        source_layer = self.source.GetRootLayer().ExportToString()
        adapter_layer = self.output.GetRootLayer().ExportToString()
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        compose_veritas(stage, "/Inspector", self.result["manifest"])
        source_root = Sdf.Path("/World")
        live_root = Sdf.Path("/Inspector/MetersToStage")
        checked = 0
        for base in (self.spec["source"]["vehicle_root"], "/World/Looks"):
            for left in Usd.PrimRange(self.source.GetPrimAtPath(base)):
                path = left.GetPath().ReplacePrefix(source_root, live_root)
                right = stage.GetPrimAtPath(path)
                self.assertTrue(right, str(path))
                self.assertEqual(left.GetTypeName(), right.GetTypeName())
                self.assertEqual([attr.GetName() for attr in left.GetAttributes()], [attr.GetName() for attr in right.GetAttributes()])
                for attr in left.GetAttributes():
                    peer = right.GetAttribute(attr.GetName())
                    if attr.GetName() == "normals":
                        continue
                    a = attr.Get()
                    b = peer.Get()
                    if isinstance(a, Sdf.AssetPath):
                        self.assertEqual(asset_hash(a), asset_hash(b))
                    else:
                        self.assertTrue(same(a, b), str(attr.GetPath()))
                    self.assertEqual(attr.GetTimeSamples(), peer.GetTimeSamples())
                    self.assertEqual([p.ReplacePrefix(source_root, live_root) for p in attr.GetConnections()], peer.GetConnections())
                    self.assertEqual(attr.GetAllAuthoredMetadata(), peer.GetAllAuthoredMetadata())
                for rel in left.GetRelationships():
                    self.assertEqual([p.ReplacePrefix(source_root, live_root) for p in rel.GetTargets()], right.GetRelationship(rel.GetName()).GetTargets())
                if not left.IsA(UsdGeom.Mesh):
                    continue
                source_mesh = UsdGeom.Mesh(left)
                live_mesh = UsdGeom.Mesh(right)
                values = source_mesh.GetNormalsAttr().Get()
                indices = source_mesh.GetFaceVertexIndicesAttr().Get()
                interpolation = source_mesh.GetNormalsInterpolation()
                if interpolation == "vertex":
                    expected = [values[index] for index in indices]
                else:
                    self.assertEqual(interpolation, "faceVarying")
                    expected = values
                self.assertEqual(live_mesh.GetNormalsInterpolation(), "faceVarying")
                np.testing.assert_array_equal(live_mesh.GetNormalsAttr().Get(), expected, err_msg=str(path))
                self.assertFalse(UsdGeom.PrimvarsAPI(live_mesh).GetPrimvar("normals"))
                expected_material = UsdShade.MaterialBindingAPI(left).ComputeBoundMaterial()[0].GetPath().ReplacePrefix(source_root, live_root)
                self.assertEqual(expected_material, UsdShade.MaterialBindingAPI(right).ComputeBoundMaterial()[0].GetPath())
                checked += 1
        self.assertEqual(checked, sum(p.IsA(UsdGeom.Mesh) for p in self.source.Traverse()))
        self.assertEqual(source_hash, sha256(self.spec["source"]["path"]))
        self.assertEqual(adapter_hash, sha256(self.result["stage"]))
        self.assertEqual(source_layer, self.source.GetRootLayer().ExportToString())
        self.assertEqual(adapter_layer, self.output.GetRootLayer().ExportToString())

    def test_normal_representation_is_idempotent_and_reports_exact_corner_hashes(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        compose_veritas(stage, "/Inspector", self.result["manifest"])
        before = stage.GetRootLayer().ExportToString()
        report = author_face_varying_normals(stage, "/Inspector/MetersToStage/VeritasH")
        self.assertEqual(before, stage.GetRootLayer().ExportToString())
        self.assertEqual(report["mesh_count"], len(report["meshes"]))
        for row in report["meshes"]:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(row["path"]))
            normals = np.asarray(mesh.GetNormalsAttr().Get())
            self.assertEqual(row["corner_count"], len(mesh.GetFaceVertexIndicesAttr().Get()))
            self.assertEqual(row["corner_normals_sha256"], hashlib.sha256(normals.tobytes()).hexdigest())
        json.dumps(report, allow_nan=False)

    def test_composition_publishes_complete_corner_normals_from_first_notice(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        observations = []
        def observe(notice, sender):
            root = sender.GetPrimAtPath("/Inspector/MetersToStage/VeritasH")
            if not root:
                return
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdGeom.Mesh):
                    mesh = UsdGeom.Mesh(prim)
                    observations.append((str(prim.GetPath()), mesh.GetNormalsInterpolation(), len(mesh.GetNormalsAttr().Get()), len(mesh.GetFaceVertexIndicesAttr().Get()), len(mesh.GetNormalsAttr().GetPropertyStack())))
        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, observe, stage)
        try:
            compose_veritas(stage, "/Inspector", self.result["manifest"])
        finally:
            listener.Revoke()
        self.assertTrue(observations)
        invalid = [row for row in observations if row[1] != "faceVarying" or row[2] != row[3] or row[4] != 1]
        self.assertFalse(bool(invalid), invalid[:10])
        self.assertFalse(any(prim.HasAuthoredReferences() or prim.HasAuthoredPayloads() for prim in stage.Traverse()))

    def test_invalid_mesh_blocks_all_normal_writes(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        wrapper = UsdGeom.Xform.Define(stage, "/Source")
        wrapper.GetPrim().GetReferences().AddReference(self.result["stage"], "/World")
        meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        meshes[-1].GetNormalsAttr().Set([])
        before = stage.GetRootLayer().ExportToString()
        with self.assertRaisesRegex(ValueError, "valid .* normals"):
            author_face_varying_normals(stage, "/Source/VeritasH")
        self.assertEqual(before, stage.GetRootLayer().ExportToString())

    def test_portable_complete_dependency_closure(self):
        relocated = self.directory / "relocated"
        shutil.copytree(Path(self.result["manifest"]).parent, relocated)
        stage = Usd.Stage.Open(str(relocated / "veritas_h.usdc"))
        self.assertFalse(stage.GetCompositionErrors())
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(relocated / "veritas_h.usdc"))
        self.assertFalse(unresolved)
        self.assertEqual(len(layers), 1)
        self.assertTrue(all(Path(asset).resolve().is_relative_to(relocated.resolve()) for asset in assets))
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1)
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")

    def test_independent_inertia_and_depletion(self):
        inertia = box_inertia(12, [2, 4, 6])
        np.testing.assert_array_equal(np.diag(inertia), [52, 40, 20])
        rows = [{"mass_kg": 1, "center_m": [s, 0, 0], "inertia_com_kg_m2": np.eye(3).tolist()} for s in (-2, 2)]
        combined = combine_mass(rows)
        np.testing.assert_array_equal(combined["inertia_com_body_kg_m2"], np.diag([2, 10, 10]))
        full = mass_properties(self.engineering, self.engineering["propulsion"]["initial_propellant_kg"])
        empty = mass_properties(self.engineering, 0)
        self.assertAlmostEqual(full["mass_kg"] - empty["mass_kg"], self.engineering["propulsion"]["initial_propellant_kg"])
        self.assertGreater(np.linalg.eigvalsh(full["inertia_com_body_kg_m2"]).min(), 0)
        with self.assertRaises(ValueError):
            mass_properties(self.engineering, -1)
        with self.assertRaises(ValueError):
            combine_mass([{"mass_kg": -1}])

    def test_transfer_store_ledger_matches_closed_form_and_depletes_independently(self):
        stores = propellant_stores(self.engineering)
        self.assertEqual(set(stores), {"nitrogen_kg", "hydrazine_kg"})
        transfer = self.engineering["transfer_propulsion"]
        self.assertEqual(stores["hydrazine_kg"]["initial_kg"], transfer["initial_propellant_kg"])
        full = mass_properties(self.engineering, stores["nitrogen_kg"]["initial_kg"])
        np.testing.assert_allclose(full["mass_kg"], self.engineering["initial_wet"]["mass_kg"])
        for levels in ({"nitrogen_kg": 2.0, "hydrazine_kg": 10.0}, {"nitrogen_kg": 0.7, "hydrazine_kg": 3.25}, {"nitrogen_kg": 0.0, "hydrazine_kg": 0.0}):
            levels = {name: min(level, stores[name]["initial_kg"]) for name, level in levels.items()}
            ledger = mass_ledger(self.engineering, levels)
            closed = rigid_body_from_dry(self.engineering, levels)
            np.testing.assert_allclose(closed["mass_kg"], ledger["mass_kg"], rtol=1e-12)
            np.testing.assert_allclose(closed["center_of_mass_body_m"], ledger["center_of_mass_body_m"], atol=1e-12)
            np.testing.assert_allclose(closed["inertia_com_body_kg_m2"], ledger["inertia_com_body_kg_m2"], rtol=1e-10, atol=1e-10)
            self.assertAlmostEqual(ledger["mass_kg"], self.engineering["dry"]["mass_kg"] + sum(levels.values()))
        half = mass_properties(self.engineering, 1.0, hydrazine_kg=5.0)
        self.assertAlmostEqual(full["mass_kg"] - half["mass_kg"], stores["nitrogen_kg"]["initial_kg"] - 1.0 + transfer["initial_propellant_kg"] - 5.0)
        with self.assertRaises(ValueError):
            mass_ledger(self.engineering, {"nitrogen_kg": 1.0})
        with self.assertRaises(ValueError):
            mass_properties(self.engineering, 1.0, hydrazine_kg=transfer["initial_propellant_kg"] + 1)

    def test_transfer_engine_sits_on_the_aft_bus_face_with_delta_v_margin(self):
        transfer = self.engineering["transfer_propulsion"]
        engine = transfer["engine"]
        bus = next(row for row in self.engineering["dry"]["components"] if row["name"] == "CenterBusPivot/Bus/Structure")
        self.assertLess(engine["position_body_m"][1], bus["center_m"][1])
        np.testing.assert_allclose(engine["thrust_direction_body"], [0, 1, 0])
        np.testing.assert_allclose(engine["exhaust_direction_body"], [0, -1, 0])
        self.assertAlmostEqual(engine["position_body_m"][1], engine["center_body_m"][1] - transfer["thruster"]["engine_length_m"] / 2)
        names = [row["name"] for row in self.engineering["dry"]["components"]]
        self.assertIn("transfer_engine", names)
        self.assertIn("transfer_tank", names)
        self.assertGreater(transfer["delta_v_capability_m_s"], transfer["delta_v_allocation_total_m_s"])
        self.assertGreater(transfer["delta_v_margin_fraction"], 0)
        self.assertAlmostEqual(engine["mass_flow_kg_s"], transfer["thruster"]["steady_state_thrust_n"] / (transfer["thruster"]["specific_impulse_s"] * 9.80665))
        self.assertEqual(self.engineering["schema"], "observatory-veritas-derived-v2")

    def test_thruster_geometry_force_torque_and_reverse_authority(self):
        engine = self.engineering
        center = np.array(engine["initial_wet"]["center_of_mass_body_m"])
        matrix = wrench_matrix(engine, center)
        self.assertEqual(np.linalg.matrix_rank(matrix), 6)
        directions = matrix[:3]
        for axis in np.eye(3):
            self.assertTrue(np.any(np.all(axis == directions.T, axis=1)))
            self.assertTrue(np.any(np.all(-axis == directions.T, axis=1)))
        for row, column in zip(engine["propulsion"]["thrusters"], matrix.T, strict=False):
            np.testing.assert_allclose(column[:3], -np.array(row["exhaust_direction_body"]))
            r = np.array(row["position_body_m"]) - center
            f = column[:3]
            np.testing.assert_allclose(column[3:], [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]])
        self.assertIn("proximity encounter only", engine["propulsion"]["scope"])
        for axis in np.eye(6):
            for sign in (-1, 1):
                allocation = linprog(np.ones(matrix.shape[1]), A_eq=matrix, b_eq=axis * sign, bounds=(0, None), method="highs")
                self.assertTrue(allocation.success, allocation.message)
                np.testing.assert_allclose(matrix @ allocation.x, axis * sign, atol=1e-10)

    def test_composed_camera_axes_and_physical_units(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        compose_veritas(stage, "/Inspector", self.result["manifest"])
        paths = author_cameras(stage, "/Inspector", self.engineering)
        for path, mount in zip(paths, self.engineering["camera"]["mounts"], strict=False):
            camera = UsdGeom.Camera(stage.GetPrimAtPath(path))
            matrix = UsdGeom.Xformable(camera).GetLocalTransformation()
            np.testing.assert_allclose(matrix.TransformDir(Gf.Vec3d(0, 0, -1)), [0, 1, 0])
            np.testing.assert_allclose(matrix.TransformDir(Gf.Vec3d(0, 1, 0)), [0, 0, 1])
            np.testing.assert_allclose(matrix.ExtractTranslation(), mount["position_body_m"])
            self.assertAlmostEqual(camera.GetFocalLengthAttr().Get() * 0.1, self.engineering["camera"]["focal_length_m"], places=8)
            ratio = camera.GetHorizontalApertureAttr().Get() / camera.GetFocalLengthAttr().Get()
            self.assertAlmostEqual(ratio, 2464 * 3.45e-6 / 0.016, places=6)
        with self.assertRaises(ValueError):
            compose_veritas(stage, "/Inspector", self.result["manifest"])

    def test_changed_pins_refused_and_candidate_not_overwritten(self):
        changed = copy.deepcopy(self.spec)
        changed["source"]["sha256"] = "0" * 64
        path = self.directory / "changed.json"
        path.write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            build_adapter(self.spec["source"]["path"], self.directory / "bad", path)
        with self.assertRaises(FileExistsError):
            build_adapter(self.spec["source"]["path"], Path(self.result["manifest"]).parent, SPEC)
        self.assertEqual(sha256(self.spec["source"]["path"]), self.spec["source"]["sha256"])

    def test_kilometre_stage_preserves_metres_and_camera_optics(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1000)
        UsdGeom.SetStageUpAxis(stage, "Z")
        compose_veritas(stage, "/Inspector", self.result["manifest"])
        paths = author_cameras(stage, "/Inspector", self.engineering)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        box = cache.ComputeWorldBound(stage.GetPrimAtPath("/Inspector/MetersToStage/VeritasH")).ComputeAlignedBox()
        np.testing.assert_allclose(np.array([box.GetMin(), box.GetMax()]) * 1000, self.engineering["body_bounds_m"])
        camera = UsdGeom.Camera(stage.GetPrimAtPath(paths[0]))
        matrix = UsdGeom.Xformable(camera).GetLocalTransformation()
        np.testing.assert_allclose(np.array(matrix.ExtractTranslation()) * 1000, self.engineering["camera"]["mounts"][0]["position_body_m"])
        self.assertAlmostEqual(camera.GetFocalLengthAttr().Get() * 100, self.engineering["camera"]["focal_length_m"], places=8)
        np.testing.assert_allclose(matrix.ExtractRotationMatrix(), np.array(self.engineering["camera"]["mounts"][0]["camera_to_body_rotation"]).T)

    def test_tampered_texture_rejected_before_composition(self):
        copy_dir = self.directory / "tampered"
        shutil.copytree(Path(self.result["manifest"]).parent, copy_dir)
        data = json.loads((copy_dir / "manifest.json").read_text())
        texture = copy_dir / data["textures"][0]["path"]
        texture.write_bytes(texture.read_bytes() + b"changed")
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        with self.assertRaisesRegex(ValueError, "bytes changed"):
            compose_veritas(stage, "/Inspector", copy_dir / "manifest.json")
        self.assertFalse(stage.GetPrimAtPath("/Inspector"))


class PayloadCameraTests(unittest.TestCase):
    def test_only_the_visible_payload_cameras_beside_navigation_are_mounted(self):
        record = {"payload_v3": {"cameras": [
            {"name": "PortNavigation", "role": "navigation", "band": "visible"},
            {"name": "PortTelephoto", "role": "inspection_telephoto", "band": "visible"},
            {"name": "ZoomLWIR", "role": "thermal_zoom", "band": "lwir"},
        ]}}
        self.assertEqual(payload_camera_names(record), ["PortTelephoto"])
        self.assertEqual(payload_camera_names({}), [])


class NormalRepresentationTests(unittest.TestCase):
    def mesh(self):
        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Vehicle/Mesh")
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreatePointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
        mesh.CreateFaceVertexCountsAttr().Set([3, 3])
        mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 2, 1, 3])
        mesh.CreateNormalsAttr().Set([(0, 0, 2)] * 4)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        return stage, mesh

    def test_each_interpolation_preserves_corner_values_without_renormalizing(self):
        cases = {
            "constant": ([(0, 0, 2)], [0, 0, 0, 0, 0, 0]),
            "uniform": ([(0, 0, 2), (0, 1, 3)], [0, 0, 0, 1, 1, 1]),
            "vertex": ([(0, 0, 2), (0, 1, 3), (1, 0, 4), (1, 1, 5)], [0, 1, 2, 2, 1, 3]),
            "varying": ([(0, 0, 2), (0, 1, 3), (1, 0, 4), (1, 1, 5)], [0, 1, 2, 2, 1, 3]),
            "faceVarying": ([(0, 0, 2), (0, 1, 3), (1, 0, 4), (1, 1, 5), (1, 2, 6), (1, 3, 7)], [0, 1, 2, 3, 4, 5]),
        }
        for interpolation, (values, indices) in cases.items():
            with self.subTest(interpolation=interpolation):
                stage, mesh = self.mesh()
                mesh.GetNormalsAttr().Set(values)
                mesh.SetNormalsInterpolation(interpolation)
                report = author_face_varying_normals(stage, "/Vehicle")
                np.testing.assert_array_equal(mesh.GetNormalsAttr().Get(), [values[index] for index in indices])
                self.assertEqual(mesh.GetNormalsInterpolation(), "faceVarying")
                self.assertEqual(report["meshes"][0]["source_interpolation"], interpolation)

    def test_non_equivalent_or_invalid_inputs_are_rejected_without_edits(self):
        changes = {
            "subdivision": lambda mesh: mesh.GetSubdivisionSchemeAttr().Set("catmullClark"),
            "time_samples": lambda mesh: mesh.GetNormalsAttr().Set([(0, 0, 1)] * 4, Usd.TimeCode(1)),
            "primvar_precedence": lambda mesh: UsdGeom.PrimvarsAPI(mesh)
            .CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray, "constant")
            .Set([(1, 0, 0)]),
            "invalid_index": lambda mesh: mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 2, 1, 4]),
            "invalid_counts": lambda mesh: mesh.GetFaceVertexCountsAttr().Set([3, 4]),
            "nonfinite_normals": lambda mesh: mesh.GetNormalsAttr().Set([(float("nan"), 0, 1)] * 4),
            "zero_normals": lambda mesh: mesh.GetNormalsAttr().Set([(0, 0, 0)] * 4),
            "wrong_normal_count": lambda mesh: mesh.GetNormalsAttr().Set([(0, 0, 1)]),
        }
        for name, change in changes.items():
            with self.subTest(name=name):
                stage, mesh = self.mesh()
                change(mesh)
                before = stage.GetRootLayer().ExportToString()
                with self.assertRaises(ValueError):
                    author_face_varying_normals(stage, "/Vehicle")
                self.assertEqual(before, stage.GetRootLayer().ExportToString())

    def test_session_edits_preserve_root_and_locked_target_is_refused(self):
        stage, mesh = self.mesh()
        before = stage.GetRootLayer().ExportToString()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            report = author_face_varying_normals(stage, "/Vehicle")
        self.assertEqual(report["edit_layer"], stage.GetSessionLayer().identifier)
        self.assertEqual(before, stage.GetRootLayer().ExportToString())
        self.assertEqual(mesh.GetNormalsInterpolation(), "faceVarying")
        stage, mesh = self.mesh()
        before = stage.GetRootLayer().ExportToString()
        stage.GetRootLayer().SetPermissionToEdit(False)
        with self.assertRaisesRegex(ValueError, "read-only"):
            author_face_varying_normals(stage, "/Vehicle")
        self.assertEqual(before, stage.GetRootLayer().ExportToString())


if __name__ == "__main__":
    unittest.main()
