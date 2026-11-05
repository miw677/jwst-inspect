"""Verify isolated scene integration without changing the retained native stage."""

import json
import os
import unittest
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.build import apply_target_assets, build_stage, strip_target_colliders, verified_assets
from observatory.common import sha256


class TargetColliderTests(unittest.TestCase):
    def test_colliders_leave_the_composed_target_in_the_session_layer_only(self):
        source = Sdf.Layer.CreateAnonymous("target.usda")
        target = Usd.Stage.Open(source)
        mesh = UsdGeom.Mesh.Define(target, "/GeometryAlignment/Truss/Geom").GetPrim()
        UsdPhysics.CollisionAPI.Apply(mesh)
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexHull")
        UsdGeom.Xform.Define(target, "/GeometryAlignment/Bare")
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim("/World/Bodies/Roman/MetersToStage/GeometryAlignment", "Xform")
        root.GetReferences().AddReference(source.identifier, "/GeometryAlignment")
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            self.assertEqual(strip_target_colliders(Usd.PrimRange(root)), 1)
        composed = stage.GetPrimAtPath("/World/Bodies/Roman/MetersToStage/GeometryAlignment/Truss/Geom")
        self.assertFalse([name for name in composed.GetAppliedSchemas() if "Collision" in name])
        self.assertTrue(mesh.HasAPI(UsdPhysics.CollisionAPI) and mesh.HasAPI(UsdPhysics.MeshCollisionAPI))
        self.assertFalse(stage.GetRootLayer().ExportToString().count("Collision"))


class SceneSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidate = os.environ.get("OBS_SCENE_VALIDATION_ROOT")
        if not candidate:
            raise unittest.SkipTest("Set OBS_SCENE_VALIDATION_ROOT to a private isolated scene candidate")
        cls.candidate = Path(candidate)
        cls.directory = cls.candidate / "scene"
        cls.manifest = json.loads((cls.directory / "scene_manifest.json").read_text())
        cls.config = json.loads((cls.directory / "config.json").read_text())
        cls.root = Path(cls.manifest["source_outputs"]).parent
        cls.stage = Usd.Stage.Open(cls.manifest["stage"])
        cls.assets = Path(cls.manifest["asset_manifest"]["path"]).parent

    def test_scene_contract_and_source_manifest(self):
        self.assertFalse(self.stage.GetCompositionErrors())
        self.assertEqual(self.stage.GetDefaultPrim().GetPath(), Sdf.Path("/World"))
        self.assertEqual(UsdGeom.GetStageUpAxis(self.stage), UsdGeom.Tokens.z)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(self.stage), self.manifest["meters_per_unit"])
        self.assertEqual(sha256(self.manifest["stage"]), self.manifest["sha256"])
        records, receipt = verified_assets(self.assets, self.config)
        self.assertEqual(receipt, self.manifest["asset_manifest"])
        world = self.stage.GetDefaultPrim()
        self.assertEqual(world.GetAttribute("observatory:sourceConfig").Get(), str(self.directory / "config.json"))
        self.assertEqual(world.GetAttribute("observatory:assetManifestSha256").Get(), receipt["sha256"])
        self.assertEqual(len(self.stage.GetPrimAtPath("/World/Bodies").GetChildren()), len(self.config["bodies"]))
        self.assertEqual(json.loads((self.directory / "camera.json").read_text())["stage_sha256"], self.manifest["sha256"])
        self.assertFalse((self.directory / "reference_paths.npz").exists())

    def test_complete_spacecraft_meshes_materials_and_registration(self):
        for name, record in self.manifest["asset_manifest"]["targets"].items():
            with self.subTest(body=name):
                source = Usd.Stage.Open(record["path"])
                base = f"/World/Bodies/{name}/MetersToStage"
                scale = self.stage.GetPrimAtPath(base).GetAttribute("xformOp:scale").Get()
                np.testing.assert_allclose(scale, np.full(3, 1 / self.manifest["meters_per_unit"]), rtol=np.finfo(np.float32).eps)
                expected = list(Usd.PrimRange(source.GetDefaultPrim()))
                actual = list(Usd.PrimRange(self.stage.GetPrimAtPath(base + "/GeometryAlignment")))
                self.assertEqual(len(actual), len(expected))
                for left, right in zip(expected, actual, strict=False):
                    self.assertEqual(str(right.GetPath()), base + str(left.GetPath()))
                    self.assertEqual(right.GetAppliedSchemas(), left.GetAppliedSchemas())
                    if left.IsA(UsdGeom.Mesh):
                        for key in ("points", "faceVertexCounts", "faceVertexIndices", "normals", "primvars:st"):
                            np.testing.assert_array_equal(left.GetAttribute(key).Get(), right.GetAttribute(key).Get(), err_msg=str(left.GetPath()))
                        source_material = UsdShade.MaterialBindingAPI(left).ComputeBoundMaterial()[0]
                        result_material = UsdShade.MaterialBindingAPI(right).ComputeBoundMaterial()[0]
                        self.assertEqual(str(result_material.GetPath()), base + str(source_material.GetPath()))
                    if right.HasAPI(UsdPhysics.RigidBodyAPI):
                        self.assertFalse(UsdPhysics.RigidBodyAPI(right).GetRigidBodyEnabledAttr().Get())
                    if right.HasAPI(UsdPhysics.CollisionAPI):
                        self.assertFalse(UsdPhysics.CollisionAPI(right).GetCollisionEnabledAttr().Get())
                target = self.stage.GetPrimAtPath(base + "/GeometryAlignment")
                for key in ("xformOp:orient", "xformOp:translate", "xformOpOrder"):
                    self.assertEqual(target.GetAttribute(key).Get(), source.GetDefaultPrim().GetAttribute(key).Get())

    def test_source_outputs_and_terrain_unchanged(self):
        for row in json.loads((self.candidate / "source_fixity_before.json").read_text()):
            with self.subTest(path=row["path"]):
                path = Path(row["path"])
                self.assertEqual(sha256(path), row["sha256"])
                self.assertEqual(path.stat().st_mtime_ns, row["mtime_ns"])
        for row in self.manifest["terrain_reuse"]["tiles"]:
            self.assertEqual(sha256(row["path"]), row["sha256"])
            data = json.loads(Path(row["path"]).read_text())
            key = "_".join(map(str, data["tile"]))
            prim = self.stage.GetPrimAtPath(f"/World/Bodies/{data['body']}/Terrain/T_{key}")
            self.assertEqual(prim.GetAttribute("observatory:terrainManifest").Get(), row["path"])
            for artifact in data["files"]:
                self.assertEqual(sha256(artifact["path"]), artifact["sha256"])

    def test_live_target_swap_preserves_root_and_restores_failed_transactions(self):
        records, receipt = verified_assets(self.assets, self.config)
        stage = Usd.Stage.Open(str(self.root / "outputs/solar_system_observatory.usdc"))
        original = stage.GetRootLayer().ExportToString()
        poses = {name: UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/Bodies/{name}")).GetLocalTransformation() for name in records}
        result = apply_target_assets(stage, records, receipt)
        self.assertEqual(stage.GetRootLayer().ExportToString(), original)
        for name in records:
            self.assertEqual(UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/Bodies/{name}")).GetLocalTransformation(), poses[name])
            self.assertGreater(result["composition"][name]["meshes"], 0)
            composed = Usd.PrimRange(stage.GetPrimAtPath(f"/World/Bodies/{name}/MetersToStage/GeometryAlignment"))
            self.assertFalse([prim for prim in composed if prim.HasAPI(UsdPhysics.CollisionAPI)])
        retained = stage.GetSessionLayer().ExportToString()
        invalid = {**records, "unconfigured_target": next(iter(records.values()))}
        with self.assertRaisesRegex(ValueError, "live target root is absent"):
            apply_target_assets(stage, invalid, receipt)
        self.assertEqual(stage.GetSessionLayer().ExportToString(), retained)
        self.assertEqual(stage.GetRootLayer().ExportToString(), original)

    def test_existing_candidate_cannot_be_overwritten(self):
        with self.assertRaisesRegex(FileExistsError, "not empty"):
            build_stage(self.root, self.config, None, assets_directory=self.assets, output_directory=self.directory)


if __name__ == "__main__":
    unittest.main()
