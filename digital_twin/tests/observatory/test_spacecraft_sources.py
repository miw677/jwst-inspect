"""Verify reconstructed adapters against complete published composition and registration."""

import copy
import importlib.util
import json
import os
import unittest
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

STUDY = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("extract_spacecraft", STUDY / "tools/observatory/extract_spacecraft.py")
ADAPTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ADAPTER)
CONFIG_PATH = STUDY / "config/observatory/reconstructed_targets.json"
CONFIG = json.loads(CONFIG_PATH.read_text())


def equal_value(left, right):
    if isinstance(left, Sdf.AssetPath) and isinstance(right, Sdf.AssetPath):
        return (left.resolvedPath or left.path) == (right.resolvedPath or right.path)
    try:
        return bool(np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True))
    except (TypeError, ValueError):
        return left == right


def normalized_paths(paths, root):
    return [str(path).replace(root, "/Asset", 1) for path in paths]


class ReconstructedSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidate = os.environ.get("OBS_ASSET_ADAPTER_VALIDATION_ROOT")
        if not candidate:
            raise unittest.SkipTest("Full release comparison requires OBS_ASSET_ADAPTER_VALIDATION_ROOT from a private candidate extraction")
        cls.output = Path(candidate)
        cls.records = json.loads((cls.output / "manifest.json").read_text())
        cls.summaries = []

    @classmethod
    def tearDownClass(cls):
        ADAPTER.atomic_json(
            cls.output / "comparison.json",
            {"schema": "observatory-asset-adapter-comparison-v1", "config_sha256": ADAPTER.sha256(CONFIG_PATH), "comparisons": cls.summaries},
        )

    def test_full_source_properties_bindings_and_zones(self):
        for target in CONFIG["targets"]:
            with self.subTest(target=target["name"]):
                source = Usd.Stage.Open(target["source"]["path"])
                result = Usd.Stage.Open(str(self.output / f"{target['name']}.usdc"))
                source_root = target["source_root"]
                output_root = CONFIG["output_root"] + "/" + CONFIG["asset_child"]
                ignored = [source_root + "/" + row["path"] for row in target["inactive_asset_prims"]]
                source_prims = {
                    str(p.GetPath()): p
                    for p in Usd.PrimRange(source.GetPrimAtPath(source_root))
                    if not any(str(p.GetPath()) == root or str(p.GetPath()).startswith(root + "/") for root in ignored)
                }
                result_prims = {str(p.GetPath()).replace(output_root, source_root, 1): p for p in Usd.PrimRange(result.GetPrimAtPath(output_root))}
                self.assertEqual(set(source_prims), set(result_prims))
                counts = {"prims": len(source_prims), "attributes": 0, "relationships": 0, "meshes": 0, "materials": 0, "zone_prims": 0}
                for path, left in source_prims.items():
                    right = result_prims[path]
                    self.assertEqual(left.GetTypeName(), right.GetTypeName(), path)
                    self.assertEqual(left.GetAppliedSchemas(), right.GetAppliedSchemas(), path)
                    self.assertEqual([a.GetName() for a in left.GetAttributes()], [a.GetName() for a in right.GetAttributes()], path)
                    for attribute in left.GetAttributes():
                        peer = right.GetAttribute(attribute.GetName())
                        self.assertEqual(attribute.GetTypeName(), peer.GetTypeName(), str(attribute.GetPath()))
                        self.assertEqual(attribute.IsCustom(), peer.IsCustom(), str(attribute.GetPath()))
                        self.assertEqual(attribute.GetVariability(), peer.GetVariability(), str(attribute.GetPath()))
                        self.assertTrue(equal_value(attribute.Get(), peer.Get()), str(attribute.GetPath()))
                        self.assertEqual(attribute.GetTimeSamples(), peer.GetTimeSamples(), str(attribute.GetPath()))
                        for time in attribute.GetTimeSamples():
                            self.assertTrue(equal_value(attribute.Get(time), peer.Get(time)), str(attribute.GetPath()))
                        self.assertEqual(
                            normalized_paths(attribute.GetConnections(), source_root),
                            normalized_paths(peer.GetConnections(), output_root),
                            str(attribute.GetPath()),
                        )
                        for metadata in ("interpolation", "elementSize", "unauthoredValuesIndex", "documentation", "displayName", "displayGroup", "colorSpace"):
                            self.assertTrue(
                                equal_value(attribute.GetMetadata(metadata), peer.GetMetadata(metadata)), f"{attribute.GetPath()} metadata={metadata}"
                            )
                        counts["attributes"] += 1
                    self.assertEqual([r.GetName() for r in left.GetRelationships()], [r.GetName() for r in right.GetRelationships()], path)
                    for relationship in left.GetRelationships():
                        peer = right.GetRelationship(relationship.GetName())
                        self.assertEqual(
                            normalized_paths(relationship.GetTargets(), source_root),
                            normalized_paths(peer.GetTargets(), output_root),
                            str(relationship.GetPath()),
                        )
                        counts["relationships"] += 1
                    if left.IsA(UsdGeom.Mesh):
                        counts["meshes"] += 1
                        lm = UsdShade.MaterialBindingAPI(left).ComputeBoundMaterial()[0]
                        rm = UsdShade.MaterialBindingAPI(right).ComputeBoundMaterial()[0]
                        self.assertEqual(normalized_paths([lm.GetPath()], source_root), normalized_paths([rm.GetPath()], output_root), path)
                    counts["materials"] += int(left.IsA(UsdShade.Material))
                    counts["zone_prims"] += int(path == source_root + "/Zones" or path.startswith(source_root + "/Zones/"))
                self.summaries.append(
                    {
                        "body": target["name"],
                        "source": target["source"],
                        "output": str(self.output / f"{target['name']}.usdc"),
                        "output_sha256": ADAPTER.sha256(self.output / f"{target['name']}.usdc"),
                        "counts": counts,
                        "source_comparison": "passed",
                        "scope": "Every active composed target prim, attribute/default/time sample, relationship, API schema, material binding and zone; only configured environment/physics-scene presentation ownership excluded.",
                    }
                )

    def test_registration_and_physical_stage_metadata(self):
        for target in CONFIG["targets"]:
            with self.subTest(target=target["name"]):
                stage = Usd.Stage.Open(str(self.output / f"{target['name']}.usdc"))
                self.assertEqual(stage.GetDefaultPrim().GetPath(), Sdf.Path(CONFIG["output_root"]))
                self.assertTrue(stage.HasAuthoredMetadata("metersPerUnit"))
                self.assertTrue(stage.HasAuthoredMetadata("upAxis"))
                self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), CONFIG["meters_per_unit"])
                self.assertEqual(UsdGeom.GetStageUpAxis(stage), CONFIG["up_axis"])
                old = Usd.Stage.Open(target["alignment"]["observed_in_predecessor"]["path"])
                source = old.GetPrimAtPath(target["alignment"]["source_prim"])
                new = stage.GetDefaultPrim()
                for attribute in source.GetAttributes():
                    if attribute.HasAuthoredValueOpinion():
                        self.assertTrue(equal_value(attribute.Get(), new.GetAttribute(attribute.GetName()).Get()), str(attribute.GetPath()))
                self.assertEqual(UsdGeom.Xformable(source).GetLocalTransformation(), UsdGeom.Xformable(new).GetLocalTransformation())
                for inactive in target["inactive_asset_prims"]:
                    prim = stage.GetPrimAtPath(CONFIG["output_root"] + "/" + CONFIG["asset_child"] + "/" + inactive["path"])
                    self.assertFalse(prim and prim.IsActive())

    def test_output_has_no_source_stage_dependency(self):
        for record in self.records:
            layers, assets, unresolved = UsdUtils.ComputeAllDependencies(record["output"])
            self.assertEqual({layer.realPath for layer in layers}, {record["output"]})
            self.assertEqual(set(unresolved), {module["module"] for module in record["runtime_modules"]})
            self.assertNotIn("/data/scratch/ov-pool/demo_data/truescale_dual.usdc", assets)
            self.assertEqual(record["adapter_config_sha256"], ADAPTER.sha256(CONFIG_PATH))
            self.assertEqual(record["sha256"], ADAPTER.sha256(record["output"]))

    def test_mutated_release_pin_is_rejected(self):
        changed = copy.deepcopy(CONFIG["targets"][0])
        changed["layers"][0]["sha256"] = "0" * len(changed["layers"][0]["sha256"])
        with self.assertRaisesRegex(ValueError, "pinned source changed"):
            ADAPTER.compose_target(changed, CONFIG)

    def test_relocation_cannot_change_geometry_bytes(self):
        # the pinned releases carry no relocation, so the test relocates the Roman geometry pin onto itself
        changed = copy.deepcopy(next(target for target in CONFIG["targets"] if target["name"] == "Roman"))
        geometry = next(row for row in changed["layers"] if row["path"].endswith("reference_demuxed.usdc"))
        changed["dependency_remaps"] = [{"source": dict(geometry, sha256="0" * len(geometry["sha256"])), "replacement": dict(geometry)}]
        with self.assertRaisesRegex(ValueError, "preserve source bytes"):
            ADAPTER.compose_target(changed, CONFIG)

    def test_existing_output_is_not_overwritten(self):
        before = {p.name: ADAPTER.sha256(p) for p in self.output.glob("*.usdc")}
        with self.assertRaisesRegex(FileExistsError, "not empty"):
            ADAPTER.extract_targets(CONFIG_PATH, self.output, [])
        self.assertEqual(before, {p.name: ADAPTER.sha256(p) for p in self.output.glob("*.usdc")})


if __name__ == "__main__":
    unittest.main()
