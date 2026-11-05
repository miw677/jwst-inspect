"""Preserve corrupt derived bytes and rebuild only against verified terrain inputs."""

import hashlib
import json
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from observatory.common import atomic_json, cache_contract, sha256
from observatory.terrain import SurfaceModel
from observatory.terrain_tiles import TileFactory, repair_descriptors


class TerrainCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        array = root / "elevation.npy"
        np.save(array, np.full((4, 8), 2, dtype=np.float32))
        source = {"array": str(array), "array_sha256": sha256(array), "metadata": {"source_unit_to_m": 1.0}, "minimum_source_units": 2.0}
        model = SurfaceModel({"elevation": source, "reference": {"semi_major_m": 1000.0, "inverse_flattening": 0.0}})
        factory = TileFactory.__new__(TileFactory)
        factory.directory = root / "derived"
        factory.key = "source-identity"
        factory.models = {"Moon": model}
        factory.segments = 2
        factory.texture_size = 4
        factory.gutter = 1
        factory.images = {"Moon": SimpleNamespace(transform=SimpleNamespace(a=45.0, e=-45.0))}
        self.factory = factory
        self.key = (0, 0, 0)
        self.path = factory.directory / "Moon/0_0_0/descriptor.json"

    def test_empty_descriptor_is_retained_and_recomputed_once(self):
        original = self.factory.descriptor("Moon", self.key)
        self.path.write_bytes(b"")
        with patch.object(self.factory, "_build_descriptor", wraps=self.factory._build_descriptor) as build:
            result = self.factory.descriptor("Moon", self.key)
            self.assertEqual(self.factory.descriptor("Moon", self.key), result)
            self.assertEqual(build.call_count, 1)
        self.assertEqual(result["center_m"], original["center_m"])
        self.assertEqual(result["conservative_error_m"], original["conservative_error_m"])
        receipt = json.loads(next(self.factory.directory.glob("quarantine/*/receipt.json")).read_text())
        preserved = receipt["retained"][0]
        self.assertEqual(Path(preserved["retained"]).read_bytes(), b"")
        self.assertEqual(preserved["bytes"], 0)
        self.assertEqual(receipt["verified_geometry_sources"][0]["sha256"], self.factory.models["Moon"].elevation.manifest["array_sha256"])
        implementation = receipt["repair_implementation"]
        self.assertEqual(implementation["sha256"], sha256(implementation["path"]))
        self.assertEqual(implementation["numpy"], np.__version__)

    def test_wrong_geometry_and_missing_fields_are_repaired(self):
        for defect in ("center", "bounds", "field"):
            original = self.factory.descriptor("Moon", self.key)
            bad = json.loads(json.dumps(original))
            if defect == "center":
                bad["center_m"][0] += 100
            elif defect == "bounds":
                bad["bounds_deg"][0] += 1
            else:
                del bad["texture_pixels"]
            atomic_json(self.path, bad)
            repaired = self.factory.descriptor("Moon", self.key)
            self.assertEqual(repaired["center_m"], original["center_m"])
            self.assertEqual(repaired["bounds_deg"], original["bounds_deg"])
        self.assertEqual(len(list(self.factory.directory.glob("quarantine/*/receipt.json"))), 3)

    def test_changed_source_refuses_repair_and_preserves_original_cache(self):
        self.factory.descriptor("Moon", self.key)
        self.path.write_bytes(b"broken descriptor")
        Path(self.factory.models["Moon"].elevation.manifest["array"]).write_bytes(b"changed source")
        with self.assertRaisesRegex(ValueError, "retained source array changed"):
            self.factory.descriptor("Moon", self.key)
        self.assertEqual(self.path.read_bytes(), b"broken descriptor")
        self.assertFalse((self.factory.directory / "quarantine").exists())

    def test_tile_checksum_failure_preserves_artifact_and_regenerates(self):
        grid = np.zeros((4, 4, 3), dtype=np.uint8)
        with patch.object(self.factory, "texture", return_value=(grid, (None, None))):
            original = self.factory.build("Moon", self.key)
            geometry = Path(original["directory"]) / "geometry.npz"
            geometry.write_bytes(b"truncated geometry")
            repaired = self.factory.build("Moon", self.key)
        self.assertEqual(repaired["center_m"], original["center_m"])
        self.assertNotEqual(geometry.read_bytes(), b"truncated geometry")
        receipt = json.loads(next(self.factory.directory.glob("quarantine/*/receipt.json")).read_text())
        retained = next(row for row in receipt["retained"] if row["original"] == str(geometry))
        self.assertEqual(Path(retained["retained"]).read_bytes(), b"truncated geometry")
        self.assertEqual({Path(row["path"]).name for row in repaired["files"]}, {"color.png", "geometry.npz"})

    def test_concurrent_repair_has_one_writer_and_one_receipt(self):
        self.factory.descriptor("Moon", self.key)
        self.path.write_bytes(b"")
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.factory.descriptor, "Moon", self.key) for _ in range(2)]
            values = [future.result() for future in futures]
        self.assertEqual(values[0], values[1])
        self.assertEqual(len(list(self.factory.directory.glob("quarantine/*/receipt.json"))), 1)

    def retained_cache(self, numpy_version=None):
        root = Path(self.temporary.name)
        definitions = root / "definitions/manifest.json"
        atomic_json(definitions, {"bodies": {"Moon": self.factory.models["Moon"].definition}})
        identity = {
            "definitions": {"directory": str(definitions.parent), "sha256": sha256(definitions)},
            "numpy": numpy_version or np.__version__,
            "rasterio": rasterio.__version__,
            "contract": cache_contract("terrain_tiles"),
            "segments": self.factory.segments,
            "texture_size": self.factory.texture_size,
            "gutter": self.factory.gutter,
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = root / "outputs/terrain/tiles" / key
        directory.mkdir(parents=True)
        self.factory.key = key
        self.factory.directory = directory
        atomic_json(directory / "manifest.json", {"identity": identity})
        with rasterio.open(
            directory / "Moon.vrt", "w", driver="GTiff", width=8, height=4, count=1, dtype="uint8", transform=from_origin(-180, 90, 45, 45)
        ) as dataset:
            dataset.write(np.zeros((1, 4, 8), dtype=np.uint8))
        self.factory.descriptor("Moon", (0, 1, 0))
        self.factory.descriptor("Moon", self.key)
        path = directory / "Moon/0_0_0/descriptor.json"
        path.write_bytes(b"")
        inventory = root / "inventory.json"
        atomic_json(inventory, {"invalid_descriptors": [{"path": str(path), "bytes": 0, "sha256": sha256(path)}]})
        return root, directory, inventory, root / "evidence"

    def test_offline_repair_rejects_numerical_identity_drift_before_mutation(self):
        root, directory, inventory, out = self.retained_cache(numpy_version="different-runtime")
        with self.assertRaisesRegex(ValueError, "original numpy"):
            repair_descriptors(root, directory, inventory, out)
        self.assertEqual((directory / "Moon/0_0_0/descriptor.json").read_bytes(), b"")
        self.assertFalse(out.exists())

    def test_offline_repair_retains_proof_and_resumes_completed_work(self):
        root, directory, inventory, out = self.retained_cache()
        first = repair_descriptors(root, directory, inventory, out)
        second = repair_descriptors(root, directory, inventory, out)
        self.assertEqual(first["status"], "passed")
        self.assertEqual(first["repaired"], second["repaired"])
        self.assertEqual(len(list(directory.glob("quarantine/*/receipt.json"))), 1)
        receipt = json.loads(Path(first["repaired"][0]["receipts"][0]["path"]).read_text())
        self.assertEqual(receipt["source_manifest"]["sha256"], sha256(directory / "manifest.json"))


if __name__ == "__main__":
    unittest.main()
