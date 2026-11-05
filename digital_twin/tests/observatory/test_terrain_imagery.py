"""Verify explicit lunar texture coordinates without hiding geographic source defects."""

import json  # noqa: F401  names reached through exec namespaces built from globals()
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from PIL import Image
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin

from observatory.common import sha256
from observatory.terrain_tiles import lunar_image_description


class TerrainImageryTests(unittest.TestCase):
    def fixture(self, directory):
        path = Path(directory) / "moon.tif"
        Image.fromarray(np.zeros((2, 4, 4), dtype=np.uint8), "RGBA").save(path)
        page = Path(directory) / "moon_source.html"
        page.write_text("lroc_color_poles.tif (4x2) The 2019 color map. The map is centered on 0° longitude.")
        source = {
            "path": str(path),
            "url": "https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/lroc_color_poles.tif",
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        documentation = {"path": str(page), "url": "https://svs.gsfc.nasa.gov/4720/", "sha256": sha256(page)}
        return path, source, documentation

    def test_expected_texture_warning_becomes_verified_coordinate_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path, source, documentation = self.fixture(directory)
            original = list(warnings.filters)
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always")
                width, height, proof = lunar_image_description(path, source, documentation)
            self.assertEqual((width, height), (4, 2))
            self.assertEqual(observed, [])
            self.assertEqual(warnings.filters, original)
            self.assertFalse(proof["embedded_georeferencing"])
            self.assertEqual(proof["coordinate_extent_deg"], [-180, -90, 180, 90])
            self.assertEqual(proof["source"]["sha256"], sha256(path))
            self.assertIn("not calibrated reflectance", proof["appearance"])

    def test_source_or_documentation_tampering_is_rejected(self):
        for defect in ("source", "page", "url", "dimensions", "meridian"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as directory:
                path, source, documentation = self.fixture(directory)
                if defect == "source":
                    source["sha256"] = "0" * 64
                elif defect == "page":
                    Path(documentation["path"]).write_text("modified page")
                elif defect == "url":
                    source["url"] = "https://example.test/unrelated.tif"
                else:
                    page = Path(documentation["path"])
                    text = page.read_text().replace("(4x2)", "(8x4)") if defect == "dimensions" else page.read_text().replace("0°", "180°")
                    page.write_text(text)
                    documentation["sha256"] = sha256(page)
                with self.assertRaises(ValueError):
                    lunar_image_description(path, source, documentation)

    def test_embedded_earth_datum_cannot_be_treated_as_lunar_texture(self):
        with tempfile.TemporaryDirectory() as directory:
            path, source, documentation = self.fixture(directory)
            with rasterio.open(
                path, "w", driver="GTiff", width=4, height=2, count=3, dtype="uint8", crs="EPSG:4326", transform=from_origin(-180, 90, 90, 90)
            ) as dataset:
                dataset.write(np.zeros((3, 2, 4), dtype=np.uint8))
            source.update(sha256=sha256(path), bytes=path.stat().st_size)
            with self.assertRaisesRegex(ValueError, "embedded coordinates"):
                lunar_image_description(path, source, documentation)

    def test_other_warnings_are_forwarded_and_unrelated_sources_remain_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            path, source, documentation = self.fixture(directory)
            original_open = rasterio.open

            def reader(*args, **kwargs):
                warnings.warn("independent reader issue", UserWarning, stacklevel=2)
                return original_open(*args, **kwargs)

            with warnings.catch_warnings(record=True) as observed, patch("observatory.terrain_tiles.rasterio.open", side_effect=reader):
                warnings.simplefilter("always")
                lunar_image_description(path, source, documentation)
            self.assertEqual([str(item.message) for item in observed], ["independent reader issue"])
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always")
                with original_open(path):
                    pass
            self.assertEqual(len(observed), 1)
            self.assertIs(observed[0].category, NotGeoreferencedWarning)


if __name__ == "__main__":
    unittest.main()
