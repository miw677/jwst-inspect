"""Label geometry correspondence: an instance's back-projected span must fit its prim's bound."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pxr import Usd, UsdGeom  # noqa: E402

from observatory.label_geometry import check, instance_widths, prim_diameters, sizes_table, table_sizes, validate_payload_label_geometry  # noqa: E402

SIZE = 200
DEPTH_M = 25.0
# unit aperture over unit focal length: one pixel subtends 1/200 rad, 0.125 m at 25 m
APERTURE, FOCAL = np.asarray([1.0, 1.0]), 1.0


def stage():
    """A 2 m cube and a cube scaled to 20 m, in metres."""
    result = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(result, 1.0)
    UsdGeom.Cube.Define(result, "/World/Small").GetSizeAttr().Set(2.0)
    large = UsdGeom.Cube.Define(result, "/World/Large")
    large.GetSizeAttr().Set(2.0)
    large.AddScaleOp().Set((10.0, 10.0, 10.0))
    return result


def frame():
    """A 16-pixel square (2 m at 25 m) with id 5 and a 160-pixel square (20 m) with id 6 at constant depth."""
    instance = np.zeros((SIZE, SIZE), dtype=np.uint32)
    instance[20:36, 20:36] = 5
    instance[30:190, 40:200] = 6
    return instance, np.full((SIZE, SIZE), DEPTH_M, dtype=np.float32)


class LabelGeometryTest(unittest.TestCase):
    def setUp(self):
        self.stage = stage()
        self.instance, self.depth = frame()
        self.sizes = lambda paths: prim_diameters(self.stage, paths)

    def test_widths_are_the_metric_span_of_the_instance_pixels(self):
        rows = {row["path"]: row for row in instance_widths(self.instance, {5: "/World/Small", 6: "/World/Large"}, self.depth, APERTURE, FOCAL, minimum_pixels=64, quantile=0.0, backend="numpy-test")}
        self.assertAlmostEqual(rows["/World/Small"]["pixel_m"], DEPTH_M / SIZE, places=6)
        self.assertGreater(rows["/World/Small"]["width_m"], 15 * DEPTH_M / SIZE)
        self.assertLess(rows["/World/Small"]["width_m"], 16 * 1.5 * DEPTH_M / SIZE)
        self.assertGreater(rows["/World/Large"]["width_m"], 150 * DEPTH_M / SIZE)
        self.assertAlmostEqual(prim_diameters(self.stage, ["/World/Large"])["/World/Large"]["diameter_m"], 20 * 3 ** 0.5, places=6)

    def test_a_consistent_id_map_passes_and_a_permuted_one_fails(self):
        passed = check(self.instance, {5: "/World/Small", 6: "/World/Large"}, self.depth, APERTURE, FOCAL, self.sizes, backend="numpy-test")
        self.assertEqual((passed["status"], passed["checked_instances"], passed["violations"]), ("passed", 2, []))
        failed = check(self.instance, {5: "/World/Large", 6: "/World/Small"}, self.depth, APERTURE, FOCAL, self.sizes, backend="numpy-test")
        self.assertEqual(failed["status"], "failed")
        self.assertEqual([row["path"] for row in failed["violations"]], ["/World/Small"])
        self.assertGreater(failed["violations"][0]["ratio"], 4.0)

    def test_small_unlabelled_or_unsized_instances_are_reported_not_judged(self):
        instance = self.instance.copy()
        instance[0:4, 0:4] = 7
        result = check(instance, {1: "UNLABELLED", 5: "/World/Small", 6: "/World/Missing", 7: "/World/Large"}, self.depth, APERTURE, FOCAL, self.sizes, backend="numpy-test")
        self.assertEqual(result["status"], "passed")
        self.assertEqual([row["path"] for row in result["unsized"]], ["/World/Missing"])
        self.assertEqual(result["checked_instances"], 1)
        nothing = check(instance, {6: "/World/Missing"}, self.depth, APERTURE, FOCAL, self.sizes, backend="numpy-test")
        self.assertEqual(nothing["status"], "failed", "a frame with nothing sized proves nothing")

    def test_a_sizes_table_resolves_a_subset_path_to_its_mesh(self):
        lookup = table_sizes(sizes_table(self.stage))
        self.assertEqual(lookup(["/World/Large/material_subset"])["/World/Large/material_subset"]["bound_prim"], "/World/Large")
        self.assertIsNone(lookup(["/Elsewhere/Thing"])["/Elsewhere/Thing"])

    def test_a_permuted_payload_is_refused_with_the_prim_and_its_span(self):
        payload = {"annotators": {
            "instance_segmentation": {"rp": {"data": self.instance, "idToLabels": {"5": "/World/Large", "6": "/World/Small"}}},
            "distance_to_camera": {"rp": {"data": self.depth}},
            "CameraParams": {"rp": {"cameraAperture": APERTURE, "cameraFocalLength": FOCAL}},
        }}
        with self.assertRaisesRegex(ValueError, r"/World/Small spans .* against its 3\.46 m bound"):
            validate_payload_label_geometry(payload, self.stage, backend="numpy-test")
        payload["annotators"]["instance_segmentation"]["rp"]["idToLabels"] = {"5": "/World/Small", "6": "/World/Large"}
        self.assertEqual(validate_payload_label_geometry(payload, self.stage, backend="numpy-test")["status"], "passed")


if __name__ == "__main__":
    unittest.main()
