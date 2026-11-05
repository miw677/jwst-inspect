"""Reject scene geometry changes that invalidate the accepted inspector engineering asset."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pxr import Gf, Usd, UsdGeom

from observatory.cli.data.prepare_veritas_adapter import current_adapter
from observatory.veritas_asset import GeometryIntegrityError, compose_veritas, geometry_integrity, require_geometry_integrity

ATTEMPT = Path(os.environ["OBS_ATTEMPT"]) if os.environ.get("OBS_ATTEMPT") else None
if ATTEMPT is None:
    # the source-backed tests read retained inputs of one attempt; the component suite runner exports its root, a bare run skips them
    raise unittest.SkipTest("OBS_ATTEMPT names the attempt root whose retained inputs these tests read")
MANIFEST = Path(os.environ.get("OBS_VERITAS_TEST_MANIFEST", current_adapter(ATTEMPT)["manifest"]))


class GeometryIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(self.stage, 1000)
        UsdGeom.SetStageUpAxis(self.stage, "Z")
        self.parent = "/Inspector"
        compose_veritas(self.stage, self.parent, MANIFEST)
        self.root = self.stage.GetPrimAtPath(self.parent + "/MetersToStage/VeritasH")
        self.meshes = [p for p in Usd.PrimRange(self.root) if p.IsA(UsdGeom.Mesh)]
        self.settings = patch.dict(
            os.environ, {"OBS_VERITAS_GEOMETRY_MATRIX_ATOL": "0", "OBS_VERITAS_GEOMETRY_POINT_ATOL_M": "0", "OBS_VERITAS_GEOMETRY_RTOL": "0"}
        )
        self.settings.start()

    def tearDown(self):
        self.settings.stop()

    def report(self):
        return geometry_integrity(self.stage, self.parent, MANIFEST)

    def test_source_passes_without_authoring_any_opinions(self):
        before = [layer.ExportToString() for layer in self.stage.GetLayerStack()]
        report = require_geometry_integrity(self.stage, self.parent, MANIFEST)
        self.assertTrue(report["passed"])
        self.assertEqual(report["differences"], [])
        self.assertEqual(report["actual_prim_count"], report["expected_prim_count"])
        self.assertEqual(before, [layer.ExportToString() for layer in self.stage.GetLayerStack()])
        json.dumps(report, allow_nan=False)

    def test_solver_pose_and_sensor_changes_are_separately_owned(self):
        root = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.parent))
        root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.5e8, -1.7e7, 290699.0))
        root.AddRotateZOp().Set(33.0)
        UsdGeom.Camera.Define(self.stage, self.parent + "/Sensors/TestCamera").AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
        self.assertTrue(self.report()["passed"])

    def test_internal_shift_is_rejected_even_when_vehicle_aabb_is_unchanged(self):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        box = cache.ComputeWorldBound(self.root).ComputeAlignedBox()
        outer = np.array([box.GetMin(), box.GetMax()])
        for prim in self.meshes:
            mesh_box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
            limits = np.array([mesh_box.GetMin(), mesh_box.GetMax()])
            if np.all(limits[0] > outer[0] + 0.00002) and np.all(limits[1] < outer[1] - 0.00002):
                break
        else:
            self.fail("retained source has no interior mesh for the regression fixture")
        UsdGeom.Xformable(prim).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "integrity_test").Set(Gf.Vec3d(0.01, 0, 0))
        cache.Clear()
        after = cache.ComputeWorldBound(self.root).ComputeAlignedBox()
        np.testing.assert_array_equal(outer, [after.GetMin(), after.GetMax()])
        report = self.report()
        self.assertFalse(report["passed"])
        self.assertTrue(any(row["path"] == str(prim.GetPath()) and row["field"] == "local_transform" for row in report["differences"]))

    def test_stronger_session_override_is_detected_and_preserved(self):
        mesh = self.meshes[0]
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            UsdGeom.Xformable(mesh).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "integrity_test").Set(Gf.Vec3d(0.382671, 0, 0))
        before = self.stage.GetSessionLayer().ExportToString()
        with self.assertRaises(GeometryIntegrityError) as caught:
            require_geometry_integrity(self.stage, self.parent, MANIFEST)
        self.assertFalse(caught.exception.report["passed"])
        self.assertIn(str(mesh.GetPath()), str(caught.exception))
        self.assertEqual(before, self.stage.GetSessionLayer().ExportToString())

    def test_reset_stack_is_rejected_even_with_unchanged_local_matrix(self):
        xform = UsdGeom.Xformable(self.meshes[0])
        before = np.array(xform.GetLocalTransformation())
        xform.SetResetXformStack(True)
        np.testing.assert_array_equal(before, xform.GetLocalTransformation())
        self.assertTrue(any(row["field"] == "resetXformStack" for row in self.report()["differences"]))

    def test_static_transform_time_samples_are_rejected(self):
        op = UsdGeom.Xformable(self.meshes[0]).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "integrity_test")
        op.Set(Gf.Vec3d(0))
        op.Set(Gf.Vec3d(1, 0, 0), Usd.TimeCode(1))
        self.assertTrue(any("time samples" in row.get("reason", "") for row in self.report()["differences"]))

    def test_mesh_points_and_topology_changes_are_both_reported(self):
        mesh = UsdGeom.Mesh(self.meshes[0])
        points = mesh.GetPointsAttr().Get()
        points[0] = points[0] + Gf.Vec3f(0.1, 0, 0)
        mesh.GetPointsAttr().Set(points)
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        indices[0] = (indices[0] + 1) % len(points)
        mesh.GetFaceVertexIndicesAttr().Set(indices)
        fields = {row["field"] for row in self.report()["differences"]}
        self.assertIn("points", fields)
        self.assertIn("faceVertexIndices", fields)

    def test_nonfinite_points_produce_a_json_safe_failed_report(self):
        mesh = UsdGeom.Mesh(self.meshes[0])
        points = mesh.GetPointsAttr().Get()
        points[0] = Gf.Vec3f(float("nan"), 0, 0)
        mesh.GetPointsAttr().Set(points)
        report = self.report()
        self.assertFalse(report["passed"])
        json.dumps(report, allow_nan=False)
        self.assertTrue(any(row["field"] == "points" and row.get("maximum_absolute_difference") is None for row in report["differences"]))

    def test_missing_inactive_extra_and_changed_type_are_rejected(self):
        self.meshes[0].SetActive(False)
        self.meshes[1].SetTypeName("Xform")
        UsdGeom.Mesh.Define(self.stage, str(self.root.GetPath()) + "/UnexpectedMesh")
        report = self.report()
        fields = {row["field"] for row in report["differences"]}
        self.assertFalse(report["passed"])
        self.assertTrue({"active", "type", "prim"} <= fields)

    def test_removed_vehicle_reports_missing_inventory(self):
        self.root.SetActive(False)
        report = self.report()
        self.assertFalse(report["passed"])
        self.assertLess(report["actual_prim_count"], report["expected_prim_count"])

    def test_configured_tolerance_is_recorded_and_does_not_relax_topology(self):
        mesh = UsdGeom.Mesh(self.meshes[0])
        points = mesh.GetPointsAttr().Get()
        points[0] = points[0] + Gf.Vec3f(1e-6, 0, 0)
        mesh.GetPointsAttr().Set(points)
        self.assertFalse(self.report()["passed"])
        with patch.dict(os.environ, {"OBS_VERITAS_GEOMETRY_POINT_ATOL_M": "0.00001", "OBS_VERITAS_GEOMETRY_RTOL": "0.5"}):
            report = self.report()
            self.assertTrue(report["passed"])
            self.assertEqual(report["tolerances"]["point_atol_m"], 0.00001)
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            indices[0] = (indices[0] + 1) % len(points)
            mesh.GetFaceVertexIndicesAttr().Set(indices)
            self.assertFalse(self.report()["passed"])

    def test_invalid_tolerance_is_rejected(self):
        for value in ("nan", "inf", "-1"):
            with self.subTest(value=value), patch.dict(os.environ, {"OBS_VERITAS_GEOMETRY_POINT_ATOL_M": value}):
                with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    self.report()


ARTICULATED = os.environ.get("OBS_VERITAS_ARTICULATED_TEST_MANIFEST")


@unittest.skipUnless(ARTICULATED, "OBS_VERITAS_ARTICULATED_TEST_MANIFEST names an adapter built with wing drives and lamp gimbals")
class ArticulatedIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.manifest = Path(ARTICULATED)
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(self.stage, 1000)
        UsdGeom.SetStageUpAxis(self.stage, "Z")
        self.parent = "/Inspector"
        compose_veritas(self.stage, self.parent, self.manifest)
        self.driven = [p for p in Usd.PrimRange(self.stage.GetPrimAtPath(self.parent)) if p.HasAttribute("inspector:driveOp")]
        self.settings = patch.dict(
            os.environ, {"OBS_VERITAS_GEOMETRY_MATRIX_ATOL": "0", "OBS_VERITAS_GEOMETRY_POINT_ATOL_M": "0", "OBS_VERITAS_GEOMETRY_RTOL": "0"}
        )
        self.settings.start()

    def tearDown(self):
        self.settings.stop()

    def op(self, prim, name=None):
        name = name or prim.GetAttribute("inspector:driveOp").Get()
        return next(op for op in UsdGeom.Xformable(prim).GetOrderedXformOps() if op.GetOpName() == name)

    def pose(self, prim, angle_rad):
        self.op(prim).Set(float(prim.GetAttribute("inspector:driveSign").Get()) * np.degrees(angle_rad))

    def report(self):
        return geometry_integrity(self.stage, self.parent, self.manifest)

    def test_every_drive_anywhere_in_its_travel_passes_and_is_reported(self):
        self.assertEqual(len(self.driven), 10)
        for prim in self.driven:
            lo, hi = prim.GetAttribute("inspector:driveLimitsRad").Get()
            self.pose(prim, hi)
        report = self.report()
        self.assertTrue(report["passed"], report["differences"][:4])
        self.assertEqual(len(report["articulations"]), 10)
        json.dumps(report, allow_nan=False)

    def test_a_drive_past_its_travel_is_a_difference(self):
        wing = next(p for p in self.driven if p.GetName() == "SolarWing")
        lo, hi = wing.GetAttribute("inspector:driveLimitsRad").Get()
        self.pose(wing, hi + np.radians(5.0))
        report = self.report()
        self.assertFalse(report["passed"])
        self.assertEqual([row["field"] for row in report["differences"]], [wing.GetAttribute("inspector:driveOp").Get()])

    def test_a_moved_pivot_is_a_difference_even_on_an_articulated_prim(self):
        lamp = next(p for p in self.driven if p.GetName() == "Pan")
        pivot = self.op(lamp, "xformOp:translate:pivot")
        pivot.Set(pivot.Get() + Gf.Vec3d(0.001, 0.0, 0.0))
        report = self.report()
        self.assertFalse(report["passed"])
        self.assertIn("xformOp:translate:pivot", [row["field"] for row in report["differences"]])


if __name__ == "__main__":
    unittest.main()
