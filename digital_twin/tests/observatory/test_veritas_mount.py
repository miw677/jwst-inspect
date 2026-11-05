"""Check source-bound accommodation and analytic mass geometry without accepting hardware."""

import copy  # noqa: F401  names reached through exec namespaces built from globals()
import json  # noqa: F401  names reached through exec namespaces built from globals()
import os
import tempfile  # noqa: F401  names reached through exec namespaces built from globals()
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pxr import Gf, Usd, UsdGeom

from observatory.common import sha256
from observatory.veritas_asset import mesh_world_bounds
from observatory.veritas_transfer import TransferCandidate, segment_box_entry


class MountGeometryTests(unittest.TestCase):
    def test_mesh_bounds_use_transformed_points_instead_of_stale_extent(self):
        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        points = [(-2.0, -1.0, 0.0), (2.0, -1.0, 0.0), (0.0, 3.0, 0.0)]
        mesh.CreatePointsAttr(points)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateExtentAttr([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
        mesh.AddTranslateOp().Set((3.0, 4.0, 5.0))
        mesh.AddRotateZOp().Set(90.0)
        transforms = UsdGeom.XformCache()
        matrix = transforms.GetLocalToWorldTransform(mesh.GetPrim())
        expected = np.asarray([matrix.Transform(Gf.Vec3d(*p)) for p in points])
        bounds = mesh_world_bounds(mesh.GetPrim(), transforms)
        np.testing.assert_allclose(bounds, [expected.min(axis=0), expected.max(axis=0)], atol=1e-14, rtol=0)
        mesh.CreateSubdivisionSchemeAttr("catmullClark")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            mesh_world_bounds(mesh.GetPrim(), UsdGeom.XformCache())

    def test_finite_ray_closed_box_parallel_and_reverse(self):
        box = np.asarray([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
        self.assertEqual(segment_box_entry(np.array([0.0, -2.0, 0.0]), np.array([0.0, 1.0, 0.0]), 2.0, box), 1.0)
        self.assertIsNone(segment_box_entry(np.array([2.0, -2.0, 0.0]), np.array([0.0, 1.0, 0.0]), 5.0, box))
        self.assertIsNone(segment_box_entry(np.array([0.0, -2.0, 0.0]), np.array([0.0, -1.0, 0.0]), 5.0, box))
        self.assertIsNone(segment_box_entry(np.array([0.0, -2.0, 0.0]), np.array([0.0, 1.0, 0.0]), 0.5, box))
        self.assertEqual(segment_box_entry(np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 1.0, box), 0.0)


class RetainedMountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(not os.environ.get(key) for key in ("OBS_TEST_VERITAS_ENGINEERING", "OBS_TEST_MICRO_PDF", "OBS_TEST_VERITAS_ADAPTER")):
            raise unittest.SkipTest("retained manufacturer, engineering and adapter fixtures required")
        cls.candidate = TransferCandidate(
            Path(__file__).resolve().parents[2] / "config/observatory/veritas_transfer_candidate.json",
            os.environ["OBS_TEST_VERITAS_ENGINEERING"],
            os.environ["OBS_TEST_MICRO_PDF"],
        )
        cls.adapter = Path(os.environ["OBS_TEST_VERITAS_ADAPTER"])
        cls.inventory = cls.candidate.geometry_inventory(cls.adapter)

    def request(self):
        rear = self.inventory["bounds_body_m"][0][1]
        height = self.candidate.spec["module"]["outside_dimensions_m"][2]
        return {
            "schema": "observatory-transfer-mount-request-v1",
            "qualification": "source geometry with explicit engineering surrogate; component test only",
            "adapter_manifest": {"path": str(self.adapter), "sha256": sha256(self.adapter)},
            "module_center_body_m": [0.0, rear - 0.01 - height / 2, 0.0],
            "module_to_body_rotation": [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            "exhaust_axis_module": [0.0, 0.0, 1.0],
            "exhaust_origin_module_m": [0.0, 0.0, height / 2],
            "axis_basis": "assume package height follows emitter normal; no manufacturer mechanical drawing",
            "mass_distribution_basis": "uniform dry and propellant distribution over package envelope as separate mass surrogates; not manufacturer tensors",
            "additional_dry_components": [
                {
                    "name": role,
                    "role": role,
                    "mass_kg": mass,
                    "center_body_m": [0.0, location, 0.0],
                    "dimensions_m": dimensions,
                    "basis": "explicit analytic added-mass assumption; no structural or packing qualification",
                }
                for role, mass, location, dimensions in [
                    ("mount", 0.25, rear - 0.005, [0.14, 0.02, 0.12]),
                    ("harness", 0.05, 0.0, [0.1, 0.1, 0.1]),
                    ("eps_thermal", 0.2, 0.0, [0.1, 0.1, 0.1]),
                ]
            ],
            "resource_states": [
                {"label": "wet", "main_propellant_kg": 1.25, "proximity_nitrogen_kg": 2.0},
                {"label": "empty_mass_envelope", "main_propellant_kg": 0.0, "proximity_nitrogen_kg": 0.0},
            ],
            "minimum_geometry_clearance_m": 0.005,
            "exhaust_test_length_m": 10.0,
        }

    def test_source_inventory_and_rear_package_preserve_geometry(self):
        pins = {row["path"]: row["sha256"] for row in self.inventory["sources"]}
        result = self.candidate.audit_mount(self.request())
        self.assertTrue(result["geometry_screen_passed"])
        self.assertEqual(len(result["geometry_checks"]), len(self.inventory["geometry"]))
        self.assertTrue(all(row["exhaust_axis_entry_m"] is None for row in result["geometry_checks"]))
        self.assertTrue(all(sha256(path) == expected for path, expected in pins.items()))
        self.assertFalse(result["integration_accepted"])
        self.assertIsNone(result["mission_feasible"])
        self.assertTrue(all(value is False for value in result["integration_gates"].values()))
        np.testing.assert_array_equal(result["thrust_axis_body"], [0.0, 1.0, 0.0])
        np.testing.assert_array_equal(result["exhaust_axis_body"], [0.0, -1.0, 0.0])
        self.assertLess(result["combined_envelope_body_m"][0][1], self.inventory["bounds_body_m"][0][1])

    def test_mass_com_inertia_and_propellant_change(self):
        request = self.request()
        result = self.candidate.audit_mount(request)
        wet, empty = result["resource_states"]
        base = self.candidate.engineering
        self.assertAlmostEqual(wet["mass_properties"]["mass_kg"], base["initial_wet"]["mass_kg"] + 3.85 + 0.5)
        self.assertAlmostEqual(wet["mass_properties"]["mass_kg"] - empty["mass_properties"]["mass_kg"], 3.25)
        masses = [base["initial_wet"]["mass_kg"], 3.85, *[row["mass_kg"] for row in request["additional_dry_components"]]]
        centers = [
            base["initial_wet"]["center_of_mass_body_m"],
            request["module_center_body_m"],
            *[row["center_body_m"] for row in request["additional_dry_components"]],
        ]
        expected = np.average(np.asarray(centers), axis=0, weights=masses)
        np.testing.assert_allclose(wet["mass_properties"]["center_of_mass_body_m"], expected, atol=1e-15, rtol=0)
        for state in result["resource_states"]:
            tensor = np.asarray(state["mass_properties"]["inertia_com_body_kg_m2"])
            self.assertGreater(np.linalg.eigvalsh(tensor).min(), 0.0)
            np.testing.assert_allclose(tensor, tensor.T, atol=1e-14, rtol=0)
            np.testing.assert_allclose(state["torque_body_nm"], 0.0, atol=1e-18, rtol=0)

    def test_offset_thrust_and_rotated_tensor_match_independent_balance(self):
        request = self.request()
        request["module_center_body_m"][0] = 0.1
        result = self.candidate.audit_mount(request)
        state = result["resource_states"][0]
        com = np.asarray(state["mass_properties"]["center_of_mass_body_m"])
        expected_z = (0.1 - com[0]) * self.candidate.spec["nominal"]["thrust_n"]
        self.assertAlmostEqual(state["torque_body_nm"][2], expected_z)
        tensor = np.asarray(state["mass_properties"]["inertia_com_body_kg_m2"])
        alpha = np.asarray(state["uncontrolled_angular_acceleration_body_rad_s2"])
        np.testing.assert_allclose(tensor @ alpha, state["torque_body_nm"], atol=1e-18, rtol=0)
        module = next(row for row in state["mass_properties"]["components"] if row["name"] == "transfer_module_dry")
        sides = np.asarray(self.candidate.spec["module"]["outside_dimensions_m"])
        expected = 2.6 / 12 * np.array([sides[1] ** 2 + sides[2] ** 2, sides[0] ** 2 + sides[1] ** 2, sides[0] ** 2 + sides[2] ** 2])
        np.testing.assert_allclose(np.diag(module["inertia_com_kg_m2"]), expected, atol=1e-16, rtol=0)

    def test_overlap_and_exhaust_toward_vehicle_fail_geometry_gate(self):
        request = self.request()
        request["module_center_body_m"] = [0.0, 0.0, 0.0]
        self.assertFalse(self.candidate.audit_mount(request)["geometry_screen_passed"])
        request = self.request()
        request["exhaust_axis_module"] = [0.0, 0.0, -1.0]
        request["exhaust_origin_module_m"][2] *= -1
        result = self.candidate.audit_mount(request)
        self.assertFalse(result["geometry_screen_passed"])
        self.assertTrue(any(row["exhaust_axis_entry_m"] is not None for row in result["geometry_checks"]))

    def test_capacities_rotations_and_required_added_masses(self):
        for key, value in [("main_propellant_kg", 1.26), ("proximity_nitrogen_kg", 2.01), ("main_propellant_kg", -1.0), ("main_propellant_kg", float("nan"))]:
            request = self.request()
            request["resource_states"][0][key] = value
            with self.assertRaises(ValueError):
                self.candidate.audit_mount(request)
        request = self.request()
        request["module_to_body_rotation"][0][0] = -1.0
        with self.assertRaisesRegex(ValueError, "proper orthonormal"):
            self.candidate.audit_mount(request)
        request = self.request()
        request["additional_dry_components"].pop()
        with self.assertRaisesRegex(ValueError, "separate explicit"):
            self.candidate.audit_mount(request)
        request = self.request()
        request["additional_dry_components"][0]["mass_kg"] = 0.0
        with self.assertRaises(ValueError):
            self.candidate.audit_mount(request)
        with patch.dict(os.environ, {"OBS_VERITAS_MOUNT_MASS_ATOL_KG": "inf"}):
            with self.assertRaisesRegex(ValueError, "tolerances"):
                self.candidate.audit_mount(self.request())

    def test_adapter_reference_and_effective_candidate_drift_rejected(self):
        request = self.request()
        request["adapter_manifest"]["sha256"] = "changed"
        with self.assertRaises(ValueError):
            self.candidate.audit_mount(request)
        original = self.candidate.base_dry
        try:
            self.candidate.base_dry += 1.0
            with self.assertRaisesRegex(ValueError, "derived mass"):
                self.candidate.audit_mount(self.request())
        finally:
            self.candidate.base_dry = original


if __name__ == "__main__":
    unittest.main()
