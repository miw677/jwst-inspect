import copy
import os
import importlib.util
import json
from pathlib import Path
import unittest
from unittest import mock

import jsonschema

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("g2_16", ROOT / "src/validation/validate_g2_16_contract.py")
G2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G2)


def packet():
    return json.loads((ROOT / "interface/fixtures/g2_16_example_mission_packet.json").read_text())


class G216PacketTests(unittest.TestCase):
    def test_measurement_register_is_complete(self):
        register = json.loads((ROOT / "interface/measurement_register_v1.yaml").read_text())
        self.assertEqual(register["interface_status"], "approved")
        self.assertEqual(register["producer_status"], "fixture_only")
        self.assertEqual(register["receiver_status"], "pending")
        self.assertEqual(register["operational_status"], "not_ready")
        required = {"field", "type", "units", "coordinate_frame", "source", "provenance", "availability", "intended_use", "model_access"}
        self.assertTrue(register["fields"])
        for field in register["fields"]:
            self.assertEqual(required - set(field), set(), field["field"])

    def test_valid_packet(self):
        result = G2.validate_packet(packet())
        self.assertTrue(result["interface_valid"])
        self.assertFalse(result["operational_ready"])
        self.assertEqual(result["receiver_status"], "pending")

    def test_future_and_causality_rejected(self):
        for field, value in (
            ("acquisition_time", {"sec": 2, "nanosec": 0}),
            ("arrival_time", {"sec": 0, "nanosec": 0}),
            ("estimate_time", {"sec": 2, "nanosec": 0}),
        ):
            with self.subTest(field=field):
                value_packet = packet()
                value_packet["temporal"]["channels"]["camera_rgb"][field] = value
                with self.assertRaises(ValueError):
                    G2.validate_packet(value_packet)

    def test_latency_and_staleness_rejected(self):
        for field, value in (("delivery_latency_ns", 0), ("inference_latency_ns", 0), ("max_age_ns", 1)):
            with self.subTest(field=field):
                value_packet = packet()
                value_packet["temporal"]["channels"]["camera_rgb"][field] = value
                with self.assertRaises(ValueError):
                    G2.validate_packet(value_packet)

    def test_missing_observation_packet(self):
        value = packet()
        channel = value["temporal"]["channels"]["camera_rgb"]
        channel.update(availability="missing", valid=False, acquisition_time=None, arrival_time=None, estimate_time=None, delivery_latency_ns=None, inference_latency_ns=None, max_age_ns=None)
        value["camera_observation"].update(image_asset_ref=None, capture_time=None)
        value["pose_estimate"].update(position_m=None, orientation_xyzw=None, valid=False, status="not_available")
        self.assertTrue(G2.validate_packet(value)["interface_valid"])

    def test_unavailable_timing_or_payload_rejected(self):
        value = packet()
        value["temporal"]["channels"]["camera_rgb"]["availability"] = "missing"
        with self.assertRaises(ValueError):
            G2.validate_packet(value)

    def test_image_linkage_rejected(self):
        value = packet()
        value["pose_estimate"]["source_image_id"] = "other-image"
        with self.assertRaises(ValueError):
            G2.validate_packet(value)

    def test_quaternion_rejected(self):
        value = packet()
        value["pose_estimate"]["orientation_xyzw"] = [0.0, 0.0, 0.0, 2.0]
        with self.assertRaises(ValueError):
            G2.validate_packet(value)

    def test_nonfinite_estimate_values_rejected(self):
        for field in ("position_m", "orientation_xyzw", "confidence"):
            for number in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(field=field, number=number):
                    value = packet()
                    if field == "confidence":
                        value["pose_estimate"].update(confidence=number, confidence_definition="uncalibrated_model_score")
                    else:
                        value["pose_estimate"][field][0] = number
                    with self.assertRaisesRegex(ValueError, "Nonfinite"):
                        G2.validate_packet(value)

    def test_camera_binding_and_calibration_identity(self):
        reference = G2.load_json(ROOT / "interface/inspector_sensor_reference_v1.json")
        self.assertFalse(G2.validate_packet(packet())["calibration_identity_checked"])
        self.assertTrue(G2.validate_packet(packet(), sensor_reference=reference)["calibration_identity_checked"])
        for field, replacement in (("camera_id", "unknown-camera"), ("calibration_id", "unknown-calibration")):
            value = packet()
            value["camera_observation"][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                G2.validate_packet(value, sensor_reference=reference)
        value = packet()
        value["pose_estimate"]["camera_frame"] = "StarboardNavigation-optical"
        with self.assertRaisesRegex(ValueError, "camera_frame"):
            G2.validate_packet(value, sensor_reference=reference)

    def test_other_published_mount_is_selectable(self):
        reference = G2.load_json(ROOT / "interface/inspector_sensor_reference_v1.json")
        value = packet()
        value["camera_observation"]["camera_id"] = "StarboardNavigation"
        value["pose_estimate"]["camera_frame"] = "StarboardNavigation-optical"
        self.assertTrue(G2.validate_packet(value, sensor_reference=reference)["interface_valid"])

    def test_ambiguous_or_missing_mount_binding_rejected(self):
        reference = G2.load_json(ROOT / "interface/inspector_sensor_reference_v1.json")
        for kind in ("duplicate camera", "unknown mount", "duplicate mount"):
            changed = copy.deepcopy(reference)
            if kind == "duplicate camera":
                changed["camera_bindings"].append(copy.deepcopy(changed["camera_bindings"][0]))
            elif kind == "unknown mount":
                changed["camera_bindings"][0]["mount_name"] = "unknown-mount"
            else:
                changed["spec"]["camera"]["mounts"].append(copy.deepcopy(changed["spec"]["camera"]["mounts"][0]))
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                G2.validate_packet(packet(), sensor_reference=changed)

    def test_nonidentity_fixture_pose_convention(self):
        # A 90-degree reference-to-camera rotation must not be read as its inverse.
        pose = packet()["pose_estimate"]
        x, y, z, w = pose["orientation_xyzw"]
        rotation = [
            [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
            [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
            [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
        ]
        centre = pose["position_m"]
        self.assertEqual(centre, [12.0, -3.0, 4.0])
        point_in_reference = [13.0, -1.0, 7.0]
        relative = [point_in_reference[i] - centre[i] for i in range(3)]
        point_in_camera = [sum(row[i] * relative[i] for i in range(3)) for row in rotation]
        translation = [-sum(row[i] * centre[i] for i in range(3)) for row in rotation]
        for actual, expected in zip(point_in_camera, [-2.0, 1.0, 3.0]):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(translation, [-3.0, -12.0, -4.0]):
            self.assertAlmostEqual(actual, expected)

    def test_published_mount_numeric_axis_relationship(self):
        # Test the numeric relationship; the conflicting frame-graph wording still needs owner confirmation.
        reference = G2.load_json(ROOT / "interface/inspector_sensor_reference_v1.json")
        for mount in reference["spec"]["camera"]["mounts"]:
            rotation = mount["camera_to_body_rotation"]
            forward = [-row[2] for row in rotation]
            up = [row[1] for row in rotation]
            self.assertEqual(forward, mount["optical_axis_body"])
            self.assertEqual(up, mount["up_body"])
            for row in range(3):
                for column in range(3):
                    dot = sum(rotation[row][i] * rotation[column][i] for i in range(3))
                    self.assertAlmostEqual(dot, float(row == column))

    def test_uncertainty_consistency(self):
        value = packet()
        value["pose_estimate"]["uncertainty_status"] = "available"
        with self.assertRaises(ValueError):
            G2.validate_packet(value)
        value["pose_estimate"]["pose_covariance"] = [1.0 if index % 7 == 0 else 0.0 for index in range(36)]
        self.assertTrue(G2.validate_packet(value)["interface_valid"])

    def test_unbounded_age_budget_rejected(self):
        # A budget that can never expire makes the staleness check vacuous.
        value = packet()
        value["temporal"]["channels"]["camera_rgb"]["max_age_ns"] = 10 ** 18
        with self.assertRaises(jsonschema.ValidationError):
            G2.validate_packet(value)

    def test_covariance_must_be_symmetric_with_nonnegative_variance(self):
        for label, values in (
            ("negative variance", [-1.0 if index % 7 == 0 else 0.0 for index in range(36)]),
            ("asymmetric", [float(index) for index in range(36)]),
        ):
            with self.subTest(label=label):
                value = packet()
                value["pose_estimate"]["uncertainty_status"] = "available"
                value["pose_estimate"]["pose_covariance"] = values
                with self.assertRaises(ValueError):
                    G2.validate_packet(value)

    def test_declared_confidence_requires_a_value(self):
        value = packet()
        value["pose_estimate"]["confidence_definition"] = "calibrated_probability"
        value["pose_estimate"]["confidence"] = None
        with self.assertRaises(ValueError):
            G2.validate_packet(value)

    def test_quaternion_tolerance_cannot_be_loosened_by_environment(self):
        value = packet()
        value["pose_estimate"]["orientation_xyzw"] = [7.0, 3.0, 9.0, 2.0]
        with mock.patch.dict(os.environ, {"G2_16_QUAT_NORM_TOL": "1e9"}):
            with self.assertRaises(ValueError):
                G2.validate_packet(value)

    def test_covariance_semantics_for_pose_and_damage(self):
        for size in (3, 6):
            identity = [float(row == column) for row in range(size) for column in range(size)]
            G2.check_covariance(identity, size, "test")
            G2.check_covariance([1.0] * (size * size), size, "singular PSD")
            for label, replacement in (("zero", 0.0), ("negative", -1.0), ("nan", float("nan")), ("infinity", float("inf"))):
                values = identity.copy()
                values[0] = replacement
                with self.subTest(size=size, label=label):
                    with self.assertRaises(ValueError):
                        G2.check_covariance(values, size, label)
            indefinite = identity.copy()
            indefinite[1] = indefinite[size] = 2.0
            with self.assertRaisesRegex(ValueError, "positive semidefinite"):
                G2.check_covariance(indefinite, size, "indefinite")
            # Pairwise correlations alone cannot detect this indefinite matrix.
            indefinite = [1.0 if row == column else -0.9 for row in range(size) for column in range(size)]
            with self.assertRaisesRegex(ValueError, "positive semidefinite"):
                G2.check_covariance(indefinite, size, "jointly indefinite")

    def test_tolerance_configuration(self):
        for name in ("G2_16_QUAT_NORM_TOL", "G2_16_COV_TOL"):
            for value in ("nan", "inf", "-1"):
                with self.subTest(name=name, value=value), mock.patch.dict(os.environ, {name: value}):
                    with self.assertRaises(ValueError):
                        G2.bounded_tolerance(name, 1e-9)
        value = packet()
        value["pose_estimate"]["orientation_xyzw"][-1] += 1e-10
        with mock.patch.dict(os.environ, {"G2_16_QUAT_NORM_TOL": "0"}):
            with self.assertRaises(ValueError):
                G2.validate_packet(value)

    def test_receiver_age_limit_cannot_be_overridden_by_packet(self):
        value = packet()
        with mock.patch.dict(os.environ, {"G2_16_RECEIVER_MAX_AGE_NS": "30000000"}):
            self.assertTrue(G2.validate_packet(value)["interface_valid"])
        value["temporal"]["channels"]["camera_rgb"]["max_age_ns"] = 60000000000
        with mock.patch.dict(os.environ, {"G2_16_RECEIVER_MAX_AGE_NS": "29999999"}):
            with self.assertRaisesRegex(ValueError, "stale"):
                G2.validate_packet(value)
        for limit in ("-1", "60000000001", "nan"):
            with mock.patch.dict(os.environ, {"G2_16_RECEIVER_MAX_AGE_NS": limit}):
                with self.assertRaises(ValueError):
                    G2.validate_packet(value)

    def test_damage_bbox_degenerate_and_nonfinite(self):
        for box in ([1, 2, 1, 4], [1, 2, 3, 2], [1, 2, float("inf"), 4], [float("nan"), 2, 3, 4]):
            value = packet()
            damage = self.damage()
            damage["bbox_xyxy_px"] = box
            value["damage_estimates"] = [damage]
            with self.assertRaises(ValueError):
                G2.validate_packet(value)

    def test_optional_2d_damage(self):
        value = packet()
        value["damage_estimates"] = [{
            "detection_id": "damage-1",
            "source_image_id": value["camera_observation"]["image_id"],
            "damage_type": "taxonomy-entry-under-review",
            "taxonomy_version": "review-fixture",
            "bbox_xyxy_px": [1.0, 2.0, 3.0, 4.0],
            "confidence": 0.5,
            "location_3d_status": "not_available",
            "location_3d_m": None,
            "location_frame": None,
            "location_covariance": None,
            "affected_area_m2": None,
        }]
        self.assertTrue(G2.validate_packet(value)["interface_valid"])

    def test_fabricated_3d_damage_rejected(self):
        value = packet()
        value["damage_estimates"] = [{
            "detection_id": "damage-1",
            "source_image_id": value["camera_observation"]["image_id"],
            "damage_type": "taxonomy-entry-under-review",
            "taxonomy_version": "review-fixture",
            "bbox_xyxy_px": [1.0, 2.0, 3.0, 4.0],
            "confidence": 0.5,
            "location_3d_status": "not_available",
            "location_3d_m": [0.0, 0.0, 0.0],
            "location_frame": None,
            "location_covariance": None,
            "affected_area_m2": None,
        }]
        with self.assertRaises(ValueError):
            G2.validate_packet(value)

    def test_forbidden_truth_rejected(self):
        for key in G2.forbidden_keys():
            with self.subTest(key=key):
                value = packet()
                value["pose_estimate"][key] = [0.0]
                with self.assertRaises((ValueError, jsonschema.ValidationError)):
                    G2.validate_packet(value)

    def test_fault_state_consistency(self):
        value = packet()
        value["temporal"].update(fault_status="none_known", fault_event_ids=[])
        self.assertTrue(G2.validate_packet(value)["interface_valid"])
        value["temporal"].update(fault_status="events_known", fault_event_ids=[])
        with self.assertRaises(ValueError):
            G2.validate_packet(value)

    def unavailable_packet(self, availability):
        value = packet()
        value["temporal"]["channels"]["camera_rgb"].update(
            availability=availability, valid=False, acquisition_time=None,
            arrival_time=None, estimate_time=None, delivery_latency_ns=None,
            inference_latency_ns=None, max_age_ns=None)
        value["camera_observation"].update(image_asset_ref=None, capture_time=None)
        return value

    def damage(self):
        return {
            "detection_id": "damage-1",
            "source_image_id": packet()["camera_observation"]["image_id"],
            "damage_type": "taxonomy-entry-under-review",
            "taxonomy_version": "review-fixture",
            "bbox_xyxy_px": [1.0, 2.0, 3.0, 4.0],
            "confidence": 0.5,
            "location_3d_status": "not_available",
            "location_3d_m": None,
            "location_frame": None,
            "location_covariance": None,
            "affected_area_m2": None,
        }

    def test_usable_pose_requires_available_source(self):
        for availability in ("missing", "invalid", "stale", "not_emitted"):
            for status in ("valid", "low_confidence"):
                with self.subTest(availability=availability, status=status):
                    value = self.unavailable_packet(availability)
                    value["pose_estimate"]["status"] = status
                    with self.assertRaisesRegex(ValueError, "available source"):
                        G2.validate_packet(value)

    def test_damage_requires_available_source(self):
        for availability in ("missing", "invalid", "stale", "not_emitted"):
            with self.subTest(availability=availability):
                value = self.unavailable_packet(availability)
                value["pose_estimate"].update(
                    position_m=None, orientation_xyzw=None, valid=False, status="not_available")
                value["damage_estimates"] = [self.damage()]
                with self.assertRaisesRegex(ValueError, "available source"):
                    G2.validate_packet(value)

    def test_unknown_3d_location_cannot_claim_metric_area(self):
        for status in ("not_available", "invalid"):
            for area in (0.0, 12.5):
                with self.subTest(status=status, area=area):
                    value = packet()
                    damage = self.damage()
                    damage.update(location_3d_status=status, affected_area_m2=area)
                    value["damage_estimates"] = [damage]
                    with self.assertRaisesRegex(ValueError, "physical affected area"):
                        G2.validate_packet(value)

    def test_available_damage_requires_nonblank_frame(self):
        value = packet()
        damage = self.damage()
        damage.update(location_3d_status="available", location_3d_m=[1.0, 2.0, 3.0],
                      location_frame="jwst_body",
                      location_covariance=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                      affected_area_m2=0.25)
        value["damage_estimates"] = [damage]
        self.assertTrue(G2.validate_packet(value)["interface_valid"])
        for frame in ("", "   ", "\t\n"):
            with self.subTest(frame=frame):
                damage["location_frame"] = frame
                with self.assertRaisesRegex(ValueError, "nonblank"):
                    G2.validate_packet(value)

    def test_damage_bbox_corner_order(self):
        for box in ([100, 100, 10, 10], [3, 2, 1, 4], [1, 4, 3, 2]):
            with self.subTest(box=box):
                value = packet()
                damage = self.damage()
                damage["bbox_xyxy_px"] = box
                value["damage_estimates"] = [damage]
                with self.assertRaisesRegex(ValueError, "ordered xyxy"):
                    G2.validate_packet(value)


class G216SequenceTests(unittest.TestCase):
    def sequence(self):
        first = packet()
        second = copy.deepcopy(first)
        second["temporal"]["step_index"] = 1
        second["camera_observation"]["image_id"] = "episode-0001/PortNavigation/000001"
        second["pose_estimate"]["source_image_id"] = second["camera_observation"]["image_id"]
        second["pose_estimate"]["estimate_id"] = "pose-000001"
        for key in ("decision_time",):
            second["temporal"][key]["nanosec"] += 100_000_000
        for key in ("acquisition_time", "arrival_time", "estimate_time"):
            second["temporal"]["channels"]["camera_rgb"][key]["nanosec"] += 100_000_000
        second["camera_observation"]["capture_time"]["nanosec"] += 100_000_000
        return [first, second]

    def test_single_packet_is_not_ordering_evidence(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            G2.validate_sequence([packet()])

    def test_valid_sequence(self):
        self.assertEqual(G2.validate_sequence(self.sequence())["packets"], 2)

    def test_sequence_with_pinned_calibration(self):
        reference = G2.load_json(ROOT / "interface/inspector_sensor_reference_v1.json")
        self.assertTrue(G2.validate_sequence(self.sequence(), sensor_reference=reference)["calibration_identity_checked"])

    def test_fresh_estimate_can_be_reused_without_changing_event_times(self):
        first = packet()
        reused = copy.deepcopy(first)
        reused["temporal"]["step_index"] = 1
        reused["temporal"]["decision_time"]["nanosec"] = 40_000_000
        self.assertEqual(G2.validate_sequence([first, reused])["packets"], 2)
        reused["temporal"]["decision_time"]["nanosec"] = 60_000_000
        with self.assertRaisesRegex(ValueError, "stale"):
            G2.validate_sequence([first, reused])

    def test_repeated_image_cannot_refresh_capture_or_replace_asset(self):
        value = self.sequence()
        value[1]["camera_observation"]["image_id"] = value[0]["camera_observation"]["image_id"]
        value[1]["pose_estimate"]["source_image_id"] = value[0]["camera_observation"]["image_id"]
        with self.assertRaisesRegex(ValueError, "Repeated image_id"):
            G2.validate_sequence(value)
        reused = copy.deepcopy(value[0])
        reused["temporal"]["step_index"] = 1
        reused["temporal"]["decision_time"]["nanosec"] = 40_000_000
        reused["camera_observation"]["image_asset_ref"] = "different-image.png"
        with self.assertRaisesRegex(ValueError, "Repeated image_id"):
            G2.validate_sequence([value[0], reused])

    def test_repeated_estimate_cannot_change_pose_or_completion_time(self):
        for field in ("position_m", "estimate_time"):
            first = packet()
            reused = copy.deepcopy(first)
            reused["temporal"]["step_index"] = 1
            reused["temporal"]["decision_time"]["nanosec"] = 40_000_000
            if field == "position_m":
                reused["pose_estimate"][field][0] += 1
            else:
                channel = reused["temporal"]["channels"]["camera_rgb"]
                channel["estimate_time"]["nanosec"] += 1_000_000
                channel["inference_latency_ns"] += 1_000_000
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Repeated estimate_id"):
                G2.validate_sequence([first, reused])

    def test_stream_configuration_cannot_change_mid_sequence(self):
        for section, field in (("camera_observation", "camera_id"), ("camera_observation", "calibration_id"),
                               ("pose_estimate", "camera_frame"), ("pose_estimate", "model_id"),
                               ("pose_estimate", "model_revision")):
            value = self.sequence()
            value[1][section][field] = "different"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "must remain stable"):
                G2.validate_sequence(value)

    def test_missing_decision_and_recovery_preserve_sequence(self):
        first, third = self.sequence()
        missing = copy.deepcopy(first)
        missing["temporal"]["step_index"] = 1
        missing["temporal"]["decision_time"]["nanosec"] = 80_000_000
        missing["temporal"]["channels"]["camera_rgb"].update(
            availability="missing", valid=False, acquisition_time=None, arrival_time=None,
            estimate_time=None, delivery_latency_ns=None, inference_latency_ns=None, max_age_ns=None)
        missing["camera_observation"].update(image_asset_ref=None, capture_time=None)
        missing["pose_estimate"].update(position_m=None, orientation_xyzw=None, valid=False, status="not_available")
        third["temporal"]["step_index"] = 2
        self.assertEqual(G2.validate_sequence([first, missing, third])["packets"], 3)

    def test_duplicate_step_rejected(self):
        value = self.sequence()
        value[1]["temporal"]["step_index"] = 0
        with self.assertRaises(ValueError):
            G2.validate_sequence(value)

    def test_clock_reset_rejected(self):
        value = self.sequence()
        value[1]["temporal"]["clock"]["reset_id"] = "reset-2"
        with self.assertRaises(ValueError):
            G2.validate_sequence(value)

    def test_acquisition_regression_after_missing(self):
        value = self.sequence()
        missing = copy.deepcopy(value[1])
        missing["temporal"]["step_index"] = 1
        missing["temporal"]["decision_time"]["nanosec"] = 80_000_000
        channel = missing["temporal"]["channels"]["camera_rgb"]
        channel.update(availability="missing", valid=False, acquisition_time=None, arrival_time=None, estimate_time=None, delivery_latency_ns=None, inference_latency_ns=None, max_age_ns=None)
        missing["camera_observation"].update(image_asset_ref=None, capture_time=None)
        missing["pose_estimate"].update(position_m=None, orientation_xyzw=None, valid=False, status="not_available")
        third = copy.deepcopy(value[1])
        third["temporal"]["step_index"] = 2
        third["temporal"]["decision_time"] = {"sec": 1, "nanosec": 130_000_000}
        third_channel = third["temporal"]["channels"]["camera_rgb"]
        third_channel["acquisition_time"] = {"sec": 0, "nanosec": 900_000_000}
        third_channel["arrival_time"] = {"sec": 0, "nanosec": 920_000_000}
        third_channel["estimate_time"] = {"sec": 0, "nanosec": 925_000_000}
        third_channel["max_age_ns"] = 500_000_000
        third["camera_observation"]["capture_time"] = third_channel["acquisition_time"]
        with self.assertRaisesRegex(ValueError, "acquisition time regressed"):
            G2.validate_sequence([value[0], missing, third])


if __name__ == "__main__":
    unittest.main()
