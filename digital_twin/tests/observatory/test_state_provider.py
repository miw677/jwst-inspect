"""Exercise solver ownership, rotating-frame state and the policy truth boundary."""

import copy
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import unittest
from datetime import datetime, timedelta
from pathlib import Path  # noqa: F401  names reached through exec namespaces built from globals()

import numpy as np

from observatory.state_provider import StateBoundary, packet_from_snapshot, policy_observations


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.epoch = datetime(2000, 1, 1, 12)
        self.convert = lambda utc: (datetime.fromisoformat(utc) - self.epoch).total_seconds()
        self.names = ["Sun", "Earth", "Moon", "Target"]
        self.boundary = StateBoundary(self.names, self.convert)
        self.lease = self.boundary.claim("analytic-fixture", "v1", "fixture-session", self.names)
        self.snapshot = {
            "et": 0.0,
            "clock": {"utc": self.epoch.isoformat()},
            "branch": "fixture",
            "mode": "dynamics",
            "states": np.array([[0, 0, 0, 0, 0, 0], [100, 0, 0, 0, 10, 0], [101, 0, 0, 0, 11, 0], [105, 0, 0, 0, 10.5, 0]], dtype=np.float64),
            "active": np.ones(4, dtype=bool),
            "orientations": {name: np.eye(3) for name in self.names},
            "frame_kinematics": {"sun_earth_rotating": {"angular_velocity_inertial_rad_s": [0, 0, 0.1]}},
        }
        self.packet = packet_from_snapshot(self.snapshot, self.names, self.lease, 0, {"source": "analytic circular-frame fixture; not mission data"})

    def test_duplicate_solver_owner_fails_without_partial_assignment(self):
        with self.assertRaisesRegex(RuntimeError, "already have a solver owner"):
            self.boundary.claim("second", "v1", "other", ["Target", "Earth"])
        self.assertEqual(len(self.boundary.leases), 1)
        self.assertEqual(self.boundary.ownership()["Target"]["provider"], self.lease.identity())

    def test_external_handoff_revokes_old_publication_and_queries(self):
        self.boundary.publish(self.lease, self.packet)
        self.boundary.release(self.lease)
        with self.assertRaisesRegex(RuntimeError, "stale or released"):
            self.boundary.publish(self.lease, self.packet)
        with self.assertRaisesRegex(ValueError, "no current provider"):
            self.boundary.query("Target")
        external = self.boundary.claim("external", "v1", "consumer-session", self.names)
        packet = packet_from_snapshot(self.snapshot, self.names, external, 0, {"source": "analytic consumer fixture"})
        self.boundary.publish(external, packet)
        self.assertEqual(self.boundary.query("Target")["provider"]["id"], "external")

    def test_rotating_query_includes_frame_rate_and_labels_truth(self):
        self.boundary.publish(self.lease, self.packet)
        result = self.boundary.query("Target", "sun_earth_rotating")
        np.testing.assert_allclose(result["position_m"], [5, 0, 0], atol=0)
        np.testing.assert_allclose(result["velocity_m_s"], [0, 0, 0], atol=1e-15)
        np.testing.assert_allclose(self.boundary.query("Target", "earth")["velocity_m_s"], [0, 0.5, 0], atol=0)
        self.assertEqual(result["classification"], "truth_label")
        self.assertFalse(result["angular_velocity_valid"])
        self.assertIsNone(result["angular_velocity_frame_rad_s"])

    def test_barycentric_si_values_preserve_small_motion_at_astronomical_distance(self):
        offset = np.array([1e12, -3e12, 5e12])
        self.snapshot["states"][:, :3] += offset
        packet = packet_from_snapshot(self.snapshot, self.names, self.lease, 0, {"source": "translated analytic fixture"})
        self.boundary.publish(self.lease, packet)
        np.testing.assert_array_equal(self.boundary.query("Target", "earth")["position_m"], [5, 0, 0])

    def test_wrong_units_frame_time_rotation_and_nonfinite_state_are_refused(self):
        mutations = [
            lambda p: p["units"].update(position="km"),
            lambda p: p["frame"].update(axes="J2000"),
            lambda p: p["epoch"].update(time_scale="UTC"),
            lambda p: p["epoch"].update(tdb_et_s=100),
            lambda p: p["bodies"]["Target"].update(position_m=[np.nan, 0, 0]),
            lambda p: p["bodies"]["Target"].update(body_to_inertial=np.diag([-1, 1, 1]).tolist()),
        ]
        for mutation in mutations:
            packet = copy.deepcopy(self.packet)
            mutation(packet)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.boundary.publish(self.lease, packet)
        self.assertFalse(self.boundary.latest)

    def test_unavailable_body_has_no_invented_state(self):
        self.snapshot["active"][-1] = False
        packet = packet_from_snapshot(self.snapshot, self.names, self.lease, 0, {"source": "uncovered-epoch fixture"})
        self.boundary.publish(self.lease, packet)
        with self.assertRaisesRegex(ValueError, "no valid state"):
            self.boundary.query("Target")
        packet["sequence"] = 1
        packet["bodies"]["Target"]["position_m"] = [0, 0, 0]
        with self.assertRaisesRegex(ValueError, "must not invent"):
            self.boundary.publish(self.lease, packet)

    def test_queries_cannot_mix_asynchronous_provider_epochs(self):
        self.boundary.release(self.lease)
        a = self.boundary.claim("world", "v1", "world-session", self.names[:-1])
        b = self.boundary.claim("external", "v1", "external-session", ["Target"])
        self.boundary.publish(a, packet_from_snapshot(self.snapshot, self.names, a, 0, {"source": "world fixture"}))
        self.snapshot["et"] = 1
        self.snapshot["clock"]["utc"] = (self.epoch + timedelta(seconds=1)).isoformat()
        self.boundary.publish(b, packet_from_snapshot(self.snapshot, self.names, b, 0, {"source": "consumer fixture"}))
        with self.assertRaisesRegex(ValueError, "asynchronous"):
            self.boundary.query("Target", "earth")

    def test_snapshot_is_copied_and_repeated_sequence_cannot_replay(self):
        self.boundary.publish(self.lease, self.packet)
        self.packet["bodies"]["Target"]["position_m"][0] = 1
        self.assertEqual(self.boundary.query("Target")["position_m"][0], 105)
        with self.assertRaisesRegex(ValueError, "sequence must advance"):
            self.boundary.publish(self.lease, self.packet)
        result = self.boundary.query("Target")
        result["position_m"][0] = 2
        self.assertEqual(self.boundary.query("Target")["position_m"][0], 105)

    def test_reverse_navigation_requires_recorded_state_or_new_branch(self):
        self.boundary.publish(self.lease, self.packet)
        packet = copy.deepcopy(self.packet)
        packet["sequence"] = 1
        packet["epoch"]["tdb_et_s"] = -1
        packet["epoch"]["utc"] = (self.epoch - timedelta(seconds=1)).isoformat()
        with self.assertRaisesRegex(ValueError, "reverse navigation"):
            self.boundary.publish(self.lease, packet)
        packet["state_kind"] = "recorded"
        self.boundary.publish(self.lease, packet)
        self.assertEqual(self.boundary.query("Target")["state_kind"], "recorded")


class ObservationFirewallTests(unittest.TestCase):
    def setUp(self):
        self.channel = {
            "episode_id": "episode",
            "target_id": "Target",
            "sensor_id": "range-sensor",
            "t_acquired_s": 1.0,
            "t_received_s": 2.0,
            "frame_id": "sensor",
            "units": "m",
            "validity": True,
            "sensor_config_sha256": "a" * 64,
            "classification": "measurement",
            "value": 5.0,
        }
        self.allowlist = {"range": {key: self.channel[key] for key in ("classification", "units", "frame_id", "sensor_config_sha256")}}
        self.allowlist["range"]["shape"] = []

    def test_deleting_or_perturbing_truth_cannot_change_policy_input_or_action(self):
        truth = {"classification": "truth_label", "exact_pose": [105, 0, 0], "fault": "none"}
        channels = {"range": self.channel, "truth": truth}
        before = policy_observations(channels, self.allowlist, 3)
        truth.update(exact_pose=[1e12, 5, 6], fault="injected")
        after = policy_observations(channels, self.allowlist, 3)
        del channels["truth"]
        deleted = policy_observations(channels, self.allowlist, 3)
        self.assertEqual(before, after)
        self.assertEqual(before, deleted)
        actor = lambda observations: 1.0 if observations["range"]["value"] > 4.0 else -1.0
        self.assertEqual(actor(before), actor(after))
        self.assertEqual(actor(before), actor(deleted))

    def test_truth_cannot_be_allowlisted_or_disguised_inside_channel_value(self):
        self.allowlist["range"]["classification"] = "truth_label"
        with self.assertRaisesRegex(ValueError, "cannot expose truth"):
            policy_observations({"range": self.channel}, self.allowlist, 3)
        self.allowlist["range"]["classification"] = "measurement"
        self.channel["value"] = {"reading": 5, "truth": 105}
        with self.assertRaises((ValueError, TypeError)):
            policy_observations({"range": self.channel}, self.allowlist, 3)

    def test_future_delivery_and_changed_sensor_identity_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unavailable at the action"):
            policy_observations({"range": self.channel}, self.allowlist, 1)
        self.channel["sensor_config_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "sensor_config_sha256"):
            policy_observations({"range": self.channel}, self.allowlist, 3)

    def test_invalid_measurement_is_explicitly_masked(self):
        self.channel.update(validity=False, value=999.0)
        output = policy_observations({"range": self.channel}, self.allowlist, 3)
        self.assertIsNone(output["range"]["value"])
        self.assertFalse(output["range"]["validity"])


if __name__ == "__main__":
    unittest.main()
