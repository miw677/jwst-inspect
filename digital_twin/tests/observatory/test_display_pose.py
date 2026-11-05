"""Check presentation interpolation against exact polynomial motion and rotations."""

import copy
import unittest

import numpy as np

from observatory.display_pose import DisplayPoseBuffer, PacketInterval, PoseInterval, pose_packet, pose_snapshot
from observatory.orbit_context import accepted_inspector_position


def state_at(seconds, branch="accepted-trajectory"):
    angle = seconds * np.pi / 6
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    return {
        "et": 1000.0 + seconds,
        "branch": branch,
        "mode": "dynamics",
        "states": np.array([[1e11 + seconds**3, 0, 0, 3 * seconds**2, 0, 0]], dtype=float),
        "orientations": {"tracked_body": rotation},
        "active": np.array([True]),
        "force_budget": {"authoritative_sample": seconds},
        "clock": {"authoritative_sample": seconds},
    }


def packet_at(seconds, branch="accepted-trajectory"):
    return {
        "name": "tracked_inspector",
        "et": 1000.0 + seconds,
        "branch": "encounter-trajectory",
        "environment_branch": branch,
        "body_state": [1e11 + 2 * seconds, 0, 0, 2, 0, 0],
        "com_state": [1e11 + 2 * seconds + 1, 0, 0, 2, 0, 0],
        "body_to_inertial": state_at(seconds)["orientations"]["tracked_body"],
        "safety": {"authoritative_sample": seconds},
        "resources": {"authoritative_sample": seconds},
        "solver_owner": "physical_solver",
    }


class DisplayPoseTests(unittest.TestCase):
    def populated(self, with_packet=False):
        buffer = DisplayPoseBuffer(quantile=1, headroom=1, clock="arrival")
        for seconds in range(3):
            buffer.push(state_at(seconds), packet_at(seconds) if with_packet else None, now=seconds)
        return buffer

    def test_hermite_matches_cubic_position_and_velocity_at_astronomical_origin(self):
        display = self.populated().sample(now=2.5)
        expected = state_at(1.5)
        np.testing.assert_allclose(display.snapshot["states"], expected["states"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(display.snapshot["orientations"]["tracked_body"], expected["orientations"]["tracked_body"], atol=1e-13)
        self.assertEqual(display.snapshot["et"], expected["et"])
        self.assertEqual(display.metadata["buffer_delay_s"], 1)
        self.assertEqual(display.metadata["epoch_age_s"], 0.5)
        self.assertEqual(display.metadata["display_age_s"], 1)
        self.assertFalse(display.metadata["underrun"])

    def test_packet_has_only_interpolated_display_pose_without_authoritative_claims(self):
        display = self.populated(with_packet=True).sample(now=2.5)
        expected = packet_at(1.5)
        for key in ("body_state", "com_state", "body_to_inertial"):
            np.testing.assert_allclose(display.packet[key], expected[key], rtol=0, atol=1e-13)
        self.assertTrue(display.packet["presentation_only"])
        self.assertTrue(display.snapshot["presentation_only"])
        self.assertFalse({"safety", "resources", "solver_owner", "evidence"} & set(display.packet))
        self.assertFalse({"clock", "force_budget"} & set(display.snapshot))

    def test_display_packet_keeps_annotation_frame_contract_and_recorded_phase(self):
        buffer = DisplayPoseBuffer(quantile=1, headroom=1, clock="arrival")
        for seconds in range(3):
            packet = packet_at(seconds)
            packet.update(name="VERITAS", active=True, frame="ECLIPJ2000", origin="SSB", units="m,m/s,kg,s,rad", state_kind="recorded", phase="ascent", segment={"name": "ascent", "owner": "launch_vehicle"})
            buffer.push(state_at(seconds), packet, now=seconds)
        display = buffer.sample(now=2.5)
        position = accepted_inspector_position(display.snapshot, display.packet)
        np.testing.assert_allclose(position, packet_at(1.5)["body_state"][:3], rtol=0, atol=1e-13)
        self.assertEqual(display.packet["state_kind"], "recorded")
        self.assertEqual(display.packet["phase"], "ascent")
        self.assertEqual(display.packet["segment"]["owner"], "launch_vehicle")
        self.assertEqual(display.packet["metadata_source_et"], 1001.0)
        self.assertEqual(display.packet["et"], 1001.5)
        self.assertFalse({"safety", "resources", "solver_owner", "evidence"} & set(display.packet))
        with self.assertRaises(TypeError):
            display.packet["segment"]["owner"] = "changed"

    def test_delay_comes_from_retained_measured_arrival_gaps(self):
        buffer = DisplayPoseBuffer(quantile=1, headroom=1.25, clock="arrival")
        for seconds, arrival in enumerate((0, 1, 3, 4)):
            buffer.push(state_at(seconds), now=arrival)
        display = buffer.sample(now=4)
        self.assertEqual(display.metadata["arrival_gap_quantile_s"], 2)
        self.assertEqual(display.metadata["buffer_delay_s"], 2.5)
        self.assertEqual(display.snapshot["et"], 1001.25)

    def test_underrun_holds_last_accepted_state_without_extrapolation(self):
        buffer = self.populated()
        first = buffer.sample(now=10)
        second = buffer.sample(now=11)
        self.assertTrue(first.metadata["underrun"])
        self.assertEqual(first.metadata["underrun_count"], 1)
        self.assertEqual(second.metadata["underrun_count"], 1)
        self.assertEqual(first.snapshot["et"], 1002)
        np.testing.assert_array_equal(first.snapshot["states"], state_at(2)["states"])
        self.assertEqual(second.snapshot["et"], first.snapshot["et"])

    def test_accepted_inputs_and_presentation_outputs_are_independent_and_immutable(self):
        left, right = state_at(0), state_at(1)
        before = copy.deepcopy(left)
        buffer = DisplayPoseBuffer(headroom=1, clock="arrival")
        buffer.push(left, now=0)
        buffer.push(right, now=1)
        left["states"][:] = 0
        left["orientations"]["tracked_body"][:] = 0
        display = buffer.sample(now=1)
        np.testing.assert_array_equal(display.snapshot["states"], before["states"])
        np.testing.assert_array_equal(display.snapshot["orientations"]["tracked_body"], before["orientations"]["tracked_body"])
        with self.assertRaises(ValueError):
            display.snapshot["states"][0, 0] = 1
        with self.assertRaises(TypeError):
            display.snapshot["et"] = 0

    def test_delay_growth_never_reverses_presentation_time(self):
        buffer = self.populated()
        first = buffer.sample(now=2.5)
        buffer.push(state_at(3), now=7)
        second = buffer.sample(now=7)
        self.assertGreaterEqual(second.snapshot["et"], first.snapshot["et"])
        self.assertGreater(second.metadata["buffer_delay_s"], first.metadata["buffer_delay_s"])

    def test_discontinuities_flush_the_bracket_before_presentation(self):
        for replacement, reason in ((state_at(-1), False), (state_at(10, "new-trajectory"), False), (state_at(100), "forward seek")):
            with self.subTest(epoch=replacement["et"], reason=reason):
                buffer = self.populated()
                buffer.push(replacement, now=3, discontinuity=reason)
                display = buffer.sample(now=3)
                self.assertEqual(display.snapshot["et"], replacement["et"])
                self.assertEqual(display.metadata["buffer_delay_s"], 0)
                self.assertEqual(len(buffer.samples), 1)
                self.assertGreater(display.metadata["reset_count"], 1)

    def test_packet_ownership_change_flushes_and_epoch_mismatch_is_refused(self):
        buffer = self.populated()
        buffer.push(state_at(3), packet_at(3), now=3)
        display = buffer.sample(now=3)
        self.assertEqual(display.metadata["reset_reason"], "encounter ownership changed")
        self.assertEqual(display.packet["et"], 1003)
        with self.assertRaisesRegex(ValueError, "epoch and branch"):
            buffer.push(state_at(4), packet_at(3), now=4)
        self.assertEqual(len(buffer.samples), 1)

    def test_inactive_nan_rows_are_preserved_without_poisoning_active_interpolation(self):
        buffer = DisplayPoseBuffer(headroom=1, clock="arrival")
        for seconds in range(3):
            accepted = state_at(seconds)
            accepted["states"] = np.vstack((accepted["states"], np.full(6, np.nan)))
            accepted["active"] = np.array([True, False])
            buffer.push(accepted, now=seconds)
        display = buffer.sample(now=2.5)
        np.testing.assert_allclose(display.snapshot["states"][0], state_at(1.5)["states"][0], rtol=0, atol=1e-12)
        self.assertTrue(np.isnan(display.snapshot["states"][1]).all())
        np.testing.assert_array_equal(display.snapshot["active"], [True, False])
        returned = state_at(3)
        returned["states"] = np.vstack((returned["states"], returned["states"]))
        returned["active"] = np.array([True, True])
        returned["orientations"]["newly_active_body"] = np.eye(3)
        buffer.push(returned, now=3)
        self.assertEqual(buffer.sample(now=3).metadata["reset_reason"], "body coverage changed")

    def test_an_entirely_unavailable_world_keeps_its_nan_sentinels(self):
        buffer = DisplayPoseBuffer(headroom=1, clock="arrival")
        for seconds in range(3):
            accepted = state_at(seconds)
            accepted.update(states=np.full((1, 6), np.nan), active=np.array([False]), orientations={})
            buffer.push(accepted, now=seconds)
        display = buffer.sample(now=2.5)
        self.assertTrue(np.isnan(display.snapshot["states"]).all())
        self.assertEqual(display.snapshot["orientations"], {})
        self.assertEqual(display.snapshot["et"], 1001.5)

    def test_epoch_clock_keeps_motion_even_when_arrivals_come_in_bursts(self):
        # one accepted second of epoch per arrival, arriving alternately a quarter and three quarters of a second apart: two epoch seconds per wall second
        arrivals = np.cumsum([0.25 if i % 2 else 0.75 for i in range(40)])

        def run(clock):
            buffer = DisplayPoseBuffer(quantile=1, headroom=1.2, clock=clock)
            shown, pushed = [], 0
            for now in np.arange(arrivals[0], arrivals[-1], 1 / 60):
                while pushed < len(arrivals) and arrivals[pushed] <= now:
                    buffer.push(state_at(pushed), now=float(arrivals[pushed]))
                    pushed += 1
                shown.append(buffer.sample(now=float(now)).snapshot["et"])
            # the last ten wall seconds, after the clock has settled
            return np.diff(shown[-600:])

        steps = run("epoch")
        # each sixtieth of a second advances two sixtieths of an epoch second; the arrival clock alternates a third and three times that
        self.assertTrue(np.all(steps >= 0))
        self.assertLess(np.std(steps) / np.mean(steps), 0.15)
        self.assertAlmostEqual(np.mean(steps) * 60, 2.0, delta=0.1)
        reference = run("arrival")
        self.assertGreater(np.std(reference) / np.mean(reference), 0.3)

    def test_epoch_clock_holds_the_latest_state_and_never_runs_backward(self):
        buffer = DisplayPoseBuffer(quantile=1, headroom=1, clock="epoch")
        for seconds in range(4):
            buffer.push(state_at(seconds), now=float(seconds))
        first = buffer.sample(now=3.0)
        late = buffer.sample(now=3.4)
        held = buffer.sample(now=9.0)
        self.assertGreaterEqual(late.snapshot["et"], first.snapshot["et"])
        self.assertEqual(held.snapshot["et"], 1003.0)
        np.testing.assert_allclose(late.snapshot["states"], state_at(late.snapshot["et"] - 1000.0)["states"], rtol=0, atol=1e-9)
        self.assertEqual(held.metadata["clock"], "epoch")

    def test_monotonic_clock_and_no_extrapolation_contracts_are_enforced(self):
        buffer = self.populated()
        with self.assertRaisesRegex(ValueError, "monotonically"):
            buffer.push(state_at(3), now=2)
        with self.assertRaisesRegex(ValueError, "monotonic"):
            buffer.sample(now=1)
        body = PoseInterval(pose_snapshot(state_at(0)), pose_snapshot(state_at(1)))
        packet = PacketInterval(pose_packet(packet_at(0)), pose_packet(packet_at(1)))
        for fraction in (-0.1, 1.1):
            with self.assertRaisesRegex(ValueError, "extrapolate"):
                body.at(fraction)
            with self.assertRaisesRegex(ValueError, "extrapolate"):
                packet.at(fraction)


if __name__ == "__main__":
    unittest.main()
