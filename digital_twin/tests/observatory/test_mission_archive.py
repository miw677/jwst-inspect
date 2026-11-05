"""The recorded mission archive serves a continuous, verified VERITAS state at any covered epoch and hands over only at its end."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from observatory.common import sha256
from observatory.mission_archive import SCHEMA, MissionArchive
from observatory.veritas_asset import mass_properties, propellant_stores

STUDY = Path(__file__).resolve().parents[2]
# the v6 adapter's engineering record (adapter 5303ce38), so the archive tests need no vendor asset
ENGINEERING = Path(__file__).resolve().parent / "fixtures/veritas_h_v6_engineering.json"
# a circular orbit about the barycentre stands in for the mission: the analytic state is known at every epoch
RADIUS_M = 1.5e11
PERIOD_S = 3.0e7
START_ET = 8.0e8


def analytic_state(et):
    phase = 2.0 * np.pi * (et - START_ET) / PERIOD_S
    rate = 2.0 * np.pi / PERIOD_S
    position = RADIUS_M * np.array([np.cos(phase), np.sin(phase), 0.0])
    velocity = RADIUS_M * rate * np.array([-np.sin(phase), np.cos(phase), 0.0])
    return np.r_[position, velocity]


class MissionArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="mission-archive-check-", dir=os.environ.get("OBS_VERITAS_TEST_ROOT"))
        root = Path(cls.temp.name)
        cls.engineering_path = root / "engineering.json"
        shutil.copy2(ENGINEERING, cls.engineering_path)
        cls.engineering = json.loads(cls.engineering_path.read_text())
        declared = propellant_stores(cls.engineering)
        cls.dry = float(mass_properties(cls.engineering, 0.0, 0.0)["mass_kg"])
        # 600 s samples over one twentieth of the period; the ascent owns the first quarter, the leg the rest and burns 4 kg of hydrazine linearly
        cls.et = START_ET + np.arange(0.0, PERIOD_S / 20.0 + 1.0, 600.0)
        cls.state = np.array([analytic_state(epoch) for epoch in cls.et])
        split = len(cls.et) // 4
        hydrazine = declared["hydrazine_kg"]["initial_kg"]
        nitrogen = declared["nitrogen_kg"]["initial_kg"]
        full = cls.dry + hydrazine + nitrogen
        mass = np.full(len(cls.et), full)
        mass[split:] = full - 4.0 * (cls.et[split:] - cls.et[split]) / (cls.et[-1] - cls.et[split])
        segment = np.r_[np.zeros(split, dtype=np.int16), np.ones(len(cls.et) - split, dtype=np.int16)]
        kinds = np.asarray(["ascent"] * split + ["coast"] * (len(cls.et) - split))
        states = root / "mission_states.npz"
        np.savez_compressed(states, et=cls.et, state_ssb_eclipj2000_m_m_s=cls.state, mass_kg=mass, segment=segment, state_kind=kinds)
        cls.manifest = {
            "schema": SCHEMA,
            "states": {"path": str(states), "sha256": sha256(states), "samples": int(len(cls.et))},
            "segments": [
                {"index": 0, "name": "ascent", "kind": "recorded ascent", "owner": "launch_vehicle", "start_et": float(cls.et[0]), "end_et": float(cls.et[split - 1])},
                {"index": 1, "name": "leg_a", "kind": "solved transfer", "owner": "inspector", "start_et": float(cls.et[split]), "end_et": float(cls.et[-1]), "events": {"target": "JWST", "arrival_kind": "station"}},
            ],
            "vehicle": {"dry_mass_kg": cls.dry, "engineering": {"path": str(cls.engineering_path), "sha256": sha256(cls.engineering_path)}, "stores": declared},
            "summary": {
                "inspector_delta_v_m_s": 300.0,
                "upper_stage_delta_v_m_s": 2485.0,
                "propellant_used_kg": 7.2,
                "hydrazine_loaded_kg": 10.0,
                "legs": {"leg_a": {"inspector_m_s": 300.0, "propellant_used_kg": 7.2, "allocations": {"leg_a_midcourse": {"line": "leg_a_midcourse", "m_s": 40.0, "delta_v_m_s": 300.0, "burns": ["arrival"], "within": False}}}},
                "allocations": {"leg_a_midcourse": {"line": "leg_a_midcourse", "m_s": 40.0, "delta_v_m_s": 300.0, "burns": ["arrival"], "within": False, "leg": "leg_a"}},
                "within_allocation": False,
            },
            "qualification": "test archive",
            "identity": "test",
        }
        cls.manifest_path = root / "mission_archive.json"
        cls.manifest_path.write_text(json.dumps(cls.manifest))
        cls.archive = MissionArchive(cls.manifest_path, cls.engineering)
        cls.split_et = float(cls.et[split])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_interpolated_state_tracks_the_analytic_trajectory_between_samples(self):
        worst_position = worst_velocity = 0.0
        for epoch in self.et[:-1] + 251.0:
            served = self.archive.state_at(float(epoch))
            truth = analytic_state(float(epoch))
            worst_position = max(worst_position, float(np.linalg.norm(served[:3] - truth[:3])))
            worst_velocity = max(worst_velocity, float(np.linalg.norm(served[3:] - truth[3:])))
        print(f"mission archive interpolation worst position error {worst_position:.3e} m worst velocity error {worst_velocity:.3e} m/s over {len(self.et) - 1} intervals")
        # a Hermite spline on 600 s samples of a year-long orbit is accurate far below a metre
        self.assertLess(worst_position, 1.0)
        self.assertLess(worst_velocity, 1e-4)
        np.testing.assert_allclose(self.archive.state_at(float(self.et[7])), self.state[7], rtol=0, atol=1e-6)

    def test_coverage_is_closed_and_refuses_epochs_outside_it(self):
        start, end = self.archive.coverage
        self.assertEqual((start, end), (float(self.et[0]), float(self.et[-1])))
        self.assertTrue(self.archive.covers(start))
        self.assertTrue(self.archive.covers(end))
        for epoch in (start - 1.0, end + 1.0):
            self.assertFalse(self.archive.covers(epoch))
            with self.assertRaises(ValueError):
                self.archive.state_at(epoch)

    def test_segments_and_stores_follow_the_recorded_ownership_and_mass(self):
        segment, kind = self.archive.segment_at(self.split_et - 1.0)
        self.assertEqual((segment["name"], segment["owner"], kind), ("ascent", "launch_vehicle", "ascent"))
        segment, kind = self.archive.segment_at(self.split_et)
        self.assertEqual((segment["name"], segment["owner"], kind), ("leg_a", "inspector", "coast"))
        declared = propellant_stores(self.engineering)
        before = self.archive.stores_at(self.split_et)
        after = self.archive.stores_at(float(self.et[-1]))
        self.assertAlmostEqual(before["hydrazine_kg"], declared["hydrazine_kg"]["initial_kg"], places=6)
        self.assertAlmostEqual(after["hydrazine_kg"], declared["hydrazine_kg"]["initial_kg"] - 4.0, places=6)
        self.assertEqual(before["propellant_kg"], declared["nitrogen_kg"]["initial_kg"])
        self.assertEqual(after["propellant_kg"], declared["nitrogen_kg"]["initial_kg"])

    def test_packet_carries_the_encounter_state_shape_marked_recorded(self):
        epoch = self.split_et + 1234.0
        sun = np.zeros(6)
        packet = self.archive.packet(epoch, sun, "test-branch")
        for key in ("schema", "state", "body_to_inertial", "inertia_com_body_kg_m2", "body_bounds_m", "enclosing_radius_about_com_m", "resources", "mission", "segment", "qualification"):
            self.assertIn(key, packet)
        self.assertEqual((packet["schema"], packet["state_kind"], packet["phase"], packet["branch"], packet["status"]), ("observatory-encounter-state-v1", "recorded", "leg_a", "test-branch", "running"))
        rotation = np.asarray(packet["body_to_inertial"])
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=9)
        # cruise attitude: the back (body -Y) faces the Sun so every array is lit and the rear arrays shade the cameras, the arm axis (body +Z) rolls toward
        # ecliptic north so the H reads upright; the COM state is the served state, the body origin offset by the rotated centre of mass
        com_state = np.asarray(packet["com_state"])
        toward_sun = (sun[:3] - com_state[:3]) / np.linalg.norm(sun[:3] - com_state[:3])
        np.testing.assert_allclose(rotation[:, 1], -toward_sun, atol=1e-9)
        self.assertGreater(rotation[2, 2], 0.0)
        self.assertAlmostEqual(float(rotation[:, 2] @ toward_sun), 0.0, places=9)
        np.testing.assert_allclose(com_state, self.archive.state_at(epoch))
        np.testing.assert_allclose(np.asarray(packet["state"])[:3], com_state[:3] - rotation @ np.asarray(packet["center_of_mass_body_m"]), atol=1e-9)
        stores = self.archive.stores_at(epoch)
        expected_mass = mass_properties(self.engineering, stores["propellant_kg"], stores["hydrazine_kg"])["mass_kg"]
        self.assertAlmostEqual(packet["resources"]["mass_kg"], expected_mass, places=9)
        self.assertEqual(packet["mission"]["allocations"]["leg_a_midcourse"]["within"], False)

    def test_handover_is_offered_at_the_archive_end_station_and_refuses_flight(self):
        end = self.archive.coverage[1]
        target = np.r_[analytic_state(end)[:3] + [1000.0, 0.0, 0.0], analytic_state(end)[3:]]
        self.assertEqual(self.archive.handover_target(end), "JWST")
        relative, stores = self.archive.handover(end, target, target="JWST")
        # the barycentric magnitudes sit near 1.5e11 m, so double precision resolves the difference only to tens of micrometres
        np.testing.assert_allclose(relative, np.r_[[-1000.0, 0.0, 0.0], np.zeros(3)], atol=1e-3)
        self.assertEqual(set(stores), {"propellant_kg", "hydrazine_kg"})
        self.assertIsNone(self.archive.handover_target(self.split_et))
        with self.assertRaises(ValueError):
            self.archive.handover(self.split_et, target)
        with self.assertRaises(ValueError):
            self.archive.handover(end, target, target="Roman")

    def test_every_frame_time_consumer_accepts_a_recorded_packet(self):
        from observatory.force_panel import inspector_diagnostics, inspector_sections
        from observatory.orbit_context import EncounterHistory
        from observatory.presentation import encounter_status

        epoch = self.split_et + 600.0
        packet = self.archive.packet(epoch, np.zeros(6), "branch-x")
        snapshot = {"et": epoch, "branch": "branch-x", "states": np.zeros((2, 6)), "active": np.array([True, True])}
        # session f9001555 halted on KeyError relative_com_state and camera_valid: the recorded packet is not target-relative flight
        history = EncounterHistory(("Sun", "JWST"))
        self.assertFalse(history.add(snapshot, packet, "JWST"))
        text = encounter_status(packet, epoch, playing=False)
        self.assertIn("VERITAS mission | leg_a | recorded inspector segment | paused", text)
        self.assertIn("The VERITAS transfer is a replay of archived trajectories, not a navigation solution.", text)
        self.assertIn("reference line", text)
        self.assertIn("synchronized", text)
        self.assertIn("mismatch", encounter_status(packet, epoch + 1.0, playing=True))
        diagnostics = inspector_diagnostics(packet, epoch, "branch-x")
        self.assertTrue(diagnostics["available"])
        self.assertEqual(diagnostics["owner"], "recorded mission archive")
        rows = inspector_sections(diagnostics)
        self.assertTrue(any("not reported" in line for _, body in rows for line in (body if isinstance(body, (list, tuple)) else [body])))

    def test_a_changed_states_file_is_refused(self):
        root = Path(self.temp.name)
        tampered = json.loads(self.manifest_path.read_text())
        tampered["states"]["sha256"] = "0" * 64
        path = root / "tampered.json"
        path.write_text(json.dumps(tampered))
        with self.assertRaises(ValueError):
            MissionArchive(path, self.engineering)
        wrong_schema = {**json.loads(self.manifest_path.read_text()), "schema": "something-else"}
        path.write_text(json.dumps(wrong_schema))
        with self.assertRaises(ValueError):
            MissionArchive(path, self.engineering)


@unittest.skipUnless(os.environ.get("OBS_ATTEMPT"), "retained mission handover inputs require OBS_ATTEMPT")
class RetainedMissionHandoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pxr import Usd

        from observatory.ephemeris import Reference

        cls.root = Path(os.environ["OBS_ATTEMPT"])
        pointer = cls.root / "outputs/mission/veritas_mission_v1/sequence/latest.json"
        if not pointer.is_file():
            raise unittest.SkipTest("attempt has no solved mission sequence")
        selection = json.loads(pointer.read_text())
        cls.manifest_path = Path(selection["archive"])
        manifest = json.loads(cls.manifest_path.read_text())
        cls.engineering = json.loads(Path(manifest["vehicle"]["engineering"]["path"]).read_text())
        cls.archive = MissionArchive(cls.manifest_path, cls.engineering)
        cls.reference = Reference(cls.root, json.loads((cls.root / "outputs/config.json").read_text()))
        scene = json.loads((cls.root / "outputs/scene_current.json").read_text())
        if sha256(scene["stage"]) != scene["stage_sha256"]:
            raise ValueError("retained scene changed before mission handover regression")
        cls.stage = Usd.Stage.Open(scene["stage"])
        cls.film = json.loads((STUDY / "config/observatory/film_mission_v1.json").read_text())

    def test_both_film_stations_accept_recorded_com_after_environment_rebase(self):
        from observatory.encounter import Encounter
        from observatory.telescope_views import describe_target

        handovers = 0
        for chapter in self.film["chapters"]:
            actions = chapter["actions"]
            encounter = next((params for name, params in actions if name == "encounter" and params.get("running", True)), None)
            if encounter is None:
                continue
            handovers += 1
            with self.subTest(chapter=chapter["id"]):
                self.assertFalse(any(name == "mission" and not params.get("running", True) for name, params in actions))
                names = [name for name, _ in actions]
                self.assertLess(names.index("seek"), names.index("reseed"))
                self.assertLess(names.index("reseed"), names.index("encounter"))
                seek = next(params for name, params in actions if name == "seek")
                et = self.reference.epoch(seek["utc"]) if "utc" in seek else float(seek["tdb_et"])
                config = json.loads((STUDY / "config/observatory" / encounter["config"]).read_text())
                target = config["target"]
                states, active = self.reference.states(et)
                index = self.reference.indices[target]
                self.assertTrue(active[index])
                relative, stores = self.archive.handover(et, states[index], target=target)
                geometry = describe_target(self.stage, f"/World/Bodies/{target}/MetersToStage/GeometryAlignment")
                environment = {
                    "schema": "observatory-encounter-environment-v1",
                    "et": et,
                    "frame": "ECLIPJ2000",
                    "origin": "SSB",
                    "branch": "retained-reference-initialization-check",
                    "target": {"name": target, "state": states[index], "body_to_inertial": self.reference.orientations(et, states)[target], "bounds_body_m": [geometry["minimum_m"], geometry["maximum_m"]], "non_gravity_acceleration_m_s2": np.zeros(3)},
                    "gravitating_bodies": [{"name": name, "state": states[i], "gm_m3_s2": float(self.reference.mu[i]), "radius_m": float(max(self.reference.radii[i]))} for i, name in enumerate(self.reference.names) if self.reference.mu[i] > 0],
                    "constants": self.reference.config["physical_constants"],
                    "provenance": {"archive": str(self.manifest_path), "qualification": "source-backed initialization only; no propagation or force acceptance"},
                }
                core = Encounter(self.engineering, config, environment, resources=stores, initial_state=relative)
                packet = core.state()
                np.testing.assert_allclose(packet["com_state"], self.archive.state_at(et), rtol=0, atol=1e-3)
                self.assertAlmostEqual(packet["resources"]["mass_kg"], self.archive.mass_at(et), places=9)
                self.assertEqual(packet["resources"]["hydrazine_kg"], stores["hydrazine_kg"])
                self.assertEqual(packet["resources"]["propellant_kg"], stores["propellant_kg"])
                with self.assertRaisesRegex(ValueError, "arriving state misses"):
                    Encounter(self.engineering, config, environment, resources=stores, initial_state=relative + np.array([1000.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
                print(f"Mission handover source={self.manifest_path} target={target} et={et} offset_m={packet['arrival']['offset_m']} speed_m_s={packet['arrival']['speed_m_s']} mass_kg={packet['resources']['mass_kg']} hydrazine_kg={stores['hydrazine_kg']} COM_preserved=True resources_informational=True", flush=True)
        expected = sum(segment["name"].startswith("dwell_") for segment in self.archive.manifest["segments"])
        self.assertEqual(handovers, expected)


# the published adapter record the fixture was taken from, readable by every account
PUBLISHED_ENGINEERING = Path(os.environ.get("OBS_PUBLISHED_VERITAS_ENGINEERING", "/data/shared/assets/digital_twin/solar_system_observatory_v1/attempt/outputs/assets/veritas/5303ce38f8d0496786530ed92e7b9d8b/engineering.json"))


class EngineeringFixtureProvenance(unittest.TestCase):
    @unittest.skipUnless(PUBLISHED_ENGINEERING.is_file(), "the published observatory package is not mounted")
    def test_the_fixture_is_the_published_adapters_engineering_record(self):
        self.assertEqual(sha256(ENGINEERING), sha256(PUBLISHED_ENGINEERING))


if __name__ == "__main__":
    unittest.main()
