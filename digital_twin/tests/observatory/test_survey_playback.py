"""A recorded survey pass spliced into a station dwell is served beside the live target with its flown attitude, and the rest of the archive is unchanged."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from observatory.common import sha256
from observatory.encounter_runtime import mission_archive_pointer
from observatory.mission_archive import SCHEMA, MissionArchive
from observatory.survey_playback import INTERVAL_SCHEMA, first_pass, splice_surveys, survey_events
from observatory.veritas_asset import mass_properties, propellant_stores

STUDY = Path(__file__).resolve().parents[2]
# the v6 adapter's engineering record (adapter 5303ce38), so the archive tests need no vendor asset
ENGINEERING = Path(__file__).resolve().parent / "fixtures/veritas_h_v6_engineering.json"
RADIUS_M = 1.5e11
PERIOD_S = 3.0e7
START_ET = 8.0e8
# the dwell holds 60 m beside the target; the recorded pass starts 2 h into it and turns 90 degrees about body z every 100 s
DWELL_START = START_ET + 7200.0
SURVEY_START = DWELL_START + 7200.0
BRANCH = "branch-survey"


def orbit(et):
    phase = 2.0 * np.pi * (et - START_ET) / PERIOD_S
    rate = 2.0 * np.pi / PERIOD_S
    return np.r_[RADIUS_M * np.array([np.cos(phase), np.sin(phase), 0.0]), RADIUS_M * rate * np.array([-np.sin(phase), np.cos(phase), 0.0])]


def target_state(et):
    return orbit(et) + np.r_[60.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def recorded_relative(et):
    angle = 2.0 * np.pi * (et - SURVEY_START) / 400.0
    rate = 2.0 * np.pi / 400.0
    return np.r_[40.0 * np.cos(angle), 40.0 * np.sin(angle), 0.0, -40.0 * rate * np.sin(angle), 40.0 * rate * np.cos(angle), 0.0]


def recorded_rotation(et):
    return Rotation.from_euler("z", (et - SURVEY_START) / 100.0 * 90.0, degrees=True).as_matrix()


def write_interval(directory, et, branch=BRANCH, survey_pass=1, phase="survey"):
    relative = recorded_relative(et)
    elongation = 120.0 - 60.0 * np.sin(np.pi * (et - SURVEY_START) / 400.0)
    state = {
        "et": et,
        "branch": branch,
        "phase": phase,
        "status": "running",
        "evidence": {"survey_pass": survey_pass},
        "com_state": (target_state(et) + relative).tolist(),
        "relative_com_state": relative.tolist(),
        "body_to_inertial": recorded_rotation(et).tolist(),
        "resources": {"mass_kg": 100.0},
        "safety": {"camera_solar_elongation_deg": float(elongation)},
        "operator": {"lamps_on": []},
    }
    path = directory / f"{branch}_{et:.1f}.json"
    path.write_text(json.dumps({"schema": INTERVAL_SCHEMA, "state": state, "physics_steps": []}, indent=2))
    (directory / f"{branch}_{et:.1f}.checkpoint.json").write_text("{}")


class SurveyPlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="survey-playback-check-", dir=os.environ.get("OBS_VERITAS_TEST_ROOT"))
        root = Path(cls.temp.name)
        engineering_path = root / "engineering.json"
        shutil.copy2(ENGINEERING, engineering_path)
        cls.engineering = json.loads(engineering_path.read_text())
        declared = propellant_stores(cls.engineering)
        dry = float(mass_properties(cls.engineering, 0.0, 0.0)["mass_kg"])
        leg = START_ET + np.arange(0.0, 7200.0, 600.0)
        dwell = DWELL_START + np.arange(0.0, 36000.0, 600.0)
        after = DWELL_START + 36000.0 + np.arange(0.0, 3600.0, 600.0)
        et = np.r_[leg, dwell, after]
        state = np.array([orbit(epoch) if epoch < DWELL_START else target_state(epoch) + np.r_[60.0, 0.0, 0.0, 0.0, 0.0, 0.0] for epoch in et])
        segment = np.r_[np.zeros(len(leg)), np.ones(len(dwell)), np.full(len(after), 2)].astype(np.int16)
        kinds = np.asarray(["coast"] * len(leg) + ["hold"] * len(dwell) + ["coast"] * len(after))
        states = root / "mission_states.npz"
        np.savez_compressed(states, et=et, state_ssb_eclipj2000_m_m_s=state, mass_kg=np.full(len(et), dry + 10.0), segment=segment, state_kind=kinds)
        manifest = {
            "schema": SCHEMA,
            "states": {"path": str(states), "sha256": sha256(states), "samples": int(len(et))},
            "segments": [
                {"index": 0, "name": "leg_a", "kind": "solved transfer", "owner": "inspector", "start_et": float(leg[0]), "end_et": float(leg[-1]), "events": {"target": "JWST"}},
                {"index": 1, "name": "dwell_jwst", "kind": "station dwell", "owner": "station_hold", "start_et": float(dwell[0]), "end_et": float(dwell[-1]), "events": {"target": "JWST"}},
                {"index": 2, "name": "leg_b", "kind": "solved transfer", "owner": "inspector", "start_et": float(after[0]), "end_et": float(after[-1]), "events": {"target": "Roman"}},
            ],
            "events": [{"et": float(DWELL_START), "event": "leg_a arrival at JWST"}],
            "boundaries": [],
            "vehicle": {"dry_mass_kg": dry, "engineering": {"path": str(engineering_path), "sha256": sha256(engineering_path)}, "stores": declared},
            "summary": {"legs": {}, "within_allocation": None, "disclosure": "test"},
            "attitude": "cruise attitude rule",
            "interpolation": "cubic Hermite",
            "qualification": "test archive",
            "identity": "test",
        }
        cls.base = root / "mission_archive.json"
        cls.base.write_text(json.dumps(manifest))
        cls.receipts = root / "encounter"
        cls.receipts.mkdir()
        for epoch in SURVEY_START - 20.0 + np.arange(0.0, 425.0, 5.0):
            write_interval(cls.receipts, float(epoch), survey_pass=2 if epoch >= SURVEY_START + 400.0 else 1, phase="survey" if epoch >= SURVEY_START else "approach")
        # a sizing probe of another branch shares the directory and is never read into the pass
        write_interval(cls.receipts, SURVEY_START + 2.5, branch="branch-probe")
        cls.rows = first_pass(cls.receipts, BRANCH, workers=2)
        cls.events = survey_events(cls.rows, "JWST", lambda et: f"et{et:.0f}")
        source = {"branch": BRANCH, "receipts": {"intervals": len(cls.rows)}}
        cls.manifest = splice_surveys(cls.base, [{"target": "JWST", "dwell": "dwell_jwst", "rows": cls.rows, "events": cls.events, "source": source}], root / "spliced")
        cls.archive = MissionArchive(cls.manifest, cls.engineering)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_the_first_pass_closes_where_the_second_pass_starts_and_ignores_other_branches(self):
        self.assertEqual(self.rows[0]["et"], SURVEY_START - 20.0)
        self.assertEqual(self.rows[-1]["et"], SURVEY_START + 400.0)
        self.assertEqual(self.rows[-1]["survey_pass"], 2)
        self.assertEqual({row["branch"] for row in self.rows}, {BRANCH})
        names = {row["event"]: row["et"] for row in self.events}
        self.assertEqual(names["JWST survey ring start"], SURVEY_START)
        self.assertEqual(names["JWST survey full rotation"], SURVEY_START + 400.0)
        shadow, sunlit = names["JWST survey shadowed side"], names["JWST survey sunlit side"]
        self.assertTrue(SURVEY_START < shadow < sunlit < SURVEY_START + 400.0)
        self.assertLess(next(row for row in self.rows if row["et"] == shadow)["camera_solar_elongation_deg"], 90.0)

    def test_the_dwell_is_split_around_the_recorded_pass(self):
        segments = self.archive.manifest["segments"]
        self.assertEqual([segment["name"] for segment in segments], ["leg_a", "dwell_jwst", "survey_jwst", "dwell_jwst_after_survey", "leg_b"])
        survey = segments[2]
        self.assertEqual((survey["relative_to"], survey["start_et"], survey["end_et"]), ("JWST", SURVEY_START - 20.0, SURVEY_START + 400.0))
        self.assertEqual(self.archive.handover_target(DWELL_START + 600.0), "JWST")
        self.assertIsNone(self.archive.handover_target(SURVEY_START + 100.0))
        self.assertEqual(self.archive.handover_target(SURVEY_START + 1000.0), "JWST")
        self.assertEqual(len(self.archive.manifest["boundaries"]), 2)
        self.assertIn("JWST survey shadowed side", [row["event"] for row in self.archive.events])
        np.testing.assert_allclose(self.archive.state_at(START_ET + 1800.0), orbit(START_ET + 1800.0), rtol=0, atol=1e-3)

    def test_the_pass_is_served_beside_the_live_target_with_its_flown_attitude(self):
        epoch = SURVEY_START + 102.5
        moved = target_state(epoch) + np.r_[7.0, -3.0, 2.0, 0.0, 0.0, 0.0]
        packet = self.archive.packet(epoch, np.zeros(6), "film-branch", targets=lambda name: moved if name == "JWST" else None)
        np.testing.assert_allclose(np.asarray(packet["com_state"])[:3] - moved[:3], recorded_relative(epoch)[:3], rtol=0, atol=1e-3)
        np.testing.assert_allclose(np.asarray(packet["body_to_inertial"]), recorded_rotation(epoch), rtol=0, atol=1e-9)
        self.assertEqual((packet["phase"], packet["segment"]["relative_to"], packet["state_kind"]), ("survey_jwst", "JWST", "recorded"))

    def test_outside_the_pass_the_cruise_rule_and_absolute_state_hold(self):
        epoch = DWELL_START + 1234.0
        sun = np.zeros(6)
        packet = self.archive.packet(epoch, sun, "film-branch", targets=lambda name: target_state(epoch) + 1e6)
        com_state = np.asarray(packet["com_state"])
        np.testing.assert_allclose(com_state, self.archive.state_at(epoch), rtol=0, atol=1e-6)
        toward_sun = (sun[:3] - com_state[:3]) / np.linalg.norm(sun[:3] - com_state[:3])
        np.testing.assert_allclose(np.asarray(packet["body_to_inertial"])[:, 1], -toward_sun, atol=1e-9)

    def test_the_deep_shadow_is_the_longest_dark_run_inside_the_shadowed_side(self):
        from observatory.survey_playback import deep_shadow

        rows = [{"et": float(et), "lit_fraction": lit, "p999": high} for et, lit, high in ((0, 0.001, 10), (30, 0.2, 255), (60, 0.01, 40), (90, 0.005, 30), (120, 0.012, 55), (150, 0.01, 90), (180, 0.001, 5), (210, 0.001, 5))]
        # the run at 180..210 is dark too but shorter; the frame at 0 lies before the shadowed side
        self.assertEqual(deep_shadow(rows, 30.0, 210.0), (60.0, 120.0))
        with self.assertRaises(ValueError):
            deep_shadow(rows, 30.0, 60.0)
        events = survey_events(self.rows, "JWST", lambda et: f"et{et:.0f}", deep=(SURVEY_START + 150.0, SURVEY_START + 250.0))
        names = [row["event"] for row in events]
        self.assertEqual(names.index("JWST survey deep shadow") + 1, names.index("JWST survey deep shadow end"))
        self.assertLess(names.index("JWST survey shadowed side"), names.index("JWST survey deep shadow"))

    def test_a_bare_archive_name_selects_its_pointer_under_the_attempt(self):
        root = Path("/data/scratch/fixture/attempt")
        self.assertEqual(mission_archive_pointer(root), (root / "outputs/mission/veritas_mission_v1/archive/latest.json", None))
        self.assertEqual(mission_archive_pointer(root, "survey_playback"), (root / "outputs/mission/veritas_mission_v1/survey_playback/latest.json", None))
        self.assertEqual(mission_archive_pointer(root, "/tmp/x/mission_archive.json"), (None, "/tmp/x/mission_archive.json"))


if __name__ == "__main__":
    unittest.main()
