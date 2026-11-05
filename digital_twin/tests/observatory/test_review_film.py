"""Check the film review arithmetic: freeze runs, flicker spikes, chapter windows and per-chapter frame rate."""

import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import measure_film
import review_film


class ReviewFilmTests(unittest.TestCase):
    def test_completed_encounter_pause_requires_full_survey_and_the_exact_boundary(self):
        declarations = [{"id": "survey-finish", "until": {"kind": "encounter_packet", "key": "status", "equals": "complete"}}]
        completion = {"epoch_tdb_s": 100.0, "status": "complete", "phase": "retreat", "survey_pass": 2, "survey_passes": 2, "actual_survey_angle_rad": 6.28, "required_survey_angle_rad": 6.28, "angle_tolerance_rad": 0.01, "reason": None, "abort_events": 0}
        chapters = [{"id": "survey-finish", "outcome": "completed", "film_end_s": 10.0, "encounter_completion": completion}]
        evidence = {key: completion[key] for key in ("survey_pass", "survey_passes", "actual_survey_angle_rad")}
        packet = {"et": 100.0, "status": "complete", "phase": "retreat", "evidence": evidence, "reason": None, "events": []}
        sample = {"recording_elapsed_s": 9.9, "state": {"playing": False, "et": 100.0, "film": {"chapter_id": "survey-finish", "phase": "dwelling"}, "encounter": {"packet": packet}}}
        self.assertTrue(review_film.encounter_completion_pause(sample, declarations, chapters, 0.25))
        sample["recording_elapsed_s"] = 11.0
        self.assertFalse(review_film.encounter_completion_pause(sample, declarations, chapters, 0.25), "a later paused dwell is not a completion boundary")
        sample["recording_elapsed_s"] = 9.9
        for key, value in (("status", "aborted"), ("phase", "abort"), ("et", 101.0), ("reason", "abort requested"), ("events", [{"event": "abort"}])):
            original = packet[key]
            packet[key] = value
            self.assertFalse(review_film.encounter_completion_pause(sample, declarations, chapters, 0.25), key)
            packet[key] = original
        completion["abort_events"] = 1
        self.assertFalse(review_film.encounter_completion_pause(sample, declarations, chapters, 0.25))
        completion["abort_events"] = 0
        for key, value in (("survey_pass", 1), ("actual_survey_angle_rad", 1.0)):
            original = completion[key]
            completion[key] = evidence[key] = value
            self.assertFalse(review_film.encounter_completion_pause(sample, declarations, chapters, 0.25), key)
            completion[key] = evidence[key] = original
        self.assertFalse(review_film.encounter_completion_pause(sample, declarations, [], 0.25))
        self.assertFalse(review_film.encounter_completion_pause(sample, [], chapters, 0.25))

    def test_only_verified_completed_capture_holds_and_camera_cuts_are_exempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = "/World/Inspector/Sensors/PortNavigation"
            state = {"identity": {"session": "native"}, "camera": {"path": camera, "composite_epoch": {"et": 100.0}}, "snapshot": {"et": 100.0}}
            (root / "state.json").write_text(json.dumps(state))
            channels = ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation", "CameraParams")
            for name in channels:
                (root / f"replicator_annotators_{name}_fixture.npy").write_bytes(name.encode())
            files = [{"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in root.iterdir()]
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"status": "captured; scientific acceptance requires validation", "files": files}))
            stamp = lambda second: f"2026-09-20T01:00:{second:06.3f}+00:00"
            event = lambda second, name, **fields: {"utc": stamp(second), "event": name, **fields}
            events = [
                event(1.0, "action.started", operation="capture1", action="capture", source="film", params={"camera_path": camera}, before={"film": {"id": "film1", "chapter_id": "photo"}}),
                event(2.0, "transport.hold.acquired", owner="scientific_capture", token="hold1"),
                event(2.2, "capture.camera_bound", camera=camera),
                event(4.0, "capture.completed", manifest=str(manifest)),
                event(5.0, "transport.hold.released", owner="scientific_capture", token="hold1"),
                event(5.1, "action.completed", operation="capture1", action="capture", source="film", status="success", result={"manifest": str(manifest)}),
            ]
            script = {"film": "film1", "session": "native", "chapters": [{"id": "photo", "actions": [["capture", {"camera_path": camera}]]}]}
            start = datetime(2026, 9, 20, 1, 0, 0, tzinfo=UTC)
            checked = review_film.capture_review(events, start, script)
            self.assertEqual(checked["problems"], [])
            self.assertEqual([(row["start_s"], row["end_s"]) for row in checked["intervals"]], [(2.0, 5.0)])
            cuts = [{"frame": 132}, {"frame": 300}, {"frame": 480}]
            unplanned, planned = review_film.split_planned_cuts(cuts, checked["toggles"], 60.0, 0.25)
            self.assertEqual(([row["frame"] for row in unplanned], len(planned)), ([480], 2))
            runs = [{"start_s": 1.0, "end_s": 6.0, "duration_s": 5.0}, {"start_s": 8.0, "end_s": 9.0, "duration_s": 1.0}]
            unplanned, held = review_film.split_capture_holds(runs, checked["intervals"], 0.5)
            self.assertEqual([(row["start_s"], row["end_s"]) for row in unplanned], [(1.0, 2.0), (5.0, 6.0), (8.0, 9.0)])
            self.assertEqual([(row["start_s"], row["end_s"]) for row in held], [(2.0, 5.0)])
            for broken in ([row for row in events if row["event"] != "transport.hold.released"], [*events[:-1], {**events[-1], "event": "action.failed", "status": "error"}]):
                checked = review_film.capture_review(broken, start, script)
                self.assertEqual(checked["intervals"], [])
                self.assertEqual(checked["toggles"], [])
                self.assertTrue(checked["problems"])
            (root / "replicator_annotators_rgb_fixture.npy").write_bytes(b"changed")
            checked = review_film.capture_review(events, start, script)
            self.assertEqual(checked["intervals"], [])
            self.assertEqual(checked["toggles"], [])
            self.assertTrue(any("changed" in problem for problem in checked["problems"]))

    def test_scripted_transition_pauses_do_not_exempt_paused_dwells(self):
        chapters = [{"id": "handover", "actions": [["seek", {"tdb_et": 100.0}], ["reseed", {}], ["encounter", {"running": True}], ["play", {}]]}]
        sample = {"recording_elapsed_s": 10.0, "state": {"playing": False, "film": {"chapter_id": "handover", "phase": "actions"}}}
        self.assertTrue(review_film.transition_pause(sample, chapters))
        for phase in ("waiting", "dwelling", "failed"):
            sample["state"]["film"]["phase"] = phase
            self.assertFalse(review_film.transition_pause(sample, chapters), phase)
        sample["state"]["film"]["phase"] = "actions"
        self.assertFalse(review_film.transition_pause(sample, [{"id": "handover", "actions": [["seek", {}]]}]))
        self.assertFalse(review_film.transition_pause(sample, [{"id": "handover", "actions": [["focus", {}], ["play", {}]]}]))
        self.assertFalse(review_film.transition_pause(sample, []))

    def test_chapter_rates_accept_scripted_transitions_and_reject_wrong_dwell_rate(self):
        chapters = [
            {"id": "coast", "actions": [["rate", {"value": 3600.0}]]},
            {"id": "arrival", "actions": [["seek", {}], ["rate", {"value": 60.0}], ["play", {}]]},
            {"id": "survey", "actions": [["rate", {"value": 1.0}]]},
            {"id": "photo", "actions": [["capture", {}]]},
        ]
        samples = [{"recording_elapsed_s": float(index), "state": {"rate_s_s": rate, "film": {"chapter_id": chapter, "phase": phase}}} for index, (chapter, phase, rate) in enumerate((
            ("coast", "dwelling", 3600.0), ("arrival", "actions", 3600.0), ("arrival", "actions", 60.0),
            ("arrival", "dwelling", 60.0), ("survey", "dwelling", 1.0), ("photo", "dwelling", 1.0),
        ))]
        playback = {"rate_s_per_s": 3600.0}
        self.assertEqual(review_film.playback_review(samples, 0.0, playback, chapters)["problems"], [])
        samples[-1]["state"]["rate_s_s"] = 60.0
        self.assertEqual(review_film.playback_review(samples, 0.0, playback, chapters)["off_rate_samples"], [5.0])
        self.assertIn("seek", review_film.PLANNED_CUT_ACTIONS)
        cuts = [{"frame": 600}, {"frame": 900}]
        unplanned, planned = review_film.split_planned_cuts(cuts, [{"action": "seek", "film_s": 9.9}], 60.0, 1.0)
        self.assertEqual((len(unplanned), len(planned)), (1, 1))

    def test_measurement_fps_is_reported_unless_the_shared_gate_is_enabled(self):
        chapters = {"survey": {"fps": {"median": 12.0, "min": 9.0}, "meets_floor": {"median": False}}}
        with patch.dict("os.environ", {"OBS_FILM_FPS_GATING": "0"}):
            result = measure_film.measurement_comparison(chapters, chapters, 30.0)
            self.assertEqual(result["verdict"], "GO")
            self.assertEqual(result["chapters_below_floor"], ["survey"])
            self.assertEqual(result["chapters"]["survey"]["attached_median_fps"], 12.0)
            self.assertEqual(measure_film.measurement_comparison({}, None, 30.0)["verdict"], "NO_GO")
            self.assertEqual(measure_film.measurement_comparison(chapters, {}, 30.0)["verdict"], "NO_GO")
            self.assertEqual(measure_film.measurement_comparison(chapters, None, 30.0, ["Console error"])["verdict"], "NO_GO")
        with patch.dict("os.environ", {"OBS_FILM_FPS_GATING": "1"}):
            self.assertEqual(measure_film.measurement_comparison(chapters, None, 30.0)["verdict"], "NO_GO")
            self.assertEqual(measure_film.measurement_comparison(chapters, chapters, 30.0)["verdict"], "NO_GO")

    def test_runs_below_finds_only_stretches_longer_than_the_minimum(self):
        values = [5.0] * 10 + [0.01] * 40 + [5.0] * 5 + [0.01] * 10 + [5.0] * 5
        runs = review_film.runs_below(values, 0.15, 60.0, 0.5)
        self.assertEqual(len(runs), 1)
        self.assertAlmostEqual(runs[0]["start_s"], 10 / 60)
        self.assertAlmostEqual(runs[0]["duration_s"], 40 / 60)
        self.assertEqual(review_film.runs_below([0.0] * 20, 0.15, 60.0, 0.5), [])
        tail = review_film.runs_below([5.0] * 5 + [0.0] * 60, 0.15, 60.0, 0.5)
        self.assertEqual(len(tail), 1)

    def test_spikes_use_the_median_scaled_threshold_with_a_floor(self):
        values = [1.0] * 100 + [50.0] + [1.0] * 100
        found, median, threshold = review_film.spikes(values, 12.0, 12.0)
        self.assertEqual(median, 1.0)
        self.assertEqual(threshold, 12.0)
        self.assertEqual([row["frame"] for row in found], [101])
        found, _, threshold = review_film.spikes([3.0] * 50 + [30.0], 5.0, 1.0)
        self.assertEqual(threshold, 15.0)
        self.assertEqual(len(found), 1)

    def test_flicker_needs_the_frame_after_to_return_while_sustained_motion_does_not_count(self):
        # frame differences: quiet, one isolated spike that returns, then a fast camera move held for several frames
        values = [1.0] * 20 + [50.0] + [1.0] * 20 + [50.0, 55.0, 52.0, 48.0] + [1.0] * 20
        # returned[i] compares frame i+1 with frame i-1; a spike that returns reads small, sustained motion reads large
        # after a real move stops, the frame two steps later still differs from the moving frame, so the last motion frames do not read as returns
        returned = [None] + [2.0] * 19 + [2.0, 3.0] + [2.0] * 19 + [60.0, 70.0, 65.0, 50.0, 45.0] + [2.0] * 18
        found, _, _ = review_film.spikes(values, 12.0, 12.0, returned, 0.5)
        self.assertEqual([row["frame"] for row in found], [21])
        # a cut is one loud frame between quiet ones that does not return; the flash at 21 returns and the fast move has loud neighbours
        values = values + [1.0] * 10 + [90.0] + [1.0] * 10
        returned = returned + [2.0] * 12 + [95.0] + [2.0] * 8
        cuts = review_film.scene_cuts(values, 40.0, returned, 0.5, 0.25)
        self.assertEqual([row["frame"] for row in cuts], [len(values) - 10])
        # a cut right after a scripted exposure toggle is the toggle on screen; the same cut with no toggle near it is unplanned
        frame = len(values) - 10
        toggles = [{"action": "exposure", "film_s": frame / 60.0 - 0.1, "utc": "x"}]
        unplanned, planned = review_film.split_planned_cuts(cuts, toggles, 60.0, 0.5)
        self.assertEqual((len(unplanned), len(planned)), (0, 1))
        self.assertEqual(planned[0]["toggle"]["action"], "exposure")
        unplanned, planned = review_film.split_planned_cuts(cuts, [{"action": "sky", "film_s": frame / 60.0 - 2.0, "utc": "x"}], 60.0, 0.5)
        self.assertEqual((len(unplanned), len(planned)), (1, 0))
        unplanned, planned = review_film.split_planned_cuts(cuts, [{"action": "frame", "film_s": frame / 60.0 + 0.2, "utc": "x"}], 60.0, 0.5)
        self.assertEqual((len(unplanned), len(planned)), (1, 0), "a cut before its toggle is not explained by it without a lead")
        unplanned, planned = review_film.split_planned_cuts(cuts, [{"action": "frame", "film_s": frame / 60.0 + 0.2, "utc": "x"}], 60.0, 0.5, lead_s=0.25)
        self.assertEqual((len(unplanned), len(planned)), (0, 1), "the lead absorbs the clock skew between the activity stamp and the frame index")
        # a stall is a stretch during which the scene never left its reference frame
        stalled = [False] * 30 + [True] * 45 + [False] * 10 + [True] * 10
        runs = review_film.stall_runs(stalled, 60.0, 0.5)
        self.assertEqual(len(runs), 1)
        self.assertAlmostEqual(runs[0]["duration_s"], 0.75)

    def test_chapter_windows_and_fps_per_chapter(self):
        start = datetime(2026, 9, 20, 1, 0, 0, tzinfo=UTC)
        timeline = [
            {"chapter": 0, "id": "a", "title": "A", "utc_start": "2026-09-20T01:00:05+00:00", "utc_end": "2026-09-20T01:00:15+00:00"},
            {"chapter": 1, "id": "b", "title": "B", "utc_start": "2026-09-20T01:00:15+00:00"},
        ]
        chapters = review_film.chapter_windows(timeline, start)
        self.assertEqual(chapters[0]["film_start_s"], 5.0)
        self.assertEqual(chapters[0]["film_end_s"], 15.0)
        self.assertIsNone(chapters[1]["film_end_s"])
        samples = [
            {"recording_elapsed_s": 6.0, "state": {"diagnostics": {"render": {"fps": 58.0}}}},
            {"recording_elapsed_s": 10.0, "state": {"diagnostics": {"render": {"fps": 25.0}}}},
            {"recording_elapsed_s": 20.0, "state": {"diagnostics": {"render": {"fps": 61.0}}}},
            {"recording_elapsed_s": 22.0, "state": {"diagnostics": {}}},
        ]
        rows = review_film.fps_per_chapter(samples, chapters, 30.0)
        self.assertEqual(rows[0]["samples"], 2)
        self.assertEqual(rows[0]["min"], 25.0)
        self.assertFalse(rows[0]["meets_floor"])
        self.assertEqual(rows[1]["samples"], 1)
        self.assertTrue(rows[1]["meets_floor"])

    def test_sky_and_playback_reviews_read_the_timeline_and_the_state_samples(self):
        sky = lambda role, camera, enhanced, observed=None: {
            "role": role,
            "expected": {"camera": camera, "enhanced_sky": enhanced},
            "observed": observed or {"camera": camera, "enhanced_sky": enhanced},
        }
        timeline = [
            {"chapter": 0, "id": "out", "sky": sky("zoomed_out", "dark_sky", True)},
            {"chapter": 1, "id": "arrive", "sky": sky("planet", "daylight", False)},
            {"chapter": 2, "id": "compare", "sky": sky("planet_compare", "dark_sky", True)},
        ]
        declarations = [{"id": row["id"], "role": row["sky"]["role"], **row["sky"]["expected"]} for row in timeline]
        script = {"sky_states": declarations}
        result = review_film.sky_review(timeline, script)
        self.assertEqual(result["problems"], [])
        self.assertEqual(result["roles"], {"zoomed_out": 1, "planet": 1, "planet_compare": 1})
        drifted = [dict(row) for row in timeline]
        drifted[1]["sky"] = sky("planet", "daylight", False, observed={"camera": "dark_sky", "enhanced_sky": False})
        self.assertTrue(any("ended under" in p for p in review_film.sky_review(drifted, script)["problems"]))
        only_day = [{"chapter": 0, "id": "a", "sky": sky("planet", "daylight", False)}]
        self.assertTrue(any("order and count" in p for p in review_film.sky_review(only_day, script)["problems"]))
        mission = {"sky_states": declarations[:2]}
        self.assertEqual(review_film.sky_review(timeline[:2], mission)["problems"], [])
        self.assertTrue(any("order and count" in p for p in review_film.sky_review(timeline[:2], script)["problems"]))
        self.assertTrue(review_film.sky_review(timeline)["problems"], "without a declared script no sky contract is accepted")
        self.assertIn("not exercised", review_film.sky_review([{"chapter": 0, "id": "legacy"}])["problems"][0])
        samples = [
            {"recording_elapsed_s": 1.0, "state": {"rate_s_s": 1.0}},
            {"recording_elapsed_s": 6.0, "state": {"rate_s_s": 3600.0}},
            {"recording_elapsed_s": 9.0, "state": {"rate_s_s": 3600.0}},
            {"recording_elapsed_s": 12.0, "state": {"rate_s_s": 86400.0}},
        ]
        playback = review_film.playback_review(samples, 5.0, {"rate_s_per_s": 3600.0, "label": "Coast hour/s"})
        self.assertEqual(playback["samples"], 3, "samples before the first chapter opened are not judged")
        self.assertEqual(playback["off_rate_samples"], [12.0])
        self.assertEqual(len(playback["problems"]), 1)
        self.assertEqual(review_film.playback_review(samples, 5.0, None)["problems"], ["film script declares no playback rate"])

    def test_region_box_falls_back_to_the_whole_frame_without_a_layout(self):
        self.assertEqual(review_film.region_box(None, None, 0.125, (180, 320)), (0, 0, 320, 180))
        layout = {"windows": {"viewport": {"x": 40.0, "y": 60.0, "width": 1600.0, "height": 1000.0}}}
        box = review_film.region_box(layout, {"x": 0, "y": 0}, 0.125, (180, 320))
        self.assertEqual(box, (5, 7, 205, 132))


if __name__ == "__main__":
    unittest.main()
