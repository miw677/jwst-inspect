"""Verify owned resource accounting and reversible native CPU-affinity changes."""

import asyncio
import copy
import getpass
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from observatory.common import atomic_json, sha256
from observatory.profiling import (
    DeliveredFrames,
    OwnedAffinity,
    _native_profile,
    affinity_ladder,
    attribute_presentation_limit,
    invariant_changes,
    parse_gpu_xml,
    presentation_bottleneck,
    profile_exit_status,
    profile_view_identity,
    same_render_value,
    validate_profile_view,
)


class ProfilingTests(unittest.TestCase):
    def test_owner_cancellation_is_separate_from_errors_and_scene_changes(self):
        self.assertEqual(profile_exit_status(asyncio.CancelledError("owner stopped measurement"), None), "cancelled")
        self.assertEqual(profile_exit_status(asyncio.CancelledError(), {"camera": "changed"}), "cancelled")
        self.assertEqual(profile_exit_status(RuntimeError("camera changed"), {"camera": "changed"}), "deferred")
        self.assertEqual(profile_exit_status(RuntimeError("profiling host requested cancellation"), None), "failed")
        self.assertEqual(profile_exit_status(OSError("counter read failed"), None), "failed")

    def test_ladder_is_allocated_and_distinct(self):
        points = affinity_ladder([10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32], [0.25, 0.5, 1])
        self.assertEqual(list(map(len, points)), [3, 6, 12])
        self.assertTrue(all(set(point) <= set(points[-1]) for point in points))

    def test_degenerate_ladder_is_rejected(self):
        for allowed, fractions in (([1, 2], [0.25, 0.5, 1]), ([1, 2, 3], [0.8, 0.9, 1]), ([1, 2, 3, 4], [-1, 0.5, 1])):
            with self.assertRaises(ValueError):
                affinity_ladder(allowed, fractions)

    def test_graphics_and_compute_memory_excludes_other_users(self):
        document = "<nvidia_smi_log><gpu><processes>"
        for pid, kind, memory in ((10, "G", 400), (10, "C", 400), (11, "C", 100), (99, "G", 12000)):
            document += f"<process_info><pid>{pid}</pid><type>{kind}</type><used_memory>{memory} MiB</used_memory></process_info>"
        document += "</processes><utilization><gpu_util>90 %</gpu_util></utilization></gpu></nvidia_smi_log>"
        result = parse_gpu_xml(document, [10, 11])
        self.assertEqual(result["gpu_memory_used_mib"], 500)
        self.assertEqual(result["gpu_utilization_percent"], 90)
        self.assertIn("co-tenants", result["gpu_utilization_scope"])

    def test_missing_owned_memory_is_not_zero_measurement(self):
        document = "<nvidia_smi_log><gpu><processes/><utilization><gpu_util>10 %</gpu_util></utilization></gpu></nvidia_smi_log>"
        with self.assertRaisesRegex(ValueError, "no owned"):
            parse_gpu_xml(document, [10])

    def test_unavailable_graphics_memory_is_rejected(self):
        document = "<nvidia_smi_log><gpu><processes><process_info><pid>10</pid><used_memory>N/A</used_memory></process_info></processes><utilization><gpu_util>10 %</gpu_util></utilization></gpu></nvidia_smi_log>"
        with self.assertRaisesRegex(ValueError, "unavailable"):
            parse_gpu_xml(document, [10])

    def test_affinity_restores_each_thread_exactly(self):
        original = {10: {1, 2, 3, 4}, 11: {2, 3}, 20: {1, 2, 3, 4}}
        actual = {tid: set(value) for tid, value in original.items()}

        def children(path):
            pid = int(path.parts[2])
            return [Path(str(tid)) for tid in ({10: [10, 11], 20: [20]}[pid])]

        with (
            patch.object(OwnedAffinity, "start", side_effect=lambda pid: str(pid)),
            patch("pathlib.Path.iterdir", children),
            patch("os.sched_getaffinity", side_effect=lambda tid: actual[tid]),
            patch("os.sched_setaffinity", side_effect=lambda tid, cpus: actual.__setitem__(tid, set(cpus))),
        ):
            owner = OwnedAffinity([10, 20], allowed_cpu_ids=[1, 2, 3, 4])
            owner.apply([1, 2])
            self.assertTrue(all(value == {1, 2} for value in actual.values()))
            owner.restore()
            self.assertEqual(actual, original)

    def test_cpu_set_escape_is_rejected(self):
        with (
            patch.object(OwnedAffinity, "start", return_value="start"),
            patch("pathlib.Path.iterdir", return_value=[Path("10")]),
            patch("os.sched_getaffinity", return_value={1, 2, 3}),
            patch("os.sched_setaffinity") as mutate,
        ):
            owner = OwnedAffinity([10], allowed_cpu_ids=[1, 2, 3])
            with self.assertRaisesRegex(RuntimeError, "outside"):
                owner.apply([99])
            mutate.assert_not_called()

    def test_injected_native_collector_is_self_contained_syntax(self):
        source = (
            "import asyncio\n"
            + inspect.getsource(parse_gpu_xml)
            + "\n"
            + inspect.getsource(same_render_value)
            + "\n"
            + inspect.getsource(DeliveredFrames)
            + "\n"
            + inspect.getsource(invariant_changes)
            + "\n"
            + inspect.getsource(profile_view_identity)
            + "\n"
            + inspect.getsource(validate_profile_view)
            + "\n"
            + inspect.getsource(profile_exit_status)
            + "\n"
            + inspect.getsource(_native_profile)
        )
        compile(source, "<native-profile>", "exec")

    def test_delivered_frames_count_events_without_assuming_contiguous_ids(self):
        counter = DeliveredFrames()
        for frame_id, stamp in ((100, 1.0), (102, 2.0), (102, 3.0), (106, 4.0)):
            counter.observe(frame_id, stamp)
        self.assertEqual(counter.count, 3)
        self.assertEqual(counter.callbacks, 4)
        self.assertEqual([row["renderer_frame_id"] for row in counter.events], [100, 102, 106])
        self.assertIsNone(counter.error)
        counter.observe(99, 5.0)
        self.assertIn("reversed", counter.error)

    def test_workload_change_report_names_changed_components(self):
        changes = invariant_changes({"camera": [[1.0, 2.0]], "state": "same", "playing": False}, {"camera": [[1.0, 3.0]], "state": "same", "playing": False})
        self.assertEqual(set(changes), {"camera"})
        self.assertEqual(changes["camera"]["after"], [[1.0, 3.0]])

    def test_profile_view_cannot_silently_change_or_be_omitted(self):
        view = {"state": "physical-state-hash", "et": 12.0, "camera": [[1.0, 2.0]], "origin_m": [0.0, 0.0, 0.0]}
        validate_profile_view(copy.deepcopy(view), view)
        with self.assertRaisesRegex(RuntimeError, "lacks a bound view"):
            validate_profile_view(None, view)
        for key, replacement in (("state", "changed-state"), ("et", 13.0), ("camera", [[1.0, 3.0]]), ("origin_m", [1.0, 0.0, 0.0])):
            changed = {**view, key: replacement}
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, key):
                validate_profile_view(view, changed)

    def test_native_tuple_and_recorded_json_array_match(self):
        actual = {"tone": {"curve": (1.0, 2.0, 3.0)}, "enabled": True}
        recorded = {"enabled": True, "tone": {"curve": [1.0, 2.0, 3.0]}}
        self.assertTrue(same_render_value(actual, recorded))
        self.assertFalse(same_render_value(actual, {"tone": {"curve": [1.0, 2.0, 4.0]}, "enabled": True}))
        self.assertFalse(same_render_value(actual, {"tone": {"curve": [1.0, 2.0, 3.0]}, "enabled": False}))

    def pacing_fixture(self):
        pacing = {
            "/app/runLoops/present": {"rateLimitEnabled": True, "rateLimitFrequency": 60, "rateLimitUseBusyLoop": False},
            "/app/runLoops/main/syncToPresent": True,
            "/app/runLoops/rendering_0/syncToPresent": True,
        }
        workload = {"sha256": "a" * 64, "components": {"render_quality": copy.deepcopy(pacing)}}
        samples = [{"elapsed_s": 0.0, "frame_number": 0}, {"elapsed_s": 60.0, "frame_number": 3540}]
        return pacing, workload, samples

    def test_presentation_attribution_requires_bound_real_cap(self):
        pacing, workload, samples = self.pacing_fixture()
        result = presentation_bottleneck(samples, pacing, workload, 0.05)
        self.assertEqual(result["attribution"], "presentation_rate_limit")
        self.assertEqual(result["evidence"]["measured_render_fps"], 59.0)
        self.assertEqual(result["evidence"]["workload_sha256"], workload["sha256"])
        for change in ("disabled", "unsynchronized", "different_cap", "below_cap", "missing"):
            observed, bound, data = copy.deepcopy((pacing, workload, samples))
            if change == "disabled":
                observed["/app/runLoops/present"]["rateLimitEnabled"] = False
                bound["components"]["render_quality"] = copy.deepcopy(observed)
            elif change == "unsynchronized":
                observed["/app/runLoops/main/syncToPresent"] = False
                bound["components"]["render_quality"] = copy.deepcopy(observed)
            elif change == "different_cap":
                observed["/app/runLoops/present"]["rateLimitFrequency"] = 59
            elif change == "below_cap":
                data[-1]["frame_number"] = 1800
            else:
                del observed["/app/runLoops/present"]
            with self.subTest(change=change):
                self.assertIsNone(presentation_bottleneck(data, observed, bound, 0.05))

    def test_presentation_attribution_requires_flat_final_cpu_points(self):
        pacing, workload, samples = self.pacing_fixture()
        scratch = Path(os.environ.get("OBS_TEST_SCRATCH", f"/data/scratch/{getpass.getuser()}"))
        with tempfile.TemporaryDirectory(prefix="observatory-profiling-test-", dir=scratch) as temporary:
            directory = Path(temporary)
            refs = []
            for index, fps in enumerate((40.0, 59.0, 60.0)):
                path = directory / f"point-{index}.json"
                atomic_json(
                    path,
                    {
                        "knobs": {"effective_cpu_count": 3 * (index + 1)},
                        "samples": [{"elapsed_s": 0.0, "frame_number": 0}, {"elapsed_s": 60.0, "frame_number": int(fps * 60)}],
                        "pacing_observations": pacing,
                    },
                )
                refs.append({"evidence_path": str(path), "sha256": sha256(path)})
            evaluated = attribute_presentation_limit(refs, workload, 0.05)
            self.assertEqual(evaluated[0], refs[0])
            self.assertNotEqual(evaluated[-1], refs[-1])
            self.assertNotIn("bottleneck", json.loads(Path(refs[-1]["evidence_path"]).read_text()))
            proof = json.loads(Path(evaluated[-1]["evidence_path"]).read_text())
            self.assertEqual(proof["measurement_source"], refs[-1])
            path = Path(refs[-1]["evidence_path"])
            raw = json.loads(path.read_text())
            raw["samples"][-1]["frame_number"] = 4500
            atomic_json(path, raw)
            refs[-1]["sha256"] = sha256(path)
            self.assertEqual(attribute_presentation_limit(refs, workload, 0.05), refs)


if __name__ == "__main__":
    unittest.main()
