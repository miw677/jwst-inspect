"""Reject unsupported native-launch acceptance while preserving measured six-shard choices."""

import copy
import getpass
import hashlib
import json
import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from datetime import timezone  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.common import atomic_json, sha256
from observatory.performance import evaluate_profile, measured_cpu_bottleneck, validate_profile, workload_identity
from observatory.readiness import validate_operating_point


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(os.environ.get("OBS_TEST_SCRATCH", f"/data/scratch/{getpass.getuser()}"))
        self.temp = tempfile.TemporaryDirectory(prefix="observatory-performance-test-", dir=scratch)
        self.directory = Path(self.temp.name)
        self.now = datetime(2026, 9, 18, 20, 0, tzinfo=UTC)
        self.components = dict.fromkeys(
            ("runtime_image_sha256", "source_runtime_sha256", "scene_sha256", "dependencies_sha256", "configuration_sha256"), "a" * 64
        )
        self.components.update(
            gpu_uuid="fixture-gpu",
            shards=6,
            allocated_cpus=12,
            memory_limit_mib=32000,
            gpu_budget_mib=16000,
            allowed_cpu_ids=list(range(12)),
            resolution=[2560, 1440],
            renderer="RaytracedLighting",
            render_quality={"fixture_setting": True},
        )
        values = dict(
            min_ladder_points=3,
            min_elapsed_s=30,
            min_frame_advances=10,
            min_samples=4,
            min_render_fps=10,
            min_gpu_utilization_percent=80,
            min_vram_headroom_fraction=0.1,
            min_ram_headroom_fraction=0.1,
            plateau_relative_gain=0.05,
            max_sample_gap_s=11,
            max_evidence_age_s=3600,
        )
        self.protocol = {
            key: {"value": value, "source": "protocol", "evidence": "isolated CPU-only acceptance-contract fixture"} for key, value in values.items()
        }
        self.components["performance_protocol_sha256"] = hashlib.sha256(json.dumps(self.protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.workload = workload_identity(self.components)
        self.references = []
        for index, (count, fps) in enumerate(((3, 10), (6, 20), (12, 20))):
            started = self.now - timedelta(minutes=3 - index)
            payload = {
                "schema": "observatory-performance-point-v1",
                "point_id": f"point-{index}",
                "session": "fixture-session",
                "workload_sha256": self.workload["sha256"],
                "started_utc": started.isoformat(),
                "completed_utc": (started + timedelta(seconds=30)).isoformat(),
                "knobs": {"effective_cpu_count": count, "affinity": list(range(count))},
                "correctness": dict.fromkeys(
                    ("ready", "stage_matches", "session_matches", "physical_state_unchanged", "render_settings_unchanged", "affinity_applied"), True
                ),
                "samples": [
                    {
                        "elapsed_s": second,
                        "frame_number": index * 1000 + fps * second,
                        "gpu_memory_used_mib": 1000,
                        "gpu_utilization_percent": 90,
                        "process_rss_mib": 2000,
                    }
                    for second in (0, 10, 20, 30)
                ],
            }
            payload["native_identity"] = {"session": payload["session"], "pid": 42, "physics_worker": {"pid": 43}}
            for sample in payload["samples"]:
                stamp = int((started + timedelta(seconds=sample["elapsed_s"])).timestamp() * 1000000)
                sample["owned_gpu_utilization"] = {
                    "schema": "observatory-owned-gpu-utilization-v1",
                    "source": "nvmlDeviceGetProcessUtilization",
                    "session": payload["session"],
                    "gpu_uuid": self.components["gpu_uuid"],
                    "sampled_at_unix_us": stamp,
                    "process_samples": [{"pid": 42, "timeStamp": stamp, "smUtil": 90, "memUtil": 20, "encUtil": 0, "decUtil": 0}],
                }
            path = self.directory / f"point-{index}.json"
            atomic_json(path, payload)
            self.references.append({"evidence_path": str(path), "sha256": sha256(path)})

    def tearDown(self):
        self.temp.cleanup()

    def change_point(self, index, update):
        path = Path(self.references[index]["evidence_path"])
        payload = json.loads(path.read_text())
        update(payload)
        atomic_json(path, payload)
        self.references[index]["sha256"] = sha256(path)

    def evaluate(self):
        return evaluate_profile(self.references, self.workload, self.protocol, self.now)

    def activity(self, point, percent):
        for sample in point["samples"]:
            sample["gpu_utilization_percent"] = percent
            sample["owned_gpu_utilization"]["process_samples"][0]["smUtil"] = percent

    def update_protocol(self, **values):
        for key, value in values.items():
            self.protocol[key]["value"] = value
        self.components["performance_protocol_sha256"] = hashlib.sha256(json.dumps(self.protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.workload = workload_identity(self.components)
        for index in range(len(self.references)):
            self.change_point(index, lambda point: point.update(workload_sha256=self.workload["sha256"]))

    def presentation_fixture(self, enabled=True, cap=20, synchronized=True):
        settings = {
            "/app/runLoops/present": {"rateLimitEnabled": enabled, "rateLimitFrequency": cap, "rateLimitUseBusyLoop": False},
            "/app/runLoops/main/syncToPresent": synchronized,
            "/app/runLoops/rendering_0/syncToPresent": synchronized,
        }
        self.components["render_quality"].update(settings)
        self.workload = workload_identity(self.components)
        for index in range(3):
            self.change_point(index, lambda point: point.update(workload_sha256=self.workload["sha256"], pacing_observations=settings))
            self.change_point(index, lambda point: self.activity(point, 10))
        proof = {
            "schema": "observatory-present-cap-evidence-v1",
            "settings": settings,
            "cap_hz": cap,
            "measured_render_fps": 20.0,
            "relative_difference": abs(20.0 - cap) / cap if cap else 0.0,
            "workload_sha256": self.workload["sha256"],
        }
        for index in (1, 2):
            self.change_point(
                index, lambda point: point.update(bottleneck={"kind": "client_starved", "attribution": "presentation_rate_limit", "evidence": proof})
            )

    def cpu_fixture(self, main_busy=0.95, allocation_busy=None):
        self.protocol["min_cpu_busy_fraction"] = {"value": 0.9, "source": "protocol", "evidence": "isolated CPU-only admission threshold fixture"}
        self.update_protocol()
        for index in range(len(self.references)):

            def add(point):
                self.activity(point, 10)
                count = point["knobs"]["effective_cpu_count"]
                started = datetime.fromisoformat(point["started_utc"]).timestamp()
                for sample in point["samples"]:
                    elapsed = sample["elapsed_s"]
                    sample.update(
                        cpu_counter_observed_unix_s=started + elapsed,
                        cpu_clock_ticks_per_second=100,
                        cpu_counter_scope={"source": "procfs", "owned_process_ids": [42, 43], "main_process_id": 42, "main_thread_id": 42},
                        process_cpu_s=100 + elapsed * (allocation_busy * count if allocation_busy is not None else main_busy),
                        main_thread_cpu_s=50 + elapsed * main_busy,
                    )
                proof = measured_cpu_bottleneck(point, self.workload, self.protocol)
                if proof is not None:
                    point["bottleneck"] = proof

            self.change_point(index, add)

    def test_six_shard_ladder_selects_measured_saturation_without_science_claim(self):
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "GO")
        self.assertEqual(verdict["operating_point"]["effective_cpu_count"], 6)
        self.assertEqual(verdict["workload"]["components"]["shards"], 6)
        self.assertEqual(verdict["science_acceptance"], "pending")
        self.assertEqual(validate_profile(verdict, self.workload, self.now), verdict["operating_point"])

    def test_identity_is_deterministic_and_binds_all_inputs(self):
        self.assertEqual(workload_identity(dict(reversed(list(self.components.items())))), self.workload)
        for key, value in [
            ("shards", 7),
            ("renderer", "PathTracing"),
            ("resolution", [1440, 900]),
            ("scene_sha256", "b" * 64),
            ("runtime_image_sha256", "b" * 64),
            ("render_quality", {"fixture_setting": False}),
        ]:
            changed = dict(self.components, **{key: value})
            with self.subTest(key=key):
                self.assertNotEqual(workload_identity(changed)["sha256"], self.workload["sha256"])

    def test_partial_identity_is_refused(self):
        with self.assertRaisesRegex(ValueError, "lacks identity"):
            workload_identity({"gpu_uuid": "fixture-gpu"})

    def test_wrong_workload_identity_is_refused(self):
        self.change_point(1, lambda point: point.update(workload_sha256="b" * 64))
        with self.assertRaisesRegex(ValueError, "different workload"):
            self.evaluate()

    def test_duplicate_reference_is_refused(self):
        self.references[1] = self.references[0]
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.evaluate()

    def test_repeated_cpu_count_is_refused_even_with_distinct_receipts(self):
        self.change_point(1, lambda point: point.update(knobs={"effective_cpu_count": 3, "affinity": [0, 1, 2]}))
        with self.assertRaisesRegex(ValueError, "repeats the same operating point"):
            self.evaluate()

    def test_changed_evidence_is_refused(self):
        Path(self.references[0]["evidence_path"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "absent or changed"):
            self.evaluate()

    def test_stale_evidence_is_refused(self):
        with self.assertRaisesRegex(ValueError, "stale"):
            evaluate_profile(self.references, self.workload, self.protocol, self.now + timedelta(hours=2))

    def test_overlapping_measurement_intervals_are_refused(self):
        first = json.loads(Path(self.references[0]["evidence_path"]).read_text())
        self.change_point(1, lambda point: point.update(started_utc=first["started_utc"], completed_utc=first["completed_utc"]))
        self.change_point(1, lambda point: [sample.pop("owned_gpu_utilization") for sample in point["samples"]])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.evaluate()

    def test_mixed_native_sessions_are_refused(self):
        self.change_point(1, lambda point: point.update(session="unrelated-session"))
        self.change_point(1, lambda point: [sample.pop("owned_gpu_utilization") for sample in point["samples"]])
        with self.assertRaisesRegex(ValueError, "mixes native sessions"):
            self.evaluate()

    def test_replayed_frame_interval_in_different_receipt_is_refused(self):
        self.change_point(1, lambda point: [sample.update(frame_number=sample["frame_number"] - 1000) for sample in point["samples"]])
        with self.assertRaisesRegex(ValueError, "reuses or resets"):
            self.evaluate()

    def test_no_rendered_frame_progress_cannot_be_reported_as_go(self):
        for index in range(3):
            self.change_point(index, lambda point: [sample.update(frame_number=100, render_fps=1000) for sample in point["samples"]])
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "NO_GO")
        self.assertTrue(all(point["render_fps"] == 0 for point in verdict["ladder"]))

    def test_frame_counter_reset_is_refused(self):
        self.change_point(0, lambda point: point["samples"][-1].update(frame_number=0))
        with self.assertRaisesRegex(ValueError, "non-monotonic"):
            self.evaluate()

    def test_gpu_budget_failure_prevents_go(self):
        for index in range(3):
            self.change_point(index, lambda point: [sample.update(gpu_memory_used_mib=15000) for sample in point["samples"]])
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")

    def test_wrong_stage_readiness_prevents_go(self):
        for index in range(3):
            self.change_point(index, lambda point: point["correctness"].update(stage_matches=False))
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")

    def test_low_utilization_needs_flat_ladder_and_bottleneck(self):
        for index in range(3):
            self.change_point(index, lambda point: self.activity(point, 30))
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")
        self.cpu_fixture()
        self.assertEqual(self.evaluate()["verdict"], "GO")

    def test_busy_slower_point_cannot_displace_faster_valid_output(self):
        for index, (fps, activity) in enumerate(((28, 19), (18, 99), (56, 16))):
            self.change_point(index, lambda point, value=activity: self.activity(point, value))
            self.change_point(
                index,
                lambda point, value=fps, offset=index * 10000: [
                    sample.update(frame_number=offset + int(sample["elapsed_s"] * value)) for sample in point["samples"]
                ],
            )
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "NO_GO")
        self.assertIsNone(verdict["operating_point"])
        self.assertEqual(verdict["best_valid_render_fps"], 56)
        self.assertTrue(verdict["ladder"][1]["utilization_or_measured_plateau"])
        self.assertFalse(verdict["ladder"][1]["checks"]["throughput_nonregression"])
        # the fastest valid point is named as the candidate and the missed activity floor is the recorded under-utilization finding
        self.assertEqual(verdict["under_utilization"]["candidate"]["point_id"], "point-2")
        self.assertEqual(verdict["under_utilization"]["render_fps"], 56)
        self.assertFalse(verdict["under_utilization"]["ladder_flat"])

    def test_best_valid_output_wins_when_its_owned_activity_is_proven(self):
        self.change_point(2, lambda point: [sample.update(frame_number=2000 + int(sample["elapsed_s"] * 30)) for sample in point["samples"]])
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "GO")
        self.assertEqual(verdict["operating_point"]["effective_cpu_count"], 12)

    def test_invalid_fastest_point_does_not_define_valid_throughput(self):
        self.change_point(
            2, lambda point: [sample.update(frame_number=2000 + int(sample["elapsed_s"] * 60), gpu_memory_used_mib=16000) for sample in point["samples"]]
        )
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "GO")
        self.assertEqual(verdict["best_valid_render_fps"], 20)
        self.assertEqual(verdict["operating_point"]["effective_cpu_count"], 6)

    def test_whole_device_activity_cannot_certify_the_owned_workload(self):
        for index in range(3):
            self.change_point(index, lambda point: [sample.pop("owned_gpu_utilization") for sample in point["samples"]])
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "NO_GO")
        self.assertTrue(all(row["median_gpu_utilization_percent"] == 90 for row in verdict["ladder"]))
        self.assertTrue(all(row["median_owned_gpu_utilization_percent"] is None for row in verdict["ladder"]))

    def test_cotenant_busy_device_cannot_replace_low_owned_activity(self):
        for index in range(3):
            self.change_point(index, lambda point: self.activity(point, 10))
            self.change_point(index, lambda point: [sample.update(gpu_utilization_percent=100) for sample in point["samples"]])
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")

    def test_owned_process_utilization_is_not_summed(self):
        for index in range(3):
            self.change_point(index, lambda point: self.activity(point, 50))
            self.change_point(
                index,
                lambda point: [
                    sample["owned_gpu_utilization"]["process_samples"].append(dict(sample["owned_gpu_utilization"]["process_samples"][0], pid=43))
                    for sample in point["samples"]
                ],
            )
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "NO_GO")
        self.assertTrue(all(row["median_owned_gpu_utilization_percent"] == 50 for row in verdict["ladder"]))

    def test_owned_counter_rejects_unrelated_process(self):
        self.change_point(0, lambda point: point["samples"][0]["owned_gpu_utilization"]["process_samples"][0].update(pid=999))
        with self.assertRaisesRegex(ValueError, "unrelated or repeated process"):
            self.evaluate()

    def test_owned_counter_rejects_other_device_and_session(self):
        for field in ("gpu_uuid", "session"):
            with self.subTest(field=field):
                original = json.loads(Path(self.references[0]["evidence_path"]).read_text())
                self.change_point(0, lambda point: point["samples"][0]["owned_gpu_utilization"].update({field: "unrelated"}))
                with self.assertRaises(ValueError):
                    self.evaluate()
                self.change_point(0, lambda point: point.update(original))

    def test_owned_counter_rejects_reused_or_old_timestamp(self):
        for stale in (False, True):
            with self.subTest(stale=stale):
                original = json.loads(Path(self.references[0]["evidence_path"]).read_text())
                self.change_point(
                    0,
                    lambda point: point["samples"][1]["owned_gpu_utilization"]["process_samples"][0].update(
                        timeStamp=point["samples"][0]["owned_gpu_utilization"]["process_samples"][0]["timeStamp"] - (12000000 if stale else 0)
                    ),
                )
                with self.assertRaisesRegex(ValueError, "stale"):
                    self.evaluate()
                self.change_point(0, lambda point: point.update(original))

    def test_owned_counter_freshness_is_bound_to_real_query(self):
        for offset in (-12000000, 1):
            with self.subTest(offset=offset):
                original = json.loads(Path(self.references[0]["evidence_path"]).read_text())
                self.change_point(
                    0,
                    lambda point: point["samples"][0]["owned_gpu_utilization"]["process_samples"][0].update(
                        timeStamp=point["samples"][0]["owned_gpu_utilization"]["sampled_at_unix_us"] + offset
                    ),
                )
                with self.assertRaisesRegex(ValueError, "stale or newer"):
                    self.evaluate()
                self.change_point(0, lambda point: point.update(original))

    def test_sparse_owned_counters_can_pass_with_complete_cadence_coverage(self):
        self.update_protocol(min_samples=3)
        for index in range(3):
            self.change_point(index, lambda point: point["samples"][0].update(owned_gpu_utilization=None))
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "GO")
        self.assertTrue(all(row["median_owned_gpu_utilization_percent"] == 90 for row in verdict["ladder"]))

    def test_sparse_owned_counters_cannot_hide_a_long_gap(self):
        self.update_protocol(min_samples=3)
        for index in range(3):
            self.change_point(index, lambda point: point["samples"][1].update(owned_gpu_utilization=None))
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "NO_GO")
        self.assertTrue(all(row["median_owned_gpu_utilization_percent"] is None for row in verdict["ladder"]))

    def test_missing_owned_counter_coverage_is_not_zero_or_a_pass(self):
        for index in range(3):
            self.change_point(index, lambda point: point["samples"][1].update(owned_gpu_utilization=None))
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "NO_GO")
        self.assertTrue(all(row["median_owned_gpu_utilization_percent"] is None for row in verdict["ladder"]))

    def test_bottleneck_does_not_waive_rising_ladder(self):
        for index in range(3):
            self.change_point(index, lambda point: self.activity(point, 30))
        self.cpu_fixture()
        self.change_point(2, lambda point: point.update(samples=[dict(row, frame_number=2000 + row["elapsed_s"] * 40) for row in point["samples"]]))
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")

    def test_incorrect_final_point_cannot_prove_plateau(self):
        for index in range(3):
            self.change_point(index, lambda point: self.activity(point, 30))
        self.cpu_fixture()
        self.change_point(2, lambda point: point["correctness"].update(render_settings_unchanged=False))
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")

    def test_cpu_saturation_requires_point_specific_proof_at_both_plateau_points(self):
        self.cpu_fixture()
        self.change_point(1, lambda point: point.pop("bottleneck"))
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")

    def test_owned_main_thread_saturation_can_explain_flat_low_gpu_activity(self):
        self.cpu_fixture()
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "GO")
        self.assertEqual(verdict["operating_point"]["effective_cpu_count"], 6)
        self.assertEqual(verdict["ladder"][1]["bottleneck"]["attribution"], "main_thread_saturation")
        validate_profile(verdict, self.workload, self.now)

    def test_owned_allocated_cpu_saturation_can_explain_flat_low_gpu_activity(self):
        self.cpu_fixture(main_busy=0.2, allocation_busy=0.95)
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "GO")
        self.assertEqual(verdict["ladder"][1]["bottleneck"]["attribution"], "allocation_cpu_saturation")

    def test_unsaturated_owned_cpu_counters_do_not_create_attribution(self):
        self.cpu_fixture(main_busy=0.3, allocation_busy=0.4)
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")
        self.assertTrue(all("bottleneck" not in json.loads(Path(ref["evidence_path"]).read_text()) for ref in self.references))

    def test_free_text_cpu_bottleneck_cannot_waive_activity_floor(self):
        for index in range(3):
            self.change_point(index, lambda point: self.activity(point, 10))
        self.change_point(2, lambda point: point.update(bottleneck={"kind": "cpu_bound", "evidence": "CPU busy"}))
        with self.assertRaisesRegex(ValueError, "retained saturated owned-process counters"):
            self.evaluate()

    def test_unsupported_bottleneck_cannot_waive_activity_floor(self):
        for kind in ("memory_bound", "io_bound", "launch_bound_eager"):
            for index in range(3):
                self.change_point(index, lambda point: self.activity(point, 10))
                self.change_point(index, lambda point: point.update(bottleneck={"kind": kind, "evidence": "unverified label"}))
            self.assertEqual(self.evaluate()["verdict"], "NO_GO")

    def test_cpu_proof_requires_observation_timestamps_and_counter_scope(self):
        for key in ("cpu_counter_observed_unix_s", "cpu_clock_ticks_per_second", "cpu_counter_scope"):
            self.cpu_fixture()
            self.change_point(2, lambda point: point["samples"][0].pop(key))
            with self.assertRaisesRegex(ValueError, "retained saturated owned-process counters"):
                self.evaluate()

    def test_cpu_counter_resets_and_impossible_thread_usage_are_refused(self):
        for replacement in (0.0, 1000.0):
            self.cpu_fixture()
            self.change_point(2, lambda point: point["samples"][-1].update(main_thread_cpu_s=replacement))
            with self.assertRaisesRegex(ValueError, "reset|capacity"):
                self.evaluate()

    def test_cpu_counter_unrelated_pid_and_main_tid_are_refused(self):
        for field, value in (("owned_process_ids", [42, 999]), ("main_thread_id", 43)):
            self.cpu_fixture()
            self.change_point(2, lambda point: point["samples"][0]["cpu_counter_scope"].update({field: value}))
            with self.assertRaisesRegex(ValueError, "counter scope"):
                self.evaluate()

    def test_cpu_counter_timing_cannot_inflate_busy_fraction(self):
        self.cpu_fixture()
        self.change_point(2, lambda point: point["samples"][1].update(cpu_counter_observed_unix_s=point["samples"][0]["cpu_counter_observed_unix_s"] + 0.1))
        with self.assertRaisesRegex(ValueError, "measurement gap|capacity"):
            self.evaluate()

    def test_cpu_proof_is_recomputed_instead_of_trusting_supplied_summary(self):
        self.cpu_fixture()
        self.change_point(2, lambda point: point["bottleneck"]["evidence"].update(main_thread_busy_fraction=1.0))
        with self.assertRaisesRegex(ValueError, "differs from its measured"):
            self.evaluate()

    def test_cpu_saturation_threshold_needs_sourced_protocol(self):
        self.cpu_fixture()
        self.protocol["min_cpu_busy_fraction"].pop("evidence")
        with self.assertRaisesRegex(ValueError, "min_cpu_busy_fraction lacks"):
            self.evaluate()

    def test_presentation_proof_is_not_transferred_to_an_unattributed_point(self):
        self.presentation_fixture()
        self.change_point(1, lambda point: point.pop("bottleneck"))
        self.assertEqual(self.evaluate()["verdict"], "NO_GO")

    def test_changed_floor_does_not_reuse_old_identity(self):
        self.protocol["min_render_fps"]["value"] = 1
        with self.assertRaisesRegex(ValueError, "protocol differs"):
            self.evaluate()

    def test_measured_native_presentation_limit_can_explain_flat_low_utilization(self):
        self.presentation_fixture()
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "GO")
        self.assertEqual(verdict["operating_point"]["effective_cpu_count"], 6)
        self.assertFalse(verdict["ladder"][0]["utilization_or_measured_plateau"])
        self.assertEqual(validate_profile(verdict, self.workload, self.now), verdict["operating_point"])

    def test_disabled_presentation_limit_cannot_explain_low_utilization(self):
        self.presentation_fixture(enabled=False)
        with self.assertRaisesRegex(ValueError, "enabled cap"):
            self.evaluate()

    def test_unsynchronized_native_loops_cannot_claim_presentation_bottleneck(self):
        self.presentation_fixture(synchronized=False)
        with self.assertRaisesRegex(ValueError, "synchronized native loops"):
            self.evaluate()

    def test_positive_presentation_limit_is_required(self):
        self.presentation_fixture(cap=0)
        with self.assertRaisesRegex(ValueError, "positive native rate limit"):
            self.evaluate()

    def test_low_frame_rate_cannot_claim_a_higher_presentation_limit(self):
        self.presentation_fixture(cap=60)
        with self.assertRaisesRegex(ValueError, "too far below"):
            self.evaluate()

    def test_presentation_proof_must_match_source_bound_settings(self):
        self.presentation_fixture()
        self.change_point(2, lambda point: point["bottleneck"]["evidence"]["settings"]["/app/runLoops/present"].update(rateLimitFrequency=60))
        with self.assertRaisesRegex(ValueError, "identified native settings"):
            self.evaluate()

    def test_presentation_proof_cannot_invent_render_fps(self):
        self.presentation_fixture()
        self.change_point(2, lambda point: point["bottleneck"]["evidence"].update(measured_render_fps=60))
        with self.assertRaisesRegex(ValueError, "measured native frame progression"):
            self.evaluate()

    def test_free_text_client_starved_reason_is_insufficient(self):
        self.change_point(2, lambda point: point.update(bottleneck={"kind": "client_starved", "evidence": "rate limited"}))
        with self.assertRaisesRegex(ValueError, "measured native presentation evidence"):
            self.evaluate()

    def attributed_fixture(self):
        self.presentation_fixture()
        reference = self.references[2].copy()
        path = Path(reference["evidence_path"])
        point = json.loads(path.read_text())
        raw = {key: value for key, value in point.items() if key != "bottleneck"}
        atomic_json(path, raw)
        reference["sha256"] = sha256(path)
        point["measurement_source"] = reference
        derived = path.with_suffix(".evaluated.json")
        atomic_json(derived, point)
        self.references[2] = {"evidence_path": str(derived), "sha256": sha256(derived)}
        return path

    def test_attribution_keeps_original_measurement_verifiable(self):
        self.attributed_fixture()
        verdict = self.evaluate()
        self.assertEqual(verdict["verdict"], "GO")
        validate_profile(verdict, self.workload, self.now)

    def test_changed_raw_measurement_invalidates_attributed_receipt(self):
        raw = self.attributed_fixture()
        raw.write_text("{}")
        with self.assertRaisesRegex(ValueError, "original performance measurement is absent or changed"):
            self.evaluate()

    def test_attribution_cannot_change_rendered_frame_measurement(self):
        self.attributed_fixture()
        self.change_point(2, lambda point: point["samples"][-1].update(frame_number=10000))
        with self.assertRaisesRegex(ValueError, "altered its original measurement"):
            self.evaluate()

    def test_attribution_requires_observed_pacing_for_measured_point(self):
        self.presentation_fixture()
        self.change_point(2, lambda point: point.pop("pacing_observations"))
        with self.assertRaisesRegex(ValueError, "identified native settings"):
            self.evaluate()

    def test_legacy_or_hand_labeled_go_is_refused(self):
        with self.assertRaisesRegex(ValueError, "legacy"):
            validate_profile({"schema": "observatory-performance-verdict-v1", "verdict": "GO"}, self.workload, self.now)
        verdict = self.evaluate()
        verdict["operating_point"]["effective_cpu_count"] = 12
        with self.assertRaisesRegex(ValueError, "differs from its measured evidence"):
            validate_profile(verdict, self.workload, self.now)

    def test_old_readiness_call_cannot_bypass_complete_identity(self):
        with self.assertRaisesRegex(ValueError, "complete runtime workload"):
            validate_operating_point({"verdict": "GO"}, "a" * 64, "fixture-gpu", 6, 12, [2560, 1440])

    def test_unsourced_protocol_is_refused(self):
        self.protocol["min_render_fps"].pop("evidence")
        with self.assertRaisesRegex(ValueError, "lacks evidence"):
            self.evaluate()

    def test_mutated_workload_is_refused_even_when_points_keep_old_digest(self):
        changed = copy.deepcopy(self.workload)
        changed["components"]["gpu_budget_mib"] *= 2
        with self.assertRaisesRegex(ValueError, "digest is invalid"):
            evaluate_profile(self.references, changed, self.protocol, self.now)


if __name__ == "__main__":
    unittest.main()
