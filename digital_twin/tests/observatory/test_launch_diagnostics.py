"""Check error-first launcher admission without starting native processes."""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

STUDY = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("launch_diagnostics_fixture", STUDY / "tools/observatory/launch.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
from unittest.mock import Mock  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.common import atomic_json
from observatory.launching import LaunchJournal


class LaunchDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.session = "fixture"
        self.logdir = self.root / "logs" / self.session
        self.logdir.mkdir(parents=True)
        self.stage = self.root / "scene.usdc"
        self.journal = LaunchJournal(self.logdir, self.session)
        self.connection = {"session": self.session, "stage": str(self.stage), "log_directory": str(self.logdir)}
        atomic_json(self.root / "connection.json", self.connection)
        self.environment = {"OBS_SESSION_ID": self.session, "OBS_STAGE": str(self.stage), "OBS_SOURCE_SHA256": "source", "SLURM_JOB_ID": "fixture-job"}
        # main() re-executes the interpreter to apply the Director launch environment unless its marker says it already has; in a test the process is the fixture, so mark it applied
        from observatory.common import sha256 as digest
        from observatory.layout import config_dir

        markers = {marker: digest(config_dir() / filename) for filename, _schema, marker in launch.LAUNCH_ENVIRONMENTS.values()}
        # the container lane has no /etc/slurm, so main() reads the plan gate's partitions from a fixture configuration
        gate = self.root / "jwst_gpu_plan.conf"
        gate.write_text("GPU_PLAN_MODE=enforce\nGPU_PLAN_PARTITIONS=batch,long,admin\n")
        markers["OBS_LAUNCH_GPU_PLAN_CONF"] = str(gate)
        environment_patch = patch.dict(os.environ, markers)
        environment_patch.start()
        self.addCleanup(environment_patch.stop)
        atomic_json(self.logdir / "launch.json", {"session": self.session, "stage": str(self.stage), "environment_knobs": self.environment})
        self.bootstrap = {
            "status": "success",
            "session": self.session,
            "pid": 123,
            "initializing": False,
            "failure": "startup failure retained",
            "runtime_created": False,
        }
        self.active = {
            "status": "success",
            "session": self.session,
            "pid": 123,
            "stage": str(self.stage),
            "source_sha256": "source",
            "scheduler_job_id": "fixture-job",
            "first_frame": "fixture.png",
        }
        atomic_json(self.root / "session.json", self.active)

    def page(self, offset=20, error=False, more=False, size=20):
        return {
            "status": "success",
            "schema": "observatory-alerts-v1",
            "session": self.session,
            "log_path": "/fixture/native.log",
            "file_id": "1:2",
            "file_size": size,
            "next_cursor": {"file_id": "1:2", "offset": offset},
            "has_more": more,
            "entries": [{"severity": "error", "raw": "[Error] native failure\n"}] if error else [],
            "startup_state": {"failure": None},
        }

    def prepare(self, mode="auto"):
        return launch.prepare_session(
            self.root,
            self.logdir,
            self.session,
            self.stage,
            {"sha256": "source"},
            {"scene_sha256": "stage"},
            {},
            [1920, 1080],
            6,
            12,
            "96G",
            mode,
            "00:30:00",
            "08:00:00",
            threading.Event(),
            self.journal,
        )

    def test_diagnostic_preparation_never_profiles_or_changes_affinity(self):
        with (
            patch.object(launch, "diagnostic_session", return_value=True) as diagnostic,
            patch("observatory.profiling.run_profile") as profile,
            patch("observatory.profiling.apply_selected_affinity") as affinity,
        ):
            self.assertTrue(self.prepare("diagnostic"))
        diagnostic.assert_called_once()
        profile.assert_not_called()
        affinity.assert_not_called()

    def test_error_gate_precedes_profile_cache_affinity_and_quality_changes(self):
        atomic_json(self.root / "outputs/performance_verdict.json", {"verdict": "GO"})
        with (
            patch("control.call", side_effect=[self.active, self.page(error=True)]) as call,
            patch.object(launch, "live_scene_record", return_value={"stage_sha256": "stage"}),
            patch("observatory.profiling.run_profile") as profile,
            patch("observatory.profiling.apply_selected_affinity") as affinity,
        ):
            self.assertFalse(self.prepare())
        self.assertEqual([args.args[1] for args in call.call_args_list], ["observatory.identity", "observatory.alerts"])
        profile.assert_not_called()
        affinity.assert_not_called()
        status = json.loads((self.logdir / "status.json").read_text())
        self.assertEqual(status["performance_acceptance"], "deferred")
        self.assertEqual(status["console_status"], "errors")
        self.assertFalse((self.logdir / "workload.json").exists())
        self.assertFalse((self.logdir / "render_quality.json").exists())

    def test_unavailable_console_does_not_admit_measurement(self):
        with (
            patch("control.call", side_effect=[self.active, {"status": "error", "message": "log unavailable"}]),
            patch.object(launch, "live_scene_record", return_value={"stage_sha256": "stage"}),
            patch("observatory.profiling.run_profile") as profile,
        ):
            self.assertFalse(self.prepare())
        profile.assert_not_called()
        self.assertEqual(json.loads((self.logdir / "status.json").read_text())["console_status"], "unavailable")

    def test_clean_console_preserves_probe_readiness_without_admission(self):
        quality = {"renderer": "fixture", "resolution": [1920, 1080], "quality": {}, "view_identity": {}, "radiometry": {}}

        def call(connection, command, params=None, session=None):
            if command == "observatory.identity":
                return self.active
            if command == "observatory.alerts":
                return self.page()
            if command == "simulation.execute_script":
                atomic_json(self.logdir / "render_quality.json", quality)
                return {"status": "success"}
            if command == "observatory.state":
                return {"status": "success", "playing": False, "busy": False, "tour": False, "flyover": False}
            self.fail(f"unexpected command {command}")

        with (
            patch("control.call", side_effect=call),
            patch.object(launch, "live_scene_record", return_value={"stage_sha256": "stage"}),
            patch.object(launch, "runtime_workload", return_value={"sha256": "workload"}),
            patch("observatory.profiling.run_profile") as profile,
            patch("observatory.profiling.apply_selected_affinity") as affinity,
        ):
            self.assertTrue(self.prepare("probe"))
        profile.assert_not_called()
        affinity.assert_not_called()
        status = json.loads((self.logdir / "status.json").read_text())
        self.assertEqual(status["performance_acceptance"], "not requested")
        self.assertNotEqual(status["status"], "validated_ready")

    def test_receipt_retains_all_error_pages(self):
        pages = [self.page(offset=10, error=True, more=True), self.page(offset=20)]
        with patch("control.call", side_effect=pages):
            receipt, path = launch.console_receipt(self.root, self.logdir, self.session, "fixture")
        self.assertEqual(receipt["status"], "errors")
        self.assertEqual(receipt["counts"]["error"], 1)
        self.assertEqual(len(receipt["pages"]), 2)
        self.assertTrue(path.is_file())
        retained = json.loads(Path(receipt["pages"][0]["path"]).read_text())
        self.assertEqual(retained["entries"], pages[0]["entries"])

    def test_incomplete_tail_defers_and_nonprogress_is_reported(self):
        with patch("control.call", return_value=self.page(offset=10, size=20)):
            receipt, _ = launch.console_receipt(self.root, self.logdir, self.session, "fixture")
        self.assertEqual(receipt["status"], "incomplete")
        with patch("control.call", return_value=self.page(offset=0, more=True)):
            receipt, _ = launch.console_receipt(self.root, self.logdir, self.session, "fixture")
        self.assertEqual(receipt["status"], "unavailable")
        self.assertIn("no progress", receipt["error"])

    def test_failed_startup_is_diagnosable_without_ready_identity(self):
        with (
            patch("control.call", side_effect=[self.bootstrap, self.page(error=True)]) as call,
            patch.object(launch, "process_environment", return_value=self.environment),
        ):
            self.assertTrue(launch.diagnostic_session(self.root, self.logdir, self.session, self.stage, self.journal, threading.Event()))
        self.assertEqual([args.args[1] for args in call.call_args_list], ["observatory.bootstrap_status", "observatory.alerts"])
        status = json.loads((self.logdir / "status.json").read_text())
        self.assertEqual(status["status"], "diagnostic_connected")
        self.assertEqual(status["startup_failure"], self.bootstrap["failure"])
        self.assertNotEqual(status["performance_acceptance"], "GO")

    def test_stale_process_cannot_be_diagnosed_as_current(self):
        with (
            patch("control.call", return_value=self.bootstrap) as call,
            patch.object(launch, "process_environment", return_value={**self.environment, "OBS_SESSION_ID": "old"}),
            self.assertRaisesRegex(RuntimeError, "identity mismatch"),
        ):
            launch.diagnostic_session(self.root, self.logdir, self.session, self.stage, self.journal, threading.Event())
        self.assertEqual(call.call_count, 1)

    def test_cli_diagnostic_reuse_never_queries_ready_identity_or_inventory(self):
        args = ["launch.py", "--attempt", str(self.root), "--prepare-live", "--diagnostic"]
        with (
            patch.object(sys, "argv", args),
            patch.object(launch, "diagnostic_session", return_value=True) as diagnostic,
            patch.object(launch, "inventory") as inventory,
            patch("control.call") as call,
            self.assertRaises(SystemExit) as outcome,
        ):
            launch.main()
        self.assertEqual(outcome.exception.code, 0)
        diagnostic.assert_called_once()
        inventory.assert_not_called()
        call.assert_not_called()

    def test_diagnostic_duration_cannot_bypass_long_session_gate(self):
        args = ["launch.py", "--attempt", str(self.root), "--diagnostic"]
        with (
            patch.object(sys, "argv", args),
            patch.dict(os.environ, {"OBS_JOB_TIME": "08:00:00", "GPU_PREFLIGHT_LONG_RUN_S": "1800"}),
            patch.object(launch, "inventory") as inventory,
            self.assertRaisesRegex(ValueError, "cannot bypass"),
        ):
            launch.main()
        inventory.assert_not_called()

    def test_conflicting_diagnostic_mode_is_refused(self):
        with (
            patch.object(sys, "argv", ["launch.py", "--attempt", str(self.root), "--diagnostic", "--mode", "validated"]),
            self.assertRaises(SystemExit) as outcome,
        ):
            launch.main()
        self.assertNotEqual(outcome.exception.code, 0)

    def test_authoring_checks_first_frame_and_console_without_profiling(self):
        for error in (False, True):
            with (
                self.subTest(error=error),
                patch.object(launch, "diagnostic_session", return_value=True),
                patch("control.call", side_effect=[self.active, self.page(error=error)]) as call,
                patch.object(launch, "live_scene_record", return_value={"stage_sha256": "stage"}),
                patch("observatory.profiling.run_profile") as profile,
                patch("observatory.profiling.apply_selected_affinity") as affinity,
            ):
                self.assertEqual(self.prepare("authoring"), not error)
            profile.assert_not_called()
            affinity.assert_not_called()
            self.assertEqual([args.args[1] for args in call.call_args_list], ["observatory.identity", "observatory.alerts"])
            state = json.loads((self.logdir / "status.json").read_text())
            self.assertEqual(state["status"], "authoring_needs_repair" if error else "authoring_ready")
            self.assertIn("interactive authoring", state["performance_acceptance"])
            self.assertFalse((self.root / "outputs/performance_verdict.json").exists())

    def test_authoring_cannot_report_readiness_for_stale_source(self):
        atomic_json(self.root / "session.json", {**self.active, "source_sha256": "stale"})
        with (
            patch.object(launch, "diagnostic_session", return_value=True),
            patch.object(launch, "process_environment", return_value=self.environment),
            patch("control.call") as call,
            patch("observatory.profiling.run_profile") as profile,
        ):
            self.assertFalse(self.prepare("authoring"))
        call.assert_not_called()
        profile.assert_not_called()
        self.assertIn("readiness identity differs", json.loads((self.logdir / "preflight_failure.json").read_text())["message"])
        status = json.loads((self.logdir / "status.json").read_text())
        self.assertEqual(status["status"], "authoring_needs_repair")
        self.assertEqual(status["performance_acceptance"], "not requested; interactive authoring")

    def test_default_authoring_starts_without_a_performance_gate(self):
        args = ["launch.py", "--attempt", str(self.root)]
        with (
            patch.object(sys, "argv", args),
            patch.dict(os.environ, {"OBS_JOB_TIME": "08:00:00"}),
            patch.object(launch, "launch_mode") as gate,
            patch.object(launch, "inventory", side_effect=RuntimeError("inventory reached")) as inventory,
            self.assertRaisesRegex(RuntimeError, "inventory reached"),
        ):
            launch.main()
        inventory.assert_called_once()
        gate.assert_not_called()
        status = json.loads((launch.JOURNAL.directory / "status.json").read_text())
        self.assertEqual(status["mode"], "authoring")
        self.assertEqual(status["initial_time"], "08:00:00")

    def test_invalid_trajectory_selection_fails_before_gpu_process_submission(self):
        (self.root / "outputs").mkdir(exist_ok=True)
        atomic_json(self.root / "outputs/config.json", {"year": 2026})
        device = {"name": "fixture", "uuid": "fixture-gpu", "type": "fixture-card", "shards_total": 8, "shards_available": 8, "native_display": True, "display": self.display_fixture()}
        with (
            patch.object(sys, "argv", ["launch.py", "--attempt", str(self.root)]),
            patch.object(launch, "inventory", return_value=[device]),
            patch.object(launch, "session_partition", return_value="interactive"),
            patch.object(launch, "partition_shard_cap", return_value=12),
            patch.object(launch, "session_qos", return_value=None),
            patch.object(launch, "window_manager", return_value="fixture-wm"),
            patch.object(launch, "SessionLease"),
            patch.object(launch, "resolve_scene", return_value={"stage": "/fixture.usdc"}),
            patch("observatory.paths.validate_selected_reference_paths", side_effect=ValueError("legacy path selection")) as paths,
            patch.object(launch, "prepare_inputs") as prepare,
            patch.object(launch.subprocess, "Popen") as child,
            self.assertRaisesRegex(ValueError, "legacy path selection"),
        ):
            launch.main()
        paths.assert_called_once_with(self.root.resolve(), 2026, config={"year": 2026})
        prepare.assert_not_called()
        child.assert_not_called()

    def display_fixture(self, authority=None):
        """A display record as observatory.displays reports one for the login display, so the launcher never reaches a real X server."""
        cookie = authority if authority is not None else self.root / "Xauthority"
        if not Path(cookie).exists():
            Path(cookie).write_bytes(b"fixture")
        return {
            "display": os.environ.get("DISPLAY", ":0"),
            "xauthority": str(cookie),
            "gpu_uuid": "fixture-gpu-uuid",
            "bus_id": "00000000:F1:00.0",
            "available": True,
            "evidence": "fixture display record",
            "geometry": {"width": 2560, "height": 1440, "monitor_connected": True, "outputs": ["DP-4"], "mode": "2560x1440", "refresh_hz": 59.95},
        }

    def dry_launch_fixture(self, failure=False, maximized=False, fullscreen=False, vsync=False, film_budget=False, reuse=False):
        self.stage.write_bytes(b"fixture scene")
        configuration = self.root / "outputs/config.json"
        atomic_json(configuration, {"year": 2026})
        atomic_json(self.root / "outputs/mission_design/latest.json", {})
        sky = self.root / "sky"
        atomic_json(sky / "manifest.json", {})
        atomic_json(self.root / "outputs/sky/radiometry/latest.json", {"directory": str(sky)})
        authority = self.root / "Xauthority"
        authority.write_bytes(b"fixture")
        (self.root / ".local/share").mkdir(parents=True)
        device = {
            "name": "fixture",
            "uuid": "fixture-gpu-uuid",
            "type": "fixture-card",
            "shards_total": 32,
            "shards_available": 16,
            "native_display": True,
            "display": self.display_fixture(authority),
        }
        selected = {"stage": str(self.stage), "stage_sha256": launch.sha256(self.stage), "configuration_sha256": launch.sha256(configuration)}
        inputs = {"scene_sha256": selected["stage_sha256"], "dependencies": {str(configuration): selected["configuration_sha256"]}, "runtime_image_sha256": "e0d9b58ceb1f" + "0" * 52}
        arguments = ["launch.py", "--attempt", str(self.root), "--dry-run", "--gpu", device["uuid"], "--shards", "6"]
        if failure:
            arguments.remove("--dry-run")

        def preflight(root, source_root, logdir):
            self.assertEqual(source_root, self.root / "source")
            self.assertTrue((logdir / "source_identity.json").is_file())
            if failure:
                raise RuntimeError("stale maneuver fixture before GPU")
            record = {"status": "passed"}
            atomic_json(logdir / "maneuver_preflight.json", record)
            return record

        # the launcher reads the checkout's commit through source_revision, which this fixture's patched subprocess cannot answer
        revision = patch.object(launch, "source_revision", return_value="fixture-revision")
        revision.start()
        self.addCleanup(revision.stop)
        # the session QOS is read from the scheduler's association, which the patched subprocess cannot answer either
        qos = patch.object(launch, "session_qos", return_value=None)
        qos.start()
        self.addCleanup(qos.stop)
        # the solar photometry preflight runs its own CPU interpreter, which the patched subprocess cannot stand in for
        self.enterContext(patch.object(launch, "prepare_launch_photometry", return_value={"status": "present", "path": "fixture-photometry", "sha256": "fixture-photometry-sha"}))
        with (
            patch.object(sys, "argv", arguments),
            patch.dict(
                os.environ,
                {
                    "OBS_CAPTURE_RENDER_POLICY": "synchronous",
                    "OBS_CONTAINER_DATA_PATH": str(self.root / ".local/share/enroot"),
                    "XAUTHORITY": str(authority),
                    "OBS_WINDOW_MAXIMIZED": "1" if maximized else "0",
                    "OBS_WINDOW_FULLSCREEN": "1" if fullscreen else "0",
                    "OBS_VSYNC": "1" if vsync else "0",
                    "OBS_PLAY_SIMULATIONS": "0" if film_budget else "1",
                    "OBS_GEOMETRY_STREAMING": "0" if film_budget else "1",
                    "OBS_CONTAINER_REUSE": "1" if reuse else "0",
                },
            ),
            patch.object(launch, "inventory", return_value=[device]),
            patch.object(launch, "session_partition", return_value="interactive"),
            patch.object(launch, "partition_shard_cap", return_value=12),
            patch.object(launch, "window_manager", return_value="fixture-wm"),
            patch.object(launch, "SessionLease"),
            patch.object(launch, "resolve_scene", return_value=selected),
            patch("observatory.paths.validate_selected_reference_paths", return_value={}),
            patch.object(launch, "prepare_inputs", return_value=inputs),
            patch.object(launch, "snapshot_source", return_value=(self.root / "source", {"sha256": "fixture-source"})),
            patch.object(launch, "validate_launch_maneuvers", side_effect=preflight) as maneuver_check,
            patch.object(launch, "output", return_value="fixture-revision"),
            patch.object(launch.shutil, "disk_usage", return_value=SimpleNamespace(free=2**60)),
            patch.object(Path, "home", return_value=self.root),
            patch.object(launch.subprocess, "run") as process,
            patch.object(launch.subprocess, "check_output", return_value="dimensions: 2560x1440"),
            patch.object(launch.subprocess, "Popen") as child,
            patch.object(launch.socket, "socket") as socket,
        ):
            socket.return_value.getsockname.return_value = ("127.0.0.1", 47000)
            if failure:
                with self.assertRaisesRegex(RuntimeError, "stale maneuver"):
                    launch.main()
            else:
                launch.main()
        child.assert_not_called()
        maneuver_check.assert_called_once()
        if failure:
            self.assertFalse((launch.JOURNAL.directory / "launch.json").exists())
            return
        record = json.loads((launch.JOURNAL.directory / "launch.json").read_text())
        command = record["command"][-1]
        for argument in record["render_policy"]["arguments"]:
            self.assertIn(argument, command)
        self.assertIn("--/app/window/alwaysOnTop=false", command)
        self.assertIn(f"--/app/window/fullscreen={'true' if fullscreen else 'false'}", command)
        self.assertIn(f"--/app/window/maximized={'true' if maximized and not fullscreen else 'false'}", command)
        self.assertIn(f"--/app/vsync={'true' if vsync else 'false'}", command)
        # a film session turns PhysX stepping and geometry streaming off; every other launch keeps Kit's defaults
        self.assertIn(f"--/app/player/playSimulations={'false' if film_budget else 'true'}", command)
        self.assertIn(f"--/rtx-transient/hydra/geometrystreaming/active={'false' if film_budget else 'true'}", command)
        self.assertIn(f"--/rtx/hydra/geometrySyncLoads={'true' if film_budget else 'false'}", command)
        self.assertEqual(record["native_window"]["play_simulations"], not film_budget)
        self.assertEqual(record["native_window"]["geometry_streaming"], not film_budget)
        self.assertEqual(record["native_window"]["maximized"], maximized and not fullscreen)
        self.assertEqual(record["native_window"]["fullscreen"], fullscreen)
        self.assertEqual(record["native_window"]["vsync"], vsync)
        self.assertEqual(record["native_window"]["display_dimensions"], [2560, 1440])
        if maximized or fullscreen:
            self.assertEqual(record["native_window"]["dimensions"], [2560, 1440])
            self.assertIn("--/app/window/width=2560", command)
            self.assertIn("--/app/window/height=1440", command)
        else:
            self.assertEqual(record["native_window"]["dimensions"], [1440, 900])
        self.assertFalse(record["native_window"]["automatic_raise"])
        self.assertEqual(record["gpu"]["uuid"], device["uuid"])
        self.assertEqual(record["shards"], 6)
        self.assertEqual(record["environment_knobs"]["OBS_CAPTURE_RENDER_POLICY"], "synchronous")
        self.assertIn("--gres=shard:fixture-card:6", record["command"])
        # the account's home is never mounted; Kit's HOME stays inside the attempt
        self.assertIn("--no-container-mount-home", record["command"])
        self.assertIn("HOME", next(arg for arg in record["command"] if arg.startswith("--container-env=")).split("=", 1)[1].split(","))
        storage = json.loads((launch.JOURNAL.directory / "container_storage.json").read_text())
        self.assertEqual(storage["data_path"], str(self.root / ".local/share/enroot"))
        self.assertEqual(storage["container_home"], str(self.root / "container_home"))
        self.assertFalse(storage["home_mounted"])
        named = [arg for arg in record["command"] if arg.startswith("--container-name=")]
        if reuse:
            self.assertEqual(named, ["--container-name=isaac-sim-6.1.0-e0d9b58ceb1f"])
            self.assertEqual(storage["container_name"], "isaac-sim-6.1.0-e0d9b58ceb1f")
            self.assertFalse(storage["container_reused"])
        else:
            self.assertEqual(named, [])
            self.assertIsNone(storage["container_name"])
            self.assertIn("unnamed", storage["lifecycle"])
        self.assertEqual(process.call_args.args[0], ["xset", "q"])
        child.assert_not_called()
        self.assertEqual(record["maneuver_preflight"]["status"], "passed")

    def test_dry_launch_records_sync_policy_without_changing_window_or_gpu_selection(self):
        self.dry_launch_fixture()

    def test_maximized_launch_fills_the_display_without_fullscreen(self):
        self.dry_launch_fixture(maximized=True)

    def test_fullscreen_launch_fills_the_display_with_vsync_and_no_maximize_flag(self):
        self.dry_launch_fixture(fullscreen=True, vsync=True)

    def test_film_frame_budget_knobs_turn_physx_stepping_and_geometry_streaming_off(self):
        self.dry_launch_fixture(fullscreen=True, vsync=True, film_budget=True)

    def test_container_reuse_names_the_container_for_the_image_digest(self):
        self.dry_launch_fixture(reuse=True)

    def test_stale_maneuvers_fail_after_frozen_source_before_native_submission(self):
        self.dry_launch_fixture(failure=True)


class SessionVramTests(unittest.TestCase):
    LISTING = "PID      JOBID    STEPID   LOCALID GLOBALID\n163726   6759     0        0       0\n163801   6759     0        -       -\n"
    REPORT = (
        "<?xml version='1.0' ?><nvidia_smi_log><gpu><processes>"
        "<process_info><pid>163726</pid><type>C+G</type><used_memory>9020 MiB</used_memory></process_info>"
        "<process_info><pid>163801</pid><type>G</type><used_memory>N/A</used_memory></process_info>"
        "<process_info><pid>17981</pid><type>G</type><used_memory>362 MiB</used_memory></process_info>"
        "</processes></gpu></nvidia_smi_log>"
    )

    def test_only_the_jobs_own_processes_count_and_a_missing_reading_is_reported(self):
        pids = launch.job_pids(self.LISTING)
        self.assertEqual(pids, {163726, 163801})
        self.assertEqual(launch.session_vram(pids, self.REPORT), (2, 2, 1, 9020))
        self.assertEqual(launch.session_vram(pids, ""), (2, 0, 0, 0))

    def test_an_unreadable_report_becomes_a_row_instead_of_ending_the_sampler(self):
        def run(args, **kwargs):
            return SimpleNamespace(stdout=self.LISTING if args[0] == "scontrol" else "Unable to determine the device handle")

        row = launch.session_vram_row(6759, "GPU-fixture", run=run)
        self.assertEqual(len(row), len(launch.SESSION_VRAM_COLUMNS))
        self.assertEqual(row[1:6], (6759, "", "", "", ""))
        self.assertTrue(row[6].startswith("ParseError"))
        good = launch.session_vram_row(6759, "GPU-fixture", run=lambda args, **kwargs: SimpleNamespace(stdout=self.LISTING if args[0] == "scontrol" else self.REPORT))
        self.assertEqual(good[1:], (6759, 2, 2, 1, 9020, ""))


class SessionPartitionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.conf = Path(self.temporary.name) / "jwst_gpu_plan.conf"
        self.conf.write_text("GPU_PLAN_MODE=enforce\nGPU_PLAN_PARTITIONS=batch,long,admin\n")

    def partition(self, **env):
        base = {key: value for key, value in os.environ.items() if key not in ("OBS_LAUNCH_PARTITION", "OBS_LAUNCH_GPU_PLAN")}
        with patch.dict(os.environ, {**base, "OBS_LAUNCH_GPU_PLAN_CONF": str(self.conf), **env}, clear=True):
            return launch.session_partition()

    def test_a_human_session_runs_on_the_interactive_partition_without_a_plan(self):
        self.assertEqual(self.partition(), "interactive")

    def test_a_gated_partition_needs_a_plan_and_is_refused_before_launch_without_one(self):
        with self.assertRaisesRegex(SystemExit, "under the GPU plan gate"):
            self.partition(OBS_LAUNCH_PARTITION="admin")
        self.assertEqual(self.partition(OBS_LAUNCH_PARTITION="admin", OBS_LAUNCH_GPU_PLAN="/plans/session.json"), "admin")

    def test_the_slice_ceiling_is_the_partition_qos_per_user_limit_for_the_card_type(self):
        def run(args, **kwargs):
            if args[0] == "scontrol":
                return SimpleNamespace(stdout="PartitionName=interactive AllowQos=ALL QoS=interactive State=UP\n")
            return SimpleNamespace(stdout="cpu=64,gres/gpu:user=0,gres/shard:a2=0,gres/shard:user=12,gres/shard=12,mem=128G\n")

        self.assertEqual(launch.partition_shard_cap("interactive", "user", run=run), 12)
        self.assertEqual(launch.partition_shard_cap("interactive", "a2", run=run), 0)
        unlimited = lambda args, **kwargs: SimpleNamespace(stdout="PartitionName=admin QoS=admin\n" if args[0] == "scontrol" else "cpu=9999\n")  # noqa: E731
        self.assertIsNone(launch.partition_shard_cap("admin", "user", run=unlimited))

    def test_a_gate_configuration_without_partitions_is_refused(self):
        self.conf.write_text("GPU_PLAN_MODE=enforce\n")
        with self.assertRaisesRegex(SystemExit, "names no GPU_PLAN_PARTITIONS"):
            self.partition()


class HydrationOrderTests(unittest.TestCase):
    class Reexecuted(Exception):
        pass

    class Hydrated(Exception):
        pass

    def run_main(self, environment):
        calls = []

        def hydrate(*args, **kwargs):
            calls.append("hydrate")
            raise self.Hydrated

        def applied(kind):
            calls.append(kind)
            environment(kind)

        argv = ["launch.py", "--attempt", "/data/scratch/fixture/attempt", "--from-publication", "/data/scratch/fixture/package", "--dry-run"]
        with patch.object(sys, "argv", argv), patch("observatory.publication.hydrate", hydrate), patch.object(launch, "apply_launch_environment", applied):
            with self.assertRaises((self.Reexecuted, self.Hydrated)):
                launch.main()
        return calls

    def test_the_launch_environment_re_executes_before_any_hydration(self):
        def reexecute(kind):
            raise self.Reexecuted

        self.assertEqual(self.run_main(reexecute), ["director"])

    def test_the_re_executed_launcher_hydrates_once(self):
        self.assertEqual(self.run_main(lambda kind: None), ["director", "hydrate"])


class SessionQosTests(unittest.TestCase):
    """The slice ceiling follows the QOS the job actually runs under."""

    @staticmethod
    def scheduler(partition_limits, qos_limits, qos_flags):
        def run(args, **kwargs):
            if args[0] == "scontrol":
                return SimpleNamespace(stdout="PartitionName=interactive AllowQos=ALL QoS=interactive State=UP\n")
            if "format=MaxTRESPerUser" in args:
                return SimpleNamespace(stdout=partition_limits + "\n")
            return SimpleNamespace(stdout=f"{qos_limits}|{qos_flags}\n")

        return run

    def test_a_qos_that_overrides_the_partition_grants_the_admin_card_and_every_slice(self):
        run = self.scheduler("cpu=64,gres/shard:admin=0,gres/shard:user=12,gres/shard=12", "cpu=9999,gres/shard:admin=9999,gres/shard:user=9999,gres/shard=9999", "OverPartQOS")
        self.assertEqual(launch.session_shard_cap("interactive", "admin", "admin", run=run)[0], 9999)
        self.assertEqual(launch.session_shard_cap("interactive", "user", "admin", run=run)[0], 9999)

    def test_a_member_qos_keeps_the_partition_limit(self):
        run = self.scheduler("cpu=64,gres/shard:admin=0,gres/shard:user=12,gres/shard=12", "cpu=64,gres/shard:admin=0,gres/shard:user=12,gres/shard=12", "DenyOnLimit")
        self.assertEqual(launch.session_shard_cap("interactive", "user", "interactive", run=run)[0], 12)
        self.assertEqual(launch.session_shard_cap("interactive", "admin", "interactive", run=run)[0], 0)

    def test_the_session_qos_is_the_knob_or_the_association_default(self):
        association = lambda args, **kwargs: SimpleNamespace(stdout="admin\n")  # noqa: E731
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OBS_LAUNCH_QOS", None)
            self.assertEqual(launch.session_qos(run=association), "admin")
        with patch.dict(os.environ, {"OBS_LAUNCH_QOS": "interactive"}):
            self.assertEqual(launch.session_qos(run=association), "interactive")


class CurrentPublicationTests(unittest.TestCase):
    """--current resolves the deliverable's current pointer and reuses only an attempt hydrated from exactly that publication."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.deliverable = root / "solar_system_observatory"
        for version in ("v2", "v3"):
            manifest = self.deliverable / "versions" / version / "handoff/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"version": version}))
        (self.deliverable / "current").symlink_to("versions/v3")
        self.executions = root / "executions"

    def attempt(self, name, version, digest):
        folder = self.executions / name
        folder.mkdir(parents=True)
        (folder / "attempt.json").write_text("{}")
        (folder / "hydration.json").write_text(json.dumps({"publication_root": str(self.deliverable / "versions" / version), "publication_manifest_sha256": digest}))
        return folder

    def test_the_current_pointer_resolves_to_its_version_and_manifest_digest(self):
        version, digest = launch.current_publication(self.deliverable)
        self.assertEqual(version, (self.deliverable / "versions/v3").resolve())
        self.assertEqual(digest, launch.sha256(version / "handoff/manifest.json"))

    def test_only_an_attempt_hydrated_from_the_current_publication_is_reused(self):
        version, digest = launch.current_publication(self.deliverable)
        self.attempt("native_observatory_v1__20260929T000000Z__u__aaaaaa", "v2", launch.sha256(self.deliverable / "versions/v2/handoff/manifest.json"))
        self.assertIsNone(launch.attempt_for_publication(version, digest, self.executions))
        self.attempt("native_observatory_v1__20260930T000000Z__u__bbbbbb", "v3", "stale")
        self.assertIsNone(launch.attempt_for_publication(version, digest, self.executions))
        newest = self.attempt("native_observatory_v1__20260930T120000Z__u__cccccc", "v3", digest)
        self.attempt("native_observatory_v1__20260930T110000Z__u__dddddd", "v3", digest)
        self.assertEqual(launch.attempt_for_publication(version, digest, self.executions), newest)

    def test_the_desktop_entry_for_the_current_publication_resolves_at_each_launch(self):
        home = Path(self.temporary.name) / "home"
        with patch.object(launch.Path, "home", return_value=home):
            written = launch.install_desktop_entry(None, desktop_id="observatory-test", desktop_name="Observatory Test")
        text = written[0].read_text()
        self.assertIn(" --current --choose", text)
        self.assertNotIn("--attempt", text)

    def test_current_sessions_run_under_the_shared_root_and_refuse_a_personal_folder(self):
        shared = Path(self.temporary.name) / "ov-cache/observatory-sessions/member"
        with patch.dict(os.environ, {"OBS_LAUNCH_EXECUTIONS": str(shared)}):
            self.assertEqual(launch.shared_session_root(), shared.resolve())
        self.assertTrue(shared.is_dir())
        home = Path(self.temporary.name) / "home"
        with patch.object(launch.Path, "home", return_value=home), patch.dict(os.environ, {"OBS_LAUNCH_EXECUTIONS": str(home / "sessions")}):
            with self.assertRaisesRegex(ValueError, "inside a personal folder"):
                launch.shared_session_root()

    def test_the_container_data_path_comes_from_the_enroot_configuration(self):
        conf = Path(self.temporary.name) / "enroot.conf"
        conf.write_text("ENROOT_CACHE_PATH      /data/shared/containers/enroot-cache\nENROOT_DATA_PATH      /data/shared/enroot-data/$(id -un)\n")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OBS_CONTAINER_DATA_PATH", None)
            self.assertEqual(launch.enroot_data_path(conf), Path(f"/data/shared/enroot-data/{launch.getpass.getuser()}"))
        with patch.dict(os.environ, {"OBS_CONTAINER_DATA_PATH": "/data/shared/enroot-data/override"}):
            self.assertEqual(launch.enroot_data_path(conf), Path("/data/shared/enroot-data/override"))


if __name__ == "__main__":
    unittest.main()
