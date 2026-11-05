"""Check native recording transport lifetime, display mode and the Console error gate without opening Isaac or an encoder."""

import json
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import capture_native_window as capture_tool

DISPLAY = {"display": ":0", "width": 2560, "height": 1440, "mode": "2560x1440", "refresh_hz": 59.95}


def alert_page(entries=(), has_more=False, session="selected", offset=0):
    return {
        "status": "success",
        "result": {
            "schema": "observatory-alerts-v1",
            "session": session,
            "status": "success",
            "entries": list(entries),
            "next_cursor": {"file_id": "1:2", "offset": offset},
            "has_more": has_more,
            "counts": {"warning": 0, "error": 0},
        },
    }


class NativeSocket:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []
        self.close_count = 0

    def settimeout(self, value):
        pass

    def sendall(self, data):
        self.requests.append(json.loads(data))

    def recv(self, size):
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return json.dumps(response).encode()

    def close(self):
        self.close_count += 1


class NativeCaptureSessionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.connection = self.root / "connection.json"
        self.config = {"session": "selected", "stage": "/selected.usdc", "host": "127.0.0.1", "port": 55025, "log_directory": str(self.root / "logs")}
        self.connection.write_text(json.dumps(self.config))
        self.identity = {"session": "selected", "stage": "/selected.usdc", "pid": 123, "source_sha256": "unchanged", "scheduler_job_id": "5801"}
        self.window = {
            "id": "0x0123",
            "pid": 123,
            "x": 300,
            "y": 40,
            "width": 1277,
            "height": 1315,
            "maximized": False,
            "fullscreen": False,
            "full_display": False,
        }
        self.maximized_window = {
            "id": "0x0123",
            "pid": 123,
            "x": 0,
            "y": 0,
            "width": 2560,
            "height": 1440,
            "maximized": True,
            "fullscreen": False,
            "full_display": True,
        }
        self.fullscreen_window = {
            "id": "0x0123",
            "pid": 123,
            "x": 0,
            "y": 0,
            "width": 2560,
            "height": 1440,
            "maximized": False,
            "fullscreen": True,
            "full_display": True,
        }
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(capture_tool, "display_environment", return_value={"DISPLAY": ":0"}))
        self.stack.enter_context(patch.object(capture_tool, "display_geometry", return_value=DISPLAY))
        self.pointer = self.stack.enter_context(patch.object(capture_tool, "park_pointer", return_value={"requested": [2559, 0], "location": "x:2559 y:0"}))
        self.window_query = self.stack.enter_context(patch.object(capture_tool, "native_window", return_value=self.window))
        self.maximize = self.stack.enter_context(
            patch.object(capture_tool, "maximize_native_window", return_value={"before": self.window, "after": self.maximized_window, "elapsed_s": 0.4})
        )
        self.stack.enter_context(patch("builtins.print"))
        self.above = self.stack.enter_context(
            patch.object(capture_tool, "hold_above", side_effect=lambda identifier, environment=None, enabled=True: {"id": identifier, "above": enabled})
        )
        self.top = self.stack.enter_context(
            patch.object(capture_tool, "stacking_top", return_value={"id": "0x123", "title": "Isaac Sim Full 6.1.0", "stack_depth": 8})
        )
        self.cotenants = self.stack.enter_context(
            patch.object(
                capture_tool,
                "gpu_cotenants",
                return_value=[{"job_id": "77", "user": "other", "name": "g2-render", "tres": "gres/shard:user:2", "elapsed": "1:00", "same_account": False}],
            )
        )
        self.signals = self.stack.enter_context(patch.object(capture_tool.signal, "signal"))

    def bind(self, responses):
        self.socket = NativeSocket(responses)
        self.connect = self.stack.enter_context(patch("control.socket.create_connection", return_value=self.socket))

    def reply(self, identity=None):
        return {"status": "success", "result": identity or self.identity}

    def state(self, fps=60.0, playing=True):
        return {"status": "success", "result": {"session": "selected", "et_tdb_s": 123.0, "playing": playing, "diagnostics": {"render": {"fps": fps}}}}

    def encoder(self, width=1277, height=1315, progress=None):
        self.process = Mock(pid=456)
        self.process.poll.side_effect = [None, 0]
        self.process.wait.return_value = 0
        self.process.stdout.fileno.return_value = 42
        self.stack.enter_context(patch.object(capture_tool.os, "set_blocking"))
        self.selector = Mock()
        self.selector.select.return_value = []
        self.stack.enter_context(patch.object(capture_tool.selectors, "DefaultSelector", return_value=self.selector))
        self.stack.enter_context(
            patch.object(
                capture_tool,
                "knob",
                side_effect=lambda name, default: 0.0 if name in ("OBS_NATIVE_FILM_IDENTITY_S", "OBS_NATIVE_FILM_STACK_POLL_S") else default,
            )
        )

        def start(command, **kwargs):
            Path(command[-1]).write_bytes(b"native-window-film")
            return self.process

        self.launch = self.stack.enter_context(patch.object(capture_tool.subprocess, "Popen", side_effect=start))
        self.probe = self.stack.enter_context(
            patch.object(
                capture_tool.subprocess, "check_output", return_value=json.dumps({"streams": [{"width": width, "height": height, "nb_read_frames": "30"}]})
            )
        )

    def test_screenshot_checks_both_identities_on_one_pinned_connection(self):
        self.bind([self.reply(), self.reply()])

        def snapshot(command, **kwargs):
            self.connection.write_text(json.dumps({**self.config, "session": "other", "port": 55026}))
            Path(command[-1]).write_bytes(b"native-window-png")

        with patch.object(capture_tool.subprocess, "run", side_effect=snapshot):
            result = capture_tool.capture(self.connection, self.root)
        self.assertTrue(result.is_file())
        self.connect.assert_called_once()
        self.assertEqual([request["session"] for request in self.socket.requests], ["selected", "selected"])
        self.assertEqual(self.socket.close_count, 1)
        self.maximize.assert_not_called()
        sidecar = json.loads(result.with_suffix(".sidecar.json").read_text())
        self.assertEqual(sidecar["identity"], self.identity)
        self.assertEqual(sidecar["capture_mode"], "window")
        self.assertFalse(sidecar["window_modified"])

    def test_display_screenshot_maximizes_and_grabs_the_root_window(self):
        self.bind([self.reply(), self.reply()])
        self.window_query.return_value = self.maximized_window
        with patch.object(capture_tool.subprocess, "run", side_effect=lambda command, **kwargs: Path(command[-1]).write_bytes(b"display-png")) as grab:
            result = capture_tool.capture(self.connection, self.root, display=True)
        self.maximize.assert_called_once()
        self.assertEqual(grab.call_args.args[0][:3], ["import", "-window", "root"])
        sidecar = json.loads(result.with_suffix(".sidecar.json").read_text())
        self.assertEqual(sidecar["capture_mode"], "display")
        self.assertEqual(sidecar["display"], DISPLAY)
        self.assertTrue(sidecar["window_modified"])

    def test_screenshot_rejects_identity_change_and_closes_connection(self):
        self.bind([self.reply(), self.reply({**self.identity, "source_sha256": "changed"})])
        with patch.object(capture_tool.subprocess, "run"):
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                capture_tool.capture(self.connection, self.root)
        self.connect.assert_called_once()
        self.assertEqual(self.socket.close_count, 1)
        self.assertFalse(list(self.root.rglob("*.sidecar.json")))

    def test_screenshot_closes_connection_when_window_capture_fails(self):
        self.bind([self.reply()])
        with patch.object(capture_tool.subprocess, "run", side_effect=OSError("capture failed")):
            with self.assertRaisesRegex(OSError, "capture failed"):
                capture_tool.capture(self.connection, self.root)
        self.assertEqual(self.socket.close_count, 1)

    def test_film_polls_state_alerts_and_final_identity_on_one_connection(self):
        self.bind([self.reply(), alert_page(), self.reply(), self.state(fps=58.5), alert_page(), self.reply(), alert_page()])
        self.encoder()
        result = capture_tool.record(self.connection, self.root, duration=1.0)
        self.assertTrue(result.is_file())
        self.connect.assert_called_once()
        self.assertEqual(
            [request["type"] for request in self.socket.requests],
            [
                "observatory.identity",
                "observatory.alerts",
                "observatory.identity",
                "observatory.state",
                "observatory.alerts",
                "observatory.identity",
                "observatory.alerts",
            ],
        )
        self.assertEqual(self.socket.close_count, 1)
        self.maximize.assert_not_called()
        samples = [json.loads(line) for line in (result.parent / "state_samples.jsonl").read_text().splitlines()]
        self.assertEqual(samples[0]["state"]["et_tdb_s"], 123.0)
        report = json.loads((result.parent / "recording.json").read_text())
        self.assertEqual(report["status"], "recorded")
        self.assertEqual(report["capture_mode"], "window")
        self.pointer.assert_not_called()
        self.assertEqual(report["rendered_fps"]["median"], 58.5)
        self.assertEqual(report["console_during"], {"warning": 0, "error": 0})
        self.assertTrue(report["console_gate"]["enabled"])
        self.assertIn("-window_id", report["command"])
        # the default encoder is the session card's hardware encoder, reached through the session's own allocation
        self.assertEqual(report["command"][:5], ["srun", "--overlap", "--jobid=5801", "--export=ALL", "--quiet"])
        self.assertIn("h264_nvenc", report["command"])
        self.assertEqual(report["encoder_allocation"], {"scheduler_job_id": "5801", "inside_session_allocation": True})
        self.assertEqual(
            [call.kwargs for call in self.window_query.call_args_list], [{}, {"identifier": "0x0123"}, {"identifier": "0x0123"}, {"identifier": "0x0123"}]
        )

    def test_display_film_maximizes_grabs_the_display_and_records_cadence(self):
        self.bind([self.reply(), alert_page(), self.reply(), self.state(), alert_page(), self.reply(), alert_page()])
        self.window_query.return_value = self.maximized_window
        self.encoder(width=2560, height=1440)
        result = capture_tool.record(self.connection, self.root, duration=1.0, mode="display")
        self.maximize.assert_called_once()
        command = self.launch.call_args.args[0]
        self.assertNotIn("-window_id", command)
        self.assertIn("2560x1440", command)
        self.assertIn(":0+0,0", command)
        self.assertIn("59.95", command)
        report = json.loads((result.parent / "recording.json").read_text())
        self.assertEqual(report["status"], "recorded")
        self.assertEqual(report["capture_mode"], "display")
        self.assertEqual(report["display"], DISPLAY)
        self.assertTrue(report["window_modified"])
        self.assertEqual(report["sizing"]["after"]["maximized"], True)
        self.pointer.assert_called_once()
        self.assertEqual(report["pointer"]["requested"], [2559, 0])
        # the window is held above every other client for the recording only, and the stacking order is on the record
        self.assertEqual([call.args[2] if len(call.args) > 2 else call.kwargs.get("enabled", True) for call in self.above.call_args_list], [True, False])
        self.assertEqual(report["hold_above"], {"id": "0x0123", "above": True})
        self.assertEqual(report["stacking_top_at_start"]["id"], "0x123")
        self.assertEqual(report["occlusions"], [])
        self.assertEqual(report["cadence"]["max_dup_fraction"], 0.05)
        self.assertFalse(report["timeline_modified"])
        # whoever else held the card is on the record beside every state sample, at the start and at the end
        self.assertEqual(report["gpu_cotenants_at_start"][0]["user"], "other")
        self.assertEqual(report["gpu_cotenant_samples"], report["state_samples"])
        self.assertEqual(report["gpu_cotenants_at_end"][0]["job_id"], "77")
        samples = [json.loads(line) for line in (result.parent / "state_samples.jsonl").read_text().splitlines()]
        self.assertEqual(samples[0]["gpu_cotenants"][0]["name"], "g2-render")

    def test_software_encoder_runs_in_the_login_session_and_unknown_encoders_are_refused(self):
        self.bind([self.reply(), alert_page(), self.reply(), self.state(), alert_page(), self.reply(), alert_page()])
        self.window_query.return_value = self.maximized_window
        self.encoder(width=2560, height=1440)
        with patch.dict(os.environ, {"OBS_NATIVE_FILM_ENCODER": "libx264"}):
            result = capture_tool.record(self.connection, self.root, duration=1.0, mode="display")
        report = json.loads((result.parent / "recording.json").read_text())
        self.assertEqual(report["command"][0], "ffmpeg")
        self.assertIn("libx264", report["command"])
        self.assertFalse(report["encoder_allocation"]["inside_session_allocation"])
        self.bind([self.reply(), alert_page(), self.reply()])
        with patch.dict(os.environ, {"OBS_NATIVE_FILM_ENCODER": "av1_nvenc"}), self.assertRaisesRegex(ValueError, "unsupported film encoder"):
            capture_tool.record(self.connection, self.root, duration=1.0, mode="display")
        self.bind([self.reply({**self.identity, "scheduler_job_id": None}), alert_page(), self.reply()])
        with self.assertRaisesRegex(RuntimeError, "scheduler job id"):
            capture_tool.record(self.connection, self.root, duration=1.0, mode="display")

    def test_display_film_fails_when_the_window_leaves_maximized_geometry(self):
        self.bind([self.reply(), alert_page(), self.reply()])
        self.window_query.side_effect = [self.maximized_window, self.maximized_window, {**self.maximized_window, "maximized": False, "full_display": False}]
        self.encoder(width=2560, height=1440)
        with self.assertRaisesRegex(RuntimeError, "left its maximized display geometry"):
            capture_tool.record(self.connection, self.root, duration=1.0, mode="display")
        self.process.stdin.write.assert_called_once_with(b"q\n")
        report = json.loads(next(self.root.rglob("recording.json")).read_text())
        self.assertEqual(report["status"], "failed")

    def test_display_film_fails_by_name_when_another_window_covers_the_display(self):
        self.bind([self.reply(), alert_page(), self.reply()])
        self.window_query.return_value = self.maximized_window
        self.top.return_value = {"id": "0x5a00034", "title": "plan.md - Cursor", "stack_depth": 8}
        with self.assertRaisesRegex(RuntimeError, "covers the native window before recording: 'plan.md - Cursor'"):
            capture_tool.record(self.connection, self.root, duration=1.0, mode="display")
        self.assertEqual([call.args[2] for call in self.above.call_args_list], [True, False], "the above state is lifted when the take is refused")
        # occlusion during the recording stops the encoder and names the window
        self.bind([self.reply(), alert_page(), self.reply()])
        tops = iter([{"id": "0x123", "title": "Isaac Sim Full 6.1.0", "stack_depth": 8}])
        self.top.side_effect = lambda environment=None: next(tops, {"id": "0x5a00034", "title": "plan.md - Cursor", "stack_depth": 8})
        self.encoder(width=2560, height=1440)
        with self.assertRaisesRegex(RuntimeError, "display occluded during recording by 'plan.md - Cursor'"):
            capture_tool.record(self.connection, self.root, duration=1.0, mode="display")
        self.process.stdin.write.assert_called_once_with(b"q\n")
        report = json.loads(sorted(self.root.rglob("recording.json"))[-1].read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["occlusions"][0]["title"], "plan.md - Cursor")
        # the hold is a knob: off, nothing is added or lifted
        self.bind([self.reply(), alert_page(), self.reply(), self.state(), alert_page(), self.reply(), alert_page()])
        self.top.side_effect = None
        self.top.return_value = {"id": "0x123", "title": "Isaac Sim Full 6.1.0", "stack_depth": 8}
        self.above.reset_mock()
        self.encoder(width=2560, height=1440)
        quiet = ("OBS_NATIVE_FILM_IDENTITY_S", "OBS_NATIVE_FILM_STACK_POLL_S", "OBS_NATIVE_FILM_HOLD_ABOVE")
        with patch.object(capture_tool, "knob", side_effect=lambda name, default: 0.0 if name in quiet else default):
            result = capture_tool.record(self.connection, self.root, duration=1.0, mode="display")
        self.assertEqual(self.above.call_count, 0)
        self.assertIsNone(json.loads((result.parent / "recording.json").read_text())["hold_above"])

    def test_display_film_accepts_a_fullscreen_window_as_the_whole_display(self):
        self.bind([self.reply(), alert_page(), self.reply(), self.state(), alert_page(), self.reply(), alert_page()])
        self.window_query.return_value = self.fullscreen_window
        self.maximize.return_value = {"before": self.window, "after": self.fullscreen_window, "mode": "fullscreen", "elapsed_s": 0.4}
        self.encoder(width=2560, height=1440)
        result = capture_tool.record(self.connection, self.root, duration=1.0, mode="display")
        report = json.loads((result.parent / "recording.json").read_text())
        self.assertEqual(report["status"], "recorded")
        self.assertTrue(report["sizing"]["after"]["fullscreen"])
        self.assertEqual(report["sizing"]["mode"], "fullscreen")

    def test_film_refuses_to_start_on_a_session_with_console_errors(self):
        error = {"offset": 10, "end_offset": 40, "severity": "error", "continuation": False, "raw": "[Error] [omni.kit] fixture failure\n"}
        self.bind([self.reply(), alert_page([error])])
        self.encoder()
        with self.assertRaisesRegex(RuntimeError, "Console history holds 1 error"):
            capture_tool.record(self.connection, self.root, duration=1.0)
        self.launch.assert_not_called()
        self.maximize.assert_not_called()
        self.assertEqual(self.socket.close_count, 1)

    def test_film_fails_on_the_first_console_error_and_keeps_the_partial_file(self):
        error = {"offset": 10, "end_offset": 40, "severity": "error", "continuation": False, "raw": "[Error] [observatory] fixture failure during film\n"}
        trace = {"offset": 40, "end_offset": 60, "severity": "error", "continuation": True, "raw": "  File fixture.py\n"}
        self.bind([self.reply(), alert_page(), self.reply(), self.state(), alert_page([error, trace])])
        self.encoder()
        with self.assertRaisesRegex(RuntimeError, "Console error during recording"):
            capture_tool.record(self.connection, self.root, duration=1.0)
        self.process.stdin.write.assert_called_once_with(b"q\n")
        self.probe.assert_not_called()
        folder = next(self.root.rglob("recording.json")).parent
        report = json.loads((folder / "recording.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["console_during"]["error"], 1)
        alerts = [json.loads(line) for line in (folder / "console_alerts.jsonl").read_text().splitlines()]
        self.assertEqual(len(alerts), 1)
        self.assertTrue((folder / "isaac.partial.mp4").is_file())

    def test_film_counts_warnings_without_failing(self):
        warning = {"offset": 10, "end_offset": 40, "severity": "warning", "continuation": False, "raw": "[Warning] [omni.hydra] fixture\n"}
        self.bind([self.reply(), alert_page(), self.reply(), self.state(), alert_page([warning]), self.reply(), alert_page()])
        self.encoder()
        result = capture_tool.record(self.connection, self.root, duration=1.0)
        report = json.loads((result.parent / "recording.json").read_text())
        self.assertEqual(report["status"], "recorded")
        self.assertEqual(report["console_during"], {"warning": 1, "error": 0})

    def test_film_fails_when_capture_cadence_drops_frames_beyond_the_floor(self):
        self.bind([self.reply(), alert_page(), self.reply(), self.state(), alert_page(), self.reply(), alert_page()])
        self.encoder()
        self.selector.select.side_effect = [[(Mock(fd=42), 1)], []]
        with patch.object(capture_tool.os, "read", return_value=b"frame=1000\ndup_frames=10\ndrop_frames=100\nprogress=continue\n"):
            with self.assertRaisesRegex(RuntimeError, "capture cadence outside the declared floors"):
                capture_tool.record(self.connection, self.root, duration=1.0)
        report = json.loads(next(self.root.rglob("recording.json")).read_text())
        self.assertEqual(report["cadence"]["drop_frames"], 100)
        self.assertAlmostEqual(report["cadence"]["drop_fraction"], 0.1)

    def test_operator_interrupt_stops_wrapper_and_drains_isolated_encoder(self):
        self.bind([self.reply(), alert_page(), self.reply(), alert_page()])
        self.encoder()
        self.selector.select.side_effect = KeyboardInterrupt()
        result = capture_tool.record(self.connection, self.root)
        installed = {call.args[0] for call in self.signals.call_args_list}
        self.assertEqual(installed, {capture_tool.signal.SIGINT, capture_tool.signal.SIGTERM})
        with self.assertRaises(KeyboardInterrupt):
            capture_tool._stop_requested(capture_tool.signal.SIGTERM, None)
        self.assertTrue(self.launch.call_args.kwargs["start_new_session"])
        self.process.stdin.write.assert_called_once_with(b"q\n")
        self.process.stdin.flush.assert_called_once()
        self.process.terminate.assert_not_called()
        self.probe.assert_called_once()
        report = json.loads((result.parent / "recording.json").read_text())
        self.assertEqual(report["status"], "recorded")
        self.assertEqual(report["encoder_returncode"], 0)
        self.assertFalse(report["timeline_modified"])
        self.assertFalse(report["window_modified"])

    def test_film_rejects_changed_identity_and_finalizes_only_its_encoder(self):
        self.bind([self.reply(), alert_page(), self.reply({**self.identity, "pid": 789})])
        self.encoder()
        with self.assertRaisesRegex(RuntimeError, "identity changed during recording"):
            capture_tool.record(self.connection, self.root, duration=1.0)
        self.process.stdin.write.assert_called_once_with(b"q\n")
        self.process.terminate.assert_not_called()
        self.connect.assert_called_once()
        self.assertEqual(self.socket.close_count, 1)
        self.probe.assert_not_called()
        report = json.loads(next(self.root.rglob("recording.json")).read_text())
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["timeline_modified"])
        self.assertFalse(report["window_modified"])

    def test_film_connection_failure_is_not_retried_or_retargeted(self):
        self.bind([self.reply(), alert_page(), ConnectionResetError("native transport reset")])
        self.encoder()
        with self.assertRaisesRegex(RuntimeError, "native transport reset"):
            capture_tool.record(self.connection, self.root, duration=1.0)
        self.connect.assert_called_once()
        self.assertEqual(len(self.socket.requests), 3)
        self.assertEqual(self.socket.close_count, 1)
        self.process.stdin.write.assert_called_once_with(b"q\n")
        self.probe.assert_not_called()

    def test_film_rejects_foreign_state_sample(self):
        self.bind([self.reply(), alert_page(), self.reply(), {"status": "success", "result": {"session": "other"}}])
        self.encoder()
        with self.assertRaisesRegex(RuntimeError, "physical state sample failed"):
            capture_tool.record(self.connection, self.root, duration=1.0)
        self.assertEqual(self.socket.close_count, 1)
        self.probe.assert_not_called()
        self.assertEqual(next(self.root.rglob("state_samples.jsonl")).read_text(), "")

    def test_film_without_error_gate_never_reads_alerts(self):
        self.bind([self.reply(), self.reply(), self.state(), self.reply()])
        self.encoder()
        result = capture_tool.record(self.connection, self.root, duration=1.0, error_gate=False)
        self.assertNotIn("observatory.alerts", [request["type"] for request in self.socket.requests])
        report = json.loads((result.parent / "recording.json").read_text())
        self.assertFalse(report["console_gate"]["enabled"])

    def test_encoder_start_failure_closes_connection(self):
        self.bind([self.reply(), alert_page()])
        self.encoder()
        self.launch.side_effect = OSError("encoder failed")
        with self.assertRaisesRegex(OSError, "encoder failed"):
            capture_tool.record(self.connection, self.root, duration=1.0)
        self.assertEqual(self.socket.close_count, 1)

    def test_stale_initial_identity_prevents_encoder_start(self):
        self.bind([self.reply({**self.identity, "session": "other"})])
        self.encoder()
        with self.assertRaisesRegex(RuntimeError, "selected stage"):
            capture_tool.record(self.connection, self.root, duration=1.0)
        self.launch.assert_not_called()
        self.assertEqual(self.socket.close_count, 1)

    def test_invalid_mode_is_refused_before_connecting(self):
        with self.assertRaisesRegex(ValueError, "window or display"):
            capture_tool.record(self.connection, self.root, mode="fullscreen")


if __name__ == "__main__":
    unittest.main()
