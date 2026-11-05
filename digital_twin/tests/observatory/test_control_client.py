"""Keep command-line success consistent with native connector outcomes."""

import json
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from control import SessionClient, accept_alert_page, load_alert_cursor, response_failed, undeclared_parameters, watch_alerts


class ControlClientTests(unittest.TestCase):
    def test_native_and_nested_errors_are_failures(self):
        for response in (
            {"status": "error", "message": "stale session"},
            {"status": "success", "result": {"status": "error", "message": "runtime halted"}},
            None,
        ):
            self.assertTrue(response_failed(response))

    def test_pending_action_is_not_reported_as_failure(self):
        self.assertFalse(response_failed({"status": "success", "result": {"status": "accepted", "operation": "pending"}}))
        self.assertFalse(response_failed({"status": "success", "result": {"status": "success"}}))

    def test_alert_monitor_drains_pages_and_pins_session(self):
        with tempfile.TemporaryDirectory() as directory:
            connection = Path(directory) / "connection.json"
            connection.write_text(json.dumps({"session": "owned", "host": "127.0.0.1", "port": 1, "log_directory": directory}))
            first = {
                "status": "success",
                "result": {
                    "session": "owned",
                    "entries": [{"raw": "[Error] retained\n"}],
                    "log_path": "/native.log",
                    "next_cursor": {"file_id": "same", "offset": 12},
                    "counts": {"error": 1},
                    "has_more": True,
                },
            }
            second = {"status": "success", "result": {**first["result"], "entries": [], "next_cursor": {"file_id": "same", "offset": 30}, "has_more": False}}
            with (
                patch("control.call", side_effect=[first, second]) as request,
                patch("control.time.sleep", side_effect=KeyboardInterrupt) as pause,
                patch("builtins.print"),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    watch_alerts(connection)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(request.call_args_list[1].args[2], {"cursor": first["result"]["next_cursor"]})
            self.assertTrue(all(call.kwargs["session"] == "owned" for call in request.call_args_list))
            pause.assert_called_once()

    def test_alert_monitor_rejects_wrong_native_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            connection = Path(directory) / "connection.json"
            connection.write_text(json.dumps({"session": "owned", "host": "127.0.0.1", "port": 1, "log_directory": directory}))
            with patch("control.call", return_value={"status": "success", "result": {"session": "different"}}), patch("builtins.print"):
                with self.assertRaisesRegex(RuntimeError, "another session"):
                    watch_alerts(connection)


class BoundClientTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "connection.json"
        self.config = {"session": "old", "host": "127.0.0.1", "port": 1, "stage": "/scene.usdc", "log_directory": self.temporary.name}
        self.path.write_text(json.dumps(self.config))
        self.client = SessionClient(self.path)

    def test_connection_file_change_cannot_silently_retarget_pinned_commands(self):
        changed = {**self.config, "session": "new", "port": 2}
        self.path.write_text(json.dumps(changed))
        with patch("control.call", return_value={"status": "error", "message": "stale"}) as call:
            self.client.command("observatory.state")
        self.assertEqual(call.call_args.kwargs["configuration"], self.config)
        self.assertEqual(self.client.binding()["configured"]["session"], "new")

    def test_reconnect_requires_all_selected_identity_fields_and_commits_only_after_native_verification(self):
        changed = {**self.config, "session": "new", "port": 2}
        self.path.write_text(json.dumps(changed))
        identity = {"session": "new", "pid": 123, "stage": "/scene.usdc", "endpoint": {"host": "127.0.0.1", "port": 2}}
        with patch("control.call", return_value={"status": "success", "result": identity}) as call:
            with self.assertRaisesRegex(ValueError, "connection file"):
                self.client.reconnect("wrong", 123, "/scene.usdc", "127.0.0.1", 2)
            call.assert_not_called()
            with self.assertRaisesRegex(ValueError, "live native"):
                self.client.reconnect("new", 124, "/scene.usdc", "127.0.0.1", 2)
            self.assertEqual(self.client.configuration, self.config)
            result = self.client.reconnect("new", 123, "/scene.usdc", "127.0.0.1", 2)
            self.assertEqual(result["bound"]["session"], "new")
            self.assertEqual(self.client.configuration, changed)

    CAPABILITIES = {
        "status": "success",
        "result": {
            "action_parameters": {
                "encounter": {"parameters": [{"name": "running", "required": False}, {"name": "config", "required": False}], "accepts_extra_keywords": False}
            }
        },
    }

    def test_action_refuses_undeclared_parameters_before_anything_reaches_the_session(self):
        with patch("control.call", return_value=self.CAPABILITIES) as call:
            with self.assertRaisesRegex(ValueError, r"takes no parameter \['params'\]; it accepts \['config', 'running'\]"):
                self.client.action("encounter", {"params": {"running": False}})
            with self.assertRaisesRegex(ValueError, "declares no action 'encunter'"):
                self.client.action("encunter", {"running": False})
        self.assertEqual([request.args[1] for request in call.call_args_list], ["observatory.capabilities"])

    def test_action_forwards_declared_parameters_flat(self):
        with patch("control.call", side_effect=[self.CAPABILITIES, {"status": "success", "result": {"status": "success"}}]) as call:
            self.client.action("encounter", {"running": False})
        self.assertEqual(call.call_args_list[1].args[1:3], ("observatory.action", {"action": "encounter", "running": False}))

    def test_action_that_accepts_extra_keywords_is_not_second_guessed(self):
        capabilities = {"action_parameters": {"inspect": {"parameters": [{"name": "tool", "required": True}], "accepts_extra_keywords": True}}}
        self.assertEqual(undeclared_parameters(capabilities, "inspect", {"tool": "sky", "window": 2}), ([], ["tool"]))

    def test_existing_anchored_cursor_is_resumed_then_persisted_with_session(self):
        path = Path(self.temporary.name) / "cursor.json"
        old = {"file_id": "native", "offset": 123, "anchor_start": 120, "anchor_sha256": "digest"}
        path.write_text(json.dumps(old))
        self.assertEqual(load_alert_cursor(path, "owned"), old)
        following = {**old, "offset": 124}
        response = {"status": "success", "result": {"session": "owned", "entries": [], "log_path": "/native.log", "next_cursor": following}}
        accept_alert_page(response, "owned", path)
        self.assertEqual(load_alert_cursor(path, "owned"), following)
        with self.assertRaisesRegex(ValueError, "another native session"):
            load_alert_cursor(path, "different")
        retained = path.read_bytes()
        with self.assertRaises(RuntimeError):
            accept_alert_page({"status": "error", "code": "stale_log_cursor"}, "owned", path)
        self.assertEqual(path.read_bytes(), retained)


if __name__ == "__main__":
    unittest.main()
