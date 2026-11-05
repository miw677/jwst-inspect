"""Verify native log pagination and startup-independent session checks on CPU."""

import ast
import csv
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.common import NativeLogAlerts, atomic_json, sha256, utc


class ConsoleAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "audit"
        self.output.mkdir()
        self.connection = self.root / "connection.json"
        self.connection.write_text(json.dumps({"session": "fixture"}))
        self.call = Mock(
            return_value={"status": "success", "result": {"status": "success", "stdout": json.dumps({"session": "fixture", "errors": 99, "warnings": 42})}}
        )
        path = STUDY / "tools/observatory/validate_mcp_live.py"
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "audit_monitor")
        namespace = {
            "json": json,
            "hashlib": hashlib,
            "csv": csv,
            "atomic_json": atomic_json,
            "sha256": sha256,
            "utc": utc,
            "call": self.call,
            "response_failed": lambda result: result["status"] != "success",
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        self.audit = namespace["audit_monitor"]
        self.data = {
            "schema": "observatory-alerts-v1",
            "session": "fixture",
            "log_path": "/fixture.log",
            "file_id": "fixture-file",
            "cursor": {"offset": 0},
            "next_cursor": {"offset": 20},
            "entries": [
                {"offset": 0, "end_offset": 10, "severity": "error", "continuation": False, "raw": "[Error] failure\n"},
                {"offset": 10, "end_offset": 20, "severity": "error", "continuation": True, "raw": " detail\n"},
            ],
        }

    def write_protocol(self):
        payload = (json.dumps({"utc": "fixture-utc", "response": {"structuredContent": self.data}}) + "\n").encode()
        (self.root / "protocol.jsonl").write_bytes(payload + b"{unfinished")
        return payload

    def test_console_counts_are_distinct_from_monitor_entries_and_traceback_groups(self):
        payload = self.write_protocol()
        self.audit(self.connection, self.root, self.output)
        result = json.loads((self.output / "result.json").read_text())
        self.assertEqual(result["console"]["errors"], 99)
        self.assertEqual(result["counts"]["error"], {"log_entries": 2, "grouped_messages": 1})
        self.assertEqual(result["monitor"]["prefix_bytes"], len(payload))
        self.assertEqual(result["monitor"]["prefix_sha256"], hashlib.sha256(payload).hexdigest())
        with (self.output / "alerts.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["raw"], "[Error] failure\n detail\n")
        self.assertEqual(rows[0]["entries"], "2")

    def test_stale_monitor_does_not_query_another_native_console(self):
        self.data["session"] = "old"
        self.write_protocol()
        with self.assertRaisesRegex(ValueError, "different native session"):
            self.audit(self.connection, self.root, self.output)
        self.call.assert_not_called()


class ConsoleDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "native.log"
        self.path.write_bytes(b"")
        self.reader = NativeLogAlerts(lambda: str(self.path), "session-fixture")

    def test_warning_error_and_continuation_survive_entry_pages(self):
        self.path.write_bytes(
            b"2026-09-18 10:01 [1ms] [Info] [kit] ready\n2026-09-18 10:02 [2ms] [Warning] [render] warning\n details\n2026-09-18 10:03 [3ms] [Error] [python] failure\nTraceback detail\n2026-09-18 10:04 [4ms] [Info] [kit] done\n"
        )
        cursor = None
        entries = []
        while True:
            page = self.reader.page(cursor=cursor, limit=1)
            self.assertEqual(page["status"], "success")
            entries.extend(page["entries"])
            cursor = page["next_cursor"]
            if not page["has_more"]:
                break
        self.assertEqual([row["severity"] for row in entries], ["warning", "warning", "error", "error"])
        self.assertEqual([row["continuation"] for row in entries], [False, True, False, True])
        self.assertEqual(entries[1]["raw"], " details\n")
        self.assertEqual(cursor["offset"], self.path.stat().st_size)

    def test_partial_tail_does_not_advance_then_append_completes(self):
        prefix = b"[Warning] ready\n"
        self.path.write_bytes(prefix + b"traceback partial")
        first = self.reader.page()
        self.assertTrue(first["waiting_for_newline"])
        self.assertFalse(first["has_more"])
        self.assertEqual(first["next_cursor"]["offset"], len(prefix))
        second = self.reader.page(first["next_cursor"])
        self.assertEqual(second["scanned_bytes"], 0)
        self.assertTrue(second["waiting_for_newline"])
        with self.path.open("ab") as stream:
            stream.write(b" completed\n")
        third = self.reader.page(second["next_cursor"])
        self.assertEqual(third["entries"][0]["raw"], "traceback partial completed\n")
        self.assertTrue(third["entries"][0]["continuation"])

    def test_byte_pages_advance_across_nonalerts(self):
        self.path.write_bytes(b"[Info] first\n[Info] second\n[Error] third\n")
        first = self.reader.page(max_bytes=20)
        self.assertEqual(first["entries"], [])
        self.assertTrue(first["has_more"])
        self.assertEqual(first["scanned_bytes"], 13)
        second = self.reader.page(first["next_cursor"], max_bytes=20)
        self.assertTrue(second["has_more"])
        third = self.reader.page(second["next_cursor"], max_bytes=20)
        self.assertEqual(third["counts"], {"warning": 0, "error": 1})
        self.assertFalse(third["has_more"])

    def test_rotation_and_truncation_reject_stale_cursor(self):
        self.path.write_text("[Error] old\n")
        page = self.reader.page()
        cursor = page["next_cursor"]
        self.path.replace(self.path.with_suffix(".old"))
        self.path.write_text("[Error] new\n")
        result = self.reader.page(cursor)
        self.assertEqual(result["code"], "stale_log_cursor")
        self.assertEqual(result["reset_cursor"]["offset"], 0)
        cursor = self.reader.page()["next_cursor"]
        self.path.write_text("x")
        self.assertEqual(self.reader.page(cursor)["code"], "stale_log_cursor")

    def test_same_inode_rewrite_rejects_anchor_change(self):
        self.path.write_text("[Error] old\n")
        cursor = self.reader.page()["next_cursor"]
        self.path.write_text("[Error] new\n")
        self.assertEqual(self.reader.page(cursor)["code"], "stale_log_cursor")

    def test_oversized_line_reports_no_truncation_and_can_resume(self):
        raw = b"[Warning] " + b"x" * 64 + b"\n"
        self.path.write_bytes(raw)
        result = self.reader.page(max_bytes=16)
        self.assertEqual(result["code"], "log_line_exceeds_page")
        self.assertEqual(result["cursor"]["offset"], 0)
        page = self.reader.page(result["cursor"], max_bytes=len(raw))
        self.assertEqual(page["entries"][0]["raw"].encode(), raw)

    def test_no_clear_filter_or_unbounded_page(self):
        self.path.write_text("[Error] kept\n")
        before = self.path.read_bytes()
        for values in ({"limit": 0}, {"limit": True}, {"max_bytes": -1}, {"cursor": {"offset": 0.5}}, {"max_bytes": 4194305}):
            self.assertEqual(self.reader.page(**values)["status"], "error")
        self.reader.page()
        self.reader.page()
        self.assertEqual(self.path.read_bytes(), before)

    def test_missing_log_is_explicit(self):
        self.path.unlink()
        page = self.reader.page()
        self.assertEqual(page["code"], "native_log_unavailable")
        self.assertEqual(page["log_path"], str(self.path))
        self.assertEqual(page["session"], "session-fixture")

    def test_invalid_utf8_bytes_are_recoverable(self):
        raw = b"[Error] broken \xff\n"
        self.path.write_bytes(raw)
        self.assertEqual(self.reader.page()["entries"][0]["raw"].encode("utf-8", errors="surrogateescape"), raw)

    def extension(self):
        path = STUDY / "src/exts/dt.solar.observatory/dt_solar_observatory/entrypoint.py"
        tree = ast.parse(path.read_text())
        node = next(row for row in tree.body if isinstance(row, ast.ClassDef) and row.name == "ObservatoryExtension")
        node.body = [row for row in node.body if isinstance(row, ast.FunctionDef) and row.name in ("alerts", "_execute_command")]
        namespace = {"os": os, "MCPExtension": object}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        extension = namespace["ObservatoryExtension"]()
        extension.native_alerts = self.reader
        extension.runtime = None
        extension.startup_failure = "retained startup failure"
        extension.boot = SimpleNamespace(done=lambda: True)
        return extension

    def test_alerts_bypass_failed_startup_without_bypassing_session(self):
        self.path.write_text("[Error] startup failure\n")
        extension = self.extension()
        with patch.dict(os.environ, {"OBS_SESSION_ID": "session-fixture"}):
            result = extension._execute_command({"type": "observatory.alerts", "session": "session-fixture", "params": {"limit": 1}})
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["startup_state"]["failure"], "retained startup failure")
            self.assertEqual(result["counts"]["error"], 1)
            extension.native_alerts = Mock()
            for session in ("old-session", None):
                self.assertEqual(extension._execute_command({"type": "observatory.alerts", "session": session})["status"], "error")
            extension.native_alerts.page.assert_not_called()

    def test_alerts_are_available_during_boot_without_stage_access(self):
        extension = self.extension()
        extension.boot = SimpleNamespace(done=lambda: False)
        extension.startup_failure = None
        with patch.dict(os.environ, {"OBS_SESSION_ID": "session-fixture"}):
            result = extension._execute_command({"type": "observatory.alerts", "session": "session-fixture"})
        self.assertTrue(result["startup_state"]["initializing"])
        self.assertEqual(result["status"], "success")


if __name__ == "__main__":
    unittest.main()
