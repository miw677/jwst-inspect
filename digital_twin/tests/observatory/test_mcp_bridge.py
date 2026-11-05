"""Exercise actual MCP stdio session pinning and monitor persistence against a local protocol fixture."""

import asyncio
import json
import os
import socketserver
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ModuleNotFoundError as exc:
    # the MCP SDK is pinned in the connector interpreter; the scientific lanes record this module as skipped, never as an error
    raise unittest.SkipTest(f"mcp is pinned in the mcp lane only: {exc}") from exc

STUDY = Path(__file__).resolve().parents[2]
from validate_mcp_live import monitor


class MCPBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.session = "initial"
        self.alert_offset = 123
        owner = self
        self.accepted = 0
        self.requests = []
        self.fail_alert_after = None
        self.fail_state = False
        self.alerts_sent = 0
        self.alert_counts = {"warning": 0, "error": 0}
        self.bootstrap = {"initializing": False, "failure": None, "runtime_created": True}
        self.bootstrap_sequence = []
        self.bootstrap_pid = 123

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                owner.accepted += 1
                data = bytearray()
                while True:
                    chunk = self.request.recv(65536)
                    if not chunk:
                        return
                    data.extend(chunk)
                    try:
                        request = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    data.clear()
                    owner.requests.append(request)
                    if request["session"] != owner.session:
                        response = {"status": "error", "message": "stale or missing observatory session identity"}
                    elif request["type"] == "observatory.alerts" and owner.fail_alert_after is not None and owner.alerts_sent >= owner.fail_alert_after:
                        response = {"status": "error", "message": "fixture native alert failure"}
                    elif request["type"] == "observatory.state" and owner.fail_state:
                        response = {"status": "error", "message": "fixture native state failure"}
                    else:
                        command = request["type"]
                        if command == "observatory.bootstrap_status":
                            if owner.bootstrap_sequence:
                                owner.bootstrap = owner.bootstrap_sequence.pop(0)
                            self.request.sendall(
                                json.dumps({"status": "success", "session": owner.session, "pid": owner.bootstrap_pid, **owner.bootstrap}).encode()
                            )
                            continue
                        if command == "observatory.identity":
                            result = {
                                "session": owner.session,
                                "pid": 123,
                                "stage": "/fixture.usdc",
                                "endpoint": {"host": "127.0.0.1", "port": owner.server.server_address[1]},
                            }
                        elif command == "observatory.alerts":
                            owner.alert_offset += 1
                            owner.alerts_sent += 1
                            result = {
                                "status": "success",
                                "session": owner.session,
                                "log_path": "/fixture.log",
                                "entries": [],
                                "next_cursor": {"file_id": "fixture", "offset": owner.alert_offset, "anchor_start": 0, "anchor_sha256": "fixture"},
                                "counts": dict(owner.alert_counts),
                                "has_more": False,
                            }
                        elif command == "observatory.capabilities":
                            result = {
                                "session": owner.session,
                                "action_parameters": {"encounter": {"parameters": [{"name": "running", "required": False}], "accepts_extra_keywords": False}},
                            }
                        else:
                            result = {"session": owner.session, "et": 1.0, "playing": False}
                        response = {"status": "success", "result": result}
                    self.request.sendall(json.dumps(response).encode())

        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.config = {
            "session": self.session,
            "host": "127.0.0.1",
            "port": self.server.server_address[1],
            "stage": "/fixture.usdc",
            "log_directory": str(self.root),
        }
        self.connection = self.root / "connection.json"
        self.connection.write_text(json.dumps(self.config))

    async def asyncTearDown(self):
        await asyncio.to_thread(self.server.shutdown)
        self.server.server_close()
        self.thread.join()

    async def test_real_mcp_errors_and_explicit_verified_reconnect(self):
        params = StdioServerParameters(
            command=sys.executable, args=[str(STUDY / "tools/observatory/mcp_server.py"), "--connection", str(self.connection)], env=dict(os.environ)
        )
        with (self.root / "server.stderr").open("w") as errors:
            async with stdio_client(params, errlog=errors) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    tools = await client.list_tools()
                    self.assertEqual(
                        {tool.name for tool in tools.tools},
                        {
                            "observatory_state",
                            "observatory_capabilities",
                            "observatory_action",
                            "observatory_command",
                            "observatory_connection",
                            "observatory_reconnect",
                        },
                    )
                    result = await client.call_tool("observatory_state", {})
                    self.assertFalse(result.isError)
                    self.session = "replacement"
                    self.connection.write_text(json.dumps({**self.config, "session": self.session}))
                    result = await client.call_tool("observatory_state", {})
                    self.assertTrue(result.isError)
                    self.assertEqual(result.structuredContent["status"], "error")
                    args = {
                        "expected_session": self.session,
                        "expected_pid": 124,
                        "expected_stage": "/fixture.usdc",
                        "expected_host": self.config["host"],
                        "expected_port": self.config["port"],
                    }
                    self.assertTrue((await client.call_tool("observatory_reconnect", args)).isError)
                    self.assertTrue((await client.call_tool("observatory_state", {})).isError)
                    args["expected_pid"] = 123
                    result = await client.call_tool("observatory_reconnect", args)
                    self.assertFalse(result.isError)
                    self.assertEqual(result.structuredContent["bound"]["session"], self.session)
                    self.assertEqual((await client.call_tool("observatory_state", {})).structuredContent["result"]["session"], self.session)
                    invalid = await client.call_tool("observatory_action", {"action": "inspect", "arguments": {"action": "focus"}})
                    self.assertTrue(invalid.isError)
                    nested = await client.call_tool("observatory_action", {"action": "encounter", "arguments": {"params": {"running": False}}})
                    self.assertTrue(nested.isError)
                    self.assertIn("takes no parameter ['params']", nested.structuredContent["message"])
                    self.assertFalse([request for request in self.requests if request["type"] == "observatory.action"])
                    flat = await client.call_tool("observatory_action", {"action": "encounter", "arguments": {"running": False}})
                    self.assertFalse(flat.isError)
                    sent = [request for request in self.requests if request["type"] == "observatory.action"]
                    self.assertEqual([request["params"] for request in sent], [{"action": "encounter", "running": False}])

    async def test_persistent_sdk_monitor_retains_protocol_and_resumes_cursor(self):
        output = self.root / "monitor"
        output.mkdir()
        cursor = self.root / "cursor.json"
        cursor.write_text(json.dumps({"file_id": "fixture", "offset": 123, "anchor_start": 0, "anchor_sha256": "fixture"}))
        previous = os.environ.get("OBS_ALERT_MONITOR_POLL_S")
        os.environ["OBS_ALERT_MONITOR_POLL_S"] = "0"
        try:
            await monitor(self.connection, output, cursor, max_pages=2)
        finally:
            if previous is None:
                os.environ.pop("OBS_ALERT_MONITOR_POLL_S", None)
            else:
                os.environ["OBS_ALERT_MONITOR_POLL_S"] = previous
        rows = [json.loads(line) for line in (output / "protocol.jsonl").read_text().splitlines()]
        self.assertEqual(sum(row["kind"] == "initialize" for row in rows), 1)
        calls = [row for row in rows if row["kind"] == "tools/call" and row["request"]["arguments"].get("command") == "observatory.alerts"]
        self.assertEqual([row["request"]["arguments"]["parameters"]["cursor"]["offset"] for row in calls], [123, 124])
        self.assertEqual(json.loads(cursor.read_text())["cursor"]["offset"], 125)
        self.assertTrue((output / "state.json").is_file())
        self.assertEqual(json.loads((output / "result.json").read_text())["pages"], 2)
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "completed requested pages")
        self.assertEqual(summary["cursor"]["offset"], 125)
        self.assertEqual(summary["pages"], 2)
        self.assertFalse(summary["connection_active"])
        self.assertIsNotNone(summary["last_successful_page_utc"])
        self.assertNotIn("native_application_left_running", summary)
        self.assertEqual(self.accepted, 1)
        self.assertEqual(summary, json.loads((output / "result.json").read_text()))

    async def test_native_error_preserves_last_accepted_page_and_terminal_failure(self):
        output = self.root / "monitor"
        output.mkdir()
        cursor = self.root / "cursor.json"
        self.fail_alert_after = 1
        self.alert_counts = {"warning": 2, "error": 1}
        with patch.dict(os.environ, {"OBS_ALERT_MONITOR_POLL_S": "0"}):
            with self.assertRaises(BaseExceptionGroup):
                await monitor(self.connection, output, cursor, max_pages=2)
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["pages"], 1)
        self.assertEqual(summary["counts"], self.alert_counts)
        self.assertEqual(summary["cursor"]["offset"], 124)
        self.assertEqual(json.loads(cursor.read_text())["cursor"], summary["cursor"])
        self.assertIsNotNone(summary["last_successful_page_utc"])
        self.assertFalse(summary["connection_active"])
        self.assertIn("fixture native alert failure", summary["error_traceback"])
        self.assertEqual(self.accepted, 1)
        self.assertEqual(summary, json.loads((output / "result.json").read_text()))

    async def test_state_failure_retains_alert_page_before_state_report(self):
        output = self.root / "monitor"
        output.mkdir()
        self.fail_state = True
        with self.assertRaises(BaseExceptionGroup):
            await monitor(self.connection, output, self.root / "cursor.json", max_pages=1)
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["pages"], 1)
        self.assertIsNotNone(summary["last_successful_page_utc"])
        self.assertIsNone(summary["last_successful_state_utc"])
        self.assertIn("fixture native state failure", summary["error_traceback"])

    async def test_sdk_initialization_failure_is_terminal_before_any_page(self):
        output = self.root / "monitor"
        output.mkdir()
        params = StdioServerParameters(command=sys.executable, args=["-c", 'raise RuntimeError("fixture SDK startup failure")'])
        with patch("validate_mcp_live.StdioServerParameters", return_value=params):
            with self.assertRaises(BaseExceptionGroup):
                await monitor(self.connection, output, self.root / "cursor.json", max_pages=1)
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["pages"], 0)
        self.assertIsNone(summary["last_successful_page_utc"])
        self.assertFalse(summary["connection_active"])
        self.assertEqual(self.accepted, 0)
        self.assertIn("fixture SDK startup failure", (output / "server.stderr.log").read_text())

    async def wait_monitor(self, output, condition):
        started = time.monotonic()
        stall = float(os.environ.get("OBS_TEST_MCP_MONITOR_STALL_S", 10.0))
        while True:
            path = output / "monitor.json"
            if path.exists():
                summary = json.loads(path.read_text())
                if condition(summary):
                    return summary
            if time.monotonic() - started > stall:
                self.fail("monitor fixture stopped making startup progress")
            await asyncio.sleep(float(os.environ.get("OBS_TEST_MCP_MONITOR_POLL_S", 0.01)))

    async def test_cancellation_finalizes_live_sdk_monitor_without_claiming_native_liveness(self):
        output = self.root / "monitor"
        output.mkdir()
        cursor = self.root / "cursor.json"
        with patch.dict(os.environ, {"OBS_ALERT_MONITOR_POLL_S": "60"}):
            task = asyncio.create_task(monitor(self.connection, output, cursor))
            try:
                previous = await self.wait_monitor(output, lambda summary: summary["pages"] == 1)
            finally:
                task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "cancelled")
        self.assertEqual(summary["cursor"], previous["cursor"])
        self.assertEqual(summary["last_successful_page_utc"], previous["last_successful_page_utc"])
        self.assertEqual(summary["pages"], 1)
        self.assertFalse(summary["connection_active"])
        self.assertNotIn("native_application_left_running", summary)
        self.assertEqual(summary, json.loads((output / "result.json").read_text()))

    async def test_cancellation_during_sdk_initialization_is_terminal(self):
        output = self.root / "monitor"
        output.mkdir()
        idle = float(os.environ.get("OBS_TEST_MCP_IDLE_S", 60.0))
        params = StdioServerParameters(command=sys.executable, args=["-c", f"import time; time.sleep({idle})"])
        with patch("validate_mcp_live.StdioServerParameters", return_value=params):
            task = asyncio.create_task(monitor(self.connection, output, self.root / "cursor.json"))
            try:
                await self.wait_monitor(output, lambda summary: summary["status"] == "starting")
            finally:
                task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "cancelled")
        self.assertEqual(summary["pages"], 0)
        self.assertIsNone(summary["last_successful_page_utc"])
        self.assertFalse(summary["connection_active"])

    async def test_configuration_failure_is_terminal_before_sdk_start(self):
        output = self.root / "monitor"
        output.mkdir()
        self.connection.write_text("{")
        with self.assertRaises(json.JSONDecodeError):
            await monitor(self.connection, output, self.root / "cursor.json")
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["pages"], 0)
        self.assertIsNone(summary["session"])

    async def test_startup_failure_keeps_alert_feed_without_runtime_queries(self):
        output = self.root / "monitor"
        output.mkdir()
        self.bootstrap = {"initializing": False, "failure": "fixture startup traceback", "runtime_created": False}
        with patch.dict(os.environ, {"OBS_ALERT_MONITOR_POLL_S": "0"}):
            await monitor(self.connection, output, self.root / "cursor.json", max_pages=2)
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["pages"], 2)
        self.assertEqual(summary["startup_state"]["failure"], "fixture startup traceback")
        self.assertFalse(summary["runtime_state_available"])
        self.assertFalse(summary["stage_verified"])
        self.assertIsNone(summary["last_successful_state_utc"])
        self.assertFalse((output / "state.json").exists())
        self.assertFalse(any(request["type"] in ("observatory.identity", "observatory.state") for request in self.requests))
        self.assertEqual(self.accepted, 1)

    async def test_initialization_transitions_to_verified_runtime_without_reconnect(self):
        output = self.root / "monitor"
        output.mkdir()
        self.bootstrap_sequence = [
            {"initializing": True, "failure": None, "runtime_created": True},
            {"initializing": False, "failure": None, "runtime_created": True},
        ]
        with patch.dict(os.environ, {"OBS_ALERT_MONITOR_POLL_S": "0", "OBS_ALERT_MONITOR_REPORT_S": "0"}):
            await monitor(self.connection, output, self.root / "cursor.json", max_pages=2)
        commands = [request["type"] for request in self.requests]
        self.assertEqual(commands[:3], ["observatory.bootstrap_status", "observatory.alerts", "observatory.bootstrap_status"])
        self.assertEqual(commands[3:], ["observatory.identity", "observatory.alerts", "observatory.state"])
        summary = json.loads((output / "monitor.json").read_text())
        self.assertTrue(summary["runtime_state_available"])
        self.assertTrue(summary["stage_verified"])
        self.assertEqual(self.accepted, 1)

    async def test_bootstrap_rejects_configured_process_mismatch(self):
        output = self.root / "monitor"
        output.mkdir()
        self.connection.write_text(json.dumps({**self.config, "pid": 124}))
        with self.assertRaises(BaseExceptionGroup):
            await monitor(self.connection, output, self.root / "cursor.json", max_pages=1)
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["pages"], 0)
        self.assertIn("differs from the selected connection", summary["error_traceback"])

    async def test_bootstrap_process_change_cannot_retarget_monitor(self):
        output = self.root / "monitor"
        output.mkdir()
        self.bootstrap_sequence = [dict(self.bootstrap), {**self.bootstrap, "pid": 124}]
        with patch.dict(os.environ, {"OBS_ALERT_MONITOR_POLL_S": "0"}):
            with self.assertRaises(BaseExceptionGroup):
                await monitor(self.connection, output, self.root / "cursor.json", max_pages=2)
        summary = json.loads((output / "monitor.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["pid"], 123)
        self.assertEqual(summary["pages"], 1)
        self.assertIn("unexpected bootstrap process", summary["error_traceback"])

    async def test_startup_retry_preserves_feed_and_immediately_samples_recovered_state(self):
        output = self.root / "monitor"
        output.mkdir()
        self.bootstrap_sequence = [{"initializing": False, "failure": "retained fixture failure", "runtime_created": False}, dict(self.bootstrap)]
        with patch.dict(os.environ, {"OBS_ALERT_MONITOR_POLL_S": "0"}):
            await monitor(self.connection, output, self.root / "cursor.json", max_pages=2)
        summary = json.loads((output / "monitor.json").read_text())
        self.assertTrue(summary["runtime_state_available"])
        self.assertIsNotNone(summary["last_successful_state_utc"])
        self.assertEqual(summary["pages"], 2)
        self.assertEqual(self.accepted, 1)
        rows = [json.loads(line) for line in (output / "protocol.jsonl").read_text().splitlines()]
        bootstrap = [
            row["response"]["structuredContent"] for row in rows if row.get("request", {}).get("arguments", {}).get("command") == "observatory.bootstrap_status"
        ]
        self.assertEqual(bootstrap[0]["failure"], "retained fixture failure")
        self.assertIsNone(bootstrap[1]["failure"])


if __name__ == "__main__":
    unittest.main()
