"""Exercise persistent control sockets without a native application."""

import concurrent.futures
import json
import os
import socketserver
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from control import SessionClient, call, watch_alerts


@dataclass
class WireResponse:
    chunks: tuple
    close: bool = False


class Endpoint(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, respond):
        self.respond = respond
        self.requests = []
        self.accepted = []
        self.closed = []
        self.lock = threading.Lock()
        self.closed_event = threading.Event()
        super().__init__(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.shutdown()
        self.server_close()
        self.thread.join()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        with self.server.lock:
            identifier = len(self.server.accepted)
            self.server.accepted.append(identifier)
        data = bytearray()
        try:
            while True:
                chunk = self.request.recv(int(os.environ.get("OBS_TEST_CLIENT_CHUNK_BYTES", 65536)))
                if not chunk:
                    return
                data.extend(chunk)
                try:
                    request = json.loads(data)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                data.clear()
                with self.server.lock:
                    self.server.requests.append((identifier, request))
                response = self.server.respond(request)
                if response is None:
                    return
                if isinstance(response, WireResponse):
                    for chunk in response.chunks:
                        self.request.sendall(chunk)
                    if response.close:
                        return
                    continue
                if isinstance(response, bytes):
                    self.request.sendall(response)
                    return
                self.request.sendall(json.dumps(response, ensure_ascii=False).encode())
        finally:
            with self.server.lock:
                self.server.closed.append(identifier)
            self.server.closed_event.set()


class PersistentTransportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / "connection.json"
        self.stall = float(os.environ.get("OBS_TEST_CLIENT_STALL_S", 5.0))

    def connect(self, respond):
        endpoint = Endpoint(respond)
        self.addCleanup(endpoint.close)
        self.config = {
            "session": "owned",
            "host": endpoint.server_address[0],
            "port": endpoint.server_address[1],
            "stage": "/fixture.usdc",
            "log_directory": str(self.root),
        }
        self.path.write_text(json.dumps(self.config))
        client = SessionClient(self.path)
        self.addCleanup(client.close)
        return endpoint, client

    def identity(self, session="owned", pid=123):
        return {
            "status": "success",
            "result": {"session": session, "pid": pid, "stage": self.config["stage"], "endpoint": {key: self.config[key] for key in ("host", "port")}},
        }

    def rows(self):
        return [json.loads(line) for line in (self.root / "connector.jsonl").read_text().splitlines()]

    def test_reuses_one_socket_and_retains_every_complete_exchange(self):
        endpoint, client = self.connect(lambda request: {"status": "success", "result": request})
        first = client.command("observatory.state")
        second = client.command("observatory.alerts", {"cursor": {"offset": 10}})
        self.assertEqual(len(endpoint.accepted), 1)
        self.assertEqual(len(endpoint.requests), 2)
        rows = self.rows()
        self.assertEqual([row["response"] for row in rows], [first, second])
        for row in rows:
            self.assertEqual(json.loads(bytes.fromhex(row["response_bytes_hex"])), row["response"])
            self.assertEqual(row["request"]["session"], "owned")
            self.assertGreaterEqual(row["elapsed_s"], 0)
        client.close()
        self.assertTrue(client.binding()["transport"]["requires_reconnect"])
        with self.assertRaisesRegex(RuntimeError, "explicitly reconnect"):
            client.command("observatory.state")
        self.assertEqual(len(endpoint.accepted), 1)

    def test_partial_utf8_chunks_are_one_complete_response(self):
        endpoint, client = self.connect(lambda request: {"status": "success", "result": {"label": "écliptique 日本"}})
        with patch.dict(os.environ, {"OBS_MCP_CHUNK_BYTES": "1"}):
            self.assertEqual(client.command("observatory.state")["result"]["label"], "écliptique 日本")
            client.command("observatory.state")
        self.assertEqual(len(endpoint.accepted), 1)
        self.assertEqual(
            bytes.fromhex(self.rows()[0]["response_bytes_hex"]).decode(),
            json.dumps({"status": "success", "result": {"label": "écliptique 日本"}}, ensure_ascii=False),
        )

    def test_fragmented_quotes_escapes_containers_and_unicode_reuse_socket(self):
        expected = {"status": "success", "result": {"label": 'escaped \\" quote " and braces {[]} 日本 🌞', "nested": [[], {}, [{"value": "\\u1234"}]]}}
        raw = json.dumps(expected, ensure_ascii=False).encode()
        endpoint, client = self.connect(lambda request: WireResponse(tuple(raw[index : index + 1] for index in range(len(raw)))))
        with patch.dict(os.environ, {"OBS_MCP_CHUNK_BYTES": "1"}):
            self.assertEqual(client.command("first"), expected)
            self.assertEqual(client.command("second"), expected)
        self.assertEqual(len(endpoint.accepted), 1)
        self.assertEqual([bytes.fromhex(row["response_bytes_hex"]) for row in self.rows()], [raw, raw])

    def test_large_response_decodes_the_complete_document_once(self):
        count = int(os.environ.get("OBS_TEST_CLIENT_LARGE_RESPONSE_BYTES", 4194304))
        label = ('layer \\"日本 {[quoted]}\n' * (count // len('layer \\"日本 {[quoted]}\n') + 1))[:count]
        expected = {"status": "success", "result": {"layer": label}}
        raw = json.dumps(expected, ensure_ascii=False).encode()
        endpoint, client = self.connect(lambda request: WireResponse((raw,)))
        decode = json.loads
        large_decodes = []

        def load(value, *args, **kwargs):
            if isinstance(value, bytearray) and len(value) > count:
                large_decodes.append(len(value))
            return decode(value, *args, **kwargs)

        with patch("control.json.loads", side_effect=load), patch.dict(os.environ, {"OBS_MCP_CHUNK_BYTES": "4096"}):
            result = client.command("large")
        self.assertEqual(result, expected)
        self.assertEqual(large_decodes, [len(raw)])
        self.assertEqual(bytes.fromhex(self.rows()[0]["response_bytes_hex"]), raw)
        self.assertEqual(client.command("again"), expected)
        self.assertEqual(len(endpoint.accepted), 1)

    def test_malformed_complete_reply_fences_transport_and_retains_all_bytes(self):
        cases = (
            (b'{"status":"success",}', json.JSONDecodeError),
            (b'{"value":"bad\\q"}', json.JSONDecodeError),
            (b'{"value":[}', ValueError),
            (b'{"value":"\xff"}', UnicodeDecodeError),
            (b"{}false", json.JSONDecodeError),
            (b"{}{}", json.JSONDecodeError),
        )
        for raw, error in cases:
            with self.subTest(raw=raw):
                endpoint, client = self.connect(lambda request, raw=raw: WireResponse((raw,), True))
                with self.assertRaises(error):
                    client.command("malformed")
                row = self.rows()[-1]
                self.assertEqual(bytes.fromhex(row["response_bytes_hex"]), raw)
                self.assertIn("unknown", row["outcome"])
                self.assertNotIn("response", row)
                self.assertTrue(client.binding()["transport"]["requires_reconnect"])
                with self.assertRaisesRegex(RuntimeError, "explicitly reconnect"):
                    client.command("must-not-replay")
                self.assertEqual(len(endpoint.requests), 1)

    def test_response_whitespace_and_self_delimited_array_keep_all_received_bytes(self):
        raw = b' \r\n[{},[1,2],"braces {}"]\t '
        endpoint, client = self.connect(lambda request: WireResponse((raw,)))
        self.assertEqual(client.command("array"), [{}, [1, 2], "braces {}"])
        self.assertEqual(bytes.fromhex(self.rows()[0]["response_bytes_hex"]), raw)

    def test_truncated_escape_or_unicode_at_eof_remains_unknown(self):
        for raw in (b'{"value":"escaped\\', b'{"value":"\xe6\x97'):
            with self.subTest(raw=raw):
                endpoint, client = self.connect(lambda request, raw=raw: WireResponse(tuple(raw[index : index + 1] for index in range(len(raw))), True))
                with patch.dict(os.environ, {"OBS_MCP_CHUNK_BYTES": "1"}), self.assertRaisesRegex(ConnectionError, "complete response"):
                    client.command("truncated")
                self.assertEqual(bytes.fromhex(self.rows()[-1]["response_bytes_hex"]), raw)
                self.assertTrue(client.binding()["transport"]["requires_reconnect"])
                self.assertEqual(len(endpoint.requests), 1)

    def test_native_action_failure_does_not_poison_complete_framing(self):
        endpoint, client = self.connect(
            lambda request: {"status": "error", "message": "missing prerequisite"} if request["type"] == "observatory.action" else {"status": "success"}
        )
        self.assertEqual(client.command("observatory.action")["status"], "error")
        self.assertEqual(client.command("observatory.state")["status"], "success")
        self.assertEqual(len(endpoint.accepted), 1)

    def test_incomplete_reply_closes_without_replay_until_explicit_reconnect(self):
        def respond(request):
            if request["type"] == "observatory.action":
                return b'{"status":"success","result":'
            if request["type"] == "observatory.identity":
                return self.identity()
            return {"status": "success"}

        endpoint, client = self.connect(respond)
        with self.assertRaisesRegex(ConnectionError, "complete response"):
            client.command("observatory.action", {"action": "play"})
        self.assertTrue(client.binding()["transport"]["requires_reconnect"])
        with self.assertRaisesRegex(RuntimeError, "explicitly reconnect"):
            client.command("observatory.action", {"action": "play"})
        self.assertEqual(len(endpoint.requests), 1)
        self.assertEqual(len(endpoint.accepted), 1)
        row = self.rows()[0]
        self.assertEqual(bytes.fromhex(row["response_bytes_hex"]), b'{"status":"success","result":')
        self.assertIn("unknown", row["outcome"])
        self.assertNotIn("response", row)
        client.reconnect("owned", 123, self.config["stage"], self.config["host"], self.config["port"])
        client.command("observatory.state")
        self.assertEqual(len(endpoint.accepted), 2)
        self.assertEqual([request["type"] for _, request in endpoint.requests], ["observatory.action", "observatory.identity", "observatory.state"])

    def test_disconnect_with_no_reply_is_retained_without_retry(self):
        endpoint, client = self.connect(lambda request: None)
        with self.assertRaises(ConnectionError):
            client.command("observatory.action", {"action": "step"})
        self.assertEqual(len(endpoint.requests), 1)
        self.assertEqual(self.rows()[0]["response_bytes_hex"], "")
        self.assertFalse(client.binding()["transport"]["connected"])

    def test_stale_file_cannot_retarget_and_reconnect_commits_only_verified_identity(self):
        native_session = ["owned"]

        def respond(request):
            if request["session"] != native_session[0]:
                return {"status": "error", "message": "stale session"}
            if request["type"] == "observatory.identity":
                return self.identity(native_session[0])
            return {"status": "success", "result": {"session": request["session"]}}

        endpoint, client = self.connect(respond)
        client.command("observatory.state")
        native_session[0] = "successor"
        changed = {**self.config, "session": "successor"}
        self.path.write_text(json.dumps(changed))
        self.assertEqual(client.command("observatory.state")["status"], "error")
        self.assertEqual(endpoint.requests[-1][1]["session"], "owned")
        self.assertEqual(len(endpoint.accepted), 1)
        with self.assertRaisesRegex(ValueError, "connection file"):
            client.reconnect("other", 123, self.config["stage"], self.config["host"], self.config["port"])
        self.assertEqual(len(endpoint.accepted), 1)
        with self.assertRaisesRegex(ValueError, "live native"):
            client.reconnect("successor", 124, self.config["stage"], self.config["host"], self.config["port"])
        self.assertEqual(client.configuration, self.config)
        self.assertTrue(client.binding()["transport"]["connected"])
        result = client.reconnect("successor", 123, self.config["stage"], self.config["host"], self.config["port"])
        self.assertEqual(result["bound"]["session"], "successor")
        self.assertEqual(client.command("observatory.state")["result"]["session"], "successor")
        self.assertEqual(len(endpoint.accepted), 3)
        self.assertEqual(endpoint.requests[-1][0], endpoint.requests[-2][0])

    def test_concurrent_commands_wait_for_the_previous_complete_response(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def respond(request):
            if request["type"] == "first":
                entered.set()
                if not release.wait(self.stall):
                    raise RuntimeError("test synchronization stalled")
            return {"status": "success", "result": request["type"]}

        endpoint, client = self.connect(respond)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(client.command, "first")
            self.assertTrue(entered.wait(self.stall))
            second = pool.submit(client.command, "second")
            self.assertEqual([request["type"] for _, request in endpoint.requests], ["first"])
            release.set()
            self.assertEqual(first.result(self.stall)["result"], "first")
            self.assertEqual(second.result(self.stall)["result"], "second")
        self.assertEqual(len(endpoint.accepted), 1)
        self.assertEqual(len(self.rows()), 2)

    def test_standalone_calls_remain_one_shot(self):
        endpoint, client = self.connect(lambda request: {"status": "success"})
        call(self.path, "observatory.state")
        call(self.path, "observatory.state")
        self.assertEqual(len(endpoint.accepted), 2)
        self.assertEqual(len(self.rows()), 2)
        self.assertFalse(client.binding()["transport"]["connected"])

    def test_cli_monitor_reuses_connection_and_closes_on_interrupt(self):
        count = [0]

        def respond(request):
            count[0] += 1
            return {
                "status": "success",
                "result": {
                    "session": "selected",
                    "entries": [],
                    "log_path": "/native.log",
                    "next_cursor": {"offset": count[0]},
                    "counts": {},
                    "has_more": count[0] == 1,
                },
            }

        endpoint, client = self.connect(respond)
        with patch("control.time.sleep", side_effect=KeyboardInterrupt), patch("builtins.print"):
            with self.assertRaises(KeyboardInterrupt):
                watch_alerts(self.path, session="selected")
        self.assertEqual(len(endpoint.accepted), 1)
        self.assertTrue(endpoint.closed_event.wait(self.stall))
        self.assertTrue(all(request["session"] == "selected" for _, request in endpoint.requests))
        self.assertEqual(endpoint.requests[-1][1]["params"]["cursor"], {"offset": 1})

    def test_reconnect_does_not_reread_configuration_during_commit(self):
        def respond(request):
            if request["type"] == "observatory.identity":
                self.path.write_text("interrupted external update")
                return self.identity()
            return {"status": "success"}

        endpoint, client = self.connect(respond)
        client.command("observatory.state")
        result = client.reconnect("owned", 123, self.config["stage"], self.config["host"], self.config["port"])
        self.assertEqual(result["bound"], result["configured"])
        self.assertEqual(client.configuration, self.config)
        self.assertEqual(client.command("observatory.state")["status"], "success")
        self.assertEqual(len(endpoint.accepted), 2)

    def test_ledger_failure_closes_connection_after_sent_request(self):
        endpoint, client = self.connect(lambda request: {"status": "success"})
        original = Path.open

        def open_path(path, *args, **kwargs):
            if path.name == "connector.jsonl":
                raise OSError("ledger unavailable")
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", open_path):
            with self.assertRaisesRegex(OSError, "ledger unavailable"):
                client.command("observatory.action", {"action": "play"})
        self.assertTrue(client.binding()["transport"]["requires_reconnect"])
        self.assertEqual(len(endpoint.requests), 1)

    def test_read_stall_closes_socket_without_replaying_command(self):
        release = threading.Event()
        entered = threading.Event()

        def respond(request):
            entered.set()
            release.wait(self.stall)
            return

        endpoint, client = self.connect(respond)
        try:
            with patch.dict(os.environ, {"OBS_MCP_READ_STALL_S": os.environ.get("OBS_TEST_CLIENT_READ_STALL_S", "0.05")}):
                with self.assertRaises(TimeoutError):
                    client.command("observatory.action", {"action": "play"})
            self.assertTrue(entered.is_set())
            self.assertEqual(len(endpoint.requests), 1)
            self.assertTrue(client.binding()["transport"]["requires_reconnect"])
            self.assertIn("unknown", self.rows()[0]["outcome"])
        finally:
            release.set()


if __name__ == "__main__":
    unittest.main()
