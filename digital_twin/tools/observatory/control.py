"""Session-bound native Isaac command client with recorded requests and responses."""

import argparse
import json
import re
import socket
import sys
import threading
import time
from pathlib import Path

study = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from observatory.common import atomic_json, knob, utc


def response_failed(response):
    if not isinstance(response, dict) or response.get("status") == "error":
        return True
    result = response.get("result")
    return isinstance(result, dict) and result.get("status") == "error"


class _JSONResponseBoundary:
    structure = re.compile(rb'[{}\[\]"]')
    quoted = re.compile(rb'["\\]')
    whitespace = re.compile(rb"[ \t\r\n]")

    def __init__(self):
        self.started = False
        self.stack = []
        self.in_string = False
        self.escaped = False
        self.scalar = False
        self.complete = False

    def feed(self, chunk):
        offset = 0
        if not self.started:
            while offset < len(chunk) and chunk[offset] in b" \t\r\n":
                offset += 1
            if offset == len(chunk):
                return False
            self.started = True
            self.scalar = chunk[offset] not in b'{["'
        if self.scalar:
            self.complete = self.whitespace.search(chunk, offset) is not None
            return self.complete
        while offset < len(chunk):
            if self.escaped:
                self.escaped = False
                offset += 1
                continue
            match = (self.quoted if self.in_string else self.structure).search(chunk, offset)
            if match is None:
                return False
            value = match.group()
            offset = match.end()
            if self.in_string:
                if value == b"\\":
                    self.escaped = True
                    continue
                self.in_string = False
                if not self.stack:
                    self.complete = True
                    return True
            elif value == b'"':
                self.in_string = True
            elif value in (b"{", b"["):
                self.stack.append(value)
            else:
                expected = b"{" if value == b"}" else b"["
                if not self.stack or self.stack.pop() != expected:
                    raise ValueError("native JSON response has mismatched containers")
                if not self.stack:
                    self.complete = True
                    return True
        return False


class _PersistentTransport:
    def __init__(self):
        self.socket = None
        self.requires_reconnect = False

    def acquire(self, configuration):
        if self.requires_reconnect:
            raise RuntimeError("native transport closed; inspect the previous outcome and explicitly reconnect before sending another command")
        if self.socket is None:
            self.socket = socket.create_connection((configuration["host"], configuration["port"]), timeout=knob("OBS_MCP_CONNECT_STALL_S", 10.0))
            self.socket.settimeout(knob("OBS_MCP_READ_STALL_S", 60.0))
        return self.socket

    def close(self):
        sock, self.socket = self.socket, None
        self.requires_reconnect = True
        if sock is not None:
            sock.close()


def call(connection, command, params=None, session=None, configuration=None, transport=None):
    connection = Path(connection)
    config = dict(configuration) if configuration is not None else json.loads(connection.read_text())
    expected = session or config["session"]
    request = {"session": expected, "type": command, "params": params or {}}
    started = time.perf_counter()
    row = {"utc": utc(), "request": request, "endpoint": {"host": config["host"], "port": config["port"]}}
    data = bytearray()
    sock = None
    boundary = _JSONResponseBoundary()
    try:
        if transport is None:
            sock = socket.create_connection((config["host"], config["port"]), timeout=knob("OBS_MCP_CONNECT_STALL_S", 10.0))
            sock.settimeout(knob("OBS_MCP_READ_STALL_S", 60.0))
        else:
            sock = transport.acquire(config)
        sock.sendall(json.dumps(request).encode())
        while True:
            chunk = sock.recv(knob("OBS_MCP_CHUNK_BYTES", 65536))
            if not chunk:
                if boundary.scalar and boundary.started:
                    response = json.loads(data)
                    break
                raise ConnectionError("native endpoint closed before a complete response")
            data.extend(chunk)
            if boundary.feed(chunk):
                response = json.loads(data)
                break
        row["response"] = response
        return response
    except BaseException as exc:
        if transport is not None:
            transport.close()
        row.update(error={"type": type(exc).__name__, "message": str(exc)}, outcome="unknown; inspect session and operation before retrying")
        raise
    finally:
        if transport is None and sock is not None:
            sock.close()
        row.update(response_bytes_hex=data.hex(), elapsed_s=time.perf_counter() - started)
        path = Path(config["log_directory"]) / "connector.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        except BaseException:
            if transport is not None:
                transport.close()
            raise


def undeclared_parameters(capabilities, action, params):
    """Parameter names a request gives that the session's action does not declare, with the names it does; an undeclared action is refused."""
    declared = capabilities.get("action_parameters", {})
    if action not in declared:
        raise ValueError(f"the session declares no action {action!r}; it declares {sorted(declared)}")
    accepted = sorted(row["name"] for row in declared[action]["parameters"])
    extra = set() if declared[action].get("accepts_extra_keywords") else set(params) - set(accepted)
    return sorted(extra), accepted


class SessionClient:
    def __init__(self, connection, session=None):
        self.connection = Path(connection)
        self.configuration = json.loads(self.connection.read_text())
        self.native_identity = None
        if session is not None:
            self.configuration["session"] = session
        self._lock = threading.RLock()
        self._transport = _PersistentTransport()
        self._declared = None

    def command(self, command, params=None):
        with self._lock:
            return call(self.connection, command, params, session=self.configuration["session"], configuration=self.configuration, transport=self._transport)

    def action(self, action, params):
        """Dispatch a director action after refusing parameters the bound session's action does not declare, so a malformed request never reaches the native console."""
        with self._lock:
            session = self.configuration["session"]
            if self._declared is None or self._declared[0] != session:
                response = self.command("observatory.capabilities")
                if response_failed(response):
                    raise RuntimeError(f"action parameter discovery failed: {response}")
                self._declared = (session, response.get("result", response))
            unknown, accepted = undeclared_parameters(self._declared[1], action, params)
            if unknown:
                raise ValueError(f"action {action!r} takes no parameter {unknown}; it accepts {accepted}; nothing was sent to the session")
            return self.command("observatory.action", {"action": action, **params})

    def close(self):
        with self._lock:
            self._transport.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def binding(self):
        with self._lock:
            keys = ("session", "host", "port", "stage")
            candidate = json.loads(self.connection.read_text())
            return {
                "status": "success",
                "bound": {key: self.configuration[key] for key in keys},
                "configured": {key: candidate[key] for key in keys},
                "native_identity": self.native_identity,
                "automatic_retarget": False,
                "transport": {"connected": self._transport.socket is not None, "requires_reconnect": self._transport.requires_reconnect},
            }

    def reconnect(self, expected_session, expected_pid, expected_stage, expected_host, expected_port):
        with self._lock:
            return self._reconnect(expected_session, expected_pid, expected_stage, expected_host, expected_port)

    def _reconnect(self, expected_session, expected_pid, expected_stage, expected_host, expected_port):
        candidate = json.loads(self.connection.read_text())
        expected = {"session": expected_session, "stage": expected_stage, "host": expected_host, "port": expected_port}
        if type(expected_pid) is not int or expected_pid < 1:
            raise ValueError("expected_pid must identify the intended live native process")
        if any(candidate.get(key) != value for key, value in expected.items()):
            raise ValueError("connection file does not match the explicitly selected session, stage and endpoint")
        keys = ("session", "host", "port", "stage")
        previous = {key: self.configuration[key] for key in keys}
        provisional = _PersistentTransport()
        try:
            response = call(self.connection, "observatory.identity", session=expected_session, configuration=candidate, transport=provisional)
            if response_failed(response):
                raise RuntimeError(f"identity verification failed: {response}")
            identity = response.get("result", response)
            if any(
                identity.get(key) != value
                for key, value in {
                    "session": expected_session,
                    "pid": expected_pid,
                    "stage": expected_stage,
                    "endpoint": {"host": expected_host, "port": expected_port},
                }.items()
            ):
                raise ValueError("live native identity does not match the explicitly selected process, stage and endpoint")
            result = {
                "status": "success",
                "previous_binding": previous,
                "bound": {key: candidate[key] for key in keys},
                "configured": {key: candidate[key] for key in keys},
                "native_identity": identity,
                "automatic_retarget": False,
                "transport": {"connected": provisional.socket is not None, "requires_reconnect": False},
                "reconnected": True,
            }
            self._transport.close()
            self._transport = provisional
            self.configuration = candidate
            self.native_identity = identity
        except BaseException:
            provisional.close()
            raise
        return result


def load_alert_cursor(path, session):
    if path is None or not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text())
    if data.get("schema") == "observatory-alert-cursor-v1":
        if data.get("session") != session:
            raise ValueError("persisted alert cursor belongs to another native session")
        return data["cursor"]
    if "file_id" not in data or "anchor_sha256" not in data:
        raise ValueError("legacy cursor requires the native file identity and byte anchor")
    return data


def accept_alert_page(response, session, cursor_file=None):
    if response_failed(response):
        raise RuntimeError(f"native alert query failed: {response}")
    data = response.get("result", response)
    if data.get("session") != session:
        raise RuntimeError("native alert response belongs to another session")
    for entry in data["entries"]:
        print(entry["raw"], end="" if entry["raw"].endswith("\n") else "\n", flush=True)
    if cursor_file is not None:
        atomic_json(
            Path(cursor_file),
            {"schema": "observatory-alert-cursor-v1", "utc": utc(), "session": session, "log_path": data["log_path"], "cursor": data["next_cursor"]},
        )
    return data


def watch_alerts(connection, session=None, cursor_file=None):
    with SessionClient(connection, session=session) as client:
        config = client.configuration
        expected = config["session"]
        cursor = load_alert_cursor(cursor_file, expected)
        last_report = 0.0
        print(
            f"Watching native Isaac console session={expected} endpoint={config['host']}:{config['port']}; complete replies retained in {config['log_directory']}/connector.jsonl",
            flush=True,
        )
        while True:
            response = client.command("observatory.alerts", {"cursor": cursor})
            data = accept_alert_page(response, expected, cursor_file)
            now = time.monotonic()
            if data["entries"] or now - last_report >= knob("OBS_ALERT_MONITOR_REPORT_S", 30.0):
                print(
                    f"Console monitor utc={utc()} session={expected} path={data['log_path']} cursor={data['next_cursor']} counts={data['counts']} startup={data.get('startup_state')}",
                    flush=True,
                )
                last_report = now
            cursor = data["next_cursor"]
            if not data["has_more"]:
                time.sleep(knob("OBS_ALERT_MONITOR_POLL_S", 2.0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--connection", required=True)
    p.add_argument("command", nargs="?")
    p.add_argument("--params", default="{}")
    p.add_argument("--session")
    p.add_argument("--watch-alerts", action="store_true", help="follow warning and error pages from the identified native Kit console")
    p.add_argument("--cursor-file", type=Path, help="resume and atomically retain the session-bound native log cursor")
    a = p.parse_args()
    if a.watch_alerts:
        if a.command or a.params != "{}":
            p.error("--watch-alerts cannot be combined with a command or params")
        try:
            watch_alerts(a.connection, a.session, a.cursor_file)
        except KeyboardInterrupt:
            print("Console monitor stopped; native application left running.", flush=True)
        raise SystemExit(0)
    if a.cursor_file:
        p.error("--cursor-file requires --watch-alerts")
    if a.command is None:
        p.error("provide a command or --watch-alerts")
    params = json.loads(a.params)
    if a.command == "observatory.action":
        with SessionClient(a.connection, a.session) as client:
            try:
                response = client.action(params.pop("action", None), params)
            except ValueError as exc:
                response = {"status": "error", "error_type": type(exc).__name__, "message": str(exc)}
    else:
        response = call(a.connection, a.command, params, a.session)
    print(json.dumps(response, indent=2))
    if response_failed(response):
        raise SystemExit(1)
