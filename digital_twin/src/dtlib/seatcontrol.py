"""Stdlib client for a warm Omniverse seat: broker verbs over the unix socket and Kit commands over the seat's loopback control port."""
from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass, field
from typing import Any


def knob(name: str, default: str) -> str:
    """Environment knob with a documented inline default at the call site."""
    return os.environ.get(name, default)


BROKER_SOCKET = knob("OV_POOL_SOCKET", "/run/jwst-ov-pool/broker.sock")
TENSOR_VIEW_FAILURE_MARKERS = tuple(
    knob("DT_SEAT_PHYSICS_FAILURE_MARKERS",
         "Failed to create simulation view|no active physics scene found|Failed to create simulation view with backend").split("|"))


def broker_call(request: dict[str, Any], socket_path: str = BROKER_SOCKET, stall_s: float | None = None) -> dict[str, Any]:
    """One request to the jwst-ov-pool broker; the caller's identity is the unix peer credential."""
    stall = float(knob("DT_SEAT_BROKER_STALL_S", "10")) if stall_s is None else stall_s
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(stall)
    sock.connect(socket_path)
    sock.sendall(json.dumps(request).encode())
    sock.shutdown(socket.SHUT_WR)
    chunks = []
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
    sock.close()
    return json.loads(b"".join(chunks).decode())


DIRECT_SEAT = "direct"
DIRECT_STATE_FILE = knob("DT_DIRECT_STATE_FILE", os.path.expanduser("~/.local/state/jwst-gui/direct.json"))


def direct_session() -> dict[str, Any]:
    """The direct session's state file written by `jwst-gui seat` (D-211): its control port stands in for a broker lease."""
    path = DIRECT_STATE_FILE
    if not os.path.exists(path):
        raise FileNotFoundError(f"no direct session state at {path}; start one with JWST_GUI_SEAT=direct jwst-gui seat")
    with open(path, encoding="utf-8") as handle:
        state = json.load(handle)
    port = int(state.get("mcp_port") or 0)
    if port <= 0:
        raise ValueError(f"{path} carries no mcp_port")
    return {"ok": True, "seat": DIRECT_SEAT, "mcp_port": port, "stage": state.get("stage"), "pool": state.get("pool"), "uuid": state.get("uuid")}


def resolve_seat(seat: str) -> dict[str, Any]:
    """Ask the broker for the seat's control port (or read the direct session's state); a refused seat raises with the broker's own detail."""
    if seat == DIRECT_SEAT:
        return direct_session()
    info = broker_call({"verb": "mcpinfo", "seat": seat})
    if not info.get("ok"):
        raise PermissionError(f"broker refused mcpinfo for seat {seat!r}: {info.get('detail')}")
    return info


def checkout_seat(seat: str, client_ip: str | None = None) -> dict[str, Any]:
    """Take (or renew) the seat lease so the pool manager stops reverting the stage under us; a direct session has no lease to take."""
    if seat == DIRECT_SEAT:
        return direct_session()
    request: dict[str, Any] = {"verb": "checkout", "seat": seat}
    if client_ip:
        request["client_ip"] = client_ip
    return broker_call(request)


def release_seat(seat: str) -> dict[str, Any]:
    """Release the seat lease; the manager resets the seat to its team stage afterwards. A direct session keeps its stage."""
    if seat == DIRECT_SEAT:
        return {"ok": True, "seat": DIRECT_SEAT, "detail": "direct session: nothing to release"}
    return broker_call({"verb": "release", "seat": seat})


class SeatCommandError(RuntimeError):
    """The Kit-side handler answered with status error; the socket stays healthy."""


@dataclass
class SeatClient:
    """Persistent JSON-over-TCP client for the isaac.sim.mcp_extension control port of one seat."""

    host: str = "127.0.0.1"
    port: int = 0
    stall_s: float = field(default_factory=lambda: float(knob("DT_SEAT_COMMAND_STALL_S", "300")))
    sock: socket.socket | None = field(default=None, repr=False)

    @classmethod
    def for_seat(cls, seat: str) -> SeatClient:
        """Client bound to the seat's broker-resolved loopback port."""
        return cls(port=int(resolve_seat(seat)["mcp_port"]))

    def connect(self) -> None:
        """Open the persistent socket if it is not already open."""
        if self.sock is not None:
            return
        sock = socket.create_connection((self.host, self.port), timeout=self.stall_s)
        sock.settimeout(self.stall_s)
        self.sock = sock

    def close(self) -> None:
        """Close the persistent socket."""
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def call(self, command: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one command and return its result dict; handler errors raise SeatCommandError with the message verbatim."""
        self.connect()
        assert self.sock is not None
        payload = json.dumps({"type": command, "params": params or {}}).encode("utf-8")
        t0 = time.time()
        try:
            self.sock.sendall(payload)
            chunks: list[bytes] = []
            while True:
                chunk = self.sock.recv(65536)
                if not chunk:
                    raise ConnectionError("seat closed the control socket mid-response")
                chunks.append(chunk)
                try:
                    response = json.loads(b"".join(chunks).decode("utf-8"))
                    break
                except json.JSONDecodeError:
                    continue
        except (OSError, ConnectionError):
            self.close()
            raise
        if response.get("status") == "error":
            raise SeatCommandError(str(response.get("message", "unknown error from seat")))
        result = response.get("result", {})
        if isinstance(result, dict):
            result.setdefault("_elapsed_ms", int((time.time() - t0) * 1000))
        return result

    def wait_until(self, predicate, poll_s: float | None = None, stall_s: float | None = None, label: str = "condition"):
        """Poll a read-only predicate until it returns a truthy value or the stall window passes with no change."""
        poll = float(knob("DT_SEAT_POLL_S", "1.0")) if poll_s is None else poll_s
        stall = float(knob("DT_SEAT_WAIT_STALL_S", "120")) if stall_s is None else stall_s
        t0 = time.time()
        last_change = t0
        last_value = None
        while True:
            value = predicate()
            if value:
                return value
            if value != last_value:
                last_value, last_change = value, time.time()
            if time.time() - last_change > stall:
                raise TimeoutError(f"{label} not reached; no change for {stall:.0f}s after {time.time() - t0:.0f}s")
            time.sleep(poll)

    def logs(self, count: int | None = None, since_last_play: bool = True) -> list[str]:
        """Kit WARN/ERROR buffer plus captured prints, newest last."""
        n = int(knob("DT_SEAT_LOG_COUNT", "200")) if count is None else count
        result = self.call("simulation.get_logs", {"count": n, "since_last_play": since_last_play, "clear": False})
        return list(result.get("logs", []))


def physics_failures(lines: list[str]) -> list[str]:
    """Log lines that carry the tensor-view or physics-scene failure signatures."""
    return [line for line in lines if any(marker in line for marker in TENSOR_VIEW_FAILURE_MARKERS)]


def error_lines(lines: list[str]) -> list[str]:
    """Log lines tagged as errors by Kit."""
    return [line for line in lines if "[Error]" in line]
