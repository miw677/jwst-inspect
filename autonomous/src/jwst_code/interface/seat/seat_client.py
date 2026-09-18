"""Client-side access to the workstation's per-team Omniverse seat.

This module runs in the Dashboard CPU service.  It never chooses a team, MIG
UUID, service account, Slurm job, or WebRTC port: ``jwst-ov-pool`` derives the
team from the caller's Unix credentials and returns the assigned endpoints.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess


_SEAT_NAME_PATTERN = r"[a-z][a-z0-9_-]{0,31}"


class SeatError(RuntimeError):
    """The team-seat broker or its Isaac control socket rejected a request."""


class SeatClient:
    """Acquire a team seat, stage one flight and dispatch through the existing workstation protocol."""

    # Public lifecycle: availability -> checkout -> workspace -> dispatch -> release.
    def __init__(self, *, execute=subprocess.run, connect=socket.create_connection, pool_command="jwst-ov-pool"):
        """Keep the command/socket transports injectable; let the broker resolve the caller's team."""
        self.execute = execute
        self.connect = connect
        self.pool_command = pool_command

    def available(self) -> bool:
        """Ask the broker itself; a retired or stopped pool answers ok=false and reads unavailable."""
        if os.name == "nt" or shutil.which(self.pool_command) is None:
            return False
        try:
            return bool(self._call_broker("status").get("ok"))
        except SeatError:
            return False

    def checkout(self) -> dict:
        """Request the caller's team seat; preserve waiting responses and validate assigned endpoints."""
        client_ip = self.client_ip()
        if not re.fullmatch(r"\d+(?:\.\d+){3}", client_ip):
            raise SeatError(
                "Cannot determine this laptop's Tailscale IPv4 address from the "
                "SSH session; set JWST_SEAT_CLIENT_IP before starting the Dashboard"
            )
        payload = self._call_broker("checkout", "--client-ip", client_ip)
        if not payload.get("ok"):
            # A nonzero broker exit can mean waiting or refusal; its structured response distinguishes them.
            if payload.get("queued") or payload.get("status", {}).get("phase") in {"STARTING", "RESETTING"}:
                return payload
            raise SeatError(str(payload.get("detail") or "Seat checkout refused"))

        seat = str(payload.get("seat", ""))
        host = str(payload.get("public_ip", ""))
        if not re.fullmatch(_SEAT_NAME_PATTERN, seat):
            raise SeatError("Seat broker returned an invalid seat name")
        if not re.fullmatch(r"[-a-zA-Z0-9.]+", host):
            raise SeatError("Seat broker returned an invalid WebRTC host")
        for name in ("signal_port", "media_port", "mcp_port"):
            try:
                payload[name] = int(payload[name])
            except (KeyError, TypeError, ValueError) as exc:
                raise SeatError(f"Seat broker did not return a valid {name}") from exc
            if not 1 <= payload[name] <= 65535:
                raise SeatError(f"Seat broker returned an invalid {name}")
        payload["seat"] = seat
        payload["public_ip"] = host
        return payload

    def prepare_workspace(self, project: Path, *, seat: str, owner: str, run_id: str) -> Path:
        """Create a per-flight workspace and source snapshot; leave existing parent permissions unchanged."""
        if not re.fullmatch(_SEAT_NAME_PATTERN, seat):
            raise SeatError("Invalid seat name")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner):
            raise SeatError("Invalid workstation user name")
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise SeatError("Invalid Dashboard run ID")
        root = Path(os.environ.get("JWST_SEAT_RUN_ROOT", "/data/scratch/ov-pool/dashboard")).resolve()
        workspace = root / seat / owner / run_id
        if workspace.exists():
            raise SeatError(f"Seat workspace already exists: {workspace}")
        for path in (root, root / seat, root / seat / owner, workspace):
            if path.exists():
                if path.is_symlink() or not path.is_dir():
                    raise SeatError(f"Seat workspace parent is not a directory: {path}")
                continue
            path.mkdir()
            self.make_shared(path)

        self._copy_runtime_source(project, workspace / "source")
        return workspace

    def start_runtime(self, *, mcp_port: int, runtime_path: Path, specification: dict) -> dict:
        """Stop the idle timeline, stage the flight specification and load the prepared runtime file."""
        if not runtime_path.is_file():
            raise SeatError(f"Seat runtime is missing: {runtime_path}")
        encoded_specification = base64.b64encode(json.dumps(specification).encode()).decode()
        stage_specification = (
            "import base64,builtins,json\n"
            f"builtins._jwst_dashboard_pending_spec=json.loads(base64.b64decode({encoded_specification!r}))"
        )
        self.call(mcp_port, "simulation.stop", timeout=30)
        self.call(mcp_port, "simulation.execute_script", {"code": stage_specification}, timeout=30)
        try:
            return self.call(mcp_port, "simulation.reload_script", {"file_path": str(runtime_path)}, timeout=90)
        except BaseException:
            # Clear only the pending specification; the caller owns lease release and task status.
            clear_specification = (
                "import builtins\n"
                "if hasattr(builtins,'_jwst_dashboard_pending_spec'): del builtins._jwst_dashboard_pending_spec"
            )
            try:
                self.call(mcp_port, "simulation.execute_script", {"code": clear_specification}, timeout=10)
            except SeatError:
                pass
            raise

    def release(self, seat: str | None = None) -> dict:
        """Return the named or caller-owned seat, preserving the broker's reason if release fails."""
        options = ("--seat", seat) if seat else ()
        payload = self._call_broker("release", *options)
        if not payload.get("ok"):
            raise SeatError(str(payload.get("detail") or "Seat release failed"))
        return payload

    # Workspace helpers: copy runtime roots and apply shared service-group permissions.
    def _copy_runtime_source(self, project: Path, source: Path) -> None:
        """Copy runtime packages and optional package metadata, excluding Python and pytest caches."""
        source.mkdir()
        self.make_shared(source)
        for name in ("autonomous", "interface", "launchers"):
            origin = project / name
            if not origin.exists():
                raise SeatError(f"Seat source is missing required path: {origin}")
            shutil.copytree(
                origin, source / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            )
        package_metadata = project / "pyproject.toml"
        if package_metadata.is_file():
            shutil.copy2(package_metadata, source / package_metadata.name)
        for path in sorted(source.rglob("*")):
            self.make_shared(path)

    def make_shared(self, path: Path) -> None:
        """Make a new shared-seat path writable by all seat service accounts."""
        if os.name == "nt":
            return
        import grp

        gid = grp.getgrnam(os.environ.get("JWST_SEAT_SHARED_GROUP", "jwst")).gr_gid
        os.chown(path, -1, gid)
        path.chmod(0o2770 if path.is_dir() else 0o660)

    # Connection helpers: locate the laptop, call the broker and exchange one control command.
    @staticmethod
    def client_ip() -> str:
        """Use the explicit client IP first, followed by SSH_CONNECTION and SSH_CLIENT."""
        explicit = os.environ.get("JWST_SEAT_CLIENT_IP", "").strip()
        if explicit:
            return explicit
        for name in ("SSH_CONNECTION", "SSH_CLIENT"):
            fields = os.environ.get(name, "").split()
            if fields:
                return fields[0]
        return ""

    def _call_broker(self, verb: str, *options: str) -> dict:
        """Run one broker request and decode JSON, allowing nonzero exits with structured wait/refusal data."""
        result = self.execute(
            [self.pool_command, verb, *options], check=False, capture_output=True, text=True, timeout=30,
        )
        try:
            payload = json.loads(result.stdout)
        except (TypeError, json.JSONDecodeError) as exc:
            detail = (result.stderr or result.stdout).strip()
            raise SeatError(detail or f"{self.pool_command} returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise SeatError(f"{self.pool_command} returned an invalid response")
        return payload

    def call(self, port: int, command: str, params: dict | None = None, *, timeout=60) -> dict:
        """Send one local control command, assemble its JSON response and surface outer or nested errors."""
        request = json.dumps({"type": command, "params": params or {}}).encode()
        try:
            with self.connect(("127.0.0.1", int(port)), timeout=timeout) as stream:
                stream.sendall(request)
                stream.settimeout(timeout)
                data = b""
                response = None
                while True:
                    chunk = stream.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                    try:
                        response = json.loads(data.decode())
                        break
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        # Socket chunks may split either JSON tokens or a multibyte UTF-8 character.
                        continue
        except OSError as exc:
            raise SeatError(f"Seat MCP command {command} failed: {exc}") from exc
        if not data:
            raise SeatError(f"Seat MCP command {command} returned no data")
        if not isinstance(response, dict):
            raise SeatError(f"Seat MCP command {command} returned an invalid response")
        result = response.get("result", response)
        for payload in (response, result):
            if isinstance(payload, dict) and payload.get("status") == "error":
                raise SeatError(str(payload.get("message") or f"Seat MCP command {command} failed"))
        return result if isinstance(result, dict) else {"value": result}
