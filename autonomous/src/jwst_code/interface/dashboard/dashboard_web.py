"""Serve Dashboard pages and HTTP requests through a loopback-only connection.

FlightTasks owns flight lifecycle and result lookup. This module translates HTTP
requests, pins matching RT/PT bytes and manages the HTTP server's own lifecycle.
"""
from __future__ import annotations

from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import signal
import threading
from urllib.parse import parse_qs, urlsplit

from autonomous.behavior_cloning.p5_validate_flight import REGION_CHECKS
from autonomous.evaluation.artifact_io import json_safe, read_json
from interface.run_config import defaults, describe_policies, motion_profiles
from interface.flight_tasks import FlightTasks
from interface.learning_tasks import LearningTasks
from interface.dashboard.dashboard_workstation import connection_uid, write_json
from interface.runtime_assets import canonical_group2_factory_root


# ---- HTTP and service contracts ----------------------------------------------------------------

STATIC_ROOT = Path(__file__).parent / "dashboard_static"
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
HEALTH_IDENTITY_FIELDS = ("nonce", "user", "uid", "project", "root", "fingerprint", "job_id")
MAX_REQUEST_BYTES = 65536
DOWNLOAD_CHUNK_BYTES = 65536
PINNED_PAIR_LIMIT = 8
PLAYBACK_FIELDS = {"path", "policy", "seed", "steps", "u2_handoff", "region_history", "inspection_mode",
                   "segment_regions"}
SCHEDULER_POLL_INTERVAL_S = 3
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' ws: wss:; "
    "worker-src 'self' blob:; frame-src 'self'; frame-ancestors 'self'; base-uri 'none'; object-src 'none'"
)


# ---- Server construction and request handling --------------------------------------------------

def make_server(manager, host="127.0.0.1", port=8088, *, identity=None, owner_uid=None):
    """Create an unstarted server with its own request token, handler and bounded image-pair cache."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError("Bind to loopback and use an SSH tunnel")
    request_token = secrets.token_urlsafe(32)
    service_identity = identity
    pinned_pairs = OrderedDict()
    pair_lock = threading.Lock()
    learning = LearningTasks(manager)

    class DashboardRequestHandler(BaseHTTPRequestHandler):
        """Route one request while sharing only this server's manager, token and pinned pairs."""

        # Framework entry points keep their required HTTP method names.

        def do_GET(self):
            """Read configuration, flight results, images, downloads or a static page."""
            self._handle_request(write=False)

        def do_POST(self):
            """Create a flight or send a control command after owner/origin/token checks."""
            self._handle_request(write=True)

        def _handle_request(self, *, write: bool):
            """Validate once, dispatch by method and preserve the existing HTTP error responses."""
            try:
                self._validate_request(write=write)
                if write:
                    return self._dispatch_post()
                return self._dispatch_get()
            except (ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, 400)
            except PermissionError as exc:
                self._send_json({"error": str(exc)}, 403)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, 404)
            except Exception as exc:
                if not write and isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                    return
                if write:
                    self._send_json({"error": str(exc), "run_id": getattr(exc, "run_id", None)}, 409)
                else:
                    self._send_json({"error": str(exc)}, 500)

        # ---- Read and write route dispatch -----------------------------------------------------

        def _dispatch_get(self):
            """Select a read endpoint and delegate image/file transfer to the response helpers."""
            url = urlsplit(self.path)
            parts = url.path.strip("/").split("/")
            query = parse_qs(url.query)
            if url.path == "/api/health":
                public_identity = (
                    {key: service_identity[key] for key in HEALTH_IDENTITY_FIELDS} if service_identity else {}
                )
                return self._send_json({"service": "jwst-autonomous-dashboard", **public_identity})
            if url.path == "/api/config":
                config = defaults()
                factory_root = canonical_group2_factory_root(
                    os.environ.get("GROUP2_FACTORY_ROOT", config["capture"]["factory_root"]),
                )
                if Path(factory_root).is_dir():
                    config["capture"]["factory_root"] = factory_root
                return self._send_json({
                    "defaults": config, "capabilities": manager.capabilities(), "token": request_token,
                    "policies": describe_policies(), "motion_profiles": motion_profiles(),
                })
            if url.path == "/api/runs":
                return self._send_json(manager.list())
            if url.path == "/api/learning":
                return self._send_json(learning.overview())
            if len(parts) == 4 and parts[:2] == ["api", "learning"] and parts[3] == "log":
                return self._send_json(learning.log_tail(parts[2]))
            if len(parts) == 4 and parts[:2] == ["api", "learning"] and parts[3] == "validation-traces":
                batch = query.get("batch", ["final"])[0]
                return self._send_json(learning.validation_traces(parts[2], batch=batch))
            if len(parts) >= 3 and parts[:2] == ["api", "runs"]:
                run_id = parts[2]
                if len(parts) == 3:
                    return self._send_json(manager.get(run_id))
                resource = parts[3]
                if resource == "telemetry":
                    episode = int(query["episode"][0]) if "episode" in query else None
                    scene = query.get("scene", [""])[0]
                    cursor = int(query.get("cursor", [0])[0])
                    return self._send_json(manager.telemetry(run_id, scene, cursor, episode=episode))
                if resource == "archives":
                    return self._send_json(manager.archives(run_id))
                if resource == "images" and len(parts) == 4:
                    return self._send_pair_manifest(run_id)
                if resource == "images" and len(parts) == 5 and parts[4] in {"rt", "pt"}:
                    return self._send_pinned_image(run_id, parts[4], query.get("token", [""])[0])
                if resource == "download":
                    scene = query.get("scene", [""])[0]
                    filename = query.get("file", [""])[0]
                    return self._send_artifact_download(run_id, scene, filename)
            return self._send_static_file(url.path)

        def _dispatch_post(self):
            """Read a bounded JSON body and delegate flight creation/control to FlightTasks."""
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_REQUEST_BYTES:
                raise ValueError("Request must be between 1 and 65536 bytes")
            body = json.loads(self.rfile.read(size))
            if self.path == "/api/learning":
                return self._send_json(learning.start(body), 201)
            if self.path == "/api/learning/compatibility":
                if not isinstance(body, dict) or set(body) - {"inputs", "settings"}:
                    raise ValueError("CPU compatibility requires model inputs and optional settings")
                return self._send_json(learning.start({**body, "stage": "validate", "run_all": False,
                                                      "purpose": "cpu_compatibility"}), 201)
            if self.path == "/api/learning/region-check":
                if (not isinstance(body, dict) or set(body) - {"inputs", "settings", "purpose"}
                        or body.get("purpose") not in REGION_CHECKS):
                    raise ValueError("A region check requires model inputs, a region_static or region_dynamic "
                                     "purpose and optional settings")
                return self._send_json(learning.start({**body, "stage": "validate", "run_all": False}), 201)
            if self.path == "/api/learning/import":
                return self._send_json(learning.register(body["kind"], body["path"]))
            if self.path == "/api/learning/cancel":
                return self._send_json(learning.cancel(body["id"]))
            if self.path == "/api/learning/resume":
                return self._send_json(learning.resume(body["id"]))
            if self.path == "/api/learning/recovery":
                return self._send_json(learning.recovery(body["id"], verify=True))
            if self.path == "/api/learning/playback":
                if not isinstance(body, dict) or "path" not in body or set(body) - PLAYBACK_FIELDS:
                    raise ValueError("A live flight takes a model path and optional policy, seed, steps, U2 export, "
                                     "region history, inspection mode and component regions")
                # U2 export is always an explicit choice; other omitted fields keep LearningTasks.playback's defaults.
                options = {"u2_handoff": False} | {key: body[key] for key in PLAYBACK_FIELDS - {"path"} if key in body}
                return self._send_json(learning.playback(body["path"], **options), 201)
            if self.path == "/api/runs":
                return self._send_json(manager.start(body), 201)
            parts = urlsplit(self.path).path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "control":
                return self._send_json(manager.control(parts[2], body["command"],
                                       **{key: value for key, value in body.items() if key != "command"}))
            raise FileNotFoundError("Route not found")

        # ---- Paired images and file responses --------------------------------------------------

        def _send_pair_manifest(self, run_id):
            """Pin both image byte strings before returning URLs for the same episode/control step."""
            pair = manager.latest_pair(run_id)
            if not pair:
                return self._send_json({"available": False})
            record = pair["record"]
            pair_key = f"{run_id}_{record['episode_id']}_{record['control_step']}_{record.get('capture_id', 'auto')}"
            with pair_lock:
                pinned_pairs[pair_key] = pair
                pinned_pairs.move_to_end(pair_key)
                while len(pinned_pairs) > PINNED_PAIR_LIMIT:
                    pinned_pairs.popitem(last=False)
            return self._send_json({
                "available": True, "record": record,
                "rt": f"/api/runs/{run_id}/images/rt?token={pair_key}",
                "pt": f"/api/runs/{run_id}/images/pt?token={pair_key}",
            })

        def _send_pinned_image(self, run_id, renderer, pair_key):
            """Serve cached RT or PT bytes; an expired or different-run key requires a fresh manifest."""
            with pair_lock:
                pair = pinned_pairs.get(pair_key) if pair_key.startswith(run_id + "_") else None
            if not pair:
                raise FileNotFoundError("Frame expired; refresh the pair")
            image_field = "realtime_rgb" if renderer == "rt" else "pathtraced_rgb"
            return self._send_bytes(pair["rgb_bytes"][image_field], "image/png")

        def _send_artifact_download(self, run_id, scene, filename):
            """Stream an approved artifact in bounded chunks using the opened file's initial size."""
            path = manager.artifact_path(run_id, scene, filename)
            with path.open("rb") as stream:
                remaining = os.fstat(stream.fileno()).st_size
                self._send_headers(200, "application/octet-stream", remaining)
                self.send_header("Content-Disposition", f'attachment; filename="{scene}-{path.name}"')
                self.end_headers()
                while remaining:
                    chunk = stream.read(min(DOWNLOAD_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def _send_static_file(self, request_path):
            """Resolve a page beneath dashboard_static and reject missing or escaping paths."""
            path = (STATIC_ROOT / (request_path.lstrip("/") or "index.html")).resolve()
            if not path.is_relative_to(STATIC_ROOT.resolve()) or not path.is_file():
                raise FileNotFoundError("Page not found")
            content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            return self._send_bytes(path.read_bytes(), content_type)

        # ---- Request checks and common response encoding ---------------------------------------

        def _validate_request(self, write=False):
            """Check connection ownership and loopback Host; writes also require matching origin/token."""
            if owner_uid is not None and connection_uid(self.client_address, self.server.server_address) != owner_uid:
                raise PermissionError("Connect through the SSH tunnel using this dashboard owner's workstation account")
            authority = self.headers.get("Host", "")
            if urlsplit("http://" + authority).hostname not in LOOPBACK_HOSTS:
                raise PermissionError("Use the loopback dashboard address")
            if write:
                origin = self.headers.get("Origin")
                if origin and origin != "http://" + authority:
                    raise PermissionError("Cross-origin request rejected")
                if not secrets.compare_digest(self.headers.get("X-JWST-Token", ""), request_token):
                    raise PermissionError("Missing dashboard request token")

        def _send_headers(self, status, content_type, length):
            """Write shared HTTP status and security/cache headers, leaving the header block open."""
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)

        def _send_bytes(self, value, content_type="application/json", status=200):
            """Finish response headers and send bytes with an exact Content-Length."""
            self._send_headers(status, content_type, len(value))
            self.end_headers()
            self.wfile.write(value)

        def _send_json(self, value, status=200):
            """Serialize recorder-normalized JSON without non-finite JSON numbers."""
            encoded = json.dumps(json_safe(value), allow_nan=False).encode()
            self._send_bytes(encoded, status=status)

        def log_message(self, *_):
            """Suppress BaseHTTPRequestHandler access logging for dashboard polling requests."""
            pass

    return ThreadingHTTPServer((host, port), DashboardRequestHandler)


# ---- Blocking service lifecycle ----------------------------------------------------------------

def run_server(root, *, port=8088, identity=None, owner_uid=None, ready_path=None):
    """Serve requests, poll flight status and release HTTP resources on exit or failed startup."""
    manager = FlightTasks(root)
    server = make_server(manager, port=port, identity=identity, owner_uid=owner_uid)
    stopping = threading.Event()
    previous_signal_handlers = {}

    def poll_flight_status():
        """Refresh scheduler state periodically until shutdown; report polling errors and continue."""
        while not stopping.wait(SCHEDULER_POLL_INTERVAL_S):
            try:
                manager.poll()
            except Exception as exc:
                print(f"Scheduler status: {exc}", flush=True)

    def request_server_shutdown(_signum, _frame):
        """Request shutdown from another thread so the serving thread cannot deadlock on itself."""
        threading.Thread(target=server.shutdown, daemon=True).start()

    # Protect startup as well as serving: ready-file or signal-registration failures must also close the server.
    try:
        threading.Thread(target=poll_flight_status, daemon=True).start()
        if ready_path:
            write_json(ready_path, {"nonce": identity["nonce"], "port": server.server_port})
        print(f"JWST Autonomous: http://127.0.0.1:{server.server_port}", flush=True)
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                previous_signal_handlers[sig] = signal.signal(sig, request_server_shutdown)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        server.server_close()
        for sig, handler in previous_signal_handlers.items():
            signal.signal(sig, handler)
        if ready_path and identity and (read_json(ready_path) or {}).get("nonce") == identity["nonce"]:
            Path(ready_path).unlink(missing_ok=True)
