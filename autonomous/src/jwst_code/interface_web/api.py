"""Loopback dashboard server. Run on the workstation and forward its HTTP port."""
from __future__ import annotations

import argparse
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

from autonomous.evaluation.recorder import json_safe
from interface_web.run_manager import RunManager
from interface_web.schemas import defaults
from interface_web.dashboard_session import connection_uid, write_json, read_json

STATIC = Path(__file__).parent/"static"


def make_server(manager, host="127.0.0.1", port=8088, *, identity=None, owner_uid=None):
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("Bind to loopback and use an SSH tunnel")
    token = secrets.token_urlsafe(32)
    service_identity = identity
    pairs = OrderedDict()
    pair_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _headers(self, status, content_type, length):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' ws: wss:; worker-src 'self' blob:; frame-src 'self'; frame-ancestors 'self'; base-uri 'none'; object-src 'none'")

        def send_bytes(self, value, kind="application/json", status=200):
            self._headers(status, kind, len(value))
            self.end_headers()
            self.wfile.write(value)

        def send_json(self, value, status=200):
            self.send_bytes(json.dumps(json_safe(value), allow_nan=False).encode(), status=status)

        def check_request(self, write=False):
            if owner_uid is not None and connection_uid(self.client_address, self.server.server_address) != owner_uid:
                raise PermissionError("Connect through the SSH tunnel using this dashboard owner's workstation account")
            authority = self.headers.get("Host", "")
            if urlsplit("http://"+authority).hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise PermissionError("Use the loopback dashboard address")
            if write:
                origin = self.headers.get("Origin")
                if origin and origin != "http://"+authority:
                    raise PermissionError("Cross-origin request rejected")
                if not secrets.compare_digest(self.headers.get("X-JWST-Token", ""), token):
                    raise PermissionError("Missing dashboard request token")

        def do_GET(self):
            try:
                self.check_request()
                url = urlsplit(self.path)
                parts = url.path.strip("/").split("/")
                query = parse_qs(url.query)
                if url.path == "/api/health":
                    public = {k: service_identity[k] for k in ("nonce", "user", "uid", "project", "root", "fingerprint", "job_id")} if service_identity else {}
                    return self.send_json({"service": "jwst-autonomous-dashboard", **public})
                if url.path == "/api/config":
                    config = defaults()
                    factory = os.environ.get("GROUP2_FACTORY_ROOT", "/data/groups/benchmark/synthetic_data_factory")
                    if Path(factory).is_dir():
                        config["capture"]["factory_root"] = factory
                    return self.send_json({"defaults": config, "capabilities": manager.capabilities(), "token": token})
                if url.path == "/api/runs":
                    return self.send_json(manager.list())
                if len(parts) >= 3 and parts[:2] == ["api", "runs"]:
                    identity = parts[2]
                    if len(parts) == 3:
                        return self.send_json(manager.get(identity))
                    if parts[3] == "telemetry":
                        episode = int(query["episode"][0]) if "episode" in query else None
                        return self.send_json(manager.telemetry(identity, query.get("scene", [""])[0], int(query.get("cursor", [0])[0]), episode=episode))
                    if parts[3] == "archives":
                        return self.send_json(manager.archives(identity))
                    if parts[3] == "images" and len(parts) == 4:
                        pair = manager.latest_pair(identity)
                        if not pair:
                            return self.send_json({"available": False})
                        record = pair["record"]
                        key = f"{identity}_{record['episode_id']}_{record['control_step']}"
                        with pair_lock:
                            pairs[key] = pair
                            pairs.move_to_end(key)
                            while len(pairs) > 8:
                                pairs.popitem(last=False)
                        return self.send_json({"available": True, "record": record,
                            "rt": f"/api/runs/{identity}/images/rt?token={key}", "pt": f"/api/runs/{identity}/images/pt?token={key}"})
                    if parts[3] == "images" and len(parts) == 5 and parts[4] in {"rt", "pt"}:
                        key = query.get("token", [""])[0]
                        with pair_lock:
                            pair = pairs.get(key) if key.startswith(identity+"_") else None
                        if not pair:
                            raise FileNotFoundError("Frame expired; refresh the pair")
                        return self.send_bytes(pair["rgb_bytes"]["realtime_rgb" if parts[4] == "rt" else "pathtraced_rgb"], "image/png")
                    if parts[3] == "download":
                        scene, name = query.get("scene", [""])[0], query.get("file", [""])[0]
                        if scene not in [c["scene"] for c in manager.get(identity)["children"]] or name not in {"telemetry.csv", "episodes.csv", "gate.json", "manifest.json", "worker.log"}:
                            raise ValueError("Invalid artifact")
                        path = manager._directory(identity)/scene/name
                        if not path.is_file() or path.is_symlink() or path.resolve().parent != manager._directory(identity)/scene:
                            raise FileNotFoundError("Artifact not yet available")
                        with path.open("rb") as stream:
                            remaining = os.fstat(stream.fileno()).st_size
                            self._headers(200, "application/octet-stream", remaining)
                            self.send_header("Content-Disposition", f'attachment; filename="{scene}-{name}"')
                            self.end_headers()
                            while remaining:
                                chunk = stream.read(min(65536, remaining))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                remaining -= len(chunk)
                        return
                path = (STATIC/(url.path.lstrip("/") or "index.html")).resolve()
                if not path.is_relative_to(STATIC.resolve()) or not path.is_file():
                    raise FileNotFoundError("Page not found")
                return self.send_bytes(path.read_bytes(), mimetypes.guess_type(str(path))[0] or "application/octet-stream")
            except (ValueError, KeyError) as exc:
                self.send_json({"error": str(exc)}, 400)
            except PermissionError as exc:
                self.send_json({"error": str(exc)}, 403)
            except FileNotFoundError as exc:
                self.send_json({"error": str(exc)}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)

        def do_POST(self):
            try:
                self.check_request(write=True)
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536:
                    raise ValueError("Request must be between 1 and 65536 bytes")
                body = json.loads(self.rfile.read(size))
                if self.path == "/api/runs":
                    return self.send_json(manager.start(body), 201)
                parts = urlsplit(self.path).path.strip("/").split("/")
                if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "control":
                    return self.send_json(manager.control(parts[2], body["command"]))
                raise FileNotFoundError("Route not found")
            except PermissionError as exc:
                self.send_json({"error": str(exc)}, 403)
            except FileNotFoundError as exc:
                self.send_json({"error": str(exc)}, 404)
            except (ValueError, KeyError) as exc:
                self.send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self.send_json({"error": str(exc), "run_id": getattr(exc, "run_id", None)}, 409)

    return ThreadingHTTPServer((host, port), Handler)


def run_server(root, *, port=8088, identity=None, owner_uid=None, ready_path=None):
    manager = RunManager(root)
    server = make_server(manager, port=port, identity=identity, owner_uid=owner_uid)
    stopping = threading.Event()
    def monitor():
        while not stopping.wait(3):
            try:
                manager.poll()
            except Exception as exc:
                print(f"Scheduler status: {exc}", flush=True)
    threading.Thread(target=monitor, daemon=True).start()
    if ready_path:
        write_json(ready_path, {"nonce": identity["nonce"], "port": server.server_port})
    print(f"JWST Autonomous: http://127.0.0.1:{server.server_port}", flush=True)
    handlers = {}
    if threading.current_thread() is threading.main_thread():
        def stop(_signum, _frame):
            threading.Thread(target=server.shutdown, daemon=True).start()
        for sig in (signal.SIGTERM, signal.SIGINT):
            handlers[sig] = signal.signal(sig, stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        server.server_close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if ready_path and (read_json(ready_path) or {}).get("nonce") == identity["nonce"]:
            Path(ready_path).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8088, help="HTTP port; 0 asks the OS for a free port")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1]/"out/dashboard"))
    args = parser.parse_args()
    run_server(args.out_dir, port=args.port)


if __name__ == "__main__":
    main()
