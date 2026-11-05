"""Exchange immutable snapshots with an isolated orbital CPU worker."""

import json
import os
import select
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy
import spiceypy

from .common import atomic_json, knob, utc


class ProcessPropagator:
    def __init__(self, reference, root, activity):
        self.ref, self.root, self.activity = reference, Path(root), activity
        self.session = uuid.uuid4().hex
        self.directory = self.root / "logs/physics" / self.session
        self.directory.mkdir(parents=True, exist_ok=True)
        self.mode = "dynamics"
        self.branch = ""
        self.future = None
        self.closed = False
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observatory-physics-ipc")
        self.lock = threading.Lock()
        executable = Path(os.environ.get("OBS_PHYSICS_PYTHON", sys.executable or str(Path(sys.prefix) / "bin/python3")))
        if not executable.is_file():
            raise FileNotFoundError(f"orbital worker Python is unavailable: {executable}")
        environment = os.environ.copy()
        dependencies = [str(Path(module.__file__).parent.parent) for module in (np, scipy, spiceypy)]
        environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(dependencies + [str(Path(__file__).resolve().parents[1])] + [str(p) for p in sys.path if p]))
        self.log = (self.directory / "worker.log").open("a")
        self.process = subprocess.Popen(
            [
                str(executable),
                "-u",
                "-m",
                "observatory.physics_worker",
                "--attempt",
                str(self.root),
                "--session",
                self.session,
                "--directory",
                str(self.directory),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=environment,
            bufsize=0,
        )
        self.activity.emit("physics.worker.started", session=self.session, pid=self.process.pid, log=str(self.directory / "worker.log"), backend="CPU process")

    def _exchange(self, command, **params):
        identifier = uuid.uuid4().hex
        request = {"session": self.session, "id": identifier, "command": command, **params}
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError(f"orbital worker exited with {self.process.returncode}; inspect {self.directory}/worker.log")
            self.process.stdin.write((json.dumps(request) + "\n").encode())
            self.process.stdin.flush()
            data = bytearray()
            last_report = time.perf_counter()
            while True:
                ready, _, _ = select.select([self.process.stdout], [], [], knob("OBS_PHYSICS_IPC_POLL_S", 0.5))
                if ready:
                    chunk = os.read(self.process.stdout.fileno(), knob("OBS_PHYSICS_IPC_BYTES", 65536))
                    if not chunk:
                        raise RuntimeError(f"orbital worker closed its protocol; inspect {self.directory}/worker.log")
                    data.extend(chunk)
                    if data.endswith(b"\n"):
                        break
                now = time.perf_counter()
                if now - last_report >= knob("OBS_PHYSICS_PROGRESS_INTERVAL_S", 5.0):
                    last_report = now
                    log = self.directory / "worker.log"
                    self.activity.emit(
                        "physics.worker.waiting",
                        session=self.session,
                        pid=self.process.pid,
                        command=command,
                        process_state=self.process.poll(),
                        log_bytes=log.stat().st_size,
                        log_age_s=time.time() - log.stat().st_mtime,
                    )
            response = json.loads(data)
            if response.get("session") != self.session or response.get("id") != identifier:
                raise RuntimeError("orbital worker response identity mismatch")
            if response.get("status") != "success":
                raise RuntimeError(f"{response.get('message')}\n{response.get('traceback')}")
            result = response["result"]
            for snapshot in [result, *result.get("intermediate_snapshots", [])]:
                if "states" in snapshot:
                    snapshot["states"] = np.asarray(snapshot["states"], dtype=np.float64)
                    snapshot["active"] = np.asarray(snapshot["active"], dtype=bool)
                    snapshot["orientations"] = {name: np.asarray(value, dtype=np.float64) for name, value in snapshot["orientations"].items()}
            return result

    def seed(self, et):
        if self.future and not self.future.done():
            raise RuntimeError("wait for orbital propagation before reseeding")
        return self._seed_snapshot(et, self.mode)

    def _seed_snapshot(self, et, mode):
        snapshot = self._exchange("seed", et=float(et), mode=mode)
        self.seed_et = float(et)
        self.branch = snapshot["branch"]
        return snapshot

    def initialize(self, et):
        if self.closed:
            raise RuntimeError("orbital worker is closed")
        if self.future and not self.future.done():
            raise RuntimeError("wait for orbital propagation before reseeding")
        self.future = self.pool.submit(self._seed_snapshot, float(et), self.mode)
        return self.future

    def request(self, et, via=None):
        """Propagate to et; with via, pass through those epochs first in one exchange and return them as intermediate snapshots."""
        if self.closed:
            raise RuntimeError("orbital worker is closed")
        if self.future and not self.future.done():
            return False
        if via:
            epochs = [*(float(value) for value in via), float(et)]
            self.future = self.pool.submit(self._exchange, "propagate_chain", epochs=epochs, mode=self.mode, branch=self.branch)
        else:
            self.future = self.pool.submit(self._exchange, "propagate", et=float(et), mode=self.mode, branch=self.branch)
        return True

    def paths(self, year):
        if self.closed:
            raise RuntimeError("orbital worker is closed")
        return self.pool.submit(self._exchange, "paths", year=int(year))

    def close(self):
        if self.closed:
            return getattr(self, "close_future", None)
        self.closed = True
        atomic_json(self.directory / "stop.request", {"utc": utc(), "reason": "owning runtime closed", "session": self.session})

        def finish():
            try:
                if self.process.poll() is None:
                    self._exchange("close")
                self.process.wait()
                self.activity.emit("physics.worker.closed", session=self.session, pid=self.process.pid, exit_code=self.process.returncode)
            finally:
                self.log.close()
                self.process.stdin.close()
                self.process.stdout.close()

        self.close_future = self.pool.submit(finish)
        self.pool.shutdown(wait=False, cancel_futures=False)
        return self.close_future
