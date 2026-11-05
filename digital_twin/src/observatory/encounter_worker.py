"""The proximity solver's integration in its own process, so the ordered 0.01 s steps do not share the Kit process's interpreter lock with rendering and the Director."""

import argparse
import os
import pickle
import select
import struct
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

HEADER = struct.Struct("<Q")
# the project interpreter the batch jobs use; it carries numba, which compiles the encounter's step kernel
DEFAULT_SOLVER_PYTHON = "/data/shared/env/miniforge3/envs/jwst-dt/bin/python"
# path entries handed to a child running another interpreter, searched after its own standard library and site-packages
APPENDED_PATH_ENV = "OBS_ENCOUNTER_SOLVER_APPENDED_PATH"


def write_frame(stream, payload):
    """One length-prefixed pickle frame, written whole."""
    started = time.perf_counter()
    blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    serialized = time.perf_counter()
    # an unbuffered pipe (python -u, Popen bufsize=0) may take part of a frame larger than its capacity; an ignored remainder left the reader waiting forever (session af22b502)
    view = memoryview(HEADER.pack(len(blob)) + blob)
    while view:
        written = stream.write(view)
        if written is None:
            select.select([], [stream], [])
            continue
        view = view[written:]
    stream.flush()
    return {"pickle_encode_s": serialized - started, "pipe_write_s": time.perf_counter() - serialized, "bytes": len(blob)}


def read_exact(fd, count, poll_s, alive):
    data = bytearray()
    while len(data) < count:
        ready, _, _ = select.select([fd], [], [], poll_s)
        if not ready:
            alive()
            continue
        chunk = os.read(fd, count - len(data))
        if not chunk:
            raise EOFError("encounter solver worker closed its protocol")
        data.extend(chunk)
    return bytes(data)


def append_caller_path(environment, path):
    """Append the caller's path entries after this interpreter's own, returning the entries added."""
    appended = [entry for entry in dict.fromkeys(environment.get(APPENDED_PATH_ENV, "").split(os.pathsep)) if entry and entry not in path]
    path.extend(appended)
    return appended


class ReceiptWriter:
    """Interval receipts written in order by a process of their own, so their JSON serialization (the standard library's pure-Python encoder under indent) overlaps the next interval's integration instead of preceding its answer. The same persist_interval call writes the same content; only created_utc records the later write."""

    def __init__(self):
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "observatory.encounter_worker", "--write"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, env=os.environ.copy(), bufsize=0
        )
        self.pending = []
        self.failure = None

    def alive(self):
        if self.process.poll() is not None:
            raise RuntimeError(f"encounter receipt writer exited with {self.process.returncode}")

    def submit(self, job):
        self.alive()
        write_frame(self.process.stdin, job)
        self.pending.append(job["identifier"])

    def collect(self, keep):
        """Read acknowledgements until at most keep writes are pending; a failed write is raised, since a receipt that is not on disk is lost evidence."""
        fd = self.process.stdout.fileno()
        while len(self.pending) > keep:
            size = HEADER.unpack(read_exact(fd, HEADER.size, 0.5, self.alive))[0]
            ack = pickle.loads(read_exact(fd, size, 0.5, self.alive))
            identifier = self.pending.pop(0)
            if "error" in ack and self.failure is None:
                self.failure = f"interval receipt {identifier} was not written: {ack['error']}\n{ack['traceback']}"
        if self.failure is not None:
            raise RuntimeError(self.failure)

    def close(self):
        self.collect(0)
        self.process.stdin.close()
        self.process.wait()


def serve_writes():
    """Writer loop: persist each received interval and acknowledge it, in the order received."""
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    append_caller_path(os.environ, sys.path)
    from observatory.encounter_service import persist_interval

    while True:
        header = stdin.read(HEADER.size)
        if len(header) < HEADER.size:
            return
        job = pickle.loads(stdin.read(HEADER.unpack(header)[0]))
        try:
            path = persist_interval(job["directory"], job["identifier"], job["core"], job["environment"], job["result"], False, job["arrival"], job["integration"])
            write_frame(stdout, {"identifier": job["identifier"], "receipt": str(path)})
        except Exception as exc:
            write_frame(stdout, {"identifier": job["identifier"], "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})


def serve():
    """Child loop: advance each received core through its environment and send the advanced core back."""
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    # the protocol owns stdout; prints from the solver go to the log beside it
    sys.stdout = sys.stderr
    appended = append_caller_path(os.environ, sys.path)
    print(f"encounter solver worker pid={os.getpid()} python={sys.executable} appended_path_entries={len(appended)}", flush=True)
    # how many answered intervals may still be writing their receipt; 0 writes each receipt before its answer
    lag = int(os.environ.get("OBS_ENCOUNTER_RECEIPT_LAG", "0"))
    writer = None
    while True:
        header = stdin.read(HEADER.size)
        if len(header) < HEADER.size:
            if writer is not None:
                writer.close()
            return
        frame = stdin.read(HEADER.unpack(header)[0])
        decode_started = time.perf_counter()
        request = pickle.loads(frame)
        started = time.perf_counter()
        timing = {"request_decode_s": started - decode_started, "request_bytes": len(frame)}
        try:
            if request.get("flush"):
                # a reader of the receipt directory (a handoff) sees every answered interval on disk
                if writer is not None:
                    writer.collect(0)
                write_frame(stdout, {"id": request["id"], "flushed": True, "pid": os.getpid()})
                continue
            core = request["core"]
            result = core.advance(request["environment"])
            timing["integration_s"] = time.perf_counter() - started
            module = sys.modules.get("observatory.encounter")
            integration = {
                **(dict(getattr(module, "LAST_INTEGRATION", {})) if module is not None else {}),
                "solver_pid": os.getpid(),
                "solver_python": sys.executable,
            }
            receipt = None
            persist = request.get("persist")
            persist_started = time.perf_counter()
            if persist is not None:
                if lag > 0:
                    writer = writer or ReceiptWriter()
                    # the earlier intervals' receipts are on disk before this interval is answered
                    writer.collect(lag - 1)
                    writer.submit(
                        {
                            "directory": persist["directory"],
                            "identifier": persist["identifier"],
                            "core": core,
                            "environment": request["environment"],
                            "result": result,
                            "arrival": persist["arrival"],
                            "integration": integration,
                        }
                    )
                    receipt = str(Path(persist["directory"]) / (persist["identifier"] + ".json"))
                else:
                    from observatory.encounter_service import persist_interval

                    receipt = str(persist_interval(persist["directory"], persist["identifier"], core, request["environment"], result, False, persist["arrival"], integration))
                # the steps live in the receipt now; the core travels back without them
                core.interval_records = []
            timing["persistence_s"] = time.perf_counter() - persist_started
            response_timing = write_frame(
                stdout,
                {
                    "id": request["id"],
                    "core": core,
                    "result": result,
                    "elapsed_s": time.perf_counter() - started,
                    "pid": os.getpid(),
                    "integration": integration,
                    "receipt": receipt,
                    "timing": timing,
                },
            )
            if persist is not None:
                from observatory.encounter_timing import retain

                retain(persist["directory"], persist["identifier"], "worker", {**timing, "response": response_timing})
        except Exception as exc:
            response = {"id": request["id"], "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(), "pid": os.getpid()}
            try:
                # the caller's contract names exception types (a refused environment is a ValueError), so the exception itself crosses when it can
                pickle.dumps(exc)
                response["exception"] = exc
            except Exception:
                pass
            write_frame(stdout, response)


CUDA_LIBRARY_PREFIXES = ("libnvrtc", "libcudart", "libcublas", "libcurand", "libnvJitLink", "libcufft", "libcusparse", "libcusolver")


def loaded_cuda_library_directories(maps=Path("/proc/self/maps")):
    """Directories of the CUDA runtime libraries this process has mapped, so the child's CuPy links the same ones."""
    if not maps.is_file():
        return []
    paths = (Path(line.split()[-1]) for line in maps.read_text().splitlines() if ".so" in line and line.split()[-1].startswith("/"))
    return list(dict.fromkeys(str(path.parent) for path in paths if path.name.startswith(CUDA_LIBRARY_PREFIXES)))


class SolverProcess:
    """Parent side: one persistent child per encounter service; advance blocks the calling thread on the pipe, not on the interpreter lock."""

    def __init__(self, directory, knob, receipt_lag=0):
        import numpy as np
        import scipy

        self.knob = knob
        self.last_integration = {}
        self.last_receipt = None
        self.last_timing = {}
        executable = Path(str(knob("OBS_ENCOUNTER_SOLVER_PYTHON", DEFAULT_SOLVER_PYTHON)))
        if not executable.is_file():
            raise FileNotFoundError(f"encounter solver worker Python is unavailable: {executable} (OBS_ENCOUNTER_SOLVER_PYTHON)")
        environment = os.environ.copy()
        environment["OBS_ENCOUNTER_RECEIPT_LAG"] = str(int(receipt_lag))
        package = str(Path(__file__).resolve().parents[1])
        if executable.resolve() != Path(sys.executable).resolve():
            # another interpreter brings its own standard library, packages and CUDA libraries; the caller's path entries (a Kit Python's standard library among
            # them in the container lane) are searched only after those, so they reach the caller's own modules without shadowing the child's interpreter
            for name in ("PYTHONHOME", "PYTHONSTARTUP"):
                environment.pop(name, None)
            # the caller's sys.path reaches its own modules (a test's pickled core class) whatever the child's working directory
            inherited = [entry for entry in [*environment.get("PYTHONPATH", "").split(os.pathsep), *(str(p) for p in sys.path)] if entry and entry != package]
            environment["PYTHONPATH"] = package
            environment[APPENDED_PATH_ENV] = os.pathsep.join(dict.fromkeys(inherited))
            self.interpreter = str(executable)
            self._start(executable, environment, directory)
            return
        modules = [np, scipy]
        try:
            import cupy

            modules.append(cupy)
        except ImportError:
            pass
        # Kit loads these packages from extension bundles that are not all left on sys.path, so the child is pointed at the copies actually loaded
        dependencies = [str(Path(module.__file__).parent.parent) for module in modules]
        environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(dependencies + [package] + [str(p) for p in sys.path if p]))
        libraries = loaded_cuda_library_directories()
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(libraries + [p for p in environment.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]))
        self.interpreter = str(executable)
        self._start(executable, environment, directory)

    def _start(self, executable, environment, directory):
        self.log_path = Path(directory) / "solver_worker.log"
        self.log = self.log_path.open("a")
        self.process = subprocess.Popen(
            [str(executable), "-u", "-m", "observatory.encounter_worker", "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=environment,
            bufsize=0,
        )

    @property
    def pid(self):
        return self.process.pid

    def alive(self):
        if self.process.poll() is not None:
            raise RuntimeError(f"encounter solver worker exited with {self.process.returncode}; inspect {self.log_path}")

    def advance(self, core, environment, persist=None):
        """Advance core through environment in the child, which writes the interval receipt when persist names its directory and identifier; returns the advanced core, its result and the child's elapsed seconds."""
        response = self._exchange({"core": core, "environment": environment, "persist": persist})
        self.last_integration = response.get("integration", {})
        self.last_receipt = response.get("receipt")
        return response["core"], response["result"], float(response["elapsed_s"])

    def flush(self):
        """Wait until the receipt of every answered interval is on disk; a reader of the receipt directory calls this first."""
        return self._exchange({"flush": True})

    def _exchange(self, request):
        self.alive()
        identifier = uuid.uuid4().hex
        started = time.perf_counter()
        request_timing = write_frame(self.process.stdin, {"id": identifier, **request})
        sent = time.perf_counter()
        poll_s = float(self.knob("OBS_ENCOUNTER_SOLVER_POLL_S", 0.5))
        fd = self.process.stdout.fileno()
        size = HEADER.unpack(read_exact(fd, HEADER.size, poll_s, self.alive))[0]
        blob = read_exact(fd, size, poll_s, self.alive)
        received = time.perf_counter()
        response = pickle.loads(blob)
        self.last_timing = {
            "request": request_timing,
            "response_wait_read_s": received - sent,
            "response_decode_s": time.perf_counter() - received,
            "response_bytes": size,
            "total_s": time.perf_counter() - started,
            "worker": response.get("timing", {}),
        }
        if response.get("id") != identifier:
            raise RuntimeError("encounter solver worker answered another request")
        if "error" in response:
            exc = response.get("exception")
            if isinstance(exc, Exception):
                exc.add_note(f"raised in encounter solver worker pid={response['pid']}:\n{response['traceback']}")
                raise exc
            raise RuntimeError(f"encounter solver worker failed: {response['error']}\n{response['traceback']}")
        return response

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=float(self.knob("OBS_ENCOUNTER_SOLVER_CLOSE_S", 10.0)))
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self.log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--write", action="store_true", help="write interval receipts for a serving solver")
    arguments = parser.parse_args()
    serve_writes() if arguments.write else serve()
