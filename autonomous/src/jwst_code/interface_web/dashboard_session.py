"""Personal CPU dashboard lifecycle and job-owned WebRTC port reservations.

Uses only the standard library on the SSH control surface. Isaac is launched
only by the existing WebRTC script inside its own GPU allocation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import getpass
import hashlib
import json
import os
from pathlib import Path
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

TERMINAL = {"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY",
            "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
STREAM_TCP_BASE, STREAM_UDP_BASE, STREAM_SLOTS = 49100, 47998, 10


def current_user():
    if sys.platform == "linux":
        import pwd
        return pwd.getpwuid(os.getuid()).pw_name
    return getpass.getuser()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def clean_job_environment():
    # A GPU submission from the CPU API must not inherit the CPU allocation,
    # its job ID, or a caller's SBATCH/SRUN resource overrides.
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("SLURM_", "SBATCH_", "SRUN_")) and k not in {
                "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
                "JWST_GPU_MEM_BUDGET_GB", "JWST_GPU_MEM_FRACTION"}}


@contextmanager
def exclusive_file(path):
    import fcntl
    with Path(path).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This dashboard is already being started or served; retry the same command shortly.") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def private_service_directory(root):
    root = Path(root).absolute()
    if root.resolve() != root:
        raise ValueError("Use a real private output directory, not a symbolic link")
    root.mkdir(parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid():
        raise ValueError("The output directory must belong to the current member")
    directory = root / ".service"
    if directory.is_symlink():
        raise ValueError("Linked dashboard service directory")
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.stat().st_uid != os.getuid():
        raise ValueError("The service directory must belong to the current member")
    directory.chmod(0o700)
    return directory


def source_fingerprint(project):
    digest = hashlib.sha256()
    project = Path(project)
    for name in ("autonomous", "interface_web", "interface_group1", "interface_group2", "sbatch"):
        for path in sorted((project / name).rglob("*")):
            if path.suffix in {".py", ".sh", ".sbatch", ".js", ".html", ".css"} and path.is_file():
                digest.update(path.relative_to(project).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def call(argv, **kwargs):
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=20, **kwargs)


def job_state(job_id, user, execute=call):
    try:
        rows = execute(["squeue", "--noheader", "--jobs", str(job_id), "--format=%i|%u|%T"]).stdout.splitlines()
    except subprocess.CalledProcessError:
        # Some Slurm versions return nonzero once a finished ID leaves squeue.
        rows = []
    if not rows:
        rows = execute(["sacct", "-X", "-n", "-P", "-j", str(job_id),
                        "--format=JobIDRaw,User,State"]).stdout.splitlines()
    for row in rows:
        fields = row.strip().split("|")
        if len(fields) >= 3 and fields[0] == str(job_id):
            if fields[1] != user:
                raise RuntimeError("The saved API job belongs to a different member")
            return fields[2].split()[0].split("+")[0]
    return "UNKNOWN"


def ready_port(record, ready, fetch=None):
    if not ready or ready.get("nonce") != record["nonce"]:
        return None
    port = ready.get("port")
    if not isinstance(port, int) or not 1024 <= port <= 65535:
        return None
    expected = {k: record[k] for k in ("nonce", "user", "uid", "project", "root", "fingerprint", "job_id")}
    try:
        if fetch is None:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=2) as response:
                health = json.load(response)
        else:
            health = fetch(port)
        if health.get("service") == "jwst-autonomous-dashboard" and all(health.get(k) == v for k, v in expected.items()):
            return port
    except (OSError, ValueError):
        pass
    return None


def stop_session(project, root, *, execute=call, timeout=30, sleep=time.sleep):
    """Stop this checkout's saved CPU API job; flight jobs and files are retained."""
    project, root = Path(project).resolve(), Path(root).absolute()
    if not root.exists():
        print("Dashboard API is already stopped.", file=sys.stderr, flush=True)
        return
    directory = private_service_directory(root)
    with exclusive_file(directory / "launch.lock"):
        record = read_json(directory / "session.json")
        if record is None or (not record.get("job_id") and record.get("state") == "rejected"):
            print("Dashboard API is already stopped.", file=sys.stderr, flush=True)
            return
        user = current_user()
        if (record.get("project"), record.get("root"), record.get("uid"), record.get("user")) != (
                str(project), str(root), os.getuid(), user):
            raise RuntimeError("Saved API session does not belong to this member and checkout")
        job_id = str(record.get("job_id", ""))
        nonce = record.get("nonce", "")
        if not job_id.isdigit() or not nonce or record.get("job_name") != "jwst-dashboard-" + nonce[:12]:
            raise RuntimeError("Saved API job identity is incomplete; inspect the submission before stopping it")
        state = job_state(job_id, user, execute)
        if state in TERMINAL:
            print(f"Dashboard API job {job_id} is already stopped ({state}).", file=sys.stderr, flush=True)
            return
        if state == "UNKNOWN":
            raise RuntimeError("Saved API job status is unavailable; no job was stopped")
        # Check the live job name and partition as well as its owner before scancel.
        rows = execute(["squeue", "--noheader", "--jobs", job_id,
                        "--format=%i|%u|%j|%P"]).stdout.splitlines()
        expected = [job_id, user, record["job_name"], "cpu"]
        if not any(row.strip().split("|") == expected for row in rows):
            if job_state(job_id, user, execute) in TERMINAL:
                print(f"Dashboard API job {job_id} has already ended.", file=sys.stderr, flush=True)
                return
            raise RuntimeError("Live job is not the saved Dashboard CPU API; no job was stopped")
        execute(["scancel", job_id])
        print(f"Stopping API job {job_id}. Flight jobs and saved results are retained.", file=sys.stderr, flush=True)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = job_state(job_id, user, execute)
            if state in TERMINAL:
                print("Dashboard API stopped. Run the usual startup command to reopen it.", file=sys.stderr, flush=True)
                return
            sleep(1)
        raise RuntimeError(f"Stop requested for API job {job_id}; exit is not yet confirmed. Repeat --stop to check before restarting.")


def ensure_session(project, root, *, execute=call, timeout=300, sleep=time.sleep):
    project, root = Path(project).resolve(), Path(root).absolute()
    directory = private_service_directory(root)
    state_path, ready_path = directory / "session.json", directory / "ready.json"
    fingerprint = source_fingerprint(project)
    user = current_user()
    with exclusive_file(directory / "launch.lock"):
        record = read_json(state_path)
        if record and not record.get("job_id") and record.get("state") != "rejected":
            raise RuntimeError(f"Previous submission outcome is unknown. Inspect job {record.get('job_name')} and {state_path}; do not submit a duplicate.")
        state = job_state(record["job_id"], user, execute) if record and record.get("job_id") else "COMPLETED"
        if state == "UNKNOWN":
            raise RuntimeError("Saved API job status is unavailable; retry when Slurm accounting responds")
        if state not in TERMINAL:
            if (record["project"], record["root"], record["fingerprint"], record["uid"]) != (str(project), str(root), fingerprint, os.getuid()):
                stop_command = "bash " + shlex.quote(str(project / "sbatch/run_dashboard.sh")) + " --stop"
                raise RuntimeError(f"A different code version already owns this dashboard (API job {record['job_id']}). On the workstation, run: {stop_command} . Then repeat startup; flight jobs and saved results are retained.")
            print(f"Reusing API job {record['job_id']} ({state}).", file=sys.stderr, flush=True)
        else:
            nonce = secrets.token_hex(16)
            record = dict(nonce=nonce, user=user, uid=os.getuid(), project=str(project), root=str(root),
                          fingerprint=fingerprint, job_id=None, job_name="jwst-dashboard-" + nonce[:12], state="submitting")
            write_json(state_path, record)
            env = clean_job_environment()
            env["INSPECTION_ROOT"] = str(project)
            # Use the CPU lane's job QoS as well as its partition QoS. Inheriting
            # the account's normal QoS also counts this API against GPU job limits.
            argv = ["sbatch", "--parsable", "--partition=cpu", "--qos=cpuonly", "--cpus-per-task=1", "--mem=2G",
                    "--time=" + os.environ.get("JWST_DASHBOARD_TIME", "08:00:00"),
                    "--nodelist=" + socket.gethostname(), "--job-name=" + record["job_name"],
                    "--chdir=" + str(project), "--output=" + str(directory / (nonce + ".log")),
                    str(project / "sbatch/run_dashboard.sh"), "--serve", str(state_path)]
            try:
                result = execute(argv, env=env, cwd=str(project))
            except subprocess.CalledProcessError as exc:
                record["state"] = "rejected"
                write_json(state_path, record)
                raise RuntimeError("CPU API submission rejected: " + (exc.stderr or str(exc))) from exc
            job_id = result.stdout.strip().split(";")[0]
            if not job_id.isdigit():
                raise RuntimeError("Ambiguous CPU job ID; inspect the named job before retrying")
            record.update(job_id=job_id, state="submitted")
            write_json(state_path, record)
            print(f"API job {job_id} submitted (CPU only). Log: {directory / (nonce + '.log')}", file=sys.stderr, flush=True)
            if getattr(result, "stderr", "").strip():
                print(result.stderr.strip(), file=sys.stderr, flush=True)
        deadline = time.monotonic() + timeout
        last_state = None
        while time.monotonic() < deadline:
            state = job_state(record["job_id"], user, execute)
            if state in TERMINAL:
                raise RuntimeError(f"API job {record['job_id']} ended as {state}. Read {directory / (record['nonce'] + '.log')}")
            port = ready_port(record, read_json(ready_path)) if state == "RUNNING" else None
            if port:
                print("Ready. Keep the SSH tunnel open, then open http://localhost:8089/", file=sys.stderr, flush=True)
                return port
            if state != last_state:
                print(f"Waiting for API job {record['job_id']}: {state}", file=sys.stderr, flush=True)
                last_state = state
            sleep(2)
        raise RuntimeError(f"API job {record['job_id']} is not ready yet. Repeat the same command to attach; it will not submit another job.")


def connection_uid(client, server, table="/proc/net/tcp"):
    """Linux records the UID of the connecting SSH user's TCP socket.

    The browser uses an SSH forward, whose workstation-side client socket is
    opened by that member's sshd process. A different local member is rejected.
    """
    def address(value):
        return socket.inet_aton(value[0])[::-1].hex().upper() + f":{value[1]:04X}"
    try:
        source, destination = address(client), address(server)
        with open(table, encoding="ascii") as stream:
            for line in stream:
                fields = line.split()
                if len(fields) >= 8 and fields[1:4] == [source, destination, "01"]:
                    return int(fields[7])
    except (OSError, ValueError):
        pass
    return None


class StreamLease:
    """Cross-user Linux abstract socket lock held by the GPU job, not its API."""
    def __init__(self, lock, signal_port, media_port):
        self.lock, self.signal_port, self.media_port = lock, signal_port, media_port

    @classmethod
    def acquire(cls, *, tcp_base=STREAM_TCP_BASE, udp_base=STREAM_UDP_BASE, slots=STREAM_SLOTS):
        for offset in range(slots):
            slot = (os.getuid() + offset) % slots
            tcp, udp = tcp_base + slot, udp_base + slot
            lock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                lock.bind(f"\0jwst-dashboard-stream-{tcp}-{udp}")
                # Existing manual/helper streams also occupy their real ports.
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_tcp, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe_udp:
                    probe_tcp.bind(("0.0.0.0", tcp))
                    probe_udp.bind(("0.0.0.0", udp))
                return cls(lock, tcp, udp)
            except OSError:
                lock.close()
        raise RuntimeError("No free WebRTC port pair in the workstation pool. Wait for a stream to end, or run with WebRTC disabled.")

    def close(self):
        self.lock.close()


def stream_worker(project):
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") == "cpu":
        raise RuntimeError("The streamed worker must run inside its GPU Slurm job")
    folder = Path(os.environ["OUT_DIR"])
    try:
        lease = StreamLease.acquire()
    except RuntimeError as exc:
        write_json(folder / "status.json", {"state": "failed", "saved_rows": 0, "latest": None,
                   "summaries": [], "error": str(exc)})
        raise
    try:
        env = os.environ.copy()
        env.update(JWST_STREAM_SIGNAL_PORT=str(lease.signal_port), JWST_STREAM_UDP_PORT=str(lease.media_port))
        write_json(folder / "stream.json", {"run_id": env["RUN_ID"], "job_id": env["SLURM_JOB_ID"],
                   "signal_port": lease.signal_port, "media_port": lease.media_port})
        # Slurm's time-limit warning requests the existing cooperative save path.
        def stop(signum, _frame):
            write_json(folder / "control.json", {"command": "stop", "at": time.time()})
        previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
        try:
            return subprocess.call(["bash", str(Path(project) / "sbatch/run_webrtc.sh")], env=env)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    finally:
        lease.close()


def serve_session(path):
    from interface_web.api import run_server
    record = read_json(path)
    project = Path(__file__).resolve().parents[1]
    if not record or record["uid"] != os.getuid() or record["user"] != current_user() or record["project"] != str(project):
        raise RuntimeError("API session does not belong to this user and code directory")
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") != "cpu":
        raise RuntimeError("The managed dashboard API requires its CPU Slurm allocation")
    if record["fingerprint"] != source_fingerprint(project):
        raise RuntimeError("Source changed while API was queued; restart with the current source")
    # The job can start before the submitter has persisted sbatch's returned ID.
    record["job_id"] = os.environ["SLURM_JOB_ID"]
    directory = Path(path).parent
    with exclusive_file(directory / "api.lock"):
        run_server(record["root"], port=0, identity=record, owner_uid=os.getuid(), ready_path=directory / "ready.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", metavar="SESSION_JSON")
    mode.add_argument("--stream-worker", action="store_true")
    mode.add_argument("--stop", action="store_true", help="Stop only your saved CPU Dashboard API; retain flights and results")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Run this entrypoint on the workstation through SSH; local preview remains python -m interface_web.api")
    try:
        if args.serve:
            serve_session(args.serve)
        elif args.stream_worker:
            return stream_worker(Path(__file__).resolve().parents[1])
        else:
            root = os.environ.get("JWST_DASHBOARD_ROOT", f"/data/scratch/{current_user()}/jwst_dashboard")
            if args.stop:
                stop_session(Path(__file__).resolve().parents[1], root)
            else:
                port = ensure_session(Path(__file__).resolve().parents[1], root,
                                      timeout=int(os.environ.get("JWST_DASHBOARD_WAIT_SECONDS", "300")))
                print(port, flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Dashboard: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
