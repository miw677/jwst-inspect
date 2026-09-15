"""Start owned Dashboard APIs and dispatch Slurm or resident-seat flight workers.

The API uses a CPU Slurm job. Flight workers use the existing GPU batch launcher or
the caller's resident seat; this module imports no Isaac and implements no flight rules.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from autonomous.evaluation.recorder import atomic_json
from interface.seat.seat_client import SeatClient
from interface.policy_registry import load_policy_module


# ---- Scheduler, service identity and environment contracts -----------------------------------

TERMINAL = {
    "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
}
STREAM_TCP_BASE, STREAM_UDP_BASE, STREAM_SLOTS = 49100, 47998, 10


# ---- Default checked command transport -------------------------------------------------------


def run_command(argv, *, execute=None, **kwargs):
    """Run a checked command with captured text and a timeout; allow a backend transport override."""
    transport = subprocess.run if execute is None else execute
    return transport(argv, check=True, capture_output=True, text=True, timeout=20, **kwargs)


# ---- CPU API lifecycle: start/reuse, validate/lock, stop -------------------------------------


def ensure_session(project, root, *, execute=run_command, timeout=300, sleep=time.sleep):
    """Reuse this checkout's API or submit one CPU job, then verify its live identity and port."""
    project, root = Path(project).resolve(), Path(root).absolute()
    directory = private_service_directory(root)
    state_path = directory / "session.json"
    fingerprint = source_fingerprint(project)
    user = current_user()
    with exclusive_file(directory / "launch.lock"):
        record = read_json(state_path)
        if record and not record.get("job_id") and record.get("state") != "rejected":
            raise RuntimeError(
                f"Previous submission outcome is unknown. Inspect job {record.get('job_name')} and {state_path}; "
                "do not submit a duplicate."
            )
        state = _read_api_job_state(record["job_id"], user, execute) if record and record.get("job_id") else "COMPLETED"
        if state == "UNKNOWN":
            raise RuntimeError("Saved API job status is unavailable; retry when Slurm accounting responds")
        if state not in TERMINAL:
            if (record["project"], record["root"], record["fingerprint"], record["uid"]) != (
                str(project),
                str(root),
                fingerprint,
                os.getuid(),
            ):
                stop_command = "bash " + shlex.quote(str(project / "sbatch/run_dashboard.sh")) + " --stop"
                raise RuntimeError(
                    f"A different code version already owns this dashboard (API job {record['job_id']}). "
                    f"On the workstation, run: {stop_command} . Then repeat startup; "
                    "flight jobs and saved results are retained."
                )
            print(f"Reusing API job {record['job_id']} ({state}).", file=sys.stderr, flush=True)
        else:
            record = _submit_api_job(project, root, directory, fingerprint, user, execute)
        return _wait_for_api_ready(record, directory, user, execute, timeout, sleep)


@contextmanager
def open_api_session(path):
    """Validate the recorded CPU allocation and hold its lock while yielding HTTP server settings.

    The launcher owns the HTTP call. Keep identity, source and allocation checks here, and release the
    API lock when the caller exits normally or with an error; this module never imports the Web server.
    """
    if sys.platform != "linux":
        raise RuntimeError("The managed dashboard API requires a workstation CPU Slurm allocation")
    record = read_json(path)
    project = Path(__file__).resolve().parents[2]
    if (
        not record
        or record["uid"] != os.getuid()
        or record["user"] != current_user()
        or record["project"] != str(project)
    ):
        raise RuntimeError("API session does not belong to this user and code directory")
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") != "cpu":
        raise RuntimeError("The managed dashboard API requires its CPU Slurm allocation")
    if record["fingerprint"] != source_fingerprint(project):
        raise RuntimeError("Source changed while API was queued; restart with the current source")
    # The job can start before the submitter has persisted sbatch's returned ID.
    record["job_id"] = os.environ["SLURM_JOB_ID"]
    directory = Path(path).parent
    with exclusive_file(directory / "api.lock"):
        yield {
            "root": record["root"], "port": 0, "identity": record,
            "owner_uid": os.getuid(), "ready_path": directory / "ready.json",
        }


def stop_session(project, root, *, execute=run_command, timeout=30, sleep=time.sleep):
    """Stop this checkout's verified CPU API; leave flight workers and saved results intact."""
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
            str(project),
            str(root),
            os.getuid(),
            user,
        ):
            raise RuntimeError("Saved API session does not belong to this member and checkout")
        job_id = str(record.get("job_id", ""))
        nonce = record.get("nonce", "")
        if not job_id.isdigit() or not nonce or record.get("job_name") != "jwst-dashboard-" + nonce[:12]:
            raise RuntimeError("Saved API job identity is incomplete; inspect the submission before stopping it")
        state = _read_api_job_state(job_id, user, execute)
        if state in TERMINAL:
            print(f"Dashboard API job {job_id} is already stopped ({state}).", file=sys.stderr, flush=True)
            return
        if state == "UNKNOWN":
            raise RuntimeError("Saved API job status is unavailable; no job was stopped")
        # Check the live job name and partition as well as its owner before scancel.
        rows = execute(["squeue", "--noheader", "--jobs", job_id, "--format=%i|%u|%j|%P"]).stdout.splitlines()
        expected = [job_id, user, record["job_name"], "cpu"]
        if not any(row.strip().split("|") == expected for row in rows):
            if _read_api_job_state(job_id, user, execute) in TERMINAL:
                print(f"Dashboard API job {job_id} has already ended.", file=sys.stderr, flush=True)
                return
            raise RuntimeError("Live job is not the saved Dashboard CPU API; no job was stopped")
        execute(["scancel", job_id])
        print(f"Stopping API job {job_id}. Flight jobs and saved results are retained.", file=sys.stderr, flush=True)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = _read_api_job_state(job_id, user, execute)
            if state in TERMINAL:
                print("Dashboard API stopped. Run the usual startup command to reopen it.", file=sys.stderr, flush=True)
                return
            sleep(1)
        raise RuntimeError(
            f"Stop requested for API job {job_id}; exit is not yet confirmed. Repeat --stop to check before restarting."
        )


# ---- Flight workers: dispatch, backend control and managed paths -----------------------------


class WorkstationBackend:
    """Workstation commands and managed paths; no HTTP server or task history."""

    # ---- Initialization and worker dispatch --------------------------------------------------

    def __init__(self, root, project, *, execute=subprocess.run, seat_client=None):
        """Bind project/output roots and injectable command or seat transports."""
        self.root = Path(root).resolve()
        self.project = Path(project).resolve()
        self.execute = execute
        self.seat = seat_client or SeatClient(execute=execute)

    def capabilities(self):
        """Report scheduler and resident-seat availability without starting a worker."""
        return {"slurm": os.name != "nt" and shutil.which("sbatch") is not None, "seat": self.seat.available()}

    def submit_batch(self, directory, child, config):
        """Save scene settings and submit one GPU batch job, retaining uncertain submission state."""
        scene = child["scene"]
        child_config = self._worker_config(config, scene)
        folder = self.output_folder(directory, child)
        folder.mkdir(exist_ok=True)
        child["worker_log_layout"] = "run_root"
        config_path = folder / "config.json"
        atomic_json(config_path, child_config)
        env = clean_job_environment()
        # Only the outer sbatch requests GPU resources. The worker inherits
        # Slurm's actual allocation, including shard clamps / MIG conversion.
        env.pop("GPU_SHARDS", None)
        env.update(
            INSPECTION_ROOT=str(self.project), SCENE_SOURCE=scene, CONTROLLER=config["controller"],
            POLICY_CHECKPOINT=config["checkpoint"], RUN_CONFIG=str(config_path), RUN_ID=child["id"],
            OBSERVATION_SOURCE="truth", TARGET_USD="", VALIDATION_FRAME="",
            OUT_DIR=str(folder), REQUIRE_GREEN="0", ABORT_EVERY="0", EPISODES=str(config["episodes"]),
            GROUP2_FACTORY_ROOT="", GROUP2_STORAGE_ROOT=str(directory / "group2_capture"),
            GROUP2_RETENTION_ROOT=str(self.root),
            JWST_STREAM_SIGNAL_PORT=str(child["signal_port"]), JWST_STREAM_UDP_PORT=str(child["media_port"]),
            TIME_LIMIT=str(config["wall_time_minutes"]),
        )
        env["JWST_STREAM_PUBLIC_IP"] = child["stream_host"]
        cache = (
            os.environ.get("KIT_PORTABLE_ROOT")
            or f"/data/shared/ov-cache/kit-6.0/{os.environ.get('USER', 'user')}/isaaclab-portable"
        )
        env["KIT_PORTABLE_ROOT"] = str(Path(cache) / scene)
        launcher = self.project / "sbatch" / "run_batch.sbatch"
        # Fixed executable/flags; values never become shell source.
        argv = [
            "sbatch", "--parsable", "--job-name=jwst-web-" + scene, "--partition=batch", "--gres=shard:4",
            "--cpus-per-task=8", "--mem=32G", "--time=" + str(config["wall_time_minutes"]),
            "--signal=USR1@60", "--output=" + str(directory / "worker.log"), str(launcher),
        ]
        try:
            result = self._execute_command(argv, env=env, cwd=str(self.project))
        except (subprocess.TimeoutExpired, OSError):
            child.update(
                state="submission_unknown",
                error="Submission outcome unknown; inspect Slurm before starting another run",
            )
            raise
        job_id = result.stdout.strip().split(";")[0]
        if not re.fullmatch(r"\d+", job_id):
            child.update(
                state="submission_unknown",
                error="Slurm returned an ambiguous job ID; inspect worker.log before retrying",
            )
            raise RuntimeError(child["error"])
        child.update(job_id=job_id, state="queued", submission_warning=getattr(result, "stderr", "").strip())

    def start_seat(self, directory, item, child):
        """Acquire a seat, prepare its files and dispatch; return the lease if startup fails."""
        response = self.seat.checkout()
        if not response.get("ok"):
            child.update(
                state="queued" if response.get("queued") else "waiting",
                seat_wait_reason=str(response.get("detail") or "Team seat is not ready"),
            )
            return False
        seat = response["seat"]
        owner = os.environ.get("USER") or os.environ.get("USERNAME") or "member"
        try:
            workspace = self.seat.prepare_workspace(self.project, seat=seat, owner=owner, run_id=item["id"])
            folder, specification = self._prepare_seat_files(directory, item, child, response, workspace)
            self.seat.start_runtime(
                mcp_port=response["mcp_port"],
                runtime_path=workspace / "source/interface/seat/seat_task.py",
                specification=specification,
            )
            child.update(
                backend="seat", seat=seat, seat_released=False, state="running",
                job_id="seat:" + seat, output_dir=str(folder), seat_workspace=str(workspace), image_layout="workspace",
                stream_host=response["public_ip"], signal_port=response["signal_port"],
                media_port=response["media_port"], mcp_port=response["mcp_port"],
            )
            child.pop("seat_wait_reason", None)
            return True
        except BaseException:
            try:
                self.seat.release(seat)
                child["seat_released"] = True
            except BaseException:
                pass
            raise

    # ---- Backend status and control ----------------------------------------------------------

    def query_job(self, job_id):
        """Read a flight's accounting state, treating an absent record as still pending."""
        result = self._execute_command(["sacct", "-X", "-n", "-P", "-j", job_id, "--format=JobIDRaw,State"])
        states = [
            line.split("|")[1].split()[0].split("+")[0]
            for line in result.stdout.splitlines()
            if line.startswith(job_id + "|")
        ]
        return states[0] if states else "PENDING"

    def cancel_pending(self, job_id):
        """Cancel only a still-pending flight job; running workers receive file-based stop requests."""
        self._execute_command(["scancel", "--state=PENDING", job_id])

    def release_seat(self, seat):
        """Return the caller's completed resident seat through its broker."""
        return self.seat.release(seat)

    def share_control(self, path):
        """Make a published control file readable by the resident seat runtime."""
        self.seat.make_shared(path)

    # ---- Current and historical output layouts -----------------------------------------------

    def output_folder(self, directory, child):
        """Resolve metrics or legacy scene output, enforcing the managed boundary for seat paths."""
        value = child.get("output_dir")
        if not value:
            return directory / ("metrics" if child.get("result_layout") == "metrics" else child["scene"])
        folder = Path(value).resolve()
        root = Path(os.environ.get("JWST_SEAT_RUN_ROOT", "/data/scratch/ov-pool/dashboard")).resolve()
        if root != folder and root not in folder.parents:
            raise ValueError("Seat output is outside the managed seat workspace")
        return folder

    def image_paths(self, directory, child):
        """Return retention/cache roots from managed layouts, never worker status paths."""
        if child and child.get("backend") == "seat" and child.get("output_dir"):
            folder = self.output_folder(directory, child)
            if child.get("image_layout") == "workspace":
                return folder.parent.parent, folder.parent / "group2_capture"
            # Historical seats stored images below the scene output folder.
            return folder.parent, folder / "group2_capture"
        return self.root, directory / "group2_capture"

    # ---- Worker configuration and seat file preparation --------------------------------------

    @staticmethod
    def _worker_config(config, scene):
        """Copy settings for one scene; disable Simple capture without changing the original configuration."""
        child_config = deepcopy(config)
        child_config["scene"] = scene
        if scene == "simple":
            child_config["capture"]["enabled"] = False
        return child_config

    def _prepare_seat_files(self, directory, item, child, response, workspace):
        """Prepare shared results, configuration and startup metadata; return the runtime specification."""
        seat = response["seat"]
        source = workspace / "source"
        folder = workspace / ("metrics" if child.get("result_layout") == "metrics" else child["scene"])
        folder.mkdir()
        self.seat.make_shared(folder)
        child_config = self._worker_config(item["config"], child["scene"])
        self._stage_policy_artifacts(child_config, workspace)
        config_path = folder / "config.json"
        atomic_json(config_path, child_config)
        self.seat.make_shared(config_path)
        atomic_json(
            folder / "status.json",
            {"state": "starting", "saved_rows": 0, "latest": None, "summaries": [], "error": None},
        )
        self.seat.make_shared(folder / "status.json")
        job_id = "seat:" + seat
        atomic_json(folder / "stream.json", {
            "run_id": child["id"], "job_id": job_id,
            "signal_port": response["signal_port"], "media_port": response["media_port"],
        })
        self.seat.make_shared(folder / "stream.json")
        retention_root, image_root = self.image_paths(
            directory, dict(child, output_dir=str(folder), image_layout="workspace")
        )
        specification = {
            "project": str(source), "config": str(config_path), "output": str(folder),
            "run_id": child["id"], "seat": seat,
            "group2_storage_root": str(image_root), "group2_retention_root": str(retention_root),
        }
        return folder, specification

    def _stage_policy_artifacts(self, config, workspace):
        """Copy the selected policy's declared model files and rewrite only its worker-local paths."""
        policy = load_policy_module(config["controller"], "isaac")
        shared_paths = set()
        for artifact in policy.required_artifacts(config):
            target = workspace / artifact.destination
            if artifact.destination.is_absolute() or ".." in artifact.destination.parts:
                raise ValueError("Policy artifact destination must remain inside its workspace")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(artifact.source, target)
            shared_paths.add(target)
            parent = target.parent
            while parent != workspace:
                shared_paths.add(parent)
                parent = parent.parent
            if artifact.config_field is not None:
                config[artifact.config_field] = str(target)
        for path in sorted(shared_paths, key=lambda item: (len(item.parts), str(item))):
            self.seat.make_shared(path)

    def _execute_command(self, argv, **kwargs):
        """Apply the common timeout/check/output contract through this backend's transport."""
        return run_command(argv, execute=self.execute, **kwargs)


# ---- Optional streamed Slurm worker and cross-user port ownership ----------------------------


class StreamLease:
    """Cross-user Linux abstract socket lock held by the GPU job, not its API."""

    def __init__(self, lock, signal_port, media_port):
        """Keep the ownership socket open for the lifetime of the streaming worker."""
        self.lock, self.signal_port, self.media_port = lock, signal_port, media_port

    @classmethod
    def acquire(cls, *, tcp_base=STREAM_TCP_BASE, udp_base=STREAM_UDP_BASE, slots=STREAM_SLOTS):
        """Reserve one cross-user slot whose actual TCP and UDP ports are both free."""
        for offset in range(slots):
            slot = (os.getuid() + offset) % slots
            tcp, udp = tcp_base + slot, udp_base + slot
            lock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                lock.bind(f"\0jwst-dashboard-stream-{tcp}-{udp}")
                # Existing manual/helper streams also occupy their real ports.
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_tcp, socket.socket(
                    socket.AF_INET, socket.SOCK_DGRAM
                ) as probe_udp:
                    probe_tcp.bind(("0.0.0.0", tcp))
                    probe_udp.bind(("0.0.0.0", udp))
                return cls(lock, tcp, udp)
            except OSError:
                lock.close()
        raise RuntimeError(
            "No free WebRTC port pair in the workstation pool. Wait for a stream to end, or run with WebRTC disabled."
        )

    def close(self):
        """Release the abstract-socket reservation when its streaming worker has exited."""
        self.lock.close()


def stream_worker(project):
    """Run the existing WebRTC launcher in a GPU allocation while retaining its port lease."""
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") == "cpu":
        raise RuntimeError("The streamed worker must run inside its GPU Slurm job")
    folder = Path(os.environ["OUT_DIR"])
    try:
        lease = StreamLease.acquire()
    except RuntimeError as exc:
        write_json(
            folder / "status.json",
            {"state": "failed", "saved_rows": 0, "latest": None, "summaries": [], "error": str(exc)},
        )
        raise
    try:
        env = os.environ.copy()
        env.update(JWST_STREAM_SIGNAL_PORT=str(lease.signal_port), JWST_STREAM_UDP_PORT=str(lease.media_port))
        write_json(
            folder / "stream.json",
            {
                "run_id": env["RUN_ID"],
                "job_id": env["SLURM_JOB_ID"],
                "signal_port": lease.signal_port,
                "media_port": lease.media_port,
            },
        )

        # Slurm's time-limit warning requests the existing cooperative save path.
        def request_worker_stop(signum, _frame):
            """Translate process signals into the existing cooperative save-and-stop protocol."""
            write_json(folder / "control.json", {"command": "stop", "at": time.time()})

        # Restore already-installed handlers even if a later registration fails.
        previous = {}
        try:
            for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
                previous[sig] = signal.signal(sig, request_worker_stop)
            return subprocess.call(["bash", str(Path(project) / "sbatch/run_webrtc.sh")], env=env)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    finally:
        lease.close()


# ---- CPU submission, readiness and identity checks -------------------------------------------


def _submit_api_job(project, root, directory, fingerprint, user, execute):
    """Persist submission intent before sbatch; distinguish rejected and ambiguous outcomes."""
    state_path = directory / "session.json"
    nonce = secrets.token_hex(16)
    record = dict(
        nonce=nonce, user=user, uid=os.getuid(), project=str(project), root=str(root),
        fingerprint=fingerprint, job_id=None, job_name="jwst-dashboard-" + nonce[:12], state="submitting",
    )
    write_json(state_path, record)
    env = clean_job_environment()
    env["INSPECTION_ROOT"] = str(project)
    # Use the CPU lane's job QoS as well as its partition QoS. Inheriting
    # the account's normal QoS also counts this API against GPU job limits.
    argv = [
        "sbatch", "--parsable", "--partition=cpu", "--qos=cpuonly", "--cpus-per-task=1", "--mem=2G",
        "--time=" + os.environ.get("JWST_DASHBOARD_TIME", "08:00:00"),
        "--nodelist=" + socket.gethostname(), "--job-name=" + record["job_name"],
        "--chdir=" + str(project), "--output=" + str(directory / (nonce + ".log")),
        str(project / "sbatch/run_dashboard.sh"), "--serve", str(state_path),
    ]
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
    return record


def _wait_for_api_ready(record, directory, user, execute, timeout, sleep):
    """Wait for a verified health response, reporting state changes without resubmitting."""
    ready_path = directory / "ready.json"
    deadline = time.monotonic() + timeout
    last_state = None
    while time.monotonic() < deadline:
        state = _read_api_job_state(record["job_id"], user, execute)
        if state in TERMINAL:
            raise RuntimeError(
                f"API job {record['job_id']} ended as {state}. Read {directory / (record['nonce'] + '.log')}"
            )
        port = _verified_api_port(record, read_json(ready_path)) if state == "RUNNING" else None
        if port:
            print("Ready. Keep the SSH tunnel open, then open http://localhost:8089/", file=sys.stderr, flush=True)
            return port
        if state != last_state:
            print(f"Waiting for API job {record['job_id']}: {state}", file=sys.stderr, flush=True)
            last_state = state
        sleep(2)
    raise RuntimeError(
        f"API job {record['job_id']} is not ready yet. "
        "Repeat the same command to attach; it will not submit another job."
    )


def _read_api_job_state(job_id, user, execute=run_command):
    """Read the API job from queue/accounting and reject another member's record."""
    try:
        rows = execute(["squeue", "--noheader", "--jobs", str(job_id), "--format=%i|%u|%T"]).stdout.splitlines()
    except subprocess.CalledProcessError:
        # Some Slurm versions return nonzero once a finished ID leaves squeue.
        rows = []
    if not rows:
        rows = execute(
            ["sacct", "-X", "-n", "-P", "-j", str(job_id), "--format=JobIDRaw,User,State"]
        ).stdout.splitlines()
    for row in rows:
        fields = row.strip().split("|")
        if len(fields) >= 3 and fields[0] == str(job_id):
            if fields[1] != user:
                raise RuntimeError("The saved API job belongs to a different member")
            return fields[2].split()[0].split("+")[0]
    return "UNKNOWN"


def _verified_api_port(record, ready, fetch=None):
    """Accept a ready port only when its live health response matches the saved service identity."""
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
        if health.get("service") == "jwst-autonomous-dashboard" and all(
            health.get(k) == v for k, v in expected.items()
        ):
            return port
    except (OSError, ValueError):
        pass
    return None


# ---- Shared JSON, filesystem ownership and launch inputs -------------------------------------


def read_json(path, default=None):
    """Read JSON, using the default only for a missing file; malformed records remain errors."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    """Atomically write service JSON into an existing directory using exclusive temporary creation."""
    # Service JSON keeps its format/exclusive-create rules; recorder JSON has a different contract.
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


@contextmanager
def exclusive_file(path):
    """Hold a nonblocking POSIX lock for the complete launch or API service lifetime."""
    import fcntl

    with Path(path).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "This dashboard is already being started or served; retry the same command shortly."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def private_service_directory(root):
    """Validate member-owned, unlinked directories and enforce private service permissions."""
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


def current_user():
    """Resolve the OS account name used for API ownership and scheduler checks."""
    if sys.platform == "linux":
        import pwd

        return pwd.getpwuid(os.getuid()).pw_name
    return getpass.getuser()


def source_fingerprint(project):
    """Hash runtime source and selected assets in stable order to detect code changes before API reuse."""
    digest = hashlib.sha256()
    project = Path(project)
    for name in ("autonomous", "interface", "launchers", "sbatch"):
        for path in sorted((project / name).rglob("*")):
            if path.suffix in {".py", ".sh", ".sbatch", ".js", ".html", ".css", ".usd"} and path.is_file():
                digest.update(path.relative_to(project).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def clean_job_environment():
    # A GPU submission from the CPU API must not inherit the CPU allocation,
    # its job ID, or a caller's SBATCH/SRUN resource overrides.
    """Drop inherited Slurm allocation/resource overrides and GPU visibility/budget values."""
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "SBATCH_", "SRUN_"))
        and k
        not in {
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES",
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "JWST_GPU_MEM_BUDGET_GB",
            "JWST_GPU_MEM_FRACTION",
        }
    }


def connection_uid(client, server, table="/proc/net/tcp"):
    """Read the connecting SSH user's Linux TCP socket UID for loopback HTTP ownership checks."""

    def proc_socket_address(value):
        """Encode IPv4 host/port in the byte order used by Linux /proc/net/tcp."""
        return socket.inet_aton(value[0])[::-1].hex().upper() + f":{value[1]:04X}"

    try:
        source, destination = proc_socket_address(client), proc_socket_address(server)
        with open(table, encoding="ascii") as stream:
            for line in stream:
                fields = line.split()
                if len(fields) >= 8 and fields[1:4] == [source, destination, "01"]:
                    return int(fields[7])
    except (OSError, ValueError):
        pass
    return None


# ---- Shell entrypoint: startup prints one port -----------------------------------------------


def main():
    """Dispatch existing shell flags; reserve stdout for the startup port or streamed worker output."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stream-worker", action="store_true")
    mode.add_argument(
        "--stop", action="store_true", help="Stop only your saved CPU Dashboard API; retain flights and results"
    )
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error(
            "Run this entrypoint on the workstation through SSH; "
            "local preview remains python -m launchers.run_dashboard"
        )
    try:
        if args.stream_worker:
            return stream_worker(Path(__file__).resolve().parents[2])
        else:
            root = os.environ.get("JWST_DASHBOARD_ROOT", f"/data/scratch/{current_user()}/jwst_dashboard")
            if args.stop:
                stop_session(Path(__file__).resolve().parents[2], root)
            else:
                port = ensure_session(
                    Path(__file__).resolve().parents[2],
                    root,
                    timeout=int(os.environ.get("JWST_DASHBOARD_WAIT_SECONDS", "300")),
                )
                print(port, flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Dashboard: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
