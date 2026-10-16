"""Dispatch shared Headless/WebRTC flights and own GPU stream ports for Dashboard and CLI."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

from autonomous.evaluation.artifact_io import atomic_json, read_json
from gpu.slurm_jobs import SlurmJobs, clean_job_environment, run_command
from interface.task_storage import TaskStorage, exclusive_file


STREAM_TCP_BASE, STREAM_UDP_BASE, STREAM_SLOTS = 49100, 47998, 10
CAPTURE_DOWNLOADS = ('frames.csv', 'labels.csv', 'pairs.csv', 'manifest.json', 'calibration.json', 'flight_data.csv')


class WorkstationBackend(SlurmJobs):
    """Workstation commands and managed paths; no HTTP server or task history."""

    # ---- Worker submission and configuration -------------------------------------------------
    def submission_guard(self):
        """Serialize Dashboard and CLI submissions sharing one result root across Linux processes."""
        return (exclusive_file(self.root / ".submission.lock", message="Another CLI or Dashboard submission is active")
                if os.name != "nt" else nullcontext())


    def submit_flight(self, directory, child, config):
        """Save settings and submit one headless or streamed GPU job, retaining uncertain submission state."""
        scene = child["scene"]
        child_config = self._worker_config(config, scene)
        folder = self.output_folder(directory, child)
        folder.mkdir(exist_ok=True)
        child["worker_log_layout"] = "run_root"
        config_path = folder / "config.json"
        atomic_json(config_path, child_config)
        env = clean_job_environment()
        # Only the outer sbatch requests GPU resources. The worker inherits
        # Slurm's actual allocation, including any resource clamps.
        env.pop("GPU_SHARDS", None)
        capture_option = config['capture'].get('option', 'optionA')
        images = (TaskStorage(self.root).capture_root(directory.name, option=capture_option)
                  if config['controller'] == 'scripted' else None)
        env.update(
            INSPECTION_ROOT=str(self.project), SCENE_SOURCE=scene, CONTROLLER=config["controller"],
            GROUP1_SCENE_MODE=config["group1_scene_mode"], GROUP1_SCENE_USD="",
            POLICY_CHECKPOINT=config["checkpoint"], RUN_CONFIG=str(config_path), RUN_ID=child["id"],
            BC_WORKFLOW_REQUEST="",
            OBSERVATION_SOURCE="truth", TARGET_USD="", VALIDATION_FRAME="",
            OUT_DIR=str(folder), REQUIRE_GREEN="0", ABORT_EVERY="0", EPISODES=str(config["episodes"]),
            JWST_OUTPUT_ROOT=str(self.root), GROUP2_FACTORY_ROOT="",
            GROUP2_OPTION=capture_option,
            GROUP2_STORAGE_ROOT=str(images) if images else '',
            GROUP2_MANUAL_STORAGE_ROOT=(str(TaskStorage(self.root).capture_root(
                directory.name, 'manual_capture', option=capture_option))
                                        if images else ''),
            GROUP2_RETENTION_ROOT=str(images.parent) if images else '',
            U2_HANDOFF_ROOT=(str(TaskStorage(self.root).handoff_root(directory.name))
                             if config['controller'] in {'scripted', 'bc'}
                             and child_config.get('u2_handoff', False) else ''),
            TIME_LIMIT=str(config["wall_time_minutes"]),
        )
        if images:
            child['capture_root'] = str(images)
            child['manual_capture_root'] = env['GROUP2_MANUAL_STORAGE_ROOT']
        if env['U2_HANDOFF_ROOT']:
            child['u2_handoff_root'] = env['U2_HANDOFF_ROOT']
        streamed = config["stream"]
        launcher = self.project / "sbatch" / ("run_dashboard.sh" if streamed else "run_batch.sbatch")
        argv = self.job_command("jwst-web-" + scene, partition="interactive" if streamed else "batch",
            slices=config["gpu_slices"], minutes=config["wall_time_minutes"],
            log_path=directory / "worker.log", script=launcher,
            arguments=("--stream-worker",) if streamed else ())
        try:
            def persist_running():
                """Save this child's Slurm submission state without replacing the other comparison children."""
                item = read_json(directory / "comparison.json")
                for saved in item["children"]:
                    if saved["id"] == child["id"]:
                        saved.update(child)
                atomic_json(directory / "comparison.json", item)

            result = self.submit_gpu(argv, env=env, record=child, log_path=directory / "worker.log",
                                     slices=config["gpu_slices"], minutes=config["wall_time_minutes"],
                                     persist=persist_running,
                                     preparation={"kind": "flight", "config": child_config,
                                                  "output": str(folder), "run_id": child["id"],
                                                  "u2_handoff_root": env['U2_HANDOFF_ROOT']})
        except subprocess.CalledProcessError as exc:
            child.update(state="failed", error="Slurm submission rejected: " + (exc.stderr or str(exc)).strip())
            raise RuntimeError(child["error"]) from exc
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
        state = (read_json(folder / "status.json", {}).get("state", "interrupted")
                 if getattr(result, "inline", False) else "queued")
        child.update(job_id=job_id, state=state, submission_warning=getattr(result, "stderr", "").strip())

    # ---- Current and historical output layouts -----------------------------------------------

    def output_folder(self, directory, child):
        """Resolve current metrics or historical results; external paths are restricted to the retired archive root."""
        value = child.get("output_dir")
        if not value:
            return directory / ("metrics" if child.get("result_layout") == "metrics" else child["scene"])
        folder = Path(value).resolve()
        root = Path(os.environ.get("JWST_SEAT_RUN_ROOT", "/data/scratch/ov-pool/dashboard")).resolve()
        if root != folder and root not in folder.parents:
            raise ValueError("Historical output is outside the managed archive root")
        return folder

    def image_paths(self, directory, child):
        """Return retention/cache roots from managed layouts, never worker status paths."""
        if child and child.get("backend") == "seat" and child.get("output_dir"):
            folder = self.output_folder(directory, child)
            if child.get("image_layout") == "workspace":
                return folder.parent.parent, folder.parent / "group2_capture"
            # Historical seats stored images below the scene output folder.
            return folder.parent, folder / "group2_capture"
        item = read_json(directory / 'comparison.json', {})
        storage = TaskStorage(self.root)
        roots, inferred = storage.history_roots, storage.history_boundary(directory)
        root = Path(item.get('storage_root', inferred)).absolute()
        if root not in roots:
            raise ValueError('Flight capture root is outside managed history')
        current, historical = directory / 'auto_capture', directory / 'group2_capture'
        if current.exists() or historical.exists() or (directory / 'manual_capture').exists():
            return root, historical if historical.exists() and not current.exists() else current
        if item.get('config', {}).get('controller') == 'scripted':
            option = item.get('config', {}).get('capture', {}).get('option', 'optionA')
            central = TaskStorage(root).capture_root(directory.name, option=option)
            legacy = root / 'group2/auto_capture' / directory.name
            legacy_available = legacy.exists() or (root / 'group2/manual_capture' / directory.name).exists()
            current_available = central.exists() or TaskStorage(root).capture_root(
                directory.name, 'manual_capture', option=option).exists()
            selected = legacy if legacy_available and not current_available else central
            storage.history_boundary(selected)
            return selected.parent, selected
        return root, current  # Legacy BC/PPO images remain readable; new runs do not create this directory.

    def manual_image_path(self, directory, child):
        """Pair central auto/manual trees while preserving each historical run's sibling capture layout."""
        boundary, automatic = self.image_paths(directory, child)
        if automatic.parent == boundary and boundary.name == 'auto_capture' and (
                boundary.parent.name == 'group2' or boundary.parent.name in {'optionA', 'optionB'}
                and boundary.parent.parent.name == 'group2'):
            return boundary.parent, boundary.parent / 'manual_capture' / directory.name
        return boundary, automatic.parent / 'manual_capture'

    def capture_packages(self, directory):
        """Discover paired deliveries and legacy capture paths without counting a mirror as another flight."""
        storage = TaskStorage(self.root)
        history_root = storage.history_boundary(directory)
        candidates = []
        try:
            for option in ('optionA', 'optionB'):
                for kind in ('auto_capture', 'manual_capture'):
                    path = TaskStorage(history_root).capture_root(directory.name, kind, option=option)
                    candidates.append((path, option, kind, 'current'))
            for kind in ('auto_capture', 'manual_capture'):
                candidates.append((history_root / 'group2' / kind / directory.name, None, kind, 'legacy'))
        except ValueError:
            pass  # Older identities and BC/PPO may only have historical per-run images.
        for kind in ('auto_capture', 'group2_capture', 'manual_capture'):
            candidates.append((directory / kind, None, 'manual_capture' if kind == 'manual_capture'
                               else 'auto_capture', 'legacy'))
        packages, seen = [], set()
        for path, option, kind, layout in candidates:
            if path in seen or not path.is_dir():
                continue
            storage.history_boundary(path)
            seen.add(path)
            deliveries = []
            for folder in (path, *sorted(path.iterdir())):
                if not folder.is_dir() or folder.name in {'live', '.live'}:
                    continue
                files = self.capture_files(folder)
                if files:
                    deliveries.append({'path': str(folder), 'available_files': files})
            packages.append({'path': str(path), 'option': option, 'kind': kind, 'layout': layout,
                             'deliveries': deliveries})
        return packages

    def capture_files(self, directory):
        """Expose only completed table/calibration files under a validated capture directory."""
        storage = TaskStorage(self.root)
        boundary = storage.history_boundary(directory)
        files = []
        for name in CAPTURE_DOWNLOADS:
            path = directory / name
            if path.is_file():
                storage.history_boundary(path)
                files.append({'name': name, 'path': str(path), 'artifact': path.relative_to(boundary).as_posix()})
        return files

    # ---- Per-scene worker configuration --------------------------------------

    @staticmethod
    def _worker_config(config, scene):
        """Copy settings for one scene; disable Simple capture without changing the original configuration."""
        child_config = deepcopy(config)
        child_config["scene"] = scene
        if scene == "simple":
            child_config["capture"]["enabled"] = False
        return child_config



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



def resolve_stream_host():
    """Resolve the worker's Tailscale IPv4 address or validate an explicit connection address."""
    host = os.environ.get("JWST_STREAM_PUBLIC_IP", "").strip()
    if not host:
        result = run_command(["ip", "-j", "-4", "address", "show", "dev", "tailscale0"])
        addresses = json.loads(result.stdout)
        host = next((
            entry["local"] for device in addresses for entry in device.get("addr_info", [])
            if entry.get("family") == "inet"
        ), "")
    try:
        return str(ipaddress.IPv4Address(host))
    except ipaddress.AddressValueError as exc:
        raise ValueError("Set JWST_STREAM_PUBLIC_IP to the workstation's reachable IPv4 address") from exc



def stream_worker(project):
    """Own a GPU job's stream ports, run Isaac, and save startup failures without losing flight results."""
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") == "cpu":
        raise RuntimeError("The streamed worker must run inside its GPU Slurm job")
    folder = Path(os.environ["OUT_DIR"])
    lease = None
    previous = {}
    status_path = folder / "status.json"
    try:
        control = read_json(folder / "control.json", {})
        if control.get("command") == "stop":
            atomic_json(status_path, {"state": "stopped", "saved_rows": 0, "latest": None, "summaries": []})
            return 0
        atomic_json(status_path, {"state": "starting", "saved_rows": 0, "latest": None, "summaries": []})
        host = resolve_stream_host()
        width = int(os.environ.get("STREAM_WIDTH", "1920"))
        height = int(os.environ.get("STREAM_HEIGHT", "1080"))
        if not 1 <= width <= 7680 or not 1 <= height <= 4320:
            raise ValueError("Stream resolution must be within 1..7680 by 1..4320")
        lease = StreamLease.acquire()
        env = os.environ.copy()
        env.update(
            JWST_STREAM_PUBLIC_IP=host, JWST_STREAM_SIGNAL_PORT=str(lease.signal_port),
            JWST_STREAM_UDP_PORT=str(lease.media_port),
            STREAM_WIDTH=str(width), STREAM_HEIGHT=str(height),
        )
        atomic_json(folder / "stream.json", {
            "run_id": env["RUN_ID"], "job_id": env["SLURM_JOB_ID"], "stream_host": host,
            "signal_port": lease.signal_port, "media_port": lease.media_port,
            "width": width, "height": height,
        })

        def request_worker_stop(signum, _frame):
            """Request save-and-stop at the next control boundary, including during startup."""
            atomic_json(folder / "control.json", {"command": "stop", "at": time.time()})

        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, request_worker_stop)
        exit_code = subprocess.call(["bash", str(Path(project) / "sbatch/run_webrtc.sh")], env=env)
        if exit_code:
            raise RuntimeError(f"Isaac worker exited with code {exit_code}; see worker.log")
        return exit_code
    except BaseException as exc:
        status = read_json(status_path, {"saved_rows": 0, "latest": None, "summaries": []})
        if status.get("state") not in {"completed", "stopped", "failed", "cancelled", "interrupted"}:
            status.update(state="failed", error=str(exc))
            atomic_json(status_path, status)
        raise
    finally:
        try:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        finally:
            if lease is not None:
                lease.close()


def main(argv=None):
    """Run the existing streamed worker shell mode; API startup remains a separate CPU service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-worker", action="store_true", required=True)
    parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("The stream worker requires a workstation GPU Slurm allocation")
    try:
        return stream_worker(Path(__file__).resolve().parents[1])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Dashboard: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
