"""Persisted single-scene runs using the existing Slurm launcher."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import uuid

from autonomous.evaluation.recorder import atomic_json
from interface_web.schemas import validate_config
from interface_web.dashboard_session import (
    TERMINAL as SLURM_TERMINAL,
    STREAM_TCP_BASE,
    STREAM_UDP_BASE,
    STREAM_SLOTS,
    clean_job_environment,
    read_json,
)

TERMINAL = {"completed", "stopped", "failed", "cancelled", "interrupted"}


class RunManager:
    def __init__(self, root, *, project=None, execute=subprocess.run):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.project = Path(project or Path(__file__).resolve().parents[1]).resolve()
        self.execute = execute
        self.lock = threading.RLock()
        self._last_poll = 0.

    def capabilities(self):
        slurm = os.name != "nt" and shutil.which("sbatch") is not None
        return {"can_launch": slurm, "launch_reason": None if slurm else "Launch on the workstation through Slurm. Local browsing and saved results are available.",
                "controllers": {"scripted": True, "ppo": True, "bc": False},
                "perception": False, "r2p": False,
                "stream_client": (self.project/"interface_web/static/vendor/stream.js").is_file()}

    def _directory(self, run_id):
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise ValueError("Invalid run ID")
        directory = self.root/run_id
        if directory.is_symlink() or directory.resolve().parent != self.root:
            raise ValueError("Invalid run directory")
        return directory

    def get(self, run_id):
        directory = self._directory(run_id)
        item = read_json(directory/"comparison.json")
        if item is None:
            raise FileNotFoundError("Run not found")
        for child in item["children"]:
            folder = directory/child["scene"]
            child["status"] = read_json(folder/"status.json", {"state": child["state"], "saved_rows": 0, "latest": None, "summaries": [], "error": child.get("error")})
            if child["state"] in TERMINAL and child["status"]["state"] not in TERMINAL:
                child["status"]["state"] = "interrupted"
                child["status"]["error"] = "Worker ended before final status; durable telemetry is retained."
            child["manifest"] = read_json(folder/"manifest.json")
            stream = read_json(folder/"stream.json")
            if stream and stream.get("run_id") == child["id"] and stream.get("job_id") == child["job_id"]:
                port = stream.get("signal_port")
                if isinstance(port, int) and STREAM_TCP_BASE <= port < STREAM_TCP_BASE + STREAM_SLOTS and stream.get("media_port") == STREAM_UDP_BASE + port - STREAM_TCP_BASE:
                    child.update(signal_port=port, media_port=stream["media_port"])
        return item

    def list(self):
        # Polling rewrites comparison.json even for old runs. Its modification
        # time therefore cannot determine which run the browser should reopen.
        records = [read_json(p) for p in self.root.glob("*/comparison.json")]
        newest = sorted(records, key=lambda r: r["created_at"], reverse=True)[:100]
        return [self.get(record["id"]) for record in newest]

    def _call(self, argv, **kwargs):
        return self.execute(argv, check=True, capture_output=True, text=True, timeout=20, **kwargs)

    def _submit(self, directory, child, config):
        scene = child["scene"]
        child_config = deepcopy(config)
        child_config["scene"] = scene
        if scene == "simple":
            child_config["capture"]["enabled"] = False
        folder = directory/scene
        folder.mkdir(exist_ok=True)
        config_path = folder/"config.json"
        atomic_json(config_path, child_config)
        env = clean_job_environment()
        env.update(INSPECTION_ROOT=str(self.project), SCENE_SOURCE=scene, CONTROLLER=config["controller"],
                   PPO_CHECKPOINT=config["checkpoint"], RUN_CONFIG=str(config_path), RUN_ID=child["id"],
                   OBSERVATION_SOURCE="truth", TARGET_USD="", VALIDATION_FRAME="",
                   OUT_DIR=str(folder), REQUIRE_GREEN="0", ABORT_EVERY="0", EPISODES=str(config["episodes"]),
                   GROUP2_FACTORY_ROOT="", GROUP2_STORAGE_ROOT=str(directory/"group2_capture"),
                   GROUP2_RETENTION_ROOT=str(self.root),
                   JWST_STREAM_SIGNAL_PORT=str(child["signal_port"]), JWST_STREAM_UDP_PORT=str(child["media_port"]),
                   GPU_SHARDS=str(8 if scene == "group1" else 2), TIME_LIMIT=str(config["wall_time_minutes"]))
        env["JWST_STREAM_PUBLIC_IP"] = child["stream_host"]
        cache = os.environ.get("KIT_PORTABLE_ROOT") or f"/data/shared/ov-cache/kit-6.0/{os.environ.get('USER', 'user')}/isaaclab-portable"
        env["KIT_PORTABLE_ROOT"] = str(Path(cache)/scene)
        launcher = self.project/"sbatch"/("run_dashboard.sh" if config["stream"] else "run_batch.sbatch")
        # Fixed executable/flags; values never become shell source.
        argv = ["sbatch", "--parsable", "--job-name=jwst-web-"+scene,
                "--partition="+("interactive" if config["stream"] else "batch"),
                "--gres=shard:"+str(8 if scene == "group1" else (2 if config["stream"] else 4)),
                "--cpus-per-task=8", "--mem=32G", "--time="+str(config["wall_time_minutes"]),
                "--signal=USR1@60", "--output="+str(folder/"worker.log"), str(launcher)]
        if config["stream"]:
            argv.append("--stream-worker")
        try:
            result = self._call(argv, env=env, cwd=str(self.project))
        except (subprocess.TimeoutExpired, OSError):
            child.update(state="submission_unknown", error="Submission outcome unknown; inspect Slurm before starting another run")
            raise
        job_id = result.stdout.strip().split(";")[0]
        if not re.fullmatch(r"\d+", job_id):
            child.update(state="submission_unknown", error="Slurm returned an ambiguous job ID; inspect worker.log before retrying")
            raise RuntimeError(child["error"])
        child.update(job_id=job_id, state="queued", submission_warning=getattr(result, "stderr", "").strip())

    def start(self, raw):
        config = validate_config(raw, check_files=True)
        if not self.capabilities()["can_launch"]:
            raise ValueError(self.capabilities()["launch_reason"])
        if config["stream"] and not self.capabilities()["stream_client"]:
            raise ValueError("Build the WebRTC browser client before starting a streamed run")
        with self.lock:
            # One active run owns the image cadence sequence and stream port.
            if any(c["state"] not in TERMINAL for item in self.list() for c in item["children"]):
                raise ValueError("Finish the current run before starting another")
            identity = uuid.uuid4().hex
            directory = self._directory(identity)
            directory.mkdir()
            item = {"id": identity, "created_at": time.time(), "config": config, "children": []}
            host = self._stream_host() if config["stream"] else "127.0.0.1"
            scene = config["scene"]
            item["children"].append({"id": identity+"_"+scene, "scene": scene, "state": "waiting",
                "job_id": None, "signal_port": 49100, "media_port": 47998, "stream_host": host})
            atomic_json(directory/"comparison.json", item)
            try:
                self._submit(directory, item["children"][0], config)
                atomic_json(directory/"comparison.json", item)
            except Exception as exc:
                # Preserve already-submitted children and the exact failure; no blind resubmit.
                for child in item["children"]:
                    if child["state"] == "waiting":
                        child.update(state="failed", error=str(exc))
                atomic_json(directory/"comparison.json", item)
                exc.run_id = identity
                raise
            return self.get(identity)

    def _stream_host(self):
        host = os.environ.get("JWST_STREAM_PUBLIC_IP")
        if not host:
            result = self._call(["ip", "-4", "-o", "addr", "show", "dev", "tailscale0"])
            match = re.search(r"\binet\s+(\d+(?:\.\d+){3})/", result.stdout)
            host = match[1] if match else None
        if not host or not re.fullmatch(r"[-a-zA-Z0-9.]+", host):
            raise ValueError("Set JWST_STREAM_PUBLIC_IP to the workstation Tailscale IPv4 address")
        return host

    def control(self, run_id, command):
        if command not in {"pause", "resume", "stop"}:
            raise ValueError("Invalid control command")
        with self.lock:
            directory = self._directory(run_id)
            item = read_json(directory/"comparison.json")
            if item is None:
                raise FileNotFoundError("Run not found")
            for child in item["children"]:
                status = read_json(directory/child["scene"]/"status.json", {"state": child["state"]})
                if status["state"] in TERMINAL:
                    continue
                atomic_json(directory/child["scene"]/"control.json", {"command": command, "at": time.time()})
                if command == "stop" and child["state"] == "waiting":
                    child["state"] = "cancelled"
                elif command == "stop" and child["state"] == "queued" and status["state"] == "queued":
                    # Cancel only if it is still pending. A just-started worker
                    # receives the durable stop request instead of a hard kill.
                    self._call(["scancel", "--state=PENDING", child["job_id"]])
            atomic_json(directory/"comparison.json", item)
            return self.get(run_id)

    def poll(self):
        if not self.capabilities()["can_launch"] or time.monotonic()-self._last_poll < 3:
            return
        with self.lock:
            self._last_poll = time.monotonic()
            for public in self.list():
                directory = self._directory(public["id"])
                item = read_json(directory/"comparison.json")
                for child in item["children"]:
                    if child["state"] in TERMINAL or not child["job_id"]:
                        continue
                    status = read_json(directory/child["scene"]/"status.json", {})
                    result = self._call(["sacct", "-X", "-n", "-P", "-j", child["job_id"], "--format=JobIDRaw,State"])
                    states = [line.split("|")[1].split()[0].split("+")[0] for line in result.stdout.splitlines()
                              if line.startswith(child["job_id"]+"|")]
                    state = states[0] if states else "PENDING"
                    if state in SLURM_TERMINAL:
                        child["slurm_state"] = state
                        if status.get("state") in TERMINAL:
                            child["state"] = status["state"]
                        elif state == "CANCELLED" and not status:
                            child["state"] = "cancelled"
                        else:
                            child["state"] = "interrupted"
                    else:
                        child["state"] = "queued" if state in {"PENDING", "CONFIGURING"} else "running"
                atomic_json(directory/"comparison.json", item)

    def telemetry(self, run_id, scene, cursor=0, limit=2000, episode=None):
        item = self.get(run_id)
        if scene not in [c["scene"] for c in item["children"]]:
            raise ValueError("Scene does not belong to run")
        path = self._directory(run_id)/scene/"telemetry.jsonl"
        if not path.exists():
            return {"rows": [], "cursor": 0, "more": False}
        rows = []
        episode_done = False
        incomplete = False
        with path.open("rb") as stream:
            stream.seek(max(0, min(int(cursor), path.stat().st_size)))
            for _ in range(min(10000, max(1, limit))):
                start = stream.tell()
                line = stream.readline(65537)
                if not line.endswith(b"\n"):
                    stream.seek(start)
                    incomplete = True
                    break
                value = json.loads(line)
                if episode is not None and value["episode_id"] > episode:
                    stream.seek(start)
                    episode_done = True
                    break
                if episode is None or value["episode_id"] == episode:
                    rows.append(value)
            next_cursor = stream.tell()
        return {"rows": rows, "cursor": next_cursor, "more": not (episode_done or incomplete) and next_cursor < path.stat().st_size}

    def latest_pair(self, run_id):
        from interface_group2.group2_storage import read_latest, RGB_FIELDS, _contained
        item = self.get(run_id)
        child = next((c for c in item["children"] if c["scene"] == "group1"), None)
        if child is None:
            return None
        current_root = self._directory(run_id)/"group2_capture"
        legacy_root = self.root/"images/group1"
        image_root = Path(child["status"].get("image_root") or
                          (current_root if current_root.exists() else legacy_root))
        # Serve only our managed image namespace, never arbitrary status-file paths.
        if image_root.absolute() not in (current_root, legacy_root):
            return None
        image_root = _contained(self.root, image_root)
        pair = read_latest(image_root)
        def belongs(record):
            return record.get("run_id") == self._capture_id(child)
        if pair and belongs(pair["record"]):
            return pair
        # After clean shutdown latest cache is gone; return the last retained pair of this run.
        records = []
        for entry in self.archives(run_id)["episodes"]:
            if entry["belongs_to_run"] and entry["last_control_step"] is not None:
                records.append(self.root/entry["relative_path"]/f"step_{entry['last_control_step']:08d}"/"frame.json")
        candidate = None
        for path in records:
            record = read_json(_contained(self.root, path))
            if record and belongs(record) and (candidate is None or (record["episode_id"], record["control_step"]) > (candidate[0]["episode_id"], candidate[0]["control_step"])):
                candidate = (record, path.parent)
        if candidate:
            record, folder = candidate
            try:
                return {"record": record, "rgb_bytes": {key:_contained(self.root, folder/name).read_bytes() for key,name in RGB_FIELDS.items()}}
            except FileNotFoundError:
                pass
        return None

    @staticmethod
    def _capture_id(child):
        return (child.get("manifest") or {}).get("runtime", {}).get("group2_capture", {}).get("output", "").replace("\\", "/").rsplit("/", 1)[-1]

    def archives(self, run_id):
        from interface_group2.group2_storage import _contained, run_archives
        child = next((c for c in self.get(run_id)["children"] if c["scene"] == "group1"), None)
        expected = self._capture_id(child) if child else None
        root = (self.root/"images/group1").resolve()
        result = []
        for folder, value in run_archives(self.root):
            result.append({k:value.get(k) for k in ("cadence_steps", "episode_id", "episode_key", "pairs", "last_control_step", "status")})
            result[-1].update(relative_path=folder.relative_to(self.root).as_posix(),
                              belongs_to_run=folder.parent == self._directory(run_id)/"group2_capture"
                              and value.get("run_id")==expected)
        # Historical shared archives remain readable; new writers never evict them.
        for path in root.glob("cadence_*/episode_*/episode.json"):
            try:
                value = read_json(_contained(root, path))
                if value:
                    result.append({k:value.get(k) for k in ("cadence_steps", "episode_id", "episode_key", "pairs", "last_control_step", "status")})
                    result[-1].update(bucket=path.parent.parent.name, episode_key=path.parent.name,
                                      relative_path=path.parent.relative_to(self.root).as_posix(),
                                      belongs_to_run=value.get("run_id")==expected)
            except FileNotFoundError:
                continue
        return {"episodes": result}
