"""Persist BC plans and committed case/stage results without importing Torch or Isaac.

Receipts are published last, after artifact hashes are durable. A receipt means an entire case or
stage completed; an interrupted simulator state is never presented as resumable physical state.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform

from autonomous.evaluation.artifact_io import atomic_json, read_json


def fingerprint(value):
    """Hash a JSON contract independently of dictionary insertion order."""
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path):
    """Hash large shards incrementally instead of holding another copy in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def case_identifier(position, case):
    """Name one case by its frozen plan position and complete scientific inputs, never a device slot."""
    return fingerprint({"position": position, "case": case})[:24]


@lru_cache(maxsize=1)
def source_fingerprint():
    """Pin the BC implementation, shared flight rules, native bridge and exported viewpoint tables of this worker."""
    package = Path(__file__).resolve().parents[2]
    return fingerprint({str(path.relative_to(package)).replace("\\", "/"): file_hash(path)
                        for path in source_files(package)})


def source_files(package):
    """The files source_fingerprint hashes under one package root, in a stable order.

    A regenerated viewpoint table therefore stops every resume; the plans and case identities of cases that fly
    its goals also carry its table_sha256 (scenario key viewpoint_table). learning_requests (the composed live
    flight configuration) and flight_control (the in-flight command gate) are pinned for the region checks.
    """
    package = Path(package)
    files = []
    for name in ("autonomous/behavior_cloning", "autonomous/environment", "autonomous/controllers",
                 "autonomous/evaluation", "interface/isaac", "interface/group1", "launchers"):
        files.extend((package / name).rglob("*.py"))
    files.extend((package / "interface/group1").glob("viewpoint_table_*.json"))
    files.extend(path for path in package.rglob("*lock*.json") if "output" not in path.relative_to(package).parts)
    files.extend(path for path in (package / "interface/runtime_assets.json", package / "interface/run_config.py",
        package / "interface/learning_requests.py", package / "interface/flight_control.py",
        package / "interface/group1/group1_scene/inspector_profile.json") if path.is_file())
    return sorted(set(files))


def scientific_options(options):
    """Exclude only execution controls; seeds, data, policies and backend remain frozen."""
    ignored = {"resume", "wall_minutes", "batch_environments", "checkpoint_every", "training_data_device",
               "gpu_slices", "wall_time_override", "workers", "training_workers", "stop_requested",
               "_teacher_cache"}
    return {key: value for key, value in options.items() if key not in ignored}


@lru_cache(maxsize=1)
def runtime_identity():
    """Pin discoverable numerical/runtime versions without importing GPU libraries in the coordinator."""
    versions = {}
    for name in ("torch", "numpy", "optuna", "isaacsim", "isaaclab", "warp-lang"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "packages": versions}


def stop_requested():
    """Read cooperative cancellation outside signal handlers and notify spawned workers via a file."""
    filename = os.environ.get("JWST_BC_STOP_FILE")
    requested = os.environ.get("JWST_BC_STOP_REQUESTED") == "1"
    if requested and filename and not Path(filename).exists():
        atomic_json(Path(filename), {"stop_requested": True})
    return requested or bool(filename and Path(filename).exists())


def raise_if_stopping():
    """Stop at a committed stage/round boundary; checkpoints remain available for explicit resume."""
    if stop_requested():
        raise InterruptedError("BC stop requested; completed work is checkpointed")


def artifact_hashes(paths):
    """Record exact files under supplied outputs; never hash a receipt's own checkpoint directory."""
    hashes = {}
    for raw in paths:
        path = Path(raw).resolve(strict=True)
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for file in files:
            if file.is_file() and "checkpoints" not in file.relative_to(path).parts:
                hashes[str(file)] = file_hash(file)
    return hashes


def verify_hashes(hashes):
    """Reject missing or edited committed artifacts instead of trusting a stale completion flag."""
    for filename, digest in hashes.items():
        path = Path(filename)
        if not path.is_file() or file_hash(path) != digest:
            raise ValueError(f"Committed BC artifact changed or is missing: {path}")


@contextmanager
def run_lock(folder, name="workflow.lock"):
    """Hold an OS lock for one workflow writer; process death releases it without stale-lock recovery."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if Path(name).name != name:
        raise ValueError("BC lock name must be a filename")
    with (folder / name).open("a+b") as stream:
        if (folder / name).stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another worker owns this BC workflow") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class StageCheckpoint:
    """Own an immutable stage contract and atomic named commits for its ordered operations."""

    def __init__(self, folder, identity, *, resume=False, name="stage"):
        """Freeze a new stage contract or verify that explicit recovery targets the identical plan."""
        self.folder = Path(folder)
        self.directory = self.folder / "checkpoints" / name
        self.directory.mkdir(parents=True, exist_ok=True)
        contract = {"schema": "jwst-bc-workflow-checkpoint-v1", "identity": deepcopy(identity),
                    "source": source_fingerprint(), "runtime": runtime_identity()}
        self.fingerprint = fingerprint(contract)
        plan = {**contract, "fingerprint": self.fingerprint}
        existing = read_json(self.directory / "plan.json")
        if existing is not None:
            if not resume:
                raise FileExistsError("BC output already has a plan; select explicit resume or a new output")
            if existing != plan:
                raise ValueError("BC checkpoint source, input or scientific configuration changed")
        else:
            atomic_json(self.directory / "plan.json", plan, nonfinite="error")

    @classmethod
    def open_saved(cls, plan_path):
        """Inspect an existing plan without creating it or comparing a CPU API's runtime to its GPU worker.

        Source and stored contract integrity are checked here; the worker additionally checks its numerical
        runtime when it constructs the normal checkpoint. Receipt verification stays in ``load``.
        """
        path = Path(plan_path)
        saved = read_json(path)
        if not isinstance(saved, dict) or saved.get("schema") != "jwst-bc-workflow-checkpoint-v1":
            raise ValueError("Missing or incompatible BC workflow checkpoint plan")
        contract = {key: value for key, value in saved.items() if key != "fingerprint"}
        if saved.get("fingerprint") != fingerprint(contract):
            raise ValueError("BC checkpoint plan fingerprint changed")
        if saved.get("source") != source_fingerprint():
            raise ValueError("Workflow source changed; restore compatible code or start a new experiment")
        checkpoint = cls.__new__(cls)
        checkpoint.folder = path.parent.parent.parent
        checkpoint.directory = path.parent
        checkpoint.fingerprint = saved["fingerprint"]
        return checkpoint

    def load(self, name):
        """Read a verified commit, or return None if publication never completed."""
        self._validate_name(name)
        receipt = read_json(self.directory / f"{name}.json")
        if receipt is None:
            return None
        if receipt.get("fingerprint") != self.fingerprint:
            raise ValueError("BC commit belongs to another stage plan")
        verify_hashes(receipt["artifacts"])
        return deepcopy(receipt["result"])

    def commit(self, name, result, *, artifact_paths=()):
        """Publish a result after all referenced output files exist and can be hashed."""
        self._validate_name(name)
        receipt = {"fingerprint": self.fingerprint, "result": deepcopy(result),
                   "artifacts": artifact_hashes(artifact_paths)}
        atomic_json(self.directory / f"{name}.json", receipt)

    @staticmethod
    def _validate_name(name):
        """Keep named receipt paths inside their stage checkpoint directory."""
        allowed = "abcdefghijklmnopqrstuvwxyz0123456789_-"
        if not isinstance(name, str) or not name or any(character not in allowed for character in name):
            raise ValueError("Checkpoint names must be simple lowercase identifiers")


class CaseCheckpoint:
    """Track stable planned cases, independently of GPU slots, chunk sizes or worker completion order."""

    def __init__(self, output, identity, *, resume=False):
        """Bind the original case order to stable IDs and the common stage commit protocol."""
        self.cases = deepcopy(identity["cases"])
        self.store = StageCheckpoint(output, identity, resume=resume, name="cases")
        self.ids = [case_identifier(index, case) for index, case in enumerate(self.cases)]

    def pending(self):
        """Return unfinished original positions, preserving deterministic aggregate ordering."""
        return [index for index in range(len(self.cases)) if self.load(index) is None]

    def load(self, index):
        """Verify the committed result for one original case position."""
        return self.store.load("case_" + self.ids[index])

    def commit(self, index, result, *, artifact_paths=()):
        """Publish one completed case under its stable identity after hashing its artifacts."""
        self.store.commit("case_" + self.ids[index], result, artifact_paths=artifact_paths)

    def attempt_directory(self, index):
        """Allocate a fresh attempt; keep crash leftovers separate from committed scientific results."""
        parent = self.store.folder / ("case_" + self.ids[index])
        parent.mkdir(parents=True, exist_ok=True)
        number = 1
        while True:
            path = parent / f"attempt_{number:04d}"
            try:
                path.mkdir()
                return path
            except FileExistsError:
                number += 1
