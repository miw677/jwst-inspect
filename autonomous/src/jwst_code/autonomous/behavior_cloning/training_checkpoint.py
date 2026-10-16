"""Commit complete numerical epochs and restore their identity, optimizer and random streams.

The JSON index is published last. It names immutable, hashed generations so an interrupted save
cannot replace the last usable epoch. These files are recovery state, not inference policies.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
import os
from pathlib import Path
import random
import signal
import sys
import uuid
import warnings
import threading
import time

import numpy as np
import torch

from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.behavior_cloning.workflow_checkpoint import file_hash
from autonomous.behavior_cloning.training_data import NORMALIZATION_METHOD


SCHEMA = "jwst-bc-training-state-v1"
INITIALIZATION_SCHEMA = "jwst-bc-training-initialization-v1"


class TrainingInterrupted(InterruptedError):
    """A requested stop reached an epoch boundary; the committed epoch can be resumed."""


def training_stop_requested(extra=None):
    """Read the shared cooperative stop request; signal handlers themselves need not perform file I/O."""
    from autonomous.behavior_cloning.workflow_checkpoint import stop_requested

    return stop_requested() or (extra is not None and extra())


@contextmanager
def training_signal_handlers():
    """Convert worker stop signals into a cooperative request, restoring the caller's handlers on return."""
    requested = False
    previous = {}

    def request_stop(signum, frame):
        """Set only process-local state; the normal training loop performs durable writes."""
        nonlocal requested
        requested = True

    try:
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
                if hasattr(signal, name):
                    number = getattr(signal, name)
                    previous[number] = signal.signal(number, request_stop)
        yield lambda: requested
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def training_identity(data, recipe, device, residency, normalization, parent):
    """Bind recovery to verified data, fixed splits, numerical settings and the code that consumes them."""
    files = ("p3_train.py", "training_checkpoint.py", "training_data.py", "bc_model.py", "p2_dataset.py")
    device = torch.device(device)
    return {
        "dataset": str(data.source), "dataset_manifest_sha256": data.manifest_sha256,
        "splits": data.split_report, "contract_hash": data.manifest["contract_hash"], "recipe": recipe,
        "continuation_parent": parent,
        "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in files},
        "runtime": {"torch": str(torch.__version__), "numpy": str(np.__version__),
                    "python": list(sys.version_info[:2]), "device_type": device.type,
                    "cuda": torch.version.cuda,
                    "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "gpu_capability": (list(torch.cuda.get_device_capability(device))
                                       if device.type == "cuda" else None)},
        "numerical": {"training_data_device": residency, "normalization": NORMALIZATION_METHOD,
                      "normalization_sha256": hashlib.sha256(b"".join(
                          value.detach().cpu().numpy().tobytes() for value in normalization)).hexdigest(),
                      "dtype": "float32", "matmul_precision": torch.get_float32_matmul_precision(),
                      "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                      "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                      "cudnn_deterministic": torch.backends.cudnn.deterministic,
                      "cudnn_benchmark": torch.backends.cudnn.benchmark,
                      "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                      "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                      "cpu_threads": torch.get_num_threads()},
    }


def training_initialization(directory, *, identity=None, parent=None, normalization=None):
    """Freeze initialization provenance before epoch zero; never infer it from an uncommitted generation."""
    path = Path(directory) / "checkpoints/initialization.json"
    if path.exists():
        saved = read_json(path)
        if not isinstance(saved, dict) or saved.get("schema") != INITIALIZATION_SCHEMA:
            raise ValueError("Invalid BC training initialization record")
        if identity is not None and saved["identity"] != identity:
            raise ValueError("BC training identity changed; use a new output and explicit continuation")
        return saved
    if identity is None:
        return None
    saved = {"schema": INITIALIZATION_SCHEMA, "identity": identity, "parent": parent,
             "normalization": [value.detach().cpu().tolist() for value in normalization]}
    atomic_json(path, saved, nonfinite="error", sort_keys=True)
    _sync_directory(path.parent)
    return saved


def require_initial_epoch_replay(directory, initialization):
    """Allow only an interrupted first epoch-zero publication; missing committed history remains an error."""
    output = Path(directory)
    generations = list((output / "checkpoints").glob("epoch_*.pt"))
    has_results = any((output / name).exists() for name in
                      ("policy.pt", "training_progress.json", "training_report.json"))
    if has_results or any(not path.name.startswith("epoch_000000_") for path in generations):
        raise ValueError("Existing training has no committed index; refusing to restart committed history")
    if generations and initialization is None:
        raise ValueError("Existing training has no committed index or initialization provenance")


def capture_random_state(generator):
    """Serialize Python, NumPy, Torch and the separate CPU sampling stream using safe tensor primitives."""
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), numpy_state[2], numpy_state[3], numpy_state[4]],
        "torch": torch.get_rng_state(), "sampler": generator.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_random_state(state, generator):
    """Restore only after constructing model, optimizer and data so setup cannot consume resumed randomness."""
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["sampler"])
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count changed; start a continuation instead of exact resume")
        torch.cuda.set_rng_state_all(state["cuda"])


def cpu_snapshot(value):
    """Detach a consistent CPU copy of model/optimizer state before the next update can mutate it."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(item) for item in value)
    return value


def atomic_torch_save(path, payload):
    """Sync one temporary tensor file before publishing it in the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def save_training_checkpoint(directory, payload, *, improved=False):
    """Commit latest/previous/best generations; a failed index update leaves previous pointers valid."""
    folder = Path(directory) / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    index = read_json(folder / "index.json", {})
    path = folder / f"epoch_{payload['epoch']:06d}_{uuid.uuid4().hex}.pt"
    atomic_torch_save(path, {**payload, "schema": SCHEMA})
    entry = {"file": path.name, "sha256": file_hash(path), "epoch": payload["epoch"], "saved_at": time.time()}
    previous = index.get("latest")
    if previous and not _generation_matches(folder, previous):
        previous = index.get("previous")
    best = index.get("best")
    if best and not _generation_matches(folder, best):
        best = None
    committed = {"schema": SCHEMA, "latest": entry, "previous": previous,
                 "best": entry if improved or (best is None and payload.get("best_model") is not None) else best}
    atomic_json(folder / "index.json", committed, nonfinite="error", sort_keys=True)
    _sync_directory(folder)
    retained = {item["file"] for item in committed.values() if isinstance(item, dict)}
    for old in folder.glob("epoch_*.pt"):
        if old.name not in retained:
            old.unlink(missing_ok=True)


def load_training_checkpoint(directory, identity=None, *, with_metadata=False):
    """Return the latest verified epoch, falling back once to its predecessor when the file is damaged."""
    folder = Path(directory) / "checkpoints"
    index = read_json(folder / "index.json")
    if not isinstance(index, dict) or index.get("schema") != SCHEMA:
        raise ValueError("Missing or incompatible BC training checkpoint index")
    failures = []
    for key in ("latest", "previous"):
        entry = index.get(key)
        if entry is None:
            continue
        if not isinstance(entry, dict) or Path(entry.get("file", "")).name != entry.get("file"):
            raise ValueError("Invalid checkpoint generation path")
        path = folder / entry["file"]
        try:
            if file_hash(path) != entry["sha256"]:
                raise ValueError("Checkpoint hash mismatch")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state.get("schema") != SCHEMA or state.get("epoch") != entry["epoch"]:
                raise ValueError("Checkpoint schema/epoch mismatch")
        except (OSError, ValueError, RuntimeError, EOFError) as exc:
            failures.append(str(exc))
            continue
        if identity is not None and state.get("identity") != identity:
            raise ValueError("BC training identity changed; use a new output and explicit continuation")
        if key == "previous":
            warnings.warn("Latest BC checkpoint damaged; resumed previous complete epoch", RuntimeWarning)
        if with_metadata:
            return state, {"selected": key, "saved_epoch": entry["epoch"],
                           "saved_at": entry.get("saved_at", path.stat().st_mtime)}
        return state
    raise ValueError("No valid BC training checkpoint: " + "; ".join(failures))


def inspect_training_recovery(directory, *, verify=False):
    """Describe retained recovery state; load/hash tensors only for an explicit selection or Resume.

    GPU topology and numerical runtime are verified again by the training worker. This CPU-side check
    verifies the saved generation, dataset manifest, source and any parent still needed for epoch zero.
    """
    directory = Path(directory)
    folder = directory / "checkpoints"
    initialization = training_initialization(directory)
    index = read_json(folder / "index.json")
    summary = {"saved_epoch": None, "saved_at": None, "best_epoch": None, "selected": None}
    if index is not None:
        if not isinstance(index, dict) or index.get("schema") != SCHEMA:
            raise ValueError("Missing or incompatible BC training checkpoint index")
        for key in ("latest", "previous"):
            entry = index.get(key)
            if not isinstance(entry, dict) or Path(entry.get("file", "")).name != entry.get("file"):
                if entry is None:
                    continue
                raise ValueError("Invalid checkpoint generation path")
            path = folder / entry["file"]
            if path.is_file():
                summary.update(selected=key, saved_epoch=entry["epoch"],
                               saved_at=entry.get("saved_at", path.stat().st_mtime))
                break
        if summary["selected"] is None:
            raise ValueError("No retained BC training checkpoint generation exists")
        summary["best_epoch"] = (index.get("best") or {}).get("epoch")
        if verify:
            state, selected = load_training_checkpoint(
                directory, initialization["identity"] if initialization is not None else None, with_metadata=True)
            summary.update(selected)
            summary["best_epoch"] = state.get("best_epoch")
            identity = state["identity"]
        else:
            identity = initialization["identity"] if initialization is not None else None
    else:
        require_initial_epoch_replay(directory, initialization)
        identity = initialization["identity"] if initialization is not None else None
        summary["selected"] = "initialization" if initialization is not None else None
        if initialization is not None:
            summary["saved_at"] = (folder / "initialization.json").stat().st_mtime
        if verify and initialization is not None and initialization.get("parent") is not None:
            from autonomous.behavior_cloning.p3_train import validate_continuation

            parent = initialization["parent"]
            recipe = identity["recipe"]
            current = validate_continuation(parent["path"], recipe["history_steps"],
                                            recipe["hidden_sizes"], identity["contract_hash"])
            if current != parent:
                raise ValueError("Continuation parent changed before the initial checkpoint committed")
    if verify and identity is not None:
        if file_hash(Path(identity["dataset"]) / "manifest.json") != identity["dataset_manifest_sha256"]:
            raise ValueError("BC training dataset changed since the saved initialization")
        for name, digest in identity["source_sha256"].items():
            if Path(name).name != name or file_hash(Path(__file__).with_name(name)) != digest:
                raise ValueError("BC training source changed since the saved initialization")
    return summary


def _generation_matches(folder, entry):
    """Do not retain a corrupted generation as the only fallback after recovery repaired the latest epoch."""
    if Path(entry.get("file", "")).name != entry.get("file"):
        return False
    try:
        return file_hash(folder / entry["file"]) == entry["sha256"]
    except OSError:
        return False


def _sync_directory(directory):
    """Persist directory entries on POSIX; Windows file syncing is handled before atomic replacement."""
    if os.name != "nt":
        descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
