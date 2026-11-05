"""Source-bound native readiness and heartbeat checks without process termination."""

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .common import sha256
from .layout import SUBTREES, subtree_roots

SOURCE_SUFFIXES = (".py", ".json", ".toml", ".yaml", ".yml", ".mdl", ".c", ".h", ".txt", ".sh", ".desktop")


def source_identity(source_root):
    """Digest every owned subtree under a package or snapshot root, keyed by package-relative path."""
    rows = {}
    for relative in SUBTREES.values():
        root = Path(source_root) / relative
        for path in sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in SOURCE_SUFFIXES:
                rows[relative + "/" + str(path.relative_to(root))] = sha256(path)
    return {"sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), "files": rows}


def snapshot_source(source_root, destination):
    """Freeze the owned subtrees into destination, mirroring the package layout so relative resolution is unchanged."""
    destination = Path(destination)
    before = source_identity(source_root)
    destination.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    for name, path in subtree_roots(source_root).items():
        shutil.copytree(path, destination / SUBTREES[name], ignore=ignore)
    copied = source_identity(destination)
    if copied != before or source_identity(source_root) != before:
        raise RuntimeError("source changed while preparing the native session snapshot")
    return destination, copied


COMPILED_KERNELS = ("src/observatory/encounter_kernel.py",)


def seed_compiled_kernels(sources_root, destination, modules=COMPILED_KERNELS):
    """Carry numba's on-disk compilations of unchanged kernel modules from the newest earlier session snapshot into this one. Each snapshot is a fresh directory, so a cache written beside the previous copy was never found and the first encounter interval compiled the kernel again (7 to 8 s before the first state on every session). Numba validates an entry against its source file's modification time and size, which the snapshot copy keeps; a module whose bytes or stamp differ takes no seed and compiles as before."""
    destination, sources_root = Path(destination), Path(sources_root)
    if not sources_root.is_dir():
        return []
    earlier = sorted((path for path in sources_root.iterdir() if path.is_dir() and path.resolve() != destination.resolve()), key=lambda path: path.stat().st_mtime, reverse=True)
    seeded = []
    for module in modules:
        target = destination / module
        if not target.is_file():
            continue
        stamp = target.stat()
        for candidate in earlier:
            source = candidate / module
            if not source.is_file() or source.stat().st_mtime != stamp.st_mtime or source.stat().st_size != stamp.st_size or sha256(source) != sha256(target):
                continue
            entries = sorted(source.parent.joinpath("__pycache__").glob(target.stem + ".*.nb[ic]"))
            if not entries:
                continue
            cache = target.parent / "__pycache__"
            cache.mkdir(exist_ok=True)
            for entry in entries:
                shutil.copy2(entry, cache / entry.name)
            seeded.append({"module": module, "from": str(candidate), "files": len(entries)})
            break
    return seeded


def startup_readiness_reason(first_frame, action, source):
    """The first-frame guard as a pure rule: nothing runs before the first rendered frame except inspect and the script editor, and the startup composition itself, which is the readiness path that produces that frame."""
    if not first_frame and source != "startup" and action not in ("inspect", "script_editor"):
        return "wait for the requested startup epoch and first rendered frame"
    return None


def heartbeat_health(payload, session, max_age_s, now=None):
    if not payload:
        return {"healthy": False, "reason": "no runtime heartbeat received"}
    state = payload.get("state", {})
    if state.get("session") != session:
        return {"healthy": False, "reason": "heartbeat belongs to another session"}
    stamp = datetime.fromisoformat(payload["utc"])
    age = ((now or datetime.now(UTC)) - stamp).total_seconds()
    if not state.get("runtime_health", {}).get("update_active", False):
        return {"healthy": False, "reason": "runtime update halted", "age_s": age}
    if age < 0 or age > max_age_s:
        return {"healthy": False, "reason": "runtime heartbeat is stale", "age_s": age}
    return {"healthy": True, "age_s": age}


def validate_operating_point(verdict, identity=None, device=None, shards=None, cpus=None, resolution=None, *, workload=None):
    from .performance import validate_profile

    if workload is None:
        raise ValueError("performance validation requires the complete runtime workload identity; legacy partial identities are not accepted")
    return validate_profile(verdict, workload)
