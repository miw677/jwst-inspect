"""Resolve pinned cross-team runtime copies and verify their complete declared file sets.

The deployment inventory is separate from existing vehicle/training contracts: moving identical assets
must not silently select a new teacher, model, or dynamics generation. No upstream fallback is allowed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


LOCK_PATH = Path(__file__).with_name("runtime_assets.json")
SCHEMA = "jwst-runtime-dependencies-v1"
COMPONENTS = frozenset(("group1", "solar", "group2"))
GROUP2_FACTORY_ALIASES = frozenset((
    "/data/groups/benchmark/source/src/generation",
    "/data/groups/benchmark/synthetic_data_factory",
))


def runtime_asset_path(name: str) -> Path:
    """Return a named snapshot path without requiring workstation files on a local UI/test host."""
    manifest, _ = _read_manifest()
    if name not in manifest["entries"]:
        raise ValueError(f"Unknown pinned runtime asset: {name}")
    return _contained_path(Path(manifest["root"]), manifest["entries"][name])


def runtime_asset_record(path: str | Path) -> dict:
    """Return provenance for one listed snapshot file, using its absolute or snapshot-relative path."""
    manifest, _ = _read_manifest()
    root, requested = Path(manifest["root"]), Path(path)
    try:
        relative = requested.relative_to(root).as_posix()
    except ValueError:
        relative = requested.as_posix()
    _contained_path(root, relative)
    record = next((entry for entry in manifest["files"] if entry["path"] == relative), None)
    if record is None:
        raise ValueError(f"Runtime asset is not in the pinned inventory: {path}")
    return dict(record)


def runtime_assets_metadata() -> dict:
    """Identify actual runtime storage separately from historical model/physics provenance."""
    manifest, digest = _read_manifest()
    return {"schema": manifest["schema"], "snapshot": manifest["snapshot"], "root": manifest["root"],
            "manifest_sha256": digest, "group1_baseline_sha256": manifest["group1_baseline_sha256"]}


def verify_runtime_assets(component: str, *, expected_sources: dict | None = None) -> None:
    """Reject missing, modified, escaped or incomplete copies before importing/composing a component.

An expected source map binds a relocation to every byte-pinned file in an older content contract.
Rewritten USD/config copies have their own actual hash as well as the original source hash.
"""
    if component not in COMPONENTS:
        raise ValueError(f"Unknown runtime asset component: {component}")
    manifest, _ = _read_manifest()
    records = [entry for entry in manifest["files"] if entry["component"] == component]
    if not records:
        raise ValueError(f"Runtime inventory is missing component {component}")
    if expected_sources is not None:
        sources = {entry["source"]: entry["source_sha256"] for entry in records}
        if len(sources) != len(records) or sources != expected_sources:
            raise ValueError(f"Runtime {component} inventory differs from its pinned source baseline")
    root = Path(manifest["root"])
    for entry in records:
        path = _contained_path(root, entry["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Runtime snapshot {manifest['snapshot']} is missing {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise RuntimeError(f"Runtime snapshot {manifest['snapshot']} changed: {path}; restore its pinned bytes")


def canonical_group2_factory_root(root: str | Path) -> str:
    """Migrate only known legacy defaults; explicit custom Factory directories keep their meaning."""
    value = str(root)
    if value.rstrip("/") in GROUP2_FACTORY_ALIASES:
        return runtime_asset_path("group2_factory").as_posix()
    return value


def _read_manifest() -> tuple[dict, str]:
    """Read deployment metadata lazily, validating paths before callers can import any snapshot code."""
    raw = LOCK_PATH.read_bytes()
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA
            or not isinstance(manifest.get("snapshot"), str) or not manifest["snapshot"]
            or not isinstance(manifest.get("root"), str) or not manifest["root"]
            or not isinstance(manifest.get("entries"), dict) or not manifest["entries"]
            or not isinstance(manifest.get("files"), list) or not manifest["files"]
            or not _is_digest(manifest.get("group1_baseline_sha256"))):
        raise ValueError("Invalid pinned runtime asset inventory")
    root = Path(manifest["root"])
    if not (root.is_absolute() or PurePosixPath(manifest["root"]).is_absolute()):
        raise ValueError("Runtime snapshot root must be absolute")
    for name, relative in manifest["entries"].items():
        if not isinstance(name, str) or not name:
            raise ValueError("Invalid runtime asset entry name")
        _validate_relative_path(relative)
    paths = set()
    for entry in manifest["files"]:
        if (not isinstance(entry, dict) or entry.get("component") not in COMPONENTS
                or not _is_digest(entry.get("sha256")) or not _is_digest(entry.get("source_sha256"))
                or not isinstance(entry.get("source"), str) or not entry["source"]):
            raise ValueError("Invalid pinned runtime file record")
        _validate_relative_path(entry.get("path"))
        if entry["path"] in paths:
            raise ValueError("Duplicate runtime asset inventory path")
        paths.add(entry["path"])
    for relative in manifest["entries"].values():
        if relative not in paths and not any(path.startswith(relative + "/") for path in paths):
            raise ValueError("Runtime asset entry has no pinned file inventory")
    return manifest, hashlib.sha256(raw).hexdigest()


def _contained_path(root: Path, relative: str) -> Path:
    """Reject lexical escapes and symlinks targeting anything outside this snapshot."""
    _validate_relative_path(relative)
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Runtime asset symlink escapes its snapshot root")
    return path


def _validate_relative_path(relative: str) -> None:
    """Require canonical portable inventory paths without performing repeated filesystem lookups."""
    if (not isinstance(relative, str) or not relative or "\\" in relative
            or PurePosixPath(relative).is_absolute() or PureWindowsPath(relative).drive
            or ".." in PurePosixPath(relative).parts or relative == "."
            or PurePosixPath(relative).as_posix() != relative):
        raise ValueError("Runtime asset path escapes its snapshot root")


def _is_digest(value) -> bool:
    """Accept only complete hexadecimal SHA-256 values in the committed inventory."""
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)
