"""Resolve pinned cross-team runtime copies and verify their complete declared file sets.

The deployment inventory is separate from existing vehicle/training contracts: moving identical assets
must not silently select a new teacher, model, or dynamics generation. No upstream fallback is allowed.

A second, separate document (``published_assets.json``) pins published versions that a wrapper composes
straight from their own version folder, by version path and the sha256 of that version's publication
manifest. Keeping it apart leaves this inventory, its digest and every composition built on it unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
from pathlib import Path, PurePosixPath, PureWindowsPath


LOCK_PATH = Path(__file__).with_name("runtime_assets.json")
SCHEMA = "jwst-runtime-dependencies-v1"
COMPONENTS = frozenset(("group1", "solar", "group2"))
GROUP2_FACTORY_ALIASES = frozenset((
    "/data/groups/benchmark/source/src/generation",
    "/data/groups/benchmark/synthetic_data_factory",
))
PUBLISHED_PATH = Path(__file__).with_name("published_assets.json")
PUBLISHED_SCHEMA = "jwst-published-assets-v1"
PUBLICATION_MANIFEST = "PUBLICATION_MANIFEST.csv"
PUBLICATION_RECORD = "PUBLICATION.json"
# The workstation asset layout: <assets_root>/<group>/<deliverable>/versions/<version id>; current/ and candidates/ never qualify.
VERSIONS_FOLDER = "versions"
VERSION_DEPTH = 4
PUBLISHED_ENTRY_KEYS = ("version", "root", "closure", "manifest_sha256", "publication_sha256")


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


def published_asset_names() -> tuple[str, ...]:
    """We list the published versions a wrapper may compose as @locked:NAME@ beside the snapshot entries."""
    document, _ = _read_published()
    return tuple(document["entries"])


def published_asset_path(name: str) -> Path:
    """We return a pinned published version's root layer at its own version path, reading no workstation file."""
    entry = _published_entry(name)
    return Path(entry["version"]) / entry["root"]


def published_assets_metadata(names=None) -> dict:
    """We identify pinned published versions by version path and manifest digest for flight and table provenance."""
    document, digest = _read_published()
    selected = tuple(document["entries"]) if names is None else tuple(names)
    entries = {}
    for name in selected:
        entry = _published_entry(name)
        entries[name] = {"path": published_asset_path(name).as_posix(), "version": entry["version"],
                         "manifest_sha256": entry["manifest_sha256"],
                         "publication_sha256": entry["publication_sha256"]}
    return {"schema": document["schema"], "pins_sha256": digest, "entries": entries}


def verify_published_asset(name: str) -> dict:
    """We refuse a pinned version read through a pointer, a candidate, a moved folder or any changed byte it composes.

    The version folder and root must be their own real paths, the publication manifest and record must hash to
    their pins, the record must name this deliverable, version and manifest and not be a candidate, every manifest
    row of the declared closure must match on disk, and every outside input the record lists must lie under an
    allowed input root and match its recorded sha256.
    """
    started = time.monotonic()
    document, _ = _read_published()
    entry = _published_entry(name)
    version = Path(entry["version"])
    for path in (version, version / entry["root"]):
        real = os.path.realpath(path)
        if real != path.as_posix():
            raise ValueError(f"Published asset {name} must be read at its own version path: {path} resolves to {real}")
    manifest_raw = _published_bytes(version / PUBLICATION_MANIFEST, name)
    manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()
    if manifest_sha256 != entry["manifest_sha256"]:
        raise RuntimeError(f"Published asset {name}: {version / PUBLICATION_MANIFEST} sha256 detected {manifest_sha256}, "
                           f"pinned {entry['manifest_sha256']} in {PUBLISHED_PATH.name}")
    record_raw = _published_bytes(version / PUBLICATION_RECORD, name)
    record_sha256 = hashlib.sha256(record_raw).hexdigest()
    if record_sha256 != entry["publication_sha256"]:
        raise RuntimeError(f"Published asset {name}: {version / PUBLICATION_RECORD} sha256 detected {record_sha256}, "
                           f"pinned {entry['publication_sha256']} in {PUBLISHED_PATH.name}")
    record = json.loads(record_raw)
    group, deliverable = PurePosixPath(entry["version"]).relative_to(document["assets_root"]).parts[:2]
    expected = {"group": group, "deliverable": deliverable, "version": version.name, "candidate": False,
                "manifest_sha256": entry["manifest_sha256"]}
    detected = {key: record.get(key) for key in expected}
    if detected != expected:
        raise ValueError(f"Published asset {name}: {version / PUBLICATION_RECORD} records {detected}, expected {expected}")
    rows = {}
    for row in csv.DictReader(io.StringIO(manifest_raw.decode("utf-8"))):
        rows[row["path"]] = (int(row["bytes"]), row["sha256"])
    closure = sorted(path for path in rows if _in_closure(path, entry["closure"]))
    if entry["root"] not in closure:
        raise ValueError(f"Published asset {name}: root {entry['root']} is not a row of {version / PUBLICATION_MANIFEST}")
    closure_bytes = 0
    for relative in closure:
        _validate_relative_path(relative)
        expected_bytes, expected_sha256 = rows[relative]
        data = _published_bytes(version / relative, name)
        if len(data) != expected_bytes or hashlib.sha256(data).hexdigest() != expected_sha256:
            raise RuntimeError(f"Published asset {name} changed: {version / relative} has {len(data)} bytes, sha256 "
                               f"{hashlib.sha256(data).hexdigest()}; the manifest lists {expected_bytes} bytes, {expected_sha256}")
        closure_bytes += len(data)
    inputs = (record.get("reproduce") or {}).get("inputs")
    if not isinstance(inputs, list):
        raise ValueError(f"Published asset {name}: {version / PUBLICATION_RECORD} lists no reproduce.inputs")
    input_bytes = 0
    for item in inputs:
        path = PurePosixPath(str(item.get("path", "")))
        if not path.is_absolute() or not any(path.is_relative_to(root) for root in document["input_roots"]):
            raise ValueError(f"Published asset {name}: input {path} lies outside the allowed input roots {document['input_roots']}")
        if os.path.realpath(path) != path.as_posix():
            raise ValueError(f"Published asset {name}: input {path} resolves to {os.path.realpath(path)}")
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != item.get("sha256"):
            raise RuntimeError(f"Published asset {name}: input {path} sha256 detected {digest}, recorded {item.get('sha256')}")
        input_bytes += Path(path).stat().st_size
    result = {"name": name, "version": version.as_posix(), "manifest_sha256": manifest_sha256,
              "closure_files": len(closure), "closure_bytes": closure_bytes, "inputs": len(inputs),
              "input_bytes": input_bytes}
    print(f"verify_published_asset name={name} version={version} manifest_sha256={manifest_sha256[:16]} "
          f"closure_files={len(closure)} closure_bytes={closure_bytes} inputs={len(inputs)} input_bytes={input_bytes} "
          f"elapsed_s={time.monotonic() - started:.3f}", flush=True)
    return result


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


def _read_published() -> tuple[dict, str]:
    """We read the published-version pins and refuse any path that is not a version folder under the assets root."""
    raw = PUBLISHED_PATH.read_bytes()
    document = json.loads(raw)
    if (not isinstance(document, dict) or document.get("schema") != PUBLISHED_SCHEMA
            or not _is_absolute_posix(document.get("assets_root"))
            or not isinstance(document.get("input_roots"), list) or not document["input_roots"]
            or not all(_is_absolute_posix(root) for root in document["input_roots"])
            or not isinstance(document.get("entries"), dict) or not document["entries"]):
        raise ValueError(f"Invalid published asset pins in {PUBLISHED_PATH}")
    snapshot_names = set(_read_manifest()[0]["entries"])
    for name, entry in document["entries"].items():
        if not isinstance(name, str) or not name or name in snapshot_names:
            raise ValueError(f"Published asset name {name!r} is empty or already a runtime snapshot entry")
        if (not isinstance(entry, dict) or set(entry) != set(PUBLISHED_ENTRY_KEYS)
                or not _is_digest(entry["manifest_sha256"]) or not _is_digest(entry["publication_sha256"])
                or not isinstance(entry["closure"], list) or not entry["closure"]):
            raise ValueError(f"Invalid published asset pin {name}; expected keys {PUBLISHED_ENTRY_KEYS}")
        if not _is_absolute_posix(entry["version"]):
            raise ValueError(f"Published asset {name} version {entry['version']!r} must be an absolute normalized path")
        version = PurePosixPath(entry["version"])
        parts = version.relative_to(document["assets_root"]).parts if version.is_relative_to(document["assets_root"]) else ()
        if len(parts) != VERSION_DEPTH or parts[2] != VERSIONS_FOLDER:
            raise ValueError(f"Published asset {name} must name <assets_root>/<group>/<deliverable>/{VERSIONS_FOLDER}/<id> "
                             f"under {document['assets_root']}; detected {entry['version']}")
        for item in entry["closure"]:
            _validate_relative_path(item[:-1] if isinstance(item, str) and item.endswith("/") else item)
        _validate_relative_path(entry["root"])
        if not _in_closure(entry["root"], entry["closure"]):
            raise ValueError(f"Published asset {name} root {entry['root']} lies outside its declared closure {entry['closure']}")
    return document, hashlib.sha256(raw).hexdigest()


def _published_entry(name: str) -> dict:
    """We return one published pin or refuse an unknown name with the pinned names."""
    document, _ = _read_published()
    if name not in document["entries"]:
        raise ValueError(f"Unknown pinned published asset: {name}; pinned {sorted(document['entries'])}")
    return document["entries"][name]


def _published_bytes(path: Path, name: str) -> bytes:
    """We read one file of a published version, naming the asset when it is missing."""
    if not path.is_file():
        raise FileNotFoundError(f"Published asset {name} is missing {path}")
    return path.read_bytes()


def _in_closure(relative: str, closure: list) -> bool:
    """We say whether a version-relative path is a declared closure file or lies under a declared closure folder."""
    return any(relative == item or (item.endswith("/") and relative.startswith(item)) for item in closure)


def _is_absolute_posix(value) -> bool:
    """We accept only absolute, normalized POSIX paths without parent steps."""
    return (isinstance(value, str) and value.startswith("/") and ".." not in PurePosixPath(value).parts
            and PurePosixPath(value).as_posix() == value)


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
