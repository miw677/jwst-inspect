"""Resolve and verify the frozen Group 3 asset set without following upstream current pointers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from interface.runtime_assets import (
    published_asset_names, published_asset_path, runtime_asset_path, runtime_assets_metadata, verify_published_asset,
    verify_runtime_assets,
)


LOCK_PATH = Path(__file__).with_name("asset_lock.json")
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
BASELINE_ID = LOCK["baseline"]
LOCK_SHA256 = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
# The runtime snapshot entries a wrapper names as @locked:NAME@; any other locked name is a pinned published version.
SNAPSHOT_REFERENCES = ("jwst", "roman", "inspector", "starmap")


def asset_path(name: str) -> Path:
    """Resolve the self-contained deployment without changing the historical vehicle contract."""
    return runtime_asset_path(name)


def baseline_metadata() -> dict:
    """Identify the exact asset set in flight, teacher, dataset and model provenance."""
    return {"baseline": BASELINE_ID, "lock_sha256": LOCK_SHA256, "root": LOCK["root"]}


def verify_assets(lock=None) -> None:
    """Check every runtime layer/texture and frozen raw dependency before native scene composition."""
    if lock is None:
        if runtime_assets_metadata()["group1_baseline_sha256"] != LOCK_SHA256:
            raise ValueError("Runtime deployment differs from the pinned Group 1 asset baseline")
        sources = {entry["path"] if entry["external"] else (Path(LOCK["root"]) / entry["path"]).as_posix():
                   entry["sha256"] for entry in LOCK["files"]}
        verify_runtime_assets("group1", expected_sources=sources)
        return
    root = Path(lock["root"]).resolve()
    for entry in lock["files"]:
        path = Path(entry["path"]) if entry["external"] else root / entry["path"]
        path = path.resolve()
        if not entry["external"] and not path.is_relative_to(root):
            raise ValueError("Asset baseline entry escapes its root")
        if not path.is_file():
            raise FileNotFoundError(f"Asset baseline {lock['baseline']} is missing {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise RuntimeError(f"Asset baseline {lock['baseline']} changed: {path}; restore its pinned bytes")


def published_scene_assets(source_path) -> tuple[str, ...]:
    """We name the pinned published versions a wrapper composes directly through @locked:NAME@, in pin order.

    A path that is not a text wrapper on disk composes none; the mount has already opened the real one.
    A wrapper whose locked references are all snapshot entries never reads the published pins.
    """
    source = Path(source_path)
    if source.suffix != ".usda" or not source.is_file():
        return ()
    text = _without_snapshot_references(source.read_text(encoding="utf-8"))
    if "@locked:" not in text:
        return ()
    return tuple(name for name in published_asset_names() if f"@locked:{name}@" in text)


def _without_snapshot_references(text: str) -> str:
    """We drop the snapshot entries' locked references, leaving only names the published pins must resolve."""
    for name in SNAPSHOT_REFERENCES:
        text = text.replace(f"@locked:{name}@", "")
    return text


def bind_scene_assets(source_path):
    """Resolve authored locked references in memory, leaving source USD files and published assets untouched.

    Return all anonymous layers to keep them alive until the caller attaches the root to its stage.
    Custom scene fixtures without locked references retain their original asset resolution.
    A reference left after the snapshot names must be a pinned published version, verified before it binds.
    """
    from pxr import Sdf

    source = Path(source_path)
    text = source.read_text(encoding="utf-8") if source.suffix == ".usda" else ""
    if "@locked:" not in text:
        return str(source), []
    verify_assets()
    layers = []

    def bind(path):
        """Bind one wrapper and retain each referenced anonymous layer until stage attachment."""
        layer = Sdf.Layer.FindOrOpen(str(path))
        value = layer.ExportToString()
        for name in SNAPSHOT_REFERENCES:
            reference = f"@locked:{name}@"
            if reference in value:
                value = value.replace(reference, f"@{asset_path(name).as_posix()}@")
        if "@./inspector.usda@" in value:
            inspector = bind(path.with_name("inspector.usda"))
            value = value.replace("@./inspector.usda@", f"@{inspector.identifier}@")
        if "@./solar_system.usda@" in value:
            solar = bind(path.with_name("solar_system.usda"))
            value = value.replace("@./solar_system.usda@", f"@{solar.identifier}@")
        if "@locked:" in value:
            # Snapshot wrappers never reach this read; only a published version composed in place does.
            for name in published_asset_names():
                reference = f"@locked:{name}@"
                if reference in value:
                    verify_published_asset(name)
                    value = value.replace(reference, f"@{published_asset_path(name).as_posix()}@")
        if "@locked:" in value:
            raise ValueError(f"Unknown locked asset reference in {path}")
        result = Sdf.Layer.CreateAnonymous(path.name)
        if not result.ImportFromString(value):
            raise ValueError(f"Cannot bind asset baseline in {path}")
        layers.append(result)
        return result

    return bind(source).identifier, layers
