"""Stage a release for the shared-asset custody: a copy in the group/deliverable/versions/version layout whose provenance paths cite the sealed record and the commit instead of private locations, with its reproduction record."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

PRIVATE_RE = re.compile(r"(/data/scratch2?/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+)")
TEXT_SUFFIXES = (".json", ".csv", ".md", ".usda", ".txt", ".yaml", ".yml", ".html")
REPRODUCE = "REPRODUCE.json"
REPRODUCE_SCHEMA = "jwst-asset-reproduce-v1"


def split_release(name: str) -> tuple[str, str]:
    """The deliverable and version a release name carries, jwst_inspect_scene_v1_3 giving jwst_inspect_scene and v1_3."""
    match = re.fullmatch(r"(?P<deliverable>[a-z0-9_]+?)_(?P<version>v\d+(?:_\d+)*)", name)
    if not match:
        raise ValueError(f"release name {name!r} does not end in a version such as _v1_3")
    return match["deliverable"], match["version"]


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def clone_pattern(package_dir: str) -> re.Pattern:
    """Any private checkout path up to and including the package directory, whichever clone an upstream stage ran from."""
    return re.compile(r"(?:/data/scratch2?|/home)/[A-Za-z0-9._-]+/(?:[^/\s\"'<>]+/)*?" + re.escape(package_dir) + "/")


def published_root_pattern(published_root: str, keep: list[str]) -> re.Pattern:
    """A package path under the published group root, which sealing writes in place of a clone path, except the kept subtrees such as the sealed records."""
    root = published_root.rstrip("/") + "/"
    excluded = "".join(f"(?!{re.escape(sub.strip('/') + '/')})" for sub in keep)
    return re.compile(re.escape(root) + excluded)


def rewrite_tree(root: Path, replacements: list[tuple[str, str]], *, max_bytes: int, patterns: list[tuple[re.Pattern, str]] = ()) -> list[dict[str, Any]]:
    """Apply the prefix replacements, longest first, then the patterns, to every text file under root; return one row per file changed."""
    ordered = sorted(replacements, key=lambda pair: -len(pair[0]))
    rows = []
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES):
        if path.stat().st_size > max_bytes:
            continue
        text = path.read_text(encoding="utf-8")
        updated = text
        counts = {}
        for old, new in ordered:
            if old in updated:
                counts[old] = updated.count(old)
                updated = updated.replace(old, new)
        for pattern, new in patterns:
            updated, hits = pattern.subn(new, updated)
            if hits:
                counts[pattern.pattern] = hits
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            rows.append({"path": path.relative_to(root).as_posix(), "replacements": sum(counts.values()), "prefixes": sorted(counts)})
    return rows


BINARY_USD_SUFFIXES = (".usdc", ".usd")


def private_mentions(root: Path, *, max_bytes: int) -> list[dict[str, str]]:
    """Every private path still written in a text file, or in a binary USD layer read as text through Sdf, under root."""
    from pxr import Sdf

    found = []
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES + BINARY_USD_SUFFIXES):
        if path.suffix.lower() in BINARY_USD_SUFFIXES:
            layer = Sdf.Layer.OpenAsAnonymous(str(path))
            if layer is None:
                raise RuntimeError(f"binary USD layer {path} did not open, so its paths cannot be checked")
            text = layer.ExportToString()
        elif path.stat().st_size > max_bytes:
            continue
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        for match in PRIVATE_RE.finditer(text):
            found.append({"path": path.relative_to(root).as_posix(), "mention": match.group(0)})
    return found


def refresh_manifest(root: Path, manifest_name: str) -> int:
    """Re-hash every row of the package manifest at its path under root after a rewrite; return the rows changed."""
    import pandas as pd

    manifest_path = Path(root) / manifest_name
    frame = pd.read_csv(manifest_path)
    changed = 0
    for index, row in frame.iterrows():
        target = Path(root) / str(row["path"])
        if not target.is_file():
            raise FileNotFoundError(f"manifest row {row['path']} has no file under {root}")
        digest = sha256_file(target)
        if digest != row["sha256"]:
            frame.at[index, "sha256"] = digest
            frame.at[index, "bytes"] = target.stat().st_size
            changed += 1
    frame.to_csv(manifest_path, index=False)
    return changed


def add_manifest_row(root: Path, manifest_name: str, relative: str, **fields: str) -> None:
    """List a file written after packaging in the package manifest, hashed at its path, with the provenance columns the gate requires."""
    import pandas as pd

    manifest_path = Path(root) / manifest_name
    frame = pd.read_csv(manifest_path)
    target = Path(root) / relative
    row = dict.fromkeys(frame.columns, "")
    row.update(fields)
    row.update({"path": relative, "bytes": target.stat().st_size, "sha256": sha256_file(target)})
    missing = [column for column in frame.columns if not str(row.get(column, "")).strip()]
    if missing:
        raise ValueError(f"manifest row for {relative} leaves {missing} blank")
    frame = pd.concat([frame[frame["path"] != relative], pd.DataFrame([row])], ignore_index=True)
    frame.to_csv(manifest_path, index=False)


def shared_dependencies(scene: Path, shared_prefix: str) -> list[Path]:
    """Every layer and asset the scene composes that resolves under the shared read-only tree."""
    from pxr import UsdUtils

    layers, assets, _ = UsdUtils.ComputeAllDependencies(str(scene))
    paths = {Path(layer.realPath) for layer in layers if layer.realPath} | {Path(asset) for asset in assets if asset}
    return sorted(path for path in paths if str(path).startswith(shared_prefix) and path.is_file())


def stage_version(package: Path, publish_root: Path, *, group: str, deliverable: str, version: str) -> Path:
    """Copy a package into publish_root/group/deliverable/versions/version, replacing an earlier staging of the same version."""
    destination = Path(publish_root) / group / deliverable / "versions" / version
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(package, destination)
    return destination


def write_reproduce(root: Path, *, repository: str, commit: str, entry_point: str, environment: str, run_record: str, inputs: list[Path], note: str = "") -> Path:
    """Write the reproduction record the custody gate reads, with every input pinned by sha256."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"commit must be the full 40-character sha, got {commit!r}")
    for key, value in (("entry_point", entry_point), ("environment", environment), ("run_record", run_record), ("repository", repository)):
        if PRIVATE_RE.search(value):
            raise ValueError(f"{key} names a private path: {value}")
    record = {
        "schema": REPRODUCE_SCHEMA,
        "repository": repository,
        "commit": commit,
        "entry_point": entry_point,
        "environment": environment,
        "run_record": run_record,
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in inputs],
        "note": note,
    }
    path = Path(root) / REPRODUCE
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path
