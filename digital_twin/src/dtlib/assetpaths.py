"""Resolve a shared-asset path written before the custody layout to the pinned version it names, from the mapping the custodian publishes."""

from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path


def assets_root() -> Path:
    return Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets"))


def legacy_mapping_path() -> Path:
    return Path(os.environ.get("DT_ASSET_LEGACY_PATHS", str(assets_root() / "LEGACY_PATHS.csv")))


@lru_cache(maxsize=4)
def _pairs(mapping: str, root: str) -> tuple[tuple[str, str], ...]:
    path = Path(mapping)
    if not path.is_file():
        return ()
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    pairs = {f"{root}/{row['old_path'].strip('/')}": row["new_path"].rstrip("/") for row in rows
             if row.get("kind") == "version" and row.get("old_path") and "/versions/" in row.get("new_path", "")}
    # the longest alias first, so a version whose name extends another's resolves to itself
    return tuple(sorted(pairs.items(), key=lambda item: -len(item[0])))


def resolve(path: str | Path) -> Path:
    """Return the path unchanged when it exists or names no legacy alias, else the same file inside the pinned version."""
    candidate = Path(path)
    if candidate.exists():
        return candidate
    text = str(candidate)
    for old, new in _pairs(str(legacy_mapping_path()), str(assets_root()).rstrip("/")):
        if text == old or text.startswith(old + "/"):
            return Path(new + text[len(old):])
    return candidate
