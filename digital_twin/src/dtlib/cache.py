"""Identity-keyed cache for expensive stages: a hit is validated file by file and reported with its age, never assumed."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dtlib.run import sha256_file

KEY_PREFIX_CHARS = 16


def argv_identity(argv) -> str:
    """Return the argv as a key string with every path token reduced to its basename, because input content is hashed separately and an output path must not change the key."""
    return " ".join(str(token).rsplit("/", 1)[-1] if "/" in str(token) else str(token) for token in argv)


def cache_key(*, inputs: Iterable[Path] = (), knobs: Mapping[str, Any] | None = None, image: str = "", code: Iterable[Path] = (), extra: Mapping[str, Any] | None = None) -> str:
    """Return the sha256 of everything that changes the result: input files by content, knobs by value, image identity, code by content."""
    payload = {
        "inputs": sorted(({"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in inputs), key=lambda row: (row["sha256"], row["bytes"])),
        "knobs": {str(k): str(v) for k, v in sorted((knobs or {}).items())},
        "image": image,
        "code": sorted(({"sha256": sha256_file(p)} for p in code), key=lambda row: row["sha256"]),
        "extra": {str(k): str(v) for k, v in sorted((extra or {}).items())},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class Entry:
    """One completed cache entry with the artifacts it holds."""

    key: str
    root: Path
    created_utc: str
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def age_s(self) -> float:
        created = dt.datetime.fromisoformat(self.created_utc)
        return max(0.0, (dt.datetime.now(dt.UTC) - created).total_seconds())

    def path(self, name: str) -> Path:
        return self.root / name


class Cache:
    """A directory of validated entries keyed by identity."""

    def __init__(self, root: Path, *, enabled: bool = True, refresh: bool = False, link: bool = False) -> None:
        self.root = root
        self.enabled = enabled
        self.refresh = refresh
        # a linked hit shares the entry's inodes, so a run directory costs no second copy of the artifacts
        self.link = link
        if enabled:
            root.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, key: str) -> Path:
        return self.root / key[:KEY_PREFIX_CHARS]

    def lookup(self, key: str) -> Entry | None:
        """Return a validated entry for this key, or None after printing why."""
        short = key[:KEY_PREFIX_CHARS]
        if not self.enabled:
            print(f"[CACHE miss] key={short} reason=disabled", flush=True)
            return None
        if self.refresh:
            print(f"[CACHE miss] key={short} reason=refresh_requested", flush=True)
            return None
        entry_dir = self._entry_dir(key)
        meta_path = entry_dir / "meta.json"
        if not meta_path.is_file():
            print(f"[CACHE miss] key={short} reason=absent path={entry_dir}", flush=True)
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[CACHE invalid] key={short} reason=unreadable_meta:{type(exc).__name__} path={entry_dir}", flush=True)
            return None
        if meta.get("key") != key:
            print(f"[CACHE invalid] key={short} reason=key_mismatch path={entry_dir}", flush=True)
            return None
        for record in meta.get("artifacts", []):
            artifact = entry_dir / record["name"]
            if not artifact.is_file() or artifact.stat().st_size != record["bytes"] or sha256_file(artifact) != record["sha256"]:
                print(f"[CACHE invalid] key={short} reason=artifact_changed name={record['name']} path={entry_dir}", flush=True)
                return None
        entry = Entry(key=key, root=entry_dir, created_utc=meta["created_utc"], artifacts=meta.get("artifacts", []), meta=meta)
        print(f"[CACHE hit] key={short} path={entry_dir} age_h={entry.age_s / 3600:.2f} artifacts={len(entry.artifacts)} saved_s={meta.get('elapsed_s', 'unknown')}", flush=True)
        return entry

    def store(self, key: str, artifacts: Iterable[Path], *, meta: Mapping[str, Any] | None = None, elapsed_s: float | None = None) -> Entry:
        """Copy finished artifacts into a new entry atomically (temporary directory, then replace)."""
        if not self.enabled:
            raise RuntimeError("cache is disabled; nothing to store")
        entry_dir = self._entry_dir(key)
        temporary = self.root / f"{key[:KEY_PREFIX_CHARS]}.tmp_{os.getpid()}"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        records = []
        for source in artifacts:
            destination = temporary / source.name
            shutil.copy2(source, destination)
            records.append({"name": source.name, "bytes": destination.stat().st_size, "sha256": sha256_file(destination)})
        payload = {"key": key, "created_utc": dt.datetime.now(dt.UTC).isoformat(), "elapsed_s": elapsed_s, "artifacts": records, **dict(meta or {})}
        (temporary / "meta.json").write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        if entry_dir.exists():
            shutil.rmtree(entry_dir)
        temporary.replace(entry_dir)
        print(f"[CACHE store] key={key[:KEY_PREFIX_CHARS]} path={entry_dir} artifacts={len(records)}", flush=True)
        return Entry(key=key, root=entry_dir, created_utc=payload["created_utc"], artifacts=records, meta=payload)

    @staticmethod
    def materialise(entry: Entry, destination: Path, *, link: bool = False) -> list[Path]:
        """Copy, or hard-link when asked, a hit's artifacts into a run directory so the run stays self-contained, and return them."""
        destination.mkdir(parents=True, exist_ok=True)
        copied = []
        for record in entry.artifacts:
            source, target = entry.root / record["name"], destination / record["name"]
            if link:
                if target.exists():
                    target.unlink()
                try:
                    os.link(source, target)
                except OSError as exc:
                    print(f"[CACHE link] name={record['name']} reason={type(exc).__name__}:{exc} action=copy", flush=True)
                    shutil.copy2(source, target)
            else:
                shutil.copy2(source, target)
            copied.append(target)
        return copied


def timed(started: float) -> float:
    """Elapsed seconds since a perf_counter start, for store() bookkeeping."""
    return time.perf_counter() - started
