"""Bounded live RGB cache and independent rolling episode archives.

One writer owns a cache root. Readers use read_latest() to copy a complete
pair into memory; image paths in historical logs are never permanent leases.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import time
import uuid

from interface_group2.group2_export_dataset import (
    append_flight_row, flight_data_row, initialize_flight_csv,
)

SCHEMA = "group3-image-storage-v1"
RUN_MARKER = {"schema": SCHEMA, "layout": "run-episodes-v1"}
SAVE_INTERVALS = {0: None, 1: 1, 2: 10, 3: 100}
RGB_FIELDS = {"realtime_rgb": "rgb_rt.png", "pathtraced_rgb": "rgb_pt.png"}


def _write_json(path: Path, value):
    temporary = path.with_name(path.name + ".tmp")
    if temporary.is_symlink() or (temporary.exists() and _linked(temporary)):
        raise ValueError(f"Refusing linked JSON temporary file: {temporary}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _linked(path: Path) -> bool:
    return path.is_symlink() or bool(
        getattr(path.lstat(), "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _contained(root: Path, path: Path) -> Path:
    """Reject links/junctions and escaping paths before reads or removal."""
    path = path.absolute()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"Path is outside the image cache: {path}")
    for part in (path, *path.parents):
        if part == root:
            break
        if part.exists() or part.is_symlink():
            if _linked(part):
                raise ValueError(f"Image cache must not contain links: {part}")
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Resolved path escapes image cache: {path}")
    return path


def read_latest(root) -> dict | None:
    """Return metadata plus both PNG byte strings, or None during turnover.

    Reading both paths from one immutable record prevents mixing RT/PT steps.
    The returned bytes remain usable after the cache files are recycled.
    """
    root = Path(root).expanduser().resolve()
    for _ in range(3):
        try:
            record = json.loads(_contained(root, root / "latest.json").read_text(encoding="utf-8"))
            if record is None:
                return None
            images = {key: _contained(root, Path(record[key])).read_bytes() for key in RGB_FIELDS}
            return {"record": record, "rgb_bytes": images}
        except FileNotFoundError:
            continue
    return None


def _writer_lock(path: Path):
    lock = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock.close()
        raise RuntimeError("Image cache already has a writer; use another retention root for a concurrent capture run") from exc
    return lock


def run_archives(retention_root):
    """Read registered per-run archives; legacy and unrelated folders stay untouched."""
    root = Path(retention_root).expanduser().resolve()
    records = []
    for marker in root.glob("*/group2_capture/.group2-storage.json"):
        try:
            if json.loads(_contained(root, marker).read_text(encoding="utf-8")) != RUN_MARKER:
                continue
            for path in marker.parent.glob("episode_*/episode.json"):
                value = json.loads(_contained(root, path).read_text(encoding="utf-8"))
                if (value.get("schema") != SCHEMA or value.get("episode_key") != path.parent.name
                        or type(value.get("sequence")) is not int
                        or value.get("retention_key") not in {"cadence_1", "cadence_10", "cadence_50", "cadence_100", "mode_1", "mode_2", "mode_3"}):
                    raise ValueError(f"Unrecognized episode archive: {path.parent}")
                records.append((path.parent, value))
        except FileNotFoundError:
            # Readers may race an episode eviction.
            continue
    return sorted(records, key=lambda entry: entry[1]["sequence"])


class Group2Storage:
    """Modes 1/2/3 each keep their own last N episodes, including the active one."""

    def __init__(self, root, *, save_mode=0, keep_episodes=3, cadence_steps=None, archive_enabled=True,
                 retention_root=None):
        if save_mode not in SAVE_INTERVALS:
            raise ValueError("save_mode must be 0, 1, 2 or 3")
        if keep_episodes not in (1, 2, 3, 4, 5):
            raise ValueError("keep_episodes must be between 1 and 5")
        if cadence_steps is not None and cadence_steps not in (1, 10, 50, 100):
            raise ValueError("cadence_steps must be 1, 10, 50 or 100")
        self.cadence_steps = cadence_steps
        self.archive_enabled = bool(archive_enabled)
        self.retention_root = Path(retention_root).expanduser().resolve() if retention_root else None
        candidate = Path(root).expanduser().absolute()
        if self.retention_root:
            if candidate.parent.parent != self.retention_root or candidate.name != "group2_capture":
                raise ValueError("Run image root must be <retention-root>/<run-id>/group2_capture")
            _contained(self.retention_root, candidate)
        self.root = candidate.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.save_mode, self.keep_episodes = save_mode, keep_episodes
        self.episode = None
        self.last_step = -1
        self._lock = None
        self._retention_lock = None
        lock = _writer_lock(_contained(self.root, self.root / ".writer.lock"))
        self._lock = lock  # OS releases the lock even if the process dies.
        try:
            if self.retention_root:
                # One archive writer per launch category protects active episodes across runs.
                self._retention_lock = _writer_lock(_contained(
                    self.retention_root, self.retention_root / ".group2-retention.lock"))
            marker = _contained(self.root, self.root / ".group2-storage.json")
            expected = RUN_MARKER if self.retention_root else {"schema": SCHEMA}
            if marker.exists():
                if json.loads(marker.read_text(encoding="utf-8")) != expected:
                    raise ValueError("Unrecognized image cache marker")
            else:
                if any(p.name != ".writer.lock" for p in self.root.iterdir()):
                    raise ValueError("Use an empty image cache directory; existing outputs are not adopted")
                _write_json(marker, expected)
            self.live = _contained(self.root, self.root / (".live" if self.retention_root else "mode_0"))
            # Clear abandoned temporary images only while holding the writer lock.
            _write_json(_contained(self.root, self.root / "latest.json"), None)
            self._remove(self.live)
            self.live.mkdir()
            self.incoming = self.live / "incoming"
        except BaseException:
            if self._retention_lock:
                self._retention_lock.close()
            lock.close()
            self._lock = None
            raise

    def _remove(self, path, *, boundary=None):
        boundary = boundary or self.root
        path = _contained(boundary, Path(path))
        if not path.exists():
            return
        # Validate the complete subtree before recursive deletion, including Windows junctions.
        if path.is_dir():
            for directory, folders, files in os.walk(path, followlinks=False):
                for name in folders + files:
                    _contained(boundary, Path(directory) / name)
            shutil.rmtree(path)
        else:
            path.unlink()

    def begin_episode(self, *, episode: int, seed: int, run_id: str):
        if self._lock is None or self.episode is not None:
            raise RuntimeError("Storage is closed or previous episode has not ended")
        sequence = time.time_ns()
        if (self.cadence_steps is not None and self.archive_enabled) or (self.cadence_steps is None and self.save_mode):
            bucket = f"cadence_{self.cadence_steps}" if self.cadence_steps is not None else f"mode_{self.save_mode}"
            mode = self.root if self.retention_root else _contained(self.root, self.root / bucket)
            mode.mkdir(exist_ok=True)
            if self.retention_root:
                old = [folder for folder, value in run_archives(self.retention_root)
                       if value["retention_key"] == bucket]
            else:
                old = sorted(mode.glob("episode_*"))
            for folder in old:
                metadata = json.loads(_contained(self.retention_root or self.root, folder / "episode.json").read_text(encoding="utf-8"))
                if (metadata.get("schema") != SCHEMA or
                    (self.cadence_steps is None and metadata.get("save_mode") != self.save_mode) or
                    (self.cadence_steps is not None and metadata.get("cadence_steps") != self.cadence_steps)):
                    raise ValueError(f"Unrecognized episode archive: {folder}")
                sequence = max(sequence, metadata["sequence"] + 1)
            # Evict BEFORE creating episode N+1, so the current episode counts in N.
            for folder in old[:max(0, len(old) - self.keep_episodes + 1)]:
                self._remove(folder, boundary=self.retention_root)
        else:
            mode = None
        identity = f"episode_{sequence:020d}_{uuid.uuid4().hex}"
        metadata = {"schema": SCHEMA, "episode_key": identity, "sequence": sequence,
                        "episode_id": episode, "seed": seed, "run_id": run_id,
                        "save_mode": self.save_mode, "status": "incomplete",
                        "status_note": "Set to completed only after the episode finishes",
                        "keep_episodes": self.keep_episodes, "pairs": 0, "last_control_step": None}
        metadata["cadence_steps"] = self.cadence_steps
        if self.retention_root and mode:
            metadata["retention_key"] = bucket
        archive = mode / identity if mode else None
        if archive:
            # A crash must not leave an episode directory without its identity.
            pending = self.live / "episode_pending"
            self._remove(pending)
            pending.mkdir()
            _write_json(pending / "episode.json", metadata)
            initialize_flight_csv(pending)
            pending.rename(archive)
        self.episode, self.archive = metadata, archive
        self.last_step = -1

    def prepare_frame(self) -> Path:
        if self._lock is None or self.episode is None:
            raise RuntimeError("begin_episode is required before capture")
        self._remove(self.incoming)
        self.incoming.mkdir()
        return self.incoming

    def commit_pair(self, record: dict, *, realtime_rgb, pathtraced_rgb) -> dict:
        """Publish only complete pairs, then recycle the previous live pair."""
        if self._lock is None or self.episode is None:
            raise RuntimeError("No active storage episode")
        step = record["control_step"]
        if step < 0 or step <= self.last_step:
            raise ValueError("Captured control steps must strictly increase within an episode")
        if any(record[key] != self.episode[key] for key in ("episode_id", "seed")):
            raise ValueError("Frame does not belong to the active episode")
        sources = {"realtime_rgb": Path(realtime_rgb), "pathtraced_rgb": Path(pathtraced_rgb)}
        for path in sources.values():
            path = _contained(self.root, path)
            if not path.is_relative_to(self.incoming) or not path.is_file() or not path.stat().st_size:
                raise ValueError("A complete RT/PT pair in the incoming directory is required")
        interval = (self.cadence_steps if self.archive_enabled else None) if self.cadence_steps is not None else SAVE_INTERVALS[self.save_mode]
        selected = interval is not None and step % interval == 0
        pair_name = f"pair_{uuid.uuid4().hex}"
        final = self.live / pair_name
        archive = self.archive / f"step_{step:08d}" if selected else None
        csv_row = flight_data_row(record) if archive else None
        record = dict(record, episode_key=self.episode["episode_key"], run_id=self.episode["run_id"],
                      image_storage={"schema": SCHEMA, "root": str(self.root),
                                     "save_mode": self.save_mode, "save_interval_steps": interval,
                                     "archive_selected": selected,
                                     "archive_record": str(archive / "frame.json") if archive else None,
                                     "path_lifetime": "live cache; archive availability requires checking archive_record"})
        record.update({key: str(final / name) for key, name in RGB_FIELDS.items()})
        pending = self.live / "pending"
        self._remove(pending)
        pending.mkdir()
        for key, name in RGB_FIELDS.items():
            sources[key].replace(pending / name)
        _write_json(pending / "frame.json", record)
        if archive:
            archive_pending = self.live / "archive_pending"
            self._remove(archive_pending)
            archive_pending.mkdir()
            for name in RGB_FIELDS.values():
                shutil.copyfile(pending / name, archive_pending / name)
            archived_record = dict(record, **{key: str(archive / name) for key, name in RGB_FIELDS.items()})
            _write_json(archive_pending / "frame.json", archived_record)
            archive_pending.rename(archive)
        pending.rename(final)
        _write_json(self.root / "latest.json", record)
        self.last_step = step
        if archive:
            self.episode["pairs"] += 1
            self.episode["last_control_step"] = step
            _write_json(self.archive / "episode.json", self.episode)
            csv_path = _contained(self.root, self.archive / "flight_data.csv")
            append_flight_row(csv_path.parent, csv_row)
        # Current capture consumers receive bytes before another capture; external
        # readers retry read_latest if turnover occurs while copying the two files.
        for old in self.live.glob("pair_*"):
            if old != final:
                self._remove(old)
        self._remove(self.incoming)  # Includes the Factory's temporary pair manifest.
        return record

    def end_episode(self, *, completed=True):
        if self.episode is None:
            return
        self.episode["status"] = "completed" if completed else "interrupted"
        if self.archive:
            _write_json(self.archive / "episode.json", self.episode)
        self.episode = None

    def close(self):
        if self._lock is None:
            return
        try:
            self.end_episode(completed=False)
            _write_json(self.root / "latest.json", None)
            self._remove(self.live)
        finally:
            self._lock.close()
            self._lock = None
            if self._retention_lock:
                self._retention_lock.close()
                self._retention_lock = None
