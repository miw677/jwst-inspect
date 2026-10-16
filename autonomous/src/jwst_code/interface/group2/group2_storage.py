"""Publish paired images, retain episode archives and export verified flight tables.

Group2Storage owns the write lifecycle. Readers use immutable pair records; CSV
export operates on a stopped archive without importing Isaac or the Factory.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
import uuid
import warnings
from autonomous.environment.segment_nbv_planner import SEGMENT_TELEMETRY_DEFAULTS
from interface.group2.component_gt import GT_FIELDS, capture_file_fields
from interface.group2.capture_delivery import append_delivery_tables, ensure_capture_identity


# ---- Storage layout and export contracts ------------------------------------------------------

SCHEMA = "group3-image-storage-v1"
RUN_MARKER = {"schema": SCHEMA, "layout": "run-episodes-v1"}
SAVE_INTERVALS = {0: None, 1: 1, 2: 10, 3: 100}
CAPTURE_CADENCES = (1, 10, 50, 100)
RETENTION_KEYS = {f"cadence_{step}" for step in CAPTURE_CADENCES} | {"mode_1", "mode_2", "mode_3"}
RGB_FIELDS = {"realtime_rgb": "rgb_rt.png", "pathtraced_rgb": "rgb_pt.png"}

CSV_NAME = "flight_data.csv"
CSV_COLUMNS = (
    "step", "time_s", "rt_path", "pt_path", "x", "y", "z",
    "qx", "qy", "qz", "qw", "vx", "vy", "vz", "wx", "wy", "wz",
    "episode_id", "phase",
    # Append-only Group 2 alignment; the original body-truth columns above retain order and semantics.
    "schema_version", "group2_schema_reference", "group2_schema_sha256", "group2_contract_scope",
    "frame_id", "seed", "dt_s", "state_source", "coordinate_frame", "units", "quaternion_order",
    "cameras", "counterfactual", "resolution", "realtime", "pathtraced", "controls", "intrinsics_pixels",
    "inspector_profile", "inspector_spec_sha256", "factory_sha256", "body_world_pose_xyzw_gt",
    "camera_world_transform_gt", "camera_in_body_transform", "matrix_convention", "camera_look_at_semantics",
)
CSV_COLUMNS += (*tuple(SEGMENT_TELEMETRY_DEFAULTS), *tuple(GT_FIELDS), "taxonomy_version", "semantic_gt_verified",
                "semantic_gt_renderer", "visible_pixel_count", "ignore_pixel_count")
STATE_FIELDS = (
    ("position_m", 3), ("quaternion_xyzw", 4),
    ("linear_velocity_mps", 3), ("angular_velocity_radps", 3),
)
REQUIRED_CAPTURE_FIELDS = (
    ("state_source", "truth"), ("coordinate_frame", "target"),
    ("units", "m-rad-s"), ("quaternion_order", "xyzw"), ("freeze_check", "passed"),
    ("camera_pose_source", "physx_world_pose_with_fixed_camera_extrinsics"),
)


def capture_option(root):
    """Identify the explicit option layout; arbitrary legacy/custom roots retain their old contract."""
    root = Path(root).expanduser().absolute()
    if (root.parent.name in {"auto_capture", "manual_capture"}
            and root.parent.parent.name in {"optionA", "optionB"}
            and root.parent.parent.parent.name == "group2"):
        return root.parent.parent.name
    return None


def paired_capture_root(root):
    """Return the matching B destination for an A capture, without creating or relocating any path."""
    root = Path(root).expanduser().absolute()
    if capture_option(root) != "optionA":
        return None
    return root.parent.parent.parent / "optionB" / root.parent.name / root.name


def selected_capture_option(root, delivery_option=None):
    """Resolve a requested delivery without silently moving an explicit output directory."""
    layout = capture_option(root)
    if delivery_option is None:
        return layout, None
    if delivery_option not in {"optionA", "optionB", "both"}:
        raise ValueError("delivery_option must be optionA, optionB or both")
    primary = "optionA" if delivery_option == "both" else delivery_option
    if layout is not None and layout != primary:
        raise ValueError("Capture directory option does not match the selected delivery")
    paired = paired_capture_root(root) if delivery_option == "both" else None
    if delivery_option == "both" and paired is None:
        raise ValueError("Both deliveries require a group2/optionA/auto_capture or manual_capture run directory")
    return primary, paired


class CaptureDeliveryTransaction:
    """Roll back failed selected deliveries while their writers belong to this capture lifecycle.

    Existing images stay in place until both indexes are committed. Only this capture's new directories
    and the writer-owned table/pointer files can be restored; source render files remain retryable.
    A process crash can still leave an incomplete run, as with the original per-file storage contract.
    """

    def __init__(self, writer, record, sources):
        self.writers = (writer,) if writer.paired_storage is None else (writer, writer.paired_storage)
        self.record = record
        self.sources = {validate_storage_path(writer.root, Path(path)): Path(path).read_bytes()
                        for path in sources.values()}
        self.states = []

    def __enter__(self):
        names = ("frames.csv", "labels.csv", "pairs.csv", "manifest.json", "calibration.json", "episode.json")
        for writer in self.writers:
            archive = getattr(writer, "archive", None)
            table_root = archive or writer.root
            paths = [writer.root / "latest.json", *(table_root / name for name in names)]
            for path in paths:
                validate_storage_path(writer.root, path)
            files = {path: path.read_bytes() if path.is_file() else None for path in paths}
            live = getattr(writer, "live", None)
            transient = set(live.glob("pair_*")) if live else set()
            if archive:
                transient |= set(archive.glob("step_*"))
            elif live is None:
                transient |= set(writer.root.glob(f"step_*_{self.record['capture_id']}"))
            self.states.append((writer, files, transient, deepcopy(getattr(writer, "episode", None)),
                                getattr(writer, "last_step", None), getattr(writer, "pending", None)))
        # __exit__ is not invoked when snapshot acquisition fails; change flags only after all reads succeed.
        for writer in self.writers:
            writer._defer_cleanup = True
        return self

    def __exit__(self, kind, error, traceback):
        try:
            if error is not None:
                for writer, files, previous, episode, step, pending in self.states:
                    live, archive = getattr(writer, "live", None), getattr(writer, "archive", None)
                    current = set(live.glob("pair_*")) if live else set()
                    if archive:
                        current |= set(archive.glob("step_*"))
                    elif live is None:
                        current |= set(writer.root.glob(f"step_*_{self.record['capture_id']}"))
                    for directory in current - previous:
                        _remove_delivery_directory(writer.root, directory)
                    for path, data in files.items():
                        validate_storage_path(writer.root, path)
                        if data is None:
                            path.unlink(missing_ok=True)
                        else:
                            temporary = path.with_name(path.name + ".restore.tmp")
                            validate_storage_path(writer.root, temporary)
                            temporary.write_bytes(data)
                            os.replace(temporary, path)
                    if hasattr(writer, "episode"):
                        writer.episode, writer.last_step = episode, step
                    if hasattr(writer, "pending"):
                        writer.pending = pending
                for path, data in self.sources.items():
                    validate_storage_path(self.writers[0].root, path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
            else:
                for writer in self.writers:
                    if hasattr(writer, "live"):
                        record = json.loads((writer.root / "latest.json").read_text(encoding="utf-8"))
                        current = Path(record["realtime_rgb"]).parent
                        try:
                            writer._recycle_live_pairs(current)
                        except OSError as exc:
                            # Publication succeeded. Retained obsolete cache files do not require recapture.
                            warnings.warn(f"Capture saved; live cache cleanup deferred: {exc}", RuntimeWarning)
        finally:
            for writer in self.writers:
                writer._defer_cleanup = False
        return False


def _remove_delivery_directory(root, path):
    """Remove only a verified transaction-owned new subtree, rejecting nested links and junctions."""
    validate_storage_path(root, path)
    for directory, folders, files in os.walk(path, followlinks=False):
        for name in folders + files:
            validate_storage_path(root, Path(directory) / name)
    shutil.rmtree(path)


# ---- Writer lifecycle: open, begin, prepare, commit, end, close ---------------------------------

class Group2Storage:
    """Keep one live pair and retain the last N episodes independently for each cadence.

    Per-run roots share retention only within their launch scope. Historical roots
    continue to use mode/cadence subdirectories. The active episode counts toward N.
    """

    def __init__(
        self, root, *, save_mode=0, keep_episodes=3, cadence_steps=None,
        archive_enabled=True, retention_root=None, delivery_option=None,
    ):
        """Validate the layout, acquire writer locks and clear abandoned live staging."""
        if save_mode not in SAVE_INTERVALS:
            raise ValueError("save_mode must be 0, 1, 2 or 3")
        if keep_episodes not in (1, 2, 3, 4, 5):
            raise ValueError("keep_episodes must be between 1 and 5")
        if cadence_steps is not None and cadence_steps not in CAPTURE_CADENCES:
            raise ValueError("cadence_steps must be 1, 10, 50 or 100")

        self.cadence_steps = cadence_steps
        self.archive_enabled = bool(archive_enabled)
        self.retention_root = Path(retention_root).expanduser().resolve() if retention_root else None
        candidate = Path(root).expanduser().absolute()
        self.delivery_option, paired_root = selected_capture_option(candidate, delivery_option)
        self.paired_storage = None
        if self.retention_root:
            legacy = candidate.parent.parent == self.retention_root and candidate.name in {"auto_capture", "group2_capture"}
            centralized = (candidate.parent == self.retention_root and self.retention_root.name == "auto_capture"
                           and (self.retention_root.parent.name == "group2" or self.delivery_option is not None))
            if not (legacy or centralized):
                raise ValueError("Run image root must use the managed automatic capture layout")
            validate_storage_path(self.retention_root, candidate)
        self.root = candidate.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.save_mode = save_mode
        self.keep_episodes = keep_episodes
        self.episode = None
        self.last_step = -1
        self._lock = None
        self._retention_lock = None

        lock = _acquire_writer_lock(validate_storage_path(self.root, self.root / ".writer.lock"))
        self._lock = lock  # The OS also releases this lock after a process crash.
        try:
            if self.retention_root:
                # One writer per launch scope protects active episodes across runs.
                retention_lock_path = validate_storage_path(
                    self.retention_root, self.retention_root / ".group2-retention.lock",
                )
                self._retention_lock = _acquire_writer_lock(retention_lock_path)
            self._initialize_live_cache()
            if paired_root is not None:
                self.paired_storage = Group2Storage(
                    paired_root, save_mode=save_mode, keep_episodes=keep_episodes,
                    cadence_steps=cadence_steps, archive_enabled=archive_enabled,
                    retention_root=paired_root.parent if self.retention_root else None,
                    delivery_option="optionB",
                )
        except BaseException:
            if self._retention_lock:
                self._retention_lock.close()
            lock.close()
            self._lock = None
            raise

    def begin_episode(self, *, episode: int, seed: int, run_id: str):
        """Apply retention first, then publish the new episode identity and empty CSV."""
        if self._lock is None or self.episode is not None:
            raise RuntimeError("Storage is closed or previous episode has not ended")
        archive_parent, retention_key, sequence = self._prepare_episode_retention(time.time_ns())
        identity = f"episode_{sequence:020d}_{uuid.uuid4().hex}"
        metadata = {
            "schema": SCHEMA, "episode_key": identity, "sequence": sequence,
            "episode_id": episode, "seed": seed, "run_id": run_id,
            "save_mode": self.save_mode, "status": "incomplete",
            "status_note": "Set to completed only after the episode finishes",
            "keep_episodes": self.keep_episodes, "pairs": 0, "last_control_step": None,
        }
        metadata["cadence_steps"] = self.cadence_steps
        if self.retention_root and archive_parent:
            metadata["retention_key"] = retention_key
        archive = archive_parent / identity if archive_parent else None
        if archive:
            # Stage identity and CSV together so a crash cannot expose an unidentified episode.
            pending = self.live / "episode_pending"
            self._remove_storage_path(pending)
            pending.mkdir()
            _write_json_atomic(pending / "episode.json", metadata)
            if not self.delivery_option:
                initialize_flight_csv(pending)
            pending.rename(archive)
        self.episode = metadata
        self.archive = archive
        self.last_step = -1
        if self.paired_storage is not None:
            self.paired_storage.begin_episode(episode=episode, seed=seed, run_id=run_id)

    def prepare_frame(self) -> Path:
        """Return an empty incoming directory for the next Factory RT/PT capture."""
        if self._lock is None or self.episode is None:
            raise RuntimeError("begin_episode is required before capture")
        self._remove_storage_path(self.incoming)
        self.incoming.mkdir()
        return self.incoming

    def commit_pair(self, record: dict, *, realtime_rgb, pathtraced_rgb, **semantic_files) -> dict:
        """Publish A/B together; a failed member restores prior indexes and permits the same frame retry."""
        if self.delivery_option is None or getattr(self, "_defer_cleanup", False):
            return self._commit_pair(record, realtime_rgb=realtime_rgb, pathtraced_rgb=pathtraced_rgb,
                                     **semantic_files)
        record = ensure_capture_identity(record)
        if self.episode is None or record.get("capture_run_id") != self.episode["run_id"]:
            raise ValueError("Capture session does not match the active storage episode")
        if record.get("run_id", self.episode["run_id"]) != self.episode["run_id"]:
            raise ValueError("Capture run_id does not match the active storage episode")
        sources = {"realtime_rgb": realtime_rgb, "pathtraced_rgb": pathtraced_rgb, **semantic_files}
        with CaptureDeliveryTransaction(self, record, sources):
            return self._commit_pair(record, realtime_rgb=realtime_rgb, pathtraced_rgb=pathtraced_rgb,
                                     **semantic_files)

    def _commit_pair(self, record: dict, *, realtime_rgb, pathtraced_rgb, **semantic_files) -> dict:
        """Validate and publish a complete pair, append its archive row, then recycle live files."""
        if self._lock is None or self.episode is None:
            raise RuntimeError("No active storage episode")
        step = record["control_step"]
        if step < 0 or step <= self.last_step:
            raise ValueError("Captured control steps must strictly increase within an episode")
        if any(record[key] != self.episode[key] for key in ("episode_id", "seed")):
            raise ValueError("Frame does not belong to the active episode")
        if set(semantic_files) - GT_FIELDS.keys():
            raise ValueError("Unexpected semantic capture files")
        record = {**record, **{key: str(value) for key, value in semantic_files.items()}}
        if self.delivery_option:
            record = ensure_capture_identity(record)
        fields = capture_file_fields(record)
        sources = {"realtime_rgb": Path(realtime_rgb), "pathtraced_rgb": Path(pathtraced_rgb),
                   **{key: Path(value) for key, value in semantic_files.items()}}
        if set(sources) != set(fields):
            raise ValueError("Semantic files must be supplied with the complete capture")
        for path in sources.values():
            path = validate_storage_path(self.root, path)
            if not path.is_relative_to(self.incoming) or not path.is_file() or not path.stat().st_size:
                raise ValueError("A complete RT/PT pair in the incoming directory is required")

        if self.cadence_steps is not None:
            interval = self.cadence_steps if self.archive_enabled else None
        else:
            interval = SAVE_INTERVALS[self.save_mode]
        selected = interval is not None and step % interval == 0
        live_pair = self.live / f"pair_{uuid.uuid4().hex}"
        archive_pair = self.archive / f"step_{step:08d}" if selected else None
        csv_row = flight_data_row(record) if archive_pair else None
        paired_record = None
        if self.paired_storage is not None:
            incoming = self.paired_storage.prepare_frame()
            for key, name in fields.items():
                shutil.copyfile(sources[key], incoming / name)
            paired_record = self.paired_storage.commit_pair(
                record, realtime_rgb=incoming / RGB_FIELDS["realtime_rgb"],
                pathtraced_rgb=incoming / RGB_FIELDS["pathtraced_rgb"],
                **{key: incoming / name for key, name in fields.items() if key in GT_FIELDS},
            )
        if self.delivery_option == "optionA":
            # A carries navigation images/labels; semantic files belong only to a selected B delivery.
            record = {key: value for key, value in record.items() if key not in GT_FIELDS}
            fields = dict(RGB_FIELDS)
            sources = {key: sources[key] for key in RGB_FIELDS}
        record = dict(
            record, episode_key=self.episode["episode_key"], run_id=self.episode["run_id"],
            image_storage={
                "schema": SCHEMA, "root": str(self.root),
                "save_mode": self.save_mode, "save_interval_steps": interval,
                "archive_selected": selected,
                "archive_record": str(archive_pair / "frame.json") if archive_pair else None,
                "path_lifetime": "live cache; archive availability requires checking archive_record",
            },
        )
        record.update({key: str(live_pair / name) for key, name in fields.items()})
        if paired_record is not None:
            record["option_b_archive_record"] = paired_record["image_storage"]["archive_record"]

        # A complete archive and live directory must exist before latest.json points to them.
        self._publish_pair_files(record, sources, live_pair, archive_pair)
        _write_json_atomic(self.root / "latest.json", record)
        self.last_step = step
        if archive_pair:
            self.episode["pairs"] += 1
            self.episode["last_control_step"] = step
            _write_json_atomic(self.archive / "episode.json", self.episode)
            if self.delivery_option:
                archived_record = json.loads((archive_pair / "frame.json").read_text(encoding="utf-8"))
                append_delivery_tables(self.archive, archived_record, option=self.delivery_option, capture_kind="auto")
            else:
                csv_path = validate_storage_path(self.root, self.archive / CSV_NAME)
                append_flight_row(csv_path.parent, csv_row)

        # CSV failure leaves the published images available for offline table reconstruction.
        # External readers retry read_latest if turnover occurs between their two file reads.
        if not getattr(self, "_defer_cleanup", False):
            self._recycle_live_pairs(live_pair)
        return record

    def end_episode(self, *, completed=True):
        """Persist completed/interrupted status without deleting the episode's saved images."""
        if self.episode is None:
            return
        self.episode["status"] = "completed" if completed else "interrupted"
        if self.archive:
            _write_json_atomic(self.archive / "episode.json", self.episode)
        self.episode = None
        if self.paired_storage is not None:
            self.paired_storage.end_episode(completed=completed)

    def close(self):
        """Mark an unfinished episode interrupted, clear live files and release writer locks."""
        if self._lock is None:
            return
        try:
            self.end_episode(completed=False)
            _write_json_atomic(self.root / "latest.json", None)
            self._remove_storage_path(self.live)
        finally:
            try:
                if self.paired_storage is not None:
                    self.paired_storage.close()
            finally:
                self._lock.close()
                self._lock = None
                if self._retention_lock:
                    self._retention_lock.close()
                    self._retention_lock = None

    # ---- Internal storage stages ---------------------------------------------------------------

    def _recycle_live_pairs(self, current):
        """Release superseded live files only after both option publishers have committed."""
        for old_pair in self.live.glob("pair_*"):
            if old_pair != current:
                self._remove_storage_path(old_pair)
        self._remove_storage_path(self.incoming)

    def _initialize_live_cache(self):
        """Validate ownership before replacing the latest pointer and abandoned staging."""
        marker = validate_storage_path(self.root, self.root / ".group2-storage.json")
        expected = RUN_MARKER if self.retention_root else {"schema": SCHEMA}
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf-8")) != expected:
                raise ValueError("Unrecognized image cache marker")
        else:
            if any(path.name != ".writer.lock" for path in self.root.iterdir()):
                raise ValueError("Use an empty image cache directory; existing outputs are not adopted")
            _write_json_atomic(marker, expected)
        self.live = validate_storage_path(self.root, self.root / (".live" if self.retention_root else "mode_0"))
        # Only the lock holder may clear live images left by a previous process.
        _write_json_atomic(validate_storage_path(self.root, self.root / "latest.json"), None)
        self._remove_storage_path(self.live)
        self.live.mkdir()
        self.incoming = self.live / "incoming"

    def _prepare_episode_retention(self, sequence: int) -> tuple[Path | None, str | None, int]:
        """Validate matching archives, advance their sequence and evict before admitting an episode."""
        if self.cadence_steps is not None:
            enabled = self.archive_enabled
            retention_key = f"cadence_{self.cadence_steps}"
        else:
            enabled = bool(self.save_mode)
            retention_key = f"mode_{self.save_mode}"
        if not enabled:
            return None, None, sequence

        archive_parent = self.root if self.retention_root else validate_storage_path(
            self.root, self.root / retention_key,
        )
        archive_parent.mkdir(exist_ok=True)
        boundary = self.retention_root or self.root
        if self.retention_root:
            # run_archives already reads and validates registered metadata under the shared writer lock.
            archives = [
                (folder, metadata) for folder, metadata in run_archives(self.retention_root)
                if metadata["retention_key"] == retention_key
            ]
        else:
            archives = [(folder, None) for folder in sorted(archive_parent.glob("episode_*"))]
        for folder, metadata in archives:
            if not self.retention_root:
                metadata_path = validate_storage_path(boundary, folder / "episode.json")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata.get("schema") != SCHEMA
                or (self.cadence_steps is None and metadata.get("save_mode") != self.save_mode)
                or (self.cadence_steps is not None and metadata.get("cadence_steps") != self.cadence_steps)
            ):
                raise ValueError(f"Unrecognized episode archive: {folder}")
            sequence = max(sequence, metadata["sequence"] + 1)
        for folder, _ in archives[:max(0, len(archives) - self.keep_episodes + 1)]:
            self._remove_storage_path(folder, boundary=self.retention_root)
        return archive_parent, retention_key, sequence

    def _publish_pair_files(self, record: dict, sources: dict, live_pair: Path, archive_pair: Path | None):
        """Stage both PNGs with metadata, publish any archive first, then publish the live directory."""
        pending = self.live / "pending"
        self._remove_storage_path(pending)
        pending.mkdir()
        fields = capture_file_fields(record)
        for key, name in fields.items():
            sources[key].replace(pending / name)
        _write_json_atomic(pending / "frame.json", record)
        if archive_pair:
            archive_pending = self.live / "archive_pending"
            self._remove_storage_path(archive_pending)
            archive_pending.mkdir()
            for name in fields.values():
                shutil.copyfile(pending / name, archive_pending / name)
            archived_record = dict(record, **{key: str(archive_pair / name) for key, name in fields.items()})
            _write_json_atomic(archive_pending / "frame.json", archived_record)
            archive_pending.rename(archive_pair)
        pending.rename(live_pair)

    def _remove_storage_path(self, path, *, boundary=None):
        """Validate the full owned subtree before removal, rejecting links and Windows junctions."""
        boundary = boundary or self.root
        path = validate_storage_path(boundary, Path(path))
        if not path.exists():
            return
        if path.is_dir():
            for directory, folders, files in os.walk(path, followlinks=False):
                for name in folders + files:
                    validate_storage_path(boundary, Path(directory) / name)
            shutil.rmtree(path)
        else:
            path.unlink()


# ---- Readers shared by capture consumers and Dashboard ----------------------------------------

def read_latest(root) -> dict | None:
    """Return one record and both PNG byte strings, or None during cache turnover.

    Both paths come from one immutable record, preventing mixed RT/PT steps.
    Returned bytes remain usable after the underlying cache files are recycled.
    """
    root = Path(root).expanduser().resolve()
    for _ in range(3):
        try:
            record_path = validate_storage_path(root, root / "latest.json")
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record is None:
                return None
            images = {key: validate_storage_path(root, Path(record[key])).read_bytes() for key in RGB_FIELDS}
            return {"record": record, "rgb_bytes": images}
        except FileNotFoundError:
            continue
    return None


def run_archives(retention_root):
    """List registered per-run archives by sequence; leave legacy and unrelated folders untouched."""
    root = Path(retention_root).expanduser().resolve()
    records = []
    markers = (*root.glob("*/auto_capture/.group2-storage.json"), *root.glob("*/group2_capture/.group2-storage.json"))
    if root.name == "auto_capture":
        # Explicit option roots may use another parent; marker and episode metadata still prove ownership.
        markers = (*markers, *root.glob("*/.group2-storage.json"))
    for marker in markers:
        try:
            if json.loads(validate_storage_path(root, marker).read_text(encoding="utf-8")) != RUN_MARKER:
                continue
            for path in marker.parent.glob("episode_*/episode.json"):
                metadata = json.loads(validate_storage_path(root, path).read_text(encoding="utf-8"))
                if (
                    metadata.get("schema") != SCHEMA or metadata.get("episode_key") != path.parent.name
                    or type(metadata.get("sequence")) is not int or metadata.get("retention_key") not in RETENTION_KEYS
                ):
                    raise ValueError(f"Unrecognized episode archive: {path.parent}")
                records.append((path.parent, metadata))
        except FileNotFoundError:
            # Readers may race an episode eviction.
            continue
    return sorted(records, key=lambda entry: entry[1]["sequence"])


# ---- Flight table: validated truth, incremental writes and offline reconstruction ---------------

def flight_data_row(record: dict) -> list:
    """Flatten verified body truth in CSV order, preserving target-frame units and xyzw attitude."""
    for key, expected in REQUIRED_CAPTURE_FIELDS:
        if record.get(key) != expected:
            raise ValueError(f"Unsupported or unverified capture: {key} must be {expected!r}")
    step = record.get("control_step")
    seconds = record.get("sim_time_s")
    dt = record.get("dt_s")
    if type(step) is not int or step < 0:
        raise ValueError("control_step must be a non-negative integer")
    if not _is_finite_number(seconds) or seconds < 0 or not _is_finite_number(dt) or dt <= 0:
        raise ValueError("Capture time and timestep must be finite and valid")
    if not math.isclose(seconds, step * dt, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("sim_time_s does not match control_step * dt_s")

    state = record.get("true_state", {})
    values = []
    for name, width in STATE_FIELDS:
        vector = state.get(name) if isinstance(state, dict) else None
        if not isinstance(vector, list) or len(vector) != width or not all(map(_is_finite_number, vector)):
            raise ValueError(f"true_state.{name} must contain {width} finite numbers")
        values.extend(vector)
    quaternion_norm = math.sqrt(sum(value * value for value in values[3:7]))
    if not math.isclose(quaternion_norm, 1.0, abs_tol=1e-4):
        raise ValueError("true_state quaternion must be normalized (xyzw)")
    folder = f"step_{step:08d}"
    row = [step, seconds, f"{folder}/rgb_rt.png", f"{folder}/rgb_pt.png", *values,
           record.get("episode_id"), record.get("phase", "unknown")]
    for key in CSV_COLUMNS[len(row):]:
        value = f"{folder}/{GT_FIELDS[key]}" if key in GT_FIELDS and key in record else record.get(key)
        if isinstance(value, (dict, list, tuple, bool)):
            value = json.dumps(value, allow_nan=False, separators=(",", ":"))
        row.append(value)
    return row


def initialize_flight_csv(episode_dir, *, columns=CSV_COLUMNS):
    """Create and flush the header inside a new episode's staging directory."""
    with (Path(episode_dir) / CSV_NAME).open("x", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(columns)
        stream.flush()
        os.fsync(stream.fileno())


def append_flight_row(episode_dir, row):
    """Append one committed pair under the writer lock; roll back a failed CSV append."""
    with (Path(episode_dir) / CSV_NAME).open("r+", encoding="utf-8", newline="") as stream:
        stream.seek(0, os.SEEK_END)
        previous_end = stream.tell()
        try:
            csv.writer(stream).writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.seek(previous_end)
            stream.truncate()
            raise


def export_episode(episode_dir) -> Path:
    """Atomically rebuild a stopped episode's CSV, including after a writer crash.

    Resolve adjacent archived PNGs rather than old absolute/cache paths in JSON.
    Reject captures without the verified PhysX camera-follow marker. This export
    checks record integrity; it does not certify visual training quality.
    """
    root = Path(episode_dir).expanduser().resolve(strict=True)
    metadata_path = validate_storage_path(root, root / "episode.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != SCHEMA:
        raise ValueError("Expected an archived Group 3 episode directory")
    destination = validate_storage_path(root, root / CSV_NAME)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", delete=False,
            dir=root, prefix=".flight_data_", suffix=".tmp",
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(CSV_COLUMNS)
            previous_step = -1
            for folder in sorted(root.glob("step_*")):
                record_path = validate_storage_path(root, folder / "frame.json")
                record = json.loads(record_path.read_text(encoding="utf-8"))
                identity_fields = ("episode_id", "seed", "run_id", "episode_key")
                if any(record.get(key) != metadata[key] for key in identity_fields):
                    raise ValueError(f"Frame belongs to another episode: {record_path}")
                row = flight_data_row(record)
                if folder.name != f"step_{row[0]:08d}" or row[0] <= previous_step:
                    raise ValueError(f"Frame directory and control step disagree: {folder}")
                relatives = [*row[2:4], *(row[CSV_COLUMNS.index(key)] for key in GT_FIELDS
                                         if record.get(key))]
                capture_file_fields(record)  # Reject partial GT records before replacing the table.
                for relative in relatives:
                    image = validate_storage_path(root, root / relative)
                    if not image.is_file() or not image.stat().st_size:
                        raise ValueError(f"Missing or empty archived image: {image}")
                writer.writerow(row)
                previous_step = row[0]
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


# ---- Path protection and filesystem primitives ------------------------------------------------

def validate_storage_path(root: Path, path: Path) -> Path:
    """Return a child path inside the resolved root, rejecting links, junctions and escapes.

    This shared boundary is also used by Dashboard readers. The root itself is
    never an allowed target, especially for recursive deletion.
    """
    path = path.absolute()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"Path is outside the image cache: {path}")
    for part in (path, *path.parents):
        if part == root:
            break
        if part.exists() or part.is_symlink():
            if _is_link_or_junction(part):
                raise ValueError(f"Image cache must not contain links: {part}")
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Resolved path escapes image cache: {path}")
    return path


def _is_link_or_junction(path: Path) -> bool:
    """Recognize symbolic links and Windows reparse points before filesystem operations."""
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & reparse_flag)


def _write_json_atomic(path: Path, value):
    """Write finite JSON to a checked temporary file, then atomically replace its destination."""
    temporary = path.with_name(path.name + ".tmp")
    if temporary.is_symlink() or (temporary.exists() and _is_link_or_junction(temporary)):
        raise ValueError(f"Refusing linked JSON temporary file: {temporary}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _acquire_writer_lock(path: Path):
    """Acquire a nonblocking OS file lock and close its handle if another writer holds it."""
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
        raise RuntimeError(
            "Image cache already has a writer; use another retention root for a concurrent capture run"
        ) from exc
    return lock


def _is_finite_number(value) -> bool:
    """Accept finite Python integers/floats while excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---- Offline command-line entry ----------------------------------------------------------------

def main():
    """Export one stopped archive and report a concise CLI error without replacing a valid table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path, help="Archived episode directory; stop its writer first")
    args = parser.parse_args()
    try:
        path = export_episode(args.episode_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Flight data export: {exc}\n")
    print(path)


if __name__ == "__main__":
    main()
