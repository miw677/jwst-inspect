"""Run one long PPO training as resumable segments, so an interrupted or requeued job continues where it stopped.

A campaign root holds `campaign.json` (the training request and the target number of learner updates) and one
directory per segment under `segments/`. Each segment is an ordinary `run_training` output started in a fresh
process; it resumes from the newest verified checkpoint of the earlier segments. Completed updates are never
redone: a restart finds the last durable checkpoint and asks only for the remaining updates. Curves from every
segment are exported to one CSV. No Isaac import happens here; the worker is supplied by the caller.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Callable

from autonomous.evaluation.artifact_io import atomic_json, read_json


CAMPAIGN_SCHEMA = "jwst-ppo-campaign-v1"
CHECKPOINT_NAME = re.compile(r"model_(\d+)\.pt$")


# ========================================================================================================
# SETTINGS AND LAYOUT
# ========================================================================================================
@dataclass(frozen=True)
class CampaignSettings:
    """Target and segmentation of one training; every value is a knob recorded in campaign.json."""

    total_iterations: int          # learner updates the finished campaign holds (absolute, across segments)
    segment_iterations: int        # updates requested from one trainer process at most
    retain_last: int = 0           # periodic checkpoints kept besides each segment's final one; 0 keeps all
    max_failed_segments: int = 2   # consecutive segments without progress before the campaign stops

    def __post_init__(self):
        for name in ("total_iterations", "segment_iterations"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("retain_last", "max_failed_segments"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")


def init_campaign(root: Path, request: dict, settings: CampaignSettings) -> dict:
    """Write campaign.json for a new root; refuse to change an existing campaign's request or target."""
    root = Path(root)
    if request.get("checkpoint"):
        raise ValueError("A campaign starts from scratch; its segments supply their own checkpoints")
    record = {"schema": CAMPAIGN_SCHEMA, "request": request, "settings": asdict(settings)}
    existing = read_json(root / "campaign.json")
    if existing is not None:
        if existing != json.loads(json.dumps(record)):
            raise ValueError(f"{root} already holds a different campaign; choose a new root")
        return existing
    (root / "segments").mkdir(parents=True, exist_ok=True)
    atomic_json(root / "campaign.json", record)
    return record


def load_campaign(root: Path) -> tuple[dict, CampaignSettings]:
    """Return the stored request and settings."""
    record = read_json(Path(root) / "campaign.json")
    if record is None or record.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError(f"{root} is not a PPO campaign root (no {CAMPAIGN_SCHEMA} campaign.json)")
    return record["request"], CampaignSettings(**record["settings"])


def _segments(root: Path) -> list[Path]:
    return sorted(p for p in (Path(root) / "segments").glob("seg_*") if p.is_dir())


def _sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# ========================================================================================================
# CHECKPOINTS: DISCOVERY, NEXT SEGMENT AND RETENTION
# ========================================================================================================
def latest_checkpoint(root: Path) -> dict | None:
    """Return the newest checkpoint a segment manifest published and whose bytes still match its hash.

    The trainer writes each checkpoint atomically and only then records it, so a killed segment's last recorded
    checkpoint is complete. Segments are searched newest first; a segment without a valid record is skipped.
    """
    for segment in reversed(_segments(root)):
        manifest = read_json(segment / "training_manifest.json", {}) or {}
        path, digest = manifest.get("latest_checkpoint"), manifest.get("checkpoint_sha256")
        if not path or not digest or not Path(path).is_file() or _sha256(Path(path)) != digest:
            continue
        return {"segment": segment.name, "path": str(path), "sha256": digest, "iteration": int(manifest["iteration"])}
    return None


def completed_iterations(root: Path) -> int:
    """Learner updates held by the newest durable checkpoint (its index plus one), 0 before any."""
    latest = latest_checkpoint(root)
    return 0 if latest is None else latest["iteration"] + 1


def next_segment(root: Path) -> dict | None:
    """Return the next segment's directory, checkpoint and update count, or None when the target is reached."""
    _, settings = load_campaign(root)
    latest = latest_checkpoint(root)
    done = 0 if latest is None else latest["iteration"] + 1
    remaining = settings.total_iterations - done
    if remaining <= 0:
        return None
    index = len(_segments(root))
    return {"segment": f"seg_{index:03d}", "directory": str(Path(root) / "segments" / f"seg_{index:03d}"),
            "checkpoint": latest["path"] if latest else "", "start_iteration": done,
            "iterations": min(settings.segment_iterations, remaining)}


def apply_retention(root: Path, retain_last: int) -> list[str]:
    """Delete older periodic checkpoints, keeping each segment's newest and the newest `retain_last` others.

    0 keeps everything. The checkpoint a later segment resumed from is always a segment's newest, so the resume
    lineage recorded in every manifest stays loadable. Returns the removed paths.
    """
    if retain_last == 0:
        return []
    keep, periodic = set(), []
    for segment in _segments(root):
        found = sorted((int(m.group(1)), p) for p in segment.glob("model_*.pt") if (m := CHECKPOINT_NAME.search(p.name)))
        if found:
            keep.add(found[-1][1])
            periodic.extend(found[:-1])
    periodic.sort()
    keep.update(path for _, path in periodic[-retain_last:])
    removed = []
    for _, path in periodic:
        if path not in keep:
            path.unlink()
            removed.append(str(path))
    return removed


# ========================================================================================================
# RUN: SEGMENTS UNTIL THE TARGET, A STOP REQUEST OR REPEATED FAILURE
# ========================================================================================================
def heartbeat(root: Path, **state) -> None:
    """Record liveness and progress in heartbeat.json (atomic)."""
    atomic_json(Path(root) / "heartbeat.json", {"time_unix": time.time(), **state})


def run_campaign(root: Path, worker: Callable[[Path, dict], int], *, should_stop: Callable[[], bool] = lambda: False,
                 log: Callable[[str], None] = print) -> dict:
    """Run segments with `worker(segment_dir, training_request) -> exit code` until the target is reached.

    Each call is one fresh trainer process. A segment that ends without a newer checkpoint counts as a failure;
    `max_failed_segments` consecutive failures stop the campaign rather than loop. `should_stop` lets a signal
    handler end the loop between segments; the next start resumes from the newest checkpoint.
    """
    request, settings = load_campaign(root)
    failures = 0
    while True:
        plan = next_segment(root)
        if plan is None:
            state = {"state": "completed", "completed_iterations": completed_iterations(root),
                     "total_iterations": settings.total_iterations}
            heartbeat(root, **state)
            log(f"campaign complete: {state['completed_iterations']}/{settings.total_iterations} updates in {root}")
            return state
        if should_stop():
            state = {"state": "stopped", "completed_iterations": plan["start_iteration"],
                     "total_iterations": settings.total_iterations}
            heartbeat(root, **state)
            log(f"campaign stopped on request at {plan['start_iteration']}/{settings.total_iterations} updates")
            return state
        directory = Path(plan["directory"])
        directory.mkdir(parents=True)
        segment_request = {**request, "checkpoint": plan["checkpoint"], "iterations": plan["iterations"]}
        atomic_json(directory / "segment.json", {**plan, "request": segment_request})
        heartbeat(root, state="running", segment=plan["segment"], start_iteration=plan["start_iteration"],
                  iterations=plan["iterations"], total_iterations=settings.total_iterations)
        log(f"segment {plan['segment']}: updates {plan['start_iteration']}..{plan['start_iteration'] + plan['iterations'] - 1}"
            f" of {settings.total_iterations}, checkpoint {plan['checkpoint'] or 'none (fresh start)'}")
        code = worker(directory, segment_request)
        after = completed_iterations(root)
        log(f"segment {plan['segment']} exit {code}: {after}/{settings.total_iterations} updates durable")
        removed = apply_retention(root, settings.retain_last)
        if removed:
            log(f"retention removed {len(removed)} older checkpoints")
        failures = failures + 1 if after <= plan["start_iteration"] else 0
        if failures > settings.max_failed_segments:
            state = {"state": "failed", "completed_iterations": after, "total_iterations": settings.total_iterations,
                     "error": f"{failures} consecutive segments made no progress"}
            heartbeat(root, **state)
            log(f"campaign failed: {state['error']}")
            return state


# ========================================================================================================
# CURVES: EVERY SEGMENT'S TENSORBOARD SCALARS IN ONE CSV
# ========================================================================================================
CURVE_COLUMNS = ("segment", "iteration", "tag", "value", "wall_time")


def export_curves(root: Path, out_csv: Path, *, reader=None) -> int:
    """Write every scalar the segments logged to one CSV (columns CURVE_COLUMNS); return the row count.

    `reader(segment_dir)` yields (tag, step, value, wall_time); the default reads TensorBoard event files. Steps
    are the trainer's absolute learner iteration, so segments line up without offsets. A step logged twice (a
    killed segment's last updates redone after resume) keeps the later segment's value.
    """
    reader = reader or _tensorboard_scalars
    rows: dict[tuple[str, int], tuple] = {}
    for segment in _segments(root):
        for tag, step, value, wall in reader(segment):
            rows[(tag, int(step))] = (segment.name, int(step), tag, float(value), float(wall))
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(CURVE_COLUMNS)
        for key in sorted(rows, key=lambda k: (k[0], k[1])):
            writer.writerow(rows[key])
    return len(rows)


def _tensorboard_scalars(segment: Path):
    """Yield (tag, step, value, wall_time) from a segment's TensorBoard event files."""
    if not any(segment.rglob("events.out.tfevents.*")):
        return
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    for events in sorted({p.parent for p in segment.rglob("events.out.tfevents.*")}):
        accumulator = EventAccumulator(str(events), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            for event in accumulator.Scalars(tag):
                yield tag, event.step, event.value, event.wall_time
