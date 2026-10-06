"""We turn one arm run's launcher outputs into step, episode and frame records whose every value traces to a file under the arm root."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np  # per-pixel intensity and saturation statistics
from PIL import Image  # PNG decode for size and channel count
from tqdm import tqdm  # progress over archived capture steps

from r2p_harness import pairs, schema, streams
from r2p_harness.knobs import knob_bool, knob_int

# launcher output names verified in the record-schemas fact report (agent0.md, Question Set 2) sections 1, 3 and 5
STATUS_FILE = "status.json"
MANIFEST_FILE = "manifest.json"
TELEMETRY_FILE = "telemetry.csv"
EPISODES_FILE = "episodes.csv"
FRAMES_FILE = "frames.jsonl"
TRANSITIONS_FILE = "transitions.jsonl"
FRAME_FILE = "frame.json"
CAPTURE_DIR_GLOB = "group2_capture_*"
SIBLING_STORAGE_DIR = "group2_capture"
# README section 4: an arm root is <attempt_root>/pairs/<pair_id>/<arm>, and image paths are relative to the attempt root
PAIRS_DIR = "pairs"
# README section 5: replay rows are the archived capture-step subset of the source arm's rows relabeled
REPLAY_MODE = "replay"
# README section 6: the six commanded columns and the thirteen state columns of jwst-telemetry-v6
ACTION_COLUMNS = (
    "commanded_force_x_normalized", "commanded_force_y_normalized", "commanded_force_z_normalized",
    "commanded_torque_x_normalized", "commanded_torque_y_normalized", "commanded_torque_z_normalized",
)
STATE_COLUMNS = (
    "position_x_m", "position_y_m", "position_z_m",
    "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w",
    "linear_velocity_x_mps", "linear_velocity_y_mps", "linear_velocity_z_mps",
    "angular_velocity_x_radps", "angular_velocity_y_radps", "angular_velocity_z_radps",
)
# frame.json true_state keys in the order that lines up with STATE_COLUMNS (agent0.md, Question Set 2, section 3.4 key 16)
TRUE_STATE_KEYS = (("position_m", 3), ("quaternion_xyzw", 4), ("linear_velocity_mps", 3), ("angular_velocity_radps", 3))
# renderer label, frame.json settings section, frame.json image path key (agent0.md, Question Set 2, section 3.4 keys 32, 33, 43, 44)
RENDERERS = (("rasterized", "realtime", "realtime_rgb"), ("path_traced", "pathtraced", "pathtraced_rgb"))
FRAME_REQUIRED_KEYS = ("frame_id", "episode_id", "control_step", "sim_time_s", "freeze_check", "factory_sha256", "true_state", "realtime_rgb", "pathtraced_rgb")
# frames.jsonl is one row per committed frame and transitions.jsonl one row per captured frame (agent0.md, Question Set 2, section 3 line 111)
COMMITTED_REQUIRED_KEYS = ("frame_id", "episode_id", "control_step")
TRANSITION_REQUIRED_KEYS = ("frame_id", "episode_id", "control_step", "commanded_action")
# frame.json and frames.jsonl name the capture stream folder as run_id and the archive folder as episode_key (agent0.md, Question Set 2, section 3.4 keys 40 to 42 and section 5)
ARCHIVE_RUN_ID_KEY = "run_id"
ARCHIVE_EPISODE_KEY = "episode_key"
IMAGE_STORAGE_KEY = "image_storage"
ARCHIVE_SELECTED_KEY = "archive_selected"
_STEP_DIR = re.compile(r"^step_(\d+)$")
_EPISODE_DIR = re.compile(r"^episode_\d+_[0-9a-f]{32}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_TELEMETRY_PREFIX = ("pair_id", "arm", "mode", "action_digest", "state_digest")
_EPISODE_PREFIX = ("pair_id", "arm", "mode")


def find_run_dir(arm_root) -> dict:
    """We locate the launcher's metrics files, the capture stream folder and every archived step folder under ARM_ROOT, whatever layout the run used, refusing an archive that belongs to another run."""
    root = Path(arm_root)
    if not root.is_dir():
        raise FileNotFoundError(f"find_run_dir: arm root {root} is not a directory")
    print(f"find_run_dir scanning arm_root={root} for {STATUS_FILE}, hidden folders skipped", flush=True)
    statuses = _find_files(root, STATUS_FILE)
    if len(statuses) != 1:
        raise ValueError(f"find_run_dir: expected exactly one {STATUS_FILE} under {root}, detected {len(statuses)}: {[p.as_posix() for p in statuses]}")
    status_path = statuses[0]
    metrics = status_path.parent
    layout = _classify_layout(root, metrics)
    missing = [name for name in (MANIFEST_FILE, TELEMETRY_FILE, EPISODES_FILE) if not (metrics / name).is_file()]
    if missing:
        raise FileNotFoundError(f"find_run_dir: metrics directory {metrics} lacks {missing}; expected {[MANIFEST_FILE, TELEMETRY_FILE, EPISODES_FILE]}")
    status = _load_json(status_path)
    manifest = _load_json(metrics / MANIFEST_FILE)
    run_id = status.get("run_id")
    if run_id is None or manifest.get("run_id") != run_id:
        raise ValueError(f"find_run_dir: run_id disagrees, {STATUS_FILE} says {run_id!r} and {MANIFEST_FILE} says {manifest.get('run_id')!r} under {metrics}")
    capture_runtime = (manifest.get("runtime") or {}).get("group2_capture")
    capture_dirs = sorted(p for p in metrics.glob(CAPTURE_DIR_GLOB) if p.is_dir())
    if len(capture_dirs) != 1:
        raise ValueError(f"find_run_dir: expected exactly one {CAPTURE_DIR_GLOB} folder under {metrics}, detected {len(capture_dirs)} {[p.name for p in capture_dirs]}; manifest runtime.group2_capture={capture_runtime!r}; a run without capture outputs yields no frame records")
    capture_dir = capture_dirs[0]
    recorded_output = (capture_runtime or {}).get("output")
    if recorded_output and Path(recorded_output).name != capture_dir.name:
        raise ValueError(f"find_run_dir: capture folder {capture_dir.name} differs from manifest runtime.group2_capture.output {recorded_output}")
    stream_missing = [name for name in (FRAMES_FILE, TRANSITIONS_FILE) if not (capture_dir / name).is_file()]
    if stream_missing:
        raise FileNotFoundError(f"find_run_dir: capture folder {capture_dir} lacks {stream_missing}")
    storage_root = _resolve_storage_root(metrics, status, capture_runtime)
    print(f"find_run_dir scanning storage_root={storage_root} for episode_*/step_* archive folders", flush=True)
    step_dirs = _find_step_dirs(storage_root)
    if not step_dirs:
        raise ValueError(f"find_run_dir: storage root {storage_root} holds no episode_*/step_* archive folder; status state={status.get('state')!r} saved_rows={status.get('saved_rows')!r}")
    no_frame = [d.as_posix() for d in step_dirs if not (d / FRAME_FILE).is_file()]
    if no_frame:
        raise FileNotFoundError(f"find_run_dir: {len(no_frame)} archived step folders lack {FRAME_FILE}: {no_frame}")
    _check_archive_identity(step_dirs, capture_dir.name, storage_root)
    archive_layout = "mode" if any(d.parent.parent.name.startswith("mode_") for d in step_dirs) else "flat"
    run = {
        "arm_root": root,
        "layout": layout,
        "metrics": metrics,
        "status": status_path,
        "manifest": metrics / MANIFEST_FILE,
        "telemetry": metrics / TELEMETRY_FILE,
        "episodes": metrics / EPISODES_FILE,
        "capture_dir": capture_dir,
        "frames": capture_dir / FRAMES_FILE,
        "transitions": capture_dir / TRANSITIONS_FILE,
        "storage_root": storage_root,
        "archive_layout": archive_layout,
        "episode_dirs": sorted({d.parent for d in step_dirs}),
        "step_dirs": step_dirs,
        "run_id": run_id,
        "capture_run_id": capture_dir.name,
        "state": status.get("state"),
        "saved_rows": status.get("saved_rows"),
    }
    print(f"find_run_dir arm_root={root} layout={layout} run_id={run_id} state={run['state']} saved_rows={run['saved_rows']} metrics={metrics} capture_dir={capture_dir.name} storage_root={storage_root} archive_layout={archive_layout} episodes={len(run['episode_dirs'])} steps={len(step_dirs)}", flush=True)
    return run


def read_csv_rows(path) -> list[dict]:
    """We read a launcher CSV into one dict per row, keeping every cell as the exact string the launcher wrote."""
    return _read_csv(Path(path))[1]


def read_jsonl(path) -> list[dict]:
    """We read one JSON object per line, refusing a line that is not an object."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"read_jsonl: no file at {source}")
    print(f"read_jsonl reading path={source} bytes={source.stat().st_size}", flush=True)
    rows = []
    with open(source, encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"read_jsonl: {source} line {number} is not JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"read_jsonl: {source} line {number} is a {type(obj).__name__}, expected an object")
            rows.append(obj)
    print(f"read_jsonl path={source} rows={len(rows)} bytes={source.stat().st_size}", flush=True)
    return rows


def action_digest(row: dict) -> str:
    """We digest the six commanded normalized force and torque strings of a telemetry row."""
    return _digest_columns(row, ACTION_COLUMNS, "action_digest")


def state_digest(row: dict) -> str:
    """We digest the position, quaternion, linear velocity and angular velocity strings of a telemetry row."""
    return _digest_columns(row, STATE_COLUMNS, "state_digest")


def step_records(pair_id: str, arm: str, mode: str, run: dict) -> list[dict]:
    """We return one step record per telemetry row, or per archived capture step in replay mode, prefixing the pair, arm, mode and the two digests and keeping the launcher's cell strings."""
    _check_labels(pair_id, arm, mode, "step_records")
    started = time.monotonic()
    print(f"step_records start pair_id={pair_id} arm={arm} mode={mode} telemetry={run['telemetry']} status_saved_rows={run.get('saved_rows')!r}", flush=True)
    expected = schema.columns("step_records")[len(_TELEMETRY_PREFIX):]
    header, rows = _read_csv(run["telemetry"])
    if header != expected:
        raise ValueError(f"step_records: telemetry header of {run['telemetry']} has {len(header)} columns and differs from the {len(expected)} schema columns; detected {header} configured {expected}")
    if not rows:
        raise ValueError(f"step_records: {run['telemetry']} has a header and no rows; status saved_rows={run.get('saved_rows')!r}")
    saved_rows = run.get("saved_rows")
    if saved_rows is not None and int(saved_rows) != len(rows):
        raise ValueError(f"step_records: {run['telemetry']} holds {len(rows)} rows but {STATUS_FILE} saved_rows={saved_rows}")
    selected = _replay_step_subset(rows, run) if mode == REPLAY_MODE else rows
    records = []
    for row in selected:
        records.append({"pair_id": pair_id, "arm": arm, "mode": mode, "action_digest": action_digest(row), "state_digest": state_digest(row), **row})
    schema.validate_table("step_records", records)
    episodes = sorted({r["episode_id"] for r in records}, key=int)
    print(f"step_records pair_id={pair_id} arm={arm} mode={mode} rows={len(records)} episodes={episodes} first_step={records[0]['step']} last_step={records[-1]['step']} source={run['telemetry']} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    return records


def episode_records(pair_id: str, arm: str, mode: str, run: dict) -> list[dict]:
    """We return one episode record per episodes.csv row, or per episode owning an archived capture step in replay mode, prefixing the pair, arm and mode and keeping the launcher's cell strings."""
    _check_labels(pair_id, arm, mode, "episode_records")
    started = time.monotonic()
    print(f"episode_records start pair_id={pair_id} arm={arm} mode={mode} episodes={run['episodes']} status_state={run.get('state')!r}", flush=True)
    expected = schema.columns("episode_records")[len(_EPISODE_PREFIX):]
    header, rows = _read_csv(run["episodes"])
    if header != expected:
        raise ValueError(f"episode_records: episodes header of {run['episodes']} has {len(header)} columns and differs from the {len(expected)} schema columns; detected {header} configured {expected}")
    if not rows:
        raise ValueError(f"episode_records: {run['episodes']} has a header and no rows; status state={run.get('state')!r}")
    selected = _replay_episode_subset(rows, run) if mode == REPLAY_MODE else rows
    records = [{"pair_id": pair_id, "arm": arm, "mode": mode, **row} for row in selected]
    schema.validate_table("episode_records", records)
    print(f"episode_records pair_id={pair_id} arm={arm} mode={mode} rows={len(records)} episode_ids={[r['episode_id'] for r in records]} statuses={[r['episode_status'] for r in records]} source={run['episodes']} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    return records


def frame_records(pair_id: str, arm: str, mode: str, run: dict, settings: dict, image_root=None) -> list[dict]:
    """We return two frame records per committed capture step, one per renderer, with image digests, sizes, intensity statistics and the telemetry and action cross-links, refusing a capture whose archive and streams disagree."""
    _check_labels(pair_id, arm, mode, "frame_records")
    if not isinstance(settings, dict):
        raise ValueError(f"frame_records expects a settings dict, detected {type(settings).__name__}")
    for key in ("resolution_w", "resolution_h", "pt_spp"):
        if key not in settings:
            raise ValueError(f"frame_records: settings lacks {key!r}; detected keys {sorted(settings)}")
    configured_size = (int(settings["resolution_w"]), int(settings["resolution_h"]))
    configured_spp = int(settings["pt_spp"])
    relative_root, root_source = (Path(image_root), "given") if image_root is not None else _default_image_root(run, pair_id, arm)
    image_stats = knob_bool("R2P_IMAGE_STATS", True)
    saturation_level = knob_int("R2P_SATURATION_LEVEL", 250)
    started = time.monotonic()
    print(f"frame_records start pair_id={pair_id} arm={arm} mode={mode} archived_steps={len(run['step_dirs'])} configured_resolution={configured_size[0]}x{configured_size[1]} configured_pt_spp={configured_spp} image_stats={image_stats} saturation_level={saturation_level} image_root={relative_root} image_root_source={root_source}", flush=True)
    _, telemetry_rows = _read_csv(run["telemetry"])
    if not telemetry_rows:
        raise ValueError(f"frame_records: {run['telemetry']} has a header and no rows, so no frame can be matched to a telemetry step; status saved_rows={run.get('saved_rows')!r}")
    by_step = {}
    for row in telemetry_rows:
        key = (str(row["episode_id"]), int(row["step"]))
        if key in by_step:
            raise ValueError(f"frame_records: telemetry {run['telemetry']} repeats episode_id={key[0]} step={key[1]}")
        by_step[key] = row
    committed = _committed_frames(run)
    transitions = _transitions_by_frame(run, committed)
    archived = _archived_frames(run, committed)
    records = []
    total_bytes = 0
    print(f"frame_records hashing and decoding {len(RENDERERS) * len(archived)} images under {run['storage_root']}", flush=True)
    for step_dir, frame in tqdm(archived, desc=f"frame_records {arm}", unit="step"):
        # episode_id keeps the launcher's string form so the three tables of one arm share one key type in memory and on disk
        frame_id, episode_id, control_step = int(frame["frame_id"]), str(frame["episode_id"]), int(frame["control_step"])
        transition = transitions[frame_id]
        if str(transition["episode_id"]) != episode_id or int(transition["control_step"]) != control_step:
            raise ValueError(f"frame_records: transition frame_id={frame_id} names episode_id={transition['episode_id']} control_step={transition['control_step']} but frame.json names {episode_id} {control_step}")
        recorded_resolution = frame.get("resolution")
        if recorded_resolution is not None and tuple(int(v) for v in recorded_resolution) != configured_size:
            raise ValueError(f"frame_records: {step_dir / FRAME_FILE} records resolution {recorded_resolution}, configured {list(configured_size)}")
        match = _telemetry_step_match(frame, by_step, episode_id, control_step, step_dir)
        next_digest = _next_action_digest(transition, step_dir, by_step, episode_id, control_step)
        for label, section_key, path_key in RENDERERS:
            section = frame.get(section_key)
            if section is not None and not isinstance(section, dict):
                raise ValueError(f"frame_records: {step_dir / FRAME_FILE} key {section_key!r} is {type(section).__name__}, expected an object")
            code_name = str(section["renderer"]) if section and "renderer" in section else ""
            expected_code = pairs.RENDERER_CODE_NAMES[label]
            if code_name and code_name != expected_code:
                print(f"frame_records notice step_dir={step_dir.name} renderer_label={label} frame.json renderer={code_name!r} differs from the planned token {expected_code!r}; recording the frame.json value", flush=True)
            spp = ""
            if section_key == "pathtraced" and section and "samples_per_pixel" in section:
                spp = int(section["samples_per_pixel"])
                if spp != configured_spp:
                    raise ValueError(f"frame_records: {step_dir / FRAME_FILE} records pathtraced.samples_per_pixel={spp}, configured pt_spp={configured_spp}")
            image_path = step_dir / Path(str(frame[path_key])).name
            if not image_path.is_file():
                raise FileNotFoundError(f"frame_records: image {image_path} named by {path_key} in {step_dir / FRAME_FILE} is missing")
            image = _image_facts(image_path, image_stats, saturation_level)
            if (image["width"], image["height"]) != configured_size:
                raise ValueError(f"frame_records: {image_path} decodes to {image['width']}x{image['height']}, configured {configured_size[0]}x{configured_size[1]}")
            total_bytes += image["bytes"]
            records.append({
                "pair_id": pair_id,
                "arm": arm,
                "mode": mode,
                "episode_id": episode_id,
                "control_step": control_step,
                "frame_id": frame_id,
                "sim_time_s": frame["sim_time_s"],
                "renderer_label": label,
                "renderer_code_name": code_name,
                "image_path": os.path.relpath(image_path.as_posix(), relative_root.as_posix()),
                "image_bytes": image["bytes"],
                "image_sha256": image["sha256"],
                "width": image["width"],
                "height": image["height"],
                "channels": image["channels"],
                "mean_intensity": image["mean_intensity"],
                "saturated_fraction": image["saturated_fraction"],
                "freeze_check": str(frame["freeze_check"]),
                "factory_sha256": str(frame["factory_sha256"]),
                "inspector_spec_sha256": str(frame.get("inspector_spec_sha256") or ""),
                "samples_per_pixel": spp,
                "telemetry_step_match": match,
                "next_action_digest": next_digest,
            })
        print(f"frame_records step={control_step} episode_id={episode_id} frame_id={frame_id} freeze_check={frame['freeze_check']} telemetry_step_match={match!r} next_action_digest={next_digest} rt_sha={records[-2]['image_sha256'][:16]} pt_sha={records[-1]['image_sha256'][:16]} rt_mean={records[-2]['mean_intensity']} pt_mean={records[-1]['mean_intensity']} size={records[-1]['width']}x{records[-1]['height']}x{records[-1]['channels']}", flush=True)
    schema.validate_table("frame_records", records)
    if len(records) != len(RENDERERS) * len(committed):
        raise ValueError(f"frame_records: built {len(records)} rows but {run['frames']} commits {len(committed)} frames, expected {len(RENDERERS) * len(committed)} rows")
    print(f"frame_records done pair_id={pair_id} arm={arm} mode={mode} steps={len(archived)} rows={len(records)} image_bytes={total_bytes} committed_frames={len(committed)} transitions={len(transitions)} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    return records


def _find_files(root: Path, name: str) -> list[Path]:
    """We walk ROOT, skipping hidden directories, and return every file called NAME."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if name in filenames:
            found.append(Path(dirpath) / name)
    return sorted(found)


def _classify_layout(root: Path, metrics: Path) -> str:
    """We name the layout the metrics directory sits in: harness, flat, nested or other."""
    parts = metrics.relative_to(root).parts
    if len(parts) == 3 and parts[0] == "run" and parts[2] == "metrics":
        return "harness"
    if parts == ("metrics",):
        return "flat"
    if len(parts) == 3 and parts[0] == "metrics" and parts[2] == "metrics":
        return "nested"
    return "other"


def _resolve_storage_root(metrics: Path, status: dict, capture_runtime: dict | None) -> Path:
    """We use the README section 4 sibling group2_capture when it exists, else the root the run recorded, refusing recorded roots that disagree with each other."""
    sibling = metrics.parent / SIBLING_STORAGE_DIR
    recorded = [("status.image_root", status.get("image_root")), ("manifest.image_storage_root", (capture_runtime or {}).get("image_storage_root"))]
    recorded_existing = [(label, Path(p)) for label, p in recorded if p and Path(p).is_dir()]
    if sibling.is_dir():
        chosen_label, chosen = "sibling", sibling
        # a copied arm root keeps the original absolute roots in status.json and manifest.json; the archive identity check decides whether the sibling is this run's archive
        elsewhere = [(label, str(p)) for label, p in recorded_existing if p.resolve() != sibling.resolve()]
        if elsewhere:
            print(f"find_run_dir notice storage_root sibling={sibling} is used while recorded roots {elsewhere} resolve elsewhere; the archive identity check confirms the sibling belongs to this run", flush=True)
    else:
        if not recorded_existing:
            raise FileNotFoundError(f"find_run_dir: no image storage root exists; sibling {sibling} is absent and the recorded roots {[(label, str(p)) for label, p in recorded]} do not exist")
        chosen_label, chosen = recorded_existing[0]
        for label, path in recorded_existing[1:]:
            if path.resolve() != chosen.resolve():
                raise ValueError(f"find_run_dir: recorded storage roots disagree, {chosen_label}={chosen} resolves to {chosen.resolve()} but {label}={path} resolves to {path.resolve()}")
    print(f"find_run_dir storage_root={chosen} via={chosen_label} sibling={sibling} recorded={[(label, str(p)) for label, p in recorded]}", flush=True)
    return chosen


def _check_archive_identity(step_dirs: list[Path], capture_run_id: str, storage_root: Path) -> None:
    """We refuse an archive whose frame.json names another capture stream or another episode folder than the one it sits in, so a foreign or mixed archive is never read as this run's."""
    print(f"find_run_dir checking {len(step_dirs)} archived {FRAME_FILE} files under {storage_root} name capture stream {capture_run_id} and their own episode folder", flush=True)
    foreign, misplaced, unnamed = [], [], []
    for step_dir in step_dirs:
        frame = _load_json(step_dir / FRAME_FILE)
        recorded_run = frame.get(ARCHIVE_RUN_ID_KEY)
        recorded_episode = frame.get(ARCHIVE_EPISODE_KEY)
        if recorded_run is None or recorded_episode is None:
            unnamed.append((step_dir.as_posix(), sorted(frame)))
            continue
        if str(recorded_run) != capture_run_id:
            foreign.append((step_dir.as_posix(), str(recorded_run)))
        if str(recorded_episode) != step_dir.parent.name:
            misplaced.append((step_dir.as_posix(), str(recorded_episode)))
    if unnamed:
        raise ValueError(f"find_run_dir: {len(unnamed)} of {len(step_dirs)} archived {FRAME_FILE} files lack {ARCHIVE_RUN_ID_KEY!r} or {ARCHIVE_EPISODE_KEY!r}, so the archive cannot be tied to capture stream {capture_run_id}: {unnamed}")
    if foreign:
        raise ValueError(f"find_run_dir: {len(foreign)} of {len(step_dirs)} archived {FRAME_FILE} files under {storage_root} name a run_id other than the capture folder {capture_run_id}, so the storage root holds another run's archive: {foreign}")
    if misplaced:
        raise ValueError(f"find_run_dir: {len(misplaced)} of {len(step_dirs)} archived {FRAME_FILE} files sit in an episode folder other than their episode_key: {misplaced}")
    print(f"find_run_dir archive identity ok steps={len(step_dirs)} capture_run_id={capture_run_id} episode_folders={sorted({d.parent.name for d in step_dirs})}", flush=True)


def _find_step_dirs(storage_root: Path) -> list[Path]:
    """We collect every episode_*/step_* folder under STORAGE_ROOT, flat or under mode_N, skipping the hidden live cache."""
    found = []
    for dirpath, dirnames, _ in os.walk(storage_root, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        here = Path(dirpath)
        if _EPISODE_DIR.match(here.name):
            for d in dirnames:
                if _STEP_DIR.match(d):
                    found.append(here / d)
    return sorted(found, key=lambda p: (p.parent.as_posix(), int(_STEP_DIR.match(p.name).group(1))))


def _load_json(path: Path) -> dict:
    """We load one JSON document and refuse anything but an object."""
    with open(path, encoding="utf-8") as fh:
        obj = json.load(fh)
    if not isinstance(obj, dict):
        raise ValueError(f"{path} holds a {type(obj).__name__}, expected a JSON object")
    return obj


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    """We read a CSV header and rows as strings, refusing a missing header or a row whose length differs from it."""
    if not path.is_file():
        raise FileNotFoundError(f"read_csv_rows: no file at {path}")
    print(f"read_csv_rows reading path={path} bytes={path.stat().st_size}", flush=True)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise ValueError(f"read_csv_rows: {path} has no header row")
        rows = []
        for number, values in enumerate(reader, start=2):
            if len(values) != len(header):
                raise ValueError(f"read_csv_rows: {path} line {number} has {len(values)} cells, header has {len(header)}")
            rows.append(dict(zip(header, values)))
    print(f"read_csv_rows path={path} columns={len(header)} rows={len(rows)} bytes={path.stat().st_size}", flush=True)
    return header, rows


def _digest_columns(row: dict, columns: tuple, name: str) -> str:
    """We digest the pipe-joined original strings of COLUMNS taken from ROW."""
    if not isinstance(row, dict):
        raise ValueError(f"{name} expects a dict row, detected {type(row).__name__}")
    missing = [c for c in columns if c not in row]
    if missing:
        raise ValueError(f"{name}: row lacks columns {missing}; detected {sorted(row)}")
    return _digest_values([row[c] for c in columns])


def _digest_values(values: list) -> str:
    """We digest the pipe-joined string forms of VALUES, which for CSV cells are the launcher's own strings."""
    return streams.digest16("|".join(str(v) for v in values))


def _check_labels(pair_id: str, arm: str, mode: str, name: str) -> None:
    """We refuse a malformed pair id, an unknown arm or an unknown mode before reading any file."""
    if not isinstance(pair_id, str) or not _HEX16.match(pair_id):
        raise ValueError(f"{name} expects a 16 hex pair_id, detected {pair_id!r}")
    if arm not in pairs.ARMS:
        raise ValueError(f"{name} expects arm in {pairs.ARMS}, detected {arm!r}")
    allowed_modes = schema.enum_values("mode")
    if mode not in allowed_modes:
        raise ValueError(f"{name} expects mode in {allowed_modes}, detected {mode!r}")


def _committed_frames(run: dict) -> dict[int, dict]:
    """We index frames.jsonl by frame_id, refusing a row without the cross-check keys or a frame_id committed twice."""
    committed, rows_by_id = {}, {}
    for number, row in enumerate(read_jsonl(run["frames"]), start=1):
        missing = [k for k in COMMITTED_REQUIRED_KEYS if k not in row]
        if missing:
            raise ValueError(f"frame_records: {run['frames']} row {number} lacks {missing}; detected keys {sorted(row)}")
        frame_id = int(row["frame_id"])
        if frame_id in committed:
            raise ValueError(f"frame_records: {run['frames']} commits frame_id={frame_id} twice, at rows {rows_by_id[frame_id]} and {number}")
        committed[frame_id] = row
        rows_by_id[frame_id] = number
    if not committed:
        raise ValueError(f"frame_records: {run['frames']} commits no frame; a run with capture on never yields zero frames")
    print(f"frame_records committed_frames={len(committed)} frame_ids={sorted(committed)} control_steps={[int(committed[f]['control_step']) for f in sorted(committed)]} source={run['frames']}", flush=True)
    return committed


def _transitions_by_frame(run: dict, committed: dict[int, dict]) -> dict[int, dict]:
    """We index transitions.jsonl by frame_id and refuse a stream that does not name exactly the committed frames."""
    transitions = {}
    for number, tr in enumerate(read_jsonl(run["transitions"]), start=1):
        missing = [k for k in TRANSITION_REQUIRED_KEYS if k not in tr]
        if missing:
            raise ValueError(f"frame_records: {run['transitions']} row {number} lacks {missing}")
        frame_id = int(tr["frame_id"])
        if frame_id in transitions:
            raise ValueError(f"frame_records: {run['transitions']} repeats frame_id={frame_id}")
        transitions[frame_id] = tr
    without_transition = sorted(set(committed) - set(transitions))
    without_frame = sorted(set(transitions) - set(committed))
    if without_transition or without_frame:
        raise ValueError(f"frame_records: {run['transitions']} lists frame_ids {sorted(transitions)} while {run['frames']} commits {sorted(committed)}; committed frames with no transition row {without_transition}, transition rows with no committed frame {without_frame}")
    print(f"frame_records transitions={len(transitions)} frame_ids={sorted(transitions)} source={run['transitions']}", flush=True)
    return transitions


def _archived_frames(run: dict, committed: dict[int, dict]) -> list[tuple[Path, dict]]:
    """We load every archived frame.json and refuse an archive that disagrees with frames.jsonl in either direction, so a pruned or partially archived capture is never exported as complete."""
    step_dirs = run["step_dirs"]
    print(f"frame_records loading {len(step_dirs)} {FRAME_FILE} files under {run['storage_root']} to cross-check {len(committed)} committed frames of {run['frames']}", flush=True)
    archived, by_id, by_key = [], {}, {}
    for step_dir in step_dirs:
        frame = _load_json(step_dir / FRAME_FILE)
        missing = [k for k in FRAME_REQUIRED_KEYS if k not in frame]
        if missing:
            raise ValueError(f"frame_records: {step_dir / FRAME_FILE} lacks {missing}")
        frame_id = int(frame["frame_id"])
        key = (str(frame["episode_id"]), int(frame["control_step"]))
        if frame_id in by_id:
            raise ValueError(f"frame_records: archived steps {by_id[frame_id]} and {step_dir} both record frame_id={frame_id}")
        if key in by_key:
            raise ValueError(f"frame_records: archived steps {by_key[key]} and {step_dir} both record episode_id={key[0]} control_step={key[1]}")
        by_id[frame_id], by_key[key] = step_dir, step_dir
        row = committed.get(frame_id)
        if row is None:
            raise ValueError(f"frame_records: frame_id={frame_id} of {step_dir} is absent from {run['frames']}, which commits frame_ids {sorted(committed)}")
        committed_key = (str(row["episode_id"]), int(row["control_step"]))
        if committed_key != key:
            raise ValueError(f"frame_records: frame_id={frame_id} of {step_dir} names episode_id={key[0]} control_step={key[1]} but {run['frames']} commits it as episode_id={committed_key[0]} control_step={committed_key[1]}")
        archived.append((step_dir, frame))
    unarchived = sorted(set(committed) - set(by_id))
    if unarchived:
        detail = [(frame_id, int(committed[frame_id]["control_step"]), _archive_selected(committed[frame_id])) for frame_id in unarchived]
        raise ValueError(f"frame_records: {run['frames']} commits {len(committed)} frames but the archive under {run['storage_root']} holds {len(by_id)}; committed frames with no archived step folder as (frame_id, control_step, archive_selected): {detail}; a pruned or partially archived capture cannot be exported as complete")
    print(f"frame_records archive ok archived={len(archived)} committed={len(committed)} frame_ids={sorted(by_id)} control_steps={[k[1] for k in sorted(by_key, key=lambda k: (int(k[0]), k[1]))]}", flush=True)
    return archived


def _archive_selected(row: dict):
    """We read the archive_selected flag a frames.jsonl row carries in its image_storage block, or None when the row lacks it."""
    storage = row.get(IMAGE_STORAGE_KEY)
    return storage.get(ARCHIVE_SELECTED_KEY) if isinstance(storage, dict) else None


def _telemetry_step_match(frame: dict, by_step: dict, episode_id: str, control_step: int, step_dir: Path) -> str:
    """We compare the frame's true_state with the telemetry row of the same step by exact float equality, or leave the cell empty at step 0 where no row exists."""
    true_state = frame["true_state"]
    expected_keys = [k for k, _ in TRUE_STATE_KEYS]
    missing = [k for k in expected_keys if k not in true_state]
    if missing:
        raise ValueError(f"frame_records: {step_dir / FRAME_FILE} true_state lacks {missing}")
    if control_step < 1:
        print(f"frame_records step={control_step} has no telemetry row (rows start at step 1); telemetry_step_match left empty", flush=True)
        return ""
    row = by_step.get((episode_id, control_step))
    if row is None:
        raise ValueError(f"frame_records: no telemetry row for episode_id={episode_id} step={control_step} named by {step_dir / FRAME_FILE}; telemetry holds steps {min(k[1] for k in by_step)}..{max(k[1] for k in by_step)}")
    frame_values = []
    for key, size in TRUE_STATE_KEYS:
        values = list(true_state[key])
        if len(values) != size:
            raise ValueError(f"frame_records: {step_dir / FRAME_FILE} true_state.{key} has {len(values)} components, expected {size}")
        frame_values.extend(values)
    telemetry_values = [row[c] for c in STATE_COLUMNS]
    mismatched = [c for c, a, b in zip(STATE_COLUMNS, frame_values, telemetry_values) if float(a) != float(b)]
    if mismatched:
        print(f"frame_records step={control_step} telemetry_step_match=false differing_columns={mismatched}", flush=True)
    return "false" if mismatched else "true"


def _next_action_digest(transition: dict, step_dir: Path, by_step: dict, episode_id: str, control_step: int) -> str:
    """We digest the commanded action of the transition row after checking it is the action telemetry row control_step + 1 records, so the digest joins to that row's action_digest."""
    action = transition["commanded_action"]
    frame_id = transition["frame_id"]
    if not isinstance(action, list) or len(action) != 1 or not isinstance(action[0], list) or len(action[0]) != len(ACTION_COLUMNS):
        shape = (len(action), len(action[0]) if action and isinstance(action[0], list) else None) if isinstance(action, list) else type(action).__name__
        raise ValueError(f"frame_records: transition frame_id={frame_id} for {step_dir} has commanded_action shape {shape}, expected (1, {len(ACTION_COLUMNS)})")
    next_step = control_step + 1
    recorded_next = transition.get("next_telemetry")
    if isinstance(recorded_next, dict) and "step" in recorded_next and int(recorded_next["step"]) != next_step:
        raise ValueError(f"frame_records: transition frame_id={frame_id} for {step_dir} names next_telemetry.step={recorded_next['step']}, expected control_step + 1 = {next_step}")
    row = by_step.get((episode_id, next_step))
    if row is None:
        raise ValueError(f"frame_records: transition frame_id={frame_id} for {step_dir} needs telemetry row episode_id={episode_id} step={next_step}, which is absent; telemetry holds steps {min(k[1] for k in by_step)}..{max(k[1] for k in by_step)}")
    telemetry_values = [row[c] for c in ACTION_COLUMNS]
    differing = [(c, a, b) for c, a, b in zip(ACTION_COLUMNS, action[0], telemetry_values) if float(a) != float(b)]
    if differing:
        raise ValueError(f"frame_records: transition frame_id={frame_id} commanded_action differs from telemetry row step={next_step} in {[c for c, _, _ in differing]}: transition versus telemetry {differing}")
    digest = _digest_values(action[0])
    telemetry_digest = _digest_values(telemetry_values)
    if digest != telemetry_digest:
        raise ValueError(f"frame_records: transition frame_id={frame_id} commanded_action digests to {digest} but telemetry row step={next_step} action_digest is {telemetry_digest}; the floats are equal so the string forms differ, transition {[str(v) for v in action[0]]} telemetry {telemetry_values}")
    return digest


def _captured_steps(run: dict) -> list[tuple[str, int]]:
    """We list the (episode_id, control_step) of every archived capture step once the archive and frames.jsonl agree, the steps a replay has images for."""
    archived = _archived_frames(run, _committed_frames(run))
    captured = [(str(frame["episode_id"]), int(frame["control_step"])) for _, frame in archived]
    return sorted(captured, key=lambda k: (int(k[0]), k[1]))


def _replay_step_subset(rows: list[dict], run: dict) -> list[dict]:
    """We keep the telemetry rows whose step is an archived capture step, the rows a replay pair renders, refusing a subset that misses a captured step or is empty."""
    captured = _captured_steps(run)
    # step 0 is the reset state and has no telemetry row, because telemetry steps start at 1
    wanted = {key for key in captured if key[1] >= 1}
    kept = [row for row in rows if (str(row["episode_id"]), int(row["step"])) in wanted]
    unmatched = sorted(wanted - {(str(r["episode_id"]), int(r["step"])) for r in kept})
    if unmatched:
        raise ValueError(f"step_records replay: archived capture steps {unmatched} have no telemetry row in {run['telemetry']}; telemetry holds steps {rows[0]['step']}..{rows[-1]['step']}")
    if not kept:
        raise ValueError(f"step_records replay: no archived capture step at or above step 1 under {run['storage_root']}; captured {captured}, so a replay has no telemetry row to relabel")
    print(f"step_records replay subset captured_steps={captured} kept_rows={len(kept)} of {len(rows)} telemetry rows", flush=True)
    return kept


def _replay_episode_subset(rows: list[dict], run: dict) -> list[dict]:
    """We keep the episode rows that own at least one archived capture step, refusing a captured episode absent from episodes.csv."""
    episodes = {key[0] for key in _captured_steps(run)}
    kept = [row for row in rows if str(row["episode_id"]) in episodes]
    missing = sorted(episodes - {str(r["episode_id"]) for r in kept}, key=int)
    if missing:
        raise ValueError(f"episode_records replay: archived capture episodes {missing} are absent from {run['episodes']}, which lists {[r['episode_id'] for r in rows]}")
    print(f"episode_records replay subset captured_episodes={sorted(episodes, key=int)} kept_rows={len(kept)} of {len(rows)} episode rows", flush=True)
    return kept


def _default_image_root(run: dict, pair_id: str, arm: str) -> tuple[Path, str]:
    """We make image paths relative to the attempt root when the arm root follows the README layout pairs/<pair_id>/<arm>, else to the arm root itself."""
    arm_root = Path(run["arm_root"])
    if arm_root.name == arm and arm_root.parent.name == pair_id and arm_root.parent.parent.name == PAIRS_DIR:
        return arm_root.parent.parent.parent, "attempt_root"
    return arm_root, "arm_root"


def _image_facts(path: Path, image_stats: bool, saturation_level: int) -> dict:
    """We hash and decode one PNG once, returning its byte count, digest, size, channel count and optional intensity statistics."""
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        width, height = im.size
        bands = im.getbands()
        mean_intensity, saturated_fraction = "", ""
        if image_stats:
            array = np.asarray(im)
            # saturation and mean are measured over the colour channels only; an alpha channel is ignored
            colour = array[..., :3] if array.ndim == 3 else array[..., np.newaxis]
            mean_intensity = float(colour.mean())
            saturated_fraction = float(np.all(colour >= saturation_level, axis=-1).mean())
    return {"bytes": len(data), "sha256": sha, "width": int(width), "height": int(height), "channels": len(bands), "mean_intensity": mean_intensity, "saturated_fraction": saturated_fraction}
