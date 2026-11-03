"""We turn one arm run's launcher outputs into step, episode and frame records whose every value traces to a file under the arm root."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np  # per-pixel intensity and saturation statistics
from PIL import Image  # PNG decode for size and channel count
from tqdm import tqdm  # progress over archived capture steps

from r2p_harness import base, pairs, schema, streams
from r2p_harness.knobs import knob_bool, knob_int

# the run anchors and the two capture stream files are base facts held in base.py; every other run path comes from base.output_map
STATUS_FILE = base.STATUS_FILE
MANIFEST_FILE = base.MANIFEST_FILE
FRAMES_FILE = base.FRAMES_FILE
TRANSITIONS_FILE = base.TRANSITIONS_FILE
# O autonomous/evaluation/recorder.py:346-347 / N :382-383: the table basenames the recorder writes, kept for callers that still build the path by name while this module reads both through base.output_map
TELEMETRY_FILE = "telemetry.csv"
EPISODES_FILE = "episodes.csv"
# N interface/isaac/isaac_simulation_adapter.py:283-287,556,566-568: a photo request with automatic capture off builds the capture lazily and records this key false; absent on O
CAPTURE_AUTOMATIC_ENABLED_KEY = "automatic_enabled"
FRAME_FILE = base.FRAME_FILE
# README section 4: an arm root is <attempt_root>/pairs/<pair_id>/<arm>, and image paths are relative to the attempt root
PAIRS_DIR = "pairs"
# README section 5: replay rows are the archived capture-step subset of the source arm's rows relabeled
REPLAY_MODE = "replay"
# the commanded and state roles of base.TELEMETRY_ROLES, named by their v1 columns so action and state digests keep their v1 values
ACTION_COLUMNS = base.ACTION_ROLES
STATE_COLUMNS = base.STATE_ROLES
# O and N interface/group2/group2_adapter.py:29-30: frame.json true_state keys in the order that lines up with STATE_COLUMNS
TRUE_STATE_KEYS = (("position_m", 3), ("quaternion_xyzw", 4), ("linear_velocity_mps", 3), ("angular_velocity_radps", 3))
# base.RENDERERS without the token column: renderer label, frame record section, frame record image key
RENDERERS = tuple((label, section, key) for label, section, key, _code in base.RENDERERS)
FRAME_REQUIRED_KEYS = ("frame_id", "episode_id", "control_step", "sim_time_s", "freeze_check", "factory_sha256", "true_state", "realtime_rgb", "pathtraced_rgb")
# O interface/group2/group2_capture.py:216-217,108-109 / N :245-246,118-119: the keys of every frames.jsonl row and of every transitions.jsonl row, the latter written only after an automatic capture (N interface/isaac/isaac_simulation_adapter.py:306,339-341)
COMMITTED_REQUIRED_KEYS = ("frame_id", "episode_id", "control_step")
TRANSITION_REQUIRED_KEYS = ("frame_id", "episode_id", "control_step", "commanded_action")
# O interface/group2/group2_storage.py:169-174 / N :172-177: the archive names its capture stream as run_id and its episode folder as episode_key
ARCHIVE_RUN_ID_KEY = "run_id"
ARCHIVE_EPISODE_KEY = "episode_key"
IMAGE_STORAGE_KEY = "image_storage"
ARCHIVE_SELECTED_KEY = "archive_selected"
# N interface/group2/group2_capture.py:197: the wall-clock request start of every committed frame; absent on O
CAPTURED_AT_KEY = "captured_at"
CAPTURE_KIND_KEY = base.CAPTURE_KIND_KEY
CAPTURE_AUTOMATIC = base.CAPTURE_AUTOMATIC
CAPTURE_MANUAL = base.CAPTURE_MANUAL
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
# the output-map entries a run needs before any record can be built
_REQUIRED_OUTPUTS = ("status", "manifest", "telemetry", "episodes")
# the output-map entries that must lie under the arm root, so a copied or moved arm is never completed from another attempt's files
_ARM_LOCAL_OUTPUTS = ("telemetry", "episodes", "capture_stream", "image_root")


# the launcher roles each pass-through table carries under their role names
TABLE_ROLES = {"step_records": base.TELEMETRY_ROLES, "episode_records": base.EPISODE_ROLES}


@dataclass(frozen=True)
class LauncherTable:
    """We hold one arm's built step or episode records with the header they carry after the harness prefix, its sha256, the launcher header it came from, the columns renamed on the way, the column each required role resolved to, the source file and the launcher schema the manifest names."""

    rows: list
    header: list
    header_sha256: str
    roles: dict
    source: Path
    schema: str
    launcher_header: list
    renamed: dict


def harness_header(table: str, header) -> list[str]:
    """We return the columns pass-through TABLE carries a launcher HEADER under: the header verbatim, except a role alias written under its role name and a column that names a harness prefix column written under base.LAUNCHER_COLUMN_PREFIX."""
    if table not in TABLE_ROLES:
        raise ValueError(f"harness_header: {table!r} is not a pass-through table; known {sorted(TABLE_ROLES)}")
    return base.harness_header(header, TABLE_ROLES[table], schema.columns(table))


def read_harness_rows(table: str, path) -> list[dict]:
    """We read a launcher CSV as rows keyed by the columns pass-through TABLE carries them under, so step comparisons address every role by its role name."""
    header, rows = _read_csv(Path(path))
    mapping = _harness_mapping(table, header, path)
    return [{mapping[column]: value for column, value in row.items()} for row in rows]


def find_run_dir(arm_root) -> dict:
    """We locate the one metrics directory under ARM_ROOT by its status.json, take every other run path from the base output map, and collect every archived step folder, refusing a path outside the arm root, a capture the base disabled or an archive that belongs to another run."""
    root = Path(arm_root)
    if not root.is_dir():
        raise FileNotFoundError(f"find_run_dir: arm root {root} is not a directory")
    print(f"find_run_dir scanning arm_root={root} for {STATUS_FILE}, hidden folders skipped", flush=True)
    statuses = _find_files(root, STATUS_FILE)
    if len(statuses) != 1:
        raise ValueError(f"find_run_dir: expected exactly one {STATUS_FILE} under {root}, detected {len(statuses)}: {[p.as_posix() for p in statuses]}")
    metrics = statuses[0].parent
    layout = _classify_layout(root, metrics)
    outputs = base.output_map(metrics)
    missing = [name for name in _REQUIRED_OUTPUTS if outputs[name] is None]
    if missing:
        raise FileNotFoundError(f"find_run_dir: the output map of {metrics} lacks {missing}; expected {list(_REQUIRED_OUTPUTS)}; found {outputs['found']}; notes {outputs['notes']}")
    _check_under_arm_root(root, outputs)
    status = _load_json(outputs["status"])
    manifest = _load_json(outputs["manifest"])
    run_id = outputs["run_id"]
    if run_id is None or outputs["manifest_run_id"] != run_id:
        raise ValueError(f"find_run_dir: run_id disagrees, {STATUS_FILE} says {run_id!r} and {MANIFEST_FILE} says {outputs['manifest_run_id']!r} under {metrics}")
    capture_how = outputs["found"].get("capture_stream")
    if capture_how == "capture_disabled":
        raise ValueError(f"find_run_dir: the base ran the flight under {metrics} without capture (output map capture_stream={capture_how}); notes {outputs['notes']}; a run without capture outputs yields no frame records")
    capture_runtime = base.manifest_field(manifest, "capture_runtime")
    automatic = capture_runtime.get(CAPTURE_AUTOMATIC_ENABLED_KEY) if isinstance(capture_runtime, dict) else None
    if automatic is False:
        _refuse_automatic_disabled(metrics, outputs, automatic)
    capture_dir = outputs["capture_stream"]
    if capture_dir is None:
        raise ValueError(f"find_run_dir: no capture stream folder holding {FRAMES_FILE} and {TRANSITIONS_FILE} under {metrics}, output map capture_stream={capture_how}; notes {outputs['notes']}; a run without capture outputs yields no frame records")
    recorded_output = capture_runtime.get(base.CAPTURE_OUTPUT_KEY) if isinstance(capture_runtime, dict) else None
    if recorded_output and Path(recorded_output).name != capture_dir.name:
        raise ValueError(f"find_run_dir: capture folder {capture_dir.name} found by {capture_how} differs from manifest {'.'.join(base.CAPTURE_RUNTIME_PATH)}.{base.CAPTURE_OUTPUT_KEY} {recorded_output}")
    stream_missing = [path.name for path in (outputs["frames"], outputs["transitions"]) if not path.is_file()]
    if stream_missing:
        raise FileNotFoundError(f"find_run_dir: capture folder {capture_dir} lacks {stream_missing}")
    _check_recorded_roots(status, capture_runtime, metrics)
    storage_root = outputs["image_root"]
    if storage_root is None:
        raise FileNotFoundError(f"find_run_dir: no image storage root for {metrics}, output map image_root={outputs['found'].get('image_root')}; notes {outputs['notes']}")
    print(f"find_run_dir scanning storage_root={storage_root} found_by={outputs['found'].get('image_root')} for episode_*/step_* archive folders", flush=True)
    step_dirs = base.archived_step_dirs(storage_root)
    if not step_dirs:
        raise ValueError(f"find_run_dir: storage root {storage_root} holds no episode_*/step_* archive folder; status state={base.status_field(status, 'state')!r} saved_rows={base.status_field(status, 'saved_rows')!r}")
    no_frame = [d.as_posix() for d in step_dirs if not (d / FRAME_FILE).is_file()]
    if no_frame:
        raise FileNotFoundError(f"find_run_dir: {len(no_frame)} archived step folders lack {FRAME_FILE}: {no_frame}")
    _check_archive_identity(step_dirs, capture_dir.name, storage_root)
    _, manual_frames = _split_capture_kinds(read_jsonl(outputs["frames"]), outputs["frames"], "find_run_dir")
    archive_layout = "mode" if any(d.parent.parent.name.startswith("mode_") for d in step_dirs) else "flat"
    run = {
        "arm_root": root,
        "layout": layout,
        "metrics": metrics,
        "status": outputs["status"],
        "manifest": outputs["manifest"],
        "telemetry": outputs["telemetry"],
        "episodes": outputs["episodes"],
        "capture_dir": capture_dir,
        "frames": outputs["frames"],
        "transitions": outputs["transitions"],
        "storage_root": storage_root,
        "archive_layout": archive_layout,
        "episode_dirs": sorted({d.parent for d in step_dirs}),
        "step_dirs": step_dirs,
        "run_id": run_id,
        "capture_run_id": capture_dir.name,
        "state": base.status_field(status, "state"),
        "saved_rows": base.status_field(status, "saved_rows"),
        "telemetry_schema": base.manifest_field(manifest, "telemetry_schema"),
        "episode_schema": base.manifest_field(manifest, "episode_schema"),
        "manual_frames": manual_frames,
        "found": dict(outputs["found"]),
        "notes": list(outputs["notes"]),
    }
    print(f"find_run_dir arm_root={root} layout={layout} run_id={run_id} state={run['state']} saved_rows={run['saved_rows']} metrics={metrics} capture_dir={capture_dir.name} capture_found_by={capture_how} storage_root={storage_root} archive_layout={archive_layout} episodes={len(run['episode_dirs'])} steps={len(step_dirs)} manual_frames={len(manual_frames)} telemetry_schema={run['telemetry_schema']} episode_schema={run['episode_schema']}", flush=True)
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


def action_digest(row: dict, columns=ACTION_COLUMNS) -> str:
    """We digest the six commanded normalized force and torque strings of a telemetry row, read from COLUMNS, the columns its header resolved the action roles to."""
    return _digest_columns(row, tuple(columns), "action_digest")


def state_digest(row: dict, columns=STATE_COLUMNS) -> str:
    """We digest the position, quaternion, linear velocity and angular velocity strings of a telemetry row, read from COLUMNS, the columns its header resolved the state roles to."""
    return _digest_columns(row, tuple(columns), "state_digest")


def step_records(pair_id: str, arm: str, mode: str, run: dict) -> LauncherTable:
    """We return one step record per telemetry row, or per archived capture step in replay mode, as the harness prefix with the two digests followed by the launcher's header and cell strings verbatim, together with that header and its sha256."""
    _check_labels(pair_id, arm, mode, "step_records")
    started = time.monotonic()
    source = Path(run["telemetry"])
    print(f"step_records start pair_id={pair_id} arm={arm} mode={mode} telemetry={source} status_saved_rows={run.get('saved_rows')!r} required_roles={len(base.TELEMETRY_ROLES)}", flush=True)
    header, rows = _read_csv(source)
    roles = _resolve_roles(header, base.TELEMETRY_ROLES, source, "step_records")
    mapping = _harness_mapping("step_records", header, source)
    written = [mapping[column] for column in header]
    if not rows:
        raise ValueError(f"step_records: {source} has a header and no rows; status saved_rows={run.get('saved_rows')!r}")
    saved_rows = run.get("saved_rows")
    if saved_rows is not None and int(saved_rows) != len(rows):
        raise ValueError(f"step_records: {source} holds {len(rows)} rows but {STATUS_FILE} saved_rows={saved_rows}")
    selected = _replay_step_subset(rows, run, roles) if mode == REPLAY_MODE else rows
    action_columns = _role_columns(roles, ACTION_COLUMNS)
    state_columns = _role_columns(roles, STATE_COLUMNS)
    records = []
    for row in selected:
        records.append({"pair_id": pair_id, "arm": arm, "mode": mode, "action_digest": _digest_columns(row, action_columns, "action_digest"), "state_digest": _digest_columns(row, state_columns, "state_digest"), **{mapping[column]: value for column, value in row.items()}})
    schema.validate_table("step_records", records, passthrough=written)
    table = LauncherTable(rows=records, header=written, header_sha256=base.header_sha256(written), roles=roles, source=source, schema=str(run.get("telemetry_schema") or ""), launcher_header=list(header), renamed=_moved(mapping))
    episodes = sorted({r["episode_id"] for r in records}, key=int)
    print(f"step_records pair_id={pair_id} arm={arm} mode={mode} rows={len(records)} columns={len(schema.columns('step_records'))}+{len(written)} header_sha256={table.header_sha256[:16]} launcher_schema={table.schema!r} renamed_roles={_renamed(roles)} renamed_columns={table.renamed} episodes={episodes} first_step={records[0]['step']} last_step={records[-1]['step']} source={source} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    return table


def episode_records(pair_id: str, arm: str, mode: str, run: dict) -> LauncherTable:
    """We return one episode record per episodes.csv row, or per episode owning an archived capture step in replay mode, as the harness prefix followed by the launcher's header and cell strings verbatim, together with that header and its sha256."""
    _check_labels(pair_id, arm, mode, "episode_records")
    started = time.monotonic()
    source = Path(run["episodes"])
    print(f"episode_records start pair_id={pair_id} arm={arm} mode={mode} episodes={source} status_state={run.get('state')!r} required_roles={len(base.EPISODE_ROLES)}", flush=True)
    header, rows = _read_csv(source)
    roles = _resolve_roles(header, base.EPISODE_ROLES, source, "episode_records")
    mapping = _harness_mapping("episode_records", header, source)
    written = [mapping[column] for column in header]
    if not rows:
        raise ValueError(f"episode_records: {source} has a header and no rows; status state={run.get('state')!r}")
    selected = _replay_episode_subset(rows, run, roles) if mode == REPLAY_MODE else rows
    records = [{"pair_id": pair_id, "arm": arm, "mode": mode, **{mapping[column]: value for column, value in row.items()}} for row in selected]
    schema.validate_table("episode_records", records, passthrough=written)
    table = LauncherTable(rows=records, header=written, header_sha256=base.header_sha256(written), roles=roles, source=source, schema=str(run.get("episode_schema") or ""), launcher_header=list(header), renamed=_moved(mapping))
    print(f"episode_records pair_id={pair_id} arm={arm} mode={mode} rows={len(records)} columns={len(schema.columns('episode_records'))}+{len(written)} header_sha256={table.header_sha256[:16]} launcher_schema={table.schema!r} renamed_roles={_renamed(roles)} renamed_columns={table.renamed} episode_ids={[r['episode_id'] for r in records]} statuses={[r['episode_status'] for r in records]} termination={[r['termination_reason'] for r in records]} source={source} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    return table


def frame_records(pair_id: str, arm: str, mode: str, run: dict, settings: dict, image_root=None) -> list[dict]:
    """We return two frame records per automatic committed capture step, one per renderer, with image digests, sizes, intensity statistics, capture stamps and the telemetry and action cross-links, reporting manual photo rows in RUN and refusing a capture whose archive and streams disagree."""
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
    telemetry_header, telemetry_rows = _read_csv(Path(run["telemetry"]))
    roles = _resolve_roles(telemetry_header, base.TELEMETRY_ROLES, run["telemetry"], "frame_records")
    if not telemetry_rows:
        raise ValueError(f"frame_records: {run['telemetry']} has a header and no rows, so no frame can be matched to a telemetry step; status saved_rows={run.get('saved_rows')!r}")
    action_columns = _role_columns(roles, ACTION_COLUMNS)
    state_columns = _role_columns(roles, STATE_COLUMNS)
    by_step = {}
    for row in telemetry_rows:
        key = (str(row[roles["episode_id"]]), int(row[roles["step"]]))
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
        captured_at, capture_kind = _capture_stamps(committed[frame_id], frame, step_dir)
        match = _telemetry_step_match(frame, by_step, episode_id, control_step, step_dir, state_columns)
        next_digest = _next_action_digest(transition, step_dir, by_step, episode_id, control_step, action_columns)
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
                "captured_at": captured_at,
                "capture_kind": capture_kind,
            })
        print(f"frame_records step={control_step} episode_id={episode_id} frame_id={frame_id} captured_at={captured_at or 'unrecorded'} capture_kind={capture_kind or 'unrecorded'} freeze_check={frame['freeze_check']} telemetry_step_match={match!r} next_action_digest={next_digest} rt_sha={records[-2]['image_sha256'][:16]} pt_sha={records[-1]['image_sha256'][:16]} rt_mean={records[-2]['mean_intensity']} pt_mean={records[-1]['mean_intensity']} size={records[-1]['width']}x{records[-1]['height']}x{records[-1]['channels']}", flush=True)
    schema.validate_table("frame_records", records)
    if len(records) != len(RENDERERS) * len(committed):
        raise ValueError(f"frame_records: built {len(records)} rows but {run['frames']} commits {len(committed)} automatic frames, expected {len(RENDERERS) * len(committed)} rows")
    print(f"frame_records done pair_id={pair_id} arm={arm} mode={mode} steps={len(archived)} rows={len(records)} image_bytes={total_bytes} automatic_frames={len(committed)} manual_frames={len(run['manual_frames'])} transitions={len(transitions)} elapsed_s={time.monotonic() - started:.2f}", flush=True)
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


def _under(path: Path, root: Path) -> bool:
    """We say whether PATH lies under ROOT, each taken as given and as resolved."""
    return any(candidate == top or top in candidate.parents for top in {root, root.resolve()} for candidate in {path, path.resolve()})


def _check_under_arm_root(root: Path, outputs: dict) -> None:
    """We refuse any located telemetry, episodes, capture stream or image root outside ARM_ROOT, so a copied or moved arm missing a file is never completed from the attempt its manifest names."""
    located = [(name, outputs["found"].get(name), Path(outputs[name])) for name in _ARM_LOCAL_OUTPUTS if outputs[name] is not None]
    outside = [(name, how, path.as_posix()) for name, how, path in located if not _under(path, root)]
    if outside:
        raise ValueError(f"find_run_dir: {len(outside)} output-map entries lie outside arm root {root} (resolved {root.resolve()}), as (entry, found_by, path): {outside}; expected every one of {list(_ARM_LOCAL_OUTPUTS)} under the arm root; notes {outputs['notes']}")
    print(f"find_run_dir arm-local outputs ok arm_root={root} entries={[(name, how) for name, how, _ in located]}", flush=True)


def _refuse_automatic_disabled(metrics: Path, outputs: dict, automatic) -> None:
    """We refuse a flight whose manifest records automatic capture off, naming the manual photo rows its frames.jsonl holds, since only automatic captures become paired frame records."""
    frames = outputs["frames"]
    if frames is not None and frames.is_file():
        automatic_rows, manual = _split_capture_kinds(read_jsonl(frames), frames, "find_run_dir")
        held = f"{frames} holds {len(manual)} manual photo rows with frame_ids {[row['frame_id'] for row in manual]} and {len(automatic_rows)} automatic rows"
    else:
        held = f"no {FRAMES_FILE} in capture stream folder {outputs['capture_stream']} (output map capture_stream={outputs['found'].get('capture_stream')})"
    raise ValueError(f"find_run_dir: the base ran the flight under {metrics} with automatic capture disabled, manifest {'.'.join(base.CAPTURE_RUNTIME_PATH)}.{CAPTURE_AUTOMATIC_ENABLED_KEY}={automatic!r}, expected True; {held}; a run without automatic capture yields no paired frame records")


def _check_recorded_roots(status: dict, capture_runtime, metrics: Path) -> None:
    """We refuse a run whose status and manifest name two different existing image storage roots, so a mixed run is never read as one."""
    recorded = [
        (f"manifest.{'.'.join(base.CAPTURE_RUNTIME_PATH)}.{base.CAPTURE_IMAGE_ROOT_KEY}", capture_runtime.get(base.CAPTURE_IMAGE_ROOT_KEY) if isinstance(capture_runtime, dict) else None),
        (f"status.{base.STATUS_IMAGE_ROOT_KEY}", base.status_field(status, "image_root")),
    ]
    existing = [(label, Path(str(value))) for label, value in recorded if value and Path(str(value)).is_dir()]
    if len(existing) == 2 and existing[0][1].resolve() != existing[1][1].resolve():
        raise ValueError(f"find_run_dir: recorded storage roots of {metrics} disagree, {existing[0][0]}={existing[0][1]} resolves to {existing[0][1].resolve()} but {existing[1][0]}={existing[1][1]} resolves to {existing[1][1].resolve()}")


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


def _resolve_roles(header: list[str], roles: dict, source, name: str) -> dict[str, str]:
    """We map every required role of ROLES to its column in the launcher HEADER through the base resolver, naming the file and the reader on a refusal."""
    try:
        return base.resolve_roles(header, roles)
    except ValueError as exc:
        raise ValueError(f"{name}: launcher header of {source} cannot serve the {len(roles)} required roles: {exc}") from exc


def _harness_mapping(table: str, header: list[str], source) -> dict[str, str]:
    """We map every launcher column of SOURCE to the column pass-through TABLE carries it under, naming the file on a refusal."""
    try:
        return base.harness_columns(header, TABLE_ROLES[table], schema.columns(table))
    except ValueError as exc:
        raise ValueError(f"{table}: launcher header of {source} cannot be carried after the harness prefix: {exc}") from exc


def _moved(mapping: dict) -> dict:
    """We list the launcher columns written under another name, empty when the table carries the launcher header verbatim."""
    return {column: name for column, name in mapping.items() if column != name}


def _role_columns(roles: dict, wanted: tuple) -> tuple:
    """We return the resolved header column of each role in WANTED, in order."""
    return tuple(roles[role] for role in wanted)


def _renamed(roles: dict) -> dict:
    """We list the roles whose launcher column carries another name than the role, empty when every role kept its v1 name."""
    return {role: column for role, column in roles.items() if role != column}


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


def relabel_frame_rows(rows: list[dict], mode: str) -> list[dict]:
    """We return copies of one arm's frame records under another mode label, every other field kept, because frame_records reads the mode only to label its rows."""
    if not rows:
        raise ValueError(f"relabel_frame_rows: no frame rows given to relabel as mode {mode!r}; a run with capture on never yields zero frames")
    for index, row in enumerate(rows):
        _check_labels(row.get("pair_id"), row.get("arm"), row.get("mode"), f"relabel_frame_rows row {index}")
    _check_labels(rows[0]["pair_id"], rows[0]["arm"], mode, "relabel_frame_rows")
    sources = sorted({(row["pair_id"], row["arm"], row["mode"]) for row in rows})
    if len(sources) != 1:
        raise ValueError(f"relabel_frame_rows: rows of one arm and one mode expected, detected (pair_id, arm, mode) {sources}")
    started = time.monotonic()
    relabelled = [{**row, "mode": mode} for row in rows]
    schema.validate_table("frame_records", relabelled)
    print(f"relabel_frame_rows pair_id={sources[0][0]} arm={sources[0][1]} from_mode={sources[0][2]} to_mode={mode} rows={len(relabelled)} images={len({row['image_sha256'] for row in relabelled})} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    return relabelled


def _check_labels(pair_id: str, arm: str, mode: str, name: str) -> None:
    """We refuse a malformed pair id, an unknown arm or an unknown mode before reading any file."""
    if not isinstance(pair_id, str) or not _HEX16.match(pair_id):
        raise ValueError(f"{name} expects a 16 hex pair_id, detected {pair_id!r}")
    if arm not in pairs.ARMS:
        raise ValueError(f"{name} expects arm in {pairs.ARMS}, detected {arm!r}")
    allowed_modes = schema.enum_values("mode")
    if mode not in allowed_modes:
        raise ValueError(f"{name} expects mode in {allowed_modes}, detected {mode!r}")


def _split_capture_kinds(rows: list[dict], source, name: str) -> tuple[list[tuple[int, dict]], list[dict]]:
    """We split frames.jsonl rows into automatic captures, where an absent capture_kind is the GitLab base's automatic frame, and manual photos, refusing any other kind."""
    automatic, manual = [], []
    for number, row in enumerate(rows, start=1):
        kind = row.get(CAPTURE_KIND_KEY)
        if kind is None or kind == CAPTURE_AUTOMATIC:
            automatic.append((number, row))
        elif kind == CAPTURE_MANUAL:
            manual.append({"row": number, "frame_id": row.get("frame_id"), "episode_id": row.get("episode_id"), "control_step": row.get("control_step"), CAPTURED_AT_KEY: row.get(CAPTURED_AT_KEY)})
        else:
            raise ValueError(f"{name}: {source} row {number} has {CAPTURE_KIND_KEY}={kind!r}, expected absent, {CAPTURE_AUTOMATIC!r} or {CAPTURE_MANUAL!r}")
    if manual:
        print(f"{name} notice {source} holds {len(manual)} manual photo rows, reported and excluded from the paired frame records: {manual}", flush=True)
    return automatic, manual


def _committed_frames(run: dict) -> dict[int, dict]:
    """We index the automatic rows of frames.jsonl by frame_id, store the manual photo rows in RUN under manual_frames, and refuse a row without the cross-check keys or a frame_id committed twice."""
    rows = read_jsonl(run["frames"])
    rows_by_id = {}
    for number, row in enumerate(rows, start=1):
        missing = [k for k in COMMITTED_REQUIRED_KEYS if k not in row]
        if missing:
            raise ValueError(f"frame_records: {run['frames']} row {number} lacks {missing}; detected keys {sorted(row)}")
        frame_id = int(row["frame_id"])
        if frame_id in rows_by_id:
            raise ValueError(f"frame_records: {run['frames']} commits frame_id={frame_id} twice, at rows {rows_by_id[frame_id]} and {number}")
        rows_by_id[frame_id] = number
    automatic, manual = _split_capture_kinds(rows, run["frames"], "frame_records")
    run["manual_frames"] = manual
    committed = {int(row["frame_id"]): row for _, row in automatic}
    if not committed:
        raise ValueError(f"frame_records: {run['frames']} commits no automatic frame among {len(rows)} rows ({len(manual)} manual); a run with capture on never yields zero automatic frames")
    print(f"frame_records committed_frames={len(committed)} manual_frames={len(manual)} frame_ids={sorted(committed)} control_steps={[int(committed[f]['control_step']) for f in sorted(committed)]} source={run['frames']}", flush=True)
    return committed


def _transitions_by_frame(run: dict, committed: dict[int, dict]) -> dict[int, dict]:
    """We index transitions.jsonl by frame_id and refuse a stream that does not name exactly the automatic committed frames."""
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
        raise ValueError(f"frame_records: {run['transitions']} lists frame_ids {sorted(transitions)} while {run['frames']} commits automatic frames {sorted(committed)}; committed frames with no transition row {without_transition}, transition rows with no automatic committed frame {without_frame}")
    print(f"frame_records transitions={len(transitions)} frame_ids={sorted(transitions)} source={run['transitions']}", flush=True)
    return transitions


def _archived_frames(run: dict, committed: dict[int, dict]) -> list[tuple[Path, dict]]:
    """We load every archived frame.json and refuse an archive that disagrees with the automatic rows of frames.jsonl in either direction, so a pruned or partially archived capture is never exported as complete."""
    step_dirs = run["step_dirs"]
    print(f"frame_records loading {len(step_dirs)} {FRAME_FILE} files under {run['storage_root']} to cross-check {len(committed)} automatic committed frames of {run['frames']}", flush=True)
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
            raise ValueError(f"frame_records: frame_id={frame_id} of {step_dir} is absent from the automatic rows of {run['frames']}, which commits frame_ids {sorted(committed)}")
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


def _capture_stamps(committed_row: dict, frame: dict, step_dir: Path) -> tuple[str, str]:
    """We take captured_at and capture_kind from the committed frames.jsonl row, refusing an archived frame.json that records a different value, and leave each empty when the base wrote neither."""
    values = []
    for key in (CAPTURED_AT_KEY, CAPTURE_KIND_KEY):
        streamed, archived = committed_row.get(key), frame.get(key)
        if streamed is not None and archived is not None and streamed != archived:
            raise ValueError(f"frame_records: {step_dir / FRAME_FILE} records {key}={archived!r} but frames.jsonl commits frame_id={committed_row.get('frame_id')} with {key}={streamed!r}")
        value = streamed if streamed is not None else archived
        values.append("" if value is None else str(value))
    return values[0], values[1]


def _telemetry_step_match(frame: dict, by_step: dict, episode_id: str, control_step: int, step_dir: Path, state_columns: tuple) -> str:
    """We compare the frame's true_state with the state columns of the telemetry row of the same step by exact float equality, or leave the cell empty at step 0 where no row exists."""
    true_state = frame["true_state"]
    expected_keys = [k for k, _ in TRUE_STATE_KEYS]
    missing = [k for k in expected_keys if k not in true_state]
    if missing:
        raise ValueError(f"frame_records: {step_dir / FRAME_FILE} true_state lacks {missing}")
    if control_step < base.FIRST_TELEMETRY_STEP:
        print(f"frame_records step={control_step} has no telemetry row (rows start at step {base.FIRST_TELEMETRY_STEP}); telemetry_step_match left empty", flush=True)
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
    telemetry_values = [row[c] for c in state_columns]
    mismatched = [c for c, a, b in zip(state_columns, frame_values, telemetry_values) if float(a) != float(b)]
    if mismatched:
        print(f"frame_records step={control_step} telemetry_step_match=false differing_columns={mismatched}", flush=True)
    return "false" if mismatched else "true"


def _next_action_digest(transition: dict, step_dir: Path, by_step: dict, episode_id: str, control_step: int, action_columns: tuple) -> str:
    """We digest the commanded action of the transition row after checking it is the action telemetry row control_step + 1 records, so the digest joins to that row's action_digest."""
    action = transition["commanded_action"]
    frame_id = transition["frame_id"]
    if not isinstance(action, list) or len(action) != 1 or not isinstance(action[0], list) or len(action[0]) != len(action_columns):
        shape = (len(action), len(action[0]) if action and isinstance(action[0], list) else None) if isinstance(action, list) else type(action).__name__
        raise ValueError(f"frame_records: transition frame_id={frame_id} for {step_dir} has commanded_action shape {shape}, expected (1, {len(action_columns)})")
    next_step = control_step + 1
    recorded_next = transition.get("next_telemetry")
    if isinstance(recorded_next, dict) and "step" in recorded_next and int(recorded_next["step"]) != next_step:
        raise ValueError(f"frame_records: transition frame_id={frame_id} for {step_dir} names next_telemetry.step={recorded_next['step']}, expected control_step + 1 = {next_step}")
    row = by_step.get((episode_id, next_step))
    if row is None:
        raise ValueError(f"frame_records: transition frame_id={frame_id} for {step_dir} needs telemetry row episode_id={episode_id} step={next_step}, which is absent; telemetry holds steps {min(k[1] for k in by_step)}..{max(k[1] for k in by_step)}")
    telemetry_values = [row[c] for c in action_columns]
    differing = [(c, a, b) for c, a, b in zip(action_columns, action[0], telemetry_values) if float(a) != float(b)]
    if differing:
        raise ValueError(f"frame_records: transition frame_id={frame_id} commanded_action differs from telemetry row step={next_step} in {[c for c, _, _ in differing]}: transition versus telemetry {differing}")
    digest = _digest_values(action[0])
    telemetry_digest = _digest_values(telemetry_values)
    if digest != telemetry_digest:
        raise ValueError(f"frame_records: transition frame_id={frame_id} commanded_action digests to {digest} but telemetry row step={next_step} action_digest is {telemetry_digest}; the floats are equal so the string forms differ, transition {[str(v) for v in action[0]]} telemetry {telemetry_values}")
    return digest


def _captured_steps(run: dict) -> list[tuple[str, int]]:
    """We list the (episode_id, control_step) of every archived automatic capture step once the archive and frames.jsonl agree, the steps a replay has images for."""
    archived = _archived_frames(run, _committed_frames(run))
    captured = [(str(frame["episode_id"]), int(frame["control_step"])) for _, frame in archived]
    return sorted(captured, key=lambda k: (int(k[0]), k[1]))


def _replay_step_subset(rows: list[dict], run: dict, roles: dict) -> list[dict]:
    """We keep the telemetry rows whose step is an archived capture step, the rows a replay pair renders, refusing a subset that misses a captured step or is empty."""
    captured = _captured_steps(run)
    episode_column, step_column = roles["episode_id"], roles["step"]
    # step 0 is the reset state and has no telemetry row, because telemetry steps start at base.FIRST_TELEMETRY_STEP
    wanted = {key for key in captured if key[1] >= base.FIRST_TELEMETRY_STEP}
    kept = [row for row in rows if (str(row[episode_column]), int(row[step_column])) in wanted]
    unmatched = sorted(wanted - {(str(r[episode_column]), int(r[step_column])) for r in kept})
    if unmatched:
        raise ValueError(f"step_records replay: archived capture steps {unmatched} have no telemetry row in {run['telemetry']}; telemetry holds steps {rows[0][step_column]}..{rows[-1][step_column]}")
    if not kept:
        raise ValueError(f"step_records replay: no archived capture step at or above step {base.FIRST_TELEMETRY_STEP} under {run['storage_root']}; captured {captured}, so a replay has no telemetry row to relabel")
    print(f"step_records replay subset captured_steps={captured} kept_rows={len(kept)} of {len(rows)} telemetry rows", flush=True)
    return kept


def _replay_episode_subset(rows: list[dict], run: dict, roles: dict) -> list[dict]:
    """We keep the episode rows that own at least one archived capture step, refusing a captured episode absent from episodes.csv."""
    episodes = {key[0] for key in _captured_steps(run)}
    episode_column = roles["episode_id"]
    kept = [row for row in rows if str(row[episode_column]) in episodes]
    missing = sorted(episodes - {str(r[episode_column]) for r in kept}, key=int)
    if missing:
        raise ValueError(f"episode_records replay: archived capture episodes {missing} are absent from {run['episodes']}, which lists {[r[episode_column] for r in rows]}")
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
