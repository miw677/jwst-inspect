"""We score every capture step's rasterized and path-traced images of a collected attempt with a frozen segmentation model on the GPU and export per-image, per-step and per-mission agreement of the two predicted masks (the G3-08 perception-only paired pilot for Group 2), outside the validated export as render_cost is."""

from __future__ import annotations

import concurrent.futures
import contextlib
import csv
import datetime
import fcntl
import gc
import hashlib
import json
import os
import platform
import re
import secrets
import signal
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm  # progress over the scoring batches

from r2p_harness import base, export, pairs, slurm, streams
from r2p_harness.knobs import knob_bool, knob_float, knob_int, knob_str

SCHEMA_VERSION = "r2p-perception-v1"
EXPORTS_DIR = "exports"
# everything goes to perception/<model_id>/ beside pairs/, never under exports/, so cli collect, validate and receipt never seal it into the attempt's manifest
PERCEPTION_DIR = "perception"
TABLES_DIR = "tables"
FRAME_RECORDS_FILE = "frame_records.csv"
# the launcher's episode table cli collect seals; its seed column is the flight seed a fine-tuned model's training flights are checked against
EPISODE_RECORDS_FILE = "episode_records.csv"
EPISODE_SEED_COLUMN = "seed"
VALIDATION_FILE = "validation_report.json"
VALIDATION_PASS = "pass"
FRAMES_FILE = "frames.csv"
PAIRS_FILE = "pairs.csv"
MISSIONS_FILE = "missions.csv"
SIDECAR_FILE = "sidecar.json"
JOURNAL_FILE = "journal.jsonl"
LOCK_FILE = "perception.lock"
MASKS_DIR = "masks"
RUNS_DIR = "runs"
SAMPLER_FILE = "gpu_samples.csv"
# README section 7: frame_records.csv keys a frame by these columns plus the renderer label, and names its image relative to the attempt root
STEP_KEY_COLUMNS = ("pair_id", "arm", "episode_id", "control_step")
FRAME_RECORD_COLUMNS = (*STEP_KEY_COLUMNS, "renderer_label", "renderer_code_name", "image_path", "image_bytes", "image_sha256", "width", "height", "capture_kind")
# base.RENDERERS order: the rasterized label first, then the path-traced one; every capture step has one image of each
RENDERER_LABELS = tuple(label for label, _section, _key, _code in base.RENDERERS)
# Group 2 package release.json "model", which G2_benchmark.models.checkpoints.load_original builds as an original of this kind
ORIGINAL_MODEL = "deeplabv3_r50"
SOURCE_PACKAGE = "group2_package"
SOURCE_CONTENDER = "g2_benchmark_checkpoint"
_ORIGINAL_TOKEN = re.compile(rf"^{ORIGINAL_MODEL}(?:_s(\d+))?$")
# G2_benchmark eval/score.py main: a fine-tuned model is named NAME[:TAG]=BEST_PT, the tag in letters, digits, '_' and '-'
_CONTENDER_TOKEN = re.compile(r"^([A-Za-z0-9_]+)(?::([A-Za-z0-9_-]+))?=(.+)$")
# Group 2 package layout (model_card.md, release.json): MANIFEST.sha256 covers every file, and each pinned file sits at frozen/<pin key>/<basename of the pinned path>
PACKAGE_MANIFEST = "MANIFEST.sha256"
PACKAGE_RELEASE = "release.json"
PACKAGE_CARD = "model_card.md"
PACKAGE_FROZEN_DIR = "frozen"
PACKAGE_RELEASE_SCHEMA = "benchmark-development-model-release-v1"
PACKAGE_CONTRACT_PIN = "semantic_contract"
PACKAGE_TAXONOMY = "group2"
SEED_PIN = "seed_{seed}_checkpoint"
# frozen/model_and_evaluation/perception_baseline.py:92-106 (_group2_families): background is id 0 and each group2_mask family follows in order of its lowest contract id
GROUP2_BACKGROUND = "background"
_SHA_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")
# the G2_benchmark modules that own loading, preprocessing, decoding and the scorer's model spec; nothing here re-implements them
G2_MODULES = {"checkpoints": "G2_benchmark.models.checkpoints", "infer": "G2_benchmark.models.infer", "taxonomy": "G2_benchmark.models.taxonomy", "images": "G2_benchmark.dataset.images", "score": "G2_benchmark.eval.score"}
G2_PACKAGE = "G2_benchmark"
G2_PROBE_FILE = Path(G2_PACKAGE) / "models" / "infer.py"
# the scoring key hashes every module of these G2_benchmark sub-packages through checkpoints.code_hashes, the folders the G2_MODULES and everything of G2_benchmark they import live in, whatever else the process imported; the one in-tree module outside them in that chain, autonomous/evaluation/artifact_io.py (capture/source_index.py:21), writes JSON and shapes no mask
G2_CODE_FOLDERS = ("models", "dataset", "eval", "capture")
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 3
# a refusal of an input, a knob or a precondition is one printed line and exit 3; a stall or an ECC fault is exit 1; a defect still raises with its traceback
REFUSALS = (OSError, ValueError, RuntimeError, ImportError, KeyError)
JOURNAL_OPEN = "run_open"
JOURNAL_STEP = "step"
JOURNAL_CLOSE = "run_close"
_DEVICE_CPU = "cpu"
_DEVICE_CUDA = "cuda"
_TMP_HEX_BYTES = 6
_CREATE_MODE = 0o666
_PNG_COMPRESS_RANGE = range(10)
# every knob of the scoring step with its reader and documented default (harness README section 3)
_KNOBS = (
    ("R2P_PERCEPTION_MODELS", knob_str, ORIGINAL_MODEL),
    ("R2P_PERCEPTION_G2_PACKAGE", knob_str, "/data/groups/benchmark/records/g2_v2_deeplab_package_20261015"),
    ("R2P_PERCEPTION_CODE_ROOT", knob_str, ""),
    ("R2P_PERCEPTION_ORIGINAL_INPUT_MODE", knob_str, "g2_squash"),
    ("R2P_PERCEPTION_DEVICE", knob_str, _DEVICE_CUDA),
    ("R2P_PERCEPTION_BATCH_SIZE", knob_int, 1),
    ("R2P_PERCEPTION_WORKERS", knob_int, 8),
    ("R2P_PERCEPTION_PREFETCH", knob_int, 2),
    ("R2P_PERCEPTION_WRITER_THREADS", knob_int, 3),
    ("R2P_PERCEPTION_PENDING_PER_WRITER", knob_int, 8),
    ("R2P_PERCEPTION_WRITE_MASKS", knob_bool, True),
    ("R2P_PERCEPTION_MASK_PNG_COMPRESS", knob_int, 1),
    ("R2P_PERCEPTION_CUDNN_DETERMINISTIC", knob_bool, True),
    ("R2P_PERCEPTION_REQUIRE_PASS", knob_bool, True),
    ("R2P_PERCEPTION_STALL_S", knob_float, 600.0),
    ("R2P_PERCEPTION_HEARTBEAT_S", knob_float, 60.0),
    ("R2P_PERCEPTION_SAMPLER", knob_bool, True),
)
FRAME_FIXED_COLUMNS = ("pair_id", "arm", "episode_id", "control_step", "renderer_label", "renderer_code_name", "model_id", "scoring_key", "image_path", "image_sha256", "width", "height", "pixels", "mask_sha256", "mask_path", "mask_file_sha256")
PAIR_FIXED_COLUMNS = ("pair_id", "arm", "episode_id", "control_step", "model_id", "scoring_key", "pixels", "agree_px", "pixel_agreement", *(f"{label}_image_sha256" for label in RENDERER_LABELS), *(f"{label}_mask_sha256" for label in RENDERER_LABELS))
MISSION_FIXED_COLUMNS = ("pair_id", "arm", "model_id", "scoring_key", "episodes", "steps", "pixel_agreement_mean")


class PerceptionInterrupted(RuntimeError):
    """We raise this in the main thread when Slurm or the operator sends SIGTERM, so the journal, the writers and the sampler close in order."""


class PerceptionStalled(Exception):
    """We raise this after the liveness probe when no batch or no mask write finished within the stall window; it is a failed run, never a refused input."""


def perception_knobs() -> dict:
    """We read every knob of the scoring step once and refuse a value outside its range, naming the detected value and the documented default."""
    values = {name: reader(name, default) for name, reader, default in _KNOBS}
    defaults = {name: default for name, _reader, default in _KNOBS}
    positive = ("R2P_PERCEPTION_BATCH_SIZE", "R2P_PERCEPTION_PREFETCH", "R2P_PERCEPTION_WRITER_THREADS", "R2P_PERCEPTION_PENDING_PER_WRITER", "R2P_PERCEPTION_STALL_S", "R2P_PERCEPTION_HEARTBEAT_S")
    for name in positive:
        if values[name] <= 0:
            raise ValueError(f"{name}={values[name]} must be positive; documented default {defaults[name]}")
    if values["R2P_PERCEPTION_WORKERS"] < 0:
        raise ValueError(f"R2P_PERCEPTION_WORKERS={values['R2P_PERCEPTION_WORKERS']} must be 0 or more; documented default {defaults['R2P_PERCEPTION_WORKERS']}")
    if values["R2P_PERCEPTION_MASK_PNG_COMPRESS"] not in _PNG_COMPRESS_RANGE:
        raise ValueError(f"R2P_PERCEPTION_MASK_PNG_COMPRESS={values['R2P_PERCEPTION_MASK_PNG_COMPRESS']} must lie in {_PNG_COMPRESS_RANGE.start}..{_PNG_COMPRESS_RANGE.stop - 1}; documented default {defaults['R2P_PERCEPTION_MASK_PNG_COMPRESS']}")
    device = values["R2P_PERCEPTION_DEVICE"]
    if device != _DEVICE_CPU and not (device == _DEVICE_CUDA or device.startswith(f"{_DEVICE_CUDA}:")):
        raise ValueError(f"R2P_PERCEPTION_DEVICE={device!r} must be {_DEVICE_CUDA}, {_DEVICE_CUDA}:<index> or {_DEVICE_CPU}; documented default {defaults['R2P_PERCEPTION_DEVICE']}")
    cpus = len(os.sched_getaffinity(0))
    if values["R2P_PERCEPTION_WORKERS"] + 1 > cpus:
        raise ValueError(f"R2P_PERCEPTION_WORKERS={values['R2P_PERCEPTION_WORKERS']} decode workers plus the scoring process need {values['R2P_PERCEPTION_WORKERS'] + 1} CPUs but this process may use {cpus}; request more CPUs or lower the knob")
    print(f"perception knobs resolved models={values['R2P_PERCEPTION_MODELS']!r} device={device} batch_size={values['R2P_PERCEPTION_BATCH_SIZE']} workers={values['R2P_PERCEPTION_WORKERS']} cpus_available={cpus} prefetch={values['R2P_PERCEPTION_PREFETCH']} writer_threads={values['R2P_PERCEPTION_WRITER_THREADS']} write_masks={values['R2P_PERCEPTION_WRITE_MASKS']} cudnn_deterministic={values['R2P_PERCEPTION_CUDNN_DETERMINISTIC']} require_pass={values['R2P_PERCEPTION_REQUIRE_PASS']} stall_s={values['R2P_PERCEPTION_STALL_S']} heartbeat_s={values['R2P_PERCEPTION_HEARTBEAT_S']}", flush=True)
    return values


def read_knobs(names) -> dict:
    """We read only the named scoring knobs with their documented defaults, for a caller such as the gate block that must agree with the scorer without the scorer's CPU check."""
    table = {name: (reader, default) for name, reader, default in _KNOBS}
    unknown = [name for name in names if name not in table]
    if unknown:
        raise KeyError(f"perception knobs {unknown} are not scoring knobs; known {sorted(table)}")
    return {name: table[name][0](name, table[name][1]) for name in names}


def code_root(knobs: dict) -> Path:
    """We resolve the jwst_code tree whose G2_benchmark package loads and preprocesses the model, by default the in-tree sibling of the harness."""
    configured = knobs["R2P_PERCEPTION_CODE_ROOT"]
    root = Path(os.path.abspath(os.path.expanduser(configured))) if configured else base.HARNESS_SRC / base.IN_TREE_BASE_NAME
    if not (root / G2_PROBE_FILE).is_file():
        raise FileNotFoundError(f"perception model code root {root} (R2P_PERCEPTION_CODE_ROOT={configured!r}) has no {G2_PROBE_FILE}; set the knob to a jwst_code directory that holds G2_benchmark")
    return root


def missions_from_plan(plan: dict) -> list[tuple[str, str]]:
    """We list the planned missions, one per pair and arm, in plan order; a mission is the row unit of missions.csv, and the pair, whose null arms repeat one flight, is the independent unit a resampling draws."""
    return [(pair["pair_id"], arm["arm"]) for pair in plan["pairs"] for arm in pair["arms"]]


def read_export_manifest(path: Path) -> dict[str, str]:
    """We read the exports' MANIFEST.sha256.csv into relative path to sha256, refusing a missing file or a repeated path."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"perception: {path} is absent, so the frame records cannot be held to the export cli collect sealed; run cli collect first")
    digests: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            relative = row["relative_path"]
            if relative in digests:
                raise ValueError(f"perception: {path} lists {relative} twice")
            digests[relative] = row["sha256"]
    return digests


def read_validation(path: Path) -> dict:
    """We read the attempt's validation report into its overall verdict and each check's status, naming an absent report as absent."""
    if not Path(path).is_file():
        return {"overall": "absent", "checks": {}, "sha256": None}
    with open(path, encoding="utf-8") as stream:
        report = json.load(stream)
    return {"overall": report.get("overall"), "checks": {check.get("name"): check.get("status") for check in report.get("checks", [])}, "sha256": export.sha256_file(path)}


def build_steps(rows: list[dict], missions: list[tuple[str, str]]) -> list[dict]:
    """We group frame record rows into capture steps holding one image per renderer label, deduplicating the replay rows that repeat a closed-loop image, and order them by mission, episode and step."""
    missing_columns = [column for column in FRAME_RECORD_COLUMNS if rows and column not in rows[0]]
    if missing_columns:
        raise ValueError(f"perception: frame records lack the columns {missing_columns}; detected {sorted(rows[0])}")
    by_key: dict[tuple, dict] = {}
    for number, row in enumerate(rows, start=2):
        if row["capture_kind"] != base.CAPTURE_AUTOMATIC:
            raise ValueError(f"perception: frame records line {number} has capture_kind {row['capture_kind']!r}; only {base.CAPTURE_AUTOMATIC!r} frames are exported (README section 7)")
        label = row["renderer_label"]
        if label not in RENDERER_LABELS:
            raise ValueError(f"perception: frame records line {number} names renderer_label {label!r}, expected one of {RENDERER_LABELS}")
        key = (row["pair_id"], row["arm"], int(row["episode_id"]), int(row["control_step"]))
        image = {"renderer_label": label, "renderer_code_name": row["renderer_code_name"], "image_path": _relative_image_path(row["image_path"], number), "image_sha256": row["image_sha256"], "image_bytes": int(row["image_bytes"]), "width": int(row["width"]), "height": int(row["height"])}
        slot = by_key.setdefault(key, {})
        if label in slot:
            if slot[label] != image:
                raise ValueError(f"perception: step {key} renderer {label} is named by two frame record rows with different images: {slot[label]} and {image}")
            continue
        slot[label] = image
    order = {mission: index for index, mission in enumerate(missions)}
    unplanned = sorted({key[:2] for key in by_key} - set(order))
    if unplanned:
        raise ValueError(f"perception: frame records name missions {unplanned} that the plan does not hold; planned {missions}")
    sizes = {(image["width"], image["height"]) for slot in by_key.values() for image in slot.values()}
    if len(sizes) > 1:
        raise ValueError(f"perception: the frame records mix image sizes {sorted(sizes)}; one attempt flies one resolution, so the batches cannot be stacked")
    steps = []
    for key in sorted(by_key, key=lambda item: (order[item[:2]], item[2], item[3])):
        slot = by_key[key]
        absent = [label for label in RENDERER_LABELS if label not in slot]
        if absent:
            raise ValueError(f"perception: step {key} lacks the {absent} image(s); frame_pairing requires both renderers at every capture step")
        steps.append({**dict(zip(STEP_KEY_COLUMNS, key)), "images": {label: slot[label] for label in RENDERER_LABELS}})
    return steps


def discover(attempt_root: Path, missions: list[tuple[str, str]], require_pass: bool, gated: bool = False) -> dict:
    """We read the collected frame records of ATTEMPT_ROOT after holding them to the export manifest and, when REQUIRE_PASS, to a passing validation report, and return every capture step in mission order; a GATED attempt whose only short check is truth_firewall waiting for this very recompute is scored, with that recorded."""
    exports = Path(attempt_root) / EXPORTS_DIR
    table = exports / FRAME_RECORDS_FILE
    if not table.is_file():
        raise FileNotFoundError(f"perception: {table} is absent; the scoring step reads the frame records cli collect exports, so run cli collect first")
    manifest_path = exports / export.MANIFEST_NAME
    sealed = read_export_manifest(manifest_path)
    digest = export.sha256_file(table)
    if sealed.get(FRAME_RECORDS_FILE) != digest:
        raise ValueError(f"perception: {table} sha256 {digest} differs from the {sealed.get(FRAME_RECORDS_FILE)} that {manifest_path} sealed; the export changed after collect, so collect again")
    validation = read_validation(exports / VALIDATION_FILE)
    failing = sorted(name for name, status in validation["checks"].items() if status not in (VALIDATION_PASS, "not_applicable"))
    if validation["overall"] != VALIDATION_PASS and gated and awaiting_recompute_only(exports / VALIDATION_FILE):
        # the gated attempt's truth_firewall F6 compares its in-flight masks with these tables, so it cannot pass before they exist
        validation = {**validation, "relaxed": f"truth_firewall not_run, {gate_awaiting_phrase()}"}
        print(f"perception: {exports / VALIDATION_FILE} overall {validation['overall']!r}; the only short check is truth_firewall {gate_awaiting_phrase()}, so this gated attempt is scored to complete it", flush=True)
    elif validation["overall"] != VALIDATION_PASS:
        message = f"perception: {exports / VALIDATION_FILE} overall {validation['overall']!r} with checks {failing} not passing"
        if require_pass:
            raise ValueError(f"{message}; a result is citable only from a passing attempt (clean_memory included), so run cli receipt or fix the attempt, or set R2P_PERCEPTION_REQUIRE_PASS=0 to score it anyway with the verdict recorded in the sidecar")
        print(f"{message}; scoring anyway because R2P_PERCEPTION_REQUIRE_PASS=0, recorded in the sidecar", flush=True)
    with open(table, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    steps = build_steps(rows, missions)
    present = {(step["pair_id"], step["arm"]) for step in steps}
    without = [list(mission) for mission in missions if mission not in present]
    seeds = read_flight_seeds(exports, sealed, steps)
    print(f"perception discover attempt={attempt_root} frame_records_sha256={digest[:16]} rows={len(rows)} steps={len(steps)} images={len(steps) * len(RENDERER_LABELS)} missions={len(missions) - len(without)} missions_without_frames={without} validation={validation['overall']} flight_seeds={seeds['seeds']} episodes_without_seed={seeds['episodes_without_seed']}", flush=True)
    return {"frame_records_sha256": digest, "export_manifest_sha256": export.sha256_file(manifest_path), "validation": validation, "steps": steps, "rows": len(rows), "missions_without_frames": without, "flight_seeds": seeds}


def gate_awaiting_phrase() -> str:
    """We name the reason a gated attempt's truth_firewall carries while its offline recompute is missing."""
    from r2p_harness import perception_gate
    return perception_gate.AWAITING_RECOMPUTE


def awaiting_recompute_only(path: Path) -> bool:
    """We tell whether a validation report's only check short of pass is truth_firewall not_run waiting for the offline recompute."""
    if not Path(path).is_file():
        return False
    with open(path, encoding="utf-8") as stream:
        report = json.load(stream)
    return awaiting_only(report)


def awaiting_only(report: dict) -> bool:
    """We tell whether the checks of REPORT pass or are not applicable except truth_firewall, which is not_run waiting for the offline recompute."""
    short = [check for check in report.get("checks", []) if check.get("status") not in (VALIDATION_PASS, "not_applicable")]
    return len(short) == 1 and short[0].get("name") == "truth_firewall" and short[0].get("status") == "not_run" and str(short[0].get("details", "")).startswith(gate_awaiting_phrase())


def read_flight_seeds(exports: Path, sealed: dict[str, str], steps: list[dict]) -> dict:
    """We read the flight seed of every scored episode from the sealed episode_records.csv, the seeds a fine-tuned model's training flights must not share, recording an absent table or seed as unknown rather than refusing a package model that needs none."""
    table = Path(exports) / EPISODE_RECORDS_FILE
    unknown = {"seeds": None, "episode_records_sha256": None, "episodes_without_seed": None}
    if EPISODE_RECORDS_FILE not in sealed or not table.is_file():
        return {**unknown, "note": f"{table} is not in the sealed export, so the scored flights' seeds are unknown"}
    digest = export.sha256_file(table)
    if sealed[EPISODE_RECORDS_FILE] != digest:
        raise ValueError(f"perception: {table} sha256 {digest} differs from the {sealed[EPISODE_RECORDS_FILE]} the export manifest sealed; the export changed after collect, so collect again")
    by_episode: dict[tuple, set[int]] = {}
    with open(table, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if EPISODE_SEED_COLUMN not in (reader.fieldnames or []):
            return {**unknown, "episode_records_sha256": digest, "note": f"{table} carries no {EPISODE_SEED_COLUMN!r} column, so the scored flights' seeds are unknown"}
        for row in reader:
            cell = str(row.get(EPISODE_SEED_COLUMN) or "").strip()
            entry = by_episode.setdefault((row["pair_id"], row["arm"], int(row["episode_id"])), set())
            if cell.lstrip("-").isdigit():
                entry.add(int(cell))
    episodes = sorted({(step["pair_id"], step["arm"], int(step["episode_id"])) for step in steps})
    missing = [list(episode) for episode in episodes if not by_episode.get(episode)]
    seeds = sorted({seed for episode in episodes for seed in by_episode.get(episode, ())})
    return {"seeds": seeds, "episode_records_sha256": digest, "episodes_without_seed": missing, "note": None}


def _relative_image_path(text: str, number: int) -> str:
    """We accept an image path only when it is relative and stays inside the attempt root, as README section 7 writes it."""
    candidate = Path(text)
    if candidate.is_absolute() or ".." in candidate.parts or not text:
        raise ValueError(f"perception: frame records line {number} image_path {text!r} is not a path inside the attempt root")
    return candidate.as_posix()


def parse_model_token(token: str) -> dict:
    """We read one --model token: deeplabv3_r50 (the package's recommended seed), deeplabv3_r50_s<k>, or NAME[:TAG]=BEST_PT for a fine-tuned checkpoint."""
    text = token.strip()
    original = _ORIGINAL_TOKEN.match(text)
    if original:
        return {"source": SOURCE_PACKAGE, "model": ORIGINAL_MODEL, "seed": int(original.group(1)) if original.group(1) else None}
    contender = _CONTENDER_TOKEN.match(text)
    if contender:
        path = Path(os.path.abspath(os.path.expanduser(contender.group(3))))
        return {"source": SOURCE_CONTENDER, "model": contender.group(1), "tag": contender.group(2), "path": path}
    raise ValueError(f"perception --model {token!r} is neither {ORIGINAL_MODEL}, {ORIGINAL_MODEL}_s<seed> nor NAME[:TAG]=BEST_PT")


def parse_sha_manifest(text: str, source) -> dict[str, str]:
    """We read sha256sum lines '<64 hex>  <relative path>' into path to digest, refusing a malformed or repeated line."""
    digests: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = _SHA_LINE.match(line)
        if not match:
            raise ValueError(f"perception: {source} line {number} {line!r} is not '<sha256>  <path>'")
        if match.group(2) in digests:
            raise ValueError(f"perception: {source} lists {match.group(2)} twice")
        digests[match.group(2)] = match.group(1)
    return digests


def read_package(package_root) -> dict:
    """We read Group 2's frozen package: its MANIFEST.sha256, then release.json held to it, refusing a release of another schema."""
    root = Path(package_root)
    manifest_path = root / PACKAGE_MANIFEST
    manifest = parse_sha_manifest(manifest_path.read_text(encoding="utf-8"), manifest_path)
    release_path = root / PACKAGE_RELEASE
    release_sha = export.sha256_file(release_path)
    if manifest.get(PACKAGE_RELEASE) != release_sha:
        raise ValueError(f"perception: {release_path} sha256 {release_sha} differs from {manifest.get(PACKAGE_RELEASE)} in {manifest_path}")
    with open(release_path, encoding="utf-8") as stream:
        release = json.load(stream)
    if release.get("schema") != PACKAGE_RELEASE_SCHEMA:
        raise ValueError(f"perception: {release_path} schema {release.get('schema')!r}, expected {PACKAGE_RELEASE_SCHEMA!r}")
    card = root / PACKAGE_CARD
    card_sha = export.sha256_file(card) if card.is_file() else None
    print(f"perception package root={root} release_id={release.get('release_id')} model={release.get('model')} seeds={release.get('model_seeds')} recommended_seed={release.get('recommended_model_seed')} manifest_sha256={export.sha256_file(manifest_path)[:16]} release_sha256={release_sha[:16]}", flush=True)
    return {"root": root, "manifest": manifest, "manifest_sha256": export.sha256_file(manifest_path), "release": release, "release_sha256": release_sha, "model_card_sha256": card_sha, "model_card_listed": manifest.get(PACKAGE_CARD)}


def package_file(package: dict, pin_key: str) -> dict:
    """We locate one pinned file of the package at frozen/<pin key>/<pinned basename> and hold its own sha256 and bytes to the release pin and to MANIFEST.sha256."""
    pins = package["release"].get("pins") or {}
    if pin_key not in pins:
        raise KeyError(f"perception: {package['root'] / PACKAGE_RELEASE} pins no {pin_key!r}; pins {sorted(pins)}")
    pin = pins[pin_key]
    relative = f"{PACKAGE_FROZEN_DIR}/{pin_key}/{Path(pin['path']).name}"
    path = package["root"] / relative
    digest = export.sha256_file(path)
    size = path.stat().st_size
    listed = package["manifest"].get(relative)
    problems = []
    if listed != pin["sha256"]:
        problems.append(f"{PACKAGE_MANIFEST} lists {listed} for {relative}")
    if digest != pin["sha256"]:
        problems.append(f"the file hashes to {digest}")
    if size != int(pin["bytes"]):
        problems.append(f"the file holds {size} bytes against the pinned {pin['bytes']}")
    if problems:
        raise ValueError(f"perception: package file {path} does not match release pin {pin_key} sha256 {pin['sha256']}: {'; '.join(problems)}")
    print(f"perception package file pin={pin_key} path={path} sha256={digest[:16]} bytes={size} verified_against={PACKAGE_MANIFEST},{PACKAGE_RELEASE}", flush=True)
    return {"pin": pin_key, "path": path.as_posix(), "relative": relative, "sha256": digest, "bytes": size, "pinned_from": pin["path"], "verified_against": [f"{PACKAGE_MANIFEST}:{relative}", f"{PACKAGE_RELEASE}:pins.{pin_key}"]}


def group2_families(contract: dict) -> dict[str, int]:
    """We derive Group 2's family table from the v1 semantic contract exactly as their trainer does: background 0, then each group2_mask family in order of its lowest contract id."""
    raw = contract.get("classes")
    if not isinstance(raw, dict) or not raw or not all(isinstance(meta, dict) and "group2_mask" in meta and "id" in meta for meta in raw.values()):
        raise ValueError("perception: the semantic contract needs a classes map with id and group2_mask on every class for the group2 taxonomy")
    ordered = sorted(raw.items(), key=lambda item: item[1]["id"])
    families = list(dict.fromkeys(meta["group2_mask"] for _name, meta in ordered))
    return {GROUP2_BACKGROUND: 0, **{family: index + 1 for index, family in enumerate(families)}}


def resolve_models(tokens: list[str], knobs: dict) -> list[dict]:
    """We turn each model token into a spec: Group 2's package original at its recommended or named seed with its checkpoint and class contract verified, or a fine-tuned checkpoint hashed for G2_benchmark's own loader."""
    specs, package = [], None
    for token in tokens:
        parsed = parse_model_token(token)
        if parsed["source"] == SOURCE_PACKAGE:
            package = package or read_package(knobs["R2P_PERCEPTION_G2_PACKAGE"])
            specs.append(_package_spec(parsed, package, knobs["R2P_PERCEPTION_ORIGINAL_INPUT_MODE"]))
        else:
            path = parsed["path"]
            if not path.is_file():
                raise FileNotFoundError(f"perception: checkpoint {path} of --model {token!r} does not exist")
            digest = export.sha256_file(path)
            print(f"perception checkpoint model={parsed['model']} tag={parsed['tag']} path={path} sha256={digest[:16]} bytes={path.stat().st_size}", flush=True)
            specs.append({"source": SOURCE_CONTENDER, "model": parsed["model"], "tag": parsed["tag"], "variant": parsed["tag"] or path.stem, "checkpoint": path.as_posix(), "checkpoint_sha256": digest, "checkpoint_bytes": path.stat().st_size, "checkpoint_verified_against": ["sha256 of the file named on the command line, held again by G2_benchmark eval/score.py contender_spec"], "package": None})
    ids = [spec.get("model_id") for spec in specs if spec.get("model_id")]
    if len(set(ids)) != len(ids):
        raise ValueError(f"perception: models named more than once {ids}")
    return specs


def _package_spec(parsed: dict, package: dict, input_mode: str) -> dict:
    """We build the spec of Group 2's original at one seed: checkpoint and class contract verified, family table read from the contract, input mode from the knob."""
    release = package["release"]
    if release.get("model") != ORIGINAL_MODEL:
        raise ValueError(f"perception: package release model {release.get('model')!r}, expected {ORIGINAL_MODEL!r}")
    seeds = [int(seed) for seed in release.get("model_seeds", [])]
    seed = int(release["recommended_model_seed"]) if parsed["seed"] is None else parsed["seed"]
    if seed not in seeds:
        raise ValueError(f"perception: seed {seed} is not one of the package seeds {seeds}")
    checkpoint = package_file(package, SEED_PIN.format(seed=seed))
    contract_file = package_file(package, PACKAGE_CONTRACT_PIN)
    training = release.get("training_data") or {}
    if training.get("taxonomy") != PACKAGE_TAXONOMY:
        raise ValueError(f"perception: package training taxonomy {training.get('taxonomy')!r}; the family rule we apply belongs to {PACKAGE_TAXONOMY!r}")
    table_digest = str(training.get("class_table_digest") or "")
    if not table_digest or not contract_file["sha256"].startswith(table_digest):
        raise ValueError(f"perception: package class_table_digest {table_digest!r} does not prefix the contract sha256 {contract_file['sha256']}")
    with open(contract_file["path"], encoding="utf-8") as stream:
        classes = group2_families(json.load(stream))
    variant = f"{ORIGINAL_MODEL}_s{seed}"
    return {"source": SOURCE_PACKAGE, "model": ORIGINAL_MODEL, "seed": seed, "tag": None, "variant": variant, "model_id": f"{variant}_{input_mode}", "input_mode": input_mode, "checkpoint": checkpoint["path"], "checkpoint_sha256": checkpoint["sha256"], "checkpoint_bytes": checkpoint["bytes"], "checkpoint_verified_against": checkpoint["verified_against"], "classes": classes, "classes_source": {"path": contract_file["path"], "sha256": contract_file["sha256"], "rule": "Group 2 _group2_families: background 0, group2_mask families by lowest contract id"}, "logit_bias": None, "provenance": {"pinned_from": checkpoint["pinned_from"], "recommended_model_seed": release.get("recommended_model_seed"), "training_commit": release.get("training_commit"), "seed_summary": (release.get("seed_summary") or {}).get(str(seed))}, "package": {"root": Path(package["root"]).as_posix(), "release_id": release.get("release_id"), "manifest_sha256": package["manifest_sha256"], "release_sha256": package["release_sha256"], "model_card_sha256": package["model_card_sha256"], "model_card_listed_sha256": package["model_card_listed"]}}


def mask_sha256(mask) -> str:
    """We hash a predicted mask as its uint8 bytes in C order, the definition every frames.csv mask_sha256 follows."""
    array = np.ascontiguousarray(mask)
    if array.dtype != np.uint8 or array.ndim != 2:
        raise ValueError(f"mask_sha256 expects a uint8 HxW mask, detected {array.dtype} {array.shape}")
    return hashlib.sha256(array.tobytes()).hexdigest()


def class_pixels(mask, classes: int) -> list[int]:
    """We count the pixels of each class id in a uint8 mask, refusing an id outside the class table."""
    counts = np.bincount(np.asarray(mask).reshape(-1), minlength=classes)
    if counts.size != classes:
        raise ValueError(f"class_pixels: mask holds ids up to {counts.size - 1} but the class table has {classes} ids")
    return [int(value) for value in counts]


def pair_counts(first, second, classes: int) -> dict:
    """We count the pixels two masks of one capture step agree on and their per-class intersection, the integers every pair metric derives from."""
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape:
        raise ValueError(f"pair_counts: masks of shapes {a.shape} and {b.shape} cannot be compared pixel by pixel")
    agree = a == b
    inter = np.bincount(a[agree].reshape(-1), minlength=classes)
    if inter.size != classes:
        raise ValueError(f"pair_counts: masks hold ids up to {inter.size - 1} but the class table has {classes} ids")
    return {"pixels": int(a.size), "agree_px": int(agree.sum()), "inter_px": [int(value) for value in inter]}


def iou_values(inter_px: list[int], first_px: list[int], second_px: list[int]) -> list[float | None]:
    """We return each class's intersection over union of two masks, None where neither mask holds the class."""
    values = []
    for inter, first, second in zip(inter_px, first_px, second_px, strict=True):
        union = first + second - inter
        if union < 0 or inter > min(first, second):
            raise ValueError(f"iou_values: intersection {inter} is inconsistent with class counts {first} and {second}")
        values.append(inter / union if union else None)
    return values


def mean_defined(values: list) -> tuple[float | None, int]:
    """We average the defined values and return the mean, None when none is defined, with their count."""
    defined = [value for value in values if value is not None]
    return (sum(defined) / len(defined) if defined else None), len(defined)


def frame_columns(names: list[str]) -> list[str]:
    """We name the frames.csv columns: the fixed keys, then each class's pixel count and pixel fraction."""
    return [*FRAME_FIXED_COLUMNS, *(f"px_{name}" for name in names), *(f"frac_{name}" for name in names)]


def pair_columns(names: list[str]) -> list[str]:
    """We name the pairs.csv columns: the fixed keys and agreement, then each class's RT-versus-PT IoU."""
    return [*PAIR_FIXED_COLUMNS, *(f"iou_{name}" for name in names)]


def mission_columns(names: list[str]) -> list[str]:
    """We name the missions.csv columns: the mission keys and mean agreement, then each class's mean IoU and the steps it was defined on."""
    return [*MISSION_FIXED_COLUMNS, *(column for name in names for column in (f"iou_{name}_mean", f"iou_{name}_steps"))]


def step_tables(steps: list[dict], records: dict[tuple, dict], names: list[str], model_id: str, key: str) -> tuple[list[dict], list[dict]]:
    """We build the frames.csv and pairs.csv rows of every discovered step from its journal record, refusing a step without one."""
    frames, pair_rows = [], []
    for step in steps:
        step_key = step_key_of(step)
        record = records.get(step_key)
        if record is None:
            raise ValueError(f"perception: step {step_key} has no journal record; the scoring did not finish")
        base_row = {column: step[column] for column in STEP_KEY_COLUMNS}
        per_label = record["frames"]
        for label in RENDERER_LABELS:
            frame, image = per_label[label], step["images"][label]
            pixels = record["pixels"]
            frames.append({**base_row, "renderer_label": label, "renderer_code_name": image["renderer_code_name"], "model_id": model_id, "scoring_key": key, "image_path": image["image_path"], "image_sha256": image["image_sha256"], "width": image["width"], "height": image["height"], "pixels": pixels, "mask_sha256": frame["mask_sha256"], "mask_path": frame["mask_path"], "mask_file_sha256": frame["mask_file_sha256"], **{f"px_{name}": count for name, count in zip(names, frame["class_px"], strict=True)}, **{f"frac_{name}": count / pixels for name, count in zip(names, frame["class_px"], strict=True)}})
        first, second = (per_label[label]["class_px"] for label in RENDERER_LABELS)
        ious = iou_values(record["inter_px"], first, second)
        pair_rows.append({**base_row, "model_id": model_id, "scoring_key": key, "pixels": record["pixels"], "agree_px": record["agree_px"], "pixel_agreement": record["agree_px"] / record["pixels"], **{f"{label}_image_sha256": step["images"][label]["image_sha256"] for label in RENDERER_LABELS}, **{f"{label}_mask_sha256": per_label[label]["mask_sha256"] for label in RENDERER_LABELS}, **{f"iou_{name}": value for name, value in zip(names, ious, strict=True)}})
    return frames, pair_rows


def mission_rows(pair_rows: list[dict], missions: list[tuple[str, str]], names: list[str], model_id: str, key: str) -> list[dict]:
    """We average every pairs.csv metric over the capture steps of each mission, skipping a mission without scored steps; the two missions of a null pair repeat one flight, so G3-09 resamples pairs, not these rows."""
    rows = []
    for pair_id, arm in missions:
        members = [row for row in pair_rows if row["pair_id"] == pair_id and row["arm"] == arm]
        if not members:
            continue
        agreement, _count = mean_defined([row["pixel_agreement"] for row in members])
        row = {"pair_id": pair_id, "arm": arm, "model_id": model_id, "scoring_key": key, "episodes": len({member["episode_id"] for member in members}), "steps": len(members), "pixel_agreement_mean": agreement}
        for name in names:
            mean, count = mean_defined([member[f"iou_{name}"] for member in members])
            row[f"iou_{name}_mean"], row[f"iou_{name}_steps"] = mean, count
        rows.append(row)
    return rows


def step_key_of(step: dict) -> tuple:
    """We key a step or a journal record by pair, arm, episode and control step."""
    return tuple(step[column] for column in STEP_KEY_COLUMNS)


def mask_relative_path(model_id: str, step: dict, label: str) -> str:
    """We place one predicted mask under perception/<model_id>/masks/<pair>/<arm>/episode_<e>/step_<s>/<label>.png relative to the output root."""
    return f"{PERCEPTION_DIR}/{model_id}/{MASKS_DIR}/{step['pair_id']}/{step['arm']}/episode_{step['episode_id']}/step_{int(step['control_step']):08d}/{label}.png"


def read_journal(path: Path) -> dict:
    """We parse the journal into its runs in order, each with its open record, step records and close record, dropping a torn final line with a printed note and refusing any other unreadable line."""
    runs: dict[str, dict] = {}
    torn = None
    if not Path(path).is_file():
        return {"runs": runs, "torn": torn}
    pieces = Path(path).read_bytes().split(b"\n")
    for number, raw in enumerate(pieces, start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            if number == len(pieces):
                torn = {"line": number, "bytes": len(raw)}
                print(f"perception journal {path} drops a torn final line {number} of {len(raw)} bytes left by an interrupted write", flush=True)
                continue
            raise ValueError(f"perception: journal {path} line {number} is not JSON ({exc}); move {Path(path).parent} aside to score again") from exc
        kind, run_id = record.get("type"), record.get("run_id")
        if kind == JOURNAL_OPEN:
            if run_id in runs:
                raise ValueError(f"perception: journal {path} opens run {run_id} twice")
            runs[run_id] = {"open": record, "steps": [], "close": None}
        elif kind in (JOURNAL_STEP, JOURNAL_CLOSE):
            if run_id not in runs:
                raise ValueError(f"perception: journal {path} line {number} names run {run_id} before its {JOURNAL_OPEN}")
            if kind == JOURNAL_STEP:
                runs[run_id]["steps"].append(record)
            elif runs[run_id]["close"] is not None:
                raise ValueError(f"perception: journal {path} closes run {run_id} twice")
            else:
                runs[run_id]["close"] = record
        else:
            raise ValueError(f"perception: journal {path} line {number} has type {kind!r}")
    return {"runs": runs, "torn": torn}


def judge_runs(runs: dict, key: str, current_start, current_run_id: str) -> dict:
    """We decide which earlier runs' steps stand: a closed run by its own ECC verdict, an unclosed one by the window from its start snapshot to this run's, and refuse any run scored under another key."""
    foreign = sorted({run["open"].get("key") for run in runs.values()} - {key})
    if foreign:
        raise ValueError(f"perception: the journal holds runs scored under scoring keys {foreign}, not this run's {key}; the model, its code, the frameworks, the device, the batch size or the frame records changed, so move the model's perception/<model_id>/ folder aside to score again")
    kept: dict[tuple, dict] = {}
    closes, verdicts = {}, []
    for run_id, run in runs.items():
        close = run["close"]
        if close is None:
            close = _bounded_close(run["open"], current_start, current_run_id)
        closes[run_id] = close
        repeated = 0
        for record in run["steps"]:
            step_key = tuple(record["step"])
            if not close["clean"]:
                continue
            if step_key in kept:
                repeated += 1
                continue
            kept[step_key] = record
        verdicts.append({"run_id": run_id, "clean": close["clean"], "bounded_by": close.get("bounded_by"), "steps": len(run["steps"]), "steps_kept": len(run["steps"]) - repeated if close["clean"] else 0, "problems": close.get("problems", [])})
        print(f"perception journal run={run_id} job_id={run['open'].get('job_id')} steps={len(run['steps'])} clean={close['clean']} bounded_by={close.get('bounded_by')} repeated={repeated} problems={close.get('problems', [])}", flush=True)
    return {"kept": kept, "closes": closes, "verdicts": verdicts}


def _bounded_close(opened: dict, current_start, current_run_id: str) -> dict:
    """We close a run that ended without its own end snapshot at this run's start snapshot: if nothing rose in between on the same card, nothing rose during it."""
    if opened.get("device_type") == _DEVICE_CPU:
        problems = []
    elif current_start is None:
        problems = [f"perception run {opened.get('run_id')} has no end snapshot and this run reads none, so its memory cannot be shown clean"]
    else:
        problems = slurm.ecc_problems(opened.get("ecc_start"), current_start, f"perception run {opened.get('run_id')}")
    return {"type": JOURNAL_CLOSE, "run_id": opened.get("run_id"), "key": opened.get("key"), "ended_utc": None, "bounded_by": current_run_id, "ecc_end": current_start, "problems": problems, "clean": not problems, "stats": None}


def kept_steps_for(steps: list[dict], kept: dict[tuple, dict], out_root: Path, write_masks: bool) -> tuple[dict, list[str]]:
    """We hold every kept journal record to the discovered steps: an image whose sha256 changed refuses the resume, and a mask file that is missing or no longer hashes to its journaled sha256 sends the step back to scoring."""
    current = {step_key_of(step): step for step in steps}
    usable, notes = {}, []
    for step_key, record in kept.items():
        step = current.get(step_key)
        if step is None:
            raise ValueError(f"perception: the journal holds step {step_key}, which the frame records no longer name; move the model's perception/<model_id>/ folder aside to score again")
        for label in RENDERER_LABELS:
            frame = record["frames"][label]
            if frame["image_sha256"] != step["images"][label]["image_sha256"]:
                raise ValueError(f"perception: step {step_key} {label} was scored on image sha256 {frame['image_sha256']} but the frame records now name {step['images'][label]['image_sha256']}; move the model's perception/<model_id>/ folder aside to score again")
        if write_masks:
            changed = [frame.get("mask_path") for frame in record["frames"].values() if not _mask_file_stands(out_root, frame)]
            if changed:
                notes.append(f"step {step_key} rescored: mask files {changed} absent or no longer the journaled bytes and sha256")
                continue
        usable[step_key] = record
    return usable, notes


def _mask_file_stands(out_root: Path, frame: dict) -> bool:
    """We tell whether a journaled mask file is still on disk with its journaled byte count and sha256, so the digest a table names is the file's own."""
    if not frame.get("mask_path"):
        return False
    path = Path(out_root) / frame["mask_path"]
    if not path.is_file() or path.stat().st_size != frame.get("mask_file_bytes"):
        return False
    return export.sha256_file(path) == frame.get("mask_file_sha256")


def compact_journal(path: Path, runs: dict, closes: dict, usable: dict) -> Path:
    """We rewrite the journal atomically with every run's open and close records and only the step records that still stand, so a resume never rereads a dropped step."""
    lines = []
    for run_id, run in runs.items():
        lines.append(run["open"])
        lines.extend(record for record in run["steps"] if usable.get(tuple(record["step"])) is record)
        lines.append(closes[run_id])
    text = "".join(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for record in lines)
    return export.atomic_write_text(path, text)


class Journal:
    """We append journal records as single lines, flushed at once and fsynced on every heartbeat and at close."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.handle = open(self.path, "a", encoding="utf-8")

    def append(self, record: dict) -> None:
        """We write one record as one line and flush it to the kernel."""
        self.handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        self.handle.flush()

    def sync(self) -> None:
        """We fsync the journal so its lines survive a crash of the machine."""
        os.fsync(self.handle.fileno())

    def close(self) -> None:
        """We fsync and close the journal."""
        if not self.handle.closed:
            self.sync()
            self.handle.close()


@contextlib.contextmanager
def exclusive_lock(path: Path):
    """We hold an exclusive flock on PATH for the life of the block, refusing at once when another scoring process holds it."""
    handle = open(path, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"perception: another process holds {path}; two scoring runs of one model on one output root would interleave their journal") from exc
        yield path
    finally:
        handle.close()


def g2_modules(root: Path) -> dict:
    """We import the G2_benchmark modules that own loading, preprocessing and decoding from ROOT, refuse a copy found anywhere else, and return them with the sha256 of a fixed set of files, every module of G2_CODE_FOLDERS and the package's own __init__, so the scoring key never depends on what else the process imported."""
    import importlib

    root = Path(root).resolve()
    if root.as_posix() not in sys.path:
        sys.path.insert(0, root.as_posix())
    modules = {name: importlib.import_module(dotted) for name, dotted in G2_MODULES.items()}
    for name, module in modules.items():
        location = Path(module.__file__).resolve()
        if root not in location.parents:
            raise ImportError(f"perception: {G2_MODULES[name]} loaded from {location}, not from the model code root {root}; another G2_benchmark shadows it on sys.path")
    package_init = root / G2_PACKAGE / "__init__.py"
    files = {f"{G2_PACKAGE}/{relative}": digest for relative, digest in modules["checkpoints"].code_hashes(*G2_CODE_FOLDERS).items()}
    files[package_init.relative_to(root).as_posix()] = export.sha256_file(package_init)
    # a G2_benchmark module loaded from ROOT outside the hashed folders could shape a mask without moving the key, so the declared set must cover every one in use
    loaded = sorted(Path(module.__file__).resolve().relative_to(root).as_posix() for module in list(sys.modules.values()) if getattr(module, "__file__", None) and (root / G2_PACKAGE) in Path(module.__file__).resolve().parents)
    outside = [relative for relative in loaded if relative not in files]
    if outside:
        raise ImportError(f"perception: G2_benchmark modules {outside} are loaded from {root} but lie outside the hashed folders {list(G2_CODE_FOLDERS)}, so the scoring key would not name them")
    print(f"perception model code root={root} hashed_files={len(files)} folders={list(G2_CODE_FOLDERS)} loaded_g2_modules={len(loaded)}", flush=True)
    return {"modules": modules, "root": root.as_posix(), "files": dict(sorted(files.items()))}


def frameworks(torch) -> dict:
    """We record the versions every predicted mask depends on."""
    import PIL
    import torchvision

    return {"python": platform.python_version(), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__, "pillow": PIL.__version__}


def prepare_model(spec: dict, g2: dict, discovery: dict, attempt_id: str) -> tuple[dict, object]:
    """We build one model's G2_benchmark scorer spec with its network on the CPU, the half of ModelSpec.load that reads and checks the checkpoint, and complete our spec with its id, class table, logit bias and provenance, so nothing reaches the GPU before the model's ECC window opens."""
    score, checkpoints, taxonomy = (g2["modules"][name] for name in ("score", "checkpoints", "taxonomy"))
    started = time.monotonic()
    if spec["source"] == SOURCE_PACKAGE:
        model_spec = score.ModelSpec(spec["model_id"], spec["model"], spec["variant"], spec["input_mode"], Path(spec["checkpoint"]), spec["checkpoint_sha256"], kind=ORIGINAL_MODEL)
        # ModelSpec.load reads an original through this strict, hash-checked loader and then only moves it, so setting net keeps its exact path
        model_spec.net = checkpoints.load_original(model_spec.kind, model_spec.checkpoint, model_spec.checkpoint_sha256)
    else:
        if spec["model"] not in checkpoints.CONTENDERS:
            raise ValueError(f"perception: --model {spec['model']!r} is not a model G2_benchmark scores; expected one of {checkpoints.CONTENDERS} or {ORIGINAL_MODEL}")
        model_spec = score.contender_spec(spec["model"], spec["checkpoint"], spec["tag"])
        if model_spec.checkpoint_sha256 != spec["checkpoint_sha256"]:
            raise ValueError(f"perception: {spec['checkpoint']} hashed {spec['checkpoint_sha256']} when resolved and {model_spec.checkpoint_sha256} when loaded; it changed in between")
        loaded, meta = checkpoints.load_checkpoint(spec["checkpoint"])
        model_spec.net = loaded
        provenance = meta.get("provenance") or {}
        variant = "_".join(part for part in (spec["model"], spec["tag"]) if part)
        model_id = f"{variant}_{model_spec.input_mode}"
        leak = training_seed_check(score, model_spec, discovery["flight_seeds"], model_id, attempt_id)
        spec = {**spec, "model_id": model_id, "input_mode": model_spec.input_mode, "classes": dict(meta["classes"]), "classes_source": {"path": spec["checkpoint"], "sha256": spec["checkpoint_sha256"], "rule": "the checkpoint's own classes (g3-seg-checkpoint-v1)"}, "logit_bias": None if model_spec.logit_bias is None else [float(value) for value in model_spec.logit_bias], "provenance": {key: provenance.get(key) for key in ("init_seed", "init_sha256", "train_fingerprint", "train_seeds", "selected_epoch", "dataset_id", "code_sha256")}, "training_seed_check": leak}
    table = taxonomy.class_table(spec["classes"])
    spec = {**spec, "class_names": list(table["names"])}
    print(f"perception model prepared on the cpu model_id={spec['model_id']} source={spec['source']} input_mode={spec['input_mode']} checkpoint_sha256={spec['checkpoint_sha256'][:16]} classes={spec['class_names']} logit_bias={spec['logit_bias']} elapsed_s={time.monotonic() - started:.1f}", flush=True)
    return spec, model_spec


def training_seed_check(score, model_spec, flight_seeds: dict, model_id: str, attempt_id: str) -> dict:
    """We hold a fine-tuned model's training flights to the scored flights with G2_benchmark's own check_training_set, which refuses a shared seed and a model that records no training seeds; the attempt is never the model's training split, so its mismatch is always allowed and the leak check always runs."""
    seeds, missing = flight_seeds.get("seeds"), flight_seeds.get("episodes_without_seed")
    if seeds is None or missing:
        reason = flight_seeds.get("note") or f"the episodes {missing} carry no seed"
        raise ValueError(f"perception: {model_id} is a fine-tuned model, but the scored flights' seeds are unknown ({reason}), so its training flights cannot be checked for a leak")
    attempt_split = f"r2p-attempt:{attempt_id}"
    score.check_training_set(model_spec.train_fingerprint, model_spec.train_seeds, {"train_fingerprint": attempt_split}, [{"seed": seed} for seed in seeds], allow_mismatch=True, label=f"perception {model_id}")
    print(f"perception training seeds model_id={model_id} train_seeds={len(model_spec.train_seeds)} scored_flight_seeds={seeds} shared=[] rule=G2_benchmark eval/score.py check_training_set", flush=True)
    return {"rule": "G2_benchmark eval/score.py check_training_set with allow_mismatch against the attempt's flights", "train_fingerprint": model_spec.train_fingerprint, "train_seed_count": len(model_spec.train_seeds), "scored_flight_seeds": seeds, "shared_seeds": []}


def place_model(model_spec, spec: dict, device):
    """We move a prepared network onto the scoring device through ModelSpec.load, the placement eval/score.py uses (channels_last, eval mode), inside the caller's ECC window."""
    started = time.monotonic()
    net = model_spec.load(device)
    print(f"perception model placed model_id={spec['model_id']} device={device} elapsed_s={time.monotonic() - started:.1f}", flush=True)
    return net


@contextlib.contextmanager
def scoring_precision(infer, torch, deterministic: bool):
    """We score inside G2_benchmark's eval_precision (no autograd, fp32 with TF32, cuDNN benchmarking off) with cuDNN's deterministic mode as the knob sets it, and yield the flags observed inside."""
    saved = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = bool(deterministic)
    try:
        with infer.eval_precision(False):
            yield {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic, "grad_enabled": torch.is_grad_enabled(), "bf16_autocast": False}
    finally:
        torch.backends.cudnn.deterministic = saved


class ImageSource:
    """We decode, hash-check and prepare one capture image per item, the work G2_benchmark's FrameDataset does for score.py, inside the loader workers."""

    def __init__(self, attempt_root: Path, images: list[dict], input_mode: str, decode_rgb, prepare):
        self.root, self.images, self.input_mode = Path(attempt_root), images, input_mode
        self.decode_rgb, self.prepare = decode_rgb, prepare

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = self.images[index]
        path = self.root / image["image_path"]
        size = path.stat().st_size
        digest = export.sha256_file(path)
        if size != image["image_bytes"] or digest != image["image_sha256"]:
            raise ValueError(f"perception: {path} holds {size} bytes with sha256 {digest}, the frame records name {image['image_bytes']} bytes with {image['image_sha256']}")
        rgb = self.decode_rgb(path)
        if rgb.shape[:2] != (image["height"], image["width"]):
            raise ValueError(f"perception: {path} decodes to {rgb.shape[1]}x{rgb.shape[0]}, the frame records name {image['width']}x{image['height']}")
        return index, self.prepare(rgb, self.input_mode)


def collate_images(items):
    """We stack prepared HxWx3 uint8 frames into one Nx3xHxW uint8 tensor beside their item indices."""
    import torch

    indices = [index for index, _array in items]
    return indices, torch.from_numpy(np.stack([array for _index, array in items])).permute(0, 3, 1, 2)


def write_mask(mask: np.ndarray, target: Path | None, compress: int) -> dict:
    """We hash one mask and, when TARGET is given, write it as a mode-L PNG through a temporary file and os.replace, returning the hashes and bytes."""
    from PIL import Image

    out = {"mask_sha256": mask_sha256(mask), "mask_file_sha256": None, "mask_file_bytes": None}
    if target is None:
        return out
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.{secrets.token_hex(_TMP_HEX_BYTES)}.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _CREATE_MODE)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            Image.fromarray(mask).save(handle, format="PNG", compress_level=compress)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    out.update(mask_file_sha256=export.sha256_file(target), mask_file_bytes=target.stat().st_size)
    return out


def score_steps(todo: list[dict], context: dict, journal: Journal) -> dict:
    """We score every image of the TODO steps in batches on the device, compare each step's two masks on the device, and journal a step only after both of its masks are written."""
    torch, infer, images_module = context["torch"], context["g2"]["modules"]["infer"], context["g2"]["modules"]["images"]
    knobs, spec, device = context["knobs"], context["spec"], context["device"]
    (net, model_spec), names, out_root = context["net"], spec["class_names"], context["out_root"]
    classes = len(names)
    items = [(index, label, step["images"][label]) for index, step in enumerate(todo) for label in RENDERER_LABELS]
    stats = {"images_scored": 0, "steps_scored": 0, "forward_s": 0.0, "loader_wait_s": 0.0, "first_batch_s": None, "first_batch_images": None, "batches": 0, "precision": None}
    if not items:
        print(f"perception score model_id={spec['model_id']} nothing to score: every step stands in the journal", flush=True)
        return stats
    workers, stall_s = knobs["R2P_PERCEPTION_WORKERS"], knobs["R2P_PERCEPTION_STALL_S"]
    source = ImageSource(context["attempt_root"], [image for _index, _label, image in items], spec["input_mode"], images_module.decode_rgb, infer.prepare)
    loader = torch.utils.data.DataLoader(source, batch_size=knobs["R2P_PERCEPTION_BATCH_SIZE"], shuffle=False, num_workers=workers, collate_fn=collate_images, pin_memory=device.type == _DEVICE_CUDA, prefetch_factor=knobs["R2P_PERCEPTION_PREFETCH"] if workers else None, worker_init_fn=images_module.decode_worker_init if workers else None, timeout=stall_s if workers else 0)
    max_pending = knobs["R2P_PERCEPTION_WRITER_THREADS"] * knobs["R2P_PERCEPTION_PENDING_PER_WRITER"]
    out_hw = (items[0][2]["height"], items[0][2]["width"])
    partners: dict[int, dict] = {}
    pending: deque = deque()
    write_masks, compress = knobs["R2P_PERCEPTION_WRITE_MASKS"], knobs["R2P_PERCEPTION_MASK_PNG_COMPRESS"]
    print(f"perception score start model_id={spec['model_id']} steps={len(todo)} images={len(items)} batch_size={knobs['R2P_PERCEPTION_BATCH_SIZE']} workers={workers} input_mode={spec['input_mode']} out_hw={out_hw} device={device} write_masks={write_masks} max_pending_steps={max_pending}", flush=True)

    def finished(index: int, label: str, entry: dict) -> dict:
        """We wait on one mask write for the stall window, printing a liveness probe and stopping the pass as stalled when it does not finish."""
        waited = time.monotonic()
        try:
            return entry["future"].result(timeout=stall_s)
        except concurrent.futures.TimeoutError as exc:
            what = f"the mask write of step {step_key_of(todo[index])} {label} to {entry['mask_path']}"
            _liveness_probe(context, stats, time.monotonic() - waited, len(pending), what)
            raise PerceptionStalled(f"{what} did not finish within R2P_PERCEPTION_STALL_S={stall_s}") from exc

    def commit(block: bool) -> None:
        """We journal the oldest finished steps in order, waiting on the stall window for their mask writes when BLOCK."""
        while pending:
            index, slot, counts = pending[0]
            if not block and not all(entry["future"].done() for entry in slot.values()):
                return
            written = {label: finished(index, label, entry) for label, entry in slot.items()}
            step = todo[index]
            journal.append({"type": JOURNAL_STEP, "run_id": context["run_id"], "key": context["key"], "step": list(step_key_of(step)), **counts, "scored_utc": _utc_now(), "frames": {label: {"renderer_code_name": step["images"][label]["renderer_code_name"], "image_path": step["images"][label]["image_path"], "image_sha256": step["images"][label]["image_sha256"], "class_px": slot[label]["class_px"], "mask_path": slot[label]["mask_path"], **written[label]} for label in RENDERER_LABELS}})
            pending.popleft()
            stats["steps_scored"] += 1

    started = last_beat = previous = time.monotonic()
    if device.type == _DEVICE_CUDA:
        torch.cuda.reset_peak_memory_stats(device)
    # the loader forks its decode workers here, before this process starts its mask writer threads and the progress bar's monitor thread
    batches = iter(loader)
    writers = ThreadPoolExecutor(max_workers=knobs["R2P_PERCEPTION_WRITER_THREADS"], thread_name_prefix="r2p_mask_writer")
    bar = tqdm(total=len(items), desc=f"perception {spec['model_id']}", unit="image")
    stalled = False
    try:
        with scoring_precision(infer, torch, knobs["R2P_PERCEPTION_CUDNN_DETERMINISTIC"]) as precision:
            stats["precision"] = precision
            while True:
                try:
                    indices, batch = next(batches)
                except StopIteration:
                    break
                except RuntimeError as exc:
                    if "timed out" in str(exc):
                        _liveness_probe(context, stats, time.monotonic() - previous, len(pending), f"the next batch from the {workers} decode workers")
                        raise PerceptionStalled(f"no batch arrived from the {workers} decode workers within R2P_PERCEPTION_STALL_S={stall_s}") from exc
                    raise
                ready = time.monotonic()
                stats["loader_wait_s"] += ready - previous
                x = infer.to_tensor(batch, device)
                logits = infer.logits_at(net, x, out_hw, model_spec.logit_bias)
                if logits.shape[1] != classes:
                    raise ValueError(f"perception: {spec['model_id']} returns {logits.shape[1]} logit channels but its class table names {classes}")
                masks = logits.argmax(1).to(torch.uint8)
                if device.type == _DEVICE_CUDA:
                    torch.cuda.synchronize(device)
                stats["forward_s"] += time.monotonic() - ready
                for position, item_index in enumerate(indices):
                    step_index, label, _image = items[item_index]
                    mask = masks[position]
                    counts = torch.bincount(mask.reshape(-1).long(), minlength=classes)
                    if counts.numel() != classes:
                        raise ValueError(f"perception: a predicted mask holds ids up to {counts.numel() - 1} with {classes} classes")
                    relative = mask_relative_path(spec["model_id"], todo[step_index], label) if write_masks else None
                    future = writers.submit(write_mask, mask.cpu().numpy(), (out_root / relative) if relative else None, compress)
                    slot = partners.setdefault(step_index, {})
                    slot[label] = {"mask": mask, "class_px": [int(value) for value in counts.cpu().tolist()], "future": future, "mask_path": relative}
                    if len(slot) == len(RENDERER_LABELS):
                        partners.pop(step_index)
                        first, second = (slot[name]["mask"] for name in RENDERER_LABELS)
                        agree = first == second
                        inter = torch.bincount(first[agree].long(), minlength=classes)
                        counts_pair = {"pixels": int(first.numel()), "agree_px": int(agree.sum().item()), "inter_px": [int(value) for value in inter.cpu().tolist()]}
                        for entry in slot.values():
                            entry.pop("mask")
                        pending.append((step_index, slot, counts_pair))
                stats["batches"] += 1
                stats["images_scored"] += len(indices)
                if stats["first_batch_s"] is None:
                    stats["first_batch_s"], stats["first_batch_images"] = time.monotonic() - started, len(indices)
                bar.update(len(indices))
                while len(pending) > max_pending:
                    head_index, head_slot, _counts = pending[0]
                    for label, entry in head_slot.items():
                        finished(head_index, label, entry)
                    commit(block=False)
                commit(block=False)
                now = time.monotonic()
                if now - last_beat >= knobs["R2P_PERCEPTION_HEARTBEAT_S"]:
                    journal.sync()
                    _heartbeat(context, stats, now - started, len(items), len(pending))
                    last_beat = now
                previous = time.monotonic()
            commit(block=True)
            if partners:
                raise ValueError(f"perception: steps {sorted(partners)} lost their partner image; every step holds one image per renderer")
    except PerceptionStalled:
        stalled = True
        raise
    finally:
        bar.close()
        # a stalled write may never return, so the pool is abandoned with its queue cancelled; every other exit waits for the queued writes so their steps are journaled
        writers.shutdown(wait=not stalled, cancel_futures=stalled)
        with contextlib.suppress(Exception):
            commit(block=False)
        journal.sync()
    stats["elapsed_s"] = time.monotonic() - started
    if device.type == _DEVICE_CUDA:
        stats["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        stats["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    _heartbeat(context, stats, stats["elapsed_s"], len(items), len(pending))
    return stats


def _heartbeat(context: dict, stats: dict, elapsed: float, total: int, pending: int) -> None:
    """We print one progress line with counts, rate, remaining time and device memory."""
    rate = stats["images_scored"] / elapsed if elapsed > 0 else 0.0
    remaining = (total - stats["images_scored"]) / rate if rate > 0 else None
    allocated = None
    if context["device"].type == _DEVICE_CUDA:
        allocated = context["torch"].cuda.max_memory_allocated(context["device"]) / 2**20
    print(f"perception progress model_id={context['spec']['model_id']} images={stats['images_scored']}/{total} steps_journaled={stats['steps_scored']} pending_steps={pending} elapsed_s={elapsed:.1f} images_per_s={rate:.3f} eta_s={remaining if remaining is None else round(remaining, 1)} forward_s={stats['forward_s']:.1f} loader_wait_s={stats['loader_wait_s']:.1f} peak_allocated_mib={allocated if allocated is None else round(allocated, 1)}", flush=True)


def _liveness_probe(context: dict, stats: dict, silent_s: float, pending: int, waiting_on: str) -> None:
    """We print what the stalled pass still shows before it stops: what it waited on, silence, counts, journal size and a pinned GPU sample."""
    probe = slurm.gpu_probe(context["gpu_uuid"]) if context.get("gpu_uuid") else {"error": "no granted GPU uuid"}
    journal_path = context["work_dir"] / JOURNAL_FILE
    print(f"perception liveness probe waiting_on={waiting_on!r} silent_s={silent_s:.1f} stall_s={context['knobs']['R2P_PERCEPTION_STALL_S']} images_scored={stats['images_scored']} steps_journaled={stats['steps_scored']} pending_steps={pending} journal_bytes={journal_path.stat().st_size if journal_path.exists() else None} gpu_probe={probe}", flush=True)


def score_model(spec: dict, model_spec, shared: dict) -> int:
    """We score one prepared model over the discovered steps, resuming from its journal, inside one ECC window that opens before its weights reach the card, and write its tables, sidecar and manifest only from clean memory."""
    knobs, device = shared["knobs"], shared["device"]
    names = spec["class_names"]
    key_inputs = {"schema": SCHEMA_VERSION, "model_id": spec["model_id"], "checkpoint_sha256": spec["checkpoint_sha256"], "input_mode": spec["input_mode"], "logit_bias": spec["logit_bias"], "classes": spec["classes"], "code_sha256": shared["code"]["code_sha256"], "frameworks": shared["frameworks"], "device_name": shared["device_info"]["name"], "batch_size": knobs["R2P_PERCEPTION_BATCH_SIZE"], "cudnn_deterministic": knobs["R2P_PERCEPTION_CUDNN_DETERMINISTIC"], "precision": "fp32_tf32", "write_masks": knobs["R2P_PERCEPTION_WRITE_MASKS"], "mask_png_compress": knobs["R2P_PERCEPTION_MASK_PNG_COMPRESS"], "attempt_id": shared["attempt_id"], "frame_records_sha256": shared["discovery"]["frame_records_sha256"]}
    key = streams.digest16(streams.canonical_json(key_inputs))
    out_root = shared["out_root"]
    work_dir = pairs.refuse_forbidden_root(out_root / PERCEPTION_DIR / spec["model_id"], "perception work folder")
    tables_dir = pairs.refuse_forbidden_root(work_dir / TABLES_DIR, "perception tables")
    work_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{os.environ.get('SLURM_JOB_ID') or 'nojob'}_{secrets.token_hex(_TMP_HEX_BYTES // 2)}"
    print(f"perception model start model_id={spec['model_id']} scoring_key={key} run_id={run_id} work_dir={work_dir} tables_dir={tables_dir}", flush=True)
    steps = shared["discovery"]["steps"]
    gpu_uuid = shared["device_info"].get("uuid")
    with exclusive_lock(work_dir / LOCK_FILE):
        # the window opens before the weights reach the card, so an error during the upload falls inside it, and a card with a pending or failed remap never receives them
        ecc_start = slurm.ecc_snapshot(gpu_uuid) if device.type == _DEVICE_CUDA else None
        if device.type == _DEVICE_CUDA:
            refusal = slurm.ecc_snapshot_problems(ecc_start, f"perception {spec['model_id']}", "start")
            if refusal:
                raise RuntimeError(f"perception refuses to score on this card (job {os.environ.get('SLURM_JOB_ID')}): {refusal}")
        net = place_model(model_spec, spec, device)
        journal_path = work_dir / JOURNAL_FILE
        parsed = read_journal(journal_path)
        judged = judge_runs(parsed["runs"], key, ecc_start, run_id)
        usable, notes = kept_steps_for(steps, judged["kept"], out_root, knobs["R2P_PERCEPTION_WRITE_MASKS"])
        for note in notes:
            print(f"perception resume {note}", flush=True)
        compact_journal(journal_path, parsed["runs"], judged["closes"], usable)
        todo = [step for step in steps if step_key_of(step) not in usable]
        print(f"perception resume model_id={spec['model_id']} steps_total={len(steps)} steps_standing={len(usable)} steps_to_score={len(todo)} earlier_runs={len(parsed['runs'])} torn_line={parsed['torn']}", flush=True)
        journal = Journal(journal_path)
        journal.append({"type": JOURNAL_OPEN, "run_id": run_id, "key": key, "job_id": os.environ.get("SLURM_JOB_ID"), "started_utc": _utc_now(), "device_type": device.type, "device_uuid": gpu_uuid, "ecc_start": ecc_start, "steps_standing": len(usable), "steps_to_score": len(todo)})
        sampler, sampler_path = None, None
        if device.type == _DEVICE_CUDA and knobs["R2P_PERCEPTION_SAMPLER"] and os.environ.get("SLURM_JOB_ID"):
            sampler_path = work_dir / RUNS_DIR / run_id / SAMPLER_FILE
            sampler = slurm.start_gpu_sampler(sampler_path)
        context = {**shared, "spec": spec, "net": (net, model_spec), "key": key, "run_id": run_id, "work_dir": work_dir, "gpu_uuid": gpu_uuid}
        stats, interrupted = None, None
        try:
            stats = score_steps(todo, context, journal)
        except (PerceptionInterrupted, PerceptionStalled, KeyboardInterrupt) as exc:
            interrupted = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            samples = _stop_sampler(sampler, sampler_path)
            ecc_end = slurm.ecc_snapshot(gpu_uuid) if device.type == _DEVICE_CUDA else None
            problems = slurm.ecc_problems(ecc_start, ecc_end, f"perception run {run_id}") if device.type == _DEVICE_CUDA else []
            run_stats = _run_stats(stats, samples, interrupted)
            journal.append({"type": JOURNAL_CLOSE, "run_id": run_id, "key": key, "ended_utc": _utc_now(), "bounded_by": None, "ecc_end": ecc_end, "problems": problems, "clean": not problems, "stats": run_stats})
            journal.close()
            for problem in problems:
                print(f"perception ECC problem: {problem}", flush=True)
        if problems:
            print(f"perception run {run_id} of {spec['model_id']} is not citable: the card's ECC window shows {problems}; its steps will be scored again on the next run, and the card {gpu_uuid}, the counters and job {os.environ.get('SLURM_JOB_ID')} go to the administrator; no table was written", flush=True)
            return EXIT_FAILED
        final = judge_runs(read_journal(journal_path)["runs"], key, ecc_end, run_id)
        frames, pair_rows = step_tables(steps, final["kept"], names, spec["model_id"], key)
        missions = mission_rows(pair_rows, shared["missions"], names, spec["model_id"], key)
        _clear_stray_temporaries(tables_dir)
        outputs = {}
        for name, rows, columns in ((FRAMES_FILE, frames, frame_columns(names)), (PAIRS_FILE, pair_rows, pair_columns(names)), (MISSIONS_FILE, missions, mission_columns(names))):
            path = export.write_csv(tables_dir / name, rows, columns)
            outputs[name] = {"sha256": export.sha256_file(path), "rows": len(rows)}
        sidecar = public_sidecar(_sidecar(shared, spec, key, key_inputs, run_id, parsed, final, ecc_start, ecc_end, run_stats, outputs), shared)
        export.atomic_write_json(tables_dir / SIDECAR_FILE, sidecar)
        export.write_manifest(tables_dir)
    print(f"perception model done model_id={spec['model_id']} steps={len(pair_rows)} images={len(frames)} missions={len(missions)} seconds_per_image={run_stats.get('seconds_per_image')} peak_allocated_mib={run_stats.get('peak_allocated_mib')} tables={tables_dir} frames_sha256={outputs[FRAMES_FILE]['sha256'][:16]} pairs_sha256={outputs[PAIRS_FILE]['sha256'][:16]} missions_sha256={outputs[MISSIONS_FILE]['sha256'][:16]}", flush=True)
    return EXIT_OK


def _stop_sampler(sampler, path):
    """We stop this run's GPU sampler and summarize its file, recording a failed summary as text."""
    if sampler is None:
        return {"note": "no sampler: not a CUDA run inside a Slurm job, or R2P_PERCEPTION_SAMPLER is off"}
    slurm.stop_sampler(sampler)
    try:
        summary = slurm.summarize_samples(path)
    except (OSError, ValueError) as exc:
        return {"path": str(path), "error": f"{type(exc).__name__}: {exc}"}
    summary["own_process_peak_mib"] = summary["per_process_peak_mib"].get(str(os.getpid()))
    return summary


def _run_stats(stats, samples: dict, interrupted) -> dict:
    """We condense one run's timings, memory and sampler summary into the record its close line and the sidecar carry."""
    if stats is None:
        return {"interrupted": interrupted, "gpu_samples": samples}
    images = stats["images_scored"]
    first, first_images = stats["first_batch_s"], stats.get("first_batch_images")
    # the first batch carries worker start-up, cuDNN set-up and the first decode, so the steady rate leaves it out
    steady = (stats["elapsed_s"] - first) / (images - first_images) if first is not None and stats.get("elapsed_s") and images > first_images else None
    return {"images_scored": images, "steps_scored": stats["steps_scored"], "batches": stats["batches"], "elapsed_s": stats.get("elapsed_s"), "seconds_per_image": stats["elapsed_s"] / images if images and stats.get("elapsed_s") else None, "forward_seconds_per_image": stats["forward_s"] / images if images else None, "first_batch_s": first, "steady_seconds_per_image": steady, "loader_wait_fraction": stats["loader_wait_s"] / stats["elapsed_s"] if stats.get("elapsed_s") else None, "peak_allocated_mib": stats.get("peak_allocated_mib"), "peak_reserved_mib": stats.get("peak_reserved_mib"), "precision": stats["precision"], "interrupted": interrupted, "gpu_samples": samples}


def _sidecar(shared: dict, spec: dict, key: str, key_inputs: dict, run_id: str, parsed: dict, final: dict, ecc_start, ecc_end, run_stats: dict, outputs: dict) -> dict:
    """We assemble the sidecar: model, checkpoint and class table, code and framework versions, device and job, knobs, inputs, every run with its ECC window, and the output digests."""
    runs = []
    for earlier_id, run in read_journal(shared["out_root"] / PERCEPTION_DIR / spec["model_id"] / JOURNAL_FILE)["runs"].items():
        close = final["closes"][earlier_id]
        runs.append({"run_id": earlier_id, "job_id": run["open"].get("job_id"), "started_utc": run["open"].get("started_utc"), "ended_utc": close.get("ended_utc"), "bounded_by": close.get("bounded_by"), "steps_journaled": len(run["steps"]), "clean": close["clean"], "problems": close.get("problems"), "ecc_counts": slurm.ecc_counts(run["open"].get("ecc_start"), close.get("ecc_end")) if run["open"].get("device_type") == _DEVICE_CUDA else None, "stats": close.get("stats")})
    model = {key_name: spec.get(key_name) for key_name in ("model_id", "model", "variant", "source", "seed", "tag", "input_mode", "checkpoint", "checkpoint_sha256", "checkpoint_bytes", "checkpoint_verified_against", "classes", "class_names", "classes_source", "logit_bias", "provenance", "training_seed_check", "package")}
    discovery = shared["discovery"]
    return {
        "schema": SCHEMA_VERSION, "attempt_id": shared["attempt_id"], "attempt_root": Path(shared["attempt_root"]).as_posix(), "out_root": Path(shared["out_root"]).as_posix(),
        "model": model, "scoring_key": key, "scoring_key_inputs": key_inputs, "code": shared["code"], "frameworks": shared["frameworks"],
        "device": shared["device_info"], "job": shared["job"], "batch_size": shared["knobs"]["R2P_PERCEPTION_BATCH_SIZE"], "workers": shared["knobs"]["R2P_PERCEPTION_WORKERS"],
        "seconds_per_image": run_stats.get("seconds_per_image"), "peak_allocated_mib": run_stats.get("peak_allocated_mib"), "peak_reserved_mib": run_stats.get("peak_reserved_mib"),
        "ecc": {"start": ecc_start, "end": ecc_end, "counts": slurm.ecc_counts(ecc_start, ecc_end) if ecc_start is not None else None, "note": None if ecc_start is not None else "device cpu: no GPU memory to judge"},
        "knobs": shared["knobs"], "current_run": run_id, "runs": runs, "journal_torn_line": parsed["torn"],
        "inputs": {"frame_records_sha256": discovery["frame_records_sha256"], "export_manifest_sha256": discovery["export_manifest_sha256"], "flight_seeds": discovery["flight_seeds"], "validation": discovery["validation"], "frame_record_rows": discovery["rows"], "steps": len(discovery["steps"]), "images": len(discovery["steps"]) * len(RENDERER_LABELS), "missions": shared["missions"], "missions_without_frames": discovery["missions_without_frames"]},
        "definitions": {"mask_sha256": "sha256 of the predicted uint8 HxW mask in C order", "pixel_agreement": "pixels where the two renderers' predicted masks agree over all pixels of the step", "iou": "per class, intersection over union of the two renderers' predicted masks; empty when neither holds the class", "mission": "one pair and arm; missions.csv averages each pairs.csv metric over the mission's capture steps", "independent_unit": "the pair: both arms of a closed_loop_null pair fly the same seed and configuration, so their two missions.csv rows repeat one flight and a resampling that treats them as two samples double counts it"},
        "outputs": outputs,
    }


def public_sidecar(sidecar: dict, shared: dict) -> dict:
    """We make every path in the sidecar relative to the output root and replace every other private root with its token, as the harness does for exports, so the tables folder names no private tree."""
    from r2p_harness import cli

    identity_path = Path(shared["attempt_root"]) / cli.IDENTITY_FILE
    identity_doc = cli.read_json(identity_path) if identity_path.is_file() else {}
    tokens = cli.public_path_tokens(identity_doc)
    return cli.public_value(sidecar, Path(shared["out_root"]), tokens)


def _clear_stray_temporaries(tables_dir: Path) -> None:
    """We remove the temporaries an interrupted atomic write of an earlier run left in the tables folder, which this run's lock makes ours, so the folder's manifest is never refused for them."""
    if not Path(tables_dir).is_dir():
        return
    for candidate in sorted(Path(tables_dir).iterdir()):
        if candidate.is_file() and candidate.name.startswith(".") and candidate.name.endswith(".tmp"):
            print(f"perception tables removes stray temporary {candidate} bytes={candidate.stat().st_size} left by an interrupted write", flush=True)
            candidate.unlink()


def run(attempt_root: Path, plan: dict, model_tokens: list[str] | None, out_root_text: str | None) -> int:
    """We score the attempt with every requested model, printing one line and returning 3 when an input, a knob or a precondition refuses, and 1 when the pass stalls."""
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _raise_interrupted)
    try:
        return _run(Path(attempt_root), plan, model_tokens, out_root_text)
    except (PerceptionInterrupted, KeyboardInterrupt) as exc:
        print(f"perception interrupted: {type(exc).__name__}: {exc}; the journal keeps every finished step and the next run resumes after them", flush=True)
        return 128 + (signal.SIGTERM if isinstance(exc, PerceptionInterrupted) else signal.SIGINT)
    except PerceptionStalled as exc:
        print(f"perception stalled attempt={attempt_root}: {exc}; the liveness probe above shows what was still alive, the journal closed the run with its ECC window, and the next run resumes after its journaled steps", flush=True)
        return EXIT_FAILED
    except REFUSALS as exc:
        print(f"perception refuses attempt={attempt_root}: {type(exc).__name__}: {exc}", flush=True)
        return EXIT_REFUSED
    finally:
        signal.signal(signal.SIGTERM, previous)


def _run(attempt_root: Path, plan: dict, model_tokens, out_root_text) -> int:
    """We resolve knobs, inputs, the model code, the models on the CPU and the device, refuse a model named twice before any GPU work, then score each model in turn."""
    started = time.monotonic()
    knobs = perception_knobs()
    out_root = pairs.check_run_root(Path(os.path.abspath(os.path.expanduser(out_root_text))) if out_root_text else attempt_root)
    missions = missions_from_plan(plan)
    discovery = discover(attempt_root, missions, knobs["R2P_PERCEPTION_REQUIRE_PASS"], gated=plan.get(pairs.GATE_KEY) is not None)
    tokens = model_tokens or knobs["R2P_PERCEPTION_MODELS"].split()
    g2 = g2_modules(code_root(knobs))
    input_modes = tuple(g2["modules"]["infer"].INPUT_MODES)
    if knobs["R2P_PERCEPTION_ORIGINAL_INPUT_MODE"] not in input_modes:
        raise ValueError(f"R2P_PERCEPTION_ORIGINAL_INPUT_MODE={knobs['R2P_PERCEPTION_ORIGINAL_INPUT_MODE']!r} is not an input mode of G2_benchmark models/infer.py; allowed {input_modes}, documented default {dict((name, default) for name, _reader, default in _KNOBS)['R2P_PERCEPTION_ORIGINAL_INPUT_MODE']!r}")
    specs = resolve_models(tokens, knobs)
    import torch

    prepared = [prepare_model(spec, g2, discovery, plan["attempt_id"]) for spec in specs]
    ids = [spec["model_id"] for spec, _model_spec in prepared]
    if repeated := sorted({model_id for model_id in ids if ids.count(model_id) > 1}):
        raise ValueError(f"perception: models named more than once {repeated} among {ids}; they would share one perception/<model_id>/ folder, so tag another run of a model as NAME:TAG=BEST_PT")
    try:
        device = g2["modules"]["infer"].require_device(knobs["R2P_PERCEPTION_DEVICE"])
    except SystemExit as exc:
        raise RuntimeError(f"R2P_PERCEPTION_DEVICE={knobs['R2P_PERCEPTION_DEVICE']}: {exc}") from exc
    # the granted card is read only for a CUDA run; a CPU run inside a cpu-partition job has no GPU to name
    job = slurm.job_identity() if device.type == _DEVICE_CUDA else {"inside_job": bool(os.environ.get("SLURM_JOB_ID")), "job_id": os.environ.get("SLURM_JOB_ID"), "partition": os.environ.get("SLURM_JOB_PARTITION")}
    device_info = _device_info(torch, device, job)
    harness_file = Path(__file__).resolve()
    files = {f"r2p_harness/{harness_file.name}": export.sha256_file(harness_file), **{f"model_code/{relative}": digest for relative, digest in g2["files"].items()}}
    code = {"code_root": g2["root"], "files": files, "code_sha256": hashlib.sha256(streams.canonical_json(files).encode("utf-8")).hexdigest(), "harness_git": _git_identity()}
    shared = {"torch": torch, "knobs": knobs, "device": device, "device_info": device_info, "job": job, "g2": g2, "code": code, "frameworks": frameworks(torch), "discovery": discovery, "missions": [list(mission) for mission in missions], "attempt_root": attempt_root, "attempt_id": plan["attempt_id"], "out_root": out_root}
    print(f"perception start attempt={attempt_root} attempt_id={plan['attempt_id']} out_root={out_root} models={ids} device={device_info} code_sha256={code['code_sha256'][:16]} frameworks={shared['frameworks']}", flush=True)
    codes = []
    for spec, model_spec in prepared:
        try:
            codes.append(score_model(spec, model_spec, shared))
        except (PerceptionInterrupted, PerceptionStalled):
            raise
        except REFUSALS as exc:
            # one model's refusal, such as a journal of another scoring key, does not abandon the models after it
            print(f"perception refuses model_id={spec['model_id']} attempt={attempt_root}: {type(exc).__name__}: {exc}", flush=True)
            codes.append(EXIT_REFUSED)
        finally:
            model_spec.net = None
            if device.type == _DEVICE_CUDA:
                # the next model's peak VRAM must not count the blocks this model left in the allocator cache
                gc.collect()
                torch.cuda.empty_cache()
    worst = max(codes) if codes else EXIT_OK
    print(f"perception done attempt={attempt_root} models={ids} exit_codes={codes} elapsed_s={time.monotonic() - started:.1f}", flush=True)
    return worst


def _device_info(torch, device, job: dict) -> dict:
    """We describe the scoring device: on CUDA the name torch reports and the card Slurm granted, pinned by UUID."""
    if device.type != _DEVICE_CUDA:
        return {"type": device.type, "name": platform.processor() or platform.machine(), "uuid": None}
    index = device.index if device.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_name(index)
    info = {"type": device.type, "index": index, "name": name, "uuid": job.get("gpu_uuid"), "vram_mib": job.get("gpu_memory_total_mib"), "driver_version": job.get("driver_version"), "granted_via": job.get("gpu_granted_via"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "budget_mib": job.get("budget_mib")}
    if job.get("gpu_name") and job["gpu_name"] != name:
        raise RuntimeError(f"perception: torch reports device {name!r} but Slurm granted {job['gpu_name']!r} ({job.get('gpu_uuid')})")
    print(f"perception device name={name!r} uuid={info['uuid']} vram_mib={info['vram_mib']} budget_mib={info['budget_mib']} granted_via={info['granted_via']}", flush=True)
    return info


def _git_identity() -> dict:
    """We name the harness commit the scoring code came from, recording a git failure as text."""
    from r2p_harness import identity

    try:
        found = identity.git_identity(Path(__file__).resolve().parent)
    except (OSError, RuntimeError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {key: found.get(key) for key in ("commit", "branch", "dirty", "subtree")}


def _raise_interrupted(signum, _frame):
    """We turn SIGTERM into an exception in the main thread so every block closes in order."""
    raise PerceptionInterrupted(f"signal {signal.Signals(signum).name}")


def _utc_now() -> str:
    """We stamp a record with the UTC clock."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
