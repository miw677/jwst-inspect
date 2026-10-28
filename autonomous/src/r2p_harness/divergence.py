"""We compare the two arms of a pair row by row and frame by frame, and we say where and how they first differ."""

from __future__ import annotations

import hashlib
import io
import math
import re
import time
from pathlib import Path

import numpy as np  # pixel difference arithmetic
from PIL import Image  # PNG decoding
from tqdm import tqdm  # progress over steps and frame pairs

from r2p_harness import base, schema
from r2p_harness.knobs import knob_float
from r2p_harness.pairs import ARMS

# the rows are compared under the harness column names (records.read_harness_rows), where the key roles carry their role names
KEY_COLUMNS = ("episode_id", "step")
# the key columns and the per-process columns the base declares are never compared as flight state
SKIPPED_COLUMNS = (*KEY_COLUMNS, *base.VOLATILE_TELEMETRY_COLUMNS)
# README section 6: the explanation groups telemetry columns into observation, timing and action fields; the rest is other
OBSERVATION_PREFIXES = (
    "position_", "quaternion_", "linear_velocity_", "angular_velocity_", "speed_", "angular_speed_",
    "range_", "standoff_error_", "coverage_", "new_coverage", "unique_coverage_", "camera_pointing_", "camera_aligned",
)
# N autonomous/evaluation/recorder.py:96 adds per-region coverage columns that no prefix names; the suffix keeps them, and later regions, in observation
OBSERVATION_SUFFIXES = ("_coverage_fraction",)
# sim_time_s appears in neither telemetry header (O v6, N v11); it stays so a base that adds it reads as timing
TIMING_COLUMNS = ("step", "dt_s", "sim_time_s")
ACTION_PREFIXES = ("commanded_", "applied_")
# control ownership, manual recovery and safety columns (N recorder.py:91-92,108-112) stay other on purpose; v6 angular_velocity_violation keeps its v1 observation group
FIELD_GROUPS = ("observation", "timing", "action", "other")
NAMED_GROUPS = FIELD_GROUPS[:3]
# a row present in one arm only differs in every column at once; we name that condition as one pseudo column
ROW_PRESENCE_COLUMN = "row_presence"
ROW_PRESENCE_TEXT = "row presence"
NO_DIVERGENCE_EXPLANATION = "none"
COLUMN_SEPARATOR = ";"
# README section 3: the null control tolerance knob and its documented default, read in one place so no call site drifts
TOLERANCE_KNOB = "R2P_DIVERGENCE_TOLERANCE"
TOLERANCE_DEFAULT = 0.0
# README section 7: frame rows of both modes may describe the same captured step of one arm; these columns must then agree
FRAME_REQUIRED_COLUMNS = ("pair_id", "arm", "mode", "episode_id", "control_step", "renderer_label", "image_path", "image_sha256")
FRAME_AGREEING_COLUMNS = ("image_path", "image_sha256")
# PIL modes whose first three decoded channels are the RGB conversion, so records.frame_records measured the mean this module would compute
RECORDED_MEAN_MODES = ("RGB", "RGBA")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def divergence_tolerance() -> float:
    """We read the null control tolerance knob with its documented default and refuse a value that is not a finite non-negative number."""
    return _check_tolerance(knob_float(TOLERANCE_KNOB, TOLERANCE_DEFAULT))


def explanation_phrase(group: str) -> str:
    """We return the clause fragment an explanation uses to say that GROUP fields differ, so a validator can look for it."""
    if group == ROW_PRESENCE_COLUMN:
        return ROW_PRESENCE_TEXT
    if group not in FIELD_GROUPS:
        raise ValueError(f"explanation_phrase: unknown field group {group!r}; known {list(FIELD_GROUPS)} and {ROW_PRESENCE_COLUMN!r}")
    return f"in {group} fields"


def compare_steps(rows_a: list[dict], rows_b: list[dict], tolerance: float) -> dict:
    """We align ROWS_A and ROWS_B by (episode_id, step), compare every shared column, and report where they first differ."""
    tolerance = _check_tolerance(tolerance)
    index_a = _index_rows(rows_a, "a")
    index_b = _index_rows(rows_b, "b")
    compare_columns = [c for c in _shared_columns(rows_a[0], rows_b[0]) if c not in SKIPPED_COLUMNS]
    keys_a, keys_b = set(index_a), set(index_b)
    matched = sorted(keys_a & keys_b)
    only_a, only_b = sorted(keys_a - keys_b), sorted(keys_b - keys_a)
    print(f"compare_steps start rows_a={len(rows_a)} rows_b={len(rows_b)} matched={len(matched)} only_a={len(only_a)} only_b={len(only_b)} columns={len(compare_columns)} tolerance={tolerance}", flush=True)
    if not matched:
        raise ValueError(f"compare_steps: no shared (episode_id, step) between the arms; a has {len(keys_a)} keys from {min(keys_a)} to {max(keys_a)}, b has {len(keys_b)} keys from {min(keys_b)} to {max(keys_b)}")
    first_step_by_column: dict[str, int] = {}
    max_by_column: dict[str, float] = {}
    rows_by_column: dict[str, int] = {}
    non_numeric_cells = 0
    max_overall, max_column = 0.0, None
    first_key, first_columns = None, []
    for key in tqdm(matched, desc="compare_steps", unit="step"):
        row_a, row_b = index_a[key], index_b[key]
        differing = []
        for column in compare_columns:
            differs, diff = _compare_cell(_cell(row_a, column, "a", key), _cell(row_b, column, "b", key), tolerance)
            if diff is not None and diff > 0.0:
                max_by_column[column] = max(max_by_column.get(column, 0.0), diff)
                if diff > max_overall:
                    max_overall, max_column = diff, column
            if not differs:
                continue
            differing.append(column)
            rows_by_column[column] = rows_by_column.get(column, 0) + 1
            first_step_by_column.setdefault(column, key[1])
            if diff is None:
                non_numeric_cells += 1
        if differing and first_key is None:
            first_key, first_columns = key, differing
    unmatched_first = min([k for k in (only_a[:1] + only_b[:1])], default=None)
    if unmatched_first is not None and (first_key is None or unmatched_first < first_key):
        first_key, first_columns = unmatched_first, [ROW_PRESENCE_COLUMN]
    differing_any = set(rows_by_column) | ({ROW_PRESENCE_COLUMN} if (only_a or only_b) else set())
    if unmatched_first is not None:
        first_step_by_column.setdefault(ROW_PRESENCE_COLUMN, unmatched_first[1])
    detected = first_key is not None
    explanation = explain_first_divergence(rows_a, rows_b, first_key[1], tolerance=tolerance, episode_id=first_key[0]) if detected else NO_DIVERGENCE_EXPLANATION
    result = {
        "steps_compared": len(matched),
        "divergence_detected": detected,
        "first_divergence_step": first_key[1] if detected else None,
        "first_divergence_episode_id": first_key[0] if detected else None,
        "differing_columns_at_first": list(first_columns),
        "differing_column_count": len(differing_any),
        "max_abs_diff_overall": float(max_overall),
        "max_abs_diff_column": max_column,
        "tolerance": tolerance,
        "explanation": explanation,
        "details": {
            "columns_compared": len(compare_columns),
            "first_differing_step_by_column": first_step_by_column,
            "max_abs_diff_by_column": max_by_column,
            "differing_rows_by_column": rows_by_column,
            "non_numeric_differing_cells": non_numeric_cells,
            "unmatched": {
                "a_only": len(only_a),
                "b_only": len(only_b),
                "first_a_only": list(only_a[0]) if only_a else None,
                "first_b_only": list(only_b[0]) if only_b else None,
            },
        },
    }
    print(f"compare_steps done steps_compared={len(matched)} detected={detected} first_step={result['first_divergence_step']} columns_at_first={first_columns} differing_columns={len(differing_any)} max_abs_diff={max_overall} max_column={max_column} non_numeric_cells={non_numeric_cells}", flush=True)
    return result


def telemetry_data_sha256(path) -> str:
    """We hash every byte after the header line of a telemetry CSV, matching tail -n +2 piped into sha256sum."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"telemetry_data_sha256: no file at {source}")
    data = source.read_bytes()
    newline = data.find(b"\n")
    if newline < 0:
        raise ValueError(f"telemetry_data_sha256 {source}: {len(data)} bytes with no header line terminator")
    body = data[newline + 1:]
    if not body:
        raise ValueError(f"telemetry_data_sha256 {source}: header only, zero data bytes after {newline + 1} header bytes")
    digest = hashlib.sha256(body).hexdigest()
    print(f"telemetry_data_sha256 path={source} header_bytes={newline + 1} data_bytes={len(body)} sha256={digest}", flush=True)
    return digest


def divergence_row(pair_id: str, mode: str, arm_a: str, arm_b: str, result: dict, tolerance: float, sha_a: str, sha_b: str, explanation: str | None = None) -> dict:
    """We turn one compare_steps result into a divergence.csv row in schema column order, refusing inconsistent inputs."""
    if not isinstance(pair_id, str) or not _HEX16.match(pair_id):
        raise ValueError(f"divergence_row expects a 16 hex pair_id, detected {pair_id!r}")
    if mode not in schema.enum_values("mode"):
        raise ValueError(f"divergence_row refuses mode {mode!r}; allowed {schema.enum_values('mode')}")
    for label, arm in (("arm_a", arm_a), ("arm_b", arm_b)):
        if arm not in ARMS:
            raise ValueError(f"divergence_row refuses {label}={arm!r}; allowed {list(ARMS)}")
    if arm_a == arm_b:
        raise ValueError(f"divergence_row refuses arm_a == arm_b == {arm_a!r}; a pair compares two distinct arms")
    for label, sha in (("sha_a", sha_a), ("sha_b", sha_b)):
        if not isinstance(sha, str) or not _HEX64.match(sha):
            raise ValueError(f"divergence_row expects a 64 hex {label}, detected {sha!r}")
    tolerance = _check_tolerance(tolerance)
    if result.get("tolerance") != tolerance:
        raise ValueError(f"divergence_row: tolerance argument {tolerance} differs from the compare_steps tolerance {result.get('tolerance')!r}")
    detected = bool(result["divergence_detected"])
    text = result["explanation"] if explanation is None else explanation
    if detected and (not text or text == NO_DIVERGENCE_EXPLANATION):
        raise ValueError(f"divergence_row: divergence detected at step {result['first_divergence_step']} but the explanation is {text!r}")
    if not detected and text != NO_DIVERGENCE_EXPLANATION:
        raise ValueError(f"divergence_row: no divergence detected but the explanation is {text!r}, expected {NO_DIVERGENCE_EXPLANATION!r}")
    first_step = result["first_divergence_step"]
    row = {
        "pair_id": pair_id,
        "mode": mode,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "tolerance": tolerance,
        "steps_compared": int(result["steps_compared"]),
        "divergence_detected": "true" if detected else "false",
        "first_divergence_step": "" if first_step is None else int(first_step),
        "differing_columns_at_first": COLUMN_SEPARATOR.join(result["differing_columns_at_first"]),
        "differing_column_count": int(result["differing_column_count"]),
        "max_abs_diff_overall": float(result["max_abs_diff_overall"]),
        "telemetry_sha256_a": sha_a,
        "telemetry_sha256_b": sha_b,
        "explanation": text,
    }
    expected = schema.columns("divergence")
    if list(row) != expected:
        raise ValueError(f"divergence_row columns {list(row)} differ from schema {expected}")
    schema.validate_table("divergence", [row])
    print(f"divergence_row pair_id={pair_id} mode={mode} arms={arm_a}/{arm_b} detected={row['divergence_detected']} first_step={row['first_divergence_step']!r} sha_equal={sha_a == sha_b}", flush=True)
    return row


def classify_column(name: str) -> str:
    """We assign a telemetry column to the observation, timing, action or other field group."""
    if name in TIMING_COLUMNS:
        return "timing"
    if name.startswith(ACTION_PREFIXES):
        return "action"
    if name.startswith(OBSERVATION_PREFIXES) or name.endswith(OBSERVATION_SUFFIXES):
        return "observation"
    return "other"


def explain_first_divergence(rows_a: list[dict], rows_b: list[dict], step, tolerance: float | None = None, episode_id=None) -> str:
    """We name in one sentence which rows exist in one arm only and which observation, timing or action fields differ at STEP, or return none when nothing differs."""
    if step is None:
        print(f"explain_first_divergence step=None explanation={NO_DIVERGENCE_EXPLANATION}", flush=True)
        return NO_DIVERGENCE_EXPLANATION
    tolerance = divergence_tolerance() if tolerance is None else _check_tolerance(tolerance)
    step = int(step)
    index_a, index_b = _index_rows(rows_a, "a"), _index_rows(rows_b, "b")
    keys_a = {k for k in index_a if k[1] == step and (episode_id is None or k[0] == int(episode_id))}
    keys_b = {k for k in index_b if k[1] == step and (episode_id is None or k[0] == int(episode_id))}
    if not keys_a and not keys_b:
        raise ValueError(f"explain_first_divergence: no row has step {step}{'' if episode_id is None else f' in episode {episode_id}'} in either arm; a holds {len(index_a)} rows, b holds {len(index_b)} rows")
    only_a, only_b = sorted(keys_a - keys_b), sorted(keys_b - keys_a)
    matched = sorted(keys_a & keys_b)
    columns = [c for c in _shared_columns(rows_a[0], rows_b[0]) if c not in SKIPPED_COLUMNS]
    differing: list[str] = []
    for key in matched:
        for column in columns:
            differs, _ = _compare_cell(_cell(index_a[key], column, "a", key), _cell(index_b[key], column, "b", key), tolerance)
            if differs and column not in differing:
                differing.append(column)
    if not only_a and not only_b and not differing:
        print(f"explain_first_divergence step={step} matched_rows={len(matched)} columns={len(columns)} tolerance={tolerance} explanation={NO_DIVERGENCE_EXPLANATION}", flush=True)
        return NO_DIVERGENCE_EXPLANATION
    clauses = []
    if only_a or only_b:
        sides = []
        for side, keys in (("a", only_a), ("b", only_b)):
            if keys:
                sides.append(f"a telemetry row exists only in arm {side} for episodes {[k[0] for k in keys]}")
        tail = " before any field can be compared" if not matched else ""
        clauses.append(f"{' and '.join(sides)} (arm a has {len(index_a)} rows, arm b has {len(index_b)} rows), so the arms diverge in {ROW_PRESENCE_TEXT}{tail}")
        if matched and not differing:
            clauses.append(f"the {len(matched)} matched row{'s' if len(matched) != 1 else ''} at this step agree in every column")
    if differing:
        groups = {group: [c for c in differing if classify_column(c) == group] for group in FIELD_GROUPS}
        parts = [f"{explanation_phrase(group)} {', '.join(groups[group])}" for group in FIELD_GROUPS if groups[group]]
        agreeing = [group for group in NAMED_GROUPS if not groups[group]]
        subject = "the matched rows differ " if clauses else "the arms first differ "
        clause = subject + " and ".join(parts)
        if agreeing:
            clause += f"; {', '.join(agreeing)} fields agree"
        clauses.append(clause)
    sentence = f"At step {step} " + "; ".join(clauses) + "."
    print(f"explain_first_divergence step={step} episode_id={episode_id} only_a={len(only_a)} only_b={len(only_b)} matched={len(matched)} differing={len(differing)} tolerance={tolerance}", flush=True)
    return sentence


def frame_divergence_rows(frame_rows: list[dict], root=None) -> list[dict]:
    """We pair the rasterized and path_traced frame rows of each captured step, accepting both modes of one arm when they name the same images, and measure their pixel difference from the PNG files."""
    groups: dict[tuple, dict[str, dict]] = {}
    modes_seen: dict[tuple, dict[str, set]] = {}
    for index, row in enumerate(frame_rows):
        missing = [c for c in FRAME_REQUIRED_COLUMNS if c not in row]
        if missing:
            raise ValueError(f"frame_divergence_rows: frame row {index} lacks columns {missing}")
        label = row["renderer_label"]
        if label not in ARMS:
            raise ValueError(f"frame_divergence_rows: frame row {index} renderer_label {label!r} not in {list(ARMS)}")
        key = (row["pair_id"], row["arm"], int(row["episode_id"]), int(row["control_step"]))
        mode = str(row["mode"])
        labels = groups.setdefault(key, {})
        seen = modes_seen.setdefault(key, {}).setdefault(label, set())
        if mode in seen:
            raise ValueError(f"frame_divergence_rows: duplicate {label} row in mode {mode!r} for pair_id={key[0]} arm={key[1]} episode_id={key[2]} control_step={key[3]}")
        if label in labels:
            # README section 5: the replay rows are the source arm's rows relabeled, so a second mode must describe the very same image
            disagreeing = [c for c in FRAME_AGREEING_COLUMNS if str(labels[label][c]) != str(row[c])]
            if disagreeing:
                raise ValueError(f"frame_divergence_rows: {label} rows of modes {sorted(seen)} and {mode!r} disagree in {disagreeing} for pair_id={key[0]} arm={key[1]} episode_id={key[2]} control_step={key[3]}: {[labels[label][c] for c in disagreeing]} versus {[row[c] for c in disagreeing]}")
        else:
            labels[label] = row
        seen.add(mode)
    if not groups:
        raise ValueError("frame_divergence_rows: no frame rows given; a run with capture on never yields zero frames")
    all_modes = sorted({mode for per_label in modes_seen.values() for modes in per_label.values() for mode in modes})
    started = time.monotonic()
    print(f"frame_divergence_rows start frame_rows={len(frame_rows)} captured_steps={len(groups)} modes={all_modes} root={root}", flush=True)
    out = []
    means_reused = 0
    for key in tqdm(sorted(groups), desc="frame_divergence", unit="pair"):
        labels = groups[key]
        missing = [arm for arm in ARMS if arm not in labels]
        if missing:
            raise ValueError(f"frame_divergence_rows: captured step pair_id={key[0]} arm={key[1]} episode_id={key[2]} control_step={key[3]} lacks renderer rows {missing}; detected {sorted(labels)} expected {list(ARMS)}")
        arrays, digests, means = {}, {}, {}
        for arm in ARMS:
            path = _resolve_image(labels[arm]["image_path"], root)
            digest = labels[arm]["image_sha256"]
            if not isinstance(digest, str) or not _HEX64.match(digest):
                raise ValueError(f"frame_divergence_rows: {arm} row at control_step {key[3]} has image_sha256 {digest!r}, expected 64 hex")
            # we hash the very bytes we decode, so the pixels compared here are the image the frame record describes even when its replay rows relabel the plan-mode rows
            data = path.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            if actual != digest:
                raise ValueError(f"frame_divergence_rows: {path} hashes to {actual} but the frame record says {digest}")
            with Image.open(io.BytesIO(data)) as image:
                recorded = _recorded_mean(labels[arm], image.mode)
                arrays[arm] = np.asarray(image.convert("RGB"), dtype=np.float32)
            # float64 reductions so a computed mean equals the frame_records mean_intensity of the same image bit for bit
            means[arm] = float(arrays[arm].mean(dtype=np.float64)) if recorded is None else recorded
            means_reused += recorded is not None
            digests[arm] = digest
        first, second = arrays[ARMS[0]], arrays[ARMS[1]]
        if first.shape != second.shape:
            raise ValueError(f"frame_divergence_rows: control_step {key[3]} shapes differ, {ARMS[0]} {first.shape} versus {ARMS[1]} {second.shape}")
        row = {
            "pair_id": key[0],
            "arm": key[1],
            "episode_id": key[2],
            "control_step": key[3],
            f"{ARMS[0]}_sha256": digests[ARMS[0]],
            f"{ARMS[1]}_sha256": digests[ARMS[1]],
            "identical_digest": "true" if digests[ARMS[0]] == digests[ARMS[1]] else "false",
            "mean_abs_pixel_diff": float(np.mean(np.abs(first - second), dtype=np.float64)),
            f"mean_intensity_{ARMS[0]}": means[ARMS[0]],
            f"mean_intensity_{ARMS[1]}": means[ARMS[1]],
        }
        expected = schema.columns("frame_divergence")
        if list(row) != expected:
            raise ValueError(f"frame_divergence_rows columns {list(row)} differ from schema {expected}")
        step_modes = sorted(set.union(*modes_seen[key].values()))
        print(f"frame_divergence pair_id={key[0]} arm={key[1]} episode_id={key[2]} control_step={key[3]} modes={step_modes} shape={first.shape} identical_digest={row['identical_digest']} mean_abs_pixel_diff={row['mean_abs_pixel_diff']:.4f} mean_{ARMS[0]}={row[f'mean_intensity_{ARMS[0]}']:.3f} mean_{ARMS[1]}={row[f'mean_intensity_{ARMS[1]}']:.3f}", flush=True)
        out.append(row)
    schema.validate_table("frame_divergence", out)
    print(f"frame_divergence_rows done rows={len(out)} modes={all_modes} images_hashed={len(ARMS) * len(out)} means_reused={means_reused} elapsed_s={time.monotonic() - started:.2f}", flush=True)
    return out


def first_decision_difference(ledger_a: list[dict], ledger_b: list[dict]) -> dict | None:
    """We find the first capture, in episode then control-step order, at which two arms' gate ledgers record different acting decisions or only one arm holds a row, with both arms' rows there, or None when every capture agrees."""
    index_a = {(int(row["episode_id"]), int(row["control_step"])): row for row in ledger_a}
    index_b = {(int(row["episode_id"]), int(row["control_step"])): row for row in ledger_b}
    for key in sorted(set(index_a) | set(index_b)):
        row_a, row_b = index_a.get(key), index_b.get(key)
        decision_a = None if row_a is None else row_a["acting"]["decision"]
        decision_b = None if row_b is None else row_b["acting"]["decision"]
        if row_a is None or row_b is None or decision_a != decision_b:
            found = {"episode_id": key[0], "control_step": key[1], "decisions": [decision_a, decision_b], "rows": [row_a, row_b]}
            print(f"first_decision_difference episode_id={key[0]} control_step={key[1]} decisions={found['decisions']}", flush=True)
            return found
    print(f"first_decision_difference none captures_a={len(index_a)} captures_b={len(index_b)}", flush=True)
    return None


def first_override_difference(inputs_a: list[dict], inputs_b: list[dict]) -> dict | None:
    """We find the first control step, in episode then step order, at which two arms' policy-input ledgers record a different inspection override or only one arm holds a row, or None when every step agrees."""
    index_a = {(int(row["episode_id"]), int(row["step"])): row for row in inputs_a}
    index_b = {(int(row["episode_id"]), int(row["step"])): row for row in inputs_b}
    for key in sorted(set(index_a) | set(index_b)):
        row_a, row_b = index_a.get(key), index_b.get(key)
        override_a = None if row_a is None else row_a["override"]
        override_b = None if row_b is None else row_b["override"]
        if override_a != override_b:
            found = {"episode_id": key[0], "step": key[1], "override": [override_a, override_b], "decision": [None if row_a is None else row_a["decision"], None if row_b is None else row_b["decision"]]}
            print(f"first_override_difference episode_id={key[0]} step={key[1]} override={found['override']} decision={found['decision']}", flush=True)
            return found
    print(f"first_override_difference none steps_a={len(index_a)} steps_b={len(index_b)}", flush=True)
    return None


def decision_difference_counts(ledger_a: list[dict], ledger_b: list[dict], before=None) -> dict:
    """We count the captures both gate ledgers hold and those whose acting decisions differ, all of them and those before BEFORE, an (episode, control step) such as the first telemetry divergence; with BEFORE None every capture counts as before."""
    index_a = {(int(row["episode_id"]), int(row["control_step"])): row["acting"]["decision"] for row in ledger_a}
    index_b = {(int(row["episode_id"]), int(row["control_step"])): row["acting"]["decision"] for row in ledger_b}
    shared = sorted(set(index_a) & set(index_b))
    limit = None if before is None else (int(before[0]), int(before[1]))
    early = [key for key in shared if limit is None or key < limit]
    counts = {"compared": len(shared), "differ": sum(index_a[key] != index_b[key] for key in shared), "compared_before": len(early), "differ_before": sum(index_a[key] != index_b[key] for key in early)}
    print(f"decision_difference_counts compared={counts['compared']} differ={counts['differ']} before={limit} compared_before={counts['compared_before']} differ_before={counts['differ_before']}", flush=True)
    return counts


def override_difference_count(inputs_a: list[dict], inputs_b: list[dict]) -> dict:
    """We count the control steps both policy-input ledgers hold and those whose overrides differ."""
    index_a = {(int(row["episode_id"]), int(row["step"])): row["override"] for row in inputs_a}
    index_b = {(int(row["episode_id"]), int(row["step"])): row["override"] for row in inputs_b}
    shared = set(index_a) & set(index_b)
    counts = {"compared": len(shared), "differ": sum(index_a[key] != index_b[key] for key in shared)}
    print(f"override_difference_count compared={counts['compared']} differ={counts['differ']}", flush=True)
    return counts


def _check_tolerance(tolerance) -> float:
    """We accept only a finite, non-negative tolerance."""
    if isinstance(tolerance, bool):
        raise ValueError(f"tolerance must be a number, detected bool {tolerance!r}")
    try:
        value = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tolerance {tolerance!r} is not a number") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"tolerance must be finite and non-negative, detected {value!r}")
    return value


def _index_rows(rows: list[dict], label: str) -> dict[tuple[int, int], dict]:
    """We index telemetry rows by integer (episode_id, step), refusing empty input, missing keys and duplicates."""
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"arm {label}: expected a non-empty list of telemetry rows, detected {type(rows).__name__} with {len(rows) if hasattr(rows, '__len__') else 'no'} entries")
    index: dict[tuple[int, int], dict] = {}
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"arm {label} row {position}: expected dict, detected {type(row).__name__}")
        parts = []
        for column in KEY_COLUMNS:
            if column not in row:
                raise ValueError(f"arm {label} row {position}: missing key column {column!r}")
            try:
                parts.append(int(str(row[column])))
            except ValueError as exc:
                raise ValueError(f"arm {label} row {position}: key column {column!r} is {row[column]!r}, not an integer") from exc
        key = (parts[0], parts[1])
        if key in index:
            raise ValueError(f"arm {label} row {position}: duplicate (episode_id, step) {key}")
        index[key] = row
    return index


def _shared_columns(row_a: dict, row_b: dict) -> list[str]:
    """We require both arms to carry the same columns and return them in arm a order."""
    set_a, set_b = set(row_a), set(row_b)
    if set_a != set_b:
        raise ValueError(f"column sets differ: only in a {sorted(set_a - set_b)}, only in b {sorted(set_b - set_a)}")
    return list(row_a)


def _cell(row: dict, column: str, label: str, key: tuple) -> str:
    """We fetch one cell as text, refusing a row that lost a column."""
    if column not in row:
        raise ValueError(f"arm {label} row (episode_id, step)={key}: missing column {column!r}")
    value = row[column]
    return "" if value is None else str(value)


def _as_float(text: str) -> float | None:
    """We parse a cell as float or return None when it is not numeric."""
    try:
        return float(text)
    except ValueError:
        return None


def _compare_cell(text_a: str, text_b: str, tolerance: float) -> tuple[bool, float | None]:
    """We compare two cells by exact text, then by absolute difference when both are finite numbers, and report the difference."""
    if text_a == text_b:
        return False, None
    value_a, value_b = _as_float(text_a), _as_float(text_b)
    if value_a is not None and value_b is not None and math.isfinite(value_a) and math.isfinite(value_b):
        diff = abs(value_a - value_b)
        return diff > tolerance, diff
    return True, None


def _resolve_image(image_path, root) -> Path:
    """We resolve a frame record image path against ROOT and require the file to exist."""
    path = Path(str(image_path))
    if not path.is_absolute():
        if root is None:
            raise ValueError(f"frame_divergence_rows: relative image_path {path} needs a root to resolve against; README section 7 makes image paths relative to the attempt root, so pass that root")
        path = Path(root) / path
    if not path.is_file():
        raise FileNotFoundError(f"frame_divergence_rows: no image at {path}")
    return path


def _recorded_mean(row: dict, image_mode: str) -> float | None:
    """We return the frame record's mean_intensity when it was measured over the same RGB values this module decodes, else None so the caller computes it."""
    value = row.get("mean_intensity", "")
    # records._image_facts averages the first three channels as decoded, which equals the RGB conversion only for RGB and RGBA images
    if image_mode not in RECORDED_MEAN_MODES or value == "" or value is None or isinstance(value, bool):
        return None
    # export._cell writes a float with str, which round-trips exactly, so a mean read back from frame_records.csv is the same float
    return float(value)
