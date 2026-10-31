"""Record each flight step, episode summary and run manifest without retaining full trajectories in memory."""

from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import io
import json
import math
import os
import shutil
import sqlite3
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from autonomous.environment.definitions import (
    MANEUVER_EVENT_FIELDS, OBSERVATION_VERSION, PHASE_NAMES, RESERVE_STEP_FIELDS, TERMINATION_NAMES, FreeFlyerConfig,
    TerminationCode,
)
from autonomous.evaluation.artifact_io import atomic_json, json_safe, read_json
from autonomous.evaluation.metrics import OnlineEpisodeMetrics, compute_gate_summary, load_inspection_history
from autonomous.environment.definitions import (
    CLOSE_UP_STEP_FIELDS, SUPERSEDED_STEP_FIELDS, VIEWPOINT_EVENT_FIELDS, VIEWPOINT_STEP_FIELDS,
)
from autonomous.environment.segment_nbv_planner import REGION_SAMPLE_COLUMNS, SEGMENT_TELEMETRY_DEFAULTS
from autonomous.evaluation.propellant_ledger import (
    LEDGER_FILE, LEDGER_STEP_FIELDS, EpisodeLedger, ledger_manifest, read_ledger, write_ledger,
)
from autonomous.environment.definitions import SAFETY_FILTER_STEP_FIELDS
from autonomous.evaluation.safety_interventions import (
    INTERVENTIONS_FILE, EpisodeInterventions, interventions_manifest, read_interventions, write_interventions,
)


# =============================================================================
# OUTPUT SCHEMAS AND CSV COLUMN ORDER
# =============================================================================
TELEMETRY_SCHEMA_VERSION = "jwst-telemetry-v13"
EPISODE_METRICS_SCHEMA_VERSION = "jwst-episode-metrics-v14"
INTERACTIVE_TELEMETRY_DEFAULTS = {
    "recovery_state": "idle", "recovery_id": 0, "recovery_event": "", "recovery_failure": "",
    "collision_detected": None, "collision_monitor_available": False, "safety_failed": False,
}

SCALAR_TELEMETRY_FIELDS = (
    "episode_id", "seed", "step", "dt_s",
    "range_m", "standoff_error_m", "speed_mps", "angular_speed_radps",
    "navigation_goal_index", "nbv_goal_reached_event", "camera_pointing_error_deg", "camera_aligned",
    "corridor_angle_deg", "corridor_violation", "keepout_violation",
    "velocity_violation", "angular_velocity_violation",
    "abort_requested", "abort_trigger_event", "abort_success",
    "coverage_fraction", "new_coverage", "translation_effort_ns", "attitude_effort_nms",
    "reward", "task_success", "outside_range", "time_out",
)

VECTOR_TELEMETRY_COLUMNS = (
    ("position_m", ("position_x_m", "position_y_m", "position_z_m")),
    ("quaternion_xyzw", ("quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w")),
    ("linear_velocity_mps", ("linear_velocity_x_mps", "linear_velocity_y_mps", "linear_velocity_z_mps")),
    ("angular_velocity_radps", (
        "angular_velocity_x_radps", "angular_velocity_y_radps", "angular_velocity_z_radps",
    )),
    ("commanded_action", (
        "commanded_force_x_normalized", "commanded_force_y_normalized", "commanded_force_z_normalized",
        "commanded_torque_x_normalized", "commanded_torque_y_normalized", "commanded_torque_z_normalized",
    )),
    ("applied_action", (
        "applied_force_x_normalized", "applied_force_y_normalized", "applied_force_z_normalized",
        "applied_torque_x_normalized", "applied_torque_y_normalized", "applied_torque_z_normalized",
    )),
)

# Each field belongs to one group; these groups define the complete, single-header CSV order.
TELEMETRY_CSV_GROUPS = (
    ("Episode and phase", (
        "episode_id", "seed", "step", "dt_s", "phase", "episode_status", "termination_reason", "time_out",
        "inspection_target",
    )),
    ("Pose", (
        "position_x_m", "position_y_m", "position_z_m",
        "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w",
    )),
    ("Distance", ("range_m", "standoff_error_m")),
    ("Linear motion", (
        "linear_velocity_x_mps", "linear_velocity_y_mps", "linear_velocity_z_mps",
        "speed_mps",
    )),
    ("Angular motion", (
        "angular_velocity_x_radps", "angular_velocity_y_radps", "angular_velocity_z_radps",
        "angular_speed_radps",
    )),
    ("Translation control", (
        "commanded_force_x_normalized", "commanded_force_y_normalized", "commanded_force_z_normalized",
        "applied_force_x_normalized", "applied_force_y_normalized", "applied_force_z_normalized",
    )),
    ("Attitude control", (
        "commanded_torque_x_normalized", "commanded_torque_y_normalized", "commanded_torque_z_normalized",
        "applied_torque_x_normalized", "applied_torque_y_normalized", "applied_torque_z_normalized",
    )),
    ("Control effort", ("translation_effort_ns", "attitude_effort_nms")),
    ("Control ownership", ("control_mode", "manual_assisted", "manual_steps", "automatic_steps")),
    ("Manual recovery", ("recovery_state", "recovery_id", "recovery_event", "recovery_failure")),
    ("Navigation", ("navigation_goal_index", "nbv_goal_reached_event")),
    ("Coverage", (
        "cycle_id", "coverage_fraction", "new_coverage", "cycle_completed",
        "unique_coverage_fraction", "mirror_coverage_fraction", "sunshield_coverage_fraction", "coverage_target",
    )),
    ("Camera", ("camera_pointing_error_deg", "camera_aligned")),
    ("Task result", ("reward", "maneuver_reward", "task_success")),
    ("Hover and resume", (
        "hover_position_error_m", "hover_completed_event", "hover_failed_event",
        "hover_inspect_completed_event", "hover_inspect_failed_event",
    )),
    ("Abort and return", (
        "abort_id", "abort_requested", "abort_trigger_event", "abort_success", "abort_completed_event",
        "abort_failed_event", "return_trigger_event", "return_completed_event", "return_failed_event",
    )),
    ("Safety", (
        "corridor_angle_deg", "keepout_violation", "corridor_violation", "velocity_violation",
        "angular_velocity_violation", "outside_range",
        "collision_detected", "collision_monitor_available", "safety_failed",
    )),
)

EPISODE_CSV_GROUPS = (
    ("Episode and status", (
        "episode_id", "seed", "steps", "duration_s", "episode_status", "termination_reason", "partial",
        "inspection_target",
    )),
    ("Task result", ("task_success", "episode_return", "maneuver_reward")),
    ("Control ownership", ("manual_assisted", "manual_steps", "automatic_steps")),
    ("Manual recovery", (
        "recovery_count", "recovery_steps", "recovery_completed_count", "recovery_failed_count",
        "recovery_state", "recovery_failure",
    )),
    ("Coverage", (
        "final_coverage", "unique_coverage_fraction", "mirror_coverage_fraction", "sunshield_coverage_fraction",
        "completed_cycles", "time_to_coverage_target_s",
    )),
    ("Navigation", ("nbv_goals_reached",)),
    ("Distance control", ("min_range_m", "standoff_mae_m", "standoff_max_error_m")),
    ("Camera control", ("p95_pointing_error_deg", "camera_aligned_fraction")),
    ("Motion", ("max_speed_mps", "max_angular_speed_radps", "path_length_m")),
    ("Control effort", ("translation_effort_ns", "attitude_effort_nms")),
    ("Hover and resume", (
        "hover_count", "hover_steps", "hover_completed_count", "hover_failed_count",
        "hover_inspect_completed_count", "hover_inspect_failed_count",
    )),
    ("Abort and return", (
        "abort_injected", "abort_count", "abort_steps", "abort_completed_count",
        "abort_failed_count", "abort_success", "abort_response_time_s",
        "return_to_inspect_count", "return_failed_count",
    )),
    ("Safety violations", (
        "keepout_violation_count", "corridor_violation_count", "velocity_violation_count",
        "angular_velocity_violation_count", "outside_range_count",
        "collision_count", "collision_steps", "collision_monitor_available", "safety_failed",
    )),
)

# Derive each immutable header once; writers never append a second set of columns or rebuild the layout.
TELEMETRY_CSV_GROUPS += (("Component inspection", tuple(SEGMENT_TELEMETRY_DEFAULTS)),)
EPISODE_CSV_GROUPS += (("Component inspection", (*tuple(SEGMENT_TELEMETRY_DEFAULTS),
                                               "inspection_task_count", "completed_task_count",
                                               "region_visit_count", "completed_region_visit_count")),)
TELEMETRY_CSV_COLUMNS = tuple(column for _, columns in TELEMETRY_CSV_GROUPS for column in columns)
EPISODE_CSV_COLUMNS = tuple(column for _, columns in EPISODE_CSV_GROUPS for column in columns)


# =============================================================================
# TELEMETRY CONVERSION: ONE ENVIRONMENT TO ONE RECORD
# =============================================================================
def build_telemetry_row(telemetry: dict[str, Any], *, backend: str, index: int = 0) -> dict[str, Any]:
    """Flatten one environment's telemetry into Python values using the recorded field names."""

    phase_id = int(_extract_env_value(telemetry["phase_id"], index))
    termination_code = TerminationCode(int(_extract_env_value(telemetry["termination_code"], index)))
    row: dict[str, Any] = {
        "backend": backend,
        "phase_id": phase_id,
        "phase": PHASE_NAMES[phase_id],
        "termination_reason": TERMINATION_NAMES[termination_code],
        "observation_version": str(telemetry["observation_version"]),
    }
    for key in SCALAR_TELEMETRY_FIELDS:
        row[key] = _extract_env_value(telemetry[key], index)
    for source, columns in VECTOR_TELEMETRY_COLUMNS:
        row.update(dict(zip(columns, _extract_env_vector(telemetry, source, index), strict=True)))
    for key in (
        "cycle_id", "cycle_completed", "completed_cycles", "unique_coverage_fraction",
        "mirror_coverage_fraction", "sunshield_coverage_fraction", "coverage_target",
        "abort_id", "return_trigger_event", *MANEUVER_EVENT_FIELDS, "maneuver_reward", "hover_position_error_m",
        *LEDGER_STEP_FIELDS, *RESERVE_STEP_FIELDS,
        *CLOSE_UP_STEP_FIELDS, *VIEWPOINT_STEP_FIELDS, *VIEWPOINT_EVENT_FIELDS, *SUPERSEDED_STEP_FIELDS,
        *SAFETY_FILTER_STEP_FIELDS,
    ):
        if key in telemetry:
            row[key] = _extract_env_value(telemetry[key], index)
    row["inspection_target"] = telemetry.get("inspection_target", "whole")
    for key, default in SEGMENT_TELEMETRY_DEFAULTS.items():
        value = telemetry.get(key, default)
        row[key] = value[index] if isinstance(value, list) else _extract_env_value(value, index)
    for key, default in INTERACTIVE_TELEMETRY_DEFAULTS.items():
        row[key] = _extract_env_value(telemetry.get(key, default), index)
    if row["inspection_target"] != "whole":
        row.update(task_success=None, coverage_target=None)
    return row


def _extract_env_value(value: Any, index: int = 0) -> Any:
    """Select one environment's value and convert NumPy scalars to ordinary Python values."""

    value = _as_numpy(value)
    if isinstance(value, str):
        return value
    if hasattr(value, "shape") and getattr(value, "ndim", 0) > 0:
        value = value[index]
    if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        return value.item()
    return value


def _extract_env_vector(telemetry: dict[str, Any], key: str, index: int = 0) -> list[float]:
    """Select one environment's vector and convert its components to ordinary Python floats."""

    value = _as_numpy(telemetry[key])
    if getattr(value, "ndim", 0) > 1:
        value = value[index]
    return [float(item) for item in value]


def _as_numpy(value: Any) -> Any:
    """Move a tensor to CPU NumPy while leaving other values unchanged."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return value


# =============================================================================
# MERGING INDEPENDENT EPISODE RECORDINGS
# =============================================================================


def _copy_surface_samples(sources, output):
    """Keep identical sample geometry and return each source's IDs in a union of adaptive viewpoints."""
    import numpy as np

    artifacts = []
    for source in sources:
        metadata_path, samples_path = source / 'surface_samples.json', source / 'surface_samples.npz'
        present = (metadata_path.is_file(), samples_path.is_file())
        if present[0] != present[1]:
            raise ValueError('Surface sample export requires both metadata and NPZ geometry')
        if not present[0]:
            if _requires_surface_samples(source):
                raise ValueError('Recorded regional measurements or tasks require surface sample geometry')
            artifacts.append(None)
            continue
        metadata_bytes, sample_bytes = metadata_path.read_bytes(), samples_path.read_bytes()
        metadata = json.loads(metadata_bytes)
        digest = hashlib.sha256(sample_bytes).hexdigest()
        if metadata.get('samples_file') != samples_path.name or metadata.get('samples_sha256') != digest:
            raise ValueError('Surface sample metadata does not identify the recorded NPZ geometry')
        artifacts.append((metadata_bytes, sample_bytes))
    selected, mappings = None, []
    for artifact in artifacts:
        if artifact is None:
            mappings.append(None)
            continue
        if selected is None or artifact == selected:
            selected = artifact
            with np.load(io.BytesIO(artifact[1]), allow_pickle=False) as arrays:
                mappings.append(list(range(len(arrays['candidate_id']))))
        else:
            selected, mapping = _merge_surface_candidates(selected, artifact)
            mappings.append(mapping)
    if selected is not None:
        for filename, content in zip(('surface_samples.json', 'surface_samples.npz'), selected, strict=True):
            (output / filename).write_bytes(content)
    return mappings


def _merge_surface_candidates(left, right):
    """Append distinct adaptive viewpoints without renumbering the existing union's candidate IDs."""
    import numpy as np

    left_metadata, right_metadata = json.loads(left[0]), json.loads(right[0])
    for metadata in (left_metadata, right_metadata):
        metadata.pop('candidate_count', None)
        metadata.pop('samples_sha256', None)
    conflict = 'Merged recordings require identical surface sample geometry and compatible candidate arrays'
    if left_metadata != right_metadata:
        raise ValueError(conflict)
    with np.load(io.BytesIO(left[1]), allow_pickle=False) as previous, \
            np.load(io.BytesIO(right[1]), allow_pickle=False) as current:
        if set(previous.files) != set(current.files):
            raise ValueError(conflict)
        previous_count, current_count = len(previous['candidate_id']), len(current['candidate_id'])
        if (not np.array_equal(previous['candidate_id'], np.arange(previous_count))
                or not np.array_equal(current['candidate_id'], np.arange(current_count))):
            raise ValueError(conflict)
        shared = min(previous_count, current_count)
        prefix = True
        for key in previous.files:
            if key.startswith('candidate_'):
                if (len(previous[key]) != previous_count or len(current[key]) != current_count
                        or previous[key].shape[1:] != current[key].shape[1:]
                        or previous[key].dtype != current[key].dtype):
                    raise ValueError(conflict)
                prefix &= np.array_equal(previous[key][:shared], current[key][:shared])
            else:
                if not np.array_equal(previous[key], current[key]):
                    raise ValueError(conflict)
        if prefix:
            return (right if current_count > previous_count else left), list(range(current_count))
        candidate_fields = sorted(key for key in previous.files if key.startswith('candidate_')
                                  and key != 'candidate_id')

        def identity(arrays, index):
            return tuple(np.asarray(arrays[key][index]).tobytes() for key in candidate_fields)

        identities = {}
        for index in range(previous_count):
            identities.setdefault(identity(previous, index), index)
        mapping, appended = [], []
        for index in range(current_count):
            key = identity(current, index)
            if key not in identities:
                identities[key] = previous_count + len(appended)
                appended.append(index)
            mapping.append(identities[key])
        if not appended:
            return left, mapping
        arrays = {key: previous[key] for key in previous.files}
        arrays.update({key: np.concatenate((previous[key], current[key][appended])) for key in candidate_fields})
        arrays['candidate_id'] = np.arange(previous_count + len(appended), dtype=previous['candidate_id'].dtype)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        binary = buffer.getvalue()
    metadata = {**json.loads(left[0]), 'candidate_count': len(arrays['candidate_id']),
                'samples_sha256': hashlib.sha256(binary).hexdigest()}
    return (json.dumps(metadata, indent=2).encode('utf-8'), binary), mapping


def _remap_regional_candidates(value, mapping):
    """Rebind regional navigation and completion references; original Total IDs retain their own namespace."""
    if mapping is None or mapping == list(range(len(mapping))):
        return deepcopy(value)

    def candidate_id(old):
        if old in (None, ''):
            return old
        try:
            number = int(old)
            valid = not isinstance(old, bool) and float(old) == number
        except (ValueError, TypeError, OverflowError):
            valid, number = False, -1
        if not valid or number >= len(mapping):
            raise ValueError('Regional candidate reference is outside its source geometry')
        if number < 0:
            return old
        return str(mapping[number]) if isinstance(old, str) else mapping[number]

    def remap(item):
        if isinstance(item, list):
            return [remap(child) for child in item]
        if not isinstance(item, dict):
            return item
        result = {key: remap(child) for key, child in item.items()}
        if item.get('inspection_mode') == 'segment_total_nbv' and 'navigation_goal_index' in item:
            result['navigation_goal_index'] = candidate_id(item['navigation_goal_index'])
        view = result.get('completion_view')
        if isinstance(view, dict) and 'candidate_index' in view:
            view['candidate_index'] = candidate_id(view['candidate_index'])
        return result

    return remap(value)


def _requires_surface_samples(source):
    """Allow geometry-free Total inputs, but never discard the evidence behind accepted regional work."""
    manifest = read_json(source / 'manifest.json', {})
    if manifest.get('runtime', {}).get('surface_samples'):
        return True
    if read_json(source / 'inspection_tasks.json', {}).get('tasks'):
        return True
    measured_columns = (*REGION_SAMPLE_COLUMNS, 'selected_sample_coverage', 'whole_sample_coverage',
                        'observed_sample_count', 'total_sample_count', 'region_visit_coverage',
                        'region_visit_observed_count', 'region_visit_sample_count')

    def has_measurements(row):
        """Treat recorded zero coverage as measurement; old numeric mode placeholders carry no such contract."""
        if row.get('inspection_tasks') or row.get('inspection_task_id') not in (None, '', 0, '0'):
            return True
        return (row.get('inspection_mode') in ('total_nbv', 'segment_total_nbv')
                and any(row.get(key) not in (None, '') for key in measured_columns))

    status = read_json(source / 'status.json', {})
    if any(has_measurements(row) for row in status.get('summaries', [])):
        return True
    telemetry = source / 'telemetry.csv'
    if telemetry.is_file():
        with telemetry.open(newline='', encoding='utf-8') as stream:
            return any(has_measurements(row) for row in csv.DictReader(stream))
    return False


def merge_episode_recordings(sources, output, *, run_id=None, allow_variable_budget=False):
    """Merge isolated sequential episode records without changing CSV columns, units or metric formulas."""
    sources, output = list(map(Path, sources)), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifests = [read_json(source / 'manifest.json', {}) for source in sources]
    if not sources or not all(manifests):
        raise ValueError('Every parallel worker must provide its recording manifest')
    first = manifests[0]
    for manifest in manifests[1:]:
        mission, reference_mission = dict(manifest['mission']), dict(first['mission'])
        if allow_variable_budget:
            mission.pop('episode_length_steps', None)
            reference_mission.pop('episode_length_steps', None)
        if (mission != reference_mission
                or any(manifest.get(key) != first.get(key) for key in ('telemetry_schema', 'episode_schema'))):
            raise ValueError('Parallel episode recordings have incompatible schemas or mission settings')
    statuses = [read_json(source / 'status.json', {}) for source in sources]
    candidate_mappings = _copy_surface_samples(sources, output)
    summaries, offsets, budgets, count, latest = [], {}, {}, 0, None
    csv_summaries = []
    flight_budgets = {}
    with (output / 'telemetry.csv').open('w', newline='', encoding='utf-8') as csv_file, \
            (output / 'telemetry.jsonl').open('w', encoding='utf-8') as json_file:
        writer = csv.DictWriter(csv_file, fieldnames=TELEMETRY_CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        number = 0
        for source, status, source_manifest, candidate_mapping in zip(
                sources, statuses, manifests, candidate_mappings, strict=True):
            remap = {}
            source_histories = _remap_regional_candidates(
                load_inspection_history(source, run_id=source_manifest.get('run_id')), candidate_mapping)
            with (source / 'episodes.csv').open(newline='', encoding='utf-8') as stream:
                source_summaries = {int(row['episode_id']): row for row in csv.DictReader(stream)}

            def normalize_control_row(row, counts):
                """Upgrade older assisted-flight rows consistently in both merged CSV and JSONL."""
                row = _remap_regional_candidates(row, candidate_mapping)
                row['episode_id'] = remap[int(row['episode_id'])]
                row.setdefault('control_mode', 'automatic')
                key = row['episode_id']
                total, manual = counts.get(key, (0, 0))
                counts[key] = total + 1, manual + int(row['control_mode'] == 'manual')
                row.setdefault('manual_assisted', counts[key][1] > 0)
                row.setdefault('manual_steps', counts[key][1])
                row.setdefault('automatic_steps', counts[key][0] - counts[key][1])
                return row

            for summary in status.get('summaries', []):
                number += 1
                remap[int(summary['episode_id'])] = number
                budgets[str(number)] = source_manifest['mission']['episode_length_steps']
                clock = status.get('flight_budgets', {}).get(str(summary['episode_id']))
                if clock is not None:
                    flight_budgets[str(number)] = clock
                merged_summary = {**_remap_regional_candidates(summary, candidate_mapping), 'episode_id': number}
                if int(summary['episode_id']) in source_histories:
                    merged_summary['inspection_tasks'] = [
                        {key: value for key, value in task.items() if key != 'episode_id'}
                        for task in source_histories[int(summary['episode_id'])]]
                summaries.append(merged_summary)
                csv_summaries.append({**source_summaries[int(summary['episode_id'])], 'episode_id': number})
            with (source / 'telemetry.csv').open(newline='', encoding='utf-8') as rows:
                reader = csv.DictReader(rows)
                previous_columns = tuple(c for c in TELEMETRY_CSV_COLUMNS
                                         if c not in INTERACTIVE_TELEMETRY_DEFAULTS)
                manual_columns = tuple(c for c in previous_columns
                                       if c not in ("manual_steps", "automatic_steps"))
                prior_columns = tuple(c for c in manual_columns
                                      if c not in ("control_mode", "manual_assisted"))
                legacy_columns = tuple(c for c in prior_columns
                                       if c not in ("mirror_coverage_fraction", "sunshield_coverage_fraction"))
                if tuple(reader.fieldnames or ()) not in (
                        TELEMETRY_CSV_COLUMNS, previous_columns, manual_columns, prior_columns, legacy_columns):
                    raise ValueError('Parallel telemetry columns differ from the current CSV contract')
                manual_counts = {}
                for row in reader:
                    writer.writerow(normalize_control_row(row, manual_counts))
            for summary in summaries:
                if summary['episode_id'] in manual_counts:
                    total, manual = manual_counts[summary['episode_id']]
                    summary.setdefault('manual_assisted', manual > 0)
                    summary.setdefault('manual_steps', manual)
                    summary.setdefault('automatic_steps', total - manual)
            with (source / 'telemetry.jsonl').open(encoding='utf-8') as rows:
                json_counts = {}
                for line in rows:
                    row = normalize_control_row(json.loads(line), json_counts)
                    offsets.setdefault(str(row['episode_id']), json_file.tell())
                    json_file.write(json.dumps(row, allow_nan=False) + '\n')
                    count += 1
                    latest = row
    with (output / 'episodes.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=EPISODE_CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        # CSV retains the recorder's numeric spelling (including NaN); JSON status remains JSON-safe.
        writer.writerows({**summary, **recorded} for summary, recorded in zip(summaries, csv_summaries, strict=True))
    ledger_rows, number = [], 0
    for source, status in zip(sources, statuses, strict=True):
        remap = {}
        for summary in status.get('summaries', []):
            number += 1
            remap[str(int(summary['episode_id']))] = number
        if (source / LEDGER_FILE).is_file():
            ledger_rows += [{**row, 'episode_id': remap[row['episode_id']]}
                            for row in read_ledger(source / LEDGER_FILE) if row['episode_id'] in remap]
    if ledger_rows:
        write_ledger(output / LEDGER_FILE, ledger_rows)
    intervention_rows, number = [], 0
    for source, status in zip(sources, statuses, strict=True):
        remap = {}
        for summary in status.get('summaries', []):
            number += 1
            remap[str(int(summary['episode_id']))] = number
        if (source / INTERVENTIONS_FILE).is_file():
            intervention_rows += [{**row, 'episode_id': remap[row['episode_id']]}
                                  for row in read_interventions(source / INTERVENTIONS_FILE)
                                  if row['episode_id'] in remap]
    if intervention_rows:
        write_interventions(output / INTERVENTIONS_FILE, intervention_rows)
    complete = all(status.get('state') == 'completed' for status in statuses)
    state = 'completed' if complete else 'stopped'
    manifest = {**first, 'run_id': run_id or output.parent.name, 'parallel_sources': list(map(str, sources)),
                'telemetry_schema': TELEMETRY_SCHEMA_VERSION, 'episode_schema': EPISODE_METRICS_SCHEMA_VERSION,
                'arguments': {**first['arguments'], 'episodes': len(summaries)},
                'telemetry_path': str(output / 'telemetry.csv'), 'episode_metrics_path': str(output / 'episodes.csv'),
                'gate_path': str(output / 'gate.json')}
    manifest.pop('regional_candidate_id_maps', None)  # The new map describes this merge's direct sources only.
    if any(mapping is not None and mapping != list(range(len(mapping))) for mapping in candidate_mappings):
        manifest['regional_candidate_id_maps'] = [
            {'source': str(source), 'candidate_ids': mapping}
            for source, mapping in zip(sources, candidate_mappings, strict=True) if mapping is not None]
    geometry = read_json(output / 'surface_samples.json')
    if geometry is not None:
        manifest['runtime'] = {**manifest.get('runtime', {}), 'surface_samples': geometry}
    if allow_variable_budget:
        maximum = max(budgets.values())
        manifest.update(per_episode_step_budgets=budgets,
                        mission={**first['mission'], 'episode_length_steps': maximum},
                        arguments={**manifest['arguments'], 'max_steps': maximum})
    gate = _build_run_gate(summaries, mission=manifest['mission'], arguments=manifest['arguments'],
                           completed=complete, metadata=manifest)
    atomic_json(output / 'manifest.json', manifest)
    merged_tasks = [{'episode_id': summary['episode_id'], **task}
                    for summary in summaries for task in summary.get('inspection_tasks', [])]
    if merged_tasks:
        atomic_json(output / 'inspection_tasks.json', {
            'schema': 'jwst-inspection-tasks-v2', 'run_id': manifest['run_id'], 'tasks': merged_tasks,
        })
    atomic_json(output / 'gate.json', gate)
    atomic_json(output / 'status.json', {'state': state, 'saved_rows': count, 'latest': latest,
                'summaries': summaries, 'episode_offsets': offsets, 'flight_budgets': flight_budgets,
                'updated_at': time.time(), 'error': None})


def _build_run_gate(summaries, *, mission, arguments, completed, metadata):
    """Apply one qualification contract to a recorded flight or a merged set of episode records."""
    eligible = (completed and not mission['continuous_inspection'] and bool(summaries)
                and not any(summary['partial'] for summary in summaries))
    assisted = any(summary.get('manual_assisted', False) for summary in summaries)
    if summaries:
        gate = compute_gate_summary(summaries, min_episodes=arguments.get('gate_min_episodes', 1),
            standoff_target_m=mission['standoff_m'], coverage_target=mission['coverage_target'],
            require_abort_episode=arguments.get('abort_every', 0) > 0)
    else:
        gate = {'schema': 'jwst-gate-v2', 'gate_green': False, 'applicable': False,
                'reason': 'No recorded episode', 'sections': {
                    name: {'applicable': name == 'common', 'status': 'unavailable' if name == 'common' else 'not_applicable',
                           'passed': None, 'checks': {}, 'reason': 'No recorded episode'}
                    for name in ('common', 'total', 'regional')}}
    gate['qualification_eligible'] = eligible and not assisted
    gate['sections']['common']['qualification_eligible'] = eligible and not assisted
    if not eligible and summaries:
        regional = gate['sections']['regional']['applicable']
        gate['gate_green'] = False if gate.get('safety_failed') else None if regional or assisted else False
        gate['reason'] = 'Continuous inspection or incomplete run; section results describe recorded tasks'
    gate.update(applicable=eligible and gate.get('applicable', False), run_id=metadata['run_id'],
        artifact_schemas={'telemetry': TELEMETRY_SCHEMA_VERSION, 'episode_metrics': EPISODE_METRICS_SCHEMA_VERSION},
        scene=_gate_scene(metadata.get('scene', {})), runtime=metadata.get('runtime', {}))
    return gate


def _gate_scene(scene):
    """The scene identity for gate.json: the manifest keeps the full survey provenance, whose per-mesh triangle spans
    and mesh paths run to hundreds of kilobytes per flight and are never read from the gate."""
    scene = deepcopy(scene) if isinstance(scene, dict) else scene
    survey = ((scene or {}).get('source_contract') or {}).get('surface_survey') if isinstance(scene, dict) else None
    if isinstance(survey, dict):
        for key in ('triangle_spans', 'mesh_paths'):
            value = survey.get(key)
            if isinstance(value, (list, dict)):
                digest = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                survey[key] = {'count': len(value), 'sha256': digest, 'recorded_in': 'manifest.json'}
    return scene


# =============================================================================
# FLIGHT RECORDING: SETUP, EPISODES, FLUSH AND FINALIZATION
# =============================================================================
class FlightRunRecorder:
    """Append steps to disk; keep aggregates and episode summaries in memory, with P95 samples in SQLite."""

    def __init__(self, args: Any, cfg: FreeFlyerConfig):
        """Open run files and pointing-sample storage in args.out_dir, then publish provenance and initial status."""

        # Configuration and run identity.
        self.args = args
        self.cfg = cfg
        self.root = Path(args.out_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = getattr(args, "run_id", "") or (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        )

        # Recording progress; full trajectories are never accumulated here.
        self.rows = 0
        self.latest = None
        self.state = "starting"
        self.summaries = []
        self.episode_offsets = {}
        self.flight_budgets = {}
        self.inspection_histories = {}
        self.episode_metrics = None
        self.ledger = EpisodeLedger(cfg)
        self.interventions = EpisodeInterventions(cfg)
        self.closed = False
        self.last_flush = time.monotonic()

        # Numerical output files and the disk-backed pointing-error samples.
        self.paths = {
            "telemetry_path": str(self.root / "telemetry.csv"),
            "episode_metrics_path": str(self.root / "episodes.csv"),
            "gate_path": str(self.root / "gate.json"),
        }
        self.telemetry_jsonl = (self.root / "telemetry.jsonl").open("x", encoding="utf-8")
        self.telemetry_csv = Path(self.paths["telemetry_path"]).open("x", newline="", encoding="utf-8")
        self.telemetry_writer = csv.DictWriter(
            self.telemetry_csv, fieldnames=TELEMETRY_CSV_COLUMNS, extrasaction="ignore",
        )
        self.telemetry_writer.writeheader()
        self._last_csv_offset = None
        self.pointing_db = sqlite3.connect(str(self.root / "quantiles.sqlite"))
        self.pointing_db.execute("CREATE TABLE IF NOT EXISTS pointing (episode INTEGER, value REAL)")
        self.pointing_db.execute("CREATE INDEX IF NOT EXISTS pointing_order ON pointing(episode, value)")

        # Publish provenance and initial status before the first episode starts.
        self.metadata = self._build_manifest()
        atomic_json(self.root / "manifest.json", self.metadata)
        self.flush()

    def update_runtime(self, **changes: Any) -> None:
        """Persist runtime metadata, including renderer readiness before a browser attempts to connect."""

        self.metadata["runtime"].update(changes)
        atomic_json(self.root / "manifest.json", self.metadata)

    def record_surface_samples(self, geometry, planner=None) -> None:
        """Save optional geometry once and add lazy planner candidates without changing recorded sample IDs."""
        import numpy as np

        path = self.root / "surface_samples.npz"
        metadata_path = self.root / "surface_samples.json"
        # Compare the same representation that JSON persists, including nested tuple-valued taxonomy labels.
        normalized_provenance = json.loads(json.dumps(json_safe(geometry.provenance), allow_nan=False))
        samples = dict(sample_id=np.arange(len(geometry.points)), region_id=geometry.region,
                       position_m=geometry.points, normal=geometry.normals, area_weight_m2=geometry.weights_m2,
                       triangle_id=geometry.triangle_ids, barycentric=geometry.barycentric,
                       double_sided=geometry.double_sided)
        candidates = dict(candidate_id=np.arange(len(planner.viewpoints)) if planner is not None else np.empty(0, int),
                          candidate_region_id=planner.candidate_regions if planner is not None else np.empty(0, int),
                          candidate_sample_id=planner.candidate_samples if planner is not None else np.empty(0, int),
                          candidate_position_m=planner.viewpoints if planner is not None else np.empty((0, 3)),
                          candidate_aim_point_m=planner.aim_points if planner is not None else np.empty((0, 3)))
        if path.exists() or metadata_path.exists():
            previous = read_json(metadata_path)
            if (not previous or not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != previous.get("samples_sha256")):
                raise ValueError("Existing surface sample artifacts are incomplete or have a different hash")
            with np.load(path, allow_pickle=False) as saved:
                if (any(key not in saved or not np.array_equal(saved[key], value) for key, value in samples.items())
                        or any(previous.get(key) != value for key, value in normalized_provenance.items())):
                    raise ValueError("Regional sample geometry cannot change within a recording")
                if planner is None:
                    return  # An observer-only update must not erase previously recorded navigation candidates.
                previous_count = len(saved["candidate_id"])
                if previous_count:
                    if (len(candidates["candidate_id"]) < previous_count
                            or any(key not in saved or not np.array_equal(saved[key], value[:previous_count])
                                   for key, value in candidates.items())):
                        raise ValueError("Regional planner candidates cannot change within a recording")
                    if len(candidates["candidate_id"]) == previous_count:
                        return
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            with temporary.open("xb") as stream:
                np.savez_compressed(stream, **samples, **candidates)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        provenance = {**normalized_provenance, "samples_file": path.name,
                      "samples_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "candidate_count": len(candidates["candidate_id"]),
                      "coverage_metric": normalized_provenance.get(
                          "coverage_metric", "distinct samples per family; selected and whole means weight families equally")}
        atomic_json(metadata_path, provenance)
        self.update_runtime(surface_samples=provenance)

    def record_inspection_tasks(self, episode_id, tasks, *, flush=False) -> None:
        """Retain authoritative task/visit lifetimes, including commands between two physical samples."""
        episode_id = int(episode_id)
        if self.episode_metrics is not None:
            current = self.episode_metrics.values["episode_id"]
            if current and current != episode_id:
                raise ValueError("Inspection task history belongs to a different live episode")
            self.episode_metrics.record_inspection_tasks(tasks)
        self.inspection_histories[episode_id] = deepcopy(tasks)
        if flush:
            self._write_inspection_tasks([])

    def _write_inspection_tasks(self, summaries) -> None:
        """Combine measured legacy summaries with complete live command/visit history without changing old files."""
        histories = {summary["episode_id"]: summary.get("inspection_tasks", []) for summary in summaries}
        histories.update(self.inspection_histories)
        if any(histories.values()):
            atomic_json(self.root / "inspection_tasks.json", {
                "schema": "jwst-inspection-tasks-v2", "run_id": self.run_id,
                "tasks": [{"episode_id": episode_id, **task} for episode_id, tasks in histories.items()
                          for task in tasks],
            })

    def begin_episode(self) -> None:
        """Start online statistics and mark the episode's starting offset in the JSONL stream."""

        self.episode_metrics = OnlineEpisodeMetrics(
            standoff_target_m=self.cfg.standoff_m, coverage_target=self.cfg.coverage_target,
        )
        self.episode_offsets[str(len(self.summaries) + 1)] = self.telemetry_jsonl.tell()
        self._episode_csv_offset = self.telemetry_csv.tell()
        self.flush(state="running")

    def append(self, row: dict[str, Any], *, flight_budget: dict | None = None) -> dict[str, Any]:
        """Record one step and return its enriched row; sync files at most once per second here."""

        # Fill optional cycle fields without modifying the caller's row.
        row = dict(row)
        if flight_budget is not None:
            # Persist budget progress with the ordinary throttled status flush, never as new CSV columns.
            self.flight_budgets[str(row["episode_id"])] = dict(flight_budget)
        row.setdefault("cycle_id", 1)
        row.setdefault("cycle_completed", False)
        row.setdefault("completed_cycles", 0)
        row.setdefault("unique_coverage_fraction", row["coverage_fraction"])
        row.setdefault("coverage_target", self.cfg.coverage_target)
        row.setdefault("inspection_target", self.cfg.inspection_target)
        for key, default in SEGMENT_TELEMETRY_DEFAULTS.items():
            row.setdefault(key, default)
        row.setdefault("control_mode", "automatic")
        row.setdefault("manual_assisted", False)
        for key, default in INTERACTIVE_TELEMETRY_DEFAULTS.items():
            row.setdefault(key, default)
        if row["manual_assisted"]:
            row["task_success"] = None
        if row["inspection_target"] != self.cfg.inspection_target:
            raise ValueError("Recorded inspection_target differs from the mission configuration")
        if self.cfg.inspection_target != "whole":
            row.update(task_success=None, coverage_target=None)
        row.setdefault("episode_status", "running")
        # Current environments supply maneuver events. Older/synthetic producers are assigned one legacy abort.
        row.setdefault("abort_id", int(bool(row.get("abort_requested"))))
        row.setdefault("abort_completed_event", bool(row.get("abort_success")))
        row.setdefault("return_trigger_event", False)
        row.setdefault("return_completed_event", False)
        for key in MANEUVER_EVENT_FIELDS:
            row.setdefault(key, False)
        row.setdefault("maneuver_reward", 0.0)
        row.setdefault("hover_position_error_m", math.nan)

        # Metrics selects eligible camera errors; SQLite retains them for the episode's exact P95.
        pointing_error = self.episode_metrics.append(row)
        self.ledger.observe(row)
        self.interventions.observe(row)
        row["manual_assisted"] = self.episode_metrics.values["manual_assisted"]
        row["manual_steps"] = self.episode_metrics.values["manual_steps"]
        row["automatic_steps"] = self.episode_metrics.values["automatic_steps"]
        row["safety_failed"] = self.episode_metrics.values["safety_failed"]
        if row["manual_assisted"]:
            row["task_success"] = None
        row["episode_return"] = self.episode_metrics.values["episode_return"]
        row["completed_cycles"] = self.episode_metrics.values["completed_cycles"]
        if pointing_error is not None:
            self.pointing_db.execute("INSERT INTO pointing VALUES (?, ?)", (int(row["episode_id"]), pointing_error))

        self._last_csv_offset = self.telemetry_csv.tell()
        self.telemetry_writer.writerow(row)
        self.telemetry_jsonl.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
        self.rows += 1
        self.latest = row
        if time.monotonic() - self.last_flush >= 1:
            self.flush(state="running")
        return row

    def note_runtime_failure(self, reason: str, *, recovery=None) -> None:
        """Annotate the last valid step after a runtime error; never invent another physics sample."""
        if self.closed or self.episode_metrics is None or not self.episode_metrics.count:
            return
        status = dict(recovery or {})
        active = status.get("recovery_state", self.latest.get("recovery_state")) in {"retreat", "return", "failed"}
        if active:
            status.update(recovery_state="failed", recovery_event="failed",
                          recovery_failure=status.get("recovery_failure") or reason)
            for key in ("recovery_state", "recovery_id", "recovery_event", "recovery_failure"):
                if key in status:
                    self.latest[key] = status[key]
            self.episode_metrics.record_recovery_outcome(self.latest)
        values = self.episode_metrics.values
        values["manual_assisted"] |= bool(status.get("manual_assisted"))
        values["safety_failed"] |= active or bool(status.get("safety_failed"))
        values["task_success"] = None if values["manual_assisted"] else False
        self.latest.update(manual_assisted=values["manual_assisted"], safety_failed=values["safety_failed"],
                           task_success=values["task_success"])
        # end_episode() rewrites this final CSV row and failed lifecycle, preserving live JSONL offsets.

    def end_episode(self, *, partial: bool = False, reason: str | None = None) -> None:
        """Save a completed or interrupted episode; an empty episode produces no summary."""

        if self.episode_metrics is None or not self.episode_metrics.count:
            self.episode_metrics = None
            return
        episode_id = self.episode_metrics.values["episode_id"]
        # Amend only the final CSV row; immutable JSONL offsets remain stable for live browser readers.
        outcome = "failed" if reason == "error" else "stopped" if partial else "completed"
        self.latest.update(
            episode_status=outcome,
            termination_reason=reason or self.latest.get("termination_reason") or "completed",
        )
        self.telemetry_csv.seek(self._last_csv_offset)
        self.telemetry_writer.writerow(self.latest)
        self.telemetry_csv.truncate()
        self.episode_metrics.set_outcome(outcome, self.latest["termination_reason"])
        self.ledger.end_episode(partial=partial)
        self.interventions.end_episode(partial=partial)
        summary = self.episode_metrics.summary(pointing_p95=self._compute_pointing_p95(episode_id))
        self.summaries.append(summary)
        self.episode_metrics = None
        self.flush()

    def export_episode(self, episode: int, output) -> None:
        """Freeze the latest finalized episode without resetting physics or closing the active recorder.

        The ordinary recorder remains authoritative for rows, summaries, gates and ledger calculations.
        A caller may publish a case receipt only after this snapshot and its other artifacts are complete.
        """
        if (self.episode_metrics is not None or not self.summaries
                or int(self.summaries[-1]["episode_id"]) != episode or self.summaries[-1]["partial"]):
            raise ValueError("Only the latest completed episode can be exported")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        _copy_surface_samples([self.root], output)
        for filename, offset in (("telemetry.csv", self._episode_csv_offset),
                                 ("telemetry.jsonl", self.episode_offsets[str(episode)])):
            with (self.root / filename).open(encoding="utf-8", newline="") as source, \
                    (output / filename).open("w", encoding="utf-8", newline="") as target:
                if filename.endswith(".csv"):
                    target.write(source.readline())
                source.seek(offset)
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
        summary = dict(self.summaries[-1])
        with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=EPISODE_CSV_COLUMNS)
            writer.writeheader()
            writer.writerow({key: value for key, value in summary.items() if key in EPISODE_CSV_COLUMNS})
            stream.flush()
            os.fsync(stream.fileno())
        tasks = self.inspection_histories.get(episode, summary.get("inspection_tasks", []))
        if tasks:
            atomic_json(output / "inspection_tasks.json", {
                "schema": "jwst-inspection-tasks-v2", "run_id": self.run_id,
                "tasks": [{"episode_id": episode, **task} for task in tasks],
            })
        ledger_path = self.root / LEDGER_FILE
        ledger = ([row for row in read_ledger(ledger_path) if int(row["episode_id"]) == episode]
                  if ledger_path.is_file() else [])
        if ledger:
            write_ledger(output / LEDGER_FILE, ledger)
        interventions_path = self.root / INTERVENTIONS_FILE
        interventions = ([row for row in read_interventions(interventions_path) if int(row["episode_id"]) == episode]
                         if interventions_path.is_file() else [])
        if interventions:
            write_interventions(output / INTERVENTIONS_FILE, interventions)
        metadata = {**self.metadata, "arguments": {**self.metadata["arguments"], "episodes": 1},
                    "episode_source": {"metrics": str(self.root), "episode_id": episode},
                    "telemetry_path": str(output / "telemetry.csv"),
                    "episode_metrics_path": str(output / "episodes.csv"), "gate_path": str(output / "gate.json"),
                    "propellant_ledger": {**self.metadata["propellant_ledger"], "path": str(output / LEDGER_FILE)}}
        gate = _build_run_gate([summary], mission=metadata["mission"], arguments=metadata["arguments"],
                               completed=True, metadata=metadata)
        atomic_json(output / "manifest.json", metadata)
        atomic_json(output / "gate.json", gate)
        atomic_json(output / "status.json", {
            "run_id": self.run_id, "state": "completed", "updated_at": time.time(),
            "saved_rows": summary["steps"], "latest": self.latest, "summaries": [summary],
            "episode_offsets": {str(episode): 0},
            "flight_budgets": {str(episode): self.flight_budgets[str(episode)]}
                              if str(episode) in self.flight_budgets else {}, "error": None,
        })

    def flush(self, *, state: str | None = None, error: str | None = None) -> None:
        """Sync numerical records, then publish a status snapshot for readers such as the Dashboard."""

        if state:
            self.state = state
        self.telemetry_csv.flush()
        self.telemetry_jsonl.flush()
        os.fsync(self.telemetry_csv.fileno())
        os.fsync(self.telemetry_jsonl.fileno())
        self.pointing_db.commit()
        self.last_flush = time.monotonic()

        summaries = list(self.summaries)
        if self.episode_metrics is not None and self.episode_metrics.count:
            current = self.episode_metrics.summary(
                pointing_p95=self._compute_pointing_p95(self.episode_metrics.values["episode_id"]),
            )
            summaries.append(current)
        self._write_episode_metrics(summaries)
        self._write_inspection_tasks(summaries)
        self.ledger.write(self.root)
        self.interventions.write(self.root)

        atomic_json(self.root / "status.json", {
            "run_id": self.run_id,
            "state": self.state,
            "updated_at": time.time(),
            "saved_rows": self.rows,
            "latest": self.latest,
            "summaries": summaries,
            "episode_offsets": self.episode_offsets,
            "flight_budgets": self.flight_budgets,
            "error": error,
            "image_root": getattr(self.args, "group2_storage_root", ""),
        })

    def finish(self, *, state: str = "completed", error: str | None = None) -> dict[str, Any]:
        """Save any unfinished episode, write the applicable gate and close recording resources."""

        if self.closed:
            return self.metadata
        try:
            self.end_episode(partial=True, reason="error" if error else "manual_stop")

            gate = _build_run_gate(self.summaries, mission=asdict(self.cfg), arguments=vars(self.args),
                                   completed=state == "completed", metadata=self.metadata)
            atomic_json(Path(self.paths["gate_path"]), gate)
            self.flush(state=state, error=error)
            return dict(self.metadata, gate=gate)
        finally:
            self.telemetry_csv.close()
            self.telemetry_jsonl.close()
            self.pointing_db.close()
            self.closed = True

    # Internal helpers keep provenance, CSV replacement and disk-based quantiles out of the lifecycle above.
    def _build_manifest(self) -> dict[str, Any]:
        """Describe the configuration, output locations and source files used by this run."""

        metadata = {
            "run_id": self.run_id,
            "backend": self.args.backend,
            "observation_version": OBSERVATION_VERSION,
            "telemetry_schema": TELEMETRY_SCHEMA_VERSION,
            "episode_schema": EPISODE_METRICS_SCHEMA_VERSION,
            "reward_schema": "jwst-phase-maneuver-reward-v2",
            "scene": getattr(self.args, "scene_metadata", {}),
            "runtime": getattr(self.args, "runtime_metadata", {}),
            "mission": asdict(self.cfg),
            "config": getattr(self.args, "resolved_run_config", None),
            "propellant_ledger": {**ledger_manifest(self.cfg), "path": str(self.root / LEDGER_FILE)},
            **self.paths,
        }
        safety_filter = interventions_manifest(self.cfg)
        if safety_filter is not None:
            metadata["safety_filter"] = {**safety_filter, "path": str(self.root / INTERVENTIONS_FILE)}
        project = Path(__file__).resolve().parents[2]
        sources = [
            path for package in ("autonomous", "interface", "launchers") for path in (project / package).rglob("*.py")
        ]
        metadata["source_sha256"] = {
            path.relative_to(project).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(sources)
        }
        metadata["created_at"] = datetime.now(timezone.utc).isoformat()
        metadata["arguments"] = {
            key: value for key, value in vars(self.args).items()
            if key not in {"scene_metadata", "runtime_metadata", "resolved_run_config"}
        }
        return metadata

    def _write_episode_metrics(self, summaries) -> None:
        """Replace the summary CSV only after the complete updated table is written and synced."""

        final = Path(self.paths["episode_metrics_path"])
        temporary = final.with_name(final.name + ".tmp")
        try:
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=EPISODE_CSV_COLUMNS)
                writer.writeheader()
                writer.writerows({key: value for key, value in summary.items() if key in EPISODE_CSV_COLUMNS}
                                 for summary in summaries)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, final)
        finally:
            temporary.unlink(missing_ok=True)

    def _compute_pointing_p95(self, episode_id: int) -> float:
        """Interpolate the 95th percentile from the episode's sorted SQLite samples, matching NumPy's default."""

        count = self.pointing_db.execute("SELECT COUNT(*) FROM pointing WHERE episode=?", (episode_id,)).fetchone()[0]
        if not count:
            return math.nan
        rank = 0.95 * (count - 1)
        lower_index = int(math.floor(rank))
        query = "SELECT value FROM pointing WHERE episode=? ORDER BY value LIMIT 2 OFFSET ?"
        values = [row[0] for row in self.pointing_db.execute(query, (episode_id, lower_index))]
        return values[0] + (rank - lower_index) * (values[-1] - values[0])
