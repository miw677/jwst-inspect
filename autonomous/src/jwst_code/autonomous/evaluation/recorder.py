"""Record each flight step, episode summary and run manifest without retaining full trajectories in memory."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sqlite3
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from autonomous.environment.definitions import (
    MANEUVER_EVENT_FIELDS, OBSERVATION_VERSION, PHASE_NAMES, TERMINATION_NAMES, FreeFlyerConfig, TerminationCode,
)
from autonomous.evaluation.metrics import OnlineEpisodeMetrics, compute_gate_summary
from autonomous.evaluation.propellant_ledger import (
    LEDGER_FILE, LEDGER_STEP_FIELDS, EpisodeLedger, ledger_manifest, read_ledger, write_ledger,
)


# =============================================================================
# OUTPUT SCHEMAS AND CSV COLUMN ORDER
# =============================================================================
TELEMETRY_SCHEMA_VERSION = "jwst-telemetry-v6"
EPISODE_METRICS_SCHEMA_VERSION = "jwst-episode-metrics-v7"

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
    ("Navigation", ("navigation_goal_index", "nbv_goal_reached_event")),
    ("Coverage", (
        "cycle_id", "coverage_fraction", "new_coverage", "cycle_completed",
        "unique_coverage_fraction", "coverage_target",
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
    )),
)

EPISODE_CSV_GROUPS = (
    ("Episode and status", (
        "episode_id", "seed", "steps", "duration_s", "episode_status", "termination_reason", "partial",
    )),
    ("Task result", ("task_success", "episode_return", "maneuver_reward")),
    ("Coverage", (
        "final_coverage", "unique_coverage_fraction", "completed_cycles", "time_to_coverage_target_s",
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
    )),
)

# Derive each immutable header once; writers never append a second set of columns or rebuild the layout.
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
        "cycle_id", "cycle_completed", "completed_cycles", "unique_coverage_fraction", "coverage_target",
        "abort_id", "return_trigger_event", *MANEUVER_EVENT_FIELDS, "maneuver_reward", "hover_position_error_m",
        *LEDGER_STEP_FIELDS,
    ):
        if key in telemetry:
            row[key] = _extract_env_value(telemetry[key], index)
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
# SHARED FILE SERIALIZATION
# =============================================================================
def json_safe(value: Any) -> Any:
    """Replace non-finite floats in dictionaries and lists so the result is strict JSON."""

    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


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
    summaries, offsets, budgets, count, latest = [], {}, {}, 0, None
    flight_budgets = {}
    with (output / 'telemetry.csv').open('w', newline='', encoding='utf-8') as csv_file, \
            (output / 'telemetry.jsonl').open('w', encoding='utf-8') as json_file:
        writer = csv.DictWriter(csv_file, fieldnames=TELEMETRY_CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        number = 0
        for source, status, source_manifest in zip(sources, statuses, manifests, strict=True):
            remap = {}
            for summary in status.get('summaries', []):
                number += 1
                remap[int(summary['episode_id'])] = number
                budgets[str(number)] = source_manifest['mission']['episode_length_steps']
                clock = status.get('flight_budgets', {}).get(str(summary['episode_id']))
                if clock is not None:
                    flight_budgets[str(number)] = clock
                summaries.append({**summary, 'episode_id': number})
            with (source / 'telemetry.csv').open(newline='', encoding='utf-8') as rows:
                reader = csv.DictReader(rows)
                if tuple(reader.fieldnames or ()) != TELEMETRY_CSV_COLUMNS:
                    raise ValueError('Parallel telemetry columns differ from the current CSV contract')
                for row in reader:
                    row['episode_id'] = remap[int(row['episode_id'])]
                    writer.writerow(row)
            with (source / 'telemetry.jsonl').open(encoding='utf-8') as rows:
                for line in rows:
                    row = json.loads(line)
                    row['episode_id'] = remap[int(row['episode_id'])]
                    offsets.setdefault(str(row['episode_id']), json_file.tell())
                    json_file.write(json.dumps(row, allow_nan=False) + '\n')
                    count += 1
                    latest = row
    with (output / 'episodes.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=EPISODE_CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summaries)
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
    complete = all(status.get('state') == 'completed' for status in statuses)
    state = 'completed' if complete else 'stopped'
    manifest = {**first, 'run_id': run_id or output.parent.name, 'parallel_sources': list(map(str, sources)),
                'arguments': {**first['arguments'], 'episodes': len(summaries)},
                'telemetry_path': str(output / 'telemetry.csv'), 'episode_metrics_path': str(output / 'episodes.csv'),
                'gate_path': str(output / 'gate.json')}
    if allow_variable_budget:
        maximum = max(budgets.values())
        manifest.update(per_episode_step_budgets=budgets,
                        mission={**first['mission'], 'episode_length_steps': maximum},
                        arguments={**manifest['arguments'], 'max_steps': maximum})
    mission = first['mission']
    applicable = complete and not mission['continuous_inspection'] and not any(s['partial'] for s in summaries)
    gate = (compute_gate_summary(summaries, min_episodes=first['arguments'].get('gate_min_episodes', 1),
                standoff_target_m=mission['standoff_m'], coverage_target=mission['coverage_target'],
                require_abort_episode=first['arguments'].get('abort_every', 0) > 0)
            if applicable else {'gate_green': False, 'reason': 'continuous inspection or incomplete run'})
    atomic_json(output / 'manifest.json', manifest)
    atomic_json(output / 'gate.json', {**gate, 'applicable': applicable, 'run_id': manifest['run_id'],
        'artifact_schemas': {'telemetry': TELEMETRY_SCHEMA_VERSION, 'episode_metrics': EPISODE_METRICS_SCHEMA_VERSION},
        'scene': manifest.get('scene', {}), 'runtime': manifest.get('runtime', {})})
    atomic_json(output / 'status.json', {'state': state, 'saved_rows': count, 'latest': latest,
                'summaries': summaries, 'episode_offsets': offsets, 'flight_budgets': flight_budgets,
                'updated_at': time.time(), 'error': None})


def read_json(path, default=None):
    """Read JSON, using the default only for a missing file; malformed records remain errors."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def atomic_json(path: Path, value: Any) -> None:
    """Write and sync a temporary JSON file, then replace the destination for concurrent readers."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(json_safe(value), stream, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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
        self.episode_metrics = None
        self.ledger = EpisodeLedger(cfg)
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

    def begin_episode(self) -> None:
        """Start online statistics and mark the episode's starting offset in the JSONL stream."""

        self.episode_metrics = OnlineEpisodeMetrics(
            standoff_target_m=self.cfg.standoff_m, coverage_target=self.cfg.coverage_target,
        )
        self.episode_offsets[str(len(self.summaries) + 1)] = self.telemetry_jsonl.tell()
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
        summary = self.episode_metrics.summary(pointing_p95=self._compute_pointing_p95(episode_id))
        self.summaries.append(summary)
        self.episode_metrics = None
        self.flush()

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
        self.ledger.write(self.root)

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

            # Continuous inspection, partial episodes and interrupted runs do not qualify for the mission gate.
            gate_applicable = (
                state == "completed" and not self.cfg.continuous_inspection
                and bool(self.summaries) and not any(summary["partial"] for summary in self.summaries)
            )
            if gate_applicable:
                gate = compute_gate_summary(
                    self.summaries, min_episodes=self.args.gate_min_episodes,
                    standoff_target_m=self.cfg.standoff_m, coverage_target=self.cfg.coverage_target,
                    require_abort_episode=self.args.abort_every > 0,
                )
            else:
                gate = {"gate_green": False, "applicable": False, "reason": "continuous inspection or incomplete run"}
            gate.update(
                applicable=gate_applicable, run_id=self.run_id,
                artifact_schemas={
                    "telemetry": TELEMETRY_SCHEMA_VERSION, "episode_metrics": EPISODE_METRICS_SCHEMA_VERSION,
                },
                scene=self.metadata["scene"], runtime=self.metadata["runtime"],
            )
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
                writer.writerows(summaries)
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
