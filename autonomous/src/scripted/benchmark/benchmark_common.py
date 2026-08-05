"""Shared telemetry formatting and artifact output for benchmark runners."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

from environment.mission_common import (
    FreeFlyerConfig,
    PHASE_NAMES,
    TERMINATION_NAMES,
    TerminationCode,
)
from metrics.trajectory_metrics import (
    compute_episode_metrics,
    compute_gate_summary,
)


SCALAR_TELEMETRY_FIELDS = (
    "episode_id",
    "seed",
    "step",
    "dt_s",
    "range_m",
    "standoff_error_m",
    "speed_mps",
    "corridor_angle_deg",
    "corridor_violation",
    "keepout_violation",
    "velocity_violation",
    "abort_requested",
    "abort_trigger_event",
    "abort_success",
    "coverage_fraction",
    "new_coverage",
    "fuel_proxy_ns",
    "reward",
    "task_success",
    "outside_range",
    "time_out",
)

VECTOR_TELEMETRY_COLUMNS = (
    ("position_m", ("position_x_m", "position_y_m", "position_z_m")),
    (
        "quaternion_xyzw",
        ("quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w"),
    ),
    (
        "linear_velocity_mps",
        (
            "linear_velocity_x_mps",
            "linear_velocity_y_mps",
            "linear_velocity_z_mps",
        ),
    ),
    (
        "angular_velocity_radps",
        (
            "angular_velocity_x_radps",
            "angular_velocity_y_radps",
            "angular_velocity_z_radps",
        ),
    ),
    (
        "commanded_action",
        (
            "commanded_force_x_normalized",
            "commanded_force_y_normalized",
            "commanded_force_z_normalized",
            "commanded_torque_x_normalized",
            "commanded_torque_y_normalized",
            "commanded_torque_z_normalized",
        ),
    ),
    (
        "applied_action",
        (
            "applied_force_x_normalized",
            "applied_force_y_normalized",
            "applied_force_z_normalized",
            "applied_torque_x_normalized",
            "applied_torque_y_normalized",
            "applied_torque_z_normalized",
        ),
    ),
)


def as_numpy(value: Any) -> Any:
    """Move a tensor to CPU NumPy while leaving other values unchanged."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return value


def env_value(value: Any, index: int = 0) -> Any:
    """Extract one environment's scalar value from NumPy or torch data."""

    value = as_numpy(value)
    if isinstance(value, str):
        return value
    if hasattr(value, "shape") and getattr(value, "ndim", 0) > 0:
        value = value[index]
    if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        return value.item()
    return value


def telemetry_vector(
    telemetry: dict[str, Any], key: str, index: int = 0
) -> list[float]:
    """Extract one environment's vector as ordinary Python floats."""

    value = as_numpy(telemetry[key])
    if getattr(value, "ndim", 0) > 1:
        value = value[index]
    return [float(item) for item in value]


def telemetry_row(
    telemetry: dict[str, Any],
    *,
    backend: str,
    index: int = 0,
) -> dict[str, Any]:
    """Flatten one environment's telemetry into the stable CSV schema."""

    phase_id = int(env_value(telemetry["phase_id"], index))
    termination_code = TerminationCode(
        int(env_value(telemetry["termination_code"], index))
    )
    row: dict[str, Any] = {
        "backend": backend,
        "phase_id": phase_id,
        "phase": PHASE_NAMES[phase_id],
        "termination_reason": TERMINATION_NAMES[termination_code],
        "observation_version": str(telemetry["observation_version"]),
    }
    for key in SCALAR_TELEMETRY_FIELDS:
        row[key] = env_value(telemetry[key], index)
    for source, columns in VECTOR_TELEMETRY_COLUMNS:
        row.update(
            dict(
                zip(
                    columns,
                    telemetry_vector(telemetry, source, index),
                    strict=True,
                )
            )
        )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a non-empty list of dictionaries as a stable CSV table."""

    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    extra = sorted({key for row in rows for key in row} - set(fields))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + extra)
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value: Any) -> Any:
    """Replace non-finite floats so the result is strict JSON."""

    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass(frozen=True, slots=True)
class PilotBenchmarkSettings:
    """Episode and artifact settings supplied to the native Pilot hook."""

    seed: int
    episodes: int
    max_steps: int
    abort_every: int
    abort_trigger_step: int
    gate_min_episodes: int
    mode: str
    backend: str
    out_dir: str

    @classmethod
    def from_pilot(cls, knobs: dict[str, Any]) -> "PilotBenchmarkSettings":
        def setting(name: str, default: Any, cast: Any) -> Any:
            value = knobs.get(name, os.environ.get(name))
            return default if value in (None, "") else cast(value)

        episodes = setting("PILOT_POLICY_EPISODES", 1, int)
        max_steps = setting("PILOT_SCRIPTED_MAX_STEPS", 2400, int)
        mode = setting("PILOT_SCRIPTED_MODE", "webrtc", str).lower()
        if episodes < 1 or max_steps < 1:
            raise ValueError("episodes and max_steps must be positive")
        if mode not in {"headless", "webrtc"}:
            raise ValueError("PILOT_SCRIPTED_MODE must be headless or webrtc")
        return cls(
            seed=setting("SEED", 20260904, int),
            episodes=episodes,
            max_steps=max_steps,
            abort_every=setting("PILOT_SCRIPTED_ABORT_EVERY", 0, int),
            abort_trigger_step=setting(
                "PILOT_SCRIPTED_ABORT_TRIGGER_STEP", 600, int
            ),
            gate_min_episodes=setting(
                "PILOT_SCRIPTED_GATE_MIN_EPISODES", episodes, int
            ),
            mode=mode,
            backend=f"pilot_{mode}",
            out_dir=str(
                Path(
                    setting(
                        "PILOT_SCRIPTED_OUT_DIR",
                        knobs.get("PILOT_OUT", "out"),
                        str,
                    )
                ).resolve()
            ),
        )

    def episode_seed(self, episode_number: int) -> int:
        return self.seed + episode_number - 1

    def abort_step(self, episode_number: int) -> int:
        if self.abort_every > 0 and episode_number % self.abort_every == 0:
            return self.abort_trigger_step
        return -1


def finalize_benchmark(
    args: Any,
    telemetry: list[dict[str, Any]],
    episode_metrics: list[dict[str, Any]],
    cfg: Any,
) -> dict[str, Any]:
    """Compute the gate and persist artifacts before simulator shutdown."""

    gate = compute_gate_summary(
        episode_metrics,
        min_episodes=args.gate_min_episodes,
        standoff_target_m=cfg.standoff_m,
        coverage_target=cfg.coverage_target,
        require_abort_episode=args.abort_every > 0,
    )
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_{args.backend}_{args.episodes}ep_seed{args.seed}"
    )
    out_root = Path(args.out_dir).resolve()
    telemetry_path = out_root / "telemetry" / f"{run_id}.csv"
    metrics_path = out_root / "metrics" / f"{run_id}_episodes.csv"
    gate_path = out_root / "metrics" / f"{run_id}_gate.json"
    write_csv(telemetry_path, telemetry)
    write_csv(metrics_path, episode_metrics)
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(
        json.dumps(json_safe(gate), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    result = {
        "run_id": run_id,
        "backend": args.backend,
        "gate": gate,
        "telemetry_path": str(telemetry_path),
        "episode_metrics_path": str(metrics_path),
        "gate_path": str(gate_path),
    }
    print(json.dumps(json_safe(result), indent=2, sort_keys=True), flush=True)
    return result


class PilotBenchmarkRecorder:
    """Own native-Pilot episode rows, metrics, and final artifact output."""

    def __init__(
        self, settings: PilotBenchmarkSettings, cfg: FreeFlyerConfig
    ) -> None:
        self.settings = settings
        self.cfg = cfg
        self.episode_number = 0
        self.episode_rows: list[dict[str, Any]] = []
        self.telemetry_rows: list[dict[str, Any]] = []
        self.episode_metrics: list[dict[str, Any]] = []
        self.result: dict[str, Any] | None = None

    def begin_episode(self) -> tuple[int, int]:
        self.episode_number += 1
        self.episode_rows = []
        seed = self.settings.episode_seed(self.episode_number)
        abort_step = self.settings.abort_step(self.episode_number)
        print(
            f"SCRIPTED reset episode={self.episode_number}/"
            f"{self.settings.episodes} seed={seed} abort_step={abort_step}",
            flush=True,
        )
        return seed, abort_step

    def record_step(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        row = telemetry_row(telemetry, backend=self.settings.backend)
        self.telemetry_rows.append(row)
        self.episode_rows.append(row)
        return row

    def finish_episode(self) -> None:
        metric = compute_episode_metrics(
            self.episode_rows,
            standoff_target_m=self.cfg.standoff_m,
            velocity_limit_mps=self.cfg.velocity_limit_mps,
        )
        self.episode_metrics.append(metric)
        print(
            f"SCRIPTED episode {self.episode_number}/"
            f"{self.settings.episodes} finished at control step "
            f"{metric['steps']} reason={metric['termination_reason']}",
            flush=True,
        )
        if self.episode_number >= self.settings.episodes:
            self.result = finalize_benchmark(
                self.settings,
                self.telemetry_rows,
                self.episode_metrics,
                self.cfg,
            )
