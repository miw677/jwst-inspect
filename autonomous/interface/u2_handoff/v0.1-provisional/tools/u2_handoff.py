"""U2 handoff: trajectory, command, event and temporal-fault fixtures for Group 2 (PROVISIONAL).

Status: PROVISIONAL. No Group 2 schema, validator, ``measurement_register.yaml`` or ``observation_contract.json``
and no frozen U1 contract exist in this repository at the generating revision, so this module defines a
provisional fixture contract from the vocabulary Group 3 already publishes (``OBSERVATION_VERSION``, the
telemetry CSV column names, the ``group3-live-capture-v1`` record and the 19-column ``flight_data.csv``).
Passing this module's validator shows internal consistency only; it is not Group 2 acceptance.

Three sub-commands share one file so the copy shipped inside a package is self-contained:

* ``generate``  drives the real task core (``InspectionEnvironment``) and the real scripted controller with a
  stand-in rigid-body integrator. It needs the repository, NumPy and Torch. Output is SYNTHETIC: no PhysX,
  no Isaac scene, no rendered images, no sensor model.
* ``validate``  checks a package with the standard library only.
* ``consume``   is a tiny standard-library example of how a Group 2 loader would read past-only windows.

Streams are separated by privilege: ``truth_state.csv`` is the restricted label stream; ``observations.csv``
is the permitted stream the policy actually consumed; ``commands.csv`` keeps commanded and applied actions apart
and names the next state each applied wrench produces; ``events.csv`` holds phase, guidance, safety and fault
events. Missing measurements in a fault window stay blank; they are never filled from truth.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


# ========================================================================================================
# CONTRACT CONSTANTS (provisional)
# ========================================================================================================
CONTRACT_VERSION = "u2-fixture-contract-v0.1-provisional"
PACKAGE_VERSION = "v0.1-provisional"
PACKAGE_SCHEMA = "group3-u2-handoff-package-v0.1-provisional"
FIXTURE_KIND = "synthetic_standin_integrator"

# Vocabulary this contract reuses from the task core; generation checks the live values against these.
EXPECTED_OBSERVATION_VERSION = "jwst-inspection-state-v1"
EXPECTED_TELEMETRY_SCHEMA = "jwst-telemetry-v4"
EXPECTED_CAPTURE_SCHEMA = "group3-live-capture-v1"
EXPECTED_STORAGE_SCHEMA = "group3-image-storage-v1"
COORDINATE_FRAME = "target"           # task origin, world-aligned axes (see TargetRelativeState)
UNITS = "m-rad-s"
QUATERNION_ORDER = "xyzw"

OBS_FIELD_NAMES = (
    "obs_position_x_norm", "obs_position_y_norm", "obs_position_z_norm",
    "obs_quaternion_x", "obs_quaternion_y", "obs_quaternion_z", "obs_quaternion_w",
    "obs_linear_velocity_x_norm", "obs_linear_velocity_y_norm", "obs_linear_velocity_z_norm",
    "obs_angular_velocity_x_norm", "obs_angular_velocity_y_norm", "obs_angular_velocity_z_norm",
    "obs_standoff_error_norm", "obs_coverage_fraction", "obs_speed_norm", "obs_range_norm",
    "obs_abort_requested",
)

TRUTH_KINEMATIC_COLUMNS = (
    "position_x_m", "position_y_m", "position_z_m",
    "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w",
    "linear_velocity_x_mps", "linear_velocity_y_mps", "linear_velocity_z_mps",
    "angular_velocity_x_radps", "angular_velocity_y_radps", "angular_velocity_z_radps",
)
TRUTH_COLUMNS = ("episode_id", "seed", "step", "t_sim_s", "label_stream", *TRUTH_KINEMATIC_COLUMNS, "phase")

OBS_META_COLUMNS = (
    "episode_id", "seed", "step", "acquisition_time_s", "receipt_time_s", "obs_valid",
    "controller_input_step", "stale_age_s", "obs_source", "observation_version",
)
OBS_COLUMNS = (*OBS_META_COLUMNS, *OBS_FIELD_NAMES)

COMMANDED_COLUMNS = (
    "commanded_force_x_normalized", "commanded_force_y_normalized", "commanded_force_z_normalized",
    "commanded_torque_x_normalized", "commanded_torque_y_normalized", "commanded_torque_z_normalized",
)
APPLIED_COLUMNS = (
    "applied_force_x_normalized", "applied_force_y_normalized", "applied_force_z_normalized",
    "applied_torque_x_normalized", "applied_torque_y_normalized", "applied_torque_z_normalized",
)
WRENCH_COLUMNS = (
    "applied_force_x_n", "applied_force_y_n", "applied_force_z_n",
    "applied_torque_x_nm", "applied_torque_y_nm", "applied_torque_z_nm",
)
COMMAND_COLUMNS = (
    "episode_id", "seed", "step", "command_time_s", "controller_input_step",
    *COMMANDED_COLUMNS, "applied_from_command_step", *APPLIED_COLUMNS, *WRENCH_COLUMNS,
    "applies_from_s", "applies_until_s", "next_state_step", "actuation_latency_steps",
)

EVENT_COLUMNS = ("episode_id", "seed", "event_id", "step", "event_time_s", "event_type", "detail")
EVENT_TYPES = (
    "episode_start", "episode_end", "phase_change", "nbv_goal_reached",
    "keepout_violation", "corridor_violation", "velocity_violation", "angular_velocity_violation",
    "outside_range", "abort_trigger", "abort_completed", "return_trigger", "return_completed",
    "fault_onset", "fault_cleared",
)
FAULT_EVENT_TYPES = ("fault_onset", "fault_cleared")

FIXTURE_FILES = ("episode.json", "truth_state.csv", "observations.csv", "commands.csv", "events.csv")
NOMINAL_DIR = "nominal"
FAULT_DIR = "fault_observation_dropout"
TOOL_RELATIVE = "tools/u2_handoff.py"
CONTRACT_RELATIVE = "contract/u2_fixture_contract.json"

DEFAULT_SEED = 20260904          # launcher default seed (launchers/run_autonomous.py)
DEFAULT_MAX_STEPS = 400          # 40 s at dt 0.1 s; seed 20260904 reaches hold at 266 and inspect at 315
DEFAULT_FAULT_ONSET_STEP = 340   # inside the inspect phase for the default seed
DEFAULT_FAULT_DURATION_STEPS = 20

TIME_TOLERANCE_S = 1e-9
OBS_CONSISTENCY_TOLERANCE = 1e-6
QUATERNION_TOLERANCE = 1e-4


# ========================================================================================================
# SMALL SHARED HELPERS (standard library only)
# ========================================================================================================
def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fmt(value: float) -> str:
    """Format numbers for CSV with enough digits for the validator's tolerances."""
    return format(float(value), ".10g")


def _fmt_time(value: float) -> str:
    return format(float(value), ".6f")


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    """Write rows with an exact header; unknown keys are an error so columns never drift silently."""
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def write_json(path: Path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=False) + "\n", encoding="utf-8")


def build_contract() -> dict:
    """Describe every fixture file, column, unit, frame and timing rule in machine-readable form."""
    scale = {
        "obs_position_*_norm": "position_m / max_range_m",
        "obs_quaternion_*": "body-to-world quaternion, xyzw, unit norm",
        "obs_linear_velocity_*_norm": "linear_velocity_mps / velocity_limit_mps",
        "obs_angular_velocity_*_norm": "angular_velocity_radps / angular_velocity_limit_radps",
        "obs_standoff_error_norm": "(|position_m| - standoff_m) / standoff_m",
        "obs_coverage_fraction": "fraction of coverage patches seen in the current cycle, 0..1",
        "obs_speed_norm": "|linear_velocity_mps| / velocity_limit_mps",
        "obs_range_norm": "|position_m| / max_range_m",
        "obs_abort_requested": "1.0 when an abort is active, else 0.0",
    }
    return {
        "contract_version": CONTRACT_VERSION,
        "status": "PROVISIONAL: defined by Group 3 in the absence of a Group 2 schema, validator, "
                  "measurement_register.yaml, observation_contract.json and a frozen U1 contract. "
                  "Supersede with the agreed contract; do not treat as Group 2 acceptance.",
        "vocabulary_reused_from": {
            "observation_version": EXPECTED_OBSERVATION_VERSION,
            "telemetry_schema": EXPECTED_TELEMETRY_SCHEMA,
            "capture_record_schema": EXPECTED_CAPTURE_SCHEMA,
            "image_storage_schema": EXPECTED_STORAGE_SCHEMA,
        },
        "frames_and_units": {
            "coordinate_frame": COORDINATE_FRAME,
            "frame_definition": "task origin at the target centre, world-aligned axes; positions relative to it",
            "units": UNITS,
            "quaternion_order": QUATERNION_ORDER,
            "quaternion_meaning": "body-to-world rotation of the Inspector; camera boresight is body -X",
            "angular_velocity_axes": "world axes (same as linear velocity)",
            "action_frame": "world-frame force XYZ then torque XYZ, normalized to [-1, 1] of per-axis limits",
            "declared_conflicts_to_resolve": [
                "digital_twin/interface/coordinate_frames.md: keep-out 8 m, standoff 15 m, corridor axis +Z; "
                "task core FreeFlyerConfig: keep-out 20 m, standoff 25 m, approach axis +X",
                "benchmark/interface/synthetic_schema_v0.json uses quat_wxyz; Group 3 contract uses xyzw",
                "interface/group2/README.md documents 17 flight_data.csv columns; group2_storage.CSV_COLUMNS has 19 "
                "(episode_id and phase appended)",
            ],
        },
        "timing": {
            "dt_s": "constant control step; t_sim_s = step * dt_s",
            "state_index": "truth_state row k is the state s_k at t_k; row 0 is the reset state",
            "observation_index": "observations row k is what the controller received before acting at t_k; "
                                 "acquisition_time_s = t_k (snapshot of s_k); receipt_time_s >= acquisition_time_s",
            "observation_latency": "no sensor latency is modelled: receipt_time_s == acquisition_time_s when valid",
            "command_index": "commands row k: commanded_* is the controller output at t_k from the observation it "
                             "actually used (controller_input_step); applied_* is the wrench in force during "
                             "[applies_from_s, applies_until_s) = [t_k, t_k+dt); next_state_step = k + 1",
            "actuation_latency": "actuation_latency_steps = 1: applied_* at step k equals commanded_* at step k-1; "
                                 "applied_* at step 0 is zero",
            "causality": "controller_input_step <= step; no row references a future timestamp",
        },
        "files": {
            "episode.json": "identity, resolved configuration, fixture kind, fault reference",
            "truth_state.csv": {"stream": "restricted_truth", "columns": list(TRUTH_COLUMNS),
                                "note": "answer-key state; never an input to a learned model"},
            "observations.csv": {"stream": "permitted", "columns": list(OBS_COLUMNS), "scaling": scale,
                                 "invalid_rows": "obs_valid=0: receipt_time_s and all obs_* fields are blank; "
                                                 "controller_input_step points at the last valid row (zero-order hold)"},
            "commands.csv": {"columns": list(COMMAND_COLUMNS)},
            "events.csv": {"columns": list(EVENT_COLUMNS), "event_types": list(EVENT_TYPES),
                           "event_time": "event_time_s = step * dt_s where step is the evaluated state index"},
            "fault.json": "present only in a fault fixture; onset, duration, channel, injection, expected response",
        },
        "forbidden": [
            "observations.csv must not contain any truth_state kinematic column",
            "blank measurements in a fault window must not be filled from truth or interpolated",
        ],
    }


# ========================================================================================================
# GENERATION (needs repository, NumPy and Torch)
# ========================================================================================================
class StandInRigidBody:
    """Semi-implicit Euler rigid body with world-frame wrench; a stand-in for PhysX, not a replacement."""

    def __init__(self, cfg, substeps: int = 10):
        self.cfg = cfg
        self.substeps = int(substeps)

    def advance(self, state, force_n, torque_nm):
        import torch
        from autonomous.environment.definitions import TargetRelativeState

        h = self.cfg.dt_s / self.substeps
        p, q = state.position_m.clone(), state.quaternion_xyzw.clone()
        v, w = state.linear_velocity_mps.clone(), state.angular_velocity_radps.clone()
        for _ in range(self.substeps):
            v = v + (force_n / self.cfg.mass_kg) * h
            p = p + v * h
            w = w + (torque_nm / self.cfg.inertia_kgm2) * h
            q = _integrate_quaternion_world(q, w, h)
        q = q / torch.linalg.norm(q, dim=1, keepdim=True)
        return TargetRelativeState(p, q, v, w)


def _integrate_quaternion_world(q, omega_world, h):
    """q_new = exp(omega_world * h) (x) q for body-to-world XYZW quaternions and world-axis angular velocity."""
    import torch

    angle = torch.linalg.norm(omega_world, dim=1, keepdim=True) * h
    axis = omega_world / torch.linalg.norm(omega_world, dim=1, keepdim=True).clamp_min(1e-12)
    half = angle / 2.0
    dq = torch.cat((axis * torch.sin(half), torch.cos(half)), dim=1)
    av, aw = dq[:, :3], dq[:, 3:4]
    bv, bw = q[:, :3], q[:, 3:4]
    vector = aw * bv + bw * av + torch.linalg.cross(av, bv, dim=1)
    scalar = aw * bw - (av * bv).sum(dim=1, keepdim=True)
    return torch.cat((vector, scalar), dim=1)


def simulate(*, seed: int, max_steps: int, fault: dict | None) -> dict:
    """Run the task core and scripted controller on the stand-in integrator; return rows for all four streams."""
    import torch
    from dataclasses import asdict

    from autonomous.environment import definitions
    from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
    from autonomous.environment.inspection_environment import InspectionEnvironment
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.evaluation import recorder as recorder_module
    from autonomous.evaluation.recorder import build_telemetry_row

    if definitions.OBSERVATION_VERSION != EXPECTED_OBSERVATION_VERSION:
        raise RuntimeError(f"core OBSERVATION_VERSION changed: {definitions.OBSERVATION_VERSION}")
    if definitions.OBSERVATION_SIZE != len(OBS_FIELD_NAMES):
        raise RuntimeError("core OBSERVATION_SIZE no longer matches OBS_FIELD_NAMES")
    if recorder_module.TELEMETRY_SCHEMA_VERSION != EXPECTED_TELEMETRY_SCHEMA:
        raise RuntimeError(f"telemetry schema changed: {recorder_module.TELEMETRY_SCHEMA_VERSION}")

    cfg = FreeFlyerConfig()
    policy_cfg = ScriptedControllerConfig()
    dt = cfg.dt_s
    torch.manual_seed(int(seed))
    core = InspectionEnvironment(cfg, num_envs=1, device="cpu")
    controller = ScriptedFlightController(cfg, policy_cfg)
    state = core.reset(seed=int(seed))
    core.set_abort_trigger_step(-1)
    controller.reset()
    body = StandInRigidBody(cfg, substeps=10)
    episode_id = 1

    onset = cleared = None
    if fault is not None:
        onset = int(fault["onset_step"])
        cleared = onset + int(fault["duration_steps"])
        if onset < 1 or cleared > max_steps:
            raise ValueError("fault window must lie inside [1, max_steps]")

    def kinematics(row_state):
        return [float(x) for x in row_state.position_m[0]] + [float(x) for x in row_state.quaternion_xyzw[0]] \
            + [float(x) for x in row_state.linear_velocity_mps[0]] \
            + [float(x) for x in row_state.angular_velocity_radps[0]]

    def truth_row(step, row_state, phase):
        values = kinematics(row_state)
        row = {"episode_id": episode_id, "seed": seed, "step": step, "t_sim_s": _fmt_time(step * dt),
               "label_stream": "restricted", "phase": phase}
        row.update({name: _fmt(value) for name, value in zip(TRUTH_KINEMATIC_COLUMNS, values, strict=True)})
        return row

    truth_rows, obs_rows, cmd_rows, events = [], [], [], []
    event_counter = [0]

    def add_event(step, event_type, detail=""):
        event_counter[0] += 1
        events.append({"episode_id": episode_id, "seed": seed, "event_id": event_counter[0], "step": step,
                       "event_time_s": _fmt_time(step * dt), "event_type": event_type, "detail": detail})

    vector_columns = dict(recorder_module.VECTOR_TELEMETRY_COLUMNS)
    phase0 = core.flight_state()["phase"]
    truth_rows.append(truth_row(0, state, phase0))
    add_event(0, "episode_start", f"seed={seed};fixture_kind={FIXTURE_KIND}")
    previous_phase = phase0
    held_inputs, last_valid_step = None, None
    last_row, last_step = None, 0

    for k in range(int(max_steps)):
        observation = core.build_policy_observation(state)
        in_fault = onset is not None and onset <= k < cleared
        if not in_fault:
            held_inputs = core.get_controller_inputs(observation, state)
            last_valid_step = k
            valid = 1
        else:
            if held_inputs is None:
                raise RuntimeError("fault cannot start before the first valid observation")
            valid = 0
        if k == onset:
            add_event(k, "fault_onset", f"fault_id={fault['fault_id']};channel={fault['affected_channel']}")

        action = controller.act(**held_inputs)
        force_n, torque_nm = core.prepare_action(action)
        state = body.advance(state, force_n, torque_nm)
        reward, terminated, time_out = core.step(state, torch.tensor([k + 1]), step_id=k)
        row = build_telemetry_row(core.get_last_telemetry(), backend=FIXTURE_KIND)

        obs_row = {"episode_id": episode_id, "seed": seed, "step": k, "acquisition_time_s": _fmt_time(k * dt),
                   "receipt_time_s": _fmt_time(k * dt) if valid else "", "obs_valid": valid,
                   "controller_input_step": last_valid_step,
                   "stale_age_s": _fmt_time((k - last_valid_step) * dt),
                   "obs_source": "truth_state_observation", "observation_version": definitions.OBSERVATION_VERSION}
        if valid:
            obs_row.update({name: _fmt(v) for name, v in zip(OBS_FIELD_NAMES, observation[0].tolist(), strict=True)})
        obs_rows.append(obs_row)

        commanded = [row[c] for c in vector_columns["commanded_action"]]
        applied = [row[c] for c in vector_columns["applied_action"]]
        wrench = [float(x) for x in force_n[0]] + [float(x) for x in torque_nm[0]]
        cmd_row = {"episode_id": episode_id, "seed": seed, "step": k, "command_time_s": _fmt_time(k * dt),
                   "controller_input_step": last_valid_step,
                   "applied_from_command_step": k - cfg.latency_steps if k - cfg.latency_steps >= 0 else "",
                   "applies_from_s": _fmt_time(k * dt), "applies_until_s": _fmt_time((k + 1) * dt),
                   "next_state_step": k + 1, "actuation_latency_steps": cfg.latency_steps}
        cmd_row.update({name: _fmt(v) for name, v in zip(COMMANDED_COLUMNS, commanded, strict=True)})
        cmd_row.update({name: _fmt(v) for name, v in zip(APPLIED_COLUMNS, applied, strict=True)})
        cmd_row.update({name: _fmt(v) for name, v in zip(WRENCH_COLUMNS, wrench, strict=True)})
        cmd_rows.append(cmd_row)

        step = k + 1
        truth_rows.append(truth_row(step, state, row["phase"]))
        if row["phase"] != previous_phase:
            add_event(step, "phase_change", f"{previous_phase}->{row['phase']}")
            previous_phase = row["phase"]
        if row["nbv_goal_reached_event"]:
            add_event(step, "nbv_goal_reached", f"goal_index={int(row['navigation_goal_index'])}")
        for flag in ("keepout_violation", "corridor_violation", "velocity_violation",
                     "angular_velocity_violation", "outside_range"):
            if row[flag]:
                add_event(step, flag, "")
        if row["abort_trigger_event"]:
            add_event(step, "abort_trigger", "")
        if row.get("abort_completed_event"):
            add_event(step, "abort_completed", "")
        if row.get("return_trigger_event"):
            add_event(step, "return_trigger", "")
        if row.get("return_completed_event"):
            add_event(step, "return_completed", "")
        if cleared is not None and step == cleared:
            add_event(step, "fault_cleared", f"fault_id={fault['fault_id']}")
        last_row, last_step = row, step
        if bool(terminated[0]) or bool(time_out[0]):
            break

    natural_end = bool(last_row["termination_reason"])
    add_event(last_step, "episode_end",
              last_row["termination_reason"] if natural_end else "truncated_at_max_steps")

    resolved = {"mission": asdict(cfg), "scripted_controller": asdict(policy_cfg),
                "integrator": {"kind": FIXTURE_KIND, "method": "semi-implicit Euler, world-frame wrench held "
                               "constant over the control step", "substeps_per_control_step": body.substeps,
                               "substep_dt_s": dt / body.substeps}}
    return {"episode_id": episode_id, "seed": int(seed), "dt_s": dt, "steps": last_step,
            "natural_termination": last_row["termination_reason"] if natural_end else "",
            "final_phase": last_row["phase"], "resolved_config": resolved,
            "truth": truth_rows, "observations": obs_rows, "commands": cmd_rows, "events": events,
            "torch_version": torch.__version__}


def _git_revision(repo_root: Path) -> dict:
    """Best-effort source revision; the caller may override on a tree without .git."""
    info = {}
    try:
        base = ["git", "-c", "filter.lfs.required=false", "-c", "filter.lfs.process=",
                "-c", "filter.lfs.smudge=", "-c", "filter.lfs.clean=", "-C", str(repo_root)]
        info["commit"] = subprocess.run(base + ["rev-parse", "HEAD"], capture_output=True, text=True,
                                        timeout=20, check=True).stdout.strip()
        info["branch"] = subprocess.run(base + ["rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                                        text=True, timeout=20, check=True).stdout.strip()
        status = subprocess.run(base + ["status", "--porcelain"], capture_output=True, text=True,
                                timeout=60, check=True).stdout
        info["working_tree"] = "clean" if not status.strip() else "has local changes"
    except Exception as exc:  # noqa: BLE001 - provenance is best effort
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def generate(out_dir: Path, *, seed: int, max_steps: int, fault_onset_step: int, fault_duration_steps: int,
             source_revision: str = "", source_branch: str = "", source_note: str = "",
             destination: str = "") -> Path:
    """Write a complete versioned package: contract, nominal fixture, fault fixture, tool copy and manifest."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite a non-empty package directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    package_root = Path(__file__).resolve().parents[2]      # .../jwst_code
    repo_root = package_root.parents[1]                      # .../jwst_inspect-autonomous

    fault = {
        "fault_id": "obs_dropout_01", "fault_type": "observation_dropout",
        "affected_channel": "policy_observation", "onset_step": int(fault_onset_step),
        "duration_steps": int(fault_duration_steps),
    }
    nominal = simulate(seed=seed, max_steps=max_steps, fault=None)
    faulted = simulate(seed=seed, max_steps=max_steps, fault=fault)

    write_json(out_dir / CONTRACT_RELATIVE, build_contract())
    (out_dir / "tools").mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__), out_dir / TOOL_RELATIVE)

    def write_fixture(name: str, result: dict, fault_record: dict | None):
        folder = out_dir / name
        folder.mkdir()
        identity = {
            "fixture_id": f"u2-{name}-s{result['seed']}", "fixture_kind": FIXTURE_KIND,
            "is_measured_simulator_output": False,
            "generator": "interface/group2/u2_handoff.py generate (task core + scripted controller + "
                         "stand-in integrator; no PhysX, no Isaac scene, no images, no sensor model)",
            "contract_version": CONTRACT_VERSION, "observation_version": EXPECTED_OBSERVATION_VERSION,
            "episode_id": result["episode_id"], "seed": result["seed"], "dt_s": result["dt_s"],
            "steps": result["steps"], "final_phase": result["final_phase"],
            "natural_termination": result["natural_termination"] or None,
            "truncated_at_max_steps": not result["natural_termination"],
            "coordinate_frame": COORDINATE_FRAME, "units": UNITS, "quaternion_order": QUATERNION_ORDER,
            "label_streams": {"truth_state.csv": "restricted", "observations.csv": "permitted",
                              "commands.csv": "permitted", "events.csv": "permitted"},
            "fault": fault_record["fault_id"] if fault_record else None,
            "resolved_config": result["resolved_config"],
        }
        write_json(folder / "episode.json", identity)
        write_csv(folder / "truth_state.csv", TRUTH_COLUMNS, result["truth"])
        write_csv(folder / "observations.csv", OBS_COLUMNS, result["observations"])
        write_csv(folder / "commands.csv", COMMAND_COLUMNS, result["commands"])
        write_csv(folder / "events.csv", EVENT_COLUMNS, result["events"])
        if fault_record:
            write_json(folder / "fault.json", fault_record)

    dt = nominal["dt_s"]
    fault_record = dict(fault, **{
        "onset_time_s": fault["onset_step"] * dt, "duration_s": fault["duration_steps"] * dt,
        "cleared_step": fault["onset_step"] + fault["duration_steps"],
        "cleared_time_s": (fault["onset_step"] + fault["duration_steps"]) * dt,
        "injection": "for steps onset <= k < cleared: observations.csv has obs_valid=0, receipt_time_s blank "
                     "and every obs_* field blank (dropped packets). Truth physics and the task core continue.",
        "controller_response": "zero-order hold: the controller keeps acting on the last valid controller input "
                               "(controller_input_step = onset-1 throughout the window; stale_age_s grows).",
        "expected_consumer_response": [
            "apply obs_valid as a missing-data mask; never read obs_* from invalid rows",
            "do not fill the window from truth_state.csv or by interpolating neighbouring rows",
            "past-only windows: a window ending at step k may use observations with receipt_time_s <= t_k",
            "fault_onset / fault_cleared in events.csv are the scoring truth for onset and observable duration",
            "the nominal fixture with the same seed is the matched healthy control up to the onset step",
        ],
        "ground_truth_events": ["fault_onset", "fault_cleared"],
        "synthetic": True,
        "note": "injected at the observation stream only; not a PhysX, scene or sensor-model fault",
    })
    write_fixture(NOMINAL_DIR, nominal, None)
    write_fixture(FAULT_DIR, faulted, fault_record)

    revision = _git_revision(repo_root)
    if source_revision:
        revision = {"commit": source_revision, "branch": source_branch or "main",
                    "working_tree": source_note or ("supplied by --source-revision; "
                                                    + revision.get("working_tree", "unknown"))}
    core_files = {
        "autonomous/environment/definitions.py", "autonomous/environment/inspection_environment.py",
        "autonomous/environment/task_rules.py", "autonomous/environment/flight_math.py",
        "autonomous/environment/nbv_planner.py", "autonomous/controllers/scripted_controller.py",
        "autonomous/evaluation/recorder.py", "interface/group2/group2_storage.py",
        "interface/group2/group2_capture.py", "interface/group2/group2_adapter.py",
    }
    fixture_hashes = {}
    for folder in (NOMINAL_DIR, FAULT_DIR):
        for file in (*FIXTURE_FILES, "fault.json"):
            path = out_dir / folder / file
            if path.exists():
                fixture_hashes[f"{folder}/{file}"] = sha256_file(path)

    manifest = {
        "package_schema": PACKAGE_SCHEMA, "package_version": PACKAGE_VERSION,
        "handoff": "U2 (CP v3 unblocker gate 2): schema-valid trajectory, command, event and one temporal-fault fixture",
        "recipient": "Group 2", "due": "2026-10-02", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PROVISIONAL; Group 3 validator only; Group 2 receiving test and acceptance receipt not issued",
        "source_revision": revision,
        "source_files_sha256": {name: sha256_file(package_root / name) for name in sorted(core_files)},
        "generator_tool": {"path": "interface/group2/u2_handoff.py", "copy": TOOL_RELATIVE,
                           "sha256": sha256_file(Path(__file__))},
        "contract": {"version": CONTRACT_VERSION, "path": CONTRACT_RELATIVE,
                     "sha256": sha256_file(out_dir / CONTRACT_RELATIVE)},
        "external_contracts": {
            "group2_schema": "MISSING at source revision (benchmark/interface/synthetic_schema_v0.json is an older "
                             "rendered-frame description, not the U2 contract)",
            "group2_validator": "MISSING at source revision",
            "measurement_register.yaml": "MISSING at source revision (G2-16 deliverable)",
            "observation_contract.json": "MISSING at source revision (G2-16 deliverable)",
            "u1_frozen_contract": "MISSING at source revision (no file under autonomous/interface or jwst_code)",
            "c_scripted_gate_evidence": "MISSING at source revision (gate.json lives under an ignored output root)",
        },
        "generation": {
            "seed": seed, "episode_id": 1, "dt_s": dt, "max_steps": max_steps,
            "fixture_kind": FIXTURE_KIND, "measured_simulator_output": False,
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": nominal["torch_version"],
            "determinism": "torch.manual_seed(seed) before reset; CPU only; identical hashes expected for the same "
                           "Torch version, not guaranteed across Torch versions",
            "command": f"python -m interface.group2.u2_handoff generate --out <dir> --seed {seed} "
                       f"--max-steps {max_steps} --fault-onset-step {fault_onset_step} "
                       f"--fault-duration-steps {fault_duration_steps}",
        },
        "frames_and_units": {"coordinate_frame": COORDINATE_FRAME, "units": UNITS,
                             "quaternion_order": QUATERNION_ORDER},
        "fixtures": {
            NOMINAL_DIR: {"steps": nominal["steps"], "final_phase": nominal["final_phase"]},
            FAULT_DIR: {"steps": faulted["steps"], "final_phase": faulted["final_phase"],
                        "fault_id": fault["fault_id"], "onset_step": fault["onset_step"],
                        "duration_steps": fault["duration_steps"]},
        },
        "file_sha256": fixture_hashes,
        "limitations": [
            "synthetic: stand-in integrator, not PhysX; no scene, images, camera calibration or sensor model",
            "observations are truth-derived state observations (OBSERVATION_VERSION), scaled per the contract; "
            "there is no physical measurement model, so 'permitted' is a privilege label, not a sensor claim",
            "the provisional contract has not been reviewed by Group 2; column names may change on agreement",
            "the fault is an observation dropout with a zero-order-hold controller; no other fault classes",
            "episode is truncated at max_steps; the full 2400-step episode and the 100-episode gate are not included",
        ],
        "publication_destination": destination or "TBD: needs Group 3 team approval (candidates: merge request "
                                                  "to main under autonomous/interface/, or the shared workstation "
                                                  "release path agreed with Group 2)",
        "acceptance": {"group3_validator": "run `python tools/u2_handoff.py validate <package>`",
                       "group2_receiving_test": "not run", "acceptance_receipt": "not issued"},
    }
    write_json(out_dir / "manifest.json", manifest)
    (out_dir / "README.md").write_text(_readme_text(manifest), encoding="utf-8")
    return out_dir


def _readme_text(manifest: dict) -> str:
    return f"""# Group 3 -> Group 2 U2 handoff package ({manifest['package_version']})

**Status: PROVISIONAL.** Generated from `{manifest['source_revision'].get('commit', 'unknown')}`
(`{manifest['source_revision'].get('branch', '?')}`). This package passes Group 3's own validator only.
Group 2's receiving test and acceptance receipt are separate and have not been issued.

## What is inside

- `contract/u2_fixture_contract.json` - the provisional column, unit, frame and timing definitions.
- `nominal/` - deterministic scripted inspection trajectory (seed {manifest['generation']['seed']},
  {manifest['fixtures']['nominal']['steps']} steps at dt {manifest['generation']['dt_s']} s).
- `fault_observation_dropout/` - the same seed with one temporal fault; see its `fault.json`.
- `tools/u2_handoff.py` - validator and consumer example (standard library only).
- `manifest.json` - revision, hashes, resolved configuration, limitations, destination and acceptance state.

Each fixture has four streams: `truth_state.csv` (**restricted** answer-key state), `observations.csv`
(permitted stream the controller actually consumed, with acquisition and receipt times and validity),
`commands.csv` (commanded vs applied action, the applied interval and the next-state index) and `events.csv`.

## Synthetic, not measured

Rows come from the real task core and scripted controller driven by a stand-in rigid-body integrator.
There is no PhysX, no Isaac scene, no rendered image and no sensor model. Treat it as a schema and timing
fixture, not as flight evidence.

## Validate and consume

```bash
python tools/u2_handoff.py validate .
python tools/u2_handoff.py consume fault_observation_dropout --window 10
```

## Missing upstream contracts

{chr(10).join(f'- `{k}`: {v}' for k, v in manifest['external_contracts'].items())}

## Publication destination

{manifest['publication_destination']}
"""


# ========================================================================================================
# VALIDATION (standard library only)
# ========================================================================================================
class Report:
    """Collect (check_id, status, message) triples; status is PASS, FAIL or SKIP."""

    def __init__(self):
        self.entries: list[tuple[str, str, str]] = []

    def add(self, check: str, ok: bool, message: str = "") -> None:
        self.entries.append((check, "PASS" if ok else "FAIL", message))

    def skip(self, check: str, message: str) -> None:
        self.entries.append((check, "SKIP", message))

    @property
    def failed(self) -> list[tuple[str, str, str]]:
        return [entry for entry in self.entries if entry[1] == "FAIL"]

    def text(self) -> str:
        width = max(len(check) for check, _, _ in self.entries) if self.entries else 10
        lines = [f"{status:<4} {check:<{width}}  {message}" for check, status, message in self.entries]
        counts = {status: sum(1 for _, s, _ in self.entries if s == status) for status in ("PASS", "FAIL", "SKIP")}
        lines.append(f"PASS={counts['PASS']} FAIL={counts['FAIL']} SKIP={counts['SKIP']}")
        return "\n".join(lines)


def _is_int(text: str) -> bool:
    try:
        int(text)
    except (TypeError, ValueError):
        return False
    return True


def _is_finite_float(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except (TypeError, ValueError):
        return False


def _check_columns(report: Report, name: str, header: list[str], expected: tuple[str, ...]) -> bool:
    ok = header == list(expected)
    report.add(f"{name}.header", ok, "exact column order" if ok else f"got {header}")
    return ok


def validate_fixture(folder: Path, report: Report, *, prefix: str, package_dt: float | None = None) -> None:
    """Run every structural, cross-file, unit/frame, causality and fault check on one fixture directory."""
    folder = Path(folder)
    missing = [file for file in FIXTURE_FILES if not (folder / file).is_file()]
    report.add(f"{prefix}.files_present", not missing, f"missing {missing}" if missing else "")
    if missing:
        return
    episode = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
    for key, expected in (("contract_version", CONTRACT_VERSION), ("coordinate_frame", COORDINATE_FRAME),
                          ("units", UNITS), ("quaternion_order", QUATERNION_ORDER),
                          ("observation_version", EXPECTED_OBSERVATION_VERSION)):
        report.add(f"{prefix}.episode.{key}", episode.get(key) == expected, f"{episode.get(key)!r}")
    report.add(f"{prefix}.episode.synthetic_declared", episode.get("is_measured_simulator_output") is False
               and episode.get("fixture_kind") == FIXTURE_KIND, "fixture declares synthetic origin")
    dt = episode.get("dt_s")
    report.add(f"{prefix}.episode.dt", isinstance(dt, (int, float)) and dt > 0, f"dt_s={dt}")
    if package_dt is not None:
        report.add(f"{prefix}.episode.dt_matches_manifest", dt == package_dt, "")
    if not isinstance(dt, (int, float)) or dt <= 0:
        return
    episode_id, seed = episode.get("episode_id"), episode.get("seed")

    truth_header, truth = read_csv(folder / "truth_state.csv")
    obs_header, obs = read_csv(folder / "observations.csv")
    cmd_header, cmds = read_csv(folder / "commands.csv")
    evt_header, events = read_csv(folder / "events.csv")
    # ---- forbidden exposure by header (reported even when the header is otherwise wrong) ---------------
    leaked = sorted(set(obs_header) & set(TRUTH_KINEMATIC_COLUMNS))
    report.add(f"{prefix}.observations.no_truth_columns", not leaked, f"leaked {leaked}" if leaked else "")
    ok = all((
        _check_columns(report, f"{prefix}.truth_state", truth_header, TRUTH_COLUMNS),
        _check_columns(report, f"{prefix}.observations", obs_header, OBS_COLUMNS),
        _check_columns(report, f"{prefix}.commands", cmd_header, COMMAND_COLUMNS),
        _check_columns(report, f"{prefix}.events", evt_header, EVENT_COLUMNS),
    ))
    if not ok:
        return

    # ---- cross-file identity ------------------------------------------------------------------------
    def identity_ok(rows):
        return all(_is_int(r["episode_id"]) and _is_int(r["seed"]) and int(r["episode_id"]) == episode_id
                   and int(r["seed"]) == seed for r in rows)
    report.add(f"{prefix}.cross_file.identity", all(identity_ok(rows) for rows in (truth, obs, cmds, events)),
               f"episode_id={episode_id} seed={seed} in every row of every file")

    # ---- truth stream --------------------------------------------------------------------------------
    n = len(truth) - 1
    steps_ok = all(_is_int(r["step"]) for r in truth) and [int(r["step"]) for r in truth] == list(range(n + 1))
    report.add(f"{prefix}.truth_state.contiguous_steps", steps_ok, f"rows 0..{n}")
    report.add(f"{prefix}.truth_state.restricted_label", all(r["label_stream"] == "restricted" for r in truth), "")
    finite = all(all(_is_finite_float(r[c]) for c in TRUTH_KINEMATIC_COLUMNS) for r in truth)
    report.add(f"{prefix}.truth_state.finite_kinematics", finite, "")
    if not (steps_ok and finite):
        return
    time_ok = all(abs(float(r["t_sim_s"]) - int(r["step"]) * dt) <= TIME_TOLERANCE_S for r in truth)
    report.add(f"{prefix}.truth_state.time_is_step_times_dt", time_ok, "")
    qnorm_ok = all(abs(math.sqrt(sum(float(r[c]) ** 2 for c in TRUTH_KINEMATIC_COLUMNS[3:7])) - 1.0)
                   <= QUATERNION_TOLERANCE for r in truth)
    report.add(f"{prefix}.truth_state.unit_quaternion_xyzw", qnorm_ok, "")
    truth_by_step = {int(r["step"]): r for r in truth}

    # ---- observations stream -----------------------------------------------------------------------
    obs_steps_ok = all(_is_int(r["step"]) for r in obs) and [int(r["step"]) for r in obs] == list(range(n))
    report.add(f"{prefix}.observations.contiguous_steps", obs_steps_ok, f"rows 0..{n - 1}")
    if not obs_steps_ok:
        return
    report.add(f"{prefix}.observations.version", all(r["observation_version"] == EXPECTED_OBSERVATION_VERSION
                                                      for r in obs), "")
    valid_flags_ok = all(r["obs_valid"] in ("0", "1") for r in obs)
    report.add(f"{prefix}.observations.valid_flag", valid_flags_ok, "obs_valid in {0,1}")
    if not valid_flags_ok:
        return
    acq_ok = all(abs(float(r["acquisition_time_s"]) - int(r["step"]) * dt) <= TIME_TOLERANCE_S for r in obs)
    report.add(f"{prefix}.observations.acquisition_time", acq_ok, "acquisition_time_s == step*dt")
    valid_rows = [r for r in obs if r["obs_valid"] == "1"]
    invalid_rows = [r for r in obs if r["obs_valid"] == "0"]
    receipt_ok = all(_is_finite_float(r["receipt_time_s"]) and float(r["receipt_time_s"])
                     >= float(r["acquisition_time_s"]) - TIME_TOLERANCE_S for r in valid_rows)
    report.add(f"{prefix}.observations.receipt_after_acquisition", receipt_ok, "valid rows")
    fields_ok = all(all(_is_finite_float(r[c]) for c in OBS_FIELD_NAMES) for r in valid_rows)
    report.add(f"{prefix}.observations.valid_rows_complete", fields_ok, "")
    blank_ok = all(r["receipt_time_s"] == "" and all(r[c] == "" for c in OBS_FIELD_NAMES) for r in invalid_rows)
    report.add(f"{prefix}.observations.invalid_rows_blank", blank_ok,
               f"{len(invalid_rows)} invalid rows carry no measurement (not filled from truth)")
    zoh_ok = all(_is_int(r["controller_input_step"]) and int(r["controller_input_step"]) <= int(r["step"])
                 and (r["obs_valid"] == "0" or int(r["controller_input_step"]) == int(r["step"])) for r in obs)
    report.add(f"{prefix}.observations.controller_input_causal", zoh_ok,
               "controller_input_step <= step; equals step when valid")
    stale_ok = all(abs(float(r["stale_age_s"]) - (int(r["step"]) - int(r["controller_input_step"])) * dt)
                   <= TIME_TOLERANCE_S for r in obs if _is_int(r["controller_input_step"]))
    report.add(f"{prefix}.observations.stale_age", stale_ok, "")

    # ---- permitted/restricted consistency for valid rows (scaling, not exposure) ---------------------
    cfg = episode.get("resolved_config", {}).get("mission", {})
    needed = ("max_range_m", "velocity_limit_mps", "angular_velocity_limit_radps", "standoff_m")
    if fields_ok and all(isinstance(cfg.get(k), (int, float)) for k in needed):
        worst = 0.0
        for r in valid_rows:
            t = truth_by_step[int(r["step"])]
            p = [float(t[c]) for c in TRUTH_KINEMATIC_COLUMNS[0:3]]
            v = [float(t[c]) for c in TRUTH_KINEMATIC_COLUMNS[7:10]]
            w = [float(t[c]) for c in TRUTH_KINEMATIC_COLUMNS[10:13]]
            q = [float(t[c]) for c in TRUTH_KINEMATIC_COLUMNS[3:7]]
            rng = math.sqrt(sum(x * x for x in p))
            expected = [x / cfg["max_range_m"] for x in p] + q + [x / cfg["velocity_limit_mps"] for x in v] \
                + [x / cfg["angular_velocity_limit_radps"] for x in w] \
                + [(rng - cfg["standoff_m"]) / cfg["standoff_m"]]
            got = [float(r[c]) for c in OBS_FIELD_NAMES[:14]]
            worst = max(worst, max(abs(a - b) for a, b in zip(expected, got, strict=True)))
            worst = max(worst, abs(float(r["obs_range_norm"]) - rng / cfg["max_range_m"]))
            speed = math.sqrt(sum(x * x for x in v)) / cfg["velocity_limit_mps"]
            worst = max(worst, abs(float(r["obs_speed_norm"]) - speed))
        report.add(f"{prefix}.observations.scaling_matches_truth", worst <= OBS_CONSISTENCY_TOLERANCE,
                   f"max |obs - scaled truth| = {worst:.2e}")
    else:
        report.skip(f"{prefix}.observations.scaling_matches_truth", "resolved mission config not available")

    # ---- commands stream -----------------------------------------------------------------------------
    cmd_steps_ok = all(_is_int(r["step"]) for r in cmds) and [int(r["step"]) for r in cmds] == list(range(n))
    report.add(f"{prefix}.commands.contiguous_steps", cmd_steps_ok, f"rows 0..{n - 1}")
    if not cmd_steps_ok:
        return
    numeric_ok = all(all(_is_finite_float(r[c]) for c in (*COMMANDED_COLUMNS, *APPLIED_COLUMNS, *WRENCH_COLUMNS))
                     for r in cmds)
    report.add(f"{prefix}.commands.finite_actions", numeric_ok, "")
    if not numeric_ok:
        return
    clipped = all(-1.0 <= float(r[c]) <= 1.0 for r in cmds for c in (*COMMANDED_COLUMNS, *APPLIED_COLUMNS))
    report.add(f"{prefix}.commands.normalized_range", clipped, "all normalized actions within [-1, 1]")
    next_ok = all(_is_int(r["next_state_step"]) and int(r["next_state_step"]) == int(r["step"]) + 1
                  and int(r["next_state_step"]) in truth_by_step for r in cmds)
    report.add(f"{prefix}.commands.next_state_index", next_ok, "next_state_step = step+1 and exists in truth")
    interval_ok = all(abs(float(r["command_time_s"]) - int(r["step"]) * dt) <= TIME_TOLERANCE_S
                      and abs(float(r["applies_from_s"]) - int(r["step"]) * dt) <= TIME_TOLERANCE_S
                      and abs(float(r["applies_until_s"]) - (int(r["step"]) + 1) * dt) <= TIME_TOLERANCE_S
                      for r in cmds)
    report.add(f"{prefix}.commands.applied_interval", interval_ok, "[t_k, t_k+dt)")
    obs_by_step = {int(r["step"]): r for r in obs}
    input_ok = all(_is_int(r["controller_input_step"]) and int(r["controller_input_step"]) <= int(r["step"])
                   and r["controller_input_step"] == obs_by_step[int(r["step"])]["controller_input_step"]
                   and float(obs_by_step[int(r["controller_input_step"])]["receipt_time_s"])
                   <= float(r["command_time_s"]) + TIME_TOLERANCE_S for r in cmds)
    report.add(f"{prefix}.commands.input_causal", input_ok,
               "command uses an observation received at or before command_time_s; matches observations.csv")
    latencies = {r["actuation_latency_steps"] for r in cmds}
    latency_ok = len(latencies) == 1 and _is_int(next(iter(latencies))) and int(next(iter(latencies))) >= 0
    report.add(f"{prefix}.commands.latency_declared", latency_ok, f"actuation_latency_steps={latencies}")
    if latency_ok:
        lat = int(next(iter(latencies)))
        by_step = {int(r["step"]): r for r in cmds}
        delay_ok = True
        for r in cmds:
            k = int(r["step"])
            if k - lat < 0:
                delay_ok &= all(float(r[c]) == 0.0 for c in APPLIED_COLUMNS) and r["applied_from_command_step"] == ""
            else:
                src = by_step[k - lat]
                delay_ok &= int(r["applied_from_command_step"]) == k - lat and all(
                    abs(float(r[a]) - float(src[c])) <= 1e-9 for a, c in zip(APPLIED_COLUMNS, COMMANDED_COLUMNS,
                                                                            strict=True))
        report.add(f"{prefix}.commands.applied_equals_delayed_command", delay_ok,
                   f"applied[k] == commanded[k-{lat}]; zero before the first command arrives")
    if all(isinstance(cfg.get(k), (int, float)) for k in ("max_thrust_n", "max_torque_nm")):
        wrench_ok = all(
            abs(float(r[w]) - float(r[a]) * (cfg["max_thrust_n"] if i < 3 else cfg["max_torque_nm"])) <= 1e-6
            for r in cmds for i, (w, a) in enumerate(zip(WRENCH_COLUMNS, APPLIED_COLUMNS, strict=True)))
        report.add(f"{prefix}.commands.wrench_matches_limits", wrench_ok, "applied_*_n = normalized * limit")
    else:
        report.skip(f"{prefix}.commands.wrench_matches_limits", "actuator limits not in resolved config")

    # ---- events stream -------------------------------------------------------------------------------
    types_ok = all(r["event_type"] in EVENT_TYPES for r in events)
    report.add(f"{prefix}.events.known_types", types_ok, "")
    ev_steps_ok = all(_is_int(r["step"]) and 0 <= int(r["step"]) <= n for r in events)
    report.add(f"{prefix}.events.steps_in_range", ev_steps_ok, "")
    ev_time_ok = ev_steps_ok and all(abs(float(r["event_time_s"]) - int(r["step"]) * dt) <= TIME_TOLERANCE_S
                                     for r in events)
    report.add(f"{prefix}.events.time_is_step_times_dt", ev_time_ok, "")
    ids = [int(r["event_id"]) for r in events if _is_int(r["event_id"])]
    report.add(f"{prefix}.events.ordered_ids", ids == list(range(1, len(events) + 1))
               and all(a <= b for a, b in zip([int(r["step"]) for r in events][:-1],
                                              [int(r["step"]) for r in events][1:], strict=True)), "")
    kinds = [r["event_type"] for r in events]
    report.add(f"{prefix}.events.start_and_end", kinds[:1] == ["episode_start"] and kinds[-1:] == ["episode_end"]
               and events and int(events[0]["step"]) == 0 and int(events[-1]["step"]) == n, "")
    phase_changes = [r for r in events if r["event_type"] == "phase_change"]
    phase_ok = all(r["detail"].split("->")[-1] == truth_by_step[int(r["step"])]["phase"]
                   and truth_by_step[int(r["step"]) - 1]["phase"] == r["detail"].split("->")[0]
                   for r in phase_changes if int(r["step"]) >= 1)
    report.add(f"{prefix}.events.phase_changes_match_truth", phase_ok, f"{len(phase_changes)} phase changes")

    # ---- fault semantics -----------------------------------------------------------------------------
    fault_path = folder / "fault.json"
    fault_events = [r for r in events if r["event_type"] in FAULT_EVENT_TYPES]
    if episode.get("fault") is None:
        report.add(f"{prefix}.fault.nominal_has_no_fault", not fault_path.exists() and not fault_events
                   and not invalid_rows, "no fault.json, no fault events, no invalid observations")
        return
    report.add(f"{prefix}.fault.file_present", fault_path.is_file(), "")
    if not fault_path.is_file():
        return
    fault = json.loads(fault_path.read_text(encoding="utf-8"))
    for key in ("fault_id", "fault_type", "affected_channel", "onset_step", "duration_steps", "cleared_step",
                "onset_time_s", "duration_s", "injection", "controller_response", "expected_consumer_response"):
        report.add(f"{prefix}.fault.has_{key}", key in fault, "")
    if not all(_is_int(str(fault.get(k, ""))) for k in ("onset_step", "duration_steps", "cleared_step")):
        return
    onset, duration, cleared = int(fault["onset_step"]), int(fault["duration_steps"]), int(fault["cleared_step"])
    report.add(f"{prefix}.fault.window_arithmetic", cleared == onset + duration and 1 <= onset < cleared <= n
               and abs(float(fault["onset_time_s"]) - onset * dt) <= TIME_TOLERANCE_S
               and abs(float(fault["duration_s"]) - duration * dt) <= TIME_TOLERANCE_S, "")
    window = set(range(onset, cleared))
    invalid_steps = {int(r["step"]) for r in invalid_rows}
    report.add(f"{prefix}.fault.invalid_rows_equal_window", invalid_steps == window,
               f"invalid steps {sorted(invalid_steps)[:3]}... vs window [{onset}, {cleared})")
    hold_ok = all(int(r["controller_input_step"]) == onset - 1 for r in invalid_rows)
    report.add(f"{prefix}.fault.zero_order_hold", hold_ok, "controller_input_step == onset-1 in window")
    onset_events = [int(r["step"]) for r in fault_events if r["event_type"] == "fault_onset"]
    clear_events = [int(r["step"]) for r in fault_events if r["event_type"] == "fault_cleared"]
    report.add(f"{prefix}.fault.events_match", onset_events == [onset] and clear_events == [cleared],
               f"onset at {onset_events}, cleared at {clear_events}")
    report.add(f"{prefix}.fault.episode_reference", episode.get("fault") == fault.get("fault_id"), "")
    report.add(f"{prefix}.fault.synthetic_declared", fault.get("synthetic") is True, "")


def validate_package(package_dir: Path) -> Report:
    """Validate manifest integrity, the contract copy and both fixtures."""
    report = Report()
    package_dir = Path(package_dir)
    manifest_path = package_dir / "manifest.json"
    report.add("package.manifest_present", manifest_path.is_file(), str(manifest_path))
    if not manifest_path.is_file():
        return report
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report.add("package.schema", manifest.get("package_schema") == PACKAGE_SCHEMA, f"{manifest.get('package_schema')}")
    report.add("package.contract_version", manifest.get("contract", {}).get("version") == CONTRACT_VERSION, "")
    contract_path = package_dir / CONTRACT_RELATIVE
    report.add("package.contract_present", contract_path.is_file(), "")
    if contract_path.is_file():
        report.add("package.contract_hash", sha256_file(contract_path) == manifest.get("contract", {}).get("sha256"),
                   "contract file matches manifest hash")
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        report.add("package.contract_columns", contract.get("files", {}).get("observations.csv", {}).get("columns")
                   == list(OBS_COLUMNS) and contract.get("files", {}).get("commands.csv", {}).get("columns")
                   == list(COMMAND_COLUMNS), "contract columns equal validator columns")
    tool_path = package_dir / TOOL_RELATIVE
    report.add("package.tool_copy_present", tool_path.is_file(), "")
    if tool_path.is_file():
        report.add("package.tool_hash", sha256_file(tool_path) == manifest.get("generator_tool", {}).get("sha256"),
                   "tool copy matches manifest hash")
    hashes = manifest.get("file_sha256", {})
    bad = [rel for rel, digest in hashes.items()
           if not (package_dir / rel).is_file() or sha256_file(package_dir / rel) != digest]
    report.add("package.fixture_hashes", bool(hashes) and not bad, f"{len(hashes)} files; mismatched {bad}")
    report.add("package.synthetic_declared", manifest.get("generation", {}).get("measured_simulator_output") is False
               and manifest.get("generation", {}).get("fixture_kind") == FIXTURE_KIND, "")
    report.add("package.acceptance_not_claimed", manifest.get("acceptance", {}).get("acceptance_receipt") == "not issued"
               and manifest.get("acceptance", {}).get("group2_receiving_test") == "not run",
               "package does not claim Group 2 acceptance")
    missing_contracts = [k for k, v in manifest.get("external_contracts", {}).items() if "MISSING" in str(v)]
    if missing_contracts:
        report.skip("package.external_contract_compliance",
                    f"cannot be checked; missing upstream artifacts: {missing_contracts}")
    dt = manifest.get("generation", {}).get("dt_s")
    for name in (NOMINAL_DIR, FAULT_DIR):
        validate_fixture(package_dir / name, report, prefix=name, package_dt=dt)
    return report


# ========================================================================================================
# CONSUMER EXAMPLE (standard library only)
# ========================================================================================================
def consume(fixture_dir: Path, *, window: int = 10) -> dict:
    """Read a fixture the way a temporal loader would: past-only windows over the permitted stream only."""
    fixture_dir = Path(fixture_dir)
    episode = json.loads((fixture_dir / "episode.json").read_text(encoding="utf-8"))
    dt = float(episode["dt_s"])
    _, obs = read_csv(fixture_dir / "observations.csv")
    _, cmds = read_csv(fixture_dir / "commands.csv")
    _, events = read_csv(fixture_dir / "events.csv")

    valid = [r["obs_valid"] == "1" for r in obs]
    windows, masked = 0, 0
    future_leaks = 0
    for end in range(len(obs)):
        rows = obs[max(0, end - window + 1): end + 1]
        t_end = end * dt
        windows += 1
        for r in rows:
            if r["obs_valid"] == "1" and float(r["receipt_time_s"]) > t_end + TIME_TOLERANCE_S:
                future_leaks += 1
            if r["obs_valid"] == "0":
                masked += 1
    gaps = []
    start = None
    for i, flag in enumerate(valid + [True]):
        if not flag and start is None:
            start = i
        if flag and start is not None:
            gaps.append((start, i))
            start = None
    onset = [int(r["step"]) for r in events if r["event_type"] == "fault_onset"]
    cleared = [int(r["step"]) for r in events if r["event_type"] == "fault_cleared"]
    labelled = list(zip(onset, cleared, strict=False))
    summary = {
        "fixture_id": episode["fixture_id"], "steps": len(obs), "valid_observations": sum(valid),
        "windows": windows, "window_length": window, "masked_entries": masked,
        "future_timestamp_leaks": future_leaks, "gaps_detected_from_validity": gaps,
        "fault_windows_labelled": labelled, "gaps_match_labels": gaps == labelled,
        "commands_read": len(cmds), "truth_state_opened": False,
    }
    return summary


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a versioned package (needs repository, NumPy, Torch)")
    gen.add_argument("--out", required=True, type=Path)
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    gen.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    gen.add_argument("--fault-onset-step", type=int, default=DEFAULT_FAULT_ONSET_STEP)
    gen.add_argument("--fault-duration-steps", type=int, default=DEFAULT_FAULT_DURATION_STEPS)
    gen.add_argument("--source-revision", default="", help="commit hash when the tree has no .git")
    gen.add_argument("--source-branch", default="")
    gen.add_argument("--source-note", default="", help="working-tree state to record with --source-revision")
    gen.add_argument("--destination", default="", help="approved publication destination, once agreed")

    val = sub.add_parser("validate", help="validate a package (standard library only)")
    val.add_argument("package", type=Path)

    con = sub.add_parser("consume", help="consumer example over one fixture directory")
    con.add_argument("fixture", type=Path)
    con.add_argument("--window", type=int, default=10)

    args = parser.parse_args(argv)
    if args.command == "generate":
        out = generate(args.out, seed=args.seed, max_steps=args.max_steps, fault_onset_step=args.fault_onset_step,
                       fault_duration_steps=args.fault_duration_steps, source_revision=args.source_revision,
                       source_branch=args.source_branch, source_note=args.source_note,
                       destination=args.destination)
        report = validate_package(out)
        print(report.text())
        print(f"package written to {out}")
        return 1 if report.failed else 0
    if args.command == "validate":
        report = validate_package(args.package)
        print(report.text())
        return 1 if report.failed else 0
    summary = consume(args.fixture, window=args.window)
    print(json.dumps(summary, indent=2))
    return 0 if summary["future_timestamp_leaks"] == 0 and summary["gaps_match_labels"] else 1


if __name__ == "__main__":
    sys.exit(main())
