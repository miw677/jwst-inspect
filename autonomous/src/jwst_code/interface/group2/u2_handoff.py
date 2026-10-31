"""Generate synthetic Simple U2 fixtures; validate/consume retain David's CLI.

Adapted from David Trott, MR !1, dc3cf8bedb74a7bca983472346ad0c4e06ac4391.
This stand-in is a format/timing fixture, not PhysX or trained-policy acceptance.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .u2_validation import (
        CONTRACT_VERSION, PACKAGE_VERSION, PACKAGE_SCHEMA, FIXTURE_KIND,
        EXPECTED_OBSERVATION_VERSION, EXPECTED_TELEMETRY_SCHEMA, EXPECTED_CAPTURE_SCHEMA, EXPECTED_STORAGE_SCHEMA,
        COORDINATE_FRAME, UNITS, QUATERNION_ORDER, OBS_FIELD_NAMES,
        TRUTH_KINEMATIC_COLUMNS, TRUTH_COLUMNS, OBS_META_COLUMNS, OBS_COLUMNS,
        COMMANDED_COLUMNS, APPLIED_COLUMNS, WRENCH_COLUMNS, COMMAND_COLUMNS,
        EVENT_COLUMNS, EVENT_TYPES, FAULT_EVENT_TYPES, FIXTURE_FILES,
        NOMINAL_DIR, FAULT_DIR, TOOL_RELATIVE, VALIDATOR_RELATIVE, CONTRACT_RELATIVE,
        DEFAULT_SEED, DEFAULT_MAX_STEPS, DEFAULT_FAULT_ONSET_STEP, DEFAULT_FAULT_DURATION_STEPS,
        TIME_TOLERANCE_S, OBS_CONSISTENCY_TOLERANCE, QUATERNION_TOLERANCE, _fmt,
        _fmt_time, sha256_file, write_csv, read_csv,
        write_json, build_contract, validate_package, consume,
    )
else:
    from u2_validation import (
        CONTRACT_VERSION, PACKAGE_VERSION, PACKAGE_SCHEMA, FIXTURE_KIND,
        EXPECTED_OBSERVATION_VERSION, EXPECTED_TELEMETRY_SCHEMA, EXPECTED_CAPTURE_SCHEMA, EXPECTED_STORAGE_SCHEMA,
        COORDINATE_FRAME, UNITS, QUATERNION_ORDER, OBS_FIELD_NAMES,
        TRUTH_KINEMATIC_COLUMNS, TRUTH_COLUMNS, OBS_META_COLUMNS, OBS_COLUMNS,
        COMMANDED_COLUMNS, APPLIED_COLUMNS, WRENCH_COLUMNS, COMMAND_COLUMNS,
        EVENT_COLUMNS, EVENT_TYPES, FAULT_EVENT_TYPES, FIXTURE_FILES,
        NOMINAL_DIR, FAULT_DIR, TOOL_RELATIVE, VALIDATOR_RELATIVE, CONTRACT_RELATIVE,
        DEFAULT_SEED, DEFAULT_MAX_STEPS, DEFAULT_FAULT_ONSET_STEP, DEFAULT_FAULT_DURATION_STEPS,
        TIME_TOLERANCE_S, OBS_CONSISTENCY_TOLERANCE, QUATERNION_TOLERANCE, _fmt,
        _fmt_time, sha256_file, write_csv, read_csv,
        write_json, build_contract, validate_package, consume,
    )

# GENERATION (needs repository, NumPy and Torch)
# ========================================================================================================
# v13 appends regional-visit metrics; U2 still projects the same named v12 state/action/event fields.
COMPATIBLE_TELEMETRY_SCHEMAS = (EXPECTED_TELEMETRY_SCHEMA, "jwst-telemetry-v13")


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
    if recorder_module.TELEMETRY_SCHEMA_VERSION not in COMPATIBLE_TELEMETRY_SCHEMAS:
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
        force_n, torque_nm = core.prepare_action(action, state=state)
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
            "torch_version": torch.__version__, "source_telemetry_schema": recorder_module.TELEMETRY_SCHEMA_VERSION}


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
    if any(type(value) is not int for value in (seed, max_steps, fault_onset_step, fault_duration_steps)):
        raise ValueError("seed, max_steps, fault onset and duration must be integers")
    if max_steps < 1 or fault_onset_step < 1 or fault_duration_steps < 1:
        raise ValueError("max_steps, fault onset and duration must be positive")
    if fault_onset_step + fault_duration_steps >= max_steps:
        raise ValueError("The fault must clear before max_steps so recovery is observable")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite a non-empty package directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    package_root = Path(__file__).resolve().parents[2]      # .../jwst_code

    fault = {
        "fault_id": "obs_dropout_01", "fault_type": "observation_dropout",
        "affected_channel": "policy_observation", "onset_step": int(fault_onset_step),
        "duration_steps": int(fault_duration_steps),
    }
    nominal = simulate(seed=seed, max_steps=max_steps, fault=None)
    faulted = simulate(seed=seed, max_steps=max_steps, fault=fault)
    if faulted["steps"] <= fault_onset_step + fault_duration_steps:
        raise ValueError("The synthetic episode ended before the requested dropout and recovery completed")

    write_json(out_dir / CONTRACT_RELATIVE, build_contract())
    (out_dir / "tools").mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__), out_dir / TOOL_RELATIVE)
    shutil.copyfile(Path(__file__).with_name("u2_validation.py"), out_dir / VALIDATOR_RELATIVE)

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
                              "commands.csv": "permitted", "events.csv": "restricted_scoring"},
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

    revision = _git_revision(package_root) if not source_revision else {}
    if source_revision:
        revision = {"commit": source_revision, "branch": source_branch or "main",
                    "working_tree": source_note or "revision supplied by caller; working tree not asserted"}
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
        "validator_tool": {"copy": VALIDATOR_RELATIVE, "sha256": sha256_file(out_dir / VALIDATOR_RELATIVE)},
        "contract": {"version": CONTRACT_VERSION, "path": CONTRACT_RELATIVE,
                     "sha256": sha256_file(out_dir / CONTRACT_RELATIVE)},
        "external_contracts": {
            "group2_u2_contract": "UNVERIFIED: receiving agreement for this provisional trajectory format",
            "group2_receiving_validator": "UNVERIFIED: this package has only a Group 3 validator",
            "group2_runtime_pose": "UNVERIFIED: truth-derived observations are not camera pose estimates",
        },
        "generation": {
            "seed": seed, "episode_id": 1, "dt_s": dt, "max_steps": max_steps,
            "fixture_kind": FIXTURE_KIND, "measured_simulator_output": False,
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": nominal["torch_version"],
            "source_telemetry_schema": nominal["source_telemetry_schema"],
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
            "this fixture is independent of the native Scripted gate and is not gate acceptance evidence",
            "18 observation values omit Scripted guidance context and cannot reconstruct the 44D BC input",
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
(`{manifest['source_revision'].get('branch', '?')}`). Run the included Group 3 validator to check these files.
Group 2's receiving test and acceptance receipt are separate and have not been issued.

## What is inside

- `contract/u2_fixture_contract.json` - the provisional column, unit, frame and timing definitions.
- `nominal/` - deterministic scripted inspection trajectory (seed {manifest['generation']['seed']},
  {manifest['fixtures']['nominal']['steps']} steps at dt {manifest['generation']['dt_s']} s).
- `fault_observation_dropout/` - the same seed with one temporal fault; see its `fault.json`.
- `tools/u2_handoff.py` and `tools/u2_validation.py` - CLI and validator/consumer; keep both together.
- `manifest.json` - revision, hashes, resolved configuration, limitations, destination and acceptance state.

Each fixture has four streams: `truth_state.csv` (**restricted** answer-key state), `observations.csv`
(permitted stream the controller actually consumed, with acquisition and receipt times and validity),
`commands.csv` (commanded vs applied action, the applied interval and the next-state index) and
`events.csv` (**restricted offline scoring**; never a model input or fault-detection feature).

## Synthetic, not measured

Rows come from the real task core and scripted controller driven by a stand-in rigid-body integrator.
There is no PhysX, no Isaac scene, no rendered image and no sensor model. Treat it as a schema and timing
fixture, not as flight evidence.

## Validate and consume

```bash
python tools/u2_handoff.py validate .
python tools/u2_handoff.py consume fault_observation_dropout --window 10
```

## Receiving agreements not verified

{chr(10).join(f'- `{k}`: {v}' for k, v in manifest['external_contracts'].items())}

## Publication destination

{manifest['publication_destination']}
"""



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
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(f"U2: {error}", file=sys.stderr)
        sys.exit(2)
