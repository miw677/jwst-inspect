"""Validate retained encounter physics and continue the existing native encounter."""

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
import traceback
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import spiceypy
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from observatory.common import Activity, atomic_json, knob, sha256, utc
from observatory.dynamics import Propagator
from observatory.encounter import Encounter, effective_parameters, resolved_config, validate_environment
from observatory.encounter_runtime import environment
from observatory.encounter_service import EncounterService
from observatory.ephemeris import Reference
from observatory.force_telemetry import force_budget
from observatory.provider_runtime import serializable


def analytic_load_controls(engineering, configuration, acceptance_text):
    """Resolve isolated component inputs against the published G1-23 acceptance text."""
    card = acceptance_text.split("##### G1-23 ", 1)[1].split("\n##### ", 1)[0] if "##### G1-23 " in acceptance_text else ""
    match = re.search(r"constant-force and constant-torque fixture error is at most ([0-9.]+)%", card)
    if not match:
        raise ValueError("G1-23 nonzero force/torque acceptance threshold is absent")
    declared = float(match.group(1)) / 100
    values = {
        name: float(knob("OBS_ENCOUNTER_FIXTURE_" + name.upper(), default))
        for name, default in [
            ("duration_s", 1.0),
            ("force_n", engineering["propulsion"]["nominal_thrust_n"]),
            ("relative_tolerance", declared),
            ("zero_velocity_atol_m_s", 1e-12),
            ("zero_omega_atol_rad_s", 1e-12),
            ("zero_position_atol_m", 1e-10),
            ("zero_rotation_atol_rad", 1e-12),
            ("principal_perpendicular_tolerance", 1e-12),
            ("roundoff_factor", 128.0),
        ]
    }
    values["step_divisors"] = json.loads(knob("OBS_ENCOUNTER_FIXTURE_STEP_DIVISORS", "[1,2,4]"))
    if any(not np.isfinite(value) or value <= 0 for key, value in values.items() if key != "step_divisors"):
        raise ValueError("analytic load controls must be finite and positive")
    divisors = np.asarray(values["step_divisors"], float)
    if divisors.ndim != 1 or len(divisors) < 2 or not np.isfinite(divisors).all() or np.any(divisors < 1) or np.any(np.diff(divisors) <= 0):
        raise ValueError("analytic load timestep divisors must increase from at least one")
    if values["relative_tolerance"] > declared:
        raise ValueError("configured analytic tolerance cannot relax the published G1-23 threshold")
    if values["duration_s"] > configuration["parameters"]["maximum_environment_interval_s"]:
        raise ValueError("analytic fixture duration exceeds the declared encounter interval")
    values.update(
        declared_relative_tolerance=declared,
        acceptance_card="G1-23",
        base_step_s=min(configuration["parameters"]["integration_step_s"], engineering["propulsion"]["minimum_on_time_s"]),
    )
    return values


def analytic_load_case(engineering, configuration, environment_input, case, step_s, controls):
    """Run the unchanged integrator under one declared, analytically solvable external load."""
    if case not in ("zero", "constant_force", "constant_torque"):
        raise ValueError("unknown analytic external-load case")
    duration = controls["duration_s"]
    fixture = validate_environment(environment_input)
    fixture.update(
        et=0.0, branch="analytic-load-fixture", provenance={"qualification": "isolated analytic fixture; no physical mission environment or trajectory claim"}
    )
    fixture.pop("earth_harmonics", None)
    fixture["target"]["state"][3:] = [0.0, 0.0, 0.0]
    fixture["target"]["non_gravity_acceleration_m_s2"] = [0.0, 0.0, 0.0]
    for body in fixture["gravitating_bodies"]:
        body["state"][3:] = [0.0, 0.0, 0.0]
    with patch.dict(os.environ, {"OBS_ENCOUNTER_INTEGRATION_STEP_S": str(step_s)}):
        core = Encounter(engineering, configuration, fixture)
    core.next_control = duration + core.p["control_period_s"]
    core.rotation = np.eye(3)
    core.velocity[:] = 0
    core.omega[:] = 0
    initial = core.state()
    mass = core.mass["mass_kg"]
    inertia = np.asarray(core.mass["inertia_com_body_kg_m2"])
    center = np.asarray(core.mass["center_of_mass_body_m"])
    lever = np.mean(engineering["body_bounds_m"], axis=0) - center
    length = float(np.linalg.norm(lever))
    eigenvalues, eigenvectors = np.linalg.eigh(inertia)
    if not length > 0 or np.any(eigenvalues <= 0):
        raise ValueError("analytic torque fixture requires a nonzero pressure lever and positive inertia")
    axis_index = int(np.argmin(np.abs(lever @ eigenvectors)))
    axis = eigenvectors[:, axis_index]
    principal_inertia = float(eigenvalues[axis_index])
    force = np.zeros(3) if case == "zero" else controls["force_n"] * (lever / length if case == "constant_force" else np.cross(axis, lever) / length)
    pressure_torque = np.cross(lever, force)
    # torque at one load point is perpendicular to its lever; when no principal axis is, the declared body-torque window removes the off-axis remainder exactly
    compensation = axis * (axis @ pressure_torque) - pressure_torque if case == "constant_torque" else np.zeros(3)
    if np.any(compensation):
        core.fault = {"start_et": 0.0, "end_et": duration + core.p["control_period_s"], "body_torque_nm": compensation.tolist()}
    torque = pressure_torque + compensation
    angular_acceleration = float(axis @ torque) / principal_inertia
    if case == "constant_torque" and np.linalg.norm(torque - axis * (axis @ torque)) > controls["principal_perpendicular_tolerance"] * np.linalg.norm(torque):
        raise ValueError("analytic torque is not aligned with the selected principal axis")

    def external_load(env, relative, rotation, current_mass):
        # a dark fixture: no Sun, no power, every array term zero
        arrays = dict.fromkeys(("wing_angle_rad", "wing_cosine", "rear_cosine", "wing_area_m2", "rear_area_m2", "total_area_m2"), 0.0)
        return rotation @ force / current_mass, 0.0, 0.0, arrays

    right = copy.deepcopy(fixture)
    right["et"] = duration
    core.sunlight = external_load
    with patch("observatory.encounter.differential_gravity", return_value=np.zeros(3)):
        final = core.advance(right)
    actual_v = np.asarray(final["relative_com_state"][3:])
    actual_w = np.asarray(final["angular_velocity_body_rad_s"])
    expected_w = axis * angular_acceleration * duration if case == "constant_torque" else np.zeros(3)
    angle = angular_acceleration * duration * duration / 2 if case == "constant_torque" else 0.0
    expected_rotation = Rotation.from_rotvec(axis * angle).as_matrix()
    rotation_error = float(Rotation.from_matrix(expected_rotation.T @ np.asarray(final["body_to_inertial"])).magnitude())
    expected_v = force * duration / mass if case != "constant_torque" else None
    measurements = []

    def measure(name, error, reference, absolute, roundoff_scale=0.0):
        norm = float(np.linalg.norm(reference))
        error = float(error)
        bound = controls["relative_tolerance"] * norm if norm else absolute
        measurements.append(
            {
                "quantity": name,
                "error": error,
                "reference_norm": norm,
                "relative_error": error / norm if norm else None,
                "acceptance_bound": bound,
                "passed": bool(np.isfinite(error) and error <= bound),
                "roundoff_estimate": controls["roundoff_factor"] * np.finfo(float).eps * final["step_id"] * max(norm, absolute, roundoff_scale),
            }
        )

    if expected_v is not None:
        measure("velocity_change_m_s", np.linalg.norm(actual_v - expected_v), expected_v, controls["zero_velocity_atol_m_s"])
        expected_position = np.asarray(initial["relative_com_state"][:3]) + force * duration * duration / (2 * mass)
        measure(
            "position_change_m",
            np.linalg.norm(np.asarray(final["relative_com_state"][:3]) - expected_position),
            expected_position - np.asarray(initial["relative_com_state"][:3]),
            controls["zero_position_atol_m"],
            np.linalg.norm(expected_position),
        )
    measure("angular_velocity_change_rad_s", np.linalg.norm(actual_w - expected_w), expected_w, controls["zero_omega_atol_rad_s"])
    measure("rotation_angle_rad", rotation_error, angle, controls["zero_rotation_atol_rad"], 1.0)
    expected_energy = initial["resources"]["battery_energy_j"] - core.p["avionics_power_w"] * duration
    if expected_energy <= core.p["battery_capacity_wh"] * 3600 * core.p["battery_abort_fraction"]:
        raise ValueError("analytic fixture would exhaust the retained battery reserve")
    energy_error = abs(final["resources"]["battery_energy_j"] - expected_energy)
    energy_bound = controls["roundoff_factor"] * np.finfo(float).eps * final["step_id"] * initial["resources"]["battery_energy_j"]
    mass_error = abs(final["resources"]["mass_kg"] - initial["resources"]["mass_kg"])
    mass_bound = controls["roundoff_factor"] * np.finfo(float).eps * initial["resources"]["mass_kg"]
    resources = {
        "fuel_unchanged": final["resources"]["propellant_kg"] == initial["resources"]["propellant_kg"],
        "mass_unchanged": bool(mass_error <= mass_bound),
        "mass_error_kg": mass_error,
        "mass_bound_kg": mass_bound,
        "no_thruster_activation": all(not np.any(row["actuators"]["thruster_fraction"]) for row in core.interval_records),
        "battery_error_j": energy_error,
        "battery_bound_j": energy_bound,
        "battery_expected_j": expected_energy,
        "battery_passed": bool(energy_error <= energy_bound),
    }
    loads = {
        "force_body_n": force.tolist(),
        "torque_body_nm": torque.tolist(),
        "pressure_torque_body_nm": pressure_torque.tolist(),
        "compensating_body_torque_nm": compensation.tolist(),
        "pressure_lever_body_m": lever.tolist(),
        "principal_axis_body": axis.tolist(),
        "principal_inertia_kg_m2": principal_inertia,
        "mass_kg": mass,
        "inertia_com_body_kg_m2": inertia.tolist(),
        "angular_acceleration_rad_s2": angular_acceleration,
        "power_in_w": 0.0,
        "power_out_w": core.p["avionics_power_w"],
    }
    result = {
        "case": case,
        "requested_step_s": step_s,
        "actual_step_s": duration / final["step_id"],
        "steps": final["step_id"],
        "duration_s": duration,
        "loads": loads,
        "configuration": core.config,
        "initial": initial,
        "final": final,
        "expected_velocity_change_m_s": None if expected_v is None else expected_v.tolist(),
        "expected_angular_velocity_change_rad_s": expected_w.tolist(),
        "expected_rotation": expected_rotation.tolist(),
        "measurements": measurements,
        "resources": resources,
        "passed": all(row["passed"] for row in measurements)
        and all(resources[key] for key in ("fuel_unchanged", "mass_unchanged", "no_thruster_activation", "battery_passed"))
        and final["status"] == "running"
        and final["phase"] == "approach",
    }
    return result, core.interval_records


def analytic_load_fixtures(engineering_path, configuration_path, environment_path, acceptance_path, directory):
    """Retain G1-23 analytic evolution evidence without opening a renderer or mission worker."""
    engineering = json.loads(Path(engineering_path).read_text())
    configuration = resolved_config(json.loads(Path(configuration_path).read_text()))
    env = json.loads(Path(environment_path).read_text())
    acceptance_text = Path(acceptance_path).read_text()
    controls = analytic_load_controls(engineering, configuration, acceptance_text)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    inputs = {
        "schema": "observatory-analytic-load-fixtures-v1",
        "created_utc": utc(),
        "files": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in [
                ("engineering", engineering_path),
                ("configuration", configuration_path),
                ("environment", environment_path),
                ("acceptance", acceptance_path),
            ]
        },
        "controls": controls,
        "source": {name: sha256(Path(__file__).with_name(name)) for name in ("encounter_validation.py", "encounter.py", "veritas_asset.py", "veritas_mass.py", "common.py")},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "job_id": os.environ.get("SLURM_JOB_ID")},
        "qualification": "analytic external-load component fixtures only; original mass/inertia/geometry and actual Encounter.advance retained; gravity, harmonics, target motion, guidance and solar load isolated; no thruster fuel, mission-horizon, native rendering or sensor acceptance",
        "input_boundaries": {
            "differential_gravity": "zero",
            "sunlight": "prescribed body force divided by current mass, zero generated power",
            "guidance": "next control after the physical fixture interval",
            "epoch": "relative fixture clock beginning at zero",
            "target_force_closure": "not applicable to the deliberately frozen analytic environment",
        },
    }
    atomic_json(directory / "inputs.json", inputs)
    rows = []
    cases = []
    try:
        for case in ("zero", "constant_force", "constant_torque"):
            for divisor in controls["step_divisors"]:
                step = controls["base_step_s"] / divisor
                print(
                    f"Encounter analytic load start case={case} step_s={step} duration_s={controls['duration_s']} relative_bound={controls['relative_tolerance']}",
                    flush=True,
                )
                result, records = analytic_load_case(engineering, configuration, env, case, step, controls)
                stem = f"{case}_{len(cases):03d}"
                atomic_json(directory / (stem + ".json"), {"result": result, "physics_steps": records})
                cases.append({"path": str(directory / (stem + ".json")), "sha256": sha256(directory / (stem + ".json")), "result": result})
                for measurement in result["measurements"]:
                    rows.append({"case": case, "step_s": result["actual_step_s"], "steps": result["steps"], **measurement})
                print(
                    f"Encounter analytic load complete case={case} steps={result['steps']} passed={result['passed']} output={directory / (stem + '.json')}",
                    flush=True,
                )
        temporary = directory / "measurements.csv.tmp"
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(directory / "measurements.csv")
        convergence = []
        for case in ("zero", "constant_force", "constant_torque"):
            for quantity in sorted({row["quantity"] for row in rows if row["case"] == case}):
                selected = [row for row in rows if row["case"] == case and row["quantity"] == quantity]
                roundoff = all(row["error"] <= row["roundoff_estimate"] for row in selected)
                orders = [
                    float(np.log(a["error"] / b["error"]) / np.log(a["step_s"] / b["step_s"])) if not roundoff and min(a["error"], b["error"]) > 0 else None
                    for a, b in zip(selected, selected[1:], strict=False)
                ]
                convergence.append(
                    {
                        "case": case,
                        "quantity": quantity,
                        "steps_s": [row["step_s"] for row in selected],
                        "absolute_errors": [row["error"] for row in selected],
                        "observed_orders": orders,
                        "interpretation": "roundoff-limited constant-load solution; no observed truncation order claimed"
                        if roundoff
                        else "measured residuals; constant-load results alone do not establish full-horizon convergence",
                    }
                )
        result = {
            "schema": inputs["schema"],
            "status": "passed" if all(row["result"]["passed"] for row in cases) else "failed",
            "inputs_sha256": sha256(directory / "inputs.json"),
            "cases": cases,
            "convergence": convergence,
            "csv": {"path": str(directory / "measurements.csv"), "sha256": sha256(directory / "measurements.csv")},
            "wall_elapsed_s": time.perf_counter() - started,
            "qualification": inputs["qualification"],
        }
        atomic_json(directory / "result.json", result)
        print(f"Encounter analytic loads finished status={result['status']} output={directory}", flush=True)
        return result
    except BaseException as exc:
        atomic_json(directory / "failure.json", {"error": str(exc), "traceback": traceback.format_exc(), "completed_cases": cases})
        raise


def native_continuation_parameters(configuration):
    """Resolve presentation and liveness controls without changing physical parameters."""
    result = {"camera_path": configuration.get("camera_path", knob("OBS_ENCOUNTER_NATIVE_CAMERA", ""))}
    for key, name, default in [
        ("rate", "OBS_ENCOUNTER_NATIVE_RATE", 10.0),
        ("progress_seconds", "OBS_ENCOUNTER_NATIVE_PROGRESS_S", 10.0),
        ("stall_seconds", "OBS_ENCOUNTER_NATIVE_STALL_S", 120.0),
    ]:
        result[key] = float(configuration.get(key, knob(name, default)))
        if not np.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"native encounter {key} must be finite and positive")
    if not isinstance(result["camera_path"], str) or not result["camera_path"]:
        raise ValueError("native continuation requires an explicit published mounted camera_path")
    return result


def native_encounter_safety_violations(packet, configuration):
    """Check accepted physical bounds independently of the controller's phase flags."""
    p = configuration["parameters"]
    s = packet["safety"]
    e = packet["evidence"]
    r = packet["resources"]
    violations = []
    comparisons = [
        ("surface_clearance_bound_m", s["surface_clearance_bound_m"], max(s["minimum_required_m"], p["minimum_surface_clearance_m"]), "minimum"),
        ("relative_speed_m_s", s["relative_speed_m_s"], p["maximum_relative_speed_m_s"], "maximum"),
        ("angular_rate_rad_s", float(np.linalg.norm(packet["angular_velocity_body_rad_s"])), p["maximum_angular_rate_rad_s"], "maximum"),
        ("battery_fraction", r["battery_fraction"], p["battery_abort_fraction"], "minimum"),
        ("battery_energy_j", r["battery_energy_j"], p["battery_capacity_wh"] * 3600 * p["battery_abort_fraction"], "minimum"),
        ("battery_capacity_j", r["battery_energy_j"], p["battery_capacity_wh"] * 3600, "maximum"),
        ("minimum_clearance_m", e["minimum_clearance_m"], p["minimum_surface_clearance_m"], "minimum"),
        ("maximum_relative_speed_m_s", e["maximum_relative_speed_m_s"], p["maximum_relative_speed_m_s"], "maximum"),
        ("force_closure_residual_m_s", e["maximum_target_force_velocity_residual_m_s"], p["gravity_closure_warning_m_s"], "maximum"),
    ]
    for name, actual, bound, kind in comparisons:
        if not np.isfinite(actual) or not np.isfinite(bound) or (actual < bound if kind == "minimum" else actual > bound):
            violations.append(
                {
                    "quantity": name,
                    "actual": float(actual) if np.isfinite(actual) else None,
                    "bound": float(bound) if np.isfinite(bound) else None,
                    "kind": kind,
                }
            )
    for name, value in [
        ("propellant_kg", r["propellant_kg"]),
        ("mass_kg", r["mass_kg"]),
        ("minimum_swept_origin_clearance_m", e["minimum_swept_origin_clearance_m"]),
    ]:
        if not np.isfinite(value) or value <= 0:
            violations.append({"quantity": name, "actual": float(value) if np.isfinite(value) else None, "kind": "strictly positive"})
    if e["force_closure_warning"]:
        violations.append({"quantity": "force_closure_warning", "actual": True, "kind": "must be false"})
    return violations


def native_continuation_preflight(r, settings):
    """Require a settled physical encounter without resetting its state."""
    if (
        r.playing
        or r.transport.playing
        or r.timeline.state()["playing"]
        or r.physics.future is not None
        or r.encounter.busy
        or r.capture_hold is not None
        or r.recorder.busy
        or r.recording.active
        or r.transition
        or r.tour
        or r.flyover
    ):
        raise RuntimeError("native continuation requires paused and settled world, inspector, camera and recorder")
    if r.physics.mode != "dynamics" or not r.encounter.active or not r.encounter.packet or r.encounter.packet["status"] != "running":
        raise RuntimeError("native continuation requires an already running physical encounter")
    if r.encounter.packet["phase"] not in ("approach", "survey", "retreat"):
        raise RuntimeError("native continuation refuses an encounter already in a safety retreat")
    if settings["camera_path"] not in r.encounter.receipt["cameras"]:
        raise ValueError("capture camera is not published by the active encounter")
    if r.timeline.state()["auto_update"] or getattr(r, "runtime_error", None):
        raise RuntimeError("native continuation requires healthy coordinated timeline ownership")
    violations = native_encounter_safety_violations(r.encounter.packet, r.encounter.config)
    if violations:
        raise RuntimeError(f"native continuation refuses unsafe accepted initial state: {violations}")


class NativeEncounterContinuation:
    """Observe real dispatcher playback and capture through the remaining encounter phases."""

    def __init__(self, r, configuration, directory, next_update, clock=time.perf_counter):
        self.r = r
        self.configuration = configuration
        self.settings = native_continuation_parameters(configuration)
        self.out = Path(directory)
        self.next_update = next_update
        self.clock = clock
        native_continuation_preflight(r, self.settings)
        self.source_path = Path(__file__).resolve()
        self.source_bytes = self.source_path.read_bytes()
        self.source_digest = hashlib.sha256(self.source_bytes).hexdigest()
        if configuration.get("source_sha256", self.source_digest) != self.source_digest:
            raise RuntimeError("native continuation source differs from the requested hash")
        self.initial = copy.deepcopy(serializable(r.encounter.packet))
        self.initial_world = serializable(r.snapshot)
        self.original_rate = r.transport.rate
        self.started = clock()
        self.reported = self.started
        for index, active in enumerate(self.initial_world.get("active", [])):
            if not active:
                self.initial_world["states"][index] = [None] * len(self.initial_world["states"][index])
        self.owners = self.owner_identity()
        self.source = serializable(r.encounter.packet["source"])
        self.physics_configuration = serializable(r.encounter.config)
        self.last_epoch = float(r.snapshot["et"])
        self.last_step = r.encounter.packet["step_id"]
        self.captures = []
        self.actions = []
        self.phases = []
        self.persistent = None
        self.pending_capture = None
        self.sequence = 0
        self.csv_path = self.out / "checkpoints.csv"
        self.activity_start = r.activity.path.stat().st_size if r.activity.path.exists() else 0
        phase_order = ("approach", "survey", "retreat")
        self.remaining_phases = list(phase_order[phase_order.index(self.initial["phase"]) :])
        self.required_captures = [name for name in self.remaining_phases if name in ("survey", "retreat")]

    def owner_identity(self):
        r = self.r
        return {
            "physics": id(r.physics),
            "provider": id(r.physics.provider),
            "encounter": id(r.encounter),
            "service": id(r.encounter.service),
            "service_pool": id(r.encounter.service.pool),
            "recorder": id(r.recorder),
            "recorder_pool": id(r.recorder.pool),
        }

    def checkpoint(self):
        r = self.r
        p = r.encounter.packet
        return {
            "utc": utc(),
            "elapsed_s": self.clock() - self.started,
            "physical_et": float(r.snapshot["et"]),
            "inspector_et": float(p["et"]),
            "step_id": p["step_id"],
            "phase": p["phase"],
            "status": p["status"],
            "world_branch": r.snapshot["branch"],
            "inspector_branch": p["branch"],
            "environment_branch": p["environment_branch"],
            "playing": bool(r.playing),
            "transport": r.transport.state(),
            "native_timeline": r.timeline.state(),
            "physics_pending": r.physics.future is not None,
            "inspector_busy": bool(r.encounter.busy),
            "recorder_busy": bool(r.recorder.busy),
            "capture_hold": r.capture_hold is not None,
            "safety": serializable(p["safety"]),
            "resources": serializable(p["resources"]),
            "evidence": serializable(p["evidence"]),
        }

    def coherent(self, capture=False):
        r = self.r
        row = self.checkpoint()
        p = r.encounter.packet
        if self.owner_identity() != self.owners or serializable(p["source"]) != self.source or serializable(r.encounter.config) != self.physics_configuration:
            raise RuntimeError("native continuation observed replaced owners or changed physical source/configuration")
        if (
            row["world_branch"] != self.initial_world["branch"]
            or row["inspector_branch"] != self.initial["branch"]
            or row["environment_branch"] != row["world_branch"]
        ):
            raise RuntimeError("native continuation observed a changed physical branch")
        if row["physical_et"] != row["inspector_et"] or row["physical_et"] != row["transport"]["applied_et"]:
            raise RuntimeError("native continuation observed incoherent accepted epochs")
        if row["physical_et"] < self.last_epoch or row["step_id"] < self.last_step:
            raise RuntimeError("native continuation observed physical time or steps moving backwards")
        self.last_epoch = row["physical_et"]
        self.last_step = row["step_id"]
        if not capture and row["native_timeline"]["auto_update"]:
            raise RuntimeError("native timeline regained an independent updating clock")
        if getattr(r, "runtime_error", None):
            raise RuntimeError(f"native runtime error: {r.runtime_error}")
        violations = native_encounter_safety_violations(p, self.physics_configuration)
        if violations:
            atomic_json(
                self.out / "safety_stop.json",
                {
                    "utc": utc(),
                    "violations": violations,
                    "phase": p["phase"],
                    "status": p["status"],
                    "et": p["et"],
                    "step_id": p["step_id"],
                    "source": self.source,
                    "qualification": "independent accepted-packet safety check; no flight or detailed contact claim",
                },
            )
            raise RuntimeError(f"accepted encounter safety bounds violated; receipt={self.out / 'safety_stop.json'}")
        return row

    def progress(self, phase):
        row = self.checkpoint()
        self.sequence += 1
        packet = self.r.encounter.packet
        if not self.phases or self.phases[-1]["phase"] != packet["phase"]:
            self.phases.append({"phase": packet["phase"], "et": packet["et"], "step_id": packet["step_id"], "status": packet["status"]})
        csv_row = {
            "sequence": self.sequence,
            "utc": row["utc"],
            "elapsed_s": row["elapsed_s"],
            "physical_et": row["physical_et"],
            "step_id": row["step_id"],
            "phase": row["phase"],
            "status": row["status"],
            "clearance_m": row["safety"]["surface_clearance_bound_m"],
            "relative_speed_m_s": row["safety"]["relative_speed_m_s"],
            "propellant_kg": row["resources"]["propellant_kg"],
            "battery_fraction": row["resources"]["battery_fraction"],
        }
        with self.csv_path.open("a", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(csv_row))
            if output.tell() == 0:
                writer.writeheader()
            writer.writerow(csv_row)
            output.flush()
        value = {
            "status": "running",
            "operation": phase,
            "initial_phase": self.initial["phase"],
            "remaining_phases": self.remaining_phases,
            "requested_rate_s_s": self.settings["rate"],
            "accepted_elapsed_s": row["physical_et"] - self.initial["et"],
            "current": row,
            "phases": self.phases,
            "captures": self.captures,
        }
        atomic_json(self.out / "progress.json", value)
        self.reported = self.clock()
        self.r.activity.emit(
            "validation.encounter.progress",
            operation=phase,
            path=str(self.out / "progress.json"),
            physical_et=row["physical_et"],
            step_id=row["step_id"],
            phase=row["phase"],
            status=row["status"],
            requested_rate_s_s=self.settings["rate"],
        )
        self.r.native_encounter_validation.update(status="running", operation=phase, physical_et=row["physical_et"], phase=row["phase"])

    def liveness(self, capture=False):
        r = self.r
        value = {
            "et": r.snapshot["et"],
            "step": r.encounter.packet["step_id"],
            "physics_pending": r.physics.future is not None,
            "inspector_busy": bool(r.encounter.busy),
            "files": {},
        }
        paths = [Path(r.encounter.service.directory) / "latest.json"]
        if getattr(r.physics, "directory", None):
            paths.append(Path(r.physics.directory) / "worker.log")
        for path in paths:
            if path.is_file():
                stat = path.stat()
                value["files"][str(path)] = [stat.st_size, stat.st_mtime_ns]
        if capture:
            value.update(
                frame={key: r.view.frame_info.get(key) for key in ("frame_number", "progression")}, writer_received=getattr(r.recorder.writer, "received", None)
            )
        return value

    async def wait(self, predicate, phase, capture=False, require_play=False):
        previous = self.liveness(capture)
        changed = self.clock()
        while not predicate():
            await self.next_update()
            row = self.coherent(capture)
            now = self.clock()
            pulse = self.liveness(capture)
            if require_play and row["status"] == "running" and row["phase"] != "abort" and (not row["playing"] or not row["transport"]["playing"]):
                raise RuntimeError("operator Play intent was interrupted during native continuation")
            if pulse != previous:
                previous = copy.deepcopy(pulse)
                changed = now
            if now - self.reported >= self.settings["progress_seconds"]:
                self.progress(phase)
            if now - changed > self.settings["stall_seconds"]:
                probe = {
                    "utc": utc(),
                    "operation": phase,
                    "unchanged_seconds": now - changed,
                    "configured_stall_seconds": self.settings["stall_seconds"],
                    "liveness": pulse,
                    "checkpoint": row,
                    "policy": "pause operator transport and report; never cancel or replace a physical worker or renderer",
                }
                atomic_json(self.out / "stall.json", probe)
                self.r.activity.emit("validation.encounter.stalled", probe=probe, path=str(self.out / "stall.json"))
                raise RuntimeError(f"native continuation stalled; liveness retained at {self.out / 'stall.json'}")

    def dispatch(self, action, **parameters):
        answer = self.r.dispatch(action, source="validation_encounter_continuation", **parameters)
        self.actions.append({"action": action, "parameters": parameters, "result": serializable(answer)})
        if answer["status"] not in ("success", "accepted"):
            raise RuntimeError(f"native continuation action failed: {answer}")
        return answer

    async def pause(self):
        self.dispatch("pause")
        await self.wait(
            lambda: self.r.physics.future is None
            and not self.r.encounter.busy
            and not self.r.timeline.state()["playing"]
            and self.r.timeline.state()["pending_playback_echo"] is None,
            "settling accepted physics",
        )

    async def capture(self, phase):
        await self.pause()
        before = self.coherent()
        answer = self.dispatch("capture", camera_path=self.settings["camera_path"])
        if answer["status"] != "accepted":
            raise RuntimeError("native mounted capture did not return its pending operation")
        self.pending_capture = answer["operation"]
        self.progress("mounted capture")
        await self.wait(
            lambda: self.r.activity.operation(self.pending_capture)["event"] in ("action.completed", "action.failed", "action.cancelled"),
            "mounted capture",
            capture=True,
        )
        operation = self.r.activity.operation(self.pending_capture)
        self.pending_capture = None
        if operation["event"] != "action.completed":
            raise RuntimeError(f"native mounted capture did not complete: {operation}")
        after = self.coherent()
        r = self.r
        if (after["physical_et"], after["step_id"]) != (before["physical_et"], before["step_id"]):
            raise RuntimeError("native capture advanced accepted physical state")
        owners = (id(r.recorder.writer), r.recorder.product)
        if r.recorder.writer is None or r.recorder.product is None or (self.persistent is not None and owners != self.persistent):
            raise RuntimeError("native capture lost or replaced its persistent writer/product")
        self.persistent = owners
        manifest = Path(operation["result"]["manifest"])
        state = manifest.parent / "state.json"
        metadata = json.loads(state.read_text())
        packet = metadata["truth"]["inspector_packet"]
        if (
            metadata["snapshot"]["et"] != before["physical_et"]
            or metadata["camera"]["composite_epoch"]["et"] != before["physical_et"]
            or packet["et"] != before["physical_et"]
            or packet["branch"] != before["inspector_branch"]
            or packet["step_id"] != before["step_id"]
        ):
            raise RuntimeError("native capture metadata differs from the accepted composite state")
        self.captures.append(
            {
                "requested_phase": phase,
                "actual_phase": packet["phase"],
                "camera_path": self.settings["camera_path"],
                "operation": serializable(operation),
                "manifest": {"path": str(manifest), "sha256": sha256(manifest)},
                "state": {"path": str(state), "sha256": sha256(state)},
                "safety": serializable(packet["safety"]),
                "writer_identity": owners[0],
                "render_product": owners[1],
            }
        )
        self.progress("mounted capture completed")

    async def run(self):
        error = None
        cleanup = []
        passed = False
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out / "encounter_validation.py").write_bytes(self.source_bytes)
        atomic_json(
            self.out / "inputs.json",
            {
                "schema": "observatory-native-encounter-continuation-v1",
                "configuration": self.configuration,
                "settings": self.settings,
                "source": {"path": str(self.source_path), "sha256": self.source_digest},
                "runtime": self.r.identity(),
                "initial_world": self.initial_world,
                "initial_inspector": self.initial,
                "physical_configuration": self.physics_configuration,
                "owner_identity": self.owners,
                "remaining_phases": self.remaining_phases,
                "required_captures": self.required_captures,
                "qualification": "continuation from the retained accepted state; prior phases, Earth departure, Roman visit and return are not included; requested transport rate is not achieved physical seconds per wall second",
            },
        )
        try:
            self.coherent()
            self.progress("initial paused")
            self.dispatch("rate", value=self.settings["rate"])
            while True:
                row = self.coherent()
                phase = row["phase"]
                if row["status"] != "running" or phase == "abort":
                    break
                if phase in self.required_captures and not any(item["actual_phase"] == phase for item in self.captures):
                    await self.capture(phase)
                row = self.coherent()
                if row["status"] != "running" or row["phase"] == "abort":
                    break
                if not self.r.playing:
                    self.dispatch("play")
                    self.progress("physical continuation")
                previous_step = row["step_id"]
                previous_phase = row["phase"]
                await self.wait(
                    lambda: self.r.encounter.packet["step_id"] != previous_step
                    or self.r.encounter.packet["phase"] != previous_phase
                    or self.r.encounter.packet["status"] != "running",
                    "physical continuation",
                    require_play=True,
                )
                if self.r.encounter.packet["phase"] != previous_phase:
                    self.progress("phase accepted")
            await self.pause()
            final = self.coherent()
            p = self.physics_configuration["parameters"]
            e = final["evidence"]
            passed = (
                final["status"] == "complete"
                and e["minimum_clearance_m"] >= p["minimum_surface_clearance_m"]
                and e["maximum_relative_speed_m_s"] <= p["maximum_relative_speed_m_s"]
                and not e["force_closure_warning"]
                and all(any(item["actual_phase"] == phase for item in self.captures) for phase in self.required_captures)
            )
            self.progress("terminal accepted")
        except BaseException as exc:
            error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
            raise
        finally:
            for action, parameters in [("pause", {}), ("rate", {"value": self.original_rate})]:
                try:
                    self.dispatch(action, **parameters)
                except BaseException as exc:
                    cleanup.append({"action": action, "message": f"{type(exc).__name__}: {exc}"})
            result = {
                "schema": "observatory-native-encounter-continuation-v1",
                "status": "passed" if passed and error is None and not cleanup else "failed",
                "created_utc": utc(),
                "initial": self.initial,
                "final": serializable(self.r.encounter.packet),
                "initial_world": self.initial_world,
                "final_checkpoint": self.checkpoint(),
                "settings": self.settings,
                "original_rate": self.original_rate,
                "owners_initial": self.owners,
                "owners_final": self.owner_identity(),
                "phase_events": self.phases,
                "remaining_phases": self.remaining_phases,
                "captures": self.captures,
                "actions": self.actions,
                "error": error,
                "cleanup_errors": cleanup,
                "capture_operation_pending": self.pending_capture,
                "accepted_elapsed_s": self.r.snapshot["et"] - self.initial["et"],
                "wall_elapsed_s": self.clock() - self.started,
                "activity": {"path": str(self.r.activity.path), "start_offset": self.activity_start, "end_offset": self.r.activity.path.stat().st_size},
                "inputs": {"path": str(self.out / "inputs.json"), "sha256": sha256(self.out / "inputs.json")},
                "checkpoints": {"path": str(self.csv_path), "sha256": sha256(self.csv_path) if self.csv_path.exists() else None},
                "qualification": "native continuation only from the recorded initial phase; no reset, teleport, independent trajectory validation, measured inspection coverage, full mission or application-film acceptance claimed",
            }
            atomic_json(self.out / "result.json", result)
            self.r.native_encounter_validation.update(status=result["status"], result=str(self.out / "result.json"))
            self.r.activity.emit(
                "validation.encounter.completed",
                status=result["status"],
                path=str(self.out / "result.json"),
                initial_phase=self.initial["phase"],
                final_phase=result["final"]["phase"],
                physical_status=result["final"]["status"],
            )
        return {"status": result["status"], "path": str(self.out / "result.json"), "sha256": sha256(self.out / "result.json")}


def start_native_continuation(configuration, runtime=None):
    """Schedule the native continuation and expose retained progress on the runtime."""
    import omni.kit.app

    if runtime is None:
        from .runtime import Runtime

        runtime = Runtime.active_instance
    previous = getattr(runtime, "native_encounter_validation_task", None)
    if previous is not None and not previous.done():
        raise RuntimeError("native encounter continuation is already active")
    out = runtime.root / "outputs/validation/native_encounter" / runtime.session / uuid.uuid4().hex
    validator = NativeEncounterContinuation(runtime, configuration, out, omni.kit.app.get_app().next_update_async)
    runtime.native_encounter_validation = {
        "status": "scheduled",
        "directory": str(out),
        "progress": str(out / "progress.json"),
        "result": str(out / "result.json"),
        "initial_phase": validator.initial["phase"],
        "requested_rate_s_s": validator.settings["rate"],
    }
    runtime.native_encounter_validation_task = runtime.track_task(validator.run(), "native_encounter_continuation")
    return dict(runtime.native_encounter_validation)


def fixed_body(engineering, resources):
    """Mass and centre of the dry vehicle plus every store that does not deplete in proximity flight, read from the recorded resources so nothing is assumed full."""
    mass = float(engineering["dry"]["mass_kg"])
    moment = mass * np.asarray(engineering["dry"]["center_of_mass_body_m"], float)
    for name, store in engineering.get("stores", {}).items():
        if name == "nitrogen_kg":
            continue
        if name not in resources:
            raise ValueError(f"recorded resources lack the declared store {name}")
        level = float(resources[name])
        if not np.isfinite(level) or not 0 <= level <= store["initial_kg"]:
            raise ValueError(f"recorded {name} lies outside the declared budget")
        mass += level
        moment = moment + level * np.asarray(store["center_m"], float)
    return mass, moment / mass


def actuator_resource_residuals(initial, steps, engineering, parameters, duration):
    """Reconstruct nozzle loads and resource balances without calling the encounter solver."""
    if not steps or not np.isfinite(duration) or duration <= 0:
        raise ValueError("budget audit requires a positive nonempty interval")
    h = duration / len(steps)
    propulsion = engineering["propulsion"]
    fixed_mass, fixed_center = fixed_body(engineering, initial["resources"])
    rows = [initial, *steps]
    for row in rows:
        if any(row["resources"].get(name) != initial["resources"].get(name) for name in engineering.get("stores", {}) if name != "nitrogen_kg"):
            raise ValueError("a store other than the cold gas changed during proximity flight")
    fuel = np.asarray([row["resources"]["propellant_kg"] for row in rows])
    energy = np.asarray([row["resources"]["battery_energy_j"] for row in rows])
    fractions = np.asarray([row["actuators"]["thruster_fraction"] for row in steps])
    nozzles = propulsion["thrusters"]
    if fractions.shape != (len(steps), len(nozzles)) or not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1)):
        raise ValueError("invalid actual valve duty")
    force = (
        fractions[:, :, None]
        * np.asarray([row["maximum_thrust_n"] for row in nozzles])[None, :, None]
        * np.asarray([row["thrust_direction_body"] for row in nozzles])[None, :, :]
    )
    thrust_magnitude = fractions * np.asarray([row["maximum_thrust_n"] for row in nozzles])[None, :]
    standard_gravity = knob("OBS_ENCOUNTER_AUDIT_STANDARD_GRAVITY_M_S2", 9.80665)
    if not np.isfinite(standard_gravity) or standard_gravity <= 0:
        raise ValueError("invalid conventional gravity for budget audit")
    if (
        not np.isfinite(fuel).all()
        or not np.isfinite(energy).all()
        or np.any(fuel < 0)
        or np.any((energy < 0) | (energy > parameters["battery_capacity_wh"] * 3600))
    ):
        raise ValueError("invalid propellant or battery state")
    consumed = thrust_magnitude.sum(axis=1) * h / (propulsion["specific_impulse_s"] * standard_gravity)
    mid_fuel = (fuel[:-1] + fuel[1:]) / 2
    mid_mass = fixed_mass + mid_fuel
    center = (fixed_mass * fixed_center[None, :] + mid_fuel[:, None] * np.asarray(propulsion["propellant_center_m"])[None, :]) / mid_mass[:, None]
    lever = np.asarray([row["position_body_m"] for row in nozzles])[None, :, :] - center[:, None, :]
    omega = np.asarray([row["angular_velocity_body_rad_s"] for row in rows[:-1]])
    flow = thrust_magnitude / (propulsion["specific_impulse_s"] * standard_gravity)
    exit_spin = np.cross(omega[:, None, :], lever)
    transport_force = -np.sum(flow[:, :, None] * exit_spin, axis=1)
    transport_torque = -np.sum(flow[:, :, None] * np.cross(lever, exit_spin), axis=1)
    recorded = lambda key: np.asarray([row["actuators"][key] for row in steps])
    # the lamps the operator switched on are recorded per step; a record from before the lamp load carries none
    lamps = np.asarray([row["actuators"].get("lamp_load_w", 0.0) for row in steps], dtype=float)
    load = parameters["avionics_power_w"] + lamps + parameters["valve_power_each_w"] * fractions.sum(axis=1)
    expected_energy = np.clip(energy[:-1] + (recorded("solar_power_w") - load) * h, 0, parameters["battery_capacity_wh"] * 3600)
    expected = {
        "force_n": (recorded("actual_force_body_n"), force.sum(axis=1)),
        "torque_nm": (recorded("actual_torque_body_nm"), np.cross(lever, force).sum(axis=1)),
        "mass_flux_force_n": (recorded("mass_flux_force_body_n"), transport_force),
        "mass_flux_torque_nm": (recorded("mass_flux_torque_body_nm"), transport_torque),
        "consumed_fuel_kg": (recorded("fuel_consumed_kg"), consumed),
        "remaining_fuel_kg": (fuel[1:], fuel[:-1] - consumed),
        "mass_kg": (np.asarray([row["resources"]["mass_kg"] for row in steps]), fixed_mass + fuel[1:]),
        "load_power_w": (recorded("load_power_w"), load),
        "battery_energy_j": (energy[1:], expected_energy),
        "battery_fraction": (np.asarray([row["resources"]["battery_fraction"] for row in steps]), energy[1:] / (parameters["battery_capacity_wh"] * 3600)),
    }
    rtol = knob("OBS_ENCOUNTER_BUDGET_RTOL", 1e-10)
    result = {}
    if not np.isfinite(rtol) or rtol < 0:
        raise ValueError("invalid budget relative tolerance")
    for key, (actual, reference) in expected.items():
        if not np.isfinite(actual).all() or not np.isfinite(reference).all():
            raise ValueError(f"nonfinite budget evidence: {key}")
        absolute = knob("OBS_ENCOUNTER_BUDGET_ATOL_" + key.upper(), 1e-8 if key == "battery_energy_j" else 1e-12)
        if not np.isfinite(absolute) or absolute <= 0:
            raise ValueError(f"invalid budget absolute tolerance: {key}")
        delta = np.abs(actual - reference)
        allowed = absolute + rtol * np.abs(reference)
        flat = int(np.argmax(delta / allowed))
        index = np.unravel_index(flat, delta.shape)
        step_index = index[0]
        result[key] = {
            "maximum_absolute_residual": float(delta.max()),
            "maximum_tolerance_fraction": float((delta / allowed).max()),
            "exceeded_components": int(np.count_nonzero(delta > allowed)),
            "witness_step_id": steps[step_index]["step_id"],
            "absolute_tolerance": absolute,
            "relative_tolerance": rtol,
            "passed": bool(np.all(delta <= allowed)),
        }
    return result


def solar_disc_visibility(position, sun, occulter, sun_radius, occulter_radius):
    """Compute uniform angular-disc overlap without the dynamics shadow helper."""
    to_sun = np.asarray(sun) - position
    to_body = np.asarray(occulter) - position
    solar_distance = np.linalg.norm(to_sun, axis=-1)
    body_distance = np.linalg.norm(to_body, axis=-1)
    if np.any(solar_distance <= sun_radius) or sun_radius <= 0 or occulter_radius <= 0:
        raise ValueError("solar audit requires an external observer and positive source radii")
    alpha = np.arcsin(sun_radius / solar_distance)
    beta = np.arcsin(occulter_radius / np.maximum(body_distance, occulter_radius))
    separation = np.arctan2(np.linalg.norm(np.cross(to_sun, to_body), axis=-1), np.sum(to_sun * to_body, axis=-1))
    visible = np.ones_like(alpha)
    foreground = body_distance < solar_distance
    contained = foreground & (separation <= np.abs(alpha - beta))
    visible[contained] = 1.0 - np.minimum(1.0, (beta[contained] / alpha[contained]) ** 2)
    partial = foreground & ~contained & (separation < alpha + beta)
    a = alpha[partial]
    b = beta[partial]
    d = separation[partial]
    chord = (d * d + a * a - b * b) / (2 * d)
    height = np.sqrt(np.maximum(0.0, a * a - chord * chord))
    overlap = a * a * np.arccos(np.clip(chord / a, -1.0, 1.0)) + b * b * np.arccos(np.clip((d - chord) / b, -1.0, 1.0)) - d * height
    visible[partial] = np.clip(1.0 - overlap / (np.pi * a * a), 0.0, 1.0)
    visible[body_distance <= occulter_radius] = 0.0
    return visible


def solar_environment_residuals(initial, steps, engineering, parameters, left, right):
    """Reconstruct incident solar input from retained midpoint geometry and mass."""
    count = len(steps)
    duration = float(right["et"] - left["et"])
    if not count or not np.isfinite(duration) or duration <= 0 or initial["et"] != left["et"] or steps[-1]["et"] != right["et"]:
        raise ValueError("solar audit requires one complete positive accepted interval")
    if left["branch"] != right["branch"] or left["constants"] != right["constants"] or left["target"]["name"] != right["target"]["name"]:
        raise ValueError("solar audit environment identity changed")
    bodies = left["gravitating_bodies"]
    end_bodies = right["gravitating_bodies"]
    if [(b["name"], b["radius_m"], b["gm_m3_s2"]) for b in bodies] != [(b["name"], b["radius_m"], b["gm_m3_s2"]) for b in end_bodies]:
        raise ValueError("solar audit source identity changed")
    names = [body["name"] for body in bodies]
    if names.count("Sun") != 1:
        raise ValueError("solar audit requires one finite Sun")
    h = duration / count
    elapsed = (left["et"] + (np.arange(count) + 0.5) * h) - left["et"]
    rows = [initial, *steps]
    a = np.asarray([left["target"]["state"]] + [b["state"] for b in bodies], dtype=float)
    b = np.asarray([right["target"]["state"]] + [b["state"] for b in end_bodies], dtype=float)
    origins = a[None, :, :3] + CubicHermiteSpline(
        [0.0, duration], np.stack((np.zeros_like(a[:, :3]), b[:, :3] - a[:, :3])), np.stack((a[:, 3:], b[:, 3:])), axis=0
    )(elapsed)
    relative = np.asarray([row["relative_com_state"] for row in rows[:-1]], dtype=float)
    rotations = (
        np.asarray([row["body_to_inertial"] for row in rows[:-1]], dtype=float)
        @ Rotation.from_rotvec(np.asarray([row["angular_velocity_body_rad_s"] for row in rows[:-1]]) * h / 2).as_matrix()
    )
    position = origins[:, 0] + relative[:, :3] + relative[:, 3:] * h / 2
    sun_index = names.index("Sun")
    sun = origins[:, sun_index + 1]
    sun_radius = bodies[sun_index]["radius_m"]
    displacement = position - sun
    distance = np.linalg.norm(displacement, axis=1)
    direction = displacement / distance[:, None]
    illumination = np.ones(count)
    for index, body in enumerate(bodies):
        if body["name"] != "Sun":
            illumination = np.minimum(illumination, solar_disc_visibility(position, sun, origins[:, index + 1], sun_radius, body["radius_m"]))
    if np.any(distance <= sun_radius):
        raise ValueError("solar audit observer lies inside the Sun")
    fuel = np.asarray([row["resources"]["propellant_kg"] for row in rows])
    mid_fuel = (fuel[:-1] + fuel[1:]) / 2
    fixed_mass, fixed_center = fixed_body(engineering, rows[0]["resources"])
    mass = fixed_mass + mid_fuel
    if np.any(mass <= 0) or np.any(fuel < 0):
        raise ValueError("solar audit requires physical vehicle mass")
    center = (fixed_mass * fixed_center[None, :] + mid_fuel[:, None] * np.asarray(engineering["propulsion"]["propellant_center_m"])[None, :]) / mass[:, None]
    dimensions = np.diff(engineering["body_bounds_m"], axis=0)[0]
    face_areas = np.array([dimensions[1] * dimensions[2], dimensions[0] * dimensions[2], dimensions[0] * dimensions[1]])
    body_direction = np.einsum("nji,nj->ni", rotations, direction)
    area = np.sum((np.maximum(body_direction, 0.0) + np.maximum(-body_direction, 0.0)) * face_areas, axis=1)
    constants = left["constants"]
    flux = constants["solar_irradiance_w_m2"] * (constants["au_m"] / distance) ** 2
    force = direction * (illumination * flux * parameters["srp_reflectivity"] * area / constants["speed_of_light_m_s"])[:, None]
    pressure_center = np.asarray(engineering["body_bounds_m"]).mean(axis=0)
    torque = np.cross(pressure_center - center, np.einsum("nji,nj->ni", rotations, force))
    # independent vectorized array model: wings drive about +Z toward the Sun's XY projection within the hinge limit, either face lit; fixed rear arrays face body -Y
    sun_body = -body_direction
    drive_limit = float(parameters.get("solar_array_drive_limit_rad", 0.0))
    theta = np.arctan2(-sun_body[:, 0], sun_body[:, 1])
    theta = np.where(theta > np.pi / 2, theta - np.pi, theta)
    theta = np.where(theta < -np.pi / 2, theta + np.pi, theta)
    theta = np.where(np.hypot(sun_body[:, 0], sun_body[:, 1]) < 1e-12, 0.0, np.clip(theta, -drive_limit, drive_limit))
    wing_cosine = np.abs(-np.sin(theta) * sun_body[:, 0] + np.cos(theta) * sun_body[:, 1])
    rear_cosine = np.maximum(0.0, -sun_body[:, 1])
    array_area = parameters["solar_panel_area_each_m2"] * int(parameters.get("solar_panel_count", 1)) * wing_cosine + float(
        parameters.get("solar_rear_array_area_each_m2", 0.0)
    ) * int(parameters.get("solar_rear_array_count", 0)) * rear_cosine
    power = illumination * flux * parameters["solar_cell_efficiency"] * array_area
    expected = {
        "srp_acceleration_m_s2": force / mass[:, None],
        "srp_torque_body_nm": torque,
        "solar_power_w": power,
        "illuminated_solar_fraction": illumination,
    }
    rtol = knob("OBS_ENCOUNTER_SOLAR_AUDIT_RTOL", 1e-10)
    result = {}
    if not np.isfinite(rtol) or rtol < 0:
        raise ValueError("invalid solar audit relative tolerance")
    for key, reference in expected.items():
        actual = np.asarray([row["actuators"][key] for row in steps])
        absolute = knob("OBS_ENCOUNTER_SOLAR_AUDIT_ATOL_" + key.upper(), 1e-8 if key == "solar_power_w" else 1e-12)
        if not np.isfinite(absolute) or absolute <= 0 or not np.isfinite(reference).all() or actual.shape != reference.shape or not np.isfinite(actual).all():
            raise ValueError(f"invalid solar audit evidence or tolerance: {key}")
        delta = np.abs(actual - reference)
        allowed = absolute + rtol * np.abs(reference)
        index = np.unravel_index(int(np.argmax(delta / allowed)), delta.shape)
        result[key] = {
            "maximum_absolute_residual": float(delta.max()),
            "maximum_tolerance_fraction": float((delta / allowed).max()),
            "exceeded_components": int(np.count_nonzero(delta > allowed)),
            "witness_step_id": steps[index[0]]["step_id"],
            "absolute_tolerance": absolute,
            "relative_tolerance": rtol,
            "passed": bool(np.all(delta <= allowed)),
        }
    return {
        "quantities": result,
        "regimes": {
            "full_sun_steps": int(np.count_nonzero(illumination == 1.0)),
            "penumbra_steps": int(np.count_nonzero((illumination > 0) & (illumination < 1))),
            "umbra_steps": int(np.count_nonzero(illumination == 0.0)),
        },
        "phase_steps": {phase: sum(row["phase"] == phase for row in steps) for phase in {row["phase"] for row in steps}},
    }


def audit_solar_environment(trial, directory, receipt_audit):
    """Resume a source-bound all-step solar audit after retained receipt verification."""
    trial = Path(trial).resolve()
    directory = Path(directory).resolve()
    audit_path = Path(receipt_audit).resolve()
    source_audit = json.loads(audit_path.read_text())
    inputs = json.loads((trial / "inputs.json").read_text())
    if (
        source_audit["status"] != "verified"
        or Path(source_audit["trial"]).resolve() != trial
        or source_audit["input_sha256"] != sha256(trial / "inputs.json")
        or sha256(source_audit["terminal"]["path"]) != source_audit["terminal"]["sha256"]
    ):
        raise ValueError("solar audit requires unchanged verified trial and terminal receipt")
    controls = {
        name: knob(name, default)
        for name, default in [
            ("OBS_ENCOUNTER_SOLAR_AUDIT_RTOL", 1e-10),
            *[
                (f"OBS_ENCOUNTER_SOLAR_AUDIT_ATOL_{key.upper()}", 1e-8 if key == "solar_power_w" else 1e-12)
                for key in ("srp_acceleration_m_s2", "srp_torque_body_nm", "solar_power_w", "illuminated_solar_fraction")
            ],
        ]
    }
    identity = {
        "schema": "observatory-encounter-solar-audit-inputs-v1",
        "trial": str(trial),
        "trial_inputs_sha256": sha256(trial / "inputs.json"),
        "receipt_audit": str(audit_path),
        "receipt_audit_sha256": sha256(audit_path),
        "auditor_sha256": sha256(__file__),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "controls": controls,
    }
    directory.mkdir(parents=True, exist_ok=True)
    input_path = directory / "inputs.json"
    if input_path.exists():
        if json.loads(input_path.read_text()) != identity:
            raise ValueError("solar audit resume identity changed; use a new directory")
    else:
        atomic_json(input_path, identity)
    checkpoint_path = directory / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {"inputs_sha256": sha256(input_path), "chunks": {}}
    if checkpoint["inputs_sha256"] != sha256(input_path):
        raise ValueError("solar audit checkpoint inputs differ")
    chunks = checkpoint["chunks"]
    chunk_dir = directory / "intervals"
    chunk_dir.mkdir(exist_ok=True)
    maxima = {}
    regimes = {}
    phases = {}
    csv_rows = []
    previous = None
    left = None
    started = time.perf_counter()
    last_heartbeat = started
    hits = 0
    computed = 0
    print(
        f"Solar environment audit start trial={trial} receipts={len(source_audit['intervals'])} cached_intervals={len(chunks)} output={directory}", flush=True
    )
    try:
        for manifest in source_audit["intervals"]:
            path = Path(manifest["path"]).resolve()
            if path.parent != trial / "intervals" or sha256(path) != manifest["sha256"]:
                raise ValueError("solar audit receipt path or bytes changed")
            receipt = json.loads(path.read_text())
            if receipt["source"] != source_audit["source"]:
                raise ValueError("solar audit solver source changed")
            if receipt["initialization"]:
                if previous is not None:
                    raise ValueError("solar audit refuses repeated initialization")
                core_path = path.with_suffix(".checkpoint.json")
                core_record = json.loads(core_path.read_text())
                core = core_record["core"]
                if (
                    core_record["receipt_sha256"] != manifest["sha256"]
                    or hashlib.sha256(json.dumps(core, sort_keys=True, allow_nan=False).encode()).hexdigest() != receipt["checkpoint_core_sha256"]
                ):
                    raise ValueError("solar audit initial checkpoint differs")
                engineering = core["engineering"]
                parameters = effective_parameters(engineering, core["config"])
                if (
                    core["config"] != inputs["configuration"]
                    or hashlib.sha256(json.dumps(engineering, sort_keys=True).encode()).hexdigest() != source_audit["source"]["engineering_sha256"]
                ):
                    raise ValueError("solar audit vehicle or configuration identity differs")
                previous = receipt["state"]
                left = receipt["environment"]
                continue
            if previous is None:
                raise ValueError("solar audit requires accepted initial state")
            key = manifest["sha256"]
            chunk = chunk_dir / (key + ".json")
            if key in chunks:
                if not chunk.exists() or sha256(chunk) != chunks[key]:
                    raise ValueError("solar audit cached interval changed")
                residuals = json.loads(chunk.read_text())
                hits += 1
            else:
                residuals = solar_environment_residuals(previous, receipt["physics_steps"], engineering, parameters, left, receipt["environment"])
                atomic_json(chunk, residuals)
                chunks[key] = sha256(chunk)
                atomic_json(checkpoint_path, {"inputs_sha256": sha256(input_path), "chunks": chunks})
                computed += 1
            for key, value in residuals["quantities"].items():
                csv_rows.append({"receipt": str(path), "receipt_sha256": manifest["sha256"], "quantity": key, **value})
                if key not in maxima:
                    maxima[key] = {**value, "witness_receipt": str(path)}
                else:
                    entry = maxima[key]
                    entry["exceeded_components"] += value["exceeded_components"]
                    entry["passed"] &= value["passed"]
                    entry["maximum_absolute_residual"] = max(entry["maximum_absolute_residual"], value["maximum_absolute_residual"])
                    if value["maximum_tolerance_fraction"] > entry["maximum_tolerance_fraction"]:
                        entry.update(
                            maximum_tolerance_fraction=value["maximum_tolerance_fraction"], witness_step_id=value["witness_step_id"], witness_receipt=str(path)
                        )
            for key, value in residuals["regimes"].items():
                regimes[key] = regimes.get(key, 0) + value
            for key, value in residuals["phase_steps"].items():
                phases[key] = phases.get(key, 0) + value
            previous = receipt["state"]
            left = receipt["environment"]
            if time.perf_counter() - last_heartbeat >= knob("OBS_ENCOUNTER_AUDIT_HEARTBEAT_S", 10.0):
                pulse = {
                    "step_id": previous["step_id"],
                    "wall_elapsed_s": time.perf_counter() - started,
                    "cached_intervals": hits,
                    "computed_intervals": computed,
                    "failed_quantities": [key for key, value in maxima.items() if not value["passed"]],
                }
                atomic_json(directory / "progress.json", pulse)
                print(f"Solar environment audit progress {pulse}", flush=True)
                last_heartbeat = time.perf_counter()
        if previous["step_id"] != source_audit["step_count"] or sum(regimes.values()) != source_audit["step_count"]:
            raise ValueError("solar audit did not cover every retained physical step")
        latest = json.loads((trial / "intervals/latest.json").read_text())
        if latest["step_id"] != previous["step_id"] or latest["sha256"] != source_audit["intervals"][-1]["sha256"]:
            raise ValueError("solar audit trial changed while reading")
        csv_path = directory / "residuals.csv"
        temporary = csv_path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(csv_path)
        result = {
            "schema": "observatory-encounter-solar-audit-v1",
            "status": "passed" if all(value["passed"] for value in maxima.values()) else "failed",
            "created_utc": utc(),
            "step_count": previous["step_id"],
            "physical_duration_s": source_audit["physical_duration_s"],
            "quantities": maxima,
            "illumination_regimes": regimes,
            "phase_steps": phases,
            "cached_intervals": hits,
            "computed_intervals": computed,
            "inputs": {"path": str(input_path), "sha256": sha256(input_path)},
            "csv": {"path": str(csv_path), "sha256": sha256(csv_path)},
            "runtime_job_id": os.environ.get("SLURM_JOB_ID"),
            "references": {"radiation_pressure": "https://ntrs.nasa.gov/api/citations/19720023166/downloads/19720023166.pdf"},
            "qualification": "independent algebraic SRP, pressure torque, opposing-panel solar power and uniform angular-disc eclipse reconstruction at every retained midpoint; retained environment and pose inputs, engineering box/reflection/panel assumptions, no independent trajectory or timestep convergence, no target self-shadowing or flight/sensor acceptance",
        }
        atomic_json(directory / "result.json", result)
        print(f"Solar environment audit complete status={result['status']} steps={result['step_count']} output={directory}", flush=True)
        return result
    except BaseException as exc:
        atomic_json(
            directory / "failure.json",
            {
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "last_verified_step": None if previous is None else previous["step_id"],
                "checkpoint": str(checkpoint_path),
            },
        )
        raise


def audit_actuator_resources(trial, directory):
    """Audit every retained physical step against independent force and resource equations."""
    trial = Path(trial).resolve()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    source_audit = audit_trial(trial, directory / "receipt_integrity")
    inputs = json.loads((trial / "inputs.json").read_text())
    previous = None
    engineering = None
    rows = []
    maxima = {}
    started = time.perf_counter()
    last_heartbeat = started
    checkpoints = {}
    for path in (trial / "intervals").glob("*.checkpoint.json"):
        record = json.loads(path.read_text())
        checkpoints[record["receipt"]] = {"path": path, "core": record["core"]} if record["core"]["step_id"] == 0 else {"path": path}
    try:
        for manifest in source_audit["intervals"]:
            path = Path(manifest["path"])
            if sha256(path) != manifest["sha256"]:
                raise ValueError("retained receipt changed after integrity audit")
            receipt = json.loads(path.read_text())
            if receipt["initialization"]:
                previous = receipt["state"]
                core = checkpoints[str(path)]["core"]
                engineering = core["engineering"]
                parameters = effective_parameters(engineering, core["config"])
                engineering_digest = hashlib.sha256(json.dumps(engineering, sort_keys=True).encode()).hexdigest()
                if engineering_digest != source_audit["source"]["engineering_sha256"]:
                    raise ValueError("engineering source differs from retained solver identity")
                if core["config"] != inputs["configuration"]:
                    raise ValueError("initial checkpoint and trial configuration differ")
                continue
            residuals = actuator_resource_residuals(previous, receipt["physics_steps"], engineering, parameters, receipt["state"]["et"] - previous["et"])
            for key, value in residuals.items():
                rows.append({"receipt": str(path), "receipt_sha256": manifest["sha256"], "quantity": key, **value})
                if key not in maxima:
                    maxima[key] = {**value, "witness_receipt": str(path)}
                else:
                    entry = maxima[key]
                    entry["exceeded_components"] += value["exceeded_components"]
                    entry["passed"] &= value["passed"]
                    entry["maximum_absolute_residual"] = max(entry["maximum_absolute_residual"], value["maximum_absolute_residual"])
                    if value["maximum_tolerance_fraction"] > entry["maximum_tolerance_fraction"]:
                        entry.update(
                            maximum_tolerance_fraction=value["maximum_tolerance_fraction"], witness_step_id=value["witness_step_id"], witness_receipt=str(path)
                        )
            previous = receipt["state"]
            if time.perf_counter() - last_heartbeat >= knob("OBS_ENCOUNTER_AUDIT_HEARTBEAT_S", 10.0):
                print(
                    f"Actuator budget audit progress step_id={previous['step_id']} wall_elapsed_s={time.perf_counter() - started} failed_quantities={[k for k, v in maxima.items() if not v['passed']]}",
                    flush=True,
                )
                last_heartbeat = time.perf_counter()
        csv_path = directory / "residuals.csv"
        temporary = csv_path.with_suffix(".csv.tmp")
        with temporary.open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(csv_path)
        result = {
            "schema": "observatory-encounter-actuator-budget-audit-v1",
            "status": "passed" if all(v["passed"] for v in maxima.values()) else "failed",
            "created_utc": utc(),
            "trial": str(trial),
            "step_count": source_audit["step_count"],
            "physical_duration_s": source_audit["physical_duration_s"],
            "quantities": maxima,
            "solver_source": source_audit["source"],
            "engineering_sha256": engineering_digest,
            "configuration": inputs["configuration"],
            "auditor_implementation_sha256": sha256(__file__),
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "job_id": os.environ.get("SLURM_JOB_ID")},
            "receipt_audit": {"path": str(directory / "receipt_integrity/result.json"), "sha256": sha256(directory / "receipt_integrity/result.json")},
            "csv": {"path": str(csv_path), "sha256": sha256(csv_path)},
            "references": {
                "specific_impulse": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/specific-impulse/",
                "standard_gravity": "https://www.bipm.org/en/committees/cg/cgpm/3-1901/resolution-2",
                "standard_gravity_m_s2": knob("OBS_ENCOUNTER_AUDIT_STANDARD_GRAVITY_M_S2", 9.80665),
            },
            "qualification": "independent algebraic nozzle-wrench, co-rotating exhaust and fuel/load/battery balances on every retained step; uses recorded solar input, not independent irradiance; no independent trajectory reintegration, timestep convergence, flight qualification or sensor acceptance",
        }
        atomic_json(directory / "result.json", result)
        print(f"Actuator budget audit complete status={result['status']} step_count={source_audit['step_count']} output={directory}", flush=True)
        return result
    except BaseException as exc:
        atomic_json(
            directory / "failure.json",
            {"error": str(exc), "traceback": traceback.format_exc(), "last_verified_step": None if previous is None else previous["step_id"]},
        )
        raise


def audit_trial(trial, directory):
    """Verify retained intervals and count physical and camera-valid durations independently."""
    trial = Path(trial).resolve()
    directory = Path(directory).resolve()
    terminal = trial / "result.json"
    if not terminal.exists():
        terminal = trial / "failure.json"
    if not terminal.exists():
        raise ValueError("receipt audit requires a retained terminal trial result")
    inputs = json.loads((trial / "inputs.json").read_text())
    terminal_record = json.loads(terminal.read_text())
    latest_path = trial / "intervals/latest.json"
    latest_digest = sha256(latest_path)
    if terminal_record.get("input_manifest_sha256", sha256(trial / "inputs.json")) != sha256(trial / "inputs.json"):
        raise ValueError("terminal result input manifest hash differs")
    checkpoints = []
    for path in (trial / "intervals").glob("*.checkpoint.json"):
        checkpoint = json.loads(path.read_text())
        checkpoints.append((checkpoint["core"]["step_id"], path))
    checkpoints.sort(key=lambda row: row[0])
    if not checkpoints:
        raise ValueError("trial has no retained physical checkpoints")
    directory.mkdir(parents=True, exist_ok=False)
    temporary = directory / "intervals.csv.tmp"
    records = []
    phases = {}
    previous = None
    initial = None
    source = None
    fields = [
        "receipt",
        "receipt_sha256",
        "first_step_id",
        "last_step_id",
        "first_et",
        "last_et",
        "physical_duration_s",
        "camera_valid_s",
        "camera_sun_excluded_s",
        "camera_target_out_of_frame_s",
        "minimum_clearance_m",
        "minimum_swept_clearance_m",
        "maximum_relative_speed_m_s",
        "minimum_battery_fraction",
        "fuel_consumed_kg",
    ]
    total_fuel = 0.0
    minimum_clearance = float("inf")
    minimum_swept = float("inf")
    maximum_speed = 0.0
    minimum_battery = 1.0
    last_heartbeat = time.perf_counter()
    try:
        with temporary.open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for _, path in checkpoints:
                checkpoint = json.loads(path.read_text())
                receipt_path = Path(checkpoint["receipt"]).resolve()
                core = checkpoint["core"]
                if receipt_path.parent != (trial / "intervals").resolve():
                    raise ValueError("receipt escaped the trial interval directory")
                digest = sha256(receipt_path)
                if digest != checkpoint["receipt_sha256"]:
                    raise ValueError("physical interval receipt hash differs")
                receipt = json.loads(receipt_path.read_text())
                if hashlib.sha256(json.dumps(core, sort_keys=True, allow_nan=False).encode()).hexdigest() != receipt["checkpoint_core_sha256"]:
                    raise ValueError("physical checkpoint core hash differs")
                state = receipt["state"]
                if (
                    core["step_id"] != state["step_id"]
                    or core["et"] != state["et"]
                    or core["environment"] != receipt["environment"]
                    or core["identity"] != receipt["source"]
                ):
                    raise ValueError("checkpoint and interval identity differ")
                if source is None:
                    source = receipt["source"]
                if receipt["source"] != source:
                    raise ValueError("physical source changed within trial")
                if initial is None:
                    if not receipt["initialization"] or receipt["physics_steps"] or state["step_id"] != 0:
                        raise ValueError("trial does not begin at its explicit initialization")
                    initial = state
                    previous = {"step_id": state["step_id"], "et": state["et"]}
                    records.append({"path": str(receipt_path), "sha256": digest})
                    continue
                if receipt["initialization"] or not receipt["physics_steps"]:
                    raise ValueError("duplicate initialization or empty physical interval")
                start = dict(previous)
                row = {name: 0.0 for name in fields if name.endswith("_s") or name == "fuel_consumed_kg"}
                row.update(
                    receipt=str(receipt_path),
                    receipt_sha256=digest,
                    first_step_id=start["step_id"] + 1,
                    first_et=start["et"],
                    minimum_clearance_m=float("inf"),
                    minimum_swept_clearance_m=float("inf"),
                    maximum_relative_speed_m_s=0.0,
                    minimum_battery_fraction=1.0,
                )
                for step in receipt["physics_steps"]:
                    if step["step_id"] != previous["step_id"] + 1 or not np.isfinite(step["et"]) or step["et"] <= previous["et"]:
                        raise ValueError("physical steps have a gap, duplicate or nonmonotonic epoch")
                    dt = step["et"] - previous["et"]
                    safety = step["safety"]
                    resource = step["resources"]
                    fuel = step["actuators"]["fuel_consumed_kg"]
                    phase = step["phase"]
                    numeric = [
                        safety["surface_clearance_bound_m"],
                        safety["swept_origin_envelope_clearance_m"],
                        safety["relative_speed_m_s"],
                        resource["battery_fraction"],
                        resource["propellant_kg"],
                        fuel,
                    ]
                    if not np.isfinite(numeric).all() or fuel < 0:
                        raise ValueError("nonfinite physical evidence or negative fuel consumption")
                    valid = bool(safety["camera_sun_safe"] and safety["camera_target_center_in_frame"])
                    if valid != safety["camera_valid"]:
                        raise ValueError("camera-valid flag disagrees with retained optical conditions")
                    values = {
                        "physical_duration_s": dt,
                        "camera_valid_s": dt * valid,
                        "camera_sun_excluded_s": dt * (not safety["camera_sun_safe"]),
                        "camera_target_out_of_frame_s": dt * (not safety["camera_target_center_in_frame"]),
                    }
                    group = phases.setdefault(phase, dict.fromkeys(values, 0.0))
                    for key, value in values.items():
                        row[key] += value
                        group[key] += value
                    row["minimum_clearance_m"] = min(row["minimum_clearance_m"], numeric[0])
                    row["minimum_swept_clearance_m"] = min(row["minimum_swept_clearance_m"], numeric[1])
                    row["maximum_relative_speed_m_s"] = max(row["maximum_relative_speed_m_s"], numeric[2])
                    row["minimum_battery_fraction"] = min(row["minimum_battery_fraction"], numeric[3])
                    row["fuel_consumed_kg"] += fuel
                    previous = {"et": step["et"], "step_id": step["step_id"]}
                if previous["step_id"] != state["step_id"] or previous["et"] != state["et"]:
                    raise ValueError("interval endpoint differs from final physical step")
                row.update(last_step_id=previous["step_id"], last_et=previous["et"])
                writer.writerow(row)
                total_fuel += row["fuel_consumed_kg"]
                minimum_clearance = min(minimum_clearance, row["minimum_clearance_m"])
                minimum_swept = min(minimum_swept, row["minimum_swept_clearance_m"])
                maximum_speed = max(maximum_speed, row["maximum_relative_speed_m_s"])
                minimum_battery = min(minimum_battery, row["minimum_battery_fraction"])
                records.append({"path": str(receipt_path), "sha256": digest})
                if time.perf_counter() - last_heartbeat >= knob("OBS_ENCOUNTER_AUDIT_HEARTBEAT_S", 10.0):
                    print(
                        f"Encounter audit progress intervals={len(records)} step_id={previous['step_id']} physical_elapsed_s={previous['et'] - initial['et']}",
                        flush=True,
                    )
                    last_heartbeat = time.perf_counter()
            output.flush()
            os.fsync(output.fileno())
        latest = json.loads(latest_path.read_text())
        if sha256(latest_path) != latest_digest or latest["step_id"] != previous["step_id"] or latest["sha256"] != records[-1]["sha256"]:
            raise ValueError("trial changed during audit or latest pointer differs")
        terminal_state = terminal_record.get("final", terminal_record.get("last_accepted"))
        if terminal_state is not None and terminal_state != state:
            raise ValueError("terminal physical state differs from retained interval")
        fuel_error = abs(initial["resources"]["propellant_kg"] - state["resources"]["propellant_kg"] - total_fuel)
        if fuel_error > knob("OBS_ENCOUNTER_AUDIT_FUEL_TOLERANCE_KG", 1e-9):
            raise ValueError("integrated fuel pulses disagree with final resource state")
        csv_path = directory / "intervals.csv"
        temporary.replace(csv_path)
        result = {
            "schema": "observatory-encounter-audit-v1",
            "status": "verified",
            "created_utc": utc(),
            "trial": str(trial),
            "input_sha256": sha256(trial / "inputs.json"),
            "terminal": {"path": str(terminal), "sha256": sha256(terminal)},
            "source": source,
            "auditor_implementation_sha256": sha256(__file__),
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "job_id": os.environ.get("SLURM_JOB_ID")},
            "configuration": inputs["configuration"],
            "intervals": records,
            "step_count": previous["step_id"],
            "physical_duration_s": previous["et"] - initial["et"],
            "phase_durations": phases,
            "minimum_clearance_m": minimum_clearance,
            "minimum_swept_clearance_m": minimum_swept,
            "maximum_relative_speed_m_s": maximum_speed,
            "minimum_battery_fraction": minimum_battery,
            "fuel_consumed_kg": total_fuel,
            "fuel_balance_error_kg": fuel_error,
            "final_status": state["status"],
            "final_phase": state["phase"],
            "failed_interval_receipts": [str(p) for p in (trial / "intervals").glob("*.failure.json")],
            "csv": {"path": str(csv_path), "sha256": sha256(csv_path)},
            "qualification": "receipt integrity and recorded physics-step statistics only; camera-valid duration is not measured surface coverage or native sensor acceptance",
        }
        atomic_json(directory / "result.json", result)
        print(f"Encounter audit complete steps={previous['step_id']} final_status={state['status']} output={directory}", flush=True)
        return result
    except BaseException as exc:
        atomic_json(directory / "failure.json", {"error": str(exc), "traceback": traceback.format_exc(), "last_verified_step": previous})
        raise


def run(args):
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    fixture = json.loads(args.environment.read_text())
    native = json.loads(args.native_input.read_text())
    snapshot = native["snapshot"]
    if snapshot["branch"] != fixture["branch"] or snapshot["et"] != fixture["et"]:
        raise ValueError("native world fixture and environment differ")
    identity_path = args.attempt / "checkpoints" / snapshot["branch"] / "identity.json"
    identity = json.loads(identity_path.read_text())
    if sha256(identity_path) != fixture["provenance"]["branch_identity_sha256"]:
        raise ValueError("native orbital branch identity changed")
    config = resolved_config(json.loads(args.config.read_text()))
    engineering = json.loads(args.engineering.read_text())
    world = directory / "world"
    world.mkdir()
    (world / "inputs").symlink_to(args.attempt.resolve() / "inputs", target_is_directory=True)
    reference = Reference(world, identity["source_config"])
    physics = Propagator(reference, world, Activity(world))
    service = EncounterService(engineering, config, directory / "intervals")
    physics.branch = snapshot["branch"]
    physics.seed_et = snapshot["branch_seed_et"]
    physics.rtol = identity["rtol"]
    physics.atol = np.asarray(identity["atol"])
    physics.max_step = identity["max_step"]
    physics.mode = snapshot["mode"]
    physics.burns = identity["burns"]
    physics.checkpoints = {snapshot["et"]: (np.asarray(snapshot["states"]), np.asarray(snapshot["active"], bool))}
    if physics.mode != "dynamics":
        raise ValueError("physical encounter trial requires active target propagation")
    if physics.earth_harmonics.degree != fixture["earth_harmonics"]["degree"]:
        raise ValueError("CPU target and inspector harmonic degrees differ")
    for key, filename in [("solver_sha256", "dynamics.py"), ("reference_sha256", "ephemeris.py"), ("harmonics_sha256", "harmonics.py")]:
        if sha256(Path(__file__).with_name(filename)) != identity[key]:
            raise ValueError(f"CPU orbital source differs from native branch: {filename}")
    for relative, digest in identity["input_hashes"].items():
        if sha256(args.attempt / relative) != digest:
            raise ValueError(f"native orbital input changed: {relative}")
    radius = (
        np.linalg.norm(np.diff(fixture["target"]["bounds_body_m"], axis=0)[0] / 2)
        + np.linalg.norm(np.diff(engineering["body_bounds_m"], axis=0)[0] / 2)
        + config["parameters"]["survey_surface_clearance_m"]
    )
    p = config["parameters"]
    nominal = (
        2 * (p["initial_surface_clearance_m"] - p["survey_surface_clearance_m"]) / p["approach_speed_m_s"]
        + p["survey_angle_rad"] * radius / p["survey_speed_m_s"]
    )
    horizon = knob("OBS_ENCOUNTER_PILOT_DURATION_FACTOR", 4.0) * nominal
    inputs = {
        "schema": "observatory-encounter-trial-v1",
        "created_utc": utc(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "pid": os.getpid(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "spiceypy": spiceypy.__version__,
        "native_runtime": identity["runtime"],
        "configuration": config,
        "native_environment": str(args.environment),
        "native_environment_sha256": sha256(args.environment),
        "native_input_sha256": sha256(args.native_input),
        "engineering_sha256": sha256(args.engineering),
        "source": {str(path): sha256(path) for path in Path(__file__).parent.glob("*.py")},
        "simulation_horizon_s": horizon,
        "horizon_basis": "declared physical scenario bound derived from full approach, survey circumference and retreat times; not a wall-clock timeout",
        "qualification": "offline CPU continuation of the retained native branch, not rendered native acceptance",
        "gpu_requested": False,
    }
    atomic_json(directory / "inputs.json", inputs)
    started = time.perf_counter()
    last_heartbeat = started
    result = None
    try:
        result = service.initialize(fixture).result()
        first = result
        et = fixture["et"]
        atomic_json(directory / "initial.json", result)
        while result["status"] == "running" and et - fixture["et"] < horizon:
            et = min(fixture["et"] + horizon, et + p["maximum_environment_interval_s"])
            state = physics.propagate(et)
            state["force_budget"] = force_budget(physics, state)
            endpoint = environment(reference, state, fixture["target"]["name"], native["geometry"], fixture["provenance"])
            result = service.request_advance(endpoint).result()
            atomic_json(
                directory / "progress.json",
                {
                    "utc": utc(),
                    "wall_elapsed_s": time.perf_counter() - started,
                    "mission_elapsed_s": et - fixture["et"],
                    "result": result,
                    "world_evaluations": state["evaluations"],
                },
            )
            if time.perf_counter() - last_heartbeat >= knob("OBS_ENCOUNTER_PILOT_HEARTBEAT_S", 10.0):
                print(
                    f"Encounter trial progress mission_elapsed_s={et - fixture['et']} wall_elapsed_s={time.perf_counter() - started} phase={result['phase']} status={result['status']} clearance_m={result['safety']['surface_clearance_bound_m']} speed_m_s={result['safety']['relative_speed_m_s']} fuel_kg={result['resources']['propellant_kg']}",
                    flush=True,
                )
                last_heartbeat = time.perf_counter()
        evidence = result["evidence"]
        passed = (
            result["status"] == "complete"
            and evidence["minimum_clearance_m"] >= p["minimum_surface_clearance_m"]
            and evidence["maximum_relative_speed_m_s"] <= p["maximum_relative_speed_m_s"]
            and not evidence["force_closure_warning"]
        )
        output = {
            "status": "passed" if passed else "failed",
            "initial": first,
            "final": result,
            "wall_elapsed_s": time.perf_counter() - started,
            "mission_elapsed_s": et - fixture["et"],
            "qualification": "single development trial only; independent and multi-seed credibility gates remain open",
            "input_manifest_sha256": sha256(directory / "inputs.json"),
        }
        atomic_json(directory / "result.json", output)
        print(f"Encounter trial finished status={output['status']} phase={result['phase']} evidence={directory}", flush=True)
        return 0 if passed else 1
    except BaseException as exc:
        atomic_json(
            directory / "failure.json",
            {"error": str(exc), "traceback": traceback.format_exc(), "last_accepted": result, "wall_elapsed_s": time.perf_counter() - started},
        )
        raise
    finally:
        service.close().result()
        physics.close()


def main():
    parser = argparse.ArgumentParser()
    names = ("attempt", "environment", "native-input", "engineering", "config", "directory")
    for name in names:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--audit-trial", type=Path)
    parser.add_argument("--audit-actuator-resources", type=Path)
    parser.add_argument("--audit-solar-environment", type=Path)
    parser.add_argument("--receipt-audit", type=Path)
    parser.add_argument("--analytic-load-fixtures", action="store_true")
    parser.add_argument("--acceptance-source", type=Path)
    parser.add_argument("--trajectory-reference", type=Path)
    parser.add_argument("--reference-mode", choices=("independent", "midpoint"), default="independent")
    parser.add_argument("--step-divisor", type=int, default=knob("OBS_ENCOUNTER_REFERENCE_STEP_DIVISOR", 2))
    parser.add_argument("--reference-pilot", action="store_true")
    parser.add_argument("--compare-reference", type=Path)
    parser.add_argument("--midpoint-results", type=Path, nargs="+")
    args = parser.parse_args()
    if args.compare_reference:
        if args.directory is None or args.midpoint_results is None:
            parser.error("--compare-reference requires --midpoint-results and --directory")
        from observatory.encounter_reference import compare_trajectory_references

        compare_trajectory_references(args.compare_reference, args.midpoint_results, args.directory)
        return
    if args.trajectory_reference:
        if any(getattr(args, name) is None for name in ("receipt_audit", "acceptance_source", "directory")):
            parser.error("--trajectory-reference requires --receipt-audit, --acceptance-source and --directory")
        from observatory.encounter_reference import run_trajectory_reference

        try:
            run_trajectory_reference(
                args.trajectory_reference,
                args.receipt_audit,
                args.acceptance_source,
                args.directory,
                args.reference_mode,
                args.step_divisor,
                args.reference_pilot,
            )
        except BaseException as exc:
            atomic_json(
                args.directory / ("failure_" + uuid.uuid4().hex + ".json"),
                {
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "qualification": "preceding accepted comparison checkpoints retained; no native state changed",
                },
            )
            raise
        return
    if args.analytic_load_fixtures:
        if any(getattr(args, name) is None for name in ("engineering", "config", "environment", "acceptance_source", "directory")):
            parser.error("--analytic-load-fixtures requires --engineering, --config, --environment, --acceptance-source and --directory")
        result = analytic_load_fixtures(args.engineering, args.config, args.environment, args.acceptance_source, args.directory)
        sys.exit(0 if result["status"] == "passed" else 1)
    if args.audit_solar_environment:
        if args.directory is None or args.receipt_audit is None:
            parser.error("--audit-solar-environment requires --receipt-audit and --directory")
        result = audit_solar_environment(args.audit_solar_environment, args.directory, args.receipt_audit)
        sys.exit(0 if result["status"] == "passed" else 1)
    if args.audit_actuator_resources:
        if args.directory is None:
            parser.error("--audit-actuator-resources requires a new --directory")
        result = audit_actuator_resources(args.audit_actuator_resources, args.directory)
        sys.exit(0 if result["status"] == "passed" else 1)
    if args.audit_trial:
        if args.directory is None:
            parser.error("--audit-trial requires a new --directory")
        audit_trial(args.audit_trial, args.directory)
        return
    for name in names:
        if getattr(args, name.replace("-", "_")) is None:
            parser.error(f"physical trial requires --{name}")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
