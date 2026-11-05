"""G1-24 fault episodes v2: replays re-apply the operator commands the recording logged, and fault windows carry thrust, power and body force or torque without the retired attitude estimate bias family."""

from __future__ import annotations

import copy
import json
import os
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from dtlib.fault_episodes import STEP_FIELDS, encounter_chain, numeric_leaves, restore, sha256_file, survey_starts  # noqa: F401

FLIGHT_EVENTS = ("operator_move", "operator_turn", "operator_look", "operator_hold")


def operator_event_tol_s() -> float:
    """Match tolerance between a logged operator event time and the interval boundary it was issued at, env DT_IF_OPERATOR_EVENT_TOL_S, default 1e-6 s."""
    return float(os.environ.get("DT_IF_OPERATOR_EVENT_TOL_S", "1e-6"))


def reapply_operator(core, next_item: dict[str, Any], tol_s: float) -> list[dict[str, Any]]:
    """Set the command state of every operator event the recording logged at this interval boundary, read from the next retained checkpoint's event log."""
    logged = json.loads(next_item["checkpoint"].read_text(encoding="utf-8"))["core"]["event_log"]
    seen = {(float(ev["et"]), ev["event"]) for ev in core.event_log}
    applied = []
    for ev in logged:
        name = str(ev.get("event", ""))
        if not name.startswith("operator_") or abs(float(ev["et"]) - float(core.et)) > tol_s or (float(ev["et"]), name) in seen:
            continue
        if name == "operator_lamps":
            core.lamp_commands = dict.fromkeys(ev["lamps_on"], True)
        elif name == "operator_arrays":
            core.array_commands = {wing: copy.deepcopy(row) for wing, row in ev["wings"].items() if row["mode"] != "track"}
        elif name == "operator_track":
            core.track = copy.deepcopy(ev["track"])
            core.track_status = None
        elif name == "operator_resume":
            core.phase = ev["phase"]
            core.operator_waypoint_body = None
            core.operator_attitude_offset = np.eye(3)
        elif name in FLIGHT_EVENTS:
            if core.phase != "operator":
                core.operator_resume_phase = core.phase
                core.phase = "operator"
            core.operator_waypoint_body = np.asarray(ev["waypoint_target_body_m"], dtype=float)
            core.operator_attitude_offset = Rotation.from_rotvec(np.asarray(ev["attitude_offset_rotvec_rad"], dtype=float)).as_matrix()
        else:
            raise ValueError(f"no replay mapping for logged operator event {name}")
        core.event_log.append(copy.deepcopy(ev))
        applied.append(copy.deepcopy(ev))
    return applied


def fault_window(command: dict[str, Any] | None, core, start_et: float) -> dict[str, Any] | None:
    """The encounter fault window a temporal command defines from the episode start."""
    if command is None:
        return None
    window = {"start_et": start_et + float(command["onset_s"]), "end_et": start_et + float(command["onset_s"]) + float(command["duration_s"])}
    names = [row["name"] for row in core.engineering["propulsion"]["thrusters"]]
    family = command["family"]
    if family == "thrust_underperformance":
        if command["thruster"] not in names:
            raise ValueError(f"commanded thruster {command['thruster']} is not one of the vehicle's {len(names)} nozzles")
        scales = np.ones(len(names))
        scales[names.index(command["thruster"])] = float(command["thrust_scale"])
        window["thrust_scale"] = scales
    elif family == "power_deviation":
        window["extra_power_w"] = float(core.p["avionics_power_w"]) * (float(command["power_scale"]) - 1.0)
    elif family in ("propellant_leak", "body_force"):
        window["body_force_n"] = np.asarray(command["body_force_n"], dtype=float)
        window["body_torque_nm"] = np.asarray(command.get("body_torque_nm", [0.0, 0.0, 0.0]), dtype=float)
    else:
        raise ValueError(f"no encounter mapping for temporal family {family}")
    return window


def replay(chain: list[dict[str, Any]], start: int, horizon_s: float, fault: dict[str, Any] | None = None, compare_retained: bool = False) -> dict[str, Any]:
    """Advance a restored survey checkpoint through its retained interval environments, re-applying logged operator commands at each boundary, returning truth arrays and the largest difference from the recording when asked."""
    tol_s = operator_event_tol_s()
    core = restore(chain[start]["checkpoint"])
    core.fault = fault
    start_et = float(core.et)
    steps = {name: [] for name in STEP_FIELDS}
    largest, intervals, kernels, reapplied = 0.0, 0, set(), []
    for item in chain[start + 1:]:
        if core.et >= start_et + horizon_s - 1e-6:
            break
        reapplied.extend(reapply_operator(core, item, tol_s))
        receipt = json.loads(item["receipt"].read_text(encoding="utf-8"))
        core.advance(copy.deepcopy(receipt["environment"]))
        from observatory.encounter import LAST_INTEGRATION

        kernels.add(f"{LAST_INTEGRATION.get('kernel')}:{LAST_INTEGRATION.get('fallback_step')}")
        intervals += 1
        for row in core.interval_records:
            state = row["relative_com_state"]
            actuators = row["actuators"]
            steps["et"].append(row["et"])
            steps["relative_m"].append(state[:3])
            steps["velocity_m_s"].append(state[3:])
            steps["rotation"].append(row["body_to_inertial"])
            steps["omega_body"].append(row["angular_velocity_body_rad_s"])
            steps["battery_j"].append(row["resources"]["battery_energy_j"])
            steps["load_power_w"].append(actuators["load_power_w"])
            steps["solar_power_w"].append(actuators["solar_power_w"])
            steps["propellant_kg"].append(row["resources"]["propellant_kg"])
            steps["force_body_n"].append(actuators["actual_force_body_n"])
            steps["srp_inertial_m_s2"].append(actuators["srp_acceleration_m_s2"])
            steps["mass_kg"].append(row["resources"]["mass_kg"])
            steps["thrust_on"].append(actuators["thruster_fraction"])
        if compare_retained:
            replayed, kept = dict(numeric_leaves(core.state())), dict(numeric_leaves(receipt["state"]))
            for key in set(replayed) & set(kept):
                if replayed[key].shape == kept[key].shape and replayed[key].size:
                    largest = max(largest, float(np.max(np.abs(replayed[key] - kept[key]))))
        if core.status != "running":
            break
    arrays = {name: np.asarray(values, dtype=float) for name, values in steps.items()}
    return {"start_et": start_et, "end_et": float(core.et), "intervals": intervals, "steps": int(len(arrays["et"])), "status": core.status, "phase": core.phase,
            "reason": core.reason, "events": copy.deepcopy(core.event_log), "kernels": sorted(kernels), "largest_retained_difference": largest if compare_retained else None,
            "reapplied_operator_events": reapplied, "arrays": arrays, "camera_axis_body": list(core.engineering["camera"]["mounts"][0]["optical_axis_body"])}
