"""G1-08 and G1-23 component fixtures for the inspector: inertia admissibility, thruster wrench signs, analytic zero-gravity, constant-force and constant-torque checks with timestep convergence, and the frame graph export."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

from observatory.veritas_asset import mass_properties, wrench_matrix

FIXTURE_SCHEMA = "inspector-physics-fixtures-v1"


def knob(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def inertia_admissibility(inertia: np.ndarray) -> dict[str, Any]:
    """Symmetric, positive definite, and principal moments satisfying the triangle inequalities."""
    tensor = np.asarray(inertia, dtype=float)
    symmetric = float(np.abs(tensor - tensor.T).max())
    eigenvalues = np.linalg.eigvalsh((tensor + tensor.T) / 2)
    a, b, c = sorted(float(v) for v in eigenvalues)
    return {"symmetric_residual": symmetric, "principal_kg_m2": [a, b, c], "positive_definite": a > 0, "triangle_inequality": a + b >= c, "admissible": symmetric < 1e-9 and a > 0 and a + b >= c}


def thruster_signs(engineering: dict[str, Any], center: np.ndarray) -> dict[str, Any]:
    """Every thruster has a unit thrust opposite its exhaust; the torque column equals r cross F about the given centre; the wrench spans six axes with a nonnegative allocation each way."""
    rows = []
    for row in engineering["propulsion"]["thrusters"]:
        thrust = np.asarray(row["thrust_direction_body"], dtype=float)
        exhaust = np.asarray(row["exhaust_direction_body"], dtype=float)
        position = np.asarray(row["position_body_m"], dtype=float)
        torque = np.cross(position - center, thrust)
        rows.append({"name": row["name"], "unit_thrust": bool(abs(np.linalg.norm(thrust) - 1) < 1e-9), "opposes_exhaust": bool(np.allclose(thrust, -exhaust)), "torque_about_com_nm_per_n": torque.tolist()})
    matrix = wrench_matrix(engineering, center)
    rank = int(np.linalg.matrix_rank(matrix))
    authority = {}
    for axis in range(6):
        for sign in (1.0, -1.0):
            target = np.zeros(6)
            target[axis] = sign
            result = linprog(np.ones(matrix.shape[1]), A_eq=matrix, b_eq=target, bounds=[(0, None)] * matrix.shape[1], method="highs")
            authority[f"{'FxFyFzTxTyTz'[2 * axis:2 * axis + 2]}{'+' if sign > 0 else '-'}"] = bool(result.success)
    return {"thrusters": rows, "wrench_rank": rank, "nonnegative_authority": authority, "all_signs_valid": all(r["unit_thrust"] and r["opposes_exhaust"] for r in rows) and rank == 6 and all(authority.values())}


def integrate_rigid_body(mass: float, inertia: np.ndarray, *, force_body: np.ndarray, torque_body: np.ndarray, duration: float, dt: float) -> dict[str, np.ndarray]:
    """Semi-implicit Euler for a free rigid body in zero gravity with constant body-frame force and torque; rotation is tracked as a quaternion."""
    steps = int(round(duration / dt))
    position = np.zeros(3)
    velocity = np.zeros(3)
    omega = np.zeros(3)
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    inertia_inv = np.linalg.inv(inertia)
    for _ in range(steps):
        rotation = quaternion_to_matrix(quaternion)
        acceleration = rotation @ force_body / mass
        velocity = velocity + acceleration * dt
        position = position + velocity * dt
        omega_dot = inertia_inv @ (torque_body - np.cross(omega, inertia @ omega))
        omega = omega + omega_dot * dt
        quaternion = integrate_quaternion(quaternion, omega, dt)
    return {"position": position, "velocity": velocity, "omega": omega, "quaternion": quaternion, "steps": steps}


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def integrate_quaternion(q: np.ndarray, omega_body: np.ndarray, dt: float) -> np.ndarray:
    angle = np.linalg.norm(omega_body) * dt
    if angle < 1e-15:
        return q
    axis = omega_body / np.linalg.norm(omega_body)
    dq = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])
    w1, v1 = q[0], q[1:]
    w2, v2 = dq[0], dq[1:]
    out = np.concatenate([[w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)])
    return out / np.linalg.norm(out)


def analytic_fixtures(engineering: dict[str, Any], *, duration_s: float, dt_s: float, force_n: float, torque_nm: float, tolerance: float) -> dict[str, Any]:
    """Zero-input, constant-force and constant-torque fixtures against closed forms at dt and dt/2."""
    mass_record = mass_properties(engineering, float(engineering["propulsion"]["initial_propellant_kg"]))
    mass = float(mass_record["mass_kg"])
    inertia = np.asarray(mass_record["inertia_com_body_kg_m2"], dtype=float)
    principal_axes = np.linalg.eigh((inertia + inertia.T) / 2)[1]
    results: dict[str, Any] = {"mass_kg": mass, "inertia_com_body_kg_m2": inertia.tolist(), "duration_s": duration_s, "dt_s": dt_s, "tolerance": tolerance}
    zero = integrate_rigid_body(mass, inertia, force_body=np.zeros(3), torque_body=np.zeros(3), duration=duration_s, dt=dt_s)
    results["zero_input"] = {"position_drift_m": float(np.linalg.norm(zero["position"])), "velocity_drift_m_s": float(np.linalg.norm(zero["velocity"])), "omega_drift_rad_s": float(np.linalg.norm(zero["omega"])), "passed": bool(np.linalg.norm(zero["position"]) == 0.0 and np.linalg.norm(zero["omega"]) == 0.0)}
    force = np.array([force_n, 0.0, 0.0])
    expected_v = force_n * duration_s / mass
    expected_x = 0.5 * force_n * duration_s**2 / mass
    rows = []
    for factor in (1.0, 0.5):
        sim = integrate_rigid_body(mass, inertia, force_body=force, torque_body=np.zeros(3), duration=duration_s, dt=dt_s * factor)
        rows.append({"dt_s": dt_s * factor, "velocity_m_s": float(sim["velocity"][0]), "position_m": float(sim["position"][0]), "velocity_error": abs(float(sim["velocity"][0]) - expected_v) / expected_v, "position_error": abs(float(sim["position"][0]) - expected_x) / expected_x})
    results["constant_force"] = {"force_n": force_n, "expected_velocity_m_s": expected_v, "expected_position_m": expected_x, "ladder": rows, "passed": all(r["velocity_error"] <= tolerance and r["position_error"] <= tolerance for r in rows), "converging": rows[1]["position_error"] <= rows[0]["position_error"] + 1e-12}
    torque_rows = []
    for k in range(3):
        axis = principal_axes[:, k]
        moment = float(axis @ inertia @ axis)
        expected_w = torque_nm * duration_s / moment
        ladder = []
        for factor in (1.0, 0.5):
            sim = integrate_rigid_body(mass, inertia, force_body=np.zeros(3), torque_body=axis * torque_nm, duration=duration_s, dt=dt_s * factor)
            measured = float(sim["omega"] @ axis)
            ladder.append({"dt_s": dt_s * factor, "omega_rad_s": measured, "error": abs(measured - expected_w) / expected_w, "off_axis_rad_s": float(np.linalg.norm(sim["omega"] - measured * axis))})
        torque_rows.append({"principal_axis": axis.tolist(), "moment_kg_m2": moment, "expected_omega_rad_s": expected_w, "ladder": ladder, "passed": all(r["error"] <= tolerance for r in ladder)})
    results["constant_torque"] = {"torque_nm": torque_nm, "axes": torque_rows, "passed": all(r["passed"] for r in torque_rows)}
    results["inertia"] = inertia_admissibility(inertia)
    results["thrusters"] = thruster_signs(engineering, np.asarray(mass_record["center_of_mass_body_m"]))
    results["passed"] = bool(results["zero_input"]["passed"] and results["constant_force"]["passed"] and results["constant_torque"]["passed"] and results["inertia"]["admissible"] and results["thrusters"]["all_signs_valid"])
    return results


def run_fixtures(engineering_path: Path, out_path: Path) -> dict[str, Any]:
    """Run every fixture on an engineering record with the documented knobs and write the receipt."""
    engineering = json.loads(Path(engineering_path).read_text(encoding="utf-8"))
    payload = analytic_fixtures(engineering, duration_s=knob("INSPECTOR_FIXTURE_DURATION_S", 60.0), dt_s=knob("INSPECTOR_FIXTURE_DT_S", 0.05), force_n=knob("INSPECTOR_FIXTURE_FORCE_N", 1.0), torque_nm=knob("INSPECTOR_FIXTURE_TORQUE_NM", 0.05), tolerance=knob("INSPECTOR_FIXTURE_TOLERANCE", 0.01))
    payload.update({"schema": FIXTURE_SCHEMA, "engineering": str(engineering_path), "engineering_schema": engineering.get("schema")})
    payload["exclusions"] = {"plume_half_angle_deg": engineering["propulsion"]["plume_half_angle_deg"], "camera_horizontal_fov_deg": float(np.degrees(engineering["camera"]["horizontal_fov_rad"])), "camera_vertical_fov_deg": float(np.degrees(engineering["camera"]["vertical_fov_rad"])), "camera_mounts": [m["name"] for m in engineering["camera"]["mounts"]]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[FIXTURES] engineering={engineering_path} passed={payload['passed']} force_err={payload['constant_force']['ladder'][0]['position_error']:.2e} torque_err_max={max(r['error'] for a in payload['constant_torque']['axes'] for r in a['ladder']):.2e} rank={payload['thrusters']['wrench_rank']} out={out_path}", flush=True)
    return payload


def frame_graph(engineering: dict[str, Any]) -> dict[str, Any]:
    """Frames of the inspector: body, articulation pivots, camera mounts and thruster heads, each with its parent and transform to the body frame."""
    frame = engineering["frame"]
    nodes = [{"name": "body", "parent": None, "description": f"vehicle body frame; {frame['optical_front']} optical front, {frame['right']} right, {frame['up_axis']} up, metres, origin {frame['origin']}", "translation_body_m": [0.0, 0.0, 0.0], "rotation_body": np.eye(3).tolist()}]
    for name, translation in (("LeftArmPivot", [-0.502, 0.0, 0.0]), ("RightArmPivot", [0.502, 0.0, 0.0]), ("CenterBusPivot", [0.0, 0.0, 0.0])):
        nodes.append({"name": name, "parent": "body", "description": "articulation pivot; rotateX:articulation authored on the prim, zero in the referenceH pose", "translation_body_m": translation, "rotation_body": np.eye(3).tolist()})
    for mount in engineering["camera"]["mounts"]:
        nodes.append({"name": f"camera/{mount['name']}", "parent": "CenterBusPivot", "description": "optical camera mount; camera_to_body_rotation maps camera axes (x right, y down, z optical) into the body frame", "translation_body_m": mount["position_body_m"], "rotation_body": mount["camera_to_body_rotation"], "optical_axis_body": mount["optical_axis_body"]})
    for thruster in engineering["propulsion"]["thrusters"]:
        parent = thruster["name"].split("/")[0]
        nodes.append({"name": f"thruster/{thruster['name']}", "parent": parent, "description": "cold-gas head; thrust opposes exhaust", "translation_body_m": thruster["position_body_m"], "thrust_direction_body": thruster["thrust_direction_body"], "exhaust_direction_body": thruster["exhaust_direction_body"]})
    if engineering.get("transfer_propulsion"):
        engine = engineering["transfer_propulsion"]["engine"]
        nodes.append({"name": f"engine/{engine['name']}", "parent": "CenterBusPivot", "description": "transfer engine on the aft bus face", "translation_body_m": engine["position_body_m"], "thrust_direction_body": engine["thrust_direction_body"], "exhaust_direction_body": engine["exhaust_direction_body"]})
    return {"schema": "inspector-frame-graph-v1", "frame": frame, "nodes": nodes, "center_of_mass_dry_body_m": engineering["dry"]["center_of_mass_body_m"], "center_of_mass_wet_body_m": engineering["initial_wet"]["center_of_mass_body_m"]}


def write_frame_graph(engineering_path: Path, out_dir: Path) -> tuple[Path, Path]:
    engineering = json.loads(Path(engineering_path).read_text(encoding="utf-8"))
    graph = frame_graph(engineering)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "frame_graph.json"
    json_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    lines = ["# Inspector Frame Graph", "", f"Body frame: {graph['frame']['optical_front']} optical front, {graph['frame']['right']} right, {graph['frame']['up_axis']} up, metres. Every node lists its parent and its translation in the body frame; rotations are row-major 3 by 3 matrices mapping child axes into body axes.", ""]
    for node in graph["nodes"]:
        extra = ""
        if "optical_axis_body" in node:
            extra = f" optical axis {node['optical_axis_body']}"
        if "thrust_direction_body" in node:
            extra = f" thrust {node['thrust_direction_body']}"
        lines.append(f"- **{node['name']}** (parent {node['parent']}): translation {[round(v, 4) for v in node['translation_body_m']]} m.{extra} {node['description']}")
    md_path = out_dir / "frame_graph.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[FRAME GRAPH] nodes={len(graph['nodes'])} json={json_path} md={md_path}", flush=True)
    return json_path, md_path
