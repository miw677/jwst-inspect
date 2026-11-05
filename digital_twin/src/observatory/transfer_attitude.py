"""Propagate a qualified transfer command through finite source-geometry nitrogen pulses."""

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .common import atomic_json, knob, sha256, utc
from .state_provider import finite
from .transfer_dynamics import TransferArc, TransferEnvironment, parallel, quaternion_rate
from .veritas_transfer import PreparedVariableMount, TransferCandidate, digest, number, required_fields

SOURCE_SHA = sha256(__file__)


def numerical_contract():
    defaults = {
        "OBS_TRANSFER_RCS_AXIS_ATOL": 1e-12,
        "OBS_TRANSFER_POINTING_DEGENERACY": 1e-10,
        "OBS_TRANSFER_ARC_AXIS_TOL": 1e-10,
        "OBS_TRANSFER_PULSE_BOUND_ATOL": 1e-12,
        "OBS_TRANSFER_ALLOCATION_BOUND_ATOL": 1e-12,
        "OBS_TRANSFER_RCS_MASS_ATOL_KG": 1e-12,
        "OBS_TRANSFER_RCS_IMPULSE_ATOL_NS": 1e-10,
        "OBS_TRANSFER_RCS_MASS_GATE_KG": 1e-9,
    }
    return {key: number(knob(key, value), key, positive=True) for key, value in defaults.items()}


def cone_box_intersects(origin, axis, half_angle, bounds):
    """Screen the verified coordinate-axis nozzle family against complete conservative boxes."""
    axis = np.asarray(axis)
    bounds = np.asarray(bounds) - origin
    index = int(np.argmax(abs(axis)))
    other = [i for i in range(3) if i != index]
    if not np.allclose(abs(axis), np.eye(3)[index], rtol=0, atol=knob("OBS_TRANSFER_RCS_AXIS_ATOL", 1e-12)):
        raise ValueError("plume screen requires source-verified coordinate-axis nozzle")
    extent = float(np.max(bounds[:, index] * axis[index]))
    closest = np.maximum(np.maximum(bounds[0, other], -bounds[1, other]), 0.0)
    return extent > 0 and np.linalg.norm(closest) <= extent * np.tan(half_angle)


def nozzle_authority(mount):
    """Exclude self-impinging conservative cones without moving any supplied geometry."""
    geometry = mount.audit["geometry_inventory"]["geometry"] + [{"path": "transfer_package", "bounds_body_m": mount.audit["package_bounds_body_m"]}]
    for item in mount.request["additional_dry_components"]:
        center = np.asarray(item["center_body_m"])
        half = np.asarray(item["dimensions_m"]) / 2
        geometry.append({"path": item["name"], "bounds_body_m": np.array([center - half, center + half]).tolist()})
    gas = mount.candidate.engineering["propulsion"]
    angle = np.deg2rad(gas["plume_half_angle_deg"]["value"])
    rows = []
    if not 0 < angle < np.pi / 2:
        raise ValueError("invalid explicit plume half angle")
    for nozzle in gas["thrusters"]:
        path = nozzle["source_prim"]
        own = path.rsplit("/", 1)[0] if path.endswith("/Bell") else path
        box = np.asarray(next(row["bounds_body_m"] for row in geometry if row["path"] == path))
        axis = np.asarray(nozzle["exhaust_direction_body"])
        exit_point = box.mean(axis=0) + axis * (abs(axis) @ (box[1] - box[0]) / 2)
        conflicts = [
            row["path"]
            for row in geometry
            if row["path"] != own and not row["path"].startswith(own + "/") and cone_box_intersects(exit_point, axis, angle, row["bounds_body_m"])
        ]
        rows.append({"name": nozzle["name"], "exit_face_body_m": exit_point.tolist(), "enabled": not conflicts, "bounds_conflicts": conflicts})
    return {
        "rows": rows,
        "qualification": "Conservative infinite cone versus source AABBs from derived exit-face centers; own nozzle solid excluded; fixed articulation; no plume CFD, thermal/contamination certification or external-target exclusion.",
    }


def solar_rotation(thrust_body, panel_body, thrust_inertial, sun_inertial, previous):
    """Choose the free roll maximizing array projection while preserving the commanded thrust axis."""
    b = np.asarray(thrust_body)
    a = np.asarray(thrust_inertial)
    panel = np.asarray(panel_body)
    sun = np.asarray(sun_inertial)
    perpendicular = panel - (panel @ b) * b
    pnorm = np.linalg.norm(perpendicular)
    projected = sun - (sun @ a) * a
    snorm = np.linalg.norm(projected)
    tolerance = knob("OBS_TRANSFER_POINTING_DEGENERACY", 1e-10)
    if pnorm < tolerance:
        raise ValueError("array normal parallel to thrust axis leaves no solar-roll authority")
    body_y = perpendicular / pnorm
    if snorm < tolerance:
        projected = previous @ body_y
        projected -= (projected @ a) * a
        snorm = np.linalg.norm(projected)
        if snorm < tolerance:
            raise ValueError("degenerate solar roll requires an explicit reference attitude")
    inertial_y = projected / snorm
    choices = [
        np.column_stack((a, sign * inertial_y, np.cross(a, sign * inertial_y))) @ np.column_stack((b, body_y, np.cross(b, body_y))).T for sign in (1.0, -1.0)
    ]
    projections = [abs((rotation @ panel) @ sun) for rotation in choices]
    best = max(projections)
    eligible = [rotation for rotation, power in zip(choices, projections, strict=False) if best - power <= tolerance]
    return min(eligible, key=lambda rotation: Rotation.from_matrix(previous.T @ rotation).magnitude())


def pulse_shape(elapsed, pulse, ramp):
    """Return a finite cosine opening and derivative with a minimum full-open plateau."""
    time_in = elapsed - pulse["start_s"]
    plateau = pulse["plateau_s"]
    opening = derivative = 0.0
    if 0 < time_in < ramp:
        opening = 0.5 * (1 - np.cos(np.pi * time_in / ramp))
        derivative = 0.5 * np.pi / ramp * np.sin(np.pi * time_in / ramp)
    elif ramp <= time_in <= ramp + plateau:
        opening = 1.0
    elif ramp + plateau < time_in < 2 * ramp + plateau:
        phase = (time_in - ramp - plateau) / ramp
        opening = 0.5 * (1 + np.cos(np.pi * phase))
        derivative = -0.5 * np.pi / ramp * np.sin(np.pi * phase)
    return opening, derivative


def schedule_pulses(credit, pending, earliest, deadline, minimum, ramp, capacity):
    """Fit finite pulses within sampled electrical headroom while preserving deferred impulse."""
    credit = np.asarray(credit, dtype=float).copy()
    scheduled = []
    if capacity < 0 or int(capacity) != capacity or deadline <= earliest:
        raise ValueError("invalid pulse scheduling window or capacity")
    for nozzle in sorted(range(len(credit)), key=lambda i: (-credit[i], i)):
        if capacity == 0 or credit[nozzle] < minimum + ramp:
            continue
        occupied = list(pending) + scheduled
        boundaries = sorted(
            {
                earliest,
                deadline,
                *[edge for pulse in occupied for edge in (pulse["start_s"], pulse["start_s"] + pulse["plateau_s"] + 2 * ramp) if earliest < edge < deadline],
            }
        )
        start = None
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=False):
            middle = (left + right) / 2
            active = [pulse for pulse in occupied if pulse["start_s"] < middle < pulse["start_s"] + pulse["plateau_s"] + 2 * ramp]
            if len(active) >= capacity or any(pulse["nozzle"] == nozzle for pulse in active):
                start = None
                continue
            if start is None:
                start = left
            if right - start < minimum + 2 * ramp:
                continue
            plateau = min(credit[nozzle] - ramp, right - start - 2 * ramp)
            scheduled.append({"nozzle": nozzle, "start_s": float(start), "plateau_s": float(plateau)})
            credit[nozzle] -= plateau + ramp
            break
    return credit, scheduled


def variable_accelerations(mount, masses, nozzle_rates, nozzle_accelerations, exits, tanks, omega, force, torque):
    """Evaluate AAS 17-011 equations 19/35 for uniform fixed-center tanks and point exits."""
    rates = np.bincount(tanks, weights=nozzle_rates, minlength=2)
    second = np.bincount(tanks, weights=nozzle_accelerations, minlength=2)
    props = mount.at_resources(masses, rates, second)
    mass = props["mass_kg"]
    center = props["center_m"]
    offset = exits - mount.tank_centers[tanks]
    transport = 2 * np.sum(nozzle_rates[:, None] * np.cross(omega, offset), axis=0) + np.sum(nozzle_accelerations[:, None] * offset, axis=0)
    right = (force + transport) / mass - np.cross(omega, np.cross(omega, center))
    angular = (
        torque
        - np.cross(omega, props["origin_inertia_kg_m2"] @ omega)
        - props["origin_inertia_rate_kg_m2_s"] @ omega
        + sum(rate * parallel(point) @ omega for rate, point in zip(nozzle_rates, exits, strict=False))
    )
    alpha = np.linalg.solve(props["inertia_kg_m2"], angular - mass * np.cross(center, right))
    return right + np.cross(center, alpha), alpha, props


class CommandedTransferArc:
    """Apply delayed pulse-width commands without assigning physical attitude or angular rate."""

    def __init__(self, free_arc, controls):
        self.base = free_arc
        self.controls = copy.deepcopy(controls)
        self.mount = PreparedVariableMount(free_arc.mount.candidate, free_arc.mount.request)
        required_fields(
            controls,
            (
                "schema",
                "basis",
                "thrust_direction_eclipj2000",
                "control_period_s",
                "ramp_s",
                "attitude_gain_s2",
                "angular_rate_gain_s",
                "maximum_command_angular_rate_rad_s",
                "maximum_command_torque_nm",
                "maximum_angular_rate_rad_s",
                "allocation_torque_length_m",
                "valve_power_each_w",
                "nitrogen_reserve_kg",
                "pointing_tolerance_rad",
                "allocation_residual_limit",
                "checkpoint_s",
            ),
            "transfer attitude controls",
        )
        if controls["schema"] != "observatory-transfer-attitude-controls-v1" or not controls["basis"]:
            raise ValueError("qualified transfer controller required")
        self.target = finite(controls["thrust_direction_eclipj2000"], (3,), "inertial thrust command")
        if abs(np.linalg.norm(self.target) - 1) > knob("OBS_TRANSFER_ARC_AXIS_TOL", 1e-10):
            raise ValueError("thrust command must be a unit vector")
        for key in controls:
            if key.endswith(("_s", "_s2", "_nm", "_m", "_w", "_kg", "_rad", "_rad_s", "_limit")):
                number(controls[key], key, positive=key not in ("nitrogen_reserve_kg", "valve_power_each_w"))
        self.gas = copy.deepcopy(self.mount.candidate.engineering["propulsion"])
        self.authority = nozzle_authority(self.mount)
        self.enabled = np.array([row["enabled"] for row in self.authority["rows"]])
        self.nozzles = np.array([row["position_body_m"] for row in self.gas["thrusters"]])
        self.directions = np.array([row["thrust_direction_body"] for row in self.gas["thrusters"]])
        self.exit_faces = np.array([row["exit_face_body_m"] for row in self.authority["rows"]])
        self.exits = np.vstack((self.mount.exhaust_origin, self.exit_faces))
        self.tanks = np.r_[0, np.ones(len(self.nozzles), dtype=int)]
        self.exhaust_speed = self.gas["specific_impulse_s"] * self.mount.candidate.spec["standard_gravity_m_s2"]
        self.period = controls["control_period_s"]
        self.ramp = controls["ramp_s"]
        self.delay = self.gas["command_delay_s"]
        self.minimum = self.gas["minimum_on_time_s"]
        if (
            self.period <= 2 * self.ramp + self.minimum
            or self.delay < 0
            or not 0 <= controls["nitrogen_reserve_kg"] < free_arc.initial["proximity_nitrogen_kg"]
        ):
            raise ValueError("pulse slot or nitrogen reserve is infeasible")
        self.initial_values = np.r_[free_arc.initial_values, free_arc.initial["proximity_nitrogen_kg"], 0.0, 0.0]
        self.identity = {
            "base": free_arc.identity,
            "controls": self.controls,
            "authority": self.authority,
            "variable_mass": self.mount.variable_effective(),
            "source_sha256": SOURCE_SHA,
            "numerics": numerical_contract(),
            "model": "AAS17-011 fixed-center uniform tanks, ideal point nozzles, explicit cosine valve response; main flow pre-existing; no slosh, finite exit area or gravity gradient",
        }
        self.snapshot = digest(self.identity)
        self.numerical_snapshot = digest(free_arc.numerics)
        self.effective_snapshot = digest(self.effective())

    def effective(self):
        names = (
            "controls",
            "target",
            "gas",
            "authority",
            "enabled",
            "nozzles",
            "directions",
            "exit_faces",
            "exits",
            "tanks",
            "exhaust_speed",
            "period",
            "ramp",
            "delay",
            "minimum",
            "initial_values",
            "numerical_snapshot",
        )
        return {key: value.tolist() if isinstance(value, np.ndarray) else value for key in names for value in (getattr(self, key),)}

    def validate(self):
        self.base.validate()
        self.mount.validate()
        if (
            sha256(__file__) != SOURCE_SHA
            or digest(self.identity) != self.snapshot
            or digest(self.effective()) != self.effective_snapshot
            or numerical_contract() != self.identity["numerics"]
        ):
            raise ValueError("commanded transfer source or configuration changed")

    def sample(self, elapsed, values, pulses=(), battery_full=False, power_time=None):
        b = self.base
        fuel, impulse = b.resources(elapsed)
        rotation = Rotation.from_quat(values[6:10]).as_matrix()
        omega = values[10:13]
        opening = np.zeros(len(self.nozzles))
        derivative = opening.copy()
        powered = opening.copy()
        for pulse in pulses:
            i = pulse["nozzle"]
            value, rate = pulse_shape(elapsed, pulse, self.ramp)
            opening[i] += value
            derivative[i] += rate
            power_epoch = elapsed if power_time is None else power_time
            powered[i] += float(pulse["start_s"] < power_epoch < pulse["start_s"] + pulse["plateau_s"] + 2 * self.ramp)
        if np.any(opening > 1 + knob("OBS_TRANSFER_PULSE_BOUND_ATOL", 1e-12)) or np.any(powered > 1) or np.any(opening[~self.enabled]):
            raise ValueError("overlapping or prohibited nozzle pulses")
        gas_forces = self.gas["nominal_thrust_n"] * opening[:, None] * self.directions
        flows = np.r_[b.flow, -opening * self.gas["nominal_thrust_n"] / self.exhaust_speed]
        seconds = np.r_[0.0, -derivative * self.gas["nominal_thrust_n"] / self.exhaust_speed]
        rates = np.bincount(self.tanks, weights=flows, minlength=2)
        props = self.mount.at_resources([fuel, values[17]], rates, np.bincount(self.tanks, weights=seconds, minlength=2))
        origin = b.origin0 + b.velocity0 * elapsed + values[:3]
        velocity = b.velocity0 + values[3:6]
        com = origin + rotation @ props["center_m"]
        com_velocity = velocity + rotation @ (np.cross(omega, props["center_m"]) + props["center_rate_m_s"])
        env = b.environment.sample(b.start + elapsed, com)
        outward = finite(env["outward_solar_direction"], (3,), "solar direction")
        flux = number(env["flux_w_m2"], "solar flux")
        if abs(np.linalg.norm(outward) - 1) > knob("OBS_TRANSFER_ARC_AXIS_TOL", 1e-10):
            raise ValueError("solar direction is not a unit vector")
        projected = np.abs(rotation.T @ outward) @ np.array(
            [b.dimensions[1] * b.dimensions[2], b.dimensions[0] * b.dimensions[2], b.dimensions[0] * b.dimensions[1]]
        )
        srp = flux / env["speed_of_light_m_s"] * b.cr * projected * (rotation.T @ outward)
        gravity = props["mass_kg"] * (rotation.T @ np.asarray(env["gravity_m_s2"]))
        main_force = b.thrust * self.mount.thrust_axis
        force = gravity + srp + main_force + gas_forces.sum(axis=0)
        torque = (
            np.cross(props["center_m"], gravity)
            + np.cross(b.pressure_center, srp)
            + np.cross(self.mount.exhaust_origin, main_force)
            + np.cross(self.nozzles, gas_forces).sum(axis=0)
        )
        acceleration, alpha, props = variable_accelerations(self.mount, [fuel, values[17]], flows, seconds, self.exits, self.tanks, omega, force, torque)
        valve_power = self.controls["valve_power_each_w"] * powered.sum()
        generation = flux * b.panel_area * b.efficiency * abs((rotation @ b.panel_normal) @ outward)
        demand = b.engine_power + b.other_load + valve_power
        surplus = max(0.0, generation - demand)
        charge = 0.0 if battery_full else min(surplus, b.power["battery_charge_limit_w"])
        discharge = 0.0 if battery_full else max(0.0, demand - generation) / b.power["discharge_efficiency"]
        desired = solar_rotation(self.mount.thrust_axis, b.panel_normal, self.target, -outward, rotation)
        error = Rotation.from_matrix(rotation.T @ desired).as_rotvec()
        return {
            "mass": props,
            "rotation": rotation,
            "omega": omega,
            "origin_m": origin,
            "origin_velocity_m_s": velocity,
            "com_m": com,
            "com_velocity_m_s": com_velocity,
            "origin_acceleration_m_s2": rotation @ acceleration,
            "alpha_rad_s2": alpha,
            "fuel_kg": fuel,
            "impulse_ns": impulse,
            "nitrogen_rate_kg_s": rates[1],
            "rcs_thrust_sum_n": float(self.gas["nominal_thrust_n"] * opening.sum()),
            "opening": opening,
            "valve_power_w": valve_power,
            "generation_w": generation,
            "demand_w": demand,
            "charge_w": charge,
            "discharge_w": discharge,
            "curtailed_w": surplus - charge,
            "attitude_error_body_rad": error,
            "pointing_error_rad": float(np.arccos(np.clip((rotation @ self.mount.thrust_axis) @ self.target, -1, 1))),
            "commanded_body_to_inertial": desired,
            "rcs_force_body_n": gas_forces.sum(axis=0),
            "rcs_torque_com_body_nm": np.cross(self.nozzles - props["center_m"], gas_forces).sum(axis=0),
            "disturbance_torque_com_body_nm": np.cross(b.pressure_center - props["center_m"], srp)
            + np.cross(self.mount.exhaust_origin - props["center_m"], main_force),
            "force_body_n": force,
            "torque_origin_body_nm": torque,
            "illumination_fraction": env["illumination_fraction"],
        }

    def rhs(self, elapsed, values, pulses, full, power_time=None):
        row = self.sample(elapsed, values, pulses, full, power_time)
        b = self.base
        return np.r_[
            values[3:6],
            row["origin_acceleration_m_s2"],
            quaternion_rate(values[6:10], values[10:13]),
            row["alpha_rad_s2"],
            (row["charge_w"] * b.power["charge_efficiency"] - row["discharge_w"]) / 3600.0,
            row["charge_w"] * b.power["charge_efficiency"] / 3600.0,
            row["discharge_w"] / 3600.0,
            row["curtailed_w"] / 3600.0,
            row["nitrogen_rate_kg_s"],
            row["rcs_thrust_sum_n"],
            row["valve_power_w"] / 3600.0,
        ]

    def command(self, elapsed, values, credit, pulses):
        row = self.sample(elapsed, values, pulses)
        p = self.controls
        inertia = row["mass"]["inertia_kg_m2"]
        omega = values[10:13]
        desired_rate = p["attitude_gain_s2"] / p["angular_rate_gain_s"] * row["attitude_error_body_rad"]
        norm = np.linalg.norm(desired_rate)
        rate_limited = norm > p["maximum_command_angular_rate_rad_s"]
        if rate_limited:
            desired_rate *= p["maximum_command_angular_rate_rad_s"] / norm
        torque = inertia @ (p["angular_rate_gain_s"] * (desired_rate - omega)) + np.cross(omega, inertia @ omega) - row["disturbance_torque_com_body_nm"]
        norm = np.linalg.norm(torque)
        torque_limited = norm > p["maximum_command_torque_nm"]
        if torque_limited:
            torque *= p["maximum_command_torque_nm"] / norm
        matrix = np.vstack((self.directions.T, np.cross(self.nozzles - row["mass"]["center_m"], self.directions).T))
        weight = np.r_[np.ones(3), np.ones(3) / p["allocation_torque_length_m"]]
        wanted = np.r_[np.zeros(3), torque]
        peak = self.gas["nominal_thrust_n"]
        maximum = peak * (self.period - self.ramp) / self.period
        allocated = np.zeros(len(self.nozzles))
        if self.enabled.any():
            solved = lsq_linear(matrix[:, self.enabled] * weight[:, None], wanted * weight, bounds=(0.0, maximum), method="bvls")
            if not solved.success:
                raise RuntimeError("bounded RCS allocation failed")
            allocated[self.enabled] = solved.x
        credit = credit + allocated / peak * self.period
        before_schedule = credit.copy()
        power = self.base.power
        headroom = row["generation_w"] + power["discharge_efficiency"] * power["battery_discharge_limit_w"] - self.base.engine_power - self.base.other_load
        capacity = len(self.nozzles) if p["valve_power_each_w"] == 0 else max(0, int(np.floor(headroom / p["valve_power_each_w"])))
        credit, new = schedule_pulses(credit, pulses, elapsed + self.delay, elapsed + self.delay + self.period, self.minimum, self.ramp, capacity)
        scheduled = (before_schedule - credit) * peak / self.period
        residual = matrix @ allocated - wanted
        scheduled_residual = matrix @ scheduled - wanted
        return (
            credit,
            new,
            {
                "elapsed_s": elapsed,
                "commanded_body_to_inertial": row["commanded_body_to_inertial"].tolist(),
                "achieved_body_to_inertial": row["rotation"].tolist(),
                "pointing_error_rad": row["pointing_error_rad"],
                "desired_angular_velocity_body_rad_s": desired_rate.tolist(),
                "requested_torque_body_nm": torque.tolist(),
                "average_allocated_wrench": (matrix @ allocated).tolist(),
                "allocation_residual": residual.tolist(),
                "scheduled_average_wrench": (matrix @ scheduled).tolist(),
                "scheduled_wrench_residual": scheduled_residual.tolist(),
                "scheduled_window_s": [elapsed + self.delay, elapsed + self.delay + self.period],
                "scheduled_wrench_basis": "Newly issued full-pulse impulse divided by control period at command-time COM; excludes pending pulses and is not measured next-interval wrench.",
                "sampled_valve_headroom_w": float(headroom),
                "simultaneous_valve_capacity": capacity,
                "deferred_impulse_ns": (credit * peak).tolist(),
                "saturated": bool(
                    rate_limited or torque_limited or np.any(allocated[self.enabled] >= maximum - knob("OBS_TRANSFER_ALLOCATION_BOUND_ATOL", 1e-12))
                ),
                "allocation_within_limit": bool(np.linalg.norm(residual * weight) <= p["allocation_residual_limit"]),
                "scheduled_wrench_within_limit": bool(np.linalg.norm(scheduled_residual * weight) <= p["allocation_residual_limit"]),
                "scheduling_basis": "Current generation and declared EPS peak limits; finite pulse power and changing illumination remain subject to propagated safety events.",
                "pulses": new,
            },
        )

    def run(self, directory):
        self.validate()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        identity_path = directory / "identity.json"
        checkpoint = directory / "checkpoint.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != self.identity:
            raise ValueError("controlled arc belongs to a different identity")
        atomic_json(identity_path, self.identity)
        b = self.base
        n = b.numerics
        values = self.initial_values.copy()
        cursor = 0.0
        artifacts = []
        pulses = []
        credit = np.zeros(len(self.nozzles))
        control_index = 0
        full = False
        status = "running"
        reason = None

        def memory():
            return {"pulses": copy.deepcopy(pulses), "credit": credit.tolist(), "control_index": control_index, "battery_full": full}

        current_memory = memory()
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if saved["identity_sha256"] != digest(self.identity):
                raise ValueError("controlled checkpoint identity changed")
            for item in saved["artifacts"]:
                if (
                    sha256(item["path"]) != item["sha256"]
                    or sha256(item["metadata"]["path"]) != item["metadata"]["sha256"]
                    or sha256(item["csv"]["path"]) != item["csv"]["sha256"]
                ):
                    raise ValueError("controlled checkpoint artifact changed")
                metadata = json.loads(Path(item["metadata"]["path"]).read_text())
                with np.load(item["path"]) as raw:
                    if raw["elapsed_s"][0] != cursor or not np.array_equal(raw["values"][0], values) or metadata["memory_before"] != current_memory:
                        raise ValueError("controlled checkpoint state or actuator seam")
                    cursor = float(raw["elapsed_s"][-1])
                    values = raw["values"][-1].copy()
                    current_memory = metadata["memory_after"]
            if saved["cursor_s"] != cursor or not np.array_equal(saved["values"], values) or saved["memory"] != current_memory:
                raise ValueError("controlled checkpoint resource or actuator history changed")
            artifacts = saved["artifacts"]
            pulses = current_memory["pulses"]
            credit = np.asarray(current_memory["credit"])
            control_index = current_memory["control_index"]
            full = current_memory["battery_full"]
            if saved["status"] != "running":
                if sha256(directory / "result.json") != saved["result_sha256"]:
                    raise ValueError("controlled result changed")
                return json.loads((directory / "result.json").read_text())
        atol = np.r_[
            [n["position_atol_m"]] * 3,
            [n["velocity_atol_m_s"]] * 3,
            [n["attitude_atol"]] * 4,
            [n["omega_atol_rad_s"]] * 3,
            [n["energy_atol_wh"]] * 4,
            [knob("OBS_TRANSFER_RCS_MASS_ATOL_KG", 1e-12), knob("OBS_TRANSFER_RCS_IMPULSE_ATOL_NS", 1e-10), n["energy_atol_wh"]],
        ]
        began = time.monotonic()
        last = began
        chunk_start = cursor
        times = [cursor]
        states = [values.copy()]
        commands = []
        before = memory()
        telemetry = []
        fuel_time = b.initial["main_propellant_kg"] / (-b.flow) if b.flow else np.inf
        life_time = (self.mount.candidate.spec["nominal"]["lifetime_total_impulse_ns"] - b.initial["lifetime_impulse_ns"]) / b.thrust if b.thrust else np.inf
        endpoint = min(b.duration, fuel_time, life_time)

        def save():
            nonlocal chunk_start, times, states, commands, before, telemetry
            if len(times) == 1:
                return
            path = directory / f"arc_{len(artifacts):06d}.npz"
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, elapsed_s=np.asarray(times), values=np.asarray(states))
            temp.replace(path)
            meta = path.with_suffix(".json")
            atomic_json(meta, {"memory_before": before, "memory_after": memory(), "commands": commands, "telemetry": telemetry})
            csv_path = path.with_suffix(".csv")
            temp = csv_path.with_suffix(".tmp")
            with temp.open("w", newline="") as stream:
                if telemetry:
                    writer = csv.DictWriter(stream, fieldnames=list(telemetry[0]))
                    writer.writeheader()
                    writer.writerows(telemetry)
            temp.replace(csv_path)
            artifacts.append(
                {
                    "path": str(path),
                    "sha256": sha256(path),
                    "metadata": {"path": str(meta), "sha256": sha256(meta)},
                    "csv": {"path": str(csv_path), "sha256": sha256(csv_path)},
                }
            )
            self.validate()
            atomic_json(
                checkpoint,
                {
                    "identity_sha256": digest(self.identity),
                    "cursor_s": cursor,
                    "values": values.tolist(),
                    "memory": memory(),
                    "artifacts": artifacts,
                    "status": "running",
                },
            )
            print(
                f"controlled transfer checkpoint elapsed_s={cursor:.6f} nitrogen_kg={values[17]:.12f} battery_wh={values[13]:.9f} output={directory}",
                flush=True,
            )
            chunk_start = cursor
            times = [cursor]
            states = [values.copy()]
            commands = []
            telemetry = []
            before = memory()

        def constraints(t, y, power_time=None):
            row = self.sample(t, y, pulses, full, power_time)
            return np.array(
                [
                    y[13] - b.power["battery_reserve_wh"],
                    b.power["battery_discharge_limit_w"] - row["discharge_w"],
                    y[17] - self.controls["nitrogen_reserve_kg"],
                    self.controls["maximum_angular_rate_rad_s"] - np.linalg.norm(y[10:13]),
                ]
            )

        limit_names = ["battery reserve", "battery discharge power", "nitrogen reserve", "angular rate"]
        try:
            while cursor < endpoint and status == "running":
                fuel, impulse = b.resources(cursor)
                if fuel <= 0 or impulse >= self.mount.candidate.spec["nominal"]["lifetime_total_impulse_ns"]:
                    status = "failed"
                    reason = "main propulsion inventory"
                    break
                if time.monotonic() - last >= n["heartbeat_s"]:
                    self.validate()
                    atomic_json(
                        directory / "heartbeat.json", {"utc": utc(), "elapsed_s": cursor, "target_s": b.duration, "wall_elapsed_s": time.monotonic() - began}
                    )
                    print(f"controlled transfer progress elapsed_s={cursor:.6f} output={directory}", flush=True)
                    last = time.monotonic()
                if cursor != control_index * self.period:
                    raise ValueError("control checkpoint is not on its exact scheduled boundary")
                pulses = [pulse for pulse in pulses if pulse["start_s"] + pulse["plateau_s"] + 2 * self.ramp > cursor]
                credit, new, command = self.command(cursor, values, credit, pulses)
                pulses.extend(new)
                commands.append(command)
                stop = min(endpoint, (control_index + 1) * self.period)
                edges = sorted(
                    set(
                        [cursor, stop]
                        + [
                            edge
                            for pulse in pulses
                            for edge in (
                                pulse["start_s"],
                                pulse["start_s"] + self.ramp,
                                pulse["start_s"] + self.ramp + pulse["plateau_s"],
                                pulse["start_s"] + 2 * self.ramp + pulse["plateau_s"],
                            )
                            if cursor < edge < stop
                        ]
                    )
                )
                for left, right in zip(edges[:-1], edges[1:], strict=False):
                    t = left
                    power_time = (left + right) / 2
                    while t < right and status == "running":
                        row = self.sample(t, values, pulses, full, power_time)
                        if full and row["generation_w"] < row["demand_w"]:
                            full = False
                        if values[13] == b.power["battery_capacity_wh"] and row["generation_w"] >= row["demand_w"]:
                            full = True
                        margins = constraints(t, values, power_time)
                        if np.any(margins < 0):
                            status = "failed"
                            reason = limit_names[int(np.argmin(margins))]
                            break
                        events = []
                        for i in range(len(limit_names)):

                            def event(t, y, index=i):
                                return constraints(t, y, power_time)[index]

                            event.terminal = True
                            event.direction = -1
                            events.append(event)

                        def charging(t, y):
                            sample = self.sample(t, y, pulses, full, power_time)
                            surplus = sample["generation_w"] - sample["demand_w"]
                            if full:
                                return np.nextafter(0.0, 1.0) if surplus == 0 else surplus
                            value = y[13] - b.power["battery_capacity_wh"]
                            return np.nextafter(0.0, -1.0) if value == 0 and surplus <= 0 else value

                        charging.terminal = True
                        charging.direction = -1 if full else 1
                        events.append(charging)
                        mid = (t + right) / 2
                        ramping = any(abs(pulse_shape(mid, pulse, self.ramp)[1]) > 0 for pulse in pulses)
                        step = min(n["step_s"], self.ramp / 2) if ramping else n["step_s"]
                        solution = solve_ivp(
                            lambda t, y: self.rhs(t, y, pulses, full, power_time),
                            (t, right),
                            values,
                            method="DOP853",
                            rtol=n["rtol"],
                            atol=atol,
                            max_step=step,
                            dense_output=True,
                            events=events,
                        )
                        if not solution.success:
                            raise RuntimeError(solution.message)
                        end = float(solution.t[-1])
                        values = solution.y[:, -1].copy()
                        t = end
                        cursor = end
                        if len(solution.t_events[-1]):
                            if not full:
                                if abs(values[13] - b.power["battery_capacity_wh"]) > n["energy_atol_wh"]:
                                    raise ValueError("controlled full-charge localization failed")
                                values[13] = b.power["battery_capacity_wh"]
                            full = not full
                        for i, event_times in enumerate(solution.t_events[:-1]):
                            if len(event_times):
                                status = "failed"
                                reason = limit_names[i]
                        if status != "running":
                            break
                    if status != "running":
                        break
                control_index += 1
                row = self.sample(cursor, values, pulses, full)
                energy_error = abs(values[13] - b.initial["battery_wh"] - values[14] + values[15])
                gas_error = abs(values[17] - b.initial["proximity_nitrogen_kg"] + values[18] / self.exhaust_speed)
                if (
                    energy_error > n["balance_gate_wh"]
                    or gas_error > knob("OBS_TRANSFER_RCS_MASS_GATE_KG", 1e-9)
                    or abs(np.linalg.norm(values[6:10]) - 1) > n["quaternion_gate"]
                ):
                    raise ValueError("controlled conservation or quaternion gate failed")
                times.append(cursor)
                states.append(values.copy())
                telemetry.append(
                    {
                        "elapsed_s": cursor,
                        "battery_wh": float(values[13]),
                        "nitrogen_kg": float(values[17]),
                        "main_propellant_kg": row["fuel_kg"],
                        "rcs_impulse_ns": float(values[18]),
                        "valve_energy_wh": float(values[19]),
                        "generation_w": float(row["generation_w"]),
                        "demand_w": float(row["demand_w"]),
                        "valve_power_w": float(row["valve_power_w"]),
                        "pointing_error_rad": row["pointing_error_rad"],
                        "angular_rate_rad_s": float(np.linalg.norm(values[10:13])),
                        "mass_kg": row["mass"]["mass_kg"],
                        "energy_balance_error_wh": float(energy_error),
                        "nitrogen_impulse_balance_error_kg": float(gas_error),
                    }
                )
                if cursor - chunk_start >= self.controls["checkpoint_s"] or status != "running" or cursor == endpoint:
                    save()
            save()
            row = self.sample(cursor, values, pulses, full)
            if status == "running" and endpoint < b.duration:
                status = "failed"
                reason = "main propellant" if fuel_time <= life_time else "main lifetime impulse"
            if status == "running":
                status = "component_passed"
            result = {
                "schema": "observatory-commanded-transfer-result-v1",
                "identity_sha256": digest(self.identity),
                "status": status,
                "reason": reason,
                "completed_s": cursor,
                "values": values.tolist(),
                "final": {
                    "et_tdb_s": b.start + cursor,
                    "origin_state": np.r_[row["origin_m"], row["origin_velocity_m_s"]].tolist(),
                    "com_state": np.r_[row["com_m"], row["com_velocity_m_s"]].tolist(),
                    "body_to_inertial": row["rotation"].tolist(),
                    "angular_velocity_body_rad_s": values[10:13].tolist(),
                    "pointing_error_rad": row["pointing_error_rad"],
                    "pointing_within_tolerance": row["pointing_error_rad"] <= self.controls["pointing_tolerance_rad"],
                    "main_propellant_kg": row["fuel_kg"],
                    "nitrogen_kg": float(values[17]),
                    "battery_wh": float(values[13]),
                    "rcs_impulse_ns": float(values[18]),
                    "valve_energy_wh": float(values[19]),
                },
                "memory": memory(),
                "artifacts": artifacts,
                "integration_accepted": False,
                "mission_feasible": None,
                "qualification": "Offline bounded actuator engineering component; full-state feedback from truth, finite explicitly assumed valve response, no measured estimator/valve/blowdown/thermal model; self-plume AABB screen only, no external proximity operations or flight acceptance.",
            }
            self.validate()
            atomic_json(directory / "result.json", result)
            atomic_json(
                checkpoint,
                {
                    "identity_sha256": digest(self.identity),
                    "cursor_s": cursor,
                    "values": values.tolist(),
                    "memory": memory(),
                    "artifacts": artifacts,
                    "status": status,
                    "result_sha256": sha256(directory / "result.json"),
                },
            )
            return result
        except Exception as error:
            atomic_json(
                directory / "failure.json", {"identity_sha256": digest(self.identity), "error": repr(error), "last_checkpoint_s": chunk_start, "utc": utc()}
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("specification", "engineering", "source-pdf", "mount-request", "configuration", "controls", "packet", "attempt", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--minimum-altitude-m", type=float, required=True)
    args = parser.parse_args()
    from .ephemeris import Reference

    reference = Reference(args.attempt, json.loads((args.attempt / "outputs/config.json").read_text()))
    candidate = TransferCandidate(args.specification, args.engineering, args.source_pdf)
    config = json.loads(args.configuration.read_text())
    request = json.loads(args.mount_request.read_text())
    packet = json.loads(args.packet.read_text())
    pins = [
        {"path": str(path.resolve()), "sha256": sha256(path)}
        for path in (args.configuration, args.controls, args.packet, args.mount_request, args.attempt / "outputs/config.json")
    ]
    base = TransferArc(
        candidate.prepare_mount(request, config["initial"]["proximity_nitrogen_kg"]),
        TransferEnvironment(reference, args.attempt, args.minimum_altitude_m),
        config,
        packet,
        reference.epoch,
        pins,
    )
    result = CommandedTransferArc(base, json.loads(args.controls.read_text())).run(args.output)
    raise SystemExit(0 if result["status"] == "component_passed" else 1)


if __name__ == "__main__":
    main()
