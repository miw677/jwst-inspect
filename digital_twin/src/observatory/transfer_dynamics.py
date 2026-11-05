"""Propagate a qualified fixed-mode vacuum arc with free attitude and carried resources."""

import argparse
import copy
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from .common import atomic_json, knob, sha256, utc
from .state_provider import finite
from .veritas_transfer import TransferCandidate, checked_packet, digest, number, required_fields

SOURCE_PINS = {
    str(Path(__file__).with_name(name)): sha256(Path(__file__).with_name(name))
    for name in (
        "transfer_dynamics.py",
        "veritas_transfer.py",
        "veritas_asset.py",
        "upper_stage.py",
        "design_paths.py",
        "dynamics.py",
        "ephemeris.py",
        "harmonics.py",
        "common.py",
        "state_provider.py",
    )
}


def assert_sources():
    if any(sha256(path) != expected for path, expected in SOURCE_PINS.items()):
        raise ValueError("loaded transfer source changed; use a new immutable source snapshot")
    return SOURCE_PINS.copy()


def parallel(v):
    return np.dot(v, v) * np.eye(3) - np.outer(v, v)


def body_accelerations(mount, fuel, flow, omega, force_body, torque_origin_body):
    """Specialize AAS 17-011 equations 19/35 to fixed tank centers and a point nozzle."""
    mass = mount.at(fuel, flow)
    m = mass["mass_kg"]
    c = mass["center_m"]
    inertia = mass["inertia_kg_m2"]
    origin_inertia = inertia + m * parallel(c)
    origin_inertia_rate = flow * (mount.unit_inertia + parallel(mount.tank_center))
    right = force_body / m + 2 * flow / m * np.cross(omega, mount.exhaust_origin - mount.tank_center) - np.cross(omega, np.cross(omega, c))
    angular_right = torque_origin_body - np.cross(omega, origin_inertia @ omega) - origin_inertia_rate @ omega + flow * parallel(mount.exhaust_origin) @ omega
    alpha = np.linalg.solve(inertia, angular_right - m * np.cross(c, right))
    origin_acceleration = right + np.cross(c, alpha)
    com_acceleration = (
        origin_acceleration
        + np.cross(alpha, c)
        + np.cross(omega, np.cross(omega, c))
        + 2 * np.cross(omega, mass["center_rate_m_s"])
        + mass["center_acceleration_m_s2"]
    )
    return origin_acceleration, alpha, com_acceleration, mass


def quaternion_rate(quaternion, omega):
    vector, scalar = quaternion[:3], quaternion[3]
    return 0.5 * np.r_[scalar * omega + np.cross(vector, omega), -np.dot(vector, omega)]


class TransferEnvironment:
    """Use the retained vacuum gravity service and its source-bound solar geometry."""

    def __init__(self, reference, root, minimum_altitude_m):
        from .upper_stage import DeliveryEnvironment

        self.gravity = DeliveryEnvironment(reference, root, minimum_altitude_m)
        self.reference = reference
        self.identity = {"gravity": self.gravity.identity, "solar": "existing finite-disc Earth/Moon eclipse routine; source irradiance and distances"}

    def sample(self, et, position):
        from .dynamics import shadow_fraction

        ref = self.reference
        states, _ = ref.states(et)
        sun = ref.indices["Sun"]
        direction = position - states[sun, :3]
        distance = np.linalg.norm(direction)
        constants = ref.config["physical_constants"]
        fraction = min(
            shadow_fraction(position, states[sun, :3], states[ref.indices[name], :3], ref.radii[sun, 0], max(ref.radii[ref.indices[name]]))
            for name in ("Earth", "Moon")
        )
        acceleration = self.gravity.acceleration(et, position[None, :], np.zeros(1))[0]
        return {
            "gravity_m_s2": acceleration,
            "outward_solar_direction": direction / distance,
            "flux_w_m2": fraction * constants["solar_irradiance_w_m2"] * (constants["au_m"] / distance) ** 2,
            "illumination_fraction": fraction,
            "speed_of_light_m_s": constants["speed_of_light_m_s"],
        }


def numerical_controls():
    result = {
        "step_s": knob("OBS_TRANSFER_ARC_STEP_S", 1.0),
        "sample_s": knob("OBS_TRANSFER_ARC_SAMPLE_S", 10.0),
        "checkpoint_s": knob("OBS_TRANSFER_ARC_CHECKPOINT_S", 300.0),
        "rtol": knob("OBS_TRANSFER_ARC_RTOL", 1e-11),
        "position_atol_m": knob("OBS_TRANSFER_ARC_POSITION_ATOL_M", 1e-5),
        "velocity_atol_m_s": knob("OBS_TRANSFER_ARC_VELOCITY_ATOL_M_S", 1e-10),
        "attitude_atol": knob("OBS_TRANSFER_ARC_ATTITUDE_ATOL", 1e-12),
        "omega_atol_rad_s": knob("OBS_TRANSFER_ARC_OMEGA_ATOL_RAD_S", 1e-12),
        "energy_atol_wh": knob("OBS_TRANSFER_ARC_ENERGY_ATOL_WH", 1e-9),
        "balance_gate_wh": knob("OBS_TRANSFER_ARC_BALANCE_GATE_WH", 1e-7),
        "quaternion_gate": knob("OBS_TRANSFER_ARC_QUATERNION_GATE", 1e-9),
        "heartbeat_s": knob("OBS_TRANSFER_ARC_HEARTBEAT_S", 10.0),
    }
    for key, value in result.items():
        number(value, key, positive=True)
    return result


class TransferArc:
    """Keep body-origin motion authoritative while deriving the moving geometric COM."""

    def __init__(self, mount, environment, configuration, packet, utc_to_et, source_references=()):
        self.mount = mount
        self.environment = environment
        self.config = copy.deepcopy(configuration)
        self.packet = copy.deepcopy(packet)
        required_fields(
            configuration,
            (
                "schema",
                "qualification",
                "payload",
                "mode",
                "duration_s",
                "initial_mass_flow_kg_s",
                "initial",
                "power_system",
                "panel",
                "radiation",
                "other_load_w",
            ),
            "fixed-mode transfer arc",
        )
        if (
            configuration["schema"] != "observatory-fixed-mode-transfer-arc-v1"
            or not isinstance(configuration["qualification"], str)
            or not configuration["qualification"].strip()
        ):
            raise ValueError("qualified fixed-mode transfer arc required")
        checked_packet(packet, utc_to_et)
        payload = configuration["payload"]
        self.initial = copy.deepcopy(configuration["initial"])
        self.power = copy.deepcopy(configuration["power_system"])
        if set(packet["bodies"]) != {payload} or packet["provenance"].get("position_reference_points", {}).get(payload) != "center_of_mass":
            raise ValueError("arc requires the exact active payload geometric COM packet")
        state = packet["bodies"][payload]
        if not state["active"] or state["angular_velocity_inertial_rad_s"] is None:
            raise ValueError("arc needs active state and measured or qualified angular velocity")
        candidate = mount.candidate
        nominal = candidate.spec["nominal"]
        electrical = candidate.spec["electrical"]
        modes = {"nominal": (nominal["thrust_n"], nominal["power_w"]), "standby_upper": (0.0, electrical["hot_standby_upper_power_w"]), "off": (0.0, 0.0)}
        if configuration["mode"] not in modes:
            raise ValueError("arc mode requires a supported coupled source point")
        self.thrust, self.engine_power = modes[configuration["mode"]]
        self.flow = -self.thrust / (nominal["specific_impulse_s"] * candidate.spec["standard_gravity_m_s2"])
        entry_flow = configuration["initial_mass_flow_kg_s"]
        if isinstance(entry_flow, bool) or not np.isfinite(float(entry_flow)) or float(entry_flow) > 0:
            raise ValueError("arc entry flow must be a finite non-positive mass rate")
        # a burn or coast arc may follow an arc in another mode: the flow steps at the boundary with no modeled transient, and the record says so
        self.mode_switch = (
            None
            if float(entry_flow) == self.flow
            else {
                "entry_flow_kg_s": float(entry_flow),
                "arc_flow_kg_s": self.flow,
                "transient": "instantaneous step at the arc boundary; no startup or shutdown transient is modeled",
            }
        )
        self.duration = number(configuration["duration_s"], "arc duration", positive=True)
        self.other_load = number(configuration["other_load_w"], "other load")
        probe = {
            "schema": "observatory-transfer-resource-schedule-v1",
            "qualification": "initial contract validation only; no trajectory power acceptance",
            "power_system": self.power,
            "initial": self.initial,
            "segments": [
                {"duration_s": self.duration, "mode": "off", "generation_w": 0.0, "other_load_w": 0.0, "basis": "zero-demand resource-input validation"}
            ],
        }
        candidate.evaluate(probe)
        if self.initial["proximity_nitrogen_kg"] != mount.nitrogen:
            raise ValueError("prepared mount does not carry the supplied nitrogen exactly")
        panel = configuration["panel"]
        radiation = configuration["radiation"]
        required_fields(panel, ("normal_body", "area_each_m2", "efficiency", "basis"), "opposed array model")
        required_fields(radiation, ("reflectivity", "pressure_center_body_m", "basis"), "radiation model")
        self.panel_normal = finite(panel["normal_body"], (3,), "array normal")
        self.panel_area = number(panel["area_each_m2"], "array area", positive=True)
        self.efficiency = number(panel["efficiency"], "array efficiency", positive=True)
        if abs(np.linalg.norm(self.panel_normal) - 1) > knob("OBS_TRANSFER_ARC_AXIS_TOL", 1e-10) or self.efficiency > 1:
            raise ValueError("invalid array normal or efficiency")
        if any(not isinstance(row["basis"], str) or not row["basis"].strip() for row in (panel, radiation)):
            raise ValueError("array and optical assumptions must be explicit")
        self.cr = number(radiation["reflectivity"], "radiation reflectivity")
        self.pressure_center = finite(radiation["pressure_center_body_m"], (3,), "pressure center")
        self.dimensions = np.diff(np.asarray(mount.audit["combined_envelope_body_m"]), axis=0)[0]
        self.start = float(packet["epoch"]["tdb_et_s"])
        self.rotation0 = np.asarray(state["body_to_inertial"])
        self.omega0 = self.rotation0.T @ np.asarray(state["angular_velocity_inertial_rad_s"])
        mass = mount.at(self.initial["main_propellant_kg"], self.flow)
        self.origin0 = np.asarray(state["position_m"]) - self.rotation0 @ mass["center_m"]
        self.velocity0 = np.asarray(state["velocity_m_s"]) - self.rotation0 @ (np.cross(self.omega0, mass["center_m"]) + mass["center_rate_m_s"])
        self.initial_values = np.r_[np.zeros(6), Rotation.from_matrix(self.rotation0).as_quat(), self.omega0, self.initial["battery_wh"], np.zeros(3)]
        self.numerics = numerical_controls()
        self.sources = assert_sources()
        mount.validate()
        self.input_pins = copy.deepcopy(list(source_references))
        for row in self.input_pins:
            if not Path(row["path"]).is_absolute() or sha256(row["path"]) != row["sha256"]:
                raise ValueError("transfer source reference differs")
        self.identity = {
            "configuration": self.config,
            "packet": self.packet,
            "mount": mount.identity,
            "environment": environment.identity,
            "sources": self.sources,
            "input_pins": self.input_pins,
            "numerics": self.numerics,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        }
        self.identity = copy.deepcopy(self.identity)
        self.effective_snapshot = digest(self.effective())

    def effective(self):
        return {
            "config": self.config,
            "packet": self.packet,
            "initial": self.initial,
            "power": self.power,
            "thrust": self.thrust,
            "flow": self.flow,
            "engine_power": self.engine_power,
            "duration": self.duration,
            "other_load": self.other_load,
            "panel_normal": self.panel_normal.tolist(),
            "panel_area": self.panel_area,
            "efficiency": self.efficiency,
            "cr": self.cr,
            "pressure_center": self.pressure_center.tolist(),
            "dimensions": self.dimensions.tolist(),
            "start": self.start,
            "origin0": self.origin0.tolist(),
            "velocity0": self.velocity0.tolist(),
            "initial_values": self.initial_values.tolist(),
            "numerics": self.numerics,
            "environment": self.environment.identity,
        }

    def validate(self):
        self.mount.validate()
        assert_sources()
        if digest(self.effective()) != self.effective_snapshot:
            raise ValueError("effective transfer arc configuration or environment changed")
        if self.input_pins != self.identity["input_pins"] or any(sha256(row["path"]) != row["sha256"] for row in self.input_pins):
            raise ValueError("transfer retained input changed")

    def resources(self, elapsed):
        return self.initial["main_propellant_kg"] + self.flow * elapsed, self.initial["lifetime_impulse_ns"] + self.thrust * elapsed

    def sample(self, elapsed, values, battery_full=None):
        fuel, impulse = self.resources(elapsed)
        mass = self.mount.at(fuel, self.flow)
        rotation = Rotation.from_quat(values[6:10]).as_matrix()
        omega = values[10:13]
        origin = self.origin0 + self.velocity0 * elapsed + values[:3]
        velocity = self.velocity0 + values[3:6]
        com = origin + rotation @ mass["center_m"]
        com_velocity = velocity + rotation @ (np.cross(omega, mass["center_m"]) + mass["center_rate_m_s"])
        env = self.environment.sample(self.start + elapsed, com)
        outward = finite(env["outward_solar_direction"], (3,), "solar direction")
        flux = number(env["flux_w_m2"], "solar flux")
        if abs(np.linalg.norm(outward) - 1) > knob("OBS_TRANSFER_ARC_AXIS_TOL", 1e-10):
            raise ValueError("solar direction is not unit length")
        area = float(
            np.abs(rotation.T @ outward)
            @ np.array([self.dimensions[1] * self.dimensions[2], self.dimensions[0] * self.dimensions[2], self.dimensions[0] * self.dimensions[1]])
        )
        srp = flux / number(env["speed_of_light_m_s"], "speed of light", positive=True) * self.cr * area * (rotation.T @ outward)
        gravity_force = mass["mass_kg"] * (rotation.T @ finite(env["gravity_m_s2"], (3,), "gravity"))
        thrust = self.thrust * self.mount.thrust_axis
        force = gravity_force + srp + thrust
        torque = np.cross(mass["center_m"], gravity_force) + np.cross(self.pressure_center, srp) + np.cross(self.mount.exhaust_origin, thrust)
        acceleration, alpha, com_acceleration, _ = body_accelerations(self.mount, fuel, self.flow, omega, force, torque)
        generation = flux * self.panel_area * self.efficiency * abs(float((rotation @ self.panel_normal) @ outward))
        demand = self.engine_power + self.other_load
        if battery_full is None:
            battery_full = values[13] >= self.power["battery_capacity_wh"] and generation >= demand
        discharge = 0.0 if battery_full else max(0.0, demand - generation) / self.power["discharge_efficiency"]
        surplus = max(0.0, generation - demand)
        charge = 0.0 if battery_full else min(surplus, self.power["battery_charge_limit_w"])
        return {
            "fuel_kg": fuel,
            "impulse_ns": impulse,
            "mass": mass,
            "rotation": rotation,
            "omega": omega,
            "origin_m": origin,
            "origin_velocity_m_s": velocity,
            "com_m": com,
            "com_velocity_m_s": com_velocity,
            "origin_acceleration_m_s2": rotation @ acceleration,
            "com_acceleration_m_s2": rotation @ com_acceleration,
            "alpha_rad_s2": alpha,
            "generation_w": generation,
            "demand_w": demand,
            "discharge_w": discharge,
            "charge_w": charge,
            "curtailed_w": surplus - charge,
            "illumination": env["illumination_fraction"],
            "force_body_n": force,
            "torque_origin_body_nm": torque,
        }

    def rhs(self, elapsed, values, battery_full=None):
        row = self.sample(elapsed, values, battery_full)
        net = row["charge_w"] * self.power["charge_efficiency"] - row["discharge_w"]
        return np.r_[
            values[3:6],
            row["origin_acceleration_m_s2"],
            quaternion_rate(values[6:10], values[10:13]),
            row["alpha_rad_s2"],
            net / 3600.0,
            row["charge_w"] * self.power["charge_efficiency"] / 3600.0,
            row["discharge_w"] / 3600.0,
            row["curtailed_w"] / 3600.0,
        ]

    def run(self, output):
        self.validate()
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        identity_path = output / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != self.identity:
            raise ValueError("transfer arc output belongs to a different source/input identity")
        atomic_json(identity_path, self.identity)
        cursor = 0.0
        values = self.initial_values.copy()
        artifacts = []
        chunks = []
        initial_power = self.sample(cursor, values)
        battery_full = values[13] >= self.power["battery_capacity_wh"] and initial_power["generation_w"] >= initial_power["demand_w"]
        checkpoint = output / "checkpoint.json"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if saved["identity_sha256"] != digest(self.identity):
                raise ValueError("transfer checkpoint identity differs")
            for artifact in saved["artifacts"]:
                if sha256(artifact["path"]) != artifact["sha256"]:
                    raise ValueError("transfer checkpoint artifact changed")
            for artifact in saved["artifacts"]:
                with np.load(artifact["path"]) as raw:
                    if raw["elapsed_s"][0] != cursor or not np.array_equal(raw["values"][0], values):
                        raise ValueError("transfer checkpoint has a state seam")
                    cursor = float(raw["elapsed_s"][-1])
                    values = raw["values"][-1].copy()
            if saved["cursor_s"] != cursor or not np.array_equal(saved["values"], values):
                raise ValueError("transfer checkpoint cursor or resource state differs from retained arcs")
            artifacts = saved["artifacts"]
            chunks = saved["chunks"]
            for chunk in chunks:
                if chunk["battery_full_before"] != bool(battery_full):
                    raise ValueError("transfer checkpoint charge-mode seam")
                battery_full = chunk["battery_full_after"]
                if sha256(chunk["telemetry"]["path"]) != chunk["telemetry"]["sha256"]:
                    raise ValueError("transfer telemetry changed")
            if saved["battery_full"] != bool(battery_full):
                raise ValueError("transfer checkpoint charge mode differs")
            if saved["status"] != "running":
                if sha256(output / "result.json") != saved["result_sha256"]:
                    raise ValueError("completed transfer receipt changed")
                retained = json.loads((output / "result.json").read_text())
                if (
                    retained["identity"] != self.identity
                    or retained["completed_s"] != cursor
                    or retained["artifacts"] != artifacts
                    or retained["status"] != saved["status"]
                ):
                    raise ValueError("completed transfer receipt differs from checkpoint")
                self.validate()
                return retained
        n = self.numerics
        began = time.monotonic()
        last = began
        status = "component_passed"
        reason = None
        fuel_time = self.initial["main_propellant_kg"] / (-self.flow) if self.flow else np.inf
        life_time = (
            (self.mount.candidate.spec["nominal"]["lifetime_total_impulse_ns"] - self.initial["lifetime_impulse_ns"]) / self.thrust if self.thrust else np.inf
        )
        endpoint = min(self.duration, fuel_time, life_time)
        atol = np.r_[[n["position_atol_m"]] * 3, [n["velocity_atol_m_s"]] * 3, [n["attitude_atol"]] * 4, [n["omega_atol_rad_s"]] * 3, [n["energy_atol_wh"]] * 4]

        def rhs(t, y):
            nonlocal last
            if time.monotonic() - last >= n["heartbeat_s"]:
                self.validate()
                atomic_json(output / "heartbeat.json", {"utc": utc(), "completed_s": t, "target_s": endpoint, "wall_elapsed_s": time.monotonic() - began})
                last = time.monotonic()
                print(f"transfer arc progress elapsed_s={t:.6f} target_s={endpoint:.6f} output={output}", flush=True)
            return self.rhs(t, y, battery_full)

        def reserve(t, y):
            return y[13] - self.power["battery_reserve_wh"]

        def discharge(t, y):
            return self.power["battery_discharge_limit_w"] - self.sample(t, y, battery_full)["discharge_w"]

        def charge_boundary(t, y):
            sample = self.sample(t, y, battery_full)
            surplus = sample["generation_w"] - sample["demand_w"]
            if battery_full:
                return np.nextafter(0.0, 1.0) if surplus == 0 else surplus
            value = y[13] - self.power["battery_capacity_wh"]
            return np.nextafter(0.0, -1.0) if value == 0 and surplus <= 0 else value

        reserve.terminal = discharge.terminal = charge_boundary.terminal = True
        reserve.direction = discharge.direction = -1
        print(f"transfer arc start mode={self.config['mode']} cursor_s={cursor} target_s={endpoint} output={output}", flush=True)
        try:
            while cursor < endpoint:
                if reserve(cursor, values) < 0 or (reserve(cursor, values) == 0 and self.rhs(cursor, values)[13] < 0) or discharge(cursor, values) < 0:
                    status = "failed"
                    reason = "initial battery reserve or discharge-power limit"
                    break
                mode_before = bool(battery_full)
                charge_boundary.direction = -1 if battery_full else 1
                stop = min(endpoint, cursor + n["checkpoint_s"])
                times = np.r_[np.arange(cursor, stop, n["sample_s"]), stop]
                solution = solve_ivp(
                    rhs,
                    (cursor, stop),
                    values,
                    method="DOP853",
                    rtol=n["rtol"],
                    atol=atol,
                    max_step=n["step_s"],
                    t_eval=times,
                    events=(reserve, discharge, charge_boundary),
                    dense_output=True,
                )
                if not solution.success:
                    raise RuntimeError(solution.message)
                terminal = [float(event[0]) for event in solution.t_events if len(event)]
                end = min(terminal) if terminal else stop
                times = solution.t[solution.t <= end]
                if not len(times) or times[-1] != end:
                    times = np.r_[times, end]
                states = solution.sol(times).T
                states[0] = values
                capacity_projection = 0.0
                if len(solution.t_events[2]):
                    if not battery_full:
                        capacity_projection = self.power["battery_capacity_wh"] - float(states[-1, 13])
                        if abs(capacity_projection) > n["energy_atol_wh"]:
                            raise ValueError("full-charge event localization exceeded energy tolerance")
                        states[-1, 13] = self.power["battery_capacity_wh"]
                    battery_full = not battery_full
                error = float(np.max(abs(states[:, 13] - self.initial["battery_wh"] - states[:, 14] + states[:, 15])))
                qerror = float(np.max(abs(np.linalg.norm(states[:, 6:10], axis=1) - 1)))
                if (
                    error > n["balance_gate_wh"]
                    or qerror > n["quaternion_gate"]
                    or np.max(states[:, 13]) > self.power["battery_capacity_wh"] + n["balance_gate_wh"]
                ):
                    raise ValueError("transfer energy or quaternion integration gate failed")
                path = output / f"arc_{len(artifacts):06d}.npz"
                temp = path.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, elapsed_s=times, values=states)
                temp.replace(path)
                artifacts.append({"path": str(path), "sha256": sha256(path)})
                cursor = end
                values = states[-1].copy()
                telemetry = []
                for t, y in zip(times, states, strict=False):
                    sample = self.sample(t, y)
                    data = {
                        "elapsed_s": t,
                        "et_tdb_s": self.start + t,
                        "main_propellant_kg": sample["fuel_kg"],
                        "proximity_nitrogen_kg": self.mount.nitrogen,
                        "lifetime_impulse_ns": sample["impulse_ns"],
                        "mass_kg": sample["mass"]["mass_kg"],
                        "battery_wh": y[13],
                        "generation_w": sample["generation_w"],
                        "demand_w": sample["demand_w"],
                        "charge_w": sample["charge_w"],
                        "discharge_w": sample["discharge_w"],
                        "curtailed_w": sample["curtailed_w"],
                        "illumination_fraction": sample["illumination"],
                    }
                    for label, vector in (
                        ("origin_m", sample["origin_m"]),
                        ("origin_velocity_m_s", sample["origin_velocity_m_s"]),
                        ("com_m", sample["com_m"]),
                        ("com_velocity_m_s", sample["com_velocity_m_s"]),
                        ("com_body_m", sample["mass"]["center_m"]),
                        ("com_rate_body_m_s", sample["mass"]["center_rate_m_s"]),
                        ("omega_rad_s", sample["omega"]),
                        ("alpha_rad_s2", sample["alpha_rad_s2"]),
                        ("force_body_n", sample["force_body_n"]),
                        ("torque_origin_body_nm", sample["torque_origin_body_nm"]),
                    ):
                        data.update({label + "_" + axis: float(value) for axis, value in zip(("x", "y", "z"), vector, strict=False)})
                    data.update({"rotation_" + str(index): float(value) for index, value in enumerate(sample["rotation"].ravel())})
                    data.update({"inertia_" + str(index): float(value) for index, value in enumerate(sample["mass"]["inertia_kg_m2"].ravel())})
                    telemetry.append(data)
                csv_path = path.with_suffix(".csv")
                temp = csv_path.with_suffix(".tmp")
                with temp.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(telemetry[0]))
                    writer.writeheader()
                    writer.writerows(telemetry)
                temp.replace(csv_path)
                chunks.append(
                    {
                        "end_s": end,
                        "battery_full_before": mode_before,
                        "battery_full_after": bool(battery_full),
                        "charge_boundary": bool(len(solution.t_events[2])),
                        "capacity_event_projection_wh": capacity_projection,
                        "energy_balance_error_wh": error,
                        "quaternion_norm_error": qerror,
                        "evaluations": solution.nfev,
                        "telemetry": {"path": str(csv_path), "sha256": sha256(csv_path)},
                    }
                )
                if len(solution.t_events[0]) or len(solution.t_events[1]):
                    status = "failed"
                    reason = "battery reserve" if len(solution.t_events[0]) else "discharge-power limit"
                self.validate()
                atomic_json(
                    checkpoint,
                    {
                        "identity_sha256": digest(self.identity),
                        "cursor_s": cursor,
                        "values": values.tolist(),
                        "artifacts": artifacts,
                        "chunks": chunks,
                        "battery_full": bool(battery_full),
                        "status": "running",
                    },
                )
                print(f"transfer arc checkpoint elapsed_s={cursor:.6f} battery_wh={values[13]:.9f} status={status}", flush=True)
                if status == "failed":
                    break
            if status != "failed" and endpoint < self.duration:
                status = "failed"
                reason = "main propellant" if fuel_time <= life_time else "engine lifetime impulse"
            row = self.sample(cursor, values)
            fuel, impulse = self.resources(cursor)
            final = {
                "et": self.start + cursor,
                "origin_state": np.r_[row["origin_m"], row["origin_velocity_m_s"]].tolist(),
                "com_state": np.r_[row["com_m"], row["com_velocity_m_s"]].tolist(),
                "body_to_inertial": row["rotation"].tolist(),
                "angular_velocity_body_rad_s": values[10:13].tolist(),
                "resources": {
                    "battery_wh": float(values[13]),
                    "main_propellant_kg": fuel,
                    "proximity_nitrogen_kg": self.mount.nitrogen,
                    "lifetime_impulse_ns": impulse,
                },
                "mass_properties": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in row["mass"].items()},
                "generation_w": row["generation_w"],
                "demand_w": row["demand_w"],
                "initial_mass_flow_kg_s": self.flow,
            }
            result = {
                "schema": "observatory-fixed-mode-transfer-result-v1",
                "identity": self.identity,
                "status": status,
                "reason": reason,
                "mode_switch_at_entry": self.mode_switch,
                "completed_s": cursor,
                "final": final,
                "artifacts": artifacts,
                "chunks": chunks,
                "integration_accepted": False,
                "mission_feasible": None,
                "qualification": "fixed-mode simulation component with free attitude; the arc's constant flow starts at entry, stepping from the previous arc's flow with no startup/shutdown transient; no attitude controller, slosh, finite nozzle area, gravity-gradient torque, thermal or mission acceptance; gravity is uniform over the vehicle and applied at its instantaneous COM",
            }
            self.validate()
            atomic_json(output / "result.json", result)
            atomic_json(
                checkpoint,
                {
                    "identity_sha256": digest(self.identity),
                    "cursor_s": cursor,
                    "values": values.tolist(),
                    "artifacts": artifacts,
                    "chunks": chunks,
                    "battery_full": bool(battery_full),
                    "status": status,
                    "result_sha256": sha256(output / "result.json"),
                },
            )
            print(f"transfer arc complete status={status} elapsed_s={cursor:.6f} output={output}", flush=True)
            return result
        except Exception as error:
            atomic_json(output / "failure.json", {"identity_sha256": digest(self.identity), "error": repr(error), "last_checkpoint_s": cursor, "utc": utc()})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("specification", "engineering", "source-pdf", "mount-request", "configuration", "packet", "attempt", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--minimum-altitude-m", type=float, required=True)
    args = parser.parse_args()
    from .ephemeris import Reference

    reference = Reference(args.attempt, json.loads((args.attempt / "outputs/config.json").read_text()))
    candidate = TransferCandidate(args.specification, args.engineering, args.source_pdf)
    config = json.loads(args.configuration.read_text())
    packet = json.loads(args.packet.read_text())
    request = json.loads(args.mount_request.read_text())
    mount = candidate.prepare_mount(request, config["initial"]["proximity_nitrogen_kg"])
    environment = TransferEnvironment(reference, args.attempt, args.minimum_altitude_m)
    pins = [
        {"path": str(path.resolve()), "sha256": sha256(path)}
        for path in (args.configuration, args.packet, args.mount_request, args.attempt / "outputs/config.json")
    ]
    result = TransferArc(mount, environment, config, packet, reference.epoch, pins).run(args.output)
    raise SystemExit(0 if result["status"] == "component_passed" else 1)


if __name__ == "__main__":
    main()
