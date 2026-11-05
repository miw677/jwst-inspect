"""Independently propagate a retained encounter under its applied nozzle history."""

import ast
import copy
import hashlib
import json
import os
import platform
import re
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp

from .common import atomic_json, knob, sha256, utc
from .encounter import Encounter, effective_parameters
from .encounter_validation import solar_disc_visibility
from .harmonics import EarthHarmonics


def reference_controls():
    """Declare numerical controls separately from project scientific acceptance bars."""
    values = {
        name: float(knob("OBS_ENCOUNTER_REFERENCE_" + name.upper(), default))
        for name, default in [
            ("rtol", 1e-12),
            ("position_atol_m", 1e-10),
            ("velocity_atol_m_s", 1e-12),
            ("quaternion_atol", 1e-12),
            ("omega_atol_rad_s", 1e-12),
            ("fuel_atol_kg", 1e-12),
            ("energy_atol_j", 1e-8),
            ("maximum_step_s", 0.2),
        ]
    }
    if any(not np.isfinite(value) or value <= 0 for value in values.values()):
        raise ValueError("reference numerical controls must be finite and positive")
    values["method"] = knob("OBS_ENCOUNTER_REFERENCE_METHOD", "DOP853")
    if values["method"] not in ("DOP853", "RK45"):
        raise ValueError("unsupported independent reference integration method")
    values["atol"] = (
        [values["position_atol_m"]] * 3
        + [values["velocity_atol_m_s"]] * 3
        + [values["quaternion_atol"]] * 4
        + [values["omega_atol_rad_s"]] * 3
        + [values["fuel_atol_kg"], values["energy_atol_j"]]
    )
    return values


def direct_tidal_gravity(relative, displacements, gm):
    """Evaluate separate Newton accelerations in extended precision before differencing."""
    r = np.asarray(relative, dtype=np.longdouble)
    d = np.asarray(displacements, dtype=np.longdouble)
    mu = np.asarray(gm, dtype=np.longdouble)
    observer = d - r
    target_r2 = np.sum(d * d, axis=1)
    observer_r2 = np.sum(observer * observer, axis=1)
    if np.any(target_r2 <= 0) or np.any(observer_r2 <= 0):
        raise ValueError("reference gravity coincides with a source center")
    return np.asarray(
        np.sum(mu[:, None] * (observer / observer_r2[:, None] ** np.longdouble(1.5) - d / target_r2[:, None] ** np.longdouble(1.5)), axis=0), dtype=float
    )


class ReferenceEnvironment:
    """Reconstruct the declared Hermite and spherical interpolation from retained endpoints."""

    def __init__(self, left, right):
        self.left = copy.deepcopy(left)
        self.duration = right["et"] - left["et"]
        if self.duration <= 0:
            raise ValueError("reference environment interval must advance")

        def states(row):
            return (
                [row["target"]["state"]]
                + [body["state"] for body in row["gravitating_bodies"]]
                + ([row["earth_harmonics"]["earth_state"]] if row.get("earth_harmonics") else [])
            )

        a, b = np.asarray(states(left)), np.asarray(states(right))
        self.origin = a[:, :3]
        self.curve = CubicHermiteSpline(
            [0.0, self.duration], np.stack([np.zeros_like(self.origin), b[:, :3] - self.origin]), np.stack([a[:, 3:], b[:, 3:]]), axis=0
        )
        self.rotation = {
            key: Slerp([0.0, self.duration], Rotation.from_matrix([left[key]["body_to_inertial"], right[key]["body_to_inertial"]]))
            for key in ("target", "earth_harmonics")
            if key in left
        }
        self.target_acc = np.asarray([left["target"]["non_gravity_acceleration_m_s2"], right["target"]["non_gravity_acceleration_m_s2"]])
        self.gm = np.asarray([body["gm_m3_s2"] for body in left["gravitating_bodies"]])
        self.radii = np.asarray([body["radius_m"] for body in left["gravitating_bodies"]])
        self.sun = [body["name"] for body in left["gravitating_bodies"]].index("Sun")

    def at(self, elapsed):
        fraction = elapsed / self.duration
        positions = self.origin + self.curve(elapsed)
        result = {
            "target": positions[0],
            "bodies": positions[1 : 1 + len(self.gm)],
            "target_acc": (1 - fraction) * self.target_acc[0] + fraction * self.target_acc[1],
        }
        if "earth_harmonics" in self.rotation:
            result.update(earth_position=positions[-1], earth_rotation=self.rotation["earth_harmonics"]([elapsed]).as_matrix()[0])
        return result


def retained_exhaust_gravity():
    """Read the exhaust-conversion constant from the source-bound actual integrator."""
    tree = ast.parse(Path(__file__).with_name("encounter.py").read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Encounter")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "advance")
    assignments = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "exhaust_speed" for target in node.targets)
    ]
    if (
        len(assignments) != 1
        or not isinstance(assignments[0].value, ast.BinOp)
        or not isinstance(assignments[0].value.op, ast.Mult)
        or not isinstance(assignments[0].value.right, ast.Constant)
    ):
        raise ValueError("retained exhaust constant cannot be identified unambiguously")
    source = float(assignments[0].value.right.value)
    configured = float(knob("OBS_ENCOUNTER_AUDIT_STANDARD_GRAVITY_M_S2", source))
    if not np.isfinite(source) or source <= 0 or configured != source:
        raise ValueError("fixed-input reference cannot change the retained exhaust gravity constant")
    return source


class IndependentEncounterRHS:
    """Evaluate Newton, Euler, radiation and finite-resource equations independently."""

    def __init__(self, engineering, parameters, environment, stores=None):
        self.engineering = copy.deepcopy(engineering)
        self.p = copy.deepcopy(parameters)
        self.environment = environment
        dry = engineering["dry"]
        propulsion = engineering["propulsion"]
        self.dry_mass = dry["mass_kg"]
        self.dry_center = np.asarray(dry["center_of_mass_body_m"])
        self.dry_inertia = np.asarray(dry["inertia_com_body_kg_m2"])
        # stores other than the cold gas do not deplete during proximity flight, so they fold into one fixed rigid body with the dry vehicle
        for name, amount in (stores or {}).items():
            store = engineering["stores"][name]
            spec = engineering["transfer_propulsion"]["tank"] if name == "hydrazine_kg" else None
            if spec is None:
                raise ValueError(f"independent reference has no tank geometry for the carried store {name}")
            sides = np.asarray(spec["dimensions_m"], float)
            center = np.asarray(store["center_m"], float)
            total = self.dry_mass + amount
            combined_center = (self.dry_mass * self.dry_center + amount * center) / total
            tensor = self.dry_inertia + np.diag(amount * (sides @ sides - sides * sides) / 12)
            for mass_i, position in ((self.dry_mass, self.dry_center), (amount, center)):
                delta = position - combined_center
                tensor = tensor + mass_i * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
            self.dry_mass, self.dry_center, self.dry_inertia = total, combined_center, tensor
        self.tank_center = np.asarray(propulsion["propellant_center_m"])
        sides = np.asarray(propulsion["propellant_dimensions_m"])
        self.tank_unit_inertia = np.diag((sides @ sides - sides * sides) / 12)
        separation = self.dry_center - self.tank_center
        self.parallel = (separation @ separation) * np.eye(3) - np.outer(separation, separation)
        nozzles = propulsion["thrusters"]
        self.nozzles = np.asarray([row["position_body_m"] for row in nozzles])
        self.directions = np.asarray([row["thrust_direction_body"] for row in nozzles])
        self.thrust = propulsion["nominal_thrust_n"]
        self.exhaust = propulsion["specific_impulse_s"] * retained_exhaust_gravity()
        dimensions = np.diff(engineering["body_bounds_m"], axis=0)[0]
        self.face_area = np.array([dimensions[1] * dimensions[2], dimensions[0] * dimensions[2], dimensions[0] * dimensions[1]])
        self.pressure_center = np.mean(engineering["body_bounds_m"], axis=0)
        self.capacity = self.p["battery_capacity_wh"] * 3600
        self.earth = None
        if environment.left.get("earth_harmonics"):
            field = environment.left["earth_harmonics"]
            root = Path(field["attempt_root"])
            for name, key in [("egm96.json", "metadata_sha256"), ("egm96_coefficients.npy", "coefficients_sha256")]:
                if sha256(root / "inputs/gravity" / name) != field[key]:
                    raise ValueError("reference Earth coefficient source changed")
            self.earth = EarthHarmonics(root, field["degree"])
        self.fractions = np.zeros(len(nozzles))
        self.evaluations = 0

    def mass_properties(self, fuel):
        total = self.dry_mass + fuel
        center = (self.dry_mass * self.dry_center + fuel * self.tank_center) / total
        inertia = self.dry_inertia + fuel * self.tank_unit_inertia + (self.dry_mass * fuel / total) * self.parallel
        derivative = self.tank_unit_inertia + (self.dry_mass / total) ** 2 * self.parallel
        return total, center, inertia, derivative

    def __call__(self, elapsed, state):
        self.evaluations += 1
        relative = state[:3]
        velocity = state[3:6]
        quaternion = state[6:10]
        omega = state[10:13]
        fuel = state[13]
        energy = state[14]
        if fuel <= 0 or not np.isfinite(state).all():
            raise ValueError("reference exhausted fuel or encountered a nonfinite state")
        rotation = Rotation.from_quat(quaternion).as_matrix()
        mass, center, inertia, inertia_per_fuel = self.mass_properties(fuel)
        env = self.environment.at(elapsed)
        source = self.environment.left
        displacements = np.asarray(env["bodies"], dtype=np.longdouble) - np.asarray(env["target"], dtype=np.longdouble)
        gravity = direct_tidal_gravity(relative, displacements, self.environment.gm)
        position = env["target"] + relative
        sun = env["bodies"][self.environment.sun]
        ray = position - sun
        distance = np.linalg.norm(ray)
        direction = ray / distance
        visibility = 1.0
        for index, occulter in enumerate(env["bodies"]):
            if index != self.environment.sun:
                visibility = min(
                    visibility,
                    float(
                        solar_disc_visibility(
                            position[None, :], sun[None, :], occulter[None, :], self.environment.radii[self.environment.sun], self.environment.radii[index]
                        )[0]
                    ),
                )
        constants = source["constants"]
        irradiance = visibility * constants["solar_irradiance_w_m2"] * (constants["au_m"] / distance) ** 2
        projected_area = np.abs(rotation.T @ direction) @ self.face_area
        radiation_force = direction * (irradiance / constants["speed_of_light_m_s"] * self.p["srp_reflectivity"] * projected_area)
        solar_power = irradiance * self.p["solar_panel_area_each_m2"] * self.p["solar_cell_efficiency"] * abs(rotation[:, 1] @ direction)
        nozzle_force = self.fractions[:, None] * self.thrust * self.directions
        flow = self.fractions * self.thrust / self.exhaust
        fuel_rate = -float(flow.sum())
        lever = self.nozzles - center
        force = nozzle_force.sum(axis=0) - np.sum(flow[:, None] * np.cross(omega, lever), axis=0)
        torque = np.sum(np.cross(lever, nozzle_force) - flow[:, None] * np.cross(lever, np.cross(omega, lever)), axis=0) + np.cross(
            self.pressure_center - center, rotation.T @ radiation_force
        )
        angular_acceleration = np.linalg.solve(inertia, torque - inertia_per_fuel @ omega * fuel_rate - np.cross(omega, inertia @ omega))
        nonspherical = np.zeros(3)
        if self.earth is not None:
            earth_rotation = env["earth_rotation"]
            local = earth_rotation.T @ (position - env["earth_position"])
            nonspherical = earth_rotation @ self.earth.acceleration(local)
        acceleration = gravity + radiation_force / mass + nonspherical - env["target_acc"] + rotation @ force / mass
        q_vector, q_scalar = quaternion[:3], quaternion[3]
        q_rate = np.r_[0.5 * (q_scalar * omega + np.cross(q_vector, omega)), -0.5 * (q_vector @ omega)]
        electrical_power = solar_power - self.p["avionics_power_w"] - getattr(self, "lamp_load_w", 0.0) - self.p["valve_power_each_w"] * float(self.fractions.sum())
        if energy >= self.capacity and electrical_power > 0:
            electrical_power = 0.0
        return np.r_[velocity, acceleration, q_rate, angular_acceleration, fuel_rate, electrical_power]


def reference_state(packet):
    return np.r_[
        packet["relative_com_state"],
        Rotation.from_matrix(packet["body_to_inertial"]).as_quat(),
        packet["angular_velocity_body_rad_s"],
        packet["resources"]["propellant_kg"],
        packet["resources"]["battery_energy_j"],
    ]


def reference_samples(states):
    values = np.asarray(states)
    rotations = Rotation.from_quat(values[:, 6:10]).as_matrix().reshape(-1, 9)
    return np.c_[values[:, :6], rotations, values[:, 10:15]]


def recorded_samples(records):
    return np.asarray(
        [
            list(row["relative_com_state"])
            + np.asarray(row["body_to_inertial"]).reshape(-1).tolist()
            + list(row["angular_velocity_body_rad_s"])
            + [row["resources"]["propellant_kg"], row["resources"]["battery_energy_j"]]
            for row in records
        ],
        float,
    )


def integrate_reference_interval(rhs, initial, rows, controls):
    """Stop at every applied-input discontinuity while carrying one continuous reference state."""
    count = len(rows)
    h = rhs.environment.duration / count
    fractions = np.asarray([row["actuators"]["thruster_fraction"] for row in rows])
    state = np.asarray(initial, float).copy()
    if not np.isfinite(fractions).all() or np.any(fractions < 0) or np.any(fractions > 1):
        raise ValueError("reference nozzle fractions lie outside the retained actuator bounds")
    # lamp commands take effect at interval boundaries, so the recorded lamp load is one constant across the interval
    lamps = {float(row["actuators"].get("lamp_load_w", 0.0)) for row in rows}
    if len(lamps) > 1:
        raise ValueError(f"the recorded lamp load changes inside one interval: {sorted(lamps)}")
    rhs.lamp_load_w = lamps.pop() if lamps else 0.0
    edges = np.r_[0, 1 + np.flatnonzero(np.any(fractions[1:] != fractions[:-1], axis=1)), count]
    samples = np.empty((count, len(state)))
    maximum_quaternion_drift = 0.0
    maximum_energy_projection = 0.0
    evaluations = rhs.evaluations
    for start, end in zip(edges[:-1], edges[1:], strict=False):
        rhs.fractions = fractions[start]
        times = np.arange(start + 1, end + 1) * h
        stop = end * h
        solution = solve_ivp(
            rhs,
            (start * h, stop),
            state,
            method=controls["method"],
            rtol=controls["rtol"],
            atol=controls["atol"],
            max_step=controls["maximum_step_s"],
            dense_output=True,
        )
        if not solution.success or solution.t[-1] != stop:
            raise RuntimeError(f"independent reference integration failed: {solution.message}")
        values = solution.sol(times).T
        maximum_quaternion_drift = max(maximum_quaternion_drift, float(np.max(abs(np.linalg.norm(values[:, 6:10], axis=1) - 1))))
        maximum_energy_projection = max(maximum_energy_projection, float(np.max(np.maximum(values[:, 14] - rhs.capacity, 0.0))))
        values[:, 6:10] /= np.linalg.norm(values[:, 6:10], axis=1)[:, None]
        values[:, 14] = np.minimum(rhs.capacity, values[:, 14])
        if np.any(values[:, 13] <= 0) or np.any(values[:, 14] <= 0):
            raise ValueError("independent reference exhausted an actual finite resource")
        samples[start:end] = values
        state = values[-1].copy()
    return (
        state,
        reference_samples(samples),
        {
            "evaluations": rhs.evaluations - evaluations,
            "constant_input_segments": len(edges) - 1,
            "original_input_intervals": count,
            "maximum_quaternion_projection": maximum_quaternion_drift,
            "maximum_energy_projection_j": maximum_energy_projection,
        },
    )


def sample_residuals(actual, reference):
    actual = np.asarray(actual)
    reference = np.asarray(reference)
    if actual.shape != reference.shape or actual.ndim != 2 or actual.shape[1] != 20 or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("encounter trajectory sample shapes or values differ")
    rotations = np.swapaxes(reference[:, 6:15].reshape(-1, 3, 3), 1, 2) @ actual[:, 6:15].reshape(-1, 3, 3)
    return {
        "position_m": np.linalg.norm(actual[:, :3] - reference[:, :3], axis=1),
        "velocity_m_s": np.linalg.norm(actual[:, 3:6] - reference[:, 3:6], axis=1),
        "attitude_rad": Rotation.from_matrix(rotations).magnitude(),
        "angular_velocity_rad_s": np.linalg.norm(actual[:, 15:18] - reference[:, 15:18], axis=1),
        "propellant_kg": abs(actual[:, 18] - reference[:, 18]),
        "battery_energy_j": abs(actual[:, 19] - reference[:, 19]),
    }


def project_reference_limits(text):
    """Read published provisional discrepancy bars without allocating an integration sub-budget."""
    pattern = r"95th-percentile fast-versus-reference position discrepancy at most ([0-9.]+) metres and velocity discrepancy at most ([0-9.]+) metres per second over a thirty-minute mission"
    match = re.search(pattern, text)
    if not match:
        raise ValueError("published G3-05 nominal discrepancy limits are absent")
    return {
        "position_m": float(match.group(1)),
        "velocity_m_s": float(match.group(2)),
        "nominal_horizon_s": 30 * 60,
        "percentile": 95.0,
        "status": "provisional project targets",
        "integration_sub_budget": None,
        "extended_horizon": "report the same bars provisionally outside the nominal duration; no new scientific acceptance claim",
    }


def source_definitions(text):
    """Keep same-named class methods separate in numerical source-equivalence checks."""
    result = {}

    def visit(node, prefix=""):
        for child in node.body:
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                result[name] = ast.dump(child, include_attributes=False)
                if isinstance(child, ast.ClassDef):
                    visit(child, name + ".")

    visit(ast.parse(text))
    return result


def trajectory_contract(trial, audit_path, acceptance_path):
    """Bind retained receipts, actual original source and unchanged present integration equations."""
    retained_exhaust_gravity()
    trial = Path(trial)
    audit = json.loads(Path(audit_path).read_text())
    inputs = json.loads((trial / "inputs.json").read_text())
    if audit["status"] != "verified" or audit["trial"] != str(trial) or audit["input_sha256"] != sha256(trial / "inputs.json"):
        raise ValueError("trajectory input does not match its verified receipt audit")
    terminal = Path(audit["terminal"]["path"])
    if sha256(terminal) != audit["terminal"]["sha256"]:
        raise ValueError("trajectory terminal receipt changed")
    original = {Path(path).name: Path(path) for path in inputs["source"]}
    proof = {}
    for module, names in {
        "encounter.py": (
            "resolved_config",
            "validate_environment",
            "differential_gravity",
            "EnvironmentInterval",
            "pointing",
            "swept_clearance",
            "Encounter.__init__",
            "Encounter.safety",
            "Encounter.mass_for_fuel",
            "Encounter.wrench",
            "Encounter.sunlight",
            "Encounter.advance",
            "Encounter.resources",
            "Encounter.target_state",
            "Encounter.state",
        ),
        "veritas_asset.py": ("box_inertia", "combine_mass", "mass_properties"),
        "harmonics.py": ("EarthHarmonics",),
    }.items():
        # the mass model moved out of the USD composition module; a trial retained before the move names its original file, a newer trial names veritas_mass.py
        current = Path(__file__).with_name({"veritas_asset.py": "veritas_mass.py"}.get(module, module))
        if module not in original and current.name not in original:
            raise ValueError(f"retained trial names no source for {module}")
        old = original.get(module) or original[current.name]
        if sha256(old) != inputs["source"][str(old)]:
            raise ValueError(f"original trajectory source changed: {module}")
        a, b = source_definitions(old.read_text()), source_definitions(current.read_text())
        for name in names:
            if name not in a or a[name] != b.get(name):
                raise ValueError(f"current integration equation differs from retained trial: {module}:{name}")
        proof[module] = {"original_sha256": sha256(old), "current_sha256": sha256(current), "unchanged_definitions": list(names)}
    first = read_trajectory_receipt(audit["intervals"][0])
    checkpoint_path = Path(audit["intervals"][0]["path"]).with_suffix(".checkpoint.json")
    checkpoint = json.loads(checkpoint_path.read_text())
    if (
        checkpoint["receipt_sha256"] != audit["intervals"][0]["sha256"]
        or hashlib.sha256(json.dumps(checkpoint["core"], sort_keys=True, allow_nan=False).encode()).hexdigest() != first["checkpoint_core_sha256"]
    ):
        raise ValueError("trajectory initial state/resources checkpoint changed")
    if not first["initialization"] or first["state"]["step_id"] != 0:
        raise ValueError("trajectory reference must begin at the accepted initial encounter state")
    if (
        inputs["configuration"]["parameters"] != checkpoint["core"]["config"]["parameters"]
        or checkpoint["core"]["p"] != effective_parameters(checkpoint["core"]["engineering"], checkpoint["core"]["config"])
    ):
        raise ValueError("trajectory declared parameters differ from the accepted initial checkpoint")
    return {
        "trial": str(trial),
        "audit": audit,
        "inputs": inputs,
        "initial": first,
        "checkpoint": checkpoint,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "source_equivalence": proof,
        "limits": project_reference_limits(Path(acceptance_path).read_text()),
        "acceptance_sha256": sha256(acceptance_path),
    }


def read_trajectory_receipt(descriptor):
    path = Path(descriptor["path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != descriptor["sha256"]:
        raise ValueError(f"trajectory interval bytes changed: {path}")
    return json.loads(data)


def trajectory_core(checkpoint, divisor, terminal_epoch):
    """Restore source-bound physical state while replacing feedback with accepted applied inputs."""
    stored = checkpoint["core"]
    configuration = copy.deepcopy(stored["config"])
    configuration["parameters"]["integration_step_s"] /= divisor
    environment = {f"OBS_ENCOUNTER_{key.upper()}": str(value) for key, value in configuration["parameters"].items()}
    with patch.dict(os.environ, environment):
        core = Encounter(stored["engineering"], configuration, stored["environment"])
    arrays = {key for key, value in core.__dict__.items() if isinstance(value, np.ndarray)}
    preserved = {"identity", "branch", "config", "p"}
    if set(stored) != set(core.__dict__) - {"earth_model"}:
        raise ValueError("retained trajectory checkpoint schema differs from current numerical core")
    for key, value in stored.items():
        if key not in preserved:
            setattr(core, key, np.asarray(value, float) if key in arrays else copy.deepcopy(value))
    core.stop_actuation()
    core.next_control = terminal_epoch + core.p["maximum_environment_interval_s"]
    core.branch = hashlib.sha256(
        json.dumps({"source": core.identity, "initial_source": stored["identity"], "mode": "fixed_applied_input", "divisor": divisor}, sort_keys=True).encode()
    ).hexdigest()
    return core


def integrate_midpoint_interval(core, receipt, divisor):
    """Refine integration while retaining every original applied-nozzle interval exactly."""
    rows = receipt["physics_steps"]
    duration = receipt["environment"]["et"] - core.et
    count = len(rows)
    expected = count * divisor
    called = 0
    fractions = np.asarray([row["actuators"]["thruster_fraction"] for row in rows])
    plume_conflicts = 0
    if not count or expected != int(expected) or divisor < 1 or not np.isfinite(fractions).all() or np.any(fractions < 0) or np.any(fractions > 1):
        raise ValueError("invalid fixed-input interval or refinement divisor")
    core.config["parameters"]["integration_step_s"] = core.p["integration_step_s"] = float(np.nextafter(duration / expected, np.inf))
    core.identity["configuration_sha256"] = hashlib.sha256(json.dumps(core.config, sort_keys=True).encode()).hexdigest()

    def pulses(step, enabled):
        nonlocal called, plume_conflicts
        if called >= expected:
            raise ValueError("refined integrator requested excess applied-input samples")
        on = fractions[called // divisor].copy()
        plume_conflicts += int(np.any((on > 0) & ~enabled))
        called += 1
        return on

    core.pulses = pulses
    try:
        core.advance(receipt["environment"])
    finally:
        del core.pulses
    if called != expected or len(core.interval_records) != expected:
        raise ValueError("fixed-input integration did not preserve the original physical interval count")
    return recorded_samples(core.interval_records[divisor - 1 :: divisor]), {
        "steps": expected,
        "original_input_intervals": count,
        "plume_mask_conflict_substeps": plume_conflicts,
        "status": core.status,
        "phase": "source phase remains metadata; feedback phase switching is not recomputed",
    }


def validate_reference_grid(left, right, rows):
    """Check exact epochs produced by the source-bound uniform-step integrator."""
    if not rows:
        raise ValueError("trajectory source interval has no samples")
    h = (right["et"] - left["et"]) / len(rows)
    expected = np.asarray([left["et"] + (index + 1) * h for index in range(len(rows))])
    actual = np.asarray([row["et"] for row in rows])
    if h <= 0 or not np.array_equal(actual, expected):
        raise ValueError("trajectory source sample epochs differ from the declared uniform grid")


def pilot_indices(contract):
    """Choose recorded phase midpoints solely for a labeled cost pilot."""
    audit = contract["audit"]
    duration = audit["physical_duration_s"]
    count = len(audit["intervals"]) - 1
    elapsed = 0.0
    selected = []
    for phase, row in audit["phase_durations"].items():
        midpoint = elapsed + row["physical_duration_s"] / 2
        index = min(count, max(1, int(midpoint / duration * count) + 1))
        selected.append((phase, index))
        elapsed += row["physical_duration_s"]
    return selected


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def validate_cached_endpoint(record, actual, mode):
    """Bind a resumable physical state to its already hashed sample endpoint."""
    if mode == "independent":
        endpoint = reference_samples(np.asarray(record["reference_state"])[None, :])[0]
    else:
        core = record["core_checkpoint"]
        endpoint = np.r_[core["relative"], core["velocity"], np.asarray(core["rotation"]).reshape(-1), core["omega"], core["fuel"], core["energy_j"]]
        if core["et"] != record["end_et"]:
            raise ValueError("cached midpoint epoch differs from its sample endpoint")
    if not np.array_equal(endpoint, actual[-1]):
        raise ValueError("cached trajectory physical state differs from its sample endpoint")


def run_trajectory_reference(trial, audit_path, acceptance_path, directory, mode="independent", divisor=2, pilot=False):
    """Checkpoint a fixed-input full-horizon comparison or explicitly separate phase cost pilot."""
    if mode not in ("independent", "midpoint") or type(divisor) is not int or divisor < 1:
        raise ValueError("invalid trajectory reference mode or step divisor")
    contract = trajectory_contract(trial, audit_path, acceptance_path)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    controls = reference_controls()
    audit = contract["audit"]
    first = contract["initial"]
    terminal_epoch = first["state"]["et"] + audit["physical_duration_s"]
    indices = pilot_indices(contract) if pilot else [("continuous", index) for index in range(1, len(audit["intervals"]))]
    identity = {
        "schema": "observatory-encounter-trajectory-reference-v1",
        "trial": str(trial),
        "receipt_audit_sha256": sha256(audit_path),
        "initial_checkpoint_sha256": contract["checkpoint_sha256"],
        "trial_inputs_sha256": sha256(Path(trial) / "inputs.json"),
        "acceptance_sha256": contract["acceptance_sha256"],
        "source_equivalence": contract["source_equivalence"],
        "validator_sha256": sha256(__file__),
        "solar_auditor_sha256": sha256(Path(__file__).with_name("encounter_validation.py")),
        "mode": mode,
        "divisor": divisor,
        "pilot": pilot,
        "controls": controls,
        "limits": contract["limits"],
        "physics_knobs": {
            name: knob(name, default)
            for name, default in [
                ("OBS_GRAVITY_FAST_LEGENDRE_MAX_DEGREE", 80),
                ("OBS_GRAVITY_POLE_COSINE", 1e-6),
                ("OBS_GRAVITY_POLE_DIFFERENCE_FRACTION", 1e-6),
                ("OBS_ENCOUNTER_AUDIT_STANDARD_GRAVITY_M_S2", 9.80665),
            ]
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "extended_precision_bits": int(np.finfo(np.longdouble).nmant),
        },
        "qualification": "fixed recorded applied-nozzle inputs; continuous propagated state with no truth reseeding in full mode; independent RHS shares the coefficient-bound Earth harmonic evaluator; no closed-controller, interpolation-error, physical-model uncertainty, native or full-mission acceptance",
    }
    input_path = directory / "inputs.json"
    accepted_count = 0
    if input_path.exists():
        if json.loads(input_path.read_text()) != identity:
            raise ValueError("trajectory reference resume identity changed")
        progress_path = directory / "progress.json"
        if progress_path.exists():
            saved = json.loads(progress_path.read_text())
            last = saved["last_chunk"]
            if sha256(last["path"]) != last["sha256"]:
                raise ValueError("latest accepted trajectory checkpoint changed")
            accepted_count = saved["completed_intervals"]
        print(f"Encounter trajectory cache resume path={directory} mode={mode} pilot={pilot}", flush=True)
    else:
        atomic_json(input_path, identity)
        print(f"Encounter trajectory cache miss path={directory} mode={mode} pilot={pilot}", flush=True)
    started = time.perf_counter()
    reference = None
    core = None
    rhs = None
    left = first["environment"]
    source_step = first["state"]["step_id"]
    completed = []
    previous = None
    all_residuals = {}
    all_times = []
    total_work = 0.0
    cached = 0
    for phase, index in indices:
        descriptor = audit["intervals"][index]
        receipt = read_trajectory_receipt(descriptor)
        rows = receipt["physics_steps"]
        chunk = directory / f"interval_{index:06d}.json"
        npz = chunk.with_suffix(".npz")
        if pilot:
            preceding = read_trajectory_receipt(audit["intervals"][index - 1])
            checkpoint_path = Path(audit["intervals"][index - 1]["path"]).with_suffix(".checkpoint.json")
            checkpoint = json.loads(checkpoint_path.read_text())
            if (
                checkpoint["receipt_sha256"] != audit["intervals"][index - 1]["sha256"]
                or hashlib.sha256(json.dumps(checkpoint["core"], sort_keys=True, allow_nan=False).encode()).hexdigest() != preceding["checkpoint_core_sha256"]
            ):
                raise ValueError("pilot physical checkpoint changed")
            left = preceding["environment"]
            source_step = preceding["state"]["step_id"]
            reference = reference_state(preceding["state"])
            core = trajectory_core(checkpoint, divisor, terminal_epoch) if mode == "midpoint" else None
        elif reference is None and core is None:
            reference = reference_state(first["state"])
            core = trajectory_core(contract["checkpoint"], divisor, terminal_epoch) if mode == "midpoint" else None
        validate_reference_grid(left, receipt["environment"], rows)
        if not rows or rows[0]["step_id"] != source_step + 1 or rows[-1]["step_id"] != source_step + len(rows):
            raise ValueError("trajectory sample grid has a gap or duplicate")
        expected_input = {
            "receipt_sha256": descriptor["sha256"],
            "previous_chunk_sha256": None if pilot else previous,
            "input_manifest_sha256": sha256(input_path),
        }
        if chunk.exists():
            record = json.loads(chunk.read_text())
            if record["input"] != expected_input or sha256(npz) != record["samples_sha256"]:
                raise ValueError("trajectory cached interval identity or output changed")
            with np.load(npz, allow_pickle=False) as data:
                actual = data["actual"]
                reference_rows = data["recorded"]
                times = data["elapsed_s"]
            validate_cached_endpoint(record, actual, mode)
            reference = np.asarray(record["reference_state"], float) if record["reference_state"] is not None else None
            if mode == "midpoint":
                core = Encounter.restore(record["core_checkpoint"])
            cached += 1
        else:
            chunk_started = time.perf_counter()
            print(f"Encounter trajectory interval start index={index} mode={mode} pilot_phase={phase} source_steps={len(rows)}", flush=True)
            if mode == "independent":
                environment = ReferenceEnvironment(left, receipt["environment"])
                if rhs is None:
                    rhs = IndependentEncounterRHS(
                        contract["checkpoint"]["core"]["engineering"],
                        effective_parameters(contract["checkpoint"]["core"]["engineering"], contract["inputs"]["configuration"]),
                        environment,
                        contract["checkpoint"]["core"].get("stores", {}),
                    )
                else:
                    rhs.environment = environment
                reference, actual, work = integrate_reference_interval(rhs, reference, rows, controls)
            else:
                actual, work = integrate_midpoint_interval(core, receipt, divisor)
            reference_rows = recorded_samples(rows)
            times = np.asarray([row["et"] - first["state"]["et"] for row in rows])
            atomic_npz(npz, actual=actual, recorded=reference_rows, elapsed_s=times, step_id=np.asarray([row["step_id"] for row in rows]))
            stored = (
                None
                if core is None
                else {
                    key: (value.tolist() if isinstance(value, np.ndarray) else copy.deepcopy(value))
                    for key, value in core.__dict__.items()
                    if key not in ("interval_records", "earth_model")
                }
            )
            record = {
                "input": expected_input,
                "index": index,
                "pilot_phase": phase,
                "samples_sha256": sha256(npz),
                "reference_state": None if reference is None else reference.tolist(),
                "core_checkpoint": stored,
                "work": work,
                "wall_elapsed_s": time.perf_counter() - chunk_started,
                "sample_count": len(rows),
                "physical_duration_s": receipt["environment"]["et"] - left["et"],
                "end_et": receipt["environment"]["et"],
            }
            atomic_json(chunk, record)
        errors = sample_residuals(actual, reference_rows)
        for name, value in errors.items():
            all_residuals.setdefault(name, []).append(value)
        all_times.append(times)
        total_work += record["wall_elapsed_s"]
        left = receipt["environment"]
        source_step = receipt["state"]["step_id"]
        previous = sha256(chunk)
        completed.append(
            {
                "index": index,
                "phase": phase,
                "path": str(chunk),
                "sha256": previous,
                "wall_elapsed_s": record["wall_elapsed_s"],
                "physical_duration_s": record["physical_duration_s"],
                "work": record["work"],
            }
        )
        if len(completed) >= accepted_count:
            atomic_json(
                directory / "progress.json",
                {
                    "status": "running",
                    "mode": mode,
                    "pilot": pilot,
                    "completed_intervals": len(completed),
                    "selected_intervals": len(indices),
                    "end_et": left["et"],
                    "retained_compute_s": total_work,
                    "current_wall_s": time.perf_counter() - started,
                    "cached_intervals": cached,
                    "last_chunk": completed[-1],
                },
            )
        print(f"Encounter trajectory interval complete index={index} end_et={left['et']} work={record['work']} wall_s={record['wall_elapsed_s']}", flush=True)
    times = np.concatenate(all_times)
    metrics = {}
    for scope, mask in [
        ("nominal", times <= contract["limits"]["nominal_horizon_s"]),
        ("selected_cost_intervals" if pilot else "entire_declared_horizon", np.ones(len(times), bool)),
    ]:
        metrics[scope] = {}
        for name, chunks in all_residuals.items():
            values = np.concatenate(chunks)[mask]
            if len(values):
                metrics[scope][name] = {
                    "sample_count": len(values),
                    "maximum": float(np.max(values)),
                    "p95": float(np.percentile(values, contract["limits"]["percentile"])),
                    "provisional_bar": contract["limits"].get(name),
                    "within_provisional_bar": None
                    if pilot or name not in contract["limits"]
                    else bool(np.percentile(values, contract["limits"]["percentile"]) <= contract["limits"][name]),
                }
    estimates = {}
    if pilot:
        for row in completed:
            estimates[row["phase"]] = row["wall_elapsed_s"] / row["physical_duration_s"] * audit["phase_durations"][row["phase"]]["physical_duration_s"]
    result = {
        "schema": identity["schema"],
        "status": "pilot_completed" if pilot else "comparison_completed",
        "created_utc": utc(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "mode": mode,
        "divisor": divisor,
        "sample_count": len(times),
        "declared_horizon_s": audit["physical_duration_s"],
        "computed_physical_duration_s": sum(row["physical_duration_s"] for row in completed),
        "cached_intervals": cached,
        "current_wall_s": time.perf_counter() - started,
        "retained_compute_s": total_work,
        "project_limits": contract["limits"],
        "metrics_against_original_midpoint": metrics,
        "intervals": completed,
        "pilot_estimated_full_compute_s_by_phase": estimates,
        "pilot_estimated_full_compute_s": sum(estimates.values()) if pilot else None,
        "input_sha256": sha256(input_path),
        "qualification": identity["qualification"] + "; pilot intervals are disjoint cost measurements, never full-horizon validation"
        if pilot
        else identity["qualification"] + "; compare refined midpoint outputs with this independent reference before attributing error or reporting convergence",
    }
    atomic_json(directory / "result.json", result)
    print(f"Encounter trajectory reference finished status={result['status']} samples={len(times)} output={directory}", flush=True)
    return result


def _comparison_inputs(directory):
    directory = Path(directory)
    inputs = json.loads((directory / "inputs.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    if result["input_sha256"] != sha256(directory / "inputs.json") or result["status"] != "comparison_completed" or inputs["pilot"]:
        raise ValueError("convergence comparison requires a completed continuous full-horizon result")
    if result["computed_physical_duration_s"] != result["declared_horizon_s"]:
        raise ValueError("comparison has an incomplete declared horizon")
    return inputs, result


def _comparison_chunk(descriptor):
    path = Path(descriptor["path"])
    if sha256(path) != descriptor["sha256"]:
        raise ValueError("comparison checkpoint changed")
    row = json.loads(path.read_text())
    data_path = path.with_suffix(".npz")
    if sha256(data_path) != row["samples_sha256"]:
        raise ValueError("comparison sample bytes changed")
    with np.load(data_path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def compare_trajectory_references(reference_directory, candidate_directories, directory):
    """Separate fixed-input numerical refinement from controller and physical-model validity."""
    reference_inputs, reference_result = _comparison_inputs(reference_directory)
    if reference_inputs["mode"] != "independent":
        raise ValueError("comparison requires a separately implemented reference RHS")
    candidates = [(Path(path), *_comparison_inputs(path)) for path in candidate_directories]
    candidates.sort(key=lambda row: row[1]["divisor"])
    divisors = [row[1]["divisor"] for row in candidates]
    if len(divisors) < 2 or len(set(divisors)) != len(divisors):
        raise ValueError("comparison requires distinct midpoint refinement levels")
    keys = (
        "trial",
        "receipt_audit_sha256",
        "initial_checkpoint_sha256",
        "trial_inputs_sha256",
        "acceptance_sha256",
        "source_equivalence",
        "limits",
        "physics_knobs",
        "runtime",
    )
    for path, inputs, result in candidates:
        if inputs["mode"] != "midpoint" or any(inputs[key] != reference_inputs[key] for key in keys):
            raise ValueError(f"comparison workload identity changed: {path}")
        if [row["index"] for row in result["intervals"]] != [row["index"] for row in reference_result["intervals"]]:
            raise ValueError("comparison interval grids differ")
    accumulator = {}
    all_times = []
    for offset, descriptor in enumerate(reference_result["intervals"]):
        reference = _comparison_chunk(descriptor)
        actuals = {"original_midpoint": reference["recorded"]}
        all_times.append(reference["elapsed_s"])
        for path, inputs, result in candidates:
            sample = _comparison_chunk(result["intervals"][offset])
            if any(not np.array_equal(sample[key], reference[key]) for key in ("recorded", "elapsed_s", "step_id")):
                raise ValueError("comparison source sample grids differ")
            actuals[f"midpoint_divisor_{inputs['divisor']}"] = sample["actual"]
        pairs = [(name, sample, reference["actual"]) for name, sample in actuals.items()]
        for left, right in zip(divisors[:-1], divisors[1:], strict=False):
            pairs.append((f"refinement_{left}_to_{right}", actuals[f"midpoint_divisor_{left}"], actuals[f"midpoint_divisor_{right}"]))
        for name, actual, expected in pairs:
            for quantity, values in sample_residuals(actual, expected).items():
                accumulator.setdefault((name, quantity), []).append(values)
    times = np.concatenate(all_times)
    metrics = []
    limits = reference_inputs["limits"]
    for scope, mask in [("nominal", times <= limits["nominal_horizon_s"]), ("entire_declared_horizon", np.ones(len(times), bool))]:
        for (name, quantity), chunks in accumulator.items():
            values = np.concatenate(chunks)[mask]
            if len(values):
                metrics.append(
                    {
                        "scope": scope,
                        "comparison": name,
                        "quantity": quantity,
                        "samples": len(values),
                        "maximum": float(np.max(values)),
                        "rms": float(np.sqrt(np.mean(values**2))),
                        "p95": float(np.percentile(values, limits["percentile"])),
                        "provisional_bar": limits.get(quantity),
                        "within_provisional_bar": None if quantity not in limits else bool(np.percentile(values, limits["percentile"]) <= limits[quantity]),
                    }
                )
    lookup = {(row["scope"], row["comparison"], row["quantity"]): row["p95"] for row in metrics}
    orders = []
    for scope in ("nominal", "entire_declared_horizon"):
        for quantity in sample_residuals(reference["actual"], reference["recorded"]):
            for left, right in zip(divisors[:-1], divisors[1:], strict=False):
                a = lookup.get((scope, f"midpoint_divisor_{left}", quantity))
                b = lookup.get((scope, f"midpoint_divisor_{right}", quantity))
                if a is not None and b is not None:
                    orders.append(
                        {
                            "scope": scope,
                            "quantity": quantity,
                            "left_divisor": left,
                            "right_divisor": right,
                            "p95_ratio": None if b == 0 else a / b,
                            "observed_order": None if a <= 0 or b <= 0 else float(np.log(a / b) / np.log(right / left)),
                        }
                    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "reference": {"directory": str(reference_directory), "result_sha256": sha256(Path(reference_directory) / "result.json")},
        "candidates": {str(path): sha256(path / "result.json") for path, _, _ in candidates},
        "comparison_source_sha256": sha256(__file__),
    }
    if (directory / "inputs.json").exists() and json.loads((directory / "inputs.json").read_text()) != identity:
        raise ValueError("comparison output identity changed")
    atomic_json(directory / "inputs.json", identity)
    import csv

    temporary = directory / "metrics.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(directory / "metrics.csv")
    result = {
        "status": "compared",
        "project_limits": limits,
        "metrics": metrics,
        "observed_p95_orders": orders,
        "metrics_sha256": sha256(directory / "metrics.csv"),
        "input_sha256": sha256(directory / "inputs.json"),
        "qualification": "fixed applied-input numerical comparison only; no assigned stricter integration sub-budget, controller sensitivity, interpolation or physical-model acceptance; extended-horizon project bars remain provisional",
    }
    atomic_json(directory / "result.json", result)
    print(f"Encounter convergence comparison complete output={directory} levels={divisors}", flush=True)
    return result
