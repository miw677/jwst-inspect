"""Integrate a finite-actuator inspection baseline in a target-relative inertial frame."""

import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation, Slerp

from .array_drive import array_illumination, commanded_illumination, upright_reference, wing_drive_angle
from .common import knob, sha256
from .dynamics import shadow_fraction
from .harmonics import EarthHarmonics
from .pulse_coherence import modulate
from .veritas_mass import mass_properties, propellant_stores, rigid_body_from_dry


def resolved_config(config):
    result = copy.deepcopy(config)
    if result.get("schema") != "observatory-encounter-config-v1":
        raise ValueError("unsupported encounter configuration")
    # every numeric parameter is a positive finite knob; the named choices below are validated by the module that reads them
    named = {"attitude_up_reference": ("ecliptic_north", "target_ring")}
    parameters = {}
    for key, value in result["parameters"].items():
        resolved = knob("OBS_ENCOUNTER_" + key.upper(), value)
        if key in named:
            if resolved not in named[key]:
                raise ValueError(f"encounter parameter {key} must be one of {named[key]}; found {resolved!r}")
            parameters[key] = str(resolved)
            continue
        parameters[key] = float(resolved)
        if not np.isfinite(parameters[key]) or parameters[key] <= 0:
            raise ValueError(f"encounter parameter {key} must be finite and positive; found {resolved!r}")
    result["parameters"] = parameters
    p = result["parameters"]
    if p["survey_surface_clearance_m"] <= p["minimum_surface_clearance_m"] or p["initial_surface_clearance_m"] <= p["survey_surface_clearance_m"]:
        raise ValueError("encounter clearance ordering is invalid")
    if max(p["approach_speed_m_s"], p["survey_speed_m_s"]) > p["maximum_relative_speed_m_s"]:
        raise ValueError("guidance speed exceeds safety limit")
    if p["maximum_command_angular_rate_rad_s"] >= p["maximum_angular_rate_rad_s"]:
        raise ValueError("commanded angular rate must retain reserve below the safety limit")
    if not 0 < p["battery_abort_fraction"] < p["initial_battery_fraction"] <= 1:
        raise ValueError("battery fractions are invalid")
    return result


def effective_parameters(engineering, config):
    """Return the working parameters: the declared configuration plus the vehicle's continuous payload load."""
    parameters = dict(config["parameters"])
    # the payload draw is a vehicle property carried by the engineering record, so the declared configuration and its identity never absorb it
    payload_w = float(((engineering.get("geometry_provenance") or {}).get("power") or {}).get("payload_continuous_w", 0.0))
    if payload_w:
        parameters["avionics_power_w"] = float(parameters["avionics_power_w"]) + payload_w
    return parameters


def validate_environment(value):
    row = copy.deepcopy(value)
    if row.get("schema") != "observatory-encounter-environment-v1" or row.get("frame") != "ECLIPJ2000" or row.get("origin") != "SSB":
        raise ValueError("encounter requires explicit SSB/ECLIPJ2000 SI environment")
    if not np.isfinite(row["et"]) or not row.get("branch") or not row.get("provenance"):
        raise ValueError("environment epoch, branch and provenance are required")
    target = row["target"]
    matrix = np.asarray(target["body_to_inertial"], float)
    if (
        matrix.shape != (3, 3)
        or not np.allclose(matrix.T @ matrix, np.eye(3), atol=knob("OBS_ENCOUNTER_ROTATION_TOLERANCE", 1e-10))
        or np.linalg.det(matrix) <= 0
    ):
        raise ValueError("target orientation is not a proper rotation")
    for key, shape in [("state", (6,)), ("non_gravity_acceleration_m_s2", (3,)), ("bounds_body_m", (2, 3))]:
        array = np.asarray(target[key], float)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"invalid target {key}")
        target[key] = array.tolist()
    target["body_to_inertial"] = matrix.tolist()
    if np.any(np.diff(target["bounds_body_m"], axis=0) <= 0):
        raise ValueError("empty target bounds")
    names = set()
    for body in row["gravitating_bodies"]:
        if body["name"] in names:
            raise ValueError("duplicate gravity source")
        names.add(body["name"])
        if (
            np.asarray(body["state"]).shape != (6,)
            or not np.isfinite(body["state"]).all()
            or not np.isfinite([body["gm_m3_s2"], body["radius_m"]]).all()
            or body["gm_m3_s2"] <= 0
            or body["radius_m"] <= 0
        ):
            raise ValueError("invalid gravity source")
        body["state"] = np.asarray(body["state"], float).tolist()
    if "Sun" not in names:
        raise ValueError("finite Sun source required for SRP and power")
    for key in ("au_m", "solar_irradiance_w_m2", "speed_of_light_m_s"):
        if not np.isfinite(row["constants"][key]) or row["constants"][key] <= 0:
            raise ValueError(f"invalid constant {key}")
    if row.get("earth_harmonics"):
        field = row["earth_harmonics"]
        rotation = np.asarray(field["body_to_inertial"])
        state = np.asarray(field["earth_state"])
        if (
            rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=knob("OBS_ENCOUNTER_ROTATION_TOLERANCE", 1e-10))
            or np.linalg.det(rotation) <= 0
            or state.shape != (6,)
            or not np.isfinite(state).all()
        ):
            raise ValueError("invalid Earth harmonic geometry")
        field["body_to_inertial"] = rotation.tolist()
        field["earth_state"] = state.tolist()
    return row


def differential_gravity(relative_com, target_position, bodies):
    relative = np.asarray(relative_com, float)
    total = np.zeros(3)
    for source in bodies:
        d = np.asarray(source["state"][:3]) - target_position
        squared = float(d @ d)
        if squared == 0:
            raise ValueError("coincident gravity center")
        q = float(relative @ (relative - 2 * d) / squared)
        if q <= -1:
            raise ValueError("coincident gravity center")
        total += source["gm_m3_s2"] / squared**1.5 * (np.expm1(-1.5 * np.log1p(q)) * (d - relative) - relative)
    return total


def interpolate(left, right, et):
    return EnvironmentInterval(left, right).at(et)


class EnvironmentInterval:
    def __init__(self, left, right):
        self.left = left
        self.h = right["et"] - left["et"]

        def states(row):
            return (
                [row["target"]["state"]]
                + [b["state"] for b in row["gravitating_bodies"]]
                + ([row["earth_harmonics"]["earth_state"]] if row.get("earth_harmonics") else [])
            )

        self.a = np.asarray(states(left))
        self.b = np.asarray(states(right))
        self.delta = self.b[:, :3] - self.a[:, :3]
        self.rotations = {
            key: Slerp([0, 1], Rotation.from_matrix([left[key]["body_to_inertial"], right[key]["body_to_inertial"]]))
            for key in ("target", "earth_harmonics")
            if left.get(key)
        }
        self.non_gravity_a = np.asarray(left["target"]["non_gravity_acceleration_m_s2"])
        self.non_gravity_b = np.asarray(right["target"]["non_gravity_acceleration_m_s2"])

    def at(self, et):
        u = (et - self.left["et"]) / self.h
        h = self.h
        a, b = self.a, self.b
        offset = (3 * u * u - 2 * u**3) * self.delta + (u**3 - 2 * u * u + u) * h * a[:, 3:] + (u**3 - u * u) * h * b[:, 3:]
        velocity = (6 * u - 6 * u * u) * self.delta / h + (3 * u * u - 4 * u + 1) * a[:, 3:] + (3 * u * u - 2 * u) * b[:, 3:]
        states = np.c_[a[:, :3] + offset, velocity]
        result = {
            **self.left,
            "et": float(et),
            "target": {
                **self.left["target"],
                "state": states[0],
                "body_to_inertial": self.rotations["target"]([u]).as_matrix()[0],
                "non_gravity_acceleration_m_s2": (1 - u) * self.non_gravity_a + u * self.non_gravity_b,
            },
            "gravitating_bodies": [{**body, "state": states[i + 1]} for i, body in enumerate(self.left["gravitating_bodies"])],
        }
        if self.left.get("earth_harmonics"):
            result["earth_harmonics"] = {
                **self.left["earth_harmonics"],
                "earth_state": states[-1],
                "body_to_inertial": self.rotations["earth_harmonics"]([u]).as_matrix()[0],
            }
        return result

    def arrays(self, epochs, backend=None):
        """Interval states, orientations and non-gravitational accelerations at every epoch, as arrays."""
        backend = knob("OBS_ENCOUNTER_ENVIRONMENT_BACKEND", "cuda") if backend is None else backend
        print(f"Encounter environment batch backend={backend} epochs={len(epochs)} bodies={len(self.a)} sequential_steps={len(epochs)}", flush=True)
        if backend == "scalar":
            rows = [self.at(et) for et in epochs]
            states = np.asarray(
                [
                    [row["target"]["state"]]
                    + [body["state"] for body in row["gravitating_bodies"]]
                    + ([row["earth_harmonics"]["earth_state"]] if row.get("earth_harmonics") else [])
                    for row in rows
                ],
                dtype=float,
            )
            return {
                "epochs": [float(et) for et in epochs],
                "states": states,
                "non_gravity": np.asarray([row["target"]["non_gravity_acceleration_m_s2"] for row in rows], dtype=float),
                "rotations": {key: np.asarray([row[key]["body_to_inertial"] for row in rows], dtype=float) for key in self.rotations},
            }
        if backend != "cuda":
            raise ValueError("encounter environment backend must be cuda or explicit scalar oracle")
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("CUDA encounter environment batches require a Slurm allocation; scalar is an explicit test oracle only")
        import cupy as cp

        times = cp.asarray(epochs, dtype=cp.float64)
        u = (times - self.left["et"]) / self.h
        v = u[:, None, None]
        a, b, delta = (cp.asarray(value, dtype=cp.float64) for value in (self.a, self.b, self.delta))
        offset = (3 * v * v - 2 * v**3) * delta + (v**3 - 2 * v * v + v) * self.h * a[None, :, 3:] + (v**3 - v * v) * self.h * b[None, :, 3:]
        velocity = (6 * v - 6 * v * v) * delta / self.h + (3 * v * v - 4 * v + 1) * a[None, :, 3:] + (3 * v * v - 2 * v) * b[None, :, 3:]
        states = cp.asnumpy(cp.concatenate((a[None, :, :3] + offset, velocity), axis=2))
        non_gravity = cp.asnumpy((1 - u[:, None]) * cp.asarray(self.non_gravity_a) + u[:, None] * cp.asarray(self.non_gravity_b))
        fractions = cp.asnumpy(u)
        rotations = {key: rotation(fractions).as_matrix() for key, rotation in self.rotations.items()}
        return {"epochs": [float(et) for et in epochs], "states": states, "non_gravity": non_gravity, "rotations": rotations}

    def row(self, arrays, index):
        """One interval environment as the dictionary the controller reads, built from the interval arrays."""
        states = arrays["states"]
        row = {
            **self.left,
            "et": arrays["epochs"][index],
            "target": {
                **self.left["target"],
                "state": states[index, 0],
                "body_to_inertial": arrays["rotations"]["target"][index],
                "non_gravity_acceleration_m_s2": arrays["non_gravity"][index],
            },
            "gravitating_bodies": [{**body, "state": states[index, i + 1]} for i, body in enumerate(self.left["gravitating_bodies"])],
        }
        if self.left.get("earth_harmonics"):
            row["earth_harmonics"] = {
                **self.left["earth_harmonics"],
                "earth_state": states[index, -1],
                "body_to_inertial": arrays["rotations"]["earth_harmonics"][index],
            }
        return row

    def batch(self, epochs, backend=None):
        """Prepare independent interval arrays together before sequential controller integration."""
        backend = knob("OBS_ENCOUNTER_ENVIRONMENT_BACKEND", "cuda") if backend is None else backend
        if backend == "scalar":
            print(f"Encounter environment batch backend={backend} epochs={len(epochs)} bodies={len(self.a)} sequential_steps={len(epochs)}", flush=True)
            return [self.at(et) for et in epochs]
        arrays = self.arrays(epochs, backend)
        return [self.row(arrays, index) for index in range(len(epochs))]


# what integrated the last interval in this process; the service files it in the interval receipt
LAST_INTEGRATION = {}
KERNEL_PHASES = ("approach", "survey", "retreat")
# state fields a checkpoint written before them may lack; they restore to their constructed value
OPTIONAL_STATE = ("track", "track_status", "track_reference", "track_slew", "pending_torque", "duty_torque", "wrench_error", "lamp_angles")


def integration_kernel():
    """The step integrator: numba compiles the 0.01 s physics between control updates and python is the reference loop; auto takes numba where this interpreter has it."""
    requested = str(knob("OBS_ENCOUNTER_KERNEL", "auto"))
    if requested not in ("auto", "numba", "python"):
        raise ValueError(f"OBS_ENCOUNTER_KERNEL must be auto, numba or python, not {requested!r}")
    available = importlib.util.find_spec("numba") is not None
    if requested == "numba" and not available:
        raise RuntimeError(f"OBS_ENCOUNTER_KERNEL=numba but numba is not installed in {sys.executable}")
    return "numba" if requested == "numba" or (requested == "auto" and available) else "python"


def pointing(direction, up):
    y = np.array(direction, float, copy=True)
    if y.shape != (3,) or not np.isfinite(y).all() or np.linalg.norm(y) == 0:
        raise ValueError("finite nonzero pointing direction required")
    y /= np.linalg.norm(y)
    z = np.asarray(up, float) - np.dot(up, y) * y
    if np.linalg.norm(z) < np.finfo(float).eps:
        axis = np.eye(3)[np.argmin(abs(y))]
        z = axis - np.dot(axis, y) * y
    z /= np.linalg.norm(z)
    x = np.cross(y, z)
    return np.column_stack((x, y, z))


def swept_clearance(start, end, protected_radius, curvature_bound):
    delta = np.asarray(end) - np.asarray(start)
    squared = delta @ delta
    fraction = float(np.clip(-np.asarray(start) @ delta / squared, 0, 1)) if squared else 0.0
    return float(np.linalg.norm(np.asarray(start) + fraction * delta) - protected_radius - curvature_bound)


def carried_stores(engineering, resources):
    """Every non-cold-gas store the vehicle carries through proximity flight, taken from the arriving resources or full when none arrive."""
    declared = propellant_stores(engineering)
    stores = {}
    for name, store in declared.items():
        if name == "nitrogen_kg":
            continue
        level = store["initial_kg"] if resources is None else resources.get(name)
        if level is None:
            raise ValueError(f"arriving resources lack the declared store {name}")
        level = float(level)
        if not np.isfinite(level) or not 0 <= level <= store["initial_kg"]:
            raise ValueError(f"arriving {name} lies outside the declared budget")
        stores[name] = level
    return stores


class Encounter:
    # a reference fault replay sets an instance window; the class default keeps it out of every retained state and checkpoint
    fault = None

    def __init__(self, engineering, config, environment, resources=None, initial_state=None):
        self.engineering = copy.deepcopy(engineering)
        self.config = resolved_config(config)
        # a v3 vehicle's continuous payload (cameras, processor, star trackers) draws from the bus the scenario's avionics load names
        self.p = effective_parameters(self.engineering, self.config)
        self.environment = validate_environment(environment)
        if self.environment["target"]["name"] != self.config["target"]:
            raise ValueError("target differs from explicit encounter seed")
        self.stores = carried_stores(engineering, resources)
        self.fuel = float(engineering["propulsion"]["initial_propellant_kg"]) if resources is None else float(resources["propellant_kg"])
        if not 0 <= self.fuel <= engineering["propulsion"]["initial_propellant_kg"]:
            raise ValueError("arriving cold-gas propellant lies outside the declared budget")
        self.energy_j = self.p["battery_capacity_wh"] * 3600 * self.p["initial_battery_fraction"]
        self.mass = mass_properties(engineering, self.fuel, **self.stores)
        self.et = self.environment["et"]
        self.seed_et = self.et
        self.phase = "approach"
        self.status = "running"
        self.reason = None
        self.angle = 0.0
        self.step_id = 0
        self.target_box = np.array(self.environment["target"]["bounds_body_m"])
        self.target_center = self.target_box.mean(axis=0)
        self.target_radius = np.linalg.norm(np.diff(self.target_box, axis=0)[0] / 2)
        self.target_origin_radius = float(max(np.linalg.norm(np.array(list(product(*self.target_box.T))), axis=1)))
        self.corners = np.array(list(product(*np.asarray(engineering["body_bounds_m"]).T)))
        self.inspector_radius = float(max(np.linalg.norm(self.corners - np.array(self.mass["center_of_mass_body_m"]), axis=1)))
        sun = next(b for b in self.environment["gravitating_bodies"] if b["name"] == "Sun")
        outward = np.array(sun["state"][:3]) - np.array(self.environment["target"]["state"][:3])
        outward /= np.linalg.norm(outward)
        self.basis = pointing(outward, np.array(self.environment["target"]["body_to_inertial"])[:, 2])
        self.radial = self.basis[:, 1]
        self.tangent = self.basis[:, 0]
        center = np.array(self.environment["target"]["body_to_inertial"]) @ self.target_center
        self.relative = center + self.radial * (self.target_radius + self.inspector_radius + self.p["initial_surface_clearance_m"])
        self.velocity = np.zeros(3)
        self.arrival = None
        if initial_state is not None:
            # a leg hands over at the station: the arriving relative state must sit on the nominal start within the acceptance window, and the residual is kept in the record
            arriving = np.asarray(initial_state, dtype=float)
            if arriving.shape != (6,) or not np.isfinite(arriving).all():
                raise ValueError("arriving state must be a finite target-relative six-vector")
            offset = arriving[:3] - self.relative
            speed = float(np.linalg.norm(arriving[3:]))
            # the approach phase flies the last metres closed-loop; the window is what a solved leg is held to, twice its own tolerance
            position_window = float(knob("OBS_ENCOUNTER_ARRIVAL_POSITION_WINDOW_M", 100.0))
            speed_window = float(knob("OBS_ENCOUNTER_ARRIVAL_SPEED_WINDOW_M_S", 1e-2))
            if np.linalg.norm(offset) > position_window or speed > speed_window:
                raise ValueError(
                    f"arriving state misses the encounter station by {np.linalg.norm(offset):.3f} m at {speed:.5f} m/s; windows are {position_window} m and {speed_window} m/s"
                )
            self.relative = arriving[:3].copy()
            self.velocity = arriving[3:].copy()
            self.arrival = {
                "offset_m": float(np.linalg.norm(offset)),
                "speed_m_s": speed,
                "windows": {"position_m": position_window, "speed_m_s": speed_window},
            }
        self.rotation = pointing(-self.radial, self.roll_up())
        self.omega = np.zeros(3)
        count = len(engineering["propulsion"]["thrusters"])
        self.duty = np.zeros(count)
        self.credit = np.zeros(count)
        self.remaining_on = np.zeros(count)
        self.pending = []
        # the torque each delayed duty was allocated for while a track held the attitude, by its epoch; None outside a track
        self.pending_torque = []
        self.duty_torque = None
        self.wrench_error = None
        self.next_control = self.et
        self.last_forces = {}
        self.event_log = []
        self.nozzle_positions = np.asarray([row["position_body_m"] for row in engineering["propulsion"]["thrusters"]])
        self.nozzle_directions = np.asarray([row["thrust_direction_body"] for row in engineering["propulsion"]["thrusters"]])
        self.exhaust_directions = np.asarray([row["exhaust_direction_body"] for row in engineering["propulsion"]["thrusters"]])
        # each nozzle belongs to the body axis its thrust mostly lies along (an embedded axial exhaust is canted off its arm axis); the maneuver attitude puts the push on the diagonal of the three families
        families = np.unique(np.argmax(np.abs(self.nozzle_directions), axis=1))
        if families.tolist() != [0, 1, 2]:
            raise ValueError(f"maneuver attitude needs nozzles along all three body axes; the thrust directions cover axes {families.tolist()}")
        axes = np.eye(3)
        diagonal = np.sum(axes, axis=0)
        diagonal /= np.linalg.norm(diagonal)
        optical = np.asarray(engineering["camera"]["mounts"][0]["optical_axis_body"], float)
        optical /= np.linalg.norm(optical)
        # a vehicle whose engineering declares a braking axis (inspector v4's braking ports) turns that axis onto the target to brake; one without keeps the three-family diagonal
        declared = engineering["propulsion"].get("braking_axis_body")
        braking_axis = diagonal if declared is None else np.asarray(declared, float) / np.linalg.norm(declared)
        cross = np.cross(braking_axis, optical)
        turn = float(np.arccos(np.clip(braking_axis @ optical, -1, 1)))
        if np.linalg.norm(cross) > 1e-12:
            self.maneuver_rotation = Rotation.from_rotvec(cross / np.linalg.norm(cross) * turn).as_matrix()
        elif turn < 1e-6:
            self.maneuver_rotation = np.eye(3)
        else:
            raise ValueError(f"braking axis {braking_axis.tolist()} is antiparallel to the camera axis {optical.tolist()}; no minimal turn is defined")
        self.maneuver_attitude = True
        self.identity = {
            "environment_backend": knob("OBS_ENCOUNTER_ENVIRONMENT_BACKEND", "cuda"),
            "implementation_sha256": sha256(__file__),
            "mass_model_sha256": sha256(Path(__file__).with_name("veritas_mass.py")),
            "pulse_coherence_sha256": sha256(Path(__file__).with_name("pulse_coherence.py")),
            "engineering_sha256": hashlib.sha256(json.dumps(engineering, sort_keys=True).encode()).hexdigest(),
            "configuration_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest(),
        }
        self.earth_model = None
        if self.environment.get("earth_harmonics"):
            field = self.environment["earth_harmonics"]
            root = Path(field["attempt_root"])
            for name, key in [("egm96.json", "metadata_sha256"), ("egm96_coefficients.npy", "coefficients_sha256")]:
                if sha256(root / "inputs/gravity" / name) != field[key]:
                    raise ValueError(f"Earth harmonic source pin differs: {name}")
            self.earth_model = EarthHarmonics(root, field["degree"])
            self.identity["harmonics_implementation_sha256"] = sha256(Path(__file__).with_name("harmonics.py"))
        self.branch = hashlib.sha256(json.dumps({"identity": self.identity, "environment": self.environment}, sort_keys=True).encode()).hexdigest()
        self.abort_radius = None
        self.last_safety = {}
        self.minimum_clearance = float("inf")
        self.maximum_speed = 0.0
        self.maximum_closure = 0.0
        self.fuel_rate = 0.0
        self.actual_survey_angle = 0.0
        self.previous_survey_angle = 0.0
        # the survey is one or more rings; each completed ring tilts the ring plane about the current radial so the next pass sees the components the first one grazed
        self.survey_pass = 0
        self.survey_passes = int(self.p.get("survey_passes", 1))
        # operator flight: a waypoint in the target body frame and a pointing offset about the target-facing attitude, flown by this controller
        self.operator_waypoint_body = None
        self.operator_attitude_offset = np.eye(3)
        self.operator_resume_phase = None
        # operator wing commands; empty means both wings track the Sun under the drive law
        self.array_commands = {}
        # lamps the operator has switched on; every lamp starts off, and each one on draws its electrical input from the battery bus
        self.lamp_commands = {}
        # the floodlight gimbal angles the vehicle last reported, so a receipt shows where each beam pointed
        self.lamp_angles = {}
        # target tracking: which sensor's boresight is held on which point of the target, and what the last control boundary achieved; none flies the centroid law
        self.track = None
        self.track_status = None
        self.track_reference = None
        self.track_slew = None
        self.safety(self.environment)
        start_centre = np.array(self.environment["target"]["body_to_inertial"]) @ self.target_center
        self.minimum_swept_clearance = float(max(np.linalg.norm(self.relative) - self.target_origin_radius, np.linalg.norm(self.relative - start_centre) - self.target_radius) - self.inspector_radius)

    def fault_vector(self):
        """The fault window the integrators read: start and end epochs, extra load in watts, one thrust scale per nozzle, then a body-frame force and torque; an empty window when no fault is set."""
        count = len(self.duty)
        vector = np.zeros(9 + count)
        vector[3 : 3 + count] = 1.0
        if self.fault is not None:
            scales = np.asarray(self.fault.get("thrust_scale", np.ones(count)), dtype=float)
            if scales.shape != (count,):
                raise ValueError(f"fault thrust scales cover {scales.shape} nozzles, the vehicle has {count}")
            force = np.asarray(self.fault.get("body_force_n", np.zeros(3)), dtype=float)
            torque = np.asarray(self.fault.get("body_torque_nm", np.zeros(3)), dtype=float)
            if force.shape != (3,) or torque.shape != (3,):
                raise ValueError(f"fault body force {force.shape} and torque {torque.shape} must each be three body-frame components")
            vector[0], vector[1], vector[2] = float(self.fault["start_et"]), float(self.fault["end_et"]), float(self.fault.get("extra_power_w", 0.0))
            vector[3 : 3 + count], vector[3 + count : 6 + count], vector[6 + count :] = scales, force, torque
        return vector

    def lamp_power_each_w(self):
        """The electrical input of one floodlight the adapter's power model declares; an adapter that declares none carries no lamp load."""
        power = ((self.engineering.get("geometry_provenance") or {}).get("power") or {}).get("floodlights") or {}
        return float(power.get("electrical_power_each_w", 0.0))

    def strobe_power_each_w(self):
        """The average electrical input of one v3 strobe head at its declared duty; an adapter without the v3 payload declares none."""
        power = ((self.engineering.get("geometry_provenance") or {}).get("power") or {}).get("strobes") or {}
        return float(power.get("average_power_each_w", 0.0))

    def lamp_load_w(self):
        from .veritas_actuators import STROBE_PREFIX

        names = getattr(self, "lamp_commands", {})
        return sum(self.strobe_power_each_w() if name.startswith(STROBE_PREFIX) else self.lamp_power_each_w() for name in names)

    def abort(self, reason):
        if self.status != "running":
            return
        if self.phase != "abort":
            self.phase = "abort"
            self.reason = str(reason)
            self.abort_radius = max(
                np.linalg.norm(self.relative) + self.p["abort_extra_clearance_m"],
                self.target_radius + self.inspector_radius + self.p["initial_surface_clearance_m"],
            )
            self.event_log.append({"et": self.et, "event": "abort", "reason": self.reason})

    def safety(self, env):
        center = np.array(env["target"]["body_to_inertial"]) @ self.target_center
        d = self.relative - center
        distance = np.linalg.norm(d)
        clearance = distance - self.target_radius - self.inspector_radius
        if distance == 0:
            raise RuntimeError("collision interval rejected: coincident conservative target envelope")
        closing = max(0.0, -float(d @ self.velocity) / distance)
        accel = self.engineering["propulsion"]["nominal_thrust_n"] / self.mass["mass_kg"] * self.p["braking_acceleration_fraction"]
        margin = (
            self.p["position_uncertainty_margin_m"]
            + closing
            * (
                self.engineering["propulsion"]["command_delay_s"]
                + self.p["control_period_s"]
                + self.p["maximum_environment_interval_s"]
                + self.p["attitude_recovery_allowance_s"]
            )
            + closing**2 / (2 * accel)
        )
        self.minimum_clearance = min(self.minimum_clearance, clearance)
        self.maximum_speed = max(self.maximum_speed, np.linalg.norm(self.velocity))
        result = {
            "surface_clearance_bound_m": float(clearance),
            "closing_speed_m_s": closing,
            "stopping_margin_m": margin,
            "minimum_required_m": self.p["minimum_surface_clearance_m"] + margin,
            "relative_speed_m_s": float(np.linalg.norm(self.velocity)),
            "geometry": "conservative bounding spheres; positive result is not detailed mesh/contact acceptance",
        }
        if clearance <= 0:
            raise RuntimeError("collision interval rejected: conservative target envelope entered")
        if clearance < result["minimum_required_m"]:
            self.abort("stopping or uncertainty clearance margin")
        if result["relative_speed_m_s"] > self.p["maximum_relative_speed_m_s"]:
            self.abort("relative speed limit")
        if np.linalg.norm(self.omega) > self.p["maximum_angular_rate_rad_s"]:
            self.abort("angular rate limit")
        if self.energy_j < self.p["battery_capacity_wh"] * 3600 * self.p["battery_abort_fraction"]:
            self.abort("battery reserve")
        if self.fuel <= 0 or self.energy_j <= 0:
            self.status = "failed"
            self.reason = "propellant or power exhausted"
            self.stop_actuation()
        sun = next(b for b in env["gravitating_bodies"] if b["name"] == "Sun")
        toward_sun = np.array(sun["state"][:3]) - np.array(env["target"]["state"][:3]) - self.relative
        toward_sun /= np.linalg.norm(toward_sun)
        elongation = float(np.degrees(np.arccos(np.clip(self.rotation[:, 1] @ toward_sun, -1, 1))))
        target_angle = float(np.arccos(np.clip(self.rotation[:, 1] @ (-d / distance), -1, 1)))
        result.update(
            camera_solar_elongation_deg=elongation,
            camera_sun_safe=elongation >= self.p["camera_sun_exclusion_deg"],
            camera_target_center_in_frame=target_angle
            <= min(self.engineering["camera"]["horizontal_fov_rad"], self.engineering["camera"]["vertical_fov_rad"]) / 2,
        )
        result["camera_valid"] = result["camera_sun_safe"] and result["camera_target_center_in_frame"]
        self.last_safety = result
        return result

    def stop_actuation(self):
        self.duty[:] = 0
        self.credit[:] = 0
        self.remaining_on[:] = 0
        self.pending.clear()
        self.pending_torque = []
        self.duty_torque = None
        self.wrench_error = None

    def mass_for_fuel(self, fuel):
        """Closed-form rigid body for the dry vehicle, the cold gas at fuel, and every other store at its carried level."""
        return rigid_body_from_dry(self.engineering, {"nitrogen_kg": fuel, **self.stores})

    def next_survey_pass(self, outward):
        """Start the next survey ring: rotate the ring basis about the current radial by the pass tilt, so the inspector stays on the new ring where it is and sweeps it from there."""
        tilt = float(self.p.get("survey_pass_tilt_rad", math.pi / 2))
        axis = outward / np.linalg.norm(outward)
        turn = Rotation.from_rotvec(axis * tilt).as_matrix()
        self.basis = turn @ self.basis
        self.radial = self.basis[:, 1]
        self.tangent = self.basis[:, 0]
        self.survey_pass += 1
        # the rotation keeps the current radial, so the new ring angle is near zero; the commanded angle starts there and the sweep counts from it
        self.angle = math.atan2(outward @ self.tangent, outward @ self.radial)
        self.previous_survey_angle = self.angle
        self.actual_survey_angle = 0.0
        self.event_log.append({"et": self.et, "event": "survey_pass", "pass": self.survey_pass + 1, "tilt_rad": tilt})

    def roll_up(self):
        """The up vector the boresight roll follows; the configured reference names it."""
        return upright_reference(self.p.get("attitude_up_reference", "target_ring"), self.basis[:, 2])

    def pointed_attitude(self, env, outward):
        """The target-facing attitude and whether it is held: the centroid law points body +Y from the centre of mass at the target's bound centre; a track puts the chosen sensor's boresight, from its own mount, on the chosen point of the moving target, and holds the present attitude where the Sun would enter that sensor."""
        up = self.roll_up()
        if self.track is None:
            self.track_status = None
            return pointing(-outward, up), False
        from .tracking import boresight_error, roll_hint, sensor_mounts, sun_elongation_rad, track_attitude

        mount = sensor_mounts(self.engineering)[self.track["sensor"]]
        point = np.array(env["target"]["body_to_inertial"]) @ np.asarray(self.track["point_body_m"], dtype=float)
        com = np.asarray(self.mass["center_of_mass_body_m"], dtype=float)
        # where the line of sight runs along the roll reference the roll is undefined; the last commanded roll carries it through (Roman support truss, session 03e32a4b).
        # the measured roll would close a loop through the rate feedforward that spins the vehicle up (session dce5f68e)
        reference = getattr(self, "track_reference", None)
        held_up = (np.asarray(reference["rotation"], dtype=float) if reference is not None else self.rotation) @ mount["up_body"]
        up = roll_hint(
            point - self.relative, up, held_up,
            math.radians(float(knob("OBS_TRACK_ROLL_SINGULAR_DEG", 5.0))), math.radians(float(knob("OBS_TRACK_ROLL_BLEND_DEG", 10.0))),
        )
        iterations = int(knob("OBS_TRACK_PARALLAX_ITERATIONS", 6))
        wanted = track_attitude(self.relative, com, mount, point, up, iterations)
        if reference is not None and self.et > reference["et"]:
            # the commanded roll turns toward its reference no faster than the vehicle can follow; near the singularity the reference itself swings faster than that (session dce5f68e)
            continuous = track_attitude(self.relative, com, mount, point, held_up, iterations)
            turn = Rotation.from_matrix(continuous.T @ wanted).as_rotvec()
            angle, limit = float(np.linalg.norm(turn)), float(knob("OBS_TRACK_SLEW_RATE_RAD_S", 0.0015)) * (float(self.et) - reference["et"])
            if angle > limit:
                wanted = continuous @ Rotation.from_rotvec(turn * (limit / angle)).as_matrix()
        sun = next(b for b in env["gravitating_bodies"] if b["name"] == "Sun")
        toward_sun = np.array(sun["state"][:3]) - np.array(env["target"]["state"][:3]) - self.relative
        elongation = math.degrees(sun_elongation_rad(wanted, mount, toward_sun))
        held = elongation < self.p["camera_sun_exclusion_deg"]
        achieved = boresight_error(self.rotation, self.relative, com, mount, point)
        self.track_status = {
            **copy.deepcopy(self.track),
            "et": self.et,
            "held": "sun" if held else None,
            "commanded_sun_elongation_deg": elongation,
            "sun_exclusion_deg": float(self.p["camera_sun_exclusion_deg"]),
            "error_deg": math.degrees(achieved["error_rad"]),
            "error_px": achieved["error_px"],
            "range_m": achieved["range_m"],
            "in_field": achieved["in_field"],
        }
        return (self.rotation.copy() if held else wanted), held

    def operator_clearance_range(self):
        """Where an operator may put VERITAS H: no closer than the survey ring and no farther than the abort shell, as surface clearances of the conservative envelopes."""
        return self.p["survey_surface_clearance_m"], self.p["initial_surface_clearance_m"] + self.p["abort_extra_clearance_m"]

    def operator_command(self, command):
        """Apply one operator command at this accepted epoch: move or hold a waypoint, turn the pointing, look back at the target, resume the survey, or set the solar wings; refuse anything the controller cannot fly safely."""
        kind = command.get("kind")
        target_rotation = np.array(self.environment["target"]["body_to_inertial"])
        if kind == "arrays":
            from .array_drive import validated_wing_commands

            if int(self.p.get("solar_panel_count", 0)) != 2:
                raise ValueError("individual wing commands need the two-wing power model")
            merged = {**self.array_commands, **validated_wing_commands(command["wings"], float(self.p.get("solar_array_drive_limit_rad", 0.0)))}
            # a wing commanded back to tracking leaves the command set, so an all-tracking vehicle integrates exactly as before any command
            self.array_commands = {wing: row for wing, row in merged.items() if row["mode"] != "track"}
            self.event_log.append({"et": self.et, "event": "operator_arrays", "wings": copy.deepcopy(merged)})
            return
        if kind == "lamps":
            states = command["lamps"]
            if not isinstance(states, dict) or any(not isinstance(name, str) or not isinstance(on, bool) for name, on in states.items()):
                raise ValueError("a lamp command maps lamp names to on or off")
            angles = command.get("angles", {})
            if not isinstance(angles, dict) or any(not isinstance(row, dict) or any(key not in ("pan_deg", "tilt_deg") or not isinstance(value, (int, float)) for key, value in row.items()) for row in angles.values()):
                raise ValueError("lamp angles map lamp names to pan_deg and tilt_deg")
            lamps = dict(getattr(self, "lamp_commands", {}))
            for name, on in states.items():
                if on:
                    lamps[name] = True
                else:
                    lamps.pop(name, None)
            # an aim update alone moves the recorded beams without an event; a switch is an operator event
            switched = sorted(lamps) != sorted(getattr(self, "lamp_commands", {}))
            self.lamp_commands = lamps
            self.lamp_angles = {**getattr(self, "lamp_angles", {}), **{name: {key: float(value) for key, value in row.items()} for name, row in angles.items()}}
            if switched or not angles:
                self.event_log.append({"et": self.et, "event": "operator_lamps", "lamps_on": sorted(self.lamp_commands), "lamp_load_w": self.lamp_load_w()})
            return
        if kind == "track":
            from .tracking import sensor_mounts, validated_track

            if self.status != "running":
                raise ValueError(f"VERITAS H tracks only while its encounter runs; it is {self.status}")
            self.track = validated_track(command, sensor_mounts(self.engineering), self.target_box)
            self.track_status = None
            self.event_log.append({"et": self.et, "event": "operator_track", "track": copy.deepcopy(self.track)})
            return
        if self.status != "running" or self.phase in ("abort", "retreat"):
            raise ValueError(f"VERITAS H flies operator commands only while its encounter runs outside retreat; it is {self.status} in {self.phase}")
        center = target_rotation @ self.target_center
        if kind == "resume":
            if self.phase != "operator":
                raise ValueError("resume applies to operator flight; the controller is flying its own plan")
            self.phase = self.operator_resume_phase or "approach"
            if self.phase == "survey":
                # the ring guidance continues from where the operator left it, so the controller flies back to the ring point first
                self.phase = "approach"
            self.operator_waypoint_body = None
            self.operator_attitude_offset = np.eye(3)
            self.event_log.append({"et": self.et, "event": "operator_resume", "phase": self.phase})
            return
        # nothing changes unless the command is accepted: entering operator flight starts from where VERITAS H is, facing the target
        entering = self.phase != "operator"
        # the present position in the target body frame; the clearance of a waypoint and of the vehicle are both measured through this one round trip
        held = target_rotation.T @ self.relative
        waypoint = held if entering else np.array(self.operator_waypoint_body, dtype=float)
        offset = np.eye(3) if entering else np.array(self.operator_attitude_offset, dtype=float)
        if kind == "move":
            delta = np.asarray(command["delta_body_m"], dtype=float)
            if delta.shape != (3,) or not np.isfinite(delta).all():
                raise ValueError("a move needs a finite body-frame displacement in metres")
            waypoint = waypoint + target_rotation.T @ (self.rotation @ delta)
        elif kind == "turn":
            vector = np.asarray(command["rotation_body_rad"], dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError("a turn needs a finite body-frame rotation vector in radians")
            offset = offset @ Rotation.from_rotvec(vector).as_matrix()
        elif kind == "look":
            offset = np.eye(3)
        elif kind == "hold":
            waypoint = held
        else:
            raise ValueError(f"unknown operator command {kind!r}; use move, turn, look, hold, resume or arrays")
        clearance = float(np.linalg.norm(target_rotation @ waypoint - center)) - self.target_radius - self.inspector_radius
        current = float(np.linalg.norm(target_rotation @ held - center)) - self.target_radius - self.inspector_radius
        low, high = self.operator_clearance_range()
        # only a move changes where the controller flies; a turn, a look or a hold re-points or stays put, and the per-step safety envelope still guards every one
        # a move may not go deeper than both the ring and the present position, nor farther than both the abort shell and the present position
        if kind == "move" and ((clearance < low and clearance < current) or (clearance > high and clearance > current)):
            raise ValueError(f"that waypoint leaves {clearance:.2f} m of surface clearance; operator flight stays between the survey ring at {low:.2f} m and the abort shell at {high:.2f} m")
        if entering:
            self.operator_resume_phase = self.phase
            self.phase = "operator"
        self.operator_waypoint_body = waypoint
        self.operator_attitude_offset = offset
        self.event_log.append(
            {"et": self.et, "event": "operator_" + kind, "waypoint_target_body_m": waypoint.tolist(), "attitude_offset_rotvec_rad": Rotation.from_matrix(offset).as_rotvec().tolist(), "surface_clearance_m": clearance}
        )

    def wrench(self, center):
        return np.vstack((self.nozzle_directions.T, np.cross(self.nozzle_positions - center, self.nozzle_directions).T))

    def guidance(self, env):
        center = np.array(env["target"]["body_to_inertial"]) @ self.target_center
        radial = self.radial * np.cos(self.angle) + self.tangent * np.sin(self.angle)
        tangent = -self.radial * np.sin(self.angle) + self.tangent * np.cos(self.angle)
        radius = self.target_radius + self.inspector_radius + self.p["survey_surface_clearance_m"]
        desired_velocity = np.zeros(3)
        if self.phase in ("retreat", "abort"):
            radial = self.relative - center
            radial /= np.linalg.norm(radial)
            radius = self.abort_radius if self.phase == "abort" else self.target_radius + self.inspector_radius + self.p["initial_surface_clearance_m"]
        goal = center + radial * radius
        if self.phase == "operator":
            goal = np.array(env["target"]["body_to_inertial"]) @ np.asarray(self.operator_waypoint_body, dtype=float)
        error = goal - self.relative
        if self.phase == "survey":
            desired_velocity = tangent * self.p["survey_speed_m_s"]
        else:
            desired_velocity = error * self.p["position_gain_s2"] / self.p["velocity_gain_s"]
            norm = np.linalg.norm(desired_velocity)
            if norm > self.p["approach_speed_m_s"]:
                desired_velocity *= self.p["approach_speed_m_s"] / norm
        acceleration = self.p["velocity_gain_s"] * (desired_velocity - self.velocity)
        if self.phase == "survey":
            acceleration += self.p["position_gain_s2"] * error - radial * self.p["survey_speed_m_s"] ** 2 / radius
        outward = self.relative - center
        outward /= np.linalg.norm(outward)
        outward_acceleration = float(acceleration @ outward)
        pulse_acceleration = self.engineering["propulsion"]["minimum_impulse_ns"] / (self.mass["mass_kg"] * self.p["control_period_s"])
        pointed, held = self.pointed_attitude(env, outward)
        # the plume-safe maneuver attitude turns about the target-facing attitude; a Sun hold keeps the present attitude, so a burn then turns about the centroid law
        maneuver_base = pointing(-outward, self.roll_up()) if held else pointed
        # a track defers a small outward correction while the vehicle sits within the deadband inside its station (the survey ring, or the operator's waypoint) and is not closing;
        # no pointed attitude can push outward, so the deferred push leaves the demand instead of reaching the allocator, where it would starve the attitude torque it is fitted with;
        # past the deadband, or closing, the survey takes the plume-safe burn attitude as before, and the per-step safety envelope is unchanged
        deadband, closing_limit = float(knob("OBS_TRACK_RADIAL_DEADBAND_M", 1.0)), float(knob("OBS_TRACK_CLOSING_LIMIT_M_S", 0.005))
        deferred = False
        if self.track is not None and self.phase in ("survey", "operator") and outward_acceleration > pulse_acceleration:
            station = radius if self.phase == "survey" else float(np.linalg.norm(goal - center))
            depth = station - float(np.linalg.norm(self.relative - center))
            deferred = bool(depth < deadband and -float(self.velocity @ outward) < closing_limit)
        if deferred:
            acceleration = acceleration - outward * outward_acceleration
        if self.track_status is not None and self.phase in ("survey", "operator"):
            self.track_status.update(deferred_outward_push=deferred, radial_deadband_m=deadband, closing_limit_m_s=closing_limit)
        if self.phase == "operator":
            # the operator owns the pointing: the target-facing attitude turned by the commanded offset, with no maneuver attitude on top
            self.maneuver_attitude = False
            desired_rotation = pointed if held else pointed @ np.asarray(self.operator_attitude_offset, dtype=float)
        else:
            # the approach brakes onto the ring with outward pushes only the maneuver attitude can make, so it keeps that attitude whether or not a track is set; the survey switches as it always has
            free = self.phase == "survey"
            wanted = self.maneuver_attitude
            if not free or (outward_acceleration > pulse_acceleration and not deferred):
                wanted = True
            elif outward_acceleration <= 0 or deferred:
                wanted = False
            # a survey mode change reverses the slew target; made mid-slew it asks for braking the plume-masked thrusters may not have (D-381)
            if wanted != self.maneuver_attitude and (not free or self.attitude_settled(pointed)):
                self.maneuver_attitude = wanted
            desired_rotation = maneuver_base @ self.maneuver_rotation if self.maneuver_attitude else pointed
        if self.track_status is not None and self.maneuver_attitude and not held:
            self.track_status["held"] = "maneuver"
        tracking = self.track is not None and not self.maneuver_attitude and not held and self.phase in ("survey", "operator")
        key = None if not tracking else [self.track["sensor"], *self.track["point_body_m"]]
        desired_rotation = self.shaped_acquisition(desired_rotation, key)
        error_rotation = Rotation.from_matrix(self.rotation.T @ desired_rotation).as_rotvec()
        inertia = np.array(self.mass["inertia_com_body_kg_m2"])
        desired_omega = self.p["attitude_gain_s2"] / self.p["angular_rate_gain_s"] * error_rotation
        # while a track holds the attitude, the loop is fed the tracked attitude's own rate, so a line of sight that turns as the vehicle circles is followed rather than lagged
        reference = getattr(self, "track_reference", None)
        if tracking and reference is not None and reference["key"] == key and self.et > reference["et"]:
            rate = Rotation.from_matrix(np.asarray(reference["rotation"]).T @ desired_rotation).as_rotvec() / (self.et - reference["et"])
            # a line of sight turns no faster than the vehicle's motion around the target allows; a larger rate is a discontinuity of the reference, never a motion to follow
            limit = float(knob("OBS_TRACK_FEEDFORWARD_MAX_RAD_S", 0.003))
            norm = float(np.linalg.norm(rate))
            if norm > limit:
                rate = rate * (limit / norm)
            desired_omega = desired_omega + self.rotation.T @ desired_rotation @ rate
        self.track_reference = {"et": float(self.et), "rotation": desired_rotation.tolist(), "key": key} if tracking else None
        desired_norm = np.linalg.norm(desired_omega)
        command_limit = min(self.p["maximum_command_angular_rate_rad_s"], self.brakeable_rate(error_rotation, center))
        if desired_norm > command_limit:
            desired_omega *= command_limit / desired_norm
        torque = inertia @ (self.p["angular_rate_gain_s"] * (desired_omega - self.omega)) + np.cross(self.omega, inertia @ self.omega)
        norm = np.linalg.norm(torque)
        maximum = self.p["maximum_command_torque_nm"]
        if norm > maximum and tracking and bool(knob("OBS_TRACK_POINTING_PRIORITY", 1)):
            # a saturated track turns the boresight first and rolls with what is left, so a roll the reference asks for never starves the pointing (session fa3b26d1)
            from .tracking import sensor_mounts

            axis = np.asarray(sensor_mounts(self.engineering)[self.track["sensor"]]["axis_body"], dtype=float)
            axis = axis / np.linalg.norm(axis)
            roll = float(torque @ axis) * axis
            point = torque - roll
            size = float(np.linalg.norm(point))
            if size >= maximum:
                torque = point * (maximum / size)
            else:
                torque = point + roll * min(1.0, math.sqrt(maximum * maximum - size * size) / max(float(np.linalg.norm(roll)), 1e-300))
        elif norm > maximum:
            torque *= maximum / norm
        arrived = (
            np.linalg.norm(error) < self.p["arrival_position_tolerance_m"]
            and np.linalg.norm(self.velocity - desired_velocity) < self.p["arrival_speed_tolerance_m_s"]
        )
        if arrived and self.phase == "approach":
            self.phase = "survey"
            self.previous_survey_angle = math.atan2(outward @ self.tangent, outward @ self.radial)
            self.event_log.append({"et": self.et, "event": "survey"})
        elif arrived and self.phase in ("retreat", "abort"):
            self.status = "aborted" if self.phase == "abort" else "complete"
            self.event_log.append({"et": self.et, "event": self.status})
            self.stop_actuation()
        self.last_forces["tracking_error_m"] = float(np.linalg.norm(error))
        self.last_forces["maneuver_attitude"] = self.maneuver_attitude
        self.last_forces["commanded_angular_velocity_body_rad_s"] = desired_omega.tolist()
        return acceleration, torque, center

    def shaped_acquisition(self, target_rotation, key):
        """The commanded attitude while a track is acquired: a smoothstep turn from the attitude held when the track was set (or a hold released) onto the moving track attitude, its peak rate capped, so the slew-limited loop is never handed a step it overshoots."""
        if key is None:
            self.track_slew = None
            return target_rotation
        slew = getattr(self, "track_slew", None)
        if slew is None or slew["key"] != key:
            angle = float(np.linalg.norm(Rotation.from_matrix(self.rotation.T @ target_rotation).as_rotvec()))
            # a smoothstep peaks at 1.5 times its mean rate
            duration = 1.5 * angle / float(knob("OBS_TRACK_SLEW_RATE_RAD_S", 0.0015))
            slew = self.track_slew = {"key": key, "et": float(self.et), "start": self.rotation.tolist(), "angle_rad": angle, "duration_s": float(duration)}
        # the state is written to receipts and checkpoints as JSON, so the status carries Python scalars only
        progress = 1.0 if slew["duration_s"] <= 0 else min(1.0, (float(self.et) - slew["et"]) / slew["duration_s"])
        if self.track_status is not None:
            self.track_status.update(
                slewing=bool(progress < 1.0), slew_progress=float(progress), slew_angle_deg=math.degrees(slew["angle_rad"]), slew_started_et=slew["et"], slew_end_et=slew["et"] + slew["duration_s"]
            )
        if progress >= 1.0:
            return target_rotation
        start = np.asarray(slew["start"], dtype=float)
        turn = Rotation.from_matrix(start.T @ target_rotation).as_rotvec()
        return start @ Rotation.from_rotvec(progress * progress * (3.0 - 2.0 * progress) * turn).as_matrix()

    def attitude_settled(self, pointed):
        """True once the body holds its current attitude mode within the settle angle and rate."""
        current = pointed @ self.maneuver_rotation if self.maneuver_attitude else pointed
        error = np.linalg.norm(Rotation.from_matrix(self.rotation.T @ current).as_rotvec())
        return bool(error <= self.p["attitude_mode_settle_rad"] and np.linalg.norm(self.omega) <= self.p["attitude_mode_settle_rate_rad_s"])

    def brakeable_rate(self, error_rotation, center):
        """The slew rate the plume-enabled thrusters can still stop within the remaining attitude error."""
        angle = float(np.linalg.norm(error_rotation))
        if angle == 0:
            return 0.0
        axis = error_rotation / angle
        columns = self.wrench(self.mass["center_of_mass_body_m"])[3:, self.plume_mask(center)] * self.engineering["propulsion"]["nominal_thrust_n"]
        # braking turns against the slew axis; each enabled thruster contributes only its torque along that direction
        available = min(float(np.clip(-axis @ columns, 0.0, None).sum()), self.p["maximum_command_torque_nm"])
        inertia = float(axis @ np.array(self.mass["inertia_com_body_kg_m2"]) @ axis)
        return math.sqrt(2.0 * self.p["slew_braking_authority_fraction"] * available / inertia * angle)

    def plume_mask(self, center, predictive=True):
        cone = math.radians(self.engineering["propulsion"]["plume_half_angle_deg"]["value"])
        horizon = self.engineering["propulsion"]["minimum_on_time_s"] + self.engineering["propulsion"]["command_delay_s"] if predictive else 0.0
        positions = self.relative + (self.nozzle_positions - self.mass["center_of_mass_body_m"]) @ self.rotation.T
        toward = center - positions
        distance = np.linalg.norm(toward, axis=1)
        exhaust = self.exhaust_directions @ self.rotation.T
        apparent = np.arcsin(np.minimum(1.0, self.target_radius / distance))
        motion_margin = (np.linalg.norm(self.omega) + np.linalg.norm(self.velocity) / distance) * horizon
        return np.einsum("ij,ij->i", exhaust, toward / distance[:, None]) < np.cos(np.minimum(np.pi, cone + apparent + motion_margin))

    def allocate(self, env, acceleration, torque, center):
        matrix = self.wrench(self.mass["center_of_mass_body_m"])
        enabled = self.plume_mask(center)
        wrench = np.r_[self.rotation.T @ acceleration * self.mass["mass_kg"], torque]
        # while a track holds the attitude the sensor's pointing outranks a translation the allocator cannot meet in full; outside a track the weights are the engineering's
        priority = float(knob("OBS_TRACK_TORQUE_PRIORITY", 10.0)) if getattr(self, "track_reference", None) is not None else 1.0
        weight = np.r_[np.ones(3), np.full(3, priority / self.p["allocation_torque_length_m"])]
        thrust = np.zeros(matrix.shape[1])
        maximum = self.engineering["propulsion"]["nominal_thrust_n"]
        if np.any(enabled):
            solved = lsq_linear(matrix[:, enabled] * weight[:, None], wrench * weight, bounds=(0, maximum), method="bvls")
            if not solved.success:
                raise RuntimeError(f"finite RCS allocation failed: {solved.message}")
            thrust[enabled] = solved.x
        self.pending.append((self.et + self.engineering["propulsion"]["command_delay_s"], thrust / maximum))
        coherent = getattr(self, "track_reference", None) is not None and bool(knob("OBS_TRACK_PULSE_COHERENCE", 1))
        self.pending_torque = [*getattr(self, "pending_torque", []), [self.pending[-1][0], wrench[3:].tolist() if coherent else None]]
        self.last_forces.update(
            {
                "commanded_force_body_n": wrench[:3].tolist(),
                "commanded_torque_body_nm": wrench[3:].tolist(),
                "allocation_residual": (matrix @ thrust - wrench).tolist(),
                "plume_blocked_thrusters": int(sum(~enabled)),
                "plume_enabled": enabled.tolist(),
            }
        )

    def applied_torque(self, epoch):
        """The torque the duty applied at epoch was allocated for, dropping every older entry; None when it was allocated outside a track."""
        found = None
        remaining = []
        for et, torque in getattr(self, "pending_torque", []):
            if et < epoch:
                continue
            if et == epoch and found is None:
                found = torque
                continue
            remaining.append([et, torque])
        self.pending_torque = remaining
        return found

    def pulse_coherence(self):
        """The wrench modulator's error cap in single pulses and its torque weight, the allocator's tracked torque priority over its torque length."""
        return float(knob("OBS_TRACK_WRENCH_ERROR_CAP", 10.0)), float(knob("OBS_TRACK_TORQUE_PRIORITY", 10.0)) / self.p["allocation_torque_length_m"]

    def pulses(self, h, enabled):
        while self.pending and self.pending[0][0] <= self.et:
            epoch, self.duty = self.pending.pop(0)
            self.duty_torque = self.applied_torque(epoch)
        minimum = self.engineering["propulsion"]["minimum_on_time_s"]
        if getattr(self, "duty_torque", None) is not None:
            cap, torque_weight = self.pulse_coherence()
            columns = np.ascontiguousarray(self.wrench(np.asarray(self.mass["center_of_mass_body_m"], dtype=float)) * self.engineering["propulsion"]["nominal_thrust_n"])
            error = np.zeros(6) if getattr(self, "wrench_error", None) is None else np.asarray(self.wrench_error, dtype=float)
            trigger = np.zeros(len(self.duty), dtype=bool)
            candidates = (self.remaining_on <= 0) & enabled & (self.duty > 0)
            modulate(trigger, candidates, error, columns, np.asarray(self.duty, dtype=float), h, minimum, np.array([1.0, 1.0, 1.0, torque_weight, torque_weight, torque_weight]), cap)
            self.wrench_error = error.tolist()
            self.credit[:] = 0
            self.remaining_on[trigger] = minimum
            on = np.minimum(h, self.remaining_on) / h
            self.remaining_on = np.maximum(0.0, self.remaining_on - h)
            return on
        self.wrench_error = None
        self.credit += self.duty * h
        trigger = (self.remaining_on <= 0) & (self.credit >= minimum) & enabled
        self.remaining_on[trigger] = minimum
        self.credit[trigger] -= minimum
        on = np.minimum(h, self.remaining_on) / h
        self.remaining_on = np.maximum(0.0, self.remaining_on - h)
        self.credit[~enabled] = 0
        return on

    def sunlight(self, env, relative, rotation, mass):
        target = np.array(env["target"]["state"])
        sun = next(b for b in env["gravitating_bodies"] if b["name"] == "Sun")
        position = target[:3] + relative
        direction = position - np.array(sun["state"][:3])
        solar_distance = np.linalg.norm(direction)
        direction /= solar_distance
        flux = env["constants"]["solar_irradiance_w_m2"] * (env["constants"]["au_m"] / solar_distance) ** 2
        illumination = 1.0
        for body in env["gravitating_bodies"]:
            if body["name"] != "Sun":
                illumination = min(
                    illumination, shadow_fraction(position, np.array(sun["state"][:3]), np.array(body["state"][:3]), sun["radius_m"], body["radius_m"])
                )
        dimensions = np.diff(self.engineering["body_bounds_m"], axis=0)[0]
        area = float(np.abs(rotation.T @ direction) @ np.array([dimensions[1] * dimensions[2], dimensions[0] * dimensions[2], dimensions[0] * dimensions[1]]))
        srp = illumination * flux / env["constants"]["speed_of_light_m_s"] * self.p["srp_reflectivity"] * area / mass * direction
        # the wings drive about the arm hinges toward the Sun and the rear arrays take a Sun behind the vehicle; the same law poses the wings on screen
        sun_body = rotation.T @ (-direction)
        if self.array_commands:
            arrays = commanded_illumination(
                sun_body,
                self.array_commands,
                float(self.p.get("solar_array_drive_limit_rad", 0.0)),
                float(self.p["solar_panel_area_each_m2"]),
                float(self.p.get("solar_rear_array_area_each_m2", 0.0)),
                int(self.p.get("solar_rear_array_count", 0)),
            )
        else:
            angle = wing_drive_angle(sun_body, float(self.p.get("solar_array_drive_limit_rad", 0.0)))
            arrays = array_illumination(
                sun_body,
                angle,
                float(self.p["solar_panel_area_each_m2"]),
                int(self.p.get("solar_panel_count", 1)),
                float(self.p.get("solar_rear_array_area_each_m2", 0.0)),
                int(self.p.get("solar_rear_array_count", 0)),
            )
        power = illumination * flux * self.p["solar_cell_efficiency"] * arrays["total_area_m2"]
        return srp, power, illumination, arrays

    def advance(self, environment_end):
        right = validate_environment(environment_end)
        left = self.environment
        duration = right["et"] - left["et"]
        if right["branch"] != left["branch"] or right["target"]["name"] != left["target"]["name"]:
            raise ValueError("environment branch or target changed; explicitly reset encounter")
        if not 0 < duration <= self.p["maximum_environment_interval_s"]:
            raise ValueError("unsupported encounter interval; use monotonic bounded environment snapshots")
        if (
            [(b["name"], b["gm_m3_s2"], b["radius_m"]) for b in right["gravitating_bodies"]]
            != [(b["name"], b["gm_m3_s2"], b["radius_m"]) for b in left["gravitating_bodies"]]
            or right["constants"] != left["constants"]
            or right["target"]["bounds_body_m"] != left["target"]["bounds_body_m"]
            or right["provenance"] != left["provenance"]
        ):
            raise ValueError("environment force or geometry identity changed")

        def field_identity(record):
            return {key: value for key, value in record.get("earth_harmonics", {}).items() if key not in ("earth_state", "body_to_inertial")}

        if field_identity(left) != field_identity(right):
            raise ValueError("Earth harmonic force identity changed")
        step = min(self.p["integration_step_s"], self.engineering["propulsion"]["minimum_on_time_s"])
        steps = int(np.ceil(duration / step))
        h = duration / steps
        target_delta_v = np.zeros(3)
        rows = []
        propulsion = self.engineering["propulsion"]
        exhaust_speed = propulsion["specific_impulse_s"] * 9.80665
        interpolation = EnvironmentInterval(left, right)
        epochs = [left["et"] + (index + 0.5) * h for index in range(steps)]
        self.mass = self.mass_for_fuel(self.fuel)
        kernel = integration_kernel()
        LAST_INTEGRATION.clear()
        LAST_INTEGRATION.update({"kernel": kernel, "python": sys.executable, "steps": steps, "fallback_step": None})
        environments = None
        if kernel == "numba" and self.status == "running" and self.phase in KERNEL_PHASES and not self.array_commands:
            from . import encounter_kernel

            LAST_INTEGRATION["kernel_sha256"] = sha256(Path(encounter_kernel.__file__))
            arrays = interpolation.arrays(epochs, self.identity["environment_backend"])
            compiled = self._advance_compiled(right, interpolation, arrays, h, steps)
            if compiled is not None:
                return compiled
            environments = [interpolation.row(arrays, index) for index in range(steps)]
        elif kernel == "numba":
            LAST_INTEGRATION["fallback_step"] = 0
            commanded = f" with operator wing commands {sorted(self.array_commands)}" if self.array_commands else ""
            LAST_INTEGRATION["fallback_reason"] = f"phase {self.phase} status {self.status}{commanded} integrates in the reference loop"
        if environments is None:
            environments = interpolation.batch(epochs, self.identity["environment_backend"])
        for index, env in enumerate(environments):
            self.inspector_radius = float(max(np.linalg.norm(self.corners - np.array(self.mass["center_of_mass_body_m"]), axis=1)))
            self.safety(env)
            center = np.array(env["target"]["body_to_inertial"]) @ self.target_center
            if self.status == "running" and self.et >= self.next_control:
                acceleration, torque, center = self.guidance(env)
                if self.status == "running":
                    self.allocate(env, acceleration, torque, center)
                self.next_control = self.et + self.p["control_period_s"]
            enabled = self.plume_mask(center)
            if np.any((self.remaining_on > 0) & ~self.plume_mask(center, predictive=False)):
                raise RuntimeError("plume interval rejected: an active minimum pulse enters the protected target cone")
            on = self.pulses(h, enabled) if self.status == "running" else np.zeros(len(self.duty))
            thrust = on * propulsion["nominal_thrust_n"]
            fault = self.fault_vector()
            fault_active = fault[0] <= self.et < fault[1]
            if fault_active:
                thrust = thrust * fault[3 : 3 + len(self.duty)]
            requested_fuel = float(sum(thrust)) * h / exhaust_speed
            if requested_fuel > self.fuel:
                thrust *= self.fuel / requested_fuel
                on *= self.fuel / requested_fuel
                self.event_log.append({"et": self.et, "event": "fuel-limited final pulse", "requested_kg": requested_fuel, "available_kg": self.fuel})
            consumed = min(self.fuel, requested_fuel)
            next_fuel = self.fuel - consumed
            self.fuel_rate = -consumed / h
            next_mass = self.mass if next_fuel == self.fuel else self.mass_for_fuel(next_fuel)
            mid_mass = self.mass if next_fuel == self.fuel else self.mass_for_fuel((self.fuel + next_fuel) / 2)
            com = np.array(mid_mass["center_of_mass_body_m"])
            matrix = self.wrench(com)
            wrench = matrix @ thrust
            inertia = np.array(mid_mass["inertia_com_body_kg_m2"])
            inertia_rate = (np.array(next_mass["inertia_com_body_kg_m2"]) - np.array(self.mass["inertia_com_body_kg_m2"])) / h
            levers = self.nozzle_positions - com
            flow = thrust / exhaust_speed
            transport_force = -np.sum(flow[:, None] * np.cross(self.omega, levers), axis=0)
            transport_torque = -np.sum(flow[:, None] * np.cross(levers, np.cross(self.omega, levers)), axis=0)
            relative_mid = self.relative + self.velocity * h / 2
            rotation_mid = self.rotation @ Rotation.from_rotvec(self.omega * h / 2).as_matrix()
            srp, power_in, illumination, arrays = self.sunlight(env, relative_mid, rotation_mid, mid_mass["mass_kg"])
            pressure_center = np.asarray(self.engineering["body_bounds_m"]).mean(axis=0)
            srp_torque = np.cross(pressure_center - com, rotation_mid.T @ srp * mid_mass["mass_kg"])
            target = np.array(env["target"]["state"])
            nonspherical = np.zeros(3)
            if self.earth_model is not None:
                field = env["earth_harmonics"]
                earth_rotation = np.asarray(field["body_to_inertial"])
                local = earth_rotation.T @ (target[:3] + relative_mid - np.asarray(field["earth_state"][:3]))
                nonspherical = earth_rotation @ self.earth_model.acceleration(local)
            applied_force = wrench[:3] + transport_force
            applied_torque = wrench[3:] + srp_torque + transport_torque
            if fault_active:
                applied_force = applied_force + fault[3 + len(self.duty) : 6 + len(self.duty)]
                applied_torque = applied_torque + fault[6 + len(self.duty) :]
            acceleration = (
                differential_gravity(relative_mid, target[:3], env["gravitating_bodies"])
                + srp
                + nonspherical
                - np.array(env["target"]["non_gravity_acceleration_m_s2"])
                + rotation_mid @ applied_force / mid_mass["mass_kg"]
            )
            alpha = np.linalg.solve(inertia, applied_torque - inertia_rate @ self.omega - np.cross(self.omega, inertia @ self.omega))
            next_relative = self.relative + self.velocity * h + acceleration * h * h / 2
            curvature = float(np.linalg.norm(acceleration)) * h * h / 8
            # the target box lies inside both its origin-centred sphere and its centre sphere, so contact needs the inspector to reach both; the larger clearance bounds the box
            clearance = max(
                swept_clearance(self.relative, next_relative, self.target_origin_radius + self.inspector_radius, curvature),
                swept_clearance(self.relative - center, next_relative - center, self.target_radius + self.inspector_radius, curvature),
            )
            self.minimum_swept_clearance = min(self.minimum_swept_clearance, clearance)
            if clearance <= 0:
                raise RuntimeError("collision interval rejected: swept conservative envelopes intersect (the target's origin-centred sphere and its centre sphere)")
            self.relative = next_relative
            self.velocity += acceleration * h
            self.rotation = self.rotation @ Rotation.from_rotvec((self.omega + alpha * h / 2) * h).as_matrix()
            self.omega += alpha * h
            self.fuel = next_fuel
            lamp_load = self.lamp_load_w()
            power_out = self.p["avionics_power_w"] + lamp_load + self.p["valve_power_each_w"] * float(sum(on))
            if fault_active:
                power_out += fault[2]
            self.energy_j = min(self.p["battery_capacity_wh"] * 3600, max(0.0, self.energy_j + (power_in - power_out) * h))
            target_acc = np.array(env["target"]["non_gravity_acceleration_m_s2"])
            for body in env["gravitating_bodies"]:
                delta = np.array(body["state"][:3]) - target[:3]
                target_acc += body["gm_m3_s2"] * delta / np.linalg.norm(delta) ** 3
            target_delta_v += target_acc * h
            self.et = left["et"] + (index + 1) * h
            self.step_id += 1
            self.mass = next_mass
            self.last_forces.update(
                {
                    "actual_force_body_n": wrench[:3].tolist(),
                    "actual_torque_body_nm": wrench[3:].tolist(),
                    "thruster_fraction": on.tolist(),
                    "plume_enabled": enabled.tolist(),
                    "srp_acceleration_m_s2": srp.tolist(),
                    "earth_nonspherical_acceleration_m_s2": nonspherical.tolist(),
                    "srp_torque_body_nm": srp_torque.tolist(),
                    "mass_flux_force_body_n": transport_force.tolist(),
                    "mass_flux_torque_body_nm": transport_torque.tolist(),
                    "solar_power_w": power_in,
                    "load_power_w": power_out,
                    "lamp_load_w": lamp_load,
                    "illuminated_solar_fraction": illumination,
                    "solar_arrays": arrays,
                    "fuel_consumed_kg": consumed,
                }
            )
            self.safety(env)
            self.last_safety["swept_origin_envelope_clearance_m"] = clearance
            if self.phase == "survey" and self.status == "running":
                outward = self.relative - center
                actual_angle = math.atan2(outward @ self.tangent, outward @ self.radial)
                delta_angle = math.atan2(math.sin(actual_angle - self.previous_survey_angle), math.cos(actual_angle - self.previous_survey_angle))
                self.actual_survey_angle += delta_angle
                self.previous_survey_angle = actual_angle
                self.angle = min(
                    self.p["survey_angle_rad"],
                    self.angle + self.p["survey_speed_m_s"] / (self.target_radius + self.inspector_radius + self.p["survey_surface_clearance_m"]) * h,
                )
                angle_tolerance = self.p["arrival_position_tolerance_m"] / (self.target_radius + self.inspector_radius + self.p["survey_surface_clearance_m"])
                if self.actual_survey_angle >= self.p["survey_angle_rad"] - angle_tolerance:
                    if self.survey_pass + 1 < self.survey_passes:
                        self.next_survey_pass(outward)
                    else:
                        self.phase = "retreat"
                        self.event_log.append(
                            {"et": self.et, "event": "retreat", "actual_sweep_rad": self.actual_survey_angle, "survey_passes": self.survey_pass + 1}
                        )
            rows.append(
                {
                    "et": self.et,
                    "step_id": self.step_id,
                    "phase": self.phase,
                    "status": self.status,
                    "relative_com_state": np.r_[self.relative, self.velocity].tolist(),
                    "body_to_inertial": self.rotation.tolist(),
                    "angular_velocity_body_rad_s": self.omega.tolist(),
                    "resources": self.resources(),
                    "safety": copy.deepcopy(self.last_safety),
                    "actuators": copy.deepcopy(self.last_forces),
                }
            )
        self.environment = right
        self.et = right["et"]
        closure = np.linalg.norm(np.array(right["target"]["state"][3:]) - np.array(left["target"]["state"][3:]) - target_delta_v)
        self.maximum_closure = max(self.maximum_closure, float(closure))
        self.safety(right)
        self.interval_records = rows
        return self.state()

    def _advance_compiled(self, right, interpolation, arrays, h, steps):
        """Integrate the interval with the compiled kernel, guidance and allocation still in Python at every control boundary; on any rare event restore the starting state and return None."""
        from .encounter_kernel import CONTROL, DONE, FALLBACK, PHASE_CODES, segment

        saved = {key: copy.deepcopy(value) for key, value in self.__dict__.items() if key != "earth_model"}

        def fall_back(step, reason):
            self.__dict__.update(saved)
            LAST_INTEGRATION.update(fallback_step=int(step), fallback_reason=reason)
            print(f"Encounter kernel fallback step={step} reason={reason}; the reference loop integrates this interval", flush=True)

        left = interpolation.left
        p = self.p
        propulsion = self.engineering["propulsion"]
        bodies = left["gravitating_bodies"]
        dimensions = np.diff(self.engineering["body_bounds_m"], axis=0)[0]
        pressure_center = np.asarray(self.engineering["body_bounds_m"]).mean(axis=0)
        camera = self.engineering["camera"]
        constants = left["constants"]
        q = np.array(
            [
                self.target_radius,
                propulsion["nominal_thrust_n"],
                p["braking_acceleration_fraction"],
                p["position_uncertainty_margin_m"],
                propulsion["command_delay_s"],
                p["control_period_s"],
                p["maximum_environment_interval_s"],
                p["attitude_recovery_allowance_s"],
                p["minimum_surface_clearance_m"],
                p["maximum_relative_speed_m_s"],
                p["maximum_angular_rate_rad_s"],
                p["battery_capacity_wh"],
                p["battery_abort_fraction"],
                p["camera_sun_exclusion_deg"],
                min(camera["horizontal_fov_rad"], camera["vertical_fov_rad"]) / 2,
                propulsion["specific_impulse_s"] * 9.80665,
                propulsion["minimum_on_time_s"],
                math.radians(propulsion["plume_half_angle_deg"]["value"]),
                propulsion["minimum_on_time_s"] + propulsion["command_delay_s"],
                # the lamps the operator has on are a constant load across the interval, carried with the avionics
                p["avionics_power_w"] + self.lamp_load_w(),
                p["valve_power_each_w"],
                p["srp_reflectivity"],
                p["solar_cell_efficiency"],
                float(p["solar_panel_area_each_m2"]),
                int(p.get("solar_panel_count", 1)),
                float(p.get("solar_rear_array_area_each_m2", 0.0)),
                int(p.get("solar_rear_array_count", 0)),
                float(p.get("solar_array_drive_limit_rad", 0.0)),
                constants["solar_irradiance_w_m2"],
                constants["au_m"],
                constants["speed_of_light_m_s"],
                dimensions[1] * dimensions[2],
                dimensions[0] * dimensions[2],
                dimensions[0] * dimensions[1],
                *pressure_center,
                p["survey_angle_rad"],
                p["survey_speed_m_s"],
                p["survey_surface_clearance_m"],
                p["arrival_position_tolerance_m"],
                self.target_origin_radius,
                *self.pulse_coherence(),
            ],
            dtype=float,
        )
        declared = propellant_stores(self.engineering)
        dry = self.engineering["dry"]
        store_levels = np.array([0.0 if name == "nitrogen_kg" else float(self.stores[name]) for name in declared], dtype=float)
        store_centers = np.array([store["center_m"] for store in declared.values()], dtype=float)
        store_dimensions = np.array([store["dimensions_m"] for store in declared.values()], dtype=float)
        model = self.earth_model
        if model is not None:
            harmonics = (
                np.ascontiguousarray(model.coefficients[0], dtype=float),
                np.ascontiguousarray(model.coefficients[1], dtype=float),
                np.ascontiguousarray(model.a, dtype=float),
                np.ascontiguousarray(model.b, dtype=float),
                int(model.degree),
                float(model.gm),
                float(model.radius),
            )
            earth_rotations = np.ascontiguousarray(arrays["rotations"]["earth_harmonics"], dtype=float)
        else:
            harmonics = (np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), 0, 0.0, 1.0)
            earth_rotations = np.zeros((steps, 3, 3))
        count = len(self.duty)
        relative, velocity = np.array(self.relative, dtype=float), np.array(self.velocity, dtype=float)
        rotation, omega = np.array(self.rotation, dtype=float), np.array(self.omega, dtype=float)
        duty, credit, remaining_on = np.array(self.duty, dtype=float), np.array(self.credit, dtype=float), np.array(self.remaining_on, dtype=float)
        duty_torque = np.full(3, np.nan) if getattr(self, "duty_torque", None) is None else np.array(self.duty_torque, dtype=float)
        wrench_error = np.zeros(6) if getattr(self, "wrench_error", None) is None else np.array(self.wrench_error, dtype=float)
        mass_center = np.array(self.mass["center_of_mass_body_m"], dtype=float)
        mass_inertia = np.array(self.mass["inertia_com_body_kg_m2"], dtype=float)
        target_delta_v = np.zeros(3)
        scalars = np.array(
            [self.et, self.step_id, self.fuel, self.energy_j, self.next_control, self.mass["mass_kg"], self.fuel_rate, self.minimum_clearance, self.maximum_speed, self.minimum_swept_clearance, 0.0, 0.0],
            dtype=float,
        )

        def load():
            scalars[4] = self.next_control
            scalars[10] = PHASE_CODES[self.phase]
            survey = np.array([self.angle, self.previous_survey_angle, self.actual_survey_angle, *self.radial, *self.tangent], dtype=float)
            pending_et = np.array([et for et, _ in self.pending], dtype=float)
            pending_duty = np.array([row for _, row in self.pending], dtype=float).reshape(len(self.pending), count)
            torque_of = {}
            for et, torque in getattr(self, "pending_torque", []):
                torque_of.setdefault(et, torque)
            pending_torque = np.array([[np.nan] * 3 if torque_of.get(et) is None else torque_of[et] for et, _ in self.pending], dtype=float).reshape(len(self.pending), 3)
            return survey, pending_et, pending_duty, np.zeros(1, dtype=np.int64), np.array([len(self.pending)], dtype=np.int64), pending_torque

        def mass_record():
            if not scalars[11]:
                return self.mass
            return {"mass_kg": float(scalars[5]), "center_of_mass_body_m": mass_center.tolist(), "inertia_com_body_kg_m2": mass_inertia.tolist()}

        def store(survey, pending_et, pending_duty, pending_head, pending_count, pending_torque):
            self.relative, self.velocity, self.rotation, self.omega = relative.copy(), velocity.copy(), rotation.copy(), omega.copy()
            self.duty, self.credit, self.remaining_on = duty.copy(), credit.copy(), remaining_on.copy()
            self.pending = [(float(pending_et[i]), pending_duty[i].copy()) for i in range(int(pending_head[0]), int(pending_count[0]))]
            self.pending_torque = [[float(pending_et[i]), None if np.isnan(pending_torque[i, 0]) else pending_torque[i].tolist()] for i in range(int(pending_head[0]), int(pending_count[0]))]
            self.duty_torque = None if np.isnan(duty_torque[0]) else duty_torque.tolist()
            self.wrench_error = None if np.isnan(duty_torque[0]) else wrench_error.tolist()
            self.et, self.step_id, self.fuel, self.energy_j = float(scalars[0]), int(scalars[1]), float(scalars[2]), float(scalars[3])
            self.fuel_rate, self.minimum_clearance, self.maximum_speed, self.minimum_swept_clearance = float(scalars[6]), float(scalars[7]), float(scalars[8]), float(scalars[9])
            self.mass = mass_record()
            self.angle, self.previous_survey_angle, self.actual_survey_angle = float(survey[0]), float(survey[1]), float(survey[2])

        out_state = np.zeros((steps, 24))
        out_safety = np.zeros((steps, 10))
        out_forces = np.zeros((steps, 31))
        out_on = np.zeros((steps, count))
        out_enabled = np.zeros((steps, count), dtype=np.bool_)
        segments = [(0, dict(self.last_forces), self.phase)]
        survey, pending_et, pending_duty, pending_head, pending_count, pending_torque = load()
        start, skip = 0, False
        while True:
            code, index = segment(
                start, steps, h, float(left["et"]), skip,
                np.ascontiguousarray(arrays["states"], dtype=float), np.ascontiguousarray(arrays["rotations"]["target"], dtype=float), earth_rotations,
                np.ascontiguousarray(arrays["non_gravity"], dtype=float),
                np.array([body["gm_m3_s2"] for body in bodies], dtype=float), next(i for i, body in enumerate(bodies) if body["name"] == "Sun"),
                float(next(body["radius_m"] for body in bodies if body["name"] == "Sun")), np.array([body["radius_m"] for body in bodies], dtype=float),
                model is not None, *harmonics, float(knob("OBS_GRAVITY_POLE_COSINE", 1e-6)),
                relative, velocity, rotation, omega, scalars, duty, credit, remaining_on, pending_et, pending_duty, pending_head, pending_count,
                pending_torque, duty_torque, wrench_error, mass_center, mass_inertia, target_delta_v, survey, np.ascontiguousarray(self.corners, dtype=float), np.asarray(self.target_center, dtype=float),
                np.ascontiguousarray(self.nozzle_positions, dtype=float), np.ascontiguousarray(self.nozzle_directions, dtype=float), np.ascontiguousarray(self.exhaust_directions, dtype=float),
                float(dry["mass_kg"]), np.asarray(dry["center_of_mass_body_m"], dtype=float), np.asarray(dry["inertia_com_body_kg_m2"], dtype=float),
                store_levels, store_centers, store_dimensions, q, self.fault_vector(), out_state, out_safety, out_forces, out_on, out_enabled,
            )
            if code == DONE:
                break
            if code == FALLBACK:
                return fall_back(index, "abort, collision, plume, fuel-limit, gravity-singular, pole or survey-pass condition in the compiled step")
            if code != CONTROL:
                raise RuntimeError(f"encounter kernel returned an unknown segment outcome {code}")
            store(survey, pending_et, pending_duty, pending_head, pending_count, pending_torque)
            self.inspector_radius = float(max(np.linalg.norm(self.corners - np.array(self.mass["center_of_mass_body_m"]), axis=1)))
            environment = interpolation.row(arrays, index)
            acceleration, torque, center = self.guidance(environment)
            if self.status == "running":
                self.allocate(environment, acceleration, torque, center)
            self.next_control = self.et + self.p["control_period_s"]
            if self.status != "running" or self.phase not in KERNEL_PHASES:
                return fall_back(index, f"guidance moved the encounter to {self.phase} {self.status}")
            survey, pending_et, pending_duty, pending_head, pending_count, pending_torque = load()
            segments.append((index, dict(self.last_forces), self.phase))
            start, skip = index, True
        store(survey, pending_et, pending_duty, pending_head, pending_count, pending_torque)
        rows = []
        capacity = self.p["battery_capacity_wh"] * 3600
        which = 0
        for index in range(steps):
            while which + 1 < len(segments) and segments[which + 1][0] <= index:
                which += 1
            state, safety, forces = out_state[index], out_safety[index], out_forces[index]
            actuators = dict(segments[which][1])
            actuators.update(
                {
                    "actual_force_body_n": forces[0:3].tolist(),
                    "actual_torque_body_nm": forces[3:6].tolist(),
                    "thruster_fraction": out_on[index].tolist(),
                    "plume_enabled": out_enabled[index].tolist(),
                    "srp_acceleration_m_s2": forces[6:9].tolist(),
                    "earth_nonspherical_acceleration_m_s2": forces[9:12].tolist(),
                    "srp_torque_body_nm": forces[12:15].tolist(),
                    "mass_flux_force_body_n": forces[15:18].tolist(),
                    "mass_flux_torque_body_nm": forces[18:21].tolist(),
                    "solar_power_w": float(forces[21]),
                    "load_power_w": float(forces[22]),
                    "lamp_load_w": self.lamp_load_w(),
                    "illuminated_solar_fraction": float(forces[23]),
                    "solar_arrays": {
                        "wing_angle_rad": float(forces[24]),
                        "wing_cosine": float(forces[25]),
                        "rear_cosine": float(forces[26]),
                        "wing_area_m2": float(forces[27]),
                        "rear_area_m2": float(forces[28]),
                        "total_area_m2": float(forces[29]),
                    },
                    "fuel_consumed_kg": float(forces[30]),
                }
            )
            rows.append(
                {
                    "et": float(state[0]),
                    "step_id": int(state[1]),
                    "phase": segments[which][2],
                    "status": "running",
                    "relative_com_state": state[2:8].tolist(),
                    "body_to_inertial": state[8:17].reshape(3, 3).tolist(),
                    "angular_velocity_body_rad_s": state[17:20].tolist(),
                    "resources": {
                        "mass_kg": float(state[20]),
                        "propellant_kg": float(state[21]),
                        **self.stores,
                        "battery_energy_j": float(state[22]),
                        "battery_fraction": float(state[22]) / capacity,
                    },
                    "safety": {
                        "surface_clearance_bound_m": float(safety[0]),
                        "closing_speed_m_s": float(safety[1]),
                        "stopping_margin_m": float(safety[2]),
                        "minimum_required_m": float(safety[3]),
                        "relative_speed_m_s": float(safety[4]),
                        "geometry": "conservative bounding spheres; positive result is not detailed mesh/contact acceptance",
                        "camera_solar_elongation_deg": float(safety[5]),
                        "camera_sun_safe": bool(safety[6]),
                        "camera_target_center_in_frame": bool(safety[7]),
                        "camera_valid": bool(safety[8]),
                        "swept_origin_envelope_clearance_m": float(safety[9]),
                    },
                    "actuators": actuators,
                }
            )
        self.inspector_radius = float(out_state[steps - 1, 23])
        self.last_safety = dict(rows[-1]["safety"])
        self.last_forces = dict(rows[-1]["actuators"])
        self.environment = right
        self.et = right["et"]
        closure = np.linalg.norm(np.array(right["target"]["state"][3:]) - np.array(left["target"]["state"][3:]) - target_delta_v)
        self.maximum_closure = max(self.maximum_closure, float(closure))
        self.safety(right)
        self.interval_records = rows
        return self.state()

    def resources(self):
        return {
            "mass_kg": self.mass["mass_kg"],
            "propellant_kg": self.fuel,
            **self.stores,
            "battery_energy_j": self.energy_j,
            "battery_fraction": self.energy_j / (self.p["battery_capacity_wh"] * 3600),
        }

    def handoff_state(self):
        """Export physical state and actuator memory without transferring solver ownership."""
        packet = self.state()
        memory = {key: copy.deepcopy(getattr(self, key)) for key in ("duty", "credit", "remaining_on", "pending", "next_control", "fuel_rate", "last_forces")}
        for key in ("duty", "credit", "remaining_on"):
            memory[key] = memory[key].tolist()
        memory["pending"] = [[et, duty.tolist()] for et, duty in memory["pending"]]
        result = {
            "schema": "observatory-encounter-handoff-state-v1",
            "state": packet,
            "configuration": copy.deepcopy(self.config),
            "actuator_memory": memory,
            "seed_et": self.seed_et,
        }
        json.dumps(result, allow_nan=False)
        return result

    @classmethod
    def from_state(cls, engineering, config, environment, state_packet):
        """Validate a supplied physical state in another target context without claiming ownership."""
        supplied = copy.deepcopy(state_packet)
        json.dumps(supplied, allow_nan=False)
        if (
            set(supplied) != {"schema", "state", "configuration", "actuator_memory", "seed_et"}
            or supplied["schema"] != "observatory-encounter-handoff-state-v1"
        ):
            raise ValueError("unsupported encounter handoff state schema")
        state = supplied["state"]
        env = validate_environment(environment)
        resolved = resolved_config(config)
        previous = supplied["configuration"]
        if {k: v for k, v in previous.items() if k != "target"} != {k: v for k, v in resolved.items() if k != "target"}:
            raise ValueError("handoff cannot change the physical or controller configuration")
        if (
            state.get("schema") != "observatory-encounter-state-v1"
            or state.get("name") != "VERITAS"
            or state.get("active") is not True
            or state.get("frame") != "ECLIPJ2000"
            or state.get("origin") != "SSB"
            or state.get("units") != "m,m/s,kg,s,rad"
        ):
            raise ValueError("handoff requires active VERITAS barycentric ECLIPJ2000 SI state")
        if state["et"] != env["et"] or state["tdb_et_s"] != env["et"] or not np.isfinite(supplied["seed_et"]) or supplied["seed_et"] > state["et"]:
            raise ValueError("handoff must preserve the exact accepted physical epoch")
        if (
            not isinstance(state.get("branch"), str)
            or not state["branch"]
            or not isinstance(state.get("step_id"), int)
            or isinstance(state["step_id"], bool)
            or state["step_id"] < 0
        ):
            raise ValueError("handoff requires a physical branch and nonnegative step sequence")
        if state.get("status") not in ("running", "complete") or state.get("phase") == "abort":
            raise ValueError("failed or aborted encounters require explicit recovery before handoff")

        def vector(value, shape, label):
            array = np.asarray(value, float)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"invalid handoff {label}")
            return array.copy()

        absolute = vector(state["com_state"], (6,), "COM state")
        rotation = vector(state["body_to_inertial"], (3, 3), "rotation")
        omega = vector(state["angular_velocity_body_rad_s"], (3,), "angular velocity")
        tolerance = knob("OBS_ENCOUNTER_ROTATION_TOLERANCE", 1e-10)
        if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=tolerance) or np.linalg.det(rotation) <= 0:
            raise ValueError("handoff attitude must be a proper rotation")
        resources = state["resources"]
        fuel = float(resources["propellant_kg"])
        energy = float(resources["battery_energy_j"])
        stores = carried_stores(engineering, resources)
        mass = mass_properties(engineering, fuel, **stores)
        capacity = resolved["parameters"]["battery_capacity_wh"] * 3600
        if not np.isfinite(energy) or not 0 < energy <= capacity or resources["battery_fraction"] != energy / capacity:
            raise ValueError("handoff battery state is invalid")
        mass_tolerance = knob("OBS_ENCOUNTER_HANDOFF_MASS_TOL", 1e-12)
        if not np.isfinite(mass_tolerance) or mass_tolerance <= 0:
            raise ValueError("handoff mass tolerance must be positive and finite")
        for key, expected in (("center_of_mass_body_m", mass["center_of_mass_body_m"]), ("inertia_com_body_kg_m2", mass["inertia_com_body_kg_m2"])):
            value = vector(state[key], np.asarray(expected).shape, key)
            if not np.allclose(value, expected, rtol=mass_tolerance, atol=mass_tolerance):
                raise ValueError(f"handoff mass distribution differs: {key}")
        # total mass is dry mass plus the carried propellant; compare within the same declared tolerance as the distribution, never bit-exactly
        if not np.isclose(float(resources["mass_kg"]), mass["mass_kg"], rtol=mass_tolerance, atol=mass_tolerance):
            raise ValueError("handoff total mass differs from the propellant inventory")
        memory = supplied["actuator_memory"]
        count = len(engineering["propulsion"]["thrusters"])
        if set(memory) != {"duty", "credit", "remaining_on", "pending", "next_control", "fuel_rate", "last_forces"}:
            raise ValueError("handoff actuator memory is incomplete")
        arrays = {key: vector(memory[key], (count,), key) for key in ("duty", "credit", "remaining_on")}
        if (
            any(np.any(value < 0) for value in arrays.values())
            or np.any(arrays["duty"] > 1)
            or np.any(arrays["remaining_on"] > engineering["propulsion"]["minimum_on_time_s"])
        ):
            raise ValueError("handoff actuator bounds are invalid")
        pending = []
        for item in memory["pending"]:
            if len(item) != 2 or not np.isfinite(item[0]):
                raise ValueError("invalid delayed handoff command")
            duty = vector(item[1], (count,), "delayed duty")
            if np.any(duty < 0) or np.any(duty > 1) or pending and item[0] < pending[-1][0]:
                raise ValueError("handoff delayed commands are invalid or unordered")
            pending.append((float(item[0]), duty))
        if not np.isfinite([memory["next_control"], memory["fuel_rate"]]).all() or memory["fuel_rate"] > 0 or not isinstance(memory["last_forces"], dict):
            raise ValueError("handoff actuator timing or mass flow is invalid")
        if memory["last_forces"] != state["actuators"]:
            raise ValueError("handoff actuator telemetry differs from the accepted state")
        current = cls(engineering, config, env, resources={"propellant_kg": fuel, **stores})
        for key in ("implementation_sha256", "mass_model_sha256", "engineering_sha256"):
            if state["source"].get(key) != current.identity[key]:
                raise ValueError(f"handoff source identity changed: {key}")
        old_identity = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()
        if state["source"].get("configuration_sha256") != old_identity:
            raise ValueError("handoff source configuration identity changed")
        current.fuel = fuel
        current.energy_j = energy
        current.mass = {
            "mass_kg": resources["mass_kg"],
            "center_of_mass_body_m": copy.deepcopy(state["center_of_mass_body_m"]),
            "inertia_com_body_kg_m2": copy.deepcopy(state["inertia_com_body_kg_m2"]),
        }
        current.relative = absolute[:3] - np.asarray(env["target"]["state"][:3])
        current.velocity = absolute[3:] - np.asarray(env["target"]["state"][3:])
        current.rotation = rotation
        current.omega = omega
        current.branch = state["branch"]
        current.seed_et = supplied["seed_et"]
        current.step_id = state["step_id"]
        for key, value in arrays.items():
            setattr(current, key, value)
        current.pending = pending
        current.next_control = float(memory["next_control"])
        current.fuel_rate = float(memory["fuel_rate"])
        current.last_forces = copy.deepcopy(memory["last_forces"])
        current.inspector_radius = float(max(np.linalg.norm(current.corners - np.asarray(current.mass["center_of_mass_body_m"]), axis=1)))
        center = np.asarray(env["target"]["body_to_inertial"]) @ current.target_center
        current.basis = pointing(current.relative - center, np.asarray(env["target"]["body_to_inertial"])[:, 2])
        current.radial = current.basis[:, 1]
        current.tangent = current.basis[:, 0]
        current.event_log = copy.deepcopy(state["events"])
        current.event_log.append(
            {
                "et": current.et,
                "event": "target_handoff",
                "source_target": previous["target"],
                "target": resolved["target"],
                "source_environment_branch": state["environment_branch"],
                "environment_branch": env["branch"],
                "physical_branch_preserved": current.branch,
            }
        )
        current.minimum_clearance = float("inf")
        current.maximum_speed = 0.0
        handoff_centre = np.array(env["target"]["body_to_inertial"]) @ current.target_center
        current.minimum_swept_clearance = float(max(np.linalg.norm(current.relative) - current.target_origin_radius, np.linalg.norm(current.relative - handoff_centre) - current.target_radius) - current.inspector_radius)
        current.safety(env)
        if current.phase != "approach" or current.status != "running":
            raise ValueError(f"handoff does not meet destination encounter safety: {current.reason}")
        if np.any((current.remaining_on > 0) & ~current.plume_mask(center)):
            raise ValueError("handoff active pulse intersects the new protected target")
        result = current.state()
        for key in (
            "com_state",
            "body_state",
            "state",
            "body_to_inertial",
            "body_to_eclipj2000",
            "angular_velocity_body_rad_s",
            "center_of_mass_body_m",
            "center_of_mass_rate_body_m_s",
            "inertia_com_body_kg_m2",
            "body_bounds_m",
        ):
            if not np.array_equal(result[key], state[key]):
                raise ValueError(f"handoff would change physical state: {key}")
        if result["resources"] != resources:
            raise ValueError("handoff would change physical resources")
        json.dumps(result, allow_nan=False)
        return current

    @classmethod
    def restore(cls, checkpoint):
        current = cls(checkpoint["engineering"], checkpoint["config"], checkpoint["environment"])
        if current.identity != checkpoint["identity"]:
            raise ValueError("checkpoint source or configuration identity changed")
        expected = set(current.__dict__) - {"earth_model"}
        # fields added after a checkpoint was written start at their constructed value; any other difference is a schema change
        if set(checkpoint) - expected or expected - set(checkpoint) - set(OPTIONAL_STATE):
            raise ValueError("checkpoint state fields differ from current schema")
        arrays = {key for key, value in current.__dict__.items() if isinstance(value, np.ndarray)}
        for key, value in checkpoint.items():
            setattr(current, key, np.asarray(value, float) if key in arrays else copy.deepcopy(value))
        current.pending = [(float(et), np.asarray(duty, float)) for et, duty in current.pending]
        current.environment = validate_environment(current.environment)
        if current.et != current.environment["et"]:
            raise ValueError("checkpoint clock differs from physical environment")
        json.dumps(current.state(), allow_nan=False)
        return current

    def target_state(self):
        target = np.array(self.environment["target"]["state"])
        com = np.asarray(self.mass["center_of_mass_body_m"])
        offset = self.rotation @ com
        com_rate = self.fuel_rate * (np.array(self.engineering["propulsion"]["propellant_center_m"]) - com) / self.mass["mass_kg"]
        com_state = np.r_[target[:3] + self.relative, target[3:] + self.velocity]
        body_state = com_state - np.r_[offset, self.rotation @ (np.cross(self.omega, com) + com_rate)]
        return {
            "name": "VERITAS",
            "active": True,
            "et": float(self.et),
            "tdb_et_s": float(self.et),
            "frame": "ECLIPJ2000",
            "origin": "SSB",
            "units": "m,m/s,kg,s,rad",
            "state": body_state.tolist(),
            "body_state": body_state.tolist(),
            "com_state": com_state.tolist(),
            "body_to_inertial": self.rotation.tolist(),
            "body_to_eclipj2000": self.rotation.tolist(),
            "angular_velocity_body_rad_s": self.omega.tolist(),
            "center_of_mass_body_m": com.tolist(),
            "center_of_mass_rate_body_m_s": com_rate.tolist(),
            "inertia_com_body_kg_m2": self.mass["inertia_com_body_kg_m2"],
            "body_bounds_m": copy.deepcopy(self.engineering["body_bounds_m"]),
            "enclosing_radius_about_com_m": self.inspector_radius,
            "branch": self.branch,
            "step_id": self.step_id,
            "source": copy.deepcopy(self.identity),
            "solver_owner": "observatory-local-development-encounter",
        }

    def state(self):
        return {
            "schema": "observatory-encounter-state-v1",
            **self.target_state(),
            "environment_branch": self.environment["branch"],
            "status": self.status,
            "phase": self.phase,
            "arrival": self.arrival,
            "reason": self.reason,
            "relative_com_state": np.r_[self.relative, self.velocity].tolist(),
            "resources": self.resources(),
            "safety": copy.deepcopy(self.last_safety),
            "actuators": copy.deepcopy(self.last_forces),
            "events": copy.deepcopy(self.event_log),
            "evidence": {
                "minimum_clearance_m": float(self.minimum_clearance),
                "minimum_swept_origin_clearance_m": float(self.minimum_swept_clearance),
                "maximum_relative_speed_m_s": float(self.maximum_speed),
                "maximum_target_force_velocity_residual_m_s": self.maximum_closure,
                "force_closure_warning": self.maximum_closure > self.p["gravity_closure_warning_m_s"],
                "actual_survey_angle_rad": self.actual_survey_angle,
                "commanded_survey_angle_rad": self.angle,
                "survey_pass": self.survey_pass + 1,
                "survey_passes": self.survey_passes,
                "survey_ring_radius_m": float(self.target_radius + self.inspector_radius + self.p["survey_surface_clearance_m"]),
            },
            "operator": {
                "waypoint_target_body_m": None if self.operator_waypoint_body is None else np.asarray(self.operator_waypoint_body, dtype=float).tolist(),
                "attitude_offset_rotvec_rad": Rotation.from_matrix(np.asarray(self.operator_attitude_offset, dtype=float)).as_rotvec().tolist(),
                "resume_phase": self.operator_resume_phase,
                "clearance_range_m": list(self.operator_clearance_range()),
                "array_commands": copy.deepcopy(self.array_commands),
                "lamps_on": sorted(getattr(self, "lamp_commands", {})),
                "lamp_angles": {name: {**row, "on": name in getattr(self, "lamp_commands", {})} for name, row in sorted(getattr(self, "lamp_angles", {}).items())},
                "lamp_load_w": self.lamp_load_w(),
            },
            "tracking": {"track": copy.deepcopy(getattr(self, "track", None)), "status": copy.deepcopy(getattr(self, "track_status", None))},
            "qualification": self.config["qualification"],
            "policy_access": "truth only; no sensor or learned autonomy claim",
        }
