"""Propagate an explicitly configured vacuum delivery without selecting a launch mission."""

import argparse
import copy
import json
import os
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
from scipy.integrate import solve_ivp

from .common import atomic_json, knob, sha256, utc
from .design_paths import ConditionalPrediction, finite_burn
from .state_provider import FRAME, STATE_SCHEMA, UNITS, finite
from .veritas_transfer import TransferCandidate, checked_packet, digest, number, required_fields, retained_json

SOURCE_PINS = {
    str(Path(__file__).with_name(name).resolve()): sha256(Path(__file__).with_name(name))
    for name in (
        "upper_stage.py",
        "design_paths.py",
        "dynamics.py",
        "ephemeris.py",
        "harmonics.py",
        "mission.py",
        "common.py",
        "state_provider.py",
        "frames.py",
        "kinematics.py",
        "veritas_transfer.py",
    )
}


def assert_source_pins():
    for path, expected in SOURCE_PINS.items():
        if sha256(path) != expected:
            raise ValueError(f"loaded vacuum-delivery source changed; restart from a frozen source snapshot: {path}")
    return SOURCE_PINS.copy()


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def assert_input_pins(records):
    for item in records:
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"vacuum-delivery input changed during execution: {item['path']}")


class DeliveryEnvironment:
    """Reuse the maintained ephemeris, rotating Earth harmonics and shadowed SRP evaluator."""

    def __init__(self, ephemeris, root, minimum_altitude_m):
        import spiceypy

        from .harmonics import EarthHarmonics

        self.reference = ephemeris
        self.harmonics = EarthHarmonics(root)
        self.sun, self.earth, self.moon = (ephemeris.indices[name] for name in ("Sun", "Earth", "Moon"))
        self.sources = np.flatnonzero(ephemeris.mu > 0)
        self.minimum_altitude = number(minimum_altitude_m, "vacuum minimum altitude", positive=True)
        base = Path(__file__).parent
        root = Path(root)
        files = [*ephemeris.kernel_paths, root / "inputs/gravity/egm96.json", root / "inputs/gravity/egm96_coefficients.npy"]
        self.identity = {
            "kind": "existing ephemeris point masses, rotating Earth harmonics and shadowed cannonball SRP",
            "config": ephemeris.config,
            "inputs": [reference(p) for p in files],
            "implementations": {name: sha256(base / name) for name in ("upper_stage.py", "design_paths.py", "dynamics.py", "ephemeris.py", "harmonics.py")},
            "earth_gravity_degree": self.harmonics.degree,
            "gravity_fast_degree": self.harmonics.fast_degree,
            "gravity_pole_cosine": knob("OBS_GRAVITY_POLE_COSINE", 1e-6),
            "gravity_pole_difference_fraction": knob("OBS_GRAVITY_POLE_DIFFERENCE_FRACTION", 1e-6),
            "minimum_altitude_m": self.minimum_altitude,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "spiceypy": spiceypy.__version__},
        }

    def acceleration(self, et, positions, coefficients):
        states, _ = self.reference.states(et)
        clearance = np.linalg.norm(positions - states[self.earth, :3], axis=1) - max(self.reference.radii[self.earth])
        if np.any(clearance < self.minimum_altitude):
            raise ValueError("delivery left the declared vacuum altitude domain; ascent/atmospheric forces are not implemented")
        return ConditionalPrediction.acceleration(self, et, positions, coefficients)


def release_numerics():
    result = {
        "sample_s": knob("OBS_RELEASE_SAMPLE_S", 0.1),
        "max_step_s": knob("OBS_RELEASE_MAX_STEP_S", 0.1),
        "rtol": knob("OBS_RELEASE_RTOL", 1e-12),
        "position_atol_m": knob("OBS_RELEASE_POSITION_ATOL_M", 1e-8),
        "velocity_atol_m_s": knob("OBS_RELEASE_VELOCITY_ATOL_M_S", 1e-10),
        "balance_atol": knob("OBS_RELEASE_BALANCE_ATOL", 1e-9),
        "position_gate_m": knob("OBS_RELEASE_POSITION_GATE_M", 1e-5),
        "velocity_gate_m_s": knob("OBS_RELEASE_VELOCITY_GATE_M_S", 1e-7),
        "momentum_gate_kg_m_s": knob("OBS_RELEASE_MOMENTUM_GATE_KG_M_S", 1e-6),
        "energy_gate_j": knob("OBS_RELEASE_ENERGY_GATE_J", 1e-6),
    }
    for key, value in result.items():
        number(value, key, positive=True)
    return result


def finite_release(environment, start, assembly, masses, areas, release, directory):
    """Integrate a bounded axial actuator and its reaction while retaining both bodies."""
    sources = assert_source_pins()
    required_fields(
        release,
        (
            "qualification",
            "duration_s",
            "force_n",
            "max_force_n",
            "max_duration_s",
            "initial_separation_m",
            "maximum_stroke_m",
            "energy_budget_j",
            "direction_eclipj2000",
            "gravitational_constant_m3_kg_s2",
        ),
        "release model",
    )
    if not isinstance(release["qualification"], str) or not release["qualification"].strip():
        raise ValueError("release model qualification is required")
    for key in ("duration_s", "max_duration_s", "initial_separation_m", "maximum_stroke_m", "energy_budget_j"):
        number(release[key], key, positive=True)
    for key in ("force_n", "max_force_n", "gravitational_constant_m3_kg_s2"):
        number(release[key], key)
    if release["force_n"] > release["max_force_n"] or release["duration_s"] > release["max_duration_s"]:
        raise ValueError("release exceeds its declared actuator limits")
    center = finite(assembly, (6,), "assembly state")
    masses = finite(masses, (2,), "stage and payload masses")
    areas = finite(areas, (2,), "stage and payload SRP areas")
    if np.any(masses <= 0) or np.any(areas < 0):
        raise ValueError("release masses must be positive and optical areas nonnegative")
    axis = finite(release["direction_eclipj2000"], (3,), "release direction")
    if abs(np.linalg.norm(axis) - 1) > knob("OBS_BURN_DIRECTION_TOL", 1e-12):
        raise ValueError("release direction is not unit length")
    numerical = release_numerics()
    duration = release["duration_s"]
    initial_distance = release["initial_separation_m"]
    total = float(masses.sum())
    offset = initial_distance * axis
    initial = np.zeros((2, 6))
    initial[0, :3] = -masses[1] / total * offset
    initial[1, :3] = masses[0] / total * offset
    initial_flat = np.r_[initial.ravel(), np.zeros(7)]
    epochs = np.r_[np.arange(0.0, duration, numerical["sample_s"]), duration]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "start_et": float(start),
        "assembly": center.tolist(),
        "masses_kg": masses.tolist(),
        "areas_m2": areas.tolist(),
        "release": release,
        "environment": environment.identity,
        "numerics": numerical,
        "source_pins": sources,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    identity = copy.deepcopy(identity)
    if (directory / "identity.json").is_file() and json.loads((directory / "identity.json").read_text()) != identity:
        raise ValueError("release directory belongs to a different immutable input identity")
    atomic_json(directory / "identity.json", identity)
    if (directory / "result.json").is_file():
        saved = json.loads((directory / "result.json").read_text())
        if saved["identity"] != identity or saved["status"] != "passed" or any(sha256(row["path"]) != row["sha256"] for row in saved["artifacts"]):
            raise ValueError("retained release changed or previously failed")
        with np.load(directory / "states.npz") as raw:
            return raw["et"], raw["state"], saved
    atol = np.r_[np.tile([numerical["position_atol_m"]] * 3 + [numerical["velocity_atol_m_s"]] * 3, 2), [numerical["balance_atol"]] * 7]
    began = time.monotonic()
    last = began
    heartbeat = number(knob("OBS_RELEASE_HEARTBEAT_S", 10.0), "release heartbeat interval", positive=True)

    def rhs(t, values):
        nonlocal last
        local = values[:12].reshape(2, 6)
        relative = local[1, :3] - local[0, :3]
        distance = np.linalg.norm(relative)
        if distance <= 0:
            raise ValueError("release centers became coincident")
        direction = relative / distance
        positions = center[:3] + center[3:] * t + local[:, :3]
        external = environment.acceleration(start + t, positions, areas / masses)
        gravity = release["gravitational_constant_m3_kg_s2"] * np.prod(masses) / distance**2
        force = (release["force_n"] - gravity) * direction
        acceleration = external + np.vstack((-force / masses[0], force / masses[1]))
        relative_velocity = local[1, 3:] - local[0, 3:]
        actuator_work = release["force_n"] * np.dot(direction, relative_velocity)
        external_work = float(np.sum(masses[:, None] * external * local[:, 3:]))
        momentum_rate = np.sum(masses[:, None] * external, axis=0)
        now = time.monotonic()
        if now - last >= heartbeat:
            assert_source_pins()
            atomic_json(directory / "heartbeat.json", {"utc": utc(), "completed_s": float(t), "target_s": duration, "elapsed_s": now - began})
            last = now
        return np.r_[np.c_[local[:, 3:], acceleration].ravel(), momentum_rate, actuator_work, external_work, release["force_n"], gravity]

    results = []

    def stroke_limit(t, values):
        local = values[:12].reshape(2, 6)
        return initial_distance + release["maximum_stroke_m"] - np.linalg.norm(local[1, :3] - local[0, :3])

    def work_limit(t, values):
        return release["energy_budget_j"] - values[15]

    def closing_limit(t, values):
        local = values[:12].reshape(2, 6)
        return np.linalg.norm(local[1, :3] - local[0, :3]) - initial_distance + numerical["position_gate_m"]

    for event in (stroke_limit, work_limit, closing_limit):
        event.terminal = True
        event.direction = -1
    for method in ("DOP853", "RK45"):
        solution = solve_ivp(
            rhs,
            (0.0, duration),
            initial_flat,
            method=method,
            rtol=numerical["rtol"],
            atol=atol,
            max_step=numerical["max_step_s"],
            t_eval=epochs,
            events=(stroke_limit, work_limit, closing_limit),
        )
        if not solution.success or not np.array_equal(solution.t, epochs):
            atomic_json(
                directory / "failed_event.json",
                {
                    "status": "failed",
                    "method": method,
                    "identity": identity,
                    "message": solution.message,
                    "events": {
                        name: {"elapsed_s": times.tolist(), "local_state": states.tolist()}
                        for name, times, states in zip(("stroke", "energy", "closing"), solution.t_events, solution.y_events, strict=False)
                    },
                    "retained_elapsed_s": solution.t.tolist(),
                    "retained_local_state": solution.y.T.tolist(),
                },
            )
            raise RuntimeError(f"release reached a declared physical limit or integration failed: {directory / 'failed_event.json'}")
        results.append(solution.y.T)
    nominal, independent = results
    local = nominal[:, :12].reshape(-1, 2, 6)
    position_error = float(np.max(np.linalg.norm((nominal[:, :12] - independent[:, :12]).reshape(-1, 2, 6)[:, :, :3], axis=2)))
    velocity_error = float(np.max(np.linalg.norm((nominal[:, :12] - independent[:, :12]).reshape(-1, 2, 6)[:, :, 3:], axis=2)))
    momentum = np.sum(local[:, :, 3:] * masses[None, :, None], axis=1)
    momentum_error = float(np.max(np.linalg.norm(momentum - nominal[:, 12:15], axis=1)))
    distances = np.linalg.norm(local[:, 1, :3] - local[:, 0, :3], axis=1)
    stroke = distances - initial_distance
    kinetic = 0.5 * np.sum(masses[None, :, None] * local[:, :, 3:] ** 2, axis=(1, 2))
    potential = -release["gravitational_constant_m3_kg_s2"] * np.prod(masses) / distances
    energy_error = float(np.max(np.abs(kinetic + potential - potential[0] - nominal[:, 15] - nominal[:, 16])))
    checks = {
        "method_position": position_error <= numerical["position_gate_m"],
        "method_velocity": velocity_error <= numerical["velocity_gate_m_s"],
        "external_momentum_balance": momentum_error <= numerical["momentum_gate_kg_m_s"],
        "work_energy_balance": energy_error <= numerical["energy_gate_j"],
        "stroke": bool(np.all(stroke >= -numerical["position_gate_m"]) and np.max(stroke) <= release["maximum_stroke_m"]),
        "work_budget": bool(np.max(nominal[:, 15]) <= release["energy_budget_j"]),
        "outward_release": bool(np.dot(local[-1, 1, 3:] - local[-1, 0, 3:], local[-1, 1, :3] - local[-1, 0, :3]) >= 0),
    }
    absolute = local.copy()
    absolute[:, :, :3] += center[:3] + center[3:] * epochs[:, None, None]
    absolute[:, :, 3:] += center[3:]
    path = directory / "states.npz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, elapsed_s=epochs, et=start + epochs, local=nominal, rk45_local=independent, state=absolute, masses_kg=masses)
    temporary.replace(path)
    csv = directory / "balances.csv"
    temporary = csv.with_suffix(".tmp")
    np.savetxt(
        temporary,
        np.c_[epochs, distances, stroke, nominal[:, 15:19], np.linalg.norm(momentum - nominal[:, 12:15], axis=1)],
        delimiter=",",
        header="elapsed_s,center_distance_m,stroke_m,actuator_work_j,external_work_j,actuator_impulse_ns,mutual_gravity_impulse_ns,momentum_error_kg_m_s",
        comments="",
    )
    temporary.replace(csv)
    result = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "identity": identity,
        "artifacts": [reference(path), reference(csv)],
        "position_difference_m": position_error,
        "velocity_difference_m_s": velocity_error,
        "momentum_error_kg_m_s": momentum_error,
        "energy_error_j": energy_error,
        "actuator_work_j": float(nominal[-1, 15]),
        "actuator_impulse_ns": float(nominal[-1, 17]),
        "maximum_stroke_m": float(np.max(stroke)),
        "qualification": "two point-body centers with a finite central release force; both reactions and external forces retained; ideal zero-torque attitude, no contact/plume/structural or flight acceptance; RK45 compares numerics with the same force model",
    }
    assert_source_pins()
    atomic_json(directory / "result.json", result)
    if result["status"] != "passed":
        raise ValueError(f"finite release failed declared limits: {directory / 'result.json'}")
    return start + epochs, absolute, result


def propagate_delivery(configuration, candidate, environment, utc_to_et, et_to_utc, output):
    """Produce a qualified offline delivery receipt from explicit parking and engineering inputs."""
    sources = assert_source_pins()
    candidate.validate_source_snapshot()
    configuration = Path(configuration).resolve()
    config = json.loads(configuration.read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    required_fields(
        config,
        (
            "schema",
            "qualification",
            "sources",
            "launch",
            "payload",
            "assembly",
            "parking_packet",
            "stage",
            "payload_additional_dry_mass_kg",
            "payload_mass_basis",
            "payload_resources",
            "optical_areas_m2",
            "commands",
            "release",
        ),
        "vacuum delivery configuration",
    )
    if config["schema"] != "observatory-vacuum-delivery-v1" or not isinstance(config["qualification"], str) or not config["qualification"].strip():
        raise ValueError("qualified vacuum delivery configuration is required")
    if not config["sources"] or not isinstance(config["payload_mass_basis"], str) or not config["payload_mass_basis"].strip():
        raise ValueError("source records and explicit payload mass assumptions are required")
    for item in config["sources"]:
        required_fields(item, ("path", "sha256"), "source reference")
        if not Path(item["path"]).is_absolute() or sha256(item["path"]) != item["sha256"]:
            raise ValueError("delivery source hash changed")
    launch = config["launch"]
    required_fields(launch, ("vehicle", "upper_stage", "epoch"), "launch identity")
    if any(not isinstance(value, str) or not value.strip() for value in (launch["vehicle"], launch["upper_stage"], config["payload"], config["assembly"])):
        raise ValueError("explicit vehicle, stage, assembly and payload identities are required")
    if len({config["payload"], config["assembly"], launch["upper_stage"]}) != 3:
        raise ValueError("stage, payload and assembly identities must differ")
    parked = retained_json(config["parking_packet"])
    checked_packet(parked, utc_to_et)
    if set(parked["bodies"]) != {config["assembly"]} or parked["provenance"].get("position_reference_points", {}).get(config["assembly"]) != "center_of_mass":
        raise ValueError("parking source must provide the composite center of mass")
    state = parked["bodies"][config["assembly"]]
    if not state["active"] or state["angular_velocity_inertial_rad_s"] != [0.0, 0.0, 0.0]:
        raise ValueError("vacuum component requires an explicitly nonrotating active assembly; attitude dynamics are not implemented")
    epoch = launch["epoch"]
    required_fields(epoch, ("tdb_et_s", "utc", "time_scale", "reference_epoch"), "launch epoch")
    start = float(parked["epoch"]["tdb_et_s"])
    launch_et = float(epoch["tdb_et_s"])
    converted = float(utc_to_et(epoch["utc"]))
    if (
        not np.isfinite([launch_et, converted]).all()
        or epoch["time_scale"] != "TDB"
        or epoch["reference_epoch"] != "J2000"
        or abs(converted - launch_et) > knob("OBS_PROVIDER_TIME_TOL_S", 0.001)
        or launch_et > start
    ):
        raise ValueError("launch epoch is invalid or later than supplied parking state")
    payload_schedule = retained_json(config["payload_resources"])
    if any(segment["mode"] not in ("off", "standby_upper") for segment in payload_schedule["segments"]):
        raise ValueError("payload propulsion must remain inactive during the attached delivery and release")
    resources = candidate.evaluate(payload_schedule)
    if not resources["resource_schedule_passed"]:
        raise ValueError("payload delivery resource schedule failed")
    elapsed = sum(command["duration_s"] for command in config["commands"]) + config["release"]["duration_s"]
    if resources["accepted_elapsed_s"] != elapsed:
        raise ValueError("payload power schedule must cover the exact delivery duration")
    additional = number(config["payload_additional_dry_mass_kg"], "explicit additional payload dry mass")
    payload_mass = (
        candidate.base_dry
        + candidate.spec["module"]["dry_mass_kg"]
        + additional
        + payload_schedule["initial"]["main_propellant_kg"]
        + payload_schedule["initial"]["proximity_nitrogen_kg"]
    )
    stage = copy.deepcopy(config["stage"])
    required_fields(
        stage,
        (
            "dry_mass_kg",
            "initial_propellant_kg",
            "propellant_capacity_kg",
            "reserve_kg",
            "standard_gravity_m_s2",
            "available_engine_count",
            "active_engine_count",
            "engine_thrust_range_n",
            "specific_impulse_range_s",
            "single_firing_limit_s",
            "engine_total_impulse_n_s",
            "engine_total_on_time_s",
            "engine_firing_count_limit",
            "thrust_axis_body",
            "resource_history",
            "qualification",
        ),
        "stage resources",
    )
    if not isinstance(stage["qualification"], str) or not stage["qualification"].strip():
        raise ValueError("stage assumptions must be qualified")
    for key in (
        "dry_mass_kg",
        "standard_gravity_m_s2",
        "single_firing_limit_s",
        "engine_total_impulse_n_s",
        "engine_total_on_time_s",
        "engine_firing_count_limit",
    ):
        number(stage[key], key, positive=True)
    for key in ("initial_propellant_kg", "propellant_capacity_kg", "reserve_kg"):
        number(stage[key], key)
    for key in ("available_engine_count", "active_engine_count", "engine_firing_count_limit"):
        if type(stage[key]) is not int or stage[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    thrust_range = finite(stage["engine_thrust_range_n"], (2,), "engine thrust range")
    isp_range = finite(stage["specific_impulse_range_s"], (2,), "specific impulse range")
    if thrust_range[0] <= 0 or thrust_range[0] > thrust_range[1] or isp_range[0] <= 0 or isp_range[0] > isp_range[1]:
        raise ValueError("stage engine ranges must be positive and ordered")
    history = stage["resource_history"]
    required_fields(
        history,
        (
            "engine_on_time_s",
            "engine_impulse_n_s",
            "engine_firings",
            "propellant_used_kg",
            "initial_inventory_mass_kg",
            "remaining_mass_kg",
            "active_engine_count",
        ),
        "source stage history",
    )
    for key, value in history.items():
        number(value, key)
    if (
        type(history["engine_firings"]) is not int
        or type(history["active_engine_count"]) is not int
        or history["active_engine_count"] != stage["active_engine_count"]
    ):
        raise ValueError("parking history requires the same declared engine bank and integer firing count")
    mass_tolerance = knob("OBS_ROMAN_BURN_MASS_TOL_KG", 1e-6)
    if (
        abs(history["remaining_mass_kg"] - stage["dry_mass_kg"] - stage["initial_propellant_kg"]) > mass_tolerance
        or abs(history["initial_inventory_mass_kg"] - history["propellant_used_kg"] - history["remaining_mass_kg"]) > mass_tolerance
    ):
        raise ValueError("parking stage history differs from supplied dry mass and remaining propellant")
    if history["initial_inventory_mass_kg"] > stage["dry_mass_kg"] + stage["propellant_capacity_kg"] + mass_tolerance:
        raise ValueError("initial stage history exceeds the sourced tank capacity")
    impulse = history["engine_impulse_n_s"] * stage["active_engine_count"]
    flow_equivalent = impulse / (isp_range * stage["standard_gravity_m_s2"])
    if not flow_equivalent[1] - mass_tolerance <= history["propellant_used_kg"] <= flow_equivalent[0] + mass_tolerance:
        raise ValueError("parking propellant use and engine impulse are incompatible with sourced Isp")
    impulse_tolerance = mass_tolerance * isp_range[1] * stage["standard_gravity_m_s2"]
    if (
        not thrust_range[0] * history["engine_on_time_s"] - impulse_tolerance
        <= history["engine_impulse_n_s"]
        <= thrust_range[1] * history["engine_on_time_s"] + impulse_tolerance
    ):
        raise ValueError("parking engine impulse and on-time are incompatible with sourced thrust")
    if (history["engine_firings"] == 0) != (history["engine_on_time_s"] == 0):
        raise ValueError("parking firing count and on-time disagree")
    direction = np.asarray(state["body_to_inertial"]) @ finite(stage.pop("thrust_axis_body"), (3,), "body thrust axis")
    if abs(np.linalg.norm(direction) - 1) > knob("OBS_BURN_DIRECTION_TOL", 1e-12):
        raise ValueError("body thrust axis must be unit length")
    required_fields(config["optical_areas_m2"], ("assembly", "stage", "payload"), "explicit optical areas")
    for key, value in config["optical_areas_m2"].items():
        number(value, key + " optical area")
    if not isinstance(config["commands"], list) or not config["commands"]:
        raise ValueError("explicit vacuum burn/coast commands required")
    identity = {
        "configuration": reference(configuration),
        "inputs": config,
        "candidate": candidate.identity,
        "environment": environment.identity,
        "source_pins": sources,
        "release_numerics": release_numerics(),
        "burn_numerics": {name: value for name, value in os.environ.items() if name.startswith(("OBS_ROMAN_BURN_", "OBS_BURN_"))},
        "provider_rotation_tolerance": knob("OBS_PROVIDER_ROTATION_TOL", 1e-8),
        "provider_time_tolerance_s": knob("OBS_PROVIDER_TIME_TOL_S", 0.001),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    identity["input_pins"] = [
        identity["configuration"],
        *config["sources"],
        config["parking_packet"],
        config["payload_resources"],
        {"path": str(candidate.specification.resolve()), "sha256": candidate.identity["specification_sha256"]},
        {"path": str(candidate.engineering_path.resolve()), "sha256": candidate.identity["base_engineering_sha256"]},
        {"path": str(candidate.source_pdf_path), "sha256": candidate.identity["manufacturer_sha256"]},
        *environment.identity.get("inputs", []),
    ]
    identity = copy.deepcopy(identity)
    assert_input_pins(identity["input_pins"])
    branch = digest(identity)
    directory = output / branch
    directory.mkdir(exist_ok=True)
    atomic_json(directory / "identity.json", identity)
    completed = directory / "result.json"
    if completed.is_file():
        saved = json.loads(completed.read_text())
        if saved["status"] != "component_passed" or saved["identity"] != identity or any(sha256(row["path"]) != row["sha256"] for row in saved["artifacts"]):
            raise ValueError("retained delivery result changed or previously failed")
        print(f"vacuum delivery cache hit path={completed} age_s={time.time() - completed.stat().st_mtime:.3f}", flush=True)
        return saved
    cursor = start
    current = np.r_[state["position_m"], state["velocity_m_s"]]
    records = []
    vehicle = {
        **stage,
        "dry_mass_kg": stage["dry_mass_kg"] + payload_mass,
        "initial_mass_kg": stage["dry_mass_kg"] + payload_mass + stage["initial_propellant_kg"],
    }
    vehicle.pop("initial_propellant_kg")
    vehicle["resource_history"] = {
        **history,
        "initial_inventory_mass_kg": history["initial_inventory_mass_kg"] + payload_mass,
        "remaining_mass_kg": history["remaining_mass_kg"] + payload_mass,
    }
    try:
        for index, command in enumerate(config["commands"]):
            required_fields(command, ("duration_s", "thrust_n", "specific_impulse_s"), "vacuum command")
            model = SimpleNamespace(coefficient=config["optical_areas_m2"]["assembly"] / vehicle["initial_mass_kg"], acceleration=environment.acceleration)
            times, values, record = finite_burn(
                model,
                cursor,
                current,
                vehicle,
                {**command, "direction_eclipj2000": direction.tolist()},
                directory / f"arc_{index:04d}",
                {**environment.identity, "composite_cr_area_m2": config["optical_areas_m2"]["assembly"]},
            )
            assert_source_pins()
            records.append(record)
            cursor = float(times[-1])
            current = values[-1, :6].copy()
            vehicle["initial_mass_kg"] = float(values[-1, 6])
            vehicle["resource_history"] = record["resource_history"]
            atomic_json(
                directory / "checkpoint.json",
                {
                    "identity_sha256": branch,
                    "accepted_commands": index + 1,
                    "cursor_et": cursor,
                    "state": current.tolist(),
                    "vehicle": vehicle,
                    "arcs": [reference(Path(row["path"]).with_name("result.json")) for row in records],
                },
            )
        stage_mass = vehicle["initial_mass_kg"] - payload_mass
        times, values, release = finite_release(
            environment,
            cursor,
            current,
            [stage_mass, payload_mass],
            [config["optical_areas_m2"]["stage"], config["optical_areas_m2"]["payload"]],
            config["release"],
            directory / "release",
        )
        assert_source_pins()
        assert_input_pins(identity["input_pins"])
        candidate.validate_source_snapshot()
        delivery_epoch = {"tdb_et_s": float(times[-1]), "utc": et_to_utc(float(times[-1])), "time_scale": "TDB", "reference_epoch": "J2000"}
        packet = {
            "schema": STATE_SCHEMA,
            "provider": {"id": "vacuum-delivery-offline", "version": "v1", "session": branch, "lease_id": "offline-receipt-" + branch},
            "sequence": 0,
            "branch": branch,
            "state_kind": "propagated",
            "epoch": delivery_epoch,
            "frame": FRAME.copy(),
            "units": UNITS.copy(),
            "bodies": {},
            "frame_kinematics": {},
            "provenance": {
                "configuration": reference(configuration),
                "parking": config["parking_packet"],
                "position_reference_points": {},
                "qualification": "vacuum component only; finite central release; ideal no-torque attitude; no ascent, atmospheric, mounting, guidance, thermal, EPS integration or mission acceptance",
            },
        }
        for index, name in enumerate((launch["upper_stage"], config["payload"])):
            packet["bodies"][name] = {
                "active": True,
                "position_m": values[-1, index, :3].tolist(),
                "velocity_m_s": values[-1, index, 3:].tolist(),
                "body_to_inertial": copy.deepcopy(state["body_to_inertial"]),
                "angular_velocity_inertial_rad_s": [0.0, 0.0, 0.0],
            }
            packet["provenance"]["position_reference_points"][name] = "center_of_mass"
        checked_packet(packet, utc_to_et)
        atomic_json(directory / "post_separation.json", packet)
        supplied = {**payload_schedule["initial"], **resources["last_accepted"]}
        stage_resources = {"dry_mass_kg": stage["dry_mass_kg"], "remaining_propellant_kg": stage_mass - stage["dry_mass_kg"]}
        validation = {
            "schema": "observatory-separation-validation-v1",
            "status": "passed",
            "qualification": "finite central-force component; momentum/work balance and alternate numerical method passed; same external-force model, not independent flight/separation qualification",
            "post_packet_sha256": sha256(directory / "post_separation.json"),
            "resources_sha256": digest(supplied),
            "launch_configuration_sha256": sha256(configuration),
            "upper_stage_resources_sha256": digest(stage_resources),
        }
        atomic_json(directory / "separation_validation.json", validation)
        atomic_json(directory / "payload_resources.json", resources)
        receipt = {
            "schema": "observatory-upper-stage-delivery-v1",
            "status": "passed",
            "qualification": packet["provenance"]["qualification"],
            "payload": config["payload"],
            "launch": {**launch, "configuration": reference(configuration)},
            "packet": reference(directory / "post_separation.json"),
            "resources": supplied,
            "candidate": {key: candidate.identity[key] for key in ("specification_sha256", "base_engineering_sha256", "manufacturer_sha256")},
            "upper_stage_resources": stage_resources,
            "separation_validation": reference(directory / "separation_validation.json"),
        }
        atomic_json(directory / "delivery_receipt.json", receipt)
        artifacts = [reference(p) for p in sorted(directory.rglob("*")) if p.is_file() and p.name not in ("result.json", "heartbeat.json", "checkpoint.json")]
        artifacts += [reference(Path(row["path"]).with_name("result.json")) for row in records] + [reference(directory / "release/result.json")]
        stage_history = {
            **vehicle["resource_history"],
            "initial_inventory_mass_kg": vehicle["resource_history"]["initial_inventory_mass_kg"] - payload_mass,
            "remaining_mass_kg": vehicle["resource_history"]["remaining_mass_kg"] - payload_mass,
        }
        result = {
            "status": "component_passed",
            "identity": identity,
            "branch": branch,
            "delivery_receipt": reference(directory / "delivery_receipt.json"),
            "arc_receipts": [reference(Path(row["path"]).with_name("result.json")) for row in records],
            "release": release,
            "final_stage_resources": stage_resources,
            "stage_resource_history": stage_history,
            "payload_mass_kg": payload_mass,
            "payload_resources": supplied,
            "artifacts": artifacts,
            "launch_implementation_accepted": False,
            "integration_accepted": False,
            "mission_feasible": None,
            "qualification": receipt["qualification"],
            "created_utc": utc(),
        }
        atomic_json(completed, result)
        print(f"vacuum delivery component complete receipt={directory / 'delivery_receipt.json'} launch_accepted=False", flush=True)
        return result
    except Exception as exc:
        atomic_json(
            directory / "failure.json",
            {
                "identity": identity,
                "error": f"{type(exc).__name__}: {exc}",
                "cursor_et": cursor,
                "accepted_arcs": len(records),
                "launch_implementation_accepted": False,
                "created_utc": utc(),
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("configuration", "specification", "engineering", "source-pdf", "attempt", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--minimum-altitude-m", type=float, required=True, help="Explicit vacuum-domain clearance above the conservative Earth bounding sphere")
    args = parser.parse_args()
    from .ephemeris import Reference

    ephemeris = Reference(args.attempt, json.loads((args.attempt / "outputs/config.json").read_text()))
    candidate = TransferCandidate(args.specification, args.engineering, args.source_pdf)
    environment = DeliveryEnvironment(ephemeris, args.attempt, args.minimum_altitude_m)
    propagate_delivery(args.configuration, candidate, environment, ephemeris.epoch, lambda et: ephemeris.clock(et)["utc"], args.output)


if __name__ == "__main__":
    main()
