"""Audit explicit schedules against a separately sourced, unmounted transfer candidate."""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import uuid
from itertools import product
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def number(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def required_fields(record, fields, name):
    if not isinstance(record, dict) or set(record) != set(fields):
        raise ValueError(f"{name} requires exactly these fields: {fields}")


def retained_json(reference):
    required_fields(reference, ("path", "sha256"), "retained JSON reference")
    path = Path(reference["path"])
    if not path.is_absolute() or sha256(path) != reference["sha256"]:
        raise ValueError(f"retained delivery source identity differs: {path}")
    value = json.loads(path.read_text())
    digest(value)
    return value


def checked_packet(packet, utc_to_et):
    from .state_provider import StateBoundary

    provider = packet["provider"]
    required_fields(provider, ("id", "version", "session", "lease_id"), "recorded provider identity")
    if not isinstance(provider["lease_id"], str) or not provider["lease_id"]:
        raise ValueError("recorded provider lease identity is required")
    boundary = StateBoundary(tuple(packet["bodies"]), utc_to_et)
    lease = boundary.claim(provider["id"], provider["version"], provider["session"], tuple(packet["bodies"]))
    local = copy.deepcopy(packet)
    local["provider"] = lease.identity()
    try:
        boundary.publish(lease, local)
    finally:
        boundary.release(lease)
    if packet["state_kind"] != "propagated":
        raise ValueError("launch delivery requires propagated states; reference or recorded replay is not an ascent solution")


def segment_box_entry(origin, direction, length, box):
    """Return the first intersection with a closed conservative box along a finite ray."""
    lower, upper = 0.0, float(length)
    for axis in range(3):
        if direction[axis] == 0:
            if not box[0, axis] <= origin[axis] <= box[1, axis]:
                return None
        else:
            a, b = sorted((box[:, axis] - origin[axis]) / direction[axis])
            lower = max(lower, a)
            upper = min(upper, b)
            if upper < lower:
                return None
    return float(lower)


class PreparedMount:
    """Retain one immutable fixed-nitrogen mass model for a qualified main-engine arc."""

    def __init__(self, candidate, request, nitrogen):
        from .veritas_asset import box_inertia

        candidate.validate_source_snapshot()
        number(nitrogen, "carried nitrogen")
        prepared = copy.deepcopy(request)
        prepared["resource_states"] = [{"label": "fixed_mass_without_indium", "main_propellant_kg": 0.0, "proximity_nitrogen_kg": nitrogen}]
        self.audit = candidate.audit_mount(prepared)
        if not self.audit["geometry_screen_passed"]:
            raise ValueError("prepared transfer mount did not pass its conservative geometry screen")
        self.candidate = candidate
        self.request = copy.deepcopy(request)
        self.nitrogen = nitrogen
        fixed = self.audit["resource_states"][0]["mass_properties"]
        rotation = np.asarray(request["module_to_body_rotation"], float)
        self.fixed_mass = fixed["mass_kg"]
        self.fixed_center = np.asarray(fixed["center_of_mass_body_m"])
        self.fixed_inertia = np.asarray(fixed["inertia_com_body_kg_m2"])
        self.tank_center = np.asarray(request["module_center_body_m"], float)
        self.unit_inertia = rotation @ box_inertia(1.0, candidate.spec["module"]["outside_dimensions_m"]) @ rotation.T
        self.exhaust_origin = np.asarray(self.audit["exhaust_origin_body_m"])
        self.thrust_axis = np.asarray(self.audit["thrust_axis_body"])
        self.capacity = candidate.spec["module"]["initial_propellant_kg"]
        self.identity = {
            "candidate": candidate.identity,
            "request_sha256": digest(request),
            "prepared_audit_sha256": digest(self.audit),
            "nitrogen_kg": nitrogen,
        }
        self.snapshot = digest(self.effective())

    def effective(self):
        return {
            "fixed_mass": self.fixed_mass,
            "fixed_center": self.fixed_center.tolist(),
            "fixed_inertia": self.fixed_inertia.tolist(),
            "tank_center": self.tank_center.tolist(),
            "unit_inertia": self.unit_inertia.tolist(),
            "exhaust_origin": self.exhaust_origin.tolist(),
            "thrust_axis": self.thrust_axis.tolist(),
            "capacity": self.capacity,
            "nitrogen": self.nitrogen,
            "identity": self.identity,
        }

    def validate(self):
        self.candidate.validate_source_snapshot()
        if self.snapshot != digest(self.effective()) or digest(self.request) != self.identity["request_sha256"]:
            raise ValueError("prepared transfer mass model changed after construction")
        if any(sha256(row["path"]) != row["sha256"] for row in self.audit["geometry_inventory"]["sources"]):
            raise ValueError("prepared transfer geometry source changed")

    def at(self, fuel, fuel_rate=0.0):
        fuel = number(fuel, "remaining indium")
        if fuel > self.capacity or not math.isfinite(fuel_rate) or fuel_rate > 0:
            raise ValueError("unsupported transfer tank state or mass flow")
        fixed = self.fixed_mass
        mass = fixed + fuel
        delta = self.tank_center - self.fixed_center
        parallel = np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta)
        center = self.fixed_center + fuel / mass * delta
        dc_df = fixed / mass**2 * delta
        tensor = self.fixed_inertia + fuel * self.unit_inertia + fixed * fuel / mass * parallel
        derivative = self.unit_inertia + (fixed / mass) ** 2 * parallel
        return {
            "mass_kg": mass,
            "center_m": center,
            "center_rate_m_s": dc_df * fuel_rate,
            "center_acceleration_m_s2": -2 * fixed / mass**3 * delta * fuel_rate**2,
            "inertia_kg_m2": tensor,
            "inertia_rate_kg_m2_s": derivative * fuel_rate,
        }


class PreparedVariableMount(PreparedMount):
    """Carry both uniform fixed-center tanks without changing the fixed-nitrogen API."""

    def __init__(self, candidate, request):
        from .veritas_asset import box_inertia

        super().__init__(candidate, request, 0.0)
        gas = candidate.engineering["propulsion"]
        self.tank_centers = np.array([self.tank_center, gas["propellant_center_m"]])
        self.unit_tensors = np.array([self.unit_inertia, box_inertia(1.0, gas["propellant_dimensions_m"])])
        self.capacities = np.array([self.capacity, candidate.nitrogen])
        self.variable_snapshot = digest(self.variable_effective())

    def variable_effective(self):
        return {"tank_centers": self.tank_centers.tolist(), "unit_tensors": self.unit_tensors.tolist(), "capacities": self.capacities.tolist()}

    def validate(self):
        super().validate()
        if self.variable_snapshot != digest(self.variable_effective()):
            raise ValueError("variable-tank mount changed after construction")

    def at_resources(self, masses, rates=None, accelerations=None):
        masses = np.asarray(masses, float)
        rates = np.zeros(2) if rates is None else np.asarray(rates, float)
        accelerations = np.zeros(2) if accelerations is None else np.asarray(accelerations, float)
        if (
            any(v.shape != (2,) or not np.isfinite(v).all() for v in (masses, rates, accelerations))
            or np.any(masses < 0)
            or np.any(masses > self.capacities)
            or np.any(rates > 0)
        ):
            raise ValueError("unsupported variable-tank state")

        def parallel(v):
            return np.dot(v, v) * np.eye(3) - np.outer(v, v)

        total = self.fixed_mass + masses.sum()
        flow = rates.sum()
        center = (self.fixed_mass * self.fixed_center + masses @ self.tank_centers) / total
        center_rate = (rates @ self.tank_centers - flow * center) / total
        center_acceleration = (accelerations @ self.tank_centers - accelerations.sum() * center - 2 * flow * center_rate) / total
        tensors = self.unit_tensors + np.array([parallel(c) for c in self.tank_centers])
        origin_tensor = self.fixed_inertia + self.fixed_mass * parallel(self.fixed_center) + np.einsum("i,ijk->jk", masses, tensors)
        origin_rate = np.einsum("i,ijk->jk", rates, tensors)
        parallel_rate = 2 * np.dot(center, center_rate) * np.eye(3) - np.outer(center, center_rate) - np.outer(center_rate, center)
        return {
            "mass_kg": total,
            "center_m": center,
            "center_rate_m_s": center_rate,
            "center_acceleration_m_s2": center_acceleration,
            "inertia_kg_m2": origin_tensor - total * parallel(center),
            "inertia_rate_kg_m2_s": origin_rate - flow * parallel(center) - total * parallel_rate,
            "origin_inertia_kg_m2": origin_tensor,
            "origin_inertia_rate_kg_m2_s": origin_rate,
        }


class TransferCandidate:
    """Keep resource screening separate from vehicle acceptance and physical propagation."""

    def __init__(self, specification, engineering, source_pdf):
        self.specification = Path(specification).resolve()
        self.engineering_path = Path(engineering).resolve()
        self.source_pdf_path = Path(source_pdf).resolve()
        self.spec = json.loads(self.specification.read_text())
        self.engineering = json.loads(self.engineering_path.read_text())
        if self.spec["schema"] != "observatory-veritas-transfer-candidate-v1":
            raise ValueError("unsupported transfer specification")
        if sha256(source_pdf) != self.spec["source"]["sha256"]:
            raise ValueError("manufacturer PDF identity mismatch")
        if sha256(engineering) != self.spec["base_engineering_sha256"]:
            raise ValueError("proximity engineering identity mismatch")
        if any(value is not False for value in self.spec["integration_gates"].values()):
            raise ValueError("candidate screening cannot accept integration gates")
        self.identity = {
            "specification_sha256": sha256(specification),
            "base_engineering_sha256": sha256(engineering),
            "manufacturer_sha256": sha256(source_pdf),
            "implementation_sha256": sha256(__file__),
            "python": platform.python_version(),
        }
        module = self.spec["module"]
        nominal = self.spec["nominal"]
        electrical = self.spec["electrical"]
        for section in (nominal, electrical):
            for key, value in section.items():
                if isinstance(value, (int, float)):
                    number(value, key, positive=True)
        for key in ("dry_mass_kg", "initial_propellant_kg", "wet_mass_kg", "nominal_packaged_volume_m3"):
            number(module[key], key, positive=True)
        if module["dry_mass_kg"] + module["initial_propellant_kg"] != module["wet_mass_kg"]:
            raise ValueError("module mass accounting is inconsistent")
        number(self.spec["standard_gravity_m_s2"], "standard gravity", positive=True)
        self.base_dry = number(self.engineering["dry"]["mass_kg"], "base dry mass", positive=True)
        self.nitrogen = number(self.engineering["propulsion"]["initial_propellant_kg"], "base nitrogen mass")

    def validate_source_snapshot(self):
        """Reject changed retained bytes or effective model values before an audit or cache lookup."""
        for path, key in (
            (self.specification, "specification_sha256"),
            (self.engineering_path, "base_engineering_sha256"),
            (self.source_pdf_path, "manufacturer_sha256"),
            (Path(__file__), "implementation_sha256"),
        ):
            if sha256(path) != self.identity[key]:
                raise ValueError(f"candidate source changed after construction: {path}")
        if digest(self.spec) != digest(json.loads(self.specification.read_text())) or digest(self.engineering) != digest(
            json.loads(self.engineering_path.read_text())
        ):
            raise ValueError("candidate parsed source changed after construction")
        if self.base_dry != number(self.engineering["dry"]["mass_kg"], "base dry mass", positive=True) or self.nitrogen != number(
            self.engineering["propulsion"]["initial_propellant_kg"], "base nitrogen mass"
        ):
            raise ValueError("candidate derived mass changed after construction")

    def geometry_inventory(self, adapter_manifest):
        """Read source-bound static component bounds without changing the vehicle."""
        from .veritas_asset import vehicle_geometry_inventory

        self.validate_source_snapshot()
        result = vehicle_geometry_inventory(adapter_manifest, self.identity["base_engineering_sha256"])
        self.validate_source_snapshot()
        return result

    def prepare_mount(self, request, nitrogen):
        return PreparedMount(self, request, nitrogen)

    def audit_mount(self, request):
        """Screen a qualified external package and mass surrogate without accepting integration."""
        from . import veritas_asset

        self.validate_source_snapshot()
        helper_hash = sha256(veritas_asset.__file__)
        required_fields(
            request,
            (
                "schema",
                "qualification",
                "adapter_manifest",
                "module_center_body_m",
                "module_to_body_rotation",
                "exhaust_axis_module",
                "exhaust_origin_module_m",
                "axis_basis",
                "mass_distribution_basis",
                "additional_dry_components",
                "resource_states",
                "minimum_geometry_clearance_m",
                "exhaust_test_length_m",
            ),
            "mount request",
        )
        if request["schema"] != "observatory-transfer-mount-request-v1":
            raise ValueError("unsupported mount request")
        for field in ("qualification", "axis_basis", "mass_distribution_basis"):
            if not isinstance(request[field], str) or not request[field].strip():
                raise ValueError(f"explicit mount assumption required: {field}")
        retained_json(request["adapter_manifest"])
        inventory = self.geometry_inventory(request["adapter_manifest"]["path"])
        tolerance = knob("OBS_VERITAS_MOUNT_ROTATION_TOL", 1e-10)
        mass_tolerance = knob("OBS_VERITAS_MOUNT_MASS_ATOL_KG", 1e-10)
        if not np.isfinite([tolerance, mass_tolerance]).all() or min(tolerance, mass_tolerance) <= 0:
            raise ValueError("mount numerical tolerances must be positive and finite")

        def vector(value, shape, label):
            array = np.asarray(value, float)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"invalid mount {label}")
            return array

        center = vector(request["module_center_body_m"], (3,), "center")
        rotation = vector(request["module_to_body_rotation"], (3, 3), "rotation")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=tolerance, rtol=0) or abs(np.linalg.det(rotation) - 1) > tolerance:
            raise ValueError("mount rotation must be proper orthonormal")
        axis = vector(request["exhaust_axis_module"], (3,), "exhaust axis")
        origin = vector(request["exhaust_origin_module_m"], (3,), "exhaust origin")
        if abs(np.linalg.norm(axis) - 1) > tolerance:
            raise ValueError("exhaust axis must be a unit vector")
        sides = vector(self.spec["module"]["outside_dimensions_m"], (3,), "package dimensions")
        if np.any(sides <= 0):
            raise ValueError("package dimensions must be positive")
        half = sides / 2
        face = np.isclose(abs(origin), half, atol=tolerance, rtol=0)
        if np.any(abs(origin) > half + tolerance) or not np.any(face & (origin * axis > 0)):
            raise ValueError("exhaust origin and direction must leave a declared package face")
        clearance = number(request["minimum_geometry_clearance_m"], "geometry clearance", positive=True)
        length = number(request["exhaust_test_length_m"], "exhaust test length", positive=True)
        corners = np.asarray(list(product(*zip(-half, half, strict=False)))) @ rotation.T + center
        package_box = np.stack((corners.min(axis=0), corners.max(axis=0)))
        exhaust_origin = center + rotation @ origin
        exhaust_axis = rotation @ axis
        thrust_axis = -exhaust_axis
        geometry_rows = []
        for item in inventory["geometry"]:
            box = np.asarray(item["bounds_body_m"])
            gap = np.maximum(np.maximum(box[0] - package_box[1], package_box[0] - box[1]), 0.0)
            distance = float(np.linalg.norm(gap))
            entry = segment_box_entry(exhaust_origin, exhaust_axis, length, box)
            geometry_rows.append(
                {
                    "path": item["path"],
                    "package_clearance_lower_bound_m": distance,
                    "minimum_clearance_met": distance >= clearance,
                    "exhaust_axis_entry_m": entry,
                }
            )
        added = []
        names = set()
        if not isinstance(request["additional_dry_components"], list) or not request["additional_dry_components"]:
            raise ValueError("added mount, harness and EPS/thermal masses must be declared")
        for item in request["additional_dry_components"]:
            required_fields(item, ("name", "role", "mass_kg", "center_body_m", "dimensions_m", "basis"), "added dry component")
            if (
                not isinstance(item["name"], str)
                or not item["name"]
                or item["name"] in names
                or not isinstance(item["basis"], str)
                or not item["basis"].strip()
            ):
                raise ValueError("added mass names and assumption bases must be explicit")
            names.add(item["name"])
            mass = number(item["mass_kg"], "added mass", positive=True)
            location = vector(item["center_body_m"], (3,), "added mass center")
            dimensions = vector(item["dimensions_m"], (3,), "added mass dimensions")
            added.append(
                {
                    "name": item["name"],
                    "mass_kg": mass,
                    "center_m": location.tolist(),
                    "inertia_com_kg_m2": veritas_asset.box_inertia(mass, dimensions).tolist(),
                    "basis": item["basis"],
                    "role": item["role"],
                }
            )
        if not {"mount", "harness", "eps_thermal"}.issubset({item["role"] for item in request["additional_dry_components"]}):
            raise ValueError("mount, harness and EPS/thermal accommodation masses require separate explicit assumptions")
        module = self.spec["module"]
        module_dry = {
            "name": "transfer_module_dry",
            "mass_kg": module["dry_mass_kg"],
            "center_m": center.tolist(),
            "inertia_com_kg_m2": (rotation @ veritas_asset.box_inertia(module["dry_mass_kg"], sides) @ rotation.T).tolist(),
            "basis": request["mass_distribution_basis"],
        }
        states = []
        labels = set()
        if not isinstance(request["resource_states"], list) or not request["resource_states"]:
            raise ValueError("mount audit requires explicit propellant states")
        for state in request["resource_states"]:
            required_fields(state, ("label", "main_propellant_kg", "proximity_nitrogen_kg"), "mount resource state")
            if not isinstance(state["label"], str) or not state["label"] or state["label"] in labels:
                raise ValueError("mount resource labels must be unique")
            labels.add(state["label"])
            fuel = number(state["main_propellant_kg"], "main propellant")
            nitrogen = number(state["proximity_nitrogen_kg"], "proximity nitrogen")
            if fuel > module["initial_propellant_kg"] or nitrogen > self.nitrogen:
                raise ValueError("mount resources exceed unchanged source capacity")
            base = veritas_asset.mass_properties(self.engineering, nitrogen)
            components = copy.deepcopy(base["components"]) + [module_dry] + added
            if fuel:
                components.append(
                    {
                        "name": "transfer_indium_surrogate",
                        "mass_kg": fuel,
                        "center_m": center.tolist(),
                        "inertia_com_kg_m2": (rotation @ veritas_asset.box_inertia(fuel, sides) @ rotation.T).tolist(),
                        "basis": request["mass_distribution_basis"],
                    }
                )
            combined = veritas_asset.combine_mass(components)
            lever = exhaust_origin - np.asarray(combined["center_of_mass_body_m"])
            force = thrust_axis * self.spec["nominal"]["thrust_n"]
            torque = np.cross(lever, force)
            expected = self.base_dry + nitrogen + module["dry_mass_kg"] + fuel + sum(item["mass_kg"] for item in added)
            if not np.isclose(combined["mass_kg"], expected, atol=mass_tolerance, rtol=0):
                raise ValueError("mount mass accounting failed")
            states.append(
                {
                    "resources": state,
                    "mass_properties": combined,
                    "expected_mass_kg": expected,
                    "force_body_n": force.tolist(),
                    "torque_body_nm": torque.tolist(),
                    "uncontrolled_angular_acceleration_body_rad_s2": np.linalg.solve(np.asarray(combined["inertia_com_body_kg_m2"]), torque).tolist(),
                    "existing_proximity_wrench": veritas_asset.wrench_matrix(self.engineering, combined["center_of_mass_body_m"]).tolist(),
                }
            )
        passed = all(item["minimum_clearance_met"] and item["exhaust_axis_entry_m"] is None for item in geometry_rows)
        vehicle_box = np.asarray(inventory["bounds_body_m"])
        combined_box = np.stack((np.minimum(vehicle_box[0], package_box[0]), np.maximum(vehicle_box[1], package_box[1])))
        self.validate_source_snapshot()
        retained_json(request["adapter_manifest"])
        if sha256(veritas_asset.__file__) != helper_hash or any(sha256(item["path"]) != item["sha256"] for item in inventory["sources"]):
            raise ValueError("mount source changed during audit")
        return {
            "schema": "observatory-transfer-mount-audit-v1",
            "qualification": request["qualification"],
            "identity": {
                **self.identity,
                "request_sha256": digest(request),
                "geometry_helper_sha256": helper_hash,
                "numpy": np.__version__,
                "rotation_tolerance": tolerance,
                "mass_absolute_tolerance_kg": mass_tolerance,
            },
            "geometry_inventory": inventory,
            "geometry_screen_passed": passed,
            "geometry_checks": geometry_rows,
            "package_bounds_body_m": package_box.tolist(),
            "combined_envelope_body_m": combined_box.tolist(),
            "exhaust_origin_body_m": exhaust_origin.tolist(),
            "exhaust_axis_body": exhaust_axis.tolist(),
            "thrust_axis_body": thrust_axis.tolist(),
            "resource_states": states,
            "integration_gates": copy.deepcopy(self.spec["integration_gates"]),
            "integration_accepted": False,
            "mission_feasible": None,
            "limits": [
                "Conservative bounds separation; overlapping bounds are an unresolved collision candidate, not a proved mesh collision.",
                "A finite centerline ray is not plume-angle, contamination, thermal or articulation clearance.",
                "Uniform package dry/propellant tensors and added component cuboids are explicitly assumed mass surrogates, not manufacturer inertia or packaging measurements.",
                "Bolt patterns, structural load paths, additional-component packing, harness routing, thermal interfaces and attitude/power compatibility remain unqualified.",
            ],
        }

    def evaluate(self, schedule):
        self.validate_source_snapshot()
        required_fields(schedule, ("schema", "qualification", "power_system", "initial", "segments"), "schedule")
        if schedule["schema"] != "observatory-transfer-resource-schedule-v1" or not str(schedule["qualification"]).strip():
            raise ValueError("schedule requires schema and explicit qualification")
        power = schedule["power_system"]
        initial = schedule["initial"]
        required_fields(
            power,
            (
                "basis",
                "supply_voltage_v",
                "propulsion_bus_limit_w",
                "battery_capacity_wh",
                "battery_reserve_wh",
                "battery_discharge_limit_w",
                "battery_charge_limit_w",
                "charge_efficiency",
                "discharge_efficiency",
            ),
            "power system",
        )
        required_fields(initial, ("battery_wh", "main_propellant_kg", "proximity_nitrogen_kg", "lifetime_impulse_ns"), "initial state")
        if not isinstance(power["basis"], str) or not power["basis"].strip():
            raise ValueError("power system basis required")
        for key, value in power.items():
            if key != "basis":
                number(value, key)
        for key, value in initial.items():
            number(value, key)
        for key in ("charge_efficiency", "discharge_efficiency"):
            if not 0 < power[key] <= 1:
                raise ValueError("battery efficiencies must lie in (0,1]")
        if not 0 <= power["battery_reserve_wh"] <= initial["battery_wh"] <= power["battery_capacity_wh"]:
            raise ValueError("initial battery violates capacity/reserve")
        spec = self.spec
        nominal = spec["nominal"]
        electrical = spec["electrical"]
        module = spec["module"]
        if power["supply_voltage_v"] != electrical["supply_voltage_v"]:
            raise ValueError("supplied bus voltage differs from the candidate reference")
        if power["propulsion_bus_limit_w"] < electrical["accommodation_power_w"]:
            raise ValueError("bus cannot supply the manufacturer accommodation requirement")
        exhaust = nominal["specific_impulse_s"] * spec["standard_gravity_m_s2"]
        initial_impulse = initial["lifetime_impulse_ns"]
        fuel = initial["main_propellant_kg"]
        battery = initial["battery_wh"]
        if initial["proximity_nitrogen_kg"] > self.nitrogen:
            raise ValueError("initial nitrogen exceeds unchanged proximity capacity")
        if initial_impulse > nominal["lifetime_total_impulse_ns"] or fuel > module["initial_propellant_kg"]:
            raise ValueError("initial propulsion resource exceeds its source limit")
        implied_used = initial_impulse / exhaust
        if fuel > module["initial_propellant_kg"] - implied_used:
            raise ValueError("initial fuel is incompatible with consumed lifetime impulse")
        modes = {
            "nominal": (nominal["power_w"], nominal["thrust_n"]),
            "standby_upper": (electrical["hot_standby_upper_power_w"], 0.0),
            "off": (0.0, 0.0),
            "accommodation_test": (electrical["accommodation_power_w"], 0.0),
        }
        if not isinstance(schedule["segments"], list) or not schedule["segments"]:
            raise ValueError("nonempty explicit schedule required")
        elapsed = 0.0
        impulse = initial_impulse
        rows = []
        failures = []
        accommodation = 0.0
        accommodation_supported = False
        for index, segment in enumerate(schedule["segments"]):
            required_fields(segment, ("duration_s", "mode", "generation_w", "other_load_w", "basis"), "segment")
            duration = number(segment["duration_s"], "duration", positive=True)
            generation = number(segment["generation_w"], "generation")
            other = number(segment["other_load_w"], "other load")
            if segment["mode"] not in modes or not isinstance(segment["basis"], str) or not segment["basis"].strip():
                raise ValueError("known mode and segment provenance required")
            engine_power, thrust = modes[segment["mode"]]
            demand = engine_power + other
            deficit = max(0.0, demand - generation)
            surplus = max(0.0, generation - demand)
            discharge = deficit / power["discharge_efficiency"]
            charge = min(surplus, power["battery_charge_limit_w"], (power["battery_capacity_wh"] - battery) * 3600.0 / (duration * power["charge_efficiency"]))
            battery_after = battery + (charge * power["charge_efficiency"] - discharge) * duration / 3600.0
            available_charge_wh = min(surplus, power["battery_charge_limit_w"]) * power["charge_efficiency"] * duration / 3600.0
            if surplus > 0 and available_charge_wh >= power["battery_capacity_wh"] - battery:
                battery_after = power["battery_capacity_wh"]
            delta_impulse = thrust * duration
            consumed = delta_impulse / exhaust
            fuel_after = fuel - consumed
            reasons = []
            if engine_power > power["propulsion_bus_limit_w"]:
                reasons.append("propulsion_bus_power")
            if discharge > power["battery_discharge_limit_w"]:
                reasons.append("battery_discharge_power")
            if battery_after < power["battery_reserve_wh"]:
                reasons.append("battery_reserve")
            if fuel_after < 0:
                reasons.append("main_propellant")
            if impulse + delta_impulse > nominal["lifetime_total_impulse_ns"]:
                reasons.append("lifetime_total_impulse")
            mass_before = self.base_dry + initial["proximity_nitrogen_kg"] + module["dry_mass_kg"] + fuel
            row = {
                "index": index,
                "mode": segment["mode"],
                "start_s": elapsed,
                "duration_s": duration,
                "generation_w": generation,
                "other_load_w": other,
                "engine_power_w": engine_power,
                "thrust_n": thrust,
                "battery_before_wh": battery,
                "battery_after_wh": battery_after,
                "discharge_from_storage_w": discharge,
                "charge_input_w": charge,
                "curtailed_generation_w": max(0.0, surplus - charge),
                "main_propellant_before_kg": fuel,
                "main_propellant_after_kg": fuel_after,
                "fuel_consumed_kg": consumed,
                "impulse_ns": delta_impulse,
                "cumulative_impulse_ns": impulse + delta_impulse,
                "screened_mass_before_kg": mass_before,
                "screened_mass_after_kg": mass_before - consumed,
                "passed": not reasons,
                "failures": reasons,
                "basis": segment["basis"],
            }
            rows.append(row)
            if reasons:
                failures.append({"index": index, "reasons": reasons})
                break
            accommodation = accommodation + duration if segment["mode"] == "accommodation_test" else 0.0
            accommodation_supported |= accommodation >= electrical["accommodation_duration_s"]
            battery = battery_after
            fuel = fuel_after
            impulse += delta_impulse
            elapsed += duration
        return {
            "schema": "observatory-transfer-resource-result-v1",
            "created_utc": utc(),
            "identity": self.identity,
            "schedule_sha256": digest(schedule),
            "resource_schedule_passed": not failures,
            "electrical_accommodation_test_passed": accommodation_supported,
            "integration_accepted": False,
            "mission_feasible": None,
            "qualification": "conditional nominal-point bookkeeping only; no trajectory, mounting, thermal, EOL, thrust-pointing or flight acceptance; accommodation_test is an electrical test, not a startup model",
            "input_qualification": schedule["qualification"],
            "integration_gates": spec["integration_gates"],
            "screened_dry_mass_kg": self.base_dry + module["dry_mass_kg"],
            "unbudgeted_integration_mass": module["excluded_unknown_mass"],
            "unchanged_proximity_nitrogen_kg": initial["proximity_nitrogen_kg"],
            "accepted_elapsed_s": elapsed,
            "last_accepted": {"battery_wh": battery, "main_propellant_kg": fuel, "lifetime_impulse_ns": impulse},
            "failures": failures,
            "rows": rows,
        }

    def audit_delivery(self, binding, schedule, utc_to_et):
        """Check retained post-separation continuity without claiming an ascent solver or transferring ownership."""
        required_fields(binding, ("schema", "qualification", "delivery_receipt", "transfer_packet", "schedule_sha256"), "delivery binding")
        if binding["schema"] != "observatory-delivery-boundary-v1" or not isinstance(binding["qualification"], str) or not binding["qualification"].strip():
            raise ValueError("versioned and qualified delivery binding required")
        if binding["schedule_sha256"] != digest(schedule):
            raise ValueError("delivery binding names a different transfer schedule")
        receipt = retained_json(binding["delivery_receipt"])
        initial = retained_json(binding["transfer_packet"])
        required_fields(
            receipt,
            ("schema", "status", "qualification", "payload", "launch", "packet", "resources", "candidate", "upper_stage_resources", "separation_validation"),
            "delivery receipt",
        )
        if (
            receipt["schema"] != "observatory-upper-stage-delivery-v1"
            or receipt["status"] != "passed"
            or not isinstance(receipt["qualification"], str)
            or not receipt["qualification"].strip()
        ):
            raise ValueError("delivery requires a passed qualified producer receipt")
        expected = {key: self.identity[key] for key in ("specification_sha256", "base_engineering_sha256", "manufacturer_sha256")}
        if receipt["candidate"] != expected:
            raise ValueError("delivered payload candidate differs from the pinned transfer and proximity engineering")
        launch = receipt["launch"]
        required_fields(launch, ("vehicle", "upper_stage", "epoch", "configuration"), "launch source")
        if any(not isinstance(launch[key], str) or not launch[key].strip() for key in ("vehicle", "upper_stage")):
            raise ValueError("launch vehicle and upper-stage identities cannot be inferred")
        configuration = retained_json(launch["configuration"])
        if (
            configuration.get("launch") != {key: launch[key] for key in ("vehicle", "upper_stage", "epoch")}
            or configuration.get("payload") != receipt["payload"]
        ):
            raise ValueError("launch source does not bind this vehicle, epoch and payload")
        epoch = launch["epoch"]
        required_fields(epoch, ("tdb_et_s", "utc", "time_scale", "reference_epoch"), "launch epoch")
        launch_et = epoch["tdb_et_s"]
        if (
            isinstance(launch_et, bool)
            or not isinstance(launch_et, (int, float))
            or not math.isfinite(launch_et)
            or epoch["time_scale"] != "TDB"
            or epoch["reference_epoch"] != "J2000"
        ):
            raise ValueError("launch epoch requires finite TDB seconds past J2000")
        from .common import knob

        converted = float(utc_to_et(epoch["utc"]))
        tolerance = knob("OBS_PROVIDER_TIME_TOL_S", 0.001)
        if not math.isfinite(converted) or not math.isfinite(tolerance) or tolerance < 0 or abs(converted - launch_et) > tolerance:
            raise ValueError("launch UTC and TDB disagree")
        delivered = retained_json(receipt["packet"])
        checked_packet(delivered, utc_to_et)
        checked_packet(initial, utc_to_et)
        payload = receipt["payload"]
        if not isinstance(payload, str) or not payload or payload not in delivered["bodies"] or payload not in initial["bodies"]:
            raise ValueError("payload identity is missing from the retained state packets")
        if not delivered["bodies"][payload]["active"] or not initial["bodies"][payload]["active"]:
            raise ValueError("delivery cannot use an inactive payload")
        if any(packet["provenance"].get("position_reference_points", {}).get(payload) != "center_of_mass" for packet in (delivered, initial)):
            raise ValueError("delivery and transfer must explicitly identify the payload center of mass as their state reference point")
        if delivered["epoch"] != initial["epoch"] or delivered["epoch"]["tdb_et_s"] < launch_et:
            raise ValueError("delivery and transfer must preserve the exact post-launch epoch")
        if delivered["bodies"][payload] != initial["bodies"][payload]:
            raise ValueError("delivery-to-transfer payload position, velocity, attitude or angular rate changed")
        if receipt["resources"] != schedule["initial"]:
            raise ValueError("delivery-to-transfer propellant, battery or cumulative impulse changed")
        stage = receipt["upper_stage_resources"]
        required_fields(stage, ("dry_mass_kg", "remaining_propellant_kg"), "separate upper-stage resources")
        number(stage["dry_mass_kg"], "upper-stage dry mass", positive=True)
        number(stage["remaining_propellant_kg"], "upper-stage remaining propellant")
        validation = retained_json(receipt["separation_validation"])
        required_fields(
            validation,
            ("schema", "status", "qualification", "post_packet_sha256", "resources_sha256", "launch_configuration_sha256", "upper_stage_resources_sha256"),
            "separation validation",
        )
        if (
            validation["schema"] != "observatory-separation-validation-v1"
            or validation["status"] != "passed"
            or not isinstance(validation["qualification"], str)
            or not validation["qualification"].strip()
        ):
            raise ValueError("a passed and qualified separation validation is required; no unmodeled release impulse is accepted")
        required = {
            "post_packet_sha256": receipt["packet"]["sha256"],
            "resources_sha256": digest(receipt["resources"]),
            "launch_configuration_sha256": launch["configuration"]["sha256"],
            "upper_stage_resources_sha256": digest(stage),
        }
        if any(validation[key] != value for key, value in required.items()):
            raise ValueError("separation validation does not bind the exact delivered state, resources and launch source")
        result = self.evaluate(schedule)
        result["delivery_boundary"] = {
            "schema": "observatory-delivery-boundary-result-v1",
            "continuity_passed": True,
            "binding_sha256": digest(binding),
            "binding": copy.deepcopy(binding),
            "payload": payload,
            "epoch": copy.deepcopy(delivered["epoch"]),
            "state_contract": delivered["schema"],
            "delivered_provider": copy.deepcopy(delivered["provider"]),
            "transfer_provider": copy.deepcopy(initial["provider"]),
            "delivered_branch": delivered["branch"],
            "transfer_branch": initial["branch"],
            "upper_stage_resources_excluded": copy.deepcopy(stage),
            "initial_payload_resources": copy.deepcopy(receipt["resources"]),
            "sources": [
                copy.deepcopy(item)
                for item in (
                    binding["delivery_receipt"],
                    binding["transfer_packet"],
                    receipt["packet"],
                    launch["configuration"],
                    receipt["separation_validation"],
                )
            ],
            "qualification": "offline source-bound endpoint and resource continuity only; producer assertions are retained, not independent ascent/separation validation; no live ownership transfer, accepted launch implementation or mission feasibility",
            "launch_implementation_accepted": False,
            "integration_accepted": False,
            "mission_feasible": None,
        }
        result["delivery_boundary"]["validator_identity"] = {
            "implementations": {
                name: sha256(Path(__file__).parent / name) for name in ("veritas_transfer.py", "state_provider.py", "frames.py", "kinematics.py", "common.py")
            },
            "time_tolerance_s": tolerance,
            "rotation_tolerance": knob("OBS_PROVIDER_ROTATION_TOL", 1e-8),
            "time_converter": "supplied callable; CLI records Reference implementation and retained kernel/configuration hashes",
        }
        return result

    def plan_charge_coast(self, request):
        """Build a conditional nominal-thrust/hot-standby schedule for an explicitly supplied impulse."""
        from .common import knob

        self.validate_source_snapshot()
        required_fields(
            request, ("schema", "qualification", "power_system", "initial", "requested_impulse_ns", "environment", "policy"), "charge/coast request"
        )
        if request["schema"] != "observatory-charge-coast-request-v1" or not isinstance(request["qualification"], str) or not request["qualification"].strip():
            raise ValueError("charge/coast request requires explicit qualification")
        environment = request["environment"]
        policy = request["policy"]
        power = request["power_system"]
        initial = request["initial"]
        required_fields(
            environment, ("nominal_generation_w", "standby_generation_w", "nominal_other_load_w", "standby_other_load_w", "basis"), "charge/coast environment"
        )
        required_fields(policy, ("maximum_firing_duration_s", "battery_floor_wh", "recharge_target_wh", "basis"), "charge/coast policy")
        for record in (environment, policy):
            if not isinstance(record["basis"], str) or not record["basis"].strip():
                raise ValueError("charge/coast assumptions must have a basis")
            for key, value in record.items():
                if key != "basis":
                    number(value, key)
        maximum = number(policy["maximum_firing_duration_s"], "maximum firing duration", positive=True)
        requested = number(request["requested_impulse_ns"], "requested impulse", positive=True)
        nominal = self.spec["nominal"]
        thrust = nominal["thrust_n"]
        schedule = {
            "schema": "observatory-transfer-resource-schedule-v1",
            "qualification": request["qualification"] + "; synthesized conditional nominal/hot-standby resource plan, not flight or thermal qualification",
            "power_system": copy.deepcopy(power),
            "initial": copy.deepcopy(initial),
            "segments": [],
        }

        def segment(mode, duration):
            phase = "nominal" if mode == "nominal" else "standby"
            return {
                "mode": mode,
                "duration_s": duration,
                "generation_w": environment[phase + "_generation_w"],
                "other_load_w": environment[phase + "_other_load_w"],
                "basis": environment["basis"] + "; " + policy["basis"],
            }

        baseline = self.evaluate({**schedule, "segments": [segment("nominal", requested / thrust)]})
        floor = policy["battery_floor_wh"]
        target = policy["recharge_target_wh"]
        battery = initial["battery_wh"]
        if not power["battery_reserve_wh"] <= floor < target <= power["battery_capacity_wh"] or not floor <= battery <= target:
            raise ValueError("charge/coast battery bounds conflict with the supplied storage inventory")
        discharge = max(0.0, nominal["power_w"] + environment["nominal_other_load_w"] - environment["nominal_generation_w"]) / power["discharge_efficiency"]
        recharge = (
            min(
                max(0.0, environment["standby_generation_w"] - environment["standby_other_load_w"] - self.spec["electrical"]["hot_standby_upper_power_w"]),
                power["battery_charge_limit_w"],
            )
            * power["charge_efficiency"]
        )
        fuel_ceiling = initial["main_propellant_kg"] * nominal["specific_impulse_s"] * self.spec["standard_gravity_m_s2"]
        life_ceiling = nominal["lifetime_total_impulse_ns"] - initial["lifetime_impulse_ns"]
        tolerance = number(knob("OBS_TRANSFER_PLAN_IMPULSE_TOL_NS", 1e-9), "impulse comparison tolerance", positive=True)
        report = {
            "schema": "observatory-charge-coast-result-v1",
            "identity": copy.deepcopy(self.identity),
            "request": copy.deepcopy(request),
            "request_sha256": digest(request),
            "continuous_comparison": baseline,
            "nominal_storage_discharge_w": discharge,
            "standby_storage_charge_w": recharge,
            "resource_schedule_passed": False,
            "integration_accepted": False,
            "integration_gates": copy.deepcopy(self.spec["integration_gates"]),
            "mission_feasible": None,
            "qualification": "conditional energy/fuel bookkeeping only; fixed supplied illumination/load phases; thermal cycling, restarts, calendar life, attitude, bus hardware and trajectory remain unvalidated",
            "impulse_tolerance_ns": tolerance,
        }
        reason = (
            "main_propellant_or_lifetime_impulse"
            if requested > min(fuel_ceiling, life_ceiling)
            else "battery_discharge_power"
            if discharge > power["battery_discharge_limit_w"]
            else "standby_cannot_recharge"
            if recharge <= 0 and (discharge > 0 or battery < target)
            else None
        )
        if reason:
            return {**report, "status": "failed", "reason": reason, "schedule": None}
        delivered = 0.0
        compensation = 0.0
        pulses = 0

        def charge_to_target():
            nonlocal battery
            if battery < target:
                duration = math.nextafter((target - battery) * 3600.0 / recharge, math.inf)
                schedule["segments"].append(segment("standby_upper", duration))
                battery = min(power["battery_capacity_wh"], battery + recharge * duration / 3600.0)

        charge_to_target()
        while delivered < requested:
            remaining = requested - delivered
            duration = min(remaining / thrust, maximum)
            if discharge > 0:
                duration = min(duration, math.nextafter((battery - floor) * 3600.0 / discharge, 0.0))
            if duration <= 0 or delivered + duration * thrust == delivered:
                return {**report, "status": "failed", "reason": "floating_point_schedule_cannot_advance", "schedule": schedule}
            schedule["segments"].append(segment("nominal", duration))
            pulses += 1
            surplus = max(0.0, environment["nominal_generation_w"] - environment["nominal_other_load_w"] - nominal["power_w"])
            battery = min(
                power["battery_capacity_wh"],
                battery + (min(surplus, power["battery_charge_limit_w"]) * power["charge_efficiency"] - discharge) * duration / 3600.0,
            )
            increment = duration * thrust - compensation
            updated = delivered + increment
            compensation = (updated - delivered) - increment
            delivered = updated
            charge_to_target()
            if 0 <= requested - delivered <= tolerance:
                break
        audited = self.evaluate(schedule)
        achieved = audited["last_accepted"]["lifetime_impulse_ns"] - initial["lifetime_impulse_ns"]
        checks = {
            "resources": audited["resource_schedule_passed"],
            "requested_impulse": abs(achieved - requested) <= tolerance,
            "battery_restored": audited["last_accepted"]["battery_wh"] >= target,
            "battery_floor": all(row["battery_after_wh"] >= floor for row in audited["rows"]),
            "burst_duration": all(row["duration_s"] <= maximum for row in schedule["segments"] if row["mode"] == "nominal"),
        }
        return {
            **report,
            "status": "passed" if all(checks.values()) else "failed",
            "checks": checks,
            "resource_schedule_passed": all(checks.values()),
            "schedule": schedule,
            "audit": audited,
            "nominal_firings": pulses,
            "achieved_impulse_ns": achieved,
            "nominal_duration_s": delivered / thrust,
            "elapsed_s": sum(row["duration_s"] for row in schedule["segments"]),
            "duty_fraction": (delivered / thrust) / sum(row["duration_s"] for row in schedule["segments"]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("specification", "engineering", "source-pdf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--schedule", type=Path)
    choice.add_argument("--charge-coast-request", type=Path, help="Explicit impulse and electrical assumptions for a conditional nominal/hot-standby plan")
    choice.add_argument("--inventory-adapter", type=Path, help="Retained vehicle adapter manifest for source geometry inventory")
    choice.add_argument("--mount-request", type=Path, help="Qualified external module and added mass assumptions for an offline accommodation screen")
    parser.add_argument(
        "--delivery-binding", type=Path, help="Optional source-bound upper-stage/transfer continuity audit using the existing state-provider packets"
    )
    parser.add_argument("--attempt", type=Path, help="Private retained reference inputs for the pinned UTC/TDB converter; required with --delivery-binding")
    args = parser.parse_args()
    schedule = json.loads(args.schedule.read_text()) if args.schedule else None
    if bool(args.delivery_binding) != bool(args.attempt):
        parser.error("--delivery-binding and --attempt must be supplied together")
    if args.delivery_binding and (args.mount_request or args.inventory_adapter):
        parser.error("geometry assessment does not accept a delivery boundary")
    candidate = TransferCandidate(args.specification, args.engineering, args.source_pdf)
    print(
        f"transfer candidate audit start input={args.schedule or args.charge_coast_request or args.inventory_adapter or args.mount_request} output={args.output} scope=unaccepted_candidate",
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        if args.inventory_adapter or args.mount_request:
            if args.inventory_adapter:
                result = candidate.geometry_inventory(args.inventory_adapter)
            else:
                request = json.loads(args.mount_request.read_text())
                atomic_json(args.output / "request.json", request)
                result = candidate.audit_mount(request)
            rows = result["geometry_checks"] if args.mount_request else result["geometry"]
            csv_path = args.output / "geometry.csv"
            temporary = csv_path.with_suffix(".tmp")
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()} for row in rows)
            os.replace(temporary, csv_path)
            result["geometry_csv"] = {"path": str(csv_path), "sha256": sha256(csv_path)}
            atomic_json(args.output / "specification.json", candidate.spec)
            atomic_json(args.output / "result.json", result)
            print(
                f"transfer geometry audit complete geometry_count={len(rows)} geometry_passed={result.get('geometry_screen_passed')} integration_accepted=False result={args.output / 'result.json'}",
                flush=True,
            )
            return 0 if result.get("geometry_screen_passed", True) else 1
        if args.charge_coast_request:
            request = json.loads(args.charge_coast_request.read_text())
            atomic_json(args.output / "request.json", request)
            planned = candidate.plan_charge_coast(request)
            atomic_json(args.output / "planning.json", planned)
            schedule = planned["schedule"]
            if not planned["resource_schedule_passed"]:
                atomic_json(args.output / "result.json", planned)
                print(f"transfer charge/coast planning failed result={args.output / 'result.json'}", flush=True)
                return 1
        if args.delivery_binding:
            from .ephemeris import Reference

            config = args.attempt / "outputs/config.json"
            reference = Reference(args.attempt, json.loads(config.read_text()))
            binding = json.loads(args.delivery_binding.read_text())
            result = candidate.audit_delivery(binding, schedule, reference.epoch)
            result["delivery_boundary"]["clock_sources"] = [{"path": str(path), "sha256": sha256(path)} for path in (config, *reference.kernel_paths)]
            result["delivery_boundary"]["clock_implementation_sha256"] = sha256(Path(__file__).parent / "ephemeris.py")
            atomic_json(args.output / "delivery_binding.json", binding)
        else:
            result = candidate.evaluate(schedule)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        atomic_json(
            args.output / "failure.json",
            {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "identity": candidate.identity,
                "schedule_sha256": digest(schedule),
                "delivery_binding_sha256": sha256(args.delivery_binding) if args.delivery_binding and args.delivery_binding.is_file() else None,
                "integration_accepted": False,
                "mission_feasible": None,
            },
        )
        raise
    atomic_json(args.output / "schedule.json", schedule)
    atomic_json(args.output / "specification.json", candidate.spec)
    if args.charge_coast_request:
        result["charge_coast_planning"] = {"path": str(args.output / "planning.json"), "sha256": sha256(args.output / "planning.json")}
    csv_path = args.output / "segments.csv"
    temporary = csv_path.with_name(csv_path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result["rows"][0].keys())
        writer.writeheader()
        for row in result["rows"]:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})
    os.replace(temporary, csv_path)
    result["artifacts"] = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in (csv_path, args.output / "schedule.json", args.output / "specification.json")
    }
    atomic_json(args.output / "result.json", result)
    print(
        f"transfer resource audit complete resource_passed={result['resource_schedule_passed']} accommodation_passed={result['electrical_accommodation_test_passed']} accepted_elapsed_s={result['accepted_elapsed_s']} integration_accepted=False result={args.output / 'result.json'}",
        flush=True,
    )
    return 0 if result["resource_schedule_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
