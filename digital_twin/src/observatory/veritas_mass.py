"""The VERITAS H rigid-body mass model: dry body plus uniform propellant stores, with no USD dependency so the solver process can import it."""

import numpy as np


def box_inertia(mass, dimensions):
    sides = np.asarray(dimensions, dtype=float)
    if sides.shape != (3,) or not np.isfinite(sides).all() or np.any(sides <= 0) or not np.isfinite(mass) or mass <= 0:
        raise ValueError("box mass and dimensions must be finite and positive")
    return np.diag(mass * (np.sum(sides * sides) - sides * sides) / 12)


def combine_mass(components):
    if not components or any(not np.isfinite(row["mass_kg"]) or row["mass_kg"] <= 0 for row in components):
        raise ValueError("component masses must be finite and positive")
    mass = sum(row["mass_kg"] for row in components)
    center = sum(row["mass_kg"] * np.asarray(row["center_m"]) for row in components) / mass
    tensor = np.zeros((3, 3))
    for row in components:
        d = np.asarray(row["center_m"]) - center
        tensor += np.asarray(row["inertia_com_kg_m2"]) + row["mass_kg"] * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    eigenvalues = np.linalg.eigvalsh(tensor)
    if not np.isfinite(tensor).all() or np.min(eigenvalues) <= 0 or np.max(eigenvalues) > sum(eigenvalues) / 2 + np.finfo(float).eps * np.max(eigenvalues):
        raise ValueError("combined inertia violates physical rigid-body bounds")
    return {
        "mass_kg": mass,
        "center_of_mass_body_m": center.tolist(),
        "inertia_com_body_kg_m2": tensor.tolist(),
        "principal_inertia_kg_m2": eigenvalues.tolist(),
        "components": components,
    }


def propellant_stores(engineering_record):
    """Every depletable store on the vehicle: name, initial mass, and the lumped tank geometry its mass occupies."""
    propulsion = engineering_record["propulsion"]
    stores = {
        "nitrogen_kg": {
            "initial_kg": float(propulsion["initial_propellant_kg"]),
            "center_m": propulsion["propellant_center_m"],
            "dimensions_m": propulsion["propellant_dimensions_m"],
            "consumer": "proximity cold-gas thrusters",
        }
    }
    transfer = engineering_record.get("transfer_propulsion")
    if transfer is not None:
        stores["hydrazine_kg"] = {
            "initial_kg": float(transfer["initial_propellant_kg"]),
            "center_m": transfer["tank"]["center_m"],
            "dimensions_m": transfer["tank"]["dimensions_m"],
            "consumer": "transfer engine",
        }
    return stores


def mass_ledger(engineering_record, stores):
    """Rigid-body mass, COM and inertia for the dry vehicle plus the remaining mass in every declared store; unlisted stores are refused, not assumed."""
    declared = propellant_stores(engineering_record)
    if set(stores) != set(declared):
        raise ValueError(f"mass ledger needs every declared store {sorted(declared)}, got {sorted(stores)}")
    components = list(engineering_record["dry"]["components"])
    for name, store in declared.items():
        remaining = float(stores[name])
        if not np.isfinite(remaining) or not 0 <= remaining <= store["initial_kg"]:
            raise ValueError(f"remaining {name} lies outside the declared initial budget")
        if remaining:
            components.append(
                {
                    "name": name,
                    "mass_kg": remaining,
                    "center_m": store["center_m"],
                    "inertia_com_kg_m2": box_inertia(remaining, store["dimensions_m"]).tolist(),
                    "basis": "assumed uniform tank contents",
                }
            )
    return combine_mass(components)


def rigid_body_from_dry(engineering_record, stores):
    """Closed-form mass, COM and inertia from the combined dry body plus one uniform box per store; equal to mass_ledger without re-summing every dry component."""
    declared = propellant_stores(engineering_record)
    if set(stores) != set(declared):
        raise ValueError(f"rigid body needs every declared store {sorted(declared)}, got {sorted(stores)}")
    dry = engineering_record["dry"]
    masses = [float(dry["mass_kg"])]
    centers = [np.asarray(dry["center_of_mass_body_m"], dtype=float)]
    tensor = np.asarray(dry["inertia_com_body_kg_m2"], dtype=float).copy()
    for name, store in declared.items():
        amount = float(stores[name])
        # the budget ceiling is enforced where a store is filled; the closed form only refuses unphysical masses so derivative probes can straddle the ceiling
        if not np.isfinite(amount) or amount < 0:
            raise ValueError(f"remaining {name} must be finite and nonnegative")
        sides = np.asarray(store["dimensions_m"], dtype=float)
        masses.append(amount)
        centers.append(np.asarray(store["center_m"], dtype=float))
        tensor += np.diag(amount * (sides @ sides - sides * sides) / 12)
    mass = float(sum(masses))
    center = sum(m * c for m, c in zip(masses, centers, strict=True)) / mass
    for amount, position in zip(masses, centers, strict=True):
        delta = position - center
        tensor += amount * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
    return {"mass_kg": mass, "center_of_mass_body_m": center.tolist(), "inertia_com_body_kg_m2": tensor.tolist()}


def mass_properties(engineering_record, remaining_propellant_kg, hydrazine_kg=None):
    """Mass properties with the cold-gas store at remaining_propellant_kg; the hydrazine store defaults to full when the record carries one."""
    stores = {"nitrogen_kg": float(remaining_propellant_kg)}
    declared = propellant_stores(engineering_record)
    if "hydrazine_kg" in declared:
        stores["hydrazine_kg"] = declared["hydrazine_kg"]["initial_kg"] if hydrazine_kg is None else float(hydrazine_kg)
    elif hydrazine_kg is not None:
        raise ValueError("this engineering record declares no transfer propellant store")
    return mass_ledger(engineering_record, stores)
