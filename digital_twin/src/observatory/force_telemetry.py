"""Account for modeled spacecraft acceleration without changing the owning solver."""

import numpy as np

from .common import knob
from .dynamics import shadow_fraction


def force_budget(physics, snapshot):
    reference = physics.ref
    state = snapshot["states"]
    active = snapshot["active"]
    et = snapshot["et"]
    constants = reference.config["physical_constants"]
    sun = reference.indices["Sun"]
    earth = reference.indices["Earth"]
    source_positions = reference.gravity_centers(et, state) if physics.primary_model == "ephemeris" else state[:, :3]
    mu = reference.mu if physics.primary_model == "ephemeris" else reference.body_mu
    actual = physics.acceleration(state[:, :3], active, et)
    rotation = reference.body_orientation("Earth", et)
    bodies = {}
    for name in reference.crafts:
        index = reference.indices[name]
        if not active[index]:
            continue
        position = state[index, :3]
        terms = {}
        sources = {}
        for source in np.flatnonzero((mu > 0) & active):
            displacement = source_positions[source] - position
            distance = float(np.linalg.norm(displacement))
            if distance == 0:
                raise ValueError("force inspection encountered coincident gravity centers")
            key = "gravity:" + reference.names[source]
            terms[key] = mu[source] * displacement / distance**3
            sources[key] = {
                "mu_m3_s2": float(mu[source]),
                "distance_to_force_center_m": distance,
                "source_center_m": source_positions[source].tolist(),
                "kind": "planetary system monopole at its barycenter"
                if physics.primary_model == "ephemeris"
                and reference.bodies[source].get("gravity_id", reference.bodies[source].get("spice_id")) != reference.bodies[source].get("spice_id")
                else "resolved body monopole",
            }
        pressure = None
        coefficient = None
        illumination = None
        occulters = {}
        if name in reference.config["srp"]:
            radial = position - state[sun, :3]
            distance = float(np.linalg.norm(radial))
            illumination = 1.0
            for body in ("Earth", "Moon"):
                value = shadow_fraction(
                    position, state[sun, :3], state[reference.indices[body], :3], reference.radii[sun, 0], max(reference.radii[reference.indices[body]])
                )
                occulters[body] = float(value)
                illumination = min(illumination, value)
            pressure = constants["solar_irradiance_w_m2"] / constants["speed_of_light_m_s"] * (constants["au_m"] / distance) ** 2
            coefficient = physics.mission.srp_coefficient(name, et, reference.config["srp"][name]["cr_area_over_mass_m2_kg"])
            terms["solar_radiation_pressure"] = illumination * pressure * coefficient * radial / distance
            terms["modeled_thrust"] = physics.mission.thrust_acceleration(name, et)
            terms["earth_nonspherical_gravity"] = rotation @ physics.earth_harmonics.acceleration(rotation.T @ (position - state[earth, :3]))
        total = np.sum(list(terms.values()), axis=0)
        residual = float(np.linalg.norm(total - actual[index]))
        allowed = knob("OBS_FORCE_BUDGET_ATOL_M_S2", 1e-14) + knob("OBS_FORCE_BUDGET_RTOL", 1e-12) * float(np.linalg.norm(actual[index]))
        if residual > allowed:
            raise RuntimeError(f"force accounting differs from the owning solver for {name}: residual_m_s2={residual} allowed_m_s2={allowed}")
        bodies[name] = {
            "components": {key: {"acceleration_m_s2": value.tolist(), "magnitude_m_s2": float(np.linalg.norm(value))} for key, value in terms.items()},
            "gravity_sources": sources,
            "total_acceleration_m_s2": actual[index].tolist(),
            "total_magnitude_m_s2": float(np.linalg.norm(actual[index])),
            "accounting_residual_m_s2": residual,
            "accounting_tolerance_m_s2": allowed,
            "incident_pressure_n_m2": float(pressure) if pressure is not None else None,
            "effective_cr_area_over_mass_m2_kg": float(coefficient) if coefficient is not None else None,
            "illuminated_solar_fraction": float(illumination) if illumination is not None else None,
            "individual_occulter_fractions": occulters,
        }
    return {
        "epoch": snapshot["clock"],
        "et": et,
        "branch": snapshot["branch"],
        "frame": "ECLIPJ2000; inertial acceleration components",
        "units": "m/s^2; radiation pressure N/m^2",
        "owner": "external orbital solver; these are not PhysX contact forces",
        "evaluation": "active force model at the authoritative snapshot"
        if snapshot["mode"] == "dynamics"
        else "force-model evaluation at a reference replay state; not the derivative of that replay",
        "bodies": bodies,
        "mission_events": snapshot["mission_events"],
        "limitations": [
            "force accounting validates decomposition, not long-term trajectory accuracy",
            "radiation pressure uses the configured effective area, mass and reflectivity model",
            "overlapping Earth and Moon solar occultations retain the solver minimum-fraction approximation",
            "unreconstructed maneuvers and attitude-dependent optical response remain incomplete",
        ],
    }
