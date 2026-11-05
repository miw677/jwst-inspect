"""Differentiate the defined reference frame without assigning it a solver owner."""

import numpy as np

from .common import knob
from .frames import frame_transform


def rotating_rate(relative_state, relative_acceleration):
    position, velocity = np.asarray(relative_state, dtype=float).reshape(2, 3)
    radius = float(np.linalg.norm(position))
    momentum = np.cross(position, velocity)
    norm = float(np.linalg.norm(momentum))
    if radius == 0 or norm == 0:
        raise ValueError("Sun-Earth rotating frame requires nonzero separation and angular momentum")
    x = position / radius
    z = momentum / norm
    return z * norm / radius**2 + x * radius * np.dot(relative_acceleration, z) / norm


def reference_accelerations(reference, et, step=None):
    step = knob("OBS_FRAME_DERIVATIVE_STEP_S", 30.0) if step is None else float(step)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("frame differentiation interval must be positive and finite")
    velocities = [reference.states(et + offset * step)[0][:, 3:] for offset in (-2, -1, 1, 2)]
    return (velocities[0] - 8 * velocities[1] + 8 * velocities[2] - velocities[3]) / (12 * step)


def snapshot_kinematics(physics, snapshot):
    reference = physics.ref
    et = snapshot["et"]
    state = snapshot["states"]
    if snapshot["mode"] == "reference" or snapshot["primary_model"] == "ephemeris":
        acceleration = reference_accelerations(reference, et)
        method = "five-point derivative of geometric primary reference velocities"
    else:
        acceleration = physics.acceleration(state[:, :3], snapshot["active"], et)
        method = "owning Newtonian solver acceleration"
    earth, sun = reference.indices["Earth"], reference.indices["Sun"]
    relative = acceleration[earth] - acceleration[sun]
    return {
        "sun_earth_rotating": {
            "angular_velocity_inertial_rad_s": rotating_rate(state[earth] - state[sun], relative).tolist(),
            "relative_acceleration_m_s2": relative.tolist(),
            "acceleration_source": method,
            "derivative_step_s": knob("OBS_FRAME_DERIVATIVE_STEP_S", 30.0) if method.startswith("five-point") else None,
            "convention": "basis X along Sun to Earth, Z along relative angular momentum; include orbital-plane precession",
        }
    }


def relative_state(frame, states, indices, selected, angular_velocity=None):
    origin, basis = frame_transform(frame, states, indices)
    position = states[selected, :3] - origin
    velocity = states[selected, 3:].copy()
    body = {"heliocentric": "Sun", "earth": "Earth", "moon": "Moon", "sun_earth_rotating": "Earth"}.get(frame)
    if body:
        velocity -= states[indices[body], 3:]
    if frame == "sun_earth_rotating":
        if angular_velocity is None:
            raise ValueError("rotating-frame velocity requires the snapshot angular rate")
        velocity -= np.cross(angular_velocity, position)
    return np.r_[position @ basis, velocity @ basis]
