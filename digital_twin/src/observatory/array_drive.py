"""Single-axis solar array drive of the inspector: the wing angle that faces the Sun within the drive's authority, and the array illumination that angle yields.

Used by the encounter solver for its power model and by the runtime for the wing pose, so both read the same geometry.
"""

from __future__ import annotations

import math

import numpy as np

# body frame of the vehicle: +Y optical front, +Z along the arms, +X across the arms; the wings hinge about +Z at the arm faces
DRIVE_AXIS_BODY = np.array([0.0, 0.0, 1.0])
REST_NORMAL_BODY = np.array([0.0, 1.0, 0.0])
REAR_ARRAY_NORMAL_BODY = np.array([0.0, -1.0, 0.0])
# the left arm stands at body -X and the right at +X; a closed wing is folded a quarter turn aft over its arm's outboard face
WING_OUT_SIGN = {"Left": -1.0, "Right": 1.0}
CLOSED_TURN_RAD = math.pi / 2
WING_MODES = ("track", "hold", "closed")


def closed_angle(wing):
    """Drive angle of a closed wing: aft is positive about +Z for the left wing and negative for the right."""
    return -WING_OUT_SIGN[wing] * CLOSED_TURN_RAD


def wing_travel(wing, limit_rad):
    """The drive travel of one wing: the Sun-tracking authority either way and the closed angle beyond it aft."""
    closed = closed_angle(wing)
    return min(-limit_rad, closed), max(limit_rad, closed)


def validated_wing_commands(commands, limit_rad):
    """Operator wing commands as the solver and the renderer read them: each wing tracks the Sun, holds an angle inside its travel, or is closed."""
    result = {}
    for wing, row in dict(commands).items():
        if wing not in WING_OUT_SIGN:
            raise ValueError(f"unknown solar wing {wing!r}; the wings are {sorted(WING_OUT_SIGN)}")
        mode = row.get("mode")
        if mode not in WING_MODES:
            raise ValueError(f"wing {wing} mode must be one of {WING_MODES}; found {mode!r}")
        angle = float(row.get("angle_rad", 0.0))
        lo, hi = wing_travel(wing, limit_rad)
        if not np.isfinite(angle) or (mode == "hold" and not lo <= angle <= hi):
            raise ValueError(
                f"wing {wing} held angle {math.degrees(angle):.1f} deg lies outside its travel {math.degrees(lo):.1f} to {math.degrees(hi):.1f} deg"
            )
        result[wing] = {"mode": mode, "angle_rad": angle if mode == "hold" else 0.0}
    return result


def commanded_wing_angle(wing, command, sun_body, limit_rad):
    """The drive angle one wing takes under its command at this Sun direction."""
    mode = command["mode"] if command else "track"
    if mode == "track":
        return wing_drive_angle(sun_body, limit_rad)
    if mode == "closed":
        return closed_angle(wing)
    return float(command["angle_rad"])


def commanded_illumination(sun_body, commands, limit_rad, wing_area_m2, rear_area_m2, rear_count):
    """Illuminated array area when the operator commands the wings individually: an open wing is lit on whichever face the Sun reaches, a closed wing only on its outboard face, the rear arrays as before."""
    sun_body = np.asarray(sun_body, dtype=np.float64)
    wings = {}
    for wing in WING_OUT_SIGN:
        command = commands.get(wing)
        angle = commanded_wing_angle(wing, command, sun_body, limit_rad)
        facing = float(wing_normal_body(angle) @ sun_body)
        closed = bool(command) and command["mode"] == "closed"
        cosine = max(0.0, facing) if closed else abs(facing)
        wings[wing] = {"mode": command["mode"] if command else "track", "angle_rad": float(angle), "cosine": cosine, "area_m2": float(wing_area_m2 * cosine)}
    rear_cosine = max(0.0, float(REAR_ARRAY_NORMAL_BODY @ sun_body))
    wing_area = sum(row["area_m2"] for row in wings.values())
    rear_area = rear_area_m2 * rear_count * rear_cosine
    return {
        "wing_angle_rad": wings["Left"]["angle_rad"],
        "wing_cosine": float(np.mean([row["cosine"] for row in wings.values()])),
        "rear_cosine": rear_cosine,
        "wing_area_m2": float(wing_area),
        "rear_area_m2": float(rear_area),
        "total_area_m2": float(wing_area + rear_area),
        "wings": wings,
        "commanded": True,
    }


def sun_direction_body(rotation, sun_position, vehicle_position):
    """Unit vector from the vehicle toward the Sun in the body frame; rotation is body-to-inertial."""
    inertial = np.asarray(sun_position, dtype=np.float64) - np.asarray(vehicle_position, dtype=np.float64)
    norm = np.linalg.norm(inertial)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Sun direction requires a finite nonzero vehicle-to-Sun vector")
    return np.asarray(rotation, dtype=np.float64).T @ (inertial / norm)


def wing_drive_angle(sun_body, limit_rad):
    """Rotation about +Z that turns the wing normal toward the Sun's projection on the body XY plane, clamped to the drive limit; both wing faces carry cells, so the angle stays within a quarter turn either way."""
    sun_body = np.asarray(sun_body, dtype=np.float64)
    if not np.isfinite(sun_body).all():
        raise ValueError("wing drive requires a finite Sun direction")
    projected = math.hypot(sun_body[0], sun_body[1])
    if projected < 1e-12:
        # the Sun is along the hinge axis: no drive angle changes the illumination, so the wing rests
        return 0.0
    # rotating the rest normal (0, 1, 0) by theta about Z gives (-sin theta, cos theta, 0); align it with the Sun's XY projection, either face
    theta = math.atan2(-sun_body[0], sun_body[1])
    if theta > math.pi / 2:
        theta -= math.pi
    elif theta < -math.pi / 2:
        theta += math.pi
    limit = float(limit_rad)
    return float(max(-limit, min(limit, theta)))


def wing_normal_body(angle_rad):
    """Body-frame normal of the wing's front face at the given drive angle."""
    return np.array([-math.sin(angle_rad), math.cos(angle_rad), 0.0])


def array_illumination(sun_body, angle_rad, wing_area_m2, wing_count, rear_area_m2, rear_count):
    """Illuminated array area in square metres: driven wings on whichever face the Sun lights, plus the fixed rear arrays when the Sun is behind the vehicle."""
    sun_body = np.asarray(sun_body, dtype=np.float64)
    wing_cosine = abs(float(wing_normal_body(angle_rad) @ sun_body))
    rear_cosine = max(0.0, float(REAR_ARRAY_NORMAL_BODY @ sun_body))
    wing_area = wing_area_m2 * wing_count * wing_cosine
    rear_area = rear_area_m2 * rear_count * rear_cosine
    return {
        "wing_angle_rad": float(angle_rad),
        "wing_cosine": wing_cosine,
        "rear_cosine": rear_cosine,
        "wing_area_m2": float(wing_area),
        "rear_area_m2": float(rear_area),
        "total_area_m2": float(wing_area + rear_area),
    }


def upright_reference(up_reference, target_basis_up):
    """The 'up' the boresight roll follows: ecliptic north keeps the H upright in every north-up view; the target ring basis is the legacy behaviour."""
    if up_reference == "ecliptic_north":
        return np.array([0.0, 0.0, 1.0])
    if up_reference == "target_ring":
        return np.asarray(target_basis_up, dtype=np.float64)
    raise ValueError(f"unknown attitude up reference {up_reference!r}; use ecliptic_north or target_ring")


def cruise_attitude(toward_sun, up_reference, pointing):
    """Cruise attitude between stations: the vehicle turns its back to the Sun (body -Y sunward, so both wing faces and the fixed rear arrays are lit and the rear arrays shade the cameras) and rolls its arm axis toward the configured up; pointing is the project's frame builder."""
    toward_sun = np.asarray(toward_sun, dtype=np.float64)
    norm = np.linalg.norm(toward_sun)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("cruise attitude requires a finite nonzero Sun direction")
    up = upright_reference(up_reference, toward_sun)
    return pointing(-toward_sun / norm, up)
