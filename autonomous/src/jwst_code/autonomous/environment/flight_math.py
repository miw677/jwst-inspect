"""Shared flight geometry and actuator formulas for the Group 3 task core.

Read in order: array operations, orbit geometry, rotations, relative motion, direction sampling, camera geometry,
then braking and actuator effort. Functions hold no task history and perform no simulator or rendering I/O.

Quaternions use body-to-world XYZW order. Transforms multiply column vectors; the USD adapter handles conversion to
USD's row-vector convention. Each function states whether it accepts NumPy arrays, Torch tensors, or ordinary
scalars.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


# ========================================================================================================
# BASIC ARRAY OPERATIONS
# ========================================================================================================
def array_norm(value: Any, *, axis: int, keepdims: bool = False) -> Any:
    """Reduce one axis to its Euclidean norm using NumPy or Torch.

    With keepdims=True, retain the reduced axis with length one so the result can broadcast back over the input.
    """
    if value.__class__.__module__.startswith("torch"):
        import torch

        return torch.linalg.norm(value, dim=axis, keepdim=keepdims)
    return np.linalg.norm(value, axis=axis, keepdims=keepdims)


def array_sum(value: Any, *, axis: int) -> Any:
    """Sum and remove one axis of a NumPy array or Torch tensor."""
    if value.__class__.__module__.startswith("torch"):
        return value.sum(dim=axis)
    return value.sum(axis=axis)


def array_where(condition: Any, when_true: Any, when_false: Any) -> Any:
    """Select values elementwise with NumPy/Torch broadcasting.

    The boolean condition selects the backend; result shape follows the broadcast shapes of the condition and the
    two alternatives.
    """
    if condition.__class__.__module__.startswith("torch"):
        import torch

        return torch.where(condition, when_true, when_false)
    return np.where(condition, when_true, when_false)


# ========================================================================================================
# FIXED CIRCLE GEOMETRY
# ========================================================================================================
def orbit_plane_normal(position, preferred_velocity):
    """Build a fixed circle-plane normal from Torch (N, 3) arrival positions and prior tangent velocities.

    The circle is centered at the task origin. A deterministic least-parallel axis supplies a tangent when
    the preferred velocity has no usable projection. The returned (N, 3) normals are unit vectors.
    """
    import torch

    radial = position / torch.linalg.norm(position, dim=1, keepdim=True).clamp_min(1e-8)
    tangent = preferred_velocity - (preferred_velocity * radial).sum(dim=1, keepdim=True) * radial
    reference = torch.nn.functional.one_hot(radial.abs().argmin(dim=1), num_classes=3).to(radial)
    fallback = reference - (reference * radial).sum(dim=1, keepdim=True) * radial
    usable = torch.isfinite(tangent).all(dim=1, keepdim=True) & (torch.linalg.norm(tangent, dim=1, keepdim=True) > 1e-6)
    tangent = torch.where(usable, tangent, fallback)
    normal = torch.linalg.cross(radial, tangent, dim=1)
    return normal / torch.linalg.norm(normal, dim=1, keepdim=True).clamp_min(1e-8)


def circular_orbit_velocity(position, normal, radius_m, speed_mps, recovery_gain):
    """Return Torch (N, 3) circle-following velocity with radial and fixed-plane position correction.

    Positions are relative to the task center; normal is the stored unit plane normal. No NBV or orbital
    state is advanced here. The controller applies the final speed limit and actuator feedback.
    """
    import torch

    height = (position * normal).sum(dim=1, keepdim=True)
    projected = position - height * normal
    distance = torch.linalg.norm(projected, dim=1, keepdim=True).clamp_min(1e-8)
    radial = projected / distance
    tangent = torch.linalg.cross(normal, radial, dim=1)
    return speed_mps * tangent - recovery_gain * ((distance - radius_m) * radial + height * normal)


# ========================================================================================================
# VECTOR ROTATION AND ATTITUDE CONVERSION
# ========================================================================================================
def rotate_vectors_xyzw(quaternion_xyzw: Any, vector: Any) -> Any:
    """Rotate body-frame vectors into world axes using unit XYZW quaternions.

    Inputs are matching NumPy arrays or Torch tensors: quaternion (N, 4) and vector (N, 3). Returns rotated vectors
    (N, 3) with the same length units. The caller supplies normalized quaternions.
    """
    quaternion_vector = quaternion_xyzw[:, :3]
    quaternion_scalar = quaternion_xyzw[:, 3:4]
    if quaternion_xyzw.__class__.__module__.startswith("torch"):
        import torch

        first_cross = torch.linalg.cross(quaternion_vector, vector, dim=1)
        second_cross = torch.linalg.cross(quaternion_vector, first_cross, dim=1)
    else:
        first_cross = np.cross(quaternion_vector, vector, axis=1)
        second_cross = np.cross(quaternion_vector, first_cross, axis=1)
    return vector + 2.0 * (quaternion_scalar * first_cross + second_cross)


def rotation_matrix_to_quaternion_xyzw(matrix: Any) -> Any:
    """Convert Torch body-to-world rotation matrices (N, 3, 3) to unit XYZW (N, 4).

    Four branches choose the component used to reconstruct the quaternion. Input matrices are expected to be valid
    rotations.
    """
    import torch

    # Read matrix components and reserve one quaternion per sample.
    quaternion = matrix.new_zeros((matrix.shape[0], 4))
    m00, m01, m02 = matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 0, 2]
    m10, m11, m12 = matrix[:, 1, 0], matrix[:, 1, 1], matrix[:, 1, 2]
    m20, m21, m22 = matrix[:, 2, 0], matrix[:, 2, 1], matrix[:, 2, 2]
    trace = m00 + m11 + m22

    # Select exactly one branch for each matrix.
    trace_case = trace > 0.0
    x_case = (~trace_case) & (m00 > m11) & (m00 > m22)
    y_case = (~trace_case) & (~x_case) & (m11 > m22)
    z_case = ~(trace_case | x_case | y_case)

    def assign_quaternion_components(mask: torch.Tensor, values: tuple[torch.Tensor, ...]) -> None:
        """Write XYZW components only for samples belonging to this branch."""
        for column, value in enumerate(values):
            quaternion[mask, column] = value[mask]

    # Positive trace: reconstruct from the scalar (W) component.
    scale = 2.0 * torch.sqrt((trace + 1.0).clamp_min(1e-12))
    assign_quaternion_components(
        trace_case,
        ((m21 - m12) / scale, (m02 - m20) / scale, (m10 - m01) / scale, 0.25 * scale),
    )

    # Otherwise reconstruct from the largest diagonal component: X, Y or Z.
    scale = 2.0 * torch.sqrt((1.0 + m00 - m11 - m22).clamp_min(1e-12))
    assign_quaternion_components(
        x_case,
        (0.25 * scale, (m01 + m10) / scale, (m02 + m20) / scale, (m21 - m12) / scale),
    )
    scale = 2.0 * torch.sqrt((1.0 + m11 - m00 - m22).clamp_min(1e-12))
    assign_quaternion_components(
        y_case,
        ((m01 + m10) / scale, 0.25 * scale, (m12 + m21) / scale, (m02 - m20) / scale),
    )
    scale = 2.0 * torch.sqrt((1.0 + m22 - m00 - m11).clamp_min(1e-12))
    assign_quaternion_components(
        z_case,
        ((m02 + m20) / scale, (m12 + m21) / scale, 0.25 * scale, (m10 - m01) / scale),
    )

    # Normalize the assembled quaternion without changing the branch formulas.
    return quaternion / torch.linalg.norm(quaternion, dim=1, keepdim=True).clamp_min(1e-12)


# ========================================================================================================
# RELATIVE MOTION GEOMETRY
# ========================================================================================================
def direction_to_target(position, target):
    """Return the unit direction from Inspector position to the visual target.

    NumPy/Torch positions have shape (N, 3); target coordinates broadcast to that shape. Both use the same origin,
    axes and length units. Returns (N, 3). Coincident positions produce a zero vector with the existing norm floor.
    """
    direction = target - position
    norm = array_norm(direction, axis=1, keepdims=True)
    denominator = norm.clamp_min(1e-8) if hasattr(norm, "clamp_min") else np.maximum(norm, 1e-8)
    return direction / denominator


def relative_motion_geometry(position, linear_velocity, approach_axis_xyz):
    """Compute distance and motion relative to the task origin (Torch).

    Position (N, 3) is in metres, velocity (N, 3) in m/s, and the nonzero approach axis has three components in the
    same world-aligned axes. Returns range_m (N,), speed_mps (N,), radial_direction (N, 3), corridor_angle_deg (N,),
    radial_velocity_mps (N,). Positive radial velocity means outward motion; a negative value means approaching the
    origin.
    """
    import torch

    # Distance, speed and outward radial direction.
    range_m = torch.linalg.norm(position, dim=1)
    speed_mps = torch.linalg.norm(linear_velocity, dim=1)
    radial_direction = position / range_m.clamp_min(1e-9).unsqueeze(1)

    # Angle to the approach axis and velocity projected onto the radius.
    approach_axis = torch.tensor(approach_axis_xyz, dtype=torch.float32, device=position.device)
    approach_axis /= torch.linalg.norm(approach_axis)
    corridor_angle_deg = torch.rad2deg(torch.acos((radial_direction @ approach_axis).clamp(-1.0, 1.0)))
    radial_velocity_mps = torch.sum(linear_velocity * radial_direction, dim=1)
    return range_m, speed_mps, radial_direction, corridor_angle_deg, radial_velocity_mps


# ========================================================================================================
# SPATIAL DIRECTION GENERATION
# ========================================================================================================
def fibonacci_sphere(count: int) -> list[tuple[float, float, float]]:
    """Return count approximately uniform unit directions on a sphere.

    Uses ordinary Python scalars and returns a deterministic list of XYZ tuples. Coverage normals and NBV candidates
    share these directions.
    """
    normals: list[tuple[float, float, float]] = []
    golden_angle = math.pi * (1.0 + math.sqrt(5.0))
    for index in range(count):
        fraction = (index + 0.5) / count
        phi = math.acos(1.0 - 2.0 * fraction)
        theta = golden_angle * (index + 0.5)
        normals.append(
            (math.cos(theta) * math.sin(phi), math.sin(theta) * math.sin(phi), math.cos(phi))
        )
    return normals


def sample_directions_in_cone(count: int, axis_xyz, half_angle_deg: float, *, device) -> Any:
    """Sample unit directions uniformly in solid angle inside a cone (Torch).

    Takes a nonzero three-component axis and a cone half-angle in degrees. Returns (count, 3) directions on device,
    using the current Torch RNG.
    """
    import torch

    # Build an orthonormal basis around the cone axis.
    axis = torch.tensor(axis_xyz, dtype=torch.float32, device=device)
    axis /= torch.linalg.norm(axis)
    helper = torch.tensor((0.0, 0.0, 1.0), device=device)
    if bool(torch.abs(torch.dot(axis, helper)) > 0.9):
        helper = torch.tensor((0.0, 1.0, 0.0), device=device)
    basis_u = torch.linalg.cross(axis, helper)
    basis_u /= torch.linalg.norm(basis_u)
    basis_v = torch.linalg.cross(axis, basis_u)

    # Draw polar cosine first, then azimuth, preserving the RNG sequence.
    half_angle = math.radians(half_angle_deg)
    cos_theta = 1.0 - torch.rand(count, device=device) * (1.0 - math.cos(half_angle))
    sin_theta = torch.sqrt((1.0 - cos_theta**2).clamp_min(0.0))
    azimuth = 2.0 * math.pi * torch.rand(count, device=device)
    return (
        cos_theta[:, None] * axis
        + sin_theta[:, None] * torch.cos(azimuth)[:, None] * basis_u
        + sin_theta[:, None] * torch.sin(azimuth)[:, None] * basis_v
    )


# ========================================================================================================
# CAMERA MOUNT AND POINTING
# ========================================================================================================
def camera_world_transform(body_pose_xyzw, camera_in_body):
    """Compose camera-to-body and body-to-world transforms with NumPy.

    body_pose_xyzw is one world pose [x,y,z,qx,qy,qz,qw] with metre position and a unit quaternion. camera_in_body
    is a finite 4x4 camera-to-body mount transform. Returns a NumPy 4x4 camera-to-world matrix for column vectors.
    """
    # Validate the supplied physical pose and fixed camera mount.
    pose = np.asarray(body_pose_xyzw, dtype=float)
    camera_to_body = np.asarray(camera_in_body, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Expected one finite PhysX world pose [x,y,z,qx,qy,qz,qw]")
    norm = np.linalg.norm(pose[3:])
    if not np.isclose(norm, 1.0, atol=1e-4):
        raise ValueError("PhysX body quaternion must be normalized")
    if camera_to_body.shape != (4, 4) or not np.isfinite(camera_to_body).all():
        raise ValueError("Camera mount must be a finite 4x4 transform")

    # Each rotated unit vector is a column of the body-to-world rotation.
    body_to_world = np.eye(4)
    body_to_world[:3, :3] = rotate_vectors_xyzw(np.repeat((pose[3:] / norm)[None], 3, axis=0), np.eye(3)).T
    body_to_world[:3, 3] = pose[:3]
    return body_to_world @ camera_to_body


def compute_camera_pointing(quaternion_xyzw, desired_boresight, tolerance_deg):
    """Compute actual camera direction, pointing error and alignment (Torch).

    Inputs: body-to-world quaternions (N, 4), desired world-frame unit directions (N, 3), and a tolerance in
    degrees. The fixed camera boresight follows body -X. Returns actual_boresight (N, 3), pointing_error_deg (N,),
    and a boolean aligned mask (N,).
    """
    import torch

    # Normalize body attitude and rotate the fixed camera boresight to world.
    quaternion = quaternion_xyzw / torch.linalg.norm(quaternion_xyzw, dim=1, keepdim=True).clamp_min(1e-12)
    local_boresight = torch.zeros_like(quaternion[:, :3])
    local_boresight[:, 0] = -1.0
    actual_boresight = rotate_vectors_xyzw(quaternion, local_boresight)

    # Measure the angle to the desired direction and apply the supplied tolerance.
    cosine = torch.sum(actual_boresight * desired_boresight, dim=1).clamp(-1.0, 1.0)
    pointing_error_deg = torch.rad2deg(torch.acos(cosine))
    return actual_boresight, pointing_error_deg, pointing_error_deg <= tolerance_deg


# ========================================================================================================
# BRAKING AND APPLIED ACTUATOR EFFORT
# ========================================================================================================
def angular_braking_angle(inertia_kgm2, omega_radps, torque_nm, allowance_rad=math.radians(2)):
    """Return ideal full-torque stopping angle plus a fixed allowance, in radians.

    Scalar inputs use kg*m^2, rad/s and N*m. The existing default allowance is two degrees. This describes a
    progressive slowdown region, not a hard-stop guarantee under delayed or coupled motion.
    """
    return inertia_kgm2 * omega_radps**2 / (2 * torque_nm) + allowance_rad


def compute_torque_and_braking(
    thrust_n, speed_mps, angular_speed_radps=math.radians(10), *,
    mass_kg=12.0, inertia_kgm2=0.8, lever_arm_m=0.1, allowance_m=0.1, torque_nm=None,
    delay_s=0.0, braking_reserve=1.0
):
    """Derive linked actuator torque and braking regions from scalar parameters.

    Returns torque_nm, braking_angle_rad and braking_distance_m. An explicit torque uses the selected body's
    independent moment budget; otherwise the Simple model uses thrust times lever arm. Both estimates include
    requested delay and authority reserve as well as fixed allowances; they are planning estimates, not guarantees.
    """
    torque_nm = round(thrust_n * lever_arm_m, 10) if torque_nm is None else torque_nm
    if not 0 < braking_reserve <= 1 or delay_s < 0 or min(thrust_n, torque_nm) <= 0:
        raise ValueError("Braking needs positive authority, a reserve in (0, 1] and nonnegative delay")
    braking_angle_rad = angular_braking_angle(inertia_kgm2, angular_speed_radps, torque_nm * braking_reserve)
    braking_angle_rad += angular_speed_radps * delay_s
    braking_distance_m = mass_kg * speed_mps**2 / (2 * thrust_n * braking_reserve) + speed_mps * delay_s + allowance_m
    return {
        "torque_nm": torque_nm,
        "braking_angle_rad": braking_angle_rad,
        "braking_distance_m": braking_distance_m,
    }


def applied_action_effort(applied_actions, max_thrust_n, max_torque_nm, dt_s):
    """Integrate absolute applied force/torque over one control step (Torch).

    applied_actions has shape (N, 6): normalized world-frame force XYZ followed by torque XYZ. The per-axis limits
    restore N and N*m before integration over dt_s. Returns translation_effort_ns and attitude_effort_nms, each
    (N,). These are sums of absolute per-axis integrals, not energy or fuel estimates.
    """
    import torch

    translation_effort_ns = torch.abs(applied_actions[:, :3] * max_thrust_n).sum(dim=1) * dt_s
    attitude_effort_nms = torch.abs(applied_actions[:, 3:] * max_torque_nm).sum(dim=1) * dt_s
    return translation_effort_ns, attitude_effort_nms
