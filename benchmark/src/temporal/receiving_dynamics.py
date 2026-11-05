"""Convert complete relative states with explicit moving-frame and origin terms on CUDA."""
import torch

from frame_transforms import require_batch


def compatible(*values):
    if len({(len(value), value.device) for value in values}) != 1:
        raise ValueError('State conversions require matching batch lengths and devices')


def to_frame(position, velocity, rotation, angular_velocity):
    """Map inertial relative state into frame components, including the frame-rate velocity."""
    for value in (position, velocity, angular_velocity):
        require_batch(value, (3,))
    require_batch(rotation, (3, 3))
    compatible(position, velocity, rotation, angular_velocity)
    transpose = rotation.transpose(-1, -2)
    return ((transpose @ position.unsqueeze(-1)).squeeze(-1),
            (transpose @ (velocity - torch.linalg.cross(angular_velocity, position)).unsqueeze(-1)).squeeze(-1))


def from_frame(position, velocity, rotation, angular_velocity):
    """Restore inertial relative state without dropping the moving-frame velocity term."""
    for value in (position, velocity, angular_velocity):
        require_batch(value, (3,))
    require_batch(rotation, (3, 3))
    compatible(position, velocity, rotation, angular_velocity)
    inertial = (rotation @ position.unsqueeze(-1)).squeeze(-1)
    return inertial, (rotation @ velocity.unsqueeze(-1)).squeeze(-1) + torch.linalg.cross(angular_velocity, inertial)


def shift_origin(position, velocity, origin_position, origin_velocity):
    """Subtract a contemporaneous origin state in the same inertial axes and units."""
    for value in (position, velocity, origin_position, origin_velocity):
        require_batch(value, (3,))
    compatible(position, velocity, origin_position, origin_velocity)
    return position - origin_position, velocity - origin_velocity


def hermite(knots, positions, velocities, epochs):
    """Interpolate supplied ephemeris position and velocity knots without extrapolation."""
    for value in (positions, velocities):
        require_batch(value, (3,))
    compatible(positions, velocities)
    if any(value.device != positions.device or value.dtype != torch.float64 or value.ndim != 1 or not bool(torch.isfinite(value).all()) for value in (knots, epochs)):
        raise ValueError('Ephemeris times require finite CUDA float64 vectors')
    if len(knots) != len(positions) or len(knots) < 2 or bool((torch.diff(knots) <= 0).any()):
        raise ValueError('Ephemeris knots must strictly increase and match both state arrays')
    if bool(((epochs < knots[0]) | (epochs > knots[-1])).any()):
        raise ValueError('Ephemeris conversion cannot extrapolate beyond the source window')
    index = (torch.searchsorted(knots, epochs.contiguous()) - 1).clamp(0, len(knots) - 2)
    h = (knots[index + 1] - knots[index]).unsqueeze(-1)
    u = (epochs - knots[index]).unsqueeze(-1) / h
    p0, p1 = positions[index], positions[index + 1]
    m0, m1 = velocities[index] * h, velocities[index + 1] * h
    position = (2*u**3-3*u**2+1)*p0 + (u**3-2*u**2+u)*m0 + (-2*u**3+3*u**2)*p1 + (u**3-u**2)*m1
    velocity = ((6*u**2-6*u)*p0 + (3*u**2-4*u+1)*m0 + (-6*u**2+6*u)*p1 + (3*u**2-2*u)*m1) / h
    return position, velocity


def unit(value):
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    if not bool(torch.isfinite(norm).all()) or bool((norm == 0).any()):
        raise ValueError('A degenerate direction cannot define a receiving frame')
    return value / norm


def rotating_axes(position, velocity):
    radial = unit(position)
    normal = unit(torch.linalg.cross(position, velocity))
    return torch.stack((radial, torch.linalg.cross(normal, radial), normal), dim=-1)


def target_axes(sun_direction, boresight, roll):
    """Construct the declared reference attitude without inferring an observed target pose."""
    sun, z = unit(sun_direction), unit(boresight.expand_as(sun_direction))
    x = unit(sun - (sun * z).sum(-1, keepdim=True) * z)
    y = torch.linalg.cross(z, x)
    return torch.stack((torch.cos(roll)*x + torch.sin(roll)*y, -torch.sin(roll)*x + torch.cos(roll)*y, z), dim=-1)


def frame_rate(before, current, after, step_s):
    """Recover inertial angular velocity from a declared central-difference interval."""
    if step_s <= 0:
        raise ValueError('Frame derivative interval must be positive')
    skew = ((after - before) / (2 * step_s)) @ current.transpose(-1, -2)
    skew = (skew - skew.transpose(-1, -2)) / 2
    return torch.stack((skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]), dim=-1)
