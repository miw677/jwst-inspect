"""Receive native truth states and compare force expressions without granting flight acceptance."""
import math

import torch

from frame_transforms import require_batch
from receiving_dynamics import compatible


def admit_packet(metadata, target_name, solver_sha256):
    """Require contemporaneous, source-bound SI truth before any numerical conversion."""
    packet, world = metadata['truth']['inspector_packet'], metadata['truth']['world_packet']
    if packet['schema'] != 'observatory-encounter-state-v1' or packet['source']['implementation_sha256'] != solver_sha256:
        raise ValueError('Native packet solver identity differs from the selected source')
    if not packet['active'] or packet['frame'] != 'ECLIPJ2000' or packet['origin'] != 'SSB' or packet['units'] != 'm,m/s,kg,s,rad':
        raise ValueError('Native packet requires active SSB/ECLIPJ2000 SI state')
    if world['frame']['axes'] != packet['frame'] or world['frame']['origin'] != 'solar_system_barycenter' or world['units']['position'] != 'm' or world['units']['velocity'] != 'm/s':
        raise ValueError('Native world and Inspector origins, axes or units differ')
    epoch = packet['tdb_et_s']
    if not math.isfinite(epoch) or not epoch == packet['et'] == world['epoch']['tdb_et_s'] == metadata['sequence']['requested_et']:
        raise ValueError('Native receiving states must have the same acquisition epoch')
    target, sun = (world['bodies'][name] for name in (target_name, 'Sun'))
    if not target['active'] or not sun['active']:
        raise ValueError('Native receiving needs an active target and Sun')
    if packet['state'] != packet['body_state'] or packet['body_to_inertial'] != packet['body_to_eclipj2000']:
        raise ValueError('Native state or rotation aliases disagree')
    values = {name: packet[name] for name in ('body_state', 'com_state', 'relative_com_state', 'body_to_inertial',
              'angular_velocity_body_rad_s', 'center_of_mass_body_m', 'center_of_mass_rate_body_m_s', 'body_bounds_m')}
    values.update(target_state=target['position_m'] + target['velocity_m_s'], sun_state=sun['position_m'] + sun['velocity_m_s'], mass_kg=packet['resources']['mass_kg'])
    return values


def body_origin_state(com_position, com_velocity, rotation, omega_body, com_body, com_rate_body):
    """Convert COM to body origin with angular and propellant-driven COM-rate terms."""
    for value in (com_position, com_velocity, omega_body, com_body, com_rate_body):
        require_batch(value, (3,))
    require_batch(rotation, (3, 3))
    compatible(com_position, com_velocity, rotation, omega_body, com_body, com_rate_body)
    offset = (rotation @ com_body.unsqueeze(-1)).squeeze(-1)
    rate = (rotation @ (torch.linalg.cross(omega_body, com_body) + com_rate_body).unsqueeze(-1)).squeeze(-1)
    return com_position - offset, com_velocity - rate


def gravity_terms(relative, sources_from_target, gm, formulation):
    """Batch native expm1 and reference Battin point-mass expressions on identical states."""
    require_batch(relative, (3,))
    if sources_from_target.ndim != 3 or sources_from_target.shape[0] != len(relative) or sources_from_target.shape[-1] != 3:
        raise ValueError('Gravity sources require a position per sample and body')
    if gm.shape != sources_from_target.shape[:2]:
        raise ValueError('Gravity constants must match every sample and source')
    for value in (sources_from_target, gm):
        if value.device != relative.device or value.dtype != torch.float64 or not bool(torch.isfinite(value).all()):
            raise ValueError('Gravity inputs require matching finite CUDA float64 arrays')
    squared = (sources_from_target**2).sum(-1)
    if bool((squared <= 0).any()) or bool((gm <= 0).any()):
        raise ValueError('Gravity centers must be distinct and constants positive')
    rho = relative[:, None, :]
    q = (rho * (rho - 2 * sources_from_target)).sum(-1) / squared
    if bool((q <= -1).any()):
        raise ValueError('Inspector coincides with a gravity center')
    scale = gm / squared**1.5
    if formulation == 'native':
        return scale[..., None] * (torch.expm1(-1.5 * torch.log1p(q))[..., None] * (sources_from_target-rho) - rho)
    if formulation == 'reference':
        f = q * (3 + 3*q + q*q) / (1 + (1+q)**1.5)
        return -(scale / (1+f))[..., None] * (f[..., None] * sources_from_target + rho)
    raise ValueError('Unknown differential-gravity formulation')


def projected_area(rotation, direction, bounds):
    """Evaluate the native box-projection law without assuming a radiation environment."""
    require_batch(rotation, (3, 3))
    require_batch(direction, (3,))
    require_batch(bounds, (2, 3))
    compatible(rotation, direction, bounds)
    dimensions = bounds[:, 1] - bounds[:, 0]
    distance = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    if bool((dimensions <= 0).any()) or bool((distance <= 0).any()):
        raise ValueError('Solar projection requires nonzero direction and positive body dimensions')
    faces = torch.stack((dimensions[:, 1]*dimensions[:, 2], dimensions[:, 0]*dimensions[:, 2], dimensions[:, 0]*dimensions[:, 1]), -1)
    body_direction = (rotation.transpose(-1, -2) @ (direction/distance).unsqueeze(-1)).squeeze(-1)
    return (body_direction.abs() * faces).sum(-1), faces.sum(-1)/2
