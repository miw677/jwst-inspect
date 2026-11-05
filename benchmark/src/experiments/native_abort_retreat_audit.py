"""Independently check recorded native abort geometry on the allocated device."""
import csv
import hashlib
import json
from pathlib import Path

from native_abort_observer import write


def audit(output, device):
    import torch

    output = Path(output)
    report = json.loads((output/'result.json').read_text())
    config = json.loads((output/'configuration.json').read_text())
    cfg = config['mission']
    path = output/'trajectory.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != report['trajectory_sha256']:
        raise ValueError('Abort trajectory changed')
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len(rows) != report['steps']:
        raise ValueError('Abort trajectory is empty or incomplete')
    columns = [f'{prefix}_{axis}_{unit}' for prefix,unit in
               (('position','m'),('linear_velocity','mps'),('angular_velocity','radps')) for axis in 'xyz']
    values = torch.tensor([[float(row[key]) for key in columns] for row in rows], dtype=torch.float64, device=device)
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite abort trajectory')
    radius = torch.linalg.vector_norm(values[:,:3], dim=1)
    speed = torch.linalg.vector_norm(values[:,3:6], dim=1)
    angular = torch.linalg.vector_norm(values[:,6:], dim=1)
    radial = (values[:,:3]*values[:,3:6]).sum(1)/radius
    tangential = torch.sqrt(torch.clamp(speed.square()-radial.square(), min=0))
    bad = (radius < cfg['keepout_m']) | (radius > cfg['max_range_m']) | (speed > cfg['velocity_limit_mps']) | (angular > cfg['angular_velocity_limit_radps'])
    reported_flags = ('keepout_violation','outside_range','corridor_violation','velocity_violation','angular_velocity_violation')
    flags = {key:sum(row[key].lower()=='true' for row in rows) for key in reported_flags}
    request = report['request']
    completion = report['completion']
    completion_checks = None
    target = cfg['abort_clearance_m']+min(cfg['standoff_tolerance_m'],(cfg['max_range_m']-cfg['abort_clearance_m'])*0.25)
    if completion is not None:
        index = completion['step']-1
        completion_checks = {
            'accepted_from_eligible_phase':request is not None and request['response']['accepted'] and 'abort' in request['state']['available_commands'],
            'outer_orbit':rows[index]['phase']=='outer_orbit',
            'clearance':bool(radius[index]>=cfg['abort_clearance_m']),
            'orbit_radius':bool(abs(radius[index]-target)<=cfg['standoff_tolerance_m']),
            'radial_settled':bool(abs(radial[index])<config['radial_speed_tolerance_mps']),
            'cruise_speed':bool(tangential[index]>=config['cruise_speed_fraction']*cfg['maneuver_cruise_speed_mps']),
            'safe_completion':not bool(bad[index]) and all(rows[index][key].lower()=='false' for key in reported_flags),
            'matching_abort_id':request is not None and int(rows[index]['abort_id'])==request['state']['abort_id']+1,
            'single_completion_event':sum(row['abort_completed_event'].lower()=='true' for row in rows)==1,
            'ordered_steps':all(int(row['step'])==index+1 for index,row in enumerate(rows)),
        }
    result = {'schema':'g2_native_abort_retreat_audit_v1','trajectory_sha256':report['trajectory_sha256'],
              'configuration_sha256':hashlib.sha256((output/'configuration.json').read_bytes()).hexdigest(),
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'completion_checks':completion_checks,'recorded_violation_counts':flags,
              'recomputed_unsafe_steps':int(bad.sum()),'min_range_m':float(radius.min()),'max_speed_mps':float(speed.max()),
              'completion_range_m':float(radius[-1]) if completion else None,
              'completion_radial_speed_mps':float(radial[-1]) if completion else None,
              'completion_tangential_speed_mps':float(tangential[-1]) if completion else None,
              'response_time_s':(completion['step']-request['step'])*cfg['dt_s'] if completion and request else None,
              'mechanism_validated':bool(completion_checks and all(completion_checks.values()) and not bad.any() and not any(flags.values())),
              'qualification':'Native-navigation scripted mechanism, sampled control boundaries only; not camera-policy or continuous mesh-clearance acceptance'}
    write(output/'retreat-audit.json',result)
    print(f'Native abort audit result={result}',flush=True)
    return result
