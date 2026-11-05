"""Bind receiving metadata to the retained Group 1 dynamics reference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / 'configs/g2_dynamics_reference.json'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(reference):
    path = Path(reference['path'])
    if digest(path) != reference['sha256']:
        raise ValueError(f'Dynamics source checksum mismatch: {path}')
    return path


def audit_reference(config_path=DEFAULT_CONFIG):
    """Verify retained bytes and input identity without claiming receiver convergence."""
    config = json.loads(Path(config_path).read_text())
    if config['schema'] != 'g2_dynamics_sources_v1':
        raise ValueError('Unknown dynamics source contract')
    record = Path(config['record_root']).resolve()
    with checked(config['record_manifest']).open() as stream:
        index = {row['path']: row for row in csv.DictReader(stream)}
    documents = {}
    for name in ('contract', 'acceptance', 'summary', 'interface_manifest'):
        path = checked(config[name]).resolve()
        if not path.is_relative_to(record):
            raise ValueError('Dynamics evidence must remain in its sealed record')
        row = index[path.relative_to(record).as_posix()]
        if row['sha256'] != config[name]['sha256'] or int(row['bytes']) != path.stat().st_size:
            raise ValueError('Dynamics evidence differs from the sealed manifest')
        if path.suffix == '.json':
            documents[name] = json.loads(path.read_text())
    contract, acceptance, summary = (documents[name] for name in ('contract', 'acceptance', 'summary'))
    if contract['schema'] != 'dt-dynamics-reference-v1':
        raise ValueError('Unknown Group 1 dynamics reference')
    if not contract['run_id'] == acceptance['run_id'] == summary['run_id']:
        raise ValueError('Reference and acceptance describe different runs')
    if not acceptance['green'] or not summary['acceptance_green'] or any(row['verdict'] != 'PASS' for row in acceptance['criteria']):
        raise ValueError('The Group 1 reference acceptance is not green')
    if acceptance['counts'] != summary['acceptance_counts'] or acceptance['counts']['PASS'] != len(acceptance['criteria']):
        raise ValueError('Reference acceptance census is inconsistent')
    verified = []
    interface = Path(config['contract']['path']).parent.relative_to(record)
    for relative, row in index.items():
        if Path(relative).parent != interface or row['type'] != 'file':
            continue
        path = checked({'path': str(record / relative), 'sha256': row['sha256']})
        if path.stat().st_size != int(row['bytes']):
            raise ValueError('Reference interface byte count changed')
        verified.append({'path': str(path), 'sha256': row['sha256'], 'bytes': int(row['bytes'])})
    for name, reference in contract['inputs'].items():
        checked(reference)
        if summary['inputs'][name] != reference['sha256']:
            raise ValueError('Reference run input differs from the fixture contract')
    publication = json.loads(checked(config['inspector_publication']).read_text())
    manifest = checked(config['inspector_manifest'])
    if publication['manifest_sha256'] != digest(manifest):
        raise ValueError('Inspector publication manifest changed')
    with manifest.open() as stream:
        members = {row['path']: row for row in csv.DictReader(stream)}
    inspector = contract['inputs']['inspector_spec.yaml']
    if members[Path(inspector['path']).name]['sha256'] != inspector['sha256']:
        raise ValueError('Reference uses a different Inspector revision')
    return {'schema': 'g2_dynamics_receiving_v1', 'config_sha256': digest(config_path),
            'delivery_status': config['delivery_status'], 'reference': config['contract'],
            'contract': contract, 'acceptance': acceptance['counts'], 'upstream_job': summary['slurm_job_id'],
            'cases': summary['cases'], 'windows': summary['windows'], 'verified_files': verified,
            'reference_verified': True, 'receiver_dynamics_validated': False, 'operational_ready': False}


def validate_binding(binding, *, config_path=DEFAULT_CONFIG, reference=None):
    """Reject incompatible force, frame, clock and burn-edge declarations."""
    required = {'version', 'reference_sha256', 'inspector_sha256', 'conventions', 'force_model',
                'state_frame', 'velocity_frame_rate_term', 'rotating_acceleration_terms',
                'time_conversion', 'thrust_edge_policy', 'integration_origin_ns'}
    if not isinstance(binding, dict) or set(binding) != required or binding['version'] != 'g2_dynamics_binding_v1':
        raise ValueError('Dynamics binding fields differ from the versioned contract')
    reference = audit_reference(config_path) if reference is None else reference
    contract = reference['contract']
    if binding['reference_sha256'] != reference['reference']['sha256'] or binding['inspector_sha256'] != contract['inputs']['inspector_spec.yaml']['sha256']:
        raise ValueError('Dynamics binding uses a different reference or Inspector')
    if binding['conventions'] != contract['conventions'] or binding['force_model'] != contract['force_model']:
        raise ValueError('Dynamics binding differs from reference conventions or force model')
    frame = binding['state_frame']
    if frame not in ('inertial', *contract['frames']):
        raise ValueError('Unknown relative-state frame')
    for name in ('velocity_frame_rate_term', 'rotating_acceleration_terms'):
        if type(binding[name]) is not bool or frame != 'inertial' and not binding[name]:
            raise ValueError('Moving frames require velocity and acceleration frame terms')
    if binding['time_conversion'] not in ('already_tdb', 'utc_tai_tt_tdb'):
        raise ValueError('TDB must be native or converted through TAI and TT')
    if binding['thrust_edge_policy'] not in ('step_aligned', 'split_step'):
        raise ValueError('Thrust edges need aligned steps or explicit partial-step integration')
    if type(binding['integration_origin_ns']) is not int or binding['integration_origin_ns'] < 0:
        raise ValueError('Integration origin must be nonnegative integer nanoseconds')
    return reference


def validate_burn_interval(payload, binding, step_ns):
    """Keep thrust-edge timing in the restricted command stream."""
    if set(payload) != {'burn_start_ns', 'burn_end_ns', 'native_command'}:
        raise ValueError('Versioned command needs burn edges and the native command')
    start, end = payload['burn_start_ns'], payload['burn_end_ns']
    origin = binding['integration_origin_ns']
    if type(start) is not int or type(end) is not int or not origin <= start < end:
        raise ValueError('Burn edges must be ordered mission nanoseconds')
    if type(step_ns) is not int or step_ns <= 0:
        raise ValueError('Integration step must be positive integer nanoseconds')
    if binding['thrust_edge_policy'] == 'step_aligned' and any((edge - origin) % step_ns for edge in (start, end)):
        raise ValueError('Burn edge is inside a step; align it or declare split-step integration')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'Verifying dynamics reference config={args.config} arrays_decoded={False}', flush=True)
    result = audit_reference(args.config)
    from handoff import install
    install(args.output, result)
    print(f'Reference verified cases={result["cases"]} files={len(result["verified_files"])} receiver_validated={False} output={args.output}', flush=True)


if __name__ == '__main__':
    main()
