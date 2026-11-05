"""Check published Group 1 contracts against the current Benchmark interface."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    """Hash retained bytes without opening image or simulation payloads."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect_handover(config_path, reference_path, register_path):
    """Return sourced measurement definitions and explicit compatibility findings."""
    config = json.loads(Path(config_path).read_text())
    documents, evidence = {}, {}
    for name, pin in config['sources'].items():
        path = Path(pin['path'])
        actual = digest(path)
        if actual != pin['sha256']:
            raise ValueError(f'Handover checksum mismatch: {name} detected={actual} configured={pin["sha256"]}')
        evidence[name] = {'path': str(path), 'sha256': actual, 'bytes': path.stat().st_size}
        if path.suffix in ('.yaml', '.json'):
            documents[name] = yaml.safe_load(path.read_text())
    provenance = documents['handover_provenance']
    members = {row['path']: row for row in provenance['files']}
    for name, pin in config['sources'].items():
        if 'member' in pin and members[pin['member']]['sha256'] != pin['sha256']:
            raise ValueError(f'Handover member differs from its provenance: {name}')
    reference = json.loads(Path(reference_path).read_text())
    register = yaml.safe_load(Path(register_path).read_text())
    measurement = documents['measurement']
    sheet = documents['inspector_sheet']
    publication = documents['inspector_publication']
    checks = {
        'inspector_source_digest': reference['source_sha256'] == evidence['inspector_sheet']['sha256'],
        'inspector_copied_sections': all(sheet.get(key) == value for key, value in reference['spec'].items()),
        'measurement_extends_inspector': measurement['extends']['sha256'] == evidence['inspector_sheet']['sha256'],
        'inspector_publication_manifest': publication['manifest_sha256'] == evidence['inspector_manifest']['sha256'],
        'frozen_register_digest': measurement['aligned_with']['measurement_register_sha256'] == digest(register_path),
        'timing_conventions': all(measurement['timing'][key] == register['protocol'][key]
                                  for key in ('clock_domain', 'capture_convention', 'timestamp_representation')),
    }
    fields = {row['field']: row for row in register['fields']}
    checks['record_privileges'] = all(fields.get(row['field'], {}).get('model_access') == row['access']
                                     for row in measurement['record_fields'])
    evidence['benchmark_reference'] = {'path': str(reference_path), 'sha256': digest(reference_path)}
    evidence['benchmark_register'] = {'path': str(register_path), 'sha256': digest(register_path)}
    return {'schema': 'g2_handover_receipt_v1', 'handover': provenance['asset'],
            'checks': checks, 'status': 'pass' if all(checks.values()) else 'fail',
            'evidence': evidence, 'expected_register_sha256': measurement['aligned_with']['measurement_register_sha256'],
            'sampling_chart': measurement['timing']['sampling_chart'], 'sensors': measurement['sensors'],
            'observation_access': documents['mission']['observation_access'],
            'pilot_accepted': False, 'operational_ready': False,
            'limitations': ['Published models and assumptions are definitions, not measured sensor residuals.',
                            'The frozen measurement handover may extend an earlier Inspector hash; a rebuilt asset does not realign that source.',
                            'Benchmark must validate a versioned receiving mapping for the register drift.',
                            'Timed runtime episodes, receiver integration and physical noise validation remain required.']}


def write_receipt(output, receipt):
    """Publish one immutable receipt after flushing its complete JSON bytes."""
    output = Path(output)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/g2_handover.json')
    parser.add_argument('--reference', type=Path, default=ROOT / 'interface/inspector_sensor_reference_v2.json')
    parser.add_argument('--register', type=Path, default=ROOT / 'interface/measurement_register_v1.yaml')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(f'Checking published handover config={args.config} register={args.register}', flush=True)
    try:
        receipt = inspect_handover(args.config, args.reference, args.register)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        receipt = {'schema': 'g2_handover_receipt_v1', 'status': 'fail', 'reason': str(exc),
                   'pilot_accepted': False, 'operational_ready': False}
    write_receipt(args.output, receipt)
    print(f'Handover status={receipt["status"]} checks={receipt.get("checks", {})} receipt={args.output} sha256={digest(args.output)}', flush=True)
    return 0 if receipt['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
