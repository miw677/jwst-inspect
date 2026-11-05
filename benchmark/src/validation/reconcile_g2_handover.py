"""Explain frozen handover drift from verified repository history."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import yaml

from validate_g2_handover import ROOT, digest, inspect_handover, write_receipt


def differences(before, after, path=''):
    """Keep exact field changes without treating a digest update as acceptance."""
    if isinstance(before, dict) and isinstance(after, dict):
        rows = []
        for key in sorted(before.keys() | after.keys()):
            child = f'{path}/{key}'
            if key not in before or key not in after:
                rows.append({'path': child, 'before_present': key in before, 'after_present': key in after,
                             'before': before.get(key), 'after': after.get(key)})
            else:
                rows.extend(differences(before[key], after[key], child))
        return rows
    return [] if before == after else [{'path': path, 'before_present': True, 'after_present': True,
                                        'before': before, 'after': after}]


def register_document(value):
    result = dict(value)
    result['fields'] = {row['field']: row for row in value['fields']}
    if len(result['fields']) != len(value['fields']):
        raise ValueError('Measurement register contains duplicate field identities')
    return result


def reconcile(config, reference, register, repository):
    """Find the exact frozen register and retain a semantic receiving report."""
    receiving = inspect_handover(config, reference, register)
    expected = receiving['expected_register_sha256']
    relative = Path(register).resolve().relative_to(Path(repository).resolve()).as_posix()
    revisions = subprocess.check_output(['git', '-C', str(repository), 'rev-list', '--all', '--', relative], text=True)
    historical = None
    for revision in revisions.splitlines():
        result = subprocess.run(['git', '-C', str(repository), 'show', f'{revision}:{relative}'], capture_output=True, check=False)
        if result.returncode == 0 and hashlib.sha256(result.stdout).hexdigest() == expected:
            historical = {'commit': revision, 'path': relative, 'sha256': expected,
                          'bytes': len(result.stdout)}
            old = register_document(yaml.safe_load(result.stdout))
            break
    if historical is None:
        raise ValueError('Frozen register bytes are absent from repository history; fetch the handover history')
    current = register_document(yaml.safe_load(Path(register).read_text()))
    changes = differences(old, current)
    measurement_source = receiving['evidence']['measurement']
    measurement = yaml.safe_load(Path(measurement_source['path']).read_text())
    if digest(measurement_source['path']) != measurement_source['sha256']:
        raise ValueError('Measurement source changed during reconciliation')
    replacements = [
        {'path': '/aligned_with/measurement_register_sha256',
         'before': measurement['aligned_with']['measurement_register_sha256'],
         'after': receiving['evidence']['benchmark_register']['sha256']},
        {'path': '/extends/sha256', 'before': measurement['extends']['sha256'],
         'after': receiving['evidence']['inspector_sheet']['sha256']}]
    proposal = {'source': measurement_source,
                'replacements': [row for row in replacements if row['before'] != row['after']],
                'status': 'compatibility_unverified',
                'qualification': 'Benchmark must validate receiving semantics and rebuilt Inspector assumptions; proposed pin values do not establish compatibility and no source was modified'}
    return {'schema': 'g2_handover_reconciliation_v1', 'receiving': receiving,
            'historical_register': historical, 'register_changes': changes,
            'alignment_proposal': proposal,
            'field_set_unchanged': old['fields'].keys() == current['fields'].keys(),
            'permissions_unchanged': {key: row['model_access'] for key, row in old['fields'].items()}
                                     == {key: row['model_access'] for key, row in current['fields'].items()},
            'implementation_sha256': digest(__file__), 'upstream_realigned': False,
            'operational_ready': False, 'pilot_accepted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/g2_handover.json')
    parser.add_argument('--reference', type=Path, default=ROOT / 'interface/inspector_sensor_reference_v2.json')
    parser.add_argument('--register', type=Path, default=ROOT / 'interface/measurement_register_v1.yaml')
    parser.add_argument('--repository', type=Path, default=ROOT.parent)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'Reconciling real handover register={args.register} repository={args.repository}', flush=True)
    report = reconcile(args.config, args.reference, args.register, args.repository)
    write_receipt(args.output, report)
    print(f'Reconciliation changes={len(report["register_changes"])} permissions_unchanged={report["permissions_unchanged"]} upstream_realigned={False} output={args.output}', flush=True)


if __name__ == '__main__':
    main()
