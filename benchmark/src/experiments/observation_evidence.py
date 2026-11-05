"""Export causal observation windows for later measured observability evaluation."""
import argparse
import json
from pathlib import Path
import sys

from flight_acceptance import run as acceptance, sha, write, refusal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from dataset import load_dataset
from handoff import digest, load_json
from validate_g2_16_contract import find_forbidden, forbidden_keys


def export(attempt, output, *, recovery=None, state_review=None):
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    reason = refusal(output)
    if state_review is not None and recovery is None:
        raise ValueError('A state supplement requires explicit healthy recovery admission')
    if reason or output.exists() or output.is_relative_to(attempt) or attempt.is_relative_to(output):
        raise ValueError(reason or 'Observation evidence must be new and separate from the native attempt')
    if recovery is not None:
        recovery = Path(recovery).resolve()
        if output.is_relative_to(recovery) or recovery.is_relative_to(output):
            raise ValueError('Observation evidence must be separate from recovery evidence')
    print(f'Observation evidence start attempt={attempt} output={output} stage=receipt_selection_and_hashes', flush=True)
    if recovery is None:
        report = acceptance(attempt, output/'acceptance')
    else:
        from healthy_recovery_admission import run as healthy_acceptance
        report = healthy_acceptance(attempt, recovery, output/'acceptance', state_review=state_review)
        if report['healthy_trajectory_verified'] is not True:
            raise ValueError(f'Healthy recovery is not admitted: {output/"acceptance/report.json"}')
    required = {'scheduler', 'receipt_links', 'control_condition', 'causal_export'}
    if any(row['status'] != 'passed' for row in report['gates'] if row['gate'] in required):
        raise ValueError(f'Observation evidence requires completed causal receipts: {output/"acceptance/report.json"}')
    root = attempt/'run'
    temporal = load_json(root/'temporal/receipt.json')
    roles, assets = {}, {}
    blocked = forbidden_keys()
    for role in temporal['episodes']:
        source = root/'temporal'/role
        episode = load_json(source/'episode.json')
        policy = load_json(source/'camera_policy.json')
        dataset = load_dataset([source/'episode.json'], source/'sensor.json', source/'channels.json', None, root,
                               registry_path=root/'temporal/registry.json',
                               camera_timing_policies={episode['lineage']['episode_id']: policy})
        records = []
        for index in range(len(dataset)):
            window = dataset[index]
            for slot in window['observations']:
                if slot is None:
                    continue
                reference = slot.pop('rgb_asset_ref')
                checksum = episode['assets'][reference] if reference is not None else None
                slot['rgb_sha256'] = checksum
                if reference is not None:
                    assets.setdefault(checksum, []).append(str(root/reference))
            record = {'decision_ns': window['routing']['decision_ns'], 'history_mask': window['history_mask'], 'observations': window['observations']}
            if find_forbidden(record, blocked):
                raise ValueError('Observation evidence contains a forbidden model field')
            records.append(record)
        target = output/f'windows_{len(roles)}.jsonl'
        write(target, b''.join((json.dumps(row, sort_keys=True, allow_nan=False)+'\n').encode() for row in records))
        roles[role] = {'path': target.name, 'sha256': digest(target), 'decisions': len(records),
                       'episode_sha256': digest(source/'episode.json'), 'channels_sha256': digest(source/'channels.json'),
                       'camera_policy_sha256': digest(source/'camera_policy.json'), 'window_steps': dataset.window_steps}
        print(f'Observation evidence role={role} decisions={len(records)} output={target}', flush=True)
    write(output/'asset_resolver.json', (json.dumps({key: sorted(set(paths)) for key, paths in assets.items()}, sort_keys=True)+'\n').encode())
    result = {'schema': 'g2_observation_evidence_v1', 'implementation_sha256': digest(__file__),
              'loader_sha256': digest(Path(__file__).resolve().parents[1]/'temporal/dataset.py'),
              'acceptance_sha256': digest(output/'acceptance/report.json'), 'roles': roles,
              'asset_resolver_sha256': digest(output/'asset_resolver.json'), 'unique_rgb_assets': len(assets),
              'forbidden_fields': 0, 'observability_measured': False, 'observable_ns': None,
              'full_flight_verified': report['full_flight_verified'], 'scientific_acceptance': False,
              'healthy_trajectory_verified': report.get('healthy_trajectory_verified', False),
              'qualification': 'Receipt-only causal input export; no detector threshold, image decoding, scoring or observability claim; resolver and receipt routing stay outside model inputs'}
    write(output/'receipt.json', (json.dumps(result, sort_keys=True)+'\n').encode())
    print(f'Observation evidence complete roles={len(roles)} rgb_assets={len(assets)} observable_ns=None output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recovery', type=Path)
    parser.add_argument('--state-review', type=Path)
    args = parser.parse_args()
    export(args.attempt, args.output, recovery=args.recovery, state_review=args.state_review)
