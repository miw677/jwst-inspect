"""Verify retained factorial episodes for recipient review without rerunning physics."""
import argparse
from collections import Counter
import copy
import csv
import io
import os
from pathlib import Path
import shutil
import sys
import time

import jsonschema

from dataset import audit_splits, load_dataset, registry_assignments, validate_episode, verify_reference
from handoff import digest, install, load_json
from native_temporal import export
from validate_g2_16_contract import find_forbidden, forbidden_keys

sys.path.insert(0, str(Path(__file__).parents[1]/'experiments'))
from flight_acceptance import run as flight_report, write
from run_roots import refusal


def refuse(name, operation):
    """Record an actual metadata validator refusal without claiming a new simulation."""
    try:
        operation()
    except (ValueError, jsonschema.ValidationError) as error:
        print(f'Temporal review refusal={name} reason={error}', flush=True)
        return {'check': name, 'rejected': True, 'error': str(error)}
    raise AssertionError(f'Temporal review accepted invalid metadata: {name}')


def inspect_role(root, temporal, role):
    """Open a complete real episode with the same strict policy used at acquisition."""
    directory = temporal/role
    episode = load_json(directory/'episode.json')
    policy = load_json(directory/'camera_policy.json')
    dataset = load_dataset([directory/'episode.json'], directory/'sensor.json', directory/'channels.json', None, root,
                           registry_path=temporal/'registry.json', camera_timing_policies={episode['lineage']['episode_id']: policy})
    decisions = Counter()
    missing = Counter()
    fields = forbidden_keys()
    cadence = int(os.environ.get('G2_18_REVIEW_PROGRESS_STEPS', '500'))
    if cadence <= 0:
        raise ValueError('Review progress cadence must be positive')
    for index in range(len(dataset)):
        window = dataset[index]
        if find_forbidden(window['observations'], fields):
            raise ValueError('Forbidden field reached a temporal observation')
        if window['history_mask'] != [slot is not None for slot in window['observations']]:
            raise ValueError('History mask differs from the retained window')
        latest = window['observations'][-1]
        if set(latest) != {'rgb_asset_ref', 'rgb_valid', 'telemetry'}:
            raise ValueError('Unexpected observation fields')
        decisions['windows'] += 1
        decisions['rgb_available' if latest['rgb_valid'] else 'rgb_unavailable'] += 1
        for name, reading in latest['telemetry'].items():
            if not reading['valid']:
                if reading['values'] is not None:
                    raise ValueError('Missing telemetry was filled with values')
                missing[name] += 1
        if index % cadence == 0:
            print(f'Temporal review role={role} window={index} total={len(dataset)}', flush=True)
    sensor, channels = load_json(directory/'sensor.json'), load_json(directory/'channels.json')
    splits = registry_assignments(load_json(temporal/'registry.json'), {'path': str((temporal/'registry.json').relative_to(root)), 'sha256': digest(temporal/'registry.json')})
    altered = copy.deepcopy(episode)
    sample = next(row for row in altered['telemetry']['samples'] if row['arrival_ns'] is not None)
    sample['arrival_ns'] = sample['acquisition_ns'] - 1
    refusals = [refuse('arrival_before_acquisition', lambda: validate_episode(altered, sensor, channels, splits))]
    changed = copy.deepcopy(episode)
    changed['lineage']['split'] = 'test' if episode['lineage']['split'] != 'test' else 'train'
    refusals.append(refuse('changed_split', lambda: validate_episode(changed, sensor, channels, splits)))
    ref = copy.deepcopy(episode['provenance']['sensor_reference'])
    ref['sha256'] = '0'*len(ref['sha256'])
    refusals.append(refuse('changed_source_hash', lambda: verify_reference(ref, root)))
    return episode, {'role': role, 'episode_id': episode['lineage']['episode_id'], 'split': episode['lineage']['split'],
                     'renderer': episode['lineage']['renderer'], **decisions, 'missing_telemetry': dict(missing),
                     'timing_budget': episode['provenance']['timing_budget'], 'dynamics': episode['provenance']['dynamics'],
                     'target_frame': episode['provenance']['target_frame'], 'events': episode['labels'],
                     'limitations': episode['provenance']['limitations'], 'refusals': refusals}


def preserve_payload(original, corrected):
    """Allow only stream identity changes and equivalent relocated provenance references."""
    expected = copy.deepcopy(original)
    before, after = original['lineage']['episode_id'], corrected['lineage']['episode_id']
    expected['lineage'].update(episode_id=after, renderer_pair_id=after)
    for packet in expected['packets']:
        packet['temporal']['episode_id'] = after
        for section, fields in (('camera_observation', ('image_id',)), ('pose_estimate', ('estimate_id', 'source_image_id'))):
            for name in fields:
                value = packet[section][name]
                if value.startswith(before+'/unavailable/'):
                    packet[section][name] = after+value[len(before):]
    for name in ('scene', 'sensor_reference'):
        expected['provenance'][name]['path'] = corrected['provenance'][name]['path']
    expected['provenance']['timing_budget']['evidence']['path'] = corrected['provenance']['timing_budget']['evidence']['path']
    if expected != corrected:
        raise ValueError('Corrected export changed data beyond stream identity or equal-hash reference locations')


def review(attempts, output, export_name):
    """Re-export explicitly selected native cases and retain their qualified review evidence."""
    output = Path(output).resolve()
    attempts = [Path(path).resolve() for path in attempts]
    if not attempts or len(set(attempts)) != len(attempts):
        raise ValueError('Supply distinct retained attempts')
    if Path(export_name).name != export_name or export_name in ('.', '..'):
        raise ValueError('Export name must be one fresh directory name')
    if refusal(output) or output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in attempts):
        raise ValueError('Review output must be new, authorized and separate from source attempts')
    for attempt in attempts:
        destination = attempt/'run'/export_name
        if refusal(destination) or destination.exists():
            raise ValueError(f'Re-export must use a new authorized destination: {destination}')
    output.mkdir(parents=True)
    started = time.monotonic()
    reviewed, episodes, originals, cases = [], [], [], set()
    cohort = None
    for attempt in attempts:
        label = attempt.parent.name
        report = flight_report(attempt, output/label/'flight')
        gates = {row['gate']: row['status'] for row in report['gates']}
        if any(gates.get(name) != 'passed' for name in ('scheduler', 'executed_notebook', 'receipt_links', 'causal_export', 'control_condition')):
            raise ValueError(f'Retained attempt lacks accepted temporal source evidence: {attempt}')
        control = report['condition']
        identity = {key: control[key] for key in ('cohort', 'family_id', 'split', 'plan_sha256', 'registry_sha256')}
        if (cohort is not None and cohort != identity) or control['case'] in cases:
            raise ValueError('Selected conditions differ in enrollment or repeat a condition')
        cohort = identity
        cases.add(control['case'])
        original = load_json(attempt/'run/temporal/receipt.json')
        for ref in original['episodes'].values():
            originals.append(load_json(verify_reference(ref, attempt/'run')))
        temporal = attempt/'run'/export_name
        receipt = export(attempt/'run/native', temporal)
        roles = []
        for role in receipt['episodes']:
            episode, result = inspect_role(attempt/'run', temporal, role)
            preserve_payload(load_json(verify_reference(original['episodes'][role], attempt/'run')), episode)
            episodes.append(episode)
            roles.append(result)
        if sum(row['windows'] for row in roles) != original['decisions']:
            raise ValueError('Re-export changed the original decision census')
        shutil.copytree(temporal, output/label/'temporal')
        reviewed.append({'case': control['case'], 'job': report['job_id'], 'roles': roles,
                         'original_temporal_receipt': {'path': str(attempt/'run/temporal/receipt.json'), 'sha256': digest(attempt/'run/temporal/receipt.json')},
                         'new_temporal_receipt': {'path': str(temporal/'receipt.json'), 'sha256': digest(temporal/'receipt.json')},
                         'full_flight_verified': report['full_flight_verified'], 'scientific_acceptance': report['scientific_acceptance'],
                         'event_window_verified': all(gates.get(name) == 'passed' for name in ('native_execution', 'role_completeness', 'event_coverage', 'count_agreement', 'damage_restoration', 'state_consistency')),
                         'flight_report': f'{label}/flight/report.json', 'flight_report_sha256': digest(output/label/'flight/report.json')})
        print(f'Temporal condition verified case={control["case"]} roles={len(roles)} decisions={receipt["decisions"]}', flush=True)
    if cases != set(control['expected_cases']):
        raise ValueError('Review must include every enrolled factorial condition')
    audit_splits(episodes)
    prior_ids = [(row['lineage']['episode_id'], row['lineage']['renderer']) for row in originals]
    collision = len(set(prior_ids)) != len(prior_ids)
    original_check = refuse('original_duplicate_streams', lambda: audit_splits(originals)) if collision else None
    duplicate = refuse('repeated_condition_stream', lambda: audit_splits(episodes+[episodes[0]]))
    windows_verified = all(row['event_window_verified'] for row in reviewed)
    checks = [
        ('episode_schema_and_loader', 'verified', 'All selected retained episodes pass the current file loader and original strict camera policies.'),
        ('factorial_stream_identity', 'verified', 'Distinct condition streams retain their original shared family, ancestry and split.'),
        ('past_only_windows_and_masks', 'verified', 'The complete decision census retains native selections and explicit missingness.'),
        ('conditional_timing_and_dynamics_provenance', 'verified_with_limits', 'Frozen run-specific policies and dynamics sources are retained; no physical calibration claim.'),
        ('sensor_residual_analysis', 'retained_evidence', 'Each flight snapshot retains its source-bound operating audit; GPU residuals are not recomputed here.'),
        ('factorial_event_windows', 'verified' if windows_verified else 'pending', 'Retained condition reports verify before/during/after coverage, enrolled counts and restoration; mission and observability outcomes remain separate.' if windows_verified else 'Read each condition flight report for missing onset/end coverage and mission outcome.'),
        ('observable_time_labels', 'pending', 'Unknown observable times remain null; event onset is not detectability.'),
        ('recipient_execution', 'pending', 'The producing account verified loading; an independent recipient has not run this package.'),
        ('standard_export_and_custody', 'pending', 'This is working review evidence and requires its own supported PDF and custody process.'),
    ]
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['criterion', 'status', 'detail'])
    writer.writerows(checks)
    write(output/'acceptance.csv', stream.getvalue().encode())
    result = {'schema': 'g2_18_temporal_review_v1', 'task': 'G2-18', 'job': os.environ.get('SLURM_JOB_ID'),
              'cohort': cohort, 'conditions': reviewed, 'episodes': len(episodes),
              'decisions': sum(len(row['packets']) for row in episodes), 'collection_leakage_check_passed': True,
              'factorial_event_windows_verified': windows_verified,
              'original_stream_collision': collision, 'original_refusal': original_check, 'duplicate_refusal': duplicate,
              'review_ready': True, 'task_accepted': False, 'recipient_execution_verified': False,
              'sealed_custody': False, 'elapsed_s': time.monotonic()-started,
              'qualification': 'Complete retained metadata and hash verification; original native runs and limitations are preserved. Copied episodes retain source-root-relative dependencies and are evidence snapshots, not a portable training dataset.'}
    install(output/'receipt.json', result)
    install(output/'manifest.json', {str(p.relative_to(output)): {'sha256': digest(p), 'bytes': p.stat().st_size} for p in sorted(output.rglob('*')) if p.is_file()})
    for path in [output, *output.rglob('*')]:
        path.chmod(path.stat().st_mode | (0o050 if path.is_dir() else 0o040))
    print(f'Temporal review complete episodes={result["episodes"]} decisions={result["decisions"]} accepted={result["task_accepted"]} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', action='append', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--export-name', required=True)
    args = parser.parse_args()
    review(args.attempt, args.output, args.export_name)
