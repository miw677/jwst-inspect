"""Recheck retained task-card evidence without upgrading historical scientific claims."""
import argparse
import csv
import getpass
import hashlib
import io
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

from tqdm import tqdm

BENCHMARK = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BENCHMARK/'src/temporal'), str(BENCHMARK/'src/generation')]
from portable_temporal import digest, implementation, load_json, member, write
from run_roots import refusal


def reference(path):
    """Bind a real input without copying or editing retained evidence."""
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size}


def checked_reference(ref):
    """Refuse changed bytes before following a prepared input reference."""
    if reference(ref['path']) != ref:
        raise ValueError(f'Prepared task evidence changed: {ref["path"]}')
    return Path(ref['path'])


def check_members(root, entries, label):
    """Stream every listed member and retain the checked census."""
    count, size = 0, 0
    cadence = int(os.environ.get('G2_ACCEPTANCE_PROGRESS_FILES', '500'))
    if cadence <= 0:
        raise ValueError('Acceptance progress cadence must be positive')
    for name, ref in tqdm(entries.items(), desc=label):
        path = member(root, name)
        if path.stat().st_size != int(ref['bytes']) or digest(path) != ref['sha256']:
            raise ValueError(f'Retained evidence member changed: {path}')
        count += 1
        size += path.stat().st_size
        if count % cadence == 0:
            print(f'Task evidence phase={label} verified_files={count} bytes={size}', flush=True)
    print(f'Task evidence phase={label} complete_files={count} bytes={size}', flush=True)
    return {'files': count, 'bytes': size}


def successful_job(job):
    """Keep actual accounting separate from historical notebook success."""
    job = str(job)
    if not job.isdigit():
        raise ValueError('Retained scheduler identity is not a numeric job')
    command = ['sacct', '-j', job, '--noheader', '--parsable2', '--format=JobID,State,Elapsed,ExitCode']
    text = subprocess.check_output(command, text=True)
    rows = [line.split('|') for line in text.splitlines() if line.strip()]
    if not any(row[0] == job for row in rows) or any(row[1] != 'COMPLETED' or row[3] != '0:0' for row in rows):
        raise ValueError(f'Retained job lacks successful terminal accounting: {job}: {text}')
    return {'job': job, 'command': command, 'accounting': text}


def notebook(root):
    """Verify executed cells and preserve their source and export identities."""
    root = Path(root)
    document = load_json(root/'evidence.ipynb')
    cells = [cell for cell in document['cells'] if cell['cell_type'] == 'code']
    if not cells or any(cell['execution_count'] is None or not cell['outputs'] or
                        any(out['output_type'] == 'error' for out in cell['outputs']) for cell in cells):
        raise ValueError(f'Retained notebook has missing output or an error: {root}')
    if not (root/'evidence.html').stat().st_size:
        raise ValueError(f'Retained HTML is empty: {root}')
    return {'code_cells': len(cells), 'files': {suffix: reference(root/f'evidence.{suffix}') for suffix in ('py', 'ipynb', 'html')}}


def sealed(root):
    """Verify the immutable custody census without interpreting old pending labels."""
    root = Path(root)
    receipt = load_json(root/'retention_receipt.json')
    path = member(root, receipt['manifest']['path'])
    if digest(path) != receipt['manifest']['sha256']:
        raise ValueError('Sealed manifest changed')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    entries = {row['path']: row for row in rows}
    if len(entries) != len(rows):
        raise ValueError('Sealed manifest repeats a member')
    census = check_members(root, entries, 'sealed_'+root.name)
    if census != {'files': receipt['manifested_files'], 'bytes': receipt['manifested_bytes']}:
        raise ValueError('Sealed census differs from its retention receipt')
    return receipt, {'receipt': reference(root/'retention_receipt.json'), 'manifest': reference(path), **census}


def task_cards(path):
    """Quote the live task cards so the acceptance scope is independently readable."""
    source = Path(path).read_text()
    result = {}
    for task in ('G2-16', 'G2-18'):
        marker = f'##### {task} '
        if source.count(marker) != 1:
            raise ValueError(f'Alignment must contain one task card: {task}')
        tail = source[source.index(marker):]
        text = tail.split('\n##### ', 1)[0].strip()+'\n'
        result[task] = {'text': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
    return {'alignment': reference(path), 'cards': result}


def input_paths(seal, supplement, review, portable, alignment):
    """Freeze actual proof documents and configuration before scheduling a replay."""
    return {
        'seal': Path(seal)/'retention_receipt.json',
        'supplement': Path(supplement)/'retention_receipt.json',
        'review': Path(review)/'result/receipt.json',
        'review_manifest': Path(review)/'proof_manifest.json',
        'review_proof': Path(review)/'verification.json',
        'portable': Path(portable)/'result/verification.json',
        'portable_manifest': Path(portable)/'proof_manifest.json',
        'portable_plan': Path(portable)/'result/plan.json',
        'bundle': Path(portable)/'result/recipient_bundle/bundle.json',
        'expected': Path(portable)/'result/expected.json',
        'alignment': Path(alignment),
    }


def prepare(seal, supplement, review, portable, alignment, output):
    """Prepare a metadata-only notebook without submitting it or changing any input."""
    root = Path(output).resolve()
    paths = input_paths(seal, supplement, review, portable, alignment)
    sources = [Path(__file__), BENCHMARK/'notebooks/g2_18_acceptance_review.py',
               BENCHMARK/'notebooks/g2_18_acceptance_review_requirements.txt',
               BENCHMARK/'src/temporal/execute_quality_notebook.py']
    roots = [Path(p).resolve() for p in (seal, supplement, review, portable, BENCHMARK.parent)]
    if root.exists() or refusal(root) or any(root.is_relative_to(p) or p.is_relative_to(root) for p in roots):
        raise ValueError('Acceptance attempt must be new, authorized and separate from source evidence')
    config = {'schema': 'g2_task_acceptance_preparation_v1', 'repo': str(BENCHMARK.parent),
              'inputs': {name: reference(path) for name, path in paths.items()},
              'sources': {str(p.relative_to(BENCHMARK.parent)): digest(p) for p in sources},
              'consumer': implementation(), 'classification': 'CPU metadata, serialized windows and streamed hashes; no image decoding or array work',
              'submitted': False}
    task_cards(alignment)
    root.mkdir(parents=True)
    write(root/'configuration.json', config)
    shutil.copyfile(BENCHMARK/'notebooks/g2_18_acceptance_review.py', root/'evidence.py')
    subprocess.run(['jwst-nb', 'check', str(root/'evidence.py')], check=True)
    subprocess.run(['jwst-nb', 'build', str(root/'evidence.py')], check=True)
    print(f'Task acceptance prepared attempt={root} configuration={root/"configuration.json"} submitted={False}', flush=True)
    return root


def audit(config_path, output):
    """Verify task evidence and replay its consumer while preserving incomplete delivery."""
    started = time.monotonic()
    job = os.environ['SLURM_JOB_ID']
    config = load_json(config_path)
    repo, output = Path(config['repo']), Path(output).resolve()
    if config['schema'] != 'g2_task_acceptance_preparation_v1' or repo.resolve() != BENCHMARK.parent:
        raise ValueError('Task acceptance configuration belongs to another checkout')
    for name, checksum in config['sources'].items():
        if digest(member(repo, name)) != checksum:
            raise ValueError(f'Task acceptance source changed after preparation: {name}')
    if config['consumer'] != implementation():
        raise ValueError('Prepared consumer source changed')
    inputs = {name: checked_reference(ref) for name, ref in config['inputs'].items()}
    if output.exists() or refusal(output) or any(output.is_relative_to(p.parent) or p.parent.is_relative_to(output) for p in inputs.values()):
        raise ValueError('Acceptance output must be fresh and separate from retained inputs')
    output.mkdir(parents=True)
    write(output/'task-cards.json', task_cards(inputs['alignment']))
    phases = {}
    phase = time.monotonic()
    original, original_proof = sealed(inputs['seal'].parent)
    supplement, supplement_proof = sealed(inputs['supplement'].parent)
    if original['schema'] != 'g2-16-retention-seal-v1' or supplement['schema'] != 'g2-16-pdf-supplement-seal-v1':
        raise ValueError('G2-16 custody receipt schema differs')
    if Path(supplement['parent_record']['path']).resolve() != inputs['seal'].parent or supplement['parent_record']['receipt_sha256'] != digest(inputs['seal']):
        raise ValueError('PDF supplement is unrelated to the retained handoff')
    if not all(supplement['acceptance'][name] is True for name in ('pdf_exported', 'pdf_visual_reviewed', 'retention_verified')):
        raise ValueError('PDF supplement lacks completed export and custody')
    handoff_root = inputs['seal'].parent/'handoff'
    handoff = load_json(handoff_root/'result/package/handoff.json')
    handoff_proof = load_json(handoff_root/'result/receipt.json')
    for prefix, values in ((BENCHMARK, handoff['contracts']), (repo, handoff_proof['sources'])):
        for name, checksum in values.items():
            if digest(member(prefix, name)) != checksum:
                raise ValueError(f'G2-16 retained implementation or contract changed: {name}')
    required = {'field_sources_units_permissions_and_scopes': 'verified_specification',
                'mission_priors_and_target_switch': 'verified_default_profile',
                'recorded_inference_privilege_and_causality': 'verified_retained_run',
                'camera_inspector_environment_target_inventory': 'verified_retained_run',
                'prospective_native_inference_guard': 'verified_bounded_native_run'}
    actual = {row['criterion']: row['status'] for row in handoff['acceptance']}
    guard = handoff['native_guard']
    if any(actual.get(key) != value for key, value in required.items()) or guard['forbidden_fields'] != 0 or guard['premature_calls'] != 0:
        raise ValueError('G2-16 specification or inference-boundary evidence failed')
    g216 = {'sealed_record': original_proof, 'pdf_supplement': supplement_proof, 'criteria': actual,
            'notebook': notebook(handoff_root), 'accounting': successful_job(handoff_proof['job_id']),
            'pdf_accounting': successful_job(supplement['scheduler']['job']),
            'source_contracts_match_current': True, 'specification_evidence_verified': True,
            'whole_controller_observation_only': False, 'physical_sensor_calibration': False}
    phases['g2_16_sealed_s'] = time.monotonic()-phase
    write(output/'g2-16.json', g216)
    phase = time.monotonic()
    review_root, portable_root = inputs['review_manifest'].parent, inputs['portable_manifest'].parent
    review = load_json(inputs['review'])
    review_proof, portable = load_json(inputs['review_proof']), load_json(inputs['portable'])
    for path in (inputs['review_manifest'], inputs['portable_manifest']):
        check_members(path.parent, load_json(path), 'proof_'+path.parent.name)
    if digest(inputs['review'].parent/'manifest.json') != review_proof['review_manifest_sha256']:
        raise ValueError('Temporal review member manifest differs from its executed proof')
    if review['schema'] != 'g2_18_temporal_review_v1' or not review['collection_leakage_check_passed'] or not review['factorial_event_windows_verified']:
        raise ValueError('Temporal review lacks verified causal collection or event coverage')
    if portable['schema'] != 'g2_18_portable_proof_v1' or portable['implementation'] != implementation() or not portable['fresh_process_verified']:
        raise ValueError('Portable proof lacks a source-compatible recipient execution')
    plan = load_json(inputs['portable_plan'])
    if digest(inputs['review']) != plan['review_sha256'] or digest(inputs['portable_plan']) != portable['plan_sha256']:
        raise ValueError('Portable plan belongs to different review evidence')
    if digest(inputs['expected']) != portable['expected_sha256'] or digest(inputs['bundle']) != portable['bundle_manifest_sha256']:
        raise ValueError('Portable expected windows or bundle differs from its proof')
    bundle = load_json(inputs['bundle'])
    if bundle['review_sha256'] != digest(inputs['review']) or bundle['plan_sha256'] != digest(inputs['portable_plan']):
        raise ValueError('Portable bundle provenance differs from the verified review plan')
    current_sources = {name: digest(member(repo, name)) for name in review_proof['sources']}
    historical = {'original': review_proof['sources'], 'current': current_sources,
                  'changed': sorted(name for name, checksum in review_proof['sources'].items() if current_sources[name] != checksum),
                  'scope': 'Historical producer evidence; current consumer hashes match separately; no new native source equivalence claim'}
    write(output/'producer-source-comparison.json', historical)
    phases['g2_18_proofs_s'] = time.monotonic()-phase
    phase = time.monotonic()
    denied = sorted(set([*plan['producer_roots'], str(inputs['review'].parent), str(inputs['portable'].parent/'producer_bundle')]))
    command = [sys.executable, '-B', str(BENCHMARK/'src/temporal/portable_temporal.py'),
               '--bundle', str(inputs['bundle'].parent), '--manifest-sha256', portable['bundle_manifest_sha256'],
               '--expected', str(inputs['expected']), '--output', str(output/'recipient.json')]
    for path in denied:
        command.extend(['--deny-root', path])
    write(output/'receiver-command.json', {'command': command, 'account': getpass.getuser(), 'denied_roots': denied})
    print(f'Recipient replay start streams={portable["streams"]} windows={portable["windows"]} job={job} log={output/"receiver.log"}', flush=True)
    with (output/'receiver.log').open('x') as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT, cwd=output)
    recipient = load_json(output/'recipient.json')
    if not recipient['matched_original'] or recipient['process_id'] == os.getpid() or recipient['streams'] != load_json(inputs['expected']):
        raise ValueError('Fresh recipient did not reproduce every retained window')
    if recipient['job'] != job or recipient['denied_producer_roots'] != len(denied):
        raise ValueError('Recipient execution or producer-read denial differs from the planned replay')
    if len(recipient['streams']) != review['episodes'] or sum(row['windows'] for row in recipient['streams'].values()) != review['decisions']:
        raise ValueError('Recipient stream or window census differs from the original review')
    phases['recipient_replay_s'] = time.monotonic()-phase
    events, residuals = [], {}
    for condition in review['conditions']:
        case = condition['case']
        path = member(inputs['review'].parent, condition['flight_report']).parent/'sources/run/audit/summary.json'
        operating = load_json(path)
        if not operating['native_policy_executed'] or not operating['proxy_residuals_passed'] or not operating['retrospective_policy_passed']:
            raise ValueError(f'Conditional timing or residual evidence is incomplete: {case}')
        residuals[case] = {'source': reference(path), 'native_policy_executed': True, 'proxy_residuals_passed': True,
                           'continuous_motion_envelope_proven': operating['continuous_motion_envelope_proven'],
                           'sensor_calibrated': operating['sensor_calibrated']}
        for role in condition['roles']:
            if role['timing_budget']['status'] != 'frozen' or role['timing_budget']['max_age_ns'] <= 0:
                raise ValueError('Selected stream lacks a frozen positive sensor budget')
            for event in role['events']['events']:
                events.append({'case': case, 'role': role['role'], 'event_id': event['event_id'], 'onset_ns': event['onset_ns'],
                               'observable_ns': event['observable_ns'], 'observable_status': 'unmeasured' if event['observable_ns'] is None else 'recorded_in_original_evidence'})
    checks = {'g2_16_specification_and_guard': True, 'g2_16_existing_export_and_custody': True,
              'g2_18_temporal_pilot_and_event_coverage': True, 'g2_18_conditional_timing_and_residuals': True,
              'g2_18_current_consumer_replay': True}
    pending = {'g2_18_observable_time_measurement': True,
               'independent_human_recipient': True, 'g2_18_pdf_export_and_sealed_custody': True}
    if config['consumer'] != implementation() or any(digest(member(repo, name)) != checksum for name, checksum in config['sources'].items()):
        raise ValueError('Acceptance implementation changed during verification')
    for ref in config['inputs'].values():
        checked_reference(ref)
    report = {'schema': 'g2_task_acceptance_review_v1', 'job': job, 'account': getpass.getuser(), 'checks': checks,
              'pending': pending, 'task_accepted': False, 'complete_delivery': False,
              'episodes': review['episodes'], 'windows': review['decisions'], 'events': events, 'residuals': residuals,
              'g2_18_review_notebook': notebook(review_root), 'g2_18_review_accounting': successful_job(review['job']),
              'g2_18_portable_notebook': notebook(portable_root), 'g2_18_portable_accounting': successful_job(portable['job']),
              'inputs': config['inputs'], 'implementation': config['sources'], 'consumer': implementation(),
              'recipient': reference(output/'recipient.json'), 'producer_comparison': reference(output/'producer-source-comparison.json'),
              'phases': phases, 'elapsed_s': time.monotonic()-started, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'separate_claims': ['full factorial mission trajectories', 'physical calibration', 'continuous collision safety',
                                  'controller mission success', 'whole-controller observation-only behavior', 'detector fitting and rendered-damage detectability'],
              'observable_time_unmeasured_events': sum(row['observable_ns'] is None for row in events),
              'qualification': 'Retained specification and conditional temporal-pilot evidence with a fresh consumer replay; this audit has no observability or new custody acceptance interface; preserve unmeasured observability and delivery gaps; no merge approval'}
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['criterion', 'status'])
    writer.writerows((name, 'verified') for name in checks)
    writer.writerows((name, 'pending' if value else 'not_pending') for name, value in pending.items())
    (output/'acceptance.csv.tmp').write_text(stream.getvalue())
    (output/'acceptance.csv.tmp').replace(output/'acceptance.csv')
    write(output/'receipt.json', report)
    write(output/'manifest.json', {str(p.relative_to(output)): {'sha256': digest(p), 'bytes': p.stat().st_size} for p in sorted(output.rglob('*')) if p.is_file()})
    print(f'Task acceptance review verified={all(checks.values())} windows={report["windows"]} pending={pending} receipt={output/"receipt.json"}', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--supplement', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--portable', type=Path, required=True)
    parser.add_argument('--alignment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.seal, args.supplement, args.review, args.portable, args.alignment, args.output)
