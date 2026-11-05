"""Bind a complete portable replay to the actual recipient and scheduler account."""
import argparse
import getpass
import importlib.metadata
import math
import os
from pathlib import Path
import pwd
import re
import resource
import shlex
import shutil
import subprocess
import sys
import time

from g2_18_acceptance_review import BENCHMARK, checked_reference, digest, implementation, load_json, notebook, reference, refusal, write


def account():
    """Use the kernel identity and refuse misleading environment account names."""
    uid = os.getuid()
    name = pwd.getpwuid(uid).pw_name
    if os.geteuid() != uid or getpass.getuser() != name or os.environ.get('USER') != name:
        raise ValueError('Recipient effective, login and environment identities disagree')
    return {'uid': uid, 'account': name}


def accounting(job, completed=False):
    """Read the scheduler owner without substituting a claimed identity."""
    job = str(job)
    if not job.isdigit():
        raise ValueError('Recipient accounting requires a numeric scheduler identity')
    command = ['sacct', '-j', job, '--noheader', '--parsable2', '--format=JobID,User,State,ExitCode,ElapsedRaw,AllocCPUS,ReqMem']
    text = subprocess.check_output(command, text=True)
    rows = [line.split('|') for line in text.splitlines() if line.strip()]
    roots = [row for row in rows if row[0] == job]
    if len(roots) != 1 or not roots[0][1]:
        raise ValueError(f'Scheduler ownership is unavailable or ambiguous: {job}')
    if completed and (not any(row[0] == job+'.batch' for row in rows) or any(row[2:4] != ['COMPLETED', '0:0'] for row in rows)):
        raise ValueError(f'Recipient job is not successfully complete: {text}')
    return {'job': job, 'account': roots[0][1], 'state': roots[0][2], 'elapsed_s': int(roots[0][4]),
            'cpus': int(roots[0][5]), 'memory': roots[0][6], 'command': command, 'raw': text}


def live_allocation(job):
    """Read the controller's live state and numeric owner before consumer execution."""
    job = str(job)
    if not job.isdigit():
        raise ValueError('Live recipient allocation requires a numeric scheduler identity')
    command = ['scontrol', 'show', 'job', '-o', job]
    text = subprocess.check_output(command, text=True)
    fields = {}
    for name in ('JobId', 'UserId', 'JobState'):
        values = re.findall(r'(?:^|\s)'+name+r'=([^\s]+)', text)
        if len(values) != 1:
            raise ValueError(f'Controller field is absent or ambiguous: {name}: {text}')
        fields[name] = values[0]
    owner = re.fullmatch(r'([^()]+)\(([0-9]+)\)', fields['UserId'])
    if fields['JobId'] != job or owner is None:
        raise ValueError(f'Controller job or owner identity is malformed: {text}')
    return {'job': job, 'account': owner.group(1), 'uid': int(owner.group(2)),
            'state': fields['JobState'], 'command': command, 'raw': text}


def sources():
    """Bind the wrapper and notebook separately from the unchanged portable consumer."""
    paths = [Path(__file__), BENCHMARK/'src/validation/g2_18_acceptance_review.py', BENCHMARK/'notebooks/g2_18_recipient_review.py',
             BENCHMARK/'notebooks/g2_18_recipient_review_requirements.txt',
             BENCHMARK/'src/temporal/execute_quality_notebook.py']
    return {str(path.relative_to(BENCHMARK.parent)): digest(path) for path in paths}


def checked_config(path):
    """Refuse changed source or reference bytes before starting any replay."""
    config = load_json(path)
    if config['schema'] != 'g2_18_recipient_preparation_v1' or Path(config['repo']).resolve() != BENCHMARK.parent:
        raise ValueError('Recipient preparation belongs to a different implementation checkout')
    if config['sources'] != sources() or config['consumer'] != implementation():
        raise ValueError('Recipient source changed after preparation')
    for name, version in config['environment'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f'Recipient environment changed after preparation: {name}')
    for value in config['inputs'].values():
        checked_reference(value)
    return config


def prepare(portable, output, expected_recipient, self_verification=False):
    """Build a source-bound notebook and measured CPU command without submitting it."""
    owner = account()
    expected_uid = pwd.getpwnam(expected_recipient).pw_uid
    if owner != {'uid': expected_uid, 'account': expected_recipient}:
        raise ValueError(f'Recipient preparation requires account={expected_recipient} uid={expected_uid}; detected={owner}')
    portable, output = Path(portable).resolve(), Path(output).resolve()
    if output.exists() or refusal(output) or output.is_relative_to(portable) or portable.is_relative_to(output):
        raise ValueError('Recipient attempt must be new, authorized and outside the producer proof')
    inputs = {name: reference(portable/'result'/name) for name in ('verification.json', 'plan.json', 'expected.json')}
    inputs['bundle.json'] = reference(portable/'result/recipient_bundle/bundle.json')
    proof, plan = load_json(inputs['verification.json']['path']), load_json(inputs['plan.json']['path'])
    if proof['schema'] != 'g2_18_portable_proof_v1' or not proof['fresh_process_verified'] or proof['implementation'] != implementation():
        raise ValueError('Recipient proof lacks an unchanged verified consumer')
    environment = {name: importlib.metadata.version(name) for name in proof['environment']}
    if environment != proof['environment']:
        raise ValueError('Recipient environment differs from the pinned portable proof')
    environment['jupytext'] = importlib.metadata.version('jupytext')
    for key, field in [('bundle.json', 'bundle_manifest_sha256'), ('plan.json', 'plan_sha256'), ('expected.json', 'expected_sha256')]:
        if inputs[key]['sha256'] != proof[field]:
            raise ValueError(f'Portable proof input changed: {key}')
    producer = accounting(proof['job'], completed=True)
    if owner['account'] == producer['account'] and not self_verification:
        raise ValueError('Independent recipient requires another account; use --self-verification only for a labelled producer check')
    expected = load_json(inputs['expected.json']['path'])
    if len(expected) != proof['streams'] or sum(row['windows'] for row in expected.values()) != proof['windows']:
        raise ValueError('Prepared window census differs from the original portable proof')
    config = {'schema': 'g2_18_recipient_preparation_v1', 'repo': str(BENCHMARK.parent), 'inputs': inputs,
              'sources': sources(), 'consumer': implementation(), 'prepared_by': owner, 'producer': producer,
              'expected_recipient': {'uid': expected_uid, 'account': expected_recipient},
              'environment': environment,
              'self_verification': bool(self_verification), 'denied_producer_roots': plan['producer_roots'],
              'classification': 'CPU metadata, file hashes and complete serialized windows; no image decoding or array work'}
    output.mkdir(parents=True)
    write(output/'configuration.json', config)
    shutil.copyfile(BENCHMARK/'notebooks/g2_18_recipient_review.py', output/'evidence.py')
    subprocess.run(['jwst-nb', 'check', str(output/'evidence.py')], check=True)
    subprocess.run(['jwst-nb', 'build', str(output/'evidence.py')], check=True)
    headroom = float(os.environ.get('G2_RECIPIENT_WALL_HEADROOM', '3'))
    if not math.isfinite(headroom) or headroom <= 1:
        raise ValueError('Recipient scheduler headroom must exceed the measured duration')
    wall_minutes = math.ceil(producer['elapsed_s']*headroom/60)
    environment = {'G2_RECIPIENT_REPO': str(BENCHMARK.parent), 'G2_RECIPIENT_ATTEMPT': str(output),
                   'RUN_MODE': 'full', 'PYTHONDONTWRITEBYTECODE': '1'}
    command = [sys.executable, '-B', str(BENCHMARK/'src/temporal/execute_quality_notebook.py'), str(output/'evidence.ipynb')]
    batch = '#!/bin/bash\nset -euo pipefail\n'+'\n'.join(f'export {key}={shlex.quote(value)}' for key, value in environment.items())+'\n'+shlex.join(command)+'\n'
    (output/'job.sbatch').write_text(batch)
    memory = producer['memory']
    if memory.endswith('n'):
        memory = memory[:-1]
    if not memory or not memory[:-1].isdigit() or memory[-1] not in 'KMG':
        raise ValueError(f'Prior CPU memory request is not a supported per-node quantity: {producer["memory"]}')
    submit = ['sbatch', '--parsable', '--partition=cpu', f'--cpus-per-task={producer["cpus"]}', f'--mem={memory}',
              f'--time={wall_minutes}', '--job-name=g2-recipient', f'--chdir={BENCHMARK.parent}',
              f'--output={output}/notebook.log', str(output/'job.sbatch')]
    write(output/'submission.json', {'command': submit, 'environment': environment, 'submitted': False,
          'batch': reference(output/'job.sbatch'), 'configuration': reference(output/'configuration.json'),
          'sizing': {'source': 'prior_probe:'+inputs['verification.json']['path'], 'accounting': producer,
                     'expected_s': producer['elapsed_s'], 'scheduler_headroom': headroom, 'time_minutes': wall_minutes,
                     'reason': config['classification']}})
    print(f'Recipient prepared account={owner["account"]} producer={producer["account"]} self_verification={self_verification} windows={proof["windows"]} attempt={output} submit={shlex.join(submit)}', flush=True)
    return output


def replay(attempt):
    """Execute every retained window and preserve the real receiving account."""
    started, owner = time.monotonic(), account()
    attempt = Path(attempt).resolve()
    config = checked_config(attempt/'configuration.json')
    if config['prepared_by'] != owner or config['expected_recipient'] != owner:
        raise ValueError('Recipient preparation and execution accounts differ')
    current = live_allocation(os.environ['SLURM_JOB_ID'])
    write(attempt/'live-allocation.json', current)
    if current['account'] != owner['account'] or current['uid'] != owner['uid'] or current['state'] != 'RUNNING':
        raise ValueError(f'Recipient live allocation differs from kernel identity: detected={current} expected={owner}')
    producer = accounting(config['producer']['job'], completed=True)
    if producer['account'] != config['producer']['account']:
        raise ValueError('Producer scheduler identity changed')
    independent = owner['account'] != producer['account']
    if not independent and not config['self_verification']:
        raise ValueError('Producer execution cannot qualify as an independent recipient')
    output = attempt/'result'
    if output.exists() or refusal(output):
        raise ValueError('Recipient result must be a fresh authorized directory')
    output.mkdir()
    bundle = Path(config['inputs']['bundle.json']['path']).parent
    command = [sys.executable, '-B', str(BENCHMARK/'src/temporal/portable_temporal.py'), '--bundle', str(bundle),
               '--manifest-sha256', config['inputs']['bundle.json']['sha256'], '--expected', config['inputs']['expected.json']['path'],
               '--output', str(output/'recipient.json')]
    for root in config['denied_producer_roots']:
        command.extend(['--deny-root', root])
    write(output/'command.json', {'command': command})
    print(f'Recipient replay start job={current["job"]} account={owner["account"]} producer={producer["account"]} output={output}', flush=True)
    with (output/'consumer.log').open('x') as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    child = load_json(output/'recipient.json')
    expected = load_json(config['inputs']['expected.json']['path'])
    if child['streams'] != expected or not child['matched_original'] or child['process_id'] == os.getpid():
        raise ValueError('Fresh recipient did not match all original serialized windows')
    if child['job'] != current['job'] or child['denied_producer_roots'] != len(config['denied_producer_roots']):
        raise ValueError('Fresh recipient lost scheduler or producer-read restrictions')
    checked_config(attempt/'configuration.json')
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = {'schema': 'g2_18_account_recipient_execution_v1', 'job': current['job'], 'receiver': owner,
              'producer': producer, 'scheduler_at_execution': current, 'self_verification': config['self_verification'],
              'different_account': independent, 'independent_account_qualified': False, 'terminal_verification_required': True,
              'configuration': reference(attempt/'configuration.json'), 'consumer_receipt': reference(output/'recipient.json'),
              'live_allocation': reference(attempt/'live-allocation.json'),
              'command': reference(output/'command.json'), 'consumer_log': reference(output/'consumer.log'),
              'windows': sum(row['windows'] for row in expected.values()), 'streams': len(expected),
              'elapsed_s': time.monotonic()-started, 'peak_rss_kib': usage.ru_maxrss,
              'task_accepted': False, 'sealed_custody': False, 'scientific_acceptance': False}
    write(output/'execution.json', result)
    print(f'Recipient replay complete windows={result["windows"]} elapsed_s={result["elapsed_s"]} different_account={independent} terminal_verification_required={True}', flush=True)
    return result


def finalize(attempt, output):
    """Qualify another account only after successful full notebook and terminal accounting."""
    import jupytext
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    if output.exists() or refusal(output) or output.is_relative_to(attempt):
        raise ValueError('Final receipt must be new, authorized and outside the executed attempt')
    config = checked_config(attempt/'configuration.json')
    execution_path = attempt/'result/execution.json'
    run = load_json(execution_path)
    if run['schema'] != 'g2_18_account_recipient_execution_v1' or run['configuration'] != reference(attempt/'configuration.json'):
        raise ValueError('Recipient execution configuration changed')
    for name in ('consumer_receipt', 'consumer_log', 'command', 'live_allocation'):
        checked_reference(run[name])
    live = load_json(run['live_allocation']['path'])
    if live != run['scheduler_at_execution'] or live['job'] != run['job'] or live['state'] != 'RUNNING' or any(live[key] != run['receiver'][key] for key in ('account', 'uid')):
        raise ValueError('Retained live allocation differs from the actual receiver execution')
    completed = accounting(run['job'], completed=True)
    if completed['account'] != run['receiver']['account'] or run['receiver'] != config['prepared_by'] or run['receiver'] != config['expected_recipient']:
        raise ValueError('Final recipient identity differs from scheduler or preparation')
    if pwd.getpwuid(run['receiver']['uid']).pw_name != completed['account']:
        raise ValueError('Recorded recipient UID does not map to the scheduler account')
    proof = notebook(attempt)
    authored = jupytext.read(attempt/'evidence.py', fmt='py:percent')
    executed = load_json(attempt/'evidence.ipynb')
    actual = [cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source']) for cell in executed['cells']]
    if [cell['source'] for cell in authored.cells] != actual or digest(attempt/'evidence.py') != config['sources']['benchmark/notebooks/g2_18_recipient_review.py']:
        raise ValueError('Recipient notebook source parity failed')
    child = load_json(run['consumer_receipt']['path'])
    if child['streams'] != load_json(config['inputs']['expected.json']['path']) or not child['matched_original']:
        raise ValueError('Final recipient windows differ from their frozen expected fingerprints')
    if child['manifest_sha256'] != config['inputs']['bundle.json']['sha256'] or child['job'] != completed['job'] or child['denied_producer_roots'] != len(config['denied_producer_roots']):
        raise ValueError('Final recipient identity or producer-read restriction changed')
    if run['windows'] != sum(row['windows'] for row in child['streams'].values()) or run['streams'] != len(child['streams']):
        raise ValueError('Final recipient census differs from the complete window fingerprints')
    independent = completed['account'] != config['producer']['account'] and not config['self_verification']
    result = {'schema': 'g2_18_account_recipient_verification_v1', 'independent_account_qualified': independent,
              'execution_verified': True, 'self_verification': config['self_verification'], 'accounting': completed,
              'execution': reference(execution_path), 'notebook': proof, 'configuration': reference(attempt/'configuration.json'),
              'bundle_manifest_sha256': config['inputs']['bundle.json']['sha256'], 'windows': run['windows'], 'streams': run['streams'],
              'task_accepted': False, 'scientific_acceptance': False, 'sealed_custody': False,
              'qualification': 'Complete source-compatible loader replay by the recorded scheduler account; no scientific or merge approval'}
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, result)
    print(f'Recipient terminal verified job={run["job"]} account={completed["account"]} independent_account_qualified={independent} output={output}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--portable', required=True, type=Path)
    prep.add_argument('--output', required=True, type=Path)
    prep.add_argument('--expected-recipient', required=True)
    prep.add_argument('--self-verification', action='store_true')
    finish = commands.add_parser('finalize')
    finish.add_argument('--attempt', required=True, type=Path)
    finish.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.portable, args.output, args.expected_recipient, args.self_verification)
    else:
        finalize(args.attempt, args.output)


if __name__ == '__main__':
    main()
