"""Verify the portable consumer in a clean source export under D-112."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pwd
import re
import runpy
import shlex
import shutil
import site
import subprocess
import sys
import time


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size}


def checked(ref):
    path = Path(ref['path']).resolve()
    if reference(path) != ref:
        raise ValueError(f'Clean recipient evidence changed: {path}')
    return path


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def support():
    """Import scheduling and terminal checks only in the parent proof process."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import g2_18_recipient_review
    return g2_18_recipient_review


def sources():
    root = Path(__file__).resolve().parents[2]
    names = ('src/validation/g2_clean_recipient.py', 'notebooks/g2_clean_recipient.py',
             'notebooks/g2_clean_recipient_requirements.txt', 'src/validation/g2_18_recipient_review.py',
             'src/validation/g2_18_acceptance_review.py', 'src/temporal/execute_quality_notebook.py')
    paths = {root/name for name in names}
    pending = [root/'notebooks/g2_clean_recipient_requirements.txt']
    visited = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited:
            continue
        if not path.is_relative_to(root):
            raise ValueError('Clean requirements include escapes the Benchmark package')
        visited.add(path)
        paths.add(path)
        for line in path.read_text().splitlines():
            if line.startswith('-r '):
                pending.append(path.parent/line.removeprefix('-r ').strip())
    return {str(path.relative_to(root.parent)): digest(path) for path in paths}


def export_check(config):
    """Verify that the clean consumer contains only its committed source census."""
    root = Path(config['source_export'])
    paths = [p for p in root.rglob('*') if p.is_file() or p.is_symlink()]
    found = {str(path.relative_to(root)): digest(path) for path in paths if not path.is_symlink()}
    if any(path.is_symlink() for path in paths) or found != config['export_files']:
        raise ValueError('Clean consumer export has missing, changed or additional files')
    return found


def configuration(attempt):
    """Check immutable preparation and the parent environment before replay."""
    attempt = Path(attempt).resolve()
    config = load(attempt/'configuration.json')
    if config.get('schema') != 'g2_clean_recipient_preparation_v1' or config['sources'] != sources():
        raise ValueError('Clean recipient wrapper changed after preparation')
    if config['repo'] != str(Path(__file__).resolve().parents[3]):
        raise ValueError('Clean recipient belongs to another parent checkout')
    for ref in config['inputs'].values():
        checked(ref)
    for name, version in config['environment'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f'Clean recipient package changed: {name}')
    if digest(attempt/'consumer_bootstrap.py') != config['sources']['benchmark/src/validation/g2_clean_recipient.py']:
        raise ValueError('Clean consumer bootstrap changed')
    export_check(config)
    return config


def prepare(portable, output, commit='HEAD'):
    """Prepare a complete same-user replay from a fresh committed consumer export."""
    helper = support()
    from g2_18_acceptance_review import implementation, refusal
    repo, portable, output = Path(__file__).resolve().parents[3], Path(portable).resolve(), Path(output).resolve()
    if output.exists() or refusal(output) or any(output.is_relative_to(p) or p.is_relative_to(output) for p in (repo, portable)):
        raise ValueError('Clean recipient requires new authorized storage outside its inputs')
    owner = helper.account()
    resolved = subprocess.check_output(['git', 'rev-parse', '--verify', commit], cwd=repo, text=True).strip()
    if not re.fullmatch('[0-9a-f]{40}', resolved):
        raise ValueError('Clean recipient source must resolve to a complete Git commit')
    inputs = {name: reference(portable/'result'/name) for name in ('verification.json', 'plan.json', 'expected.json')}
    inputs['bundle.json'] = reference(portable/'result/recipient_bundle/bundle.json')
    proof, plan = load(inputs['verification.json']['path']), load(inputs['plan.json']['path'])
    if proof.get('schema') != 'g2_18_portable_proof_v1' or not proof['fresh_process_verified'] or proof['implementation'] != implementation():
        raise ValueError('Clean replay requires the unchanged verified portable consumer')
    for name, field in (('bundle.json', 'bundle_manifest_sha256'), ('expected.json', 'expected_sha256'), ('plan.json', 'plan_sha256')):
        if inputs[name]['sha256'] != proof[field]:
            raise ValueError(f'Clean recipient original input changed: {name}')
    expected = load(inputs['expected.json']['path'])
    if len(expected) != proof['streams'] or sum(row['windows'] for row in expected.values()) != proof['windows']:
        raise ValueError('Clean recipient omitted original windows')
    environment = {name: importlib.metadata.version(name) for name in proof['environment']}
    if environment != proof['environment']:
        raise ValueError('Clean recipient dependencies differ from the original pinned proof')
    environment['jupytext'] = importlib.metadata.version('jupytext')
    bound_sources, contents = sources(), {}
    for name, expected_sha in {**bound_sources, **{'benchmark/'+name: checksum for name, checksum in proof['implementation'].items()}}.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Consumer source contains an unsafe Git path')
        data = subprocess.check_output(['git', 'show', resolved+':'+name], cwd=repo)
        if hashlib.sha256(data).hexdigest() != expected_sha:
            raise ValueError(f'Clean proof requires committed unchanged source: {name}')
        if name.removeprefix('benchmark/') in proof['implementation']:
            contents[name] = data
    producer = helper.accounting(proof['job'], completed=True)
    output.mkdir(parents=True)
    source_root = output/'source'
    for name, data in contents.items():
        path = source_root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (output/'empty').mkdir()
    shutil.copyfile(__file__, output/'consumer_bootstrap.py')
    denied = sorted({str(repo), *plan['producer_roots']})
    if any(source_root.is_relative_to(Path(p)) for p in denied):
        raise ValueError('Clean source export lies under a denied producer root')
    config = {'schema': 'g2_clean_recipient_preparation_v1', 'repo': str(repo), 'commit': resolved,
              'sources': bound_sources, 'source_export': str(source_root),
              'export_files': {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
              'consumer': proof['implementation'], 'inputs': inputs, 'prepared_by': owner, 'producer': producer,
              'environment': environment, 'denied_roots': denied, 'empty_cwd': str(output/'empty'),
              'classification': 'CPU file hashes, serialized windows and import provenance only; no image or array computation',
              'acceptance_basis': 'D-112 allows the same delivery owner to execute objective checks in an independent clean environment'}
    write(output/'configuration.json', config)
    shutil.copyfile(repo/'benchmark/notebooks/g2_clean_recipient.py', output/'evidence.py')
    subprocess.run(['jwst-nb', 'check', str(output/'evidence.py')], check=True)
    subprocess.run(['jwst-nb', 'build', str(output/'evidence.py')], check=True)
    headroom = float(os.environ.get('G2_CLEAN_RECIPIENT_WALL_HEADROOM', '3'))
    if not math.isfinite(headroom) or headroom <= 1:
        raise ValueError('Clean recipient scheduler headroom must exceed the measured prior duration')
    minutes = math.ceil(producer['elapsed_s']*headroom/60)
    memory = producer['memory'].removesuffix('n')
    if not re.fullmatch('[0-9]+[KMG]', memory):
        raise ValueError('Prior recipient memory request is not a supported per-node quantity')
    env = {'G2_CLEAN_REPO': str(repo), 'G2_CLEAN_ATTEMPT': str(output), 'RUN_MODE': 'full', 'PYTHONDONTWRITEBYTECODE': '1'}
    command = [sys.executable, '-B', str(repo/'benchmark/src/temporal/execute_quality_notebook.py'), str(output/'evidence.ipynb')]
    script = '#!/bin/bash\nset -euo pipefail\n'+'\n'.join(f'export {key}={shlex.quote(value)}' for key, value in env.items())+'\n'+shlex.join(command)+'\n'
    (output/'job.sbatch').write_text(script)
    submit = ['sbatch', '--parsable', '--partition=cpu', f'--cpus-per-task={producer["cpus"]}', f'--mem={memory}',
              f'--time={minutes}', '--job-name=g2-clean-read', f'--chdir={repo}', f'--output={output}/notebook.log', str(output/'job.sbatch')]
    write(output/'submission.json', {'command': submit, 'environment': env, 'submitted': False,
          'configuration': reference(output/'configuration.json'), 'batch': reference(output/'job.sbatch'),
          'sizing': {'source': 'prior_probe:'+inputs['verification.json']['path'], 'accounting': producer,
                     'expected_s': producer['elapsed_s'], 'scheduler_headroom': headroom, 'time_minutes': minutes,
                     'reason': config['classification']}})
    print(f'Clean recipient prepared commit={resolved} source_files={len(contents)} windows={proof["windows"]} same_user_allowed={True} submit={shlex.join(submit)}', flush=True)
    return output


def child(attempt):
    """Load only the clean consumer under isolated Python and record its actual imports."""
    attempt = Path(attempt).resolve()
    config = load(attempt/'configuration.json')
    if digest(__file__) != config['sources']['benchmark/src/validation/g2_clean_recipient.py']:
        raise ValueError('Isolated consumer bootstrap differs from prepared source')
    if not sys.flags.isolated or not sys.flags.ignore_environment or not sys.flags.no_user_site or not sys.dont_write_bytecode:
        raise ValueError('Clean consumer requires Python isolated mode and disabled bytecode writes')
    if 'PYTHONPATH' in os.environ or 'PYTHONHOME' in os.environ or site.ENABLE_USER_SITE:
        raise ValueError('Clean consumer inherited Python search-path or user-site state')
    cwd = Path.cwd().resolve()
    if cwd != Path(config['empty_cwd']) or any(cwd.iterdir()):
        raise ValueError('Clean consumer requires its new empty working directory')
    for ref in config['inputs'].values():
        checked(ref)
    export_check(config)
    initial_path = list(sys.path)
    if any(not path or not Path(path).resolve().is_relative_to(Path(sys.prefix).resolve()) for path in initial_path):
        raise ValueError('Isolated Python retained an import search path outside its pinned environment')
    denied = [Path(path).resolve() for path in config['denied_roots']]
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if any(path.is_relative_to(root) for root in denied):
                raise PermissionError(f'Clean consumer refuses producer access: {path}')
    sys.addaudithook(audit)
    packages = {}
    for name, version in config['environment'].items():
        module = importlib.import_module(name)
        origin = Path(module.__file__).resolve()
        actual = importlib.metadata.version(name)
        if actual != version or not origin.is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError(f'Clean dependency is not from the pinned interpreter environment: {name}')
        packages[name] = {'version': actual, 'module': str(origin), 'sha256': digest(origin)}
    root = Path(config['source_export'])/'benchmark'
    paths = [root/'src/temporal', root/'src/validation', root/'src/generation']
    sys.path[:0] = [str(path) for path in paths]
    command = [str(root/'src/temporal/portable_temporal.py'), '--bundle', str(Path(config['inputs']['bundle.json']['path']).parent),
               '--manifest-sha256', config['inputs']['bundle.json']['sha256'], '--expected', config['inputs']['expected.json']['path'],
               '--output', str(attempt/'result/recipient.json')]
    for path in config['denied_roots']:
        command.extend(['--deny-root', path])
    sys.argv = command
    runpy.run_path(command[0], run_name='__main__')
    modules = {}
    for name, module in tuple(sys.modules.items()):
        source = getattr(module, '__file__', None)
        if not source:
            continue
        path = Path(source).resolve()
        if any(path.is_relative_to(p) for p in denied):
            raise ValueError(f'Clean consumer imported a producer module: {name}')
        if path.is_relative_to(Path(config['source_export'])):
            modules[name] = reference(path)
    required = {'dataset', 'camera_timing', 'validate_g2_16_contract', 'split_registry'}
    if not required <= modules.keys():
        raise ValueError('Clean consumer did not load its required source modules')
    export_check(config)
    if any(cwd.iterdir()):
        raise ValueError('Clean consumer populated its empty working directory')
    context = {'schema': 'g2_clean_consumer_context_v1', 'process_id': os.getpid(), 'uid': os.getuid(),
               'account': pwd.getpwuid(os.getuid()).pw_name, 'job': os.environ['SLURM_JOB_ID'],
               'executable': str(Path(sys.executable).resolve()), 'prefix': sys.prefix, 'cwd': str(cwd),
               'isolated': bool(sys.flags.isolated), 'ignore_environment': bool(sys.flags.ignore_environment),
               'no_user_site': bool(sys.flags.no_user_site), 'bytecode_disabled': sys.dont_write_bytecode,
               'empty_cwd_before_and_after': True, 'pythonpath_absent': True, 'pythonhome_absent': True,
               'initial_sys_path': initial_path, 'final_sys_path': sys.path, 'packages': packages,
               'consumer_modules': modules, 'denied_roots': config['denied_roots'], 'export_files': config['export_files'],
               'source_commit': config['commit'], 'recipient': reference(attempt/'result/recipient.json')}
    write(attempt/'result/context.json', context)
    print(f'Clean consumer complete job={context["job"]} account={context["account"]} isolated={context["isolated"]} source_modules={len(modules)} context={attempt/"result/context.json"}', flush=True)


def replay(attempt):
    """Run a complete clean receiver proof without requiring a second person."""
    helper = support()
    started, attempt = time.monotonic(), Path(attempt).resolve()
    config = configuration(attempt)
    owner = helper.account()
    allocation = helper.live_allocation(os.environ['SLURM_JOB_ID'])
    if owner != config['prepared_by'] or allocation['state'] != 'RUNNING' or any(allocation[key] != owner[key] for key in ('account', 'uid')):
        raise ValueError('Clean recipient scheduler and actual receiving account disagree')
    result = attempt/'result'
    if result.exists():
        raise ValueError('Clean recipient replay preserves earlier evidence in a separate attempt')
    result.mkdir()
    command = [sys.executable, '-I', '-B', str(attempt/'consumer_bootstrap.py'), 'child', '--attempt', str(attempt)]
    env = {key: value for key, value in os.environ.items() if not key.startswith('PYTHON')}
    write(result/'command.json', {'command': command, 'cwd': config['empty_cwd'], 'removed_environment_names': sorted(key for key in os.environ if key.startswith('PYTHON'))})
    write(result/'allocation.json', allocation)
    print(f'Clean recipient start job={allocation["job"]} account={owner["account"]} commit={config["commit"]} output={result}', flush=True)
    with (result/'consumer.log').open('x') as stream:
        subprocess.run(command, cwd=config['empty_cwd'], env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    context, recipient = load(result/'context.json'), load(result/'recipient.json')
    if context['process_id'] == os.getpid() or context['job'] != allocation['job'] or any(context[key] != owner[key] for key in ('account', 'uid')):
        raise ValueError('Clean child lost the actual account, scheduler or process boundary')
    expected = load(config['inputs']['expected.json']['path'])
    if recipient['streams'] != expected or not recipient['matched_original'] or recipient['denied_producer_roots'] != len(config['denied_roots']):
        raise ValueError('Clean recipient did not reproduce every window with producer reads denied')
    configuration(attempt)
    receipt = {'schema': 'g2_clean_recipient_execution_v1', 'job': allocation['job'], 'receiver': owner,
               'producer': config['producer'], 'source_commit': config['commit'], 'different_account': owner['account'] != config['producer']['account'],
               'configuration': reference(attempt/'configuration.json'), 'files': {name: reference(result/name) for name in ('recipient.json', 'context.json', 'command.json', 'allocation.json', 'consumer.log')},
               'bundle_manifest_sha256': config['inputs']['bundle.json']['sha256'], 'streams': len(expected),
               'windows': sum(row['windows'] for row in expected.values()), 'elapsed_s': time.monotonic()-started,
               'terminal_verification_required': True, 'd112_clean_execution_qualified': False,
               'task_accepted': False, 'scientific_acceptance': False, 'sealed_custody': False}
    write(result/'execution.json', receipt)
    print(f'Clean recipient replay complete windows={receipt["windows"]} streams={receipt["streams"]} elapsed_s={receipt["elapsed_s"]} terminal_verification_required={True}', flush=True)
    return receipt


def finalize(attempt, output):
    """Qualify objective clean execution only after the actual proof job completes."""
    helper = support()
    import jupytext
    from g2_18_acceptance_review import notebook, refusal
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    if output.exists() or refusal(output) or output.is_relative_to(attempt):
        raise ValueError('Clean terminal receipt requires new authorized storage outside the proof')
    config = configuration(attempt)
    execution = load(attempt/'result/execution.json')
    if execution.get('schema') != 'g2_clean_recipient_execution_v1' or execution['configuration'] != reference(attempt/'configuration.json'):
        raise ValueError('Clean execution differs from its preparation')
    for ref in execution['files'].values():
        checked(ref)
    completed = helper.accounting(execution['job'], completed=True)
    if completed['account'] != execution['receiver']['account'] or execution['receiver'] != config['prepared_by']:
        raise ValueError('Completed clean job belongs to another receiver')
    live = load(execution['files']['allocation.json']['path'])
    if live['job'] != completed['job'] or live['state'] != 'RUNNING' or any(live[key] != execution['receiver'][key] for key in ('account', 'uid')):
        raise ValueError('Retained clean allocation differs from its actual receiving account')
    if pwd.getpwuid(execution['receiver']['uid']).pw_name != completed['account']:
        raise ValueError('Clean recipient UID differs from completed scheduler ownership')
    context = load(execution['files']['context.json']['path'])
    recipient = load(execution['files']['recipient.json']['path'])
    for key in ('isolated', 'ignore_environment', 'no_user_site', 'bytecode_disabled', 'empty_cwd_before_and_after', 'pythonpath_absent', 'pythonhome_absent'):
        if context[key] is not True:
            raise ValueError(f'Clean consumer isolation check failed: {key}')
    if context['export_files'] != config['export_files'] or context['source_commit'] != config['commit'] or context['denied_roots'] != config['denied_roots']:
        raise ValueError('Clean consumer identity or denied roots changed')
    if context['recipient'] != reference(execution['files']['recipient.json']['path']) or context['job'] != completed['job'] or recipient['job'] != completed['job']:
        raise ValueError('Clean consumer output or scheduler binding differs')
    if context['process_id'] != recipient['process_id'] or any(context[key] != execution['receiver'][key] for key in ('account', 'uid')):
        raise ValueError('Clean consumer process or actual receiving account changed')
    if recipient['streams'] != load(config['inputs']['expected.json']['path']) or not recipient['matched_original'] or recipient['manifest_sha256'] != config['inputs']['bundle.json']['sha256']:
        raise ValueError('Final clean recipient changed its complete observation census')
    if recipient['denied_producer_roots'] != len(config['denied_roots']) or execution['windows'] != sum(row['windows'] for row in recipient['streams'].values()) or execution['streams'] != len(recipient['streams']):
        raise ValueError('Clean recipient execution census or producer restrictions changed')
    if execution['source_commit'] != config['commit'] or execution['bundle_manifest_sha256'] != config['inputs']['bundle.json']['sha256'] or execution['different_account'] != (completed['account'] != config['producer']['account']):
        raise ValueError('Clean execution source, bundle or account distinction changed')
    proof = notebook(attempt)
    authored = jupytext.read(attempt/'evidence.py', fmt='py:percent')
    executed = load(attempt/'evidence.ipynb')
    actual = [cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source']) for cell in executed['cells']]
    if [cell['source'] for cell in authored.cells] != actual or digest(attempt/'evidence.py') != config['sources']['benchmark/notebooks/g2_clean_recipient.py']:
        raise ValueError('Clean recipient notebook source parity failed')
    result = {'schema': 'g2_clean_recipient_verification_v1', 'd112_clean_execution_qualified': True,
              'compatibility_verified': True, 'execution_verified': True, 'different_account': execution['different_account'],
              'accounting': completed, 'execution': reference(attempt/'result/execution.json'), 'notebook': proof,
              'configuration': reference(attempt/'configuration.json'), 'isolated_context': execution['files']['context.json'],
              'bundle_manifest_sha256': execution['bundle_manifest_sha256'], 'windows': execution['windows'], 'streams': execution['streams'],
              'task_accepted': False, 'scientific_acceptance': False, 'sealed_custody': False,
              'qualification': 'D-112 objective compatibility from a fresh committed consumer export, isolated Python, pinned dependencies and denied producer access; no second-person, scientific or merge-approval claim'}
    write(output, result)
    print(f'Clean recipient terminal verified job={completed["job"]} windows={result["windows"]} d112_qualified={True} output={output}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--portable', required=True, type=Path)
    prep.add_argument('--output', required=True, type=Path)
    prep.add_argument('--commit', default='HEAD')
    for name in ('replay', 'child'):
        command = commands.add_parser(name)
        command.add_argument('--attempt', required=True, type=Path)
    command = commands.add_parser('finalize')
    command.add_argument('--attempt', required=True, type=Path)
    command.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.portable, args.output, args.commit)
    elif args.command == 'finalize':
        finalize(args.attempt, args.output)
    elif args.command == 'replay':
        replay(args.attempt)
    else:
        child(args.attempt)


if __name__ == '__main__':
    main()
