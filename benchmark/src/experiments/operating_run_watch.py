"""Retain scheduler, progress and proof status without touching native evidence."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time


class AccountingPendingError(RuntimeError):
    """Represent a successful scheduler query whose job record is not visible yet."""

    def __init__(self, job, command, output):
        super().__init__(f'Scheduler has no accounting record for job {job}')
        self.cmd, self.output, self.stderr, self.returncode = command, output, '', 0


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def accounting(job):
    command = ['sacct', '-j', job, '--duplicates', '--parsable2', '--format=JobID,State%40,ExitCode,Elapsed,Start,End']
    text = subprocess.check_output(command, text=True, stderr=subprocess.PIPE)
    rows = list(csv.DictReader(text.splitlines(), delimiter='|'))
    exact = [row for row in rows if row['JobID'] == job]
    if not exact:
        raise AccountingPendingError(job, command, text)
    return rows, exact[-1]


def checksum(path):
    """Hash complete retained bytes without decoding scientific buffers."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def capture_proof(attempt):
    """Verify complete capture evidence while leaving scientific acceptance outstanding."""
    native = attempt/'run/native'
    paths = {'capture':attempt/'run/arm-capture.json', 'native':native/'arm-result.json',
             'sampler':native/'process-activity/receipt.json', 'admission':native/'admission.json',
             'operating':native/'operating-admission.json', 'started':native/'started.json',
             'sizing':attempt/'configuration/sizing.json', 'source':attempt/'evidence.py',
             'notebook':attempt/'evidence.ipynb', 'html':attempt/'evidence.html',
             'identity':attempt/'launch-identity.json', 'submission':attempt/'submission.json', 'job':attempt/'job_id.txt'}
    existing = {name:path.is_file() and path.stat().st_size > 0 for name,path in paths.items()}
    hashes = {name:checksum(path) for name,path in paths.items() if existing[name]}
    checks, dependencies, errors = {'required_files':all(existing.values())}, {}, []
    executed, parity, validation_error = False, False, None
    if existing['notebook']:
        notebook = read(paths['notebook'])
        cells = [row for row in notebook['cells'] if row['cell_type'] == 'code']
        executed = bool(cells) and all(row['execution_count'] is not None and row['outputs'] for row in cells)
        errors = [{'cell':index, 'name':output.get('ename'), 'value':output.get('evalue')}
                  for index,row in enumerate(cells) for output in row['outputs'] if output['output_type'] == 'error']
        if existing['source']:
            import jupytext
            source = jupytext.read(paths['source'])
            shape = lambda rows:[(row['cell_type'], ''.join(row['source'])) for row in rows]
            parity = shape(notebook['cells']) == shape(source['cells'])
    checks.update(notebook_executed=executed, notebook_error_free=not errors, notebook_source_parity=parity)
    if checks['required_files']:
        try:
            capture, arm, sampler, admission, operating, started, size, identity, spec = [read(paths[key]) for key in
                ('capture', 'native', 'sampler', 'admission', 'operating', 'started', 'sizing', 'identity', 'submission')]
            job = paths['job'].read_text().strip()
            role = spec['environment']['G2_NATIVE_ARM']
            outcome, enrollment = arm['native_outcome'], operating['temporal_enrollment']
            enrollment_path = Path(enrollment['path'])
            expected_paths = [paths[key] for key in ('native', 'admission', 'operating', 'sampler')]+[enrollment_path]
            dependencies.update({str(path):checksum(path) for path in expected_paths})
            expected = {
                'selected_role':arm['role'] == role and set(outcome['arms']) == {role},
                'full_horizon':arm['full_horizon'] is True and outcome['probe_steps'] is None
                    and type(arm['decisions']) is int and arm['decisions'] > 0
                    and arm['decisions'] == outcome['full_episode_steps'] == admission['settings']['max_steps'],
                'runtime_executed':outcome['runtime_executed'] is True,
                'enrollment_bound':dependencies[str(enrollment_path)] == enrollment['sha256'] == arm['enrollment_sha256'],
                'sampler_cleanup':sampler['completed'] is True and sampler['failure'] is None,
                'separate_capture':not (native/'result.json').exists() and arm['paired_acceptance'] is False,
            }
            checks.update(expected)
            checks['capture_receipt'] = (capture['schema'] == 'g2_full_arm_capture_v1' and capture['arm'] == arm
                and capture['capture_complete'] is True and capture['checks'] == expected
                and capture['files'] == dependencies and capture['sampler_sha256'] == hashes['sampler']
                and capture['terminal_validation_required'] is True
                and all(capture[key] is False for key in ('paired_acceptance', 'long_run_admission', 'full_mission_accepted')))
            checks['full_launch'] = (spec['capture_only'] is True and size['probe_steps']['value'] is None
                and size['separate_arm']['value'] == role and size['qualification'] is True
                and Path(spec['environment']['G2_OPERATING_NATIVE']).resolve() == native.resolve()
                and Path(spec['environment']['G2_TEMPORAL_ENROLLMENT']).resolve() == enrollment_path.resolve())
            checks['sampler_identity'] = (job.isdecimal() and sampler['job'] == started['job_id'] == job
                and sampler['uuid'] == started['gpu_uuid'] == size['device_uuid'])
            sources = identity['files']
            implementation = Path(spec['environment']['G2_OPERATING_REPO'])/'benchmark/src/experiments/separate_arm_capture.py'
            bound_paths = [paths[key] for key in ('source', 'submission', 'sizing')]+[implementation]
            checks['launch_sources_bound'] = all(str(path) in sources and checksum(path) == sources[str(path)] for path in bound_paths)
            checks['capture_implementation'] = capture['implementation_sha256'] == checksum(implementation)
            dependencies.update({str(path):checksum(path) for path in bound_paths})
            exit_path = attempt/'run/executions'/job/'native-exit.json'
            execution_capture = exit_path.with_name('arm-capture.json')
            checks['native_exit'] = read(exit_path)['returncode'] == 0
            checks['execution_capture'] = read(execution_capture) == capture
            dependencies.update({str(path):checksum(path) for path in (exit_path, execution_capture)})
            monitor = native/'process-activity'
            monitor_refs = {monitor/'samples.jsonl':sampler['samples_sha256'], monitor/'nvml.jsonl':sampler['nvml_sha256'],
                            monitor/'stream.json':sampler['stream_sha256']}
            monitor_refs.update({monitor/name:value for name,value in sampler['nvml_evidence'].items()})
            stream = read(monitor/'stream.json')
            monitor_refs.update({monitor/name:stream[field] for name,field in
                                (('stream-events.jsonl', 'events_sha256'), ('pmon.stdout', 'stdout_sha256'), ('pmon.stderr', 'stderr_sha256'))})
            checks['sampler_dependencies_bound'] = all(value is not None and checksum(path) == value for path,value in monitor_refs.items())
            dependencies.update({str(path):checksum(path) for path in monitor_refs})
        except (KeyError, TypeError, ValueError, OSError) as error:
            validation_error = {'type':type(error).__name__, 'message':str(error)}
            checks['capture_validation'] = False
    valid = all(checks.values()) and validation_error is None
    return {'files':{name:str(path) for name,path in paths.items()}, 'present':existing, 'sha256':hashes,
            'checks':checks, 'dependencies':dependencies, 'notebook_executed':executed, 'notebook_errors':errors,
            'notebook_source_parity':parity, 'validation_error':validation_error, 'capture_only':True,
            'capture_complete':valid, 'proof_outputs_valid':valid, 'scientific_acceptance':False,
            'terminal_validation_required':True,
            'scope':'Complete capture, clean sampler termination, bound metadata and executed notebook; scientific validation remains required.'}


def proof(attempt):
    if read(attempt/'submission.json').get('capture_only') is True:
        return capture_proof(attempt)
    paths = {'native': attempt/'run/native/result.json', 'audit': attempt/'run/audit/summary.json',
             'temporal': attempt/'run/temporal/receipt.json', 'safety': attempt/'run/safety/summary.json',
             'notebook': attempt/'evidence.ipynb', 'html': attempt/'evidence.html'}
    existing = {name: path.is_file() and path.stat().st_size > 0 for name, path in paths.items()}
    executed = False
    errors = []
    if existing['notebook']:
        cells = [row for row in read(paths['notebook'])['cells'] if row['cell_type'] == 'code']
        executed = bool(cells) and all(row['execution_count'] is not None and row['outputs'] for row in cells)
        errors = [{'cell': index, 'name': output.get('ename'), 'value': output.get('evalue')}
                  for index, row in enumerate(cells) for output in row['outputs'] if output['output_type'] == 'error']
    valid = all(existing.values()) and executed and not errors
    if valid:
        audit, safety = read(paths['audit']), read(paths['safety'])
        valid = audit['native_policy_executed'] and audit['retrospective_policy_passed'] and safety['all_state_checks_passed']
    hashes = {}
    for name, path in paths.items():
        if existing[name]:
            with path.open('rb') as stream:
                hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'files': {key: str(value) for key, value in paths.items()}, 'present': existing,
            'sha256': hashes, 'notebook_executed': executed, 'notebook_errors': errors,
            'proof_outputs_valid': bool(valid), 'scientific_acceptance': False}


def observe(attempt, job, expected, stall_s):
    queue = subprocess.check_output(['squeue', '-h', '-j', job, '-o', '%T'], text=True, stderr=subprocess.PIPE).strip()
    rows, record = accounting(job)
    state = record['State'].split()[0].rstrip('+')
    terminal = not queue and state in {'COMPLETED', 'FAILED', 'CANCELLED', 'PREEMPTED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}
    progress = {}
    latest = []
    for directory in sorted((attempt/'run/native').glob('*/progress')):
        files = list(directory.glob('event_*.json'))
        if files:
            path = max(files, key=lambda entry: int(entry.stem.removeprefix('event_')))
            row = read(path)
            progress[directory.parent.name] = {'step': row['step'], 'phase': row['phase'], 'path': str(path)}
            latest.append(path.stat().st_mtime)
    capture_only = read(attempt/'submission.json').get('capture_only') is True
    result_path = attempt/'run/native'/('arm-result.json' if capture_only else 'result.json')
    phase = ('capture_finalization' if capture_only else 'audit') if result_path.exists() else 'native' if progress else 'startup'
    if capture_only and result_path.exists():
        latest.append(result_path.stat().st_mtime)
        if (attempt/'run/arm-capture.json').exists():
            phase = 'capture_export'
        latest.extend(path.stat().st_mtime for path in (attempt/'run/arm-capture.json', attempt/'evidence.ipynb', attempt/'evidence.html') if path.is_file())
    if phase == 'audit':
        latest.extend(path.stat().st_mtime for directory in ('audit', 'temporal', 'safety')
                      for path in (attempt/'run'/directory).glob('*') if path.is_file())
        latest.append(result_path.stat().st_mtime)
    if not latest and (attempt/'notebook.log').exists():
        latest.append((attempt/'notebook.log').stat().st_mtime)
    now = time.time()
    age = now-max(latest) if latest else None
    outcome = {'observed_unix_s': now, 'job_id': job, 'queue_state': queue, 'accounting': rows,
               'state': state, 'terminal': terminal, 'phase': phase, 'progress': progress,
               'progress_age_s': age, 'stall_window_s': stall_s,
               'stalled': queue == 'RUNNING' and age is not None and age > stall_s,
               'expected_native_wall_s': expected, 'scheduler_elapsed': record['Elapsed'],
               'automatic_termination': False}
    if terminal:
        outcome['proof'] = proof(attempt)
        completed = state == 'COMPLETED' and record['ExitCode'] == '0:0'
        if capture_only:
            completed = completed and {job, job+'.batch', job+'.0'} <= {row['JobID'] for row in rows}
            completed = completed and all(row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0' for row in rows)
        outcome['execution_verified'] = completed and outcome['proof']['proof_outputs_valid']
    return outcome


def watch(attempt, job, sizing_path, once):
    attempt = Path(attempt).resolve()
    directory = attempt/'watch'
    directory.mkdir(exist_ok=True)
    sizing = read(sizing_path)
    measurement = sizing['measurement']
    with Path(measurement['path']).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != measurement['sha256']:
            raise ValueError('Watcher sizing measurement changed')
    measured = read(measurement['path'])
    poll_s = float(os.environ.get('G2_OPERATING_WATCH_POLL_S', '30'))
    multiplier = float(os.environ.get('G2_OPERATING_STALL_PREFIX_MULTIPLIER', '2'))
    max_errors = int(os.environ.get('G2_OPERATING_WATCH_MAX_ERRORS', '3'))
    backoff = float(os.environ.get('G2_OPERATING_WATCH_ERROR_BACKOFF', '2'))
    stall_s = measured['native_elapsed_s']*multiplier
    if not all(math.isfinite(value) and value > 0 for value in (poll_s, multiplier, stall_s)):
        raise ValueError('Watch cadence and measured stall multiplier must be positive and finite')
    if max_errors <= 0 or not math.isfinite(backoff) or backoff < 1:
        raise ValueError('Watch error limit must be positive and error backoff finite and at least one')
    expected = measured['estimated_native_wall_s']
    errors, error_delay = 0, poll_s
    with (directory/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            stop_reason = None
            delay = poll_s
            try:
                row = observe(attempt, job, expected, stall_s)
                errors, error_delay = 0, poll_s
            except (OSError, ValueError, AccountingPendingError, subprocess.CalledProcessError) as error:
                errors += 1
                stderr = getattr(error, 'stderr', None)
                deterministic = isinstance(error, (ValueError, FileNotFoundError, PermissionError)) or 'Invalid job id' in (stderr or '')
                if deterministic:
                    stop_reason = 'nonretryable_observation_error'
                elif errors >= max_errors:
                    stop_reason = 'observation_error_limit'
                delay = min(error_delay, stall_s)
                error_delay = min(error_delay*backoff, stall_s)
                row = {'observed_unix_s': time.time(), 'job_id': job, 'terminal': False,
                       'observation_error': str(error), 'execution_verified': False,
                       'error_type': type(error).__name__, 'command': getattr(error, 'cmd', None),
                       'returncode': getattr(error, 'returncode', None), 'stdout': getattr(error, 'output', None),
                       'stderr': stderr, 'automatic_termination': False}
            row.update(consecutive_errors=errors, max_consecutive_errors=max_errors,
                       watcher_stopped=bool(stop_reason), watcher_stop_reason=stop_reason,
                       next_poll_s=None if stop_reason or once or row['terminal'] else delay)
            write(directory/'status.json', row)
            with (directory/'observations.jsonl').open('a') as stream:
                stream.write(json.dumps(row, sort_keys=True)+'\n')
            print(f'Native watch job={job} state={row.get("state", "unknown")} progress={row.get("progress")} stalled={row.get("stalled")} terminal={row["terminal"]} errors={errors}/{max_errors} stop={stop_reason} next_poll_s={row["next_poll_s"]} evidence={directory}', flush=True)
            if stop_reason:
                write(directory/'watcher-stopped.json', row)
                return 1
            if row['terminal']:
                write(directory/'terminal.json', row)
                return 0 if row['execution_verified'] else 1
            if once:
                return 0 if 'observation_error' not in row else 1
            time.sleep(delay)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--sizing', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    raise SystemExit(watch(args.attempt, args.job_id, args.sizing, args.once))
