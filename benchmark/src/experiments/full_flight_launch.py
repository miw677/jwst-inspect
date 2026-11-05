"""Prepare and submit measured full flights without editing the native checkout."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'generation'))
from run_roots import refusal
from control_acceptance_contract import condition

def load(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def matching_case(cohort, requested, onset, memory_probe):
    """Require both measured inputs to belong to the selected enrolled condition."""
    cohort = Path(cohort).resolve()
    plan_path = cohort/'plan.json'
    plan = load(plan_path)
    if requested not in plan['cases'] or Path(requested).name != requested:
        raise ValueError('Requested factorial case is absent from the cohort')
    matched = []
    for source in (onset, memory_probe):
        source = Path(source).resolve()
        if not source.is_relative_to(cohort/requested):
            raise ValueError('Measured evidence belongs to another factorial case')
        enrollment = load(source/'enrollment/enrollment.json')
        bound = condition(enrollment, {})
        if bound['case'] != requested or bound['plan_sha256'] != digest(plan_path):
            raise ValueError('Measured enrollment differs from requested case or cohort')
        matched.append(bound)
    for key in ('case', 'factors', 'cohort', 'family_id', 'split', 'lineage', 'identity'):
        if matched[0][key] != matched[1][key]:
            raise ValueError(f'Measured onset and memory identities differ: {key}')
    return matched[0]


def control_evidence(attempt, expected, *, require_onset_audit=True):
    """Bind native control audit and realized arms to the measured condition."""
    attempt = Path(attempt)
    native = load(attempt/'run/native/result.json')
    admission = load(attempt/'run/native/operating-admission.json')
    reference = admission['temporal_enrollment']
    if digest(reference['path']) != reference['sha256'] or load(reference['path'])['controls'] != expected:
        raise ValueError('Native execution enrollment differs from selected condition')
    audit = None
    if require_onset_audit:
        audit = load(attempt/'run/controls-audit/summary.json')
        if audit['native_sha256'] != digest(attempt/'run/native/result.json') or audit['samples_sha256'] != digest(attempt/'run/controls-audit/samples.csv'):
            raise ValueError('Control audit differs from retained native results')
        if not audit['exact_count_agreement'] or set(audit['roles']) != set(native['arms']):
            raise ValueError('Measured condition requires audited paired native arms')
    if not native['arms']:
        raise ValueError('Measured condition has no native arms')
    for role in native['arms']:
        result = load(attempt/'run/native'/role/'controls/result.json')
        if result['controls'] != expected or result['damage_restored'] is not True:
            raise ValueError('Measured native realization differs from selected condition')
    return audit


def prepare_attempt(args):
    onset, memory_probe, cohort = (args.onset.resolve(), args.memory_probe.resolve(), args.cohort.resolve())
    inferred = load(onset/'enrollment/enrollment.json')['controls']['case']
    case = args.case if args.case is not None else inferred
    matched = matching_case(cohort, case, onset, memory_probe)
    reference = load(onset / 'submission.json')
    repo = Path(reference['environment']['G2_OPERATING_REPO']).resolve()
    python = Path(reference['environment']['G2_OPERATING_NOTEBOOK_PYTHON'])
    if Path(sys.executable).resolve() != python.resolve():
        print(f"Relaunch preparation interpreter={python}", flush=True)
        os.execv(str(python), [str(python), '-B', str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(repo / 'benchmark/src/temporal'))
    from native_full_plan import prepare
    from native_temporal import enroll
    from independent_controls import binding, read_plan
    parent = args.output_parent.resolve()
    if not parent.is_relative_to(cohort / case):
        raise ValueError('Output parent must stay under its enrolled cohort case')
    reason = refusal(parent)
    if reason:
        raise ValueError(reason)
    for original in (onset, memory_probe):
        if (original / 'job_id.txt').exists():
            job = (original / 'job_id.txt').read_text().strip()
        else:
            proofs = list((original / 'run/executions').glob('*/proof.json'))
            if len(proofs) != 1:
                raise ValueError('Measured prefix must identify one scheduler execution')
            job = str(load(proofs[0])['job_id'])
        if not job.isdecimal():
            raise ValueError('Measured prefix has an invalid scheduler job id')
        rows = list(csv.DictReader(subprocess.check_output(['sacct', '-j', job, '--parsable2', '--format=JobID,State%40,ExitCode'], text=True).splitlines(), delimiter='|'))
        exact = [r for r in rows if r['JobID'] == job]
        if not exact or not all((r['State'] == 'COMPLETED' and r['ExitCode'] == '0:0' for r in rows)):
            raise ValueError(f'Measured prefix did not complete successfully: {original}')
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='full_', dir=parent))
    config = root / 'configuration'
    print(f"Full-flight preparation started attempt={root} runtime={repo} stage=receipt_hash_scheduler_only", flush=True)
    for probe in (memory_probe, onset):
        identity = load(probe / 'run/native-inputs.json')
        for name, checksum in identity['source'].items():
            if digest(repo / 'benchmark/src/temporal' / name) != checksum:
                raise ValueError('Measured native source changed: ' + name)
        if digest(Path(reference['environment']['G2_OPERATING_HARNESS']) / 'harness.json') != identity['harness_sha256']:
            raise ValueError('Measured harness changed')
    expected = binding(cohort/'plan.json', case)
    controls = control_evidence(onset, expected)
    control_evidence(memory_probe, expected, require_onset_audit=False)
    if not controls['all_onsets_crossed'] or not controls['exact_count_agreement']:
        raise ValueError('Native onset verification is required')
    if controls['implementation_sha256'] != digest(repo / 'benchmark/src/temporal/validate_native_controls.py'):
        raise ValueError('Onset audit source changed')
    activity = None
    if getattr(args, 'bottleneck_attempt', None):
        from factorial_activity_admission import qualify
        config.mkdir(parents=True, exist_ok=True)
        activity = qualify(memory_probe, config/'factorial-activity.json')
        if not activity['qualified']:
            raise ValueError('Full factorial sizing requires qualified native process activity')
        activity = dict(activity, scope=activity['nvml']['scope'])
        write(config/'native-activity.json', activity)
    plan = prepare(memory_probe / 'run/native', args.prior_sizing.resolve(), memory_probe / 'run/safety/summary.json', config, repo, activity=activity)
    if activity is not None:
        plan['per_worker_vram_mib']['source'] = str(config/'native-activity.json')
        write(config/'plan.json', plan)
        measured_size = load(config/'sizing.json')
        measured_size['plan']['sha256'] = digest(config/'plan.json')
        write(config/'sizing.json', measured_size)
    control = read_plan(cohort / 'plan.json')
    enrolled = load(onset / 'enrollment/enrollment.json')['controls']
    if enrolled != expected:
        raise ValueError('Successful onset must bind the requested control cohort')
    enroll(control['sources']['profile']['path'], control['sources']['protocol']['path'], root / 'run/native', root / 'enrollment', repo / 'benchmark/configs/split_registry.json', controls=binding(cohort / 'plan.json', enrolled['case']))
    write(config/'condition-evidence.json', {'schema': 'g2_full_condition_evidence_v1', 'condition': matched,
          'onset_enrollment': {'path': str(onset/'enrollment/enrollment.json'), 'sha256': digest(onset/'enrollment/enrollment.json')},
          'memory_enrollment': {'path': str(memory_probe/'enrollment/enrollment.json'), 'sha256': digest(memory_probe/'enrollment/enrollment.json')},
          'onset_audit_sha256': digest(onset/'run/controls-audit/summary.json'), 'memory_native_sha256': digest(memory_probe/'run/native/result.json')})
    size = load(config / 'sizing.json')
    measurement = load(config / 'measurement.json')
    rows = [json.loads(line) for line in (memory_probe / 'run/native/gpu_samples.jsonl').read_text().splitlines()]
    steady = [r for r in rows if r['monotonic_ns'] - rows[0]['monotonic_ns'] >= measurement['warmup_s'] * 1000000000.0]
    quantile = float(os.environ.get('G2_LAUNCH_UTIL_QUANTILE', '0.95'))
    if not math.isfinite(quantile) or not 0 < quantile <= 1:
        raise ValueError('Utilization quantile must be in (0, 1]')
    util = sorted((float(r['sample'].split(',')[1]) for r in steady))
    probe = {'n': len(rows), 'n_steady': len(steady), 'warmup_s': measurement['warmup_s'], 'sm_available': True, 'sm_median': statistics.median(util), 'sm_p95': util[math.ceil(quantile * len(util)) - 1], 'mem_peak_gib': measurement['peak_process_vram_mib'] / 1024, 'mem_total_gib': size['slice_budget_mib'] * plan['gres_shards'] / 1024, 'source': str(memory_probe / 'run/native/gpu_samples.jsonl'), 'utilization_scope': measurement['utilization_scope'], 'memory_scope': 'Native process census versus granted memory; shared device activity includes co-tenants'}
    write(config / 'preflight-probe.json', probe)
    write(config / 'ladder.json', {'points': [{'value': measurement['feasible_native_owners'], 'throughput': measurement['valid_decisions_per_s'], 'source': str(config / 'measurement.json') + '; only one owner fits the maximum measured native footprint'}]})
    native = load(onset / 'run/native/result.json')
    captures = sum((1 for role in native['arms'] for _ in (onset / 'run/native' / role / 'source_camera').glob('capture_*.json')))
    prefix_steps = sum((r['decisions'] for r in load(onset / 'run/temporal/receipt.json')['native_policy_audit']['roles'].values()))
    if captures <= 0:
        raise ValueError('Measured prefix has no retained camera acquisitions')
    estimated_frames = math.ceil(measurement['full_declared_decisions'] * captures / prefix_steps)
    later_estimate = native['elapsed_s'] * measurement['full_declared_decisions'] / sum((r['decisions'] for r in load(onset / 'run/temporal/receipt.json')['native_policy_audit']['roles'].values()))
    write(config / 'onset-evidence.json', {'onset_audit': {'path': str(onset / 'run/controls-audit/summary.json'), 'sha256': digest(onset / 'run/controls-audit/summary.json')}, 'onset_native': {'path': str(onset / 'run/native/result.json'), 'sha256': digest(onset / 'run/native/result.json')}, 'latest_prefix_extrapolated_s': later_estimate, 'conservative_prefix_extrapolated_s': measurement['estimated_native_wall_s'], 'selection': 'Retain the larger verified same-path process-memory peak and slower accepted-prefix estimate; later phases remain unmeasured, and estimates are not liveness deadlines.'})
    command = ['jwst-gpu-preflight', 'record', '--workload', 'render', '--out', str(config / 'gpu-sizing.json'), '--uuid', size['device_uuid'], '--gres', size['gres'], '--identity', 'code_sha=' + size['code_sha'], '--identity', 'source_tree_sha256=' + digest(config / 'sizing.json')]
    for key, value, source, evidence in [('workers', size['workers']['value'], 'measured', str(config / 'measurement.json')), ('frames_per_process', estimated_frames, 'derived', str(onset / 'run/native') + ' source_camera acquisition census scaled by declared/prefix decisions'), ('resolution', size['resolution']['value'], 'protocol', size['resolution']['evidence']), ('spp', size['samples_per_pixel']['value'], 'protocol', size['samples_per_pixel']['evidence'])]:
        command += ['--set', key + '=' + json.dumps(value, separators=(',', ':')) + ':' + source + ':' + evidence]
    subprocess.run(command, check=True)
    if getattr(args, 'bottleneck_attempt', None):
        from factorial_activity_admission import verdict as factorial_verdict
        verdict = factorial_verdict(config, memory_probe, args.bottleneck_attempt)
        write(config/'preflight-result.json', {'returncode': verdict.returncode, 'stdout': verdict.stdout, 'stderr': verdict.stderr})
        if verdict.returncode:
            raise ValueError(f'Full factorial admission refused; retained at {config}')
    else:
        subprocess.run(['jwst-gpu-preflight', 'verdict', '--record', str(config / 'gpu-sizing.json'), '--probe', str(config / 'preflight-probe.json'), '--ladder', str(config / 'ladder.json')], check=True)
    comment = subprocess.check_output(['jwst-gpu-plan', 'comment', str(config / 'plan.json')], text=True).strip()
    shutil.copy2(memory_probe/'evidence.py' if getattr(args, 'bottleneck_attempt', None) else repo/'benchmark/notebooks/g2_operating_profile_evidence.py', root/'evidence.py')
    subprocess.run(['jwst-nb', 'build', str(root / 'evidence.py')], check=True)
    old = load(onset / 'submission.json')
    env = {k: v.replace(str(onset), str(root)) for k, v in old['environment'].items()}
    env['G2_OPERATING_SIZING'] = str(config / 'sizing.json')
    partition = subprocess.check_output(['scontrol', 'show', 'partition', 'batch', '-o'], text=True)
    qos = subprocess.check_output(['sacctmgr', 'show', 'qos', 'normal', 'format=Name,MaxWall', '-P'], text=True)
    limit = next((line.split('|')[1] for line in qos.splitlines() if line.startswith('normal|')))
    days, clock = limit.split('-') if '-' in limit else ('0', limit)
    hours, mins, seconds = map(int, clock.split(':'))
    limit_minutes = int(days) * 24 * 60 + hours * 60 + mins + seconds / 60
    headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM', '0.50'))
    if not math.isfinite(headroom) or headroom <= 0:
        raise ValueError('Scheduler wall headroom must be finite and positive')
    minutes = math.ceil(measurement['estimated_native_wall_s'] * (1 + headroom) / 60)
    if minutes > limit_minutes:
        raise ValueError('Measured flight duration exceeds normal QoS; resolve scheduling before launch')
    cmd = ['sbatch', '--parsable', '--no-requeue', '--partition=batch', '--time=' + str(minutes), '--ntasks=1', '--gres=' + size['gres'], '--cpus-per-task=' + str(size['cpus']['value']), '--mem=' + str(size['ram_gib']['value']) + 'G', '--job-name=g2-controls-full', '--output=' + str(root / 'notebook.log'), '--comment=' + comment, str(repo / 'benchmark/sbatch/operating_profile.sbatch')]
    write(root / 'submission.json', {'command': cmd, 'environment': env, 'commit': size['code_sha'], 'expected_native_wall_s': measurement['estimated_native_wall_s'], 'scheduler_limit_minutes': minutes, 'headroom_fraction': headroom, 'partition_evidence': partition, 'qos_evidence': qos, 'constraint': 'Normal QoS requires finite wall time despite the unlimited partition. Derive the external limit from the slower matched prefix plus configured headroom; the liveness monitor does not cancel on elapsed time.'})
    shutil.copy2(__file__, root / 'launcher.py')
    paths = [root / 'submission.json', root / 'evidence.ipynb', Path(__file__).resolve(), Path(__file__).with_name('operating_run_watch.py'), repo / 'benchmark/sbatch/operating_profile.sbatch', repo / 'benchmark/notebooks/g2_operating_profile_evidence.py']
    paths += list(config.rglob('*.json')) + list((root / 'enrollment').glob('*.json'))
    if getattr(args, 'bottleneck_attempt', None):
        paths.append(Path(__file__).with_name('factorial_activity_admission.py'))
    paths += list((repo / 'benchmark/src/temporal').glob('*.py'))
    for key in ('G2_OPERATING_HARNESS', 'G2_OPERATING_RUNTIME', 'G2_OPERATING_FACTORY'):
        paths += [p for p in Path(env[key]).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    write(root / 'launch-identity.json', {'schema': 'g2_full_launch_identity_v1', 'files': {str(p): digest(p) for p in paths}, 'runtime_repo': str(repo), 'commit': size['code_sha']})
    print(f"Prepared full-flight attempt={root} submitted=False interpreter={python}", flush=True)
    return root

def check_submission(attempt):
    attempt = Path(attempt).resolve()
    reason = refusal(attempt)
    if reason:
        raise ValueError(reason)
    status_path = attempt / 'launch-status.json'
    if status_path.exists() and load(status_path).get('preflight_passed') is not True:
        raise ValueError('Event-window GPU preflight did not pass; submission refused')
    if (attempt / 'job_id.txt').exists() or (attempt / 'submission-started.json').exists():
        raise ValueError('Submission already recorded or outcome unknown; inspect scheduler before any recovery')
    if (attempt / 'run/native').exists():
        raise ValueError('Native output already exists; create a fresh attempt')
    identity = load(attempt / 'launch-identity.json')
    for name, expected in identity['files'].items():
        if digest(name) != expected:
            raise ValueError(f'Prepared launch input changed: {name}')
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=identity['runtime_repo'], text=True).strip()
    if actual != identity['commit']:
        raise ValueError('Native checkout changed after preparation')
    config = attempt / 'configuration'
    spec = load(attempt / 'submission.json')
    verification = Path(tempfile.mkdtemp(prefix='launch_check_', dir=attempt))
    shutil.copy2(config / 'gpu-sizing.json', verification / 'gpu-sizing.json')
    if spec.get('capture_only'):
        from separate_arm_full import check_preflight
        check_preflight(attempt, verification)
    elif (config/'factorial-admission.json').exists():
        from factorial_activity_admission import verdict as factorial_verdict
        bound = load(config/'factorial-admission.json')
        if not bound['submission_allowed'] or digest(bound['bottleneck']['path']) != bound['bottleneck']['sha256']:
            raise ValueError('Prepared factorial admission is refused or changed')
        ladder = load(bound['bottleneck']['path'])
        shutil.copy2(config/'preflight-probe.json', verification/'preflight-probe.json')
        checked = factorial_verdict(verification, Path(ladder['selected']), [Path(p['root']) for p in ladder['points']])
        if checked.returncode:
            raise ValueError(f'Live factorial admission refused; retained at {verification}')
    else:
        subprocess.run(['jwst-gpu-preflight', 'verdict', '--record', str(verification / 'gpu-sizing.json'), '--probe', str(config / 'preflight-probe.json'), '--ladder', str(config / 'ladder.json')], check=True)
    comment = subprocess.check_output(['jwst-gpu-plan', 'comment', str(config / 'plan.json')], text=True).strip()
    if '--comment=' + comment not in spec['command']:
        raise ValueError('Prepared GPU plan comment changed')
    return spec

def submit(attempt):
    attempt = Path(attempt).resolve()
    reason = refusal(attempt)
    if reason:
        raise ValueError(reason)
    with (attempt / 'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = check_submission(attempt)
        write(attempt / 'submission-started.json', {'command': spec['command'], 'status': 'unknown_until_scheduler_receipt'})
        result = subprocess.run(spec['command'], cwd=spec['environment']['G2_OPERATING_REPO'], env={**os.environ, **spec['environment']}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        write(attempt / 'submission-result.json', {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
        if result.returncode or not result.stdout.strip().isdecimal():
            raise RuntimeError('Submission outcome requires inspection; see submission-result.json; automatic retry refused')
        job = result.stdout.strip()
        (attempt / 'job_id.txt').write_text(job + '\n')
        command = [spec['environment']['G2_OPERATING_NOTEBOOK_PYTHON'], '-B', str(Path(__file__).with_name('operating_run_watch.py')), '--attempt', str(attempt), '--job-id', job, '--sizing', str(attempt / 'configuration/sizing.json')]
        with (attempt / 'watcher.log').open('ab') as output:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        write(attempt / 'watcher.json', {'pid': process.pid, 'command': command})
        print(f"Submitted job={job} attempt={attempt} watcher={attempt / 'watcher.log'}; waiting for first native progress", flush=True)
    poll_s = float(os.environ.get('G2_OPERATING_WATCH_POLL_S', '30'))
    if not math.isfinite(poll_s) or poll_s <= 0:
        raise ValueError('Watcher poll cadence must be positive')
    while True:
        status = load(attempt / 'watch/status.json') if (attempt / 'watch/status.json').exists() else {}
        if status.get('terminal'):
            raise RuntimeError(f'Job reached terminal state before startup verification: {status}')
        if status.get('state') == 'RUNNING' and status.get('progress'):
            print(f"Native startup verified job={job} progress={status['progress']} watcher={attempt / 'watcher.log'}", flush=True)
            return
        if process.poll() is not None:
            raise RuntimeError(f"Watcher stopped; inspect scheduler and {attempt / 'watcher.log'}")
        print(f"Waiting job={job} state={status.get('state', 'unknown')} evidence={attempt / 'watch/status.json'}", flush=True)
        time.sleep(poll_s)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    preparation = commands.add_parser('prepare')
    preparation.add_argument('--bottleneck-attempt', action='append', type=Path)
    preparation.add_argument('--case', help='Enrolled factorial case; defaults to the onset case')
    for name in ('onset', 'memory-probe', 'prior-sizing', 'cohort', 'output-parent'):
        preparation.add_argument('--' + name, type=Path, required=True)
    for name in ('check', 'submit'):
        command = commands.add_parser(name)
        command.add_argument('--attempt', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare_attempt(args)
    elif args.command == 'check':
        check_submission(args.attempt)
        print(f"Prepared submission verified attempt={args.attempt}; submitted=False", flush=True)
    else:
        submit(args.attempt)
