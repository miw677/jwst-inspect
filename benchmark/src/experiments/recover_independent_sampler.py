"""Recover a formatting-only diagnostic failure without repeating retained captures."""
import argparse
from contextlib import contextmanager
import csv
from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
import jupytext
import verify_independent_sampler as original_verifier
from bind_native_monitoring import binding
from handoff import digest, install, load_json
from native_nvml_activity import reading, steady_windows, verify
from native_nvml_policy import recorded, validate
from native_nvml_retry import verify as verify_attempts
from verify_independent_sampler import intervention, monitor_files
from verify_monitoring_candidate import lines, override_refusals, reference, require


@contextmanager
def recorded_environment(environment):
    """Restore only declared numeric controls, without changing scheduler identity."""
    require('SLURM_JOB_ID' not in environment, 'Recovery cannot impersonate the original scheduler job')
    previous = {key:os.environ.get(key) for key in environment}
    try:
        os.environ.update(environment)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def numeric_environment(environment, candidate):
    """Accept equivalent finite numeric spelling only for the explicitly bound controls."""
    expected = {**candidate['sampler_environment'], **candidate['intervention_environment']}
    integer = {'G2_NATIVE_PROCESS_SAMPLE_S', 'G2_SAMPLER_TEST_DECISIONS', 'G2_ACTIVITY_MIN_STEADY_SAMPLES'}
    changes = {}
    for key, canonical in expected.items():
        require(key in environment, f'Recovery cannot add an absent launch control: {key}')
        actual = environment[key]
        try:
            left, right = Decimal(actual), Decimal(canonical)
        except (InvalidOperation, TypeError) as error:
            raise ValueError(f'Recovery control is not numeric: {key}') from error
        require(left.is_finite() and right.is_finite() and left == right and right > 0,
                f'Recovery would change the recorded control: {key}')
        require(key not in integer or left == left.to_integral_value(), f'Recovery integer control is fractional: {key}')
        if actual != canonical:
            changes[key] = {'submitted':actual, 'canonical':canonical}
    frozen = binding(environment, overrides={})
    require(frozen['nvml_policy'] == candidate['policy']
            and frozen['nvml_sampler_environment'] == candidate['sampler_environment'],
            'Recovery changes the prospectively frozen sampler policy')
    return changes


def failed_proof(attempt):
    """Require the exact terminal formatting failure after every earlier notebook cell."""
    attempt = Path(attempt).resolve()
    job = (attempt/'job_id.txt').read_text().strip()
    require(job.isdecimal(), 'Original diagnostic job identifier is invalid')
    command = ['sacct', '-j', job, '--duplicates', '--parsable2', '--format=JobID,State%40,ExitCode,ElapsedRaw,Start,End']
    raw = subprocess.check_output(command, text=True, stderr=subprocess.PIPE)
    rows = list(csv.DictReader(raw.splitlines(), delimiter='|'))
    require(len([row for row in rows if row['JobID'] == job]) == 1
            and {job, job+'.batch', job+'.0'} <= {row['JobID'] for row in rows}
            and all(row['State'] == 'FAILED' and row['ExitCode'] == '1:0' for row in rows),
            f'Original diagnostic does not have the required terminal failure: {raw}')
    actual, source = load_json(attempt/'evidence.ipynb'), jupytext.read(attempt/'evidence.py')
    shape = lambda cells:[(cell['cell_type'], ''.join(cell['source'])) for cell in cells]
    cells = [cell for cell in actual['cells'] if cell['cell_type'] == 'code']
    require(shape(actual['cells']) == shape(source['cells']) and cells
            and all(cell['execution_count'] is not None and cell['outputs'] for cell in cells),
            'Failed notebook source parity or completed execution prefix differs')
    errors = [(index, out) for index, cell in enumerate(cells) for out in cell['outputs'] if out['output_type'] == 'error']
    require(len(errors) == 1 and errors[0][0] == len(cells)-1
            and errors[0][1]['ename'] == 'ValueError'
            and errors[0][1]['evalue'] == 'Independent diagnostic environment changed after preparation'
            and 'verify_independent_sampler' in ''.join(cells[-1]['source'])
            and (attempt/'evidence.html').stat().st_size > 0,
            'Recovery requires only the known final verification environment error')
    require(not (attempt/'run/independent-sampler-verification.json').exists(),
            'Original diagnostic already has a final verification; recovery is not applicable')
    exit_path = attempt/'run/executions'/job/'native-exit.json'
    require(load_json(exit_path)['returncode'] == 0, 'Original native capture did not finish successfully')
    return {'job':job, 'scheduler':{'command':command, 'stdout':raw, 'rows':rows}, 'code_cells':len(cells),
            'error':errors[0][1], 'notebook':reference(attempt/'evidence.ipynb'), 'native_exit':reference(exit_path)}


def inventory(root):
    """Hash retained files without decoding captures or repeating scientific reductions."""
    result = {}
    for path in sorted(root.rglob('*')):
        require(not path.is_symlink(), f'Retained proof includes a symbolic link: {path}')
        if path.is_file():
            before = path.stat()
            checksum = digest(path)
            after = path.stat()
            require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                    (after.st_size, after.st_mtime_ns, after.st_ino), f'Retained proof changed while hashing: {path}')
            result[str(path.relative_to(root))] = {'sha256':checksum, 'bytes':after.st_size}
    require(result, 'Retained proof inventory is empty')
    return result


def evaluate(attempt):
    """Verify prospectively bound diagnostics without upgrading any earlier trajectory."""
    mode = 'normal'
    attempt = Path(attempt).resolve()
    repo = Path(load_json(attempt/'probe-identity.json')['repo']).resolve()
    output, native = attempt/'run', attempt/'run/native'
    root = native/'process-activity'
    candidate = load_json(attempt/'independent-sampler-candidate.json')
    prospective = load_json(attempt/'monitoring-candidate.json')
    spec, identity = load_json(attempt/'submission.json'), load_json(attempt/'probe-identity.json')
    size, receipt = load_json(attempt/'configuration/sizing.json'), load_json(root/'receipt.json')
    collected, started = load_json(root/'identity.json'), load_json(native/'started.json')
    require(mode in ('normal', 'fault') and candidate['mode'] == prospective['mode'] == mode,
            'Independent sampler diagnostic mode differs')
    require(spec['environment']['G2_OPERATING_REPO'] == identity['repo'] == str(repo)
            and spec['commit'] == identity['commit'] == size['code_sha'], 'Independent sampler repository binding differs')
    require(candidate['role'] == spec['environment']['G2_NATIVE_ARM'] == size['separate_arm']['value']
            and type(candidate['decisions']) is int and candidate['decisions'] > 0
            and candidate['decisions'] == size['probe_steps']['value'], 'Independent diagnostic enrolled prefix differs')
    policy = recorded(receipt)
    frozen = binding(spec['environment'], overrides={})
    require(policy == candidate['policy'] == prospective['policy'] == size['nvml_policy'] == identity['nvml_policy'] == frozen['nvml_policy']
            and candidate['sampler_environment'] == frozen['nvml_sampler_environment'] == size['nvml_sampler_environment'] == identity['nvml_sampler_environment'],
            'Prospective independent monitoring policy differs from collection')
    baseline = validate(prospective['baseline_policy'], policy['cadence_s'])
    require(all(policy[key] == baseline[key] for key in ('cadence_s', 'retry_interval_s', 'retry_budget_s'))
            and all(policy[key] > baseline[key] for key in ('collector_gap_limit_s', 'driver_age_limit_s')),
            'Independent diagnostic differs from its declared prospective policy changes')
    environment = {**candidate['sampler_environment'], **candidate['intervention_environment']}
    numeric_environment(spec['environment'], candidate)
    require(all(os.environ.get(key) == value for key, value in environment.items()),
            'Recovery evaluation must use the prospectively recorded numeric controls')
    require(all(receipt.get(key) == value for key, value in collected.items())
            and receipt['job'] == started['job_id'] == (attempt/'job_id.txt').read_text().strip()
            and receipt['uuid'] == started['gpu_uuid'] == size['device_uuid'], 'Independent native execution identity differs')
    required = [attempt/name for name in ('independent-sampler-candidate.json', 'monitoring-candidate.json', 'submission.json', 'configuration/sizing.json', 'evidence.py')]
    required += [repo/'benchmark/src/experiments/verify_independent_sampler.py', repo/'benchmark/src/experiments/native_sampler_intervention.py']
    current_repo = Path(__file__).resolve().parents[3]
    require(all(digest(path) == digest(current_repo/path.relative_to(repo)) for path in required[-2:]),
            'Recovery imported verifier or intervention implementation differs from the original')
    require(all(str(path) in identity['files'] for path in required), 'Independent diagnostic input is not prospectively bound')
    for name, checksum in identity['files'].items():
        if Path(name).resolve() != attempt/'evidence.ipynb':
            require(digest(name) == checksum, f'Independent sampler input changed: {name}')
    require(all(identity['files'].get(str(repo/name)) == checksum == digest(repo/name) == digest(current_repo/name) for name, checksum in size['source_tree'].items()),
            'Independent sampler current native source changed')
    sources = {'implementation_sha256':'native_process_activity.py', 'stream_implementation_sha256':'native_pmon_stream.py',
               'nvml_implementation_sha256':'native_nvml_activity.py', 'nvml_retry_implementation_sha256':'native_nvml_retry.py',
               'nvml_policy_implementation_sha256':'native_nvml_policy.py', 'independent_implementation_sha256':'native_independent_monitor.py'}
    require(all(receipt[key] == digest(repo/'benchmark/src/temporal'/name) for key, name in sources.items()),
            'Independent collected implementations differ from the active native source')
    workers, selected, stream = monitor_files(root, receipt)
    retry = verify_attempts(root, receipt, selected, policy['collector_gap_limit_s'])
    observed, spans = intervention(attempt, mode, candidate, receipt, selected, stream)
    bound = load_json(native/candidate['role']/'factorial-activity/receipt.json')
    require(bound['spans'] == len(spans) and bound['trace_sha256'] == digest(native/candidate['role']/'factorial-activity/spans.jsonl')
            and bound['implementation_sha256'] == digest(repo/'benchmark/src/temporal/native_factorial_activity.py'),
            'Independent diagnostic callback evidence changed')
    native_files = {str(path.relative_to(native)):digest(path) for path in sorted(native.rglob('*')) if path.is_file()}
    exit_path = output/'executions'/receipt['job']/'native-exit.json'
    native_exit = load_json(exit_path)
    checks = {'policy_bound':True, 'source_bound':True, 'raw_monitors_bound':True, 'real_pmon_pause':True,
              'nvml_continued_during_pmon_pause':True, 'collector_threads_clean':True}
    detail = {}
    if mode == 'normal':
        measured = load_json(output/'arm-measurement/receipt.json')
        activity = load_json(output/'arm-measurement/activity.json')
        warmup = float(candidate['intervention_environment']['GPU_PREFLIGHT_WARMUP_S'])
        current = verify(root, receipt, min(row['start_ns'] for row in spans), max(row['end_ns'] for row in spans),
                         policy['collector_gap_limit_s'], activity['nvml']['collector_coverage']['minimum_queries'], windows=steady_windows(spans, warmup))
        checks.update(native_completed=native_exit['returncode'] == 0 and receipt['completed'] is True and receipt['failure'] is None,
                      full_prefix=measured['decisions'] == candidate['decisions'] == size['probe_steps']['value'] == len(spans),
                      all_scientific_checks=bool(measured['checks']) and all(value is True for value in measured['checks'].values()),
                      measurement_bound=measured['native_files'] == native_files and measured['sources'] == size['source_tree']
                                        and measured['activity'] == activity and activity['nvml'] == current,
                      monitoring_qualified=measured['qualified'] is True and current['qualified'] is True
                                           and not workers['live_failures'] and not (root/'owner-failure.jsonl').exists())
        detail = {'measurement':reference(output/'arm-measurement/receipt.json'), 'checks':measured['checks'],
                  'decisions':measured['decisions'], 'throughput':measured['throughput'],
                  'collector_coverage':current['collector_coverage'], 'driver_freshness':current['driver_freshness']}
    refusals = override_refusals(receipt)
    warmup = float(candidate['intervention_environment']['GPU_PREFLIGHT_WARMUP_S'])
    windows = steady_windows(spans, warmup)
    readings = [reading(row, policy['driver_age_limit_s']) for row in selected]
    boundary = [{'selected_index':index, **value, 'cycle_status':retry['cycles'][index]['status'],
                 'baseline_status':reading(selected[index], baseline['driver_age_limit_s'])['status'],
                 'in_qualification_window':any(window['begin_ns'] <= value['query_ns'] <= window['end_ns'] for window in windows)}
                for index, value in enumerate(readings) if value['status'] == 'available'
                and baseline['driver_age_limit_s'] < value['age_s'] <= policy['driver_age_limit_s']]
    intervals = [(right['end_ns']-left['end_ns'])/1e9 for left, right in zip(selected, selected[1:])]
    cadence = {'requested_cadence_s':policy['cadence_s'], 'selected_intervals':len(intervals),
               'median_inter_query_s':statistics.median(intervals) if intervals else None,
               'max_inter_query_s':max(intervals) if intervals else None,
               'scope':'Complete retained selected-query stream, including startup and the intentional fault pause when present'}
    required += [attempt/'probe-identity.json', root/'receipt.json', root/'identity.json', root/'sampler-workers.json',
                 exit_path, output/'sampler-intervention-capability.json', output/'sampler-intervention.jsonl', output/'sampler-intervention-events.jsonl']
    report = {'schema':'g2_recovered_independent_sampler_verification_v1', 'mode':mode, 'job':receipt['job'], 'policy':policy, 'baseline_policy':baseline,
              'checks':checks, 'passed':all(value is True for value in checks.values()), 'intervention':observed,
              'cadence':cadence, 'changed_boundary_readings':boundary, 'changed_boundary_exercised':bool(boundary),
              'changed_boundary_exercised_in_qualification':any(row['in_qualification_window'] for row in boundary),
              'detail':detail, 'pmon_samples':receipt['samples'], 'nvml_samples':receipt['nvml_samples'],
              'raw_attempts':retry['attempts'], 'override_refusals':refusals, 'native_files':native_files,
              'references':{str(path):reference(path) for path in required}, 'implementation_sha256':digest(original_verifier.__file__), 'recovery_implementation_sha256':digest(__file__),
              'long_run_admission':False, 'full_mission_accepted':False, 'notebook_execution_verification_pending':True}
    require(report['passed'], 'Independent sampler diagnostic did not pass every native check')
    return report


def recovered_proof(path, attempt):
    """Recheck a separately executed recovery without converting the original job to success."""
    path, attempt = Path(path).resolve(), Path(attempt).resolve()
    result = load_json(path)
    require(result['schema'] == 'g2_independent_sampler_recovery_v1' and result['attempt'] == str(attempt)
            and result['passed'] is True and result['checks'] and all(value is True for value in result['checks'].values())
            and result['original_job_success'] is False and result['repeated_captures'] is False
            and result['full_mission_accepted'] is False and result['long_run_admission'] is False
            and result['recovery_job'] != result['original_job'], 'Independent sampler recovery scope or checks differ')
    require(result['implementation_sha256'] == digest(__file__), 'Independent recovery implementation changed')
    values = [result['verification'], result['original_inventory'], *result['sources'].values()]
    for value in values:
        require(reference(value['path']) == value, f'Independent recovery dependency changed: {value["path"]}')
    candidate = load_json(attempt/'independent-sampler-candidate.json')
    require(numeric_environment(load_json(attempt/'submission.json')['environment'], candidate) == result['numeric_formatting']
            and result['numeric_formatting'], 'Recovered numeric equivalence no longer reproduces')
    original = failed_proof(attempt)
    require(original == result['original_failure'] and original['job'] == result['original_job'],
            'Original failed notebook or accounting changed after recovery')
    require(inventory(attempt) == load_json(result['original_inventory']['path']),
            'Original diagnostic files changed after recovery')
    verification = load_json(result['verification']['path'])
    require(verification['schema'] == 'g2_recovered_independent_sampler_verification_v1'
            and verification['recovery_implementation_sha256'] == digest(__file__)
            and verification['job'] == result['original_job'] and verification['mode'] == 'normal'
            and verification['passed'] is True and all(value is True for value in verification['checks'].values()),
            'Recovered independent normal verification differs')
    return result, verification


def run(attempt, output, recovery_root):
    """Retain a separate scheduled recovery while preserving the failed original proof."""
    attempt, output, recovery_root = (Path(value).resolve() for value in (attempt, output, recovery_root))
    job = os.environ.get('SLURM_JOB_ID', '')
    require(job.isdecimal() and (recovery_root/'job_id.txt').read_text().strip() == job,
            'Recovery requires its own real scheduled attempt')
    require(output != attempt and attempt not in output.parents and output not in attempt.parents
            and output.is_relative_to(recovery_root) and not output.exists(),
            'Recovery output must be fresh and outside all original retained files')
    original = failed_proof(attempt)
    require(job != original['job'], 'Recovery must not impersonate the original failed job')
    before = inventory(attempt)
    candidate = load_json(attempt/'independent-sampler-candidate.json')
    changes = numeric_environment(load_json(attempt/'submission.json')['environment'], candidate)
    require(changes, 'Recovery has no equivalent numeric formatting difference to resolve')
    environment = {**candidate['sampler_environment'], **candidate['intervention_environment']}
    print(f'Independent sampler recovery original_job={original["job"]} recovery_job={job} files={len(before)} numeric_formatting={changes} repeated_captures={False}', flush=True)
    with recorded_environment(environment):
        verification = evaluate(attempt)
    after = inventory(attempt)
    require(before == after, 'Retained diagnostic bytes changed during recovery')
    output.mkdir(parents=True, exist_ok=False)
    install(output/'original-inventory.json', before)
    install(output/'verification.json', verification)
    repo = Path(__file__).resolve().parents[3]
    sources = [Path(__file__), repo/'benchmark/notebooks/g2_independent_sampler_recovery.py',
               Path(original_verifier.__file__), recovery_root/'evidence.py', recovery_root/'submission.json', recovery_root/'job_id.txt']
    checks = {'exact_original_failure':True, 'numeric_equivalence':True, 'native_verification':verification['passed'],
              'original_bytes_unchanged':True, 'all_original_scientific_checks':all(verification['detail']['checks'].values())}
    receipt = {'schema':'g2_independent_sampler_recovery_v1', 'attempt':str(attempt), 'recovery_attempt':str(recovery_root),
               'original_job':original['job'], 'recovery_job':job, 'original_failure':original,
               'numeric_formatting':changes, 'checks':checks, 'passed':all(value is True for value in checks.values()),
               'verification':reference(output/'verification.json'), 'original_inventory':reference(output/'original-inventory.json'),
               'sources':{str(path):reference(path) for path in sources}, 'implementation_sha256':digest(__file__),
               'original_job_success':False, 'repeated_captures':False, 'full_mission_accepted':False,
               'long_run_admission':False, 'notebook_execution_verification_pending':True,
               'scope':'Recover only final metadata verification after a numeric formatting refusal; preserve the original failed notebook and all scientific measurements.'}
    require(receipt['passed'], f'Recovery verification failed: {checks}')
    install(output/'receipt.json', receipt)
    print(f'Independent sampler recovery passed={receipt["passed"]} original_state=FAILED recovery_job={job} receipt={output/"receipt.json"}', flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('attempt', 'output', 'recovery-root'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.attempt, args.output, args.recovery_root)
