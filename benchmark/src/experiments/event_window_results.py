"""Verify completed event windows and retain immutable review snapshots."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from tqdm import tqdm
from full_flight_launch import digest, load, refusal, write


def require(valid, message):
    if not valid:
        raise ValueError(message)


def snapshot(source, target):
    """Reuse an identical proof file or install a new atomic copy."""
    source, target = Path(source), Path(target)
    checksum = digest(source)
    if target.exists():
        require(target.is_file() and digest(target) == checksum, f'Retained proof changed: {target}')
        require(target.stat().st_mode & 0o040, f'Retained proof is not group-readable: {target}')
        print(f'Proof cache hit path={target} age_s={time.time()-target.stat().st_mtime} sha256={checksum}', flush=True)
    else:
        print(f'Proof cache miss source={source} target={target} sha256={checksum}', flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(source, temporary)
            temporary.chmod(0o640)
            require(digest(temporary) == checksum, f'Proof changed while copying: {source}')
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return {'sha256': checksum, 'bytes': target.stat().st_size}


def verify_case(case, selection):
    """Bind scheduler completion, native bytes and executed acceptance receipts."""
    attempt = Path(selection['attempt']).resolve()
    job = str(selection['job'])
    require(job.isdecimal() and (attempt/'job_id.txt').read_text().strip() == job, 'Selected job differs from the attempt')
    command = ['sacct', '-j', job, '--parsable2', '--format=JobID,State%40,ExitCode,ElapsedRaw']
    accounting = subprocess.check_output(command, text=True)
    rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
    exact = [row for row in rows if row['JobID'] == job]
    require(len(exact) == 1 and all(row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0' for row in rows), 'Event proof requires successful terminal scheduler records')
    coverage = selection.get('coverage', 'window')
    require(coverage in ('window', 'onset'), 'Unknown result coverage')
    event = load(attempt/('run/event-window.json' if coverage == 'window' else 'run/event-onset.json'))
    guard = load(attempt/'run/current-probe.json')
    guard_audit = load(attempt/'run/guard-audit/receipt.json')
    controls = load(attempt/'run/controls-audit/summary.json')
    safety = load(attempt/'run/safety/summary.json')
    audit = load(attempt/'run/audit/summary.json')
    native = load(attempt/'run/native/result.json')
    report = load(attempt/'configuration/event-report.json')
    submission = load(attempt/'submission.json')
    require(event['job_id'] == guard['job_id'] == job and event['case'] == report['case'] == submission['case'] == case, 'Event case or job binding differs')
    bindings = {'native_sha256': 'run/native/result.json', 'controls_sha256': 'run/controls-audit/summary.json', 'safety_sha256': 'run/safety/summary.json', 'sizing_sha256': 'configuration/event-report.json'}
    if coverage == 'onset':
        bindings = {'native_sha256':'run/native/result.json', 'controls_sha256':'run/controls-audit/summary.json', 'coverage_sha256':'configuration/coverage.json'}
        plan = load(attempt/'configuration/coverage.json')
        require(plan['mode'] == submission['coverage'] == 'onset' and plan['case'] == case, 'Window-start coverage identity differs')
        require(plan['event_report']['sha256'] == digest(attempt/'configuration/event-report.json'), 'Window-start sizing report differs')
        require(event['onset_passed'] and event['event_window_accepted'] is False and not (attempt/'run/event-window.json').exists(), 'Bounded onset proof must not claim full event acceptance')
    for key, path in bindings.items():
        require(event[key] == digest(attempt/path), f'Event receipt hash differs: {key}')
    require(guard['native_sha256'] == guard_audit['native_result_sha256'] == controls['native_sha256'] == event['native_sha256'], 'Native result binding differs across audits')
    require(safety['native_result_sha256'] == event['native_sha256'], 'State audit belongs to another native result')
    require(guard['controls_sha256'] == event['controls_sha256'] and guard['temporal_sha256'] == digest(attempt/'run/temporal/receipt.json'), 'Guard export binding differs')
    require(event['event_window_passed' if coverage == 'window' else 'onset_passed'] and controls['all_onsets_crossed'] and controls['exact_count_agreement'], 'Event or control audit did not pass')
    require(guard['guard_passed'] and guard_audit['passed'] and guard['model_calls'] == guard_audit['model_calls'] == guard_audit['guarded_requests'], 'Model and guard census differs')
    require(safety['all_state_checks_passed'] and audit['retrospective_policy_passed'] and audit['native_policy_executed'], 'Native state or operating-policy audit did not pass')
    expected_steps = report['probe_steps'] if coverage == 'window' else plan['steps_per_arm']
    require(set(controls['roles']) == set(native['arms']) and native['probe_steps'] == expected_steps, 'Event arm or step census differs')
    require(all(row['before_event'] > 0 and row['during_event'] > 0 and row['damage_restored'] and (row['after_event'] >= report['post_intervals'] if coverage == 'window' else row['during_event'] >= plan['post_intervals']) for row in controls['roles'].values()), 'Event coverage or restoration is incomplete')
    identity = load(attempt/'run/audit/identity.json')
    native_root = attempt/'run/native'
    actual_paths = {str(path.relative_to(native_root)) for path in native_root.rglob('*') if path.is_file()}
    require(actual_paths == set(identity['source_files']), 'Native file census changed after audit')
    for name, checksum in tqdm(identity['source_files'].items(), desc=f'{case} native hashes', unit='file'):
        path = (native_root/name).resolve()
        require(path.is_relative_to(native_root) and digest(path) == checksum, f'Native evidence changed: {name}')
    require(all(identity['source_files'].get(name) == checksum for name, checksum in guard_audit['source_files'].items()), 'Guard and operating audit source censuses differ')
    notebook = load(attempt/'evidence.ipynb')
    cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    require(bool(cells) and all(cell['execution_count'] is not None and cell['outputs'] and all(output['output_type'] != 'error' for output in cell['outputs']) for cell in cells), 'Executed notebook is incomplete or contains errors')
    require((attempt/'evidence.html').stat().st_size > 0, 'Executed HTML export is empty')
    return {'case': case, 'job': job, 'attempt': str(attempt), 'accounting': rows, 'event_accepted': coverage == 'window',
            'elapsed_s': int(exact[0]['ElapsedRaw']), 'roles': controls['roles'], 'model_calls': guard['model_calls'],
            'code_cells': len(cells), 'native_steps_per_arm': native['probe_steps'], 'native_files_verified': len(actual_paths),
            'full_flight_qualified': event['full_flight_qualified'] if coverage == 'window' else False,
            'detector_calibrated': event['detector_calibrated'] if coverage == 'window' else controls['detector_calibrated']}


def collect(config, output):
    """Verify real evidence before writing a separate reusable review package."""
    config, output = Path(config).resolve(), Path(output).resolve()
    reason = refusal(output)
    require(not reason, reason)
    selection = load(config)
    require(bool(selection) and all(Path(case).name == case and case not in ('.', '..') for case in selection), 'Select valid enrolled case identifiers')
    for row in selection.values():
        attempt = Path(row['attempt']).resolve()
        require(not output.is_relative_to(attempt) and not attempt.is_relative_to(output), 'Review output must be separate from native attempts')
    reports = {}
    for case, row in selection.items():
        print(f'Event result verification case={case} attempt={row["attempt"]} job={row["job"]}', flush=True)
        reports[case] = verify_case(case, row)
    paths = ('evidence.py', 'evidence.ipynb', 'evidence.html', 'submission.json', 'enrollment/enrollment.json',
             'configuration/event-report.json', 'run/current-probe.json', 'run/guard-audit/receipt.json',
             'run/controls-audit/summary.json', 'run/audit/summary.json', 'run/audit/identity.json', 'run/safety/summary.json',
             'run/temporal/receipt.json', 'run/cpu-allocation.json', 'run/native/result.json')
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for case, row in reports.items():
        attempt = Path(row['attempt'])
        coverage_paths = ('run/event-window.json',) if row['event_accepted'] else ('run/event-onset.json', 'configuration/coverage.json')
        for name in tqdm(paths+coverage_paths, desc=f'{case} proof snapshots', unit='file'):
            files[str(Path(case)/name)] = snapshot(attempt/name, output/case/name)
        print(f'Coverage verified case={case} job={row["job"]} full_event_accepted={row["event_accepted"]} native_files={row["native_files_verified"]} model_calls={row["model_calls"]} output={output/case}', flush=True)
    result = {'schema': 'g2_event_result_collection_v1', 'config_sha256': digest(config), 'implementation_sha256': digest(__file__),
              'cases': reports, 'files': files, 'all_events_accepted': all(row['event_accepted'] for row in reports.values()), 'sealed': False,
              'qualification': 'Selected event windows only; preserve native mission, calibration and observability limitations'}
    if (output/'receipt.json').exists():
        require(load(output/'receipt.json') == result, 'Existing result receipt differs; use a new review directory')
    else:
        write(output/'receipt.json', result)
    print(f'Event result collection verified cases={len(reports)} receipt={output/"receipt.json"}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    collect(args.config, args.output)
