"""Aggregate receipt-level flight evidence without executing or changing the simulator."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'generation'))
from run_roots import refusal
from control_acceptance_contract import condition

SOURCES = {
    'admission': ('run/native/admission.json', None),
    'operating': ('run/native/operating-admission.json', 'g2_native_operating_admission_v1'),
    'enrollment': ('enrollment/enrollment.json', 'g2_native_temporal_enrollment_v1'),
    'native': ('run/native/result.json', 'g2_group3_pilot_run_v1'),
    'audit': ('run/audit/summary.json', 'g2_sensor_operating_audit_v1'),
    'safety': ('run/safety/summary.json', 'g2_native_safety_audit_v1'),
    'controls': ('run/controls-audit/summary.json', 'g2_native_control_audit_v1'),
    'temporal': ('run/temporal/receipt.json', 'g2_native_temporal_export_v1'),
    'policy': ('run/native/review/report.json', 'g2_group3_pilot_review_v1'),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


class Snapshot:
    """Read each receipt once and retain the exact bytes used in the report."""

    def __init__(self, attempt):
        self.attempt, self.files, self.errors, self.links = attempt, {}, [], {}
        self.external = {}

    def read(self, relative, schema=None):
        path = (self.attempt/relative).resolve()
        if not path.is_relative_to(self.attempt):
            self.errors.append(f'Escaping receipt path: {relative}')
            return None
        try:
            if relative not in self.files:
                self.files[relative] = path.read_bytes()
            value = json.loads(self.files[relative])
            if not isinstance(value, dict) or (schema is not None and value.get('schema') != schema):
                raise ValueError('Unsupported receipt schema')
            return value
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            self.errors.append(f'{relative}: {error}')
            return None

    def link(self, relative, expected):
        path = (self.attempt/relative).resolve()
        if not path.is_relative_to(self.attempt):
            self.errors.append(f'Escaping linked path: {relative}')
            return
        try:
            if relative in self.files:
                actual = sha(self.files[relative])
            else:
                with path.open('rb') as stream:
                    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            self.links[relative] = {'expected_sha256': expected, 'actual_sha256': actual}
            if actual != expected:
                raise ValueError('Receipt checksum mismatch')
        except (OSError, ValueError) as error:
            self.errors.append(f'{relative}: {error}')


def aggregate(snapshot, accounting, job):
    """Distinguish complete records, failed checks and absent scientific evidence."""
    sources = {key: snapshot.read(*spec) for key, spec in SOURCES.items()}
    execution_path = f'run/executions/{job}/proof.json'
    execution = snapshot.read(execution_path)
    if execution:
        if execution.get('job_id') != job:
            snapshot.errors.append('Execution proof belongs to another scheduler job')
        for name, field in (('run/audit/summary.json', 'summary_sha256'), ('run/safety/summary.json', 'safety_summary_sha256'), ('run/temporal/receipt.json', 'temporal_receipt_sha256')):
            snapshot.link(name, execution.get(field))
        if 'control_summary_sha256' in execution:
            snapshot.link('run/controls-audit/summary.json', execution['control_summary_sha256'])
    gates = []
    def gate(name, condition, evidence, detail, absent='pending'):
        status = absent if condition is None else 'passed' if condition is True else 'failed'
        if evidence not in ('accounting.csv', 'sources.json'):
            evidence = 'sources/'+evidence
        gates.append({'gate': name, 'status': status, 'evidence': evidence, 'detail': detail})
    exact = [row for row in accounting if row.get('JobID') == job]
    state = exact[-1]['State'].split()[0].rstrip('+') if exact else 'UNKNOWN' if job else 'NOT_SUBMITTED'
    steps = [row for row in accounting if row.get('JobID', '').startswith(job+'.')]
    active = state in ('PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED', 'UNKNOWN', 'NOT_SUBMITTED')
    scheduler = None if active else state == 'COMPLETED' and exact[-1]['ExitCode'] == '0:0' and bool(steps) and all(row['State']=='COMPLETED' and row['ExitCode']=='0:0' for row in steps)
    gate('scheduler', scheduler, 'accounting.csv', f'Job {job}: {state}; all recorded steps must complete successfully')
    admission, native, audit, safety, controls, temporal, policy = (sources[key] for key in ('admission', 'native', 'audit', 'safety', 'controls', 'temporal', 'policy'))
    enrollment = sources['enrollment']
    contract = None
    if enrollment:
        try:
            contract = condition(enrollment, snapshot.external)
        except (OSError, ValueError, KeyError, TypeError) as error:
            snapshot.errors.append(f'Control condition: {error}')
    gate('control_condition', contract is not None if enrollment else None, SOURCES['enrollment'][0], 'Condition, planned family and pre-generation split must agree')
    if sources['operating']:
        ref = sources['operating'].get('temporal_enrollment', {})
        if Path(ref.get('path', '')).resolve() != snapshot.attempt/'enrollment/enrollment.json':
            snapshot.errors.append('Operating admission names another enrollment')
        snapshot.link('enrollment/enrollment.json', ref.get('sha256'))
    if enrollment and Path(enrollment.get('native_root', '')).resolve() != snapshot.attempt/'run/native':
        snapshot.errors.append('Enrollment names another native attempt')
    planned = set(admission.get('protocol', {}).get('arms', {})) if admission else set()
    roles = {}
    gate('native_execution', native.get('runtime_executed') is True if native else None, SOURCES['native'][0], 'Actual runtime execution is required')
    role_sets = [set(value.get('roles', {})) for value in (safety, controls) if value is not None]
    if native is not None:
        role_sets.append(set(native.get('arms', {})))
    role_complete = all(value == planned for value in role_sets) if planned and native and safety and controls else None
    gate('role_completeness', role_complete, SOURCES['admission'][0], 'Every admitted lighting arm must occur in each required result')
    if native:
        native_sha = sha(snapshot.files[SOURCES['native'][0]])
        for key, field in (('safety', 'native_result_sha256'), ('controls', 'native_sha256')):
            if sources[key]:
                snapshot.link(SOURCES['native'][0], sources[key].get(field))
        if temporal:
            ref = temporal.get('native', {})
            if Path(ref.get('path', '')).resolve() != snapshot.attempt/'run/native/result.json':
                snapshot.errors.append('Temporal receipt names another native attempt')
            snapshot.link(SOURCES['native'][0], ref.get('sha256'))
        if policy and policy.get('input_files', {}).get('result.json') != native_sha:
            snapshot.errors.append('Policy review is not bound to the native result')
    if audit:
        snapshot.link('run/audit/identity.json', audit.get('identity_sha256'))
        audit_identity = snapshot.read('run/audit/identity.json')
        if audit_identity:
            for name, data in snapshot.files.items():
                if name.startswith('run/native/') and audit_identity.get('source_files', {}).get(name.removeprefix('run/native/')) != sha(data):
                    snapshot.errors.append(f'Native receipt changed since the operating audit: {name}')
    if controls:
        snapshot.link('run/controls-audit/samples.csv', controls.get('samples_sha256'))
    if temporal:
        ref = temporal.get('operating_audit', {})
        if ref.get('path') != 'audit/summary.json':
            snapshot.errors.append('Temporal receipt names another operating audit')
        snapshot.link('run/audit/summary.json', ref.get('sha256'))
        for ref in temporal.get('episodes', {}).values():
            snapshot.link('run/'+ref.get('path', ''), ref.get('sha256'))
    for role in sorted(planned):
        s = safety.get('roles', {}).get(role, {}) if safety else {}
        c = controls.get('roles', {}).get(role, {}) if controls else {}
        p = policy.get('arms', {}).get(role, {}) if policy else {}
        declared = native.get('arms', {}).get(role, {}).get('mission', {}).get('episode_length_steps') if native else None
        roles[role] = {'declared_steps': declared, 'recorded_steps': s.get('steps'), 'full_horizon_recorded': s.get('full_horizon_recorded'),
                       'before_event': c.get('before_event'), 'during_event': c.get('during_event'), 'after_event': c.get('after_event'),
                       'damage_restored': c.get('damage_restored'), 'sampled_violation_counts': s.get('sampled_violation_counts'),
                       'abort_requested_steps': s.get('abort_requested_steps'), 'abort_completed_events': s.get('abort_completed_events'),
                       'abort_failed_events': s.get('abort_failed_events'), 'inspection_steps': s.get('inspection_steps'),
                       'termination_reason': s.get('termination_reason'), 'accepted_guidance_changes': p.get('accepted_guidance_changes'),
                       'accepted_routes': p.get('accepted_routes'), 'subsequent_captures': p.get('subsequent_captures')}
    full = None
    if role_complete is not None:
        full = role_complete and native.get('probe_steps') is None and safety.get('all_full_horizons_recorded') is True and all(type(row['declared_steps']) is int and row['declared_steps'] > 0 and row['recorded_steps'] == row['declared_steps'] and row['full_horizon_recorded'] is True for row in roles.values())
    gate('full_horizons', full, SOURCES['safety'][0], 'A bounded prefix is not a complete declared mission')
    gate('event_coverage', all(type(row[key]) is int and row[key] > 0 for row in roles.values() for key in ('before_event', 'during_event', 'after_event')) if controls and roles and role_complete else None, SOURCES['controls'][0], 'All conditions require acquisitions before, during and after the matched intervention window; disabled radiation remains background-only')
    gate('count_agreement', controls.get('exact_count_agreement') is True if controls else None, SOURCES['controls'][0], 'Native auxiliary counts must match the enrolled realization')
    gate('damage_restoration', all(row['damage_restored'] is True for row in roles.values()) if controls and roles and role_complete else None, SOURCES['controls'][0], 'Every arm must finish with its original damage state, including damage-disabled controls')
    causal = audit.get('native_policy_executed') is True and audit.get('retrospective_policy_passed') is True and type(temporal.get('forbidden_fields_in_windows')) is int and temporal['forbidden_fields_in_windows'] == 0 if audit and temporal else None
    gate('causal_export', causal, SOURCES['temporal'][0], 'Use the existing conditional timing and forbidden-field audit; no calibration is inferred')
    gate('state_consistency', safety.get('all_state_checks_passed') is True if safety else None, SOURCES['safety'][0], 'Recorded native states must agree with the independent reconstruction')
    safe = all(row.get('sampled_safety_passed') is True for row in safety.get('roles', {}).values()) if safety and role_complete else None
    gate('sampled_safety', safe, SOURCES['safety'][0], 'Reported sampled violations remain distinct from continuous safety')
    gate('policy_outcomes', policy.get('trajectory_candidate') is True if policy else None, SOURCES['policy'][0], '; '.join(policy.get('pending', [])) if policy else 'Policy review is absent')
    abort = None
    if safety and roles and all(type(row['abort_requested_steps']) is int for row in roles.values()):
        if any(row['abort_failed_events'] for row in roles.values()):
            abort = False
        elif any(row['abort_requested_steps'] for row in roles.values()):
            abort = all(row['abort_completed_events'] > 0 for row in roles.values() if row['abort_requested_steps'])
    gate('abort_exercise', abort, SOURCES['safety'][0], 'No abort request means the abort path was not exercised', absent='not_exercised' if safety else 'pending')
    dynamics = True if safety and safety.get('full_dynamics_validated') is True and safety.get('continuous_safety_proven') is True else None
    gate('full_dynamics_safety', dynamics, SOURCES['safety'][0], 'Recorded-state checks do not prove force-model equivalence or continuous safety', absent='unverified')
    gate('observability', None, SOURCES['controls'][0], 'No accepted observation-based radiation/damage observability receipt is supported; onset is not observability', absent='unverified')
    notebook = snapshot.read('evidence.ipynb')
    cells = [cell for cell in notebook.get('cells', []) if cell.get('cell_type') == 'code'] if notebook else []
    notebook_passed = bool(cells) and all(cell.get('execution_count') is not None and cell.get('outputs') and not any(o.get('output_type')=='error' for o in cell['outputs']) for cell in cells) if notebook else None
    gate('executed_notebook', None if active and not notebook_passed else notebook_passed, 'evidence.ipynb', 'Every code cell must execute with retained output and no errors')
    gate('release_proof', None, 'evidence.ipynb', 'PDF and sealed custody require the separate project retention process', absent='unverified')
    missing = [spec[0] for key, spec in SOURCES.items() if sources[key] is None]
    if execution is None:
        missing.append(execution_path)
    integrity = False if snapshot.errors else None if missing else True
    gate('receipt_links', integrity, 'sources.json', 'Receipt checksum links verified; raw image buffers and GPU metrics are not recomputed')
    if integrity is not True:
        for row in gates:
            if row['status'] == 'passed' and row['gate'] not in ('scheduler', 'executed_notebook'):
                row.update(status='unverified', detail=row['detail']+'; complete receipt integrity is unavailable')
    data_gates = {'scheduler', 'control_condition', 'native_execution', 'role_completeness', 'full_horizons', 'event_coverage', 'count_agreement', 'damage_restoration', 'causal_export', 'state_consistency', 'executed_notebook', 'receipt_links'}
    return {'schema': 'g2_flight_acceptance_report_v2', 'job_id': job, 'scheduler_state': state, 'roles': roles, 'gates': gates,
            'condition': contract, 'missing_receipts': missing, 'integrity_errors': snapshot.errors,
            'full_flight_verified': all(row['status']=='passed' for row in gates if row['gate'] in data_gates),
            'scientific_acceptance': all(row['status']=='passed' for row in gates),
            'qualification': 'Receipt-level factorial-condition assessment; no rendering, tensor reduction, detector calibration or raw-artifact revalidation'}


def run(attempt, output):
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    reason = refusal(output)
    if reason or output.is_relative_to(attempt) or attempt.is_relative_to(output) or output.exists():
        raise ValueError(reason or 'Report output must be new and separate from its source attempt')
    job_data = (attempt/'job_id.txt').read_bytes() if (attempt/'job_id.txt').exists() else None
    job = job_data.decode().strip() if job_data is not None else ''
    if job_data is not None and not job.isdecimal():
        raise ValueError('Attempt must name a numeric Slurm job id')
    print(f'Acceptance start attempt={attempt} job={job} stage=receipt_metadata_only output={output}', flush=True)
    command = ['sacct', '-j', job, '--duplicates', '--parsable2', '--format=JobID,State%40,ExitCode,Elapsed,Start,End']
    accounting = subprocess.check_output(command, text=True) if job else 'JobID|State|ExitCode|Elapsed|Start|End|\n'
    snapshot = Snapshot(attempt)
    if job_data is not None:
        snapshot.files['job_id.txt'] = job_data
    report = aggregate(snapshot, list(csv.DictReader(accounting.splitlines(), delimiter='|')), job)
    report.update(attempt=str(attempt), observed_at=datetime.now(timezone.utc).isoformat(), implementation_sha256=sha(Path(__file__).read_bytes()))
    output.mkdir(parents=True)
    manifest = {}
    for name, data in snapshot.files.items():
        target = output/'sources'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        write(target, data)
        manifest[name] = {'sha256': sha(data), 'bytes': len(data)}
    external = {}
    for original, data in snapshot.external.items():
        name = 'external/'+sha(data)+'.json'
        target = output/name
        target.parent.mkdir(parents=True, exist_ok=True)
        write(target, data)
        external[original] = {'snapshot': name, 'sha256': sha(data)}
    report['external_sources'] = external
    report['contract_implementation_sha256'] = sha(Path(__file__).with_name('control_acceptance_contract.py').read_bytes())
    write(output/'accounting.csv', accounting.encode())
    manifest['accounting.csv'] = {'sha256': sha(accounting.encode()), 'command': command if job else None}
    report['verified_links'] = snapshot.links
    write(output/'sources.json', (json.dumps(manifest, sort_keys=True)+'\n').encode())
    report['sources_sha256'] = sha((output/'sources.json').read_bytes())
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=['gate', 'status', 'evidence', 'detail'])
    writer.writeheader()
    writer.writerows(report['gates'])
    write(output/'gates.csv', stream.getvalue().encode())
    write(output/'report.json', (json.dumps(report, sort_keys=True, allow_nan=False)+'\n').encode())
    print(f'Acceptance finished job={job} full_flight_verified={report["full_flight_verified"]} scientific_acceptance={report["scientific_acceptance"]} missing={len(report["missing_receipts"])} errors={len(report["integrity_errors"])} output={output}', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-full-flight', action='store_true')
    args = parser.parse_args()
    result = run(args.attempt, args.output)
    raise SystemExit(2 if args.require_full_flight and not result['full_flight_verified'] else 0)
