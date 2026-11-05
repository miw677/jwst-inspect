"""Close terminal normal and fault monitoring proofs without admitting a trajectory."""
import argparse
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from bind_native_monitoring import binding
from full_flight_launch import digest, load
from full_monitoring_binding import notebook
from handoff import install
from native_nvml_activity import verify as verify_activity
from verify_independent_sampler import intervention, monitor_files
from recover_independent_sampler import numeric_environment, recovered_proof
from verify_monitoring_candidate import require


@contextmanager
def recorded_environment(environment):
    """Evaluate each retained contract with its explicit controls and restore the caller."""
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


def accounting(attempt, *, native=True):
    """Require unambiguous successful native root, batch and container accounting."""
    job = (attempt/'job_id.txt').read_text().strip()
    require(job.isdecimal(), f'Invalid native diagnostic job: {attempt}')
    command = ['sacct', '-j', job, '--duplicates', '--parsable2', '--format=JobID,State%40,ExitCode,ElapsedRaw,Start,End']
    raw = subprocess.check_output(command, text=True, stderr=subprocess.PIPE)
    rows = list(csv.DictReader(raw.splitlines(), delimiter='|'))
    expected = {job, job+'.batch'} | ({job+'.0'} if native else set())
    require(len([row for row in rows if row['JobID'] == job]) == 1
            and expected <= {row['JobID'] for row in rows}
            and all(row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0' for row in rows),
            f'Independent sampler job has not completed successfully: {attempt}: {raw}')
    return job, {'command':command, 'stdout':raw, 'rows':rows}


def run(normal, fault, config, output, *, normal_recovery=None):
    """Verify unchanged original failures and matching prospectively collected monitoring evidence."""
    normal, fault, config, output = map(lambda value:Path(value).resolve(), (normal, fault, config, output))
    require(normal != fault and not output.exists(), 'Independent sampler closure needs distinct attempts and a fresh output')
    repo = Path(__file__).resolve().parents[3]
    references, stamps = {}, {}

    def check(path, checksum=None):
        path = Path(path).resolve()
        before = path.stat()
        stamp = (before.st_size, before.st_mtime_ns, before.st_ino)
        if str(path) in references:
            require(stamps[str(path)] == stamp, f'Closure input changed during verification: {path}')
            value = references[str(path)]
        else:
            value = {'path':str(path), 'sha256':digest(path), 'bytes':before.st_size}
            after = path.stat()
            require(stamp == (after.st_size, after.st_mtime_ns, after.st_ino), f'Closure input changed while hashing: {path}')
            references[str(path)], stamps[str(path)] = value, stamp
        require(checksum is None or value['sha256'] == checksum, f'Closure input checksum differs: {path}')
        return value

    configuration = load(config)
    config_ref = check(config)
    expected_policy = binding(configuration['environment'], overrides={})['nvml_policy']
    for name, checksum in configuration['sources'].items():
        check(name, checksum)
    incident = configuration['incident']
    require(configuration['sources'].get(incident['source']) == incident['sha256'], 'Original incident is not bound by the prospective configuration')
    original = load(check(incident['source'], incident['sha256'])['path'])
    old_receipt_path = Path(incident['source']).with_name('receipt.json')
    require(str(old_receipt_path) in configuration['sources'], 'Original failed validation receipt is not prospectively bound')
    original_receipt = load(check(old_receipt_path, configuration['sources'][str(old_receipt_path)])['path'])
    original_nvml = original['nvml']
    require(original_nvml['qualified'] is incident['original_qualified'] is False
            and original_receipt['capture_reuse_accepted'] is False and original_receipt['checks']['original_activity'] is False
            and original_nvml['collector_gap_limit_s'] == incident['original_collector_limit_s']
            and original_nvml['driver_age_limit_s'] == incident['original_driver_limit_s']
            and original_nvml['max_gap_s'] == incident['observed_max_gap_s']
            and max(row['age_s'] for row in original_nvml['active'] if row['age_s'] is not None) == incident['observed_max_age_s'],
            'Original monitoring failure or incident measurements changed')
    proofs, signatures = [], []
    for mode, attempt in (('normal', normal), ('fault', fault)):
        recovery = None
        if mode == 'normal' and normal_recovery is not None:
            recovery_path = Path(normal_recovery).resolve()
            recovery, proof = recovered_proof(recovery_path, attempt)
            recovery_root = Path(recovery['recovery_attempt'])
            recovery_job, recovery_accounting = accounting(recovery_root, native=False)
            recovery_cells = notebook(recovery_root)
            require(recovery_job == recovery['recovery_job'], 'Recovered notebook scheduler identity differs')
            job = recovery['original_job']
            scheduler, cells = recovery['original_failure']['scheduler'], recovery['original_failure']['code_cells']
            path = Path(recovery['verification']['path'])
            check(recovery_path)
            for value in [recovery['verification'], recovery['original_inventory'], *recovery['sources'].values()]:
                check(value['path'], value['sha256'])
            for name in ('evidence.py', 'evidence.ipynb', 'evidence.html', 'job_id.txt', 'submission.json'):
                check(recovery_root/name)
        else:
            job, scheduler = accounting(attempt)
            cells = notebook(attempt)
            path = attempt/'run/independent-sampler-verification.json'
            proof = load(path)
        identity, spec = load(attempt/'probe-identity.json'), load(attempt/'submission.json')
        size = load(attempt/'configuration/sizing.json')
        candidate = load(attempt/'independent-sampler-candidate.json')
        prospective = load(attempt/'monitoring-candidate.json')
        native_repo = Path(identity['repo']).resolve()
        require(identity['repo'] == spec['environment']['G2_OPERATING_REPO'] == str(native_repo)
                and identity['commit'] == spec['commit'] == size['code_sha'], 'Terminal diagnostic repository binding differs')
        require(identity['files'].get(str(config)) == config_ref['sha256']
                and prospective['incident'] == incident and prospective['sources'] == configuration['sources'],
                'Terminal diagnostic differs from its bound original incident configuration')
        expected_schema = 'g2_recovered_independent_sampler_verification_v1' if recovery else 'g2_independent_sampler_verification_v1'
        require(proof['schema'] == expected_schema and proof['mode'] == candidate['mode'] == prospective['mode'] == mode
                and proof['job'] == job and proof['passed'] is True and proof['checks']
                and all(value is True for value in proof['checks'].values())
                and proof['long_run_admission'] is False and proof['full_mission_accepted'] is False,
                'Independent native proof is incomplete or grants unsupported acceptance')
        require(proof['policy'] == candidate['policy'] == prospective['policy'] == size['nvml_policy'] == identity['nvml_policy'] == expected_policy
                and proof['baseline_policy'] == prospective['baseline_policy']
                and proof['cadence']['requested_cadence_s'] == expected_policy['cadence_s'],
                'Terminal diagnostic policy or requested cadence differs')
        for name, checksum in identity['files'].items():
            if Path(name).resolve() != attempt/'evidence.ipynb':
                check(name, checksum)
        for value in proof['references'].values():
            verified = check(value['path'], value['sha256'])
            require(verified['bytes'] == value['bytes'], 'Terminal diagnostic reference size changed')
        for name, checksum in size['source_tree'].items():
            require(identity['files'].get(str(native_repo/name)) == checksum, f'Current native source was not launch-bound: {name}')
            check(native_repo/name, checksum)
            check(repo/name, checksum)
        check(repo/'benchmark/src/experiments/verify_independent_sampler.py', proof['implementation_sha256'])
        harness_path = Path(size['native_harness']['path'])
        check(harness_path, size['native_harness']['sha256'])
        for name, checksum in load(harness_path)['files'].items():
            check(harness_path.parent/name, checksum)
        native = attempt/'run/native'
        inventory = {str(item.relative_to(native)):item for item in native.rglob('*') if item.is_file()}
        require(set(inventory) == set(proof['native_files']), 'Terminal native inventory census changed')
        for name, item in inventory.items():
            require(not item.is_symlink(), f'Terminal native evidence contains a symbolic link: {item}')
            check(item, proof['native_files'][name])
        sampler = load(native/'process-activity/receipt.json')
        env = {**candidate['sampler_environment'], **candidate['intervention_environment']}
        changes = numeric_environment(spec['environment'], candidate)
        require((recovery is not None and changes == recovery['numeric_formatting']) or not changes,
                'Terminal monitoring environment requires explicit formatting recovery')
        with recorded_environment(env):
            workers, selected, stream = monitor_files(native/'process-activity', sampler)
            observed, spans = intervention(attempt, mode, candidate, sampler, selected, stream)
            require(observed == proof['intervention'], 'Real process interventions no longer reproduce their receipt')
            if mode == 'normal':
                measured_path = attempt/'run/arm-measurement/receipt.json'
                measured_ref = proof['detail']['measurement']
                require(Path(measured_ref['path']).resolve() == measured_path, 'Normal measurement reference points outside its attempt')
                actual_ref = check(measured_path, measured_ref['sha256'])
                require(actual_ref['bytes'] == measured_ref['bytes'], 'Normal measurement reference byte count differs')
                measurement = load(measured_path)
                nvml = measurement['activity']['nvml']
                windows = [{key:phase[key] for key in ('role', 'first_callback_ns', 'begin_ns', 'end_ns', 'warmup_s')} for phase in nvml['phases']]
                actual = verify_activity(native/'process-activity', sampler, min(row['begin_ns'] for row in windows), max(row['end_ns'] for row in windows),
                                         expected_policy['collector_gap_limit_s'], nvml['collector_coverage']['minimum_queries'], windows=windows)
                require(measurement['qualified'] is True and measurement['checks'] == proof['detail']['checks']
                        and all(value is True for value in measurement['checks'].values())
                        and measurement['native_files'] == proof['native_files'] and actual == nvml and actual['qualified'] is True,
                        'Normal native measurement or monitoring verdict no longer qualifies')
            else:
                failure = {'type':'RuntimeError', 'message':'Native owner rejected live sampler qualification; inspect owner-failure.jsonl'}
                require(sampler['completed'] is False and sampler['failure'] == proof['detail']['expected_failure'] == failure
                        and workers['completed'] is True and proof['detail']['owner_refusal']['reason'] == 'nvml_heartbeat_gap'
                        and not (native/'arm-result.json').exists() and spans[-1]['status'] == 'interrupted',
                        'Fault proof no longer establishes the expected live owner refusal')
        enrolled = load(attempt/'enrollment/enrollment.json')
        values = {key:size[key]['value'] for key in ('probe_steps', 'cpus', 'ram_gib', 'resolution', 'samples_per_pixel', 'workers', 'model_batch', 'task_threads')}
        normalized = {key:value.replace(str(attempt), '{attempt}').replace(str(harness_path.parent), '{harness}') for key, value in {**spec['environment'], **env}.items()}
        signatures.append({'source_tree':size['source_tree'], 'commit':identity['commit'], 'harness_sha256':size['native_harness']['sha256'],
                           'policy':expected_policy, 'environment':normalized, 'settings':values,
                           'gres':size['gres'], 'device_uuid':size['device_uuid'],
                           'family':{key:enrolled[key] for key in ('family_id', 'identity', 'controls')}})
        for name in ('evidence.py', 'evidence.ipynb', 'evidence.html', 'job_id.txt', 'submission.json', 'probe-identity.json'):
            check(attempt/name)
        check(path)
        proofs.append({'attempt':str(attempt), 'job':job, 'mode':mode, 'scheduler':scheduler, 'code_cells':cells,
                       'proof':references[str(path)], 'original_job_success':recovery is None,
                       'recovery':None if recovery is None else {'receipt':references[str(recovery_path)], 'job':recovery_job,
                           'scheduler':recovery_accounting, 'code_cells':recovery_cells, 'original_failure_preserved':True}, 'checks':proof['checks'], 'cadence':proof['cadence'],
                       'boundary_readings':proof['changed_boundary_readings'],
                       'changed_boundary_exercised':proof['changed_boundary_exercised'],
                       'changed_boundary_exercised_in_qualification':proof['changed_boundary_exercised_in_qualification'],
                       'native_files':len(inventory)})
        print(f'Independent sampler terminal proof mode={mode} job={job} code_cells={cells} native_files={len(inventory)}', flush=True)
    require(proofs[0]['job'] != proofs[1]['job'] and signatures[0] == signatures[1], 'Normal and fault diagnostics differ in source, policy, cadence or scientific inputs')
    check(__file__)
    for name in ('recover_independent_sampler.py', 'full_monitoring_binding.py'):
        check(repo/'benchmark/src/experiments'/name)
    for name, stamp in stamps.items():
        current = Path(name).stat()
        require(stamp == (current.st_size, current.st_mtime_ns, current.st_ino), f'Closure input changed before sealing: {name}')
    checks = {'terminal_evidence':True, 'executed_notebook_proofs':True, 'normal_qualified':True, 'real_fault_verified':True,
              'same_sources_and_policy':True, 'evidence_unchanged':True, 'original_failure_preserved':True}
    report = {'schema':'g2_independent_sampler_pair_v1', 'checks':checks, 'operational_policy_eligible':all(checks.values()),
              'policy':expected_policy, 'normal':proofs[0], 'fault':proofs[1], 'configuration':config_ref,
              'original_incident':incident, 'original_validation':references[str(old_receipt_path)],
              'changed_boundary_exercised':any(proof['changed_boundary_exercised'] for proof in proofs),
              'changed_boundary_exercised_in_normal_qualification':proofs[0]['changed_boundary_exercised_in_qualification'],
              'boundary_status':'observed' if any(proof['changed_boundary_exercised'] for proof in proofs) else 'unexercised',
              'references':references, 'source_tree':signatures[0]['source_tree'], 'implementation_sha256':digest(__file__),
              'ladder_admitted':False, 'full_flight_admitted':False, 'source_compatibility_admitted':False,
              'older_receipts_requalified':False, 'driver_refresh_guarantee':False,
              'scope':'Prospectively verified operational monitoring tolerance and real failure handling only; fresh sizing, runtime compatibility and complete trajectory acceptance remain separate.'}
    install(output, report)
    print(f'Independent sampler pair operational_policy_eligible={report["operational_policy_eligible"]} boundary_status={report["boundary_status"]} output={output} full_flight_admitted={False}', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('normal', 'fault', 'config'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New JSON receipt path')
    parser.add_argument('--normal-recovery', type=Path, help='Explicit scheduled recovery receipt for the formatting-only normal verification failure')
    args = parser.parse_args()
    run(args.normal, args.fault, args.config, args.output, normal_recovery=args.normal_recovery)
