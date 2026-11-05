"""Verify native sampling independence and real owner-heartbeat refusal evidence."""
import os
from pathlib import Path
import signal
import statistics

from bind_native_monitoring import binding
from handoff import digest, install, load_json
from native_nvml_activity import reading, steady_windows, verify
from native_nvml_policy import recorded, validate
from native_nvml_retry import verify as verify_attempts
from native_independent_monitor import verify as verify_workers
from verify_monitoring_candidate import lines, override_refusals, reference, require


def monitor_files(root, receipt):
    """Verify independent worker records and retain separate pmon and NVML censuses."""
    workers = load_json(root/'sampler-workers.json')
    require(receipt['sampling_layout'] == workers['sampling_layout'] == 'independent_nvml_v1'
            and digest(root/'sampler-workers.json') == receipt['workers_sha256'],
            'Independent sampler worker receipt is absent or changed')
    require(all(workers[key] == receipt[key] for key in ('parent_pid', 'uuid', 'job', 'cadence_s', 'samples', 'nvml_samples', 'nvml_attempts'))
            and workers['implementation_sha256'] == receipt['independent_implementation_sha256'],
            'Independent worker identity or sample census differs')
    required = {'samples.jsonl', 'nvml.jsonl', 'nvml-attempts.jsonl', 'nvml-cycles.jsonl',
                'nvml-schedule.jsonl', 'nvml-live.jsonl', 'nvml-live.json', 'phase-windows.json', 'stream.json'}
    if (root/'owner-failure.jsonl').exists():
        required.add('owner-failure.jsonl')
    require(set(workers['files']) == required and all(digest(root/name) == checksum for name, checksum in workers['files'].items()),
            'Independent monitor raw evidence changed or is incomplete')
    sources = {'samples.jsonl':receipt['samples_sha256'], 'nvml.jsonl':receipt['nvml_sha256'],
               'stream.json':receipt['stream_sha256'], **receipt['nvml_evidence']}
    require(all(workers['files'][name] == checksum for name, checksum in sources.items()),
            'Worker and sampler raw evidence bindings disagree')
    stream = load_json(root/'stream.json')
    require(all(digest(root/name) == stream[field] for name, field in
                (('stream-events.jsonl', 'events_sha256'), ('pmon.stdout', 'stdout_sha256'), ('pmon.stderr', 'stderr_sha256')))
            and stream['completed'] is True and stream['stop_reason'] == 'owner_closed_stdin'
            and stream['returncode'] in (0, -signal.SIGINT) and (root/'pmon.stderr').stat().st_size == 0,
            'Independent pmon cleanup or raw output binding failed')
    require(workers['completed'] is True and workers['live_phase_tracking'] is True
            and set(workers['workers']) == {'pmon', 'nvml'}
            and len({row['thread_id'] for row in workers['workers'].values()}) == len(workers['workers'])
            and all(row['failure'] is None for row in workers['workers'].values()),
            'Independent collector threads did not finish cleanly')
    selected, pmon = lines(root/'nvml.jsonl'), lines(root/'samples.jsonl')
    verify_workers(root, receipt, selected)
    require(len(selected) == receipt['nvml_samples'] > 0 and len(pmon) == receipt['samples'] > 0,
            'Independent sampler selected or memory sample census differs')
    for row in pmon:
        require(row['parent_pid'] == receipt['parent_pid'] and row['uuid'] == receipt['uuid'] and row['returncode'] == 0
                and receipt['start_ns'] <= row['start_ns'] < row['end_ns'] <= receipt['end_ns'],
                'Independent pmon row identity or interval differs')
    require(all(a['end_ns'] <= b['start_ns'] for a, b in zip(pmon, pmon[1:])), 'Independent pmon intervals overlap')
    return workers, selected, stream


def intervention(attempt, mode, candidate, receipt, selected, stream):
    """Require actual stopped processes and fresh NVML queries inside the pmon pause."""
    output, native = attempt/'run', attempt/'run/native'
    capability = load_json(output/'sampler-intervention-capability.json')
    pauses = lines(output/'sampler-intervention.jsonl')
    events = lines(output/'sampler-intervention-events.jsonl')
    spans = lines(native/candidate['role']/'factorial-activity/spans.jsonl')
    expected = ['independent_pmon_pause']+(['sampler_heartbeat_gap'] if mode == 'fault' else [])
    require([row['phase'] for row in pauses] == expected and not any(row['event'] == 'intervention_failed' for row in events),
            'Independent sampler intervention did not complete every requested phase')
    require(capability['passed'] is True and capability['signal_zero_returncode'] == 0
            and capability['descriptor_closed'] is True and capability['signal_delivered'] is False
            and capability['expected_owner']['job'] == receipt['job']
            and capability['implementation_sha256'] == digest(Path(__file__).with_name('native_sampler_intervention.py')),
            'Real process signalling capability was not verified')
    policy = candidate['policy']
    warmup = float(candidate['intervention_environment']['GPU_PREFLIGHT_WARMUP_S'])
    floor = int(os.environ.get('G2_ACTIVITY_MIN_STEADY_SAMPLES', '2'))
    require(floor >= 2 and spans, 'Independent diagnostic requires native callbacks and multiple queries')
    first = spans[0]['start_ns']+warmup*1e9
    for row in pauses:
        owners = row['ownership']['processes']
        target = owners[0 if row['target'] == 'pmon' else 1]
        require(row['mode'] == 'independent_'+mode and row['stop_confirmed'] is True and row['descriptor_closed'] is True
                and row['pid'] == target['pid'] == row['stopped_identity']['pid']
                and row['stopped_identity']['start_ticks'] == target['start_ticks']
                and row['stopped_identity']['state'] in ('T', 't')
                and owners[0]['parent_pid'] == owners[1]['pid'] and owners[1]['parent_pid'] == owners[2]['pid'] == receipt['parent_pid']
                and all(owner['job'] == receipt['job'] and owner['uid'] == capability['expected_owner']['uid'] for owner in owners)
                and row['ownership']['job'] == receipt['job'] and row['ownership']['uuid'] == receipt['uuid']
                and row['policy'] == policy and first <= row['start_ns'] < row['end_ns']
                and (row['end_ns']-row['start_ns'])/1e9 >= row['pause_s'],
                'Real diagnostic suspension identity, duration or steady phase differs')
        require(any(event['event'] == 'process_stopped' and event.get('phase') == row['phase']
                    and event.get('pid') == row['pid'] and event.get('start_ns') == row['start_ns'] for event in events)
                and any(event['event'] == 'collector_resumed' and event.get('phase') == row['phase']
                        and event.get('pid') == row['pid'] for event in events),
                'Diagnostic stop or cleanup event is absent')
        for name, checksum in row['ownership']['sources'].items():
            require(digest(name) == checksum, f'Diagnostic ownership source changed: {name}')
    pause = pauses[0]
    require(pause['target'] == 'pmon' and pause['pause_s'] == (policy['collector_gap_limit_s']+stream['stall_s'])/2
            and policy['collector_gap_limit_s'] < pause['pause_s'] < stream['stall_s'],
            'Pmon independence pause did not cross prospective coverage below the liveness bound')
    active = [reading(row, policy['driver_age_limit_s']) for row in selected if pause['start_ns'] < row['start_ns'] < row['end_ns'] < pause['end_ns']]
    stamps = [pause['start_ns']]+[row['query_ns'] for row in active]+[pause['end_ns']]
    gap = max((right-left)/1e9 for left, right in zip(stamps, stamps[1:]))
    require(len(active) >= floor and all(row['status'] == 'available' for row in active)
            and gap <= policy['collector_gap_limit_s'], 'NVML queries did not remain independently available during pmon suspension')
    stream_events = lines(native/'process-activity/stream-events.jsonl')
    require(any(row['event'] == 'coverage_gap' and pause['start_ns'] <= row['monotonic_ns'] <= pause['end_ns'] for row in stream_events)
            and any(row['event'] == 'output_resumed' and row['monotonic_ns'] >= pause['end_ns'] for row in stream_events)
            and any(row['status'] == 'completed' and row['start_ns'] > pause['end_ns'] for row in spans),
            'Pmon pause, resumed output or continuing native capture was not observed')
    return {'pauses':pauses, 'pause_nvml_queries':len(active), 'pause_max_query_gap_s':gap,
            'pause_max_driver_age_s':max(row['age_s'] for row in active)}, spans


def run(attempt, mode):
    """Verify prospectively bound diagnostics without upgrading any earlier trajectory."""
    attempt = Path(attempt).resolve()
    repo = Path(__file__).resolve().parents[3]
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
    require(all(spec['environment'].get(key) == value == os.environ.get(key) for key, value in environment.items()),
            'Independent diagnostic environment changed after preparation')
    require(all(receipt.get(key) == value for key, value in collected.items())
            and receipt['job'] == started['job_id'] == os.environ['SLURM_JOB_ID'] == (attempt/'job_id.txt').read_text().strip()
            and receipt['uuid'] == started['gpu_uuid'] == size['device_uuid'], 'Independent native execution identity differs')
    required = [attempt/name for name in ('independent-sampler-candidate.json', 'monitoring-candidate.json', 'submission.json', 'configuration/sizing.json', 'evidence.py')]
    required += [Path(__file__), Path(__file__).with_name('native_sampler_intervention.py')]
    require(all(str(path) in identity['files'] for path in required), 'Independent diagnostic input is not prospectively bound')
    for name, checksum in identity['files'].items():
        if Path(name).resolve() != attempt/'evidence.ipynb':
            require(digest(name) == checksum, f'Independent sampler input changed: {name}')
    require(all(identity['files'].get(str(repo/name)) == checksum == digest(repo/name) for name, checksum in size['source_tree'].items()),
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
    else:
        owner = lines(root/'owner-failure.jsonl')
        pause = observed['pauses'][-1]
        failure = {'type':'RuntimeError', 'message':'Native owner rejected live sampler qualification; inspect owner-failure.jsonl'}
        require(owner, 'Sampler suspension did not record an owner refusal')
        first = owner[0]
        factor = float(candidate['intervention_environment']['G2_SAMPLER_TEST_PAUSE_FACTOR'])
        checks.update(expected_native_failure=native_exit['returncode'] != 0 and receipt['completed'] is False and receipt['failure'] == failure,
                      real_sampler_pause=pause['target'] == 'sampler' and pause['pause_s'] == policy['collector_gap_limit_s']*factor,
                      heartbeat_refused=first.get('reason') == 'nvml_heartbeat_gap' and first['returncode'] is None
                                          and first['sampler_pid'] == pause['pid'] and first['gap_s'] > first['limit_s'] == policy['collector_gap_limit_s']
                                          and pause['start_ns'] < first['monotonic_ns'] < pause['end_ns'],
                      interrupted_boundary=spans[-1]['status'] == 'interrupted' and bound['failed'] is True,
                      no_callbacks_after_refusal=all(row['start_ns'] <= first['monotonic_ns'] for row in spans),
                      stopped_before_horizon=len(spans) < candidate['decisions'] == size['probe_steps']['value'],
                      partial_captures_preserved=any(name.startswith(candidate['role']+'/') and name.endswith('.png') for name in native_files),
                      no_completed_arm=not (native/'arm-result.json').exists(),
                      no_queries_while_sampler_stopped=not any(pause['start_ns'] < row['end_ns'] < pause['end_ns'] for row in selected))
        detail = {'owner_refusal':first, 'callback_count':len(spans), 'expected_failure':failure}
        required.append(root/'owner-failure.jsonl')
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
    report = {'schema':'g2_independent_sampler_verification_v1', 'mode':mode, 'job':receipt['job'], 'policy':policy, 'baseline_policy':baseline,
              'checks':checks, 'passed':all(value is True for value in checks.values()), 'intervention':observed,
              'cadence':cadence, 'changed_boundary_readings':boundary, 'changed_boundary_exercised':bool(boundary),
              'changed_boundary_exercised_in_qualification':any(row['in_qualification_window'] for row in boundary),
              'detail':detail, 'pmon_samples':receipt['samples'], 'nvml_samples':receipt['nvml_samples'],
              'raw_attempts':retry['attempts'], 'override_refusals':refusals, 'native_files':native_files,
              'references':{str(path):reference(path) for path in required}, 'implementation_sha256':digest(__file__),
              'long_run_admission':False, 'full_mission_accepted':False, 'notebook_execution_verification_pending':True}
    target = output/'independent-sampler-verification.json'
    install(target, report)
    print(f'Independent sampler verified mode={mode} checks={checks} evidence={target}', flush=True)
    require(report['passed'], 'Independent sampler diagnostic did not pass every native check')
    return report
