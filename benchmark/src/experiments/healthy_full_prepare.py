"""Prepare complete healthy trajectories from their verified native prefix measurement."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

from exposure_probe import prepare as prepare_attempt
from handoff import digest, install, load_json
from native_full_plan import prepare as size_full
from native_activity_admission import qualify as qualify_activity
from native_bottleneck_admission import assess as assess_bottleneck
from sensor_operating_profile import absolute_reference
from bind_native_monitoring import measured as measured_monitoring


def prepare(prior, campaign, record, parent, *, bottleneck_attempts=None):
    """Keep full horizons and record the actual preflight verdict without submitting."""
    prior = Path(prior).resolve()
    repo = Path(__file__).resolve().parents[3]
    verified = load_json(prior/'run/verification.json')
    if verified['schema'] != 'g2_healthy_calibration_evidence_v1' or not verified['healthy_telemetry_realized']:
        raise ValueError('Complete calibration preparation requires a verified healthy native prefix')
    for name, checksum in verified['source_tree'].items():
        if digest(repo/name) != checksum:
            raise ValueError(f'Healthy prefix source changed: {name}')
    healthy = load_json(prior/'run/healthy-audit/receipt.json')
    if not healthy['passed'] or not healthy['exact_count_agreement'] or verified['healthy_receipt'] != absolute_reference(prior/'run/healthy-audit/receipt.json'):
        raise ValueError('Healthy prefix omitted exact native count agreement')
    selected = sorted(load_json(Path(campaign)/'receipt.json')['validation_families'])[0]
    if selected != verified['family_id']:
        raise ValueError('Full preparation selected a different family from its measured prefix')
    measured_size = load_json(prior/'configuration/sizing.json')
    measured_env = load_json(prior/'submission.json')['environment']
    harness_ref = measured_size['native_harness']
    if digest(harness_ref['path']) != harness_ref['sha256']:
        raise ValueError('Measured healthy harness changed')
    harness = load_json(harness_ref['path'])
    timed = 'stage_timing_adapter_sha256' in harness
    monitoring = measured_monitoring(prior, measured_size, measured_env) if timed else None
    if timed and monitoring is None:
        raise ValueError('Current timed full preparation requires a measured monitoring policy')
    mode = measured_size['png_completion']['value']
    validation = measured_size['static_scene_validation']['value']
    threads = measured_size['task_threads']['value']
    pacing = measured_size['render_pacing']['value']
    if measured_env.get('G2_NATIVE_RENDER_PACING', 'default') != pacing:
        raise ValueError('Measured render pacing disagrees with the environment')
    if int(measured_env.get('G2_NATIVE_TASK_THREADS', '0')) != threads:
        raise ValueError('Measured task-pool settings disagree with the environment')
    if measured_env.get('G2_NATIVE_PNG_COMPLETION', 'updates') != mode or measured_env.get('G2_STATIC_SCENE_VALIDATION', 'changes') != validation:
        raise ValueError('Measured capture modes disagree with their submitted environment')
    if measured_size.get('timeline') or measured_size.get('scene_edit_proof', {}).get('value', False):
        raise ValueError('Full trajectory sizing requires an unprofiled measurement without scene-edit stimuli')
    if timed:
        timing = load_json(prior/'run/stage-verification.json')
        if not timing['passed'] or timing['native_verification'] != absolute_reference(prior/'run/verification.json') or timing['timing_receipt'] != absolute_reference(prior/'run/stage-audit/receipt.json'):
            raise ValueError('Measured capture timing is not bound to the healthy verification')
        phases = load_json(prior/'run/stage-audit/receipt.json')['capture_phases']
        if not phases or any(row['completion_mode'] != mode for row in phases):
            raise ValueError('Measured native captures used another completion mode')
    elif mode != 'updates':
        raise ValueError('Native completion sizing requires verified timing evidence')
    root = prepare_attempt(prior, campaign, record, parent, healthy=True, stage_timing=timed,
                           validation_mode=validation, png_completion=mode, task_threads=threads, render_pacing=pacing)
    config = root/'configuration/full'
    config.mkdir()
    native_activity = qualify_activity(prior, config/'native-activity.json') if timed else None
    plan = size_full(prior/'run/native', prior/'configuration/sizing.json', prior/'run/safety/summary.json', config, repo, activity=native_activity)
    measured = load_json(config/'measurement.json')
    size = load_json(config/'sizing.json')
    fresh = load_json(root/'configuration/sizing.json')
    if fresh['native_harness']['sha256'] != harness_ref['sha256'] or any(fresh[key] != measured_size[key] for key in ('png_completion', 'static_scene_validation', 'task_threads', 'render_pacing')):
        raise ValueError('Full candidate changed the measured capture implementation')
    if timed and any(fresh.get(key) != monitoring[key] for key in ('nvml_policy', 'nvml_sampler_environment')):
        raise ValueError('Full candidate changed the measured monitoring policy')
    size.update(source_tree=fresh['source_tree'], native_harness=fresh['native_harness'],
                target_binding_config=fresh['target_binding_config'], input_protocol=fresh['input_protocol'],
                native_guard_notebook=fresh['native_guard_notebook'])
    if timed:
        size.update(monitoring)
    sizing_path = config/'launch-sizing.json'
    install(sizing_path, size)
    install(config/'capture-binding.json', {'passed': True, 'measurement': absolute_reference(prior/'configuration/sizing.json'),
        'native_verification': absolute_reference(prior/'run/verification.json'), 'launch_sizing': absolute_reference(sizing_path),
        'measured_harness': harness_ref, 'launch_harness': fresh['native_harness'], 'stage_timing': timed,
        'png_completion': mode, 'static_scene_validation': validation, 'task_threads': threads, 'render_pacing': pacing,
        'qualification': 'Measured capture modes and harness preserved; full-run admission remains separate'})
    rows = [json.loads(line) for line in (prior/'run/native/gpu_samples.jsonl').read_text().splitlines()]
    steady_rows = [row for row in rows if row['monotonic_ns']-rows[0]['monotonic_ns'] >= measured['warmup_s']*1e9]
    steady = [float(row['sample'].split(',')[1]) for row in steady_rows]
    process_sets = [{line.split(',')[0].strip() for line in row['device_processes'].splitlines() if line.strip()} for row in steady_rows]
    other_samples = sum(bool(pids-{str(row['parent_pid'])}) for pids, row in zip(process_sets, steady_rows, strict=True))
    missing_samples = sum(str(row['parent_pid']) not in pids for pids, row in zip(process_sets, steady_rows, strict=True))
    activity_qualified = bool(steady_rows) and not other_samples and not missing_samples
    if native_activity is not None:
        activity_qualified = native_activity['qualified']
    install(config/'activity-attribution.json', {'telemetry': absolute_reference(prior/'run/native/gpu_samples.jsonl'),
        'steady_samples': len(steady_rows), 'samples_with_other_processes': other_samples,
        'samples_without_native_process': missing_samples, 'qualified': activity_qualified,
        'native_activity': absolute_reference(config/'native-activity.json') if native_activity is not None else None,
        'qualification': 'Use verified native-PID activity when present; retain shared-device co-tenant census separately. Untimed device-only measurements require an exclusive native census.'})
    quantile = float(os.environ.get('G2_LAUNCH_UTIL_QUANTILE', '0.95'))
    if not math.isfinite(quantile) or not 0 < quantile <= 1:
        raise ValueError('Invalid utilization quantile')
    probe = {'n': len(rows), 'n_steady': len(steady), 'warmup_s': measured['warmup_s'], 'sm_available': True,
             'sm_median': statistics.median(steady), 'sm_p95': sorted(steady)[math.ceil(quantile*len(steady))-1],
             'mem_peak_gib': measured['peak_process_vram_mib']/1024,
             'mem_total_gib': size['slice_budget_mib']*plan['gres_shards']/1024,
             'source': str(prior/'run/native/gpu_samples.jsonl'), 'utilization_scope': measured['utilization_scope']}
    if native_activity is not None:
        probe.update(n_steady=native_activity['steady_samples'], sm_available=native_activity['sm_median'] is not None,
                     sm_median=native_activity['sm_median'], sm_p95=native_activity['sm_p95'],
                     source=str(config/'native-activity.json'), utilization_scope=native_activity['scope'])
    install(config/'probe.json', probe)
    install(config/'ladder.json', {'points': [{'value': measured['feasible_native_owners'],
        'throughput': measured['valid_decisions_per_s'], 'source': str(config/'measurement.json')+'; only one owner fits the measured memory ceiling'}]})
    bottleneck = assess_bottleneck(bottleneck_attempts, config/'bottleneck', selected=prior) if bottleneck_attempts else None
    ladder_path = config/'bottleneck/ladder.json' if bottleneck else config/'ladder.json'
    command = ['jwst-gpu-preflight', 'record', '--workload', 'render', '--out', str(config/'gpu-sizing.json'),
               '--uuid', size['device_uuid'], '--gres', size['gres'], '--identity', 'code_sha='+size['code_sha'],
               '--identity', 'source_tree_sha256='+digest(sizing_path)]
    for key, value, source, evidence in (
        ('workers', measured['feasible_native_owners'], 'measured', str(config/'measurement.json')),
        ('frames_per_process', measured['full_declared_decisions'], 'derived', str(config/'measurement.json')+'; original capture_every retained'),
        ('resolution', size['resolution']['value'], 'protocol', size['resolution']['evidence']),
        ('spp', size['samples_per_pixel']['value'], 'protocol', size['samples_per_pixel']['evidence'])):
        command += ['--set', key+'='+json.dumps(value, separators=(',', ':'))+':'+source+':'+evidence]
    subprocess.run(command, check=True)
    verdict_command = ['jwst-gpu-preflight', 'verdict', '--record', str(config/'gpu-sizing.json'),
        '--probe', str(config/'probe.json'), '--ladder', str(ladder_path)]
    if bottleneck and bottleneck['eligible']:
        verdict_command += ['--bottleneck', bottleneck['bottleneck']]
    verdict = subprocess.run(verdict_command, text=True, capture_output=True)
    install(config/'preflight.json', {'returncode': verdict.returncode, 'stdout': verdict.stdout, 'stderr': verdict.stderr})
    memory_passed = probe['mem_peak_gib'] <= probe['mem_total_gib']*(1-measured['headroom_fraction'])
    helper_verdict = load_json(config/'gpu-sizing.json')['verdict']
    admissible_failures = set(helper_verdict['failed']) <= {'sm_median'}
    submission_allowed = (verdict.returncode == 0 and activity_qualified and memory_passed and admissible_failures
                          and (bottleneck is None or bottleneck['eligible']))
    install(config/'admission.json', {'submission_allowed': submission_allowed, 'memory_passed': memory_passed,
        'activity_qualified': activity_qualified, 'only_sm_exception_allowed': admissible_failures,
        'verdict_command': verdict_command, 'helper': absolute_reference(config/'gpu-sizing.json'),
        'bottleneck': absolute_reference(config/'bottleneck/receipt.json') if bottleneck else None})
    print(f'Healthy activity qualification passed={activity_qualified} steady_samples={len(steady_rows)} other_process_samples={other_samples} missing_native_samples={missing_samples} helper_returncode={verdict.returncode} submission_allowed={submission_allowed}', flush=True)
    comment = subprocess.check_output(['jwst-gpu-plan', 'comment', str(config/'plan.json')], text=True).strip()
    headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM', '0.50'))
    if not math.isfinite(headroom) or headroom <= 0:
        raise ValueError('Scheduler headroom must be positive and finite')
    minutes = math.ceil(measured['estimated_native_wall_s']*(1+headroom)/60)
    qos = subprocess.check_output(['sacctmgr', 'show', 'qos', 'normal', 'format=Name,MaxWall', '-P'], text=True)
    limit = next(line.split('|')[1] for line in qos.splitlines() if line.startswith('normal|'))
    days, clock = limit.split('-') if '-' in limit else ('0', limit)
    hours, mins, seconds = map(int, clock.split(':'))
    if minutes > int(days)*24*60+hours*60+mins+seconds/60:
        raise ValueError('Complete trajectories exceed the normal scheduler wall limit')
    prior_submission = load_json(root/'submission.json')
    environment = {**prior_submission['environment'], 'G2_OPERATING_SIZING': str(sizing_path)}
    command = ['sbatch', '--parsable', '--no-requeue', '--partition=batch', '--ntasks=1', '--time='+str(minutes),
               '--gres='+size['gres'], '--cpus-per-task='+str(size['cpus']['value']), '--mem='+str(size['ram_gib']['value'])+'G',
               '--job-name=g2-healthy-full', '--output='+str(root/'full-notebook.log'), '--comment='+comment,
               str(repo/'benchmark/sbatch/operating_profile.sbatch')]
    submission = {'command': command if submission_allowed else None,
                  'submission_allowed': submission_allowed, 'environment': environment, 'commit': size['code_sha'],
                  'expected_native_wall_s': measured['estimated_native_wall_s'], 'wall_minutes': minutes,
                  'resources': {'gres': size['gres'], 'cpus': size['cpus']['value'], 'ram_gib': size['ram_gib']['value'],
                                'workers': plan['workers'], 'declared_decisions': measured['full_declared_decisions']},
                  'qos_evidence': qos, 'preflight': absolute_reference(config/'preflight.json'),
                  'activity_attribution': absolute_reference(config/'activity-attribution.json'),
                  'measurement': absolute_reference(config/'measurement.json'), 'submitted': False,
                  'capture_binding': absolute_reference(config/'capture-binding.json'),
                  'admission': absolute_reference(config/'admission.json'),
                  'launcher': absolute_reference(__file__),
                  'qualification': 'Complete paired healthy calibration candidate; threshold fitting and scientific acceptance remain gated by actual full outputs'}
    install(root/'full-submission.json', submission)
    print(f'Healthy full trajectory prepared attempt={root} decisions={measured["full_declared_decisions"]} estimated_native_s={measured["estimated_native_wall_s"]} wall_minutes={minutes} submission_allowed={submission["submission_allowed"]} submitted={False}', flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prior', 'campaign', 'record', 'parent'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--bottleneck-attempt', action='append', type=Path)
    args = parser.parse_args()
    prepare(args.prior, args.campaign, args.record, args.parent, bottleneck_attempts=args.bottleneck_attempt)
