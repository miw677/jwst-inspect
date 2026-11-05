"""Prepare measured event-window notebooks without changing native source."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from full_flight_launch import digest, load, write, refusal, matching_case, control_evidence
from event_window_review import require_current_source


FINAL_CELL = '''
# %% [markdown]
# ## 1.9 Event Window Acceptance
# #### 1.9.1 Paired Coverage
# Require retained samples before, during and after the event in each lighting arm. This checks event realization and recorded-state consistency, without claiming detector calibration or full mission acceptance.

# %%
# Bind event coverage to the executed native and control audits.
EVENT_REPORT = load_json(Path(os.environ['G2_OPERATING_SIZING']).parent/'event-report.json')
EVENT_CONTROLS = load_json(OUTPUT/'controls-audit/summary.json')
EVENT_SAFETY = load_json(OUTPUT/'safety/summary.json')
EVENT_NATIVE = load_json(NATIVE/'result.json')
EVENT_PASSED = EVENT_CONTROLS['exact_count_agreement'] and EVENT_CONTROLS['all_onsets_crossed'] and EVENT_SAFETY['all_state_checks_passed'] and SUMMARY['retrospective_policy_passed']
for ROLE, ROW in EVENT_CONTROLS['roles'].items():
    EVENT_PASSED = EVENT_PASSED and ROW['before_event'] > 0 and ROW['during_event'] > 0 and ROW['after_event'] >= EVENT_REPORT['post_intervals'] and ROW['damage_restored']
    print(f'Event coverage role={ROLE} before={ROW["before_event"]} during={ROW["during_event"]} after={ROW["after_event"]} restored={ROW["damage_restored"]}', flush=True)
EVENT_PASSED = bool(EVENT_PASSED and set(EVENT_CONTROLS['roles']) == set(EVENT_NATIVE['arms']))
install(OUTPUT/'event-window.json', {'schema':'g2_event_window_acceptance_v1', 'job_id':os.environ['SLURM_JOB_ID'], 'case':EVENT_REPORT['case'], 'event_window_passed':EVENT_PASSED, 'native_sha256':digest(NATIVE/'result.json'), 'controls_sha256':digest(OUTPUT/'controls-audit/summary.json'), 'safety_sha256':digest(OUTPUT/'safety/summary.json'), 'sizing_sha256':digest(Path(os.environ['G2_OPERATING_SIZING']).parent/'event-report.json'), 'full_flight_qualified':False, 'detector_calibrated':False})
print(f'Event-window acceptance passed={EVENT_PASSED} receipt={OUTPUT/"event-window.json"}', flush=True)
if not EVENT_PASSED:
    raise ValueError('Event-window coverage or recorded-state acceptance failed')
'''


ONSET_CELL = '''
# %% [markdown]
# ## 1.9 Window Start Measurement
# #### 1.9.1 Paired Prefix Coverage
# Measure both lighting arms through the shared intervention-window start. Damage is present from arm initialization; this boundary is not a new damage onset. Keep this bounded sizing result separate from complete event-window acceptance.

# %%
# Require real samples on both sides of the declared window start.
ONSET_PLAN = load_json(Path(os.environ['G2_OPERATING_SIZING']).parent/'coverage.json')
ONSET_CONTROLS = load_json(OUTPUT/'controls-audit/summary.json')
ONSET_NATIVE = load_json(NATIVE/'result.json')
ONSET_PASSED = ONSET_CONTROLS['exact_count_agreement'] and ONSET_CONTROLS['all_onsets_crossed'] and SAFETY['all_state_checks_passed'] and SUMMARY['retrospective_policy_passed'] and GUARD['passed']
for ROLE, ROW in ONSET_CONTROLS['roles'].items():
    ONSET_PASSED = ONSET_PASSED and ROW['before_event'] > 0 and ROW['during_event'] >= ONSET_PLAN['post_intervals'] and ROW['damage_restored']
    print(f'Window start role={ROLE} before={ROW["before_event"]} during={ROW["during_event"]} after={ROW["after_event"]} restored={ROW["damage_restored"]}', flush=True)
ONSET_PASSED = bool(ONSET_PASSED and set(ONSET_CONTROLS['roles']) == set(ONSET_NATIVE['arms']))
install(OUTPUT/'event-onset.json', {'schema':'g2_event_onset_measurement_v1', 'job_id':os.environ['SLURM_JOB_ID'], 'case':ONSET_PLAN['case'], 'onset_passed':ONSET_PASSED, 'event_window_accepted':False, 'native_sha256':digest(NATIVE/'result.json'), 'controls_sha256':digest(OUTPUT/'controls-audit/summary.json'), 'coverage_sha256':digest(Path(os.environ['G2_OPERATING_SIZING']).parent/'coverage.json')})
print(f'Window-start measurement passed={ONSET_PASSED} receipt={OUTPUT/"event-onset.json"}', flush=True)
if not ONSET_PASSED:
    raise ValueError('Window-start coverage or recorded-state acceptance failed')
'''


def prepare(report_path, repo=None, coverage="window", memory_attempt=None, bottleneck_attempts=None):
    if coverage not in ("window", "onset"):
        raise ValueError("Unknown event coverage mode")
    if memory_attempt and coverage != 'onset':
        raise ValueError('Failed memory evidence only supports a bounded confirmation probe')
    report_path = Path(report_path).resolve()
    report = load(report_path)
    if not report['sizing_prerequisites_met'] or report['selected_shards'] != report['measured_shards'] or report['feasible_owners_at_user_ceiling'] != 1:
        raise ValueError('Event launch requires a confirmed grant and one feasible measured native owner')
    if report['implementation_sha256'] != digest(Path(__file__).with_name('event_window_plan.py')):
        raise ValueError('Sizing implementation changed')
    for ref in report['evidence'].values():
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Sizing evidence changed')
    prior = Path(report['evidence']['enrollment/enrollment.json']['path']).parent.parent
    cohort = prior.parent.parent
    matching_case(cohort, report['case'], prior, prior)
    control_evidence(prior, load(prior/'enrollment/enrollment.json')['controls'])
    old = load(prior/'submission.json')
    repo = Path(repo or Path(__file__).resolve().parents[3]).resolve()
    require_current_source(prior, repo)
    python = old['environment']['G2_OPERATING_NOTEBOOK_PYTHON']
    if Path(sys.executable).resolve() != Path(python).resolve():
        os.execv(python, [python, '-B', str(Path(__file__).resolve()), '--report', str(report_path), '--repo', str(repo), '--coverage', coverage]+(['--memory-attempt', str(memory_attempt)] if memory_attempt else [])+[arg for p in (bottleneck_attempts or []) for arg in ('--bottleneck-attempt', str(p))])
    size = load(old['environment']['G2_OPERATING_SIZING'])
    current_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if size['code_sha'] != current_commit:
        raise ValueError('Measured code commit differs from intended checkout; refresh the same-case probe')
    measured_inputs = load(prior/'run/native-inputs.json')
    notebook_source = prior/'evidence.py'
    probe_identity = load(prior/'probe-identity.json')
    if probe_identity['files'].get(str(notebook_source)) != digest(notebook_source):
        raise ValueError('Measured notebook source differs from its probe identity')
    if (prior/'configuration/coverage.json').exists():
        prior_coverage = prior/'configuration/coverage.json'
        if probe_identity['files'].get(str(prior_coverage)) != digest(prior_coverage):
            raise ValueError('Prior coverage identity changed')
        base = load(prior_coverage)['base_notebook']
        notebook_source = Path(base['path'])
        if probe_identity['files'].get(str(notebook_source)) != base['sha256'] or digest(notebook_source) != base['sha256']:
            raise ValueError('Measured notebook base changed')
    size['source_tree'] = {'benchmark/src/temporal/'+name:checksum for name,checksum in measured_inputs['source'].items()}
    if digest(size['native_harness']['path']) != measured_inputs['harness_sha256']:
        raise ValueError('Measured native harness changed')
    for name, checksum in size['source_tree'].items():
        if digest(repo/name) != checksum:
            raise ValueError(f'Measured native source changed: {name}')
    sys.path.insert(0, str(repo/'benchmark/src/temporal'))
    from independent_controls import read_plan, binding
    from native_temporal import enroll
    control = read_plan(cohort/'plan.json')
    target = report['target_ns']
    intervals = report['post_intervals']
    steps = report['probe_steps']
    if coverage == 'onset':
        intervals = int(os.environ.get('G2_ONSET_POST_INTERVALS', '1'))
        target = control['onset_ns']+intervals*control['sample_period_ns']
        steps = math.ceil(target/report['measured_period_floor_ns'])+1
        if intervals <= 0 or not control['onset_ns'] < target < control['onset_ns']+control['duration_ns'] or steps >= report['probe_steps']:
            raise ValueError('Window-start measurement must remain inside the declared event')
    ratio = steps/report['probe_steps']
    expected = report['expected_total_s']*ratio
    if coverage == 'onset' and expected >= float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S', '1800')):
        raise ValueError('Window-start measurement exceeds the bounded probe threshold')
    selected_report = dict(report, probe_steps=steps, expected_total_s=expected, expected_native_s=report['expected_native_s']*ratio,
                           scheduler_minutes=math.ceil(expected*(1+report['wall_headroom_fraction'])/60))
    memory = None
    if memory_attempt:
        from event_memory_bootstrap import measure
        memory = measure(memory_attempt, prior, cohort, report['case'], size)
        selected_report.update(peak_process_vram_mib=memory['peak_process_vram_mib'], selected_shards=memory['selected_shards'])
        size['gres'] = size['gres'].rsplit(':', 1)[0]+':'+str(memory['selected_shards'])
    reason = refusal(prior.parent)
    if reason:
        raise ValueError(reason)
    root = Path(tempfile.mkdtemp(prefix='event_', dir=prior.parent))
    config = root/'configuration'
    config.mkdir()
    shutil.copy2(report_path, config/'event-report.json')
    write(config/'coverage.json', {'schema':'g2_event_coverage_plan_v1', 'case':report['case'], 'mode':coverage,
                                  'target_ns':target, 'post_intervals':intervals, 'steps_per_arm':steps,
                                  'full_event_steps_per_arm':report['probe_steps'], 'expected_total_s':expected,
                                  'event_report':{'path':str(report_path),'sha256':digest(report_path)},
                                  'base_notebook':{'path':str(notebook_source),'sha256':digest(notebook_source)}})
    report = selected_report
    memory_source = report_path
    if memory:
        write(config/'memory-bootstrap.json', memory)
        memory_source = config/'memory-bootstrap.json'

    native = load(prior/'run/native/result.json')
    measurement = {'native_elapsed_s':native['elapsed_s'], 'estimated_native_wall_s':report['expected_native_s'], 'report_sha256':digest(report_path)}
    write(config/'measurement.json', measurement)
    size['measurement'] = {'path':str(config/'measurement.json'), 'sha256':digest(config/'measurement.json')}
    for key, value in [('probe_steps',report['probe_steps']), ('expected_probe_s',report['expected_total_s']), ('expected_peak_vram_mib',report['peak_process_vram_mib'])]:
        size[key] = {'value':value, 'source':'measured' if key == 'expected_peak_vram_mib' else 'derived', 'evidence':str(memory_source) if key == 'expected_peak_vram_mib' else str(config/'coverage.json')}
    size.update(purpose='Event coverage mode='+coverage+'; bounded onset measurement never establishes complete event coverage', qualification=False)
    write(config/'sizing.json', size)
    plan = load(prior/'configuration/plan.json')
    plan.update(job='Paired factorial '+coverage+' measurement', gres_shards=report['selected_shards'], workers=1, independent_units=len(native['arms']), bottleneck='vram', bottleneck_evidence=str(report_path)+'; only one native owner fits the account ceiling with required headroom')
    for key,value in [('expected_wall_s',report['expected_total_s']),('per_worker_vram_mib',report['peak_process_vram_mib'])]:
        plan[key] = {'value':value, 'source':str(config/'coverage.json') if key == 'expected_wall_s' else str(memory_source)}
    plan['single_worker_profile'] = {'unit_wall_s':{'value':report['expected_total_s']/len(native['arms']),'source':str(config/'coverage.json')}, 'gpu_util_pct':{'value':report['shared_device_util_median'],'source':str(report_path)+'; shared device includes co-tenants'}}
    plan['ladder'] = []
    write(config/'plan.json',plan)
    plan_command = ['jwst-gpu-plan','comment',str(config/'plan.json')]
    plan_result = subprocess.run(plan_command,text=True,capture_output=True)
    write(config/'plan-result.json',{'command':plan_command,'returncode':plan_result.returncode,'stdout':plan_result.stdout,'stderr':plan_result.stderr})
    if plan_result.returncode:
        write(root/'launch-status.json',{'schema':'g2_event_launch_status_v1','case':report['case'],'coverage':coverage,'scheduler_plan_passed':False,'preflight_passed':None,'submitted':False,'plan_result':str(config/'plan-result.json'),'steps_per_arm':report['probe_steps'],'shards':report['selected_shards']})
        print(f'Event scheduler plan refused case={report["case"]} returncode={plan_result.returncode} evidence={config/"plan-result.json"} submitted=False',flush=True)
        if plan_result.returncode != 2:
            raise RuntimeError('Scheduler helper failed; inspect retained diagnostics')
        return root
    comment = plan_result.stdout.strip()
    samples = [json.loads(line) for line in (prior/'run/native/gpu_samples.jsonl').read_text().splitlines()]
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60'))
    util = sorted(float(row['sample'].split(',')[1]) for row in samples if row['monotonic_ns']-samples[0]['monotonic_ns'] >= warmup*1e9)
    quantile = float(os.environ.get('G2_LAUNCH_UTIL_QUANTILE','0.95'))
    if not util or not math.isfinite(quantile) or not 0 < quantile <= 1:
        raise ValueError('Invalid steady telemetry or utilization quantile')
    write(config/'preflight-probe.json', {'n':len(samples),'n_steady':len(util),'warmup_s':warmup,'sm_available':True,'sm_median':report['shared_device_util_median'],'sm_p95':util[math.ceil(quantile*len(util))-1], 'mem_peak_gib':report['peak_process_vram_mib']/1024,'mem_total_gib':size['slice_budget_mib']*report['selected_shards']/1024,'source':str(prior/'run/native/gpu_samples.jsonl'),'memory_source':str(memory_source),'utilization_scope':'Shared device includes co-tenants; memory uses native PID'})
    write(config/'ladder.json', {'points':[{'value':1,'throughput':sum(row['decisions'] for row in load(prior/'run/audit/summary.json')['native_execution']['roles'].values())/native['elapsed_s'],'source':str(report_path)+'; only one owner fits with required headroom'}]})
    command = ['jwst-gpu-preflight','record','--workload','render','--out',str(config/'gpu-sizing.json'),'--uuid',size['device_uuid'],'--gres',size['gres'],'--identity','code_sha='+size['code_sha'],'--identity','source_tree_sha256='+digest(config/'sizing.json')]
    for key,value,source in [('workers',1,'measured'),('frames_per_process',report['probe_steps']*len(native['arms']),'derived'),('resolution',size['resolution']['value'],'protocol'),('spp',size['samples_per_pixel']['value'],'protocol')]:
        command += ['--set',key+'='+json.dumps(value,separators=(',',':'))+':'+source+':'+str(report_path)]
    subprocess.run(command,check=True)
    if bottleneck_attempts:
        from factorial_activity_admission import verdict as factorial_verdict
        verdict = factorial_verdict(config, prior, bottleneck_attempts)
    else:
        verdict = subprocess.run(['jwst-gpu-preflight','verdict','--record',str(config/'gpu-sizing.json'),'--probe',str(config/'preflight-probe.json'),'--ladder',str(config/'ladder.json')],text=True,capture_output=True)
    write(config/'preflight-result.json',{'returncode':verdict.returncode,'stdout':verdict.stdout,'stderr':verdict.stderr})
    print(f'Event preflight case={report["case"]} returncode={verdict.returncode} evidence={config/"preflight-result.json"}',flush=True)
    if verdict.returncode not in (0,3):
        raise RuntimeError('GPU preflight failed; inspect retained diagnostics')
    enroll(control['sources']['profile']['path'],control['sources']['protocol']['path'],root/'run/native',root/'enrollment',repo/'benchmark/configs/split_registry.json',controls=binding(cohort/'plan.json',report['case']))
    source = notebook_source.read_text()
    marker = '# - [1.8 Current Inference Guard](#18-current-inference-guard)'
    if source.count(marker) != 1:
        raise ValueError('Measured notebook must include the current inference guard audit')
    suffix = FINAL_CELL if coverage == 'window' else ONSET_CELL
    link = '# - [1.9 Event Window Acceptance](#19-event-window-acceptance)' if coverage == 'window' else '# - [1.9 Window Start Measurement](#19-window-start-measurement)'
    source = source.replace(marker, marker+'\n'+link)
    (root/'evidence.py').write_text(source+suffix)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    env = {k:v.replace(str(prior),str(root)) for k,v in old['environment'].items()}
    env['G2_OPERATING_REPO'] = str(repo)
    env.update(G2_OPERATING_SIZING=str(config/'sizing.json'),G2_CONTROL_REQUIRE_ONSET='1')
    command = [value for value in old['command'] if not value.startswith(('--time=','--comment=','--output=','--job-name=','--gres='))]
    command[-1] = str(repo/'benchmark/sbatch/operating_profile.sbatch')
    command[1:1] = ['--gres='+size['gres'],'--time='+str(report['scheduler_minutes']),'--comment='+comment,'--output='+str(root/'notebook.log'),'--job-name=g2-event-'+report['case']]
    spec_path = root/('submission.json' if verdict.returncode == 0 else 'blocked-submission.json')
    write(spec_path,{'command':command,'environment':env,'commit':size['code_sha'],'case':report['case'],'coverage':coverage,'expected_native_wall_s':report['expected_native_s'],'expected_wall_s':report['expected_total_s'],'sizing_report':str(report_path)})
    write(root/'launch-status.json',{'schema':'g2_event_launch_status_v1','case':report['case'],'coverage':coverage,'scheduler_plan_passed':True,'preflight_passed':verdict.returncode == 0,'submitted':False,'plan_result':str(config/'plan-result.json'),'preflight_result':str(config/'preflight-result.json'),'steps_per_arm':report['probe_steps'],'shards':report['selected_shards']})
    if verdict.returncode != 0:
        print(f'Event launch blocked case={report["case"]} attempt={root}; no submittable identity written',flush=True)
        return root
    paths = [root/'submission.json',root/'evidence.ipynb',root/'evidence.py',notebook_source,prior/'probe-identity.json',Path(__file__).resolve(),report_path,Path(__file__).with_name('full_flight_launch.py'),Path(__file__).with_name('operating_run_watch.py'),repo/'benchmark/sbatch/operating_profile.sbatch']
    if memory:
        paths += [Path(__file__).with_name('event_memory_bootstrap.py')]+[Path(ref['path']) for ref in memory['evidence'].values()]
    paths += list(config.rglob('*.json'))+list((root/'enrollment').glob('*.json'))+list((repo/'benchmark/src/temporal').glob('*.py'))
    if bottleneck_attempts:
        paths.append(Path(__file__).with_name('factorial_activity_admission.py'))
    for key in ('G2_OPERATING_HARNESS','G2_OPERATING_RUNTIME','G2_OPERATING_FACTORY'):
        paths += [p for p in Path(env[key]).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    write(root/'launch-identity.json',{'schema':'g2_full_launch_identity_v1','files':{str(p):digest(p) for p in paths},'runtime_repo':str(repo),'commit':size['code_sha']})
    if coverage == 'onset':
        write(root/'probe-identity.json', {'files':{str(p):digest(p) for p in paths},'repo':str(repo),'commit':size['code_sha']})
    print(f'Prepared event window case={report["case"]} attempt={root} steps={report["probe_steps"]} submitted=False',flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument('--coverage', choices=('window','onset'), default='window')
    parser.add_argument('--bottleneck-attempt', action='append', type=Path)
    parser.add_argument('--memory-attempt', type=Path)
    args = parser.parse_args()
    prepare(args.report, args.repo, args.coverage, args.memory_attempt, args.bottleneck_attempt)
