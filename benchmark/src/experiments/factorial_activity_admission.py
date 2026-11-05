"""Verify factorial native-PID activity and a matched task-pool throughput ladder."""
import csv
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import digest, install, load_json
from native_nvml_activity import verify, steady_windows
from native_nvml_policy import recorded
from sensor_operating_profile import absolute_reference


def qualify(attempt, output, *, role=None):
    """Keep unavailable driver readings explicit and require complete per-arm coverage."""
    attempt, output = Path(attempt), Path(output)
    native = attempt/'run/native'
    root = native/'process-activity'
    receipt, identity = load_json(root/'receipt.json'), load_json(root/'identity.json')
    stream = load_json(root/'stream.json')
    temporal = Path(__file__).resolve().parents[1]/'temporal'
    if (not stream['completed'] or stream['returncode'] not in (0, -signal.SIGINT) or stream['stop_reason'] != 'owner_closed_stdin'
            or receipt['stream_sha256'] != digest(root/'stream.json') or stream['events_sha256'] != digest(root/'stream-events.jsonl')
            or stream['implementation_sha256'] != digest(temporal/'native_pmon_stream.py')
            or stream['implementation_sha256'] != receipt['stream_implementation_sha256']
            or stream['stdout_sha256'] != digest(root/'pmon.stdout') or stream['stderr_sha256'] != digest(root/'pmon.stderr')
            or (root/'pmon.stderr').stat().st_size):
        raise ValueError('Factorial process monitor cleanup failed or changed')
    rows = [json.loads(line) for line in (root/'samples.jsonl').read_text().splitlines()]
    device = load_json(native/'started.json')
    native_samples = [json.loads(line) for line in (native/'gpu_samples.jsonl').read_text().splitlines()]
    if (not receipt['completed'] or receipt['failure'] or receipt['samples'] != len(rows) or not rows
            or receipt['samples_sha256'] != digest(root/'samples.jsonl')
            or receipt['implementation_sha256'] != digest(temporal/'native_process_activity.py')
            or any(receipt[k] != v for k, v in identity.items())
            or {r['parent_pid'] for r in native_samples} != {receipt['parent_pid']}
            or receipt['uuid'] != device['gpu_uuid'] or receipt['job'] != device['job_id']):
        raise ValueError('Factorial sampler lifecycle or native identity differs')
    for row in rows:
        if (row['parent_pid'] != receipt['parent_pid'] or row['uuid'] != receipt['uuid'] or row['returncode']
                or not receipt['start_ns'] <= row['start_ns'] < row['end_ns'] <= receipt['end_ns']):
            raise ValueError('Factorial process sample identity or interval differs')
    if any(a['end_ns'] > b['start_ns'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Factorial process samples overlap')
    spans, bindings = [], {}
    result_path = native/('result.json' if role is None else 'arm-result.json')
    if role is not None and load_json(result_path)['role'] != role:
        raise ValueError('Separate activity role differs from captured arm')
    roles = load_json(result_path)['arms'] if role is None else [role]
    for role in roles:
        folder = native/role/'factorial-activity'
        bound = load_json(folder/'receipt.json')
        values = [json.loads(line) for line in (folder/'spans.jsonl').read_text().splitlines()]
        decisions = load_json(native/role/'controls/result.json')['decisions']
        if (bound['failed'] or bound['implementation_sha256'] != digest(temporal/'native_factorial_activity.py')
                or bound['trace_sha256'] != digest(folder/'spans.jsonl') or bound['spans'] != len(values)
                or len(values) != decisions or [r['step'] for r in values] != list(range(decisions))
                or any(r['role'] != role or r['status'] != 'completed' or r['end_ns'] <= r['start_ns'] for r in values)
                or any(a['end_ns'] > b['start_ns'] for a, b in zip(values, values[1:]))):
            raise ValueError('Factorial callback timing omitted or changed decisions')
        spans.extend(values)
        bindings[role] = absolute_reference(folder/'receipt.json')
    begin, end = min(r['start_ns'] for r in spans), max(r['end_ns'] for r in spans)
    if rows[0]['start_ns'] > begin or rows[-1]['end_ns'] < end:
        raise ValueError('Factorial sampler omitted callback lifecycle coverage')
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S', '60'))
    gap = recorded(receipt)['collector_gap_limit_s']
    minimum = int(os.environ.get('G2_ACTIVITY_MIN_STEADY_SAMPLES', '2'))
    if not math.isfinite(warmup) or warmup < 0:
        raise ValueError('Invalid factorial warmup')
    nvml = verify(root, receipt, begin, end, gap, minimum, windows=steady_windows(spans, warmup))
    peaks = [r['fb_mib'] for r in rows if r['fb_mib'] is not None]
    peaks += [float(line.split(',')[1]) for r in native_samples for line in r['device_processes'].splitlines()
              if line.split(',')[0].strip() == str(receipt['parent_pid']) and line.split(',')[1].strip().isdigit()]
    if not peaks:
        raise ValueError('Factorial native process memory is unavailable')
    result = {'schema': 'g2_factorial_activity_admission_v1', 'qualified': nvml['qualified'],
        'job': receipt['job'], 'uuid': receipt['uuid'], 'parent_pid': receipt['parent_pid'],
        'sm_median': statistics.median(nvml['values']) if nvml['values'] else None,
        'peak_process_vram_mib': max(peaks), 'unavailable_memory_samples': sum(r['fb_mib'] is None for r in rows),
        'callback_bindings': bindings, 'sampler': absolute_reference(root/'receipt.json'),
        'native_result': absolute_reference(result_path), 'nvml': nvml, 'implementation_sha256': digest(__file__)}
    install(output, result)
    print(f'Factorial activity qualified={result["qualified"]} median={result["sm_median"]} evidence={output}', flush=True)
    return result


def point(root, output):
    """Require accepted native outputs before using a throughput observation."""
    root, output = Path(root).resolve(), Path(output)
    repo = Path(__file__).resolve().parents[3]
    size = load_json(root/'configuration/sizing.json')
    guard = load_json(root/'run/current-probe.json')
    current_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    ancestry = subprocess.run(['git', 'merge-base', '--is-ancestor', size['code_sha'], current_commit], cwd=repo, check=False)
    current_source = {str(p.relative_to(repo)):digest(p) for p in (repo/'benchmark/src/temporal').glob('*.py')}
    if ancestry.returncode or size['source_tree'] != guard['source'] or size['source_tree'] != current_source:
        raise ValueError('Factorial ladder source identity differs')
    for name, checksum in size['source_tree'].items():
        if digest(repo/name) != checksum:
            raise ValueError(f'Factorial measured source changed: {name}')
    inputs = load_json(root/'run/native-inputs.json')
    harness = size['native_harness']
    if digest(harness['path']) != harness['sha256'] or inputs['harness_sha256'] != harness['sha256']:
        raise ValueError('Factorial measured harness changed')
    for key, relative in (('native_sha256','native/result.json'),('temporal_sha256','temporal/receipt.json'),('controls_sha256','controls-audit/summary.json')):
        if guard[key] != digest(root/'run'/relative):
            raise ValueError('Factorial guard receipt binding changed')
    controls = load_json(root/'run/controls-audit/summary.json')
    if not guard['guard_passed'] or not controls['exact_count_agreement'] or not load_json(root/'run/safety/summary.json')['all_state_checks_passed'] or not load_json(root/'run/audit/summary.json')['retrospective_policy_passed']:
        raise ValueError('Factorial scientific prefix failed')
    if load_json(root/'run/audit/identity.json')['source_files'] != {str(p.relative_to(root/'run/native')):digest(p) for p in (root/'run/native').rglob('*') if p.is_file()}:
        raise ValueError('Factorial native file census changed')
    cells = [c for c in load_json(root/'evidence.ipynb')['cells'] if c['cell_type'] == 'code']
    if not cells or any(c['execution_count'] is None or not c['outputs'] or any(o['output_type']=='error' for o in c['outputs']) for c in cells):
        raise ValueError('Factorial ladder lacks an executed notebook')
    job = (root/'job_id.txt').read_text().strip()
    accounting = list(csv.DictReader(subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State,ExitCode'],text=True).splitlines(),delimiter='|'))
    if not {job,job+'.batch',job+'.0'} <= {r['JobID'] for r in accounting} or any(r['State']!='COMPLETED' or r['ExitCode']!='0:0' for r in accounting):
        raise ValueError('Factorial ladder scheduler execution failed')
    output.mkdir(parents=True)
    activity = qualify(root, output/'activity.json')
    device = load_json(root/'run/native/started.json')
    if activity['uuid'] != size['device_uuid'] or device['grant_mib'] != int(size['gres'].rsplit(':',1)[-1])*size['slice_budget_mib']:
        raise ValueError('Factorial allocated device or shard budget differs')
    threads = load_json(root/'run/native/threading.json')
    count = size['task_threads']['value']
    if type(count) is not int or not 0 < count <= threads['slurm_cpus'] or threads['requested'] != count or any(v != count for v in threads['detected'].values()):
        raise ValueError('Factorial effective task threads differ')
    native = load_json(root/'run/native/result.json')
    decisions = load_json(root/'run/temporal/receipt.json')['decisions']
    if decisions != len(native['arms'])*native['probe_steps'] or native['elapsed_s'] <= 0:
        raise ValueError('Factorial accepted decision census differs')
    enrollment = load_json(root/'enrollment/enrollment.json')
    environment = load_json(root/'submission.json')['environment']
    if int(environment['G2_NATIVE_TASK_THREADS']) != count or environment['G2_NATIVE_RENDER_PACING'] != threads['pacing_mode']:
        raise ValueError('Factorial launch controls differ from native readback')
    normalized = {k:v.replace(str(root), '{attempt}').replace(str(Path(harness['path']).parent), '{harness}')
                  for k,v in environment.items() if k != 'G2_NATIVE_TASK_THREADS'}
    identity = {'controls':enrollment['controls'], 'source':size['source_tree'], 'harness':size['native_harness']['sha256'],
                'settings':{key:size[key] for key in ('resolution','samples_per_pixel','probe_steps','cpus','ram_gib','gres','device_uuid')},
                'runtime':load_json(root/'configuration/runtime-audit.json'), 'environment':normalized}
    result = {'root':str(root),'job':job,'value':count,'throughput':decisions/native['elapsed_s'],
              'measured_commit':size['code_sha'],'audit_commit':current_commit,
              'decisions':decisions,'elapsed_s':native['elapsed_s'],'activity':activity,'accounting':accounting,
              'slice_budget_mib':size['slice_budget_mib'],'shards':int(size['gres'].rsplit(':',1)[-1]), 'source':str(output/'point.json')}
    install(output/'point.json',result)
    return result,identity


def assess(attempts, output, selected):
    """Admit only a matched flat ladder with complete activity and memory headroom."""
    output = Path(output)
    if output.exists():
        raise ValueError('Factorial ladder output must be new')
    points, identities = [], []
    for index, root in enumerate(attempts):
        p, identity = point(root, output/str(index))
        points.append(p)
        identities.append(identity)
    required = int(os.environ.get('GPU_PREFLIGHT_LADDER_POINTS','3'))
    tolerance = float(os.environ.get('GPU_PREFLIGHT_LADDER_FLAT_FRAC','0.05'))
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC','0.10'))
    if required < 3 or not 0 <= tolerance < 1 or not 0 < headroom < 1:
        raise ValueError('Invalid factorial ladder requirements')
    if len(points) < required or len({p['job'] for p in points}) != len(points) or len({p['value'] for p in points}) != len(points) or any(i != identities[0] for i in identities):
        raise ValueError('Factorial ladder needs distinct settings and jobs on identical inputs')
    policy_path = Path('/etc/jwst/gpu-shard.env')
    policy = dict(line.split('=',1) for line in policy_path.read_text().splitlines() if line.startswith('GPU_SHARD_') and '=' in line)
    budget = float(policy['GPU_SHARD_BUDGET_MIB'])
    limit = int(policy['GPU_SHARD_MAX_PER_JOB'])
    for p in points:
        if p['slice_budget_mib'] != budget:
            raise ValueError('Factorial shard policy changed')
    points.sort(key=lambda p:p['value'])
    change = abs(points[-1]['throughput']/points[-2]['throughput']-1)
    best = max(points,key=lambda p:(p['throughput'],-p['value']))
    checks = {'activity_complete':all(p['activity']['qualified'] for p in points),
              'memory_headroom':all(p['activity']['peak_process_vram_mib'] <= p['shards']*budget*(1-headroom) for p in points),
              'one_native_owner_fits':all(math.floor(limit*budget*(1-headroom)/p['activity']['peak_process_vram_mib'])==1 for p in points),
              'ladder_flat':change <= tolerance, 'selected_best':str(Path(selected).resolve())==best['root']}
    result = {'schema':'g2_factorial_bottleneck_admission_v1','eligible':all(checks.values()),'checks':checks,
              'points':points,'identity':identities[0],'selected':str(Path(selected).resolve()),'recommended':best['root'],
              'last_relative_throughput_change':change,'flat_tolerance':tolerance,'bottleneck':'memory_bound' if all(checks.values()) else None,
              'classification_scope':'Native-owner VRAM capacity, not memory bandwidth; task-pool scaling measured at unchanged fidelity',
              'policy':absolute_reference(policy_path),'implementation_sha256':digest(__file__)}
    install(output/'receipt.json',result)
    install(output/'ladder.json',{'points':[{'value':p['value'],'throughput':p['throughput'],'source':p['source']} for p in points]})
    print(f'Factorial bottleneck eligible={result["eligible"]} checks={checks} output={output}',flush=True)
    return result


def verdict(config, prior, attempts, record_name='gpu-sizing.json'):
    """Apply the installed helper and independently retain every non-utilization gate."""
    config = Path(config)
    measured = assess(attempts, config/'bottleneck', selected=prior)
    selected = next(p for p in measured['points'] if p['root'] == str(Path(prior).resolve()))
    activity = selected['activity']
    probe_path = config/'preflight-probe.json'
    probe = load_json(probe_path)
    values = sorted(activity['nvml']['values'])
    quantile = float(os.environ.get('G2_LAUNCH_UTIL_QUANTILE','0.95'))
    if not math.isfinite(quantile) or not 0 < quantile <= 1:
        raise ValueError('Invalid factorial activity quantile')
    probe.update(sm_available=bool(values), sm_median=activity['sm_median'],
                 sm_p95=values[math.ceil(quantile*len(values))-1] if values else None,
                 n_steady=len(activity['nvml']['active']), mem_peak_gib=max(probe['mem_peak_gib'],activity['peak_process_vram_mib']/1024),
                 source=str(config/'bottleneck/receipt.json'),utilization_scope=activity['nvml']['scope'])
    attributed_path = config/'factorial-preflight-probe.json'
    install(attributed_path,probe)
    command = ['jwst-gpu-preflight','verdict','--record',str(config/record_name),'--probe',str(attributed_path),'--ladder',str(config/'bottleneck/ladder.json')]
    if measured['eligible']:
        command += ['--bottleneck',measured['bottleneck']]
    result = subprocess.run(command,text=True,capture_output=True)
    if result.returncode not in (0,3):
        raise RuntimeError(f'Factorial preflight helper error: {result.stderr}')
    helper = load_json(config/record_name)['verdict']
    accepted = result.returncode == 0 and measured['eligible'] and set(helper['failed']) <= {'sm_median'}
    install(config/'factorial-admission.json',{'submission_allowed':accepted,'helper_returncode':result.returncode,
        'command':command,'stdout':result.stdout,'stderr':result.stderr,'bottleneck':absolute_reference(config/'bottleneck/receipt.json'),
        'only_sm_exception_allowed':set(helper['failed']) <= {'sm_median'}})
    if not accepted:
        result.returncode = 3
        result.stdout += '\nIndependent factorial activity, ladder or memory gate refused submission.\n'
    return result
