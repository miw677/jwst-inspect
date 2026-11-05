"""Recover retained native activity with exact GPU interval integration."""
import csv
import json
import math
import os
from pathlib import Path
import signal
import statistics
import torch
from native_process_activity import digest
from native_nvml_policy import recorded


def overlap_weights(rows, spans):
    """Integrate interval multiplicity with integer nanoseconds on the allocated GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError('Activity recovery requires its scheduled CUDA device')
    origin = min(min(s['start_ns'] for s in spans), rows[0]['start_ns'])
    begin = torch.tensor([s['start_ns']-origin for s in spans], dtype=torch.int64, device='cuda').sort().values
    end = torch.tensor([s['end_ns']-origin for s in spans], dtype=torch.int64, device='cuda').sort().values
    if max(int(end[-1]), rows[-1]['end_ns']-origin)*len(spans) >= torch.iinfo(torch.int64).max:
        raise ValueError('Interval sum exceeds exact integer range')
    zeros = torch.zeros(1, dtype=torch.int64, device='cuda')
    begin_sum = torch.cat((zeros, begin.cumsum(0)))
    end_sum = torch.cat((zeros, end.cumsum(0)))
    def integral(values):
        t = torch.tensor(values, dtype=torch.int64, device='cuda')
        left, right = torch.searchsorted(begin, t), torch.searchsorted(end, t)
        return left*t-begin_sum[left]-right*t+end_sum[right]
    weights = integral([r['end_ns']-origin for r in rows])-integral([r['start_ns']-origin for r in rows])
    return weights.cpu().tolist()


def audit(native, timing, output):
    """Bind the complete sampler to native execution and correlate host stage intervals."""
    from handoff import install, load_json
    from sensor_operating_profile import absolute_reference
    native, output = Path(native), Path(output)
    root = native/'process-activity'
    receipt, identity = load_json(root/'receipt.json'), load_json(root/'identity.json')
    rows = [json.loads(line) for line in (root/'samples.jsonl').read_text().splitlines()]
    stream = json.loads((root/'stream.json').read_text())
    if (not stream['completed'] or stream['returncode'] not in (0, -signal.SIGINT) or stream['stop_reason'] != 'owner_closed_stdin'
            or stream['implementation_sha256'] != digest(Path(__file__).with_name('native_pmon_stream.py'))
            or stream['implementation_sha256'] != receipt['stream_implementation_sha256']
            or stream['stdout_sha256'] != digest(root/'pmon.stdout') or stream['stderr_sha256'] != digest(root/'pmon.stderr')
            or (root/'pmon.stderr').stat().st_size):
        raise ValueError('Native continuous process monitor failed or changed')
    nvml_path = root/'nvml.jsonl'
    if receipt['nvml_sha256'] != digest(nvml_path) or receipt['nvml_implementation_sha256'] != digest(Path(__file__).with_name('native_nvml_activity.py')):
        raise ValueError('Native NVML sampler source or readings changed')
    device = load_json(native/'started.json')
    native_pids = {json.loads(line)['parent_pid'] for line in (native/'gpu_samples.jsonl').read_text().splitlines()}
    if (not receipt['completed'] or receipt['failure'] or receipt['samples'] != len(rows) or len(rows) < 2
            or receipt['samples_sha256'] != digest(root/'samples.jsonl') or receipt['implementation_sha256'] != digest(Path(__file__).with_name('native_process_activity.py'))
            or any(receipt[k] != v for k, v in identity.items()) or native_pids != {receipt['parent_pid']}
            or receipt['uuid'] != device['gpu_uuid'] or receipt['job'] != device['job_id']):
        raise ValueError('Native process activity identity or completion differs from the run')
    for row in rows:
        if (row['parent_pid'] != receipt['parent_pid'] or row['uuid'] != receipt['uuid'] or row['returncode']
                or not receipt['start_ns'] <= row['start_ns'] < row['end_ns'] <= receipt['end_ns']):
            raise ValueError('Native process sample is outside its bound process or interval')
    if any(a['end_ns'] > b['start_ns'] for a,b in zip(rows, rows[1:])):
        raise ValueError('Native process samples overlap or are out of order')
    spans = []
    for role, reference in timing['sources'].items():
        path = native/role/'stage-timing/spans.jsonl'
        if digest(path) != reference['trace_sha256']:
            raise ValueError('Activity correlation stage trace changed')
        spans.extend({**json.loads(line), 'role': role} for line in path.read_text().splitlines())
    first, last = min(s['start_ns'] for s in spans), max(s['end_ns'] for s in spans)
    if rows[0]['start_ns'] > first or rows[-1]['end_ns'] < last:
        raise ValueError('Native activity sampling does not cover every recorded callback')
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S', '60'))
    if not math.isfinite(warmup) or warmup < 0:
        raise ValueError('Native process warmup must be finite and nonnegative')
    steady = [row for row in rows if row['start_ns'] >= receipt['start_ns']+warmup*1e9]
    if not steady:
        raise ValueError('Native process activity has no post-warmup samples')
    def summary(selected):
        values = [row['sm_percent'] for row in selected if row['sm_percent'] is not None]
        host_values = [row['host_cpu_percent'] for row in selected if row['host_cpu_percent'] is not None]
        return {'samples':len(selected), 'available':len(values), 'unavailable':len(selected)-len(values),
                'sm_median':statistics.median(values) if values else None,
                'sm_mean':statistics.mean(values) if values else None,
                'host_cpu_mean':statistics.mean(host_values) if host_values else None,
                'host_cpu_available':len(host_values), 'host_cpu_unavailable':len(selected)-len(host_values),
                'host_io_unavailable':sum(row['host_read_bytes'] is None or row['host_write_bytes'] is None for row in selected),
                'statuses':{status:sum(row['status']==status for row in selected) for status in sorted({row['status'] for row in selected})}}
    phases = []
    for stage in sorted({span['stage'] for span in spans}):
        selected = [span for span in spans if span['stage']==stage]
        weights = list(zip(rows, overlap_weights(rows, selected), strict=True))
        available = [(row, weight) for row,weight in weights if weight and row['sm_percent'] is not None]
        total = sum(weight for _,weight in available)
        phases.append({'stage':stage, 'wall_s':sum(s['wall_ns'] for s in selected)/1e9,
            'thread_cpu_s':sum(s['thread_cpu_ns'] for s in selected)/1e9, 'process_cpu_s':sum(s['process_cpu_s'] for s in selected),
            'available_overlap_s':total/1e9, 'unavailable_overlap_s':sum(weight for row,weight in weights if row['sm_percent'] is None)/1e9,
            'overlap_weighted_sm':sum(row['sm_percent']*weight for row,weight in available)/total if total else None})
    output.mkdir(parents=True, exist_ok=True)
    with (output/'samples.csv.tmp').open('w') as stream:
        keys = ['start_ns','end_ns','parent_pid','uuid','sm_percent','memory_activity_percent','fb_mib','status','host_cpu_percent','host_read_bytes','host_write_bytes']
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    (output/'samples.csv.tmp').replace(output/'samples.csv')
    with (output/'stages.csv.tmp').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phases[0])); writer.writeheader(); writer.writerows(phases)
    (output/'stages.csv.tmp').replace(output/'stages.csv')
    from native_nvml_activity import verify as verify_nvml, steady_windows
    nvml_result = verify_nvml(root, receipt, max(first, receipt['start_ns']+warmup*1e9), last,
        recorded(receipt)['collector_gap_limit_s'],
        int(os.environ.get('G2_ACTIVITY_MIN_STEADY_SAMPLES', '2')), windows=steady_windows(spans, warmup))
    report = {'schema':'g2_native_activity_audit_v1', 'recovery_implementation_sha256':digest(__file__), 'nvml_measurement': nvml_result,'passed':True,'source':absolute_reference(root/'receipt.json'),
        'nvml':absolute_reference(nvml_path), 'samples':absolute_reference(root/'samples.jsonl'),'identity':absolute_reference(root/'identity.json'),
        'native_result':absolute_reference(native/'result.json'), 'timing_sources':timing['sources'],
        'sample_csv':absolute_reference(output/'samples.csv'),'stage_csv':absolute_reference(output/'stages.csv'),
        'warmup_s':warmup,'all':summary(rows),'steady':summary(steady),'stages':phases,'covers_all_callbacks':True,
        'max_gap_s':max((b['start_ns']-a['end_ns'])/1e9 for a,b in zip(rows,rows[1:])),
        'configured_sm_floor':float(os.environ.get('GPU_PREFLIGHT_MIN_SM_MEDIAN','80')),
        'long_run_preflight_passed':False,
        'qualification':'pmon counters describe process activity, not kernel durations; query intervals only approximately align their counter windows to nested host stages. Missing values are never zero, and overlapping stages are not additive.'}
    install(output/'receipt.json',report)
    print(f'Native activity audit samples={len(rows)} steady={report["steady"]} callbacks_covered={True} output={output}',flush=True)
    return report
