"""Qualify measured native activity without attributing co-tenant work to a launch."""
import json
import math
import os
from pathlib import Path
import statistics

from handoff import digest, install, load_json
from native_nvml_policy import recorded
from sensor_operating_profile import absolute_reference


def qualify(prior, output):
    """Check bound process samples across the complete post-warmup callback interval."""
    prior, output = Path(prior), Path(output)
    run, native = prior/'run', prior/'run/native'
    audit = load_json(run/'activity-audit/receipt.json')
    binding = load_json(run/'activity-verification.json')
    timing = load_json(run/'stage-audit/receipt.json')
    stage_binding = load_json(run/'stage-verification.json')
    if not all(row['passed'] for row in (audit, binding, timing, stage_binding)) or not audit['covers_all_callbacks']:
        raise ValueError('Native activity qualification requires passing complete audits')
    expected = {'activity_receipt': run/'activity-audit/receipt.json', 'native_timing': run/'stage-verification.json'}
    if any(binding[key] != absolute_reference(path) for key, path in expected.items()):
        raise ValueError('Native activity verification binding changed')
    if stage_binding['native_verification'] != absolute_reference(run/'verification.json') or stage_binding['timing_receipt'] != absolute_reference(run/'stage-audit/receipt.json'):
        raise ValueError('Native activity is not bound to verified capture')
    for key in ('source', 'samples', 'identity', 'native_result', 'sample_csv', 'stage_csv'):
        ref = audit[key]
        if digest(ref['path']) != ref['sha256']:
            raise ValueError(f'Native activity evidence changed: {key}')
    receipt = load_json(audit['source']['path'])
    started = load_json(native/'started.json')
    rows = [json.loads(line) for line in Path(audit['samples']['path']).read_text().splitlines()]
    job = (prior/'job_id.txt').read_text().strip()
    sampler = Path(__file__).resolve().parents[1]/'temporal/native_process_activity.py'
    if not receipt['completed'] or receipt['failure'] or receipt['samples'] != len(rows) or receipt['implementation_sha256'] != digest(sampler):
        raise ValueError('Native process sampler failed or changed')
    if receipt['job'] != job or started['job_id'] != job or receipt['uuid'] != started['gpu_uuid']:
        raise ValueError('Native activity scheduler or GPU identity differs')
    spans = []
    for role, ref in timing['sources'].items():
        path = native/role/'stage-timing/spans.jsonl'
        if digest(path) != ref['trace_sha256'] or audit['timing_sources'][role] != ref:
            raise ValueError('Native activity callback binding changed')
        spans.extend({**json.loads(line), 'role': role} for line in path.read_text().splitlines())
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S', '60'))
    gap_factor = float(os.environ.get('G2_ACTIVITY_MAX_GAP_CADENCES', '2'))
    minimum = int(os.environ.get('G2_ACTIVITY_MIN_STEADY_SAMPLES', '2'))
    quantile = float(os.environ.get('G2_LAUNCH_UTIL_QUANTILE', '0.95'))
    if not math.isfinite(warmup) or warmup < 0 or not math.isfinite(gap_factor) or gap_factor <= 0 or minimum < 2 or not 0 < quantile <= 1:
        raise ValueError('Invalid native activity coverage limits')
    begin = max(min(s['start_ns'] for s in spans), receipt['start_ns']+warmup*1e9)
    end = max(s['end_ns'] for s in spans)
    for row in rows:
        if row['parent_pid'] != receipt['parent_pid'] or row['uuid'] != receipt['uuid'] or row['returncode'] or not receipt['start_ns'] <= row['start_ns'] < row['end_ns'] <= receipt['end_ns']:
            raise ValueError('Native activity sample identity or lifecycle differs')
        value = row['sm_percent']
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 100):
            raise ValueError('Native activity counter is invalid')
    if any(a['end_ns'] > b['start_ns'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Native activity samples overlap or are unordered')
    selected = [row for row in rows if row['end_ns'] > begin and row['start_ns'] < end]
    values = [row['sm_percent'] for row in selected if row['status'] == 'available' and row['sm_percent'] is not None]
    gap = max([max(0, selected[0]['start_ns']-begin), max(0, end-selected[-1]['end_ns']),
               *(b['start_ns']-a['end_ns'] for a, b in zip(selected, selected[1:]))])/1e9 if selected else None
    qualified = end > begin and len(selected) >= minimum and len(values) == len(selected) and gap <= receipt['cadence_s']*gap_factor
    from native_nvml_activity import verify as verify_nvml, steady_windows
    nvml_gap = recorded(receipt)['collector_gap_limit_s']
    nvml = verify_nvml(native/'process-activity', receipt, begin, end, nvml_gap, minimum, windows=steady_windows(spans, warmup))
    pmon = {'qualified': qualified, 'samples': len(selected), 'unavailable': len(selected)-len(values), 'median': statistics.median(values) if values else None,
            'max_gap_s':gap, 'max_gap_s_limit':receipt['cadence_s']*gap_factor}
    qualified, values, gap = nvml['qualified'], nvml['values'], nvml['max_gap_s']
    selected = nvml['active']
    result = {'schema': 'g2_native_activity_admission_v1', 'qualified': qualified, 'job': job,
        'parent_pid': receipt['parent_pid'], 'uuid': receipt['uuid'], 'audit': absolute_reference(run/'activity-audit/receipt.json'),
        'verification': absolute_reference(run/'activity-verification.json'), 'implementation_sha256': digest(__file__),
        'sampling_window_ns': [begin, end], 'warmup_s': warmup, 'steady_samples': len(selected),
        'available_samples': len(values), 'unavailable_samples': len(selected)-len(values), 'excluded_lifecycle_samples': len(nvml['readings'])-len(selected),
        'samples_with_other_processes': sum(bool(row['other_pids']) for row in rows), 'max_gap_s': gap,
        'max_gap_s_limit': nvml_gap, 'minimum_samples': minimum,
        'sm_median': statistics.median(values) if values else None,
        'sm_p95': sorted(values)[math.ceil(quantile*len(values))-1] if values else None,
        'peak_process_vram_mib': max(row['fb_mib'] for row in rows if row['fb_mib'] is not None),
        'scope': nvml['scope'], 'nvml': nvml, 'pmon_diagnostic': pmon}
    install(output, result)
    print(f'Native activity qualified={qualified} median={result["sm_median"]} samples={len(selected)} unavailable={result["unavailable_samples"]} max_gap_s={gap} output={output}', flush=True)
    return result
