"""Size complete native trajectories from a successful full-fidelity prefix."""
import argparse
import copy
import math
import os
from pathlib import Path
import statistics
import subprocess

from handoff import digest, install, load_json
from sensor_operating_profile import absolute_reference


def prepare(probe_root, prior_sizing, safety_path, output, repo, *, activity=None):
    """Retain measured memory, valid-output throughput and the feasible worker count."""
    probe_root, prior_sizing, safety_path, output, repo = map(lambda p: Path(p).resolve(), (probe_root, prior_sizing, safety_path, output, repo))
    native = load_json(probe_root/'result.json')
    admission = load_json(probe_root/'admission.json')
    audit = load_json(probe_root.parent/'audit/summary.json')
    safety = load_json(safety_path)
    if not native['runtime_executed'] or not native['probe_steps'] or not audit['native_policy_executed'] or not audit['retrospective_policy_passed'] or not safety['all_state_checks_passed'] or safety['native_result_sha256'] != digest(probe_root/'result.json'):
        raise ValueError('Full native sizing requires a passing real prefix and independent state audit')
    identity = load_json(probe_root.parent/'audit/identity.json')
    actual = {str(path.relative_to(probe_root)): digest(path) for path in probe_root.rglob('*') if path.is_file()}
    if identity['source_files'] != actual:
        raise ValueError('Measured native source changed after audit')
    from json import loads
    samples = [loads(line) for line in (probe_root/'gpu_samples.jsonl').read_text().splitlines()]
    peaks = []
    for row in samples:
        for line in row['device_processes'].splitlines():
            fields = line.split(',')
            if fields[0].strip() == str(row['parent_pid']) and fields[1].strip().isdigit():
                peaks.append(int(fields[1]))
    if not peaks:
        raise ValueError('Native process has no measured VRAM census')
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S', '60'))
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC', '0.10'))
    if not math.isfinite(warmup) or warmup < 0 or not 0 < headroom < 1:
        raise ValueError('Native sizing warmup or headroom is invalid')
    steady = [row for row in samples if row['monotonic_ns']-samples[0]['monotonic_ns'] >= warmup*1e9]
    if not steady:
        raise ValueError('Native probe has no measurements after warmup')
    prior = load_json(prior_sizing)
    peak = max(peaks)
    if activity is not None:
        peak = max(peak, activity['peak_process_vram_mib'])
    shards = math.ceil(peak/(1-headroom)/prior['slice_budget_mib'])
    available = int(os.environ.get('GPU_SHARD_MAX_PER_JOB', '6'))
    feasible = math.floor(available*prior['slice_budget_mib']*(1-headroom)/peak)
    if feasible != 1 or shards > available:
        raise ValueError('The one-owner native plan needs another measured worker point or a different memory grant')
    measured_shards = int(prior['gres'].rsplit(':', 1)[-1])
    if shards != measured_shards:
        raise ValueError('Measure the smaller grant before submitting a complete native run')
    roles = list(native['arms'])
    steps = sum(row['decisions'] for row in audit['native_execution']['roles'].values())
    if steps != len(roles)*native['probe_steps']:
        raise ValueError('Sizing omitted accepted native decisions')
    horizon = sum(native['arms'][role]['mission']['episode_length_steps'] for role in roles)
    native_seconds = native['elapsed_s']*horizon/steps
    median = statistics.median(float(row['sample'].split(',')[1]) for row in steady)
    measured_util = activity['sm_median'] if activity is not None and activity['sm_median'] is not None else median
    source = str(probe_root/'gpu_samples.jsonl')
    evidence = {'native': absolute_reference(probe_root/'result.json'), 'telemetry': absolute_reference(probe_root/'gpu_samples.jsonl'),
                'operating_audit': absolute_reference(probe_root.parent/'audit/summary.json'), 'safety': absolute_reference(safety_path)}
    report = {'schema': 'g2_native_full_measurement_v1', 'evidence': evidence, 'accepted_prefix_decisions': steps,
              'native_elapsed_s': native['elapsed_s'], 'valid_decisions_per_s': steps/native['elapsed_s'],
              'peak_process_vram_mib': peak, 'warmup_s': warmup, 'steady_samples': len(steady),
              'shared_device_median_util_pct': median, 'feasible_native_owners': feasible,
              'selected_shards': shards, 'headroom_fraction': headroom, 'full_declared_decisions': horizon,
              'estimated_native_wall_s': native_seconds,
              'effective_parallelism': 'One resident scene/model owner; causal steps are ordered, independent pixel and residual operations use CUDA; a second native owner exceeds the member grant.',
              'native_activity': absolute_reference(output/'native-activity.json') if activity is not None else None,
              'utilization_scope': activity['scope'] if activity is not None else 'Shared device including co-tenants; not attributed to this process and not a speedup claim'}
    output.mkdir(parents=True, exist_ok=True)
    install(output/'measurement.json', report)
    reference = str(output/'measurement.json')
    plan = {'job': 'Complete paired native flight arms with original capture fidelity and conditional temporal admission',
            'gres_shards': shards, 'workers': feasible, 'independent_units': len(roles),
            'per_worker_vram_mib': {'value': peak, 'source': source},
            'single_worker_profile': {'unit_wall_s': {'value': native_seconds/len(roles), 'source': f'{reference}: full-arm estimate from accepted full-fidelity prefix'},
                                      'gpu_util_pct': {'value': measured_util, 'source': str(output/'native-activity.json') if activity is not None else f'{source}: shared device after warmup, co-tenants included'}},
            'ladder': [{'workers': feasible, 'units_per_hour': len(roles)*3600/native_seconds,
                        'source': f'{reference}: accepted-prefix throughput scaled to declared arm length; only one worker count fits'}],
            'expected_wall_s': {'value': native_seconds, 'source': f'{reference}: declared horizon times measured per-decision wall time, including prefix startup'},
            'bottleneck': 'vram', 'bottleneck_evidence': f'{reference}: two measured native owners cannot fit the member slice ceiling with headroom'}
    install(output/'plan.json', plan)
    sizing = copy.deepcopy(prior)
    sizing.update(purpose='Full declared native trajectories with enrolled temporal output', qualification=True,
                  code_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
                  source_tree={str(path.relative_to(repo)): digest(path) for path in (repo/'benchmark/src/temporal').glob('*.py')},
                  measurement=absolute_reference(output/'measurement.json'), plan=absolute_reference(output/'plan.json'),
                  expected_elapsed_s={'value': native_seconds, 'source': 'derived', 'evidence': reference})
    sizing['probe_steps'] = {'value': None, 'source': 'protocol', 'evidence': str(probe_root/'admission.json')+' preserves every declared native step'}
    sizing['workers'] = {'value': feasible, 'source': 'derived', 'evidence': reference}
    install(output/'sizing.json', sizing)
    print(f'Full native sizing shards={shards} workers={feasible} measured_peak_mib={peak} declared_decisions={horizon} estimated_native_s={native_seconds} evidence={reference}', flush=True)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('probe-root', 'prior-sizing', 'safety', 'output', 'repo'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.probe_root, args.prior_sizing, args.safety, args.output, args.repo)
