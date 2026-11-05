"""Admit a measured native memory-capacity bottleneck without waiving other gates."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import digest, install, load_json
from native_activity_admission import qualify
from sensor_operating_profile import absolute_reference


ATTEMPT_ENV = ('G2_NATIVE_TASK_THREADS', 'G2_OPERATING_HARNESS', 'G2_OPERATING_NATIVE',
               'G2_OPERATING_OUTPUT', 'G2_OPERATING_NOTEBOOK', 'G2_OPERATING_PROTOCOL',
               'G2_OPERATING_PROFILE', 'G2_OPERATING_SIZING', 'G2_TARGET_BINDING_CONFIG', 'G2_TEMPORAL_ENROLLMENT')


def point(root, output, repo, head, policy, headroom):
    """Verify a real completed prefix, its native ownership and accepted throughput."""
    root = Path(root).resolve()
    size = load_json(root/'configuration/sizing.json')
    verified = load_json(root/'run/verification.json')
    if size['code_sha'] != head or size['source_tree'] != verified['source_tree']:
        raise ValueError('Bottleneck evidence does not match the current source identity')
    for name, checksum in size['source_tree'].items():
        if digest(repo/name) != checksum or digest(root/'source'/name) != checksum:
            raise ValueError(f'Bottleneck source changed: {name}')
    job = (root/'job_id.txt').read_text().strip()
    accounting = subprocess.check_output(['sacct', '-j', job, '--parsable2', '--format=JobID,State,ExitCode'], text=True)
    rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
    if not {job, job+'.batch', job+'.0'} <= {row['JobID'] for row in rows} or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in rows):
        raise ValueError('Bottleneck evidence requires successful native scheduler steps')
    if not all(verified[key] for key in ('passed', 'healthy_telemetry_realized', 'native_exposure_readback_verified', 'native_seed_verified')):
        raise ValueError('Bottleneck evidence failed native scientific verification')
    for name, key in (('native/result.json', 'native_result_sha256'), ('guard-audit/receipt.json', 'guard_receipt_sha256'), ('target-audit/receipt.json', 'target_receipt_sha256')):
        if digest(root/'run'/name) != verified[key]:
            raise ValueError('Bottleneck native result or guard binding changed')
    for key in ('healthy_receipt', 'temporal_receipt', 'safety_receipt'):
        ref = verified[key]
        if digest(ref['path']) != ref['sha256']:
            raise ValueError(f'Bottleneck verification binding changed: {key}')
    native = root/'run/native'
    identity = load_json(root/'run/audit/identity.json')
    if identity['source_files'] != {str(p.relative_to(native)): digest(p) for p in native.rglob('*') if p.is_file()}:
        raise ValueError('Bottleneck native evidence changed after its audit')
    notebook = load_json(root/'evidence.ipynb')
    cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    if not cells or any(cell['execution_count'] is None or not cell['outputs'] or any(o['output_type'] == 'error' for o in cell['outputs']) for cell in cells):
        raise ValueError('Bottleneck evidence lacks a fully executed notebook')
    threads = load_json(native/'threading.json')
    count = size['task_threads']['value']
    if type(count) is not int or not 0 < count <= threads['slurm_cpus'] or threads['requested'] != count or any(value != count for value in threads['detected'].values()):
        raise ValueError('Bottleneck ladder needs distinct explicit effective task-pool counts')
    env = load_json(root/'submission.json')['environment']
    if int(env['G2_NATIVE_TASK_THREADS']) != count or size['timeline'] or size['scene_edit_proof']['value']:
        raise ValueError('Bottleneck ladder has unmeasured thread settings or diagnostic overhead')
    for ref in (size['native_harness'], size['target_binding_config']):
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Bottleneck harness or target changed')
    output.mkdir()
    activity = qualify(root, output/'activity.json')
    started = load_json(native/'started.json')
    budget = float(started['grant_mib'])
    slices = int(size['gres'].rsplit(':', 1)[-1])
    slice_mib = float(policy['GPU_SHARD_BUDGET_MIB'])
    if budget != slices*slice_mib or size['slice_budget_mib'] != slice_mib or started['gpu_uuid'] != size['device_uuid'] or size['workers']['value'] != 1:
        raise ValueError('Bottleneck allocation differs from the measured single-owner grant')
    from json import loads
    samples = [loads(line) for line in (native/'gpu_samples.jsonl').read_text().splitlines()]
    peaks = [float(line.split(',')[1]) for row in samples for line in row['device_processes'].splitlines()
             if line.split(',')[0].strip() == str(activity['parent_pid']) and line.split(',')[1].strip().isdigit()]
    peak = max([activity['peak_process_vram_mib'], *peaks])
    member_budget = int(policy['GPU_SHARD_MAX_PER_JOB'])*slice_mib
    feasible = math.floor(member_budget*(1-headroom)/peak)
    result = load_json(native/'result.json')
    timing = load_json(root/'run/stage-audit/receipt.json')
    captures = sum(row['calls'] for row in timing['summary'] if row['stage'] == 'capture')
    mounts = sum(row['calls'] for row in timing['summary'] if row['stage'] == 'target_mount_transform')
    decisions = load_json(root/'run/temporal/receipt.json')['decisions']
    elapsed = result['elapsed_s']
    if not math.isfinite(elapsed) or elapsed <= 0 or not captures or mounts != 2*captures or decisions != len(result['arms'])*result['probe_steps']:
        raise ValueError('Bottleneck throughput omitted accepted decisions, images or live mount reads')
    scientific = {'commit': size['code_sha'], 'source_tree': size['source_tree'],
        'settings': load_json(root/'enrollment/settings.json'), 'family': verified['family_id'], 'seed': verified['seed'],
        'harness': size['native_harness']['sha256'], 'target': size['target_binding_config']['sha256'],
        'environment': {key: value for key, value in env.items() if key not in ATTEMPT_ENV},
        'fidelity': {key: size[key]['value'] if isinstance(size[key], dict) else size[key] for key in ('resolution', 'samples_per_pixel', 'probe_steps', 'cpus', 'ram_gib', 'png_completion', 'render_pacing', 'static_scene_validation', 'device_uuid', 'gres')},
        'roles': {key: {name: value[name] for name in ('frames', 'lighting', 'exposure_time_s')} for key, value in verified['roles'].items()}}
    report = {'root': str(root), 'job': job, 'value': count, 'throughput': decisions/elapsed,
        'throughput_units': 'accepted decisions per native second including startup, capture, inference and persistence',
        'native_elapsed_s': elapsed, 'decisions': decisions, 'captures': captures, 'mount_reads': mounts,
        'activity_qualified': activity['qualified'], 'sm_median': activity['sm_median'],
        'unavailable_active_samples': activity['unavailable_samples'], 'peak_vram_mib': peak,
        'allocation_mib': budget, 'member_ceiling_mib': member_budget, 'feasible_native_owners': feasible,
        'memory_headroom_passed': peak <= budget*(1-headroom), 'accounting': rows,
        'source': str(output/'point.json'), 'evidence': {name: absolute_reference(root/name) for name in
            ('configuration/sizing.json', 'run/verification.json', 'run/stage-audit/receipt.json', 'run/native/threading.json', 'evidence.ipynb')},
        'activity': absolute_reference(output/'activity.json')}
    install(output/'point.json', report)
    return report, scientific


def assess(attempts, output, *, selected=None):
    """Require a current ordered ladder and capacity evidence before naming an exception."""
    repo = Path(__file__).resolve().parents[3]
    output = Path(output).resolve()
    output.mkdir(parents=True)
    policy_path = Path('/etc/jwst/gpu-shard.env')
    policy = dict(line.split('=', 1) for line in policy_path.read_text().splitlines() if line.startswith('GPU_SHARD_') and '=' in line)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    count = int(os.environ.get('GPU_PREFLIGHT_LADDER_POINTS', '3'))
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC', '0.10'))
    tolerance = float(os.environ.get('GPU_PREFLIGHT_LADDER_FLAT_FRAC', '0.05'))
    if count < 3 or not 0 < headroom < 1 or not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError('Invalid bottleneck ladder or memory criteria')
    roots = [Path(root).resolve() for root in attempts]
    if len(set(roots)) != len(roots) or len(roots) < count:
        raise ValueError('Bottleneck admission needs the complete distinct tuning ladder')
    points, identities = [], []
    for index, root in enumerate(roots):
        row, identity = point(root, output/str(index), repo, head, policy, headroom)
        points.append(row)
        identities.append(identity)
    if any(identity != identities[0] for identity in identities) or len({row['job'] for row in points}) != len(points):
        raise ValueError('Bottleneck ladder mixes workloads or reuses a scheduler execution')
    points.sort(key=lambda row: row['value'])
    if len({row['value'] for row in points}) != len(points):
        raise ValueError('Bottleneck ladder repeats a task-pool setting')
    change = abs(points[-1]['throughput']/points[-2]['throughput']-1)
    best = max(points, key=lambda row: (row['throughput'], -row['value']))
    chosen = Path(selected).resolve() if selected is not None else Path(best['root'])
    if chosen not in roots:
        raise ValueError('Selected operating point is absent from the bottleneck ladder')
    checks = {'activity_complete': all(row['activity_qualified'] for row in points),
              'memory_headroom': all(row['memory_headroom_passed'] for row in points),
              'capacity_limits_owners': all(row['feasible_native_owners'] == 1 for row in points),
              'ladder_flat': change <= tolerance, 'selected_best': chosen == Path(best['root'])}
    eligible = all(checks.values())
    result = {'schema': 'g2_native_bottleneck_admission_v1', 'eligible': eligible, 'checks': checks,
        'bottleneck': 'memory_bound' if eligible else None, 'proposed_classification': 'memory_bound',
        'classification_scope': 'VRAM capacity limits independent native owners within the installed member grant; this does not assert memory-bandwidth saturation. The task-pool ladder tests remaining host concurrency.',
        'identity': identities[0], 'points': points, 'selected': str(chosen), 'recommended': best['root'],
        'last_relative_throughput_change': change, 'flat_tolerance': tolerance, 'required_points': count,
        'headroom_fraction': headroom, 'shard_policy': absolute_reference(policy_path),
        'helper': absolute_reference(shutil.which('jwst-gpu-preflight')), 'implementation_sha256': digest(__file__),
        'qualification': 'Metadata verification of real scheduled full-fidelity prefixes; co-tenant and timing variability remain in the underlying receipts. No full-mission acceptance or automatic submission.'}
    install(output/'receipt.json', result)
    install(output/'ladder.json', {'points': [{'value': row['value'], 'throughput': row['throughput'], 'source': row['source']} for row in points],
                                 'knob': 'G2_NATIVE_TASK_THREADS', 'evidence': absolute_reference(output/'receipt.json')})
    print(f'Native bottleneck eligible={eligible} checks={checks} last_change={change} tolerance={tolerance} selected={chosen} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', action='append', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selected', type=Path)
    args = parser.parse_args()
    assess(args.attempt, args.output, selected=args.selected)
