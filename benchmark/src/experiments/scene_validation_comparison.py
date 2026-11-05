"""Compare native scene-validation modes with independent capture and scene-check timings."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description='Compare accepted full-scan and change-aware native capture probes')
parser.add_argument('--changes', type=Path, required=True)
parser.add_argument('--full', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
roots = {'changes': args.changes.resolve(), 'full': args.full.resolve()}
def load(p): return json.loads(p.read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
rows, identities = {}, {}
for mode, root in roots.items():
    size = load(root/'configuration/sizing.json')
    review = load(root/'review.json')
    if size['static_scene_validation']['value'] != mode:
        raise ValueError('Comparison mode differs from its preparation')
    if not review['source_hashes_match'] or not review['healthy_audit']['passed']:
        raise ValueError('Comparison requires accepted native evidence')
    if not review['accounting'] or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in review['accounting']):
        raise ValueError('Comparison requires successful scheduler accounting')
    if any(digest(root/'source'/name) != checksum for name, checksum in size['source_tree'].items()):
        raise ValueError('Retained comparison source changed')
    verification = load(root/'run/verification.json')
    if not verification['passed'] or verification['job'] != review['job']:
        raise ValueError('Comparison native verification is missing or belongs to another job')
    for name, key in (('native/result.json', 'native_result_sha256'), ('guard-audit/receipt.json', 'guard_receipt_sha256'), ('target-audit/receipt.json', 'target_receipt_sha256')):
        if digest(root/'run'/name) != verification[key]:
            raise ValueError('Comparison native evidence changed')
    stages = load(root/'run/stage-audit/receipt.json')
    if not stages['passed'] or digest(root/'run/stage-audit/stages.csv') != stages['stages_sha256']:
        raise ValueError('Comparison timing evidence is incomplete or changed')
    for name in ('stage-verification.json', 'scene-validation-verification.json', 'activity-verification.json'):
        binding = load(root/'run'/name)
        if not binding['passed']:
            raise ValueError('Comparison requires all original correctness gates')
        for ref in binding.values():
            if isinstance(ref, dict) and set(ref) >= {'path', 'sha256'} and digest(Path(ref['path'])) != ref['sha256']:
                raise ValueError('Comparison verification binding changed')
    summary = stages['summary']
    totals = {name: sum(r['inclusive_s'] for r in summary if r['stage'] == name) for name in ('capture', 'target_scene_scan', 'before_step', 'capture_app_update', 'native_capture', 'model_inference')}
    counts = {name: sum(r['calls'] for r in summary if r['stage'] == name) for name in ('capture', 'target_scene_scan', 'target_mount_transform')}
    if counts['capture'] <= 0 or not counts['target_mount_transform'] == counts['target_scene_scan'] == 2*counts['capture']:
        raise ValueError('Comparison must retain both live reads per capture')
    identities[mode] = {'source_tree': size['source_tree'], 'code_sha': size['code_sha'],
        'settings': load(root/'enrollment/settings.json'), 'family': verification['family_id'], 'seed': verification['seed'],
        'fidelity': {k: size[k] for k in ('resolution','samples_per_pixel','workers','cpus','ram_gib','probe_steps','scene_edit_proof','device_uuid','gres','torch_budget_mib')},
        'target_binding': size['target_binding_config']['sha256'],
        'harness': size['native_harness']['sha256'],
        'roles': {k: {n:v[n] for n in ('frames','lighting','exposure_time_s')} for k,v in verification['roles'].items()},
        'environment': {k:v for k,v in load(root/'submission.json')['environment'].items() if k not in ('G2_STATIC_SCENE_VALIDATION','G2_OPERATING_HARNESS','G2_OPERATING_NATIVE','G2_OPERATING_OUTPUT','G2_OPERATING_NOTEBOOK','G2_OPERATING_PROTOCOL','G2_OPERATING_PROFILE','G2_OPERATING_SIZING','G2_TARGET_BINDING_CONFIG','G2_TEMPORAL_ENROLLMENT')}}
    rows[mode] = {'root': str(root), 'job': review['job'], 'stage_seconds': totals, 'counts': counts,
        'capture_pairs_per_s': counts['capture']/totals['capture'],
        'native_pairs_per_s': counts['capture']/review['native_elapsed_s'], 'native_elapsed_s': review['native_elapsed_s'],
        'notebook_elapsed_s': review['notebook_elapsed_s'], 'activity': review['activity'],
        'scene_edits': review['scene_edits'], 'model_calls': review['model_calls'],
        'sources': {f:digest(root/f) for f in ('configuration/sizing.json','review.json','run/stage-audit/receipt.json','run/verification.json','evidence.ipynb')}}
if identities['changes'] != identities['full']:
    raise ValueError('Comparison workload identities differ')
a,b = rows['changes'],rows['full']
result = {'schema': 'g2_scene_validation_capture_comparison_v1', 'matched_identity': identities['changes'], 'runs': rows,
    'scene_check_speedup': b['stage_seconds']['target_scene_scan']/a['stage_seconds']['target_scene_scan'],
    'capture_throughput_ratio': a['capture_pairs_per_s']/b['capture_pairs_per_s'],
    'native_throughput_ratio': a['native_pairs_per_s']/b['native_pairs_per_s'],
    'timing_definition': 'Capture includes both renderers, persistence and acquisition checks. Native elapsed ends at result creation before teardown; notebook_elapsed_s is the original verification-cell checkpoint, not complete scheduler wall time.',
    'qualification': 'One sequential pair with matching scientific settings and correctness gates. Host/cache/co-tenant variation is uncontrolled; observed throughput is not an isolated causal speedup. Renderer equality, full trajectories, calibration and long-run preflight remain unproven.'}
result['implementation_sha256'] = digest(Path(__file__))
path = args.output.resolve()
if path.exists():
    raise ValueError('Comparison output already exists; preserve the prior record')
path.parent.mkdir(parents=True, exist_ok=True)
tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
print(f'Native capture comparison receipt={path} scene_check_speedup={result["scene_check_speedup"]} capture_throughput_ratio={result["capture_throughput_ratio"]} native_throughput_ratio={result["native_throughput_ratio"]}')
for mode, row in rows.items():
    print(f'Native capture comparison mode={mode} job={row["job"]} pairs_per_s={row["capture_pairs_per_s"]} native_elapsed_s={row["native_elapsed_s"]} scene_check_s={row["stage_seconds"]["target_scene_scan"]}')
