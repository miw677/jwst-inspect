"""Compare accepted native PNG completion paths with matching scientific inputs."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def compare(updates, drain, output):
    identities, runs = {}, {}
    for mode, root in (('updates', Path(updates)), ('drain', Path(drain))):
        size, verification, review, timing = (load(root/name) for name in
            ('configuration/sizing.json', 'run/verification.json', 'review.json', 'run/stage-audit/receipt.json'))
        if size['png_completion']['value'] != mode or not verification['passed'] or not timing['passed']:
            raise ValueError('PNG comparison requires accepted mode-specific native evidence')
        if any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in review['accounting']):
            raise ValueError('PNG comparison requires successful scheduler accounting')
        if any(digest(root/'source'/name) != checksum for name, checksum in size['source_tree'].items()):
            raise ValueError('Retained comparison source changed')
        for name, key in (('native/result.json', 'native_result_sha256'), ('guard-audit/receipt.json', 'guard_receipt_sha256'), ('target-audit/receipt.json', 'target_receipt_sha256')):
            if digest(root/'run'/name) != verification[key]:
                raise ValueError('Native comparison evidence changed')
        for name in ('stage-verification.json', 'activity-verification.json'):
            binding = load(root/'run'/name)
            if not binding['passed']:
                raise ValueError('Native audit did not pass')
            for ref in binding.values():
                if isinstance(ref, dict) and set(ref) >= {'path', 'sha256'} and digest(ref['path']) != ref['sha256']:
                    raise ValueError('Native audit binding changed')
        if digest(root/'run/stage-audit/stages.csv') != timing['stages_sha256']:
            raise ValueError('Native phase table changed')
        identities[mode] = {'source_tree': size['source_tree'], 'code_sha': size['code_sha'],
            'settings': load(root/'enrollment/settings.json'), 'family': verification['family_id'], 'seed': verification['seed'],
            'fidelity': {key: size[key] for key in ('resolution', 'samples_per_pixel', 'workers', 'cpus', 'ram_gib', 'probe_steps', 'device_uuid', 'gres', 'torch_budget_mib', 'timeline', 'static_scene_validation')},
            'harness': size['native_harness']['sha256'], 'target': size['target_binding_config']['sha256'],
            'roles': {key: {name: value[name] for name in ('frames', 'lighting', 'exposure_time_s')} for key, value in verification['roles'].items()},
            'environment': {key: value for key, value in load(root/'submission.json')['environment'].items() if key not in
                ('G2_NATIVE_PNG_COMPLETION', 'G2_OPERATING_HARNESS', 'G2_OPERATING_NATIVE', 'G2_OPERATING_OUTPUT', 'G2_OPERATING_NOTEBOOK', 'G2_OPERATING_PROTOCOL', 'G2_OPERATING_PROFILE', 'G2_OPERATING_SIZING', 'G2_TARGET_BINDING_CONFIG', 'G2_TEMPORAL_ENROLLMENT')}}
        summary, phases = timing['summary'], timing['capture_phases']
        captures = sum(row['calls'] for row in summary if row['stage'] == 'capture')
        mounts = sum(row['calls'] for row in summary if row['stage'] == 'target_mount_transform')
        if not captures or mounts != 2*captures or len(phases) != 2*captures or any(row['completion_mode'] != mode for row in phases):
            raise ValueError('PNG comparison lost a renderer or live mount read')
        duration = sum(row['inclusive_s'] for row in summary if row['stage'] == 'capture')
        runs[mode] = {'job': review['job'], 'root': str(root), 'captures': captures, 'mounts': mounts,
            'capture_s': duration, 'pairs_per_s': captures/duration, 'native_elapsed_s': review['native_elapsed_s'],
            'png_pending_updates': sum(row['png_pending_updates'] for row in phases),
            'png_decode_attempts': sum(row['png_decode_attempts'] for row in phases),
            'png_completion_s': sum(row['png_persistence_completion_s']+row.get('native_capture_drain_s', 0) for row in phases),
            'phase_totals': {key: sum(row.get(key, 0) for row in phases) for key in sorted({key for row in phases for key in row if key.endswith('_s')})},
            'sources': {name: digest(root/name) for name in ('review.json', 'run/stage-audit/receipt.json', 'run/verification.json', 'evidence.ipynb')}}
    if identities['updates'] != identities['drain']:
        raise ValueError('PNG completion comparison identities differ')
    result = {'schema': 'g2_native_png_comparison_v1', 'matched': True, 'identity': identities['updates'], 'runs': runs,
        'capture_throughput_ratio': runs['drain']['pairs_per_s']/runs['updates']['pairs_per_s'],
        'implementation_sha256': digest(__file__), 'full_mission_accepted': False, 'long_run_preflight_passed': False,
        'qualification': 'One sequential matched pair; host/cache/co-tenant variation remains uncontrolled. Native drain combines GPU readback and encoding/persistence. Compare complete capture throughput as well as pending updates; no isolated GPU utilization or renderer reproducibility claim.'}
    output = Path(output)
    if output.exists():
        raise ValueError('Preserve the existing comparison receipt')
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2)+'\n')
    temporary.replace(output)
    print(f'PNG comparison matched={True} throughput_ratio={result["capture_throughput_ratio"]} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('updates', 'drain', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    compare(args.updates, args.drain, args.output)
