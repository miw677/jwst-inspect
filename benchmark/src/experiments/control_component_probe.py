"""Verify the complete control realization on actual published USD and CUDA."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import site
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
ENVIRONMENT = json.loads((ROOT/'benchmark/configs/g2_native_projection_environment.json').read_text())
site.addsitedir(ENVIRONMENT['isaaclab_site_packages'])
DETECTED = {name: importlib.metadata.version(name) for name in ENVIRONMENT['observed_environment']['packages']}
if DETECTED != ENVIRONMENT['observed_environment']['packages']:
    raise ValueError(f'Control component environment drift: {DETECTED}')
sys.path.insert(0, str(ROOT/'benchmark/src/temporal'))
from control_realization import cuda, radiation, realize
from handoff import digest, install, load_json
from independent_controls import checked, read_plan
from native_independent_controls import apply_damage
from native_projection_telemetry import NativeTelemetry


def run(plan_path, output):
    from pxr import Usd
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan = read_plan(plan_path)
    uuid = subprocess.check_output(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'], '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    budget = int(subprocess.check_output(['/data/shared/bin/jwst-gpu-budget', '--mib'], text=True))
    torch = cuda()
    device = torch.cuda.get_device_properties(0)
    if 'GPU-'+str(device.uuid).removeprefix('GPU-') != uuid:
        raise ValueError('Control probe received another GPU')
    torch.cuda.set_per_process_memory_fraction(budget*2**20/device.total_memory)
    started = time.monotonic()
    print(f'Control probe start uuid={uuid} device={device.name} budget_mib={budget} cases={len(plan["cases"])} plan={plan_path}', flush=True)
    with NativeTelemetry(uuid, output/'gpu_samples.jsonl', budget):
        receipt = realize(plan_path)
        repeated = realize(plan_path)
        if repeated != receipt:
            raise ValueError('Control realization resume changed its receipt')
        with checked(receipt['files']['radiation.csv']).open() as stream:
            rows = list(csv.DictReader(stream))
        counts = torch.tensor([[float(row[key]) for key in ('integration_end_ns', 'background_count', 'elevated_count', 'background_mean', 'excess_mean')] for row in rows], dtype=torch.float64, device='cuda')
        recomputed = radiation(plan)
        if not torch.equal(counts, recomputed):
            raise ValueError('Radiation realization differs from reproducible CUDA generation')
        outside = counts[:, 4] == 0
        if not torch.equal(counts[outside, 1], counts[outside, 2]) or not bool((counts[:, 2] >= counts[:, 1]).all()):
            raise ValueError('Radiation affected background outside the independent intervention')
        truth = load_json(checked(receipt['files']['damage.json']))
        stage = Usd.Stage.Open(str(checked(plan['sources']['scene'])))
        scene = {'source_contract': {'mounted_world_prim': str(stage.GetDefaultPrim().GetPath())}}
        cases = {}
        for name, factors in plan['cases'].items():
            applied, restore = apply_damage(stage, scene, truth, factors['damage'])
            try:
                expected = sorted(set(truth['original_hole_indices']+truth['hole_face_indices'])) if factors['damage'] else truth['original_hole_indices']
                if applied['effective'] != expected:
                    raise ValueError('Source USD control has another effective damage state')
                values = counts[:, 2 if factors['radiation'] else 1]
                cases[name] = {'radiation': factors['radiation'], 'damage': factors['damage'],
                    'sample_count': len(values), 'total_count': values.sum().item(), 'effective_hole_count': len(applied['effective']),
                    'visual_override_verified': applied['visual_override_verified']}
                print(f'Control source check case={name} samples={len(values)} holes={len(applied["effective"])}', flush=True)
            finally:
                restore()
        if cases['r0d0']['total_count'] != cases['r0d1']['total_count'] or cases['r1d0']['total_count'] != cases['r1d1']['total_count']:
            raise ValueError('Damage factor contaminated the radiation stream')
        report = {'schema': 'g2_control_component_probe_v1', 'plan_sha256': digest(plan_path), 'realization': receipt,
            'cases': cases, 'outside_event_samples': outside.sum().item(), 'excess_count': (counts[:, 2]-counts[:, 1]).sum().item(),
            'device': device.name, 'device_uuid': uuid, 'budget_mib': budget, 'peak_torch_bytes': torch.cuda.max_memory_allocated(),
            'elapsed_s': time.monotonic()-started, 'component_checks_passed': True, 'native_callbacks_executed': False,
            'rendered_observability_verified': False, 'scientific_acceptance': False,
            'source_scene_unchanged': digest(plan['sources']['scene']['path']) == plan['sources']['scene']['sha256']}
        if not report['source_scene_unchanged']:
            raise ValueError('Source scene changed during session-layer controls')
        install(output/'summary.json', report)
    print(f'Control probe complete elapsed_s={report["elapsed_s"]} report={output/"summary.json"}', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.output)
