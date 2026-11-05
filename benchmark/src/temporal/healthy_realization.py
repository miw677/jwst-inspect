"""Realize source-bound healthy counts for a prospectively assigned exposure family."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import time

from control_realization import cuda, generator
from handoff import digest, install, load_json
from independent_controls import checked, read_plan
from native_exposure import verify
from run_roots import refusal
from sensor_operating_profile import absolute_reference


def specification(enrollment, source):
    """Use the assigned family seed and retain the complete sourced acquisition lattice."""
    family, descriptor = verify(enrollment)
    original = read_plan(checked(source))
    if original['sources']['profile'] != descriptor['profile'] or original['horizon_ns'] != descriptor['horizon_ns']:
        raise ValueError('Healthy telemetry source changed the registered profile or horizon')
    return {'schema': 'g2_healthy_realization_plan_v1', 'source_plan': source,
            'registry': enrollment['registry'], 'configuration': enrollment['exposure']['configuration'],
            'family_id': family['family_id'], 'split': family['role'], 'seed': family['split_seed'],
            'horizon_ns': descriptor['horizon_ns'], 'sample_period_ns': original['sample_period_ns'],
            'background_cps': original['background_cps'], 'factors': descriptor['factors'],
            'qualification': 'Seeded background-count proxy without excess radiation or damage injection; no physical detector calibration'}


def prepare(enrollment, source, output):
    """Bind a new healthy plan before any realization or native acquisition exists."""
    output = Path(output).resolve()
    if output.exists() or refusal(output) or Path(enrollment['native_root']).exists():
        raise ValueError('Healthy telemetry planning requires fresh allowed output before native capture')
    plan = specification(enrollment, absolute_reference(source))
    output.mkdir(parents=True)
    install(output/'plan.json', plan)
    return {'plan': absolute_reference(output/'plan.json'), 'qualification': plan['qualification']}


def inputs(enrollment, *, realized=True):
    """Refuse changed seeds, sources, implementations and incomplete count artifacts."""
    path = checked(enrollment['healthy_telemetry']['plan'])
    plan = load_json(path)
    if plan != specification(enrollment, plan['source_plan']):
        raise ValueError('Healthy telemetry differs from its prospective family or sourced parameters')
    from control_realization import __file__ as sampler
    identity = {'plan': absolute_reference(path), 'implementation_sha256': digest(__file__), 'sampler_sha256': digest(sampler)}
    receipt_path = path.parent/'realization/receipt.json'
    if not realized:
        return plan, identity, receipt_path
    receipt = load_json(receipt_path)
    if receipt['identity'] != identity or receipt['family_id'] != plan['family_id'] or receipt['seed'] != plan['seed']:
        raise ValueError('Healthy count realization changed its family, seed or implementation')
    checked(receipt['counts'])
    if receipt['samples'] != plan['horizon_ns']//plan['sample_period_ns'] or receipt['factors'] != plan['factors']:
        raise ValueError('Healthy realization omitted part of the horizon or enabled an intervention')
    return plan, receipt, receipt_path


def realize(enrollment_path):
    """Generate every background interval in one CUDA batch before the native run starts."""
    enrollment = load_json(enrollment_path)
    plan, identity, receipt_path = inputs(enrollment, realized=False)
    if receipt_path.exists():
        _, receipt, _ = inputs(enrollment)
        print(f'Healthy realization cache hit path={receipt_path} age_s={time.time()-receipt_path.stat().st_mtime}', flush=True)
        return receipt
    if Path(enrollment['native_root']).exists():
        raise ValueError('Healthy telemetry cannot be created retrospectively after native capture')
    started = time.monotonic()
    torch = cuda()
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    budget = float(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
    torch.cuda.set_per_process_memory_fraction(budget*2**20/device.total_memory)
    period = plan['sample_period_ns']
    print(f'Healthy realization start family={plan["family_id"]} seed={plan["seed"]} horizon_ns={plan["horizon_ns"]} period_ns={period} device={device.name} budget_mib={budget}', flush=True)
    ends = torch.arange(period, plan['horizon_ns']+1, period, device='cuda', dtype=torch.int64)
    means = torch.full(ends.shape, plan['background_cps']['value']*period/1e9, device='cuda', dtype=torch.float64)
    counts = torch.poisson(means, generator=generator(plan, 'background'))
    if not bool(torch.isfinite(counts).all()) or not bool((counts >= 0).all()):
        raise ValueError('Healthy sampler returned invalid counts')
    rows = torch.stack((ends, counts, means), dim=1).cpu().tolist()
    output = receipt_path.parent
    output.mkdir(exist_ok=True)
    temporary = output/'counts.tmp'
    with temporary.open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(('integration_end_ns', 'background_count', 'background_mean'))
        writer.writerows(rows)
    temporary.replace(output/'counts.csv')
    receipt = {'schema': 'g2_healthy_realization_v1', 'identity': identity,
               'family_id': plan['family_id'], 'split': plan['split'], 'seed': plan['seed'], 'factors': plan['factors'],
               'counts': absolute_reference(output/'counts.csv'), 'samples': len(rows),
               'sum_counts': int(counts.sum().item()), 'job': os.environ['SLURM_JOB_ID'],
               'device': device.name, 'device_uuid': 'GPU-'+str(device.uuid).removeprefix('GPU-'),
               'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'budget_mib': budget,
               'elapsed_s': time.monotonic()-started, 'scientific_acceptance': False}
    install(receipt_path, receipt)
    inputs(enrollment)
    print(f'Healthy realization complete samples={len(rows)} counts={receipt["sum_counts"]} elapsed_s={receipt["elapsed_s"]} receipt={receipt_path}', flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enrollment', type=Path, required=True)
    realize(parser.parse_args().enrollment)
