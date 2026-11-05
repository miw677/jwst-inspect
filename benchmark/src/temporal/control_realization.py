"""Generate immutable independent proxy counts and a source-defined visual damage patch."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import time

from handoff import canonical, digest, install, load_json
from independent_controls import checked, read_plan
from sensor_operating_profile import absolute_reference


def cuda():
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Control generation requires one scheduled CUDA device')
    return torch


def generator(plan, effect):
    torch = cuda()
    seed = int.from_bytes(hashlib.sha256(canonical([plan['seed'], effect])).digest()[:8], 'little') >> 1
    return torch.Generator(device='cuda').manual_seed(seed)


def radiation(plan):
    """Sample background and excess independently of damage on a complete acquisition lattice."""
    torch = cuda()
    period = plan['sample_period_ns']
    ends = torch.arange(period, plan['horizon_ns']+1, period, device='cuda', dtype=torch.int64)
    overlap = (torch.minimum(ends, torch.full_like(ends, plan['onset_ns']+plan['duration_ns']))-torch.maximum(ends-period, torch.full_like(ends, plan['onset_ns']))).clamp_min(0)
    mean = torch.full(ends.shape, plan['background_cps']['value']*period/1e9, device='cuda', dtype=torch.float64)
    excess_mean = overlap.to(torch.float64)*plan['excess_cps']['value']/1e9
    background = torch.poisson(mean, generator=generator(plan, 'background'))
    excess = torch.poisson(excess_mean, generator=generator(plan, 'excess'))
    return torch.stack((ends.to(torch.float64), background, background+excess, mean, excess_mean), dim=1)


def face_geometry(prim, cache):
    """Reduce complete USD polygon geometry on CUDA using fan triangulation."""
    from pxr import UsdGeom
    import numpy as np
    torch = cuda()
    mesh = UsdGeom.Mesh(prim)
    # Bridge USD storage without per-element Python conversion; geometry arithmetic stays on CUDA.
    points = torch.tensor(np.asarray(mesh.GetPointsAttr().Get()), dtype=torch.float64, device='cuda')
    counts = torch.tensor(np.asarray(mesh.GetFaceVertexCountsAttr().Get()), dtype=torch.int64, device='cuda')
    indices = torch.tensor(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), dtype=torch.int64, device='cuda')
    if not len(counts) or bool((counts < 3).any()) or int(counts.sum()) != len(indices):
        raise ValueError('Damage source has invalid polygon topology')
    matrix = torch.tensor(list(cache.GetLocalToWorldTransform(prim)), dtype=torch.float64, device='cuda')
    world = torch.cat((points, torch.ones((len(points), 1), device='cuda', dtype=torch.float64)), dim=1) @ matrix
    corners = world[indices, :3]
    faces = torch.arange(len(counts), device='cuda')
    owners = torch.repeat_interleave(faces, counts)
    centroids = torch.zeros((len(counts), 3), device='cuda', dtype=torch.float64).index_add_(0, owners, corners)/counts[:, None]
    starts = counts.cumsum(0)-counts
    local = torch.arange(len(indices), device='cuda')-torch.repeat_interleave(starts, counts)
    middle = (local > 0) & (local < counts[owners]-1)
    positions = torch.arange(len(indices), device='cuda')[middle]
    triangle_faces = owners[middle]
    first = corners[starts[triangle_faces]]
    area = torch.linalg.vector_norm(torch.linalg.cross(corners[positions]-first, corners[positions+1]-first), dim=1)/2
    areas = torch.zeros(len(counts), device='cuda', dtype=torch.float64).index_add_(0, triangle_faces, area)
    if not bool(torch.isfinite(areas).all()) or bool((areas <= 0).any()):
        raise ValueError('Damage source contains nonfinite or degenerate faces')
    return centroids, areas


def damage(plan):
    """Choose a seeded patch from the published family and severity without changing topology."""
    from pxr import Usd, UsdGeom
    torch = cuda()
    spec = plan['damage']
    stage = Usd.Stage.Open(str(checked(plan['sources']['scene'])))
    cache = UsdGeom.XformCache()
    rng = generator(plan, 'damage:'+spec['family']+':'+spec['severity'])
    low, high = spec['band']['min_size_m'], spec['band']['max_size_m']
    target = low+(high-low)*torch.rand((), generator=rng, device='cuda', dtype=torch.float64).item()
    minimum = int(os.environ.get('G2_CONTROL_MIN_PATCH_FACES', str(spec['definition']['injection']['min_faces_in_patch'])))
    attempts = int(os.environ.get('G2_CONTROL_PATCH_ATTEMPTS', str(spec['definition']['injection']['max_attempts'])))
    if minimum < spec['definition']['injection']['min_faces_in_patch'] or attempts <= 0:
        raise ValueError('Patch parameters must preserve the published minimum and positive search count')
    candidates = []
    print(f'Control surface search class={spec["definition"]["semantic_class"]} target_size_m={target} minimum_faces={minimum}', flush=True)
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        attribute = prim.GetAttribute('semantics:labels:class')
        if not attribute or spec['definition']['semantic_class'] not in (attribute.Get() or []):
            continue
        centres, areas = face_geometry(prim, cache)
        if areas.sum().item() >= target**2:
            existing = list(UsdGeom.Mesh(prim).GetHoleIndicesAttr().Get() or [])
            candidates.append((str(prim.GetPath()), centres, areas, existing))
        print(f'Control surface read prim={prim.GetPath()} faces={len(areas)} candidates={len(candidates)}', flush=True)
    if not candidates:
        raise ValueError('Published scene has no eligible damage-class surface')
    for attempt in range(attempts):
        path, centres, areas, existing = candidates[torch.randint(len(candidates), (), device='cuda', generator=rng).item()]
        centre = torch.randint(len(areas), (), device='cuda', generator=rng).item()
        distances = torch.linalg.vector_norm(centres-centres[centre], dim=1)
        if existing:
            distances[torch.tensor(existing, device='cuda')] = float('inf')
        order = torch.argsort(distances, stable=True)
        sums = areas[order].cumsum(0)
        valid = (sums >= low**2) & (sums < high**2) & (torch.arange(1, len(sums)+1, device='cuda') >= minimum) & torch.isfinite(distances[order])
        choices = valid.nonzero().flatten()
        if not len(choices):
            continue
        count = choices[torch.argmin((sums[choices]-target**2).abs())].item()+1
        holes = torch.sort(order[:count]).values
        return {'schema': 'g2_control_damage_v1', 'source_scene': plan['sources']['scene'], 'registry': plan['sources']['registry'],
                'source_default_prim': str(stage.GetDefaultPrim().GetPath()), 'face_count': len(areas),
                'family': spec['family'], 'severity': spec['severity'], 'prim': path,
                'original_hole_indices': existing, 'hole_face_indices': holes.tolist(),
                'removed_area_m2': areas[holes].sum().item(), 'characteristic_size_m': areas[holes].sum().sqrt().item(),
                'centroid_world_m': centres[holes].mean(dim=0).tolist(), 'onset_ns': 0, 'observable_ns': None,
                'minimum_faces': minimum, 'max_attempts': attempts, 'selected_attempt': attempt,
                'qualification': 'Pre-existing visual face-hole intervention; surface observability and collision effects are unverified'}
    raise ValueError('No seeded patch fits the published severity band; retain this finding without enlarging the defect')


def realize(plan_path):
    """Require all counterfactual enrollments before generating their shared latent realization."""
    plan_path = Path(plan_path).resolve()
    plan = read_plan(plan_path)
    output = plan_path.parent/'realization'
    from independent_controls import binding
    families, splits = set(), set()
    for case in plan['cases']:
        enrollment = load_json(plan_path.parent/case/'enrollment/enrollment.json')
        if enrollment.get('controls') != binding(plan_path, case):
            raise ValueError('All controls must be enrolled before realization and native capture')
        if Path(enrollment['native_root']).exists() and not (output/'receipt.json').exists():
            raise ValueError('Cannot create a realization after native capture starts')
        families.add(enrollment['family_id'])
        from split_registry import resolve
        registry = load_json(checked(enrollment['registry']))
        splits.add(resolve(registry, enrollment['family_id'], purpose='development')['role'])
    if len(families) != 1 or len(splits) != 1:
        raise ValueError('Factorial counterparts must share one admitted causal family and split')
    identity = {'plan': absolute_reference(plan_path), 'implementation_sha256': digest(__file__),
                'patch_parameters': {name: os.environ.get(name, str(plan['damage']['definition']['injection'][key]))
                    for name, key in (('G2_CONTROL_MIN_PATCH_FACES', 'min_faces_in_patch'), ('G2_CONTROL_PATCH_ATTEMPTS', 'max_attempts'))}}
    if (output/'receipt.json').exists():
        receipt = load_json(output/'receipt.json')
        if receipt['identity'] != identity:
            raise ValueError('Realization cache identity changed')
        for ref in receipt['files'].values():
            checked(ref)
        print(f'Control realization cache hit path={output} age_s={time.time()-(output/"receipt.json").stat().st_mtime}', flush=True)
        return receipt
    output.mkdir(exist_ok=True)
    install(output/'identity.json', identity)
    print(f'Control realization start source={plan["sources"]["scene"]["path"]} split={next(iter(splits))} output={output}', flush=True)
    if not (output/'damage.json').exists():
        install(output/'damage.json', damage(plan))
        install(output/'damage-complete.json', absolute_reference(output/'damage.json'))
    else:
        checked(load_json(output/'damage-complete.json'))
        print(f'Control damage cache hit path={output/"damage.json"}', flush=True)
    samples = output/'radiation.csv'
    if not samples.exists():
        values = radiation(plan).cpu().tolist()
        temporary = samples.with_suffix('.tmp')
        with temporary.open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(('integration_end_ns', 'background_count', 'elevated_count', 'background_mean', 'excess_mean'))
            writer.writerows(values)
        temporary.replace(samples)
        install(output/'radiation-complete.json', absolute_reference(samples))
    else:
        checked(load_json(output/'radiation-complete.json'))
        print(f'Control radiation cache hit path={samples}', flush=True)
    receipt = {'identity': identity, 'files': {name: absolute_reference(output/name) for name in ('damage.json', 'radiation.csv')},
               'family_id': next(iter(families)), 'split': next(iter(splits)), 'scientific_acceptance': False}
    install(output/'receipt.json', receipt)
    print(f'Control realization complete path={output} family={receipt["family_id"]} qualified={False}', flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    realize(args.plan)
