"""Exercise numerical rejection paths on copies of actual renderer outputs."""
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from g2_03_fixture_gate import atomic_json, validate, FixtureRejected


def run(source, output):
    """Retain each corrupted input and the real validator's rejection receipt."""
    import cupy as cp
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / 'manifest.json').read_text())
    identity = {'manifest': hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest(), 'code': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('g2_03_corruption_gate.py', 'g2_03_fixture_gate.py', 'g2_03_noise.py')}, 'knobs': {name: value for name, value in os.environ.items() if name.startswith('G2_03_') and name not in ('G2_03_OUTPUT', 'G2_03_AUDIT', 'G2_03_FIXTURES')}}
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    completed = output / 'report.json'
    if completed.exists():
        cached = json.loads(completed.read_text())
        if cached.get('cache_key') != cache_key:
            raise ValueError('Corruption evidence identity changed; select a new output root')
        print(f'cache hit corruption key={cache_key} path={completed}', flush=True)
        return cached
    rows = []
    cases = ('depth', 'mask', 'box', 'transform', 'calibration', 'exposure', 'missing', 'checksum')
    for case in cases:
        target = output / case
        target.mkdir(exist_ok=True)
        for entry in manifest['files']:
            path = target / entry['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + '.copying')
            shutil.copyfile(source / entry['path'], temporary)
            temporary.replace(path)
        if case in ('depth', 'mask'):
            name = 'plane/distance_to_camera.npy' if case == 'depth' else 'plane/mask.npy'
            path = target / name
            array = cp.asarray(np.load(path, allow_pickle=False))
            array = array * 2 if case == 'depth' else cp.zeros_like(array)
            with path.with_suffix('.tmp').open('wb') as handle:
                np.save(handle, cp.asnumpy(array), allow_pickle=False)
            path.with_suffix('.tmp').replace(path)
        elif case in ('box', 'transform', 'calibration'):
            name = 'plane/bounding_box_2d_tight.json' if case == 'box' else 'translated/camera_params.json'
            path = target / name
            value = json.loads(path.read_text())
            if case == 'box':
                value['data'][0][1] = 0
            elif case == 'transform':
                value['cameraViewTransform'][12] = 0
            else:
                value['cameraFocalLength'] *= 2
            atomic_json(path, value)
        elif case == 'exposure':
            path = target / 'exposure_high/rgb.png'
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes((source / 'exposure_low/rgb.png').read_bytes())
            temporary.replace(path)
        elif case == 'missing':
            (target / 'plane/rgb.png').unlink()
        else:
            atomic_json(target / 'plane/receipt.json', {'deliberate_corruption': True})
        # Reseal numerical mutations so the numerical check must reject them independently.
        sealed = json.loads(json.dumps(manifest))
        if case not in ('missing', 'checksum'):
            for entry in sealed['files']:
                path = target / entry['path']
                entry.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        atomic_json(target / 'manifest.json', sealed)
        try:
            report = validate(target)
        except FixtureRejected as exc:
            report = {'status': 'fail', 'failures': [f'{type(exc).__name__}: {exc}']}
        atomic_json(target / 'report.json', report)
        rows.append({'case': case, 'rejected': report['status'] == 'fail', 'failures': report['failures']})
        print(f'corruption case={case} rejected={rows[-1]["rejected"]} report={target / "report.json"}', flush=True)
    from g2_03_noise import preset, measure, validate as validate_noise
    clean = cp.asarray(np.load(source / 'plane/distance_to_camera.npy', allow_pickle=False))
    config = preset()
    observed, valid, eligible = measure(clean, cp.isfinite(clean) & (clean > 0), config)
    biased = cp.where(valid, observed + config['sigma_m'], observed)
    noise_report = validate_noise(clean, biased, valid, eligible, config)
    atomic_json(output / 'noise_bias.json', noise_report)
    rows.append({'case': 'noise_bias', 'rejected': noise_report['status'] == 'fail', 'failures': [name for name, passed in noise_report['checks'].items() if not passed]})
    try:
        validate_noise(clean, cp.where(valid, observed, 0), valid, eligible, config)
        rejected = False
    except ValueError:
        rejected = True
    rows.append({'case': 'noise_missing_as_zero', 'rejected': rejected, 'failures': ['Invalid returns must remain unavailable'] if rejected else []})
    report = {'status': 'pass' if all(row['rejected'] for row in rows) else 'fail', 'cases': rows, 'job_id': os.environ['SLURM_JOB_ID'], 'source': str(source), 'cache_key': cache_key, 'identity': identity}
    atomic_json(output / 'report.json', report)
    return report
