"""Host-side launcher for the prepared shared bundle; validates before reporting success."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml


def main():
    config_path = Path(sys.argv[1]).resolve()
    bundle = config_path.parent
    cfg = yaml.safe_load(config_path.read_text())
    factory = Path(cfg['project']['root']).resolve()
    sys.path.insert(0, str(factory))
    from factory.config import ExperimentConfig
    from factory.experiment import ExperimentManager
    checksums = json.loads((bundle / 'source_hashes.json').read_text())
    for relative, expected in checksums.items():
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Source snapshot changed: {relative}')
    if cfg.get('output', {}).get('mode', 'dev') != 'dev':
        raise ValueError('This nominal review launcher is dev-only; publication requires separate acceptance')
    runtime = cfg.get('runtime', {})
    image = Path(runtime.get('container_image', '/data/shared/containers/isaac-sim-6.0.1.sqsh'))
    if not image.is_absolute() or not image.is_file():
        raise ValueError(f'Isaac Sim container is unavailable: {image}')
    image_stat = image.stat()
    if ('container_image_size_bytes' in runtime and image_stat.st_size != runtime['container_image_size_bytes']) or (
        'container_image_mtime_ns' in runtime and image_stat.st_mtime_ns != runtime['container_image_mtime_ns']
    ):
        raise ValueError(f'Isaac Sim container changed after preparation: {image}')
    manager = ExperimentManager(ExperimentConfig(config_path))
    identity = manager.build_identity()
    experiment = manager.output_root / 'experiments' / identity
    runs = experiment / 'runs'
    before = set(runs.glob('run_*'))
    cache = Path('/data/shared/ov-cache/kit-6.0') / os.environ['USER']
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Remove inherited Conda activation, but preserve scheduler GPU bindings.
    for key in list(env):
        if key.startswith('CONDA') or key in {'PYTHONHOME', 'PYTHONPATH'}:
            env.pop(key, None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONHASHSEED'] = '0'
    started = time.time()
    command = ['srun', '--container-image=' + str(image),
        '--no-container-entrypoint', '--container-writable',
        f'--container-mounts=/data:/data,{cache}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin',
        '--container-workdir=' + str(factory), '/isaac-sim/python.sh',
        str(factory / 'scripts/generate_dataset.py'), str(config_path),
        '--/renderer/multiGpu/enabled=false']
    print('Launching shared source snapshot; GPU assignment is provided by Slurm.', flush=True)
    rendered = subprocess.run(command, env=env)
    created = set(runs.glob('run_*')) - before
    if len(created) != 1:
        raise RuntimeError(f'Expected one new run, found {len(created)}; renderer exit={rendered.returncode}')
    run = created.pop()
    if cfg.get('ingestion_check', {}).get('enabled'):
        report_path = run / 'ingestion_validation.json'
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        if rendered.returncode != 0 or report.get('status') != 'pass':
            raise RuntimeError(f'Live ingestion gate failed or report missing: {report_path}')
        if cfg['ingestion_check'].get('only'):
            print(f'Live ingestion validation passed (no frames rendered): {report_path}', flush=True)
            return
    contract = '/data/shared/assets/jwst_inspect_scene_v1_1/semantic_labels_v1.json'
    resolution = cfg['camera']['resolution']
    validation_command = [sys.executable, str(bundle / 'source/validate_group1_sample.py'),
        str(run / 'dataset'), '--contract', contract, '--frames', str(cfg['dataset']['frames']),
        '--width', str(resolution['width']), '--height', str(resolution['height'])]
    if cfg.get('experiment_name', '').startswith('g2_04_2_'):
        validation_command += ['--min-height', '1080']
    validation = subprocess.run(validation_command)
    result = {'job_id': os.environ.get('SLURM_JOB_ID'), 'renderer_exit': rendered.returncode,
        'validator_exit': validation.returncode, 'elapsed_seconds': time.time() - started,
        'container_image': str(image),
        'input_config': str(config_path), 'source_bundle': str(bundle),
        'status': 'pass' if rendered.returncode == 0 and validation.returncode == 0 else 'fail',
        'scope': 'Nominal artifact checks, not full milestone acceptance'}
    (run / 'launch_result.json').write_text(json.dumps(result, indent=2))
    if result['status'] != 'pass':
        raise RuntimeError(f'Incomplete or invalid run: {run}')
    print(f'Nominal artifact validation passed: {run}', flush=True)


if __name__ == '__main__':
    main()
