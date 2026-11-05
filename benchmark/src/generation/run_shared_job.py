"""Host-side launcher for the prepared shared bundle; validates before reporting success."""
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import yaml

# EX_TEMPFAIL: the shard sbatch requeues on this code and resumes into the same run.
WEDGE_EXIT = 75


def run_renderer(command, env, fatal_patterns=None, stall_seconds=None, log=sys.stdout):
    """Stream renderer output and kill it on a fatal line or on silence.

    A descriptor-exhausted renderer prints one fatal line and then never exits, so the
    Slurm job stays RUNNING with nothing to show. Returns (returncode, reason); reason is
    None when the renderer exited on its own.
    """
    if fatal_patterns is None:
        fatal_patterns = os.environ.get('FACTORY_FATAL_PATTERNS', 'Out of resource descriptors').split('|')
    fatal_patterns = [p for p in fatal_patterns if p]
    if stall_seconds is None:
        stall_seconds = float(os.environ.get('FACTORY_STALL_SECONDS', '240'))
    proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors='replace', start_new_session=True)
    lines = queue.Queue()

    def pump():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    reason = None
    while True:
        try:
            line = lines.get(timeout=stall_seconds)
        except queue.Empty:
            reason = f'no renderer output for {stall_seconds:.0f}s'
            break
        if line is None:
            break
        log.write(line)
        log.flush()
        hit = next((p for p in fatal_patterns if p in line), None)
        if hit:
            reason = f'fatal renderer line: {hit!r}'
            break
    if reason:
        print(f'Wedge detected ({reason}); terminating renderer', flush=True)
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    else:
        proc.wait()
    return proc.returncode, reason


def quarantine_wedge_temps(run, frame_ids=None):
    """Move the in-flight capture temporaries a wedge leaves in dataset/ out of the way.

    Kit writes ``*_LdrColor.png`` while a frame is being captured; the frame has no
    checkpoint, so the resume re-renders it, but the nominal validator would flag the
    leftover as an extra artifact. Returns the moved paths.
    """
    strays = sorted((run / 'dataset').glob('*_LdrColor.png'))
    if frame_ids is not None:
        owned = set(frame_ids)
        pattern = re.compile(r'^rgb_(?:rt|pt)_([0-9]{4,})1_LdrColor[.]png$')
        strays = [path for path in strays
                  if (match := pattern.fullmatch(path.name)) and int(match.group(1)) in owned]
    if strays:
        keep = run / '_stray_wedge_artifacts'
        keep.mkdir(exist_ok=True)
        strays = [s.rename(keep / s.name) for s in strays]
    return strays


def main():
    config_path = Path(sys.argv[1]).resolve()
    bundle = config_path.parent
    cfg = yaml.safe_load(config_path.read_text())
    factory = Path(cfg['project']['root']).resolve()
    sys.path.insert(0, str(factory))
    from split_registry import check_binding, export_run
    check_binding(cfg)
    from factory.config import ExperimentConfig
    from factory.experiment import ExperimentManager
    from factory.shards import acquire_launch_lock, frame_range
    shard = (os.environ.get('FACTORY_FRAME_START'), os.environ.get('FACTORY_FRAME_STOP'))
    start, stop = frame_range(int(cfg['dataset']['frames']))
    lock = acquire_launch_lock(bundle, int(cfg['dataset']['frames']))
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
    resume_id = os.environ.get('FACTORY_RESUME_RUN_ID')
    named_id = os.environ.get('FACTORY_RUN_ID')
    if resume_id and named_id and resume_id != named_id:
        raise ValueError('FACTORY_RUN_ID and FACTORY_RESUME_RUN_ID name different runs')
    if resume_id:
        from factory.checkpoints import verify_resume
        import re
        if not re.fullmatch(r'run_[A-Za-z0-9_]+', resume_id):
            raise ValueError('Invalid resume run ID')
        verify_resume(runs / resume_id, identity, manager.config_checksum, manager.scene_checksum, cfg)
    cache = Path(os.environ.get('FACTORY_OV_CACHE') or Path('/data/shared/ov-cache/kit-6.0') / os.environ['USER'])
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Remove inherited Conda activation, but preserve scheduler GPU bindings.
    for key in list(env):
        if key.startswith('CONDA') or key in {'PYTHONHOME', 'PYTHONPATH'}:
            env.pop(key, None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONHASHSEED'] = '0'
    started = time.time()
    # By default a job step claims the whole allocation, so two renderers launched into
    # one job run one after the other instead of together. Passing --overlap and a share
    # of the resources per step is what actually buys parallelism; without it, extra
    # workers cost wall clock and gain nothing.
    srun_extra = os.environ.get('FACTORY_SRUN_EXTRA', '').split()
    command = ['srun'] + srun_extra + ['--container-image=' + str(image),
        '--no-container-entrypoint', '--container-writable',
        f'--container-mounts=/data:/data,{cache}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin',
        '--container-workdir=' + str(factory), '/isaac-sim/python.sh',
        str(factory / 'generate_dataset.py'), str(config_path),
        '--/renderer/multiGpu/enabled=false']
    print('Launching shared source snapshot; GPU assignment is provided by Slurm.', flush=True)
    renderer_exit, wedge = run_renderer(command, env)
    created = set(runs.glob('run_*')) - before
    if resume_id or named_id:
        run = runs / (resume_id or named_id)
        if not run.is_dir():
            raise RuntimeError(f'Named or resumed run directory is missing: {run}')
    elif len(created) == 1:
        run = created.pop()
    elif wedge:
        print(f'Renderer wedged before creating a run ({wedge}); exiting {WEDGE_EXIT} for a fresh attempt', flush=True)
        sys.exit(WEDGE_EXIT)
    else:
        raise RuntimeError(f'Expected one new run, found {len(created)}; renderer exit={renderer_exit}')
    if wedge:
        # Verified frames stay in place; the next attempt resumes into this run directory.
        (bundle / 'resume_run_id').write_text(run.name + '\n')
        moved = quarantine_wedge_temps(run, range(start, stop) if shard != (None, None) else None)
        if moved:
            print(f'Moved {len(moved)} in-flight capture temp(s) to {moved[0].parent}', flush=True)
        print(f'Renderer wedged ({wedge}); resume with FACTORY_RESUME_RUN_ID={run.name}; exiting {WEDGE_EXIT}', flush=True)
        sys.exit(WEDGE_EXIT)
    if cfg.get('ingestion_check', {}).get('enabled'):
        report_path = run / 'ingestion_validation.json'
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        if renderer_exit != 0 or report.get('status') != 'pass':
            raise RuntimeError(f'Live ingestion gate failed or report missing: {report_path}')
        if cfg['ingestion_check'].get('only'):
            print(f'Live ingestion validation passed (no frames rendered): {report_path}', flush=True)
            return
    if shard != (None, None):
        # A shard holds only its frame range and runs no validators (finalize_run.py does,
        # over the whole run). Kit's python wrapper can exit 0 after an uncaught exception,
        # so success is decided by the range's verified checkpoints, not the exit code.
        from factory.checkpoints import complete_frame
        missing = [f for f in range(start, stop) if not complete_frame(run / 'dataset', f)]
        shard_result = {'job_id': os.environ.get('SLURM_JOB_ID'), 'frame_start': start, 'frame_stop': stop,
            'renderer_exit': renderer_exit, 'frames_verified': stop - start - len(missing), 'frames_missing': missing[:50],
            'elapsed_seconds': time.time() - started, 'container_image': str(image),
            'input_config': str(config_path), 'source_bundle': str(bundle), 'run_id': run.name,
            'status': 'rendered' if renderer_exit == 0 and not missing else 'incomplete',
            'scope': 'Frame range of a sharded run; validation is finalize_run.py'}
        (run / f'shard_result_{start:04d}-{stop:04d}.json').write_text(json.dumps(shard_result, indent=2))
        if shard_result['status'] != 'rendered':
            raise RuntimeError(f'Shard {start}..{stop}: renderer exit {renderer_exit}, {len(missing)} frame(s) without a verified checkpoint: {run}')
        print(f'Shard {start}..{stop} rendered and verified into {run}; run finalize_run.py after every shard', flush=True)
        return
    contract = cfg['dataset_contract']['semantic_contract']
    resolution = cfg['camera']['resolution']
    validation_command = [sys.executable, str(factory.parent / 'validation/validate_group1_sample.py'),
        str(run / 'dataset'), '--contract', contract, '--frames', str(cfg['dataset']['frames']),
        '--width', str(resolution['width']), '--height', str(resolution['height'])]
    if cfg.get('experiment_controller') or cfg.get('experiment_name', '').startswith('g2_04_2_'):
        validation_command += ['--min-height', '1080']
    validation = subprocess.run(validation_command)
    schema_check = subprocess.run([sys.executable,
        str(factory.parent / 'validation/validate_schema_v2.py'),
        str(run / 'dataset'), '--config', str(config_path)])
    result = {'job_id': os.environ.get('SLURM_JOB_ID'), 'renderer_exit': renderer_exit,
        'validator_exit': validation.returncode, 'schema_validator_exit': schema_check.returncode, 'elapsed_seconds': time.time() - started,
        'container_image': str(image),
        'input_config': str(config_path), 'source_bundle': str(bundle),
        'status': 'pass' if renderer_exit == 0 and validation.returncode == 0 and schema_check.returncode == 0 else 'fail',
        'scope': 'Nominal artifacts and synthetic schema v2; GPU replay and full sensor contract acceptance pending'}
    (run / 'launch_result.json').write_text(json.dumps(result, indent=2))
    if cfg.get('split_binding') and renderer_exit == 0 and schema_check.returncode == 0:
        try:
            receipt = export_run(cfg, run)
        except Exception as error:
            result['status'] = 'fail'
            result['split_lineage_error'] = str(error)
            (run / 'launch_result.json').write_text(json.dumps(result, indent=2))
            raise
        print(f'B3 lineage export passed: {receipt}; nominal launch status={result["status"]}', flush=True)
    if result['status'] != 'pass':
        raise RuntimeError(f'Incomplete or invalid run: {run}')
    print(f'Nominal artifact validation passed: {run}', flush=True)


if __name__ == '__main__':
    main()
