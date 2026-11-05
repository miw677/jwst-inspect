"""Scheduled RGB capture trials and evidence; no renderer imports on the host."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml


def write_json(path, value):
    temp = Path(str(path) + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def wait_job(job, log, poll_seconds):
    while True:
        state = subprocess.check_output(['squeue', '-h', '-j', job, '-o', '%T'], text=True).strip()
        print(f'Job {job}: {state or "left queue"}; log_bytes={log.stat().st_size if log.exists() else 0}', flush=True)
        if state and log.exists() and '[Fatal] [omni.rtx] Out of resource descriptors!' in log.read_text():
            incident = {'job_id': job, 'fatal': 'RTX resource-descriptor exhaustion',
                        'action': 'Cancel renderer after explicit fatal error; preserve partial outputs',
                        'log': str(log)}
            if not (log.parent / 'renderer_incident.json').exists():
                write_json(log.parent / 'renderer_incident.json', incident)
                print(f'Renderer fatal error: {incident}', flush=True)
                subprocess.run(['scancel', job], check=True)
        if not state:
            record = subprocess.check_output(['sacct', '-j', job, '-X', '--noheader', '--parsable2',
                                             '--format=JobID,State,ExitCode,Elapsed'], text=True).strip()
            print(record, flush=True)
            if record and any(term in record for term in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL')):
                return record
        time.sleep(poll_seconds)


def run_trial(repo, root, name, options, parameters, *, check_image_quality=True):
    trial = root / name
    trial.mkdir(exist_ok=True)
    completed = trial / 'result.json'
    if completed.exists():
        result = json.loads(completed.read_text())
        if result['options'] != options or result['parameters'] != parameters:
            raise ValueError(f'Cached trial parameters differ: {trial}')
        if result.get('quality_checked', result.get('quality_exit') is not None) != check_image_quality and result.get('run') is not None:
            raise ValueError('Cached trial used a different quality-assessment scope; use a new attempt')
        print(f'Cache hit: {completed}; no rendering repeated', flush=True)
        return result
    request = {'options':options,'parameters':parameters,'check_image_quality':check_image_quality}
    request_path = trial / 'request.json'
    if request_path.exists():
        if json.loads(request_path.read_text()) != request:
            raise ValueError('Existing trial request differs; refusing to reattach or overwrite it')
    elif (trial / 'job.json').exists() or (trial / 'bundle').exists():
        raise ValueError('Cannot reattach without the original request receipt')
    else:
        write_json(request_path, request)
    write_json(trial / 'capture_options.json', options)
    bundle = trial / 'bundle'
    if not bundle.exists():
        command = [sys.executable, str(repo / 'benchmark/src/generation/prepare_group1_shared_run.py'),
                   '--profile', 'd2-smoke', '--frames', str(parameters['frames']),
                   '--resolution', parameters['resolution'], '--seed', str(parameters['seed']),
                   '--sun-intensity-scale', str(parameters['sun_scale']), '--fill-intensity-scale', str(parameters['fill_scale']),
                   '--work-dir', str(bundle), '--output-root', str(trial / 'outputs'),
                   '--capture-experiment', str(trial / 'capture_options.json')]
        if parameters.get('inspector_spec'):
            command += ['--inspector-spec', parameters['inspector_spec']]
        print(f'Prepare {name}: {command}', flush=True)
        subprocess.run(command, check=True)
    sizing = {'workload': 'render', 'frames': parameters['frames'], 'resolution': parameters['resolution'],
              'workers': 1, 'samples_per_pixel': 128, 'gres': 'shard:user:2',
              'source': 'prior_probe:/data/groups/benchmark/runs/rgb_a2_20260920T223604Z/final_summary.json',
              'baseline_elapsed_seconds': 1800.5607500076294, 'baseline_frames': 200,
              'scope': 'Short diagnostic trial, additional warmup is experimental; not a long-run sizing verdict',
              'options': options}
    write_json(trial / 'sizing.json', sizing)
    job_file = trial / 'job.json'
    log = trial / 'render.log'
    if job_file.exists():
        job = json.loads(job_file.read_text())['job_id']
        print(f'Reattaching to recorded job {job}', flush=True)
    else:
        job = subprocess.check_output(['sbatch', '--parsable', '--output', str(log),
                                       str(repo / 'benchmark/sbatch/rgb_capture_trial.sbatch'), str(bundle)], text=True).strip().split(';')[0]
        write_json(job_file, {'job_id': job})
    accounting = wait_job(job, log, parameters['poll_seconds'])
    (trial / 'accounting.txt').write_text(accounting + '\n')
    if '|COMPLETED|0:0|' not in accounting:
        result = {'name': name, 'job_id': job, 'run': None, 'options': options, 'parameters': parameters,
                  'quality_exit': None, 'quality_status': 'not_evaluated_renderer_failed', 'passed': None,
                  'frames': parameters['frames'], 'launch': None, 'accounting': accounting,
                  'completed_checkpoints': len(list((trial / 'outputs').glob('experiments/*/runs/*/dataset/checkpoint_*.json'))),
                  'failure_log': str(log)}
        write_json(completed, result)
        print(f'Trial FAILED before complete quality evaluation: {json.dumps(result)}', flush=True)
        return result
    runs = list((trial / 'outputs').glob('experiments/*/runs/run_*'))
    if len(runs) != 1:
        raise RuntimeError(f'Expected exactly one fresh run: {runs}')
    run = runs[0]
    launch = json.loads((run / 'launch_result.json').read_text())
    if launch['status'] != 'pass':
        raise RuntimeError(f'Launch validation failed: {run}')
    quality_path = trial / 'quality.json'
    quality_exit = None
    report = {'status':'not_run_out_of_scope','frames':[]}
    if check_image_quality:
        quality = subprocess.run([sys.executable, str(bundle / 'source/benchmark/src/validation/check_image_quality.py'),
                                  str(run / 'dataset'), '--frames', str(parameters['frames']), '--output', str(quality_path)])
        if quality.returncode not in (0, 1) or not quality_path.exists():
            raise RuntimeError('Quality checker did not produce a report')
        quality_exit = quality.returncode
        report = json.loads(quality_path.read_text())
    receipts = sorted((run / 'dataset').glob('*_capture_settings.json'))
    if len(receipts) != parameters['frames'] * 2 or not all(json.loads(p.read_text())['settings_retained'] for p in receipts):
        raise RuntimeError('Missing or invalid capture receipts')
    result = {'name': name, 'job_id': job, 'run': str(run), 'options': options, 'parameters': parameters,
              'quality_checked':check_image_quality,'quality_exit': quality_exit, 'quality_status': report['status'],
              'passed': sum(row['status'] == 'pass' for row in report['frames']) if check_image_quality else None,
              'frames': parameters['frames'], 'launch': launch, 'accounting': accounting,
              'quality_sha256': hashlib.sha256(quality_path.read_bytes()).hexdigest() if check_image_quality else None}
    write_json(completed, result)
    print(f'Trial finished: {json.dumps(result)}', flush=True)
    return result


def verify_matched_views(results):
    baseline = Path(results[0]['run']) / 'dataset'
    comparisons = []
    baseline_bundle = Path(results[0]['launch']['source_bundle'])
    baseline_config = yaml.safe_load((baseline_bundle / 'group1_smoke.yaml').read_text())
    baseline_scene = Path(baseline_config['scene']['usd']).read_bytes()
    for result in results[1:]:
        dataset = Path(result['run']) / 'dataset'
        bundle = Path(result['launch']['source_bundle'])
        config = yaml.safe_load((bundle / 'group1_smoke.yaml').read_text())
        if config['randomization'] != baseline_config['randomization'] or config['camera'] != baseline_config['camera']:
            raise RuntimeError(f'Camera/randomization configuration mismatch: {result["name"]}')
        if Path(config['scene']['usd']).read_bytes() != baseline_scene:
            raise RuntimeError(f'Scene overlay mismatch: {result["name"]}')
        for source in sorted(baseline.glob('frame_*.json')):
            left = json.loads(source.read_text())
            right = json.loads((dataset / source.name).read_text())
            # Compare camera records; source paths and timing intentionally differ.
            keys = [key for key in left if 'camera' in key.lower()]
            if not keys:
                raise RuntimeError(f'No camera metadata found in {source}')
            if any(left[key] != right[key] for key in keys):
                raise RuntimeError(f'Camera mismatch: {result["name"]}/{source.name}')
        comparisons.append({'trial': result['name'], 'camera_records_match': True, 'camera_randomization_config_match': True, 'scene_overlay_match': True})
    return comparisons
