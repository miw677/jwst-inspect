"""Supervise the pinned native lifecycle and accept evidence only after process exit."""
import argparse
import json
import math
import os
from pathlib import Path
import site
import subprocess
import sys
import time


def main(config_path, output, worker=False):
    root = Path(__file__).resolve().parents[2]
    pin = json.loads((root/'configs/g2_native_projection_environment.json').read_text())
    site.addsitedir(pin['isaaclab_site_packages'])
    from handoff import digest, install, load_json
    from native_projection_telemetry import sample
    from native_target_binding import inputs, run
    config = load_json(config_path)
    inputs(config)
    if worker or output.exists():
        return run(config_path, output)
    cadence = float(os.environ.get('G2_NATIVE_PROJECTION_SAMPLE_S', '1'))
    if not math.isfinite(cadence) or cadence <= 0:
        raise ValueError('Native telemetry cadence must be finite and positive')
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Native supervision requires Slurm')
    visible = os.environ['CUDA_VISIBLE_DEVICES']
    uuid = subprocess.check_output(['nvidia-smi', '-i', visible, '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    if uuid != config['device_uuid']:
        raise ValueError('Supervisor allocation UUID differs from the sourced plan')
    budget = float(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True))
    command = [sys.executable, '-B', __file__, '--worker', '--config', str(config_path), '--output', str(output)]
    started = time.monotonic()
    telemetry = output.parent/'native_telemetry.jsonl'
    missing, failures, peaks = [], [], []
    previous = None
    print(f'Target binding supervisor start uuid={uuid} grant_mib={budget} telemetry={telemetry}', flush=True)
    with telemetry.open('x') as stream:
        process = subprocess.Popen(command)
        try:
            while process.poll() is None:
                try:
                    row = sample(uuid, process.pid)
                except (FileNotFoundError, PermissionError) as error:
                    missing.append({'phase': 'process_readback_unavailable', 'error': repr(error), 'monotonic_ns': time.monotonic_ns(), 'native_exit_code': process.poll()})
                    print(f'Target binding process reading unavailable pid={process.pid} error={error}', flush=True)
                    if process.poll() is not None:
                        break
                    time.sleep(cadence)
                    continue
                row['cpu_percent'] = None if previous is None else (row['cpu_seconds']-previous['cpu_seconds'])/(row['monotonic_ns']-previous['monotonic_ns'])*1e11
                previous = row
                readings = [line.split(',')[1].strip() for line in row['device_processes'].splitlines() if line.split(',')[0].strip() == str(process.pid)]
                values = [float(value) for value in readings if value.isdigit()]
                row['process_memory_available'] = bool(values)
                if not values:
                    missing.append({'phase': 'process_memory', 'monotonic_ns': row['monotonic_ns'], 'readings': readings})
                peaks.extend(values)
                stream.write(json.dumps(row)+'\n')
                stream.flush()
                time.sleep(cadence)
        except BaseException as error:
            failures.append(repr(error))
            raise
        finally:
            status = process.wait()
            lifecycle = {'native_exit_code': status, 'telemetry_exit_code': int(bool(failures)), 'sampler_failures': failures, 'missing_readings': missing, 'peak_process_mib': max(peaks) if peaks else None, 'budget_mib': budget, 'telemetry_sha256': digest(telemetry), 'uuid': uuid, 'job': os.environ['SLURM_JOB_ID'], 'elapsed_s': time.monotonic()-started}
            install(output.parent/'native_lifecycle.json', lifecycle)
            print(f'Target binding supervisor finished native_exit={status} sampler_failures={len(failures)} memory_unavailable={len(missing)} elapsed_s={lifecycle["elapsed_s"]}', flush=True)
    if status or failures or not peaks or max(peaks) > budget or (output/'failure.json').exists():
        raise RuntimeError(f'Native lifecycle did not pass: {lifecycle}')
    result = load_json(output/'result.json')
    if not result['passed']:
        raise ValueError('Native geometry did not pass')
    telemetry.replace(output/'telemetry.jsonl')
    install(output/'lifecycle.json', lifecycle)
    install(output/'completion.json', {'config_sha256': digest(config_path), 'implementation_sha256': digest(Path(__file__).with_name('native_target_binding.py')), 'native_exit_code': status, 'telemetry_exit_code': 0, 'elapsed_s': time.monotonic()-started, 'artifacts': {path.name: digest(path) for path in output.iterdir() if path.is_file()}})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    main(args.config.resolve(), args.output.resolve(), args.worker)
