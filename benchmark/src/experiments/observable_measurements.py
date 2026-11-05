"""Run source-bound pilot scoring and a separate bounded damage-geometry diagnostic."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import site
import subprocess
import sys
import time


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size}


def checked(ref):
    path = Path(ref['path']).resolve()
    if digest(path) != ref['sha256'] or path.stat().st_size != ref['bytes']:
        raise ValueError(f'Observable measurement source changed: {path}')
    return path


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def paths():
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root/'src'/name) for name in ('experiments', 'temporal', 'validation', 'generation')]
    return root


def sources():
    root = paths()
    names = ('observable_measurements.py', 'observable_cuda_probe.py', 'observable_execution.py', 'observable_native_entry.py', 'radiation_pilot_stage.py', 'radiation_pilot_events.py',
             'radiation_scores.py', 'radiation_runtime.py', 'observability_admission.py', 'detector_protocol_freeze.py',
             'damage_observable_geometry.py', 'flight_acceptance.py')
    files = [root/'src/experiments'/name for name in names]
    files += [root/'notebooks'/name for name in ('g2_observable_measurements.py', 'g2_observable_measurements_requirements.txt', 'g2_observable_native_requirements.txt')]
    files.append(root/'configs/g2_native_projection_environment.json')
    return {str(path): reference(path) for path in files}


def completed(job):
    if not str(job).isdecimal():
        raise ValueError('Sizing job identifier is invalid')
    output = subprocess.check_output(['sacct', '--duplicates', '-j', str(job), '--noheader', '--parsable2', '--format=JobID,State,ExitCode'], text=True)
    rows = [line.split('|')[:3] for line in output.splitlines() if line.strip()]
    rows = [row for row in rows if row[0] == str(job) or row[0].startswith(str(job)+'.')]
    if not any(row[0] == str(job) for row in rows) or any(row[1:] != ['COMPLETED', '0:0'] for row in rows):
        raise ValueError(f'Sizing accounting is not completely successful: {rows}')
    return rows


def probe_check(path, stage):
    """Recompute sizing selection from complete retained measurements and verify its identity."""
    import observable_cuda_probe as probe
    import radiation_runtime
    result = load(path)
    if result.get('schema') != 'g2_observable_cuda_sizing_v1' or not result.get('measurement_qualified') or not result.get('checks') or not all(result['checks'].values()):
        raise ValueError('Observable CUDA sizing did not qualify')
    identity = result['identity']
    _, _, current = probe.binding(identity['protocol_path'], identity['calibration_export'])
    if current != identity or identity['protocol_sha256'] != stage['protocol']['sha256']:
        raise ValueError('Measured sizing uses another scoring implementation or frozen protocol')
    if identity['calibration_receipt_sha256'] not in stage['bindings']['calibration']:
        raise ValueError('Measured sizing uses another healthy calibration family')
    root = Path(path).parent
    radiation_runtime.verify_receipt(root, result['runtime'])
    points = result['points']
    if not points or len({point['batch_rows'] for point in points}) != len(points):
        raise ValueError('Sizing ladder omitted distinct measured points')
    for point in points:
        directory = root/f'batch_{point["batch_rows"]}'
        if load(directory/'point.json') != point or digest(directory/'scores.json') != point['scores_sha256']:
            raise ValueError('Measured sizing point changed after completion')
        if not point['process_memory_available'] or point['rows'] <= 0 or point['elapsed_s'] <= 0 or point['valid_output_rows_s'] != point['rows']/point['elapsed_s']:
            raise ValueError('Sizing point lacks valid throughput or process memory')
    best = max(points, key=lambda point: (point['valid_output_rows_s'], point['batch_rows']))
    if result['selected_batch_rows'] != best['batch_rows'] or len({point['scores_sha256'] for point in points}) != 1:
        raise ValueError('Sizing selected a different operating point or changed score bytes')
    peak = result['peak_process_mib']
    if type(peak) not in (float, int) or not math.isfinite(peak) or peak <= 0:
        raise ValueError('Sizing has no positive finite measured process peak')
    return result, completed(result['job'])


def radiation_cache_binding(cache_root, stage, stage_sha256, measured):
    """Bind reusable score checkpoints without adopting the prior job's acceptance."""
    root = Path(cache_root).resolve()
    protocol = Path(stage['protocol']['path'])
    if digest(protocol) != stage['protocol']['sha256']:
        raise ValueError('Retained radiation cache protocol changed')
    identity = {'stage_sha256': stage_sha256, 'protocol_sha256': stage['protocol']['sha256'],
                'sources': stage['sources'], 'frozen_sources': load(protocol)['freeze']['sources'],
                'torch': measured['allocation']['torch'], 'cuda': measured['allocation']['cuda'],
                'batch_rows': measured['selected_batch_rows']}
    identity_path, threshold_path = root/'identity.json', root/'threshold.json'
    if identity_path.is_symlink() or threshold_path.is_symlink() or load(identity_path) != identity:
        raise ValueError('Retained radiation cache identity differs from the frozen stage or measured runtime')
    threshold = load(threshold_path)
    if threshold.get('schema') != 'g2_radiation_pilot_threshold_v1' or threshold['identity'] != identity or threshold['inputs'] != stage['bindings']['calibration']:
        raise ValueError('Retained radiation threshold belongs to another calibration')
    chunk_root = root/'chunks'
    if chunk_root.is_symlink() or not chunk_root.is_dir():
        raise ValueError('Retained radiation cache lacks its ordinary checkpoint directory')
    chunks = sorted(chunk_root.iterdir())
    if not chunks:
        raise ValueError('Retained radiation cache has no computed score chunks')
    for path in chunks:
        if path.is_symlink() or not path.is_file() or not re.fullmatch('[0-9a-f]{64}\\.json', path.name):
            raise ValueError(f'Retained radiation checkpoint has an unsupported member: {path}')
        chunk = load(path)
        checksum = hashlib.sha256(json.dumps(chunk['rows'], sort_keys=True).encode()).hexdigest()
        if chunk.get('schema') != 'g2_radiation_score_chunk_v1' or chunk['key'] != path.stem or chunk['rows_sha256'] != checksum:
            raise ValueError(f'Retained radiation checkpoint checksum differs: {path}')
    files = {str(path.relative_to(root)): reference(path) for path in (identity_path, threshold_path, *chunks)}
    prior = root/'receipt.json'
    if prior.exists() and load(prior).get('identity') != identity:
        raise ValueError('Retained radiation receipt differs from its checkpoint identity')
    return {'schema': 'g2_observable_radiation_cache_v1', 'root': str(root), 'identity': identity,
            'files': files, 'source_receipt': reference(prior) if prior.exists() else None,
            'cache_bytes': sum(ref['bytes'] for ref in files.values()), 'chunks': len(chunks),
            'qualification': 'Reuse bound score checkpoints only; original job and acceptance receipts remain unchanged'}


def import_radiation_cache(plan, torch, output):
    """Copy only immutable checkpoints and let the unchanged scorer revalidate them."""
    cache = plan.get('radiation_cache')
    if cache is None:
        return None
    if cache['identity']['torch'] != torch.__version__ or cache['identity']['cuda'] != torch.version.cuda or cache['identity']['batch_rows'] != plan['selected_batch_rows']:
        raise ValueError('Retained radiation cache differs from the actual CUDA runtime or selected batch')
    destination = output/'radiation'
    if destination.exists():
        raise ValueError('Radiation cache import requires a fresh stage output')
    print(f'Radiation cache import start source={cache["root"]} identity_sha256={cache["files"]["identity.json"]["sha256"]} files={len(cache["files"])} chunks={cache["chunks"]} bytes={cache["cache_bytes"]}', flush=True)
    copied = {}
    for name, ref in cache['files'].items():
        source = checked(ref)
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Radiation cache member escapes its new stage output')
        target = destination/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name+'.tmp')
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != ref['sha256'] or len(data) != ref['bytes']:
            raise ValueError('Retained radiation checkpoint changed during import')
        with temporary.open('xb') as stream:
            stream.write(data)
        temporary.replace(target)
        copied[name] = reference(target)
    result = {'schema': 'g2_observable_radiation_cache_import_v1', 'source': cache, 'copied': copied,
              'job_id': os.environ['SLURM_JOB_ID'], 'reports_reused': False, 'scorer_revalidation_required': True}
    write(output/'radiation-cache-import.json', result)
    print(f'Radiation cache import complete files={len(copied)} bytes={cache["cache_bytes"]} output={destination} scorer_revalidation_required={True}', flush=True)
    return reference(output/'radiation-cache-import.json')


def prepare(radiation_manifest, geometry_manifest, sizing_receipt, output, radiation_cache=None):
    """Freeze the completed sizing proof, two stage inputs and exact execution sources."""
    root = paths()
    import radiation_pilot_stage
    from run_roots import refusal
    output = Path(output).resolve()
    radiation_manifest, geometry_manifest, sizing_receipt = [Path(path).resolve() for path in (radiation_manifest, geometry_manifest, sizing_receipt)]
    parents = (radiation_manifest.parent, geometry_manifest.parent, sizing_receipt.parent, root)
    if output.exists() or refusal(output) or any(output.is_relative_to(path) or path.is_relative_to(output) for path in parents):
        raise ValueError('Observable preparation must be new and separate from every input')
    stage, _, _ = radiation_pilot_stage.checked_manifest(radiation_manifest)
    measured, accounting = probe_check(sizing_receipt, stage)
    cache_root = radiation_cache or os.environ.get('G2_OBSERVABLE_RADIATION_CACHE', '')
    cache = radiation_cache_binding(cache_root, stage, digest(radiation_manifest), measured) if cache_root else None
    if cache and (output.is_relative_to(Path(cache['root'])) or Path(cache['root']).is_relative_to(output)):
        raise ValueError('Observable preparation overlaps retained radiation checkpoints')
    geometry = load(geometry_manifest)
    if geometry.get('schema') != 'g2_damage_geometry_inputs_v1' or checked(geometry['implementation']) != root/'src/experiments/damage_observable_geometry.py':
        raise ValueError('Damage geometry manifest uses another implementation')
    for ref in geometry['sources'].values():
        checked(ref)
    batch = int(os.environ.get('G2_DAMAGE_GEOMETRY_BATCH_FRAMES', '32'))
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC', '0.10'))
    if batch <= 0 or not math.isfinite(headroom) or not 0 < headroom < 1:
        raise ValueError('Geometry batch and memory headroom must be valid positive settings')
    if measured['peak_process_mib'] > measured['allocation']['budget_mib']*(1-headroom):
        raise ValueError('Measured process peak violates the prospective memory headroom')
    pin_path = root/'configs/g2_native_projection_environment.json'
    pin = load(pin_path)
    if digest(pin['container']) != pin['container_sha256']:
        raise ValueError('Native measurement container differs from the pinned environment')
    native_path = os.environ['G2_OBSERVABLE_NATIVE_PYTHONPATH']
    if not native_path or any(not value or not Path(value).is_absolute() for value in native_path.split(os.pathsep)):
        raise ValueError('Native child package paths must be explicit absolute container paths')
    result = {'schema': 'g2_observable_measurement_plan_v1', 'radiation': reference(radiation_manifest),
              'geometry': reference(geometry_manifest), 'sizing': reference(sizing_receipt), 'source': sources(), 'radiation_cache': cache,
              'sizing_files': {str(path): reference(path) for path in sorted(sizing_receipt.parent.rglob('*')) if path.is_file()},
              'sizing_accounting': accounting, 'selected_batch_rows': measured['selected_batch_rows'],
              'expected_peak_mib': {'value': measured['peak_process_mib'], 'source': 'measured', 'evidence': reference(sizing_receipt), 'scope': 'complete radiation scoring ladder'},
              'headroom_fraction': headroom, 'sample_s': float(os.environ.get('G2_RAD_SAMPLE_S', '1')),
              'geometry_batch': {'value': batch, 'source': 'protocol', 'evidence': 'G2_DAMAGE_GEOMETRY_BATCH_FRAMES default32 bounds simultaneous geometry views; this bounded first diagnostic has no measured speedup or memory claim'},
              'geometry_frames': len(geometry['frames']), 'geometry_bootstrap': True, 'environment_pin': reference(pin_path),
              'container': {'path': pin['container'], 'sha256': pin['container_sha256']}, 'native_python': pin['python'],
              'native_pythonpath': native_path, 'native_library_path': os.environ['G2_OBSERVABLE_NATIVE_LIBRARY_PATH'],
              'native_plugin_path': os.environ['G2_OBSERVABLE_NATIVE_PLUGIN_PATH'],
              'native_torch': measured['allocation']['torch'], 'native_cuda': measured['allocation']['cuda'],
              'device': {'uuid': measured['allocation']['expected_uuid'], 'gres': measured['allocation']['gres']},
              'long_run_admitted': False, 'scientific_acceptance': False, 'scope': 'Complete retained pilot score rows followed by all delivered damage-view geometry; no capture or full mission rerun'}
    if result['sample_s'] != 1:
        raise ValueError('Observable measurement monitoring must retain one-second sampling')
    output.mkdir(parents=True)
    write(output/'manifest.json', result)
    print(f'Observable measurement prepared batch={result["selected_batch_rows"]} geometry_frames={result["geometry_frames"]} measured_peak_mib={measured["peak_process_mib"]} output={output}', flush=True)
    return result


def verify_plan(path, *, accounting=True):
    plan = load(path)
    if plan.get('schema') != 'g2_observable_measurement_plan_v1' or plan['source'] != sources():
        raise ValueError('Observable measurement source differs from its prospective manifest')
    for ref in [plan['radiation'], plan['geometry'], plan['sizing'], plan['environment_pin'], *plan['source'].values(), *plan['sizing_files'].values()]:
        checked(ref)
    import radiation_pilot_stage
    stage, _, _ = radiation_pilot_stage.checked_manifest(checked(plan['radiation']))
    measured, rows = probe_check(checked(plan['sizing']), stage) if accounting else (load(checked(plan['sizing'])), plan['sizing_accounting'])
    if rows != plan['sizing_accounting'] or measured['selected_batch_rows'] != plan['selected_batch_rows'] or measured['peak_process_mib'] != plan['expected_peak_mib']['value']:
        raise ValueError('Measurement sizing or terminal accounting differs')
    cache = plan.get('radiation_cache')
    if cache is not None and radiation_cache_binding(cache['root'], stage, plan['radiation']['sha256'], measured) != cache:
        raise ValueError('Retained radiation cache changed after prospective binding')
    return plan, measured


def native_environment(plan):
    pin = load(checked(plan['environment_pin']))
    effective_path = os.environ.get('PYTHONPATH', '')
    if effective_path.split(os.pathsep)[:len(plan['native_pythonpath'].split(os.pathsep))] != plan['native_pythonpath'].split(os.pathsep):
        raise ValueError('Native child package path differs from the frozen preparation')
    if not os.environ.get('LD_LIBRARY_PATH', '').startswith(plan['native_library_path']+os.pathsep) or os.environ.get('PXR_PLUGINPATH_NAME') != plan['native_plugin_path']:
        raise ValueError('Native USD library or plugin path differs from preparation')
    site.addsitedir(pin['isaaclab_site_packages'])
    import torch
    if torch.__version__ != plan['native_torch'] or torch.version.cuda != plan['native_cuda']:
        raise ValueError(f'Native CUDA package differs from sizing torch={torch.__version__} cuda={torch.version.cuda}')
    requirements = paths()/'notebooks/g2_observable_native_requirements.txt'
    pins = dict(line.split('==') for line in requirements.read_text().splitlines() if line.strip() and not line.startswith('#'))
    packages = {name: importlib.metadata.version(name) for name in pins}
    if packages != pins:
        raise ValueError(f'Native metadata dependencies differ from pins detected={packages} configured={pins}')
    from pxr import Usd
    actual = {'python': platform.python_version(), 'packages': packages, 'torch': torch.__version__, 'cuda': torch.version.cuda,
              'torch_module': reference(torch.__file__), 'usd_module': reference(Usd.__file__), 'usd_version': list(Usd.GetVersion()),
              'native_pythonpath': plan['native_pythonpath'], 'effective_pythonpath': effective_path,
              'environment_basis': 'Pinned container and explicit native package path; CUDA framework matches the completed sizing probe'}
    return actual


def runtime_binding(output, runtime):
    if runtime is None or runtime.final is None:
        return None
    path = runtime.root/'runtime_receipt.json'
    return {'receipt': reference(path), 'status': runtime.final['status'],
            'files': {name: reference(runtime.root/name) for name in runtime.final['files']},
            'process_memory_unavailable_samples': runtime.final['process_memory_unavailable_samples'],
            'sampler_error': runtime.final['sampler_error']}


def run(manifest, output):
    """Run both stages with actual grant checks and retain partial failure evidence."""
    paths()
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    unverified = load(manifest)
    from run_roots import refusal
    if unverified.get('schema') != 'g2_observable_measurement_plan_v1':
        raise ValueError('Unsupported observable measurement manifest')
    inputs = [Path(unverified[key]['path']).parent for key in ('radiation', 'geometry', 'sizing')]
    if unverified.get('radiation_cache'):
        inputs.append(Path(unverified['radiation_cache']['root']))
    if output.exists() or refusal(output) or any(output.is_relative_to(path) or path.is_relative_to(output) for path in [manifest.parent, *inputs]):
        raise ValueError('Measurements require fresh authorized outputs separate from all retained inputs')
    output.mkdir(parents=True)
    runtime, phase, started = None, 'native_environment', time.monotonic()
    try:
        actual_environment = native_environment(unverified)
        import torch
        import radiation_runtime
        import radiation_pilot_stage
        import damage_observable_geometry
        import observable_cuda_probe
        plan, measured = verify_plan(manifest, accounting=False)
        if float(os.environ.get('G2_RAD_SAMPLE_S', '1')) != plan['sample_s']:
            raise ValueError('Observable monitoring cadence changed after preparation')
        write(output/'identity.json', {'manifest': reference(manifest), 'job_id': os.environ.get('SLURM_JOB_ID'), 'environment': actual_environment})
        phase = 'allocation'
        grant = observable_cuda_probe.allocation(torch)
        if grant['expected_uuid'] != plan['device']['uuid'] or grant['gres'] != plan['device']['gres']:
            raise ValueError('Actual observable grant differs from the measured device and GRES')
        expected = plan['expected_peak_mib']['value']
        if expected > grant['budget_mib']*(1-plan['headroom_fraction']):
            raise ValueError(f'Measured process peak does not fit detected_mib={expected} grant_mib={grant["budget_mib"]} headroom={plan["headroom_fraction"]}')
        grant.update(bootstrap=False, expected_peak_mib=expected, sizing_sha256=plan['sizing']['sha256'],
                     measured_scope='radiation score ladder; damage geometry remains a bounded first measurement', geometry_bootstrap=True)
        os.environ['G2_DAMAGE_EXPECTED_GPU_UUID'] = plan['device']['uuid']
        runtime_root = output/'runtime'
        runtime_root.mkdir()
        runtime = radiation_runtime.Runtime(torch, runtime_root, grant)
        with radiation_runtime.termination_guard(), runtime:
            phase = 'radiation'
            runtime.event(phase)
            cache_import = import_radiation_cache(plan, torch, output)
            radiation = radiation_pilot_stage.run(torch, plan['selected_batch_rows'], checked(plan['radiation']), output/'radiation', runtime)
            phase = 'damage_geometry'
            runtime.event(phase)
            geometry = damage_observable_geometry.run(torch, checked(plan['geometry']), output/'geometry', batch_frames=plan['geometry_batch']['value'])
            runtime.event('damage_geometry_complete', geometry['frames'])
            phase = 'source_verification'
            runtime.event(phase)
            if verify_plan(manifest, accounting=False)[0] != plan:
                raise ValueError('Observable measurement manifest changed during execution')
        record = runtime.receipt()
        radiation_runtime.verify_receipt(output, record)
        result = {'schema': 'g2_observable_measurements_v1', 'status': 'completed', 'job_id': os.environ['SLURM_JOB_ID'],
                  'manifest': reference(manifest), 'radiation': reference(output/'radiation/receipt.json'),
                  'geometry': reference(output/'geometry/receipt.json'), 'runtime': record,
                  'radiation_cache_import': cache_import,
                  'elapsed_s': time.monotonic()-started, 'selected_batch_rows': plan['selected_batch_rows'],
                  'geometry_batch_frames': plan['geometry_batch']['value'], 'geometry_bootstrap': True,
                  'all_pilot_windows_scored': radiation['all_declared_pilot_windows_scored'],
                  'all_delivered_damage_views_measured': geometry['frames'] == plan['geometry_frames'],
                  'radiation_operational_observability_measured': radiation['radiation_operational_observability_measured'],
                  'rendered_damage_observability_measured': False, 'full_trajectory_acceptance': False, 'scientific_acceptance': False}
        write(output/'receipt.json', result)
        print(f'Observable measurements complete radiation_rows={radiation["evaluation_decisions"]} damage_views={geometry["frames"]} elapsed_s={result["elapsed_s"]} output={output}', flush=True)
        return result
    except BaseException as error:
        failure = {'schema': 'g2_observable_measurements_v1', 'status': 'failed', 'job_id': os.environ.get('SLURM_JOB_ID'),
                   'manifest': reference(manifest), 'phase': phase, 'type': type(error).__name__, 'error': str(error),
                   'runtime': runtime_binding(output, runtime), 'elapsed_s': time.monotonic()-started,
                   'partial_stage_receipts': {name: reference(output/name/'receipt.json') for name in ('radiation', 'geometry') if (output/name/'receipt.json').exists()},
                   'scientific_acceptance': False, 'preserve_partial_evidence': True}
        write(output/'failure.json', failure)
        print(f'Observable measurements failed phase={phase} type={type(error).__name__} error={error} partial_evidence={output}', flush=True)
        raise


def verify_result(output):
    """Verify retained stage and runtime bytes without recomputing CUDA measurements."""
    paths()
    import radiation_runtime
    output = Path(output).resolve()
    result = load(output/'receipt.json')
    if result.get('schema') != 'g2_observable_measurements_v1' or result.get('status') != 'completed' or (output/'failure.json').exists():
        raise ValueError('Observable measurements have no complete error-free receipt')
    plan, _ = verify_plan(checked(result['manifest']))
    radiation_runtime.verify_receipt(output, result['runtime'])
    radiation, geometry = load(checked(result['radiation'])), load(checked(result['geometry']))
    if bool(result.get('radiation_cache_import')) != bool(plan.get('radiation_cache')):
        raise ValueError('Radiation cache import evidence differs from the prepared execution path')
    if result.get('radiation_cache_import'):
        imported = load(checked(result['radiation_cache_import']))
        if imported['source'] != plan.get('radiation_cache') or imported['job_id'] != result['job_id'] or imported['reports_reused'] is not False:
            raise ValueError('Radiation cache import differs from the bound checkpoints or actual job')
        if set(imported['copied']) != set(imported['source']['files']):
            raise ValueError('Radiation cache import omitted bound checkpoints')
        for name, ref in imported['copied'].items():
            target = checked(ref)
            if target != output/'radiation'/name or ref['sha256'] != imported['source']['files'][name]['sha256']:
                raise ValueError('Reused radiation checkpoint changed after score validation')
    if radiation['job_id'] != result['job_id'] or geometry['job_id'] != result['job_id']:
        raise ValueError('Measurement stages do not belong to the recorded job')
    if radiation['identity']['stage_sha256'] != plan['radiation']['sha256'] or geometry['inputs']['sha256'] != plan['geometry']['sha256']:
        raise ValueError('Measurement stage input binding differs')
    if radiation['identity']['batch_rows'] != plan['selected_batch_rows'] or geometry['batch_frames'] != plan['geometry_batch']['value']:
        raise ValueError('Requested measurement batch size was not consumed')
    for name, checksum in radiation['files'].items():
        if digest(output/'radiation'/name) != checksum:
            raise ValueError('Radiation measurement artifact changed')
    checked(geometry['measurements'])
    if not result['all_pilot_windows_scored'] or not result['all_delivered_damage_views_measured']:
        raise ValueError('Observable measurements omitted declared pilot inputs')
    return result, radiation, geometry


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('prepare')
    command.add_argument('--radiation', required=True, type=Path)
    command.add_argument('--geometry', required=True, type=Path)
    command.add_argument('--sizing', required=True, type=Path)
    command.add_argument('--output', required=True, type=Path)
    command.add_argument('--radiation-cache', type=Path)
    command = commands.add_parser('run')
    command.add_argument('--manifest', required=True, type=Path)
    command.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.radiation, args.geometry, args.sizing, args.output, args.radiation_cache)
    else:
        run(args.manifest, args.output)
