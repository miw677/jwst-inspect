"""Prepare a bounded native run of the measured operating point in a new checkout."""
import argparse
import csv
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from full_flight_launch import digest, load, refusal, write


def check(attempt):
    """Recheck complete queued inputs and private runtime guards before native startup."""
    attempt = Path(attempt).resolve()
    identity, spec = load(attempt/'probe-identity.json'), load(attempt/'submission.json')
    repo = Path(__file__).resolve().parents[3]
    if identity['repo'] != str(repo) or spec['environment']['G2_OPERATING_REPO'] != str(repo):
        raise ValueError('Runtime verification belongs to another checkout')
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if actual != identity['commit'] or actual != spec['commit']:
        raise ValueError('Runtime verification checkout changed after preparation')
    if (attempt/'run/native').exists():
        raise ValueError('Runtime verification requires a fresh native attempt')
    for name, checksum in identity['files'].items():
        if digest(name) != checksum:
            raise ValueError(f'Runtime verification input changed: {name}')
    sys.path.insert(0, str(repo/'benchmark/src/temporal'))
    from full_runtime_localization import verify
    verify(load(attempt/'configuration/runtime-localization.json'), spec['environment'])
    plan = load(attempt/'storage-plan.json')
    free = shutil.disk_usage(attempt).free
    result = {'available_bytes': free, 'required_bytes': plan['required_bytes'],
              'passed': free >= plan['required_bytes'], 'reservation': False,
              'job': os.environ.get('SLURM_JOB_ID'), 'private_runtime_admitted': True}
    print(f'Runtime verification launch check attempt={attempt} storage={result}', flush=True)
    if not result['passed']:
        raise ValueError('Runtime verification requires its measured storage headroom')
    if os.environ.get('SLURM_JOB_ID'):
        write(attempt/'storage-check.json', result)
    return result


def prepare(prior, output_parent=None):
    """Retain the complete measured prefix and regenerate only enrollment and launch metadata."""
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo/'benchmark/src/temporal'))
    from bind_native_monitoring import measured
    from full_monitoring_binding import verify as verify_monitoring
    from full_runtime_localization import prepare as localize, validate as validate_runtime, active_paths
    from native_temporal import enroll
    from pilot_assets import current_assets
    from separate_arm_capture import runtime_bindings
    prior = Path(prior).resolve()
    parent = prior.parent if output_parent is None else Path(output_parent).resolve()
    if refusal(parent):
        raise ValueError('Runtime verification parent is outside the allowed run roots')
    full = Path(os.environ['G2_RUNTIME_LOCALIZATION_FULL_ATTEMPT']).resolve()
    spec, identity = load(prior/'submission.json'), load(prior/'probe-identity.json')
    size, full_size = load(prior/'configuration/sizing.json'), load(full/'configuration/sizing.json')
    monitoring = load(full/'configuration/monitoring-binding.json')
    closure = load(monitoring['closure']['path'])
    roots = [row['attempt'] for row in closure['normal']]
    verified = verify_monitoring(monitoring['closure']['path'], roots, prior)
    if verified['policy'] != monitoring['policy'] or verified['selected'] != str(prior):
        raise ValueError('Runtime verification differs from the full-run selected operating point')
    frozen = measured(prior, size, spec['environment'])
    if not frozen or frozen['nvml_policy'] != verified['policy']:
        raise ValueError('Runtime verification monitoring policy differs from completed proof')
    if Path(sys.executable).resolve() != Path(spec['environment']['G2_OPERATING_NOTEBOOK_PYTHON']).resolve():
        raise ValueError('Run preparation with the measured pinned notebook interpreter')
    for name, checksum in identity['files'].items():
        if Path(name).resolve() != prior/'evidence.ipynb' and digest(name) != checksum:
            raise ValueError(f'Selected operating point input changed: {name}')
    current_sources = {str(path.relative_to(repo)): digest(path) for path in (repo/'benchmark/src/temporal').glob('*.py')}
    if current_sources != size['source_tree']:
        raise ValueError('Native source differs from the measured operating point')
    bound_runtime = runtime_bindings(repo, spec['environment']['G2_OPERATING_REPO'])
    try:
        validate_runtime(repo, {**spec['environment'], 'G2_OPERATING_REPO': str(repo)})
    except ValueError as error:
        if 'is not in the subpath of' not in str(error):
            raise
        refused = {'type': type(error).__name__, 'message': str(error), 'refused': True,
                   'environment': spec['environment'], 'target_repository': str(repo)}
    else:
        raise ValueError('Original cross-checkout runtime unexpectedly passed its private-path guard')
    localized = localize(repo, spec['environment'], identity['files'])
    bound_runtime.update(localized['files'])
    selected = load(prior/'run/arm-measurement/receipt.json')
    if not selected['qualified'] or selected['decisions'] != size['probe_steps']['value']:
        raise ValueError('Selected normal measurement did not qualify its complete prefix')
    peak_evidence = Path(full_size['expected_peak_vram_mib']['evidence'])
    full_identity = load(full/'launch-identity.json')
    if full_identity['files'].get(str(full/'configuration/sizing.json')) != digest(full/'configuration/sizing.json'):
        raise ValueError('Full sizing source changed after preparation')
    measurement = load(full_size['measurement']['path'])
    if (digest(full_size['measurement']['path']) != full_size['measurement']['sha256']
            or full_identity['files'].get(full_size['measurement']['path']) != full_size['measurement']['sha256']):
        raise ValueError('Full measurement source changed after preparation')
    if measurement['ladder']['path'] != str(peak_evidence) or measurement['ladder']['sha256'] != digest(peak_evidence):
        raise ValueError('Qualified ladder memory evidence changed after preparation')
    ladder = load(peak_evidence)
    peak = max(point['peak_mib'] for point in ladder['points'])
    if not ladder['eligible'] or ladder['selected'] != str(prior) or peak != full_size['expected_peak_vram_mib']['value']:
        raise ValueError('Bounded verification requires the retained qualifying memory ladder')
    for key in ('gres', 'device_uuid', 'slice_budget_mib', 'cpus', 'ram_gib'):
        if size[key] != full_size[key]:
            raise ValueError(f'Operating point allocation differs from the full preparation: {key}')
    job = (prior/'job_id.txt').read_text().strip()
    if not job.isdecimal():
        raise ValueError('Selected measurement job identifier is invalid')
    accounting = subprocess.check_output(['sacct', '-j', job, '--parsable2', '--format=JobID,State,ExitCode,ElapsedRaw'], text=True)
    rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
    root_rows = [row for row in rows if row['JobID'] == job]
    if len(root_rows) != 1 or not {job, job+'.batch', job+'.0'} <= {row['JobID'] for row in rows} or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in rows):
        raise ValueError('Selected normal measurement did not complete successfully')
    expected = float(root_rows[0]['ElapsedRaw'])
    headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM', '0.50'))
    storage_headroom = float(os.environ.get('G2_FULL_STORAGE_HEADROOM', '0.50'))
    threshold = float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S', '1800'))
    if not 0 < expected < threshold or any(not math.isfinite(value) or value <= 0 for value in (headroom, storage_headroom, threshold)):
        raise ValueError('Runtime verification needs a bounded measured duration and positive headroom')
    assets = current_assets('/data/shared/assets', ['jwst_inspect_scene'])
    asset = assets['assets']['jwst_inspect_scene']
    if not asset['admitted'] or Path(asset['root']) != Path(spec['environment']['G2_OPERATING_SCENE']).resolve():
        raise ValueError('Published scene changed after the selected native measurement')
    root = Path(tempfile.mkdtemp(prefix='runtime_probe_', dir=parent))
    config = root/'configuration'
    config.mkdir()
    enrollment = load(prior/'enrollment/enrollment.json')
    enroll(enrollment['identity']['profile']['path'], enrollment['identity']['protocol']['path'], root/'run/native',
           root/'enrollment', repo/'benchmark/configs/split_registry.json', controls=enrollment['controls'])
    write(config/'runtime-localization.json', localized)
    write(config/'original-runtime-refusal.json', refused)
    write(config/'runtime-bindings.json', bound_runtime)
    write(config/'monitoring-binding.json', verified)
    write(config/'publication.json', assets)
    phase = {'schema': 'g2_runtime_localization_budget_v1', 'accounting': accounting, 'prior': str(prior),
             'expected_wall_s': expected, 'scheduler_headroom': headroom, 'prefix_decisions': selected['decisions'],
             'parallelism': 'One causal arm and one resident native owner; measured task threads and CUDA image work remain unchanged.'}
    write(root/'phase-budget.json', phase)
    sizes = {str(path.relative_to(prior)): path.stat().st_size for path in prior.rglob('*') if path.is_file()}
    write(root/'storage-plan.json', {'schema': 'g2_runtime_localization_storage_v1', 'required_bytes': math.ceil(sum(sizes.values())*(1+storage_headroom)),
                                    'headroom_fraction': storage_headroom, 'prior': str(prior), 'measured_files': sizes, 'reservation': False})
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    size.update(code_sha=commit, qualification=False, purpose='Bounded native verification of measured private runtime localization; no full-trajectory acceptance',
                expected_probe_s={'value': expected, 'source': 'measured', 'evidence': str(root/'phase-budget.json')},
                expected_peak_vram_mib={'value': peak, 'source': 'measured', 'evidence': str(peak_evidence)},
                runtime_localization={'path': str(config/'runtime-localization.json'), 'sha256': digest(config/'runtime-localization.json')})
    size.pop('measurement', None)
    size.update(frozen)
    size['separate_arm']['evidence'] = str(root/'enrollment/enrollment.json')
    write(config/'sizing.json', size)
    write(config/'watch-measurement.json', {'native_elapsed_s': selected['elapsed_s'], 'estimated_native_wall_s': expected})
    write(config/'watch-sizing.json', {'measurement': {'path': str(config/'watch-measurement.json'), 'sha256': digest(config/'watch-measurement.json')}})
    plan = load(prior/'configuration/plan.json')
    plan.update(job='Bounded measured-runtime localization verification', ladder=[],
                per_worker_vram_mib={'value': peak, 'source': str(peak_evidence)},
                expected_wall_s={'value': expected, 'source': str(root/'phase-budget.json')},
                single_worker_profile={'unit_wall_s': {'value': expected, 'source': str(root/'phase-budget.json')},
                                       'gpu_util_pct': {'value': selected['activity']['sm_median'], 'source': str(prior/'run/arm-measurement/receipt.json')}},
                bottleneck_evidence=str(root/'phase-budget.json'))
    write(config/'plan.json', plan)
    size['plan'] = {'path': str(config/'plan.json'), 'sha256': digest(config/'plan.json')}
    write(config/'sizing.json', size)
    comment = subprocess.check_output(['jwst-gpu-plan', 'comment', str(config/'plan.json')], text=True).strip()
    shutil.copy2(prior/'evidence.py', root/'evidence.py')
    shutil.copy2(prior/'monitoring-candidate.json', root/'monitoring-candidate.json')
    subprocess.run(['jwst-nb', 'check', str(root/'evidence.py')], check=True)
    subprocess.run(['jwst-nb', 'build', str(root/'evidence.py')], check=True)
    env = {key: value.replace(str(prior), str(root)) for key, value in spec['environment'].items()}
    env.update(localized['environment'])
    env.update(frozen['nvml_sampler_environment'])
    env['G2_OPERATING_HARNESS'] = spec['environment']['G2_OPERATING_HARNESS']
    python = env['G2_OPERATING_NOTEBOOK_PYTHON']
    batch = root/'runtime-guard.sbatch'
    command = [python, '-B', str(Path(__file__).resolve()), 'check', '--attempt', str(root)]
    batch.write_text('#!/bin/bash\nset -euo pipefail\n'+shlex.join(command)+'\nexec bash '+shlex.quote(str(repo/'benchmark/sbatch/operating_profile.sbatch'))+'\n')
    minutes = math.ceil(expected*(1+headroom)/60)
    command = ['sbatch', '--parsable', '--no-requeue', '--partition=batch', '--ntasks=1', '--time='+str(minutes),
               '--gres='+size['gres'], '--cpus-per-task='+str(size['cpus']['value']), '--mem='+str(size['ram_gib']['value'])+'G',
               '--job-name=g2-runtime-proof', '--output='+str(root/'notebook.log'), '--comment='+comment, str(batch)]
    write(root/'submission.json', {'command': command, 'environment': env, 'commit': commit, 'case': spec['case'],
                                   'expected_wall_s': expected, 'scheduler_limit_minutes': minutes, 'bootstrap_only': True,
                                   'source_tree': current_sources, 'runtime_localization_verification': True,
                                   'prior_measurement': str(prior), 'full_preparation': str(full), 'submitted': False})
    paths = [Path(name) for name in identity['files']]+[Path(name) for name in bound_runtime]
    paths += [repo/name for name in current_sources]+list((repo/'benchmark/src/experiments').glob('*.py'))
    paths += list(config.glob('*.json'))+list((root/'enrollment').glob('*.json'))
    paths += [root/name for name in ('evidence.py', 'evidence.ipynb', 'monitoring-candidate.json', 'phase-budget.json', 'storage-plan.json', 'runtime-guard.sbatch', 'submission.json')]
    paths += [prior/'probe-identity.json', prior/'run/arm-measurement/receipt.json', full/'configuration/sizing.json', Path(full_size['measurement']['path']), peak_evidence,
              repo/'benchmark/sbatch/operating_profile.sbatch']
    paths = active_paths(paths, localized)
    write(root/'probe-identity.json', {'files': {str(path): digest(path) for path in paths}, 'repo': str(repo), 'commit': commit,
                                      **frozen, 'flatness_fraction': verified['flatness_fraction']})
    check(root)
    print(f'Runtime verification prepared attempt={root} decisions={selected["decisions"]} threads={selected["threads"]} expected_s={expected} scheduler_minutes={minutes} submitted={False}', flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    preparation = commands.add_parser('prepare')
    preparation.add_argument('--prior', type=Path, required=True)
    preparation.add_argument('--parent', type=Path)
    verification = commands.add_parser('check')
    verification.add_argument('--attempt', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.prior, args.parent)
    else:
        check(args.attempt)
