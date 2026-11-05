"""Prepare current-source factorial measurements from explicit bootstrap evidence."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from full_flight_launch import control_evidence, digest, load, matching_case, refusal, write
from native_cpu_probe import ALLOCATION
from bind_native_monitoring import binding as monitoring_binding


GUARD_PROOF = '''
# %% [markdown]
# ## 1.8 Current Inference Guard
# #### 1.8.1 Actual Requests
# Verify the guard census against every actual model call in the newly captured prefix. Keep native throughput measurement separate from scientific event-window acceptance.

# %%
# Require the current inference boundary on all retained model calls.
from validate_native_guard import run as audit_guard
GUARD = audit_guard(NATIVE, HARNESS, OUTPUT/'guard-audit')
install(OUTPUT/'current-probe.json', {'schema':'g2_current_factorial_probe_v1', 'job_id':os.environ['SLURM_JOB_ID'], 'guard_passed':GUARD['passed'], 'model_calls':GUARD['model_calls'], 'source':SIZING['source_tree'], 'native_sha256':digest(NATIVE/'result.json'), 'temporal_sha256':digest(OUTPUT/'temporal/receipt.json'), 'controls_sha256':digest(OUTPUT/'controls-audit/summary.json'), 'event_window_accepted':False})
print(f'Current factorial probe guard_passed={GUARD["passed"]} model_calls={GUARD["model_calls"]} receipt={OUTPUT/"current-probe.json"}', flush=True)
'''

ACTIVITY_PROOF = '''
# %% [markdown]
# ## 1.9 Native Process Activity
# #### 1.9.1 Callback Coverage
# Retain unavailable process readings explicitly. A completed probe does not waive activity qualification for a long run.

# %%
# Audit actual native PID queries across both independently initialized arms.
sys.path.insert(0, str(ROOT/'benchmark/src/experiments'))
from factorial_activity_admission import qualify
ACTIVITY = qualify(OUTPUT.parent, OUTPUT/'factorial-activity.json')
print(f'Factorial activity qualified={ACTIVITY["qualified"]} median={ACTIVITY["sm_median"]} memory_unavailable={ACTIVITY["unavailable_memory_samples"]}', flush=True)
'''


def prepare(report_path, recent, *, activity=False):
    """Keep scientific inputs fixed while measuring the refreshed native implementation."""
    repo = Path(__file__).resolve().parents[3]
    report_path, recent = Path(report_path).resolve(), Path(recent).resolve()
    report = load(report_path)
    for ref in report['evidence'].values():
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Bootstrap evidence changed')
    prior = Path(report['evidence']['enrollment/enrollment.json']['path']).parent.parent
    cohort = prior.parent.parent
    matching_case(cohort, report['case'], prior, prior)
    control_evidence(prior, load(prior/'enrollment/enrollment.json')['controls'])
    old = load(prior/'submission.json')
    measured_elapsed = []
    for attempt in (prior, recent):
        job = (attempt/'job_id.txt').read_text().strip()
        if not job.isdecimal():
            raise ValueError('Bootstrap job identifier must be numeric')
        accounting = subprocess.check_output(['sacct', '-j', job, '--parsable2', '--format=JobID,State%40,ExitCode,ElapsedRaw'], text=True)
        rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
        exact = [row for row in rows if row['JobID'] == job]
        if len(exact) != 1 or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in rows):
            raise ValueError('Bootstrap measurement must complete successfully')
        measured_elapsed.append(float(exact[0]['ElapsedRaw']))
    python = old['environment']['G2_OPERATING_NOTEBOOK_PYTHON']
    if Path(sys.executable).resolve() != Path(python).resolve():
        os.execv(python, [python, '-B', str(Path(__file__).resolve()), '--report', str(report_path), '--recent', str(recent)]+(['--activity'] if activity else []))
    sys.path.insert(0, str(repo/'benchmark/src/temporal'))
    from independent_controls import binding, read_plan
    from native_temporal import enroll
    from prepare_live_delivery import prepare as prepare_harness
    from pilot_assets import current_assets
    from group3_capture import audit_source
    native = load(prior/'run/native/result.json')
    recent_native = load(recent/'run/native/result.json')
    recent_size = load(recent/'configuration/sizing.json')
    recent_review = load(recent/'run/verification.json')
    if not recent_review['passed'] or recent_review['guard_receipt_sha256'] != digest(recent/'run/guard-audit/receipt.json'):
        raise ValueError('Recent guarded measurement must have a verified receipt')
    steps = int(os.environ.get('GPU_PREFLIGHT_PROBE_ITEMS', '20'))
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC', '0.10'))
    wall_headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM', '0.50'))
    if not 0 < steps <= min(arm['mission']['episode_length_steps'] for arm in native['arms'].values()) or not 0 < headroom < 1 or not math.isfinite(wall_headroom) or wall_headroom <= 0:
        raise ValueError('Invalid bounded prefix or headroom')
    size = load(old['environment']['G2_OPERATING_SIZING'])
    require_onset = os.environ.get('G2_CONTROL_REQUIRE_ONSET', '0')
    if require_onset not in ('0', '1'):
        raise ValueError('Native onset requirement must be zero or one')
    threads = int(os.environ.get('G2_NATIVE_TASK_THREADS', '1'))
    if activity:
        size['cpus'] = recent_size['cpus']
        if not 0 < threads <= size['cpus']['value']:
            raise ValueError('Factorial task threads exceed the sourced CPU grant')
        monitoring = monitoring_binding(old['environment'])
    environment = load(repo/'benchmark/configs/g2_native_projection_environment.json')
    if old['environment']['G2_OPERATING_CONTAINER'] != environment['container']:
        raise ValueError('Pinned native container changed')
    if size['device_uuid'] != recent_size['device_uuid'] or size['slice_budget_mib'] != recent_size['slice_budget_mib']:
        raise ValueError('Bootstrap device or shard budgets differ')
    expected = max(report['expected_total_s']*steps/report['probe_steps'], measured_elapsed[0]*steps/native['probe_steps'], measured_elapsed[1]*steps/recent_native['probe_steps'])
    peak = max(report['peak_process_vram_mib'], recent_size['expected_peak_vram_mib']['value'])
    shards = math.ceil(peak/(1-headroom)/size['slice_budget_mib'])
    if shards > int(os.environ.get('GPU_SHARD_MAX_PER_JOB', '6')) or expected >= float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S', '1800')):
        raise ValueError('Bootstrap is not a bounded measurement within the member grant')
    root_reason = refusal(prior.parent)
    if root_reason:
        raise ValueError(root_reason)
    root = Path(tempfile.mkdtemp(prefix='current_probe_', dir=prior.parent))
    config = root/'configuration'
    config.mkdir()
    publication = current_assets('/data/shared/assets', ['jwst_inspect_scene'])
    scene = publication['assets']['jwst_inspect_scene']
    if not scene['admitted'] or Path(scene['root']) != Path(old['environment']['G2_OPERATING_SCENE']).resolve():
        raise ValueError('Current scene changed; re-enroll the scientific inputs before capture')
    write(config/'publication.json', publication)
    runtime = repo/'benchmark/.native-runtime'/Path(old['environment']['G2_OPERATING_RUNTIME']).name
    factory = repo/'benchmark/.native-runtime'/Path(old['environment']['G2_OPERATING_FACTORY']).name
    runtime_audit = audit_source(runtime)
    if digest(factory/'factory/replicator.py') != runtime_audit['source']['factory_sha256']:
        raise ValueError('Private renderer source differs from the pinned runtime')
    write(config/'runtime-audit.json', runtime_audit)
    harness = repo/'benchmark/.native-runtime'/root.name
    prepare_harness(harness, controls=True, factorial_activity=activity)
    control = read_plan(cohort/'plan.json')
    enroll(control['sources']['profile']['path'], control['sources']['protocol']['path'], root/'run/native', root/'enrollment', repo/'benchmark/configs/split_registry.json', controls=binding(cohort/'plan.json', report['case']))
    source = {'benchmark/src/temporal/'+p.name: digest(p) for p in (repo/'benchmark/src/temporal').glob('*.py')}
    evidence = str(report_path)+'; case prefix plus recent guarded native record '+str(recent)
    size.update(code_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
                purpose='Fresh same-case current-source measurement; historical values are bootstrap estimates only', qualification=False,
                source_tree=source, native_harness={'path': str(harness/'harness.json'), 'sha256': digest(harness/'harness.json')},
                gres=size['gres'].rsplit(':', 1)[0]+':'+str(shards),
                probe_steps={'value': steps, 'source': 'protocol', 'evidence': 'GPU_PREFLIGHT_PROBE_ITEMS default 20; bounded measurement preserving original full mission settings'},
                expected_probe_s={'value': expected, 'source': 'derived', 'evidence': evidence},
                expected_peak_vram_mib={'value': peak, 'source': 'prior_probe:'+str(prior), 'evidence': evidence},
                schema_cache_entries={'value': 0, 'source': 'protocol', 'evidence': 'Cache-disabled native measurement'})
    size.pop('measurement', None)
    if activity:
        size['task_threads'] = {'value': threads, 'source': 'protocol', 'evidence': 'G2_NATIVE_TASK_THREADS default 1; measured native readback required'}
        size.update(monitoring)
    write(config/'sizing.json', size)
    write(config/'watch-measurement.json', {'native_elapsed_s': native['elapsed_s'], 'estimated_native_wall_s': expected})
    write(config/'watch-sizing.json', {'measurement': {'path': str(config/'watch-measurement.json'), 'sha256': digest(config/'watch-measurement.json')}})
    plan = load(prior/'configuration/plan.json')
    plan.update(job='Current-source bounded factorial measurement', gres_shards=shards, workers=1, independent_units=len(native['arms']), ladder=[],
                per_worker_vram_mib={'value': peak, 'source': evidence}, expected_wall_s={'value': expected, 'source': evidence},
                single_worker_profile={'unit_wall_s': {'value': expected/len(native['arms']), 'source': evidence}, 'gpu_util_pct': {'value': report['shared_device_util_median'], 'source': str(report_path)+'; historical shared-device activity including co-tenants'}})
    write(config/'plan.json', plan)
    comment = subprocess.check_output(['jwst-gpu-plan', 'comment', str(config/'plan.json')], text=True).strip()
    notebook = (repo/'benchmark/notebooks/g2_operating_profile_evidence.py').read_text()
    marker = '# %% [markdown]\n# ## 1.2 Native Execution'
    if notebook.count(marker) != 1:
        raise ValueError('Operating notebook allocation boundary changed')
    notebook = notebook.replace(marker, ALLOCATION+'\n'+marker)
    notebook = notebook.replace('# - [1.7 Compute & Qualification](#17-compute--qualification)', '# - [1.7 Compute & Qualification](#17-compute--qualification)\n# - [1.8 Current Inference Guard](#18-current-inference-guard)')
    if activity:
        notebook = notebook.replace('# - [1.8 Current Inference Guard](#18-current-inference-guard)', '# - [1.8 Current Inference Guard](#18-current-inference-guard)\n# - [1.9 Native Process Activity](#19-native-process-activity)')
    (root/'evidence.py').write_text(notebook+GUARD_PROOF+(ACTIVITY_PROOF if activity else ''))
    subprocess.run(['jwst-nb', 'check', str(root/'evidence.py')], check=True)
    subprocess.run(['jwst-nb', 'build', str(root/'evidence.py')], check=True)
    env = {key: value.replace(str(prior), str(root)) for key, value in old['environment'].items()}
    env.update(G2_OPERATING_REPO=str(repo), G2_OPERATING_HARNESS=str(harness), G2_OPERATING_RUNTIME=str(runtime), G2_OPERATING_FACTORY=str(factory), G2_OPERATING_SIZING=str(config/'sizing.json'), G2_SCHEMA_CACHE_ENTRIES='0', G2_CONTROL_REQUIRE_ONSET=require_onset)
    if activity:
        env.update(G2_NATIVE_TASK_THREADS=str(threads), G2_NATIVE_RENDER_PACING='default')
        env.update(monitoring['nvml_sampler_environment'])
    command = ['sbatch', '--parsable', '--no-requeue', '--partition=batch', '--ntasks=1', '--time='+str(math.ceil(expected*(1+wall_headroom)/60)),
               '--gres='+size['gres'], '--cpus-per-task='+str(size['cpus']['value']), '--mem='+str(size['ram_gib']['value'])+'G',
               '--job-name=g2-current-'+report['case'], '--output='+str(root/'notebook.log'), '--comment='+comment, str(repo/'benchmark/sbatch/operating_profile.sbatch')]
    write(root/'submission.json', {'command': command, 'environment': env, 'commit': size['code_sha'], 'case': report['case'], 'expected_wall_s': expected, 'bootstrap_only': True, 'source_tree': source})
    paths = [root/'submission.json', root/'evidence.py', root/'evidence.ipynb', Path(__file__), Path(__file__).with_name('bind_native_monitoring.py'), repo/'benchmark/sbatch/operating_profile.sbatch', report_path]
    paths += list(config.glob('*.json'))+list((root/'enrollment').glob('*.json'))+[repo/name for name in source]
    for directory in (harness, runtime, factory):
        paths += [p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    identity = {'files': {str(p): digest(p) for p in paths}, 'repo': str(repo), 'commit': size['code_sha']}
    if activity:
        identity.update(nvml_policy=monitoring['nvml_policy'], nvml_sampler_environment=monitoring['nvml_sampler_environment'])
    write(root/'probe-identity.json', identity)
    print(f'Current probe prepared case={report["case"]} attempt={root} shards={shards} prefix_steps={steps} bootstrap_expected_s={expected} submitted=False', flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--activity', action='store_true')
    for key in ('report', 'recent'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.report, args.recent, activity=args.activity)
