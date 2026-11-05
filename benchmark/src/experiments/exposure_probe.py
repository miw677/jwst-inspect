"""Prepare a bounded native exposure measurement from verified bootstrap evidence."""
import argparse
import csv
import math
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import digest, install, load_json
from native_exposure import prepare as enroll
from prepare_group3_factory import prepare as export_factory
from prepare_live_delivery import prepare as export_harness
from prepare_target_binding import prepare as prepare_target
from run_roots import refusal
from bind_native_monitoring import binding as monitoring_binding


def prepare(prior, campaign, record, parent, *, healthy=False, stage_timing=False, scene_edit_proof=False, timeline=False, validation_mode=None, png_completion=None, task_threads=None, render_pacing=None):
    """Retain full fidelity while using prior costs only to bootstrap the changed path."""
    prior, campaign, record, parent = (Path(p).resolve() for p in (prior, campaign, record, parent))
    repo = Path(__file__).resolve().parents[3]
    if scene_edit_proof and not stage_timing:
        raise ValueError('Scene edit proof requires the native timing adapter')
    if timeline and not (healthy and stage_timing):
        raise ValueError('Native timeline requires the healthy timing path')
    validation_mode = os.environ.get('G2_STATIC_SCENE_VALIDATION', 'changes') if validation_mode is None else validation_mode
    png_completion = os.environ.get('G2_NATIVE_PNG_COMPLETION', 'updates') if png_completion is None else png_completion
    task_threads = int(os.environ.get('G2_NATIVE_TASK_THREADS', '0')) if task_threads is None else task_threads
    render_pacing = os.environ.get('G2_NATIVE_RENDER_PACING', 'default') if render_pacing is None else render_pacing
    if render_pacing not in ('default', 'unlimited') or (render_pacing != 'default' and not stage_timing):
        raise ValueError('Render pacing experiment requires the timed native harness')
    if task_threads < 0 or (task_threads and not stage_timing):
        raise ValueError('Task-pool tuning requires the timed native harness')
    if png_completion not in ('updates', 'drain', 'pair_drain') or (png_completion != 'updates' and not (healthy and stage_timing)):
        raise ValueError('PNG completion experiment requires the healthy timing path and a supported mode')
    if validation_mode not in ('changes', 'full'):
        raise ValueError('Static scene validation requires changes or full mode')
    if refusal(parent):
        raise ValueError(refusal(parent))
    old = load_json(prior/'submission.json')
    monitoring = monitoring_binding(old['environment']) if stage_timing else None
    job = (prior/'job_id.txt').read_text().strip()
    accounting = subprocess.check_output(['sacct', '-j', job, '--parsable2', '--format=JobID,State,ExitCode,ElapsedRaw'], text=True)
    rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
    exact = [row for row in rows if row['JobID'] == job]
    if len(exact) != 1 or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in rows):
        raise ValueError('Exposure bootstrap requires successful scheduler accounting')
    verified = load_json(prior/'run/verification.json')
    if not verified['passed'] or verified['guard_receipt_sha256'] != digest(prior/'run/guard-audit/receipt.json'):
        raise ValueError('Exposure bootstrap lacks a verified native guard')
    size = load_json(prior/'configuration/sizing.json')
    if task_threads > size['cpus']['value']:
        raise ValueError('Native task threads exceed the measured CPU grant')
    native = load_json(prior/'run/native/result.json')
    samples = [json.loads(line) for line in (prior/'run/native/gpu_samples.jsonl').read_text().splitlines()]
    peaks = [float(line.split(',')[1]) for row in samples for line in row['device_processes'].splitlines()
             if line.split(',')[0].strip() == str(row['parent_pid']) and line.split(',')[1].strip().isdigit()]
    if not peaks:
        raise ValueError('Bootstrap has no attributable native process memory readings')
    activity_root = prior/'run/native/process-activity'
    activity_binding = None
    if activity_root.exists():
        activity = load_json(activity_root/'receipt.json')
        activity_path = activity_root/'samples.jsonl'
        if not activity['completed'] or activity['job'] != job or activity['uuid'] != size['device_uuid'] or digest(activity_path) != activity['samples_sha256']:
            raise ValueError('Bootstrap process activity is incomplete or changed')
        activity_rows = [json.loads(line) for line in activity_path.read_text().splitlines()]
        if len(activity_rows) != activity['samples'] or any(row['parent_pid'] != activity['parent_pid'] or row['uuid'] != activity['uuid'] for row in activity_rows):
            raise ValueError('Bootstrap process activity identity changed')
        peaks.extend(row['fb_mib'] for row in activity_rows if row['fb_mib'] is not None)
        activity_binding = {'path': str(activity_root/'receipt.json'), 'sha256': digest(activity_root/'receipt.json')}
    peak = max(peaks)
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC', '0.10'))
    wall_headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM', '0.50'))
    steps = int(os.environ.get('GPU_PREFLIGHT_PROBE_ITEMS', '20'))
    if not 0 < headroom < 1 or not math.isfinite(wall_headroom) or wall_headroom <= 0 or not 0 < steps <= min(arm['mission']['episode_length_steps'] for arm in native['arms'].values()):
        raise ValueError('Invalid native prefix or resource headroom')
    scale = max(1, steps/native['probe_steps'])
    expected = max(float(exact[0]['ElapsedRaw']), size['expected_probe_s']['value'])*scale
    shards = math.ceil(peak/(1-headroom)/size['slice_budget_mib'])
    if shards > int(os.environ.get('GPU_SHARD_MAX_PER_JOB', '6')) or expected >= float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S', '1800')):
        raise ValueError('Exposure bootstrap exceeds the bounded measurement or member grant')
    pin = load_json(repo/'benchmark/configs/g2_native_projection_environment.json')
    if old['environment']['G2_OPERATING_CONTAINER'] != pin['container']:
        raise ValueError('Bootstrap uses a different native container')
    root = Path(tempfile.mkdtemp(prefix='g2_native_exposure_', dir=parent))
    config = root/'configuration'
    config.mkdir()
    install(config/'bootstrap.json', {'prior': str(prior), 'accounting': rows, 'samples_sha256': digest(prior/'run/native/gpu_samples.jsonl'),
            'process_activity': activity_binding, 'peak_process_vram_mib': peak, 'expected_s': expected, 'prefix_scale': scale, 'prior_steps_per_arm': native['probe_steps'], 'requested_steps_per_arm': steps, 'qualification': 'Prior path is a bootstrap only; new exposure and seed need their own measurement'})
    harness = repo/'benchmark/.native-runtime'/root.name
    export_harness(harness, exposure=True, target_readback=True, healthy=healthy, stage_timing=stage_timing)
    sys.path.insert(0, str(harness/'src/perception'))
    from group3_pilot_inputs import private_runtime
    runtime = repo/'benchmark/.native-runtime'/Path(old['environment']['G2_OPERATING_RUNTIME']).name
    if not runtime.exists():
        shutil.copytree(old['environment']['G2_OPERATING_RUNTIME'], runtime)
    private_runtime(runtime)
    factory = repo/'benchmark/.native-runtime'/Path(old['environment']['G2_OPERATING_FACTORY']).name
    export_factory(factory)
    prepare_target(record, runtime, Path('/data/shared/assets'), config/'target')
    receipt = load_json(campaign/'receipt.json')
    if digest(campaign/'registry.json') != receipt['registry_sha256']:
        raise ValueError('Prospective exposure catalogue changed')
    family_id = sorted(receipt['validation_families'])[0]
    proposal = next(row for row in receipt['families'] if row['family_id'] == family_id)
    plan_ref = load_json(campaign/'campaign.json')['sources']['plan']
    if digest(plan_ref['path']) != plan_ref['sha256']:
        raise ValueError('Exposure source plan changed')
    source_plan = load_json(plan_ref['path'])
    binding = enroll(campaign/'registry.json', family_id, proposal['configuration'], source_plan['sources']['protocol']['path'], root/'run/native', root/'enrollment', '/data/shared/assets', healthy_source=plan_ref['path'] if healthy else None)
    notebook = repo/('benchmark/notebooks/g2_healthy_calibration.py' if healthy else 'benchmark/notebooks/g2_native_exposure_probe.py')
    source = {str(p.relative_to(repo)): digest(p) for p in [*(repo/'benchmark/src/temporal').glob('*.py'), Path(__file__), Path(__file__).with_name('bind_native_monitoring.py'), Path(__file__).with_name('healthy_full_prepare.py'), Path(__file__).with_name('native_activity_admission.py'), Path(__file__).with_name('native_bottleneck_admission.py'), notebook, repo/'benchmark/sbatch/operating_profile.sbatch']}
    evidence = str(config/'bootstrap.json')
    size.update(code_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(), source_tree=source,
        purpose='Bounded registered healthy exposure measurement; no full-flight or calibration acceptance', qualification=False,
        native_harness={'path':str(harness/'harness.json'),'sha256':digest(harness/'harness.json')},
        target_binding_config={'path':str(config/'target/configuration.json'),'sha256':digest(config/'target/configuration.json')},
        input_protocol=str(root/'enrollment/protocol.json'), gres=size['gres'].rsplit(':',1)[0]+':'+str(shards),
        probe_steps={'value':steps,'source':'derived','evidence':str(config/'bootstrap.json')+'; GPU_PREFLIGHT_PROBE_ITEMS default 20; unchanged full-fidelity prefix bounded by original horizons'},
        expected_probe_s={'value':expected,'source':'prior_probe:'+str(prior),'evidence':evidence},
        expected_peak_vram_mib={'value':peak,'source':'prior_probe:'+str(prior),'evidence':evidence},
        native_guard_notebook={'path':str(notebook.relative_to(repo)),'sha256':digest(notebook)})
    size['scene_edit_proof'] = {'value': scene_edit_proof, 'source': 'protocol', 'evidence': 'Requested isolated real USD edit validation; preserves the live stage and both mount reads'}
    size['static_scene_validation'] = {'value': validation_mode, 'source': 'protocol', 'evidence': 'G2_STATIC_SCENE_VALIDATION defaults to changes; full retains the baseline scan for comparison'}
    size['png_completion'] = {'value': png_completion, 'source': 'protocol', 'evidence': 'G2_NATIVE_PNG_COMPLETION defaults to updates; drain waits per image; pair_drain overlaps persistence until both dispatches, preserving validation before publication'}
    size['task_threads'] = {'value': task_threads, 'source': 'protocol', 'evidence': 'G2_NATIVE_TASK_THREADS default 0 retains installed task-pool defaults; positive values are bounded by the measured CPU grant and verified in native/threading.json'}
    size['render_pacing'] = {'value': render_pacing, 'source': 'protocol', 'evidence': 'G2_NATIVE_RENDER_PACING default preserves installed loop limits; unlimited disables main/rendering loop rate limits without changing frame readiness or fidelity'}
    from native_timeline import configuration as timeline_configuration
    size['timeline'] = timeline_configuration(steps, len(native['arms'])) if timeline else None
    size.pop('measurement', None)
    if monitoring is not None:
        size.update(monitoring)
    install(config/'sizing.json',size)
    plan = load_json(prior/'configuration/plan.json')
    plan.update(job='G2-18 registered native exposure probe',gres_shards=shards,ladder=[],
        per_worker_vram_mib={'value':peak,'source':evidence},expected_wall_s={'value':expected,'source':evidence},
        single_worker_profile={'unit_wall_s':{'value':expected/len(native['arms']),'source':evidence},
                              'gpu_util_pct':{'value':statistics.median(float(row['sample'].split(',')[1]) for row in samples),'source':evidence+' shared device including co-tenants'}})
    install(config/'plan.json',plan)
    comment = subprocess.check_output(['jwst-gpu-plan','comment',str(config/'plan.json')],text=True).strip()
    shutil.copy2(notebook,root/'evidence.py')
    shutil.copy2(__file__,root/'prepare.py')
    for name in source:
        target=root/'source'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(repo/name,target)
    for command in ('check','build'):
        subprocess.run(['jwst-nb',command,str(root/'evidence.py')],check=True)
    env = dict(old['environment'])
    env.update(G2_OPERATING_REPO=str(repo),G2_OPERATING_HARNESS=str(harness),G2_OPERATING_RUNTIME=str(runtime),G2_OPERATING_FACTORY=str(factory),
        G2_OPERATING_NATIVE=str(root/'run/native'),G2_OPERATING_OUTPUT=str(root/'run'),G2_OPERATING_NOTEBOOK=str(root/'evidence.ipynb'),
        G2_OPERATING_PROTOCOL=str(root/'enrollment/protocol.json'),G2_OPERATING_PROFILE=binding['identity']['profile']['path'],
        G2_OPERATING_SIZING=str(config/'sizing.json'),G2_TARGET_BINDING_CONFIG=str(config/'target/configuration.json'),
        G2_TEMPORAL_ENROLLMENT=str(root/'enrollment/enrollment.json'),G2_SCHEMA_CACHE_ENTRIES='0',
        G2_TARGET_SCENE_EDIT_PROOF=str(int(scene_edit_proof)),G2_STATIC_SCENE_VALIDATION=validation_mode,
        G2_NATIVE_TIMELINE=str(int(timeline)),G2_NATIVE_PNG_COMPLETION=png_completion,G2_NATIVE_TASK_THREADS=str(task_threads),G2_NATIVE_RENDER_PACING=render_pacing)
    if timeline:
        env.update(G2_NSYS_ROOT=size['timeline']['root'], G2_TIMELINE_STEP=str(size['timeline']['step']), NSYS_NVTX_PROFILER_REGISTER_ONLY='0')
    if monitoring is not None:
        env.update(monitoring['nvml_sampler_environment'])
    command=['sbatch','--parsable','--no-requeue','--partition=batch','--ntasks=1','--time='+str(math.ceil(expected*(1+wall_headroom)/60)),
        '--gres='+size['gres'],'--cpus-per-task='+str(size['cpus']['value']),'--mem='+str(size['ram_gib']['value'])+'G',
        '--job-name=g2-exposure','--output='+str(root/'notebook.log'),'--comment='+comment,str(repo/'benchmark/sbatch/operating_profile.sbatch')]
    install(root/'submission.json',{'command':command,'environment':env,'commit':size['code_sha'],'expected_wall_s':expected,'bootstrap_only':True})
    print(f'Exposure probe prepared attempt={root} shards={shards} steps_per_arm={steps} bootstrap_expected_s={expected} submitted={False}',flush=True)
    return root


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('prior','campaign','record','parent'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--healthy', action='store_true')
    parser.add_argument('--stage-timing', action='store_true')
    parser.add_argument('--scene-edit-proof', action='store_true')
    parser.add_argument('--timeline', action='store_true')
    args=parser.parse_args()
    prepare(args.prior,args.campaign,args.record,args.parent,healthy=args.healthy,stage_timing=args.stage_timing,scene_edit_proof=args.scene_edit_proof,timeline=args.timeline)
