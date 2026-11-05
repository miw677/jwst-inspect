"""Prepare capture-free validation of a completed, interrupted factorial trajectory."""
import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import digest, install, load_json


RETAINED = '''# %% [markdown]
# ## 1.2 Retained Native Integrity
# #### 1.2.1 Completed Capture Boundary
# Verify every retained native file against the inventory written before the original validation was interrupted. Preserve the original scheduler timeout and notebook. This continuation contains no capture-launch command.

# %%
# Verify original native artifacts before any CUDA validation.
sys.path.insert(0, str(ROOT/'benchmark/src/experiments'))
from factorial_recovery import verify
RECOVERY = load_json(os.environ['G2_RECOVERY_CONFIG'])
ORIGINAL_ATTEMPT = Path(RECOVERY['attempt'])
BEFORE = verify(ORIGINAL_ATTEMPT, ROOT)
if digest(ORIGINAL_ATTEMPT/'run/audit/identity.json') != RECOVERY['original_identity_sha256']:
    raise ValueError('Original inventory changed after recovery preparation')
install(OUTPUT/'native-before.json', BEFORE)
print(f'Retained trajectory verified files={len(BEFORE)} original_job={RECOVERY["original_job"]} capture_repeated={False}', flush=True)

'''

FINAL = '''
# %% [markdown]
# ## 1.10 Recovery Findings
# #### 1.10.1 Preserved Evidence & Acceptance
# Bind completed validation to the original native artifacts and retain separate scientific and resource qualifications. Completed horizons do not establish continuous safety or policy acceptance.

# %%
# Verify native preservation and bind every completed audit to this continuation.
AFTER = verify(ORIGINAL_ATTEMPT, ROOT)
if AFTER != BEFORE:
    raise ValueError('Recovery modified original native evidence')
if not SAFETY['all_full_horizons_recorded'] or not GUARD['passed'] or not CONTROLS['exact_count_agreement']:
    raise ValueError('Recovered full-horizon, guard or control checks failed')
REFERENCES = {NAME:{'path':str(OUTPUT/NAME),'sha256':digest(OUTPUT/NAME)} for NAME in ('audit/summary.json','temporal/receipt.json','controls-audit/summary.json','safety/summary.json','safety/reconciliation.json','safety-original/summary.json','guard-audit/receipt.json','factorial-activity.json','native-before.json')}
install(OUTPUT/'recovery.json', {'schema':'g2_factorial_validation_recovery_v1','original_job':RECOVERY['original_job'],'original_scheduler_state':'TIMEOUT','recovery_job':os.environ['SLURM_JOB_ID'],'native_unchanged':True,'decisions':TEMPORAL['decisions'],'full_horizons_recorded':SAFETY['all_full_horizons_recorded'],'validation_passed':SUMMARY['retrospective_policy_passed'] and SAFETY['all_state_checks_passed'] and GUARD['passed'],'activity_qualified':ACTIVITY['qualified'],'references':REFERENCES,'original_attempt':str(ORIGINAL_ATTEMPT),'original_identity_sha256':RECOVERY['original_identity_sha256'],'elapsed_s':time.monotonic()-STARTED,'full_mission_accepted':False,'calibration_admitted':False})
print(f'Recovery complete decisions={TEMPORAL["decisions"]} native_unchanged={True} activity_qualified={ACTIVITY["qualified"]} receipt={OUTPUT/"recovery.json"}', flush=True)
'''


def isolate_execution_records(source):
    """Keep allocation and invocation receipts outside the reusable scientific cache."""
    source = source.replace('from validate_native_controls import run as audit_controls', 'from factorial_recovery_controls import run as audit_controls')
    source = source.replace('from native_safety_audit import run as audit_safety', 'from factorial_recovery_safety import run as audit_safety')
    for name in ('cpu-allocation.json', 'current-probe.json', 'recovery.json'):
        shared = f"OUTPUT/'{name}'"
        isolated = f"EXECUTION/'{name}'"
        if shared not in source and isolated not in source:
            raise ValueError(f'Recovery template lacks execution record: {name}')
        source = source.replace(shared, isolated)
        source = source.replace('OUTPUT/"'+name+'"', 'EXECUTION/"'+name+'"')
    source = source.replace("'safety/summary.json','guard-audit/receipt.json'", "'safety/summary.json','safety/reconciliation.json','safety-original/summary.json','guard-audit/receipt.json'")
    marker = "install(EXECUTION/'recovery.json',"
    binding = "REFERENCES.update({NAME:{'path':str(EXECUTION/NAME),'sha256':digest(EXECUTION/NAME)} for NAME in ('cpu-allocation.json','current-probe.json','proof.json')})\n"
    if binding not in source:
        source = source.replace(marker, binding+marker, 1)
    return source


def verify(attempt, repo):
    """Require original completion, source identity and the historical full native inventory."""
    attempt, repo = Path(attempt), Path(repo)
    job = (attempt/'job_id.txt').read_text().strip()
    native = attempt/'run/native'
    if load_json(attempt/'run/executions'/job/'native-exit.json')['returncode'] != 0:
        raise ValueError('Native capture did not exit successfully')
    result = load_json(native/'result.json')
    if not result['runtime_executed'] or result['probe_steps'] is not None:
        raise ValueError('Recovery requires a complete native trajectory')
    inputs = load_json(attempt/'run/native-inputs.json')
    actual_source = {p.name:digest(p) for p in (repo/'benchmark/src/temporal').glob('*.py')}
    if actual_source != inputs['source']:
        raise ValueError('Original native implementation changed')
    spec = load_json(attempt/'submission.json')
    if digest(Path(spec['environment']['G2_OPERATING_HARNESS'])/'harness.json') != inputs['harness_sha256']:
        raise ValueError('Original harness changed')
    for role, row in result['arms'].items():
        controls = load_json(native/role/'controls/result.json')
        horizon = row['mission']['episode_length_steps']
        if controls['decisions'] != horizon or len(list((native/role/'source_camera').glob('capture_*.json'))) != horizon:
            raise ValueError('Native decision or camera census is incomplete')
    print(f'Integrity scan started native={native}', flush=True)
    actual = {str(p.relative_to(native)):digest(p) for p in native.rglob('*') if p.is_file()}
    if actual != load_json(attempt/'run/audit/identity.json')['source_files']:
        raise ValueError('Native files differ from the original pre-timeout inventory')
    print(f'Integrity scan passed files={len(actual)} native={native}', flush=True)
    return actual


def prepare(attempt, parent):
    """Derive a separate proof notebook and measured validation-only scheduler plan."""
    repo = Path(__file__).resolve().parents[3]
    attempt, parent = Path(attempt).resolve(), Path(parent).resolve()
    from full_flight_launch import refusal
    if refusal(parent) or parent.is_relative_to(attempt):
        raise ValueError('Recovery needs a separate allowed working directory')
    started = time.monotonic()
    verify(attempt, repo)
    integrity_s = time.monotonic()-started
    job = (attempt/'job_id.txt').read_text().strip()
    accounting = subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State,ExitCode'],text=True)
    rows = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
    if [r['State'] for r in rows if r['JobID']==job] != ['TIMEOUT']:
        raise ValueError('This recovery expects a terminal original timeout')
    prior = load_json(attempt/'submission.json')
    selected = Path(load_json(attempt/'configuration/bottleneck/receipt.json')['selected'])
    source = (attempt/'evidence.py').read_text()
    if source != (selected/'evidence.py').read_text():
        raise ValueError('Full notebook differs from its measured template')
    notebook = load_json(selected/'evidence.ipynb')
    durations = []
    active = False
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        text = ''.join(cell['source'])
        active = active or '# Measure the real full-input audit' in text
        if active:
            stamps = cell['metadata']['execution']
            durations.append((datetime.fromisoformat(stamps['iopub.status.idle'])-datetime.fromisoformat(stamps['iopub.status.busy'])).total_seconds())
    samples_path = next((selected/'run/executions').glob('*/gpu_samples.jsonl'))
    import json
    samples = [json.loads(line) for line in samples_path.read_text().splitlines()]
    peaks = [float(fields[1]) for row in samples for line in row['device_processes'].splitlines() if len(fields:=line.split(','))==2 and fields[0].strip()==str(row['parent_pid']) and fields[1].strip().isdigit()]
    if not durations or not peaks:
        raise ValueError('Recovery lacks matching validation timing and process memory')
    native = load_json(attempt/'run/native/result.json')
    count = sum(r['mission']['episode_length_steps'] for r in native['arms'].values())
    measured = load_json(selected/'run/temporal/receipt.json')['decisions']
    expected = sum(durations)*count/measured+integrity_s*2
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC','0.10'))
    wall_headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
    if not 0 < headroom < 1 or not wall_headroom > 0:
        raise ValueError('Invalid recovery headroom')
    sizing = load_json(attempt/'configuration/sizing.json')
    shards = math.ceil(max(peaks)/(1-headroom)/sizing['slice_budget_mib'])
    if expected >= float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S','1800')):
        raise ValueError('Recovery estimate requires a fresh long-run preflight')
    output = Path(tempfile.mkdtemp(prefix='g2_factorial_recovery_',dir=parent))
    config = {'attempt':str(attempt),'original_job':job,'original_identity_sha256':digest(attempt/'run/audit/identity.json'),'reference':str(selected),'reference_notebook_sha256':digest(selected/'evidence.ipynb'),'audit_samples':str(samples_path),'audit_samples_sha256':digest(samples_path),'expected_s':expected,'measured_audit_s':sum(durations),'integrity_scan_s':integrity_s,'peak_audit_mib':max(peaks),'shards':shards,'implementation_sha256':digest(__file__)}
    install(output/'recovery-config.json',config)
    begin = source.index('# %% [markdown]\n# ## 1.2 Native Execution')
    end = source.index('# %% [markdown]\n# ## 1.3 Native Evidence Audit')
    source = source[:begin]+RETAINED+source[end:]
    source = source.replace("sys.path.insert(0, str(ROOT/'benchmark/src/temporal'))", "sys.path.insert(0, str(ROOT/'benchmark/src/temporal'))\nsys.path.insert(0, str(ROOT/'benchmark/src/experiments'))",1)
    source = source.replace('from native_temporal import export', 'from factorial_recovery_export import export',1)
    source = source.replace('# - [1.2 Native Execution](#12-native-execution)','# - [1.2 Retained Native Integrity](#12-retained-native-integrity)')
    source = source.replace('# - [1.9 Native Process Activity](#19-native-process-activity)','# - [1.9 Native Process Activity](#19-native-process-activity)\n# - [1.10 Recovery Findings](#110-recovery-findings)')
    source = source.replace("BUDGET <= SIZING['expected_peak_vram_mib']['value']","BUDGET <= load_json(os.environ['G2_RECOVERY_CONFIG'])['peak_audit_mib']")
    source = source.replace("ACTIVITY = qualify(OUTPUT.parent,", "ACTIVITY = qualify(ORIGINAL_ATTEMPT,")
    if 'subprocess.Popen(COMMAND' in source or "'--execute'" in source:
        raise ValueError('Recovery template still has a native execution path')
    (output/'recovery.py').write_text(isolate_execution_records(source+FINAL))
    for suffix in ('ipynb','html'):
        shutil.copy2(attempt/f'evidence.{suffix}',output/f'original-partial.{suffix}')
    (output/'original-accounting.txt').write_text(accounting)
    subprocess.run(['jwst-nb','check',str(output/'recovery.py')],check=True)
    subprocess.run(['jwst-nb','build',str(output/'recovery.py')],check=True)
    plan = {'job':'Recover retained factorial validation and exports without capture','gres_shards':shards,'workers':1,'independent_units':1,'per_worker_vram_mib':{'value':max(peaks),'source':str(samples_path)},'single_worker_profile':{'unit_wall_s':{'value':expected,'source':str(output/'recovery-config.json')},'gpu_util_pct':{'value':max(float(r['sample'].split(',')[1]) for r in samples),'source':str(samples_path)+'; shared device diagnostic only'}},'expected_wall_s':{'value':expected,'source':str(output/'recovery-config.json')},'bottleneck':'ordered_dependency','bottleneck_evidence':'Receipt verification precedes causal export; image and residual kernels use CUDA in the retained validation implementation','ladder':[]}
    install(output/'plan.json',plan)
    comment = subprocess.check_output(['jwst-gpu-plan','comment',str(output/'plan.json')],text=True).strip()
    env = dict(prior['environment'],G2_OPERATING_OUTPUT=str(output/'run'),G2_OPERATING_NOTEBOOK=str(output/'recovery.ipynb'),G2_RECOVERY_CONFIG=str(output/'recovery-config.json'))
    command = ['sbatch','--parsable','--no-requeue','--partition=batch','--ntasks=1','--gres=shard:user:'+str(shards),'--cpus-per-task='+str(sizing['cpus']['value']),'--mem='+str(sizing['ram_gib']['value'])+'G','--time='+str(math.ceil(expected*(1+wall_headroom)/60)),'--job-name=g2-factorial-recovery','--output='+str(output/'notebook.log'),'--comment='+comment,str(repo/'benchmark/sbatch/operating_profile.sbatch')]
    install(output/'submission.json',{'command':command,'environment':env,'expected_s':expected,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()})
    print(f'Recovery prepared output={output} expected_s={expected} shards={shards} native_reexecution={False}',flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=Path,required=True)
    parser.add_argument('--parent',type=Path,required=True)
    args = parser.parse_args()
    prepare(args.attempt,args.parent)
