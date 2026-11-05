# %% [markdown]
# # 1. Retained Recovery Closure
# Verify completed scientific artifacts from an interrupted recovery without rerunning captures or arithmetic. Preserve the failed GPU monitor as unqualified. This notebook performs metadata and file-hash work only in a CPU allocation; the referenced GPU notebook contains the executed scientific audits.
#
# ## Contents
# - [2. Inputs & Identity](#2-inputs--identity)
# - [3. Scientific Evidence](#3-scientific-evidence)
# - [4. Monitor Failure](#4-monitor-failure)
# - [5. Bound Exports](#5-bound-exports)

# %% [markdown]
# ## 2. Inputs & Identity
# #### 2.1 Retained Execution
# Require a scheduled full-mode verification and preserve the earlier error-bearing notebook.

# %%
# Resolve the retained attempt and verify unchanged original native files.
import os  # scheduled parameters
import sys  # personal source
import time  # elapsed evidence
import csv  # scheduler records
import subprocess  # scheduler accounting
from pathlib import Path  # artifact locations
import jupytext  # source comparison
REPO = Path(os.environ['G2_RECOVERY_REPO']).resolve()
ROOT = Path(os.environ['G2_RECOVERY_ROOT']).resolve()
PREVIOUS = os.environ['G2_RECOVERY_PREVIOUS']
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
sys.path[:0] = [str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from handoff import digest, install, load_json, verify_reference  # immutable evidence
from factorial_recovery import verify  # original source and native census
if RUN_MODE != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Recovery closure requires a scheduled full-mode hash verification')
JOB = os.environ['SLURM_JOB_ID']
OUTPUT = ROOT/'run/executions'/JOB
OUTPUT.mkdir(parents=True, exist_ok=False)
CONFIG = load_json(ROOT/(PREVIOUS+'-config.json'))
ATTEMPT = Path(CONFIG['attempt'])
BEFORE = verify(ATTEMPT, REPO)
if digest(ATTEMPT/'run/audit/identity.json') != CONFIG['original_identity_sha256']:
    raise ValueError('Original native census changed')
BOOK = load_json(ROOT/(PREVIOUS+'.ipynb'))
SOURCE = jupytext.read(ROOT/(PREVIOUS+'.py'))
TEXT = lambda c: ''.join(c['source']) if isinstance(c['source'],list) else c['source']
if [TEXT(c) for c in BOOK['cells']] != [TEXT(c) for c in SOURCE['cells']]:
    raise ValueError('Executed recovery notebook differs from its source')
CELLS = [c for c in BOOK['cells'] if c['cell_type']=='code']
BOUNDARY = next(i for i,c in enumerate(CELLS) if '# Audit actual native PID queries' in TEXT(c))
if any(c['execution_count'] is None or not c['outputs'] or any(o['output_type']=='error' for o in c['outputs']) for c in CELLS[:BOUNDARY]):
    raise ValueError('A scientific audit did not complete before monitor qualification')
ERRORS = [o for o in CELLS[BOUNDARY]['outputs'] if o['output_type']=='error']
if len(ERRORS)!=1 or ERRORS[0]['evalue']!='Factorial process monitor cleanup failed or changed':
    raise ValueError('Recovery has a different unresolved failure')
PRIOR_JOB = (ROOT/(PREVIOUS+'-job_id.txt')).read_text().strip()
ACCOUNTING = list(csv.DictReader(subprocess.check_output(['sacct','-j',PRIOR_JOB,'--parsable2','--format=JobID,State,ExitCode'],text=True).splitlines(),delimiter='|'))
if [R['State'] for R in ACCOUNTING if R['JobID']==PRIOR_JOB] != ['FAILED']:
    raise ValueError('Scientific recovery scheduler outcome differs from its failure record')
install(OUTPUT/'scientific-accounting.json',ACCOUNTING)
print(f'Recovery metadata verification job={JOB} scientific_job={PRIOR_JOB} native_files={len(BEFORE)} completed_scientific_cells={BOUNDARY} capture_repeated={False}',flush=True)

# %% [markdown]
# ## 3. Scientific Evidence
# #### 3.1 Bound Scientific Results
# Check the completed audit, episode references and original-versus-corrected safety results. Retain full-mission acceptance as a separate unresolved claim.

# %%
# Verify scientific receipts and the proof bindings left by the GPU execution.
RUN = ROOT/'run'
COMPLETE = load_json(RUN/'audit/complete.json')
for NAME,SHA in COMPLETE['files'].items():
    if digest(RUN/'audit'/NAME)!=SHA:
        raise ValueError(f'Completed audit changed: {NAME}')
SUMMARY = load_json(RUN/'audit/summary.json')
TEMPORAL = load_json(RUN/'temporal/receipt.json')
CONTROLS = load_json(RUN/'controls-audit/summary.json')
SAFETY = load_json(RUN/'safety/summary.json')
GUARD = load_json(RUN/'guard-audit/receipt.json')
PROBE = load_json(RUN/'executions'/PRIOR_JOB/'current-probe.json')
PROOF = load_json(RUN/'executions'/PRIOR_JOB/'proof.json')
for NAME,KEY in (('audit/summary.json','summary_sha256'),('temporal/receipt.json','temporal_receipt_sha256'),('safety/summary.json','safety_summary_sha256'),('controls-audit/summary.json','control_summary_sha256')):
    if digest(RUN/NAME)!=PROOF[KEY]:
        raise ValueError(f'GPU proof artifact changed: {NAME}')
for NAME,SHA in PROBE['source'].items():
    if digest(REPO/NAME)!=SHA:
        raise ValueError(f'Native implementation changed: {NAME}')
if PROBE['job_id']!=PRIOR_JOB or PROBE['model_calls']!=GUARD['model_calls']:
    raise ValueError('Guard census differs from the completed notebook')
if GUARD['source_files']!={NAME:SHA for NAME,SHA in BEFORE.items() if NAME.endswith('.json')}:
    raise ValueError('Guard audit belongs to different native files')
for REPORT,NAME in ((CONTROLS,'experiments/factorial_recovery_controls.py'),(SAFETY,'temporal/reconciled_native_safety.py'),(GUARD,'temporal/validate_native_guard.py')):
    if REPORT['implementation_sha256']!=digest(REPO/'benchmark/src'/NAME):
        raise ValueError(f'Scientific implementation changed: {NAME}')
for REF in TEMPORAL['episodes'].values():
    verify_reference(REF,Path(TEMPORAL['reference_root']))
for REF in load_json(RUN/'safety/reconciliation.json').values():
    if isinstance(REF,dict) and 'path' in REF and digest(REF['path'])!=REF['sha256']:
        raise ValueError('Safety reconciliation changed')
if not (SUMMARY['retrospective_policy_passed'] and CONTROLS['exact_count_agreement'] and SAFETY['all_state_checks_passed'] and SAFETY['all_full_horizons_recorded'] and GUARD['passed']):
    raise ValueError('Scientific validation did not pass')
print(f'Retained scientific checks passed decisions={TEMPORAL["decisions"]} model_calls={GUARD["model_calls"]} full_horizons={SAFETY["all_full_horizons_recorded"]} continuous_safety={SAFETY["continuous_safety_proven"]}',flush=True)

# %% [markdown]
# ## 4. Monitor Failure
# #### 4.1 Explicit Unqualified Telemetry
# Verify the unchanged failed sampler receipt and raw monitor hashes. A failed monitor cannot be repaired retrospectively or admitted by a metadata verification.

# %%
# Bind the original monitor failure without substituting activity measurements.
MONITOR = ATTEMPT/'run/native/process-activity'
STREAM = load_json(MONITOR/'stream.json')
SAMPLER = load_json(MONITOR/'receipt.json')
for NAME,SHA in (('pmon.stdout',STREAM['stdout_sha256']),('pmon.stderr',STREAM['stderr_sha256']),('samples.jsonl',SAMPLER['samples_sha256'])):
    if digest(MONITOR/NAME)!=SHA:
        raise ValueError(f'Monitor artifact changed: {NAME}')
if STREAM['completed'] or SAMPLER['completed'] or not SAMPLER['failure']:
    raise ValueError('Monitor does not carry the expected explicit failure')
ACTIVITY = {'schema':'g2_recovery_activity_failure_v1','qualified':False,'failure':SAMPLER['failure'],'stream_completed':STREAM['completed'],'sampler_completed':SAMPLER['completed'],'unconfirmed_tail_lines':STREAM['unconfirmed_tail_lines'],'source_receipts':{NAME:{'path':str(MONITOR/NAME),'sha256':digest(MONITOR/NAME)} for NAME in ('stream.json','receipt.json')},'qualification_error':ERRORS[0],'replacement_measurements':False}
install(OUTPUT/'activity-failure.json',ACTIVITY)
print(f'Activity remains unqualified failure={SAMPLER["failure"]} stream_completed={STREAM["completed"]} original_evidence_unchanged={True}',flush=True)

# %% [markdown]
# ## 5. Bound Exports
# #### 5.1 Recovery Receipt
# Preserve the failed GPU proof and bind the metadata closure to its completed scientific artifacts. Standard PDF export, sealed custody and full-mission acceptance remain separate.

# %%
# Recheck original native integrity and bind retained proof artifacts.
if verify(ATTEMPT,REPO)!=BEFORE:
    raise ValueError('Native evidence changed during closure')
PATHS = [RUN/NAME for NAME in ('audit/summary.json','temporal/receipt.json','controls-audit/summary.json','safety/summary.json','safety-original/summary.json','safety/reconciliation.json','guard-audit/receipt.json','native-before.json')]
PATHS += [RUN/'executions'/PRIOR_JOB/NAME for NAME in ('cpu-allocation.json','current-probe.json','proof.json','gpu_samples.jsonl')]
PATHS += [ROOT/(PREVIOUS+SUFFIX) for SUFFIX in ('.py','.ipynb','.html')]
PATHS += [OUTPUT/'activity-failure.json']
PATHS += [OUTPUT/'scientific-accounting.json']
REFERENCES = {str(P.relative_to(ROOT)):{'path':str(P),'sha256':digest(P)} for P in PATHS}
RECEIPT = {'schema':'g2_factorial_validation_recovery_v1','original_job':CONFIG['original_job'],'original_scheduler_state':'TIMEOUT','recovery_job':JOB,'scientific_validation_job':PRIOR_JOB,'scientific_job_state':'FAILED','native_unchanged':True,'decisions':TEMPORAL['decisions'],'full_horizons_recorded':True,'validation_passed':True,'activity_qualified':False,'references':REFERENCES,'original_attempt':str(ATTEMPT),'original_identity_sha256':CONFIG['original_identity_sha256'],'elapsed_s':time.monotonic()-STARTED,'full_mission_accepted':False,'calibration_admitted':False,'metadata_only_closure':True}
install(OUTPUT/'recovery.json',RECEIPT)
print(f'Recovery evidence closed receipt={OUTPUT/"recovery.json"} decisions={TEMPORAL["decisions"]} validation_passed={True} activity_qualified={False} elapsed_s={RECEIPT["elapsed_s"]}',flush=True)
