# %% [markdown]
# # 1. G2-18 Calibration Eligibility
# Assess retained healthy trajectories and their recovery without rendering or fitting a detector. Use a CPU allocation for receipt metadata, checksum verification and scheduler accounting only; open no image, tensor, mesh or dataframe workload.
#
# ## Contents
# - [2. Evidence Identity](#2-evidence-identity)
# - [3. Eligibility Checks](#3-eligibility-checks)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Evidence Identity
# #### 2.1 Immutable Inputs
# Verify the original receipt links and prospective healthy configuration. Preserve the distinction between background-count proxies and physical calibration.

# %%
# Read source-bound receipts without modifying the original attempt.
import csv  # scheduler records
import hashlib  # retained identities
import json  # evidence metadata
import os  # declared paths
from pathlib import Path  # evidence locations
import subprocess  # scheduler accounting
import sys  # personal implementation
import time  # measured elapsed
REPO = Path(os.environ['G2_ELIGIBILITY_REPO']).resolve()
ATTEMPT = Path(os.environ['G2_ELIGIBILITY_ATTEMPT']).resolve()
RECOVERY = Path(os.environ['G2_ELIGIBILITY_RECOVERY']).resolve()
OUTPUT = Path(os.environ['G2_ELIGIBILITY_OUTPUT']).resolve()
STARTED = time.monotonic()
sys.path[:0] = [str(REPO/'benchmark/src/temporal'), str(REPO/'benchmark/src/experiments')]
from handoff import digest, install, load_json  # immutable receipt helpers
from native_exposure import verify  # prospective identity checks
from healthy_realization import inputs  # background realization identity
from flight_acceptance import run  # unchanged factorial admission gates
from run_roots import refusal  # allowed evidence roots
assert not refusal(OUTPUT) and not OUTPUT.exists()
assert not any(OUTPUT.is_relative_to(P) or P.is_relative_to(OUTPUT) for P in (ATTEMPT, RECOVERY))
OUTPUT.mkdir(parents=True)
SOURCES = {}
def read(path):
    data = Path(path).read_bytes()
    SOURCES[str(path)] = hashlib.sha256(data).hexdigest()
    return json.loads(data)
VERIFICATION = read(ATTEMPT/'run/verification.json')
assert VERIFICATION['schema'] == 'g2_healthy_calibration_evidence_v1' and VERIFICATION['passed'] is True
for NAME, SHA in VERIFICATION['source_tree'].items():
    assert digest(REPO/NAME) == SHA, NAME
for KEY in ('enrollment', 'healthy_receipt', 'temporal_receipt', 'safety_receipt'):
    REF = VERIFICATION[KEY]
    assert digest(REF['path']) == REF['sha256'], KEY
ENROLLMENT = read(ATTEMPT/'enrollment/enrollment.json')
FAMILY, DESCRIPTOR = verify(ENROLLMENT)
PLAN, REALIZATION, REALIZATION_PATH = inputs(ENROLLMENT)
read(REALIZATION_PATH)
HEALTHY = read(ATTEMPT/'run/healthy-audit/receipt.json')
SAFETY = read(ATTEMPT/'run/safety/summary.json')
TEMPORAL = read(ATTEMPT/'run/temporal/receipt.json')
NATIVE = read(ATTEMPT/'run/native/result.json')
assert digest(ATTEMPT/'run/native/result.json') == VERIFICATION['native_result_sha256'] == SAFETY['native_result_sha256']
assert HEALTHY['family_id'] == FAMILY['family_id'] == VERIFICATION['family_id']
assert HEALTHY['seed'] == FAMILY['split_seed'] == VERIFICATION['seed']
assert HEALTHY['realization']['sha256'] == digest(REALIZATION_PATH)
print(f'Eligibility job={os.environ["SLURM_JOB_ID"]} family={FAMILY["family_id"]} split={FAMILY["role"]} assignment={FAMILY["assignment_timing"]} factors={DESCRIPTOR["factors"]}', flush=True)

# %% [markdown]
# ## 3. Eligibility Checks
# #### 3.1 Recovery & Existing Admission
# Verify the continuation evidence separately from the original scheduler outcome. Exercise the unchanged admission contract and preserve unsupported healthy enrollment as a blocker, rather than relabeling it as a factorial experiment.

# %%
# Bind the completed continuation and collect the existing admission result.
RECOVERED = read(RECOVERY/'recovery.json')
assert RECOVERED['original_job'] == VERIFICATION['job']
assert digest(RECOVERY/'native-before.json') == RECOVERED['native_manifest_sha256']
assert digest(RECOVERY/'original-partial.ipynb') == digest(ATTEMPT/'evidence.ipynb')
PROOF = read(RECOVERY/'recovery.ipynb')
CELLS = [C for C in PROOF['cells'] if C['cell_type']=='code']
RECOVERY_NOTEBOOK = bool(CELLS) and all(C['execution_count'] is not None and C['outputs'] and not any(O['output_type']=='error' for O in C['outputs']) for C in CELLS)
ACCOUNTING_COMMAND = ['sacct', '-j', RECOVERED['job'], '--duplicates', '--parsable2', '--format=JobID,State,ExitCode,Elapsed']
ACCOUNTING_TEXT = subprocess.check_output(ACCOUNTING_COMMAND, text=True)
(OUTPUT/'recovery-accounting.csv').write_text(ACCOUNTING_TEXT)
ACCOUNTING = list(csv.DictReader(ACCOUNTING_TEXT.splitlines(), delimiter='|'))
RECOVERY_COMPLETED = any(R['JobID']==RECOVERED['job'] for R in ACCOUNTING) and all(R['State']=='COMPLETED' and R['ExitCode']=='0:0' for R in ACCOUNTING)
ACCEPTANCE = run(ATTEMPT, OUTPUT/'existing-admission')
CHECKS = {
    'prospective_healthy_validation': FAMILY['role']=='validation' and FAMILY['assignment_timing']=='pre_generation' and not any(DESCRIPTOR['factors'].values()),
    'healthy_realization': HEALTHY['passed'] is True and HEALTHY['exact_count_agreement'] is True and VERIFICATION['healthy_telemetry_realized'] is True,
    'full_horizons': SAFETY['all_full_horizons_recorded'] is True and NATIVE['probe_steps'] is None and set(SAFETY['roles'])==set(NATIVE['arms']) and all(R['steps']==NATIVE['arms'][K]['mission']['episode_length_steps'] for K,R in SAFETY['roles'].items()) and TEMPORAL['decisions']==sum(R['steps'] for R in SAFETY['roles'].values()),
    'causal_export': TEMPORAL['forbidden_fields_in_windows']==0 and TEMPORAL['native_policy_audit']['native_policy_executed'] is True,
    'recovery_completed': RECOVERY_COMPLETED and RECOVERY_NOTEBOOK and RECOVERED['native_unchanged'] is True,
    'state_consistency': SAFETY['all_state_checks_passed'] is True,
    'existing_admission': ACCEPTANCE['full_flight_verified'] is True,
    'evaluation_lineage_checked': False,
    'detector_protocol_frozen': False,
}
for NAME, PASSED in CHECKS.items():
    print(f'Eligibility check={NAME} passed={PASSED}', flush=True)
print(f'Original scheduler={ACCEPTANCE["scheduler_state"]} recovery_completed={RECOVERY_COMPLETED} driver_qualified={RECOVERED["driver_activity_qualified"]} unavailable_queries={RECOVERED["unavailable_steady_queries"]}', flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Admission Boundaries
# Preserve failed native state consistency and incomplete scorer integration. Cross-family evaluation separation and a frozen detector protocol require their own evidence. GPU activity readings are operational telemetry, not radiation observations; this review neither repairs stale readings nor waives their qualification.

# %%
# Write a reproducible diagnostic verdict and retain all source digests.
assert all(digest(P)==SHA for P,SHA in SOURCES.items())
REPORT = {'schema':'g2_calibration_eligibility_review_v1', 'job':os.environ['SLURM_JOB_ID'], 'original_job':VERIFICATION['job'], 'recovery_job':RECOVERED['job'], 'checks':CHECKS, 'family':FAMILY, 'decisions':TEMPORAL['decisions'], 'roles':{K:{N:R[N] for N in ('steps','state_consistency_passed','sampled_safety_passed','inspection_steps','termination_reason')} for K,R in SAFETY['roles'].items()}, 'existing_admission_errors':ACCEPTANCE['integrity_errors'], 'missing_receipts':ACCEPTANCE['missing_receipts'], 'original_scheduler_state':ACCEPTANCE['scheduler_state'], 'driver_activity_qualified':RECOVERED['driver_activity_qualified'], 'unavailable_steady_queries':RECOVERED['unavailable_steady_queries'], 'sources':SOURCES, 'source_tree':VERIFICATION['source_tree'], 'implementation_sha256':digest(REPO/'benchmark/notebooks/g2_calibration_eligibility.py'), 'elapsed_s':time.monotonic()-STARTED, 'calibration_admitted':False, 'full_mission_accepted':False, 'qualification':'Receipt-level eligibility diagnosis; no detector fitting, raw state recomputation, sensor calibration, admission waiver or capture rerun'}
install(OUTPUT/'report.json', REPORT)
print(f'Eligibility complete decisions={REPORT["decisions"]} calibration_admitted={REPORT["calibration_admitted"]} failed_checks={[K for K,V in CHECKS.items() if not V]} elapsed_s={REPORT["elapsed_s"]} report={OUTPUT/"report.json"}', flush=True)
