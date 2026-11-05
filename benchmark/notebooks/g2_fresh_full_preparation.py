# %% [markdown]
# # 1. Fresh Full Trajectory Preparation
# Verify current onset measurements against the qualified operating point before preparing the complete trajectory. This CPU metadata stage hashes retained files and checks receipts and scheduler accounting; it performs no image, tensor or dataframe computation.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Fresh Confirmation](#3-fresh-confirmation)
# - [4. Full Preparation](#4-full-preparation)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Source & Evidence
# Bind the retained operating-point ladder and the fresh onset attempt.

# %%
# Resolve the scheduled receipt audit and refuse reused output.
import argparse  # launcher arguments
import json  # receipt parsing
import os  # declared inputs
from pathlib import Path  # artifact paths
import sys  # implementation imports
import time  # elapsed measurement
REPO = Path(os.environ['G2_FULL_PREP_REPO']).resolve()
ROOT = Path(os.environ['G2_FULL_PREP_ROOT']).resolve()
ONSET = Path(os.environ['G2_FULL_PREP_ONSET']).resolve()
LADDER = Path(os.environ['G2_FULL_PREP_LADDER']).resolve()
COHORT = Path(os.environ['G2_FULL_PREP_COHORT']).resolve()
STARTED = time.monotonic()
if os.environ.get('RUN_MODE', 'full') != 'full' or not os.environ.get('SLURM_JOB_ID'):
    raise ValueError('Preparation requires a scheduled full-mode metadata audit')
sys.path[:0] = [str(REPO/'benchmark/src/experiments'), str(REPO/'benchmark/src/temporal')]
from full_flight_launch import prepare_attempt, check_submission, load, write, digest  # production launcher
from factorial_activity_admission import point  # native identity and telemetry qualification
BOUND = load(LADDER)
if not BOUND['eligible']:
    raise ValueError('Retained operating-point ladder is not eligible')
MEMORY = Path(BOUND['selected'])
OUTPUT = ROOT/'result'
OUTPUT.mkdir()
print(f'Preparation audit job={os.environ["SLURM_JOB_ID"]} onset={ONSET} selected={MEMORY} ladder={LADDER} stage=CPU_metadata_only', flush=True)

# %% [markdown]
# ## 3. Fresh Confirmation
# #### 3.1 Activity, Identity & Conservative Sizing
# Verify the fresh native file inventory, executed notebook, scheduler success and effective thread count. Permit only the declared longer onset prefix and required onset audit when comparing its inputs with the selected ladder point.

# %%
# Compare independently verified measurements before creating any long-run plan.
FRESH, FRESH_ID = point(ONSET, OUTPUT/'fresh')
SELECTED, SELECTED_ID = point(MEMORY, OUTPUT/'selected')
for IDENTITY in (FRESH_ID, SELECTED_ID):
    IDENTITY['settings'].pop('probe_steps')
    IDENTITY['environment'].pop('G2_CONTROL_REQUIRE_ONSET')
CHECKS = {
    'same_workload_except_prefix_and_onset_audit': FRESH_ID == SELECTED_ID,
    'same_selected_threads': FRESH['value'] == SELECTED['value'],
    'fresh_activity_qualified': FRESH['activity']['qualified'],
    'selected_activity_qualified': SELECTED['activity']['qualified'],
    'fresh_peak_within_selected': FRESH['activity']['peak_process_vram_mib'] <= SELECTED['activity']['peak_process_vram_mib'],
    'fresh_rate_within_selected': FRESH['throughput'] >= SELECTED['throughput'],
    'all_onsets_crossed': load(ONSET/'run/controls-audit/summary.json')['all_onsets_crossed'],
}
write(OUTPUT/'confirmation.json', {'checks':CHECKS, 'fresh':FRESH, 'selected':SELECTED, 'ladder':{'path':str(LADDER),'sha256':digest(LADDER)}})
print(f'Fresh confirmation checks={CHECKS} fresh_rate={FRESH["throughput"]} selected_rate={SELECTED["throughput"]} fresh_peak_mib={FRESH["activity"]["peak_process_vram_mib"]} selected_peak_mib={SELECTED["activity"]["peak_process_vram_mib"]}', flush=True)
if not all(CHECKS.values()):
    raise ValueError('Fresh confirmation requires investigation before long-run preparation')

# %% [markdown]
# ## 4. Full Preparation
# #### 4.1 Enrollment & Submission Checks
# Prepare the complete declared horizon and repeat the production submission checks. Keep the long run unsubmitted and retain the resulting measured plan.

# %%
# Build a fresh full attempt and check all bound inputs without executing native capture.
CASE = load(ONSET/'enrollment/enrollment.json')['controls']['case']
ARGS = argparse.Namespace(onset=ONSET, memory_probe=MEMORY, prior_sizing=MEMORY/'configuration/sizing.json', cohort=COHORT, output_parent=COHORT/CASE, case=CASE, bottleneck_attempt=[Path(p['root']) for p in BOUND['points']])
ATTEMPT = prepare_attempt(ARGS)
SPEC = check_submission(ATTEMPT)
if check_submission(ATTEMPT) != SPEC:
    raise ValueError('Repeated submission checks changed the plan')
SIZE = load(ATTEMPT/'configuration/sizing.json')
MEASURED = load(ATTEMPT/'configuration/measurement.json')
if SIZE['probe_steps']['value'] is not None or int(SPEC['environment']['G2_NATIVE_TASK_THREADS']) != SELECTED['value'] or (ATTEMPT/'job_id.txt').exists() or (ATTEMPT/'run/native').exists():
    raise ValueError('Prepared full horizon or unsubmitted state differs')
RECEIPT = {'schema':'g2_fresh_full_preparation_v1', 'job':os.environ['SLURM_JOB_ID'], 'attempt':str(ATTEMPT), 'submitted':False, 'checks':CHECKS, 'threads':SELECTED['value'], 'full_declared_decisions':MEASURED['full_declared_decisions'], 'expected_native_wall_s':SPEC['expected_native_wall_s'], 'scheduler_limit_minutes':SPEC['scheduler_limit_minutes'], 'confirmation_sha256':digest(OUTPUT/'confirmation.json'), 'launch_identity_sha256':digest(ATTEMPT/'launch-identity.json'), 'elapsed_s':time.monotonic()-STARTED}
write(OUTPUT/'receipt.json', RECEIPT)
print(f'Full preparation complete receipt={OUTPUT/"receipt.json"} result={RECEIPT}', flush=True)
