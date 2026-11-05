# %% [markdown]
# # 1. G2-18 Healthy Recovery Admission
# Verify retained healthy trajectory and recovery identities without replaying captures. Use a CPU allocation for receipt metadata, scheduler checks and file hashes only. Preserve every scientific refusal.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Admission](#3-admission)
# - [4. Findings](#4-findings)
# - [5. Factorial Regression](#5-factorial-regression)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Original & Continuation
# Bind the attempt and separate recovery; use a fresh output location.

# %%
# Configure the retained evidence and current admission implementation.
import json  # retained output
import os  # declared parameters
from pathlib import Path  # input roots
import sys  # personal source
import time  # elapsed measurement
REPO = Path(os.environ['G2_HEALTHY_REPO'])
ATTEMPT = Path(os.environ['G2_HEALTHY_ATTEMPT'])
RECOVERY = Path(os.environ['G2_HEALTHY_RECOVERY'])
OUTPUT = Path(os.environ['G2_HEALTHY_OUTPUT'])
PRIOR = Path(os.environ['G2_HEALTHY_PRIOR_ADMISSION'])
STATE_REVIEW = os.environ.get('G2_HEALTHY_STATE_REVIEW')
STARTED = time.monotonic()
sys.path.insert(0,str(REPO/'benchmark/src/experiments'))
from observation_evidence import export  # actual downstream admission path
from healthy_recovery_admission import REQUIRED  # exact healthy gates
print(f'Healthy admission job={os.environ["SLURM_JOB_ID"]} attempt={ATTEMPT} recovery={RECOVERY} output={OUTPUT}',flush=True)

# %% [markdown]
# ## 3. Admission
# #### 3.1 Preserve The Actual Verdict
# Exercise the observation exporter with the real retained recovery. An admission refusal is evidence, not a successful detector calibration.

# %%
# Retain failed admission reports and refuse unexpected exporter errors.
REFUSAL = None
try:
    EXPORTED = export(ATTEMPT,OUTPUT,recovery=RECOVERY,state_review=STATE_REVIEW)
except ValueError as ERROR:
    REFUSAL = str(ERROR)
    if not REFUSAL.startswith('Healthy recovery is not admitted:'):
        raise
REPORT = json.loads((OUTPUT/'acceptance/report.json').read_text())
for ROW in REPORT['gates']:
    print(f'Healthy admission gate={ROW["gate"]} status={ROW["status"]} detail={ROW["detail"]}',flush=True)
print(f'Healthy admission errors={REPORT["integrity_errors"]} refusal={REFUSAL}',flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Recovery Is Not Calibration
# Preserve original scheduler failure and native state consistency. A supported recovery cannot upgrade a failed scientific gate, repair old GPU telemetry or authorize threshold fitting.

# %%
# Confirm that the exporter follows the complete gate conjunction.
STATUSES = {R['gate']:R['status'] for R in REPORT['gates']}
EXPECTED = not REPORT['integrity_errors'] and all(STATUSES.get(K)=='passed' for K in REQUIRED)
assert REPORT['healthy_trajectory_verified']==EXPECTED
assert (REFUSAL is None)==EXPECTED
if STATE_REVIEW is not None:
    assert EXPECTED and EXPORTED['healthy_trajectory_verified'] is True
assert REPORT['calibration_admitted'] is False and REPORT['full_flight_verified'] is False
FINDINGS = {'job':os.environ['SLURM_JOB_ID'],'healthy_trajectory_verified':EXPECTED,'export_refused':REFUSAL is not None,'failed_gates':[K for K in REQUIRED if STATUSES.get(K)!='passed'],'elapsed_s':time.monotonic()-STARTED}
TEMPORARY = OUTPUT/'findings.tmp'
TEMPORARY.write_text(json.dumps(FINDINGS,sort_keys=True)+'\n'); TEMPORARY.replace(OUTPUT/'findings.json')
print(f'Healthy recovery findings={FINDINGS}',flush=True)

# %% [markdown]
# ## 5. Factorial Regression
# #### 5.1 Retained Admission Refusals
# Reassess the real historical factorial inputs and require unchanged leakage and incomplete-horizon refusals.

# %%
# Exercise the existing scorer with retained real observation exports.
from observability_admission import assess  # unchanged factorial boundaries
REGRESSIONS = []
for SOURCE in sorted(PRIOR.glob('*/report.json')):
    PREVIOUS = json.loads(SOURCE.read_text())
    CURRENT = assess([R['root'] for R in PREVIOUS['inputs']['calibration']], [R['root'] for R in PREVIOUS['inputs']['evaluation']], PREVIOUS['modality'], OUTPUT/'regression'/SOURCE.parent.name)
    assert CURRENT['input_admitted']==PREVIOUS['input_admitted']
    assert CURRENT['reasons']==PREVIOUS['reasons']
    assert CURRENT['integrity_errors']==PREVIOUS['integrity_errors']
    REGRESSIONS.append(str(SOURCE))
    print(f'Factorial regression source={SOURCE} unchanged={True}',flush=True)
assert REGRESSIONS
print(f'Factorial regression reports={len(REGRESSIONS)} elapsed_s={time.monotonic()-STARTED}',flush=True)
