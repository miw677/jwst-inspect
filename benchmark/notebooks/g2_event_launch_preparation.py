# %% [markdown]
# # 1. Event Launch Preparation
# Prepare event-window attempts from retained case-specific sizing reports for G2-16 and G2-18. This CPU stage reads metadata, hashes and scheduler plans only; native capture remains a separate GPU notebook.
#
# ## Contents
# - [1.1 Inputs](#11-inputs)
# - [1.2 Launch Gates](#12-launch-gates)

# %% [markdown]
# ## 1.1 Inputs
# #### 1.1.1 Retained Measurements
# Bind each attempt to the measured native implementation and preserve failed preflight verdicts.

# %%
# Read the scheduled preparation configuration.
import json  # report paths
import os  # run configuration
import sys  # local source imports
from pathlib import Path  # retained artifacts
REPO = Path(os.environ['G2_EVENT_REPO'])
REPORTS = json.loads(os.environ['G2_EVENT_REPORTS'])
OUTPUT = Path(os.environ['G2_EVENT_OUTPUT'])
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE','full') != 'full':
    raise ValueError('Scheduled full metadata proof is required')
sys.path.insert(0,str(REPO/'benchmark/src/experiments'))
from event_window_launch import prepare  # measured notebook preparation
from full_flight_launch import load, write, digest, check_submission  # submission guards
print(f'Preparation job={os.environ["SLURM_JOB_ID"]} reports={REPORTS} output={OUTPUT}',flush=True)

# %%
# Prepare real attempts without submitting their GPU work.
ATTEMPTS = {}
for REPORT in REPORTS:
    ATTEMPT = prepare(REPORT)
    STATUS = load(ATTEMPT/'launch-status.json')
    ATTEMPTS[STATUS['case']] = str(ATTEMPT)
    write(OUTPUT/'attempts.json',ATTEMPTS)
    print(f'Prepared case={STATUS["case"]} status={STATUS} attempt={ATTEMPT}',flush=True)

# %% [markdown]
# ## 1.2 Launch Gates
# #### 1.2.1 Submission Refusals
# Verify that a failed real preflight cannot pass the standard submission guard. Keep event coverage pending until the GPU notebook runs.

# %%
# Verify admissible recipes and real blocked attempts.
RESULTS = {}
for CASE, NAME in ATTEMPTS.items():
    ATTEMPT = Path(NAME)
    STATUS = load(ATTEMPT/'launch-status.json')
    if STATUS['preflight_passed']:
        check_submission(ATTEMPT)
    else:
        if (ATTEMPT/'submission.json').exists() or (ATTEMPT/'launch-identity.json').exists():
            raise ValueError('Blocked preflight exposed a submittable recipe')
        try:
            check_submission(ATTEMPT)
        except ValueError as ERROR:
            if str(ERROR) != 'Event-window GPU preflight did not pass; submission refused':
                raise
            print(f'Blocked submission refused case={CASE} reason={ERROR}',flush=True)
        else:
            raise ValueError('Failed preflight was accepted')
    RESULTS[CASE] = {'attempt':NAME,'status':STATUS,'status_sha256':digest(ATTEMPT/'launch-status.json'),'verdict':load(ATTEMPT/'configuration/preflight-result.json')}
write(OUTPUT/'summary.json',{'schema':'g2_event_launch_preparation_proof_v1','job_id':os.environ['SLURM_JOB_ID'],'cases':RESULTS,'gpu_submitted':False,'event_coverage_verified':False})
print(f'Preparation proof={OUTPUT/"summary.json"} cases={list(RESULTS)} gpu_submitted={False}',flush=True)
