# %% [markdown]
# # 1. Event Window Preparation Review
# Audit retained factorial sizing evidence against the intended checkout and installed scheduler helpers. Keep historical estimates distinct from current operating points. This CPU metadata stage performs file hashing, JSON checks and scheduler queries without decoding images or using a GPU.
#
# ## Contents
# - [1.1 Inputs](#11-inputs)
# - [1.2 Case Reviews](#12-case-reviews)
# - [1.3 Launch Refusals](#13-launch-refusals)
# - [1.4 Findings](#14-findings)

# %% [markdown]
# ## 1.1 Inputs
# #### 1.1.1 Current Source & Retained Evidence
# Require a scheduled full-mode audit with explicit report and launch selections.

# %%
# Resolve the supplied review configuration.
import os  # execution configuration
from pathlib import Path  # evidence paths
import sys  # local imports
import time  # phase timing
REPO = Path(os.environ['G2_EVENT_REVIEW_REPO']).resolve()
RUNTIME_REPO = Path(os.environ.get('G2_EVENT_REVIEW_RUNTIME_REPO', str(REPO))).resolve()
CONFIG = Path(os.environ['G2_EVENT_REVIEW_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_EVENT_REVIEW_OUTPUT']).resolve()
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE', 'full') != 'full':
    raise ValueError('Scheduled full metadata proof is required')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from event_window_review import review, load, write  # complete preparation audit
from event_window_launch import prepare  # real launcher refusal
print(f'Event preparation job={os.environ["SLURM_JOB_ID"]} repo={REPO} config={CONFIG} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 1.2 Case Reviews
# #### 1.2.1 Integrity, Source & Preflight
# Re-evaluate copied preflight records so original evidence stays unchanged. Retain every source difference and the live helper output.

# %%
# Audit every explicitly selected condition.
RESULT = review(RUNTIME_REPO, CONFIG, OUTPUT)
print(f'Event reviews complete cases={list(RESULT["cases"])} elapsed_s={time.monotonic()-STARTED}', flush=True)

# %% [markdown]
# ## 1.3 Launch Refusals
# #### 1.3.1 Source & Scheduler Refusals
# Exercise the actual launcher on refused cases. Stale source must fail before attempt allocation; scheduler refusal must retain its diagnostics without a submission identity. Passing plans are reviewed without submitting work.

# %%
# Verify actual source and scheduler refusals without submitting GPU work.
REFUSALS = []
for CASE, ROW in RESULT['cases'].items():
    if ROW['source_matches']:
        if ROW['plan_passed']:
            print(f'Passing plan retained case={CASE} submitted=False', flush=True)
            continue
        ATTEMPT = prepare(ROW['report']['path'], RUNTIME_REPO)
        STATUS = load(ATTEMPT/'launch-status.json')
        DIAGNOSTIC = load(ATTEMPT/'configuration/plan-result.json')
        if STATUS['scheduler_plan_passed'] or STATUS['preflight_passed'] is not None or STATUS['submitted'] or DIAGNOSTIC['returncode'] != 2:
            raise ValueError('Scheduler refusal status differs from the real helper outcome')
        if any((ATTEMPT/NAME).exists() for NAME in ('submission.json', 'launch-identity.json', 'job_id.txt', 'enrollment', 'run')):
            raise ValueError('Refused scheduler plan produced submittable or scientific artifacts')
        REFUSALS.append({'case': CASE, 'stage': 'scheduler', 'rejected': True, 'attempt': str(ATTEMPT), 'diagnostic': DIAGNOSTIC})
        print(f'Scheduler launch rejected case={CASE} attempt={ATTEMPT} submitted=False', flush=True)
        continue
    PARENT = Path(ROW['prior_attempt']).parent
    BEFORE = set(PARENT.iterdir())
    try:
        prepare(ROW['report']['path'], RUNTIME_REPO)
    except ValueError as ERROR:
        if 'Current native source differs from measurement:' not in str(ERROR):
            raise
        REFUSALS.append({'case': CASE, 'stage': 'source', 'rejected': True, 'error': str(ERROR)})
    else:
        raise ValueError('Launcher accepted stale measurement')
    if set(PARENT.iterdir()) != BEFORE:
        raise ValueError('Stale launcher allocated an attempt before refusing')
    print(f'Stale launch rejected case={CASE} producer_directory_unchanged=True', flush=True)
write(OUTPUT/'refusals.json', REFUSALS)

# %% [markdown]
# ## 1.4 Findings
# #### 1.4.1 Next Measurements
# Preserve fidelity and obtain a current same-case probe before sizing long execution. No historical estimate establishes a current allocation or event-window acceptance.

# %%
# Report preparation outcomes and retained evidence.
for CASE, ROW in RESULT['cases'].items():
    print(f'Case={CASE} steps={ROW["coverage_target"]["probe_steps"]} historical_shards={ROW["historical_estimate"]["selected_shards"]} memory_capacity={ROW["memory_capacity"]} blockers={ROW["blockers"]}', flush=True)
write(OUTPUT/'verification.json', {'schema': 'g2_event_window_preparation_proof_v1', 'job_id': os.environ['SLURM_JOB_ID'], 'cases': len(RESULT['cases']), 'stale_source_refusals': sum(R['stage'] == 'source' for R in REFUSALS), 'scheduler_refusals': sum(R['stage'] == 'scheduler' for R in REFUSALS), 'elapsed_s': time.monotonic()-STARTED, 'gpu_submitted': False, 'event_coverage_verified': False})
print(f'Event preparation complete receipt={OUTPUT/"verification.json"} elapsed_s={time.monotonic()-STARTED}', flush=True)
