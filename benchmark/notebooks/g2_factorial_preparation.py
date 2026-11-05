# %% [markdown]
# # 1. Factorial Preparation
# Audit existing enrolled conditions and prepare full-horizon requests. This CPU-only stage reads configuration JSON, publication metadata and hashes; it performs no rendering or tensor work and submits no native jobs.
#
# ## Contents
# - [1.1 Inputs & Audit](#11-inputs--audit)
# - [1.2 Retained Requests](#12-retained-requests)

# %% [markdown]
# ## 1.1 Inputs & Audit
# #### 1.1.1 Retained Cohort
# Preserve the paired family and original control plan. Keep measurement and launch eligibility separate from configuration preparation.

# %%
# Resolve explicit source and evidence locations.
import json  # source requests
import os  # configured paths
import sys  # local source imports
from pathlib import Path  # evidence locations
REPO = Path(os.environ['G2_FACTORIAL_REPO'])
COHORT = Path(os.environ['G2_FACTORIAL_COHORT'])
OUTPUT = Path(os.environ['G2_FACTORIAL_OUTPUT'])
CURRENT = Path(os.environ['G2_FACTORIAL_CURRENT_INDEX'])
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE', 'full') != 'full':
    raise ValueError('Scheduled full metadata proof is required')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from factorial_preparation import prepare  # exact metadata preparation
print(f'Factorial audit job={os.environ["SLURM_JOB_ID"]} cohort={COHORT} output={OUTPUT}', flush=True)

# %%
# Prepare each condition selected from the actual factorial plan.
REPORT = prepare(COHORT, OUTPUT, CURRENT)
print(f'Factorial requests={json.dumps(REPORT, sort_keys=True)}', flush=True)

# %% [markdown]
# ## 1.2 Retained Requests
# #### 1.2.1 Launch Boundaries
# Inspect per-case factors, event-end expectations and remaining launch prerequisites. Preparation does not establish accepted dynamics, observability or a measured operating point.

# %%
# Verify each request retains the common family and complete event horizon.
for CASE, REF in REPORT['requests'].items():
    REQUEST = json.loads((OUTPUT/REF['path']).read_bytes())
    if REQUEST['submission_ready'] or REQUEST['condition']['family_id'] != REPORT['family_id'] or REQUEST['event_end_ns'] >= REQUEST['horizon_ns']:
        raise ValueError('Factorial preparation changed acceptance or family boundaries')
    print(f'Case={CASE} factors={REQUEST["factors"]} event_end_ns={REQUEST["event_end_ns"]} horizon_ns={REQUEST["horizon_ns"]} blockers={REQUEST["blockers"]}', flush=True)
print(f'Factorial metadata proof complete output={OUTPUT} jobs_submitted={REPORT["jobs_submitted"]}', flush=True)
