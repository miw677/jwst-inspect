# %% [markdown]
# # 1. Event Window Sizing
# Derive full-fidelity event-window probe lengths and grants from completed case-specific measurements. This CPU metadata stage reads receipts, file hashes and retained scheduler/telemetry records; it performs no image or tensor work.
#
# ## Contents
# - [1.1 Measurement Inputs](#11-measurement-inputs)
# - [1.2 Sizing Results](#12-sizing-results)

# %% [markdown]
# ## 1.1 Measurement Inputs
# #### 1.1.1 Source Identity
# Require successful measured runs bound to the selected condition and unchanged native source.

# %%
# Read scheduled metadata inputs.
import json  # case mapping
import os  # supplied paths
import sys  # local imports
from pathlib import Path  # evidence paths
REPO = Path(os.environ['G2_EVENT_REPO'])
COHORT = Path(os.environ['G2_EVENT_COHORT'])
OUTPUT = Path(os.environ['G2_EVENT_OUTPUT'])
PROBES = json.loads(os.environ['G2_EVENT_PROBES'])
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE','full') != 'full':
    raise ValueError('Scheduled full metadata proof is required')
sys.path.insert(0,str(REPO/'benchmark/src/experiments'))
from event_window_plan import prepare, write  # exact sizing implementation
print(f'Event sizing job={os.environ["SLURM_JOB_ID"]} cases={list(PROBES)} output={OUTPUT}',flush=True)

# %%
# Derive every requested condition without submitting GPU work.
REPORTS = {case:prepare(COHORT,case,probe,OUTPUT/case) for case,probe in PROBES.items()}
print(f'Event-window sizing complete cases={list(REPORTS)}',flush=True)

# %% [markdown]
# ## 1.2 Sizing Results
# #### 1.2.1 Coverage & Grant Checks
# Keep estimates separate from observed event coverage. A changed grant requires its own confirmation measurement.

# %%
# Retain the per-case sizing results and explicit next prerequisites.
for CASE, REPORT in REPORTS.items():
    if REPORT['submitted'] or REPORT['target_ns'] <= REPORT['event_end_ns'] or REPORT['target_ns'] >= REPORT['declared_horizon_ns']:
        raise ValueError('Sizing altered execution or coverage boundaries')
    print(f'Case={CASE} steps={REPORT["probe_steps"]} expected_total_s={REPORT["expected_total_s"]} shards={REPORT["selected_shards"]} blockers={REPORT["blockers"]}',flush=True)
write(OUTPUT/'summary.json',{'schema':'g2_event_window_sizing_proof_v1','job_id':os.environ['SLURM_JOB_ID'],'cases':REPORTS,'gpu_submitted':False,'event_coverage_verified':False})
print(f'Event sizing proof={OUTPUT/"summary.json"}',flush=True)
