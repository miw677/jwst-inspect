# %% [markdown]
# # 1. Native Function Profile
# Audit a completed instrumented native run for G2-16 and G2-18. Read function timings, phase timestamps and receipts only; this CPU notebook opens no images, tensors or mesh data.
#
# ## Contents
# - [1.1 Inputs](#11-inputs)
# - [1.2 Timing Evidence](#12-timing-evidence)

# %% [markdown]
# ## 1.1 Inputs
# #### 1.1.1 Completed Native Evidence
# Require successful native accounting and valid recorded-state, temporal and control-count audits before reporting timings.

# %%
# Resolve the retained profile and reporting configuration.
import os  # run configuration
import sys  # source imports
import csv  # complete function table
from pathlib import Path  # evidence paths
REPO = Path(os.environ['G2_PROFILE_REPO'])
ATTEMPT = Path(os.environ['G2_PROFILE_ATTEMPT'])
OUTPUT = Path(os.environ['G2_PROFILE_REPORT'])
DISPLAY_ROWS = int(os.environ.get('G2_PROFILE_DISPLAY_ROWS','20'))
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE','full') != 'full' or DISPLAY_ROWS <= 0:
    raise ValueError('Scheduled full report and positive display count required')
sys.path.insert(0,str(REPO/'benchmark/src/experiments'))
from native_profile_report import analyze  # retained native timing audit
print(f'Profile analysis job={os.environ["SLURM_JOB_ID"]} attempt={ATTEMPT} output={OUTPUT}',flush=True)

# %%
# Persist every function and step timing with source hashes.
SUMMARY = analyze(ATTEMPT,OUTPUT)
print(f'Profile summary={SUMMARY}',flush=True)

# %% [markdown]
# ## 1.2 Timing Evidence
# #### 1.2.1 Function Costs
# Display the largest self-time entries; retain every row in CSV. Cumulative function times overlap and must not be added together. Profiling overhead prevents these timings from qualifying an operating point.

# %%
# Show actionable main-thread timings and their explicit scope.
with (OUTPUT/'functions.csv').open() as STREAM:
    FUNCTIONS = list(csv.DictReader(STREAM))
for ROW in sorted(FUNCTIONS,key=lambda row:float(row['self_s']),reverse=True)[:DISPLAY_ROWS]:
    print(f'Function={ROW["function"]} self_s={ROW["self_s"]} cumulative_s={ROW["cumulative_s"]} calls={ROW["total_calls"]} source={ROW["file"]}:{ROW["line"]}',flush=True)
print(f'Complete functions={OUTPUT/"functions.csv"} phases={OUTPUT/"phases.csv"} summary={OUTPUT/"summary.json"} qualification={SUMMARY["operating_point_qualified"]}',flush=True)
