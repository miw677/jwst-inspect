# %% [markdown]
# # 1. Native Schema Cache Comparison
# Compare matched unprofiled native prefixes for G2-16 and G2-18. This CPU report reads receipts, telemetry file hashes and scheduler records only; it performs no image or tensor computation.
#
# ## Contents
# - [1.1 Inputs](#11-inputs)
# - [1.2 Accepted Output Comparison](#12-accepted-output-comparison)

# %% [markdown]
# ## 1.1 Inputs
# #### 1.1.1 Completed Attempts
# Require successful executed notebooks and unchanged evidence for both cache settings.

# %%
# Resolve the recorded baseline and candidate attempts.
import os  # run configuration
import sys  # source imports
from pathlib import Path  # evidence paths
REPO = Path(os.environ['G2_CACHE_REPO'])
BASELINE = Path(os.environ['G2_CACHE_BASELINE_ATTEMPT'])
CANDIDATE = Path(os.environ['G2_CACHE_CANDIDATE_ATTEMPT'])
OUTPUT = Path(os.environ['G2_CACHE_OUTPUT'])
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE','full') != 'full':
    raise ValueError('Scheduled full metadata comparison required')
sys.path.insert(0,str(REPO/'benchmark/src/experiments'))
from validator_cache_report import compare  # accepted native output census
print(f'Native cache comparison job={os.environ["SLURM_JOB_ID"]} baseline={BASELINE} candidate={CANDIDATE}',flush=True)

# %%
# Persist matched throughput and complete evidence identities.
SUMMARY = compare(BASELINE,CANDIDATE,OUTPUT)
print(f'Comparison equivalent={SUMMARY["accepted_prefix_equivalent"]} native_speedup={SUMMARY["native_speedup"]} scheduler_speedup={SUMMARY["scheduler_speedup"]}',flush=True)

# %% [markdown]
# ## 1.2 Accepted Output Comparison
# #### 1.2.1 Qualification Boundary
# Require identical capture hashes and native telemetry before treating this prefix as equivalent. A single matched pair cannot establish a throughput plateau or event-window acceptance.

# %%
# Confirm the concrete equivalence result without upgrading long-run acceptance.
if not SUMMARY['accepted_prefix_equivalent']:
    raise ValueError('Captured observations or native telemetry differ; inspect before adopting the optimization')
print(f'Accepted decisions={SUMMARY["candidate"]["decisions"]} baseline_s={SUMMARY["baseline"]["scheduler_s"]} candidate_s={SUMMARY["candidate"]["scheduler_s"]} hits={SUMMARY["candidate"]["cache_hits"]} misses={SUMMARY["candidate"]["cache_misses"]} evidence={OUTPUT/"summary.json"} long_run_qualified={SUMMARY["long_run_preflight_qualified"]}',flush=True)
