# %% [markdown]
# # 1. Event Window Result Verification
# Verify the completed native event windows against scheduler accounting, source hashes and executed acceptance receipts. This CPU metadata job hashes files and inspects JSON without decoding images or using tensor operations. Preserve the original attempts and export a separate review snapshot.
#
# ## Contents
# - [1.1 Inputs](#11-inputs)
# - [1.2 Results](#12-results)
# - [1.3 Reuse & Refusals](#13-reuse--refusals)
# - [1.4 Findings](#14-findings)

# %% [markdown]
# ## 1.1 Inputs
# #### 1.1.1 Completed Run Selection
# Select recorded jobs explicitly and require a scheduled full-mode verification.

# %%
# Resolve the supplied evidence selection and implementation.
import os  # execution parameters
from pathlib import Path  # evidence paths
import sys  # personal source imports
import time  # elapsed time
REPO = Path(os.environ['G2_EVENT_RESULT_REPO']).resolve()
CONFIG = Path(os.environ['G2_EVENT_RESULT_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_EVENT_RESULT_OUTPUT']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or RUN_MODE != 'full':
    raise ValueError('Result proof requires a scheduled full-mode verification')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from event_window_results import collect, digest, load, write  # bound result verification
print(f'Event result job={os.environ["SLURM_JOB_ID"]} config={CONFIG} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 1.2 Results
# #### 1.2.1 Native Bytes & Acceptance
# Require successful scheduler steps, matching receipt hashes, complete event coverage and executed notebooks. Retain the source mission and calibration qualifications.

# %%
# Verify every selected completed case and retain separate proof snapshots.
RESULT = collect(CONFIG, OUTPUT)
print(f'Event results accepted={RESULT["all_events_accepted"]} cases={list(RESULT["cases"])} elapsed_s={time.monotonic()-STARTED}', flush=True)

# %% [markdown]
# ## 1.3 Reuse & Refusals
# #### 1.3.1 Repeatable Collection & Input Protection
# Verify reuse of the exact completed snapshot. Exercise refusal of an output directory inside a real native attempt before any file is created.

# %%
# Confirm stable reuse and reject overlap with actual native evidence.
BEFORE = digest(OUTPUT/'receipt.json')
REUSED = collect(CONFIG, OUTPUT)
if REUSED != RESULT or digest(OUTPUT/'receipt.json') != BEFORE:
    raise ValueError('Repeated result collection changed its proof')
SELECTION = load(CONFIG)
ATTEMPT = Path(next(iter(SELECTION.values()))['attempt'])
FORBIDDEN = ATTEMPT/'event-result-overlap-proof'
if FORBIDDEN.exists():
    raise ValueError('Overlap refusal requires an absent target')
try:
    collect(CONFIG, FORBIDDEN)
except ValueError as ERROR:
    if str(ERROR) != 'Review output must be separate from native attempts':
        raise
    REFUSAL = {'error': str(ERROR), 'path': str(FORBIDDEN), 'created': FORBIDDEN.exists()}
else:
    raise ValueError('Collector accepted an overlapping native output')
if REFUSAL['created']:
    raise ValueError('Refused collector changed the native attempt')
print(f'Result reuse passed receipt_sha256={BEFORE} overlap_refusal={REFUSAL}', flush=True)

# %% [markdown]
# ## 1.4 Findings
# #### 1.4.1 Bounded Event Acceptance
# Report the source-derived event coverage and preserve unfinished mission, calibration and observability work. This review does not render, infer, submit GPU work or seal a release.

# %%
# Retain the verification outcome and display the measured findings.
for CASE, ROW in RESULT['cases'].items():
    print(f'Case={CASE} job={ROW["job"]} elapsed_s={ROW["elapsed_s"]} steps_per_arm={ROW["native_steps_per_arm"]} model_calls={ROW["model_calls"]} roles={ROW["roles"]}', flush=True)
write(OUTPUT/'verification.json', {'job': os.environ['SLURM_JOB_ID'], 'receipt_sha256': digest(OUTPUT/'receipt.json'), 'repeat_verified': True, 'overlap_refusal': REFUSAL, 'elapsed_s': time.monotonic()-STARTED, 'gpu_submitted': False})
print(f'Event result proof complete verification={OUTPUT/"verification.json"} elapsed_s={time.monotonic()-STARTED}', flush=True)
