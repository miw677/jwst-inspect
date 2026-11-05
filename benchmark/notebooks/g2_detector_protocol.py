# %% [markdown]
# # 1. G2-18 Detector Protocol Freeze
# Check receipt-bound lineage and image identities before fitting a development radiation reference. Use CPU scheduling for metadata and hashes only; do not decode images or compute detector scores.
#
# ## Contents
# - [2. Inputs](#2-inputs)
# - [3. Separation & Freeze](#3-separation--freeze)
# - [4. Findings](#4-findings)

# %% [markdown]
# ## 2. Inputs
# #### 2.1 Declared Evidence
# Preserve split assignments and every factorial condition. Require complete valid history and declare the empirical tail before fitting.

# %%
# Read declared metadata inputs and protocol parameters.
import json  # evidence contracts
import os  # run parameters
from pathlib import Path  # retained paths
import sys  # personal source
import time  # runtime
REPO = Path(os.environ['G2_PROTOCOL_REPO'])
INPUTS = json.loads(Path(os.environ['G2_PROTOCOL_INPUTS']).read_text())
OUTPUT = Path(os.environ['G2_PROTOCOL_OUTPUT'])
ALPHA = float(os.environ.get('G2_PROTOCOL_TAIL_PROBABILITY', '0.01'))
CHANNEL = os.environ.get('G2_PROTOCOL_CHANNEL', 'radiation_count_rate_proxy')
ALIGNMENT = Path(os.environ['G2_PROTOCOL_ALIGNMENT'])
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from detector_protocol_freeze import freeze, verify  # metadata checks
from radiation_scores import protocol, checked_admission  # production guards
print(f'Protocol start job={os.environ["SLURM_JOB_ID"]} alpha={ALPHA} channel={CHANNEL} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 3. Separation & Freeze
# #### 3.1 Preserve Acceptance Refusals
# Check exact image hashes and causal ancestry across purposes. Paired conditions remain one family; development assignments never become held-out test evidence.

# %%
# Freeze the reference without computing or tuning a threshold.
RESULT = freeze(INPUTS['calibration'], INPUTS['evaluation'], OUTPUT, ALPHA, CHANNEL, ALIGNMENT)
SPEC, DIGEST = protocol(OUTPUT/'protocol.json')
ADMISSION = json.loads((OUTPUT/'report.json').read_text())
verify(SPEC, ADMISSION['inputs'])
print(f'Protocol sha256={DIGEST} findings={json.dumps(RESULT, sort_keys=True)}', flush=True)

# %% [markdown]
# ## 4. Findings
# #### 4.1 Production Gate
# Exercise the scoring admission on the complete retained factorial set. Preserve incomplete trajectories as refusals, without reducing the evaluation set.

# %%
# Read back the production gate and retain its exact refusal.
REFUSAL = None
try:
    checked_admission(OUTPUT/'report.json')
except ValueError as ERROR:
    REFUSAL = str(ERROR)
assert (REFUSAL is None) == ADMISSION['input_admitted']
print(f'Protocol frozen={DIGEST} threshold_fitted=False scientific_acceptance=False refusal={REFUSAL} reasons={ADMISSION["reasons"]} elapsed_s={time.monotonic()-STARTED}', flush=True)
