# %% [markdown]
# # 1. Observation Evidence Export
# Retain observation-only windows from completed native receipts for later observability scoring. This CPU-only stage selects JSON receipt fields and hashes assets; it decodes no images and performs no tensor or scientific array computation.
#
# ## Contents
# - [1.1 Inputs & Export](#11-inputs--export)
# - [1.2 Native Correspondence](#12-native-correspondence)

# %% [markdown]
# ## 1.1 Inputs & Export
# #### 1.1.1 Completed Evidence
# Use a completed, audited native attempt. Prefix observations are useful inputs but never imply a complete flight, healthy calibration or measured observability.

# %%
# Resolve retained inputs and verify the scheduled metadata environment.
import json  # receipt bytes
import os  # configured paths
import sys  # isolated source imports
import time  # measured elapsed time
from pathlib import Path  # evidence paths
REPO = Path(os.environ['G2_OBSERVATION_REPO'])
ROOT = Path(os.environ['G2_OBSERVATION_OUTPUT'])
ATTEMPT = Path(os.environ['G2_OBSERVATION_ATTEMPT'])
INCOMPLETE = Path(os.environ['G2_OBSERVATION_INCOMPLETE'])
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE', 'full') != 'full':
    raise ValueError('Full scheduled receipt proof is required')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from observation_evidence import export, digest, load_json, write  # exact exporter
print(f'Observation proof job={os.environ["SLURM_JOB_ID"]} input={ATTEMPT} output={ROOT} stage=CPU_receipt_only', flush=True)

# %%
# Export every retained causal decision without copying truth into observations.
RECEIPT = export(ATTEMPT, ROOT/'observations')
print(f'Observation export roles={len(RECEIPT["roles"])} assets={RECEIPT["unique_rgb_assets"]} receipt={ROOT/"observations/receipt.json"}', flush=True)

# %% [markdown]
# ## 1.2 Native Correspondence
# #### 1.2.1 Actual Callback Agreement
# Compare exported latest-window values and masks with the actual native control callbacks. Verify content-addressed image bindings and input-field allowlists. Refuse an incomplete real flight and retain unknown observable times.

# %%
# Check independent native decisions and preserve the validation receipt.
CHECKED = 0
RESOLVER = load_json(ROOT/'observations/asset_resolver.json')
for ROLE, META in RECEIPT['roles'].items():
    CHANNELS = load_json(ATTEMPT/'run/native'/ROLE/'controls/result.json')['channels']['channels']
    RECORDS = [json.loads(line) for line in (ROOT/'observations'/META['path']).read_text().splitlines()]
    for INDEX, RECORD in enumerate(RECORDS):
        NATIVE = load_json(ATTEMPT/'run/native'/ROLE/'controls/decisions'/f'event_{INDEX}.json')
        if set(RECORD) != {'decision_ns', 'history_mask', 'observations'} or RECORD['decision_ns'] != NATIVE['epoch']['mission_ns']:
            raise ValueError('Observation routing or native decision time differs')
        for CHANNEL in CHANNELS:
            ACTUAL = RECORD['observations'][-1]['telemetry'][CHANNEL]
            if ACTUAL['valid'] != NATIVE['valid'] or ACTUAL['values'] != NATIVE['values']:
                raise ValueError('Observation differs from the actual native callback')
        for SLOT in RECORD['observations']:
            if SLOT is None:
                continue
            if set(SLOT) != {'rgb_sha256', 'rgb_valid', 'telemetry'}:
                raise ValueError('Observation contains extra fields')
            if SLOT['rgb_valid'] and SLOT['rgb_sha256'] not in RESOLVER:
                raise ValueError('Observation image has no retained resolver binding')
        CHECKED += 1
try:
    export(INCOMPLETE, ROOT/'incomplete-refused')
except ValueError as ERROR:
    if 'completed causal receipts' not in str(ERROR):
        raise
    REFUSAL = str(ERROR)
else:
    raise ValueError('Incomplete flight was accepted')
if RECEIPT['observable_ns'] is not None or RECEIPT['observability_measured'] or RECEIPT['scientific_acceptance']:
    raise ValueError('Input export must not claim measured observability')
PROOF = {'schema': 'g2_observation_export_proof_v1', 'job_id': os.environ['SLURM_JOB_ID'], 'implementation_sha256': digest(REPO/'benchmark/src/experiments/observation_evidence.py'), 'receipt_sha256': digest(ROOT/'observations/receipt.json'), 'checked_native_decisions': CHECKED, 'incomplete_refusal': REFUSAL, 'elapsed_s': time.monotonic()-STARTED, 'observability_measured': False}
write(ROOT/'proof.json', (json.dumps(PROOF, sort_keys=True)+'\n').encode())
print(f'Observation proof complete decisions={CHECKED} elapsed_s={PROOF["elapsed_s"]} evidence={ROOT/"proof.json"}', flush=True)
