# %% [markdown]
# # 1. Temporal Delivery Supplement
# Prepare the original temporal handoff, new observable-time results and clean-recipient proof for standard PDF export and additive sealed custody. Preserve every original artifact and distinguish measured findings from pending visibility or delivery claims.
#
# ## Contents
# - [2. Inputs & Scope](#2-inputs--scope)
# - [3. Evidence Inventory](#3-evidence-inventory)
# - [4. Findings & Delivery](#4-findings--delivery)

# %% [markdown]
# ## 2. Inputs & Scope
# #### 2.1 Metadata-Only Allocation
# Read JSON metadata, scheduler accounting and streaming file hashes. Use a CPU allocation because this step performs no image decoding, mesh work or array computation. Keep original proof bytes in place and request their retention as an explicit dependency.

# %%
# Bind the exact completed attempts and the new delivery request location.
import os  # declared evidence locations
import json  # explicit supplemental file selection
from pathlib import Path  # source and custody paths
import sys  # personal package imports
import time  # preparation wall time
from IPython.display import display  # retained request summaries

REPO = Path(os.environ['G2_DELIVERY_REPO']).resolve()
ORIGINAL = Path(os.environ['G2_DELIVERY_ORIGINAL_REQUEST']).resolve()
OBSERVABLE_ATTEMPT = Path(os.environ['G2_DELIVERY_OBSERVABLE_ATTEMPT']).resolve()
OBSERVABLE_OUTPUT = Path(os.environ['G2_DELIVERY_OBSERVABLE_OUTPUT']).resolve()
RECIPIENT = Path(os.environ['G2_DELIVERY_RECIPIENT_RECEIPT']).resolve()
OUTPUT = Path(os.environ['G2_DELIVERY_OUTPUT']).resolve()
DESTINATION = Path(os.environ['G2_DELIVERY_DESTINATION']).resolve()
PROVENANCE = json.loads(os.environ.get('G2_DELIVERY_PROVENANCE_FILES', '[]'))
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/validation'))
from g2_18_delivery_supplement import prepare  # original-byte custody request
if RUN_MODE != 'full' or not JOB.isdecimal():
    raise ValueError('Delivery evidence requires a full scheduled inventory')
if not isinstance(PROVENANCE, list) or any(not isinstance(path, str) for path in PROVENANCE):
    raise ValueError('Supplemental preservation must be an explicit JSON list of file paths')
print(f'Delivery supplement start job={JOB} original={ORIGINAL} observable={OBSERVABLE_ATTEMPT} recipient={RECIPIENT} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 3. Evidence Inventory
# #### 3.1 Source Integrity & Independent Execution
# Verify the completed measurement and clean-recipient notebooks, bind terminal accounting, and record every original path with its checksum. Retain scorer windows, calibration references, source controls and geometry inputs; reuse identical retained bytes through explicit aliases. Keep published scenes pinned to their verified publication manifests. Preserve historical pending labels inside their original receipts; report the current measured scope in the new outer request.

# %%
# Verify the complete dependency and build an additive inventory without copying it.
REQUEST = prepare(ORIGINAL, OBSERVABLE_ATTEMPT, OBSERVABLE_OUTPUT, RECIPIENT, OUTPUT, DESTINATION, provenance=PROVENANCE)
display({'new_files': REQUEST['files'], 'new_bytes': REQUEST['bytes'], 'original_dependency_files': REQUEST['original_dependency_files'], 'original_dependency_bytes': REQUEST['original_dependency_bytes'], 'combined_requested_bytes': REQUEST['combined_requested_bytes']})
print(f'Delivery inventory complete inventory={OUTPUT/"custody_inventory.csv"} mapping={OUTPUT/"original-path-mapping.csv"} calculation_inputs={OUTPUT/"measurement-inputs.json"} copied_files={REQUEST["copied_files"]}', flush=True)

# %% [markdown]
# ## 4. Findings & Delivery
# #### 4.1 Measured Scope & Standard Export Request
# Read the measured scope directly from the source-bound receipts. Preserve unknown rendered-damage observable times for narrow G2-18 and track rendered visibility as broader G2-19 work. Request standard PDF export with visual review and additive retention at the declared records location. A prepared request does not establish completed export, sealed custody, scientific acceptance or merge approval.

# %%
# Display the remaining claims and the concrete administrative request.
display(REQUEST['observable_measurements']['measured_scope'])
display(REQUEST['clean_recipient'])
display({'pending': REQUEST['pending'], 'broader_follow_up': REQUEST['broader_follow_up'], 'administrative_actions': REQUEST['administrative_actions'], 'proposed_records_root': REQUEST['proposed_records_root']})
print(f'Delivery conclusion status={REQUEST["status"]} sealed={REQUEST["sealed_custody"]} pdf_exported={REQUEST["pdf_exported"]} request={OUTPUT/"delivery_request.json"} manifest={OUTPUT/"manifest.json"} elapsed_s={time.monotonic()-STARTED}', flush=True)
