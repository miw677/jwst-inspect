# %% [markdown]
# # 1. G2-16 Export & Custody Preparation
# Prepare standard notebook export inputs and a custody inventory. Preserve historical bytes and acceptance labels. Do not write the proposed record or claim completed PDF export.
#
# ## Contents
# - [2. Parameters](#2-parameters)
# - [3. Inventory & Request](#3-inventory--request)

# %% [markdown]
# ## 2. Parameters
# ### 2.1 Metadata-Only Execution
# Use a CPU allocation for metadata parsing and streaming hashes without opening image or tensor buffers.

# %%
# Require scheduled execution and explicit custody source locations.
import os  # execution inputs
from pathlib import Path  # evidence paths
import sys  # personal source module
import time  # elapsed duration

REPO = Path(os.environ['G2_DELIVERY_REPO']).resolve()
HANDOFF = Path(os.environ['G2_DELIVERY_HANDOFF']).resolve()
NATIVE = Path(os.environ['G2_DELIVERY_NATIVE']).resolve()
GUARD_ATTEMPT = os.environ.get('G2_DELIVERY_GUARD_ATTEMPT')
OUTPUT = Path(os.environ['G2_DELIVERY_OUTPUT']).resolve()
DESTINATION = Path(os.environ['G2_DELIVERY_DESTINATION']).resolve()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
if RUN_MODE != 'full':
    raise ValueError('Custody preparation requires full inventory mode')
sys.path.insert(0, str(REPO/'benchmark/src/validation'))
from g2_16_delivery_prepare import prepare  # verified inventory and export inputs
print(f'Delivery preparation job={JOB} handoff={HANDOFF} native={NATIVE} output={OUTPUT} mode={RUN_MODE}', flush=True)

# %% [markdown]
# ## 3. Inventory & Request
# ### 3.1 Verified Inputs
# Record every original file and successful executed notebook export set. Preserve failed native reporting as provenance while exporting the recovered report. Keep the proposed records location separate from the working request.

# %%
# Build the inventory and report the remaining administrative operations.
REQUEST = prepare(HANDOFF, NATIVE, OUTPUT, DESTINATION, guard_attempt=GUARD_ATTEMPT, benchmark=REPO/'benchmark')
print(f'Delivery conclusion status={REQUEST["status"]} files={REQUEST["files"]} bytes={REQUEST["bytes"]} sealed={REQUEST["sealed_custody"]} administrative_actions={REQUEST["administrative_actions"]} elapsed_s={time.monotonic()-STARTED}', flush=True)
