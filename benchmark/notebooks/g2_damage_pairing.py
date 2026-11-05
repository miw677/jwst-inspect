# %% [markdown]
# # 1. Retained Damage Pairing
# Audit recorded healthy/damaged counterpart eligibility for broader G2-19 work after the narrow temporal handoff. Preserve every delivered damaged view and unavailable counterpart. Keep image statistics, visibility and physical detectability outside this metadata proof.
#
# ## Contents
# - [2. Inputs & Scope](#2-inputs--scope)
# - [3. Complete View Inventory](#3-complete-view-inventory)
# - [4. Pairing Findings](#4-pairing-findings)

# %% [markdown]
# ## 2. Inputs & Scope
# #### 2.1 Metadata-Only Allocation
# Read sealed manifests, JSON sidecars, scheduler identity and streamed byte hashes. Inspect PNG dimension headers without decoding buffers. Use a CPU allocation because this step performs no image, mesh, tensor or dataframe computation. Explicitly snapshot missing metadata into new working storage; the original seal remains unchanged.

# %%
# Bind the completed handoff and the new metadata attempt.
import os  # explicit execution inputs
from pathlib import Path  # retained and working paths
import sys  # personal source imports
import time  # measured wall time
from IPython.display import display  # receipt summaries

REPO = Path(os.environ['G2_DAMAGE_PAIR_REPO']).resolve()
REQUEST = Path(os.environ['G2_DAMAGE_PAIR_REQUEST']).resolve()
MANIFEST_SHA256 = os.environ['G2_DAMAGE_PAIR_MANIFEST_SHA256']
ORIGINAL = Path(os.environ['G2_DAMAGE_PAIR_ORIGINAL']).resolve()
SUPPLEMENT = Path(os.environ['G2_DAMAGE_PAIR_SUPPLEMENT']).resolve()
OUTPUT = Path(os.environ['G2_DAMAGE_PAIR_OUTPUT']).resolve()
RETAIN_METADATA = os.environ.get('G2_DAMAGE_PAIR_RETAIN_METADATA', '0')
RUN_MODE = os.environ.get('RUN_MODE', 'full')
JOB = os.environ['SLURM_JOB_ID']
STARTED = time.monotonic()
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from damage_pairing import prepare, audit  # complete metadata comparison
if RUN_MODE != 'full' or not JOB.isdecimal() or RETAIN_METADATA not in ('0', '1'):
    raise ValueError('Pairing proof requires full scheduled execution and explicit metadata retention')
print(f'Damage pairing start job={JOB} request={REQUEST} output={OUTPUT} retain_metadata={RETAIN_METADATA}', flush=True)

# %% [markdown]
# ## 3. Complete View Inventory
# #### 3.1 Frozen Sources & Explicit Supplement
# Resolve reviewed episodes and delivered image identities from sealed custody mappings. Copy only declared missing JSON sidecars from their original capture locations when enabled. Record original paths, hashes, byte counts and whether each reference belongs to the seal or the new supplement. Preserve all conditions, roles and delivered views.

# %%
# Freeze complete pairing inputs before evaluating metadata compatibility.
INPUTS = prepare(REQUEST, MANIFEST_SHA256, ORIGINAL, SUPPLEMENT, OUTPUT/'preparation', retain_metadata=RETAIN_METADATA == '1')
display({'damaged_views': len(INPUTS['geometry_frames']), 'streams': len(INPUTS['streams']), 'supplemental_metadata': len(INPUTS['supplemental_metadata']), 'missing_metadata': INPUTS['missing_metadata']})
print(f'Damage pairing inputs frozen path={OUTPUT/"preparation/inputs.json"} sources={len(INPUTS["sources"])}', flush=True)

# %% [markdown]
# ## 4. Pairing Findings
# #### 4.1 Exact Recorded Metadata & Remaining Unknowns
# Match each damaged view to the radiation-matched damage-disabled condition at the same role and causal decision. Compare source identity, recorded renderer settings, scene, camera pose, optics and acquisition metadata exactly. Keep absent or differing values explicit. Metadata compatibility does not prove live calibration, rendered visibility, contrast or GPU-analysis admission.

# %%
# Compare the entire frozen census and retain every finding.
RESULT = audit(OUTPUT/'preparation/inputs.json', OUTPUT/'audit')
display({'damaged_views': RESULT['rows'], 'statuses': RESULT['status_counts'], 'streams': RESULT['stream_census']})
display({'visibility_measured': RESULT['visibility_measured'], 'scientific_acceptance': RESULT['scientific_acceptance'], 'gpu_analysis_admitted': RESULT['gpu_analysis_admitted']})
print(f'Damage pairing conclusion receipt={OUTPUT/"audit/receipt.json"} csv={OUTPUT/"audit/pairs.csv"} retained_inputs_unchanged={RESULT["retained_inputs_unchanged"]} elapsed_s={time.monotonic()-STARTED}', flush=True)
