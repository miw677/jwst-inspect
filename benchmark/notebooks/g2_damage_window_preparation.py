# %% [markdown]
# # 1. Damage Window Preparation
# Verify the completed paired window-start probe before preparing the full damage event window. This CPU metadata stage checks hashes, JSON receipts and scheduler records without decoding images or running array work. Preserve native proof and failed memory evidence.
#
# ## Contents
# - [1.1 Inputs](#11-inputs)
# - [1.2 Probe Verification](#12-probe-verification)
# - [1.3 Resource Sizing](#13-resource-sizing)
# - [1.4 Full Window Plan](#14-full-window-plan)

# %% [markdown]
# ## 1.1 Inputs
# #### 1.1.1 Explicit Evidence
# Select the completed probe, personal implementation checkout and preserved native runtime.

# %%
# Resolve explicit paths and require scheduled full-mode execution.
import os  # execution parameters
from pathlib import Path  # evidence paths
import sys  # personal implementation imports
import time  # elapsed time
REPO = Path(os.environ['G2_DAMAGE_REVIEW_REPO']).resolve()
RUNTIME = Path(os.environ['G2_DAMAGE_RUNTIME_REPO']).resolve()
CONFIG = Path(os.environ['G2_DAMAGE_REVIEW_CONFIG']).resolve()
OUTPUT = Path(os.environ['G2_DAMAGE_REVIEW_OUTPUT']).resolve()
COHORT = Path(os.environ['G2_DAMAGE_COHORT']).resolve()
STARTED = time.monotonic()
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('RUN_MODE', 'full') != 'full':
    raise ValueError('Damage preparation proof requires scheduled full-mode execution')
sys.path.insert(0, str(REPO/'benchmark/src/experiments'))
from event_window_results import collect, digest, load, write  # evidence verification
from event_window_plan import prepare as size_window  # measured sizing
from event_window_launch import prepare as prepare_window  # gated launch preparation
SELECTION = load(CONFIG)
if len(SELECTION) != 1 or next(iter(SELECTION.values())).get('coverage') != 'onset':
    raise ValueError('Select one explicit window-start measurement')
CASE, SELECTED = next(iter(SELECTION.items()))
print(f'Damage preparation job={os.environ["SLURM_JOB_ID"]} case={CASE} probe={SELECTED["attempt"]} output={OUTPUT}', flush=True)

# %% [markdown]
# ## 1.2 Probe Verification
# #### 1.2.1 Native Bytes & Bounded Acceptance
# Verify every native hash, guard census, control and state receipt, and notebook output. Confirm stable snapshot reuse while retaining the incomplete full-window status.

# %%
# Retain a separate source-bound proof set and verify exact reuse.
RESULT = collect(CONFIG, OUTPUT/'probe-review')
RECEIPT_SHA = digest(OUTPUT/'probe-review/receipt.json')
REUSED = collect(CONFIG, OUTPUT/'probe-review')
if RESULT != REUSED or digest(OUTPUT/'probe-review/receipt.json') != RECEIPT_SHA or RESULT['all_events_accepted']:
    raise ValueError('Bounded probe reuse or acceptance scope differs')
print(f'Probe verified case={CASE} result={RESULT["cases"][CASE]} repeat_verified=True full_event_accepted=False', flush=True)

# %% [markdown]
# ## 1.3 Resource Sizing
# #### 1.3.1 Retained Memory Maximum
# Derive full-window timing from the completed same-case trajectory. Keep the maximum verified native memory across the confirmation and its retained budget failure, so a lower repeat does not erase a known resource requirement.

# %%
# Recompute the full target while retaining the measured memory envelope.
REPORT = size_window(COHORT, CASE, SELECTED['attempt'], OUTPUT/'sizing')
print(f'Window sizing steps={REPORT["probe_steps"]} expected_s={REPORT["expected_total_s"]} observed_peak_mib={REPORT["observed_peak_process_vram_mib"]} retained_peak_mib={REPORT["peak_process_vram_mib"]} shards={REPORT["selected_shards"]} blockers={REPORT["blockers"]}', flush=True)
if not REPORT['sizing_prerequisites_met']:
    raise ValueError('Full-window sizing still requires confirmation or a worker ladder')

# %% [markdown]
# ## 1.4 Full Window Plan
# #### 1.4.1 Prepared Submission & Limits
# Apply the live scheduler and GPU preflight checks to the unchanged full target. Retain the exact submission and identity for manual launch of a longer job. Preparation is not event-end or full-mission acceptance.

# %%
# Prepare without submitting GPU work and retain the launch outcome.
ATTEMPT = prepare_window(OUTPUT/'sizing/report.json', RUNTIME)
STATUS = load(ATTEMPT/'launch-status.json')
write(OUTPUT/'preparation.json', {'job':os.environ['SLURM_JOB_ID'], 'probe_receipt_sha256':RECEIPT_SHA, 'report_sha256':digest(OUTPUT/'sizing/report.json'), 'attempt':str(ATTEMPT), 'launch_status':STATUS, 'gpu_submitted':False, 'elapsed_s':time.monotonic()-STARTED})
print(f'Full-window prepared attempt={ATTEMPT} status={STATUS} gpu_submitted=False receipt={OUTPUT/"preparation.json"} elapsed_s={time.monotonic()-STARTED}', flush=True)
if not STATUS['scheduler_plan_passed'] or not STATUS['preflight_passed']:
    raise ValueError('Full-window plan remains blocked; inspect retained helper evidence')
