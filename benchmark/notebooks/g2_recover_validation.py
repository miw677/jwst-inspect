# %% [markdown]
# # 1. G2-18 Validation Recovery
# Recover the interrupted activity audit from retained captures without importing a capture launcher. Preserve the original notebook as partial evidence and execute this continuation separately.
#
# ## Contents
# - [2. Retained Evidence](#2-retained-evidence)
# - [3. Exact Interval Verification](#3-exact-interval-verification)
# - [4. Complete Activity Audit](#4-complete-activity-audit)
# - [5. Findings & Exports](#5-findings--exports)

# %% [markdown]
# ## 2. Retained Evidence
# #### 2.1 Identity & Allocation
# Verify the original native completion, source identities and full horizons before reading timing records.

# %%
# Bind recovery to immutable native evidence and the actual scheduled device.
import hashlib  # integrity checks
import json  # receipts
import os  # configured paths
from pathlib import Path  # retained files
import shutil  # partial proof copy
import subprocess  # allocation checks
import sys  # personal modules
import time  # elapsed measurement
import matplotlib.pyplot as plt  # telemetry visualization
import nbformat  # original notebook inspection
from nbconvert import HTMLExporter  # executed proof export
import torch  # exact CUDA interval sums
REPO = Path(os.environ['G2_RECOVERY_REPO'])
ATTEMPT = Path(os.environ['G2_RECOVERY_ATTEMPT'])
OUTPUT = Path(os.environ['G2_RECOVERY_OUTPUT'])
STARTED = time.monotonic()
PLOT_WIDTH = float(os.environ.get('G2_RECOVERY_PLOT_WIDTH', '12'))
PLOT_ROW_HEIGHT = float(os.environ.get('G2_RECOVERY_PLOT_ROW_HEIGHT', '0.35'))
PLOT_TRACE_HEIGHT = float(os.environ.get('G2_RECOVERY_PLOT_TRACE_HEIGHT', '4'))
sys.path.insert(0, str(REPO/'benchmark/src/temporal'))
from handoff import digest, install, load_json  # evidence identity
from recover_native_activity import audit, overlap_weights  # retained telemetry recovery
REFERENCE = Path(os.environ['G2_RECOVERY_REFERENCE'])
SOURCE = load_json(ATTEMPT/'run/verification.json')
TIMING = load_json(ATTEMPT/'run/stage-audit/receipt.json')
SIZING = load_json(ATTEMPT/'configuration/full/launch-sizing.json')
assert SOURCE['passed'] and SOURCE['full_horizons_recorded']
assert load_json(ATTEMPT/'run/native-exit.json')['returncode'] == 0
assert load_json(ATTEMPT/'run/native/result.json')['probe_steps'] is None
for NAME, SHA in SOURCE['source_tree'].items():
    assert digest(REPO/NAME) == SHA, NAME
for KEY in ('healthy_receipt', 'temporal_receipt', 'safety_receipt'):
    REF = SOURCE[KEY]
    assert digest(REF['path']) == REF['sha256'], KEY
assert digest(ATTEMPT/'run/native/result.json') == SOURCE['native_result_sha256']
UUID = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader', '-i', os.environ['CUDA_VISIBLE_DEVICES']], text=True).strip()
BUDGET = float(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
assert UUID == SIZING['device_uuid'] and torch.cuda.device_count() == 1
OUTPUT.mkdir(exist_ok=True)
BEFORE = {str(P.relative_to(ATTEMPT/'run/native')):digest(P) for P in (ATTEMPT/'run/native').rglob('*') if P.is_file()}
install(OUTPUT/'native-before.json', BEFORE)
print(f'Recovery job={os.environ["SLURM_JOB_ID"]} device={torch.cuda.get_device_name()} uuid={UUID} budget_mib={BUDGET} native_files={len(BEFORE)} capture_launch_available={False}', flush=True)

# %% [markdown]
# ## 3. Exact Interval Verification
# #### 3.1 Retained Prefix Equivalence
# Compare every stage weight against the original integer overlap formula on the complete retained qualifying prefix. Use identical real samples and timing spans.

# %%
# Check the accelerated calculation against independent scalar integration.
ROWS = [json.loads(L) for L in (REFERENCE/'run/native/process-activity/samples.jsonl').read_text().splitlines()]
SPANS = [json.loads(L) for P in (REFERENCE/'run/native').glob('*/stage-timing/spans.jsonl') for L in P.read_text().splitlines()]
MATCHED = 0
for STAGE in sorted({S['stage'] for S in SPANS}):
    SELECTED = [S for S in SPANS if S['stage'] == STAGE]
    ACTUAL = overlap_weights(ROWS, SELECTED)
    EXPECTED = [sum(max(0, min(R['end_ns'], S['end_ns'])-max(R['start_ns'], S['start_ns'])) for S in SELECTED) for R in ROWS]
    assert ACTUAL == EXPECTED, STAGE
    MATCHED += len(ROWS)
    print(f'Exact overlap verification stage={STAGE} samples={len(ROWS)} spans={len(SELECTED)} passed={True}', flush=True)
install(OUTPUT/'equivalence.json', {'matched_weights':MATCHED, 'reference':str(REFERENCE), 'implementation_sha256':digest(REPO/'benchmark/src/temporal/recover_native_activity.py'), 'passed':True})
print(f'Exact integer comparisons={MATCHED} elapsed_s={time.monotonic()-STARTED}', flush=True)

# %% [markdown]
# ## 4. Complete Activity Audit
# #### 4.1 Retained Full Trajectory
# Apply the original lifecycle, identity, coverage and missing-counter checks. Replace only interval integration; retain unavailable readings explicitly.

# %%
# Finish the interrupted activity audit without changing original receipts.
AUDIT_START = time.monotonic()
ACTIVITY = audit(ATTEMPT/'run/native', TIMING, OUTPUT/'activity-audit')
NVML = ACTIVITY['nvml_measurement']
print(f'Activity audit passed={ACTIVITY["passed"]} samples={ACTIVITY["all"]["samples"]} driver_qualified={NVML["qualified"]} audit_elapsed_s={time.monotonic()-AUDIT_START}', flush=True)
STAGE_HEIGHT = len(ACTIVITY['stages'])*PLOT_ROW_HEIGHT
FIGURE, AXES = plt.subplots(2, 1, figsize=(PLOT_WIDTH, PLOT_TRACE_HEIGHT+STAGE_HEIGHT), gridspec_kw={'height_ratios':[PLOT_TRACE_HEIGHT, STAGE_HEIGHT]})
READINGS = NVML['readings']
ORIGIN = READINGS[0]['query_ns']
AXES[0].plot([(R['query_ns']-ORIGIN)/1e9 for R in READINGS], [R['sm_percent'] if R['status']=='available' else float('nan') for R in READINGS])
AXES[0].set(xlabel='Native Elapsed Seconds', ylabel='Native Process Activity (%)')
AXES[1].barh([R['stage'] for R in ACTIVITY['stages']], [R['wall_s'] for R in ACTIVITY['stages']])
AXES[1].set(xlabel='Accumulated Stage Seconds; Nested Stages Overlap')
FIGURE.tight_layout()
FIGURE.savefig(OUTPUT/'recovered_activity.png')
install(OUTPUT/'recovered_activity.sidecar.json', {'receipt_sha256':digest(OUTPUT/'activity-audit/receipt.json'), 'receipt':str(OUTPUT/'activity-audit/receipt.json')})
plt.show()
print(f'Recovered activity figure={OUTPUT/"recovered_activity.png"}', flush=True)

# %% [markdown]
# ## 5. Findings & Exports
# #### 5.1 Native Preservation & Partial Proof
# Preserve the interrupted notebook and export its retained outputs explicitly as partial proof. This executed continuation completes post-processing without relabeling the original timeout or admitting physical calibration.

# %%
# Verify no native file changed and export the retained notebook outputs.
AFTER = {str(P.relative_to(ATTEMPT/'run/native')):digest(P) for P in (ATTEMPT/'run/native').rglob('*') if P.is_file()}
assert BEFORE == AFTER
ORIGINAL = nbformat.read(ATTEMPT/'evidence.ipynb', as_version=4)
shutil.copy2(ATTEMPT/'evidence.ipynb', OUTPUT/'original-partial.ipynb')
HTML, _ = HTMLExporter().from_notebook_node(ORIGINAL)
(OUTPUT/'original-partial.html').write_text(HTML)
assert torch.cuda.max_memory_reserved()/1024**2 < BUDGET
install(OUTPUT/'recovery.json', {'schema':'g2_validation_recovery_v1', 'job':os.environ['SLURM_JOB_ID'], 'original_job':SOURCE['job'], 'original_scheduler_state':'TIMEOUT', 'native_unchanged':True, 'native_manifest_sha256':digest(OUTPUT/'native-before.json'), 'full_horizons_recorded':True, 'driver_activity_qualified':NVML['qualified'], 'unavailable_steady_queries':sum(P['unavailable'] for P in NVML['phases']), 'recovery_source_sha256':digest(Path(__file__)) if '__file__' in globals() else digest(OUTPUT/'recovery.py'), 'decisions':load_json(ATTEMPT/'run/temporal/receipt.json')['decisions'], 'activity_receipt_sha256':digest(OUTPUT/'activity-audit/receipt.json'), 'equivalence_sha256':digest(OUTPUT/'equivalence.json'), 'original_notebook_sha256':digest(OUTPUT/'original-partial.ipynb'), 'original_html_sha256':digest(OUTPUT/'original-partial.html'), 'timeline_enabled':bool(SIZING.get('timeline')), 'calibration_admitted':False, 'full_mission_accepted':False, 'elapsed_s':time.monotonic()-STARTED, 'peak_cuda_reserved_mib':torch.cuda.max_memory_reserved()/1024**2})
assert not SIZING.get('timeline'), 'Profiled capture requires its independent timeline audit'
print(f'Recovery complete native_unchanged={True} decisions={load_json(ATTEMPT/"run/temporal/receipt.json")["decisions"]} calibration_admitted={False} elapsed_s={time.monotonic()-STARTED} receipt={OUTPUT/"recovery.json"}', flush=True)
