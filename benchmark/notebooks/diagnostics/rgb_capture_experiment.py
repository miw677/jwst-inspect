# %% [markdown]
# # 1. RGB Capture Experiment
# Test capture settling, exposure and tone mapping against the same real spacecraft views. Preserve quality failures; do not interpret notebook completion as image acceptance. RT and PT are evaluated independently, without byte-equality requirements.
#
# ## Contents
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Baseline](#3-baseline)
# - [4. Controlled Trials](#4-controlled-trials)
# - [5. Measurements & Images](#5-measurements--images)
# - [6. Evidence & Decision](#6-evidence--decision)

# %% [markdown]
# ## 2. Setup & Parameters
# Use a scheduled CPU notebook to prepare bundles, submit GPU trials and measure outputs. GPU rendering uses separate Slurm allocations. Keep all required outputs and the baseline resolution, lighting, seed and PT sampling settings.
# #### 2.1 Imports & Runtime

# %%
# Load experiment and notebook dependencies.
import os  # runtime parameters
import sys  # module and interpreter paths
import json  # evidence records
import time  # elapsed time
import hashlib  # artifact digests
from pathlib import Path  # artifact paths
import subprocess  # scheduler and revision metadata
import numpy as np  # image display
import pandas as pd  # measurement tables
import matplotlib.pyplot as plt  # comparison plots
from PIL import Image  # original output images
from IPython.display import display  # notebook tables
from IPython import get_ipython  # inline notebook figures
if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")
plt.style.use('dark_background')
plt.rcParams.update({'figure.facecolor': '#121212', 'axes.facecolor': '#121212', 'savefig.facecolor': '#121212', 'text.color': '#e8e8e8', 'axes.labelcolor': '#e8e8e8', 'axes.edgecolor': '#76b900'})
print(f'Runtime: Python {sys.version}; notebook job={os.environ.get("SLURM_JOB_ID", "absent")}')

# %% [markdown]
# #### 2.2 Fixed Controls
# Keep Chi Chun's agreed area and brightness thresholds. Retain the clipping and background limits accepted for now. Select the shortest contiguous baseline slice that includes its first brightness failure, rather than changing the camera generator to cherry-pick views.

# %%
# Resolve the source, attempt and baseline evidence.
STARTED = time.time()
REPO = Path(os.environ.get('JWST_REPO', str(Path.home() / 'jwst_inspect'))).resolve()
ROOT = Path(os.environ['RGB_EXPERIMENT_ROOT']).resolve()
REFERENCE = Path(os.environ.get('RGB_REFERENCE', '/data/groups/benchmark/runs/rgb_a2_20260920T223604Z'))
RUN_MODE = os.environ.get('RGB_RUN_MODE', 'full')
POLL_SECONDS = float(os.environ.get('RGB_POLL_SECONDS', '20'))
WARMUP_UPDATES = int(os.environ.get('RGB_WARMUP_UPDATES', '32'))
ISO_FACTORS = json.loads(os.environ.get('RGB_ISO_FACTORS', '[0.5, 2.0]'))
TONE_OPERATOR = int(os.environ.get('RGB_TONE_OPERATOR', '2'))
SEED = int(os.environ.get('RGB_SEED', '50'))
REFERENCE_SUMMARY = json.loads((REFERENCE / 'quality_summary.json').read_text())
FRAMES = int(os.environ.get('RGB_TRIAL_FRAMES', str(min(map(int, REFERENCE_SUMMARY['brightness_frames'])) + 1)))
if RUN_MODE == 'test':
    FRAMES = int(os.environ.get('RGB_TEST_FRAMES', '1'))
if RUN_MODE not in ('full', 'test') or not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('Choose full/test and execute inside a scheduled allocation')
sys.path.insert(0, str(REPO / 'benchmark/src/generation'))
import run_roots  # allowed and protected run roots
if run_roots.refusal(ROOT):
    raise ValueError(f'Attempt root refused: {run_roots.refusal(ROOT)}')
ROOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / 'benchmark/src/experiments'))
from rgb_capture_study import run_trial, verify_matched_views, write_json  # real trial workflow
PARAMETERS = {'frames': FRAMES, 'resolution': os.environ.get('RGB_RESOLUTION', '1080x1080'),
              'seed': SEED, 'sun_scale': float(os.environ.get('RGB_SUN_SCALE', '0.1')),
              'fill_scale': float(os.environ.get('RGB_FILL_SCALE', '0.05')), 'poll_seconds': POLL_SECONDS}
SOURCE_COMMIT = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
write_json(ROOT / 'study.json', {'parameters': PARAMETERS, 'run_mode': RUN_MODE, 'source_commit': SOURCE_COMMIT,
           'warmup_updates': WARMUP_UPDATES, 'iso_factors': ISO_FACTORS, 'tone_operator': TONE_OPERATOR,
           'reference': str(REFERENCE), 'cpu_job': os.environ['SLURM_JOB_ID']})
print(f'Attempt={ROOT}; mode={RUN_MODE}; parameters={PARAMETERS}; proposed trials fixed before measurement')

# %% [markdown]
# ### 2.3 Exposure Basics
# Treat ISO 50/100/200 as a one-stop-down/baseline/one-stop-up diagnostic bracket, not as final spacecraft-camera presets. Keep exposure time and aperture fixed for this comparison. Choose the eventual sensor preset with the sensor owner, accounting for motion, focus, noise and dynamic range; do not select a camera solely because a PNG passes thresholds.
# Read [NVIDIA camera exposure](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html), [OpenUSD's exposure model](https://openusd.org/dev/api/class_usd_geom_camera.html), and [Nikon's ISO explanation](https://www.nikonusa.com/learn-and-explore/c/tips-and-techniques/understanding-iso-sensitivity). Camera exposure attributes may supersede global settings; runtime receipts record both. Simulated exposure controls do not by themselves demonstrate calibrated motion blur, depth of field or sensor noise.

# %% [markdown]
# ## 3. Baseline
# Generate a fresh unchanged baseline with runtime receipts enabled. No renderer settings are overridden. Confirm that auto exposure is disabled before treating a film-ISO trial as an isolated exposure change.
# #### 3.1 Render & Inspect

# %%
# Run the baseline and inspect actual renderer settings.
results = [run_trial(REPO, ROOT, 'baseline', {'enabled': True}, PARAMETERS)]
if results[0]['run'] is None:
    raise RuntimeError('Baseline renderer failed; inspect its retained evidence before comparisons')
baseline_dataset = Path(results[0]['run']) / 'dataset'
settings_receipt = json.loads((baseline_dataset / 'rgb_rt_0000_capture_settings.json').read_text())
BASE_SETTINGS = settings_receipt['before_capture']['settings']
display(pd.Series(BASE_SETTINGS, name='Baseline Runtime Setting').to_frame())
if BASE_SETTINGS['/rtx/post/histogram/enabled']:
    raise RuntimeError('Auto exposure is active; add an isolated fixed-exposure control before ISO trials')
BASE_ISO = BASE_SETTINGS['/rtx/post/tonemap/filmIso']
if not isinstance(BASE_ISO, (float, int)) or BASE_ISO <= 0:
    raise RuntimeError('Cannot derive ISO trials from an absent/nonpositive runtime value')
print(f'Baseline quality={results[0]["quality_status"]}; pass={results[0]["passed"]}/{FRAMES}; film ISO={BASE_ISO}')

# %% [markdown]
# ## 4. Controlled Trials
# Add settling updates after selecting the renderer, then test lower and higher film ISO, then Reinhard tone mapping. Change one factor per trial. Operator indices are verified in the pinned container's `omni.rtx.settings.core` post-processing UI, where Reinhard is index 2. These settings are diagnostic proposals, not approved sensor presets.
# Record failed GPU trials explicitly and retain their partial artifacts; do not give them a quality pass/fail count. Continue distinct planned trials after a recorded renderer failure. Cancel only a job with an explicit RTX fatal descriptor error, not a job that is merely slow.
# #### 4.1 Render Matched Views

# %%
# Execute each predeclared trial without relaxing any quality threshold.
TRIALS = [('warmup', {'enabled': True, 'warmup_updates': WARMUP_UPDATES})]
TRIALS += [(f'iso_{factor:g}', {'enabled': True, 'settings': {'/rtx/post/tonemap/filmIso': BASE_ISO * factor}}) for factor in ISO_FACTORS]
TRIALS += [('reinhard', {'enabled': True, 'settings': {'/rtx/post/tonemap/op': TONE_OPERATOR}})]
write_json(ROOT / 'trial_plan.json', TRIALS)
for name, options in TRIALS:
    print(f'Start trial {name}: {options}', flush=True)
    results.append(run_trial(REPO, ROOT, name, options, PARAMETERS))
attempts = list(results)
results = [result for result in attempts if result['run'] is not None]
matched = verify_matched_views(results)
write_json(ROOT / 'matched_views.json', matched)
print(f'Completed {len(results)} trials; matched camera checks={matched}')

# %% [markdown]
# ## 5. Measurements & Images
# Compare each trial with the new baseline. The small diagnostic set tests hypotheses; it cannot establish acceptance for the full dataset. Improvements in near-white counts alone do not prove that useful surface detail survives tone mapping.
# #### 5.1 Quality Results

# %%
# Collect all measurements and retain the original checker verdicts.
rows = []
for result in results:
    report = json.loads((ROOT / result['name'] / 'quality.json').read_text())
    if result is results[0]:
        frozen_limits = report['limits']
    assert report['limits'] == frozen_limits
    for row in report['frames']:
        rows.append(dict(trial=result['name'], **row))
metrics = pd.DataFrame(rows)
metrics.to_csv(ROOT / 'metrics.csv', index=False)
summary = pd.DataFrame([{key: r[key] for key in ('name', 'job_id', 'frames', 'passed', 'quality_status')} for r in attempts])
display(summary)
mode_rows = []
for result in results:
    subset = metrics[metrics['trial'] == result['name']]
    for mode in ('rt', 'pt'):
        mode_rows.append({'trial': result['name'], 'mode': mode,
            'nonblack_fail': int((subset[f'{mode}_subject_nonblack'] < frozen_limits['min_subject_nonblack']).sum()),
            'median_fail': int((subset[f'{mode}_subject_median_luma'] < frozen_limits['min_subject_median_luma']).sum()),
            'clipping_fail': int((subset[f'{mode}_subject_clipped'] > frozen_limits['max_subject_clipped']).sum()),
            'background_fail': int((subset[f'{mode}_background_nonblack'] > frozen_limits['max_background_nonblack']).sum())})
mode_summary = pd.DataFrame(mode_rows)
mode_summary.to_csv(ROOT / 'quality_by_mode.csv', index=False)
display(mode_summary)
display(pd.Series(frozen_limits, name='Unchanged Limit').to_frame())
print(f'Full per-frame evidence: {ROOT / "metrics.csv"}; quality failures remain failures')

# %% [markdown]
# #### 5.2 Matched Image Review
# Display the first passing, first dark and first clipped baseline views, selected from saved measurements. Keep original pixel values. Image resizing below affects display only, never validation.

# %%
# Select review views by recorded baseline conditions and compare original RGB outputs.
baseline_report = json.loads((ROOT / 'baseline/quality.json').read_text())
selection = {}
for row in baseline_report['frames']:
    if row['status'] == 'pass':
        selection.setdefault('passing', row['frame'])
    if any('median luma' in reason or 'pure black' in reason for reason in row.get('reasons', [])):
        selection.setdefault('dark', row['frame'])
    if any('clipped white' in reason for reason in row.get('reasons', [])):
        selection.setdefault('clipped', row['frame'])
write_json(ROOT / 'display_selection.json', selection)
for category, frame in selection.items():
    fig, axes = plt.subplots(2, len(results), figsize=(4 * len(results), 8), squeeze=False)
    for column, result in enumerate(results):
        for row_index, mode in enumerate(('rt', 'pt')):
            source = Path(result['run']) / 'dataset' / f'rgb_{mode}_{frame}.png'
            axes[row_index, column].imshow(np.asarray(Image.open(source)))
            axes[row_index, column].set_title(f'{result["name"]} / {mode} / {frame}')
            axes[row_index, column].axis('off')
    fig.suptitle(f'{category}: matched camera, original RGB values')
    fig.tight_layout()
    fig.savefig(ROOT / f'{category}_comparison.png', dpi=100)
    plt.show()
print(f'Review selection={selection}; full-resolution originals remain in each trial dataset')

# %% [markdown]
# #### 5.3 Compute Evidence
# Plot measured GPU activity and memory beside elapsed time. Retain scheduler accounting for each trial; allocation size is not a throughput measurement.

# %%
# Plot telemetry collected for each GPU allocation.
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
for result in results:
    telemetry = pd.read_csv(ROOT / result['name'] / 'bundle/telemetry.csv')
    telemetry.columns = telemetry.columns.str.strip()
    timestamps = pd.to_datetime(telemetry['timestamp'])
    elapsed = (timestamps - timestamps.iloc[0]).dt.total_seconds()
    for axis, column in zip(axes, ('utilization.gpu [%]', 'memory.used [MiB]')):
        values = telemetry[column].astype(str).str.extract(r'([\d.]+)')[0].astype(float)
        axis.plot(elapsed, values, label=result['name'])
        axis.set_ylabel(column)
        axis.legend()
axes[-1].set_xlabel('Seconds Since Allocation Telemetry Started')
fig.tight_layout()
fig.savefig(ROOT / 'compute.png', dpi=100)
plt.show()
print(f'Scheduler and telemetry retained for {len(results)} trials')

# %% [markdown]
# ## 6. Evidence & Decision
# Keep this notebook as exploratory evidence. Do not promote a setting automatically because its aggregate count is best. Review dark detail, highlight detail and background, then freeze a candidate before a fresh full confirmation run. Formal repeatability remains separate.
# #### 6.1 Final Record

# %%
# Record the experiment outcome without converting image-quality failures into passes.
write_json(ROOT / 'summary.json', {'trials': attempts, 'limits': frozen_limits, 'matched_views': matched,
           'elapsed_seconds': time.time() - STARTED, 'run_mode': RUN_MODE,
           'acceptance': 'Diagnostic experiment only; no 200-frame confirmation or release acceptance',
           'selected_views': selection})
manifest = {str(p.relative_to(ROOT)): {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size}
            for p in ROOT.glob('*') if p.is_file() and p.name != 'manifest.json'}
write_json(ROOT / 'manifest.json', manifest)
display(summary)
print(f'Experiment complete; elapsed_seconds={time.time() - STARTED:.1f}; evidence={ROOT}; no quality verdict overridden')
