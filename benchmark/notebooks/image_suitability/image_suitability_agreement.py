# %% [markdown]
# # 1. Image Suitability Agreement
# Record the owner's revised image-suitability decisions for the retained B1 pilots. Compare delivered RGB, any-channel ceiling pixels in magenta, and the semantic mask in both rendering modes. Reject failing V1 captures now and retain them only as evidence. Defer inspector-lighting corrections to the V2 handoff; do not make a corrected V2 render a prerequisite for reporting a V1 rejection.
#
# ## Contents
# - [Inputs & Provenance](#2-inputs--provenance)
# - [Dataset Summary](#3-dataset-summary)
# - [Image Measurements](#4-image-measurements)
# - [Frame 0194](#5-frame-0194)
# - [Frame 0189](#6-frame-0189)
# - [Frame 0118](#7-frame-0118)
# - [Frame 0022](#8-frame-0022)
# - [Agreement & Follow-Up](#9-agreement--follow-up)
# - [Resources & Artifacts](#10-resources--artifacts)

# %% [markdown]
# ## 2. Inputs & Provenance
# ### 2.1 Review Scope
# Use the B1 dataset explicitly selected for this document. Earlier diagnostic-lighting and source-lighting examples came from other runs; their frame labels do not establish identical views or measurements in these pilots. Recompute all displayed image measurements from the selected B1 files. Treat the owner's descriptions as review annotations, not automated findings about a specific pixel region.
# #### 2.1.1 Runtime & Parameters

# %%
# Resolve the review inputs, scheduled device and reproducibility settings.
import os  # environment settings
import sys  # runtime identity
import json  # source decisions and sidecars
import time  # elapsed time
import hashlib  # artifact hashes
import threading  # telemetry sampling
import importlib.metadata  # package versions
from pathlib import Path  # evidence locations
import numpy as np  # image decoding bridge
import pandas as pd  # small evidence tables
import cupy as cp  # device image reductions
import matplotlib.pyplot as plt  # review figures
from PIL import Image  # lossless image decoding
from IPython.display import display, Markdown  # notebook narrative and tables
from tqdm.auto import tqdm  # visible progress
import yaml  # recorded run configuration
import psutil  # host telemetry
import pynvml  # shared device telemetry

START = time.monotonic()
SOURCE = Path(os.environ['SUITABILITY_SOURCE'])
CONFIG_PATH = SOURCE / 'agreement.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
DATASET = Path(os.environ.get('SUITABILITY_DATASET', CONFIG['dataset_root']))
OUTPUT = Path(os.environ['SUITABILITY_OUTPUT'])
RUN_MODE = os.environ.get('SUITABILITY_RUN_MODE', 'full')
SEED = int(os.environ.get('SUITABILITY_SEED', '50'))
EXPECTED_GPUS = int(os.environ.get('SUITABILITY_EXPECTED_GPUS', '1'))
SAMPLE_S = float(os.environ.get('SUITABILITY_SAMPLE_S', '1'))
DPI = int(os.environ.get('SUITABILITY_DPI', '180'))
FIG_W = float(os.environ.get('SUITABILITY_FIG_W', '16'))
FIG_H = float(os.environ.get('SUITABILITY_FIG_H', '7'))
CEILING = int(os.environ.get('SUITABILITY_CEILING', '255'))
NEAR_WHITE = float(os.environ.get('SUITABILITY_NEAR_WHITE', '254'))
CROP_MARGIN = int(os.environ.get('SUITABILITY_CROP_MARGIN', '24'))
MODES = tuple(os.environ.get('SUITABILITY_MODES', 'rt,pt').split(','))
if RUN_MODE not in ('full', 'test') or not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('A scheduled full or test run is required')
if cp.cuda.runtime.getDeviceCount() != EXPECTED_GPUS:
    raise RuntimeError(f'Detected GPUs={cp.cuda.runtime.getDeviceCount()} expected={EXPECTED_GPUS}')
OUTPUT.mkdir(parents=True, exist_ok=True)
np.random.seed(SEED)
cp.random.seed(SEED)
pynvml.nvmlInit()
HANDLE = pynvml.nvmlDeviceGetHandleByPciBusId(cp.cuda.runtime.deviceGetPCIBusId(0))
DEVICE_UUID = pynvml.nvmlDeviceGetUUID(HANDLE)
DEVICE = cp.cuda.runtime.getDeviceProperties(0)
versions = {name: importlib.metadata.version(name) for name in ('cupy-cuda13x', 'numpy', 'Pillow', 'pandas', 'matplotlib', 'PyYAML')}
source_sha = hashlib.sha256((SOURCE / (CONFIG['notebook'] + '.py')).read_bytes()).hexdigest()
identity = {'source_sha256': source_sha, 'config_sha256': hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(), 'dataset_root': str(DATASET), 'versions': versions, 'seed': SEED, 'mode': RUN_MODE, 'ceiling': CEILING, 'near_white': NEAR_WHITE, 'modes': MODES, 'figure_dpi': DPI, 'figure_size': [FIG_W, FIG_H], 'crop_margin': CROP_MARGIN}
cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
telemetry, stop = [], threading.Event()
phase = 'setup'
def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)
def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()
def sample():
    while not stop.is_set():
        disk, net = psutil.disk_io_counters(), psutil.net_io_counters()
        memory = pynvml.nvmlDeviceGetMemoryInfo(HANDLE)
        telemetry.append({'elapsed_s': time.monotonic() - START, 'phase': phase, 'cpu_pct': psutil.cpu_percent(), 'gpu_pct': pynvml.nvmlDeviceGetUtilizationRates(HANDLE).gpu, 'gpu_memory_gib': memory.used / 2**30, 'ram_gib': psutil.virtual_memory().used / 2**30, 'disk_gib': (disk.read_bytes + disk.write_bytes) / 2**30, 'network_gib': (net.bytes_recv + net.bytes_sent) / 2**30})
        stop.wait(SAMPLE_S)
thread = threading.Thread(target=sample, daemon=True)
thread.start()
atomic_json(OUTPUT / 'environment.json', {'job_id': os.environ['SLURM_JOB_ID'], 'device_uuid': DEVICE_UUID, 'device_name': DEVICE['name'].decode(), 'vram_bytes': DEVICE['totalGlobalMem'], 'cuda_runtime': cp.cuda.runtime.runtimeGetVersion(), 'identity': identity, 'telemetry_scope': 'Shared physical GPU and host counters include co-tenants'})
print(f'job={os.environ["SLURM_JOB_ID"]} device={DEVICE["name"]} uuid={DEVICE_UUID} vram_bytes={DEVICE["totalGlobalMem"]} mode={RUN_MODE} source={DATASET} output={OUTPUT}', flush=True)
display(Markdown(f'**V1 acceptance rule:** {CONFIG["acceptance_rule"]}\n\n**V2 handoff:** {CONFIG["correction"]}'))
display(Markdown(f'**Decision source:** {CONFIG["decision_source"]}. **Status:** {CONFIG["agreement_status"]}.'))

# %% [markdown]
# ## 3. Dataset Summary
# ### 3.1 Retained Runs
# #### 3.1.1 Inventory & Capture Configuration
# Read run identities, frame counts, resolutions, renderer settings, seeds and lighting configuration from the retained records. These are repeat runs of the same seeded sequence, not independent train/test examples. Manifest totals describe the sealed packages; the selected image inputs below are individually hash-verified. This document does not rerun full-dataset schema or integrity validation.

# %%
# Inventory each retained pilot and validate the selected frame identities against its seal.
phase = 'inventory'
pilots = sorted(path for path in DATASET.glob('pilot_*') if path.is_dir())
summary_rows, inputs, seals, configs, selected = [], [], {}, {}, []
for pilot in tqdm(pilots, desc='Pilot inventory'):
    manifest = json.loads((pilot / 'manifest.json').read_text())
    config = yaml.safe_load((pilot / 'bundle/b1_pilot.yaml').read_text())
    run = json.loads((pilot / 'run/run_manifest.json').read_text())
    seals[pilot.name], configs[pilot.name] = manifest, config
    counts = {kind: len(list((pilot / 'run/dataset').glob(kind + '_*.png'))) for kind in ('rgb_rt', 'rgb_pt', 'semantic_segmentation')}
    expected = config['dataset']['frames']
    if any(value != expected for value in counts.values()):
        raise ValueError(f'Inventory mismatch pilot={pilot.name} detected={counts} expected={expected}')
    summary_rows.append({'pilot': pilot.name, 'frames': expected, 'RT_images': counts['rgb_rt'], 'PT_images': counts['rgb_pt'], 'resolution': f'{config["camera"]["resolution"]["width"]} x {config["camera"]["resolution"]["height"]}', 'seed': run['seed'], 'lighting': config['experiment_controller']['lighting_scenario'], 'fill_light': config['experiment_controller']['fill_light_kind'], 'sealed_files': manifest['file_count'], 'sealed_bytes': manifest['total_bytes'], 'run_id': run['run_id'], 'jobs': ', '.join(str(job) for job in manifest['jobs']), 'manifest_sha256': sha(pilot / 'manifest.json')})
    for example in CONFIG['examples']:
        tag = example['frame']
        folder = pilot / 'run/dataset'
        names = [f'rgb_{mode}_{tag}.png' for mode in MODES] + [f'semantic_segmentation_{tag}.png', f'segmentation_classes_{tag}.json', f'frame_{tag}.json']
        for name in names:
            path = folder / name
            entry = manifest['files']['run/dataset/' + name]
            digest = sha(path)
            if digest != entry['sha256'] or path.stat().st_size != entry['bytes']:
                raise ValueError(f'Sealed input mismatch: {path}')
            inputs.append({'path': str(path), 'sha256': digest, 'bytes': path.stat().st_size})
        record = json.loads((folder / f'frame_{tag}.json').read_text())
        if record['frame_id'] != int(tag):
            raise ValueError(f'Frame identity mismatch: {pilot.name}/{tag}')
        selected.append({'pilot': pilot.name, 'frame': tag, 'folder': folder, 'example': example})
    print(f'pilot={pilot.name} frames={expected} resolution={summary_rows[-1]["resolution"]} lighting={summary_rows[-1]["lighting"]} fill_light={summary_rows[-1]["fill_light"]} verified_selection={len(CONFIG["examples"])}', flush=True)
summary = pd.DataFrame(summary_rows)
summary.to_csv(OUTPUT / 'dataset_summary.csv', index=False)
atomic_json(OUTPUT / 'input_manifest.json', {'selection_rule': CONFIG['selection_rule'], 'files': inputs, 'pilots': summary_rows})
display(summary[['pilot', 'frames', 'resolution', 'seed', 'lighting', 'fill_light']])
display(Markdown(f'The retained inventory contains **{int(summary.frames.sum()):,} frame sets**, **{int(summary.RT_images.sum() + summary.PT_images.sum()):,} delivered RGB images** and **{int(summary.sealed_bytes.sum()):,} manifest-recorded bytes**. See `dataset_summary.csv` and `input_manifest.json` for per-run identities, job IDs and hashes.'))
print(f'inventory complete pilots={len(pilots)} selected_frame_sets={len(selected)} output={OUTPUT / "dataset_summary.csv"}', flush=True)

# %% [markdown]
# ## 4. Image Measurements
# ### 4.1 Visibility Diagnostics
# #### 4.1.1 Denominators & Limits
# Measure nonblack subject pixels, near-white subject luma and any-channel ceiling on delivered RGB. Use the semantic sidecar to exclude background and unlabelled pixels. Magenta marks subject pixels with at least one channel at the encoding ceiling. These diagnostics do not measure calibrated radiance, prove damage visibility or distinguish shadow from occlusion. Component percentages use each component's visible semantic area; absent components are not assigned a visibility score.

# %%
# Batch the selected delivered images on CUDA and retain fresh component measurements.
phase = 'measurements'
cache_identity = {**identity, 'input_manifest_sha256': sha(OUTPUT / 'input_manifest.json')}
cache_key = hashlib.sha256(json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()
cache = OUTPUT / 'measurements.json'
images, masks, class_maps, records = [], [], [], []
print(f'image decode start selected_frame_sets={len(selected)} modes={MODES}', flush=True)
for item in tqdm(selected, desc='Decode selected frames'):
    folder, tag = item['folder'], item['frame']
    mask = np.asarray(Image.open(folder / f'semantic_segmentation_{tag}.png').convert('RGBA'))
    mapping = json.loads((folder / f'segmentation_classes_{tag}.json').read_text())['classes']
    for mode in MODES:
        images.append(np.asarray(Image.open(folder / f'rgb_{mode}_{tag}.png').convert('RGB')))
        masks.append(mask)
        class_maps.append(mapping)
        records.append({'pilot': item['pilot'], 'frame': tag, 'mode': mode})
if len({image.shape for image in images}) != 1:
    raise ValueError('Batch requires equal delivered dimensions; split differing resolutions without resizing')
rgb = cp.asarray(np.stack(images))
semantic = cp.asarray(np.stack(masks))
fg = cp.zeros(rgb.shape[:-1], dtype=cp.bool_)
class_masks = []
for index, mapping in enumerate(class_maps):
    local = {}
    for color, info in mapping.items():
        if set(info['class'].split(',')) <= {'BACKGROUND', 'UNLABELLED', 'background', 'unlabelled'}:
            continue
        rgba = cp.asarray([int(value.strip()) for value in color.strip('()[]').split(',')], dtype=cp.uint8)
        region = cp.all(semantic[index] == rgba, axis=-1)
        local[info['class']] = region
        fg[index] |= region
    class_masks.append(local)
nonblack = cp.any(rgb > 0, axis=-1)
ceiling = cp.any(rgb >= CEILING, axis=-1)
luma = rgb.astype(cp.float64) @ cp.asarray([0.299, 0.587, 0.114])
nearwhite = luma >= NEAR_WHITE
counts = fg.sum(axis=(1, 2))
if bool(cp.any(counts == 0)):
    raise ValueError('Selected image has no labeled subject')
if cache.exists():
    cached = json.loads(cache.read_text())
    if cached['cache_key'] != cache_key:
        raise ValueError('Review cache identity changed; use a new output directory')
    measured, component_rows = cached['measurements'], cached['components']
    print(f'cache hit path={cache} key={cache_key[:12]} age_s={time.time()-cache.stat().st_mtime:.3f} wall_s_saved={cached["elapsed_s"]:.3f}', flush=True)
else:
    print(f'cache miss path={cache} key={cache_key[:12]} effective_device_batch={len(records)}', flush=True)
    started = time.monotonic()
    measured, component_rows = [], []
    for index, record in enumerate(records):
        count = int(counts[index].item())
        measured.append({**record, 'subject_pixels': count, 'frame_pixels': int(fg[index].size), 'subject_nonblack_pct': float((nonblack[index] & fg[index]).sum().item() / count * 100), 'subject_near_white_pct': float((nearwhite[index] & fg[index]).sum().item() / count * 100), 'subject_channel_ceiling_pct': float((ceiling[index] & fg[index]).sum().item() / count * 100), 'subject_median_luma': float(cp.median(luma[index][fg[index]]).item()), 'frame_nonblack_pct': float(nonblack[index].mean().item() * 100)})
        for name, region in class_masks[index].items():
            visible = int(region.sum().item())
            if visible:
                component_rows.append({**record, 'component': name, 'visible_pixels': visible, 'ceiling_pixels': int((ceiling[index] & region).sum().item()), 'nonblack_pct': float((nonblack[index] & region).sum().item() / visible * 100), 'ceiling_pct': float((ceiling[index] & region).sum().item() / visible * 100)})
    cp.cuda.Stream.null.synchronize()
    atomic_json(cache, {'cache_key': cache_key, 'identity': cache_identity, 'measurements': measured, 'components': component_rows, 'elapsed_s': time.monotonic() - started})
metrics, components = pd.DataFrame(measured), pd.DataFrame(component_rows)
metrics.to_csv(OUTPUT / 'image_measurements.csv', index=False)
components.to_csv(OUTPUT / 'component_measurements.csv', index=False)
display(metrics[['pilot', 'frame', 'mode', 'subject_nonblack_pct', 'subject_near_white_pct', 'subject_channel_ceiling_pct']].round(3))
print(f'measurements complete images={len(measured)} component_rows={len(components)} device_pool_bytes={cp.get_default_memory_pool().total_bytes()} output={cache}', flush=True)

# %% [markdown]
# ### 4.2 Review Panels
# #### 4.2.1 Delivered Pixels & Subject Detail
# Use unchanged RGB for the delivered-image panel. Display ceiling marks only in the diagnostic overlay. Keep both rendering modes visible, and include the other pilot as a separate repeat-run comparison. Crops enlarge the rendered subject without exposure correction or invented detail.

# %%
# Define the review presentation and preserve figure sidecars alongside every image.
def show_example(example):
    global phase
    phase = 'frame_' + example['frame']
    display(Markdown(f'**Owner decision: {example["decision"]}.**\n\n{example["owner_observation"]}\n\n**Nominal capture:** {example["nominal_acceptance"]}. **Evidence retention:** {example["special_case_retention"]}.\n\n**Requested correction:** {example["requested_action"]}'))
    for pilot in pilots:
        indices = [index for index, row in enumerate(records) if row['pilot'] == pilot.name and row['frame'] == example['frame']]
        fig, axes = plt.subplots(len(indices), 3, figsize=(FIG_W, FIG_H), squeeze=False)
        for row, index in enumerate(indices):
            marked = rgb[index].copy()
            marked[ceiling[index] & fg[index]] = cp.asarray([CEILING, 0, CEILING], dtype=cp.uint8)
            for col, (array, label) in enumerate(((rgb[index], 'Delivered RGB'), (marked, 'Channel Ceiling In Magenta'), (semantic[index, ..., :3], 'Semantic Mask'))):
                axes[row, col].imshow(cp.asnumpy(array))
                axes[row, col].set_title(f'{records[index]["mode"].upper()} | {label}')
                axes[row, col].axis('off')
        fig.suptitle(f'{pilot.name} | Frame {example["frame"]} | B1 Source-Lighting Capture')
        fig.tight_layout()
        stem = f'{pilot.name}_{example["frame"]}'
        path = OUTPUT / (stem + '.png')
        fig.savefig(path, dpi=DPI)
        display(fig)
        plt.close(fig)
        rows = metrics[(metrics.pilot == pilot.name) & (metrics.frame == example['frame'])]
        display(rows[['mode', 'subject_nonblack_pct', 'subject_near_white_pct', 'subject_channel_ceiling_pct', 'subject_median_luma']].round(3))
        atomic_json(OUTPUT / (stem + '.sidecar.json'), {'frame': example['frame'], 'pilot': pilot.name, 'measurements': rows.to_dict(orient='records'), 'input_manifest_sha256': sha(OUTPUT / 'input_manifest.json'), 'image_sha256': sha(path), 'overlay_rule': f'Subject pixels with any channel >= {CEILING}; no brightness correction'})
    indices = [index for index, row in enumerate(records) if row['pilot'] == pilots[0].name and row['frame'] == example['frame']]
    fig, axes = plt.subplots(1, len(indices), figsize=(FIG_W, FIG_H / 2), squeeze=False)
    bounds = []
    for column, index in enumerate(indices):
        yy, xx = cp.nonzero(fg[index])
        left, right = max(0, int(xx.min().item()) - CROP_MARGIN), min(rgb.shape[2], int(xx.max().item()) + CROP_MARGIN + 1)
        top, bottom = max(0, int(yy.min().item()) - CROP_MARGIN), min(rgb.shape[1], int(yy.max().item()) + CROP_MARGIN + 1)
        axes[0, column].imshow(cp.asnumpy(rgb[index, top:bottom, left:right]))
        axes[0, column].set_title(f'{records[index]["mode"].upper()} | Subject Detail | Unchanged Exposure')
        axes[0, column].axis('off')
        bounds.append({'mode': records[index]['mode'], 'xyxy': [left, top, right, bottom]})
    fig.tight_layout()
    path = OUTPUT / f'detail_{example["frame"]}.png'
    fig.savefig(path, dpi=DPI)
    display(fig)
    plt.close(fig)
    atomic_json(path.with_suffix('.sidecar.json'), {'pilot': pilots[0].name, 'frame': example['frame'], 'bounds': bounds, 'image_sha256': sha(path), 'input_manifest_sha256': sha(OUTPUT / 'input_manifest.json')})
    relevant = components[(components.pilot == pilots[0].name) & (components.frame == example['frame'])]
    display(relevant[['mode', 'component', 'visible_pixels', 'ceiling_pixels', 'nonblack_pct', 'ceiling_pct']].round(3))
    print(f'example complete frame={example["frame"]} pilots={len(pilots)} decision={example["decision"]}', flush=True)
print(f'review panels ready examples={len(CONFIG["examples"])} figure_size={FIG_W}x{FIG_H} dpi={DPI}', flush=True)

# %% [markdown]
# ## 5. Frame 0194
# ### 5.1 Difficult Case & Lighting Correction
# #### 5.1.1 Owner Review
# Reject this V1 capture; retain it only as difficult-case evidence and defer the lighting correction to V2. Review the solar-panel middle section and optical mirror visibility. A low clipping score alone cannot establish that diagnostic detail is visible. Use the measurements and images below for this B1 frame rather than importing the earlier diagnostic-run scores.

# %%
# Present the first owner-selected example from the review configuration.
show_example(CONFIG['examples'][0])

# %% [markdown]
# ## 6. Frame 0189
# ### 6.1 Correction Required
# #### 6.1.1 Revised Owner Review
# Reject this V1 capture now and defer correction to the V2 handoff because dark areas hide detail and bright areas may remove information from the gold mirror region. This supersedes the earlier description of highlights as acceptable. At the V2 handoff, test inspector lighting together with exposure and light direction; extra illumination alone can worsen clipping.

# %%
# Present the revised second example without carrying over its earlier acceptance.
show_example(CONFIG['examples'][1])

# %% [markdown]
# ## 7. Frame 0118
# ### 7.1 Component Visibility
# #### 7.1.1 Difficult Case & Correction
# Reject this V1 capture; retain it only as difficult-case evidence and request inspector lighting in the V2 handoff. Keep the owner's observation about the middle solar-panel section distinct from demonstrated safe-zone behavior. A missing visual feature does not establish that no controller warning will occur. Report visible component denominators below rather than the earlier diagnostic-run strut counts.

# %%
# Present the third example with component-specific visibility diagnostics.
show_example(CONFIG['examples'][2])

# %% [markdown]
# ## 8. Frame 0022
# ### 8.1 Nominal Capture Rejection
# #### 8.1.1 Lighting Requirement
# Record the owner's rejection of the current V1 capture. Defer inspector-lighting correction to the V2 handoff. Required inspection detail must not be effectively black when inspector lighting is part of the capture contract. Preserve the original as rejected-capture evidence and validate the corrected capture before accepting it. The historical nonblack-floor failure label is a review reference, not a claim that B1 repeats the earlier run's measurements.

# %%
# Present the rejected nominal example and its actual B1 measurements.
show_example(CONFIG['examples'][3])

# %% [markdown]
# ## 9. Agreement & Follow-Up
# ### 9.1 Recorded Owner Decisions
# #### 9.1.1 Acceptance Meaning
# Keep the existing pre-v6 acceptance criteria unchanged. Reject a V1 image when any applicable required test fails; missing or unrun required evidence cannot establish acceptance. Separate retention from acceptance: keeping a difficult frame does not approve it as a nominal capture. Accept legitimate highlights only when task-relevant detail is retained. Reject current captures when darkness or clipping fails the existing criteria; defer the requested correction to V2. Mark occluded or unobservable components as unavailable rather than interpreting them as healthy. The examples document owner judgements; they do not establish a universal numeric threshold or measured downstream model accuracy.
#
# ### 9.2 Correction & Re-Review
# #### 9.2.1 Remaining Agreement
# Complete the V1 rejection report, failure census and reviewer confirmation using the existing criteria. Keep G2-03 validation-suite completion separate from dataset acceptance: a credible validator must reject unsuitable V1 inputs, and rejecting them does not approve the batch. Do not wait for V2 lighting to document those rejections. For the V2 handoff, specify inspector-light settings and an exposure strategy through the generation configuration. Recapture matched views with scene, frame identities, camera poses and seeds retained. Compare before and after on component detail, shadow visibility and clipping, and test the perception task when labels and a model evaluation are available. Record reviewer names and decisions before treating this as a jointly ratified acceptance policy. Do not infer reviewer approval from an empty acknowledgement field.

# %%
# Save the explicit agreement and distinguish owner decisions from pending counterpart review.
phase = 'agreement'
agreement = pd.DataFrame([{'frame': row['frame'], 'owner_decision': row['decision'], 'nominal_capture': row['nominal_acceptance'], 'correction': row['requested_action'], 'counterpart_review': 'Pending'} for row in CONFIG['examples']])
agreement.to_csv(OUTPUT / 'agreement.csv', index=False)
atomic_json(OUTPUT / 'agreement.sidecar.json', {'source': str(CONFIG_PATH), 'source_sha256': sha(CONFIG_PATH), 'status': CONFIG['agreement_status'], 'dataset_root': str(DATASET), 'release_authorization': False, 'decisions': CONFIG['examples']})
display(agreement[['frame', 'owner_decision', 'counterpart_review']])
print(f'agreement saved path={OUTPUT / "agreement.csv"} owner_decisions={len(agreement)} counterpart_review=pending release_authorization=False', flush=True)

# %% [markdown]
# ## 10. Resources & Artifacts
# ### 10.1 Execution Evidence
# #### 10.1.1 Checkpoints & Reuse
# Keep the executed notebook, exports, input hashes, measured CSV files and figure sidecars together. Reuse the measurement checkpoint only when its full input and source identity matches. Shared GPU and host counters include co-tenants and are not per-job utilization claims.

# %%
# Retain telemetry, a compute plot and the final artifact manifest.
phase = 'complete'
stop.set()
thread.join()
resource = pd.DataFrame(telemetry)
resource.to_csv(OUTPUT / 'telemetry.csv', index=False)
fig, axes = plt.subplots(3, 1, figsize=(FIG_W, FIG_H), sharex=True)
for axis, columns in zip(axes, [('cpu_pct', 'gpu_pct'), ('gpu_memory_gib', 'ram_gib'), ('disk_gib', 'network_gib')]):
    for column in columns:
        values = resource[column] - resource[column].iloc[0] if column in ('disk_gib', 'network_gib') else resource[column]
        axis.plot(resource.elapsed_s, values, label=column)
    axis.legend()
axes[-1].set_xlabel('Elapsed Seconds; Shared Device & Host Counters Include Co-Tenants')
fig.tight_layout()
fig.savefig(OUTPUT / 'compute.png', dpi=DPI)
display(fig)
plt.close(fig)
atomic_json(OUTPUT / 'compute.sidecar.json', {'source': 'telemetry.csv', 'sha256': sha(OUTPUT / 'telemetry.csv'), 'columns': list(resource.columns)})
atomic_json(OUTPUT / 'artifact_manifest.json', {'job_id': os.environ['SLURM_JOB_ID'], 'cache_key': cache_key, 'elapsed_s': time.monotonic() - START, 'files': [{'path': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path)} for path in sorted(OUTPUT.iterdir()) if path.is_file() and path.name != 'artifact_manifest.json']})
print(f'complete elapsed_s={time.monotonic()-START:.3f} frames_reviewed={len(selected)} image_modes_measured={len(metrics)} checkpoint={cache} agreement={OUTPUT / "agreement.csv"} manifest={OUTPUT / "artifact_manifest.json"}', flush=True)
