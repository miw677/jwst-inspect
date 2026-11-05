# %% [markdown]
# # 1. Raster & RTX Visual Review
# Review camera-diverse corresponding views from the G2-24 Raster candidate and the existing RTX reference. Use this gallery for qualitative Group 3 review, not dataset acceptance or model selection. Preserve the existing held-out split for later inference.
#
# ## Contents
# - [1.1 Runtime](#11-runtime)
# - [1.2 Sources & Selection](#12-sources--selection)
# - [1.3 Comparison Gallery](#13-comparison-gallery)
# - [1.4 Results & Limits](#14-results--limits)

# %% [markdown]
# ## 1.1 Runtime
# #### 1.1.1 Parameters & Allocation
# Run inside a scheduled GPU allocation. Keep all source buffers unchanged and write derived review outputs to a fresh attempt directory.

# %%
# Configure the review and report installed dependencies and the granted device.
import os  # configurable parameters
import sys  # installed GPU library path
import json  # provenance records
import csv  # frame archive index
import io  # in-memory archive buffers
import hashlib  # source identity
import subprocess  # archive extraction and telemetry
import time  # elapsed time
import random  # deterministic selection
import threading  # background compute telemetry
from pathlib import Path  # source and output locations
from concurrent.futures import ThreadPoolExecutor  # bounded independent archive reads
import numpy as np  # buffer decoding
import matplotlib.pyplot as plt  # comparison figures
from PIL import Image  # reference PNG decoding
from IPython.display import display, Image as NotebookImage  # embedded figure outputs
from tqdm.auto import tqdm  # progress reporting
import psutil  # CPU and memory telemetry
sys.path.append(os.environ.get('R24_TORCH_SITE', '/data/shared/env/miniforge3/envs/jwst-rl/lib/python3.11/site-packages'))
import torch  # CUDA selection and image conversion
START = time.monotonic()
RUN_MODE = os.environ.get('RUN_MODE', 'full')
SEED = int(os.environ.get('R24_SEED', '50'))
COUNT = int(os.environ.get('R24_COUNT', '12' if RUN_MODE == 'full' else '2'))
WORKERS = int(os.environ.get('R24_IO_WORKERS', '2'))
PERCENTILE = float(os.environ.get('R24_DISPLAY_PERCENTILE', '99.5'))
GAIN_OVERRIDE = os.environ.get('R24_DISPLAY_GAIN')
DPI = int(os.environ.get('R24_DPI', '110'))
INTERVAL = float(os.environ.get('R24_TELEMETRY_SECONDS', '2'))
ROOT = Path(os.environ.get('R24_DATA', '/data/groups/benchmark/runs/g2_24_raster_v2_10k_candidate'))
RTX = Path(os.environ.get('R24_RTX', '/data/groups/benchmark/runs/group1_v2_10k_11173_candidate/dataset'))
OUT = Path(os.environ['R24_OUT'])
assert RUN_MODE in ('full', 'test') and COUNT > 0 and WORKERS > 0
assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
assert torch.cuda.device_count() == 1
OUT.mkdir(parents=True, exist_ok=False)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda')
GPU = torch.cuda.get_device_properties(DEVICE)
print(f'job={os.environ["SLURM_JOB_ID"]} device={GPU.name} uuid={GPU.uuid} VRAM={GPU.total_memory} CUDA={torch.version.cuda} torch={torch.__version__} numpy={np.__version__} mode={RUN_MODE} samples={COUNT} IO_workers={WORKERS}', flush=True)
print(subprocess.check_output(['jwst-gpu-budget'], text=True))
TELEMETRY = []
STOP = threading.Event()
def sample_compute():
    while not STOP.is_set():
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,utilization.gpu,memory.used', '--format=csv,noheader,nounits'], text=True)
        line = next(x for x in raw.splitlines() if str(GPU.uuid) in x)
        fields = line.split(',')
        TELEMETRY.append({'seconds': time.monotonic()-START, 'cpu_pct': psutil.cpu_percent(), 'ram_gib': psutil.Process().memory_info().rss/2**30, 'gpu_pct': float(fields[-2]), 'gpu_mib': float(fields[-1]), 'read_gib': psutil.disk_io_counters().read_bytes/2**30, 'network_gib': psutil.net_io_counters().bytes_recv/2**30})
        STOP.wait(INTERVAL)
THREAD = threading.Thread(target=sample_compute, daemon=True)
THREAD.start()
print(f'Telemetry started; output={OUT}', flush=True)

# %% [markdown]
# ## 1.2 Sources & Selection
# #### 1.2.1 Camera Diversity
# Select views by greedy farthest-point sampling of normalized camera direction plus normalized camera range, starting with the configured seed. Read cameras from the hash-bound replay-plan chunks; retain exact frame and archive identities. This deliberately varied sample does not estimate dataset-wide quality or error rates.

# %%
# Verify the source manifests and select diverse camera metadata on CUDA.
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
provenance = json.loads((ROOT/'evidence/source_provenance.json').read_text())
plan_path = ROOT/'manifests/replay_plan.json'
assert sha(plan_path) == provenance['replay_plan_sha256']
plan = json.loads(plan_path.read_text())
views = []
source_hashes = {str(plan_path): sha(plan_path), str(ROOT/'frame_archive_index.csv'): sha(ROOT/'frame_archive_index.csv')}
for chunk in plan['chunks']:
    path = ROOT/'manifests'/chunk['views_file']
    assert sha(path) == chunk['views_sha256']
    source_hashes[str(path)] = sha(path)
    views.extend(json.loads(path.read_text()))
with (ROOT/'frame_archive_index.csv').open() as handle:
    index = list(csv.DictReader(handle))
by_name = {v['name']: v for v in views}
assert len(by_name) == len(views) == len(index) == plan['frame_count']
assert len({r['frame_index'] for r in index}) == len(index)
assert {r['image_id'] for r in index} == set(by_name)
ordered = sorted(index, key=lambda x: int(x['frame_index']))
positions = torch.tensor([by_name[r['image_id']]['position'] for r in ordered], device=DEVICE)
targets = torch.tensor([by_name[r['image_id']]['look_at'] for r in ordered], device=DEVICE)
delta = positions-targets
ranges = delta.norm(dim=1, keepdim=True)
features = torch.cat((delta/ranges, (ranges-ranges.min())/(ranges.max()-ranges.min())), dim=1)
chosen = [random.randrange(len(ordered))]
nearest = torch.full((len(ordered),), float('inf'), device=DEVICE)
assert COUNT <= len(ordered)
while len(chosen) < COUNT:
    nearest = torch.minimum(nearest, ((features-features[chosen[-1]])**2).sum(dim=1))
    nearest[chosen] = -1
    chosen.append(int(nearest.argmax()))
selected = [dict(ordered[i], camera_range=float(ranges[i].item()), position=by_name[ordered[i]['image_id']]['position']) for i in chosen]
(OUT/'selection.json').write_text(json.dumps({'rule': 'seeded farthest point: unit direction plus min-max range', 'seed': SEED, 'source_hashes': source_hashes, 'selected': selected}, indent=2))
print(f'Indexed={len(index)} unique_frames={len(by_name)} selected={len(selected)} frame_ids={[r["frame_index"] for r in selected]}', flush=True)

# %% [markdown]
# #### 1.2.2 Shared Archive Inputs
# Read only each selected HdrColor member from the shared compressed archives, using bounded independent I/O workers. Record its SHA256 and the reference PNG hashes. Validate selected camera positions and targets against RTX frame metadata. These checks do not certify every archive or camera calibration.

# %%
# Load exact indexed members and retain source-bound hashes without modifying the candidate.
def load_frame(row):
    archive = ROOT/row['archive']
    member = row['archive_member_prefix']+'HdrColor.npy'
    print(f'Loading frame={row["frame_index"]} archive={archive.name} member={member}', flush=True)
    raw = subprocess.check_output(['tar', '--use-compress-program=zstd', '-xOf', str(archive), member])
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    assert array.shape == (plan['resolution'][1], plan['resolution'][0], 4) and array.dtype == np.float32
    fid = f'{int(row["frame_index"]):04d}'
    frame_path = RTX/f'frame_{fid}.json'
    frame = json.loads(frame_path.read_text())
    camera = next(iter(frame['cameras'].values()))
    view = by_name[row['image_id']]
    assert np.allclose(camera['position'], view['position'], rtol=0, atol=1e-8)
    assert np.allclose(camera['look_at'], view['look_at'], rtol=0, atol=1e-8)
    paths = [RTX/f'rgb_rt_{fid}.png', RTX/f'rgb_pt_{fid}.png']
    images = [np.asarray(Image.open(p).convert('RGB')).copy() for p in paths]
    assert all(im.shape == array.shape[:2]+(3,) for im in images)
    record = dict(row, member=member, raster_sha256=hashlib.sha256(raw).hexdigest(), reference_sha256={str(p): sha(p) for p in paths+[frame_path]}, camera_metadata_match=True)
    return array, images, record
with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    loaded = list(tqdm(pool.map(load_frame, selected), total=len(selected), desc='Shared archive views'))
print(f'Loaded={len(loaded)} full_resolution_pairs camera_position_and_target_match=true elapsed_s={time.monotonic()-START:.2f}', flush=True)

# %% [markdown]
# ## 1.3 Comparison Gallery
# #### 1.3.1 Display Contract
# Show gain-one Raster beside a shared logarithmic HDR preview: log1p(linear RGB) / log1p(shared white), followed by the sRGB transfer and clipping. Derive the shared white from the maximum selected per-view foreground percentile. Report the exposure and clipping in outputs. Keep the same white point across all logarithmic preview panels; leave RT/PT PNG bytes unchanged. The logarithmic stretch is a viewing aid, not approved model preprocessing or photometric equivalence. The nvdiffrast lane uses PreviewSurface shading, shadow maps and direct distant lighting without bounce light or scene reflections; RTX uses different rendering and display pipelines.

# %%
# Compute a single selected-sample exposure on CUDA and preserve unscaled range statistics.
levels = []
statistics = []
for array, _, record in loaded:
    tensor = torch.from_numpy(array).to(DEVICE)
    assert torch.isfinite(tensor).all()
    rgb = tensor[..., :3]
    foreground = tensor[..., 3] > 0
    values = rgb[foreground].flatten()
    assert values.numel() and (values >= 0).all()
    level = float(torch.quantile(values, PERCENTILE/100).item())
    levels.append(level)
    statistics.append({'frame_index': record['frame_index'], 'raw_min': float(values.min()), 'raw_max': float(values.max()), 'foreground_percentile': level, 'foreground_fraction': float(foreground.float().mean())})
GAIN = float(GAIN_OVERRIDE) if GAIN_OVERRIDE else 1/max(levels)
assert np.isfinite(GAIN) and GAIN > 0
print(f'Raster_log_preview_inverse_white={GAIN:.9g} rule=1/max(per-view_foreground_p{PERCENTILE}) override={GAIN_OVERRIDE} transfer=log1p_normalized_then_sRGB clamp=[0,1] RT_PT=unchanged_PNG', flush=True)
(OUT/'display_contract.json').write_text(json.dumps({'gain': GAIN, 'percentile': PERCENTILE, 'override': GAIN_OVERRIDE, 'statistics': statistics, 'transfer': 'log1p(rgb)/log1p(1/gain), then sRGB; separate gain-one clipped sRGB panel', 'qualification': 'qualitative display only; not model preprocessing'}, indent=2))

# %% [markdown]
# #### 1.3.2 Corresponding Views
# Compare shape, occlusion, thin structures, material appearance and shadows at the same frame identity. Use the adjacent gain-one Raster panel to see how the explicitly nonphysical logarithmic display stretch changes visibility. Inspect full-resolution source inputs separately when a thumbnail hides detail.

# %%
# Convert full-resolution Raster arrays on CUDA and show reproducible comparison panels.
for (array, images, record), stats in tqdm(list(zip(loaded, statistics)), desc='Comparison panels'):
    rgb = torch.from_numpy(array[..., :3].copy()).to(DEVICE)
    displays = []
    for logarithmic in (False, True):
        linear = (torch.log1p(rgb.clamp(min=0))/np.log1p(1/GAIN) if logarithmic else rgb).clamp(0, 1)
        srgb = torch.where(linear <= 0.0031308, linear*12.92, 1.055*linear.pow(1/2.4)-0.055)
        displays.append(srgb.cpu().numpy())
    stats['clipped_channel_fraction_shared_gain'] = float((rgb*GAIN > 1).float().mean())
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    titles = ['Raster: gain 1 + sRGB', f'Raster: shared log HDR preview, white={1/GAIN:.3g}', 'RTX RealTimePathTracing: original PNG', 'RTX PathTracing: original PNG']
    for ax, image, title in zip(axes.flat, displays+images, titles):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(f'Frame {record["frame_index"]} | range {record["camera_range"]:.2f} scene units | qualitative comparison')
    stem = f'comparison_{int(record["frame_index"]):04d}'
    fig.savefig(OUT/f'{stem}.png', dpi=DPI)
    (OUT/f'{stem}.sidecar.json').write_text(json.dumps({'sources': record, 'display_gain': GAIN, 'raw_statistics': stats, 'titles': titles}, indent=2))
    display(NotebookImage(filename=str(OUT/f'{stem}.png')))
    plt.close(fig)
    print(f'frame={record["frame_index"]} shared_gain_clipped_channels={stats["clipped_channel_fraction_shared_gain"]:.6f} saved={OUT/stem}', flush=True)

# %% [markdown]
# ## 1.4 Results & Limits
# #### 1.4.1 Review Boundary
# Retain this gallery as development review evidence. Do not infer full semantic alignment, dataset quality acceptance, calibrated RGB equivalence, model performance, or flight-based completion from these selected views. Preserve the reference dataset's documented RT content-floor failures. Consult the original seven-pose pilot separately; its alignment checks do not certify this selected subset.

# %%
# Save provenance and compute telemetry and show the final measured resource trace.
STOP.set()
THREAD.join()
assert TELEMETRY, 'No telemetry samples retained'
(OUT/'telemetry.json').write_text(json.dumps(TELEMETRY, indent=2))
(OUT/'review_manifest.json').write_text(json.dumps({'job_id': os.environ['SLURM_JOB_ID'], 'mode': RUN_MODE, 'gain': GAIN, 'selected': [x[2] for x in loaded], 'statistics': statistics, 'source_hashes': source_hashes, 'elapsed_s': time.monotonic()-START, 'gpu': GPU.name, 'uuid': str(GPU.uuid), 'torch': torch.__version__, 'numpy': np.__version__}, indent=2))
fig, axes = plt.subplots(3, 1, figsize=(12, 8), constrained_layout=True)
seconds = [r['seconds'] for r in TELEMETRY]
for key in ('cpu_pct', 'gpu_pct'):
    axes[0].plot(seconds, [r[key] for r in TELEMETRY], label=key)
for key in ('ram_gib', 'gpu_mib'):
    axes[1].plot(seconds, [r[key]/1024 if key == 'gpu_mib' else r[key] for r in TELEMETRY], label=key)
for key in ('read_gib', 'network_gib'):
    axes[2].plot(seconds, [r[key]-TELEMETRY[0][key] for r in TELEMETRY], label=key)
for ax, label in zip(axes, ('Utilization %', 'Memory GiB', 'Host I/O Delta GiB')):
    ax.set_ylabel(label)
    ax.legend()
axes[-1].set_xlabel('Elapsed seconds; GPU and host I/O include co-tenant activity')
fig.savefig(OUT/'compute.png', dpi=DPI)
display(NotebookImage(filename=str(OUT/'compute.png')))
plt.close(fig)
(OUT/'compute.sidecar.json').write_text(json.dumps({'telemetry': TELEMETRY, 'scope': 'process RAM; host CPU and IO; allocated GPU total activity includes co-tenants'}, indent=2))
print(f'Completed views={len(loaded)} metadata_matches={sum(r[2]["camera_metadata_match"] for r in loaded)} elapsed_s={time.monotonic()-START:.2f} output={OUT} restart=rerun_in_fresh_attempt no_quality_or_inference_acceptance_claimed', flush=True)
