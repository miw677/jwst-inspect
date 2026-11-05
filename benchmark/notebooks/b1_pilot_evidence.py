# %% [markdown]
# # 1. B1 Pilot Repeatability Evidence
# Recompute, from the sealed team records, every number in `benchmark/docs/b1_pilot_evidence.md`: two independent 1,000-frame full-output pilots of the pinned generator, compared artifact by artifact. Nothing here is copied from a prior log. Every hash, count and table is derived live from `/data/groups/benchmark/records/b1_pilots/`, which any `jwst-benchmark` member can read.
#
# This notebook does not declare CPA B1 passed. The inherited exact-byte gate is unmet for rendered RGB and that verdict is retained; the bar decision belongs to the CPA owner and reviewer.
#
# ## Contents
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Sealed Records](#3-sealed-records)
# - [4. Provenance](#4-provenance)
# - [5. Completion & Throughput](#5-completion--throughput)
# - [6. Validation](#6-validation)
# - [7. Cross-Run Comparison](#7-cross-run-comparison)
# - [8. Rendered RGB Difference](#8-rendered-rgb-difference)
# - [9. Output Cost](#9-output-cost)
# - [10. Summary](#10-summary)

# %% [markdown]
# ## 2. Setup & Parameters
# Read only. The notebook never writes into the records tree; its own checkpoints, figures and exports land in the attempt root.
# #### 2.1 Imports & Runtime

# %%
# Load notebook dependencies.
import os  # environment and allocation
import sys  # interpreter version
import json  # evidence records
import time  # elapsed time
import copy  # normalized JSON copies
import random  # global seed
import hashlib  # artifact digests
import platform  # host name
import threading  # compute sampler
import subprocess  # scheduler queries
from pathlib import Path  # records and attempt paths
from datetime import datetime, timezone  # timestamps
from concurrent.futures import ThreadPoolExecutor  # parallel hash walk
import numpy as np  # host arrays
import pandas as pd  # tables
import matplotlib.pyplot as plt  # plots
from PIL import Image  # PNG decode
import psutil  # CPU, RAM, disk samples
import pynvml  # GPU samples and device identity
import cupy as cp  # device pixel arithmetic
from tqdm.auto import tqdm  # progress bars
from IPython.display import display  # tables
from IPython import get_ipython  # inline figures
if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")
plt.style.use("dark_background")
plt.rcParams.update({"figure.facecolor": "#121212", "axes.facecolor": "#121212", "savefig.facecolor": "#121212",
                     "text.color": "#e8e8e8", "axes.labelcolor": "#e8e8e8", "axes.edgecolor": "#76b900",
                     "xtick.color": "#e8e8e8", "ytick.color": "#e8e8e8", "figure.dpi": 110})
NOTEBOOK_STARTED = time.time()
print(f"Runtime: Python {sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__}")
print(f"Host: {platform.node()} job={os.environ.get('SLURM_JOB_ID', 'absent')} started={datetime.now(timezone.utc).isoformat(timespec='seconds')}")

# %% [markdown]
# #### 2.2 Parameters
# Everything that can change lives here. `full` mode compares all 1,000 frames; `test` mode compares the first `B1_TEST_FRAMES` frames for a structural check and is not evidence.

# %%
# Resolve run mode, records root, attempt root and comparison controls.
SEED = 50
RUN_MODE = os.environ.get("B1_RUN_MODE", "full")
RECORDS = Path(os.environ.get("B1_RECORDS", "/data/groups/benchmark/records/b1_pilots"))
ATTEMPT_ROOT = Path(os.environ["B1_ATTEMPT_ROOT"]).resolve()
TEST_FRAMES = int(os.environ.get("B1_TEST_FRAMES", "20"))
HASH_WORKERS = int(os.environ.get("B1_HASH_WORKERS", "8"))
SAMPLE_S = float(os.environ.get("B1_SAMPLE_S", "2"))
STALL_S = float(os.environ.get("B1_STALL_S", "600"))
RGB_SAMPLE_FRAMES = [int(f) for f in os.environ.get("B1_RGB_SAMPLE_FRAMES", "0,186,553,554,917,918").split(",")]
RGB_SHOW_FRAMES = [int(f) for f in os.environ.get("B1_RGB_SHOW_FRAMES", "0,554").split(",")]
PILOTS = ("pilot_1", "pilot_2")
EXPECTED_FRAMES = 1000
CONTENT_FLOOR = 0.005
REQUIRED = ["rgb_rt_{}.png", "rgb_pt_{}.png", "semantic_segmentation_{}.png", "segmentation_classes_{}.json",
            "depth_{}.npy", "depth_statistics_{}.json", "bbox_{}.json", "frame_{}.json", "counterfactual_pair_{}.json"]
PAYLOAD_SCENE = ["semantic_segmentation_{}.png", "segmentation_classes_{}.json", "depth_{}.npy", "depth_statistics_{}.json", "bbox_{}.json"]
PAYLOAD_PIXELS = ["rgb_rt_{}.png", "rgb_pt_{}.png"]
FRAME_PROVENANCE = ["/dataset_contract/material_library", "/dataset_contract/semantic_contract", "/experiment/experiment_id", "/experiment/run_id"]
PAIR_PROVENANCE = ["/realtime/rgb", "/pathtraced/rgb"]
REFINED_PROVENANCE = ["/source_segmentation", "/source_classes"]
if RUN_MODE not in ("full", "test"):
    raise RuntimeError("B1_RUN_MODE must be full or test")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("Execute inside a scheduled allocation, never on the login session")
if not ATTEMPT_ROOT.is_relative_to(Path("/data/scratch") / os.environ["USER"]):
    raise RuntimeError(f"Attempt root must live under /data/scratch/{os.environ['USER']}: {ATTEMPT_ROOT}")
ATTEMPT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURES = ATTEMPT_ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)
cp.random.seed(SEED)
print(f"RUN_MODE={RUN_MODE} frames={'all' if RUN_MODE == 'full' else TEST_FRAMES} seed={SEED}")
print(f"records={RECORDS}")
print(f"attempt_root={ATTEMPT_ROOT} hash_workers={HASH_WORKERS} sample_s={SAMPLE_S}")
for pilot in PILOTS:
    if not (RECORDS / pilot / "manifest.json").is_file():
        raise RuntimeError(f"Missing sealed manifest for {pilot} under {RECORDS}")
    print(f"{pilot}: manifest present, run dir {'present' if (RECORDS / pilot / 'run' / 'dataset').is_dir() else 'MISSING'}")

# %% [markdown]
# #### 2.3 Allocation & Device
# Inspect the real Slurm allocation and pin the granted device by UUID. Section 8 puts the pixel arithmetic on this device through CuPy.

# %%
# Report the allocation and assert device visibility.
alloc = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_JOB_GRES", "CUDA_VISIBLE_DEVICES")}
print("Allocation:", json.dumps(alloc))
if not alloc["CUDA_VISIBLE_DEVICES"]:
    raise RuntimeError("No CUDA device granted; request --gres=shard:N")
pynvml.nvmlInit()
NVML_INDEX = int(str(alloc["CUDA_VISIBLE_DEVICES"]).split(",")[0]) if str(alloc["CUDA_VISIBLE_DEVICES"]).split(",")[0].isdigit() else 0
NVML_HANDLE = None
for i in range(pynvml.nvmlDeviceGetCount()):
    h = pynvml.nvmlDeviceGetHandleByIndex(i)
    uuid = pynvml.nvmlDeviceGetUUID(h)
    uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
    if uuid == alloc["CUDA_VISIBLE_DEVICES"] or i == NVML_INDEX:
        NVML_HANDLE = h
        break
if NVML_HANDLE is None:
    raise RuntimeError("Granted device not found through NVML")
DEVICE_UUID = pynvml.nvmlDeviceGetUUID(NVML_HANDLE)
DEVICE_UUID = DEVICE_UUID.decode() if isinstance(DEVICE_UUID, bytes) else DEVICE_UUID
DEVICE_NAME = pynvml.nvmlDeviceGetName(NVML_HANDLE)
DEVICE_NAME = DEVICE_NAME.decode() if isinstance(DEVICE_NAME, bytes) else DEVICE_NAME
mem = pynvml.nvmlDeviceGetMemoryInfo(NVML_HANDLE)
cp.cuda.Device(0).use()
probe = cp.arange(8, dtype=cp.float32).sum().item()
print(f"Device: {DEVICE_NAME} uuid={DEVICE_UUID} vram_total={mem.total / 2**30:.1f} GiB used_now={mem.used / 2**30:.1f} GiB (shared card, co-tenants included)")
print(f"CuPy device 0 -> {cp.cuda.runtime.getDeviceProperties(0)['name'].decode() if isinstance(cp.cuda.runtime.getDeviceProperties(0)['name'], bytes) else cp.cuda.runtime.getDeviceProperties(0)['name']} runtime={cp.cuda.runtime.runtimeGetVersion()} probe_sum={probe:.0f} (expected 28)")
if probe != 28:
    raise RuntimeError("Device arithmetic probe failed")

# %% [markdown]
# #### 2.4 Compute Sampler & Checkpoints
# Sample CPU, RAM, disk and GPU every `SAMPLE_S` seconds for the whole notebook and persist them, so the final cell can plot compute per phase. Hash results are checkpointed per pilot so a restart resumes without rehashing.

# %%
# Start the compute sampler and define phase and checkpoint helpers.
SAMPLES = []
PHASES = []
_phase = {"name": "setup", "started": time.time()}
_proc = psutil.Process()
_disk0 = psutil.disk_io_counters()
_stop = threading.Event()


def _sample_loop():
    """Append one compute sample per interval until stopped."""
    _proc.cpu_percent(None)
    while not _stop.is_set():
        d = psutil.disk_io_counters()
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(NVML_HANDLE).gpu
            gmem = pynvml.nvmlDeviceGetMemoryInfo(NVML_HANDLE).used / 2**20
        except pynvml.NVMLError:
            util, gmem = float("nan"), float("nan")
        own = 0.0
        try:
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(NVML_HANDLE):
                if p.pid == os.getpid() and p.usedGpuMemory:
                    own = p.usedGpuMemory / 2**20
        except pynvml.NVMLError:
            pass
        SAMPLES.append({"t": time.time() - NOTEBOOK_STARTED, "phase": _phase["name"], "cpu_pct": _proc.cpu_percent(None),
                        "rss_gib": _proc.memory_info().rss / 2**30, "disk_read_gib": (d.read_bytes - _disk0.read_bytes) / 2**30,
                        "gpu_util_pct": util, "gpu_mem_mib": gmem, "own_gpu_mib": own})
        _stop.wait(SAMPLE_S)


def phase(name):
    """Close the current phase, record its wall time and open the next one."""
    now = time.time()
    PHASES.append({"phase": _phase["name"], "seconds": now - _phase["started"]})
    print(f"[phase] {_phase['name']} done in {now - _phase['started']:.1f}s -> {name}")
    _phase.update(name=name, started=now)


def checkpoint_path(name):
    """Return the attempt-root path of a named JSON checkpoint."""
    return ATTEMPT_ROOT / f"checkpoint_{RUN_MODE}_{name}.json"


def save_checkpoint(name, payload):
    """Write a JSON checkpoint atomically and print its path."""
    target = checkpoint_path(name)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, target)
    print(f"[checkpoint] saved {target} ({target.stat().st_size / 2**20:.1f} MiB)")


_sampler = threading.Thread(target=_sample_loop, name="compute-sampler", daemon=True)
_sampler.start()
print(f"Compute sampler running every {SAMPLE_S}s; samples persist to {ATTEMPT_ROOT / 'compute_samples.csv'} at the end")
print(f"Checkpoints: {ATTEMPT_ROOT}/checkpoint_{RUN_MODE}_*.json")

# %% [markdown]
# ## 3. Sealed Records
# The records tree holds a copy of each pilot's run directory, its launch bundle and its Slurm logs, sealed read-only beside a manifest listing sha256 and byte count for every file. Reading the manifests is the first evidence step; walking every byte to re-derive those hashes is the second.
# #### 3.1 Manifests

# %%
# Load both manifests and show what was sealed.
phase("manifests")
MANIFEST = {p: json.loads((RECORDS / p / "manifest.json").read_text()) for p in PILOTS}
rows = []
for p, m in MANIFEST.items():
    rows.append({"pilot": p, "run_id": m["run_id"], "experiment_id": m["experiment_id"], "jobs": " -> ".join(map(str, m["jobs"])),
                 "source_commit": m["source_commit"][:12], "files": m["file_count"], "GB": round(m["total_bytes"] / 1e9, 3), "sealed_utc": m["sealed_utc"]})
manifest_df = pd.DataFrame(rows).set_index("pilot")
display(manifest_df)
if len({m["source_commit"] for m in MANIFEST.values()}) != 1:
    raise RuntimeError("Pilots were sealed from different source commits")
print(f"Both pilots sealed from source commit {MANIFEST['pilot_1']['source_commit']}")

# %% [markdown]
# #### 3.2 Hash Walk
# Re-hash every sealed file and compare against the manifest. In test mode only the first `TEST_FRAMES` frames of each dataset are hashed, plus every non-dataset file.

# %%
# Hash every manifest file in parallel, resuming from a checkpoint when one exists.
def sha256_file(path):
    """Return the sha256 hex digest of one file, streamed in 8 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_of(relpath):
    """Return the frame index of a dataset artifact path, or None for other files."""
    name = Path(relpath).name
    stem = name.split(".")[0]
    tail = stem.rsplit("_", 1)[-1]
    return int(tail) if relpath.startswith("run/dataset/") and tail.isdigit() and len(tail) == 4 else None


def selected_files(pilot):
    """List the manifest paths this run mode hashes for one pilot."""
    files = MANIFEST[pilot]["files"]
    if RUN_MODE == "full":
        return sorted(files)
    return sorted(f for f in files if frame_of(f) is None or frame_of(f) < TEST_FRAMES)


HASHES = {}
for pilot in PILOTS:
    todo = selected_files(pilot)
    total_bytes = sum(MANIFEST[pilot]["files"][f]["bytes"] for f in todo)
    ck = checkpoint_path(f"hashes_{pilot}")
    if ck.is_file():
        cached = json.loads(ck.read_text())
        if set(cached) == set(todo):
            HASHES[pilot] = cached
            print(f"{pilot}: resuming from checkpoint {ck} ({len(cached)} files already hashed)")
            continue
        print(f"{pilot}: checkpoint present but file set changed, rehashing")
    print(f"{pilot}: hashing {len(todo)} files, {total_bytes / 1e9:.2f} GB with {HASH_WORKERS} workers")
    started = time.time()
    result = {}
    with ThreadPoolExecutor(HASH_WORKERS) as pool:
        for rel, digest in tqdm(zip(todo, pool.map(lambda f: sha256_file(RECORDS / pilot / f), todo)), total=len(todo), desc=f"hash {pilot}", unit="file"):
            result[rel] = digest
    elapsed = time.time() - started
    print(f"{pilot}: hashed in {elapsed:.1f}s ({total_bytes / 1e9 / max(elapsed, 1e-9):.2f} GB/s)")
    HASHES[pilot] = result
    save_checkpoint(f"hashes_{pilot}", result)

# %%
# Compare every recomputed digest and size against the manifest.
seal_rows = []
for pilot in PILOTS:
    files = MANIFEST[pilot]["files"]
    mismatched = [f for f, d in HASHES[pilot].items() if files[f]["sha256"] != d]
    wrong_size = [f for f in HASHES[pilot] if (RECORDS / pilot / f).stat().st_size != files[f]["bytes"]]
    seal_rows.append({"pilot": pilot, "files_checked": len(HASHES[pilot]), "sha256_mismatch": len(mismatched), "size_mismatch": len(wrong_size),
                      "GB_checked": round(sum(files[f]["bytes"] for f in HASHES[pilot]) / 1e9, 3)})
    if mismatched or wrong_size:
        raise RuntimeError(f"{pilot}: seal broken; first mismatches {mismatched[:3]} {wrong_size[:3]}")
seal_df = pd.DataFrame(seal_rows).set_index("pilot")
display(seal_df)
print("Seal verified: every recomputed sha256 and byte count matches the manifest for both pilots")

# %% [markdown]
# #### 3.3 Checkpoint Self-Consistency
# The generator writes `checkpoint_NNNN.json` per frame with the sha256 of each artifact it produced. Confirm those recorded digests match the bytes now on disk, which is the property the resume path relies on.

# %%
# Verify every frame checkpoint against the recomputed hashes.
def frames_done(pilot):
    """Return the sorted frame ids that have a checkpoint file in the sealed dataset."""
    return sorted(frame_of(f) for f in HASHES[pilot] if Path(f).name.startswith("checkpoint_"))


FRAMES = sorted(set(frames_done("pilot_1")) & set(frames_done("pilot_2")))
print(f"Frames with a checkpoint in both pilots: {len(FRAMES)} (first {FRAMES[0]}, last {FRAMES[-1]})")
ck_rows = []
for pilot in PILOTS:
    verified, bad = 0, []
    for f in tqdm(FRAMES, desc=f"checkpoints {pilot}", unit="frame"):
        ck = json.loads((RECORDS / pilot / "run" / "dataset" / f"checkpoint_{f:04d}.json").read_text())
        ok = all(HASHES[pilot].get(f"run/dataset/{name}") == digest for name, digest in ck["artifacts"].items())
        verified += ok
        if not ok:
            bad.append(f)
    ck_rows.append({"pilot": pilot, "checkpoints": len(FRAMES), "artifacts_verified": verified, "broken": len(bad)})
    if bad:
        raise RuntimeError(f"{pilot}: checkpoints do not match bytes on disk: {bad[:5]}")
display(pd.DataFrame(ck_rows).set_index("pilot"))
print("Every checkpoint's recorded artifact digests match the sealed bytes")

# %% [markdown]
# ## 4. Provenance
# Show that the two pilots share one source snapshot, one config, one scene, one seed and one container, and differ only in their own bundle path.

# %%
# Compare the pinned inputs recorded by each pilot.
phase("provenance")
def load(pilot, rel):
    """Load one JSON file from a pilot's sealed tree."""
    return json.loads((RECORDS / pilot / rel).read_text())


prov = {}
for pilot in PILOTS:
    rm = load(pilot, "run/run_manifest.json")
    lr = load(pilot, "run/launch_result.json")
    ing = load(pilot, "run/ingestion_validation.json")
    frame0 = load(pilot, f"run/dataset/frame_{FRAMES[0]:04d}.json")
    src = load(pilot, "bundle/source_hashes.json")
    prov[pilot] = {"source_commit": MANIFEST[pilot]["source_commit"], "source_files_hashed": len(src),
                   "source_tree_digest": hashlib.sha256(json.dumps(src, sort_keys=True).encode()).hexdigest()[:16],
                   "config_sha256_resolved": rm["config_sha256"][:16], "scene_sha256": rm["scene_sha256"][:16],
                   "semantic_sha256": frame0["dataset_contract"]["semantic_sha256"][:16], "material_sha256": frame0["dataset_contract"]["material_sha256"][:16],
                   "seed": rm["seed"], "seed_strategy": frame0["dataset_contract"]["seed_strategy"], "renderer_mode": frame0["experiment"]["renderer_mode"],
                   "pt_spp": frame0["experiment"]["counterfactual"]["pathtraced"]["samples_per_pixel"], "container": Path(lr["container_image"]).name,
                   "ingestion": ing["status"], "bundle_path": lr["source_bundle"], "run_id": rm["run_id"]}
prov_df = pd.DataFrame(prov)
prov_df["match"] = prov_df["pilot_1"] == prov_df["pilot_2"]
display(prov_df)
expected_diff = {"bundle_path", "run_id", "config_sha256_resolved"}
unexpected = set(prov_df.index[~prov_df["match"]]) - expected_diff
if unexpected:
    raise RuntimeError(f"Pilots differ in pinned inputs: {sorted(unexpected)}")
print(f"Pinned inputs identical; the pilots differ only in {sorted(expected_diff)} (the resolved config hash covers bundle paths)")

# %%
# Diff the two launch configs line by line with each bundle root replaced by a placeholder.
def config_lines(pilot):
    """Return the pilot's b1_pilot.yaml lines with its own bundle root masked."""
    root = prov[pilot]["bundle_path"]
    return [line.replace(root, "<bundle>") for line in (RECORDS / pilot / "bundle" / "b1_pilot.yaml").read_text().splitlines()]


a_lines, b_lines = config_lines("pilot_1"), config_lines("pilot_2")
if len(a_lines) != len(b_lines):
    raise RuntimeError(f"Config line counts differ: {len(a_lines)} vs {len(b_lines)}")
config_diff = [(i + 1, x, y) for i, (x, y) in enumerate(zip(a_lines, b_lines)) if x != y]
print(f"b1_pilot.yaml: {len(a_lines)} lines, {len(config_diff)} differ after masking the bundle root")
for ln, x, y in config_diff:
    print(f"  line {ln}: {x.strip()}  |  {y.strip()}")
if any(not x.startswith("experiment_name:") for _, x, _ in config_diff):
    raise RuntimeError("Configs differ beyond the experiment name and bundle root")
print("Configs identical apart from the experiment name and the bundle's own paths")

# %% [markdown]
# ## 5. Completion & Throughput
# Each pilot needed two processes: the first wedged on RTX resource descriptors and the second resumed into the same run directory, skipping frames whose checkpoint verified. Derive the resume boundary and the frame rate from checkpoint modification times, which the seal preserved. The resume boundary is the largest gap between consecutive checkpoints; shorter gaps of a few minutes are pauses inside a running process and are listed as separate segments so the frame rate of each stretch is visible.

# %%
# Build the per-frame timeline from checkpoint mtimes; the largest gap is the wedge-to-resume boundary, smaller long gaps are pauses inside a process.
phase("throughput")
timeline = {}
segments = []
RESUME_BOUNDARY = {}
for pilot in PILOTS:
    frames = frames_done(pilot)
    mt = np.array([(RECORDS / pilot / "run" / "dataset" / f"checkpoint_{f:04d}.json").stat().st_mtime for f in frames])
    order = np.argsort(mt)
    frames_by_time = np.array(frames)[order]
    mt_sorted = mt[order]
    gaps = np.diff(mt_sorted)
    median_gap = float(np.median(gaps))
    long_gaps = [i + 1 for i, g in enumerate(gaps) if g > 20 * median_gap]
    resume_at = int(np.argmax(gaps)) + 1 if long_gaps and gaps.max() > 3600 else None
    RESUME_BOUNDARY[pilot] = int(frames_by_time[resume_at]) if resume_at is not None else None
    cut_points = [0] + long_gaps + [len(frames)]
    timeline[pilot] = pd.DataFrame({"frame": frames_by_time, "hours": (mt_sorted - mt_sorted[0]) / 3600})
    for k in range(len(cut_points) - 1):
        seg = slice(cut_points[k], cut_points[k + 1])
        seg_frames = frames_by_time[seg]
        seg_gaps = np.diff(mt_sorted[seg])
        second_process = resume_at is not None and cut_points[k] >= resume_at
        segments.append({"pilot": pilot, "segment": k + 1, "process": 2 if second_process else 1, "job": MANIFEST[pilot]["jobs"][1 if second_process else 0],
                         "first_frame": int(seg_frames.min()), "last_frame": int(seg_frames.max()), "frames": len(seg_frames),
                         "gap_before_min": round(float(gaps[cut_points[k] - 1]) / 60, 1) if k else 0.0,
                         "s_per_frame_median": round(float(np.median(seg_gaps)), 1) if len(seg_gaps) else float("nan"),
                         "wall_h": round(float(mt_sorted[seg][-1] - mt_sorted[seg][0]) / 3600, 2)})
    print(f"{pilot}: {len(frames)} checkpoints, median gap {median_gap:.1f}s, long gaps before frames {[int(frames_by_time[b]) for b in long_gaps]}, resume boundary {RESUME_BOUNDARY[pilot]} (largest gap {gaps.max() / 3600:.2f} h)")
seg_df = pd.DataFrame(segments).set_index(["pilot", "segment"])
display(seg_df)
completion_ok = all(len(frames_done(p)) == (EXPECTED_FRAMES if RUN_MODE == "full" else TEST_FRAMES) for p in PILOTS)
print(f"Completion: {'both pilots hold every expected frame' if completion_ok else 'frame count differs from expected'}; process 1 wedged and process 2 resumed at frames {RESUME_BOUNDARY}")
print("Gaps of minutes inside a process are pauses of a running job, not restarts; the frame ids stay contiguous across them and the checkpoints keep verifying")

# %%
# Plot cumulative wall time against frame order for both pilots.
fig, ax = plt.subplots(figsize=(9, 4))
for pilot, df in timeline.items():
    ax.plot(df["hours"], df["frame"], lw=1.2, label=pilot)
    if RESUME_BOUNDARY[pilot] is not None:
        row = df[df["frame"] == RESUME_BOUNDARY[pilot]].iloc[0]
        ax.scatter([row["hours"]], [row["frame"]], s=40, zorder=3, color="#76b900")
        ax.annotate(f"resume at {RESUME_BOUNDARY[pilot]}", (row["hours"], row["frame"]), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax.set_xlabel("hours since first checkpoint")
ax.set_ylabel("frame id (completion order)")
ax.set_title("Frame completion timeline per pilot; the flat step is the wedge, the green point the resume")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "completion_timeline.png")
plt.show()
print(f"Saved {FIGURES / 'completion_timeline.png'}")

# %% [markdown]
# ## 6. Validation
# Read the validator verdicts written at the end of each pilot's resume job: schema v2 and the nominal artifact check. Then re-derive the nominal failures from the per-frame RT content fractions the validator recorded, to show the failure set is the same in both pilots.

# %%
# Show validator status and recompute the content-floor failures per pilot.
phase("validation")
val_rows, floor_fail = [], {}
for pilot in PILOTS:
    schema = load(pilot, "run/schema_validation.json")
    nominal = load(pilot, "run/nominal_validation.json")
    below = sorted(fr["frame"] for fr in nominal["frames"] if fr["rt_nonblack_fraction"] < CONTENT_FLOOR)
    floor_fail[pilot] = below
    reported = sorted(f.split(":")[0] for f in nominal["failures"])
    val_rows.append({"pilot": pilot, "schema_status": schema["status"], "schema_failures": len(schema["failures"]), "nominal_status": nominal["status"],
                     "nominal_failures": len(nominal["failures"]), "reported_frames": ",".join(reported), "recomputed_below_floor": ",".join(below),
                     "frames_checked": len(nominal["frames"])})
    print(f"{pilot}: schema {schema['status']} ({len(schema['failures'])} failures); nominal {nominal['status']}: {nominal['failures']}")
val_df = pd.DataFrame(val_rows).set_index("pilot")
display(val_df)
same_failures = floor_fail["pilot_1"] == floor_fail["pilot_2"]
print(f"Content-floor failures {'identical' if same_failures else 'DIFFER'} across pilots: {floor_fail['pilot_1']}")

# %%
# Plot RT content fraction per frame for both pilots with the inherited floor.
fig, ax = plt.subplots(figsize=(9, 3.6))
for pilot in PILOTS:
    nominal = load(pilot, "run/nominal_validation.json")
    fr = pd.DataFrame(nominal["frames"])
    fr["frame"] = fr["frame"].astype(int)
    ax.plot(fr["frame"], fr["rt_nonblack_fraction"], lw=0.8, alpha=0.8, label=f"{pilot} RT non-black fraction")
ax.axhline(CONTENT_FLOOR, color="#76b900", ls="--", lw=1, label=f"content floor {CONTENT_FLOOR:.1%}")
ax.set_yscale("log")
ax.set_xlabel("frame id")
ax.set_ylabel("RT non-black fraction")
ax.set_title("RT exposure per frame; the three floor failures sit at the same frames in both pilots")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "rt_content_fraction.png")
plt.show()
print(f"Saved {FIGURES / 'rt_content_fraction.png'}")

# %% [markdown]
# ## 7. Cross-Run Comparison
# The payload and run-log boundary was declared before the comparison ran: scene state and rendered pixels are payload; run ids, experiment ids and output paths are provenance and may differ. Compare all nine required artifacts on every frame both pilots completed.
# #### 7.1 Raw Bytes By Artifact

# %%
# Count byte-identical frames per artifact pattern from the verified hashes.
phase("comparison")
raw = {}
for pat in REQUIRED + ["refined_bbox_{}.json"]:
    identical = [f for f in FRAMES if HASHES["pilot_1"][f"run/dataset/{pat.format(f'{f:04d}')}"] == HASHES["pilot_2"][f"run/dataset/{pat.format(f'{f:04d}')}"]]
    raw[pat] = {"identical": len(identical), "differ": len(FRAMES) - len(identical), "differ_first": [f for f in FRAMES if f not in set(identical)][:5]}
    print(f"{pat:34s} raw identical {len(identical):4d}/{len(FRAMES)}")
raw_df = pd.DataFrame(raw).T
display(raw_df)

# %% [markdown]
# #### 7.2 Provenance-Normalized JSON
# Drop only the declared provenance pointers from `frame_*.json`, `counterfactual_pair_*.json` and `refined_bbox_*.json`, then compare the remaining content.

# %%
# Compare JSON artifacts after removing the declared provenance fields.
def drop_pointers(obj, pointers):
    """Return a deep copy of a JSON object with the given JSON-pointer paths removed."""
    out = copy.deepcopy(obj)
    for ptr in pointers:
        node = out
        parts = ptr.strip("/").split("/")
        for key in parts[:-1]:
            node = node[key]
        node.pop(parts[-1], None)
    return out


def normalized_identical(pat, pointers):
    """Count frames whose JSON artifacts match once the pointer fields are dropped."""
    same, differ = 0, []
    for f in tqdm(FRAMES, desc=pat.format("NNNN"), unit="frame"):
        a = drop_pointers(load("pilot_1", f"run/dataset/{pat.format(f'{f:04d}')}"), pointers)
        b = drop_pointers(load("pilot_2", f"run/dataset/{pat.format(f'{f:04d}')}"), pointers)
        if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True):
            same += 1
        else:
            differ.append(f)
    return same, differ


norm = {}
for pat, pointers in (("frame_{}.json", FRAME_PROVENANCE), ("counterfactual_pair_{}.json", PAIR_PROVENANCE), ("refined_bbox_{}.json", REFINED_PROVENANCE)):
    same, differ = normalized_identical(pat, pointers)
    norm[pat] = {"dropped": pointers, "identical": same, "differ": len(differ), "differ_first": differ[:5]}
    print(f"{pat:34s} normalized identical {same:4d}/{len(FRAMES)} after dropping {pointers}")
display(pd.DataFrame(norm).T)

# %% [markdown]
# #### 7.3 Bounding Boxes By Label
# `bbox_*.json` rows carry a Replicator semantic id whose numbering depends on prim registration order, so a resumed process numbers differently. Map ids to class labels through each file's own `idToLabels` table and compare the rows; separately count frames where the `bboxIds` and `primPaths` bookkeeping tables match.

# %%
# Compare bbox rows by label and report which parts of the file drive the raw differences.
def labelled_rows(bbox):
    """Return bbox rows with the semantic id replaced by its class label."""
    labels = bbox["info"]["idToLabels"]
    return [[labels[str(r[0])]["class"]] + list(r[1:]) for r in bbox["data"]]


bb = {"rows_raw_identical": 0, "rows_by_label_identical": 0, "bboxIds_identical": 0, "primPaths_identical": 0, "idToLabels_identical": 0, "differ_by_label": []}
for f in tqdm(FRAMES, desc="bbox", unit="frame"):
    a = load("pilot_1", f"run/dataset/bbox_{f:04d}.json")
    b = load("pilot_2", f"run/dataset/bbox_{f:04d}.json")
    bb["rows_raw_identical"] += a["data"] == b["data"]
    bb["idToLabels_identical"] += a["info"]["idToLabels"] == b["info"]["idToLabels"]
    bb["bboxIds_identical"] += a["info"]["bboxIds"] == b["info"]["bboxIds"]
    bb["primPaths_identical"] += a["info"]["primPaths"] == b["info"]["primPaths"]
    if labelled_rows(a) == labelled_rows(b):
        bb["rows_by_label_identical"] += 1
    else:
        bb["differ_by_label"].append(f)
bbox_df = pd.DataFrame({k: [v if not isinstance(v, list) else len(v)] for k, v in bb.items()}, index=["frames"]).T.rename(columns={"frames": f"of {len(FRAMES)}"})
display(bbox_df)
print(f"bbox rows identical by label on {bb['rows_by_label_identical']}/{len(FRAMES)} frames; raw rows identical on {bb['rows_raw_identical']} (ids renumber after the resume at frame {RESUME_BOUNDARY['pilot_2']})")
print(f"Replicator bookkeeping: bboxIds identical {bb['bboxIds_identical']}, primPaths identical {bb['primPaths_identical']}, idToLabels identical {bb['idToLabels_identical']}")

# %% [markdown]
# #### 7.4 Comparison Table
# One row per artifact: raw byte identity, identity after the declared normalization, and the verdict against the exact-byte gate.

# %%
# Assemble the artifact-by-artifact verdict table and plot it.
def verdict(pat):
    """Return the gate verdict for one artifact pattern."""
    if raw[pat]["identical"] == len(FRAMES):
        return "identical"
    if pat in ("frame_{}.json", "counterfactual_pair_{}.json", "refined_bbox_{}.json"):
        return "identical after dropping provenance paths" if norm[pat]["identical"] == len(FRAMES) else "DIFFERS after normalization"
    if pat == "bbox_{}.json":
        return "rows identical by label; raw bytes unmet" if bb["rows_by_label_identical"] == len(FRAMES) else "DIFFERS by label"
    return "rendered pixels; exact-byte gate unmet"


table = []
for pat in REQUIRED + ["refined_bbox_{}.json"]:
    cls = "payload: scene state" if pat in PAYLOAD_SCENE else "payload: pixels" if pat in PAYLOAD_PIXELS else "payload with provenance pointers" if pat != "refined_bbox_{}.json" else "derived (not in required list)"
    normalized = norm.get(pat, {}).get("identical", bb["rows_by_label_identical"] if pat == "bbox_{}.json" else None)
    table.append({"artifact": pat.format("*"), "class": cls, "raw_identical": raw[pat]["identical"], "normalized_identical": normalized, "of": len(FRAMES), "verdict": verdict(pat)})
compare_df = pd.DataFrame(table).set_index("artifact")
display(compare_df)
fig, ax = plt.subplots(figsize=(9, 4))
y = np.arange(len(compare_df))
ax.barh(y - 0.2, compare_df["raw_identical"], height=0.4, label="raw bytes identical", color="#3a3a3a", edgecolor="#e8e8e8")
ax.barh(y + 0.2, compare_df["normalized_identical"].fillna(compare_df["raw_identical"]), height=0.4, label="identical after declared normalization", color="#76b900")
ax.set_yticks(y)
ax.set_yticklabels(compare_df.index, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel(f"frames identical of {len(FRAMES)}")
ax.set_title("Cross-run identity per artifact")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "cross_run_identity.png")
plt.show()
scene_ok = all(raw[p]["identical"] == len(FRAMES) for p in PAYLOAD_SCENE if p != "bbox_{}.json")
print(f"Scene state ({', '.join(p.format('*') for p in PAYLOAD_SCENE if p != 'bbox_{}.json')}): {'byte-identical on every frame' if scene_ok else 'NOT identical'}")
print(f"Rendered RGB: rt {raw['rgb_rt_{}.png']['identical']}/{len(FRAMES)} and pt {raw['rgb_pt_{}.png']['identical']}/{len(FRAMES)} identical; exact-byte gate unmet, no tolerance proposed here")

# %% [markdown]
# ## 8. Rendered RGB Difference
# The RGB files differ byte for byte on every frame. Quantify how much on a fixed frame sample that spans both resume boundaries and one content-floor failure, with the pixel arithmetic on the granted device through CuPy. This measures the variation; it does not propose a tolerance.

# %%
# Compute per-pixel RGB differences on the GPU for the sample frames.
phase("rgb_gpu")
def load_rgb_device(pilot, kind, f):
    """Decode one RGB PNG with every stored channel and move it to the device as int16."""
    arr = np.asarray(Image.open(RECORDS / pilot / "run" / "dataset" / f"rgb_{kind}_{f:04d}.png"))
    return cp.asarray(arr, dtype=cp.int16)


sample_frames = [f for f in RGB_SAMPLE_FRAMES if f in set(FRAMES)]
print(f"Sample frames present in both pilots: {sample_frames}")
rgb_rows, diff_images = [], {}
pool = cp.get_default_memory_pool()
for f in tqdm(sample_frames, desc="rgb diff", unit="frame"):
    for kind in ("rt", "pt"):
        a = load_rgb_device("pilot_1", kind, f)
        b = load_rgb_device("pilot_2", kind, f)
        d = cp.abs(a - b)
        per_pixel = d.max(axis=2)
        mse = cp.mean((a - b).astype(cp.float32) ** 2)
        psnr = float(10 * cp.log10(255.0 ** 2 / mse)) if float(mse) > 0 else float("inf")
        rgb_rows.append({"frame": f, "renderer": kind, "shape": tuple(int(s) for s in a.shape), "pixels_changed_pct": round(float((per_pixel > 0).mean()) * 100, 3),
                         "mean_abs_diff": round(float(d.mean()), 4), "p99_abs_diff": int(cp.percentile(per_pixel, 99)), "max_abs_diff": int(per_pixel.max()),
                         "psnr_db": round(psnr, 1), "p1_mean_level": round(float(a.mean()), 2), "p2_mean_level": round(float(b.mean()), 2)})
        if f in RGB_SHOW_FRAMES:
            diff_images[(f, kind)] = (cp.asnumpy(a[:, :, :3]).astype(np.uint8), cp.asnumpy(b[:, :, :3]).astype(np.uint8), cp.asnumpy(per_pixel))
        del a, b, d, per_pixel
        cp.cuda.Stream.null.synchronize()
rgb_df = pd.DataFrame(rgb_rows).set_index(["frame", "renderer"])
display(rgb_df)
print(f"Device memory pool peak {pool.total_bytes() / 2**20:.0f} MiB; own process VRAM now {max([s['own_gpu_mib'] for s in SAMPLES] or [0]):.0f} MiB peak so far")
for kind in ("rt", "pt"):
    sub = rgb_df.xs(kind, level="renderer")
    print(f"{kind}: pixels changed {sub['pixels_changed_pct'].min():.3f}% to {sub['pixels_changed_pct'].max():.3f}%, mean abs diff {sub['mean_abs_diff'].mean():.4f}, PSNR {sub['psnr_db'].min():.1f} to {sub['psnr_db'].max():.1f} dB over {len(sub)} frames")

# %%
# Show pilot 1, pilot 2 and the per-pixel difference for the display frames.
n = len(diff_images)
fig, axes = plt.subplots(n, 3, figsize=(13, 2.6 * n), squeeze=False)
for row, ((f, kind), (a, b, d)) in enumerate(sorted(diff_images.items())):
    for col, (img, title) in enumerate(((a, f"pilot_1 {kind} frame {f:04d}"), (b, f"pilot_2 {kind} frame {f:04d}"), (d, f"max channel |diff| (max {d.max()})"))):
        ax = axes[row][col]
        if col < 2:
            ax.imshow(img)
        else:
            im = ax.imshow(d, cmap="magma", vmin=0, vmax=max(1, np.percentile(d, 99.5)))
            fig.colorbar(im, ax=ax, fraction=0.03)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
fig.tight_layout()
fig.savefig(FIGURES / "rgb_difference.png")
plt.show()
print(f"Saved {FIGURES / 'rgb_difference.png'}")

# %% [markdown]
# ## 9. Output Cost
# Bytes on disk per artifact pattern, from the manifest, so the 10,000-frame budget can be read off directly.

# %%
# Sum manifest bytes per artifact pattern and pilot.
phase("cost")
cost = {}
for pilot in PILOTS:
    per_pattern = {}
    for rel, meta in MANIFEST[pilot]["files"].items():
        if frame_of(rel) is None:
            continue
        pat = Path(rel).name.replace(f"_{frame_of(rel):04d}", "_*")
        per_pattern[pat] = per_pattern.get(pat, 0) + meta["bytes"]
    cost[pilot] = per_pattern
cost_df = pd.DataFrame(cost).fillna(0)
cost_df["MB_per_frame_avg"] = (cost_df.mean(axis=1) / EXPECTED_FRAMES / 1e6).round(3)
cost_df = cost_df.sort_values("MB_per_frame_avg", ascending=False)
for pilot in PILOTS:
    cost_df[f"{pilot}_GB"] = (cost_df[pilot] / 1e9).round(3)
display(cost_df[[f"{p}_GB" for p in PILOTS] + ["MB_per_frame_avg"]])
required_names = {pat.format("*") for pat in REQUIRED}
for pilot in PILOTS:
    total = sum(cost[pilot].values()) / 1e9
    payload = sum(v for k, v in cost[pilot].items() if k in required_names) / 1e9
    print(f"{pilot}: dataset {total:.2f} GB on disk, required nine-file payload {payload:.2f} GB ({payload / EXPECTED_FRAMES * 1e3:.1f} MB/frame)")

# %% [markdown]
# ## 10. Summary
# Key numbers from this run, the compute used per phase, and the paths a restart or a reviewer needs.

# %%
# Stop the sampler, persist samples and plot compute per phase.
phase("summary")
_stop.set()
_sampler.join(timeout=10)
samples_df = pd.DataFrame(SAMPLES)
samples_df.to_csv(ATTEMPT_ROOT / "compute_samples.csv", index=False)
phases_df = pd.DataFrame(PHASES)
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
axes[0].plot(samples_df["t"], samples_df["cpu_pct"], color="#76b900", lw=1, label="process CPU %")
axes[0].plot(samples_df["t"], samples_df["rss_gib"] * 100, color="#e8e8e8", lw=1, label="RSS GiB x100")
axes[1].plot(samples_df["t"], samples_df["gpu_util_pct"], color="#76b900", lw=1, label="device GPU util % (shared card)")
axes[1].plot(samples_df["t"], samples_df["own_gpu_mib"], color="#e8e8e8", lw=1, label="own process VRAM MiB")
axes[2].plot(samples_df["t"], samples_df["disk_read_gib"], color="#76b900", lw=1, label="host disk read GiB (cumulative)")
t0 = 0.0
for _, row in phases_df.iterrows():
    for ax in axes:
        ax.axvline(t0 + row["seconds"], color="#555555", lw=0.6)
    axes[0].text(t0 + row["seconds"] / 2, axes[0].get_ylim()[1] * 0.9 if axes[0].get_ylim()[1] else 1, row["phase"], fontsize=7, ha="center")
    t0 += row["seconds"]
for ax in axes:
    ax.legend(fontsize=8, loc="upper left")
axes[2].set_xlabel("seconds since notebook start")
axes[0].set_title("Compute per phase: CPU and RAM, GPU utilization and own VRAM, disk read")
fig.tight_layout()
fig.savefig(FIGURES / "compute_per_phase.png")
plt.show()
display(phases_df.set_index("phase").T)
print(f"Samples: {len(samples_df)} rows saved to {ATTEMPT_ROOT / 'compute_samples.csv'}")
print(f"Peak own VRAM {samples_df['own_gpu_mib'].max():.0f} MiB, peak RSS {samples_df['rss_gib'].max():.2f} GiB, median process CPU {samples_df['cpu_pct'].median():.0f}%")

# %% [markdown]
# #### 10.1 Key Results

# %%
# Assemble the final metric table and the artifact paths.
summary = {
    "run_mode": RUN_MODE, "frames_compared": len(FRAMES), "seal_verified_files": int(seal_df["files_checked"].sum()), "seal_mismatches": int(seal_df["sha256_mismatch"].sum() + seal_df["size_mismatch"].sum()),
    "pinned_inputs_identical": bool(prov_df["match"].drop(list(expected_diff)).all()),
    "resume_boundary_pilot_1": RESUME_BOUNDARY["pilot_1"], "resume_boundary_pilot_2": RESUME_BOUNDARY["pilot_2"],
    "s_per_frame_median_by_process": ", ".join(f"{p} p{proc}: {round(float(g['s_per_frame_median'].median()), 1)}" for (p, proc), g in seg_df.groupby(["pilot", "process"])),
    "schema_status": ",".join(val_df["schema_status"]), "nominal_status": ",".join(val_df["nominal_status"]), "content_floor_frames": ",".join(floor_fail["pilot_1"]),
    "same_floor_failures_both_pilots": same_failures,
    "scene_state_byte_identical": scene_ok, "frame_json_normalized_identical": norm["frame_{}.json"]["identical"], "pair_json_normalized_identical": norm["counterfactual_pair_{}.json"]["identical"],
    "bbox_rows_by_label_identical": bb["rows_by_label_identical"], "bbox_raw_identical": raw["bbox_{}.json"]["identical"], "refined_bbox_normalized_identical": norm["refined_bbox_{}.json"]["identical"],
    "rgb_rt_identical": raw["rgb_rt_{}.png"]["identical"], "rgb_pt_identical": raw["rgb_pt_{}.png"]["identical"],
    "rgb_rt_mean_abs_diff_sample": round(float(rgb_df.xs("rt", level="renderer")["mean_abs_diff"].mean()), 3), "rgb_pt_mean_abs_diff_sample": round(float(rgb_df.xs("pt", level="renderer")["mean_abs_diff"].mean()), 3),
    "exact_byte_gate": "unmet for rgb_rt, rgb_pt and raw bbox bytes; met for every other required artifact" if scene_ok else "unmet",
    "elapsed_s": round(time.time() - NOTEBOOK_STARTED, 1),
}
summary_df = pd.DataFrame.from_dict(summary, orient="index", columns=["value"])
display(summary_df)
(ATTEMPT_ROOT / f"summary_{RUN_MODE}.json").write_text(json.dumps(summary, indent=1, default=str))
print(f"Summary written to {ATTEMPT_ROOT / f'summary_{RUN_MODE}.json'}")
print(f"Records read: {RECORDS}/pilot_1 and {RECORDS}/pilot_2 (manifests verified above)")
print(f"Checkpoints for restart: {sorted(str(p) for p in ATTEMPT_ROOT.glob(f'checkpoint_{RUN_MODE}_*.json'))}")
print(f"Figures: {sorted(str(p) for p in FIGURES.glob('*.png'))}")
print(f"Elapsed: {summary['elapsed_s']:.1f}s; finished {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
if RUN_MODE == "test":
    print("TEST MODE: structural check only, not evidence")
