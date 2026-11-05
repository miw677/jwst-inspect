# %% [markdown]
# # 1. B6 Training Budget
# Measure what one training cycle of the G2-06 perception baseline costs on this workstation, prove that an interrupted run resumes into the same experiment, and turn the measurements into a capacity worksheet for the three-seed baseline and the G2-22 data-size curves. Every number below is measured in this run by the maintained trainer, `benchmark/src/perception/perception_baseline.py`, launched as a subprocess; nothing is copied from an earlier log.
#
# The frames come from the 10,000-frame 1920 x 1080 production run (job 8470, seed 50), trained at native resolution on the real-time renderer. The split is the sealed frame-level table in `/data/groups/benchmark/records/b6_split_10k_1080p_8470/`, accepted for development use as D-chuang-010: 70/15/15 by frame hash, with the 27 frames that fail the content floor excluded. Every pose in that run is drawn independently, so the split measures generalization across poses within one scene configuration. It is not a B3 family split and does not measure generalization to held-out families. Checkpoints are selected on validation only.
#
# ## Contents
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Frames & Label Support](#3-frames--label-support)
# - [4. Preflight Probe](#4-preflight-probe)
# - [5. Batch Ladder](#5-batch-ladder)
# - [6. Complete Cycle Profile](#6-complete-cycle-profile)
# - [7. Resume Proof](#7-resume-proof)
# - [8. Capacity Worksheet](#8-capacity-worksheet)
# - [9. Reported Training Curve](#9-reported-training-curve)
# - [10. Summary](#10-summary)

# %% [markdown]
# ## 2. Setup & Parameters
# The notebook reads the sealed records and writes only into its attempt root. Each trainer run gets its own output directory there, and a completed run is reused on restart instead of trained again.
# #### 2.1 Imports & Runtime

# %%
# Load notebook dependencies.
import os  # environment and allocation
import re  # trainer log parsing
import sys  # interpreter for trainer subprocesses
import json  # run records
import math  # slice rounding
import time  # elapsed time
import random  # global seed
import shutil  # run directory copies
import signal  # interruption for the resume proof
import hashlib  # entrypoint identity
import platform  # host name
import threading  # compute sampler and stall watchdog
import subprocess  # trainer, nvidia-smi and preflight helpers
from pathlib import Path  # records and attempt paths
from datetime import datetime, timezone  # timestamps
from concurrent.futures import ThreadPoolExecutor  # parallel PNG decode
import numpy as np  # host arrays
import pandas as pd  # tables
import matplotlib.pyplot as plt  # plots
from PIL import Image  # PNG decode
import psutil  # CPU, RAM, disk and network samples
import torch  # device assert, pixel counting and checkpoint comparison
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
print(f"Runtime: Python {sys.version.split()[0]} torch={torch.__version__} numpy={np.__version__} pandas={pd.__version__}")
print(f"Host: {platform.node()} job={os.environ.get('SLURM_JOB_ID', 'absent')} started={datetime.now(timezone.utc).isoformat(timespec='seconds')}")

# %% [markdown]
# #### 2.2 Parameters
# Everything that can change lives here. `full` mode trains at the native 1920 x 1080 size with enough epochs to measure steady state; `test` mode shrinks images and epochs for a structural check and is not evidence. Every trainer run and the probe are keyed to an experiment identity (inputs, split, trainer, effective settings), so a reused attempt root never hands a stale measurement to a new report.

# %%
# Resolve run mode, inputs, attempt root and every measurement control.
SEED = 50
RUN_MODE = os.environ.get("B6_RUN_MODE", "full")
FULL = RUN_MODE == "full"
REPO = Path(os.environ.get("B6_REPO", Path.cwd())).resolve()
TRAINER = REPO / "benchmark/src/perception/perception_baseline.py"
DATASET = Path(os.environ.get("B6_DATASET", "/data/scratch/yliu/benchmark/scene_check/local_recovery_prod_10k_1920x1080_20260929T160818Z/outputs/"
                              "experiments/scene_check_3297183736a1/runs/run_1f99d76_prod10k_1080p_w4_20260929T161010Z/dataset"))
SPLITS = os.environ.get("B6_SPLITS", "/data/groups/benchmark/records/b6_split_10k_1080p_8470/splits.json")  # empty: trainer hash split
CURVE_ROOT = os.environ.get("B6_CURVE_ROOT", "")  # one completed trainer directory per seed; empty in full mode is a measurement-only pass
ATTEMPT_ROOT = Path(os.environ["B6_ATTEMPT_ROOT"]).resolve()
TAXONOMY = os.environ.get("B6_TAXONOMY", "group2")
RENDERER = os.environ.get("B6_RENDERER", "rt")
IMG_W = int(os.environ.get("B6_IMG_W", "1920" if FULL else "480"))
IMG_H = int(os.environ.get("B6_IMG_H", "1080" if FULL else "272"))
IMG_TAG = f"{IMG_W}x{IMG_H}"
WORKERS = int(os.environ.get("B6_WORKERS", "8"))
OP_AMP = os.environ.get("B6_OP_AMP", "bf16")
OP_CHANNELS_LAST = os.environ.get("B6_OP_CHANNELS_LAST", "1")
LADDER_BATCHES = [int(b) for b in os.environ.get("B6_LADDER_BATCHES", "1,2,4" if FULL else "1,2").split(",")]
LADDER_EPOCHS = int(os.environ.get("B6_LADDER_EPOCHS", "3" if FULL else "1"))
PREFLIGHT_EPOCHS = int(os.environ.get("B6_PREFLIGHT_EPOCHS", "10" if FULL else "6"))
PREFLIGHT_WARMUP_S = float(os.environ.get("B6_PREFLIGHT_WARMUP_S", "20" if FULL else "8"))
PREFLIGHT_PROBE_S = int(os.environ.get("B6_PREFLIGHT_PROBE_S", "60" if FULL else "10"))
VRAM_HEADROOM_FRAC = float(os.environ.get("GPU_PREFLIGHT_VRAM_HEADROOM_FRAC", "0.10"))
LADDER_MIN_GAIN = float(os.environ.get("B6_LADDER_MIN_GAIN", "0.05"))
RESUME_EPOCHS = int(os.environ.get("B6_RESUME_EPOCHS", "6" if FULL else "2"))
RESUME_INTERRUPT_AFTER = int(os.environ.get("B6_RESUME_INTERRUPT_AFTER", "3" if FULL else "1"))
RESUME_NOISE_MULT = float(os.environ.get("B6_RESUME_NOISE_MULT", "2.0"))
RESUME_LOSS_RTOL = float(os.environ.get("B6_RESUME_LOSS_RTOL", "0.01"))
RESUME_MIOU_ATOL = float(os.environ.get("B6_RESUME_MIOU_ATOL", "0.01"))
LATENCY_FRAMES = int(os.environ.get("B6_LATENCY_FRAMES", "32" if FULL else "8"))
SUPPORT_FRAMES = int(os.environ.get("B6_SUPPORT_FRAMES", "0" if FULL else "40"))
DECODE_WORKERS = int(os.environ.get("B6_DECODE_WORKERS", "8"))
DECODE_CHUNK = int(os.environ.get("B6_DECODE_CHUNK", "64"))  # masks decoded ahead of the GPU; Executor.map would otherwise submit every frame at once
PLAN_EPOCHS = int(os.environ.get("B6_PLAN_EPOCHS", "80"))
PLAN_SEEDS = int(os.environ.get("B6_PLAN_SEEDS", "3"))
PLAN_TRAIN_FRACS = [float(f) for f in os.environ.get("B6_PLAN_TRAIN_FRACS", "0.25,0.5,1.0").split(",")]  # of the train split
PLAN_ABLATIONS = int(os.environ.get("B6_PLAN_ABLATIONS", "2"))
POLICY_JSON = Path(os.environ.get("B6_POLICY_JSON", "/data/shared/docs/slurm-policy.json"))
PLAN_PARTITION = os.environ.get("B6_PLAN_PARTITION", "batch")
SAMPLE_S = float(os.environ.get("B6_SAMPLE_S", "2"))
HEARTBEAT_S = float(os.environ.get("B6_HEARTBEAT_S", "60"))  # the trainer prints a progress line this often within an epoch
STALL_S = float(os.environ.get("B6_STALL_S", "600"))  # silence this long is ten missed heartbeats, not a long epoch
LIVENESS_CPU_S = float(os.environ.get("B6_LIVENESS_CPU_S", "1.0"))  # a silent trainer that still burns this much CPU per watchdog tick is alive and is not terminated
RESCORE_ATOL = float(os.environ.get("B6_RESCORE_ATOL", "0.005"))  # channels-last and contiguous cuDNN kernels differ in the third decimal of mIoU; the bootstrap CI is +/- 0.01
EXPECTED_GPUS = int(os.environ.get("B6_EXPECTED_GPUS", "1"))
if RUN_MODE not in ("full", "test"):
    raise RuntimeError("B6_RUN_MODE must be full or test")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("Execute inside a scheduled allocation, never on the login session")
if not ATTEMPT_ROOT.is_relative_to(Path("/data/scratch") / os.environ["USER"]):
    raise RuntimeError(f"Attempt root must live under /data/scratch/{os.environ['USER']}: {ATTEMPT_ROOT}")
if not TRAINER.is_file():
    raise RuntimeError(f"Trainer not found at {TRAINER}; set B6_REPO to the checkout")
if RESUME_INTERRUPT_AFTER >= RESUME_EPOCHS:
    raise RuntimeError("B6_RESUME_INTERRUPT_AFTER must be smaller than B6_RESUME_EPOCHS")
ATTEMPT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURES = ATTEMPT_ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
RUNS = ATTEMPT_ROOT / "runs"
RUNS.mkdir(exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
TRAINER_SHA256 = hashlib.sha256(TRAINER.read_bytes()).hexdigest()
SPLITS_SHA256 = hashlib.sha256(Path(SPLITS).read_bytes()).hexdigest() if SPLITS else ""
_manifest = DATASET.parent / "run_manifest.json"
DATASET_MANIFEST_SHA256 = hashlib.sha256(_manifest.read_bytes()).hexdigest() if _manifest.is_file() else ""
print(f"RUN_MODE={RUN_MODE} img={IMG_TAG} seed={SEED} taxonomy={TAXONOMY} renderer={RENDERER} workers={WORKERS}")
print(f"trainer={TRAINER} sha256={TRAINER_SHA256[:12]} splits sha256={SPLITS_SHA256[:12] or 'none'} dataset manifest sha256={DATASET_MANIFEST_SHA256[:12] or 'none'}")
print(f"dataset={DATASET}\nsplits={SPLITS or 'trainer hash split (no table)'}")
print(f"operating point candidates: amp={OP_AMP} channels_last={OP_CHANNELS_LAST} batches={LADDER_BATCHES}")
print(f"attempt_root={ATTEMPT_ROOT}")

# %% [markdown]
# #### 2.3 Allocation & Device
# Report the Slurm grant and assert that exactly the expected device is visible before any GPU work. The trainer subprocesses inherit this allocation.

# %%
# Report the allocation, read the memory budget and assert device visibility.
alloc = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                                        "SLURM_JOB_GRES", "SLURM_SHARDS_ON_NODE", "CUDA_VISIBLE_DEVICES")}
print("Allocation:", json.dumps(alloc))
detected = torch.cuda.device_count()
print(f"Device check: detected={detected} expected={EXPECTED_GPUS}")
if detected != EXPECTED_GPUS:
    raise RuntimeError(f"Expected {EXPECTED_GPUS} visible CUDA device(s), found {detected}")
DEVICE_NAME = torch.cuda.get_device_name(0)
free_b, total_b = torch.cuda.mem_get_info(0)
DEVICE_UUID = str(alloc["CUDA_VISIBLE_DEVICES"]).split(",")[0]
GRES = alloc["SLURM_JOB_GRES"] or f"shard:{alloc['SLURM_SHARDS_ON_NODE']}"
budget = subprocess.run(["jwst-gpu-budget", "--export"], capture_output=True, text=True)
BUDGET = dict(re.findall(r"(\w+)=['\"]?([^'\"\s]+)", budget.stdout))
BUDGET_GB = float(BUDGET.get("JWST_GPU_MEM_BUDGET_GB", "nan"))
if not np.isfinite(BUDGET_GB):
    raise RuntimeError(f"jwst-gpu-budget gave no memory budget: {budget.stdout.strip() or budget.stderr.strip()}")
print(f"Device: {DEVICE_NAME} uuid={DEVICE_UUID} visible_total={total_b / 2**30:.1f} GiB free_now={free_b / 2**30:.1f} GiB (shared card)")
print(f"Grant: gres={GRES} memory budget={BUDGET_GB} GB from jwst-gpu-budget")
probe = torch.arange(8, dtype=torch.float32, device="cuda").sum().item()
print(f"Device arithmetic probe sum={probe:.0f} (expected 28)")
if probe != 28:
    raise RuntimeError("Device arithmetic probe failed")

# %% [markdown]
# #### 2.4 Compute Sampler & Run Helpers
# Sample CPU, RAM, disk, network and the granted GPU every `SAMPLE_S` seconds for the whole notebook, including the trainer subprocesses. `train()` launches one trainer run, streams its log, bounds the wait on a stall window rather than a deadline, and reuses a completed run on restart.

# %%
# Start the compute sampler and define the phase and trainer helpers.
SAMPLES, PHASES = [], []
_phase = {"name": "setup", "started": time.time()}
_proc = psutil.Process()
_disk0, _net0 = psutil.disk_io_counters(), psutil.net_io_counters()
_stop = threading.Event()
_smi_warned = []


def _gpu_reading():
    """Return device utilization percent and used MiB for the granted device from nvidia-smi."""
    out = subprocess.run(["nvidia-smi", "-i", DEVICE_UUID, "--query-gpu=utilization.gpu,memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
    try:
        util, used = [float(v) for v in out.stdout.strip().split(",")]
        return util, used
    except ValueError:
        if not _smi_warned:
            _smi_warned.append(True)
            print(f"[sampler] nvidia-smi gave no numeric reading for {DEVICE_UUID}: {out.stdout.strip() or out.stderr.strip()}")
        return float("nan"), float("nan")


def _sample_loop():
    """Append one compute sample per interval until stopped."""
    _proc.cpu_percent(None)
    while not _stop.is_set():
        kids = _proc.children(recursive=True)
        cpu = _proc.cpu_percent(None) + sum(k.cpu_percent(None) for k in kids if k.is_running())
        rss = _proc.memory_info().rss + sum(k.memory_info().rss for k in kids if k.is_running())
        d, n = psutil.disk_io_counters(), psutil.net_io_counters()
        util, used = _gpu_reading()
        SAMPLES.append({"t": time.time() - NOTEBOOK_STARTED, "phase": _phase["name"], "cpu_pct": cpu, "rss_gib": rss / 2**30,
                        "disk_read_gib": (d.read_bytes - _disk0.read_bytes) / 2**30,
                        "net_gib": (n.bytes_recv + n.bytes_sent - _net0.bytes_recv - _net0.bytes_sent) / 2**30,
                        "gpu_util_pct": util, "gpu_mem_mib": used})
        _stop.wait(SAMPLE_S)


def phase(name):
    """Close the current phase, record its wall time and open the next one."""
    now = time.time()
    PHASES.append({"phase": _phase["name"], "seconds": now - _phase["started"]})
    print(f"[phase] {_phase['name']} done in {now - _phase['started']:.1f}s -> {name}")
    _phase.update(name=name, started=now)


def run_env(batch, amp, channels_last, epochs, seed=SEED, resume=False):
    """Return the trainer environment for one configuration."""
    env = dict(os.environ, DATASET=str(DATASET), TAXONOMY=TAXONOMY, RENDERER=RENDERER, IMG_W=str(IMG_W), IMG_H=str(IMG_H), SPLITS=SPLITS, BATCH=str(batch),
               AMP=amp, CHANNELS_LAST=str(channels_last), EPOCHS=str(epochs), SEED=str(seed), DATASET_SEED=str(SEED),
               WORKERS=str(WORKERS), MLFLOW_ENABLED="0", DUMP_FRAMES="0", LATENCY_FRAMES=str(LATENCY_FRAMES),
               RESUME="1" if resume else "0", DEV_ONLY="1", PYTHONUNBUFFERED="1")
    env.pop("B3_MANIFEST", None)
    return env


IDENTITY_KEYS = ("DATASET", "SPLITS", "TAXONOMY", "RENDERER", "IMG_W", "IMG_H", "BATCH", "AMP", "CHANNELS_LAST", "EPOCHS", "SEED",
                 "DATASET_SEED", "WORKERS", "LATENCY_FRAMES")  # RESUME is excluded on purpose: a resumed run continues the same experiment


def identity(env):
    """Return what a cached measurement must match before it may stand in for a new run."""
    return {**{k: env[k] for k in IDENTITY_KEYS}, "splits_sha256": SPLITS_SHA256, "dataset_manifest_sha256": DATASET_MANIFEST_SHA256,
            "trainer_sha256": TRAINER_SHA256, "run_mode": RUN_MODE}


def check_identity(path, ident, what):
    """Refuse a cached artifact whose recorded identity differs from the current experiment."""
    if not path.is_file():
        raise RuntimeError(f"{what}: a cached result exists without {path.name}; it predates identity keying, use a fresh attempt root")
    prev = json.loads(path.read_text())
    if prev != ident:
        diff = sorted(k for k in set(prev) | set(ident) if prev.get(k) != ident.get(k))
        raise RuntimeError(f"{what}: cached under a different experiment identity (differs in {diff}); use a fresh attempt root")


def train(name, env, interrupt_after=None, on_start=None):
    """Run one trainer process in its own directory, stream its log and return its throughput record."""
    out = RUNS / name
    record = out / ("throughput_interrupted.json" if interrupt_after else "throughput.json")
    ident, ident_path = identity(env), out / "identity.json"
    if record.is_file():
        check_identity(ident_path, ident, f"{name} ({record})")
        tp = json.loads(record.read_text())
        print(f"[cache hit] {name}: {record} age={time.time() - record.stat().st_mtime:.0f}s epochs={tp['epochs_completed']}/{tp['epochs_requested']}; identity verified")
        return tp
    if ident_path.is_file():  # a resume, or a rerun after an interrupted first attempt: the directory must be the same experiment
        check_identity(ident_path, ident, f"{name} ({out})")
    out.mkdir(parents=True, exist_ok=True)
    ident_path.write_text(json.dumps(ident, indent=1, sort_keys=True))
    env = dict(env, OUT=str(out), HEARTBEAT_S=str(HEARTBEAT_S))
    keys = ("BATCH", "AMP", "CHANNELS_LAST", "EPOCHS", "IMG_W", "IMG_H", "SEED", "RESUME")
    print(f"[train] {name}: start {' '.join(f'{k}={env[k]}' for k in keys)} out={out}")
    log = open(out / ("train_interrupted.log" if interrupt_after else "train.log"), "a")
    proc = subprocess.Popen([sys.executable, str(TRAINER)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = {"t": time.time()}
    stalled = threading.Event()

    def cpu_seconds():
        """Return the CPU seconds consumed so far by the trainer and its loader workers."""
        try:
            procs = [psutil.Process(proc.pid)]
            procs += procs[0].children(recursive=True)
            return sum(sum(p.cpu_times()[:2]) for p in procs if p.is_running())
        except psutil.Error:
            return float("nan")

    def watchdog():
        """Terminate the trainer only when it has been silent for STALL_S and is also burning no CPU."""
        cpu_prev = cpu_seconds()
        while proc.poll() is None:
            time.sleep(5)
            cpu_now = cpu_seconds()
            if time.time() - last["t"] > STALL_S:
                if cpu_now - cpu_prev >= LIVENESS_CPU_S:
                    print(f"[stall] {name}: no output for {STALL_S:.0f}s but the process is live (+{cpu_now - cpu_prev:.1f} CPU s); not terminating", flush=True)
                    last["t"] = time.time()
                else:
                    print(f"[stall] {name}: no output for {STALL_S:.0f}s and no CPU progress; terminating pid {proc.pid}", flush=True)
                    stalled.set()
                    proc.kill()
                    return
            cpu_prev = cpu_now
    threading.Thread(target=watchdog, daemon=True).start()
    if on_start:
        on_start(proc)
    sent = False
    for line in proc.stdout:
        last["t"] = time.time()
        log.write(line)
        if re.search(r"epoch \d+/\d+|resumed|signal|throughput|DONE|ERROR|Traceback|Error", line):
            print(f"  {name} | {line.rstrip()}", flush=True)
        m = re.search(r"epoch (\d+)/\d+ ", line)
        if interrupt_after and not sent and m and int(m.group(1)) >= interrupt_after:
            # The checkpoint for this epoch is written right after this line; TERM is checked
            # at the first batch of the next epoch, so the saved epoch is the resume point.
            proc.send_signal(signal.SIGTERM)
            sent = True
            print(f"[train] {name}: sent SIGTERM after epoch {m.group(1)} completed", flush=True)
    code = proc.wait()
    log.close()
    if stalled.is_set() or code != 0:
        raise RuntimeError(f"{name}: trainer exit={code} stalled={stalled.is_set()}; see {log.name}")
    if interrupt_after:
        # Move, not copy: the resumed run in this directory writes its own throughput.json.
        shutil.move(out / "throughput.json", record)
        shutil.copy(out / "ckpt_last.pt", out / "ckpt_at_interrupt.pt")
    tp = json.loads(record.read_text())
    print(f"[train] {name}: done epochs={tp['epochs_completed']}/{tp['epochs_requested']} ex/s={tp['examples_per_second_mean']} "
          f"peak_vram={tp['peak_vram_gb']} GB wall={tp['end_to_end_wall_seconds']}s record={record}")
    return tp


_sampler = threading.Thread(target=_sample_loop, name="compute-sampler", daemon=True)
_sampler.start()
print(f"Compute sampler running every {SAMPLE_S}s; samples persist to {ATTEMPT_ROOT / 'compute_samples.csv'} at the end")
print(f"Trainer runs land in {RUNS}; a completed run is reused on restart only when its identity.json matches; "
      f"heartbeat {HEARTBEAT_S:.0f}s, stall window {STALL_S:.0f}s, liveness {LIVENESS_CPU_S} CPU s per tick")

# %% [markdown]
# ## 3. Frames & Label Support
# Index the frames through the trainer's own loader so the split and the label table are exactly what training sees. Then count, at native resolution, how many pixels each group2 family receives. The core-class proposal needs this support before it can be accepted.
# #### 3.1 Frame Index & Split

# %%
# Import the trainer's indexer under the notebook's settings and show the split it produces.
phase("frames")
os.environ.update(DATASET=str(DATASET), TAXONOMY=TAXONOMY, RENDERER=RENDERER, DATASET_SEED=str(SEED), MLFLOW_ENABLED="0",
                  SPLITS=SPLITS, IMG_W=str(IMG_W), IMG_H=str(IMG_H), DEV_ONLY="1")
sys.path.insert(0, str(TRAINER.parent))
import importlib.util  # load the trainer module by path
_spec = importlib.util.spec_from_file_location("perception_baseline", TRAINER)
PB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PB)
print(f"Indexing {DATASET} with layout={PB.detect_layout()} taxonomy={TAXONOMY} ...")
ITEMS = PB.index_dataset()
split_df = pd.Series([it[3] for it in ITEMS]).value_counts().rename_axis("split").to_frame("frames")
display(split_df)
print(f"frames={len(ITEMS)} split_source={PB.SPLIT_KEY} classes={PB.NUM_CLASSES} core={PB.CORE_CLASSES}")
print("Frame-level split within one run: poses are drawn independently, so scores measure pose generalization, not held-out families.")
FAMILIES = {i: n for n, i in PB.NAME2ID.items()}
print(f"group2 families: {FAMILIES}")

# %% [markdown]
# #### 3.2 Pixel Support Per Family
# Decode every semantic mask on host threads, map colours to family ids on the GPU and accumulate pixel counts and frame presence. Background is reported but excluded from the object share.

# %%
# Count pixels and frame presence per family on the GPU.
support_items = ITEMS if SUPPORT_FRAMES == 0 else ITEMS[:SUPPORT_FRAMES]
print(f"Counting family support over {len(support_items)} frames at native resolution with {DECODE_WORKERS} decode threads ...")
counts = torch.zeros(PB.NUM_CLASSES, dtype=torch.int64, device="cuda")
present = torch.zeros(PB.NUM_CLASSES, dtype=torch.int64, device="cuda")
t0 = time.time()


def decode(item):
    """Return the RGB mask array and the colour-to-id map for one frame."""
    return np.array(Image.open(item[1]).convert("RGB")), PB.color_map(item[2])


with ThreadPoolExecutor(DECODE_WORKERS) as pool, tqdm(total=len(support_items), desc="family support") as bar:
    for start in range(0, len(support_items), DECODE_CHUNK):  # bounded in-flight decodes: 10k 1080p masks do not fit in host RAM at once
        for seg, cmap in pool.map(decode, support_items[start:start + DECODE_CHUNK]):
            rgb = torch.from_numpy(seg).to("cuda", non_blocking=True).to(torch.int64)
            packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
            keys = torch.tensor([(r << 16) | (g << 8) | b for (r, g, b) in cmap], dtype=torch.int64, device="cuda")
            vals = torch.tensor(list(cmap.values()), dtype=torch.int64, device="cuda")
            order = torch.argsort(keys)
            keys, vals = keys[order], vals[order]
            pos = torch.searchsorted(keys, packed).clamp(max=len(keys) - 1)
            ids = torch.where(keys[pos] == packed, vals[pos], torch.zeros_like(packed))
            frame_counts = torch.bincount(ids.flatten(), minlength=PB.NUM_CLASSES)
            counts += frame_counts
            present += (frame_counts > 0).to(torch.int64)
            bar.update()
torch.cuda.synchronize()
support = pd.DataFrame({"family": [FAMILIES[i] for i in range(PB.NUM_CLASSES)], "pixels": counts.cpu().numpy(),
                        "frames_present": present.cpu().numpy()})
object_px = support.loc[support.family != "background", "pixels"].sum()
support["object_share_pct"] = np.where(support.family == "background", np.nan, 100 * support.pixels / object_px)
support["core"] = support.family.isin(PB.CORE_CLASSES)
support = support.sort_values("pixels", ascending=False).reset_index(drop=True)
support.to_csv(ATTEMPT_ROOT / "family_support.csv", index=False)
display(support)
print(f"Counted {len(support_items)} frames in {time.time() - t0:.1f}s; object pixels={object_px:,}; written {ATTEMPT_ROOT / 'family_support.csv'}")
absent_core = [c for c in PB.CORE_CLASSES if support.set_index("family").loc[c, "frames_present"] == 0]
print(f"Core families with zero support: {absent_core or 'none'}")

# %%
# Plot the object-pixel share per family and mark the proposed core families.
obj = support[support.family != "background"]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(obj.family, obj.object_share_pct, color=["#76b900" if c else "#8a8a8a" for c in obj.core])
ax.set_ylabel("share of object pixels (%)")
ax.set_title(f"Group2 family support over {len(support_items)} frames (green = proposed core)")
ax.tick_params(axis="x", rotation=30)
fig.tight_layout()
fig.savefig(FIGURES / "family_support.png")
plt.show()
(FIGURES / "family_support.sidecar.json").write_text(json.dumps({"source": "family_support.csv", "frames": len(support_items)}))
print(f"Saved {FIGURES / 'family_support.png'} with sidecar")

# %% [markdown]
# ## 4. Preflight Probe
# Before the ladder and the longer runs, run the operating-point candidate at batch 1 on the same code path and sample the granted device with `jwst-gpu-preflight probe` after a warm-up window. The probe is what a later D1 sizing record cites.
# #### 4.1 Bounded Probe Run

# %%
# Launch the probe run and start the preflight sampler after the warm-up window.
phase("preflight")
PROBE_JSON = ATTEMPT_ROOT / "probe.json"
probe_proc = {}


def start_probe(proc):
    """Start jwst-gpu-preflight probe once the warm-up window has passed."""
    def later():
        time.sleep(PREFLIGHT_WARMUP_S)
        print(f"[probe] sampling {DEVICE_UUID} for {PREFLIGHT_PROBE_S}s -> {PROBE_JSON}", flush=True)
        probe_proc["p"] = subprocess.run(["jwst-gpu-preflight", "probe", "--seconds", str(PREFLIGHT_PROBE_S), "--uuid", DEVICE_UUID,
                                          "--out", str(PROBE_JSON)], capture_output=True, text=True,
                                         env=dict(os.environ, GPU_PREFLIGHT_WARMUP_S="0"))  # the notebook already waited
    probe_proc["t"] = threading.Thread(target=later, daemon=True)
    probe_proc["t"].start()


print(f"Probe run: batch=1 amp={OP_AMP} channels_last={OP_CHANNELS_LAST} epochs={PREFLIGHT_EPOCHS} warmup={PREFLIGHT_WARMUP_S}s probe={PREFLIGHT_PROBE_S}s")
probe_env = run_env(1, OP_AMP, OP_CHANNELS_LAST, PREFLIGHT_EPOCHS)
PROBE_IDENTITY = {**identity(probe_env), "device_uuid": DEVICE_UUID, "probe_s": PREFLIGHT_PROBE_S, "warmup_s": PREFLIGHT_WARMUP_S}
PROBE_IDENTITY_JSON = ATTEMPT_ROOT / "probe.identity.json"
if PROBE_JSON.is_file():
    check_identity(PROBE_IDENTITY_JSON, PROBE_IDENTITY, f"probe ({PROBE_JSON})")
    print(f"[cache hit] {PROBE_JSON} age={time.time() - PROBE_JSON.stat().st_mtime:.0f}s; identity verified")
    probe_tp = train("preflight_b1", probe_env)
else:
    shutil.rmtree(RUNS / "preflight_b1", ignore_errors=True)
    PROBE_IDENTITY_JSON.write_text(json.dumps(PROBE_IDENTITY, indent=1, sort_keys=True))
    probe_tp = train("preflight_b1", probe_env, on_start=start_probe)
    probe_proc["t"].join()
    print(probe_proc["p"].stdout.strip()[-1500:])
    if probe_proc["p"].returncode != 0 or not PROBE_JSON.is_file():
        raise RuntimeError(f"jwst-gpu-preflight probe failed: {probe_proc['p'].stderr.strip()[-800:]}")
train_s = sum(h["wall_seconds"] for h in probe_tp["per_epoch"])
if train_s < PREFLIGHT_WARMUP_S + PREFLIGHT_PROBE_S:
    print(f"WARNING: training wall {train_s:.0f}s is shorter than warm-up plus probe; part of the probe sampled an idle tail")
PROBE = json.loads(PROBE_JSON.read_text())
print(f"Probe summary keys: {sorted(PROBE)}")
display(pd.json_normalize(PROBE).T.rename(columns={0: "value"}))

# %% [markdown]
# ## 5. Batch Ladder
# Sweep the micro-batch at the operating-point precision. Adopt the largest batch whose throughput still rises and whose peak VRAM keeps the configured headroom inside the grant; a flat ladder keeps the smaller batch. Changing the batch changes the optimization, so the adopted batch is recorded as a training setting, not only a speed setting.
# #### 5.1 Ladder Runs

# %%
# Train each ladder point for a few epochs and collect throughput and memory.
phase("ladder")
ladder_rows = []
for b in tqdm(LADDER_BATCHES, desc="ladder points"):
    try:
        tp = train(f"ladder_b{b}", run_env(b, OP_AMP, OP_CHANNELS_LAST, LADDER_EPOCHS))
    except RuntimeError:
        text = (RUNS / f"ladder_b{b}" / "train.log").read_text()
        if "out of memory" not in text.lower():
            raise
        # A batch that exceeds the grant is a measured ladder point, not a notebook failure.
        ladder_rows.append({"batch": b, "examples_per_s": float("nan"), "peak_vram_reserved_gb": float("inf")})
        print(f"ladder batch={b}: CUDA out of memory inside the {BUDGET_GB} GB grant; larger batches skipped")
        break
    steady = tp["per_epoch"][1:] or tp["per_epoch"]
    ladder_rows.append({"batch": b, "examples_per_s": float(np.mean([h["examples_per_second"] for h in steady])),
                        "epoch_wall_s": float(np.mean([h["wall_seconds"] for h in steady])),
                        "loader_stall_pct": 100 * tp["loader_stall_fraction"], "peak_vram_gb": tp["peak_vram_gb"],
                        "peak_vram_reserved_gb": tp["peak_vram_reserved_gb"], "latency_ms": tp["inference_latency"].get("mean_ms")})
    print(f"ladder batch={b}: {ladder_rows[-1]['examples_per_s']:.2f} ex/s steady, reserved VRAM {tp['peak_vram_reserved_gb']} GB")
ladder = pd.DataFrame(ladder_rows)
limit = BUDGET_GB * (1 - VRAM_HEADROOM_FRAC)
ladder["fits_headroom"] = ladder.peak_vram_reserved_gb <= limit
display(ladder)
op = ladder.iloc[0]
for _, row in ladder.iloc[1:].iterrows():
    if row.fits_headroom and row.examples_per_s > op.examples_per_s * (1 + LADDER_MIN_GAIN):
        op = row
OP_BATCH = int(op.batch)
LADDER_JSON = ATTEMPT_ROOT / "ladder.json"
LADDER_JSON.write_text(json.dumps({"knob": "batch", "points": [{"value": int(r.batch), "throughput": round(r.examples_per_s, 3)} for r in ladder.itertuples() if np.isfinite(r.examples_per_s)]}))
print(f"VRAM limit with {VRAM_HEADROOM_FRAC:.0%} headroom: {limit:.2f} GB of {BUDGET_GB} GB")
print(f"Adopted operating point: batch={OP_BATCH} amp={OP_AMP} channels_last={OP_CHANNELS_LAST} at {op.examples_per_s:.2f} ex/s; ladder written {LADDER_JSON}")

# %%
# Plot throughput and reserved VRAM against the micro-batch.
fig, ax1 = plt.subplots(figsize=(7, 3.6))
ax1.plot(ladder.batch, ladder.examples_per_s, "o-", color="#76b900", label="examples/s")
ax1.set_xlabel("micro-batch")
ax1.set_ylabel("examples/s (steady epochs)")
ax2 = ax1.twinx()
ax2.plot(ladder.batch, ladder.peak_vram_reserved_gb, "s--", color="#e8e8e8", label="reserved VRAM GB")
ax2.axhline(limit, color="#ff6b6b", lw=0.8, label="VRAM limit with headroom")
ax2.set_ylabel("GB")
fig.legend(loc="upper left", fontsize=8)
ax1.set_title(f"Batch ladder at {OP_AMP}, channels_last={OP_CHANNELS_LAST}, {IMG_TAG}px")
fig.tight_layout()
fig.savefig(FIGURES / "batch_ladder.png")
plt.show()
ladder.to_csv(ATTEMPT_ROOT / "batch_ladder.csv", index=False)
(FIGURES / "batch_ladder.sidecar.json").write_text(json.dumps({"source": "batch_ladder.csv"}))
print(f"Saved {FIGURES / 'batch_ladder.png'} and {ATTEMPT_ROOT / 'batch_ladder.csv'}")

# %% [markdown]
# #### 5.2 Sizing Record & Verdict
# Write the sizing record with a source for every setting, then ask `jwst-gpu-preflight verdict` whether the probe clears the utilization floor. A NO_GO is a finding to carry into the D1 plan, not an error in this notebook.

# %%
# Write sizing.json and print the preflight verdict.
SIZING_JSON = ATTEMPT_ROOT / "sizing.json"
PRIOR_AB = Path("/data/scratch/cseo/hpc_ab")  # 2026-09-19 fp32/tf32/bf16/channels-last A/B on the v0.1 trainer
OP_THROUGHPUT = RUNS / f"ladder_b{OP_BATCH}" / "throughput.json"
sets = [f"world_size=1:protocol:one GPU slice grant, single process",
        f"micro_batch={OP_BATCH}:measured:{LADDER_JSON}",
        f"grad_accum=1:protocol:{TRAINER.name} has no gradient accumulation",
        f"global_batch={OP_BATCH}:derived:micro_batch x grad_accum x world_size",
        f"seq_len={IMG_W * IMG_H}:protocol:pixels per image at {IMG_TAG} (vision model, no token sequence), RUN_MODE={RUN_MODE}",
        f"dataloader_workers={WORKERS}:measured:loader stall {ladder.loader_stall_pct.max():.1f}% max over {LADDER_JSON}",
        f"precision={OP_AMP}:prior_probe:{PRIOR_AB / 'bf16_b1' / 'throughput.json'}",
        f"channels_last={OP_CHANNELS_LAST}:prior_probe:{PRIOR_AB / 'bf16_nhwc_b1' / 'throughput.json'}",
        f"activation_checkpointing=false:protocol:{TRAINER.name} does not checkpoint activations",
        f"expected_peak_vram_gib={op.peak_vram_reserved_gb * 1e9 / 2**30:.3f}:measured:{OP_THROUGHPUT} peak_vram_reserved_gb",
        f"expected_step_s={OP_BATCH / op.examples_per_s:.4f}:derived:micro_batch / examples_per_s in {OP_THROUGHPUT}",
        f"expected_tokens_per_s={op.examples_per_s:.3f}:measured:frames per second (vision), {OP_THROUGHPUT}"]
rec = subprocess.run(["jwst-gpu-preflight", "record", "--workload", "training", "--out", str(SIZING_JSON), "--uuid", DEVICE_UUID,
                      "--gres", GRES, *sum((["--set", s] for s in sets), []), "--identity", f"entrypoint_sha256={TRAINER_SHA256}"],
                     capture_output=True, text=True)
print(rec.stdout.strip()[-1200:] or rec.stderr.strip()[-1200:])
if rec.returncode != 0:
    raise RuntimeError(f"jwst-gpu-preflight record failed with exit {rec.returncode}")
ver = subprocess.run(["jwst-gpu-preflight", "verdict", "--record", str(SIZING_JSON), "--probe", str(PROBE_JSON), "--ladder", str(LADDER_JSON)],
                     capture_output=True, text=True)
print(ver.stdout.strip()[-2500:])
VERDICT = {0: "GO", 3: "NO_GO"}.get(ver.returncode, f"exit {ver.returncode}")
(ATTEMPT_ROOT / "verdict.txt").write_text(ver.stdout)
print(f"Preflight verdict: {VERDICT}; record={SIZING_JSON} probe={PROBE_JSON} ladder={LADDER_JSON}")
if VERDICT not in ("GO", "NO_GO"):
    raise RuntimeError(f"verdict failed: {ver.stderr.strip()[-800:]}")

# %% [markdown]
# ## 6. Complete Cycle Profile
# One complete cycle is training epochs, validation after every epoch, a checkpoint after every epoch, then the final held-out evaluation and inference timing. Compare the adopted operating point against the fp32 batch-1 reference on the same frames and epochs.
# #### 6.1 Reference Run

# %%
# Train the fp32 batch-1 reference for the same number of epochs as the ladder.
phase("profile")
ref_tp = train("reference_fp32_b1", run_env(1, "off", 0, LADDER_EPOCHS))
op_tp = json.loads((RUNS / f"ladder_b{OP_BATCH}" / "throughput.json").read_text())
print(f"Operating point record reused from the ladder: {RUNS / f'ladder_b{OP_BATCH}' / 'throughput.json'}")

# %% [markdown]
# #### 6.2 Cycle Breakdown

# %%
# Split each run's wall time into training, validation, checkpoint and final evaluation.
def breakdown(name, tp):
    """Return the per-phase wall seconds of one run."""
    train_s = sum(h["wall_seconds"] for h in tp["per_epoch"])
    eval_s = sum(h.get("eval_seconds", 0.0) for h in tp["per_epoch"])
    ckpt_s = sum(h.get("checkpoint_seconds", 0.0) for h in tp["per_epoch"])
    if "final_eval_seconds" not in tp:
        raise RuntimeError(f"{name}: the trainer record has no final_eval_seconds; it was written by a trainer that stopped its clock before the final evaluation")
    return {"run": name, "epochs": tp["epochs_completed"], "batch": tp["batch"], "amp": tp["amp"], "train_s": train_s, "val_s": eval_s,
            "checkpoint_s": ckpt_s, "final_eval_and_latency_s": tp["final_eval_seconds"] + tp["latency_measure_seconds"],
            "examples_per_s": tp["examples_per_second_mean"], "val_frames_per_s": split_df.loc["val", "frames"] * tp["epochs_completed"] / eval_s if eval_s else float("nan"),
            "loader_stall_pct": 100 * tp["loader_stall_fraction"], "peak_vram_gb": tp["peak_vram_gb"], "peak_host_ram_gb": tp["peak_host_ram_gb"],
            "checkpoint_mb": tp["checkpoint_mb"], "latency_ms": tp["inference_latency"].get("mean_ms")}


profile = pd.DataFrame([breakdown("fp32 batch 1 reference", ref_tp), breakdown(f"{OP_AMP} batch {OP_BATCH} operating point", op_tp)]).set_index("run")
profile.to_csv(ATTEMPT_ROOT / "cycle_profile.csv")
display(profile.round(3))
speedup = profile.examples_per_s.iloc[1] / profile.examples_per_s.iloc[0]
print(f"Training throughput speedup of the operating point over fp32 batch 1: {speedup:.2f}x")
print(f"Per-epoch checkpoint write at the operating point: {profile.checkpoint_s.iloc[1] / profile.epochs.iloc[1]:.2f}s for {profile.checkpoint_mb.iloc[1]} MB")

# %%
# Plot the stacked cycle breakdown for both runs.
parts = ["train_s", "val_s", "checkpoint_s", "final_eval_and_latency_s"]
colors = ["#76b900", "#4aa3df", "#e8e8e8", "#ff9f43"]
fig, ax = plt.subplots(figsize=(8, 3.2))
left = np.zeros(len(profile))
for part, c in zip(parts, colors):
    ax.barh(profile.index, profile[part], left=left, color=c, label=part.replace("_s", ""))
    left += profile[part].to_numpy()
ax.set_xlabel(f"wall seconds for {LADDER_EPOCHS} epochs on {split_df.loc['train', 'frames']} training frames")
ax.set_title("Complete train, validate, checkpoint and evaluate cycle")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "cycle_profile.png")
plt.show()
(FIGURES / "cycle_profile.sidecar.json").write_text(json.dumps({"source": "cycle_profile.csv"}))
print(f"Saved {FIGURES / 'cycle_profile.png'}")

# %% [markdown]
# ## 7. Resume Proof
# Train the operating point three ways for `RESUME_EPOCHS` epochs: an uninterrupted run A, an identical repeat B that measures run-to-run noise on this device, and a run R that receives SIGTERM after epoch `RESUME_INTERRUPT_AFTER`, exits cleanly, and is resumed with `RESUME=1` in the same directory. R passes when every epoch's loss and validation score stay within the noise measured between A and B, widened by `RESUME_NOISE_MULT`, with small absolute floors.
# #### 7.1 Three Runs

# %%
# Train A and B uninterrupted, then interrupt and resume R.
phase("resume")
res_a = train("resume_A", run_env(OP_BATCH, OP_AMP, OP_CHANNELS_LAST, RESUME_EPOCHS))
res_b = train("resume_B", run_env(OP_BATCH, OP_AMP, OP_CHANNELS_LAST, RESUME_EPOCHS))
res_r_int = train("resume_R", run_env(OP_BATCH, OP_AMP, OP_CHANNELS_LAST, RESUME_EPOCHS), interrupt_after=RESUME_INTERRUPT_AFTER)
print(f"R interrupted: interrupted={res_r_int['interrupted']} epochs_completed={res_r_int['epochs_completed']} of {RESUME_EPOCHS}")
if not res_r_int["interrupted"] or res_r_int["epochs_completed"] != RESUME_INTERRUPT_AFTER:
    raise RuntimeError("R was not interrupted at the intended epoch")
res_r = train("resume_R", run_env(OP_BATCH, OP_AMP, OP_CHANNELS_LAST, RESUME_EPOCHS, resume=True))
print(f"R resumed: resumed={res_r['resumed']} from epoch {res_r['resumed_from_epoch']} epochs_completed={res_r['epochs_completed']}")

# %% [markdown]
# #### 7.2 Curve & Weight Comparison

# %%
# Compare per-epoch curves and final weights, then apply the pass rule.
def curve(tp, tag):
    """Return the per-epoch loss and validation score of one run."""
    return pd.DataFrame(tp["per_epoch"]).set_index("epoch")[["train_loss", "val_mIoU"]].add_suffix(f"_{tag}")


cmp = curve(res_a, "A").join(curve(res_b, "B")).join(curve(res_r, "R"))
for m in ("train_loss", "val_mIoU"):
    cmp[f"{m}_noise"] = (cmp[f"{m}_B"] - cmp[f"{m}_A"]).abs()
    cmp[f"{m}_resume_dev"] = (cmp[f"{m}_R"] - cmp[f"{m}_A"]).abs()
cmp["loss_tol"] = np.maximum(RESUME_NOISE_MULT * cmp.train_loss_noise, RESUME_LOSS_RTOL * cmp.train_loss_A)
cmp["miou_tol"] = np.maximum(RESUME_NOISE_MULT * cmp.val_mIoU_noise, RESUME_MIOU_ATOL)
cmp["pass"] = (cmp.train_loss_resume_dev <= cmp.loss_tol) & (cmp.val_mIoU_resume_dev <= cmp.miou_tol)
display(cmp.round(5))


def weights(path):
    """Load the model tensors of one checkpoint on the host."""
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


wa, wb, wr = (weights(RUNS / n / "ckpt_last.pt") for n in ("resume_A", "resume_B", "resume_R"))


def rel_l2(x, y):
    """Return the relative L2 distance between two state dicts."""
    num = sum(float(((x[k].float() - y[k].float()) ** 2).sum()) for k in x if x[k].is_floating_point())
    den = sum(float((x[k].float() ** 2).sum()) for k in x if x[k].is_floating_point())
    return (num / den) ** 0.5


weight_cmp = pd.DataFrame([{"pair": "B vs A (noise)", "relative_l2": rel_l2(wb, wa)}, {"pair": "R vs A (resume)", "relative_l2": rel_l2(wr, wa)}])
display(weight_cmp)
RESUME_PASS = bool(cmp["pass"].all()) and res_r["resumed"] and res_r["epochs_completed"] == RESUME_EPOCHS
cmp.to_csv(ATTEMPT_ROOT / "resume_comparison.csv")
print(f"Resume proof: {'PASS' if RESUME_PASS else 'FAIL'}; epochs passing {int(cmp['pass'].sum())}/{len(cmp)}; weight distance R/A={weight_cmp.relative_l2[1]:.3e} vs noise B/A={weight_cmp.relative_l2[0]:.3e}")
print(f"Checkpoints: {RUNS / 'resume_R' / 'ckpt_at_interrupt.pt'} (epoch {RESUME_INTERRUPT_AFTER}) and {RUNS / 'resume_R' / 'ckpt_last.pt'} (epoch {RESUME_EPOCHS})")

# %%
# Plot the three loss and validation curves with the interruption marked.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, m in zip(axes, ("train_loss", "val_mIoU")):
    for tag, style in (("A", "o-"), ("B", "s--"), ("R", "^:")):
        ax.plot(cmp.index, cmp[f"{m}_{tag}"], style, label=tag)
    ax.axvline(RESUME_INTERRUPT_AFTER + 0.5, color="#ff6b6b", lw=0.8, label="SIGTERM and resume")
    ax.set_xlabel("epoch")
    ax.set_title(m)
    ax.legend(fontsize=8)
fig.suptitle("Uninterrupted A and B against interrupted and resumed R (frame-level split)")
fig.tight_layout()
fig.savefig(FIGURES / "resume_proof.png")
plt.show()
(FIGURES / "resume_proof.sidecar.json").write_text(json.dumps({"source": "resume_comparison.csv"}))
print(f"Saved {FIGURES / 'resume_proof.png'}")

# %% [markdown]
# ## 8. Capacity Worksheet
# Scale the measured operating point to the planned workload: the three-seed D1 baseline on the largest training set, the nested G2-22 data-size curve on the smaller sets, and a set of ablations. Cost per run is training frames times epochs over measured throughput, plus validation frames times epochs over the measured validation rate, plus a checkpoint per epoch and the measured final evaluation and latency pass. Each run is sized to the slices its measured peak VRAM needs with the headroom kept, and the slice limits come from the live Slurm policy. Wall time is not run-hours divided by the number of concurrent runs: one run already saturates the card's SMs, so runs sharing it slow each other. When the reported curve runs under `B6_CURVE_ROOT` were trained concurrently on this same data, their per-epoch wall time against the solo operating point gives the measured concurrency gain, and the worksheet uses that; without them, the wall time is quoted at one run at a time. The data-size curve uses fractions of this training split, and validation stays the full validation split.
# #### 8.1 Measured Rates & Limits

# %%
# Collect the measured unit costs and the member slice limits from the policy file.
phase("worksheet")
opp = profile.iloc[1]
RATE_TRAIN = float(opp.examples_per_s)
RATE_VAL = float(opp.val_frames_per_s)
CKPT_S = float(opp.checkpoint_s / opp.epochs)
FINAL_S = float(opp.final_eval_and_latency_s)
policy = json.loads(POLICY_JSON.read_text())
account = next((a for a, v in policy["accounts"].items() if os.environ["USER"] in v.get("users", {})), None)
part = policy["accounts"][account]["policy"]["partitions"][PLAN_PARTITION] if account else {}
MAX_SLICES = int(part.get("max_concurrent_slices") or 0)
GRANT_SLICES = int(alloc["SLURM_SHARDS_ON_NODE"] or re.findall(r"\d+", GRES)[-1])
SLICE_GB = BUDGET_GB / GRANT_SLICES
SLICES_PER_RUN = max(1, math.ceil(op.peak_vram_reserved_gb / (1 - VRAM_HEADROOM_FRAC) / SLICE_GB))
SLICE_CONCURRENT = max(1, MAX_SLICES // SLICES_PER_RUN) if MAX_SLICES else 1
SM_MEDIAN = float(json.loads(PROBE_JSON.read_text())["sm_median"])
COMPUTE_CONCURRENT = max(1, int(100 // SM_MEDIAN))
CONCURRENT = min(SLICE_CONCURRENT, COMPUTE_CONCURRENT)
# Measured concurrency: the curve runs trained at the same time on this data give the per-epoch wall under sharing.
SOLO_EPOCH_S = float((opp.train_s + opp.val_s + opp.checkpoint_s) / opp.epochs)
CONC_RUNS, CONC_EPOCH_S, CONC_GAIN, CONC_SOURCE = 1, SOLO_EPOCH_S, 1.0, "none: wall time at one run at a time"
if CURVE_ROOT and FULL:
    _conc = [json.loads(p.read_text()) for p in sorted(Path(CURVE_ROOT).glob("*/throughput.json"))]
    _conc = [t for t in _conc if t["img"] == IMG_TAG and t["amp"] == OP_AMP and t["batch"] == OP_BATCH and t["split_source"] == PB.SPLIT_KEY]
    if len(_conc) > 1:
        CONC_RUNS = len(_conc)
        CONC_EPOCH_S = float(np.mean([h["wall_seconds"] + h.get("eval_seconds", 0.0) + h.get("checkpoint_seconds", 0.0) for t in _conc for h in t["per_epoch"]]))
        CONC_GAIN = CONC_RUNS * SOLO_EPOCH_S / CONC_EPOCH_S
        CONC_SOURCE = f"{CONC_RUNS} curve runs trained concurrently under {CURVE_ROOT}"
rates = pd.DataFrame.from_dict({"train examples/s": RATE_TRAIN, "validation frames/s": RATE_VAL, "checkpoint s/epoch": CKPT_S,
                                "final eval + latency s/run": FINAL_S, "slices per run (from peak VRAM)": SLICES_PER_RUN,
                                f"member max concurrent slices ({PLAN_PARTITION})": MAX_SLICES, "runs the slices allow": SLICE_CONCURRENT,
                                "probe SM median %": SM_MEDIAN, "runs the compute allows": COMPUTE_CONCURRENT, "concurrent runs (slice and SM cap)": CONCURRENT,
                                "solo epoch s (train+val+ckpt)": SOLO_EPOCH_S, f"epoch s at {CONC_RUNS} concurrent (measured)": CONC_EPOCH_S,
                                "throughput gain from concurrency": CONC_GAIN},
                               orient="index", columns=["value"])
display(rates)
print(f"Policy account={account} partition={PLAN_PARTITION} from {POLICY_JSON}; operating point batch={OP_BATCH} {OP_AMP}")
print(f"Concurrency measurement: {CONC_SOURCE}; {CONC_RUNS} runs at once finish {CONC_GAIN:.2f}x the work of one run per wall hour")

# %% [markdown]
# #### 8.2 Planned Workload

# %%
# Cost every planned run and total the GPU and wall-clock hours.
n_train, n_val = int((split_df.frames.get("train", 0))), int(split_df.frames.get("val", 0))
PLAN_TRAIN_FRAMES = [round(f * n_train) for f in PLAN_TRAIN_FRACS]
PLAN_VAL_FRAMES = n_val
largest = max(PLAN_TRAIN_FRAMES)
plan = [{"block": "D1 baseline", "train_frames": largest, "runs": PLAN_SEEDS}]
plan += [{"block": "data-size curve", "train_frames": n, "runs": PLAN_SEEDS} for n in sorted(PLAN_TRAIN_FRAMES) if n != largest]
plan += [{"block": "ablations", "train_frames": largest, "runs": PLAN_SEEDS * PLAN_ABLATIONS}]
ws = pd.DataFrame(plan)
ws["epochs"] = PLAN_EPOCHS
ws["val_frames"] = PLAN_VAL_FRAMES
ws["hours_per_run"] = (ws.train_frames * ws.epochs / RATE_TRAIN + ws.val_frames * ws.epochs / RATE_VAL + ws.epochs * CKPT_S + FINAL_S) / 3600
ws["gpu_run_hours"] = ws.hours_per_run * ws.runs
ws["slice_hours"] = ws.gpu_run_hours * SLICES_PER_RUN
ws["concurrent_runs"] = CONC_RUNS
ws["wall_hours_at_concurrency"] = ws.gpu_run_hours / CONC_GAIN  # measured gain, not a division by the number of runs
total = ws[["runs", "gpu_run_hours", "slice_hours", "wall_hours_at_concurrency"]].sum()
ws.to_csv(ATTEMPT_ROOT / "capacity_worksheet.csv", index=False)
display(ws.round(2))
print(f"Total: {int(total.runs)} runs, {total.gpu_run_hours:.1f} run-hours, {total.slice_hours:.1f} slice-hours, "
      f"{total.wall_hours_at_concurrency:.1f} wall hours at {CONC_RUNS} concurrent runs of {SLICES_PER_RUN} slices (measured gain {CONC_GAIN:.2f}x)")
print(f"Worksheet written {ATTEMPT_ROOT / 'capacity_worksheet.csv'}")

# %%
# Plot run-hours and wall hours per planned block.
fig, ax = plt.subplots(figsize=(8, 3.4))
x = np.arange(len(ws))
ax.bar(x - 0.2, ws.gpu_run_hours, 0.4, color="#76b900", label="run-hours")
ax.bar(x + 0.2, ws.wall_hours_at_concurrency, 0.4, color="#4aa3df", label=f"wall hours at {CONC_RUNS} concurrent (measured {CONC_GAIN:.2f}x)")
ax.set_xticks(x, [f"{b}\n{n:,} frames x{r}" for b, n, r in zip(ws.block, ws.train_frames, ws.runs)], fontsize=8)
ax.set_ylabel("hours")
ax.set_title(f"Planned training budget at batch {OP_BATCH} {OP_AMP}, {PLAN_EPOCHS} epochs, {PLAN_VAL_FRAMES} validation frames")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "capacity_worksheet.png")
plt.show()
(FIGURES / "capacity_worksheet.sidecar.json").write_text(json.dumps({"source": "capacity_worksheet.csv"}))
print(f"Saved {FIGURES / 'capacity_worksheet.png'}")

# %% [markdown]
# ## 9. Reported Training Curve
# The reported curve comes from full-length trainer runs launched separately with `benchmark/sbatch/train_perception.sbatch` at the adopted operating point, one output directory per seed under `B6_CURVE_ROOT`. This section checks that every run used the same split, dataset and class table, plots each run's training loss and validation mIoU per epoch, and re-scores each run's validation-selected checkpoint on the test split at native resolution, so the reported number is shown to come from that checkpoint. Test mode uses the resume runs above as stand-ins.
# #### 9.1 Runs & Consistency

# %%
# Load every curve run and check that the runs share one split, dataset and class table.
phase("curve")
CURVE = bool(CURVE_ROOT) or not FULL  # full mode without curve runs is a measurement-only pass
if not CURVE:
    print("Measurement-only run: B6_CURVE_ROOT is unset, so section 9 is skipped and its summary fields are absent. "
          "Rerun with B6_CURVE_ROOT set once the seed runs finish; the trainer runs above are reused from cache.")
if CURVE:
    if CURVE_ROOT:
        curve_dirs = sorted(p for p in Path(CURVE_ROOT).iterdir() if (p / "perception_metrics.json").is_file())
    else:
        curve_dirs = [RUNS / "resume_A", RUNS / "resume_B"]
    if not curve_dirs:
        raise RuntimeError(f"No completed trainer runs under {CURVE_ROOT}")
    runs = [{"run": d.name, "dir": d, "metrics": json.loads((d / "perception_metrics.json").read_text()),
             "throughput": json.loads((d / "throughput.json").read_text())} for d in curve_dirs]
    same = ("split_source", "split_fingerprint", "dataset_fingerprint", "class_table_digest", "img", "taxonomy", "renderer", "amp", "channels_last")
    consistency = pd.DataFrame([{"run": r["run"], "seed": r["metrics"]["seed"], "epochs": r["throughput"]["epochs_completed"],
                                 **{k: str(r["metrics"].get(k)) for k in same}} for r in runs])
    display(consistency.set_index("run").T)
    for k in same:
        if consistency[k].nunique() != 1:
            raise RuntimeError(f"Curve runs disagree on {k}: {sorted(consistency[k].unique())}")
    if consistency.split_source[0] != PB.SPLIT_KEY:
        raise RuntimeError(f"Curve runs used split {consistency.split_source[0]}, this notebook indexed {PB.SPLIT_KEY}")
    if FULL and consistency.seed.nunique() != len(runs):
        raise RuntimeError("Curve runs repeat a seed")
    print(f"{len(runs)} runs share split {consistency.split_source[0]}, dataset {consistency.dataset_fingerprint[0]}, "
          f"class table {consistency.class_table_digest[0]}")

# %% [markdown]
# #### 9.2 Curves & Selected Epoch
# The checkpoint kept for each run is the epoch with the highest validation mIoU; the test split plays no part in that choice.

# %%
# Plot training loss and validation mIoU per epoch and mark each run's selected epoch.
if CURVE:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    best_rows = []
    for r in runs:
        h = pd.DataFrame(r["throughput"]["per_epoch"])
        axes[0].plot(h.epoch, h.train_loss, lw=1, label=r["run"])
        axes[1].plot(h.epoch, h.val_mIoU, lw=1, label=r["run"])
        b = h.loc[h.val_mIoU.idxmax()]
        axes[1].plot(b.epoch, b.val_mIoU, "o", color="#ff6b6b", ms=4)
        if abs(b.val_mIoU - r["metrics"]["best_val_mIoU"]) > 1e-5:
            raise RuntimeError(f"{r['run']}: history best {b.val_mIoU} differs from recorded best {r['metrics']['best_val_mIoU']}")
        best_rows.append({"run": r["run"], "seed": r["metrics"]["seed"], "epochs": len(h), "best_epoch": int(b.epoch),
                          "best_val_mIoU": round(b.val_mIoU, 4), "final_val_mIoU": round(h.val_mIoU.iloc[-1], 4),
                          "final_train_loss": round(h.train_loss.iloc[-1], 4), "train_hours": round(h.wall_seconds.sum() / 3600, 2)})
    for ax, title in zip(axes, ("training loss", "validation mIoU (core families)")):
        ax.set_xlabel("epoch"); ax.set_title(title); ax.legend(fontsize=7)
    fig.suptitle(f"Reported curve at batch {OP_BATCH} {OP_AMP}, {IMG_TAG} (red: selected epoch)")
    fig.tight_layout()
    fig.savefig(FIGURES / "training_curve.png")
    plt.show()
    (FIGURES / "training_curve.sidecar.json").write_text(json.dumps({"source": [str(r["dir"] / "throughput.json") for r in runs]}))
    best = pd.DataFrame(best_rows)
    display(best)
    print(f"Saved {FIGURES / 'training_curve.png'}")

# %% [markdown]
# #### 9.3 Checkpoint Re-score On Test
# Load each run's selected checkpoint and score the test split again at native resolution. Agreement with the number the run recorded (within `RESCORE_ATOL`, well inside the bootstrap CI) shows the reported result belongs to the saved checkpoint.

# %%
# Re-score every selected checkpoint on the test split and summarize across seeds.
if CURVE:
    test_items = [it for it in ITEMS if it[3] == "test"]
    test_loader = torch.utils.data.DataLoader(PB.SegDS(test_items, native=True), batch_size=1, num_workers=WORKERS, pin_memory=True)
    rescore, per_class = [], []
    for r in tqdm(runs, desc="re-score"):
        ckpt = r["dir"] / "unet_best.pt"
        net = PB.UNet(PB.NUM_CLASSES).cuda()
        net.load_state_dict(torch.load(ckpt, map_location="cuda"))
        if r["metrics"].get("channels_last"):  # score in the memory format the run used, as the trainer did
            net = net.to(memory_format=torch.channels_last)
        miou, summ, _ = PB.evaluate(net, test_loader, "cuda", full=True)
        ci = r["metrics"].get("bootstrap_ci") or {}
        rescore.append({"run": r["run"], "seed": r["metrics"]["seed"], "recorded_test_mIoU_core": round(r["metrics"]["mIoU_core"], 4),
                        "rescored_test_mIoU_core": round(miou, 4), "abs_diff": abs(miou - r["metrics"]["mIoU_core"]),
                        "ci95_lo": ci.get("lo"), "ci95_hi": ci.get("hi"), "test_frames": len(test_items),
                        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()[:16]})
        per_class.append({"run": r["run"], **{k: v["IoU"] for k, v in summ["per_class"].items()}})
        del net
        torch.cuda.empty_cache()
    rescore = pd.DataFrame(rescore)
    display(rescore)
    if (rescore.abs_diff > RESCORE_ATOL).any():
        raise RuntimeError(f"A re-scored checkpoint disagrees with its recorded test mIoU by more than {RESCORE_ATOL}")
    per_class = pd.DataFrame(per_class).set_index("run")
    class_summary = pd.DataFrame({"mean": per_class.mean(), "sd": per_class.std(ddof=1) if len(per_class) > 1 else np.nan}).round(4)
    display(class_summary)
    TEST_MEAN, TEST_SD = float(rescore.rescored_test_mIoU_core.mean()), float(rescore.rescored_test_mIoU_core.std(ddof=1)) if len(rescore) > 1 else float("nan")
    rescore.to_csv(ATTEMPT_ROOT / "curve_rescore.csv", index=False)
    per_class.to_csv(ATTEMPT_ROOT / "curve_per_class_iou.csv")
    print(f"Test mIoU_core over {len(rescore)} runs: {TEST_MEAN:.4f} +/- {TEST_SD:.4f} (sd); core families {PB.CORE_CLASSES}")

# %% [markdown]
# ## 10. Summary
# #### 10.1 Compute Per Phase

# %%
# Stop the sampler, persist samples and plot compute per phase.
phase("summary")
_stop.set()
_sampler.join(timeout=10)
samples_df = pd.DataFrame(SAMPLES)
samples_df.to_csv(ATTEMPT_ROOT / "compute_samples.csv", index=False)
phases_df = pd.DataFrame(PHASES)
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
axes[0].plot(samples_df.t, samples_df.cpu_pct, color="#76b900", lw=1, label="CPU % (notebook and trainers)")
axes[0].plot(samples_df.t, samples_df.rss_gib * 10, color="#e8e8e8", lw=1, label="RSS GiB x10")
axes[1].plot(samples_df.t, samples_df.gpu_util_pct, color="#76b900", lw=1, label="GPU util % (granted device)")
axes[1].plot(samples_df.t, samples_df.gpu_mem_mib / 100, color="#e8e8e8", lw=1, label="GPU memory used MiB/100")
axes[2].plot(samples_df.t, samples_df.disk_read_gib, color="#76b900", lw=1, label="disk read GiB (cumulative)")
axes[2].plot(samples_df.t, samples_df.net_gib, color="#e8e8e8", lw=1, label="network GiB (cumulative)")
t0 = 0.0
for _, row in phases_df.iterrows():
    for ax in axes:
        ax.axvline(t0 + row.seconds, color="#555555", lw=0.6)
    axes[0].text(t0 + row.seconds / 2, axes[0].get_ylim()[1] * 0.9, row.phase, fontsize=7, ha="center")
    t0 += row.seconds
for ax in axes:
    ax.legend(fontsize=8, loc="upper left")
axes[2].set_xlabel("seconds since notebook start")
axes[0].set_title("Compute per phase: CPU and RAM, GPU utilization and memory, disk and network")
fig.tight_layout()
fig.savefig(FIGURES / "compute_per_phase.png")
plt.show()
display(phases_df.set_index("phase").T.round(1))
print(f"Samples: {len(samples_df)} rows saved to {ATTEMPT_ROOT / 'compute_samples.csv'}")

# %% [markdown]
# #### 10.2 Key Results

# %%
# Assemble the final metric table and the artifact paths.
summary = {
    "run_mode": RUN_MODE, "dataset": str(DATASET), "splits": SPLITS or PB.SPLIT_KEY, "split_scope": "frame-level within one run; not held-out families",
    "frames": len(ITEMS), "img": IMG_TAG, "taxonomy": TAXONOMY,
    "core_families": ",".join(PB.CORE_CLASSES), "core_families_without_support": ",".join(absent_core) or "none",
    "operating_point": f"batch {OP_BATCH}, {OP_AMP}, channels_last={OP_CHANNELS_LAST}",
    "train_examples_per_s": round(RATE_TRAIN, 2), "validation_frames_per_s": round(RATE_VAL, 2), "speedup_vs_fp32_b1": round(speedup, 2),
    "checkpoint_s_per_epoch": round(CKPT_S, 2), "checkpoint_mb": float(opp.checkpoint_mb), "peak_vram_gb": float(opp.peak_vram_gb),
    "latency_ms_per_frame": opp.latency_ms, "preflight_verdict": VERDICT, "resume_proof": "PASS" if RESUME_PASS else "FAIL",
    "resume_weight_rel_l2": float(weight_cmp.relative_l2[1]), "noise_weight_rel_l2": float(weight_cmp.relative_l2[0]),
    "planned_runs": int(total.runs), "planned_run_hours": round(float(total.gpu_run_hours), 1), "planned_slice_hours": round(float(total.slice_hours), 1),
    "planned_wall_hours": round(float(total.wall_hours_at_concurrency), 1), "planned_concurrent_runs": CONC_RUNS,
    "concurrency_gain_measured": round(CONC_GAIN, 3), "final_eval_and_latency_s": round(FINAL_S, 1), "trainer_sha256": TRAINER_SHA256,
    **({"curve_runs": len(runs), "curve_best_epochs": ",".join(map(str, best.best_epoch)),
        "test_mIoU_core_mean": round(TEST_MEAN, 4), "test_mIoU_core_sd": round(TEST_SD, 4)} if CURVE else {}),
    "elapsed_s": round(time.time() - NOTEBOOK_STARTED, 1),
}
display(pd.DataFrame.from_dict(summary, orient="index", columns=["value"]))
(ATTEMPT_ROOT / f"summary_{RUN_MODE}.json").write_text(json.dumps(summary, indent=1, default=str))
print(f"Summary written to {ATTEMPT_ROOT / f'summary_{RUN_MODE}.json'}")
print(f"Sizing evidence: {SIZING_JSON}, {PROBE_JSON}, {LADDER_JSON}, verdict {ATTEMPT_ROOT / 'verdict.txt'}")
print(f"Resume checkpoints: {RUNS / 'resume_R' / 'ckpt_at_interrupt.pt'} and {RUNS / 'resume_R' / 'ckpt_last.pt'}")
print(f"Trainer runs for restart: {sorted(p.name for p in RUNS.iterdir())}")
print(f"Figures: {sorted(p.name for p in FIGURES.glob('*.png'))}")
print(f"Elapsed: {summary['elapsed_s']:.1f}s; finished {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
if RUN_MODE == "test":
    print("TEST MODE: structural check only, not evidence")
