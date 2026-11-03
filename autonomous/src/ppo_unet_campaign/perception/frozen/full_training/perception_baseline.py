#!/usr/bin/env python3
"""Perception baseline for the JWST-Inspect synthetic dataset (Group 2).

A real semantic-segmentation baseline: a compact UNet trained on the Replicator
frames (RGB -> per-pixel component class) with deterministic episode-level
train/val/test splits, reporting per-class IoU, mIoU, and pixel accuracy, plus an
episode-level anomaly-detection score. Runs on GPU via Slurm in the jwst-rl env.
All hyperparameters are env knobs. Writes metrics JSON + perception_baseline_report.md.

  DATASET=/data/shared/datasets/v1 OUT=/data/shared/checkpoints/perception \
  EPOCHS=30 python perception_baseline.py

Knobs beyond the hyperparameters:
  IMG_SIZE=1024 or IMG_W=1920 IMG_H=1080   model input size (square IMG_SIZE unless IMG_W/IMG_H are set).
                             Validation and test are always scored at each frame's native size.
  TAXONOMY=native|contract|group2   class table (default native; see interface/class_alias_map.json).
                             group2 trains on the contract's group2_mask families, read from the contract.
  DATASET_LAYOUT=auto|episodes|factory   dataset on-disk shape (default auto-detect)
  RENDERER=rt|pt             which renderer to train on in the factory layout (default rt)
  SPLITS=/path/splits.json   published frame->split table; when present it is the split policy
  MODEL=unet|deeplabv3_r50|null   deeplabv3_r50 = torchvision DeepLabV3 on the shared ImageNet ResNet-50 (architecture control); null = majority train class everywhere (metric/split sanity gate)
  DUMP_FRAMES=1|0            per-frame parquet joined to generator knobs, plus predicted masks (default on)
"""
import copy
import datetime as dt
import functools
import sys
import glob
import grp
import hashlib
import json
import math
import os
import random
import resource
import signal
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402  shared with G2-09/G2-10/R2P - never fork this
ALIAS_PATH = os.path.join(HERE, "..", "..", "interface", "class_alias_map.json")


def _contract_path():
    """Locate the Digital Twin semantic contract.

    v1 (digital_twin/interface/v1/semantic_labels_v1.json) is the contract this project
    follows as of 2026-09-19. Group 1 froze it on Sep 5 under run
    20260905T120722Z_week_04_full and it carries a group2_mask field authored for this
    team. The archived v0 table remains resolvable for reading old runs, but v0 and v1
    reuse ten of the same ids for different components, so the two are never
    interchangeable. CONTRACT_PATH overrides the search.
    """
    env = os.environ.get("CONTRACT_PATH")
    if env:
        return env
    dt_root = os.path.join(HERE, "..", "..", "..", "digital_twin")
    candidates = [
        os.path.join(dt_root, "interface", "v1", "semantic_labels_v1.json"),
        os.path.join(dt_root, "interface", "semantic_labels_v0.json"),
        os.path.join(dt_root, "archive", "pre_m2", "interface", "semantic_labels_v0.json"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def _contract_classes(path):
    """Return {name: id} from either contract shape.

    v0 lists  {"classes": [{"id": 1, "name": "..."}]}
    v1 maps   {"classes": {"...": {"id": 1, "group2_mask": "..."}}}
    A v1 table also declares its background id explicitly rather than assuming 0.
    """
    doc = json.load(open(path))
    raw = doc["classes"]
    if isinstance(raw, dict):
        table = {name: meta["id"] for name, meta in raw.items()}
        bg = doc.get("background_id", 0)
        table.setdefault("background", bg)
        return table
    return {c["name"]: c["id"] for c in raw}


def _group2_families(path):
    """Return ({family: id}, {contract name: family}) from the v1 contract's group2_mask.

    The contract names the mask family each class belongs to for this team, so the
    table is read rather than copied. Family ids follow the lowest v1 id in each
    family, which the contract never reuses, so the numbering is stable.
    """
    doc = json.load(open(path))
    raw = doc["classes"]
    if not isinstance(raw, dict) or not all("group2_mask" in m for m in raw.values()):
        raise SystemExit(f"{path}: TAXONOMY=group2 needs a v1 contract with group2_mask on every class")
    order = sorted(raw.items(), key=lambda kv: kv[1]["id"])
    families = list(dict.fromkeys(meta["group2_mask"] for _, meta in order))
    table = {"background": 0, **{f: i + 1 for i, f in enumerate(families)}}
    return table, {name: meta["group2_mask"] for name, meta in raw.items()}


CONTRACT_PATH = _contract_path()


def knob(n, d, c=str):
    v = os.environ.get(n)
    return c(v) if v not in (None, "") else d


def log(m):
    print(f"[{dt.datetime.utcnow():%H:%M:%S}Z] {m}", flush=True)


DATASET = knob("DATASET", "/data/shared/datasets/v1")
OUT = knob("OUT", "/data/shared/checkpoints/perception")
EPOCHS = knob("EPOCHS", 30, int)
BATCH = knob("BATCH", 8, int)
LR = knob("LR", 1e-3, float)
LR_SCHEDULE = knob("LR_SCHEDULE", "none")     # none | cosine: linear warmup over WARMUP_EPOCHS, then cosine decay to 0 over the remaining optimizer steps
WARMUP_EPOCHS = knob("WARMUP_EPOCHS", 1, float)
ACCUM_STEPS = knob("ACCUM_STEPS", 1, int)      # optimizer step every ACCUM_STEPS batches: effective batch = BATCH x ACCUM_STEPS
CLASS_WEIGHTS = knob("CLASS_WEIGHTS", "none")  # none | median_freq: cross-entropy class weights median(freq)/freq over CLASS_WEIGHT_FRAMES train frames, clipped to [0.1, 10]
CLASS_WEIGHT_FRAMES = knob("CLASS_WEIGHT_FRAMES", 300, int)
AUG = knob("AUG", "none")                     # none | flipcrop: training frames get a random horizontal flip (p 0.5) and a random crop of 50-100% area resized back to the input size
IMG = knob("IMG_SIZE", 1024, int)               # square input side; 256 cost ~0.05 mIoU_core (docs/error_analysis.md)
# The alignment plan keeps 1080p native imagery and records any model resizing as an
# experiment, so a non-square native size is set with IMG_W and IMG_H. Three 2x pools
# need both sides divisible by 8, which 1920x1080 is.
IMG_W = knob("IMG_W", IMG, int)
IMG_H = knob("IMG_H", IMG, int)
if IMG_W % 8 or IMG_H % 8:
    raise SystemExit(f"IMG_W and IMG_H must be divisible by 8 for the UNet, got {IMG_W}x{IMG_H}")
IMG_TAG = IMG if (IMG_W, IMG_H) == (IMG, IMG) else f"{IMG_W}x{IMG_H}"
SEED = knob("SEED", 20260627, int)              # model init / shuffling only
DATASET_SEED = knob("DATASET_SEED", 20260627, int)  # hash-split fallback only; unused when the dataset ships splits.json
SPLITS = knob("SPLITS", "")                   # published splits.json (default: <DATASET>/splits.json when present)
TRAIN_FRAC = knob("DATASET_TRAIN_FRAC", 0.7, float)
VAL_FRAC = knob("DATASET_VAL_FRAC", 0.15, float)
TRAIN_FRACTION = knob("TRAIN_FRACTION", 1.0, float)   # G2-22 nested data-size curve: keep this fraction of the train split
TAXONOMY = knob("TAXONOMY", "native")
# Escape hatch for a deliberate partial-vocabulary experiment; see audit_labels.
ALLOW_UNRESOLVED_MAJORITY = knob("ALLOW_UNRESOLVED_MAJORITY", "0") == "1"
DATASET_LAYOUT = knob("DATASET_LAYOUT", "auto")
RENDERER = knob("RENDERER", "rt")
MLFLOW_ENABLED = knob("MLFLOW_ENABLED", "1") == "1"
MLFLOW_URI = knob("MLFLOW_TRACKING_URI", "http://jwst-ws:5000")
MLFLOW_TASK = knob("MLFLOW_TASK", "G2-06")
DUMP_FRAMES = knob("DUMP_FRAMES", "1") == "1"   # per-frame parquet + predicted masks for held-out frames
MODEL = knob("MODEL", "unet")                   # unet | deeplabv3_r50 | null (majority-class predictor; metric sanity gate)
BACKBONE_WEIGHTS = knob("BACKBONE_WEIGHTS", "/data/shared/assets/digital_twin/resnet50_imagenet1k_v1_weights/resnet50-0676ba61.pth")  # path, or "random_init" for an untrained backbone (architecture-vs-pretraining control)
RANDOM_INIT = ("random_init", "none", "random")
BACKBONE_SHA256 = knob("BACKBONE_SHA256", "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a")  # provenance.json beside the file
RESUME = knob("RESUME", "0") == "1"             # continue from ckpt_last.pt in OUT
CKPT_MINUTES = knob("CKPT_MINUTES", 60, float)  # periodic checkpoint cadence (alignment 4.4: at least hourly)
DEV_ONLY = knob("DEV_ONLY", "1") == "1"         # development-only until the G2-17 family-scoped splits land
LATENCY_FRAMES = knob("LATENCY_FRAMES", 32, int)  # frames timed for the inference-latency figure
HEARTBEAT_S = knob("HEARTBEAT_S", 60, float)   # progress line within an epoch, so a supervisor can tell a long epoch from a hang
AMP = knob("AMP", "off")                       # off | bf16 | fp16 - training precision
CHANNELS_LAST = knob("CHANNELS_LAST", "0") == "1"      # NHWC, for tensor-core conv kernels
TF32 = knob("TF32", "0") == "1"                # TF32 for the fp32 matmul/conv paths
PREFETCH = knob("PREFETCH", 4, int)            # batches each loader worker runs ahead
PERSISTENT = knob("PERSISTENT_WORKERS", "1") == "1"    # keep workers alive across epochs
PIN_MEMORY = knob("PIN_MEMORY", "1") == "1"    # pinned host buffers, for async H2D copies
CUDNN_BENCHMARK = knob("CUDNN_BENCHMARK", "0") == "1"
# Campaign controls: screens cannot open test labels/images, including audits.
SCREEN_MANIFEST = knob("SCREEN_MANIFEST", "")  # {"train": [frame IDs], "val": [frame IDs]}
RUN_STAGE = knob("RUN_STAGE", "screen")        # screen | final
FINAL_EVAL_SPLIT = knob("FINAL_EVAL_SPLIT", "val")  # test requires final + full data
EMA_DECAY = knob("EMA_DECAY", 0.0, float)      # 0 disables; otherwise fixed optimizer-step decay
UNET_NORM = knob("UNET_NORM", "batch")         # batch | group
GN_GROUPS = knob("GN_GROUPS", 8, int)
SELECT_WEIGHTS = knob("SELECT_WEIGHTS", "raw") # independently prespecified raw | ema
if RUN_STAGE not in ("screen", "final") or FINAL_EVAL_SPLIT not in ("val", "test"):
    raise SystemExit("RUN_STAGE must be screen|final and FINAL_EVAL_SPLIT val|test")
if FINAL_EVAL_SPLIT == "test" and (RUN_STAGE != "final" or SCREEN_MANIFEST or TRAIN_FRACTION != 1):
    raise SystemExit("Test evaluation requires RUN_STAGE=final, full TRAIN_FRACTION, and no screen manifest")
if not 0 <= EMA_DECAY < 1 or SELECT_WEIGHTS not in ("raw", "ema"):
    raise SystemExit("EMA_DECAY must be in [0,1); SELECT_WEIGHTS raw|ema")
if SELECT_WEIGHTS == "ema" and EMA_DECAY == 0:
    raise SystemExit("SELECT_WEIGHTS=ema requires EMA_DECAY>0")
if UNET_NORM not in ("batch", "group") or GN_GROUPS < 1:
    raise SystemExit("UNET_NORM must be batch|group; GN_GROUPS >=1")
if SCREEN_MANIFEST and TRAIN_FRACTION != 1:
    raise SystemExit("SCREEN_MANIFEST and TRAIN_FRACTION cannot both select training frames")  # off: measured +2.8 GB VRAM for no speedup

_ALIAS_DOC = json.load(open(ALIAS_PATH))
ALIASES = _ALIAS_DOC["aliases"]
BG_LABELS = set(_ALIAS_DOC["background_labels"])
GENERIC_CLASSES = set(_ALIAS_DOC.get("generic_classes", []))

if TAXONOMY == "native":
    NAME2ID = {c["name"]: c["id"] for c in _ALIAS_DOC["taxonomy"]}
elif TAXONOMY == "contract":
    NAME2ID = _contract_classes(CONTRACT_PATH)
elif TAXONOMY == "group2":
    NAME2ID, ALIASES = _group2_families(CONTRACT_PATH)
else:
    raise SystemExit(f"TAXONOMY must be 'native', 'contract' or 'group2', got {TAXONOMY!r}")
NUM_CLASSES = len(NAME2ID)
ID2NAME = {v: k for k, v in NAME2ID.items()}
_CORE_KEY = "group2_core_classes" if TAXONOMY == "group2" else "core_classes"
CORE_CLASSES = [c for c in _ALIAS_DOC.get(_CORE_KEY, []) if c in NAME2ID]
TRAINABLE_MODELS = ("unet", "deeplabv3_r50")
if MODEL not in TRAINABLE_MODELS + ("null",):
    raise SystemExit(f"MODEL must be one of {TRAINABLE_MODELS + ('null',)}, got {MODEL!r}")
if RENDERER not in ("rt", "pt"):
    raise SystemExit(f"RENDERER must be 'rt' or 'pt', got {RENDERER!r}")


def _splits_path():
    if SPLITS:
        return SPLITS
    for root in (DATASET, os.path.dirname(DATASET.rstrip("/"))):
        cand = os.path.join(root, "splits.json")
        if os.path.exists(cand):
            return cand
    return None


def _load_splits():
    """The dataset release is the split authority when it publishes one.

    v0.1 ships splits.json (frame id -> train|val|test, seed 50). Every Group 2 study -
    Tier 1, Tier 2, anomaly, robustness, the data card - must score the same frames, so a
    private hash policy here would make those numbers incomparable. The hash split below
    survives only for datasets that publish nothing (the August episode runs).
    """
    path = _splits_path()
    if not path:
        return None, f"hash:dataset_seed={DATASET_SEED}"
    table = json.load(open(path))
    bad = {v for v in table.values() if v not in ("train", "val", "test")}
    if bad:
        raise SystemExit(f"{path}: unexpected split labels {sorted(bad)}")
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    return table, f"splits.json:{digest}"


B3_MANIFEST = knob('B3_MANIFEST', '')
if not B3_MANIFEST and any(os.path.isfile(p) for p in
                           (os.path.join(DATASET, 'split_lineage.json'),
                            os.path.join(DATASET, '..', 'split_lineage.json'))):
    raise SystemExit('Registered dataset detected; set B3_MANIFEST explicitly before loading')
_B3_PATHS = None
if not DEV_ONLY:
    raise SystemExit('This training entry point is development-only; final evaluation belongs to the steward protocol')
if B3_MANIFEST:
    if SPLITS:
        raise SystemExit('B3 manifest is the split authority; remove the competing SPLITS override')
    sys.path.insert(0, os.path.join(HERE, '..', 'generation'))
    from split_registry import load_consumer
    _B3_PATHS, SPLIT_KEY = load_consumer(B3_MANIFEST, 'development')
    _SPLIT_TABLE = None
else:
    _SPLIT_TABLE, SPLIT_KEY = _load_splits()
_MISSING_SPLIT = set()


def split_of(frame_key):
    """Split for a frame: the published table when the dataset has one, else a DATASET_SEED hash.

    SEED must never enter here. When the split was keyed on SEED a multi-seed study
    reshuffled train/val/test on every run, so dispersion measured split variance rather
    than model variance and G2-09's "same splits" bar could not be evaluated at all.
    """
    if _SPLIT_TABLE is not None:
        key = f"{int(frame_key):04d}" if str(frame_key).isdigit() else str(frame_key)
        sp = _SPLIT_TABLE.get(key)
        if sp is None and key not in _MISSING_SPLIT:
            _MISSING_SPLIT.add(key)
            log(f"WARNING: frame {key} is not in {_splits_path()}; excluded from every split")
        return sp
    h = int(hashlib.sha256(f"{DATASET_SEED}:{frame_key}".encode()).hexdigest(), 16) % 1000 / 1000.0
    if h < TRAIN_FRAC:
        return "train"
    if h < TRAIN_FRAC + VAL_FRAC:
        return "val"
    return "test"


_UNRESOLVED = set()
_AMBIGUOUS = set()


def resolve_class(raw):
    """Map a Replicator semantic label to a class id in the active taxonomy.

    Replicator emits multi-label semantics comma-joined ("jwst,sunshield_layer"), and
    different generators use different vocabularies, so an exact dict lookup silently
    yields background - which is how 38.1% of labelled spacecraft pixels (including the
    telescope mirror) were being taught to the model as empty space. Split on commas,
    apply the alias map, take the first known token, and report anything unresolvable
    rather than hiding it.
    """
    tokens = [t.strip() for t in str(raw).split(",") if t.strip()]
    if tokens and all(t in BG_LABELS for t in tokens):
        return 0
    # A token that names a class in the active taxonomy wins over its alias, so the
    # same map serves both TAXONOMY modes (aliases coarsen contract names into native
    # ones, which would be wrong when the contract table is the active one).
    names = []
    for t in tokens:
        name = t if t in NAME2ID else ALIASES.get(t, t)
        if name in NAME2ID and NAME2ID[name] != 0:
            names.append(name)
    hits = list(dict.fromkeys(names))
    # Resolution must not depend on the order the generator happens to emit tokens in:
    # v0.1 writes "satellite,solar_array" where the August run wrote the reverse, for the
    # same pixels. Drop parent/whole-vehicle labels when a specific component is present,
    # then break any remaining tie on taxonomy id, which is stable and published.
    specific = [h for h in hits if h not in GENERIC_CLASSES]
    if specific:
        hits = specific
    hits = sorted(hits, key=lambda h: NAME2ID[h])
    if len(hits) > 1 and raw not in _AMBIGUOUS:
        _AMBIGUOUS.add(raw)
        log(f"WARNING: label {raw!r} matches multiple classes {hits}; using {hits[0]!r}")
    if not hits:
        # A parent token beside an explicit background token ("jwst,background") is
        # genuinely background - warning on it would drown the real signal.
        if any(t in BG_LABELS for t in tokens):
            return 0
        if raw not in _UNRESOLVED:
            _UNRESOLVED.add(raw)
            log(f"WARNING: label {raw!r} is not in the {TAXONOMY} taxonomy or alias map "
                f"-> background (fix interface/class_alias_map.json, do not ignore this)")
        return 0
    return NAME2ID[hits[0]]


def _label_entries(labels_json):
    """Labels sidecars come in two shapes: BasicWriter is flat {color: {class}}, the
    factory wraps it as {"colorized": true, "classes": {color: {class}}}."""
    d = json.load(open(labels_json))
    if isinstance(d, dict) and isinstance(d.get("classes"), dict):
        d = d["classes"]
    return d


@functools.lru_cache(maxsize=None)
def color_map(labels_json):
    """Map RGB tuple -> class id from a labels sidecar of either shape.

    Cached: __getitem__ is called once per sample per epoch and the sidecar is static,
    so without this the JSON is re-parsed thousands of times and every unresolved-label
    warning is re-emitted. Caches per process, so DataLoader workers each warn once.
    """
    out = {}
    for color_str, info in _label_entries(labels_json).items():
        raw = info.get("class", "background") if isinstance(info, dict) else str(info)
        nums = tuple(int(x) for x in color_str.strip("()[]").replace(" ", "").split(",")[:4])
        out[nums[:3]] = resolve_class(raw)
    return out


def index_episodes():
    """Index the episode layout: episode_NNNNN/episode_metadata.json + rgb_*.png."""
    items = []
    for ep_meta in sorted(glob.glob(os.path.join(DATASET, "episode_*", "episode_metadata.json"))):
        ep_dir = os.path.dirname(ep_meta)
        dir_name = os.path.basename(ep_dir)
        try:
            meta = json.load(open(ep_meta))
        except (json.JSONDecodeError, OSError) as e:
            log(f"WARNING: skipping {ep_dir}: episode_metadata.json unreadable ({e})")
            continue
        ep_id = meta.get("episode_id")
        if not isinstance(ep_id, int) or ep_id < 0:
            log(f"WARNING: skipping {ep_dir}: missing or invalid episode_id ({ep_id!r})")
            continue
        expected_dir = f"episode_{ep_id:05d}"
        if dir_name != expected_dir:
            log(f"WARNING: skipping {ep_dir}: episode_id {ep_id} doesn't match directory name "
                f"(expected {expected_dir}) - likely a stale/mismatched run, not trusting it")
            continue
        sp = split_of(ep_id)
        for rgb in sorted(glob.glob(os.path.join(ep_dir, "rgb_*.png"))):
            fr = rgb.split("rgb_")[-1].split(".")[0]
            seg = os.path.join(ep_dir, f"semantic_segmentation_{fr}.png")
            lab = os.path.join(ep_dir, f"semantic_segmentation_labels_{fr}.json")
            if os.path.exists(seg) and os.path.exists(lab):
                items.append((rgb, seg, lab, sp))
            else:
                log(f"WARNING: {ep_dir}: rgb frame {fr} has no matching seg/labels sidecar, skipping")
    return items


def _team():
    for g in map(grp.getgrgid, os.getgroups()):
        if g.gr_name.startswith("jwst-"):
            return g.gr_name.removeprefix("jwst-")
    return "unknown"


def dataset_fingerprint(items):
    """Deterministic id for exactly the frames this run consumed.

    Hashes (basename, size) of every file used, so a regenerated or partially
    LFS-fetched dataset produces a different fingerprint. Cheap, and enough to tell
    two runs apart in MLflow without hashing 104 MB of PNGs.
    """
    h = hashlib.sha256()
    for rgb, seg, lab, _ in items:
        for f in (rgb, seg, lab):
            h.update(f"{os.path.basename(f)}:{os.path.getsize(f)}|".encode())
    return h.hexdigest()[:16]


class Tracker:
    """MLflow wrapper that never takes down a GPU run.

    MLflow on this box uses its own basic-auth user store, so credentials come from the
    environment or from ~/.mlflow_auth (KEY=VALUE lines, chmod 600). If tracking is off
    or unreachable we log a warning and keep training - losing a run to a logging outage
    is worse than an untracked run.
    """

    def __init__(self):
        self.run = self.mlflow = None
        if not MLFLOW_ENABLED:
            log("MLflow disabled (MLFLOW_ENABLED=0)")
            return
        self._load_auth()
        try:
            import mlflow
            mlflow.set_tracking_uri(MLFLOW_URI)
            mlflow.set_experiment(f"{_team()}/{MLFLOW_TASK}")
            self.mlflow = mlflow
        except Exception as e:
            log(f"WARNING: MLflow unavailable ({type(e).__name__}: {e}); continuing untracked")

    @staticmethod
    def _load_auth(path=os.path.expanduser("~/.mlflow_auth")):
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", os.environ.get("USER", ""))
        if os.environ.get("MLFLOW_TRACKING_PASSWORD") or not os.path.exists(path):
            return
        # Parsed here, never shell-sourced: `. ~/.mlflow_auth` corrupts any password
        # containing a space, $, #, quote or backslash. The value is taken verbatim
        # apart from the trailing newline - stripping it would break a password with
        # meaningful leading or trailing whitespace.
        for raw in open(path):
            line = raw.rstrip("\n")
            if not line or line.lstrip().startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v)

    def start(self, name, params):
        if not self.mlflow:
            return
        try:
            self.run = self.mlflow.start_run(run_name=name)
            self.mlflow.log_params(params)
            log(f"MLflow run {self.run.info.run_id} in {_team()}/{MLFLOW_TASK}")
        except Exception as e:
            log(f"WARNING: MLflow start_run failed ({e}); continuing untracked")
            self.mlflow = None

    def metric(self, key, value, step=None):
        if self.mlflow:
            try:
                self.mlflow.log_metric(key, value, step=step)
            except Exception:
                pass

    def metrics(self, d):
        for k, v in d.items():
            self.metric(k, v)

    def artifact(self, path):
        if self.mlflow and os.path.exists(path):
            try:
                self.mlflow.log_artifact(path)
            except Exception:
                pass

    def end(self):
        if self.mlflow and self.run:
            try:
                self.mlflow.end_run()
            except Exception:
                pass


def _lfs_pointer(path):
    """Unfetched Git LFS pointers are ~130 bytes of text and will not open as images."""
    return os.path.getsize(path) < 1024


def index_factory(renderer=None):
    """Index the flat synthetic-data-factory layout (no episode directories).

    Files are rgb_rt_NNNN.png / rgb_pt_NNNN.png + semantic_segmentation_NNNN.png +
    segmentation_classes_NNNN.json. rgb_rt (RealTimePathTracing) and rgb_pt (PathTracing)
    are a counterfactual pair - same geometry, same camera, different renderer - so only
    one is used for training. Feeding both as independent samples is leakage and inflates
    mIoU; the held-out renderer is for the fidelity comparison. Split key is the frame id.

    `renderer` overrides the RENDERER knob so one process can index both arms - the
    paired evaluation needs the same frames under each renderer, with identical splits.
    """
    renderer = renderer or RENDERER
    root = DATASET
    if os.path.isdir(os.path.join(root, "dataset")):
        root = os.path.join(root, "dataset")
    items, pointers = [], 0
    for rgb in sorted(glob.glob(os.path.join(root, f"rgb_{renderer}_*.png"))):
        fr = os.path.basename(rgb).rsplit("_", 1)[-1].split(".")[0]
        seg = os.path.join(root, f"semantic_segmentation_{fr}.png")
        lab = os.path.join(root, f"segmentation_classes_{fr}.json")
        if _B3_PATHS is not None and os.path.realpath(rgb) not in _B3_PATHS:
            raise ValueError(f'Unregistered image in B3 dataset: {rgb}')
        if not (os.path.exists(seg) and os.path.exists(lab)):
            log(f"WARNING: frame {fr} has no matching seg/labels sidecar, skipping")
            continue
        if _lfs_pointer(rgb) or _lfs_pointer(seg):
            pointers += 1
            continue
        if _B3_PATHS is not None:
            full_path = os.path.realpath(rgb)
            if full_path not in _B3_PATHS:
                raise ValueError(f'Unregistered image in B3 dataset: {full_path}')
            sp = {'train': 'train', 'validation': 'val'}[_B3_PATHS[full_path]]
        else:
            sp = split_of(fr)
        if sp is None:
            continue
        items.append((rgb, seg, lab, sp))
    if pointers:
        log(f"ERROR: {pointers} frames are unfetched Git LFS pointers - run "
            f"'git lfs pull -I <dataset path>' before training")
    return items


def detect_layout():
    if DATASET_LAYOUT != "auto":
        return DATASET_LAYOUT
    if glob.glob(os.path.join(DATASET, "episode_*", "episode_metadata.json")):
        return "episodes"
    for root in (DATASET, os.path.join(DATASET, "dataset")):
        if glob.glob(os.path.join(root, "rgb_rt_*.png")) or glob.glob(os.path.join(root, "rgb_pt_*.png")):
            return "factory"
    return "episodes"


ROMAN_MAP_PATH = os.path.join(HERE, "..", "..", "interface", "roman_jwst_common_classes_v1.json")
ROMAN_ROLE = knob("ROMAN_ROLE", "")   # "quarantine" is the only value that lets Roman frames be indexed, and then only as held-out test frames
ROMAN_QUARANTINE = False


def _frame_provenance(rgb):
    """Scene provenance of one frame from its frame_NNNN.json sidecar: (scene_version, source_scene), or None."""
    fr = os.path.basename(rgb).rsplit("_", 1)[-1].split(".")[0]
    path = os.path.join(os.path.dirname(rgb), f"frame_{fr}.json")
    if not os.path.exists(path):
        return None
    dc = json.load(open(path)).get("dataset_contract", {})
    return str(dc.get("scene_version", "")), str(dc.get("source_scene", ""))


def _roman_guard(items):
    """G2-25: zero Roman images in JWST training or checkpoint selection, enforced where frames enter.

    Identity is decided per frame, provenance first: the factory writes dataset_contract.scene_version
    and source_scene into every frame_NNNN.json, and a value naming a Roman scene marks the frame
    Roman whatever its labels say. Label names are the safeguard for frames without provenance: a
    sidecar carrying a class name that occurs only in the Roman contract (listed in
    interface/roman_jwst_common_classes_v1.json) marks the frame Roman too. A dataset with Roman
    frames is refused outright unless ROMAN_ROLE=quarantine; under that role every frame must be
    Roman (a JWST dataset with Roman frames mixed in is contamination and is refused regardless) and
    all of them come back as 'test', so nothing downstream can fit or select on them and main()
    refuses to train. The scan costs one or two JSON reads per frame, which audit_labels() repeats.
    """
    global ROMAN_QUARANTINE
    if not items or not os.path.exists(ROMAN_MAP_PATH):
        return items
    doc = json.load(open(ROMAN_MAP_PATH))
    roman_only = set(doc["roman_only_label_names"])
    scene_markers = tuple(m.lower() for m in doc.get("roman_scene_markers", ["roman"]))
    roman, reasons = [], set()
    for rgb, _, lab, _ in items:
        prov = _frame_provenance(rgb)
        by_prov = prov is not None and any(m in v.lower() for v in prov for m in scene_markers)
        hits = set()
        for info in _label_entries(lab).values():
            raw = info.get("class", "") if isinstance(info, dict) else str(info)
            hits.update(t.strip() for t in str(raw).split(",") if t.strip() in roman_only)
        if by_prov:
            reasons.add(f"provenance {prov[0] or prov[1]}")
        if hits:
            reasons.update(f"label {h}" for h in sorted(hits))
        roman.append(by_prov or bool(hits))
    n_roman = sum(roman)
    if not n_roman:
        return items
    why = sorted(reasons)[:6]
    if ROMAN_ROLE != "quarantine":
        raise SystemExit(f"{n_roman} of {len(items)} frames under {DATASET} are Roman ({why}): Roman frames are scoring-only (G2-25). "
                         f"Set ROMAN_ROLE=quarantine to index a Roman dataset for transfer scoring; they are never train or val.")
    if n_roman != len(items):
        raise SystemExit(f"ROMAN QUARANTINE refused: {n_roman} of {len(items)} frames under {DATASET} are Roman ({why}) and the rest are not; "
                         f"a mixed dataset is contamination, not a Roman capture.")
    ROMAN_QUARANTINE = True
    log(f"ROMAN QUARANTINE: all {len(items)} frames are Roman ({why}); every frame is held out as test and training is refused")
    return [(r, sg, lb, "test") for r, sg, lb, _ in items]


def index_dataset(payload_checks=True):
    """Return list of (rgb_path, seg_path, labels_path, split) for the detected layout."""
    layout = detect_layout()
    extra = f", renderer={RENDERER}" if layout == "factory" else ""
    log(f"layout={layout} taxonomy={TAXONOMY} classes={NUM_CLASSES}{extra} splits={SPLIT_KEY}")
    if layout == "episodes":
        if _B3_PATHS is not None:
            raise ValueError('B3 manifest requires the verified Factory layout')
        return _roman_guard(index_episodes()) if payload_checks else index_episodes()
    if layout == "factory":
        return _roman_guard(index_factory()) if payload_checks else index_factory()
    raise SystemExit(f"DATASET_LAYOUT must be auto|episodes|factory, got {layout!r}")


def audit_labels(items):
    """Resolve every sidecar once, in the parent process, before training starts.

    Two reasons. It surfaces unresolved/ambiguous labels once, up front, as a single
    audit rather than scattered through the training log. And because DataLoader forks,
    the workers inherit this warm lru_cache instead of re-parsing and re-warning on
    every epoch's fresh worker pool.
    """
    ids = set()
    for _, _, lab, _ in items:
        ids.update(color_map(lab).values())
    id2name = {v: k for k, v in NAME2ID.items()}
    present = sorted(id2name[i] for i in ids if i in id2name)
    log(f"label audit: {len(present)} classes present: {', '.join(present)}")
    if _UNRESOLVED:
        log(f"label audit: {len(_UNRESOLVED)} unresolved -> background: {sorted(_UNRESOLVED)}")
    if _AMBIGUOUS:
        log(f"label audit: {len(_AMBIGUOUS)} ambiguous (first token used): {sorted(_AMBIGUOUS)}")

    # A vocabulary mismatch is the one dataset error that looks like a result. Unmatched
    # names become background, the model learns background, and pixel accuracy stays high
    # while mIoU over the real classes goes to nothing - which reads as "the model did not
    # learn" rather than "the labels were discarded". Stop here instead, because the run
    # costs GPU hours and the output would be quoted.
    #
    # The test is on distinct names, not pixels: counting pixels means decoding every mask
    # before training, and a majority of the vocabulary failing to resolve is already
    # decisive. A dataset legitimately missing a few classes is unaffected.
    if not present:
        raise SystemExit(
            f"label audit: no sidecar name resolved to a class under TAXONOMY={TAXONOMY}. "
            f"Every labelled pixel would train as background. Unresolved names: "
            f"{sorted(_UNRESOLVED)[:10]}")
    if len(_UNRESOLVED) > len(present) and not ALLOW_UNRESOLVED_MAJORITY:
        raise SystemExit(
            f"label audit: {len(_UNRESOLVED)} of {len(_UNRESOLVED) + len(present)} label "
            f"names do not resolve under TAXONOMY={TAXONOMY}, so most of the dataset would "
            f"train as background. The Group 1 scene emits semantic_labels_v1 names "
            f"natively and needs TAXONOMY=contract; the stub scene needs TAXONOMY=native. "
            f"Set ALLOW_UNRESOLVED_MAJORITY=1 to proceed anyway. "
            f"Unresolved: {sorted(_UNRESOLVED)[:10]}")
    return present



def colors_to_ids(seg, cmap, img=None):
    """Map an HxWx3 semantic image to an HxW class-id target.

    One pass over a packed int32 view rather than one full-array comparison per class.
    RGB channels are 8-bit, so (r<<16)|(g<<8)|b is a lossless key and collisions are
    impossible.
    """
    packed = ((seg[:, :, 0].astype(np.int32) << 16)
              | (seg[:, :, 1].astype(np.int32) << 8)
              | seg[:, :, 2].astype(np.int32))
    target = np.zeros(packed.shape, dtype=np.int64)
    for color, cid in cmap.items():
        key = (int(color[0]) << 16) | (int(color[1]) << 8) | int(color[2])
        target[packed == key] = cid
    return target


class SegDS(torch.utils.data.Dataset):
    """RGB at the model input size; the target at that size, or at native size when scoring.

    native=True keeps the label map at the frame's own resolution, so evaluate() scores
    upsampled predictions against untouched labels instead of labels resized for the model.
    """
    def __init__(self, items, native=False, augment=False):
        self.items = items
        self.native = native
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rgb_p, seg_p, lab_p, _ = self.items[i]
        rgb = Image.open(rgb_p).convert("RGB")
        if rgb.size != (IMG_W, IMG_H):
            rgb = rgb.resize((IMG_W, IMG_H))
        rgb = np.asarray(rgb).astype(np.float32) / 255.0
        seg = Image.open(seg_p).convert("RGB")
        if not self.native and seg.size != (IMG_W, IMG_H):
            seg = seg.resize((IMG_W, IMG_H), Image.NEAREST)
        seg = np.asarray(seg)
        target = colors_to_ids(seg, color_map(lab_p))
        if self.augment:
            rgb, target = flip_crop(rgb, target, torch.randint(0, 2**31 - 1, (1,)).item())
        return torch.from_numpy(rgb).permute(2, 0, 1), torch.from_numpy(target)


def flip_crop(rgb, target, seed):
    """AUG=flipcrop: horizontal flip with p 0.5, then a random crop of 50-100% of the area (aspect kept) resized back
    to the input size, bilinear for RGB and nearest for labels. Draws from the torch worker RNG so loader workers
    differ and the run stays reproducible under SEED. Breaks the frame-position prior behind the sunshield
    "framing" verdict without touching the scene content."""
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        rgb, target = rgb[:, ::-1], target[:, ::-1]
    h, w = target.shape
    frac = float(np.sqrt(rng.uniform(0.5, 1.0)))
    ch, cw = max(1, int(round(h * frac))), max(1, int(round(w * frac)))
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    rgb_c = Image.fromarray((np.ascontiguousarray(rgb[y0:y0 + ch, x0:x0 + cw]) * 255.0).round().astype(np.uint8)).resize((w, h), Image.BILINEAR)
    tgt_c = Image.fromarray(np.ascontiguousarray(target[y0:y0 + ch, x0:x0 + cw]).astype(np.uint8)).resize((w, h), Image.NEAREST)
    return np.asarray(rgb_c).astype(np.float32) / 255.0, np.asarray(tgt_c).astype(target.dtype)


def class_weights(train_items, nc, n_frames):
    """CLASS_WEIGHTS=median_freq: pixel frequency per class over the first n_frames train frames (every 4th pixel at
    native label resolution), weight = median(freq) / freq for classes present, clipped to [0.1, 10]; absent classes 1.
    Tests whether the classes the probes call "absent" are unlearned for lack of gradient."""
    counts = np.zeros(nc, dtype=np.int64)
    for rgb_p, seg_p, lab_p, _ in train_items[:n_frames]:
        seg = np.asarray(Image.open(seg_p).convert("RGB"))[::4, ::4]
        t = colors_to_ids(seg, color_map(lab_p))
        counts += np.bincount(t[t < nc].ravel(), minlength=nc)
    freq = counts / max(1, counts.sum())
    present = freq > 0
    w = np.ones(nc, dtype=np.float32)
    w[present] = np.clip(np.median(freq[present]) / freq[present], 0.1, 10.0)
    return w, counts


def frame_knobs(rgb_path):
    """Flatten the generator settings of one frame from its sibling frame_NNNN.json.

    This is what turns per-frame scores into slices: mIoU grouped by sun angle, standoff
    distance, light intensity or material draw is a groupby on these columns, not a new
    experiment. Returns {} for datasets without the sidecar (the August episode runs).
    """
    fr = os.path.basename(rgb_path).rsplit("_", 1)[-1].split(".")[0]
    path = os.path.join(os.path.dirname(rgb_path), f"frame_{fr}.json")
    if not os.path.exists(path):
        return {}
    d = json.load(open(path))
    out = {}
    cam = next(iter(d.get("cameras", {}).values()), {})
    for k in ("distance", "distance_scale", "azimuth_deg", "elevation_deg"):
        if k in cam:
            out[f"cam_{k}"] = cam[k]
    lights = d.get("lights", {})
    key = next((l for l in lights.values() if isinstance(l, dict) and "randomization" in l), None)
    if key:
        out["light_intensity"] = key.get("intensity")
        out["light_color_temperature"] = key.get("color_temperature")
        out["light_intensity_scale"] = key["randomization"].get("intensity_scale")
    out["n_lights"] = len(lights)
    mats = d.get("materials", {})
    out["material_seed"] = mats.get("seed")
    out["active_material_count"] = mats.get("active_material_count")
    exp = d.get("experiment", {})
    out["experiment_seed"] = exp.get("seed")
    out["renderer_mode"] = exp.get("renderer_mode")
    return out


class NullNet(nn.Module):
    """Predict one class everywhere. If a trained model does not clearly beat this, or a
    class absent from the test split scores non-zero recall, the harness is broken."""

    def __init__(self, nc, cls):
        super().__init__()
        self.nc, self.cls = nc, int(cls)

    def forward(self, x):
        logits = torch.zeros(x.shape[0], self.nc, *x.shape[-2:], device=x.device)
        logits[:, self.cls] = 1.0
        return logits


def majority_class(items, n=32):
    """Most frequent class over a sample of training targets (cheap, logged, reproducible)."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    ds = SegDS(items[:n])
    for i in range(len(ds)):
        counts += np.bincount(ds[i][1].numpy().ravel(), minlength=NUM_CLASSES)
    cls = int(counts.argmax())
    log(f"null predictor: majority class over {len(ds)} train frames is "
        f"{ {v: k for k, v in NAME2ID.items()}[cls]!r} ({counts[cls] / counts.sum():.1%} of pixels)")
    return cls


def dump_frames(net, items, dev, outdir):
    """Write per-frame diagnostics for every held-out frame.

    Feeds the G2-06 error analysis. Kept separate from evaluate() so the reported metric
    path is untouched: this is a diagnostic pass at batch size 1 in dataset order, so each
    record can be attributed to a named frame. Writes the predicted class-id mask (not a
    colourised preview) so downstream figures can recolour without re-inferring.
    """
    os.makedirs(outdir, exist_ok=True)
    id2name = {v: k for k, v in NAME2ID.items()}
    net.eval()
    recs = []
    loader = torch.utils.data.DataLoader(SegDS(items), batch_size=1, shuffle=False, num_workers=0)
    with torch.no_grad():
        for (rgb_p, _, _, split), (x, y) in zip(items, loader):
            pred = net(x.to(dev)).argmax(1).cpu().numpy()[0]
            tgt = y.numpy()[0]
            conf = M.Confusion(NUM_CLASSES).update(pred, tgt)
            summary = M.summarize(conf, id2name, CORE_CLASSES)
            stem = os.path.splitext(os.path.basename(rgb_p))[0]
            Image.fromarray(pred.astype(np.uint8)).save(os.path.join(outdir, f"pred_{stem}.png"))
            recs.append({"frame": os.path.basename(rgb_p), "rgb_path": rgb_p, "split": split,
                         "seed": SEED, "dataset_seed": DATASET_SEED, "knobs": frame_knobs(rgb_p),
                         "mIoU_core": summary["mIoU_core"], "mIoU_all": summary["mIoU_all"],
                         "background_IoU": summary["background_IoU"],
                         "pixel_accuracy": summary["pixel_accuracy"],
                         "per_class": summary["per_class"],
                         "core_classes_missing": summary["core_classes_missing"],
                         "confusion": conf.m})
    json.dump({"dataset_seed": DATASET_SEED, "seed": SEED, "renderer": RENDERER,
               "taxonomy": TAXONOMY, "class_ids": {k: v for k, v in NAME2ID.items()},
               "frames": recs},
              open(os.path.join(outdir, "frame_diagnostics.json"), "w"), indent=2)
    _write_per_frame_parquet(recs, os.path.join(outdir, "per_frame.parquet"))
    log(f"dumped diagnostics for {len(recs)} held-out frames to {outdir}")
    return recs


def _write_per_frame_parquet(recs, path):
    """One flat row per frame: scores, per-class IoU columns, and the generator knobs."""
    import pandas as pd
    rows = []
    for r in recs:
        row = {"frame": r["frame"], "frame_id": r["frame"].rsplit("_", 1)[-1].split(".")[0],
               "split": r["split"], "model": MODEL, "seed": r["seed"], "split_source": SPLIT_KEY,
               "renderer": RENDERER, "img": IMG_TAG, "mIoU_core": r["mIoU_core"], "mIoU_all": r["mIoU_all"],
               "background_IoU": r["background_IoU"], "pixel_accuracy": r["pixel_accuracy"]}
        row.update({f"IoU_{k}": v["IoU"] for k, v in r["per_class"].items()})
        row.update(r["knobs"])
        rows.append(row)
    pd.DataFrame(rows).to_parquet(path, index=False)


def conv(i, o):
    def norm():
        if UNET_NORM == "batch":
            return nn.BatchNorm2d(o)
        if o % GN_GROUPS:
            raise SystemExit(f"GN_GROUPS={GN_GROUPS} does not divide channels={o}")
        return nn.GroupNorm(GN_GROUPS, o)
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), norm(), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), norm(), nn.ReLU(inplace=True))


def accumulation_denominator(batch_index, n_batches, accum_steps):
    """1-based batch index; average batch-mean losses within the actual window.

    For BATCH=1 this is also the example mean. BATCH>1 retains the reference
    equal-microbatch weighting (the last short minibatch is not reweighted).
    """
    start = ((batch_index - 1) // accum_steps) * accum_steps
    return min(accum_steps, n_batches - start)


class ModelEMA:
    """Detached eval copy updated only after successful optimizer steps.

    Same fixed decay for floating parameters AND floating buffers (BN running
    means/variances). Integer buffers, including BN num_batches_tracked, copy
    the current raw value. No BN recalibration, warmup or raw-model mutation.
    """
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        raw = model.state_dict()
        for key, value in self.model.state_dict().items():
            current = raw[key].detach()
            if value.is_floating_point():
                value.mul_(self.decay).add_(current, alpha=1 - self.decay)
            else:
                value.copy_(current)
        self.updates += 1


def select_campaign_items(items):
    """Choose exact IDs before any label/provenance audit; tests stay unopened."""
    available = {sp: [x for x in items if x[3] == sp] for sp in ("train", "val", "test")}
    if SCREEN_MANIFEST:
        manifest = json.load(open(SCREEN_MANIFEST))
        if not {"train", "val"}.issubset(manifest) or "test" in manifest:
            raise SystemExit("SCREEN_MANIFEST requires train and val arrays; test selection is forbidden")
        if set(map(str, manifest["train"])) & set(map(str, manifest["val"])):
            raise SystemExit("Train and validation screen IDs overlap")
        for split in ("train", "val"):
            ids = [str(x).zfill(4) for x in manifest[split]]
            if not ids or len(ids) != len(set(ids)):
                raise SystemExit(f"Empty or duplicate {split} screen IDs")
            table = {os.path.basename(x[0]).rsplit("_", 1)[-1].split(".")[0]: x for x in available[split]}
            missing = sorted(set(ids) - set(table))
            if missing:
                raise SystemExit(f"Screen IDs absent from published {split}: {missing[:10]}")
            available[split] = [table[key] for key in ids]
    if FINAL_EVAL_SPLIT != "test":
        available["test"] = []
    return available["train"], available["val"], available["test"]


def validation_record(score, summary, frame_confusions):
    conf = M.Confusion(NUM_CLASSES)
    for frame in frame_confusions:
        conf.merge(frame)
    return {"mIoU_core_selection": score, **summary, "confusion": conf.m,
            "confusion_axes": "rows=truth,cols=prediction", "frames": len(frame_confusions)}


class UNet(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.d1 = conv(3, 32); self.d2 = conv(32, 64); self.d3 = conv(64, 128)
        self.b = conv(128, 256)
        self.u3 = nn.ConvTranspose2d(256, 128, 2, 2); self.c3 = conv(256, 128)
        self.u2 = nn.ConvTranspose2d(128, 64, 2, 2); self.c2 = conv(128, 64)
        self.u1 = nn.ConvTranspose2d(64, 32, 2, 2); self.c1 = conv(64, 32)
        self.out = nn.Conv2d(32, nc, 1)
        self.p = nn.MaxPool2d(2)

    def forward(self, x):
        d1 = self.d1(x); d2 = self.d2(self.p(d1)); d3 = self.d3(self.p(d2))
        b = self.b(self.p(d3))
        x = self.c3(torch.cat([self.u3(b), d3], 1))
        x = self.c2(torch.cat([self.u2(x), d2], 1))
        x = self.c1(torch.cat([self.u1(x), d1], 1))
        return self.out(x)


class DeepLabR50(nn.Module):
    """torchvision DeepLabV3-ResNet50 as an architecture control for the UNet.

    The backbone starts from the shared ImageNet ResNet-50 state dict published for the G1-18 regression
    suite, checked against its recorded SHA-256 before use (no download, no private cache); the ASPP head
    and classifier start from scratch. Output stride 8, logits upsampled to the input size inside
    torchvision, so evaluate() scores it exactly like the UNet. A pretrained encoder tests whether the
    v1.1 shortcut (brightness and position) is a property of the data or of the small UNet.
    """
    def __init__(self, nc, weights=None, sha256=None):
        super().__init__()
        from torchvision.models.segmentation import deeplabv3_resnet50
        self.m = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=nc, aux_loss=False)
        # The ASPP image-pooling branch batch-normalises a 1x1 map, which PyTorch refuses at batch 1 in train
        # mode; GroupNorm there is batch-size independent and leaves the rest of the network as published.
        pool = self.m.classifier[0].convs[-1]
        pool[2] = nn.GroupNorm(32, pool[1].out_channels)
        weights = BACKBONE_WEIGHTS if weights is None else weights
        sha256 = BACKBONE_SHA256 if sha256 is None else sha256
        if weights and str(weights).lower() not in RANDOM_INIT:
            digest = hashlib.sha256(open(weights, "rb").read()).hexdigest()
            if digest != sha256:
                raise SystemExit(f"backbone weights {weights} sha256 {digest} != pinned {sha256}")
            state = torch.load(weights, map_location="cpu")
            state = {k: v for k, v in state.items() if not k.startswith("fc.")}
            missing, unexpected = self.m.backbone.load_state_dict(state, strict=False)
            if unexpected or [k for k in missing if not k.startswith("fc.")]:
                raise SystemExit(f"backbone state dict mismatch: missing {missing[:3]} unexpected {unexpected[:3]}")
            self.backbone_sha256 = digest
        else:
            self.backbone_sha256 = None

    def forward(self, x):
        return self.m(x)["out"]


def backbone_label():
    """"random_init" or the pinned weights path, for fingerprints and metrics."""
    return "random_init" if str(BACKBONE_WEIGHTS).lower() in RANDOM_INIT else BACKBONE_WEIGHTS


def build_model(nc):
    """The trainable network the MODEL knob names."""
    return UNet(nc) if MODEL == "unet" else DeepLabR50(nc)


def iou(pred, tgt, nc):
    ious = []
    for c in range(nc):
        p = pred == c; t = tgt == c
        inter = (p & t).sum().item(); union = (p | t).sum().item()
        if union > 0:
            ious.append(inter / union)
    return ious




# --- device throughput configuration ----------------------------------------
# The allocation is two MIG slices, about 5.7 GB. The goal is to keep that slice busy, not
# to take more of the card: the VRAM budget enforcement below exists precisely so one job
# cannot starve the teammates sharing the instance.

def amp_dtype():
    """Resolve the AMP knob to a torch dtype, or None for full fp32."""
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(AMP)


def configure_device(dev):
    """Apply the device-level throughput settings and record what was applied."""
    if dev != "cuda":
        return
    if TF32:
        # TF32 keeps fp32's exponent range with a shorter mantissa. It changes numerics,
        # so it is opt-in and travels in the run fingerprint.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if CUDNN_BENCHMARK:
        # Safe here only because every batch is the same shape. With ragged shapes this
        # re-tunes constantly and costs more than it saves.
        torch.backends.cudnn.benchmark = True
    log(f"device config: amp={AMP} channels_last={CHANNELS_LAST} tf32={TF32} "
        f"cudnn_benchmark={CUDNN_BENCHMARK}")


# --- checkpoint / resume ----------------------------------------------------
# G2-22 and X-09 both require that an expensive run survive interruption. Saving
# net.state_dict() alone is not enough: without the optimizer, the epoch counter and
# the RNG streams, a "resumed" run is a different experiment wearing the same name.

_STOP = {"requested": False, "signal": None}


def _request_stop(signum, frame):
    """Slurm sends SIGTERM before it expires a job. Record it and let the epoch finish
    its checkpoint rather than dying mid-write."""
    _STOP["requested"] = True
    _STOP["signal"] = signum


def class_table_digest():
    """Digest of the active class table. A label vocabulary that changes underneath a
    resume must invalidate the checkpoint: v0 and v1 reuse ten ids for different
    components, so a silent swap produces confidently wrong per-class results."""
    src = ALIAS_PATH if TAXONOMY == "native" else CONTRACT_PATH
    try:
        payload = open(src, "rb").read()
    except OSError:
        payload = json.dumps(NAME2ID, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


def run_fingerprint(items):
    """Identify the exact experiment a checkpoint belongs to, so a resume cannot silently
    cross datasets, split tables, class tables, image sizes or hyperparameters."""
    parts = [DATASET, SPLIT_KEY, M.split_fingerprint(items, SPLIT_KEY), TAXONOMY, RENDERER,
             str(IMG_TAG), str(NUM_CLASSES), str(SEED), str(BATCH), str(LR), MODEL,
             AMP, str(CHANNELS_LAST), str(TF32), class_table_digest(),
             LR_SCHEDULE, str(WARMUP_EPOCHS), str(ACCUM_STEPS), CLASS_WEIGHTS, AUG, backbone_label(),
             str(EPOCHS), str(TRAIN_FRACTION), str(CLASS_WEIGHT_FRAMES), str(DATASET_SEED),
             str(TRAIN_FRAC), str(VAL_FRAC), str(EMA_DECAY), UNET_NORM, str(GN_GROUPS),
             SELECT_WEIGHTS, RUN_STAGE, FINAL_EVAL_SPLIT,
             hashlib.sha256(open(SCREEN_MANIFEST, "rb").read()).hexdigest() if SCREEN_MANIFEST else "full",
             hashlib.sha256(open(__file__, "rb").read()).hexdigest(), dataset_fingerprint(items)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def save_checkpoint(path, net, opt, epoch, best, fp, history, ema=None, scaler=None):
    """Write atomically: a checkpoint interrupted mid-write must not be left half-readable."""
    blob = {
        "epoch": epoch, "best_val_mIoU": best, "run_fingerprint": fp, "history": history,
        "model": net.state_dict(),
        "optimizer": opt.state_dict() if opt is not None else None,
        "ema": ema.model.state_dict() if ema is not None else None,
        "ema_updates": ema.updates if ema is not None else 0,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)


def _byte_cpu(t):
    """RNG states round-trip through map_location as device tensors; the setters
    require a CPU ByteTensor."""
    return t.cpu().to(torch.uint8) if hasattr(t, "cpu") else t


def load_checkpoint(path, net, opt, dev, fp, ema=None, scaler=None):
    """Restore a run. Refuses a checkpoint from a different experiment rather than
    producing a run whose first half and second half disagree."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck.get("run_fingerprint") != fp:
        raise SystemExit(
            f"{path}: checkpoint belongs to run {ck.get('run_fingerprint')}, this run is {fp}. "
            "Resuming would mix two experiments; fix the configuration or remove the checkpoint.")
    net.load_state_dict(ck["model"])
    if ema is not None:
        if ck.get("ema") is None:
            raise SystemExit("EMA resume state missing")
        ema.model.load_state_dict(ck["ema"])
        ema.updates = int(ck["ema_updates"])
    if scaler is not None and ck.get("scaler"):
        scaler.load_state_dict(ck["scaler"])
    if opt is not None and ck.get("optimizer"):
        opt.load_state_dict(ck["optimizer"])
    r = ck.get("rng") or {}
    if r.get("python"):
        random.setstate(tuple(r["python"]) if isinstance(r["python"], list) else r["python"])
    if r.get("numpy") is not None:
        np.random.set_state(r["numpy"])
    # map_location moved these onto the device; the RNG setters want CPU ByteTensors.
    if r.get("torch") is not None:
        torch.set_rng_state(_byte_cpu(r["torch"]))
    if r.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_byte_cpu(t) for t in r["cuda"]])
    return int(ck["epoch"]), float(ck["best_val_mIoU"]), list(ck.get("history", []))


def host_peak_gb():
    """Peak resident set of this process and its data-loader children."""
    me = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round((me + kids) / (1024.0 * 1024.0), 3)   # ru_maxrss is KiB on Linux


def measure_latency(net, loader, dev, limit):
    """Per-frame forward time in milliseconds: the figure G2-22 calls inference latency.
    Timed with the device synchronised, so it measures compute and not queue depth."""
    net.eval()
    per_frame = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            net(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            per_frame.extend([(time.perf_counter() - t0) * 1000.0 / x.shape[0]] * x.shape[0])
            if len(per_frame) >= limit:
                break
    if not per_frame:
        return {}
    per_frame.sort()
    idx = min(len(per_frame) - 1, int(round(0.95 * (len(per_frame) - 1))))
    return {"frames_timed": len(per_frame),
            "mean_ms": round(sum(per_frame) / len(per_frame), 2),
            "p95_ms": round(per_frame[idx], 2)}


def train_subset(train_items, fraction):
    """Nested deterministic subset of the train split for the G2-22 data-size curve.

    A frame stays when sha256(DATASET_SEED:subset:frame) < fraction, so the 1/4 set is inside the
    1/2 set which is inside the full set, and the subset never depends on SEED, worker order or
    file order. Validation and test are never reduced.
    """
    if not 0.0 < fraction <= 1.0:
        raise SystemExit(f"TRAIN_FRACTION must be in (0, 1], got {fraction}")
    if fraction >= 1.0:
        return list(train_items)
    def keep(item):
        key = os.path.basename(item[0]).rsplit(".", 1)[0].split("_")[-1]
        h = int(hashlib.sha256(f"{DATASET_SEED}:subset:{key}".encode()).hexdigest(), 16) % 10000 / 10000.0
        return h < fraction
    return [x for x in train_items if keep(x)]


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = index_dataset(payload_checks=False)
    if not items:
        log(f"ERROR: no frames found under {DATASET} - generate the dataset first")
        return 1
    if ROMAN_QUARANTINE:
        log("ERROR: ROMAN QUARANTINE - this dataset is Roman and may only be scored through the C4 transfer protocol, never trained on")
        return 1
    indexed_counts = {sp: sum(x[3] == sp for x in items) for sp in ("train", "val", "test")}
    train_full = indexed_counts["train"]
    tr, va, te = select_campaign_items(items)
    tr = train_subset(tr, TRAIN_FRACTION)
    items = _roman_guard(tr + va + te)
    if ROMAN_QUARANTINE:
        raise SystemExit("Roman quarantine frames cannot train or select a checkpoint")
    if not va:
        raise SystemExit("A nonempty independent validation split is required")
    manifest = dict(source_commit="ef756010d2ef9de8eda5308c72dae6ace8fd937d",
                    indexed_counts=indexed_counts, final_eval_split=FINAL_EVAL_SPLIT,
                    run_stage=RUN_STAGE, test_payloads_accessed=FINAL_EVAL_SPLIT == "test",
                    screen_manifest=SCREEN_MANIFEST or None,
                    train_ids=[os.path.basename(x[0]) for x in tr],
                    val_ids=[os.path.basename(x[0]) for x in va],
                    ema_decay=EMA_DECAY, ema_buffers="average_float_copy_integer",
                    unet_norm=UNET_NORM, gn_groups=GN_GROUPS, select_weights=SELECT_WEIGHTS)
    json.dump(manifest, open(os.path.join(OUT, "run_manifest.json"), "w"), indent=2)
    log(f"frames: total={len(items)} train={len(tr)}/{train_full} (TRAIN_FRACTION={TRAIN_FRACTION}) val={len(va)} test={len(te)} device={dev}")
    if not tr:
        log("ERROR: empty train split (need more episodes)")
        return 1

    shards = os.environ.get("JWST_GPU_SHARDS") or os.environ.get("SLURM_SHARDS_ON_NODE")
    audit_labels(items)
    budget = os.environ.get("JWST_GPU_MEM_BUDGET_GB")
    if not budget and shards:
        budget = f"{int(shards) * 2.9:.1f}"   # slurm_policy.md s3: ~2.9 GB per slice
    fraction = float(os.environ.get("JWST_GPU_MEM_FRACTION") or 0)
    if dev == "cuda" and fraction > 0:
        # Slices do not fence memory. Cap the allocator at the budget so an oversized
        # batch fails here, at our own job, instead of starving teammates on the instance.
        torch.cuda.set_per_process_memory_fraction(fraction)
        log(f"VRAM budget enforced: {budget} GB ({fraction:.3f} of the instance) on {shards} slices")
    configure_device(dev)
    tk = Tracker()
    tk.start(f"{MODEL}-{TAXONOMY}-{RENDERER}-seed{SEED}", {
        "model": MODEL, "dataset": DATASET, "dataset_fingerprint": dataset_fingerprint(items),
        "layout": detect_layout(), "taxonomy": TAXONOMY, "num_classes": NUM_CLASSES,
        "renderer": RENDERER, "seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": LR,
        "img_size": IMG_TAG, "frames": len(items), "train": len(tr), "val": len(va), "test": len(te),
        "dataset_seed": DATASET_SEED, "split_source": SPLIT_KEY,
        "split_fingerprint": M.split_fingerprint(items, SPLIT_KEY),
        "core_classes": ",".join(CORE_CLASSES),
        "train_frac": TRAIN_FRAC, "val_frac": VAL_FRAC, "device": dev,
        "slurm_job": os.environ.get("SLURM_JOB_ID", "none"), "gpu_shards": shards or "none",
        "gpu_budget_gb": budget or "none",
    })

    # The measured loader stall was 9-27% of epoch wall time, which is GPU idle this job
    # causes. Pinned buffers let the host-to-device copy overlap the previous step, prefetch
    # keeps workers ahead of the device, and persistent workers stop paying process startup
    # on every epoch.
    _workers = knob("WORKERS", 8, int)

    # One loader per split, built once and reused. Rebuilding inside the epoch loop with
    # persistent_workers=True leaks a worker pool per epoch; a 60-epoch run exhausted the
    # file-descriptor limit at epoch 31. Shuffling still reshuffles every epoch, because
    # that is the sampler's job and not the loader's.
    _loaders = {}
    # The train order comes from its own generator, reseeded from (SEED, epoch) at the top
    # of every epoch. Drawing it from the global RNG made a resumed run see a different
    # order: a fresh loader draws its seeds in a different sequence from a persistent one.
    _shuffle_gen = torch.Generator()

    def dl(d, shuffle, native=False):
        key = (id(d), shuffle, native)
        if key not in _loaders:
            sampler = torch.utils.data.RandomSampler(d, generator=_shuffle_gen) if shuffle else None
            kw = dict(batch_size=BATCH, sampler=sampler, num_workers=_workers,
                      drop_last=False, pin_memory=PIN_MEMORY and dev == "cuda")
            if _workers > 0:
                kw["persistent_workers"] = PERSISTENT
                kw["prefetch_factor"] = PREFETCH
            _loaders[key] = torch.utils.data.DataLoader(SegDS(d, native, augment=(shuffle and AUG == "flipcrop")), **kw)
        return _loaders[key]
    if MODEL == "null":
        net = NullNet(NUM_CLASSES, majority_class(tr)).to(dev)
        best = -1.0
        torch.save(net.state_dict(), os.path.join(OUT, "unet_best.pt"))   # keep the artifact contract
    else:
        net = build_model(NUM_CLASSES).to(dev)
        if CHANNELS_LAST and dev == "cuda":
            # NHWC lets cuDNN reach the tensor-core kernels for these convolutions.
            net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=LR) if MODEL != "null" else None
    if ACCUM_STEPS < 1:
        raise SystemExit(f"ACCUM_STEPS must be >= 1, got {ACCUM_STEPS}")
    if LR_SCHEDULE not in ("none", "cosine"):
        raise SystemExit(f"LR_SCHEDULE must be none or cosine, got {LR_SCHEDULE!r}")
    if CLASS_WEIGHTS not in ("none", "median_freq"):
        raise SystemExit(f"CLASS_WEIGHTS must be none or median_freq, got {CLASS_WEIGHTS!r}")
    if AUG not in ("none", "flipcrop"):
        raise SystemExit(f"AUG must be none or flipcrop, got {AUG!r}")
    _steps_per_epoch = max(1, math.ceil(len(tr) / BATCH / ACCUM_STEPS))
    _total_steps = _steps_per_epoch * EPOCHS
    _warmup_steps = int(round(WARMUP_EPOCHS * _steps_per_epoch))
    def lr_at(step):
        """Learning rate for optimizer step `step` (0-based) under LR_SCHEDULE; resumable from the epoch count alone."""
        if LR_SCHEDULE == "none":
            return LR
        if step < _warmup_steps:
            return LR * (step + 1) / _warmup_steps
        t = (step - _warmup_steps) / max(1, _total_steps - _warmup_steps)
        return LR * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    _ce_weight = None
    _class_weight_table = None
    if CLASS_WEIGHTS == "median_freq" and MODEL != "null":
        _w, _counts = class_weights(tr, NUM_CLASSES, CLASS_WEIGHT_FRAMES)
        _ce_weight = torch.tensor(_w, device=dev)
        _class_weight_table = {ID2NAME.get(i, str(i)): {"weight": round(float(_w[i]), 4), "pixels": int(_counts[i])} for i in range(NUM_CLASSES)}
        log("class weights (median_freq over %d train frames): %s" % (min(CLASS_WEIGHT_FRAMES, len(tr)), {k: v["weight"] for k, v in _class_weight_table.items()}))
    ema = ModelEMA(net, EMA_DECAY) if EMA_DECAY > 0 and MODEL != "null" else None
    _amp_dt = amp_dtype() if dev == "cuda" else None
    _scaler = torch.amp.GradScaler("cuda") if _amp_dt is torch.float16 else None
    best = -1.0
    start_ep, history = 0, []
    fp = run_fingerprint(items)
    ckpt_last = os.path.join(OUT, "ckpt_last.pt")
    if RESUME and os.path.exists(ckpt_last):
        start_ep, best, history = load_checkpoint(ckpt_last, net, opt, dev, fp, ema, _scaler)
        log(f"resumed from {ckpt_last}: epoch {start_ep} done, best_val_mIoU={best:.4f}")
    elif RESUME:
        log(f"RESUME=1 but {ckpt_last} does not exist; starting fresh")

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    # Completed optimizer updates, not microbatches or scheduled attempts.
    optimizer_steps = history[-1]["optimizer_steps_total"] if history else 0
    best_by_view = {view: max((h["validation"][view]["mIoU_core_selection"] for h in history
                              if view in h.get("validation", {})), default=-1.0)
                    for view in ("raw", "ema")}

    t_run = time.perf_counter()
    last_ckpt = time.perf_counter()
    examples = 0
    interrupted = False
    for ep in range(start_ep, EPOCHS if MODEL != "null" else 0):
        net.train(); tot = 0.0
        t_ep = time.perf_counter()
        last_hb = t_ep
        stall = 0.0
        seen = 0
        t_wait = time.perf_counter()
        aborted = False
        _shuffle_gen.manual_seed(SEED * 1_000_003 + ep)
        _opt_step = optimizer_steps
        _epoch_step_start = optimizer_steps
        _attempted_steps = 0
        _n_batches = math.ceil(len(tr) / BATCH)
        _bi = 0
        opt.zero_grad(set_to_none=True)
        for x, y in dl(tr, True):
            # Time blocked on the iterator: this is the data-loader stall G2-22 asks for,
            # and it is what tells us whether more workers would buy anything.
            stall += time.perf_counter() - t_wait
            # non_blocking pairs with pin_memory: the copy overlaps the previous step.
            x = x.to(dev, non_blocking=PIN_MEMORY)
            y = y.to(dev, non_blocking=PIN_MEMORY)
            if CHANNELS_LAST and dev == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            _bi += 1
            _do_step = (_bi % ACCUM_STEPS == 0) or (_bi == _n_batches)
            _denominator = accumulation_denominator(_bi, _n_batches, ACCUM_STEPS)
            if _amp_dt is None:
                loss = F.cross_entropy(net(x), y, weight=_ce_weight)
                (loss / _denominator).backward()
            else:
                with torch.autocast("cuda", dtype=_amp_dt):
                    loss = F.cross_entropy(net(x), y, weight=_ce_weight)
                if _scaler is None:
                    (loss / _denominator).backward()
                else:
                    _scaler.scale(loss / _denominator).backward()
            if _do_step:
                for g in opt.param_groups:
                    g["lr"] = lr_at(_opt_step)
                _attempted_steps += 1
                _succeeded = True
                if _scaler is None:
                    opt.step()
                else:
                    old_scale = _scaler.get_scale()
                    _scaler.step(opt); _scaler.update()
                    _succeeded = _scaler.get_scale() >= old_scale
                opt.zero_grad(set_to_none=True)
                if _succeeded:
                    _opt_step += 1
                    optimizer_steps += 1
                    if ema is not None:
                        ema.update(net)
            tot += loss.item()
            seen += x.shape[0]
            if _STOP["requested"]:
                # Slurm gives seconds, not minutes, between TERM and KILL. Leave the
                # partial epoch on the floor and resume from the last completed one:
                # redoing one epoch is cheap, and a half-epoch checkpoint would not be
                # reproducible from its own record.
                aborted = True
                break
            if HEARTBEAT_S > 0 and time.perf_counter() - last_hb >= HEARTBEAT_S:
                last_hb = time.perf_counter()
                log(f"heartbeat e={ep+1} seen={seen}/{len(tr)} examples_per_s={seen / (last_hb - t_ep):.2f}")
            t_wait = time.perf_counter()
        if aborted:
            log(f"signal {_STOP['signal']} received mid-epoch {ep+1}; discarding the partial "
                f"epoch. Resume with RESUME=1 OUT={OUT} (continues from epoch {ep+1}).")
            interrupted = True
            break
        ep_wall = time.perf_counter() - t_ep
        examples += seen
        loss_ep = tot / max(1, _n_batches)
        t_eval = time.perf_counter()
        raw_score, raw_summary, raw_frames = evaluate(net, dl(va, False, True), dev, full=True)
        validation = {"raw": validation_record(raw_score, raw_summary, raw_frames)}
        if ema is not None:
            ema_score, ema_summary, ema_frames = evaluate(ema.model, dl(va, False, True), dev, full=True)
            validation["ema"] = validation_record(ema_score, ema_summary, ema_frames)
        miou = validation[SELECT_WEIGHTS]["mIoU_core_selection"]
        eval_wall = time.perf_counter() - t_eval
        eps = seen / ep_wall if ep_wall > 0 else 0.0
        log(f"epoch {ep+1}/{EPOCHS} loss={loss_ep:.4f} val_mIoU={miou:.4f} "
            f"wall={ep_wall:.1f}s examples_per_s={eps:.2f} loader_stall={stall:.1f}s "
            f"({100.0 * stall / ep_wall if ep_wall > 0 else 0:.1f}%)")
        tk.metric("train_loss", loss_ep, step=ep + 1)
        tk.metric("val_mIoU", miou, step=ep + 1)
        tk.metric("examples_per_second", eps, step=ep + 1)
        history.append({"epoch": ep + 1, "train_loss": round(loss_ep, 6),
                        "val_mIoU": round(miou, 6), "wall_seconds": round(ep_wall, 2),
                        "examples": seen, "examples_per_second": round(eps, 3),
                        "loader_stall_seconds": round(stall, 2),
                        "eval_seconds": round(eval_wall, 2), "validation": validation,
                        "optimizer_steps_epoch": optimizer_steps - _epoch_step_start,
                        "optimizer_steps_attempted_epoch": _attempted_steps,
                        "optimizer_steps_total": optimizer_steps,
                        "ema_updates": ema.updates if ema is not None else 0,
                        "lr_last": opt.param_groups[0]["lr"], "lr_next": lr_at(_opt_step)})
        with open(os.path.join(OUT, "epoch_metrics.jsonl"), "a") as log_file:
            log_file.write(json.dumps(history[-1]) + "\n")
        for view, record in validation.items():
            if record["mIoU_core_selection"] > best_by_view[view]:
                best_by_view[view] = record["mIoU_core_selection"]
                weights = net if view == "raw" else ema.model
                torch.save(weights.state_dict(), os.path.join(OUT, f"unet_best_{view}.pt"))
        if miou > best:
            best = miou
            selected_net = net if SELECT_WEIGHTS == "raw" else ema.model
            torch.save(selected_net.state_dict(), os.path.join(OUT, "unet_best.pt"))
            json.dump(dict(epoch=ep + 1, view=SELECT_WEIGHTS, val_mIoU_core=best,
                           norm=UNET_NORM, ema_decay=EMA_DECAY, run_fingerprint=fp),
                      open(os.path.join(OUT, "selection.json"), "w"), indent=2)
        # Every completed epoch is a resume point. CKPT_MINUTES remains the alignment 4.4
        # hourly floor for runs whose epochs are longer than the interval.
        # G2-22 profiles the whole train/evaluate/checkpoint cycle, so the write is timed
        # and recorded in the history of the epoch it closes.
        t_ck = time.perf_counter()
        history[-1]["checkpoint_seconds"] = 0.0
        save_checkpoint(ckpt_last, net, opt, ep + 1, best, fp, history, ema, _scaler)
        history[-1]["checkpoint_seconds"] = round(time.perf_counter() - t_ck, 2)
        last_ckpt = time.perf_counter()
    train_wall = time.perf_counter() - t_run

    # The final evaluation and the latency pass are timed on their own: they are part of
    # every training cycle's wall clock, and the budget worksheet charges them per run.
    if interrupted:
        log("Interrupted: no final evaluation; completed epochs remain resumable")
        json.dump(dict(interrupted=True, per_epoch=history, test_evaluated=False),
                  open(os.path.join(OUT, "throughput.json"), "w"), indent=2)
        tk.end()
        return 2
    t_final = time.perf_counter()
    if MODEL != "null":
        net.load_state_dict(torch.load(os.path.join(OUT, "unet_best.pt"), map_location=dev))
    evaluation_items = te if FINAL_EVAL_SPLIT == "test" else va
    if not evaluation_items:
        raise SystemExit(f"Empty final evaluation split: {FINAL_EVAL_SPLIT}")
    test_miou, summary, frame_confs = evaluate(net, dl(evaluation_items, False, True), dev, full=True)
    final_eval_wall = time.perf_counter() - t_final
    per_class = {k: v["IoU"] for k, v in summary["per_class"].items()}
    ci = M.bootstrap_ci(frame_confs, {v: k for k, v in NAME2ID.items()}, CORE_CLASSES)
    if summary["core_classes_missing"]:
        log(f"WARNING: core classes absent from the final evaluation split: {summary['core_classes_missing']}")
    if ci:
        ci["evaluation_split"] = FINAL_EVAL_SPLIT
        if ci.get("note"):
            ci["note"] = ci["note"].replace("test frames", f"{FINAL_EVAL_SPLIT} frames")
    if ci and not ci["reliable"]:
        log(f"NOTE: {ci['note']}")
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0
    reserved_gb = torch.cuda.max_memory_reserved() / 1e9 if dev == "cuda" else 0.0
    t_lat = time.perf_counter()
    latency = measure_latency(net, dl(va, False), dev, LATENCY_FRAMES)
    latency_wall = time.perf_counter() - t_lat
    run_wall = time.perf_counter() - t_run
    ckpt_bytes = os.path.getsize(ckpt_last) if os.path.exists(ckpt_last) else 0
    ep_walls = [h["wall_seconds"] for h in history] or [0.0]
    tp = {
        "development_only": DEV_ONLY,
        "run_stage": RUN_STAGE, "final_eval_split": FINAL_EVAL_SPLIT,
        "test_evaluated": FINAL_EVAL_SPLIT == "test", "ema_decay": EMA_DECAY,
        "unet_norm": UNET_NORM, "select_weights": SELECT_WEIGHTS,
        "optimizer_steps_total": optimizer_steps,
        "amp": AMP, "channels_last": CHANNELS_LAST, "tf32": TF32,
        "prefetch_factor": PREFETCH, "persistent_workers": PERSISTENT,
        "pin_memory": PIN_MEMORY, "cudnn_benchmark": CUDNN_BENCHMARK,
        "split_source": SPLIT_KEY,
        "slurm_job": os.environ.get("SLURM_JOB_ID", "none"),
        "model": MODEL, "seed": SEED, "img": IMG_TAG, "batch": BATCH,
        "train_fraction": TRAIN_FRACTION, "train_frames": len(tr), "train_frames_full": train_full,
        "lr": LR, "lr_schedule": LR_SCHEDULE, "warmup_epochs": WARMUP_EPOCHS, "accum_steps": ACCUM_STEPS,
        "class_weights": CLASS_WEIGHTS, "class_weight_table": _class_weight_table, "aug": AUG,
        "backbone_weights": backbone_label() if MODEL == "deeplabv3_r50" else None,
        "workers": knob("WORKERS", 8, int),
        "gpu_shards": shards, "gpu_budget_gb": budget,
        "epochs_completed": len(history), "epochs_requested": EPOCHS,
        "interrupted": interrupted, "resumed": bool(RESUME and start_ep > 0),
        "resumed_from_epoch": start_ep if RESUME else 0,
        "examples_this_process": examples,
        "examples_per_second_mean": round(sum(h["examples_per_second"] for h in history) / len(history), 3) if history else 0.0,
        "epoch_wall_seconds_mean": round(sum(ep_walls) / len(ep_walls), 2),
        "loader_stall_seconds_total": round(sum(h["loader_stall_seconds"] for h in history), 2),
        "loader_stall_fraction": round(sum(h["loader_stall_seconds"] for h in history) / sum(ep_walls), 4) if sum(ep_walls) > 0 else 0.0,
        "training_wall_seconds": round(train_wall, 2),
        "final_eval_seconds": round(final_eval_wall, 2),
        "latency_measure_seconds": round(latency_wall, 2),
        "end_to_end_wall_seconds": round(run_wall, 2),  # training epochs through the latency pass
        "peak_vram_gb": round(peak_gb, 3), "peak_vram_reserved_gb": round(reserved_gb, 3),
        "peak_host_ram_gb": host_peak_gb(),
        "checkpoint_bytes": ckpt_bytes,
        "checkpoint_mb": round(ckpt_bytes / (1024.0 * 1024.0), 2),
        "inference_latency": latency,
        "per_epoch": history,
    }
    json.dump(tp, open(os.path.join(OUT, "throughput.json"), "w"), indent=2)
    log(f"throughput: {tp['examples_per_second_mean']} ex/s, stall "
        f"{100 * tp['loader_stall_fraction']:.1f}%, host RAM {tp['peak_host_ram_gb']} GB, "
        f"ckpt {tp['checkpoint_mb']} MB, latency {latency.get('mean_ms', '?')} ms/frame")
    if DEV_ONLY:
        log("DEVELOPMENT-ONLY run: final hidden evaluation is not authorized by this training entry point.")
    metrics = dict(development_only=DEV_ONLY, amp=AMP, channels_last=CHANNELS_LAST,
                   tf32=TF32, contract=os.path.basename(CONTRACT_PATH),
                   class_table_digest=class_table_digest(), model=MODEL, num_frames=len(items), splits=dict(train=len(tr), val=len(va), test=len(te)),
                   evaluation_split=FINAL_EVAL_SPLIT, evaluation_mIoU=test_miou,
                   test_mIoU=test_miou if FINAL_EVAL_SPLIT == "test" else None, per_class_IoU=per_class, epochs=EPOCHS, img=IMG_TAG,
                   seed=SEED, dataset_seed=DATASET_SEED, split_source=SPLIT_KEY, taxonomy=TAXONOMY,
                   renderer=RENDERER, mIoU_core=summary["mIoU_core"], mIoU_all=summary["mIoU_all"],
                   background_IoU=summary["background_IoU"],
                   pixel_accuracy=summary["pixel_accuracy"],
                   core_classes=summary["core_classes"],
                   core_classes_missing=summary["core_classes_missing"],
                   classes_scored=summary["classes_scored"],
                   per_class_metrics=summary["per_class"], bootstrap_ci=ci,
                   split_fingerprint=M.split_fingerprint(items, SPLIT_KEY),
                   dataset=DATASET, dataset_fingerprint=dataset_fingerprint(items),
                   best_val_mIoU=best, peak_vram_gb=round(peak_gb, 3),
                   peak_vram_reserved_gb=round(reserved_gb, 3),
                   gpu_shards=shards, gpu_budget_gb=budget,
                   unresolved_labels=sorted(_UNRESOLVED), ambiguous_labels=sorted(_AMBIGUOUS),
                   created_utc=dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))
    json.dump(metrics, open(os.path.join(OUT, "perception_metrics.json"), "w"), indent=2)
    with open(os.path.join(OUT, "perception_baseline_report.md"), "w") as f:
        f.write(f"# Perception baseline report\n\nUNet semantic segmentation on {len(items)} "
                f"synthetic frames ({len(tr)}/{len(va)}/{len(te)} train/val/test by episode).\n\n"
                f"- {FINAL_EVAL_SPLIT} mIoU: {test_miou:.4f}\n- Epochs: {EPOCHS}, image {IMG_TAG}px\n\n## Per-class IoU\n\n")
        for k, v in per_class.items():
            f.write(f"- {k}: {v:.4f}\n")
        f.write("\nMetrics cite perception_metrics.json (this run).\n")
    if DUMP_FRAMES:
        held = evaluation_items
        dump_frames(net, held, dev, os.path.join(OUT, "frames"))
        tk.artifact(os.path.join(OUT, "frames", "per_frame.parquet"))
    tk.metrics({f"{FINAL_EVAL_SPLIT}_mIoU": test_miou, f"{FINAL_EVAL_SPLIT}_mIoU_core": summary["mIoU_core"] or 0.0,
                f"{FINAL_EVAL_SPLIT}_mIoU_all": summary["mIoU_all"] or 0.0,
                "background_IoU": summary["background_IoU"] or 0.0,
                "pixel_accuracy": summary["pixel_accuracy"] or 0.0,
                "best_val_mIoU": best, "n_classes_scored": len(per_class),
                **({"ci_lo": ci["lo"], "ci_hi": ci["hi"]} if ci else {}),
                "peak_vram_gb": peak_gb,
                "peak_vram_reserved_gb": reserved_gb,
                **{f"IoU_{k}": v for k, v in per_class.items()}})
    for a in ("perception_metrics.json", "perception_baseline_report.md", "unet_best.pt"):
        tk.artifact(os.path.join(OUT, a))
    tk.end()
    log(f"DONE {FINAL_EVAL_SPLIT}_mIoU={test_miou:.4f} peak_vram={peak_gb:.2f}GB "
        f"(reserved {reserved_gb:.2f}GB, budget {budget or '?'}GB on {shards or '?'} shards)")
    if _UNRESOLVED:
        log(f"NOTE: {len(_UNRESOLVED)} label(s) fell to background: {sorted(_UNRESOLVED)}")
    log(f"wrote metrics + report to {OUT}")
    return 0


def device_confusion(pred, target, num_classes):
    """Exact shared-metric confusion counts; per-pixel arithmetic stays on device.

    Only the small CxC integer count table crosses to the CPU. Validity follows
    metrics.Confusion.update exactly, including ignored/out-of-range labels.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred {pred.shape} and target {target.shape} differ")
    valid = ((target >= 0) & (target < num_classes) &
             (pred >= 0) & (pred < num_classes))
    indices = target[valid].to(torch.int64) * num_classes + pred[valid].to(torch.int64)
    counts = torch.bincount(indices.reshape(-1), minlength=num_classes * num_classes)
    conf = M.Confusion(num_classes)
    conf.m = counts.reshape(num_classes, num_classes).cpu().tolist()
    return conf


def evaluate(net, loader, dev, full=False):
    """Score a loader through the shared metrics module.

    Deliberately fp32 even when AMP is on. Keeping the metric path at one precision makes
    mIoU comparable across AMP settings, so an A/B answers "does bf16 reach the same score
    sooner" rather than confounding a training speedup with a scoring change.

    Returns mIoU over the ratified core classes (the G2-06 bar), and optionally the full
    summary plus per-frame confusions for bootstrap CIs. All arithmetic lives in
    metrics.py so Tier 1, Tier 2, G2-10 and the R2P harness cannot drift apart.
    """
    net.eval()
    id2name = {v: k for k, v in NAME2ID.items()}
    total = M.Confusion(NUM_CLASSES)
    frames = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(dev)
            logits = net(x)
            if logits.shape[-2:] != y.shape[-2:]:
                # Score at the label's own resolution: upsample predictions, never labels.
                logits = F.interpolate(logits.float(), size=tuple(y.shape[-2:]), mode="bilinear", align_corners=False)
            pred = logits.argmax(1)
            tgt = y.to(dev, non_blocking=PIN_MEMORY)
            for i in range(tgt.shape[0]):
                fc = device_confusion(pred[i], tgt[i], NUM_CLASSES)
                frames.append(fc)
                total.merge(fc)
    summary = M.summarize(total, id2name, CORE_CLASSES)
    miou = summary["mIoU_core"]
    if miou is None:                      # no core class present - fall back, loudly
        miou = summary["mIoU_all"] or 0.0
    return (miou, summary, frames) if full else miou


if __name__ == "__main__":
    sys.exit(main())
