# %% [markdown]
# # 1. D1 Shortcut Probes and Shared-Error Analysis on Scene v1.1
# G2-06 acceptance asks for two shortcut checks beside the three-seed baseline: a simple appearance-only baseline and a shuffled-label run. This notebook scores both against the frozen B6 checkpoints of the scene-v1 development MVP (D-chuang-011) on the sealed test split of the job-8470 capture (D-chuang-010), all through the trainer's own scorer. The appearance probe is a per-pixel random forest on RGB, HSV and normalized image position, with no spatial context; its gap to the U-Net is the appearance-shortcut signal of G2-06.4. The shuffled-label run is the B6 recipe trained on a view of the dataset whose training labels were permuted among frames (Slurm job 11597); what it scores on the untouched test split is what the recipe can reach from class and position priors alone. The same pass over the test frames records the pixels that every model gets wrong, the forest and all three seeds together, as the shared-error mask of G2-06.7, the slices per camera bin across seeds, the worst frames per core class and the highest-confidence false-positive regions keyed to frame id.
#
# Development scope throughout: the sealed frame-level split, not a B3 family split; the test split is scored with fixed checkpoints, which is verification, not selection.
#
# ## Contents
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Null Predictor](#3-null-predictor)
# - [4. Appearance Probe](#4-appearance-probe)
# - [5. Joint Pass over the Test Split](#5-joint-pass-over-the-test-split)
# - [6. Shuffled-Label Run](#6-shuffled-label-run)
# - [7. Slices across Seeds](#7-slices-across-seeds)
# - [8. Shared-Error Mask](#8-shared-error-mask)
# - [9. Worst Frames and Confident False Positives](#9-worst-frames-and-confident-false-positives)
# - [10. Summary](#10-summary)

# %% [markdown]
# ## 2. Setup & Parameters
# #### 2.1 Imports & Runtime

# %%
# Load notebook dependencies.
import os  # environment
import sys  # trainer import
import json  # records
import time  # timings
import hashlib  # identities
import platform  # host
from pathlib import Path  # paths
from datetime import datetime, timezone  # timestamps
import numpy as np  # arrays
import pandas as pd  # tables
import matplotlib.pyplot as plt  # figures
from matplotlib.colors import rgb_to_hsv  # probe features
from scipy import ndimage  # connected components
from sklearn.ensemble import RandomForestClassifier  # appearance probe
from PIL import Image  # frame reads
import torch  # scoring
from tqdm.auto import tqdm  # progress
from IPython.display import display  # tables
from IPython import get_ipython  # inline figures
if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")
plt.style.use("dark_background")
plt.rcParams.update({"figure.facecolor": "#121212", "axes.facecolor": "#121212", "savefig.facecolor": "#121212",
                     "text.color": "#e8e8e8", "axes.labelcolor": "#e8e8e8", "axes.edgecolor": "#76b900",
                     "xtick.color": "#e8e8e8", "ytick.color": "#e8e8e8", "figure.dpi": 110})
STARTED = datetime.now(timezone.utc)
print(f"Runtime: Python {sys.version.split()[0]} torch={torch.__version__} numpy={np.__version__} pandas={pd.__version__}")
print(f"Host: {platform.node()} job={os.environ.get('SLURM_JOB_ID', 'absent')} started={STARTED.isoformat(timespec='seconds')}")

# %% [markdown]
# #### 2.2 Parameters
# Everything the run depends on comes from `D1_*` environment variables with the defaults below. Test mode scores a prefix of the test split with a small forest and is a structural check, not evidence.

# %%
# Resolve parameters.
RUN_MODE = os.environ.get("D1_RUN_MODE", "full")
FULL = RUN_MODE == "full"
REPO = Path(os.environ.get("D1_REPO", Path.cwd())).resolve()
TRAINER = REPO / "benchmark/src/perception/perception_baseline.py"
MVP = Path(os.environ.get("D1_MVP", "/data/shared/datasets/benchmark_scene_v1_mvp_20261003"))
DATASET = Path(os.environ.get("D1_V1_DATASET", "<set D1_V1_DATASET: the job-8470 v1.1 dataset root>"
                              "scene_check_3297183736a1/runs/run_1f99d76_prod10k_1080p_w4_20260929T161010Z/dataset"))
SPLITS = os.environ.get("D1_SPLITS", "/data/groups/benchmark/records/b6_split_10k_1080p_8470/splits.json")
SPLITS_SHA256 = hashlib.sha256(Path(SPLITS).read_bytes()).hexdigest()
SEEDS = [int(s) for s in os.environ.get("D1_SEEDS", "1,2,3").split(",")]
CHECKPOINTS = {s: MVP / f"frozen/seed_{s}_checkpoint/unet_best.pt" for s in SEEDS}
SHUFFLE_RUN = Path(os.environ.get("D1_SHUFFLE_RUN", "/data/groups/benchmark/records/d1_shortcut_probes_11618/shuffle_run"))
SHUFFLE_PERMUTATION = Path(os.environ.get("D1_SHUFFLE_PERMUTATION", "/data/groups/benchmark/records/d1_shortcut_probes_11618/shuffle_run/permutation.json"))
ATTEMPT_ROOT = Path(os.environ["D1_ATTEMPT_ROOT"]).resolve()
TAXONOMY = os.environ.get("D1_TAXONOMY", "group2")
RENDERER = os.environ.get("D1_RENDERER", "rt")
IMG_W, IMG_H = int(os.environ.get("D1_IMG_W", "1920")), int(os.environ.get("D1_IMG_H", "1080"))
WORKERS = int(os.environ.get("D1_WORKERS", "8"))
MAX_FRAMES = int(os.environ.get("D1_MAX_FRAMES", "0" if FULL else "24"))
RF_TRAIN_FRAMES = int(os.environ.get("D1_RF_TRAIN_FRAMES", "400" if FULL else "12"))
RF_PX_PER_CLASS_GROUP = int(os.environ.get("D1_RF_PX", "1500"))  # object pixels and background pixels drawn per training frame
RF_TREES = int(os.environ.get("D1_RF_TREES", "100" if FULL else "10"))
RF_DEPTH = int(os.environ.get("D1_RF_DEPTH", "20"))
RF_STRIDE = int(os.environ.get("D1_RF_STRIDE", "4"))  # the forest predicts on a stride grid and is upsampled nearest to native for scoring
FP_CONF = float(os.environ.get("D1_FP_CONF", "0.9"))  # a false positive counts as confident above this softmax probability
FP_MIN_AREA = int(os.environ.get("D1_FP_MIN_AREA", "2000"))  # pixels; smaller confident regions are not catalogued
TOP_FP_REGIONS = int(os.environ.get("D1_TOP_FP_REGIONS", "10"))
WORST_PER_CLASS = int(os.environ.get("D1_WORST_PER_CLASS", "10"))
MIN_SUPPORT_PX = int(os.environ.get("D1_MIN_SUPPORT_PX", "1000"))  # a frame ranks for a class only when the label has at least this many pixels of it
SLICE_MIN_N = int(os.environ.get("D1_SLICE_MIN_N", "20"))
SLICE_FLAG_DROP = float(os.environ.get("D1_SLICE_FLAG_DROP", "0.10"))
RNG = np.random.default_rng(0)
FIGURES = ATTEMPT_ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
for p in (TRAINER, DATASET, Path(SPLITS), *CHECKPOINTS.values()):
    if not p.exists():
        raise FileNotFoundError(p)
CKPT_SHA256 = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in CHECKPOINTS.items()}
TRAINER_SHA256 = hashlib.sha256(TRAINER.read_bytes()).hexdigest()
params = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (str, int, float, list, dict, Path))}
display(pd.DataFrame.from_dict({k: str(v) for k, v in params.items()}, orient="index", columns=["value"]))
print(f"Run mode: {RUN_MODE}; attempt root {ATTEMPT_ROOT}")

# %% [markdown]
# #### 2.3 Trainer and Test Split

# %%
# Import the trainer under the MVP settings and index the frames through it.
os.environ.update(DATASET=str(DATASET), TAXONOMY=TAXONOMY, RENDERER=RENDERER, DATASET_SEED="50", MLFLOW_ENABLED="0",
                  SPLITS=SPLITS, IMG_W=str(IMG_W), IMG_H=str(IMG_H), DEV_ONLY="1")
os.environ.pop("B3_MANIFEST", None)
sys.path.insert(0, str(TRAINER.parent))
import importlib.util  # load the trainer module by path
_spec = importlib.util.spec_from_file_location("perception_baseline", TRAINER)
PB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PB)
import metrics as M  # the shared scorer
ITEMS = PB.index_dataset()
TRAIN = [it for it in ITEMS if it[3] == "train"]
TEST = [it for it in ITEMS if it[3] == "test"]
if MAX_FRAMES:
    TEST = TEST[:MAX_FRAMES]
frame_id = lambda rgb: os.path.basename(rgb).rsplit("_", 1)[-1].split(".")[0]
ID2NAME = {v: k for k, v in PB.NAME2ID.items()}
CLASSES = [ID2NAME[i] for i in range(PB.NUM_CLASSES)]
CORE = list(PB.CORE_CLASSES)
display(pd.Series([it[3] for it in ITEMS]).value_counts().rename("frames").to_frame().T)
print(f"{len(ITEMS)} frames indexed through {PB.SPLIT_KEY}; {len(TEST)} test frames scored this run; classes={CLASSES}; core={CORE}")


def miou_core(conf):
    """mIoU over the core classes for one confusion, or NaN when no core class is present."""
    v = M.summarize(conf, ID2NAME, CORE)["mIoU_core"]
    return float("nan") if v is None else v


def per_class_iou(conf):
    """Per-class IoU for one confusion, NaN where the class has no union."""
    return {c: (conf.iou(i) if conf.union(i) else float("nan")) for i, c in enumerate(CLASSES)}

# %% [markdown]
# ## 3. Null Predictor
# The majority-class predictor is the metric sanity gate of G2-06.3: it predicts background everywhere, so every core-class IoU is 0 and mIoU_core is 0 by construction while pixel accuracy is the background share. It is recomputed here on the frames this run scores so the later comparisons share one scorer.

# %%
# Score the null predictor on the test frames.
null_conf = M.Confusion(PB.NUM_CLASSES)
support = np.zeros(PB.NUM_CLASSES, dtype=np.int64)
for _, seg_p, lab_p, _ in tqdm(TEST, desc="null"):
    y = PB.colors_to_ids(np.asarray(Image.open(seg_p).convert("RGB")), PB.color_map(lab_p))
    null_conf.update(np.zeros_like(y), y)
    support += np.bincount(y.ravel(), minlength=PB.NUM_CLASSES)
null_summary = M.summarize(null_conf, ID2NAME, CORE)
NULL_MIOU = miou_core(null_conf)
share = pd.Series(support / support.sum(), index=CLASSES, name="label_pixel_share")
display(share.to_frame().T.round(5))
print(f"null predictor: mIoU_core={NULL_MIOU:.4f} pixel_accuracy={null_summary['pixel_accuracy']:.4f} (background share {share['background']:.4f})")

# %% [markdown]
# ## 4. Appearance Probe
# A random forest sees one pixel at a time: its RGB, its HSV and its normalized position in the frame. It has no neighbourhood, no shape and no texture, so whatever it recovers is attainable from colour and position alone. Training pixels are drawn from a fixed random subset of training frames, half object and half background per frame so the forest is not reduced to the background prior; the model is scored on the full test frames through the same confusion path as the U-Net, at a stride grid upsampled nearest to the native label.

# %%
# Build the probe's training sample and fit the forest.
def features(rgb01):
    """Per-pixel features from an HxWx3 float image in [0, 1]: R, G, B, H, S, V, x/W, y/H."""
    h, w = rgb01.shape[:2]
    hsv = rgb_to_hsv(rgb01)
    yy, xx = np.mgrid[0:h, 0:w]
    return np.concatenate([rgb01.reshape(-1, 3), hsv.reshape(-1, 3), (xx / w).reshape(-1, 1), (yy / h).reshape(-1, 1)], axis=1).astype(np.float32)


FEATURE_NAMES = ["R", "G", "B", "H", "S", "V", "x_norm", "y_norm"]
rf_frames = [TRAIN[i] for i in sorted(RNG.choice(len(TRAIN), size=min(RF_TRAIN_FRAMES, len(TRAIN)), replace=False))]
X_parts, y_parts = [], []
for rgb_p, seg_p, lab_p, _ in tqdm(rf_frames, desc="probe sample"):
    rgb = np.asarray(Image.open(rgb_p).convert("RGB")).astype(np.float32) / 255.0
    y = PB.colors_to_ids(np.asarray(Image.open(seg_p).convert("RGB")), PB.color_map(lab_p)).ravel()
    f = features(rgb)
    obj, bg = np.flatnonzero(y != 0), np.flatnonzero(y == 0)
    pick = np.concatenate([RNG.choice(obj, size=min(RF_PX_PER_CLASS_GROUP, len(obj)), replace=False) if len(obj) else np.array([], dtype=int),
                           RNG.choice(bg, size=min(RF_PX_PER_CLASS_GROUP, len(bg)), replace=False)])
    X_parts.append(f[pick]); y_parts.append(y[pick])
X_rf, y_rf = np.concatenate(X_parts), np.concatenate(y_parts)
t0 = time.time()
RF = RandomForestClassifier(n_estimators=RF_TREES, max_depth=RF_DEPTH, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X_rf, y_rf)
RF_FIT_S = time.time() - t0
importance = pd.Series(RF.feature_importances_, index=FEATURE_NAMES, name="importance").sort_values(ascending=False)
display(pd.Series(np.bincount(y_rf, minlength=PB.NUM_CLASSES), index=CLASSES, name="training_pixels").to_frame().T)
display(importance.to_frame().T.round(4))
print(f"forest: {RF_TREES} trees depth<={RF_DEPTH} on {len(y_rf):,} pixels from {len(rf_frames)} training frames, fit in {RF_FIT_S:.0f} s; "
      f"training-sample accuracy {RF.score(X_rf, y_rf):.4f}")


def rf_predict(rgb01):
    """Predict class ids for a full frame on the stride grid, upsampled nearest to native size."""
    h, w = rgb01.shape[:2]
    small = rgb01[::RF_STRIDE, ::RF_STRIDE]
    p = RF.predict(features(small)).reshape(small.shape[:2])
    return np.repeat(np.repeat(p, RF_STRIDE, axis=0), RF_STRIDE, axis=1)[:h, :w]

# %% [markdown]
# ## 5. Joint Pass over the Test Split
# One pass per test frame computes the three seeds' predictions and softmax confidences, the forest's prediction and the label, and accumulates everything the later sections need: a confusion per model and per frame, the shared-error cross-tab (label class against what all three seeds agree on, over pixels the forest also gets wrong), the per-frame shared-error share, and the catalogue of confident false-positive regions per core class.

# %%
# Run the joint pass.
def load_net(seed):
    """Load one frozen checkpoint onto the GPU in fp32."""
    net = PB.build_model(PB.NUM_CLASSES).cuda()  # the MODEL knob names the network the checkpoints belong to
    net.load_state_dict(torch.load(CHECKPOINTS[seed], map_location="cuda"))
    return net.eval()


NETS = {s: load_net(s) for s in SEEDS}
loader = torch.utils.data.DataLoader(PB.SegDS(TEST, native=True), batch_size=1, num_workers=WORKERS, pin_memory=True)
CONF = {("unet", s): [] for s in SEEDS} | {("rf", 0): []}
TOTAL = {k: M.Confusion(PB.NUM_CLASSES) for k in CONF}
shared_xtab = np.zeros((PB.NUM_CLASSES, PB.NUM_CLASSES + 1), dtype=np.int64)  # rows: label class; columns: consensus prediction, last = seeds disagree
rows, fp_regions = [], []
t0 = time.time()
with torch.no_grad():
    for (x, y), item in zip(tqdm(loader, desc="joint pass"), TEST):
        fr = frame_id(item[0])
        tgt = y.numpy()[0]
        probs = {}
        for s, net in NETS.items():
            logits = net(x.cuda())
            if logits.shape[-2:] != tgt.shape:
                logits = torch.nn.functional.interpolate(logits.float(), size=tgt.shape, mode="bilinear", align_corners=False)
            probs[s] = torch.softmax(logits.float(), 1)[0]
        preds = {s: p.argmax(0).cpu().numpy() for s, p in probs.items()}
        maxp = {s: p.max(0).values.cpu().numpy() for s, p in probs.items()}
        rgb01 = x[0].permute(1, 2, 0).numpy()
        preds["rf"] = rf_predict(rgb01)
        row = {"frame": fr}
        for s in SEEDS:
            fc = M.Confusion(PB.NUM_CLASSES).update(preds[s], tgt)
            CONF[("unet", s)].append(fc); TOTAL[("unet", s)].merge(fc)
            row[f"seed{s}_mIoU_core"] = miou_core(fc)
            for c, v in per_class_iou(fc).items():
                row[f"seed{s}_{c}"] = v
        fc = M.Confusion(PB.NUM_CLASSES).update(preds["rf"], tgt)
        CONF[("rf", 0)].append(fc); TOTAL[("rf", 0)].merge(fc)
        row["rf_mIoU_core"] = miou_core(fc)
        for c, v in per_class_iou(fc).items():
            row[f"rf_{c}"] = v
        # Shared-error mask: the forest and every seed are wrong on the pixel.
        wrong_all = (preds["rf"] != tgt)
        for s in SEEDS:
            wrong_all &= (preds[s] != tgt)
        agree = np.all([preds[s] == preds[SEEDS[0]] for s in SEEDS[1:]], axis=0) if len(SEEDS) > 1 else np.ones_like(tgt, bool)
        consensus = np.where(agree, preds[SEEDS[0]], PB.NUM_CLASSES)
        np.add.at(shared_xtab, (tgt[wrong_all], consensus[wrong_all]), 1)
        obj_px = int((tgt != 0).sum())
        row["object_px"] = obj_px
        row["shared_error_px"] = int(wrong_all.sum())
        row["shared_error_object_px"] = int((wrong_all & (tgt != 0)).sum())
        row["shared_error_share_of_object"] = row["shared_error_object_px"] / obj_px if obj_px else float("nan")
        for c in CLASSES:
            row[f"support_{c}"] = int((tgt == PB.NAME2ID[c]).sum())
        rows.append(row)
        # Confident false-positive regions of seed 1, per core class.
        s0 = SEEDS[0]
        for c in CORE:
            cid = PB.NAME2ID[c]
            fp = (preds[s0] == cid) & (tgt != cid) & (maxp[s0] >= FP_CONF)
            if not fp.any():
                continue
            lab, n = ndimage.label(fp)
            if not n:
                continue
            areas = np.bincount(lab.ravel())[1:]
            for k in np.flatnonzero(areas >= FP_MIN_AREA) + 1:
                m = lab == k
                ys, xs = np.nonzero(m)
                under = np.bincount(tgt[m], minlength=PB.NUM_CLASSES)
                fp_regions.append({"frame": fr, "core_class": c, "seed": s0, "area_px": int(areas[k - 1]), "mean_confidence": float(maxp[s0][m].mean()),
                                   "bbox_xyxy_px": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                                   "label_under_region": ID2NAME[int(under.argmax())], "label_under_share": float(under.max() / under.sum())})
JOINT_S = time.time() - t0
frames_df = pd.DataFrame(rows).set_index("frame")
frames_df.to_csv(ATTEMPT_ROOT / "probe_per_frame.csv")
fp_df = pd.DataFrame(fp_regions)
print(f"joint pass over {len(TEST)} frames in {JOINT_S:.0f} s ({JOINT_S / len(TEST):.2f} s/frame); {len(fp_df)} confident false-positive regions >= {FP_MIN_AREA} px catalogued")

# %%
# Summarize the models on the full test confusion and per frame.
model_rows = []
for key, conf in TOTAL.items():
    name = f"unet_seed{key[1]}" if key[0] == "unet" else "rf_probe"
    s = M.summarize(conf, ID2NAME, CORE)
    model_rows.append({"model": name, "mIoU_core": s["mIoU_core"], "mIoU_all": s["mIoU_all"], "pixel_accuracy": s["pixel_accuracy"],
                       **{c: s["per_class"].get(c, {}).get("IoU", float("nan")) for c in CLASSES}})
model_rows.append({"model": "null_majority", "mIoU_core": NULL_MIOU, "mIoU_all": null_summary["mIoU_all"], "pixel_accuracy": null_summary["pixel_accuracy"],
                   **{c: null_summary["per_class"].get(c, {}).get("IoU", float("nan")) for c in CLASSES}})
models = pd.DataFrame(model_rows).set_index("model")
models.to_csv(ATTEMPT_ROOT / "probe_models.csv")
display(models.round(4))
UNET_MEAN = float(np.mean([models.loc[f"unet_seed{s}", "mIoU_core"] for s in SEEDS]))
UNET_SD = float(np.std([models.loc[f"unet_seed{s}", "mIoU_core"] for s in SEEDS], ddof=1)) if len(SEEDS) > 1 else float("nan")
RF_MIOU = float(models.loc["rf_probe", "mIoU_core"])
GAP = UNET_MEAN - RF_MIOU
seed_cols = [f"seed{s}_mIoU_core" for s in SEEDS]
frames_df["unet_mean_mIoU_core"] = frames_df[seed_cols].mean(axis=1)
paired = (frames_df["unet_mean_mIoU_core"] - frames_df["rf_mIoU_core"]).dropna()
paired_ci = M.dispersion(paired.tolist(), label="unet_minus_rf") if hasattr(M, "dispersion") else {}
print(f"U-Net mean over seeds {UNET_MEAN:.4f} (sd {UNET_SD:.4f}); appearance probe {RF_MIOU:.4f}; null {NULL_MIOU:.4f}; "
      f"appearance-shortcut gap (U-Net minus probe) {GAP:+.4f}; per-frame paired gap mean {paired.mean():+.4f} over {len(paired)} frames")

# %%
# Plot the model ladder and the per-frame paired gap.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_classes = ["mIoU_core"] + CORE + [c for c in ("structure", "mli") if c in CLASSES]
models.loc[["null_majority", "rf_probe"] + [f"unet_seed{s}" for s in SEEDS], plot_classes].T.plot.bar(ax=axes[0], width=0.8)
axes[0].set_ylabel("IoU on the test split"); axes[0].set_title("null, appearance probe and the three frozen seeds"); axes[0].legend(fontsize=7)
axes[1].hist(paired, bins=40, color="#76b900"); axes[1].axvline(0, color="w", lw=0.8)
axes[1].set_xlabel("per-frame mIoU_core, U-Net mean minus probe"); axes[1].set_title("appearance-shortcut gap per frame")
fig.tight_layout(); fig.savefig(FIGURES / "probe_ladder.png"); plt.show()
(FIGURES / "probe_ladder.sidecar.json").write_text(json.dumps({"models": models[plot_classes].round(4).to_dict(), "paired_gap_mean": float(paired.mean()), "n_frames": int(len(paired))}))

# %% [markdown]
# ## 6. Shuffled-Label Run
# Job 11597 trained the B6 recipe (seed 1, 30 epochs, bf16, channels-last, 1920x1080, same split table and checkpoint selection) on a view whose 7,038 training frames each carry another training frame's label sidecars (`permutation.json`, no fixed points); validation and test labels are untouched. If the recipe can score above the null predictor without any image-label correspondence, the test split leaks priors the model can exploit; if it cannot, the three seeds' scores come from the images.

# %%
# Read the shuffled-label run's metrics if the run has finished.
SHUFFLE = {"status": "pending", "run": str(SHUFFLE_RUN)}
metrics_p = SHUFFLE_RUN / "perception_metrics.json"
if metrics_p.exists():
    sm = json.loads(metrics_p.read_text())
    SHUFFLE.update(status="complete", test_mIoU_core=sm.get("mIoU_core"), pixel_accuracy=sm.get("pixel_accuracy"), epochs=sm.get("epochs"),
                   per_class_IoU=sm.get("per_class_IoU"), best_val_mIoU_core=sm.get("best_val_mIoU") or sm.get("best_val_mIoU_core"), split_source=sm.get("split_source"))
    if SHUFFLE_PERMUTATION.exists():
        perm = json.loads(SHUFFLE_PERMUTATION.read_text())
        SHUFFLE.update(permutation_sha256=perm.get("permutation_sha256"), relabelled_train_frames=perm.get("frames", {}).get("train"))
    display(pd.DataFrame.from_dict({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in SHUFFLE.items()}, orient="index", columns=["value"]))
    print(f"shuffled-label run: test mIoU_core {SHUFFLE['test_mIoU_core']:.4f} against null {NULL_MIOU:.4f}, probe {RF_MIOU:.4f}, seeds {UNET_MEAN:.4f}")
else:
    print(f"shuffled-label run not finished: {metrics_p} absent; the summary records it as pending")

# %% [markdown]
# ## 7. Slices across Seeds
# Per-frame mIoU_core averaged over the three seeds, grouped by the generator's camera knobs. Bins with fewer than `SLICE_MIN_N` frames are not reported; a bin is flagged when its mean is more than `SLICE_FLAG_DROP` below the overall mean (G2-06.7).

# %%
# Build the slice table on v1.1 across seeds.
knob_rows = []
for it in TEST:
    k = PB.frame_knobs(it[0])
    knob_rows.append({"frame": frame_id(it[0]), **{c: k.get(c) for c in ("cam_azimuth_deg", "cam_elevation_deg", "cam_distance")}})
fd = frames_df.join(pd.DataFrame(knob_rows).set_index("frame"))
fd["azimuth_bin"] = pd.cut(fd.cam_azimuth_deg, bins=8, include_lowest=True).astype(str)
fd["elevation_bin"] = pd.cut(fd.cam_elevation_deg, bins=[-90, -45, -15, 15, 45, 90], include_lowest=True).astype(str)
fd["distance_bin"] = pd.qcut(fd.cam_distance, q=4, duplicates="drop").astype(str)
overall = fd.unet_mean_mIoU_core.mean()
slice_rows = []
for dim in ("azimuth_bin", "elevation_bin", "distance_bin"):
    for b, g in fd.groupby(dim):
        if len(g) < SLICE_MIN_N:
            continue
        r = {"dimension": dim, "bin": b, "n_frames": len(g), "unet_mean_mIoU_core": g.unet_mean_mIoU_core.mean(), "rf_mIoU_core": g.rf_mIoU_core.mean(),
             **{f"seed{s}": g[f"seed{s}_mIoU_core"].mean() for s in SEEDS}}
        r["drop"] = r["unet_mean_mIoU_core"] - overall
        r["flag"] = r["drop"] < -SLICE_FLAG_DROP
        slice_rows.append(r)
slices = pd.DataFrame(slice_rows, columns=["dimension", "bin", "n_frames", "unet_mean_mIoU_core", "rf_mIoU_core", *[f"seed{s}" for s in SEEDS], "drop", "flag"])
slices.to_csv(ATTEMPT_ROOT / "slices_v1.csv", index=False)
display(slices.round(4))
flagged = slices[slices.flag.astype(bool)]
print(f"overall mean {overall:.4f}; {len(slices)} bins with n>={SLICE_MIN_N} (none in a short test run); {len(flagged)} flagged: {[(r.dimension, r.bin, round(r.drop, 3)) for r in flagged.itertuples()]}")

# %% [markdown]
# ## 8. Shared-Error Mask
# Pixels that the forest and all three seeds get wrong. The cross-tab says what the label calls them and what the seeds agree they are; a cell off the diagonal with a large count where the appearance probe agrees with the seeds is the signature of a label that disagrees with the image, which is what Yaimara adjudicates under G2-06.7. The per-frame table ranks the frames with the largest shared-error share of their object pixels.

# %%
# Tabulate and rank the shared errors.
xtab = pd.DataFrame(shared_xtab, index=pd.Index(CLASSES, name="label"), columns=CLASSES + ["seeds_disagree"])
xtab.to_csv(ATTEMPT_ROOT / "shared_error_xtab.csv")
total_px = int(frames_df.object_px.sum() + (frames_df[[f"support_{c}" for c in CLASSES]].sum(axis=1) - frames_df.object_px).sum())
SHARED_TOTAL = int(shared_xtab.sum())
display(xtab)
cells = [(CLASSES[i], (CLASSES + ["seeds_disagree"])[j], int(shared_xtab[i, j])) for i in range(PB.NUM_CLASSES) for j in range(PB.NUM_CLASSES + 1) if shared_xtab[i, j]]
cells.sort(key=lambda t: -t[2])
LARGEST_SHARED = [f"{a}->{b}:{n / SHARED_TOTAL:.1%}" for a, b, n in cells[:6]]
candidates = frames_df.sort_values("shared_error_share_of_object", ascending=False).head(20)[["object_px", "shared_error_px", "shared_error_object_px", "shared_error_share_of_object", "unet_mean_mIoU_core", "rf_mIoU_core"]]
candidates.to_csv(ATTEMPT_ROOT / "shared_error_candidates.csv")
display(candidates.round(4))
print(f"shared-error pixels: {SHARED_TOTAL:,} of {total_px:,} scored ({SHARED_TOTAL / total_px:.3%}); largest cells {LARGEST_SHARED}")

# %%
# Plot the shared-error cross-tab as shares of all shared-error pixels.
fig, ax = plt.subplots(figsize=(8, 5.5))
im = ax.imshow(shared_xtab / max(SHARED_TOTAL, 1), cmap="magma")
ax.set_xticks(range(PB.NUM_CLASSES + 1)); ax.set_xticklabels(CLASSES + ["disagree"], rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(PB.NUM_CLASSES)); ax.set_yticklabels(CLASSES, fontsize=8)
ax.set_xlabel("what the three seeds agree on"); ax.set_ylabel("what the label says"); ax.set_title("shared-error pixels (forest and all seeds wrong), share of total")
fig.colorbar(im, ax=ax, fraction=0.04); fig.tight_layout(); fig.savefig(FIGURES / "shared_error_xtab.png"); plt.show()
(FIGURES / "shared_error_xtab.sidecar.json").write_text(json.dumps({"source": "shared_error_xtab.csv", "total_shared_error_px": SHARED_TOTAL, "largest": LARGEST_SHARED}))

# %% [markdown]
# ## 9. Worst Frames and Confident False Positives
# For each core class, the ten frames with the lowest seed-mean IoU among frames that contain at least `MIN_SUPPORT_PX` pixels of the class, and the catalogue of seed 1's most confident false-positive regions for that class, keyed to frame id and pixel box. The atlas shows RGB, label, the seed-1 prediction and the shared-error mask for the worst frames.

# %%
# Rank the worst frames per core class and catalogue the confident false positives.
atlas_rows = []
for c in CORE:
    cols = [f"seed{s}_{c}" for s in SEEDS]
    eligible = frames_df[frames_df[f"support_{c}"] >= MIN_SUPPORT_PX]
    mean_c = eligible[cols].mean(axis=1).dropna().nsmallest(WORST_PER_CLASS)
    for fr, v in mean_c.items():
        atlas_rows.append({"core_class": c, "frame": fr, "seed_mean_IoU": v, "rf_IoU": frames_df.loc[fr, f"rf_{c}"], "support_px": int(frames_df.loc[fr, f"support_{c}"]),
                           "unet_mean_mIoU_core": frames_df.loc[fr, "unet_mean_mIoU_core"]})
atlas = pd.DataFrame(atlas_rows)
atlas.to_csv(ATTEMPT_ROOT / "worst_frames_v1.csv", index=False)
display(atlas.round(4))
if not fp_df.empty:
    top_fp = fp_df.sort_values("area_px", ascending=False).groupby("core_class").head(TOP_FP_REGIONS).sort_values(["core_class", "area_px"], ascending=[True, False])
    top_fp.to_csv(ATTEMPT_ROOT / "confident_fp_regions.csv", index=False)
    display(top_fp.round(3))
    print(f"confident false positives (p >= {FP_CONF}, area >= {FP_MIN_AREA} px): {len(fp_df)} regions; label under the largest per class: "
          f"{top_fp.groupby('core_class').label_under_region.agg(lambda s: s.value_counts().index[0]).to_dict()}")
else:
    top_fp = fp_df
    print("no confident false-positive region met the thresholds")

# %%
# Render the atlas: RGB, label, seed-1 prediction and the shared-error mask for the worst frames per core class.
palette = plt.get_cmap("tab10", PB.NUM_CLASSES)
s0 = SEEDS[0]
for c in CORE:
    sel = atlas[atlas.core_class == c].head(4 if FULL else 2)
    if sel.empty:
        continue
    fig, axes = plt.subplots(len(sel), 4, figsize=(12, 2.4 * len(sel)), squeeze=False)
    for i, r in enumerate(sel.itertuples()):
        item = next(it for it in TEST if frame_id(it[0]) == r.frame)
        x, y = PB.SegDS([item], native=True)[0]
        tgt = y.numpy()
        with torch.no_grad():
            preds = {s: NETS[s](x[None].cuda()).argmax(1).cpu().numpy()[0] for s in SEEDS}
        preds["rf"] = rf_predict(x.permute(1, 2, 0).numpy())
        wrong_all = np.logical_and.reduce([preds[k] != tgt for k in preds])
        axes[i, 0].imshow(x.permute(1, 2, 0).numpy()[::4, ::4]); axes[i, 0].set_title(f"{r.frame}  {c} IoU {r.seed_mean_IoU:.2f}", fontsize=8)
        axes[i, 1].imshow(tgt[::4, ::4], cmap=palette, vmin=0, vmax=PB.NUM_CLASSES - 1, interpolation="nearest"); axes[i, 1].set_title("label", fontsize=8)
        axes[i, 2].imshow(preds[s0][::4, ::4], cmap=palette, vmin=0, vmax=PB.NUM_CLASSES - 1, interpolation="nearest"); axes[i, 2].set_title(f"prediction, seed {s0}", fontsize=8)
        axes[i, 3].imshow(x.permute(1, 2, 0).numpy()[::4, ::4] * 0.4); axes[i, 3].imshow(np.ma.masked_where(~wrong_all[::4, ::4], wrong_all[::4, ::4]), cmap="autumn", alpha=0.9)
        axes[i, 3].set_title(f"shared error {wrong_all.mean():.1%} of frame", fontsize=8)
        for a in axes[i]:
            a.axis("off")
    fig.suptitle(f"Worst v1.1 frames for core class {c} (seed mean, support >= {MIN_SUPPORT_PX} px)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES / f"worst_v1_{c}.png"); plt.show()
    (FIGURES / f"worst_v1_{c}.sidecar.json").write_text(json.dumps({"source": "worst_frames_v1.csv", "frames": sel.frame.tolist()}))

# %%
# Render crops of the largest confident false-positive regions per core class.
if not top_fp.empty:
    for c in CORE:
        sel = top_fp[top_fp.core_class == c].head(4 if FULL else 2)
        if sel.empty:
            continue
        fig, axes = plt.subplots(2, len(sel), figsize=(3.2 * len(sel), 6), squeeze=False)
        for j, r in enumerate(sel.itertuples()):
            item = next(it for it in TEST if frame_id(it[0]) == r.frame)
            x, y = PB.SegDS([item], native=True)[0]
            x0, y0, x1, y1 = r.bbox_xyxy_px
            pad = 40
            ys_, xs_ = slice(max(0, y0 - pad), min(IMG_H, y1 + pad)), slice(max(0, x0 - pad), min(IMG_W, x1 + pad))
            axes[0, j].imshow(x.permute(1, 2, 0).numpy()[ys_, xs_]); axes[0, j].set_title(f"{r.frame} p={r.mean_confidence:.2f} {r.area_px} px", fontsize=8)
            axes[1, j].imshow(y.numpy()[ys_, xs_], cmap=palette, vmin=0, vmax=PB.NUM_CLASSES - 1, interpolation="nearest"); axes[1, j].set_title(f"label: {r.label_under_region}", fontsize=8)
            for a in axes[:, j]:
                a.axis("off")
        fig.suptitle(f"Confident false positives for {c} (seed {s0}, p >= {FP_CONF})", fontsize=10)
        fig.tight_layout(); fig.savefig(FIGURES / f"confident_fp_{c}.png"); plt.show()
        (FIGURES / f"confident_fp_{c}.sidecar.json").write_text(json.dumps({"source": "confident_fp_regions.csv", "frames": sel.frame.tolist(), "bboxes": sel.bbox_xyxy_px.tolist()}))
for net in NETS.values():
    del net
torch.cuda.empty_cache()

# %% [markdown]
# ## 10. Summary

# %%
# Assemble the key numbers and the artifact paths.
summary = {
    "run_mode": RUN_MODE, "dataset": str(DATASET), "splits": SPLITS, "splits_sha256": SPLITS_SHA256,
    "split_scope": "frame-level within one scene configuration (D-chuang-010); fixed-checkpoint test scoring is verification, not selection",
    "frames_indexed": len(ITEMS), "test_frames_scored": len(TEST), "seeds": SEEDS, "checkpoint_sha256": {str(s): h for s, h in CKPT_SHA256.items()}, "trainer_sha256": TRAINER_SHA256,
    "null_mIoU_core": round(NULL_MIOU, 4), "null_pixel_accuracy": round(null_summary["pixel_accuracy"], 4),
    "rf_probe": {"features": FEATURE_NAMES, "trees": RF_TREES, "max_depth": RF_DEPTH, "training_frames": len(rf_frames), "training_pixels": int(len(y_rf)), "stride": RF_STRIDE,
                 "fit_seconds": round(RF_FIT_S, 1), "test_mIoU_core": round(RF_MIOU, 4), "feature_importance": importance.round(4).to_dict()},
    "unet_test_mIoU_core_mean": round(UNET_MEAN, 4), "unet_test_mIoU_core_sd": round(UNET_SD, 4),
    "appearance_shortcut_gap": round(GAP, 4), "paired_gap_per_frame_mean": round(float(paired.mean()), 4),
    "shuffled_label_run": SHUFFLE,
    "shared_error_px": SHARED_TOTAL, "shared_error_share_of_scored_px": round(SHARED_TOTAL / total_px, 5), "largest_shared_error_cells": LARGEST_SHARED,
    "flagged_slices": [f"{r.dimension}={r.bin}:{r.drop:+.3f}" for r in flagged.itertuples()],
    "confident_fp_regions": int(len(fp_df)), "joint_pass_seconds": round(JOINT_S, 1),
    "elapsed_s": round((datetime.now(timezone.utc) - STARTED).total_seconds(), 1),
}
display(pd.DataFrame.from_dict({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in summary.items()}, orient="index", columns=["value"]))
(ATTEMPT_ROOT / f"summary_{RUN_MODE}.json").write_text(json.dumps(summary, indent=1))
print(f"Summary written to {ATTEMPT_ROOT / f'summary_{RUN_MODE}.json'}; tables: {sorted(p.name for p in ATTEMPT_ROOT.glob('*.csv'))}; figures: {sorted(p.name for p in FIGURES.glob('*.png'))}")
print(f"Finished {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
if RUN_MODE == "test":
    print("TEST MODE: structural check only, not evidence")
