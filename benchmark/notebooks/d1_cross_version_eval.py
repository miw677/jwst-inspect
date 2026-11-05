# %% [markdown]
# # 1. D1 Cross-Version Evaluation: Scene v1.1 vs v2
# Group 1 rebuilt the JWST scene (v2, D-apmc5-189: same geometry and class map, new look-dev, 107 authored materials against 98) and Yi-wei rendered a 10,000-frame v2 campaign with the recipe of the accepted v1.1 run (job 8470): seed 50, `frame_indexed_reseed`, 1920 x 1080, RT and PT. Because both runs reseed per frame index, frame *i* is the same camera pose in both; this notebook verifies that first, then uses it. Nothing here trains: the three frozen B6 checkpoints from the scene-v1 development MVP (D-chuang-011) score the same test poses rendered by each scene version, and the per-frame paired difference says what the rebuild did to component recognizability, class by class and slice by slice. The content-floor failures of v2 (193 frames against 27) are diagnosed on the same pose identity. The outputs are the evidence for G2-06.7 and the generator requests of G2-06.8.
#
# Development scope throughout: the sealed frame-level split (D-chuang-010), not a B3 family split; v2 is a working dataset, not an accepted release.
#
# ## Contents
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Pose Identity](#3-pose-identity)
# - [4. Content-Floor Failures](#4-content-floor-failures)
# - [5. Label Vocabulary](#5-label-vocabulary)
# - [6. Paired Scoring](#6-paired-scoring)
# - [7. Slices](#7-slices)
# - [8. Worst Frames](#8-worst-frames)
# - [9. Summary](#9-summary)

# %% [markdown]
# ## 2. Setup & Parameters
# #### 2.1 Imports & Runtime

# %%
# Load notebook dependencies.
import os  # environment
import re  # failure-id parsing
import sys  # trainer import
import json  # records
import hashlib  # identities
import platform  # host
from pathlib import Path  # paths
from datetime import datetime, timezone  # timestamps
import numpy as np  # arrays
import pandas as pd  # tables
import matplotlib.pyplot as plt  # figures
from PIL import Image  # thumbnails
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
# `full` scores every test frame; `test` scores a small prefix for a structural check and is not evidence.

# %%
# Resolve run mode, the two datasets, the sealed split, the frozen checkpoints and the attempt root.
RUN_MODE = os.environ.get("D1_RUN_MODE", "full")
FULL = RUN_MODE == "full"
REPO = Path(os.environ.get("D1_REPO", Path.cwd())).resolve()
TRAINER = REPO / "benchmark/src/perception/perception_baseline.py"
MVP = Path(os.environ.get("D1_MVP", "/data/shared/datasets/benchmark_scene_v1_mvp_20261003"))
V1_DATASET = Path(os.environ.get("D1_V1_DATASET", "<set D1_V1_DATASET: the job-8470 v1.1 dataset root>"
                                 "experiments/scene_check_3297183736a1/runs/run_1f99d76_prod10k_1080p_w4_20260929T161010Z/dataset"))
V2_DATASET = Path(os.environ.get("D1_V2_DATASET", "<set D1_V2_DATASET: the v2 10K working dataset root>"
                                 "experiments/scene_check_9993c758957a/runs/run_bd039e6_v2_w2_10k_20261005T132257Z/dataset"))
SPLITS = os.environ.get("D1_SPLITS", "/data/groups/benchmark/records/b6_split_10k_1080p_8470/splits.json")
V1_NOMINAL = Path(os.environ.get("D1_V1_NOMINAL", "/data/groups/benchmark/records/b6_training_budget_9327/validation/nominal_validation.json"))
V2_NOMINAL = Path(os.environ.get("D1_V2_NOMINAL", str(V2_DATASET.parent / "nominal_validation.json")))
SEEDS = [int(s) for s in os.environ.get("D1_SEEDS", "1,2,3").split(",")]
CHECKPOINTS = {s: MVP / f"frozen/seed_{s}_checkpoint/unet_best.pt" for s in SEEDS}
ATTEMPT_ROOT = Path(os.environ["D1_ATTEMPT_ROOT"]).resolve()
TAXONOMY = os.environ.get("D1_TAXONOMY", "group2")
RENDERER = os.environ.get("D1_RENDERER", "rt")
IMG_W, IMG_H = int(os.environ.get("D1_IMG_W", "1920")), int(os.environ.get("D1_IMG_H", "1080"))
WORKERS = int(os.environ.get("D1_WORKERS", "8"))
MAX_FRAMES = int(os.environ.get("D1_MAX_FRAMES", "0" if FULL else "48"))  # test mode scores a prefix of the test split
SLICE_MIN_N = int(os.environ.get("D1_SLICE_MIN_N", "20"))  # G2-06.7: bins with fewer frames are not reported
SLICE_FLAG_DROP = float(os.environ.get("D1_SLICE_FLAG_DROP", "0.10"))  # G2-06.7: flag a bin whose mIoU_core drops this much
WORST_PER_CLASS = int(os.environ.get("D1_WORST_PER_CLASS", "10"))
THUMB_W = 480
if RUN_MODE not in ("full", "test"):
    raise RuntimeError("D1_RUN_MODE must be full or test")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("Execute inside a scheduled allocation, never on the login session")
if not ATTEMPT_ROOT.is_relative_to(Path("/data/scratch") / os.environ["USER"]):
    raise RuntimeError(f"Attempt root must live in your private scratch or the team run folder: {ATTEMPT_ROOT}")
for p in (TRAINER, V1_DATASET, V2_DATASET, Path(SPLITS), V1_NOMINAL, V2_NOMINAL, *CHECKPOINTS.values()):
    if not p.exists():
        raise RuntimeError(f"Missing input: {p}")
ATTEMPT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURES = ATTEMPT_ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
TRAINER_SHA256 = hashlib.sha256(TRAINER.read_bytes()).hexdigest()
SPLITS_SHA256 = hashlib.sha256(Path(SPLITS).read_bytes()).hexdigest()
CKPT_SHA256 = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in CHECKPOINTS.items()}
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA device in this allocation")
print(f"RUN_MODE={RUN_MODE} img={IMG_W}x{IMG_H} taxonomy={TAXONOMY} renderer={RENDERER} seeds={SEEDS} max_frames={MAX_FRAMES or 'all'}")
print(f"v1={V1_DATASET}\nv2={V2_DATASET}\nsplits={SPLITS} sha256={SPLITS_SHA256[:12]}\ntrainer sha256={TRAINER_SHA256[:12]}")
for s, p in CHECKPOINTS.items():
    print(f"seed {s}: {p} sha256={CKPT_SHA256[s][:12]}")
print(f"attempt_root={ATTEMPT_ROOT}")

# %% [markdown]
# #### 2.3 Trainer Import
# The trainer's own indexer, alias map, colour decoding and scorer are used, so a frame is read exactly as training read it. The index is built on v1; v2 paths are derived by frame id, which is what pose identity licenses.

# %%
# Import the trainer under the v1 settings and index the frames through it.
os.environ.update(DATASET=str(V1_DATASET), TAXONOMY=TAXONOMY, RENDERER=RENDERER, DATASET_SEED="50", MLFLOW_ENABLED="0",
                  SPLITS=SPLITS, IMG_W=str(IMG_W), IMG_H=str(IMG_H), DEV_ONLY="1")
os.environ.pop("B3_MANIFEST", None)
sys.path.insert(0, str(TRAINER.parent))
import importlib.util  # load the trainer module by path
_spec = importlib.util.spec_from_file_location("perception_baseline", TRAINER)
PB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PB)
sys.path.insert(0, str(TRAINER.parent))
import metrics as M  # the shared scorer
ITEMS = PB.index_dataset()
TEST = [it for it in ITEMS if it[3] == "test"]
if MAX_FRAMES:
    TEST = TEST[:MAX_FRAMES]
frame_id = lambda rgb: os.path.basename(rgb).rsplit("_", 1)[-1].split(".")[0]
TEST_IDS = [frame_id(it[0]) for it in TEST]
to_v2 = lambda p: str(V2_DATASET / os.path.basename(p))
split_df = pd.Series([it[3] for it in ITEMS]).value_counts().rename("frames").to_frame()
display(split_df.T)
print(f"{len(ITEMS)} frames indexed on v1 through {PB.SPLIT_KEY}; {len(TEST)} test frames scored this run; classes={PB.NUM_CLASSES} core={PB.CORE_CLASSES}")

# %% [markdown]
# ## 3. Pose Identity
# Every frame's camera (position, azimuth, elevation, distance, intrinsics) is compared between the v1 and v2 sidecars. The paired design depends on this; a mismatch would stop the notebook.

# %%
# Compare the camera block of every frame between the two runs.
CAM_KEYS = ("position", "look_at", "azimuth_deg", "elevation_deg", "distance", "distance_scale", "intrinsics")


def camera(path):
    """Return the camera block of a frame sidecar."""
    d = json.loads(Path(path).read_text())
    cam = next(iter(d["cameras"].values()))
    return {k: cam.get(k) for k in CAM_KEYS}, d


pose_rows, meta_v1, meta_v2 = [], {}, {}
for it in tqdm(ITEMS, desc="poses"):
    fr = frame_id(it[0])
    c1, d1 = camera(V1_DATASET / f"frame_{fr}.json")
    c2, d2 = camera(V2_DATASET / f"frame_{fr}.json")
    meta_v1[fr], meta_v2[fr] = d1, d2
    pose_rows.append({"frame": fr, "split": it[3], "same_camera": c1 == c2, "same_material_seed": d1.get("materials", {}).get("seed") == d2.get("materials", {}).get("seed"),
                      "v1_scene": d1["dataset_contract"].get("scene_version"), "v2_scene": d2["dataset_contract"].get("scene_version"),
                      **{f"cam_{k}": c1.get(k) for k in ("azimuth_deg", "elevation_deg", "distance")}})
poses = pd.DataFrame(pose_rows).set_index("frame")
poses.to_csv(ATTEMPT_ROOT / "pose_identity.csv")
mismatch = poses.index[~poses.same_camera].tolist()
print(f"camera identical on {int(poses.same_camera.sum())}/{len(poses)} frames; material seed identical on {int(poses.same_material_seed.sum())}; "
      f"scene versions {sorted(poses.v1_scene.unique())} -> {sorted(poses.v2_scene.unique())}")
if mismatch:
    raise RuntimeError(f"{len(mismatch)} frames differ in camera between v1 and v2, first {mismatch[:10]}; the paired design does not hold")

# %% [markdown]
# ## 4. Content-Floor Failures
# The nominal validator failed 27 v1 frames and 193 v2 frames for RT RGB below the inherited 0.5% non-black floor. On identical poses, a frame that is black only in v2 is a lighting or material effect of the rebuild, not a pose-sampling effect. The list is written out for Yi-wei and Group 1.

# %%
# Intersect the failure sets and characterize the frames that fail only in v2.
def failures(path):
    """Return the frame ids a nominal report failed."""
    n = json.loads(Path(path).read_text())
    return {m.group(1) for f in n["failures"] for m in [re.match(r"(\d{4}):", f)] if m}


F1, F2 = failures(V1_NOMINAL), failures(V2_NOMINAL)
NEW_BLACK = sorted(F2 - F1)
print(f"v1 failures {len(F1)}, v2 failures {len(F2)}, overlap {len(F1 & F2)}, v2-only {len(NEW_BLACK)}, v1-only {len(F1 - F2)}")
all_ids = sorted(meta_v1)
cf = pd.DataFrame([{"frame": fr, "v2_only_black": fr in F2 - F1, "both_black": fr in F1 & F2,
                    **{k: v for k, v in PB.frame_knobs(str(V1_DATASET / f"rgb_rt_{fr}.png")).items() if k.startswith("cam_") or k == "material_seed"}}
                   for fr in all_ids]).set_index("frame")
cf["split"] = poses.split
cf.to_csv(ATTEMPT_ROOT / "content_floor_frames.csv")
(ATTEMPT_ROOT / "v2_only_black_frames.txt").write_text("\n".join(NEW_BLACK) + "\n")
groups = {"v2-only black": cf[cf.v2_only_black], "black in both": cf[cf.both_black], "not black": cf[~cf.v2_only_black & ~cf.both_black]}
summary_cf = pd.DataFrame({g: d[["cam_azimuth_deg", "cam_elevation_deg", "cam_distance"]].describe().loc[["count", "mean", "min", "50%", "max"]].stack() for g, d in groups.items()})
display(summary_cf.round(2))
print(f"v2-only black frames by split: {cf[cf.v2_only_black].split.value_counts().to_dict()}; list written to {ATTEMPT_ROOT / 'v2_only_black_frames.txt'}")

# %%
# Plot where the v2-only failures sit in camera azimuth and elevation, against all frames.
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(cf.cam_azimuth_deg, cf.cam_elevation_deg, s=3, color="#555555", label="all frames")
ax.scatter(groups["black in both"].cam_azimuth_deg, groups["black in both"].cam_elevation_deg, s=14, color="#4aa3df", label="black in v1 and v2")
ax.scatter(groups["v2-only black"].cam_azimuth_deg, groups["v2-only black"].cam_elevation_deg, s=14, color="#ff6b6b", label="black only in v2")
ax.set_xlabel("camera azimuth (deg)"); ax.set_ylabel("camera elevation (deg)")
ax.set_title("Content-floor failures on identical poses: v1.1 against v2")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "content_floor_poses.png")
plt.show()
(FIGURES / "content_floor_poses.sidecar.json").write_text(json.dumps({"source": "content_floor_frames.csv"}))

# %%
# Show the same pose rendered by both versions for a few frames that are black only in v2.
def thumb(path):
    """Return a downscaled RGB thumbnail."""
    im = Image.open(path).convert("RGB")
    return im.resize((THUMB_W, round(THUMB_W * im.height / im.width)))


show = NEW_BLACK[:6]
if show:
    fig, axes = plt.subplots(2, len(show), figsize=(2.6 * len(show), 3.4))
    for j, fr in enumerate(show):
        axes[0, j].imshow(thumb(V1_DATASET / f"rgb_rt_{fr}.png")); axes[0, j].set_title(f"v1.1 frame {fr}", fontsize=8)
        axes[1, j].imshow(thumb(V2_DATASET / f"rgb_rt_{fr}.png")); axes[1, j].set_title("v2, same pose", fontsize=8)
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle("RT frames that pass the content floor in v1.1 and fail it in v2", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "content_floor_examples.png")
    plt.show()
    (FIGURES / "content_floor_examples.sidecar.json").write_text(json.dumps({"frames": show}))

# %% [markdown]
# ## 5. Label Vocabulary
# The v2 sidecars carry the v2 contract's class names. Each name is resolved through the trainer's alias map exactly as training resolved v1 names; any name that falls to background would silently depress v2 scores, so it is listed here rather than discovered in a result.

# %%
# Resolve the class vocabulary of both versions through the trainer and compare.
def vocabulary(dataset, ids):
    """Return the set of raw class names in the sidecars of the given frames."""
    names = set()
    for fr in ids:
        for info in PB._label_entries(str(dataset / f"segmentation_classes_{fr}.json")).values():
            names.add(info.get("class", "background") if isinstance(info, dict) else str(info))
    return names


ids_for_vocab = TEST_IDS if MAX_FRAMES else all_ids
voc1, voc2 = vocabulary(V1_DATASET, ids_for_vocab), vocabulary(V2_DATASET, ids_for_vocab)
PB._UNRESOLVED.clear(); PB._AMBIGUOUS.clear()
id2name = {v: k for k, v in PB.NAME2ID.items()}
rows = []
for name in sorted(voc1 | voc2):
    cid = PB.resolve_class(name)
    rows.append({"raw_class": name, "in_v1": name in voc1, "in_v2": name in voc2, "resolved_to": id2name.get(cid, cid), "unresolved": name in PB._UNRESOLVED})
vocab = pd.DataFrame(rows).set_index("raw_class")
vocab.to_csv(ATTEMPT_ROOT / "label_vocabulary.csv")
display(vocab)
unresolved_v2 = vocab[vocab.in_v2 & vocab.unresolved].index.tolist()
print(f"v1 names {len(voc1)}, v2 names {len(voc2)}, shared {len(voc1 & voc2)}; unresolved in v2: {unresolved_v2 or 'none'}")
if unresolved_v2:
    print("WARNING: these v2 names fall to background under the frozen alias map; v2 scores below are conditional on that mapping")

# %% [markdown]
# #### 5.2 Label Identity
# Same pose and same vocabulary do not make the same labels. The two label maps of each paired test frame are decoded through the trainer's alias map and cross-tabulated pixel by pixel: the diagonal is agreement, every off-diagonal cell is a pixel the two scene versions label differently. A large cell means the paired score difference below mixes a render change with a label change, and says which.

# %%
# Cross-tabulate v1 against v2 labels on every paired test frame.
label_ids = sorted(id2name)
LABEL_FRAMES = [it for it in TEST if frame_id(it[0]) not in F1 | F2]
gt_conf = np.zeros((PB.NUM_CLASSES, PB.NUM_CLASSES), dtype=np.int64)
for rgb, seg, lab, _ in tqdm(LABEL_FRAMES, desc="labels"):
    a = PB.colors_to_ids(np.asarray(Image.open(seg).convert("RGB")), PB.color_map(lab))
    b = PB.colors_to_ids(np.asarray(Image.open(to_v2(seg)).convert("RGB")), PB.color_map(to_v2(lab)))
    gt_conf += np.bincount(a.astype(np.int64).ravel() * PB.NUM_CLASSES + b.astype(np.int64).ravel(), minlength=PB.NUM_CLASSES ** 2).reshape(PB.NUM_CLASSES, PB.NUM_CLASSES)
gt = pd.DataFrame(gt_conf, index=[f"v1:{id2name[i]}" for i in label_ids], columns=[f"v2:{id2name[i]}" for i in label_ids])
gt.to_csv(ATTEMPT_ROOT / "label_identity_confusion.csv")
total_px = gt_conf.sum()
changed = total_px - np.trace(gt_conf)
share = pd.DataFrame({"v1_share": gt_conf.sum(1) / total_px, "v2_share": gt_conf.sum(0) / total_px}, index=[id2name[i] for i in label_ids])
share["relabelled_from_v1"] = 1 - np.diag(gt_conf) / np.maximum(gt_conf.sum(1), 1)
display(share.round(5))
offdiag = [(id2name[i], id2name[j], gt_conf[i, j] / total_px) for i in label_ids for j in label_ids if i != j and gt_conf[i, j] > 0]
offdiag = sorted(offdiag, key=lambda t: -t[2])[:8]
print(f"{changed / total_px:.4%} of pixels carry a different class in v2 than in v1.1 ({len(LABEL_FRAMES)} paired test frames)")
for a_, b_, s in offdiag:
    print(f"   v1 {a_:12s} -> v2 {b_:12s}: {s:.4%} of pixels")
RELABELLED_FRAC = float(changed / total_px)

# %% [markdown]
# ## 6. Paired Scoring
# Each frozen checkpoint scores the same test poses rendered by v1.1 and by v2, fp32 and at label resolution through the shared scorer. Frames black in either version are excluded from the pair and reported separately. The per-frame difference (v2 minus v1) is summarized per seed and over seeds; per-class IoU is pooled per version.

# %%
# Score every seed on both versions and keep per-frame confusions.
def load_net(seed):
    """Load one frozen checkpoint onto the GPU."""
    net = PB.UNet(PB.NUM_CLASSES).cuda()
    net.load_state_dict(torch.load(CHECKPOINTS[seed], map_location="cuda"))
    return net.eval()


def score(net, items):
    """Per-frame confusions in item order, scored like the trainer's evaluate()."""
    loader = torch.utils.data.DataLoader(PB.SegDS(items, native=True), batch_size=1, num_workers=WORKERS, pin_memory=True)
    confs = []
    with torch.no_grad():
        for x, y in loader:
            logits = net(x.cuda())
            if logits.shape[-2:] != y.shape[-2:]:
                logits = torch.nn.functional.interpolate(logits.float(), size=tuple(y.shape[-2:]), mode="bilinear", align_corners=False)
            confs.append(M.Confusion(PB.NUM_CLASSES).update(logits.argmax(1).cpu().numpy()[0], y.numpy()[0]))
    return confs


PAIRED = [it for it in TEST if frame_id(it[0]) not in F1 | F2]
EXCLUDED = [frame_id(it[0]) for it in TEST if frame_id(it[0]) in F1 | F2]
V1_ITEMS = PAIRED
V2_ITEMS = [(to_v2(r), to_v2(s), to_v2(l), sp) for r, s, l, sp in PAIRED]
print(f"{len(PAIRED)} paired test frames; {len(EXCLUDED)} excluded as black in v1 or v2: {EXCLUDED[:12]}{'...' if len(EXCLUDED) > 12 else ''}")
CONFS = {}
for seed in SEEDS:
    net = load_net(seed)
    for ver, items in (("v1", V1_ITEMS), ("v2", V2_ITEMS)):
        CONFS[(seed, ver)] = score(net, items)
        print(f"seed {seed} {ver}: scored {len(items)} frames")
    del net
    torch.cuda.empty_cache()

# %%
# Summarize mIoU_core per seed and version, the paired per-frame delta, and per-class IoU.
def miou_core(conf):
    """mIoU over the core classes for one confusion, or NaN when no core class is present."""
    v = M.summarize(conf, id2name, PB.CORE_CLASSES)["mIoU_core"]
    return float("nan") if v is None else v


per_seed, frame_rows = [], []
for seed in SEEDS:
    c1, c2 = CONFS[(seed, "v1")], CONFS[(seed, "v2")]
    tot1, tot2 = M.Confusion(PB.NUM_CLASSES), M.Confusion(PB.NUM_CLASSES)
    for a, b in zip(c1, c2):
        tot1.merge(a); tot2.merge(b)
    s1, s2 = M.summarize(tot1, id2name, PB.CORE_CLASSES), M.summarize(tot2, id2name, PB.CORE_CLASSES)
    deltas = [miou_core(b) - miou_core(a) for a, b in zip(c1, c2)]
    deltas_ok = [d for d in deltas if d == d]
    disp = M.dispersion(deltas_ok, label="per_frame_delta_v2_minus_v1")
    per_seed.append({"seed": seed, "v1_mIoU_core": s1["mIoU_core"], "v2_mIoU_core": s2["mIoU_core"], "pooled_delta": s2["mIoU_core"] - s1["mIoU_core"],
                     "paired_delta_mean": disp["mean"], "paired_delta_ci_lo": disp["lo"], "paired_delta_ci_hi": disp["hi"], "n_paired": len(deltas_ok),
                     **{f"v1_{k}": v["IoU"] for k, v in s1["per_class"].items()}, **{f"v2_{k}": v["IoU"] for k, v in s2["per_class"].items()}})
    for it, a, b, d in zip(PAIRED, c1, c2, deltas):
        frame_rows.append({"frame": frame_id(it[0]), "seed": seed, "v1_mIoU_core": miou_core(a), "v2_mIoU_core": miou_core(b), "delta": d,
                           **{f"v1_{k}": v["IoU"] for k, v in M.summarize(a, id2name, PB.CORE_CLASSES)["per_class"].items()},
                           **{f"v2_{k}": v["IoU"] for k, v in M.summarize(b, id2name, PB.CORE_CLASSES)["per_class"].items()}})
seed_df = pd.DataFrame(per_seed).set_index("seed")
frames_df = pd.DataFrame(frame_rows)
seed_df.to_csv(ATTEMPT_ROOT / "cross_version_per_seed.csv")
frames_df.to_csv(ATTEMPT_ROOT / "cross_version_per_frame.csv", index=False)
display(seed_df[["v1_mIoU_core", "v2_mIoU_core", "pooled_delta", "paired_delta_mean", "paired_delta_ci_lo", "paired_delta_ci_hi", "n_paired"]].round(4))
classes = sorted({c[3:] for c in seed_df.columns if c.startswith("v1_") and c != "v1_mIoU_core"})
class_tbl = pd.DataFrame({"v1_mean": [seed_df[f"v1_{c}"].mean() for c in classes], "v2_mean": [seed_df[f"v2_{c}"].mean() for c in classes]}, index=classes)
class_tbl["delta"] = class_tbl.v2_mean - class_tbl.v1_mean
class_tbl["core"] = class_tbl.index.isin(PB.CORE_CLASSES)
class_tbl.to_csv(ATTEMPT_ROOT / "cross_version_per_class.csv")
display(class_tbl.round(4))
over_seeds = M.dispersion(seed_df.pooled_delta.tolist(), label="pooled_delta_over_seeds")
V1_MEAN, V2_MEAN = float(seed_df.v1_mIoU_core.mean()), float(seed_df.v2_mIoU_core.mean())
print(f"test mIoU_core v1.1 {V1_MEAN:.4f} -> v2 {V2_MEAN:.4f} (mean over {len(SEEDS)} seeds); pooled delta {over_seeds['mean']:+.4f} "
      f"[{over_seeds['lo']:+.4f}, {over_seeds['hi']:+.4f}] over seeds; paired per-frame CI per seed in the table")

# %%
# Plot per-class IoU under both versions and the per-frame delta distribution.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
x = np.arange(len(classes))
axes[0].bar(x - 0.2, class_tbl.v1_mean, 0.4, color="#4aa3df", label="v1.1")
axes[0].bar(x + 0.2, class_tbl.v2_mean, 0.4, color="#76b900", label="v2")
axes[0].set_xticks(x, [c + ("*" if c in PB.CORE_CLASSES else "") for c in classes], rotation=45, ha="right", fontsize=8)
axes[0].set_ylabel("IoU, mean over seeds"); axes[0].set_title("Per-class IoU on identical test poses (* core)"); axes[0].legend(fontsize=8)
axes[1].hist(frames_df.delta.dropna(), bins=40, color="#76b900")
axes[1].axvline(0, color="#e8e8e8", lw=0.8)
axes[1].set_xlabel("per-frame mIoU_core, v2 minus v1.1"); axes[1].set_title("Paired per-frame difference, all seeds")
fig.tight_layout()
fig.savefig(FIGURES / "cross_version_scores.png")
plt.show()
(FIGURES / "cross_version_scores.sidecar.json").write_text(json.dumps({"source": ["cross_version_per_class.csv", "cross_version_per_frame.csv"]}))

# %% [markdown]
# ## 7. Slices
# Per-frame scores grouped by camera azimuth, elevation and standoff distance (G2-06.7). A bin is reported when it holds at least `SLICE_MIN_N` frames and flagged when its mIoU_core is more than `SLICE_FLAG_DROP` below the version's overall mean, or when the v2 minus v1 difference in the bin is more negative than that.

# %%
# Build the slice table on both versions.
knobs = cf[["cam_azimuth_deg", "cam_elevation_deg", "cam_distance"]]
fd = frames_df.join(knobs, on="frame")
fd["azimuth_bin"] = pd.cut(fd.cam_azimuth_deg, bins=8, include_lowest=True).astype(str)  # the generator's azimuth range, not an assumed 0-360
fd["elevation_bin"] = pd.cut(fd.cam_elevation_deg, bins=[-90, -45, -15, 15, 45, 90], include_lowest=True).astype(str)
fd["distance_bin"] = pd.qcut(fd.cam_distance, q=4, duplicates="drop").astype(str)
slice_rows = []
for dim in ("azimuth_bin", "elevation_bin", "distance_bin"):
    for b, g in fd.groupby(dim):
        n = g.frame.nunique()
        if n < SLICE_MIN_N:
            continue
        r = {"dimension": dim, "bin": b, "n_frames": n, "v1_mIoU_core": g.v1_mIoU_core.mean(), "v2_mIoU_core": g.v2_mIoU_core.mean(), "delta": g.delta.mean()}
        r["flag_v1"] = r["v1_mIoU_core"] < fd.v1_mIoU_core.mean() - SLICE_FLAG_DROP
        r["flag_v2"] = r["v2_mIoU_core"] < fd.v2_mIoU_core.mean() - SLICE_FLAG_DROP
        r["flag_delta"] = r["delta"] < -SLICE_FLAG_DROP
        slice_rows.append(r)
slices = pd.DataFrame(slice_rows)
slices.to_csv(ATTEMPT_ROOT / "slices.csv", index=False)
display(slices.round(4))
flagged = slices[slices.flag_v1 | slices.flag_v2 | slices.flag_delta]
print(f"{len(slices)} bins with n>={SLICE_MIN_N}; {len(flagged)} flagged (drop > {SLICE_FLAG_DROP}): "
      f"{[(r.dimension, r.bin) for r in flagged.itertuples()]}")

# %% [markdown]
# ## 8. Worst Frames
# For each core class, the frames where the v2 render scores worst (mean over seeds), with the v1.1 and v2 RGB, the label and the v2 prediction of seed 1. These are the atlas candidates for G2-06.7; the shared-error mask against the appearance probe follows once the RF probe exists.

# %%
# Rank frames per core class and render the atlas.
mean_frames = frames_df.groupby("frame").mean(numeric_only=True)
atlas_rows = []
for c in PB.CORE_CLASSES:
    col = f"v2_{c}"
    if col not in mean_frames:
        continue
    worst = mean_frames[col].dropna().nsmallest(WORST_PER_CLASS)
    for fr, v in worst.items():
        atlas_rows.append({"core_class": c, "frame": fr, "v2_IoU": v, "v1_IoU": mean_frames.loc[fr, f"v1_{c}"], "v2_mIoU_core": mean_frames.loc[fr, "v2_mIoU_core"]})
atlas = pd.DataFrame(atlas_rows)
atlas.to_csv(ATTEMPT_ROOT / "worst_frames.csv", index=False)
display(atlas.round(4))
net = load_net(SEEDS[0])
palette = plt.get_cmap("tab10", PB.NUM_CLASSES)
for c in PB.CORE_CLASSES:
    sel = atlas[atlas.core_class == c].head(4 if FULL else 2)
    if sel.empty:
        continue
    fig, axes = plt.subplots(len(sel), 4, figsize=(12, 2.4 * len(sel)), squeeze=False)
    for i, r in enumerate(sel.itertuples()):
        v2_item = (to_v2(f"rgb_rt_{r.frame}.png"), to_v2(f"semantic_segmentation_{r.frame}.png"), to_v2(f"segmentation_classes_{r.frame}.json"), "test")
        x, y = PB.SegDS([v2_item], native=True)[0]
        with torch.no_grad():
            pred = net(x[None].cuda()).argmax(1).cpu().numpy()[0]
        axes[i, 0].imshow(thumb(V1_DATASET / f"rgb_rt_{r.frame}.png")); axes[i, 0].set_title(f"v1.1 {r.frame}  IoU {r.v1_IoU:.2f}", fontsize=8)
        axes[i, 1].imshow(thumb(V2_DATASET / f"rgb_rt_{r.frame}.png")); axes[i, 1].set_title(f"v2  IoU {r.v2_IoU:.2f}", fontsize=8)
        axes[i, 2].imshow(y.numpy()[::4, ::4], cmap=palette, vmin=0, vmax=PB.NUM_CLASSES - 1, interpolation="nearest"); axes[i, 2].set_title("label", fontsize=8)
        axes[i, 3].imshow(pred[::4, ::4], cmap=palette, vmin=0, vmax=PB.NUM_CLASSES - 1, interpolation="nearest"); axes[i, 3].set_title(f"v2 prediction, seed {SEEDS[0]}", fontsize=8)
        for a in axes[i]:
            a.axis("off")
    fig.suptitle(f"Worst v2 frames for core class {c}", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / f"worst_{c}.png")
    plt.show()
    (FIGURES / f"worst_{c}.sidecar.json").write_text(json.dumps({"source": "worst_frames.csv", "frames": sel.frame.tolist()}))
del net
torch.cuda.empty_cache()

# %% [markdown]
# ## 9. Summary

# %%
# Assemble the key numbers and the artifact paths.
summary = {
    "run_mode": RUN_MODE, "v1_dataset": str(V1_DATASET), "v2_dataset": str(V2_DATASET), "splits": SPLITS, "splits_sha256": SPLITS_SHA256,
    "split_scope": "frame-level within one scene configuration (D-chuang-010); v2 is a working dataset, not an accepted release",
    "frames_indexed": len(ITEMS), "test_frames": len(TEST), "paired_test_frames": len(PAIRED), "excluded_black_test_frames": len(EXCLUDED),
    "camera_identical_frames": int(poses.same_camera.sum()), "v1_content_floor_failures": len(F1), "v2_content_floor_failures": len(F2),
    "v2_only_black_frames": len(NEW_BLACK), "v2_unresolved_class_names": unresolved_v2, "relabelled_pixel_fraction": round(RELABELLED_FRAC, 5),
    "largest_relabels": [f"{a_}->{b_}:{s:.4%}" for a_, b_, s in offdiag[:4]],
    "seeds": SEEDS, "checkpoint_sha256": {str(s): h for s, h in CKPT_SHA256.items()}, "trainer_sha256": TRAINER_SHA256,
    "test_mIoU_core_v1_mean": round(V1_MEAN, 4), "test_mIoU_core_v2_mean": round(V2_MEAN, 4),
    "pooled_delta_over_seeds": {k: round(over_seeds[k], 4) for k in ("mean", "sd", "lo", "hi")},
    "per_class_delta": {c: round(float(class_tbl.loc[c, "delta"]), 4) for c in classes},
    "flagged_slices": [f"{r.dimension}={r.bin}" for r in flagged.itertuples()],
    "elapsed_s": round((datetime.now(timezone.utc) - STARTED).total_seconds(), 1),
}
display(pd.DataFrame.from_dict({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in summary.items()}, orient="index", columns=["value"]))
(ATTEMPT_ROOT / f"summary_{RUN_MODE}.json").write_text(json.dumps(summary, indent=1))
print(f"Summary written to {ATTEMPT_ROOT / f'summary_{RUN_MODE}.json'}; tables: {sorted(p.name for p in ATTEMPT_ROOT.glob('*.csv'))}; figures: {sorted(p.name for p in FIGURES.glob('*.png'))}")
print(f"Finished {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
if RUN_MODE == "test":
    print("TEST MODE: structural check only, not evidence")
