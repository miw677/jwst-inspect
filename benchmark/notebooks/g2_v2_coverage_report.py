# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # G2-05 / G2-19 data diagnostics on scene v2: view coverage, pixel support and randomization
#
# The v2 perception results (records/g2_v2_recipe_13725_13875, D-cseo-007) clear the 0.60 core floor but show three
# data-side symptoms: a framing shortcut (shuffled labels still score 0.375 on sunshield), three classes that barely
# learn (antenna, sensor, solar array), and a Roman transfer near zero. This notebook turns the dataset we already have
# into the evidence the generator owners need (G2-05 "every release reports coverage and missing bins", G2-19
# "measure projected pixels across standoff and view"). It trains nothing and reads only published or sealed inputs.
#
# Outputs under `G2COV_OUT`: per-class view-bin coverage, empty/thin bins, per-frame pixel support for every frame,
# IoU against pixel support on the test split, the illumination/material randomization check, figures, a summary
# and an auto-generated rendering request.

# %%
import json, os, glob, platform, datetime, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

STARTED = datetime.datetime.now(datetime.timezone.utc)
DATASET = Path(os.environ.get("G2COV_DATASET", "<set G2COV_DATASET: the v2 scene_check dataset root>"))
SPLITS = Path(os.environ.get("G2COV_SPLITS", "/data/groups/benchmark/records/b6_split_10k_1080p_8470/splits.json"))
PROBES = Path(os.environ.get("G2COV_PROBES", "/data/groups/benchmark/records/g2_v2_recipe_13725_13875/probes_recipe_cosine_classweights"))
OUT = Path(os.environ.get("G2COV_OUT", "<set G2COV_OUT>"))
WORKERS = int(os.environ.get("G2COV_WORKERS", "16"))
LIMIT = int(os.environ.get("G2COV_LIMIT", "0"))          # >0: first N frames only (smoke test)
VISIBLE_PX = int(os.environ.get("G2COV_VISIBLE_PX", "64"))  # a class counts as present in a frame at or above this many pixels
THIN_FRAMES = int(os.environ.get("G2COV_THIN_FRAMES", "25"))  # a train view bin with fewer frames than this is "thin"
CLASSES = ["mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli"]
FLAGGED = ["antenna", "sensor", "solar_array"]
assert DATASET.is_dir(), f"G2COV_DATASET not a directory: {DATASET}"
OUT.mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)
print(f"Host: {platform.node()} job={os.environ.get('SLURM_JOB_ID', 'absent')} started={STARTED.isoformat(timespec='seconds')}")
print(f"dataset={DATASET}\nsplits={SPLITS}\nprobes={PROBES}\nout={OUT}")

# %% [markdown]
# ## 1. Camera pose and randomization per frame
# Every frame carries `frame_NNNN.json` with the camera's azimuth, elevation and target-relative distance, the
# `lights` block and the material-binding scope. Pose bins: azimuth 8 x 45 deg, elevation 4 x 20 deg over the sampled
# range, distance 3 equal-width bins over the sampled range.

# %%
splits = json.load(open(SPLITS))
frame_files = sorted(glob.glob(str(DATASET / "frame_*.json")))
if LIMIT: frame_files = frame_files[:LIMIT]

def read_pose(path):
    d = json.load(open(path)); cam = next(iter(d["cameras"].values()))
    fid = f"{int(d['frame_id']):04d}"
    return dict(frame=fid, split=splits.get(fid), azimuth=cam["azimuth_deg"], elevation=cam["elevation_deg"],
                distance=cam["distance"], distance_scale=cam.get("distance_scale"),
                lights_randomized=bool(d.get("lights")), material_scope=(d.get("material_bindings") or {}).get("scope"),
                renderer_mode=(d.get("experiment") or {}).get("renderer_mode"))

with Pool(WORKERS) as p: pose = pd.DataFrame(p.map(read_pose, frame_files, chunksize=64))
pose = pose[pose.split.notna()].copy()
az_edges = np.arange(-180, 181, 45); el_edges = np.array([-40, -20, 0, 20, 45]);
d_edges = np.linspace(np.floor(pose.distance.min()), np.ceil(pose.distance.max()), 4)
pose["az_bin"] = pd.cut(pose.azimuth, az_edges); pose["el_bin"] = pd.cut(pose.elevation, el_edges); pose["dist_bin"] = pd.cut(pose.distance, d_edges)
print(pose.split.value_counts().to_dict())
print(pose[["azimuth", "elevation", "distance", "distance_scale"]].describe().round(2))
rand = {"frames": int(len(pose)), "frames_with_randomized_lights": int(pose.lights_randomized.sum()),
        "material_scope": pose.material_scope.value_counts().to_dict(), "renderer_mode": pose.renderer_mode.value_counts().to_dict(),
        "elevation_deg_range": [round(float(pose.elevation.min()), 1), round(float(pose.elevation.max()), 1)],
        "distance_m_range": [round(float(pose.distance.min()), 1), round(float(pose.distance.max()), 1)]}
json.dump(rand, open(OUT / "randomization_check.json", "w"), indent=1); print(json.dumps(rand, indent=1))

# %% [markdown]
# ## 2. Pixel support per class per frame (all frames)
# The colorized semantic PNG plus its per-frame `segmentation_classes_NNNN.json` give the Group 2 mask class of every
# colour; pixels per class per frame are the "projected size" G2-19 asks for, before any model is involved.

# %%
def support(fid):
    seg = np.asarray(Image.open(DATASET / f"semantic_segmentation_{fid}.png").convert("RGBA"))
    table = json.load(open(DATASET / f"segmentation_classes_{fid}.json"))["classes"]
    key = seg[..., 0].astype(np.uint32) << 24 | seg[..., 1].astype(np.uint32) << 16 | seg[..., 2].astype(np.uint32) << 8 | seg[..., 3]
    vals, counts = np.unique(key, return_counts=True)
    out = collections.Counter()
    for v, n in zip(vals.tolist(), counts.tolist()):
        rgba = f"({v >> 24}, {(v >> 16) & 255}, {(v >> 8) & 255}, {v & 255})"
        cls = (table.get(rgba) or {}).get("group2_mask")
        if cls: out[cls] += n
    row = {"frame": fid}; row.update({f"px_{c}": out.get(c, 0) for c in CLASSES}); row["px_object"] = sum(out.values()); return row

with Pool(WORKERS) as p: sup = pd.DataFrame(p.map(support, pose.frame.tolist(), chunksize=32))
df = pose.merge(sup, on="frame"); df.to_csv(OUT / "frame_pose_support.csv", index=False)
pres = pd.DataFrame({c: (df[f"px_{c}"] >= VISIBLE_PX) for c in CLASSES}); pres["split"] = df.split.values
print(f"frames with class present (>= {VISIBLE_PX} px), by split:"); print(pres.groupby("split").mean().round(3).T)
print("median pixels per class when present:"); print(pd.Series({c: int(df.loc[df[f'px_{c}'] >= VISIBLE_PX, f'px_{c}'].median()) if (df[f'px_{c}'] >= VISIBLE_PX).any() else 0 for c in CLASSES}))

# %% [markdown]
# ## 3. Per-class, per-view-bin coverage (G2-05 missing-bins report)

# %%
rows = []
for (sp, a, e, d), g in df.groupby(["split", "az_bin", "el_bin", "dist_bin"], observed=False):
    r = {"split": sp, "az_bin": str(a), "el_bin": str(e), "dist_bin": str(d), "n_frames": len(g)}
    r.update({f"n_{c}": int((g[f"px_{c}"] >= VISIBLE_PX).sum()) for c in CLASSES}); rows.append(r)
cov = pd.DataFrame(rows); cov.to_csv(OUT / "coverage_bins.csv", index=False)
train = cov[cov.split == "train"]
n_bins = len(train); uniform = len(df[df.split == "train"]) / n_bins
empty = train[train.n_frames == 0]; thin = train[(train.n_frames > 0) & (train.n_frames < THIN_FRAMES)]
print(f"train view bins: {n_bins} (uniform would be {uniform:.0f} frames each); empty={len(empty)} thin(<{THIN_FRAMES})={len(thin)}")
gaps = train.melt(id_vars=["az_bin", "el_bin", "dist_bin", "n_frames"], value_vars=[f"n_{c}" for c in CLASSES], var_name="cls", value_name="n_visible")
gaps["cls"] = gaps.cls.str[2:]; gaps = gaps[gaps.n_visible < THIN_FRAMES].sort_values(["cls", "n_visible"])
gaps.to_csv(OUT / "empty_thin_bins.csv", index=False)
print("train bins per class with fewer than", THIN_FRAMES, "frames showing the class:"); print(gaps.groupby("cls").size().reindex(CLASSES).fillna(0).astype(int))

# coverage heatmaps azimuth x elevation (summed over distance), one per class
fig, axes = plt.subplots(2, 4, figsize=(18, 7), constrained_layout=True)
piv_all = df[df.split == "train"].groupby(["el_bin", "az_bin"], observed=False).size().unstack()
for ax, c in zip(axes.ravel(), CLASSES):
    piv = df[(df.split == "train") & (df[f"px_{c}"] >= VISIBLE_PX)].groupby(["el_bin", "az_bin"], observed=False).size().unstack().reindex_like(piv_all).fillna(0)
    im = ax.imshow(piv.values, origin="lower", cmap="viridis", aspect="auto"); ax.set_title(f"{c}: train frames with class visible")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f"{int(i.left)}" for i in piv.columns], fontsize=7); ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([f"{int(i.left)}..{int(i.right)}" for i in piv.index], fontsize=7)
    ax.set_xlabel("azimuth bin start (deg)"); ax.set_ylabel("elevation (deg)"); fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(OUT / "figures" / "coverage_az_el_by_class.png", dpi=110); plt.close(fig)

# %% [markdown]
# ## 4. IoU against pixel support on the test split (G2-19 detectability bins)
# The sealed probes run scored the adopted recipe (DeepLabV3-R50 seed 1) per frame and per class on the test split.
# Joining its per-class IoU with pixel support shows where each class starts to be learnable, and whether the three
# weak classes fail for lack of pixels or for some other reason.

# %%
ppf = pd.read_csv(PROBES / "probe_per_frame.csv", dtype={"frame": str})
ppf["frame"] = ppf.frame.str.zfill(4)
test = df[df.split == "test"].merge(ppf, on="frame", how="inner"); print(f"test frames joined: {len(test)} of {int((df.split=='test').sum())}")
edges = [0, 64, 256, 1024, 4096, 16384, 65536, 262144, 10**8]
labels = ["<64", "64-256", "256-1k", "1k-4k", "4k-16k", "16k-64k", "64k-256k", ">256k"]
rows = []
for c in CLASSES:
    col = f"seed1_{c}"
    if col not in test: continue
    t = test[[f"px_{c}", col]].dropna(); t = t[t[f"px_{c}"] > 0]
    t["bin"] = pd.cut(t[f"px_{c}"], edges, labels=labels, right=False)
    for b, g in t.groupby("bin", observed=True):
        rows.append({"cls": c, "support_bin": str(b), "n_frames": len(g), "median_iou": round(g[col].median(), 3), "mean_iou": round(g[col].mean(), 3), "frac_iou_ge_0_5": round((g[col] >= 0.5).mean(), 3)})
ibs = pd.DataFrame(rows); ibs.to_csv(OUT / "iou_by_support.csv", index=False)
thr = []
for c in CLASSES:
    s = ibs[ibs.cls == c]; ok = s[(s.median_iou >= 0.5) & (s.n_frames >= 10)]
    thr.append({"cls": c, "first_bin_median_iou_ge_0_5": ok.support_bin.iloc[0] if len(ok) else "never",
                "test_frames_present": int((test[f"px_{c}"] >= VISIBLE_PX).sum()), "test_median_px_when_present": int(test.loc[test[f"px_{c}"] >= VISIBLE_PX, f"px_{c}"].median()) if (test[f"px_{c}"] >= VISIBLE_PX).any() else 0,
                "test_frac_frames_below_1k_px": round(float(((test[f"px_{c}"] > 0) & (test[f"px_{c}"] < 1024)).mean()), 3)})
thr = pd.DataFrame(thr); thr.to_csv(OUT / "support_threshold.csv", index=False); print(thr.to_string(index=False))
print(ibs[ibs.cls.isin(FLAGGED)].to_string(index=False))

fig, axes = plt.subplots(2, 4, figsize=(18, 7), constrained_layout=True)
for ax, c in zip(axes.ravel(), CLASSES):
    s = ibs[ibs.cls == c]
    ax.bar(s.support_bin, s.median_iou, color=["tab:red" if c in FLAGGED else "tab:blue"] * len(s)); ax.axhline(0.5, ls="--", c="k", lw=0.8)
    for x, (n, y) in enumerate(zip(s.n_frames, s.median_iou)): ax.text(x, y + 0.02, str(n), ha="center", fontsize=7)
    ax.set_title(f"{c}: median IoU by pixel support (n frames)"); ax.set_ylim(0, 1.05); ax.tick_params(axis="x", labelrotation=45, labelsize=7)
fig.savefig(OUT / "figures" / "iou_by_support_by_class.png", dpi=110); plt.close(fig)

# %% [markdown]
# ## 5. Model IoU by view bin on the test split (where the framing shortcut bites)

# %%
rows = []
for c in CLASSES:
    col = f"seed1_{c}"
    for (a, e), g in test.groupby(["az_bin", "el_bin"], observed=False):
        gg = g[g[f"px_{c}"] >= VISIBLE_PX]
        if len(gg): rows.append({"cls": c, "az_bin": str(a), "el_bin": str(e), "n_frames": len(gg), "mean_iou": round(gg[col].mean(), 3), "train_frames_visible": int(((df.split == "train") & (df.az_bin == a) & (df.el_bin == e) & (df[f"px_{c}"] >= VISIBLE_PX)).sum())})
vb = pd.DataFrame(rows); vb.to_csv(OUT / "iou_by_view_bin.csv", index=False)
corr = {c: round(float(vb[vb.cls == c][["train_frames_visible", "mean_iou"]].corr().iloc[0, 1]), 3) for c in CLASSES if (vb.cls == c).sum() > 3}
print("Spearman-free sanity: Pearson r between train frames visible in a view bin and test IoU in that bin"); print(corr)
worst = vb[vb.n_frames >= 10].sort_values("mean_iou").groupby("cls").head(2).sort_values(["cls", "mean_iou"]); print(worst.to_string(index=False))

# %% [markdown]
# ## 6. Summary and rendering request

# %%
summary = {"started_utc": STARTED.isoformat(timespec="seconds"), "dataset": str(DATASET), "probes": str(PROBES), "frames": int(len(df)),
           "visible_px": VISIBLE_PX, "thin_frames": THIN_FRAMES, "randomization": rand,
           "train_view_bins": {"total": int(n_bins), "empty": int(len(empty)), "thin": int(len(thin)), "uniform_frames_per_bin": round(uniform, 1)},
           "class_bins_below_thin": gaps.groupby("cls").size().reindex(CLASSES).fillna(0).astype(int).to_dict(),
           "support_threshold": thr.set_index("cls").to_dict(orient="index"), "view_bin_corr": corr}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
lines = ["# Rendering request from the v2 perception diagnostics", "",
         f"Source: {len(df)} v2 frames, splits {SPLITS.name}, adopted-recipe probes {PROBES.name}. Class present = >= {VISIBLE_PX} px.", "",
         "## Randomization",
         f"- Frames with randomized lights: {rand['frames_with_randomized_lights']} of {rand['frames']}. Material scope: {rand['material_scope']}.",
         f"- Elevation sampled {rand['elevation_deg_range']} deg, distance {rand['distance_m_range']} m.", "",
         "## View coverage (train split)",
         f"- {n_bins} azimuth x elevation x distance bins; {len(empty)} empty, {len(thin)} with fewer than {THIN_FRAMES} frames (uniform would be {uniform:.0f})."]
for c in CLASSES:
    g = gaps[gaps.cls == c]
    if len(g): lines.append(f"- {c}: {len(g)} bins with fewer than {THIN_FRAMES} frames showing it; emptiest: " + "; ".join(f"az {r.az_bin} el {r.el_bin} d {r.dist_bin} ({r.n_visible})" for r in g.head(3).itertuples()))
lines += ["", "## Pixel support (test split, adopted recipe)"]
for r in thr.itertuples():
    lines.append(f"- {r.cls}: median IoU first reaches 0.5 at {r.first_bin_median_iou_ge_0_5} px; present in {r.test_frames_present} test frames, median {r.test_median_px_when_present} px, {r.test_frac_frames_below_1k_px:.0%} of frames under 1k px.")
lines += ["", "## Requests",
          "1. Fill the empty and thin view bins listed in empty_thin_bins.csv before the v0.2 freeze; report coverage per class per bin with the release (G2-05).",
          "2. Add closer standoffs or targeted frames so antenna, sensor and solar array exceed the pixel bin where their IoU first reaches 0.5 (support_threshold.csv), and declare that bin as the minimum detectable size (G2-19).",
          "3. Sample illumination and material parameters as declared physical ranges; the current release records none, so the models cannot be shown robust to either.",
          "4. Keep the hard negatives: frames where a class is present under the threshold stay in the set and are scored in their own size bin, not dropped."]
(OUT / "rendering_request.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
print(f"finished {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} wall={(datetime.datetime.now(datetime.timezone.utc)-STARTED).total_seconds():.0f}s")
