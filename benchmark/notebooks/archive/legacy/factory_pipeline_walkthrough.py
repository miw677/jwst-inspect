# %% [markdown]
# # Synthetic Data Factory Walkthrough
#
# Reads one already-finished output of `synthetic_data_factory` end to end: resolve
# which run, read its provenance manifests, inspect what landed on disk, look closely at
# a couple of sample frames, then summarize the dataset as a whole. Not an exhaustive
# dump of every frame, every field is either shown or it is checked and printed pass or
# fail. Defaults to `jwst_advanced_engineering.yaml`, the private stub scene the
# Factory has always rendered correctly; this is the run that established the
# pipeline works at all, before any Group 1 scene integration existed.
#
# `factory_group1_integration_walkthrough.py` is the companion notebook: it documents
# and re-verifies the adapter work that lets this same pipeline consume Group 1's real
# published scene instead of the stub, and shows the current state of that attempt.
# Point `FACTORY_CONFIG_NAME` / `FACTORY_RUN_DIR` at any other config's runs and this
# notebook reads those the same way; it is not stub-scene-specific by construction,
# only by default.
#
# This notebook only reads results. It never launches the Factory itself, so opening it
# never costs a GPU shard or a wait; generation runs separately through
# `slurm_generate_dataset.sh`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Parameters](#1-setup--parameters)
# - [2. Locate A Run](#2-locate-a-run)
# - [3. Provenance](#3-provenance)
# - [4. Dataset Inventory](#4-dataset-inventory)
# - [5. Sample Frame Walkthrough](#5-sample-frame-walkthrough)
# - [6. Dataset-Wide Summary](#6-dataset-wide-summary)
# - [7. Wrap-Up](#7-wrap-up)

# %% [markdown]
# ## 1. Setup & Parameters
#
# ### 1.1 Imports

# %%
# stdlib
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

# third-party
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from PIL import Image
from IPython.display import display

NOTEBOOK_STARTED = time.time()
SECTION_TIMINGS = []


def mark_section(name, started):
    """Record wall-clock for one section, for the timing plot in section 7."""
    elapsed = time.time() - started
    SECTION_TIMINGS.append((name, elapsed))
    print(f"[{name}] done in {elapsed:.1f}s")


print(
    f"host={platform.node()} python={platform.python_version()} "
    f"numpy={np.__version__} pandas={pd.__version__} started={datetime.now(timezone.utc).isoformat()}"
)

# %% [markdown]
# ### 1.2 Parameters
#
# Every knob below reads from the environment with the inline default shown.

# %%
# reproducibility
PROJECT_SEED = int(os.environ.get("PROJECT_SEED", "50"))
random.seed(PROJECT_SEED)
np.random.seed(PROJECT_SEED)

# where dev/test runs land, and the specific config whose runs this notebook reads
RUNS_ROOT = Path(os.environ.get("FACTORY_DEV_OUTPUT_ROOT", "/data/groups/benchmark/runs"))
CONFIG_NAME = os.environ.get("FACTORY_CONFIG_NAME", "jwst_advanced_engineering.yaml")

# set this to point the notebook at one specific run or publish directly,
# for example a --prod publish under /data/shared/datasets/<name>
RUN_DIR_OVERRIDE = os.environ.get("FACTORY_RUN_DIR", "")

# how many frames get the full side-by-side treatment in section 5
SAMPLE_FRAME_COUNT = int(os.environ.get("FACTORY_SAMPLE_FRAME_COUNT", "2"))

# policy this run is checked against, read live rather than assumed
EXPECTED_SCENE_SUBSTRING = os.environ.get("FACTORY_EXPECTED_SCENE_SUBSTRING", "/data/shared/assets/")

print(
    f"PROJECT_SEED={PROJECT_SEED} RUNS_ROOT={RUNS_ROOT} CONFIG_NAME={CONFIG_NAME} "
    f"RUN_DIR_OVERRIDE={RUN_DIR_OVERRIDE or '(none)'}"
)

# %% [markdown]
# ## 2. Locate A Run
#
# `RUN_DIR_OVERRIDE` wins if set. Otherwise this picks the most recently modified run
# under `RUNS_ROOT`. This notebook never submits a job itself; generation happens
# separately through `slurm_generate_dataset.sh`.

# %%
# resolve which run this notebook actually looks at
_section_started = time.time()

def has_frames(run_dir):
    """A run with a manifest but zero written frames is a crashed run, not a result."""
    return (run_dir / "run_manifest.json").exists() and any((run_dir / "dataset").glob("frame_*.json"))


if RUN_DIR_OVERRIDE:
    RUN_DIR = Path(RUN_DIR_OVERRIDE)
    print(f"using RUN_DIR_OVERRIDE: {RUN_DIR}")
    if not has_frames(RUN_DIR):
        raise FileNotFoundError(f"{RUN_DIR} has no run_manifest.json or zero frames, not a finished run")
else:
    candidates = [
        p for p in sorted(RUNS_ROOT.glob("experiments/*/runs/run_*"), key=lambda p: p.stat().st_mtime)
        if has_frames(p)
    ]

    if not candidates:
        raise FileNotFoundError(
            f"no finished runs under {RUNS_ROOT}; generate one with slurm_generate_dataset.sh first"
        )

    RUN_DIR = candidates[-1]
    print(f"resolved latest of {len(candidates)} finished run(s) under {RUNS_ROOT}: {RUN_DIR}")

print(f"RUN_DIR={RUN_DIR}")
mark_section("2. resolve run directory", _section_started)

# %% [markdown]
# ## 3. Provenance
#
# ### 3.1 Load The Manifests

# %%
# read run, experiment, and config provenance straight from disk
_section_started = time.time()

RUN_MANIFEST = json.loads((RUN_DIR / "run_manifest.json").read_text())

EXPERIMENT_DIR = Path(RUN_MANIFEST["experiment_directory"])
EXPERIMENT_MANIFEST = json.loads((EXPERIMENT_DIR / "experiment_manifest.json").read_text())

DATASET_DIR = Path(RUN_MANIFEST["dataset_directory"])

with open(EXPERIMENT_DIR / "config_snapshot.yaml") as f:
    CONFIG_SNAPSHOT = yaml.safe_load(f)

print(f"experiment_id={EXPERIMENT_MANIFEST['experiment_id']}")
print(f"run_id={RUN_MANIFEST['run_id']} created_utc={RUN_MANIFEST['created_utc']}")
print(f"config_sha256={RUN_MANIFEST['config_sha256'][:12]}... scene_sha256={RUN_MANIFEST['scene_sha256'][:12]}...")
print(f"dataset_directory={DATASET_DIR}")

mark_section("3.1 load manifests", _section_started)

# %% [markdown]
# ### 3.2 Policy Checks
#
# Checked against what actually landed in the manifest, not assumed from memory.

# %%
# live checks: project seed and scene source
_section_started = time.time()

run_seed = EXPERIMENT_MANIFEST["seed"]
scene_path = EXPERIMENT_MANIFEST["scene"]["path"]

checks = pd.DataFrame(
    [
        {
            "check": "seed matches project seed",
            "expected": PROJECT_SEED,
            "actual": run_seed,
            "pass": run_seed == PROJECT_SEED,
        },
        {
            "check": "scene is the published Group 1 asset",
            "expected": f"contains {EXPECTED_SCENE_SUBSTRING}",
            "actual": scene_path,
            "pass": EXPECTED_SCENE_SUBSTRING in scene_path,
        },
    ]
)

display(checks)

for _, row in checks.iterrows():
    status = "PASS" if row["pass"] else "FAIL"
    print(f"[{status}] {row['check']}: expected {row['expected']}, got {row['actual']}")

mark_section("3.2 policy checks", _section_started)

# %% [markdown]
# ## 4. Dataset Inventory
#
# ### 4.1 File Counts By Type

# %%
# every file in the dataset directory, grouped by artifact type
_section_started = time.time()

dataset_files = sorted(DATASET_DIR.glob("*"))

inventory = pd.DataFrame(
    [
        {
            "path": p,
            "artifact_type": p.stem.rsplit("_", 1)[0] if p.stem[-1].isdigit() else p.stem,
            "suffix": p.suffix,
            "mode": oct(p.stat().st_mode & 0o777),
            "bytes": p.stat().st_size,
        }
        for p in dataset_files
        if p.is_file()
    ]
)

print(f"{len(inventory)} files under {DATASET_DIR}")
display(inventory.groupby("artifact_type").agg(count=("path", "size"), mean_bytes=("bytes", "mean")))

fig, ax = plt.subplots(figsize=(8, 4))
inventory.groupby("artifact_type").size().sort_values().plot.barh(ax=ax)
ax.set_xlabel("file count")
ax.set_title(f"Dataset artifact counts, {DATASET_DIR.name}")
plt.tight_layout()
plt.show()

mark_section("4.1 file counts", _section_started)

# %% [markdown]
# ### 4.2 Permission Check
#
# Direct evidence for whether the team can actually read every artifact type, not just
# the ones that happened to come out right.

# %%
# flag anything not 0660, the mode every other artifact in this dataset uses
_section_started = time.time()

mode_by_type = inventory.groupby("artifact_type")["mode"].agg(lambda s: sorted(s.unique()))
display(mode_by_type)

outliers = inventory[inventory["mode"] != "0o660"]

if outliers.empty:
    print(f"all {len(inventory)} files are 0o660, group-readable")
else:
    print(f"WARNING: {len(outliers)} files are not 0o660:")
    display(outliers[["path", "mode"]])

mark_section("4.2 permission check", _section_started)

# %% [markdown]
# ## 5. Sample Frame Walkthrough
#
# ### 5.1 Pick Sample Frames
#
# `SAMPLE_FRAME_COUNT` frames spread evenly across the run, not the whole dataset.

# %%
# pick evenly spaced frame ids rather than showing every frame
_section_started = time.time()

frame_ids = sorted({
    int(p.stem.split("_")[-1])
    for p in DATASET_DIR.glob("frame_*.json")
})

step = max(1, len(frame_ids) // SAMPLE_FRAME_COUNT)
sample_ids = frame_ids[::step][:SAMPLE_FRAME_COUNT]

print(f"{len(frame_ids)} frames total, walking through {sample_ids}")
mark_section("5.1 pick sample frames", _section_started)

# %% [markdown]
# ### 5.2 Real-Time Vs Path-Traced Counterfactual Pair
#
# Same randomized state, same camera, same render product; only the renderer differs.
# That pairing is the mechanism the R2P comparison depends on.

# %%
# show the RT/PT pair side by side for each sample frame
_section_started = time.time()

for fid in sample_ids:
    pair = json.loads((DATASET_DIR / f"counterfactual_pair_{fid:04d}.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(Image.open(DATASET_DIR / f"rgb_rt_{fid:04d}.png"))
    axes[0].set_title(f"frame {fid}: {pair['realtime']['renderer']}")
    axes[0].axis("off")

    axes[1].imshow(Image.open(DATASET_DIR / f"rgb_pt_{fid:04d}.png"))
    spp = pair["pathtraced"]["samples_per_pixel"]
    axes[1].set_title(f"frame {fid}: {pair['pathtraced']['renderer']}, {spp} spp")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    print(f"frame {fid} controls: {pair['controls']}")

mark_section("5.2 rt vs pt pair", _section_started)

# %% [markdown]
# ### 5.3 Depth

# %%
# depth preview plus its own summary statistics sidecar
_section_started = time.time()

for fid in sample_ids:
    stats = json.loads((DATASET_DIR / f"depth_statistics_{fid:04d}.json").read_text())

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(Image.open(DATASET_DIR / f"depth_preview_{fid:04d}.png"))
    ax.set_title(f"frame {fid} depth")
    ax.axis("off")
    plt.show()

    print(
        f"frame {fid}: min={stats['minimum']:.2f} max={stats['maximum']:.2f} "
        f"mean={stats['mean']:.2f} finite_pixels={stats['finite_percent']:.1f}%"
    )

mark_section("5.3 depth", _section_started)

# %% [markdown]
# ### 5.4 Semantic Segmentation

# %%
# segmentation preview plus its color-to-class legend
_section_started = time.time()

for fid in sample_ids:
    classes = json.loads((DATASET_DIR / f"segmentation_classes_{fid:04d}.json").read_text())["classes"]
    class_names = sorted({v["class"] for v in classes.values()})

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(Image.open(DATASET_DIR / f"semantic_segmentation_{fid:04d}.png"))
    ax.set_title(f"frame {fid} semantic segmentation")
    ax.axis("off")
    plt.show()

    print(f"frame {fid}: {len(class_names)} classes present: {', '.join(class_names)}")

mark_section("5.4 semantic segmentation", _section_started)

# %% [markdown]
# ### 5.5 Bounding Boxes

# %%
# native vs connected-component-refined bbox preview
_section_started = time.time()

for fid in sample_ids:
    refined = json.loads((DATASET_DIR / f"refined_bbox_{fid:04d}.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(Image.open(DATASET_DIR / f"bbox_preview_{fid:04d}.png"))
    axes[0].set_title(f"frame {fid}: native bbox")
    axes[0].axis("off")

    axes[1].imshow(Image.open(DATASET_DIR / f"refined_bbox_preview_{fid:04d}.png"))
    axes[1].set_title(f"frame {fid}: refined, {refined['box_count']} boxes")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    print(f"frame {fid} refined counts by class: {refined['counts_by_class']}")

mark_section("5.5 bounding boxes", _section_started)

# %% [markdown]
# ## 6. Dataset-Wide Summary
#
# Aggregated across every frame in the run, not just the samples above.

# %% [markdown]
# ### 6.1 Depth Range Across Frames

# %%
# one row per frame from each depth_statistics sidecar
_section_started = time.time()

depth_rows = [
    json.loads(p.read_text()) | {"frame_id": int(p.stem.split("_")[-1])}
    for p in sorted(DATASET_DIR.glob("depth_statistics_*.json"))
]

depth_df = pd.DataFrame(depth_rows).sort_values("frame_id")
display(depth_df[["frame_id", "minimum", "maximum", "mean", "finite_percent"]])

fig, ax = plt.subplots(figsize=(8, 4))
ax.fill_between(depth_df["frame_id"], depth_df["minimum"], depth_df["maximum"], alpha=0.3)
ax.plot(depth_df["frame_id"], depth_df["mean"], marker="o")
ax.set_xlabel("frame")
ax.set_ylabel("depth")
ax.set_title("Depth range per frame (shaded), mean (line)")
plt.tight_layout()
plt.show()

mark_section("6.1 depth across frames", _section_started)

# %% [markdown]
# ### 6.2 Semantic Class Coverage

# %%
# pixel count per class, summed across every frame's segmentation png
_section_started = time.time()

class_pixel_counts = {}

for seg_path in sorted(DATASET_DIR.glob("semantic_segmentation_*.png")):
    fid = int(seg_path.stem.split("_")[-1])
    classes = json.loads((DATASET_DIR / f"segmentation_classes_{fid:04d}.json").read_text())["classes"]

    arr = np.array(Image.open(seg_path).convert("RGBA"))
    flat = arr.reshape(-1, 4)

    for color_key, meta in classes.items():
        rgba = tuple(int(v) for v in color_key.strip("()").split(","))
        count = int(np.all(flat == rgba, axis=1).sum())
        class_pixel_counts[meta["class"]] = class_pixel_counts.get(meta["class"], 0) + count

coverage = (
    pd.Series(class_pixel_counts, name="pixels")
    .sort_values(ascending=False)
    .drop(labels=["BACKGROUND", "UNLABELLED"], errors="ignore")
)

fig, ax = plt.subplots(figsize=(8, 5))
coverage.plot.barh(ax=ax)
ax.set_xlabel(f"pixels, summed over {len(frame_ids)} frames")
ax.set_title("Semantic class coverage")
plt.tight_layout()
plt.show()

mark_section("6.2 semantic class coverage", _section_started)

# %% [markdown]
# ### 6.3 Detection Counts

# %%
# refined bbox count per frame, and totals by class across the run
_section_started = time.time()

bbox_rows = []
class_totals = {}

for p in sorted(DATASET_DIR.glob("refined_bbox_*.json")):
    d = json.loads(p.read_text())
    fid = int(p.stem.split("_")[-1])
    bbox_rows.append({"frame_id": fid, "box_count": d["box_count"], "components_discovered": d["components_discovered"]})

    for cls, n in d["counts_by_class"].items():
        class_totals[cls] = class_totals.get(cls, 0) + n

bbox_df = pd.DataFrame(bbox_rows).sort_values("frame_id")
display(bbox_df)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(bbox_df["frame_id"], bbox_df["box_count"])
ax.set_xlabel("frame")
ax.set_ylabel("refined box count")
ax.set_title("Detections per frame")
plt.tight_layout()
plt.show()

print(f"totals by class across {len(bbox_df)} frames: {class_totals}")

mark_section("6.3 detection counts", _section_started)

# %% [markdown]
# ## 7. Wrap-Up
#
# ### 7.1 Timing & Artifact Paths

# %%
# where this notebook's evidence lives, and how long each section took
timing_df = pd.DataFrame(SECTION_TIMINGS, columns=["section", "seconds"])
display(timing_df)

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(timing_df["section"], timing_df["seconds"])
ax.set_xlabel("seconds")
ax.set_title("Wall-clock per section")
plt.tight_layout()
plt.show()

total_elapsed = time.time() - NOTEBOOK_STARTED

print(f"run_dir={RUN_DIR}")
print(f"dataset_dir={DATASET_DIR}")
print(f"experiment_manifest={EXPERIMENT_DIR / 'experiment_manifest.json'}")
print(f"run_manifest={RUN_DIR / 'run_manifest.json'}")
print(f"total notebook elapsed: {total_elapsed:.1f}s")
