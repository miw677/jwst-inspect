# %% [markdown]
# # 1. Anomaly Location & Detection Confirmation
# Confirm every drawn anomaly of the JWST anomaly scenes v3 release where its label maps it, and measure in every capture its scene run kept whether the image detects it: the mapped centre projected into the capture against the pixels of the anomaly's own prims, and the change from the healthy twin in the camera-model image against that pair's own noise, its own replacement patch and empty windows of the same frame.
#
# ## Contents
# - [1. Anomaly Location & Detection Confirmation](#1-anomaly-location--detection-confirmation)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs](#3-inputs)
# - [4. Captures](#4-captures)
# - [5. Measurements](#5-measurements)
# - [6. Verdicts](#6-verdicts)
# - [7. Figures](#7-figures)
# - [8. Gaps, Gates & Summary](#8-gaps-gates--summary)
#
# **Goal:** for task card G1-24, establish for each drawn anomaly whether it sits where its label says and whether an inspector image, at the inspector's own lens and mission clearances, detects it, so the core fault pack states detectability from measurement rather than from projected size alone.
# **Deliverables:** a capture table with location and detection measures for every drawn anomaly in every kept capture, a verdict per anomaly with the closest inspector range and lighting that detects it, the release's LWIR verdict beside it, the control false-alarm rate, figures with sidecars and a compute plot.
# **Acceptance:** every drawn anomaly measured; every drawn anomaly's location confirmed in at least one capture; the empty-window detection rate at or below the stated tolerance; every verdict stated with its numbers whether or not the anomaly is detected.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU, record its memory-integrity state and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import json  # labels, sidecars and the summary
import os  # documented knobs
import subprocess  # device and memory-integrity query
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU arrays the measurements run on
import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import psutil  # host resources
import yaml  # the scene configuration
from IPython.display import display  # tables
from tqdm.auto import tqdm  # loop progress

from dtlib import (
    anomaly_scene,  # inspector camera and footprint table
    telemetry,  # background compute sampler
)
from dtlib import defect_confirm as dc  # location and detection measures

print(f"[confirm imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} yaml={yaml.__version__}", flush=True)
print(f"[confirm imports] defect_confirm={dc.__file__} gpu_arrays={dc.xp is not None}; anomaly_scene={anomaly_scene.__file__}; telemetry={telemetry.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# The release is read by its pinned version path; the inspector camera and the minimum clearance come from the files the release itself was built against.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
PACKAGE = Path(os.environ.get("DT_PACKAGE_ROOT", Path.cwd()))
RELEASE = Path(os.environ.get("DT_CONFIRM_RELEASE", "/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3"))
SCENE_CONFIG = PACKAGE / os.environ.get("DT_CONFIRM_SCENE_CONFIG", "config/targets/jwst/anomaly_scenes.yaml")
PRESETS = tuple(os.environ.get("DT_CONFIRM_PRESETS", "grazing_relief,mirror_specular,sunshield_backlit").split(","))
TEST_ROWS = int(os.environ.get("DT_CONFIRM_TEST_ROWS", "6"))  # drawn anomalies measured in test mode, one per family first
FALSE_ALARM_MAX = float(os.environ.get("DT_GATE_CONFIRM_FALSE_ALARM", "0.01"))  # empty windows the decision rule would count as detections, as a fraction of all empty windows
CHECKPOINT_EVERY = int(os.environ.get("DT_CONFIRM_CHECKPOINT_EVERY", "25"))  # captures between checkpoint writes
GALLERY_HALF_PX = int(os.environ.get("DT_CONFIRM_GALLERY_HALF_PX", "20"))  # half-width of the gallery crops
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, CHECKPOINTS = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", ATTEMPT_ROOT / "checkpoints"
for folder in tqdm((TABLES, FIGURES, CHECKPOINTS), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
print(f"[confirm params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} release={RELEASE} presets={PRESETS} false_alarm_max={FALSE_ALARM_MAX}", flush=True)
print(f"[confirm params] window_min_px={dc.WINDOW_MIN_PX} ring={dc.RING_GAP_PX}+{dc.RING_WIDTH_PX} px detect_sigma={dc.DETECT_SIGMA} sigma_floor={dc.SIGMA_FLOOR:.3f} hit_tol_px={dc.HIT_TOL_PX} controls={dc.CONTROL_WINDOWS} patch_controls={dc.PATCH_CONTROLS} views={dc.VIEWS} sensor_stop={dc.SENSOR_STOP}", flush=True)

# %% [markdown]
# ### 2.3 Device, Memory Integrity & Compute Sampler
# Assert the scheduled GPU, record its ECC state and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation, snapshot ECC and start the sampler.
ECC_QUERY = "uuid,name,memory.total,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.pending,remapped_rows.failure"


def ecc_snapshot() -> dict:
    """The granted card's identity and memory-integrity counters."""
    fields = [f.strip() for f in subprocess.run(["nvidia-smi", f"--query-gpu={ECC_QUERY}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip().split(",")]
    return dict(zip(ECC_QUERY.split(","), fields, strict=True))


device = cp.cuda.Device()
ecc_start = ecc_snapshot()
print(f"[confirm device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={cp.cuda.runtime.getDeviceProperties(device.id)['name'].decode()} vram_gib={device.mem_info[1] / 2**30:.1f} ecc={ecc_start}", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[confirm compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs
# Read the release's labels, the sealed record of each scene run, the inspector camera and the clearance the close-up stands at.

# %%
# Read the drawn anomalies, the scene runs and the inspector camera.
reproduce = json.loads((RELEASE / "REPRODUCE.json").read_text(encoding="utf-8"))
labels = pd.read_csv(RELEASE / "labels/damage_labels.csv")
drawn = labels[labels.drawn.astype(str) == "True"].reset_index(drop=True)
runs = {s["scene"]: Path(s["sealed_record"]) / "attempt/outputs/renders" for s in reproduce["scene_runs"]}
missing_runs = sorted(set(drawn.scene) - set(runs))
if missing_runs:
    raise RuntimeError(f"scenes with drawn anomalies but no scene run in {RELEASE / 'REPRODUCE.json'}: {missing_runs}")
scene_config = yaml.safe_load(SCENE_CONFIG.read_text(encoding="utf-8"))
pin = scene_config["inspector_camera"]
inspector = anomaly_scene.camera_model(Path(f"/data/shared/assets/{pin['group']}/{pin['deliverable']}/versions/{pin['version']}/{pin['file']}"))
clearance = anomaly_scene.footprint_ranges(PACKAGE / scene_config["footprint_table"], {"closeup": scene_config["ranges"]["closeup"]})["closeup"]
if RUN_MODE != "full":
    drawn = pd.concat([drawn.groupby("family_class", sort=False).head(1), drawn]).drop_duplicates(subset=["scene", "anomaly_key"]).head(TEST_ROWS).reset_index(drop=True)
print(f"[confirm inputs] release {reproduce['deliverable']}@{reproduce['version']} commit {reproduce['commit'][:12]}: {len(labels)} label rows, {len(drawn)} drawn anomalies measured over {drawn.scene.nunique()} scenes and {drawn.family_class.nunique()} families", flush=True)
print(f"[confirm inputs] inspector {inspector['width']}x{inspector['height']} focal {inspector['focal_length_mm']} mm IFOV {inspector['ifov_rad']:.6g} rad; minimum clearance {clearance['range_m']} m from {clearance['range_source']}", flush=True)
display(drawn.groupby(["family_class", "scene_kind"]).size().rename("anomalies").reset_index())

# %% [markdown]
# ## 4. Captures
# Resolve every damaged capture and its healthy twin each scene run kept, by how that run names its renders, refusing a capture whose twin or buffers are missing.

# %%
# Resolve the captures of every drawn anomaly.
sampler.set_phase("resolve")
jobs = []
for row in tqdm(drawn.itertuples(), total=len(drawn), desc="resolve"):
    sizes = labels[labels.scene == row.scene].characteristic_size_m.astype(float).tolist()
    parts = json.loads(row.parts)
    found = dc.captures(runs[row.scene], row.scene_kind, row.scene, row.anomaly_key, float(row.characteristic_size_m), sizes, PRESETS)
    jobs += [(row, c, list(parts.values()), [v for k, v in parts.items() if k != "deposit"]) for c in found]
    print(f"[confirm resolve] {row.scene} {row.anomaly_key} {row.family_class}: {len(found)} captures, {sum(c.sensor_damaged is not None for c in found)} with camera-model images", flush=True)
print(f"[confirm resolve] {len(jobs)} captures for {len(drawn)} anomalies", flush=True)

# %% [markdown]
# ## 5. Measurements
# Measure each capture on the GPU, writing a checkpoint as the table grows so a rerun resumes from the measured captures.

# %%
# Measure every capture, resuming from the checkpoint when one exists.
sampler.set_phase("measure")
checkpoint = CHECKPOINTS / "captures.parquet"
done = pd.read_parquet(checkpoint) if checkpoint.is_file() else pd.DataFrame()
seen = set(zip(done.scene, done.anomaly_key, done.preset, done.view, strict=False)) if len(done) else set()
print(f"[confirm measure] {'resuming from ' + str(checkpoint) + ' with ' + str(len(done)) + ' captures' if len(done) else 'starting fresh'}; {len(jobs) - len(seen)} to measure", flush=True)
rows = done.to_dict(orient="records") if len(done) else []
bar = tqdm(jobs, desc="captures")
for i, (row, capture, part_roots, patch_roots) in enumerate(bar):
    if (capture.scene, capture.anomaly_key, capture.preset, capture.view) in seen:
        continue
    seed = SEED + i
    m = dc.measure(capture, (float(row.x_m), float(row.y_m), float(row.z_m)), float(row.characteristic_size_m), part_roots, patch_roots, inspector, float(clearance["range_m"]), seed)
    m |= {"family_class": row.family_class, "scene_kind": row.scene_kind, "characteristic_size_m": float(row.characteristic_size_m), "seed": seed, "frame_control_z": json.dumps([round(float(z), 4) for z in m.get("frame_control_z") or []])}
    rows.append(m)
    bar.set_postfix(located=sum(r["location_confirmed"] for r in rows), detected=sum(r["detected"] for r in rows))
    if len(rows) % CHECKPOINT_EVERY == 0:
        pd.DataFrame(rows).to_parquet(checkpoint)
        print(f"[confirm checkpoint] {len(rows)}/{len(jobs)} captures written to {checkpoint}; located {sum(r['location_confirmed'] for r in rows)} detected {sum(r['detected'] for r in rows)}", flush=True)
captures = pd.DataFrame(rows)
captures.to_parquet(checkpoint)
captures.to_parquet(TABLES / "captures.parquet")
captures.drop(columns=["frame_control_z"]).to_csv(TABLES / "captures.csv", index=False)
print(f"[confirm measure] {len(captures)} captures measured; located {int(captures.location_confirmed.sum())}, detected {int(captures.detected.sum())} of which inspector views {int((captures.detected & captures.inspector_view).sum())}; tables in {TABLES}", flush=True)

# %% [markdown]
# ## 6. Verdicts
# Fold the captures into one verdict per anomaly, join the release's LWIR verdict, and measure how often the detection test fires where nothing is drawn.

# %% [markdown]
# ### 6.1 Per-Anomaly Verdicts
# An anomaly is located when one capture confirms it; it is detected by the inspector when a capture at the inspector's lens and clearance detects it; the closest such range and its lighting are kept.

# %%
# Fold the captures into one verdict per anomaly.
sampler.set_phase("verdicts")
lwir = pd.read_parquet(RELEASE / "labels/detection_matrix.parquet")
rule = reproduce["lwir"]["rule_of_record"]
lwir = lwir[(lwir.channel == "lwir") & lwir.column.str.endswith(f"{rule} rule")]
verdict_rows = []
for (scene, key), group in tqdm(captures.groupby(["scene", "anomaly_key"], sort=False), desc="verdicts"):
    inspector_hits = group[group.inspector_view & group.detected].sort_values(["range_m", "peak_z"], ascending=[True, False])
    located = group[group.location_confirmed]
    best = group[group.inspector_view & group.in_frame].sort_values("peak_z", ascending=False)
    # the release measured LWIR on combined_full only
    combined_key = lwir[lwir.anomaly_key == key] if scene == "combined_full" else lwir.iloc[0:0]
    verdict_rows.append({"scene": scene, "anomaly_key": key, "family_class": group.family_class.iloc[0], "characteristic_size_m": group.characteristic_size_m.iloc[0],
                         "captures": len(group), "located_captures": len(located), "location_confirmed": bool(len(located)),
                         "location_view": f"{located.preset.iloc[0]} {located.view.iloc[0]}" if len(located) else "", "max_hit_over_radius": float((located.hit_distance_px / (0.5 * located.footprint_px + dc.HIT_TOL_PX)).max()) if len(located) else float("nan"),
                         "inspector_detected": bool(len(inspector_hits)), "closest_detecting_range_m": float(inspector_hits.range_m.iloc[0]) if len(inspector_hits) else float("nan"),
                         "detecting_lighting": inspector_hits.preset.iloc[0] if len(inspector_hits) else "", "detecting_view": inspector_hits.view.iloc[0] if len(inspector_hits) else "",
                         "best_inspector_z": float(best.peak_z.iloc[0]) if len(best) else float("nan"), "best_inspector_footprint_px": float(best.footprint_px.iloc[0]) if len(best) else float("nan"),
                         "patch_limited": bool(len(best) and not best.above_patch_controls.iloc[0]), "uncontained": bool(len(best) and not best.change_contained.iloc[0]),
                         "best_change_extent_px": float(best.change_extent_px.iloc[0]) if len(best) else float("nan"), "diagnostic_detected": bool((group.detected & ~group.inspector_view).any()),
                         "image_source": ",".join(sorted(set(group.image_source))),
                         "lwir_release_observable": bool(combined_key.observable.any()) if len(combined_key) else None})
    print(f"[confirm verdict] {scene} {key} {verdict_rows[-1]['family_class']}: located={verdict_rows[-1]['location_confirmed']} inspector_detected={verdict_rows[-1]['inspector_detected']} closest {verdict_rows[-1]['closest_detecting_range_m']} m {verdict_rows[-1]['detecting_lighting']}; best z {verdict_rows[-1]['best_inspector_z']:.2f}", flush=True)
verdicts = pd.DataFrame(verdict_rows)
verdicts.to_csv(TABLES / "anomaly_verdicts.csv", index=False)
family = verdicts.groupby("family_class").agg(anomalies=("anomaly_key", "size"), located=("location_confirmed", "sum"), inspector_detected=("inspector_detected", "sum"),
                                              patch_limited=("patch_limited", "sum"), uncontained=("uncontained", "sum"), diagnostic_detected=("diagnostic_detected", "sum")).reset_index()
family.to_csv(TABLES / "family_summary.csv", index=False)
display(family)
display(verdicts.round(3))

# %% [markdown]
# ### 6.2 Control False Alarms
# Every capture's empty windows run the same test. The raw rate is how often one reaches the threshold; the decision rule's rate treats each empty window in turn as the candidate and counts it only when it also beats every other empty window of its capture, which is what a detection must do.

# %%
# Measure the raw and the decision-rule false-alarm rates on the empty windows.
lists = [np.asarray(json.loads(z), dtype=float) for z in tqdm(captures.frame_control_z, desc="controls") if z and z != "[]"]
control = np.concatenate([np.zeros(0), *lists])
raw_rate = float((control >= dc.DETECT_SIGMA).mean()) if control.size else float("nan")
rule_hits = sum(int(z.max() >= dc.DETECT_SIGMA and (np.sort(z)[-2] < z.max())) for z in lists if z.size > 1)
rule_windows = sum(z.size for z in lists if z.size > 1)
false_alarm = rule_hits / rule_windows if rule_windows else float("nan")
print(f"[confirm controls] largest empty-window change over noise {control.max() if control.size else float('nan'):.2f}; median {np.median(control) if control.size else float('nan'):.2f}; captures whose largest empty window reaches the threshold {sum(int(z.max() >= dc.DETECT_SIGMA) for z in lists if z.size)}", flush=True)
print(f"[confirm controls] {control.size} empty windows over {len(lists)} captures: {int((control >= dc.DETECT_SIGMA).sum())} reach {dc.DETECT_SIGMA} sigma (raw rate {raw_rate:.4f}); as candidates under the decision rule {rule_hits} of {rule_windows} would count as detections (rate {false_alarm:.5f})", flush=True)

# %% [markdown]
# ## 7. Figures
# Draw where each anomaly's prims sit against its footprint radius, its change against the footprint it projects to, and the verdict matrix.

# %%
# Draw the location, detection and verdict figures.
sampler.set_phase("figures")
colors = {"micrometeoroid_crater": "#76b900", "film_perforation": "#1f77b4", "membrane_or_panel_tear": "#d62728", "segment_figure": "#9467bd"}
inframe = captures[captures.in_frame]
figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for name, group in tqdm(inframe.groupby("family_class"), desc="families"):
    axes[0].scatter(group.footprint_px, group.hit_distance_px / (0.5 * group.footprint_px + dc.HIT_TOL_PX), s=10, color=colors.get(name, "#7f7f7f"), label=name)
    insp = group[group.inspector_view]
    axes[1].scatter(insp.footprint_px, insp.peak_z.clip(lower=1e-2), s=12, color=colors.get(name, "#7f7f7f"), marker="o", label=name)
    print(f"[confirm figure] {name}: {len(group)} in-frame captures, {int(group.location_confirmed.sum())} located, {int((insp.detected).sum())} inspector detections", flush=True)
axes[0].axhline(1.0, color="#3a3a3a", ls="--", label="footprint radius")
axes[0].set_xscale("log")
axes[0].set_xlabel("projected size px")
axes[0].set_ylabel("prim distance over footprint radius")
axes[1].axhline(dc.DETECT_SIGMA, color="#3a3a3a", ls="--", label=f"{dc.DETECT_SIGMA:g} sigma")
axes[1].axvline(2.0, color="#76b900", ls=":", label="2 px resolvable")
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_xlabel("projected size px (inspector views)")
axes[1].set_ylabel("footprint change over noise")
for axis in axes:
    axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "location_detection.png", dpi=110)
(FIGURES / "location_detection.sidecar.json").write_text(inframe[["scene", "anomaly_key", "family_class", "preset", "view", "inspector_view", "footprint_px", "hit_distance_px", "location_confirmed", "peak_z", "detected"]].to_json(orient="records", indent=2))
print(f"[confirm figure] wrote {FIGURES / 'location_detection.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 7.1 Verdict Matrix
# One row per drawn anomaly, one column per lighting and inspector view, marked where the inspector image detects it.

# %%
# Draw the verdict matrix.
cells = captures[captures.inspector_view].assign(column=lambda d: d.preset + " " + d.view).pivot_table(index=["scene", "anomaly_key"], columns="column", values="detected", aggfunc="max").astype(float)
print(f"[confirm matrix] {cells.shape[0]} anomalies by {cells.shape[1]} lighting-view columns: {int((cells == 1).sum().sum())} detecting cells, {int((cells == 0).sum().sum())} not detecting, {int(cells.isna().sum().sum())} without such a capture", flush=True)
figure, axis = plt.subplots(figsize=(10, max(4, 0.16 * len(cells))))
axis.imshow(cells.fillna(-1).to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1, interpolation="nearest")
axis.set_xticks(range(len(cells.columns)), cells.columns, rotation=40, ha="right", fontsize=7)
axis.set_yticks(range(len(cells.index)), [f"{s} {k}" for s, k in cells.index], fontsize=5)
axis.set_title("inspector-view detection: green detected, yellow not, red no such capture", fontsize=9)
figure.tight_layout()
figure.savefig(FIGURES / "verdict_matrix.png", dpi=110)
(FIGURES / "verdict_matrix.sidecar.json").write_text(cells.reset_index().to_json(orient="records", indent=2))
print(f"[confirm figure] wrote {FIGURES / 'verdict_matrix.png'} with {cells.shape[0]} anomalies and {cells.shape[1]} lighting-view columns", flush=True)
plt.show()

# %% [markdown]
# ### 7.2 Capture Gallery
# For each family, crop the healthy and damaged images, their difference and the normals change around the projected centre: the inspector capture with the strongest change, and the strongest one the containment rule rejected, so the reader sees what each verdict rests on.

# %%
# Draw the crop gallery from the measured captures.
picks = []
for name, group in tqdm(captures[captures.inspector_view & captures.in_frame].groupby("family_class", sort=False), desc="gallery picks"):
    picks.append(("strongest", group.sort_values("peak_z", ascending=False).iloc[0]))
    rejected = group[(group.peak_z >= dc.DETECT_SIGMA) & ~group.change_contained.astype(bool)]
    if len(rejected):
        picks.append(("rejected, uncontained", rejected.sort_values("peak_z", ascending=False).iloc[0]))
    print(f"[confirm gallery] {name}: strongest z {group.peak_z.max():.2f}; captures rejected for an uncontained change {len(rejected)}", flush=True)
stems = {(c.scene, c.anomaly_key, c.preset, c.view): c for _, c, _, _ in jobs}
figure, axes = plt.subplots(len(picks), 4, figsize=(13, 3.2 * len(picks)), squeeze=False)
shown = []
for i, (role, row) in enumerate(tqdm(picks, desc="gallery")):
    c = stems[(row["scene"], row["anomaly_key"], row["preset"], row["view"])]
    if c.sensor_damaged is not None:
        d, h = (np.load(path)[..., :3].astype(np.float32) for path in (c.sensor_damaged, c.sensor_healthy))
    else:
        d, h = (dc.read_png(Path(f"{stem}__rgb.png"))[..., :3].astype(np.float32) for stem in (c.damaged, c.healthy))
    normals = [dc.read_png(Path(f"{stem}__normals.png"))[..., :3].astype(np.float32) for stem in (c.damaged, c.healthy)]
    r0, c0 = max(int(row.v_px) - GALLERY_HALF_PX, 0), max(int(row.u_px) - GALLERY_HALF_PX, 0)
    crop = (slice(r0, r0 + 2 * GALLERY_HALF_PX), slice(c0, c0 + 2 * GALLERY_HALF_PX))
    lo, hi = np.percentile(h[crop], 1), max(np.percentile(h[crop], 99.5), 1.0)
    diff = (d - h).mean(axis=-1)[crop]
    lim = max(float(np.abs(diff).max()), 1.0)
    panels = ((np.clip((h[crop] - lo) / (hi - lo), 0, 1), None, "healthy"), (np.clip((d[crop] - lo) / (hi - lo), 0, 1), None, "damaged"),
              (diff, "RdBu", f"difference, max {np.abs(diff).max():.1f} levels"), (np.abs(normals[0] - normals[1]).max(axis=-1)[crop], "magma", "normals change"))
    for j, (img, cmap, title) in enumerate(panels):
        axes[i][j].imshow(img, cmap=cmap, vmin=-lim if cmap == "RdBu" else None, vmax=lim if cmap == "RdBu" else None, interpolation="nearest")
        axes[i][j].plot(row.u_px - c0, row.v_px - r0, "c+", ms=10)
        axes[i][j].set_title(f"{row['anomaly_key']} {row['preset']} {row['view']}: {title}" if j else f"{row.family_class}, {role}, z {row.peak_z:.1f}, extent {row.change_extent_px:.1f} of {row.footprint_radius_px:.1f} px", fontsize=7)
        axes[i][j].axis("off")
    shown.append({"role": role, "scene": row["scene"], "anomaly_key": row["anomaly_key"], "preset": row["preset"], "view": row["view"], "peak_z": float(row.peak_z), "change_extent_px": float(row.change_extent_px),
                  "footprint_radius_px": float(row.footprint_radius_px), "detected": bool(row.detected), "image_source": row.image_source, "crop_origin_px": [c0, r0], "half_px": GALLERY_HALF_PX})
figure.tight_layout()
figure.savefig(FIGURES / "capture_gallery.png", dpi=100)
(FIGURES / "capture_gallery.sidecar.json").write_text(json.dumps(shown, indent=2))
print(f"[confirm figure] wrote {FIGURES / 'capture_gallery.png'} with {len(shown)} rows", flush=True)
plt.show()

# %% [markdown]
# ## 8. Gaps, Gates & Summary
# Record what the release does not settle, evaluate the gates, plot the compute use and write the summary.

# %% [markdown]
# ### 8.1 Gaps & Gates
# Every drawn anomaly measured and located, and the empty-window rate within its tolerance.

# %%
# Record the gaps and evaluate the gates.
gaps = pd.DataFrame([
    {"item": "camera-model images", "finding": f"{int((captures.image_source == 'render').sum())} captures come from scene runs that kept no camera-model image", "consequence": "those captures read the rendered 8-bit image, whose only noise is the renderer's"},
    {"item": "LWIR", "finding": f"the release measures LWIR for combined_full only, under its {rule} rule, without a patch control", "consequence": "the LWIR column is the release's verdict, not this test's"},
    {"item": "magnified views", "finding": "the diagnostic view uses a lens the inspector does not carry", "consequence": "it confirms location and is never counted as an inspector detection"}])
gaps.to_csv(TABLES / "gaps.csv", index=False)
print(f"[confirm gaps] {len(gaps)} gaps written to {TABLES / 'gaps.csv'}", flush=True)
expected = len(drawn)
gates = pd.DataFrame([
    {"gate": "drawn anomalies measured over drawn anomalies", "value": abs(len(verdicts) / expected - 1), "tolerance": 0.0},
    {"gate": "drawn anomalies without a confirmed location", "value": float((~verdicts.location_confirmed).sum()), "tolerance": 0.0},
    {"gate": "empty windows the decision rule would count as detections", "value": false_alarm, "tolerance": FALSE_ALARM_MAX}])
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
for gate in tqdm(gates.to_dict(orient="records"), desc="gates"):
    print(f"[confirm gate] {gate['gate']}: {gate['value']:.4f} against {gate['tolerance']} -> {'pass' if gate['pass'] else 'FAIL'}", flush=True)
print(f"[confirm gates] passed {int(gates['pass'].sum())} of {len(gates)}", flush=True)
display(gaps)
display(gates)

# %% [markdown]
# ### 8.2 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, record the card's ECC state again and write the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[confirm compute] stopping the sampler and drawing the compute figure", flush=True)
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
series = (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB"))
for axis, (column, label) in zip(axes, series, strict=True):
    axis.plot(compute.minutes, compute[column], color="#76b900")
    axis.set_ylabel(label)
    for name, group in compute.groupby("phase", sort=False):
        axis.axvspan(group.minutes.min(), group.minutes.max(), alpha=0.08, color="#3a3a3a")
        if column == "cpu_pct":
            axis.text(group.minutes.min(), axis.get_ylim()[1] * 0.9, name, fontsize=7)
axes[-1].set_xlabel("minutes")
figure.tight_layout()
figure.savefig(FIGURES / "compute_usage.png", dpi=110)
phase_cost = compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_peak_mib=("gpu_mem_mib", "max")).reset_index()
(FIGURES / "compute_usage.sidecar.json").write_text(phase_cost.to_json(orient="records", indent=2))
display(phase_cost)
ecc_end = ecc_snapshot()
clean = ecc_end["ecc.errors.uncorrected.volatile.total"] == ecc_start["ecc.errors.uncorrected.volatile.total"] and ecc_end["remapped_rows.pending"] == ecc_start["remapped_rows.pending"]
print(f"[confirm ecc] start uncorrected {ecc_start['ecc.errors.uncorrected.volatile.total']} end {ecc_end['ecc.errors.uncorrected.volatile.total']}; corrected {ecc_start['ecc.errors.corrected.volatile.total']} -> {ecc_end['ecc.errors.corrected.volatile.total']}; clean memory {clean}", flush=True)
summary = {"run_mode": RUN_MODE, "release": f"{reproduce['deliverable']}@{reproduce['version']}", "release_commit": reproduce["commit"], "anomalies": len(verdicts), "captures": len(captures),
           "located": int(verdicts.location_confirmed.sum()), "inspector_detected": int(verdicts.inspector_detected.sum()), "family": family.to_dict(orient="records"),
           "empty_windows": int(control.size), "raw_threshold_rate": raw_rate, "false_alarm": false_alarm, "gates_passed": int(gates["pass"].sum()), "gates": len(gates),
           "ecc_start": ecc_start, "ecc_end": ecc_end, "clean_memory": clean, "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"[defect_confirmation_v1 done] anomalies={summary['anomalies']} located={summary['located']} inspector_detected={summary['inspector_detected']} false_alarm={false_alarm:.4f} gates={summary['gates_passed']}/{summary['gates']} elapsed={summary['elapsed_s']}s", flush=True)
plt.show()
