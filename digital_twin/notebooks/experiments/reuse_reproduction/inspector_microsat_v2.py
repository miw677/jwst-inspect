# %% [markdown]
# # Inspector Microsat v2 Validation
#
# Reuse and reproduction study, experiment `inspector_microsat_v2`, protocol `research/studies/reuse_reproduction/protocols/native_observatory_v1.md`.
#
# The VERITAS H exterior was rebuilt procedurally on the preserved engineering skeleton and rendered through the project capture contract. This notebook reads the retained artifacts of that attempt and judges them: the skeleton contract, the material set, the matched path-traced render sets, the appearance judgement, engineering v3 against v2, the G1-08 and G1-23 physics fixtures and the frame graph. Every number displayed below is read from a retained artifact whose path is printed beside it.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Supplied Inputs & Reference Measurements](#3-supplied-inputs--reference-measurements)
# - [4. Asset Build Record](#4-asset-build-record)
# - [5. Material Set](#5-material-set)
# - [6. Render Evidence](#6-render-evidence)
# - [7. Appearance Judgement](#7-appearance-judgement)
# - [8. Engineering v3 & Physics Fixtures](#8-engineering-v3--physics-fixtures)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import hashlib  # sha256 of retained artifacts
import json  # receipts
import os  # environment knobs and attempt binding
import platform  # environment record
import sys  # interpreter identity
import time  # wall clock of the whole notebook
from pathlib import Path  # every path

import cupy as cp  # device arrays for metric recomputation
import matplotlib.pyplot as plt  # figures
import numpy as np  # seeded arithmetic
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from PIL import Image  # render thumbnails
from pxr import Usd  # the retained source adapter the skeleton is read from
from tqdm.auto import tqdm  # progress over retained files

import dtlib  # package identity
from dtlib import acceptance, allocation, config, figures, perf, report, run, telemetry  # harness
from observatory import inspector_geometry as ig  # declared envelope growth of the rebuilt exterior
from observatory.inspector_metrics import array_module, detail_metrics, foreground_mask  # device metric functions shared with the judge

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "inspector_microsat_v2"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, package_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation & Device
#
# The notebook runs inside a Slurm GPU allocation. The granted device is asserted against the scheduler grant before any array work, and every metric recomputation below runs on it through CuPy.

# %%
# read the allocation and assert the granted device is usable
GRANTED = allocation.detect()
if not (GRANTED.in_allocation and GRANTED.shards > 0 and GRANTED.device_uuids):
    raise RuntimeError(f"this notebook runs inside a GPU allocation; detected source={GRANTED.source} shards={GRANTED.shards} devices={list(GRANTED.device_uuids)} against the expected one granted device")
XP, DEVICE_NAME = array_module("cuda")
DEVICE_PROPS = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
FREE_B, TOTAL_B = cp.cuda.runtime.memGetInfo()
display(pd.DataFrame([{"job_id": GRANTED.job_id, "source": GRANTED.source, "shards_granted": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": GRANTED.device_uuids[0], "device": DEVICE_NAME, "device_total_gib": round(TOTAL_B / 2**30, 1), "device_free_gib": round(FREE_B / 2**30, 1), "cupy": cp.__version__}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, device=DEVICE_NAME, shards=GRANTED.shards, budget_mib=GRANTED.budget_mib, gpu_stages_this_run=1)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed

# %%
# bind this run to its allocated attempt and verify the protocol pin
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# The candidate under review, the render set labels, the judgement output and every tolerance are knobs from the experiment layer; a reviewer points the notebook at another candidate with `DT_INSPECTOR_CANDIDATE` and re-runs.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
CANDIDATE = K("INSPECTOR_CANDIDATE", "candidate_09", note="candidate directory under outputs/assets/inspector_microsat_v2/")
BASELINE_LABEL = K("INSPECTOR_BASELINE_LABEL", "baseline_v2", note="render set label of the unchanged source adapter")
CANDIDATE_LABEL = K("INSPECTOR_CANDIDATE_LABEL", "candidate_09", note="render set label of the rebuilt asset")
JUDGEMENT_DIR = K("INSPECTOR_JUDGEMENT_DIR", WORKSPACE / "renders" / "judgement_c09_vs_source", config.as_path)
FIXTURES_JSON = K("INSPECTOR_FIXTURES_JSON", WORKSPACE / "validation" / "inspector_physics_c09" / "result.json", config.as_path)
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 2.0, units="s")
CONTROL_TOLERANCE = K("INSPECTOR_CONTROL_TOLERANCE", 1e-9, note="tolerance on matched render controls between baseline and candidate sidecars")
MIN_VIEWS = K("INSPECTOR_MIN_VIEWS", 12, units="views", note="G1-14 floor on declared views per set")
print(f"candidate={CANDIDATE} labels baseline={BASELINE_LABEL} candidate={CANDIDATE_LABEL} judgement={JUDGEMENT_DIR} fixtures={FIXTURES_JSON} min_views={MIN_VIEWS}", flush=True)
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))

# %% [markdown]
# Open the run directory, start telemetry, and prepare the acceptance sheet.

# %%
# open the run directory, start telemetry, and prepare the acceptance sheet
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("interface",), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
CANDIDATE_DIR = WORKSPACE / "assets" / "inspector_microsat_v2" / CANDIDATE
RENDERS = WORKSPACE / "renders"
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, candidate=CANDIDATE_DIR, renders=RENDERS)


def sha256_of(path: Path) -> str:
    """Stream a file's sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    """Load a receipt and print where it came from."""
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"read {path} bytes={path.stat().st_size} sha256={sha256_of(path)[:16]}", flush=True)
    return data


# %% [markdown]
# ## 3. Supplied Inputs & Reference Measurements
#
# The supplied archives and the two reference renders were retained with hashes at allocation; the reference measurements come from colour and texture thresholds, not from eyeballing.

# %%
# retained inputs and the threshold measurements of the reference renders
TEL.set_phase("inputs")
stage = report.start("INPUTS", attempt=ATTEMPT["attempt_id"])
SUPPLIED = pd.read_csv(ATTEMPT_ROOT / "inputs" / "supplied" / "manifest.csv")
for row in tqdm(list(SUPPLIED.itertuples()), desc="hashing supplied inputs"):
    actual = sha256_of(ATTEMPT_ROOT / "inputs" / "supplied" / row.file)
    stage.step(file=row.file, ok=actual == row.sha256)
    if actual != row.sha256:
        raise ValueError(f"retained input changed: {row.file}")
display(SUPPLIED[["file", "role", "bytes", "sha256"]])
MEASUREMENTS = pd.read_csv(WORKSPACE / "design" / "reference_measurements.csv")
display(MEASUREMENTS[["image", "feature", "x0", "x1", "y0", "y1", "width_m_est", "height_m_est", "metres_per_px"]])
ACCEPT.record("IN-01", "every supplied input hashes as retained", passed=True, measured=f"{len(SUPPLIED)} files", evidence=str(ATTEMPT_ROOT / "inputs" / "supplied" / "manifest.csv"))
stage.done("MEASURED", inputs=len(SUPPLIED), measurements=len(MEASUREMENTS))

# %% [markdown]
# Show the two references beside their measured boxes.

# %%
# show the two references beside their measured boxes
print(f"drawing {len(MEASUREMENTS)} measured boxes over the two supplied references", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, (name, key) in zip(axes, (("reference_front.jpg", "front"), ("reference_oblique.jpg", "oblique")), strict=True):
    image = Image.open(ATTEMPT_ROOT / "inputs" / "supplied" / name)
    ax.imshow(image)
    for row in MEASUREMENTS[MEASUREMENTS["image"] == key].itertuples():
        ax.add_patch(plt.Rectangle((row.x0, row.y0), row.x1 - row.x0, row.y1 - row.y0, fill=False, edgecolor=THEME["accent"], linewidth=0.8))
    ax.set_title(f"{name} ({image.width}x{image.height})")
    ax.axis("off")
figures.publish(fig, RUN.dir("figures") / "reference_measurements.png", subject="supplied reference renders with the measured feature boxes", sidecar={"run_id": RUN.run_id, "rows": int(len(MEASUREMENTS))})
print(f"reference boxes drawn={len(MEASUREMENTS)}", flush=True)

# %% [markdown]
# ## 4. Asset Build Record
#
# ### 4.1 Manifest & Skeleton Contract
#
# The candidate manifest names every retained byte. The skeleton contract holds when every preserved prim's world bounds equal the source bounds within the design tolerance.

# %%
# read the candidate manifest and verify retained bytes
TEL.set_phase("asset")
stage = report.start("ASSET", candidate=CANDIDATE_DIR)
MANIFEST = read_json(CANDIDATE_DIR / "manifest.json")
for name, digest in ((MANIFEST["stage"], MANIFEST["stage_sha256"]), (MANIFEST["engineering"], MANIFEST["engineering_sha256"])):
    if sha256_of(CANDIDATE_DIR / name) != digest:
        raise ValueError(f"candidate file changed: {name}")
TEXTURE_CHECK = sum(sha256_of(CANDIDATE_DIR / row["path"]) == row["sha256"] for row in MANIFEST["textures"])
GEOMETRY = read_json(CANDIDATE_DIR / "geometry.json")
DESIGN = read_json(CANDIDATE_DIR / "design.json")
display(pd.DataFrame([{"meshes": MANIFEST["mesh_count"], "materials": MANIFEST["material_count"], "triangles": MANIFEST["triangle_count"], "textures": len(MANIFEST["textures"]), "textures_verified": TEXTURE_CHECK, "skeleton_prims": len(GEOMETRY["skeleton_bounds"]), "root_bounds_error_m": GEOMETRY["root_bounds_error_m"], "triangle_budget": GEOMETRY["triangle_budget"], "cache_key": MANIFEST["cache_key"][:16]}]).T.rename(columns={0: "value"}))
SKELETON = pd.DataFrame(GEOMETRY["skeleton_bounds"])
TOLERANCE_M = float(DESIGN["skeleton"]["bounds_tolerance_m"])
ACCEPT.record("AS-01", "every retained texture hashes as the manifest records", passed=len(MANIFEST["textures"]) == TEXTURE_CHECK, measured=f"{TEXTURE_CHECK}/{len(MANIFEST['textures'])}", evidence=str(CANDIDATE_DIR / "manifest.json"))
ACCEPT.record("AS-02", "skeleton bounds preserved within the design tolerance", passed=bool((SKELETON["error_m"] <= TOLERANCE_M).all() and GEOMETRY["root_bounds_error_m"] <= TOLERANCE_M), measured=f"max error {SKELETON['error_m'].max():.2e} m over {len(SKELETON)} prims; root {GEOMETRY['root_bounds_error_m']:.2e} m", evidence=str(CANDIDATE_DIR / "geometry.json"))
ACCEPT.record("AS-03", "triangle count within the configured budget", passed=MANIFEST["triangle_count"] <= GEOMETRY["triangle_budget"], measured=f"{MANIFEST['triangle_count']} of {GEOMETRY['triangle_budget']}", evidence=str(CANDIDATE_DIR / "geometry.json"))
stage.done("MEASURED", meshes=MANIFEST["mesh_count"], triangles=MANIFEST["triangle_count"], skeleton=len(SKELETON))

# %% [markdown]
# Skeleton bound errors and label coverage.

# %%
# skeleton bound errors and label coverage
print(f"plotting bound errors for {len(SKELETON)} preserved prims and {len(GEOMETRY['labels'])} label classes", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].bar(range(len(SKELETON)), SKELETON["error_m"] * 1e6, color=THEME["accent"])
axes[0].axhline(TOLERANCE_M * 1e6, color="#e8e8e8", linestyle="--", linewidth=0.8)
axes[0].set_xlabel("preserved prim")
axes[0].set_ylabel("bound error (micrometres)")
axes[0].set_title(f"Skeleton bound errors over {len(SKELETON)} prims")
labels = pd.Series(GEOMETRY["labels"])
axes[1].barh(labels.index, labels.values, color=THEME["accent"])
axes[1].set_xlabel("labelled component groups")
axes[1].set_title("Semantic label coverage")
figures.publish(fig, RUN.dir("figures") / "skeleton_and_labels.png", subject="bound error per preserved prim and labelled groups per class", sidecar={"run_id": RUN.run_id, "max_error_m": float(SKELETON["error_m"].max()), "labels": GEOMETRY["labels"]})
print(f"skeleton max error {SKELETON['error_m'].max():.3e} m labels={dict(labels)}", flush=True)

# %% [markdown]
# ### 4.2 Design Basis
#
# Every dimension in the design carries a basis: `source_envelope`, `reference_ratio` or `design_assumption`. The counts below show how much of the rebuilt exterior rests on the source, on measurement and on judgement.

# %%
# tally the basis of every design parameter
def basis_rows(node, prefix=""):
    """Walk the design and yield (path, basis) for every parameter carrying one."""
    rows = []
    if isinstance(node, dict):
        if "basis" in node and ("value" in node or "count" in node):
            rows.append((prefix, node["basis"]))
        for key, child in node.items():
            if key in ("basis", "note", "value"):
                continue
            rows.extend(basis_rows(child, f"{prefix}.{key}" if prefix else key))
    return rows


print("walking the design specification for parameter bases", flush=True)
BASIS = pd.DataFrame(list(tqdm(basis_rows(DESIGN), desc="design parameters")), columns=["parameter", "basis"])
display(BASIS.groupby("basis").size().rename("parameters").to_frame())
display(BASIS)
print(f"design parameters={len(BASIS)} by basis={BASIS['basis'].value_counts().to_dict()}", flush=True)

# %% [markdown]
# ## 5. Material Set
#
# One Material per family with an MDL default and a textured preview fallback. The two metal blanket families take their linear colour from the published measured layer; the rest are appearance assumptions and say so.

# %%
# material family table and texture inventory
TEL.set_phase("materials")
stage = report.start("MATERIALS")
MATERIALS = read_json(CANDIDATE_DIR / "materials_summary.json")
FAMILIES = pd.DataFrame([{"family": name, **{k: v for k, v in rec.items() if k not in ("textures", "provenance", "base_linear")}, "colour_source": rec["provenance"]["colourSource"], "base_linear": [round(c, 3) for c in rec["base_linear"]]} for name, rec in MATERIALS["families"].items()])
display(FAMILIES)
TEXTURES = pd.DataFrame(MATERIALS["textures"])
display(TEXTURES.groupby(["channel", "color_space"]).agg(count=("path", "size"), bytes=("bytes", "sum"), width=("width", "max")).reset_index())
ACCEPT.record("MT-01", "every family authored with an mdl module and a preview fallback", passed=len(FAMILIES) == MANIFEST["material_count"], measured=f"{len(FAMILIES)} families, {MANIFEST['material_count']} materials on the stage", evidence=str(CANDIDATE_DIR / "materials_summary.json"))
ACCEPT.record("MT-02", "measured metal colours cite the published measured layer", passed=all(rec["provenance"].get("measuredSourceLayerSha256") for name, rec in MATERIALS["families"].items() if rec["provenance"]["colourSource"] == "measured"), measured=", ".join(name for name, rec in MATERIALS["families"].items() if rec["provenance"]["colourSource"] == "measured"), evidence=MATERIALS["measured"]["GoldKapton"]["source_layer"])
stage.done("MEASURED", families=len(FAMILIES), textures=len(TEXTURES))

# %% [markdown]
# Texture montage: base colour and normal of every family.

# %%
# texture montage: base colour and normal of every family
print(f"building the texture montage for {len(FAMILIES)} families from {CANDIDATE_DIR / 'textures'}", flush=True)
fig, axes = plt.subplots(2, len(FAMILIES), figsize=(1.4 * len(FAMILIES), 3.2))
for col, name in enumerate(FAMILIES["family"]):
    for row, channel in enumerate(("basecolor", "normal")):
        image = Image.open(CANDIDATE_DIR / "textures" / MATERIALS["families"][name]["textures"][channel])
        axes[row, col].imshow(image.resize((128, max(1, int(128 * image.height / image.width)))))
        axes[row, col].axis("off")
        if row == 0:
            axes[row, col].set_title(name, fontsize=6)
figures.publish(fig, RUN.dir("figures") / "texture_montage.png", subject="base colour and normal map thumbnails per material family", sidecar={"run_id": RUN.run_id, "families": FAMILIES["family"].tolist()})
print(f"montage families={len(FAMILIES)}", flush=True)

# %% [markdown]
# ## 6. Render Evidence
#
# ### 6.1 Matched Controls
#
# Baseline and candidate were rendered from the same declared views under the same sun through the same capture contract. Every renderer control (resolution, samples, renderer, denoiser, lens) and every camera orientation must agree view by view. Camera placement is fitted to the vehicle envelope, and the v4 exterior grows that envelope by the declared rear arrays and floodlights, so positions and look-at points differ from the baseline by exactly the fit to the grown bounds: the check recomputes both from the design's envelope growth and accepts only that difference.

# %%
# compare every effective render control between the baseline and candidate sidecars
TEL.set_phase("renders")
stage = report.start("RENDER CONTROLS", baseline=BASELINE_LABEL, candidate=CANDIDATE_LABEL)
BASE_DIR = RENDERS / BASELINE_LABEL / "mission"
CAND_DIR = RENDERS / CANDIDATE_LABEL / "mission"
ALT_DIR = RENDERS / CANDIDATE_LABEL / "alternate"
BASE_REPORT = read_json(BASE_DIR / "capture_report.json")
CAND_REPORT = read_json(CAND_DIR / "capture_report.json")
ALT_REPORT = read_json(ALT_DIR / "capture_report.json")
CONTROL_KEYS = ("width", "height", "total_spp", "iterations", "renderer", "denoiser", "focal_length_mm", "horizontal_aperture_mm", "up")
mismatches = []
rows = []
# the declared views are fitted to the vehicle bounds; the candidate's envelope is the source envelope grown by the design's rear arrays and floodlights
CAND_VIEWS = {v["name"]: v for v in read_json(CAND_DIR / "views.json")}
BASE_BOUNDS = np.asarray(read_json(BASE_DIR / "prepared.json")["stage"]["bounds_m"])
CAND_BOUNDS = np.asarray(read_json(CAND_DIR / "prepared.json")["stage"]["bounds_m"])
# the lamp keeps stand on the arm-end cover planes, so the growth reads the source skeleton the build preserved from the candidate's retained baseline adapter
SPEC = read_json(CANDIDATE_DIR / "specification.json")
SOURCE_SKELETON = ig.record_skeleton(Usd.Stage.Open(str(CANDIDATE_DIR / "baseline" / "veritas_h.usdc")), SPEC["source"]["vehicle_root"], tuple(DESIGN["skeleton"]["exact_bounds_suffixes"]))
print(f"[render controls] source skeleton root={SOURCE_SKELETON.root} prims={len(SOURCE_SKELETON.bounds)} from {CANDIDATE_DIR / 'baseline' / 'veritas_h.usdc'}", flush=True)
GROW_LO, GROW_HI = ig.envelope_growth(DESIGN, SOURCE_SKELETON)
print(f"[render controls] envelope growth lo={GROW_LO.round(4).tolist()} hi={GROW_HI.round(4).tolist()} m from the design; candidate stage bounds {CAND_BOUNDS.round(4).tolist()} against baseline {BASE_BOUNDS.round(4).tolist()}")
GROWN = [BASE_BOUNDS[0] - GROW_LO, BASE_BOUNDS[1] + GROW_HI]
# the rest pose fills the grown X and Y faces exactly; the arm-end faces bound the swept lamp keeps, which the rest pose lies inside
if (
    not np.allclose(CAND_BOUNDS[0][:2], GROWN[0][:2], atol=CONTROL_TOLERANCE)
    or not np.allclose(CAND_BOUNDS[1][:2], GROWN[1][:2], atol=CONTROL_TOLERANCE)
    or CAND_BOUNDS[0][2] < GROWN[0][2] - CONTROL_TOLERANCE
    or CAND_BOUNDS[1][2] > GROWN[1][2] + CONTROL_TOLERANCE
):
    mismatches.append(f"stage bounds: candidate {CAND_BOUNDS.tolist()} leave the baseline bounds {BASE_BOUNDS.tolist()} grown by the design, or miss its X and Y faces")
OPTICS_KEYS = ("focal_length_mm", "horizontal_aperture_mm", "up")
CANDIDATE_ONLY = []


def controls_match(view, reference, candidate, keys):
    """Append a mismatch for every key whose value differs between a reference record and the candidate capture."""
    for key in keys:
        a, b = reference.get(key), candidate.get(key)
        same = np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=CONTROL_TOLERANCE) if isinstance(a, list | int | float) and not isinstance(a, bool) else a == b
        if not same:
            mismatches.append(f"{view}.{key}: {a} vs {b}")


for cand in tqdm(CAND_REPORT["captures"], desc="matching render controls"):
    base = next((c for c in BASE_REPORT["captures"] if c["view"] == cand["view"]), None)
    if base is None:
        # a view declared for geometry the source lacks (the floodlight close-ups) has no counterpart: its renderer controls match a baseline view of the same tag and its optics its own declared fit
        peer = next((c for c in BASE_REPORT["captures"] if c.get("tag") == cand.get("tag")), None)
        if peer is None:
            mismatches.append(f"{cand['view']}: no baseline view of tag {cand.get('tag')}")
            continue
        CANDIDATE_ONLY.append(cand["view"])
        controls_match(cand["view"], peer, cand, [k for k in CONTROL_KEYS if k not in OPTICS_KEYS])
        controls_match(cand["view"], CAND_VIEWS[cand["view"]], cand, OPTICS_KEYS)
    else:
        controls_match(cand["view"], base, cand, CONTROL_KEYS)
        # the same view direction: the unit vector from look-at to camera must agree; the distance and the look-at follow the grown bounds
        a_dir = np.asarray(base["position"]) - np.asarray(base["look_at"])
        b_dir = np.asarray(cand["position"]) - np.asarray(cand["look_at"])
        if not np.allclose(a_dir / np.linalg.norm(a_dir), b_dir / np.linalg.norm(b_dir), atol=CONTROL_TOLERANCE):
            mismatches.append(f"{cand['view']}.direction: {a_dir.tolist()} vs {b_dir.tolist()}")
    declared = CAND_VIEWS[cand["view"]]
    if not np.allclose(np.asarray(declared["position"]), np.asarray(cand["position"]), atol=CONTROL_TOLERANCE) or not np.allclose(np.asarray(declared["look_at"]), np.asarray(cand["look_at"]), atol=CONTROL_TOLERANCE):
        mismatches.append(f"{cand['view']}.placement: rendered {cand['position']} {cand['look_at']} differs from the declared fit {declared['position']} {declared['look_at']}")
    rows.append({"view": cand["view"], "tag": cand.get("tag"), "counterpart": "baseline view" if base else "none (candidate only)", "baseline_median": base["rgb_stats"]["median"] if base else None, "candidate_median": cand["rgb_stats"]["median"], "candidate_clipped": cand["rgb_stats"]["clipped_fraction"], "render_s": cand["timing"]["render_s"] if isinstance(cand.get("timing"), dict) and "render_s" in cand["timing"] else None})
CONTROLS = pd.DataFrame(rows)
display(CONTROLS)
BASE_EXPOSURE = BASE_REPORT["exposure"]["base"]
CAND_EXPOSURE = CAND_REPORT["exposure"]["base"]
display(pd.DataFrame([{"set": "baseline", **BASE_EXPOSURE}, {"set": "candidate", **CAND_EXPOSURE}, {"set": "candidate alternate", **ALT_REPORT["exposure"]["base"]}]))
ACCEPT.record("RC-01", "every renderer control and view direction matches the baseline and camera placement is the fit to the declared grown envelope", passed=not mismatches, measured=f"{len(mismatches)} mismatches over {len(CONTROLS)} views and {len(CONTROL_KEYS)} keys; {len(CANDIDATE_ONLY)} candidate-only views matched on renderer controls by tag and on optics by their declared fit ({', '.join(CANDIDATE_ONLY) or 'none'})", evidence=str(CAND_DIR / "capture_report.json"))
ACCEPT.record("RC-02", "at least the G1-14 floor of declared views rendered per set", passed=min(CAND_REPORT["views"], BASE_REPORT["views"], ALT_REPORT["views"]) >= MIN_VIEWS, measured=f"baseline {BASE_REPORT['views']} candidate {CAND_REPORT['views']} alternate {ALT_REPORT['views']} floor {MIN_VIEWS}", evidence=str(RENDERS))
for label, path in (("baseline", BASE_DIR), ("candidate mission", CAND_DIR), ("candidate alternate", ALT_DIR)):
    verdict = read_json(path / "capture_verdict.json")
    ACCEPT.record(f"RC-{label[:4].upper()}", f"{label} set capture verdict passed", passed=verdict["status"] == "PASSED", measured=f"{len(verdict['problems'])} problems over {len(verdict['views'])} views", evidence=str(path / "capture_verdict.json"))
if mismatches:
    print("\n".join(mismatches[:20]), flush=True)
stage.done("MEASURED", views=len(CONTROLS), mismatches=len(mismatches))

# %% [markdown]
# Exposure ladder of the candidate calibration view, the exposure the set was rendered at.

# %%
# exposure ladder of the candidate calibration view, the exposure the set was rendered at
LADDER = CAND_REPORT["exposure"]["ladders"]
ladder_view = next(iter(LADDER))
print(f"exposure ladder view={ladder_view} points={len(LADDER[ladder_view]['points'])} chosen={LADDER[ladder_view]['chosen']['exposure_time_s']:.4g} s", flush=True)
points = pd.DataFrame(LADDER[ladder_view]["points"])
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogx(points["exposure_time_s"], points["median"], marker="o", color=THEME["accent"])
ax.axhline(LADDER[ladder_view]["target_median"], color="#e8e8e8", linestyle="--", linewidth=0.8)
ax.axvline(LADDER[ladder_view]["chosen"]["exposure_time_s"], color="#3a3a3a", linestyle=":")
ax.set_xlabel("exposure time (s)")
ax.set_ylabel("subject median")
ax.set_title(f"Exposure ladder on {ladder_view}: chosen {LADDER[ladder_view]['chosen']['exposure_time_s']:.3g} s")
figures.publish(fig, RUN.dir("figures") / "exposure_ladder.png", subject="subject median against exposure time for the calibration view", sidecar={"run_id": RUN.run_id, "view": ladder_view, "chosen": LADDER[ladder_view]["chosen"]})
print(f"ladder points={len(points)} chosen_s={LADDER[ladder_view]['chosen']['exposure_time_s']:.4g} median={LADDER[ladder_view]['chosen']['median']:.4f}", flush=True)

# %% [markdown]
# ### 6.2 Contact Sheets
#
# Baseline, candidate, changed-light candidate and, where one exists, the supplied reference, side by side per view.

# %%
# show the judgement contact sheets
JUDGEMENT = read_json(JUDGEMENT_DIR / "judgement.json")
SHEETS = [row for row in JUDGEMENT["views"] if row.get("contact_sheet")]
print(f"judgement status={JUDGEMENT['status']} sheets={len(SHEETS)}", flush=True)
fig, axes = plt.subplots(len(SHEETS), 1, figsize=(16, 3.1 * len(SHEETS)))
for ax, row in zip(np.atleast_1d(axes), SHEETS, strict=True):
    ax.imshow(Image.open(row["contact_sheet"]))
    ax.set_title(row["view"], fontsize=9)
    ax.axis("off")
figures.publish(fig, RUN.dir("figures") / "contact_sheets.png", subject="baseline, candidate, changed light and reference per declared view", sidecar={"run_id": RUN.run_id, "views": [row["view"] for row in SHEETS], "sheets": [row["contact_sheet"] for row in SHEETS]})
print(f"contact sheets={len(SHEETS)} from {JUDGEMENT_DIR}", flush=True)

# %% [markdown]
# ## 7. Appearance Judgement
#
# The judge measures detail rather than comparing pixels to the reference: edge density and colour diversity against the baseline, specular highlights on the brushed close-ups, array and perforation periodicity, semantic class coverage and the capture verdicts.

# %%
# criteria table and detail metrics
TEL.set_phase("judgement")
stage = report.start("JUDGEMENT", path=JUDGEMENT_DIR)
CRITERIA = pd.DataFrame(JUDGEMENT["criteria"])
display(CRITERIA)
METRICS = pd.DataFrame([{"view": row["view"], **{f"baseline_{k}": v for k, v in row.get("baseline", {}).items()}, **{f"candidate_{k}": v for k, v in row.get("candidate", {}).items()}} for row in JUDGEMENT["views"] if "candidate" in row])
display(METRICS[[c for c in METRICS.columns if c.endswith(("view", "edge_density", "colour_diversity", "highlight_fraction", "mean_luminance"))]])
ACCEPT.record("JD-01", "appearance judgement passed every criterion", passed=JUDGEMENT["status"] == "PASSED", measured=f"{int(CRITERIA['passed'].sum())}/{len(CRITERIA)} criteria", evidence=str(JUDGEMENT_DIR / "judgement.json"))
stage.done("MEASURED", criteria=len(CRITERIA), passed=int(CRITERIA["passed"].sum()))

# %% [markdown]
# Recompute every view's detail metrics on the granted device from the retained buffers and cross-check the judgement receipt.

# %%
# recompute every view's detail metrics on the granted device from the retained buffers and cross-check the judgement receipt
TEL.set_phase("device-metrics")
stage = report.start("DEVICE METRICS", device=DEVICE_NAME, views=len(JUDGEMENT["views"]))
rows = []
t0 = time.perf_counter()
for row in tqdm(JUDGEMENT["views"], desc="device metrics"):
    if "candidate" not in row:
        continue
    sidecar = read_json(CAND_DIR / f"{row['view']}.sidecar.json")
    rgb = XP.asarray(np.load(CAND_DIR / sidecar["buffers"]["rgb"]["path"])[..., :3])
    depth = XP.asarray(np.load(CAND_DIR / sidecar["buffers"]["distance_to_camera"]["path"]))
    recomputed = detail_metrics(rgb, foreground_mask(depth, XP), edge_floor=JUDGEMENT["knobs"]["edge_floor"], xp=XP)
    rows.append({"view": row["view"], **{f"receipt_{k}": v for k, v in row["candidate"].items()}, **{f"device_{k}": v for k, v in recomputed.items()}})
cp.cuda.Device().synchronize()
DEVICE_METRICS = pd.DataFrame(rows)
DEVICE_ELAPSED_S = time.perf_counter() - t0
DEVICE_METRICS["edge_density_delta"] = (DEVICE_METRICS["device_edge_density"] - DEVICE_METRICS["receipt_edge_density"]).abs()
DEVICE_METRICS["pixels_delta"] = (DEVICE_METRICS["device_foreground_pixels"] - DEVICE_METRICS["receipt_foreground_pixels"]).abs()
display(DEVICE_METRICS[["view", "receipt_edge_density", "device_edge_density", "edge_density_delta", "receipt_foreground_pixels", "device_foreground_pixels", "pixels_delta"]])
ACCEPT.record("JD-02", "device recomputation of the detail metrics agrees with the judgement receipt", passed=bool((DEVICE_METRICS["edge_density_delta"] <= CONTROL_TOLERANCE * 1e3).all() and (DEVICE_METRICS["pixels_delta"] == 0).all()), measured=f"max edge density delta {DEVICE_METRICS['edge_density_delta'].max():.2e} over {len(DEVICE_METRICS)} views on {DEVICE_NAME} in {DEVICE_ELAPSED_S:.2f} s", evidence=str(JUDGEMENT_DIR / "judgement.json"))
stage.done("MEASURED", views=len(DEVICE_METRICS), elapsed_s=round(DEVICE_ELAPSED_S, 2), device=DEVICE_NAME)

# %% [markdown]
# Edge density per view, baseline against candidate.

# %%
# edge density per view, baseline against candidate
lit = METRICS[(METRICS["baseline_mean_luminance"] > 0.02) & (METRICS["candidate_mean_luminance"] > 0.02)]
print(f"plotting edge density for {len(lit)} lit views of {len(METRICS)}", flush=True)
fig, ax = plt.subplots(figsize=(12, 4.5))
x = np.arange(len(lit))
ax.bar(x - 0.2, lit["baseline_edge_density"], width=0.4, label="baseline", color="#3a3a3a")
ax.bar(x + 0.2, lit["candidate_edge_density"], width=0.4, label="candidate", color=THEME["accent"])
ax.set_xticks(x)
ax.set_xticklabels(lit["view"], rotation=60, ha="right", fontsize=7)
ax.set_ylabel("edge density on the vehicle")
ax.set_title(f"Detail gain per lit view, floor {JUDGEMENT['knobs']['detail_gain']}x")
ax.legend()
figures.publish(fig, RUN.dir("figures") / "edge_density.png", subject="edge density on foreground pixels per view for baseline and candidate", sidecar={"run_id": RUN.run_id, "views": lit["view"].tolist(), "baseline": lit["baseline_edge_density"].tolist(), "candidate": lit["candidate_edge_density"].tolist()})
print(f"lit views compared={len(lit)} mean gain={float((lit['candidate_edge_density'] / lit['baseline_edge_density'].clip(lower=1e-6)).mean()):.2f}x", flush=True)

# %% [markdown]
# ## 8. Engineering v4 & Physics Fixtures
#
# ### 8.1 Engineering v4 Against v2
#
# The rebuild preserves every bound the derivation reads and adds the rear arrays and floodlights as declared lumps, so v4 differs from v2 only in the mass fields, the envelope, the wrench arms about the moved centre of mass and the mass-dependent transfer figures. Any difference outside those is a defect.

# %%
# engineering comparison and mass properties
TEL.set_phase("engineering")
stage = report.start("ENGINEERING")
COMPARISON = read_json(CANDIDATE_DIR / "engineering_v4_comparison.json")
ENGINEERING = read_json(CANDIDATE_DIR / "engineering.json")
ADDED = ENGINEERING["geometry_provenance"]["added_lumps"]
print(f"[engineering] derivation={ENGINEERING['geometry_provenance']['derivation']} differences={len(COMPARISON['differences'])} unexpected={len(COMPARISON['unexpected'])} added_lumps={ADDED}")
display(pd.DataFrame([{"schema": ENGINEERING["schema"], "unexpected_differences": len(COMPARISON["unexpected"]), "differences": len(COMPARISON["differences"]), "added_lumps": len(ADDED), "dry_mass_kg": ENGINEERING["dry"]["mass_kg"], "wet_mass_kg": ENGINEERING["initial_wet"]["mass_kg"], "thrusters": len(ENGINEERING["propulsion"]["thrusters"]), "wrench_rank": ENGINEERING["propulsion"]["rank"], "camera_mounts": [m["name"] for m in ENGINEERING["camera"]["mounts"]]}]).T.rename(columns={0: "value"}))
display(pd.DataFrame(ENGINEERING["dry"]["inertia_com_body_kg_m2"], columns=["x", "y", "z"], index=["x", "y", "z"]))
THRUSTERS = pd.DataFrame(ENGINEERING["propulsion"]["thrusters"])
display(THRUSTERS[["name", "position_body_m", "thrust_direction_body", "maximum_thrust_n"]])
ACCEPT.record("EN-01", "engineering v4 differs from v2 only in the declared mass fields", passed=not COMPARISON["unexpected"], measured=f"{len(COMPARISON['differences'])} differences, {len(COMPARISON['unexpected'])} unexpected, at tolerance {COMPARISON['tolerance']}", evidence=str(CANDIDATE_DIR / "engineering_v3_comparison.json"))
stage.done("MEASURED", unexpected=len(COMPARISON["unexpected"]), thrusters=len(THRUSTERS))

# %% [markdown]
# ### 8.2 G1-08 & G1-23 Fixtures
#
# Zero input, constant force and constant torque about each principal axis against closed forms at two timesteps, inertia admissibility, thruster sign and six-axis nonnegative authority.

# %%
# fixture receipt
FIXTURES = read_json(FIXTURES_JSON)
display(pd.DataFrame([{"passed": FIXTURES["passed"], "zero_input": FIXTURES["zero_input"]["passed"], "constant_force": FIXTURES["constant_force"]["passed"], "constant_torque": FIXTURES["constant_torque"]["passed"], "inertia_admissible": FIXTURES["inertia"]["admissible"], "thruster_signs": FIXTURES["thrusters"]["all_signs_valid"], "wrench_rank": FIXTURES["thrusters"]["wrench_rank"], "tolerance": FIXTURES["tolerance"], "duration_s": FIXTURES["duration_s"], "dt_s": FIXTURES["dt_s"]}]).T.rename(columns={0: "value"}))
FORCE = pd.DataFrame(FIXTURES["constant_force"]["ladder"])
display(FORCE)
TORQUE = pd.DataFrame([{"moment_kg_m2": a["moment_kg_m2"], "dt_s": r["dt_s"], "error": r["error"], "off_axis_rad_s": r["off_axis_rad_s"]} for a in FIXTURES["constant_torque"]["axes"] for r in a["ladder"]])
display(TORQUE)
display(pd.Series(FIXTURES["thrusters"]["nonnegative_authority"]).rename("feasible").to_frame().T)
ACCEPT.record("FX-01", "zero-gravity, constant-force and constant-torque fixtures within the 1 percent bar with convergence", passed=FIXTURES["passed"] and FIXTURES["constant_force"]["converging"], measured=f"force position error {FORCE['position_error'].max():.2e}, torque error {TORQUE['error'].max():.2e}", evidence=str(FIXTURES_JSON))
ACCEPT.record("FX-02", "inertia admissible and wrench spans six axes with nonnegative authority", passed=FIXTURES["inertia"]["admissible"] and FIXTURES["thrusters"]["all_signs_valid"], measured=f"principal {[round(v, 3) for v in FIXTURES['inertia']['principal_kg_m2']]} kg m2, rank {FIXTURES['thrusters']['wrench_rank']}", evidence=str(FIXTURES_JSON))

# %% [markdown]
# Convergence plot of the analytic fixtures.

# %%
# convergence plot of the analytic fixtures
print(f"plotting convergence for {len(FORCE)} force points and {len(FIXTURES['constant_torque']['axes'])} torque axes", flush=True)
fig, ax = plt.subplots(figsize=(8, 4))
ax.loglog(FORCE["dt_s"], FORCE["position_error"], marker="o", label="constant force position", color=THEME["accent"])
for k, axis_row in enumerate(FIXTURES["constant_torque"]["axes"]):
    ladder = pd.DataFrame(axis_row["ladder"])
    ax.loglog(ladder["dt_s"], ladder["error"].clip(lower=1e-17), marker="s", label=f"torque axis {k} ({axis_row['moment_kg_m2']:.2f} kg m2)")
ax.axhline(FIXTURES["tolerance"], color="#e8e8e8", linestyle="--", linewidth=0.8, label="tolerance")
ax.set_xlabel("timestep (s)")
ax.set_ylabel("relative error against the closed form")
ax.set_title("Fixture convergence")
ax.legend(fontsize=7)
figures.publish(fig, RUN.dir("figures") / "fixture_convergence.png", subject="relative error of the analytic fixtures at two timesteps", sidecar={"run_id": RUN.run_id, "force": FORCE.to_dict("records"), "torque": TORQUE.to_dict("records")})
print(f"fixtures passed={FIXTURES['passed']} force_err={FORCE['position_error'].max():.2e} torque_err={TORQUE['error'].max():.2e}", flush=True)

# %% [markdown]
# Frame graph.

# %%
# frame graph
FRAME_GRAPH = read_json(FIXTURES_JSON.parent / "frame_graph.json")
NODES = pd.DataFrame(FRAME_GRAPH["nodes"])
display(NODES[["name", "parent", "translation_body_m"]])
ACCEPT.record("FG-01", "frame graph lists body, pivots, camera mounts and every thruster", passed=len(NODES) >= 4 + len(THRUSTERS) + len(ENGINEERING["camera"]["mounts"]), measured=f"{len(NODES)} nodes", evidence=str(FIXTURES_JSON.parent / "frame_graph.json"))
print(f"frame graph nodes={len(NODES)}", flush=True)

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# The acceptance sheet collects every criterion above with its measured value and evidence path; the compute plot covers the whole notebook by phase.

# %%
# acceptance sheet
TEL.set_phase("acceptance")
SHEET = ACCEPT.frame()
display(SHEET)
fig, ax = plt.subplots(figsize=(10, 0.35 * len(SHEET) + 1))
colours = [THEME["accent"] if v == "PASS" else "#b00020" for v in SHEET["verdict"]]
ax.barh(SHEET["id"], [1] * len(SHEET), color=colours)
ax.set_xticks([])
ax.set_title(f"Acceptance for {EXPERIMENT}: {ACCEPT.counts}")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict per acceptance criterion", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": SHEET.to_dict("records")})
RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"acceptance green={ACCEPT.green} counts={ACCEPT.counts}", flush=True)

# %% [markdown]
# Write the artifact manifest, stop sampling, and close the run.

# %%
# write the artifact manifest, stop sampling, and close the run
stage = report.start("MANIFEST OUT", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), manifest=MANIFEST_OUT.name)
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="the notebook completed inside one sampling interval")
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "phases": sorted(COMPUTE["phase"].unique().tolist())})
    PHASE_TABLE = perf.phase_table(COMPUTE)
    display(PHASE_TABLE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()))
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "run_mode": K.run_mode, "attempt": ATTEMPT["attempt_id"], "device": DEVICE_NAME, "device_uuid": GRANTED.device_uuids[0], "shards": GRANTED.shards, "candidate": str(CANDIDATE_DIR), "candidate_cache_key": MANIFEST["cache_key"], "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "meshes": MANIFEST["mesh_count"], "triangles": MANIFEST["triangle_count"], "materials": MANIFEST["material_count"], "views_per_set": CAND_REPORT["views"], "judgement_status": JUDGEMENT["status"], "engineering_unexpected_differences": len(COMPARISON["unexpected"]), "engineering_added_lumps": ADDED, "fixtures_passed": FIXTURES["passed"], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([{k: v for k, v in SUMMARY.items() if not isinstance(v, dict)}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)
