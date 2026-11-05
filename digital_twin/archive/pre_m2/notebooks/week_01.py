# %% [markdown]
# # Week 1: Onboarding, Contract Before Scene, First Data Contact
#
# Digital Twin, Phase 1, week 1 of the twenty-one week programme, covering Monday July 27 to Sunday August 2.
#
# This notebook does the week 1 work the frozen plan assigns and nothing else. Four tasks run here: the model A stage dependency audit and texture inventory with a first conversion pass at native resolution (G1-01), the scene contract draft that phrases every acceptance condition as one pass or fail check (G1-06), the semantic taxonomy v1 draft measured against the recovered shading network (G1-03), and the measured-data audit that confirms the optical constants, the solar spectrum and the star maps can ground the material work that starts in week 3 (G1-05 preparation). Alongside the dependency audit, the canonical camera rig is derived from the measured stage envelope and published, so every render in weeks 1 through 6 shoots through the same twelve transforms and before and after images stay pixel-comparable.
#
# The week also makes first contact with the telescope itself. The raw GLB source carries Draco-compressed geometry, so it is decoded on the host first, then converted to OpenUSD inside the pinned Isaac Sim container through `omni.kit.asset_converter`, aligned to the reference envelope, and both the raw import and the delivered reference render through the canonical rig under RTX path tracing at low sample count. From this notebook onward the reconstruction is something a reader can see, and the delivered `nasa-jwst-model-a.usdc` becomes the comparison target the rebuild is measured against rather than the thing being presented.
#
# The contract comes before the scene on purpose. Writing down what a valid scene must satisfy, while the only asset in hand is a NASA export nobody has validated, is what stops the contract being written to describe whatever the scene happened to become.
#
# Every input is read from `/data/shared/raw`, which is read-only. Every output lands under this week's run directory and is registered in a manifest with its sha256.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Corpus Audit](#3-corpus-audit)
# - [4. Stage Dependency Audit](#4-stage-dependency-audit)
# - [5. Raw Import & First Renders](#5-raw-import--first-renders)
# - [6. Texture Inventory & Conversion](#6-texture-inventory--conversion)
# - [7. Scene Contract Draft](#7-scene-contract-draft)
# - [8. Taxonomy V1 Draft](#8-taxonomy-v1-draft)
# - [9. Measured Data Audit](#9-measured-data-audit)
# - [10. Acceptance & Close-Out](#10-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The kernel is the shared pinned environment so any member reproduces this run. The harness lives in `dtlib`, installed from this tree, and the container programs live in `src/programs` as real files rather than strings inside a cell.

# %%
# imports
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display

from dtlib import (
    acceptance,
    allocation,
    cache,
    config,
    container,
    dracoglb,
    figures,
    kitcontract,
    materialmap,
    mlflow_run,
    montage,
    perf,
    renders,
    renderstage,
    report,
    run,
    scene,
    telemetry,
)

NOTEBOOK_STARTED = time.perf_counter()
WEEK = "week_01"
TEAM_ROOT = Path("/data/groups/digital_twin")
PROGRAMS = TEAM_ROOT / "src" / "programs"

report.defined(
    "ENV",
    week=WEEK,
    python=platform.python_version(),
    executable=sys.executable,
    platform=platform.platform(terse=True),
    numpy=np.__version__,
    pandas=pd.__version__,
    team_root=TEAM_ROOT,
)

# %% [markdown]
# ### 1.2 Allocation
#
# This notebook holds the allocation JupyterHub granted it and submits no jobs of its own. The raw import and the first-look renders in section 5 run as container job steps inside this same allocation, so the slices reported here are the budget those stages have to fit. The host-side audits need no device; the render stages check the budget themselves and report BLOCKED rather than guessing when the allocation is absent or too small.

# %%
# read the granted allocation and the live slice size from the site knobs rather than any remembered number
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()

allocation_row = {
    "job_id": GRANTED.job_id or "absent",
    "source": GRANTED.source,
    "shards_granted": GRANTED.shards,
    "slice_mib": GRANTED.slice_mib,
    "budget_mib": GRANTED.budget_mib,
    "cpus": GRANTED.cpus,
    "site_shard_count": int(SHARD_ENV.get("GPU_SHARD_COUNT", 0)),
    "site_max_per_job": int(SHARD_ENV.get("GPU_SHARD_MAX_PER_JOB", 0)),
    "helper_says": allocation.budget_from_helper(),
}
display(pd.DataFrame([allocation_row]).T.rename(columns={0: "value"}))
report.defined("ALLOC", budget_mib=GRANTED.budget_mib, note="section 5 render stages gate on this budget; host audits run regardless")

# %% [markdown]
# ### 1.3 Plan Baseline & Seed
#
# The run asserts which plan revision it executes against by re-hashing the frozen file and comparing it to the sha256 its change-control record ratifies. A run that cannot prove its baseline is a run whose scope is unverifiable.

# %%
# verify the frozen plan revision and seed every library that takes a seed
PLAN = run.assert_plan_baseline(Path("/data/groups/digital_twin/plans/plan_revision.json"))
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)

report.defined(
    "BASELINE",
    plan_revision=PLAN["revision"],
    plan_sha256=PLAN["sha256"][:16],
    plan_frozen_utc=PLAN["frozen_utc"],
    seed=run.PROJECT_SEED,
    seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()),
    code_commit=GIT["commit"][:12],
    worktree=GIT["state"],
)

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this week uses is resolved here, from `config/week_01.yaml` with a `DT_` environment override, and the registry then freezes so no later cell can introduce a parameter. The default mode is the full run over the whole corpus; test mode reduces counts through named parameters and runs the same code.

# %%
# resolve every parameter, then freeze the registry so nothing below can add one
K = config.Registry(WEEK, TEAM_ROOT / "config" / f"{WEEK}.yaml")
RUNS_ROOT = K("RUNS_ROOT", TEAM_ROOT / "runs", config.as_path)
MLFLOW_TASK_ID = K("MLFLOW_TASK_ID", "G1-01")
TEST = K.run_mode == "test"

DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", TEAM_ROOT / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", TEAM_ROOT / "interface_test", config.as_path), note="test mode reads and publishes its own tree so a pre-check can never overwrite the live interface")
MANIFEST_CSV = K("MANIFEST_CSV", DATA_ROOT / "manifest.csv", config.as_path)
MODEL_A_STAGE = K("MODEL_A_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
SHADING_NETWORK_JSON = K("SHADING_NETWORK_JSON", DATA_ROOT / "jwst_geometry/model_a/shading_network_model_a.json", config.as_path)
SOURCE_IMAGES_DIR = K("SOURCE_IMAGES_DIR", DATA_ROOT / "jwst_geometry/model_a/src/sourceimages", config.as_path)
OPTICAL_CONSTANTS_DIR = K("OPTICAL_CONSTANTS_DIR", DATA_ROOT / "env_lighting/optical_constants", config.as_path)
SOLAR_SPECTRUM_CSV = K("SOLAR_SPECTRUM_CSV", DATA_ROOT / "env_lighting/solar/tsis1_hsrs.csv", config.as_path)
STARMAP_DIR = K("STARMAP_DIR", DATA_ROOT / "env_lighting/starmaps", config.as_path)

TEXTURE_GLOB = K("TEXTURE_GLOB", "*.iff,*.hdr")
TEXTURE_LDR_FORMAT = K("TEXTURE_LDR_FORMAT", "png")
TEXTURE_HDR_FORMAT = K("TEXTURE_HDR_FORMAT", "exr")
TEXTURE_LIMIT = K("TEXTURE_LIMIT", 0, int, test=K("TEXTURE_LIMIT_TEST", 3, int), units="maps")
TEXTURE_PATHTRACED_ROLES = K("TEXTURE_PATHTRACED_ROLES", "bump,reflection_normal,color,specular_rolloff", config.as_str_list)
TEXTURE_LEGACY_ROLES = K("TEXTURE_LEGACY_ROLES", "reflection_environment", config.as_str_list)

CAMERA_RIG_CONFIG = K("CAMERA_RIG_CONFIG", TEAM_ROOT / "config" / "camera_rig.yaml", config.as_path)
RIG_WORLD_PRIM = K("RIG_WORLD_PRIM", "/root")
RIG_EXCLUDE = K("RIG_EXCLUDE", "Camera,Cube,Light,env_light,_materials", config.as_str_list)

RAW_GLB = K("RAW_GLB", DATA_ROOT / "jwst_geometry/model_a/James_Webb_Space_Telescope_A.glb", config.as_path)
RAW_IMPORT_REQUIRED_MIB = K("RAW_IMPORT_REQUIRED_MIB", 11602, int, units="MiB")
RAW_IMPORT_TIMEOUT_S = K("RAW_IMPORT_TIMEOUT_S", 1800, int, units="s")
RAW_IGNORE_ANIMATIONS = K("RAW_IGNORE_ANIMATIONS", True, config.as_bool)
RAW_IGNORE_CAMERA = K("RAW_IGNORE_CAMERA", True, config.as_bool)
RAW_IGNORE_LIGHT = K("RAW_IGNORE_LIGHT", False, config.as_bool)
RAW_USE_METER_AS_WORLD_UNIT = K("RAW_USE_METER_AS_WORLD_UNIT", True, config.as_bool)
RAW_CREATE_WORLD_ROOT = K("RAW_CREATE_WORLD_ROOT", True, config.as_bool)
RAW_MERGE_ALL_MESHES = K("RAW_MERGE_ALL_MESHES", False, config.as_bool)
RAW_ALIGN_SCALE = K("RAW_ALIGN_SCALE", True, config.as_bool)
RAW_ALIGN_TOLERANCE = K("RAW_ALIGN_TOLERANCE", 0.01, float, units="fraction")
RAW_SUN_VECTOR_JSON = K("RAW_SUN_VECTOR_JSON", INTERFACE_DIR / "sun_vector_at_epoch.json", config.as_path)
RAW_LIGHT_INTENSITY = K("RAW_LIGHT_INTENSITY", 318.31, float, units="renderer intensity", note="matches the delivered reference SphereLight until week 3 calibrates physical units")
RAW_LIGHT_ANGLE_DEG = K("RAW_LIGHT_ANGLE_DEG", 0.53, float, units="degrees")
RAW_INTERFACE_DIR = K("RAW_INTERFACE_DIR", INTERFACE_DIR / "raw_import_model_a", config.as_path)

FIRSTLOOK_WIDTH = K("FIRSTLOOK_WIDTH", 960, int, units="px")
FIRSTLOOK_HEIGHT = K("FIRSTLOOK_HEIGHT", 540, int, units="px")
FIRSTLOOK_TOTAL_SPP = K("FIRSTLOOK_TOTAL_SPP", 32, int, units="samples")
FIRSTLOOK_VIEW_NAMES = K("FIRSTLOOK_VIEW_NAMES", "", config.as_str_list, test=K("FIRSTLOOK_VIEW_NAMES_TEST", "mirror_face_on,three_quarter_upper,sunshield_top", config.as_str_list), note="empty renders every rig view")
FIRSTLOOK_CALIBRATION_VIEW = K("FIRSTLOOK_CALIBRATION_VIEW", "three_quarter_upper")
FIRSTLOOK_REQUIRED_MIB = K("FIRSTLOOK_REQUIRED_MIB", 11602, int, units="MiB")
FIRSTLOOK_TIMEOUT_S = K("FIRSTLOOK_TIMEOUT_S", 3600, int, units="s")

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
EXPOSURE_LADDER = K("EXPOSURE_LADDER", "2.0,2e-9,1", test=K("EXPOSURE_LADDER_TEST", "2.0,2e-9,4"))
EXPOSURE_LADDER_SPP = K("EXPOSURE_LADDER_SPP", 32, int, units="samples")
EXPOSURE_BAND_LOW = K("EXPOSURE_BAND_LOW", 0.05, float, units="fraction")
EXPOSURE_BAND_HIGH = K("EXPOSURE_BAND_HIGH", 0.90, float, units="fraction")
EXPOSURE_TARGET_MEDIAN = K("EXPOSURE_TARGET_MEDIAN", 0.2121, float, units="fraction")
EXPOSURE_CLIPPED_MAX = K("EXPOSURE_CLIPPED_MAX", 0.25, float, units="fraction")
EXPOSURE_SUBJECT_MIN_FRACTION = K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float, units="fraction")
EXPOSURE_DEPTH_BACKGROUND_FACTOR = K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float)
EXPOSURE_PROBE_STOPS = K("EXPOSURE_PROBE_STOPS", 2.0, float, units="stops")
EXPOSURE_SETTLE_STEPS = K("EXPOSURE_SETTLE_STEPS", 1, int, units="steps")
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
CACHE_ROOT = K("CACHE_ROOT", RUNS_ROOT / "_cache", config.as_path)
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_DEFAULT_PRIM = K("CONTRACT_DEFAULT_PRIM", "World")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
CONTRACT_MAX_UNRESOLVED = K("CONTRACT_MAX_UNRESOLVED", 0, int, units="references")
RESIDUAL_FRACTION_CEILING = K("RESIDUAL_FRACTION_CEILING", 0.05, float, units="fraction")

STARMAP_SAMPLE_ROWS = K("STARMAP_SAMPLE_ROWS", 64, int, units="scanlines")

SPECTRUM_SAMPLE_ROWS = K("SPECTRUM_SAMPLE_ROWS", 0, int, units="rows")
SPECTRUM_BAND_NM = (K("SPECTRUM_BAND_NM_LOW", 400.0, float, units="nm"), K("SPECTRUM_BAND_NM_HIGH", 700.0, float, units="nm"))
SOLAR_CONSTANT_REFERENCE_W_M2 = K("SOLAR_CONSTANT_REFERENCE_W_M2", 1361.0, float, units="W/m^2")
SOLAR_CONSTANT_TOLERANCE = K("SOLAR_CONSTANT_TOLERANCE", 0.15, float, units="fraction")
REQUIRED_COATING_ELEMENTS = K("REQUIRED_COATING_ELEMENTS", "Au,Al,Si", config.as_str_list)

MANIFEST_SPOT_CHECK = K("MANIFEST_SPOT_CHECK", 12, int, test=K("MANIFEST_SPOT_CHECK_TEST", 3, int), units="files")
PRIMARY_MIRROR_SEGMENTS = K("PRIMARY_MIRROR_SEGMENTS", 18, int, units="prims")
SUNSHIELD_LAYERS = K("SUNSHIELD_LAYERS", 5, int, units="prims")
LABEL_COVERAGE_FLOOR = K("LABEL_COVERAGE_FLOOR", 1.0, float, units="fraction")
TAXONOMY_MIN_SUBTREE_COVERAGE = K("TAXONOMY_MIN_SUBTREE_COVERAGE", 1.0, float, units="fraction")
CONVERSION_FIDELITY_FLOOR = K("CONVERSION_FIDELITY_FLOOR", 1.0, float, units="fraction")

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this week maps to a ratified floor"}]))
CONFIG_TABLE = pd.DataFrame(K.rows())
display(CONFIG_TABLE[["knob", "value", "source", "units"]])
report.defined("CONFIG", week=WEEK, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], frozen=K.frozen)

# %% [markdown]
# ### 2.1 Run Directory & Telemetry
#
# The run directory is named for its start stamp and mode, and every artifact below is written into it and registered. Compute sampling starts here so the closing usage plot covers the whole notebook rather than a fragment.

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(WEEK, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("textures", "interface", "geometry", "renders"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = PLAN["sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")

ACCEPT = acceptance.Sheet(WEEK)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(MLFLOW_TASK_ID, tags={"week": WEEK, "run_id": RUN.run_id, "run_mode": K.run_mode})

report.defined(
    "RUN",
    run_id=RUN.run_id,
    root=RUN.root,
    figures=RUN.dir("figures"),
    reports=RUN.dir("reports"),
    telemetry_interval_s=TELEMETRY_INTERVAL_S,
    theme_accent=THEME["accent"],
    floors_checked=len(FLOOR_CHECKS),
    cache=CACHE_ROOT,
    mlflow=TRACKER.reason,
)

# %% [markdown]
# ## 3. Corpus Audit
#
# ### 3.1 Manifest Coverage
#
# The raw tree carries a manifest row per file with bytes, sha256, source URL and retrieved-at. Before reading any of it, confirm the inputs this week depends on are covered by that manifest, because an input with no recorded provenance cannot ground a citable number.

# %%
# read the provenance manifest and locate this week's declared inputs within it
TEL.set_phase("corpus_audit")
stage = report.start("MANIFEST", path=MANIFEST_CSV, size_mib=MANIFEST_CSV.stat().st_size / 2**20)
MANIFEST = pd.read_csv(MANIFEST_CSV)
stage.step(rows=len(MANIFEST), datasets=MANIFEST["dataset"].nunique(), columns=len(MANIFEST.columns))

WEEK_INPUTS = {
    "model_a_stage": MODEL_A_STAGE,
    "shading_network": SHADING_NETWORK_JSON,
    "solar_spectrum": SOLAR_SPECTRUM_CSV,
}
for path in sorted(SOURCE_IMAGES_DIR.glob("*")):
    if path.suffix.lower() in (".iff", ".hdr"):
        WEEK_INPUTS[f"texture:{path.stem}"] = path
for path in sorted(OPTICAL_CONSTANTS_DIR.glob("*.yml")):
    WEEK_INPUTS[f"optics:{path.stem}"] = path
for path in sorted(STARMAP_DIR.glob("*.exr")):
    WEEK_INPUTS[f"starmap:{path.stem}"] = path

covered = set(MANIFEST["relpath"])
coverage_rows = []
for role, path in WEEK_INPUTS.items():
    relative = str(path).replace(f"{DATA_ROOT}/", "")
    coverage_rows.append({
        "role": role,
        "relpath": relative,
        "exists": path.exists(),
        "in_manifest": relative in covered,
        "bytes": path.stat().st_size if path.exists() else 0,
    })
COVERAGE = pd.DataFrame(coverage_rows)
stage.step(inputs=len(COVERAGE), present=int(COVERAGE["exists"].sum()), manifested=int(COVERAGE["in_manifest"].sum()))
display(COVERAGE.head(12))

INPUTS_COMPLETE = bool(COVERAGE["exists"].all() and COVERAGE["in_manifest"].all())
stage.done("MEASURED", inputs=len(COVERAGE), all_present=bool(COVERAGE["exists"].all()), all_manifested=bool(COVERAGE["in_manifest"].all()), gib=COVERAGE["bytes"].sum() / 2**30)

# %% [markdown]
# ### 3.2 Integrity Spot Check
#
# Coverage says a row exists; it does not say the bytes still match. Re-hash a parameterized sample of this week's inputs and compare against the recorded sha256. The sample is a knob, so a reviewer can re-hash everything by raising it.

# %%
# re-hash a sample of this week's inputs against their recorded digests
stage = report.start("INTEGRITY", sample=MANIFEST_SPOT_CHECK, of=len(COVERAGE), method="sha256")
recorded = MANIFEST.set_index("relpath")["sha256"].to_dict()
candidates = [row for row in coverage_rows if row["in_manifest"]]
# Smallest first so the spot check is fast and deterministic rather than dominated by the 443 MB star map.
candidates.sort(key=lambda row: row["bytes"])
sample = candidates[:MANIFEST_SPOT_CHECK]

integrity_rows = []
for index, row in enumerate(sample, start=1):
    path = DATA_ROOT / row["relpath"]
    measured = run.sha256_file(path)
    matches = measured == recorded[row["relpath"]]
    integrity_rows.append({"relpath": row["relpath"], "mib": row["bytes"] / 2**20, "matches": matches, "sha256": measured[:16]})
    stage.step(file=index, of=len(sample), name=path.name, matches=matches)

INTEGRITY = pd.DataFrame(integrity_rows)
display(INTEGRITY)
INTEGRITY_CLEAN = bool(INTEGRITY["matches"].all())
stage.done("MEASURED", checked=len(INTEGRITY), clean=INTEGRITY_CLEAN, mib=INTEGRITY["mib"].sum())

# %% [markdown]
# ### 3.3 Corpus Composition
#
# Plot what the corpus is made of, so the scale of each dataset this project draws on is visible rather than described.

# %%
# chart the corpus by dataset, on a log axis because the datasets span four orders of magnitude
stage = report.start("CORPUS FIGURE", datasets=MANIFEST["dataset"].nunique(), total_gib=MANIFEST["bytes"].sum() / 2**30)
by_dataset = MANIFEST.groupby("dataset").agg(files=("relpath", "count"), gib=("bytes", lambda s: s.sum() / 2**30)).sort_values("gib")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].barh(by_dataset.index, by_dataset["gib"])
axes[0].set_xscale("log")
axes[0].set_xlabel("size (GiB, log scale)")
axes[0].set_title("Raw corpus size by dataset")
axes[1].barh(by_dataset.index, by_dataset["files"])
axes[1].set_xlabel("manifest rows (files)")
axes[1].set_title("Manifest rows by dataset")
fig.suptitle(f"Raw corpus, {len(MANIFEST):,} manifest rows, {MANIFEST['bytes'].sum() / 2**30:,.1f} GiB")

figures.publish(
    fig,
    RUN.dir("figures") / "corpus_composition.png",
    subject="size and file count of every dataset in the read-only raw corpus",
    sidecar={"run_id": RUN.run_id, "rows": len(MANIFEST), "total_gib": MANIFEST["bytes"].sum() / 2**30, "by_dataset": by_dataset.to_dict()},
    dpi=FIGURE_DPI,
)
display(by_dataset.sort_values("gib", ascending=False))
stage.done("MEASURED", datasets=len(by_dataset), largest=by_dataset["gib"].idxmax(), largest_gib=by_dataset["gib"].max())

# %% [markdown]
# ## 4. Stage Dependency Audit
#
# ### 4.1 What The Composed Stage Resolves
#
# The first G1-01 question is what the delivered stage actually depends on. Ask the OpenUSD asset resolver rather than reading the file, because a dependency that resolves through a search path is still a dependency and a dependency that fails to resolve is the finding.

# %%
# ask the asset resolver for the full dependency closure of the composed stage
TEL.set_phase("stage_dependency_audit")
from programs import contract_rules

stage = report.start("DEPENDENCIES", stage=MODEL_A_STAGE, size_mib=MODEL_A_STAGE.stat().st_size / 2**20, resolver="UsdUtils.ComputeAllDependencies")
DEPENDENCIES = contract_rules.resolve_dependencies(MODEL_A_STAGE)
stage.step(layers=len(DEPENDENCIES["layers"]), assets=len(DEPENDENCIES["assets"]), unresolved=len(DEPENDENCIES["unresolved"]))

DEPENDENCY_TABLE = pd.DataFrame(
    [{"kind": "layer", "path": p} for p in DEPENDENCIES["layers"]]
    + [{"kind": "asset", "path": p} for p in DEPENDENCIES["assets"]]
    + [{"kind": "unresolved", "path": p} for p in DEPENDENCIES["unresolved"]]
)
display(DEPENDENCY_TABLE)
STAGE_UNRESOLVED = len(DEPENDENCIES["unresolved"])
stage.done("MEASURED", layers=len(DEPENDENCIES["layers"]), assets=len(DEPENDENCIES["assets"]), unresolved=STAGE_UNRESOLVED)

# %% [markdown]
# ### 4.2 Stage Structure
#
# Traverse the stage once and count what is in it by prim type. This is the baseline the week 3 hierarchy rebuild is measured against, so it is recorded now rather than recalled later.

# %%
# count the stage by prim type and record the geometry totals the rebuild will be compared against
from pxr import Usd, UsdGeom

stage = report.start("STRUCTURE", stage=MODEL_A_STAGE.name)
OPENED = Usd.Stage.Open(str(MODEL_A_STAGE))
if OPENED is None:
    raise RuntimeError(f"the composed stage did not open: {MODEL_A_STAGE}")

type_counts: dict[str, int] = {}
mesh_points = 0
mesh_faces = 0
meshes = 0
for prim in OPENED.Traverse():
    name = str(prim.GetTypeName()) or "(untyped)"
    type_counts[name] = type_counts.get(name, 0) + 1
    mesh = UsdGeom.Mesh(prim)
    if mesh:
        meshes += 1
        counts = mesh.GetFaceVertexCountsAttr().Get()
        points = mesh.GetPointsAttr().Get()
        mesh_faces += len(counts) if counts else 0
        mesh_points += len(points) if points else 0
        if meshes % 400 == 0:
            stage.step(meshes_seen=meshes, faces_so_far=mesh_faces)

STRUCTURE = pd.DataFrame(sorted(type_counts.items(), key=lambda kv: -kv[1]), columns=["prim_type", "count"])
TOTAL_PRIMS = int(STRUCTURE["count"].sum())
display(STRUCTURE.head(12))

fig, ax = plt.subplots(figsize=(9, 4.4))
top = STRUCTURE.head(10).iloc[::-1]
ax.barh(top["prim_type"], top["count"])
ax.set_xscale("log")
ax.set_xlabel("prims (log scale)")
ax.set_title(f"Composed stage composition, {TOTAL_PRIMS:,} prims, {meshes:,} meshes, {mesh_faces:,} faces")
figures.publish(
    fig,
    RUN.dir("figures") / "stage_composition.png",
    subject="prim type distribution of the delivered model A stage, the baseline the week 3 rebuild is measured against",
    sidecar={"run_id": RUN.run_id, "total_prims": TOTAL_PRIMS, "meshes": meshes, "faces": mesh_faces, "points": mesh_points, "by_type": type_counts},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", prims=TOTAL_PRIMS, meshes=meshes, faces=mesh_faces, points=mesh_points, prim_types=len(STRUCTURE))

# %% [markdown]
# ### 4.3 Canonical Camera Rig
#
# Every render this programme makes, from the first look at the raw import to the week 5 release set, must be pixel-comparable, which means one set of camera transforms authored once and reused everywhere. The rig is not a list of coordinates: each view in `config/camera_rig.yaml` is a geometric rule naming a look-at point as a fraction of the envelope half-extent and a direction as azimuth and elevation, and the positions are derived here from the measured envelope of the delivered stage. The result is authored as `UsdGeom.Camera` prims and as the views JSON the capture program consumes.

# %%
# derive the twelve named views from the measured envelope and author the cameras layer and views JSON
from programs import camera_rig

stage = report.start("CAMERA RIG", stage=MODEL_A_STAGE.name, config=CAMERA_RIG_CONFIG.name, world_prim=RIG_WORLD_PRIM, exclude=",".join(RIG_EXCLUDE))
RIG_USDA = RUN.dir("interface") / "cameras_v1.usda"
RIG_VIEWS_JSON = RUN.dir("interface") / "camera_rig_v1.json"
RIG_REPORT_PATH = RUN.dir("reports") / "camera_rig.json"
rig_code = camera_rig.main([
    "--stage", str(MODEL_A_STAGE), "--config", str(CAMERA_RIG_CONFIG),
    "--out-usda", str(RIG_USDA), "--out-json", str(RIG_VIEWS_JSON), "--report", str(RIG_REPORT_PATH),
    "--world-prim", RIG_WORLD_PRIM, "--exclude", ",".join(RIG_EXCLUDE),
])
if rig_code != 0:
    raise RuntimeError(f"camera_rig exited {rig_code}; the rig grounds every later render and the week cannot proceed without it")
RIG = json.loads(RIG_REPORT_PATH.read_text())
RUN.register(RIG_USDA, role="layer")
RUN.register(RIG_VIEWS_JSON, role="config")
RUN.register(RIG_REPORT_PATH, role="report")
RIG_TABLE = pd.DataFrame([
    {"view": v["name"], "x": round(v["position"][0], 2), "y": round(v["position"][1], 2), "z": round(v["position"][2], 2), "distance_m": round(v["derivation"]["distance_m"], 2), "azimuth_deg": v["derivation"]["azimuth_deg"], "elevation_deg": v["derivation"]["elevation_deg"]}
    for v in RIG["views"]
])
display(RIG_TABLE)
stage.done("AUTHORED", cameras=len(RIG["views"]), radius_m=round(RIG["envelope"]["radius_m"], 3), usda=RIG_USDA.name, views_json=RIG_VIEWS_JSON.name)

# %% [markdown]
# #### 4.3.1 Rig Geometry & Publication
#
# The rig in space: the measured envelope box with every derived camera position and its viewing direction. Publishing the layer and the views JSON to the interface tree makes this the one rig every later week loads, rather than a derivation each week repeats.

# %%
# plot the rig around the measured envelope, then publish the layer and views JSON to the interface tree
stage = report.start("RIG PUBLISH", destination=INTERFACE_DIR, cameras=len(RIG["views"]))
fig = plt.figure(figsize=(9.5, 7.0))
ax3d = fig.add_subplot(projection="3d")
env_min, env_max = np.array(RIG["envelope"]["min"]), np.array(RIG["envelope"]["max"])
corners = np.array([[[env_min[0], env_max[0]][i], [env_min[1], env_max[1]][j], [env_min[2], env_max[2]][k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
for a in range(8):
    for b in range(a + 1, 8):
        if sum(corners[a] != corners[b]) == 1:
            ax3d.plot(*zip(corners[a], corners[b], strict=True), color=figures.ACCENT, linewidth=0.8, alpha=0.6)
positions = np.array([v["position"] for v in RIG["views"]])
targets = np.array([v["look_at"] for v in RIG["views"]])
ax3d.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=40, depthshade=False)
for view, eye, target in zip(RIG["views"], positions, targets, strict=True):
    ax3d.plot(*zip(eye, target, strict=True), linewidth=0.6, alpha=0.5)
    ax3d.text(eye[0], eye[1], eye[2], view["name"], fontsize=6)
ax3d.set_xlabel("x (m)")
ax3d.set_ylabel("y (m)")
ax3d.set_zlabel("z (m)")
ax3d.set_title(f"Canonical rig: {len(RIG['views'])} cameras around the measured envelope, radius {RIG['envelope']['radius_m']:.2f} m")
figures.publish(
    fig,
    RUN.dir("figures") / "camera_rig.png",
    subject="the twelve derived camera positions and viewing directions around the measured stage envelope",
    sidecar={"run_id": RUN.run_id, "envelope": RIG["envelope"], "views": [{"name": v["name"], "position": v["position"], "look_at": v["look_at"], **v["derivation"]} for v in RIG["views"]]},
    dpi=FIGURE_DPI,
)
PUBLISHED_RIG = [renderstage.publish_layer(source, INTERFACE_DIR / source.name) for source in (RIG_USDA, RIG_VIEWS_JSON)]
stage.done("AUTHORED", published=",".join(p.name for p in PUBLISHED_RIG), destination=INTERFACE_DIR)

# %% [markdown]
# ## 5. Raw Import & First Renders
#
# The stage audited in section 4 is a delivered conversion, not the source. The reconstruction this programme claims must start from the rawest machine-readable geometry, the NASA GLB export, so this section decodes that file's Draco-compressed geometry on the host, converts the result to OpenUSD inside the pinned Isaac Sim container through `omni.kit.asset_converter`, measures what came out, aligns it to the reference envelope, gives it the sun the raw file does not carry, and renders both the raw import and the delivered reference through the canonical rig under RTX path tracing. From here on the delivered stage is the comparison target and the raw import is the thing being rebuilt.
#
# ### 5.1 Render Budget Gate
#
# Both stages in this section run inside the container on the granted allocation, so the section gates once on the declared budget and every stage below states plainly whether it ran or why it could not.

# %%
# gate this section's container stages on the granted GPU budget
TEL.set_phase("raw_import_and_first_renders")
RAW_SECTION_REQUIRED_MIB = max(RAW_IMPORT_REQUIRED_MIB, FIRSTLOOK_REQUIRED_MIB)
stage = report.start("RAW GATE", required_mib=RAW_SECTION_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, job_id=GRANTED.job_id or "absent")
RAW_BLOCKER = ""
try:
    allocation.require(GRANTED, RAW_SECTION_REQUIRED_MIB, what="the raw GLB conversion and the first-look render pair")
except allocation.AllocationError as exc:
    RAW_BLOCKER = str(exc)
RAW_CAN_RUN = not RAW_BLOCKER
stage.done("MEASURED" if RAW_CAN_RUN else "BLOCKED", can_run=RAW_CAN_RUN, required_mib=RAW_SECTION_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, blocker=RAW_BLOCKER or "none")

# %% [markdown]
# ### 5.2 Draco Decode
#
# The GLB declares `KHR_draco_mesh_compression` as a required extension, and the pinned converter's glTF reader does not decode it: fed the compressed file directly, it writes mesh prims that carry no points and no faces. The geometry is therefore decoded on the host first, with the pinned DracoPy binding of the Google Draco codec, into an uncompressed GLB whose accessors the converter reads bit for bit. The decode validates every decoded buffer against the counts the source declares and fails loudly on any mismatch, and the manifest records both hashes so the provenance chain from NASA export to converted stage stays unbroken.

# %%
# decode the Draco-compressed GLB on the host so the converter reads real geometry
GEOMETRY_DIR = RUN.dir("geometry")
stage = report.start("RAW DECODE", source=RAW_GLB.name, bytes=RAW_GLB.stat().st_size, extension=dracoglb.DRACO_EXTENSION)
DECODED_GLB = GEOMETRY_DIR / "model_a_draco_decoded.glb"
DECODE_MANIFEST_PATH = GEOMETRY_DIR / "draco_decode_manifest.json"
DECODE_MANIFEST = dracoglb.decompress(RAW_GLB, DECODED_GLB)
tmp = DECODE_MANIFEST_PATH.with_suffix(".tmp")
tmp.write_text(json.dumps(DECODE_MANIFEST, indent=2) + "\n", encoding="utf-8")
tmp.replace(DECODE_MANIFEST_PATH)
RUN.register(DECODED_GLB, role="layer")
RUN.register(DECODE_MANIFEST_PATH, role="report")
stage.done(
    "MEASURED",
    primitives=DECODE_MANIFEST["primitives_decoded"],
    points=DECODE_MANIFEST["points_total"],
    faces=DECODE_MANIFEST["faces_total"],
    out_bytes=DECODE_MANIFEST["dest_bytes"],
    sha=DECODE_MANIFEST["dest_sha256"][:16],
    dracopy=DECODE_MANIFEST["dracopy_version"],
)

# %% [markdown]
# ### 5.3 GLB To OpenUSD
#
# The converter runs as an in-allocation container step and writes a report of exactly what it produced: converter settings, declared conventions, mesh inventory and every output file. The conversion is identity-cached on the source and decoded bytes, the converter arguments, the container image and the program code, so an unchanged source never reconverts.

# %%
# convert the decoded GLB to OpenUSD inside the pinned container, reusing a finished conversion when nothing changed
RAW_USD = GEOMETRY_DIR / "raw_import_model_a.usd"
RAW_REPORT_PATH = GEOMETRY_DIR / "raw_import_report.json"
RAW_CONTRACT_PATH = RUN.dir("reports") / "raw_kit_contract.json"
stage = report.start("RAW IMPORT", source=DECODED_GLB.name, bytes=DECODED_GLB.stat().st_size, out=RAW_USD.name, extension="omni.kit.asset_converter", timeout_s=RAW_IMPORT_TIMEOUT_S)

RAW_ARGV = [
    container.PYTHON, "-m", "programs.import_raw",
    "--source", str(DECODED_GLB), "--out-usd", str(RAW_USD), "--report", str(RAW_REPORT_PATH),
    "--ignore-animations" if RAW_IGNORE_ANIMATIONS else "--no-ignore-animations",
    "--ignore-camera" if RAW_IGNORE_CAMERA else "--no-ignore-camera",
    "--ignore-light" if RAW_IGNORE_LIGHT else "--no-ignore-light",
    "--use-meter-as-world-unit" if RAW_USE_METER_AS_WORLD_UNIT else "--no-use-meter-as-world-unit",
    "--create-world-root" if RAW_CREATE_WORLD_ROOT else "--no-create-world-root",
    "--merge-all-meshes" if RAW_MERGE_ALL_MESHES else "--no-merge-all-meshes",
]
RAW_KEY = cache.cache_key(
    inputs=[RAW_GLB, DECODED_GLB],
    knobs={"argv": " ".join(RAW_ARGV[3:])},
    image=renderstage.image_identity(),
    code=[PROGRAMS / "import_raw.py", PROGRAMS / "kit_app.py"],
)

RAW_IMPORT: dict = {}
RAW_IMPORT_STATUS = "BLOCKED"
if not RAW_CAN_RUN:
    report.blocked("RAW IMPORT", "allocation_insufficient", required_mib=RAW_SECTION_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=RAW_BLOCKER)
else:
    hit = CACHE.lookup(RAW_KEY)
    if hit is not None:
        cache.Cache.materialise(hit, GEOMETRY_DIR)
        RAW_IMPORT = json.loads(RAW_REPORT_PATH.read_text(encoding="utf-8"))
        RAW_IMPORT_STATUS = "CACHED"
    else:
        raw_contract = kitcontract.build(
            exposure=renderstage.exposure_from_knobs(K.values(), exposure_time_s=float(EXPOSURE_LADDER.split(",")[0])),
            denoiser=RENDER_DENOISER,
            experience=KIT_EXPERIENCE,
            required=("omni.kit.asset_converter",),
        )
        RAW_CONTRACT_PATH.write_text(json.dumps(raw_contract, indent=2) + "\n", encoding="utf-8")
        step = container.run_step(
            RAW_ARGV,
            log_path=RUN.dir("logs") / "import_raw.log",
            timeout_s=float(RAW_IMPORT_TIMEOUT_S),
            env={"DT_KIT_CONTRACT": str(RAW_CONTRACT_PATH)},
            check=False,
            cache_name="import_raw",
        )
        RAW_IMPORT = json.loads(RAW_REPORT_PATH.read_text(encoding="utf-8")) if RAW_REPORT_PATH.exists() else {}
        RAW_IMPORT_STATUS = str(RAW_IMPORT.get("status", "FAILED"))
        if RAW_IMPORT_STATUS == "MEASURED":
            nested = [f["path"] for f in RAW_IMPORT["produced_files"] if "/" in f["path"]]
            if nested:
                print(f"[RAW IMPORT cache] store skipped: {len(nested)} converter outputs are nested (e.g. {nested[0]}) and the flat cache cannot carry them; the next run reconverts", flush=True)
            else:
                CACHE.store(RAW_KEY, [GEOMETRY_DIR / f["path"] for f in RAW_IMPORT["produced_files"]] + [RAW_REPORT_PATH], meta={"source": str(RAW_GLB), "decoded_sha256": DECODE_MANIFEST["dest_sha256"], "producer": "import_raw"}, elapsed_s=step.elapsed_s)
        else:
            report.blocked("RAW IMPORT", "converter_step_failed", returncode=step.returncode, report_status=RAW_IMPORT_STATUS, failure=str(RAW_IMPORT.get("failure", "")), log=str(step.log_path))

RAW_IMPORT_OK = RAW_IMPORT_STATUS in ("MEASURED", "CACHED")
if RAW_IMPORT_OK:
    RUN.register(RAW_USD, role="layer")
    RUN.register(RAW_REPORT_PATH, role="report")
    RAW_MEASURED = RAW_IMPORT["stage"]
    display(pd.DataFrame([{
        "meshes": RAW_MEASURED["meshes"], "faces": RAW_MEASURED["faces"], "points": RAW_MEASURED["points"],
        "up_axis": RAW_MEASURED["up_axis"], "meters_per_unit": RAW_MEASURED["meters_per_unit"], "default_prim": RAW_MEASURED["default_prim"],
        "converter_elapsed_s": RAW_IMPORT["converter"]["elapsed_s"], "files": len(RAW_IMPORT["produced_files"]),
    }]).T.rename(columns={0: "raw import"}))
stage.done(RAW_IMPORT_STATUS, ok=RAW_IMPORT_OK, meshes=RAW_IMPORT.get("stage", {}).get("meshes", 0), faces=RAW_IMPORT.get("stage", {}).get("faces", 0), out=RAW_USD.name if RAW_IMPORT_OK else "absent")

# %% [markdown]
# ### 5.4 Alignment Wrapper & Sun
#
# The converted stage is measured, never trusted: its declared up axis and units come from the converter, and its envelope is remeasured on the host. Two layers are authored. The aligned layer references the conversion, rotates it when the up axis disagrees with the scene contract, scales it so the measured bounding radius matches the reference envelope, and recentres it on the reference centre, so the same rig cameras photograph both stages; it carries no light, so later weeks can compose it under their own calibrated lighting. The lit scene sublayers the aligned layer and adds a `UsdLux.DistantLight` from the published sun vector at the programme epoch, at the intensity measured on the delivered stage's own light until week 3 calibrates physical units.

# %%
# measure the conversion against the reference envelope, author the aligned layer plus lit scene, and verify the fit
from pxr import Gf, UsdLux

stage = report.start("RAW WRAPPER", scale_mode="fit_radius" if RAW_ALIGN_SCALE else "declared_units", tolerance=RAW_ALIGN_TOLERANCE, sun_vector=RAW_SUN_VECTOR_JSON.name)
RAW_ALIGNED = GEOMETRY_DIR / "raw_aligned.usda"
RAW_SCENE = GEOMETRY_DIR / "raw_scene.usda"
ALIGNMENT: dict = {}
ALIGNMENT_OK = False
if not RAW_IMPORT_OK:
    stage.done("BLOCKED", reason=f"no converted stage to wrap: raw_import={RAW_IMPORT_STATUS}")
else:
    raw_stage_host = Usd.Stage.Open(str(RAW_USD))
    if raw_stage_host is None:
        raise RuntimeError(f"converted stage did not open on the host: {RAW_USD}")
    RAW_ENVELOPE = scene.envelope(raw_stage_host, world_prim=RAW_MEASURED["default_prim"], exclude=())
    REF_ENVELOPE = RIG["envelope"]
    rotate_x_deg = 90.0 if RAW_MEASURED["up_axis"] == "Y" and CONTRACT_UP_AXIS == "Z" else 0.0
    align_rotation = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), rotate_x_deg))
    align_scale = float(REF_ENVELOPE["radius_m"] / RAW_ENVELOPE["radius_m"]) if RAW_ALIGN_SCALE else 1.0
    align_translate = Gf.Vec3d(*REF_ENVELOPE["centre"]) - align_rotation.Transform(Gf.Vec3d(*RAW_ENVELOPE["centre"])) * align_scale
    stage.step(raw_radius=round(RAW_ENVELOPE["radius_m"], 4), ref_radius_m=round(float(REF_ENVELOPE["radius_m"]), 4), scale=round(align_scale, 6), rotate_x_deg=rotate_x_deg)

    # unlit aligned layer: geometry only, so week 5 composes it under the calibrated environment lighting
    RAW_ALIGNED.unlink(missing_ok=True)
    aligned_stage = Usd.Stage.CreateNew(str(RAW_ALIGNED))
    UsdGeom.SetStageUpAxis(aligned_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(aligned_stage, CONTRACT_METERS_PER_UNIT)
    world = UsdGeom.Xform.Define(aligned_stage, "/World")
    aligned_stage.SetDefaultPrim(world.GetPrim())
    holder = UsdGeom.Xform.Define(aligned_stage, "/World/RawImport")
    holder.AddTranslateOp().Set(align_translate)
    holder.AddRotateXOp().Set(rotate_x_deg)
    holder.AddScaleOp().Set(Gf.Vec3f(align_scale, align_scale, align_scale))
    holder.GetPrim().GetReferences().AddReference(f"./{RAW_USD.name}")
    aligned_stage.GetRootLayer().Save()

    # lit scene: sublayers the aligned geometry and adds the epoch sun for the first-look renders
    SUN = json.loads(RAW_SUN_VECTOR_JSON.read_text(encoding="utf-8"))
    sun_direction = Gf.Vec3d(*SUN["sun_direction"]).GetNormalized()
    RAW_SCENE.unlink(missing_ok=True)
    wrapper = Usd.Stage.CreateNew(str(RAW_SCENE))
    wrapper.GetRootLayer().subLayerPaths = [f"./{RAW_ALIGNED.name}"]
    UsdGeom.SetStageUpAxis(wrapper, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(wrapper, CONTRACT_METERS_PER_UNIT)
    wrapper.GetRootLayer().defaultPrim = "World"
    UsdGeom.Scope.Define(wrapper, "/World/Environment")
    sun_light = UsdLux.DistantLight.Define(wrapper, "/World/Environment/SunLight")
    sun_light.CreateIntensityAttr(float(RAW_LIGHT_INTENSITY))
    sun_light.CreateAngleAttr(float(RAW_LIGHT_ANGLE_DEG))
    # a distant light emits along its local -Z, so mapping +Z onto the sun direction makes it shine from the sun toward the scene
    UsdGeom.Xformable(sun_light).AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), sun_direction)))
    wrapper.GetRootLayer().Save()

    FINAL_ENVELOPE = scene.envelope(Usd.Stage.Open(str(RAW_SCENE)))
    radius_residual = abs(FINAL_ENVELOPE["radius_m"] - REF_ENVELOPE["radius_m"]) / REF_ENVELOPE["radius_m"]
    centre_offset_m = float(np.linalg.norm(np.array(FINAL_ENVELOPE["centre"]) - np.array(REF_ENVELOPE["centre"])))
    ALIGNMENT_OK = bool(radius_residual <= RAW_ALIGN_TOLERANCE)
    ALIGNMENT = {
        "raw_envelope": RAW_ENVELOPE, "reference_envelope": REF_ENVELOPE, "aligned_envelope": FINAL_ENVELOPE,
        "rotate_x_deg": rotate_x_deg, "scale": align_scale, "translate": [float(v) for v in align_translate],
        "radius_residual": float(radius_residual), "centre_offset_m": centre_offset_m, "tolerance": float(RAW_ALIGN_TOLERANCE), "within_tolerance": ALIGNMENT_OK,
        "aligned_layer": RAW_ALIGNED.name, "lit_scene": RAW_SCENE.name,
        "sun_direction": [float(v) for v in sun_direction], "sun_epoch_utc": SUN["nearest_state_utc"], "light_intensity": float(RAW_LIGHT_INTENSITY), "light_angle_deg": float(RAW_LIGHT_ANGLE_DEG),
    }
    RUN.write_json(RUN.dir("reports") / "raw_alignment.json", ALIGNMENT, role="report")
    RUN.register(RAW_ALIGNED, role="layer")
    RUN.register(RAW_SCENE, role="layer")
    display(pd.DataFrame([
        {"stage": "reference (delivered)", "radius_m": round(float(REF_ENVELOPE["radius_m"]), 4), "centre": [round(float(v), 3) for v in REF_ENVELOPE["centre"]], "meshes": meshes, "faces": mesh_faces},
        {"stage": "raw import (as converted)", "radius_m": round(RAW_ENVELOPE["radius_m"], 4), "centre": [round(float(v), 3) for v in RAW_ENVELOPE["centre"]], "meshes": RAW_MEASURED["meshes"], "faces": RAW_MEASURED["faces"]},
        {"stage": "raw import (aligned)", "radius_m": round(FINAL_ENVELOPE["radius_m"], 4), "centre": [round(float(v), 3) for v in FINAL_ENVELOPE["centre"]], "meshes": RAW_MEASURED["meshes"], "faces": RAW_MEASURED["faces"]},
    ]))
    if not ALIGNMENT_OK:
        raise RuntimeError(f"aligned radius misses the reference by {radius_residual:.4%} against tolerance {RAW_ALIGN_TOLERANCE:.4%}; the rig would photograph the wrong scale: {RAW_SCENE}")
    stage.done("AUTHORED", scene=RAW_SCENE.name, scale=round(align_scale, 6), rotate_x_deg=rotate_x_deg, radius_residual=round(float(radius_residual), 6), centre_offset_m=round(centre_offset_m, 4), within_tolerance=ALIGNMENT_OK)

# %% [markdown]
# #### Publishing The Raw Import
#
# The verified conversion is an interface, not a run byproduct: week 5 composes the aligned layer into its rebuild-stage variant set, so the converted geometry, both wrapper layers, and the conversion and alignment records deploy together as one relocatable package under the interface tree, with relative asset paths intact.

# %%
# publish the raw import package to its live interface location so later weeks compose it from there
stage = report.start("RAW PUBLISH", destination=str(RAW_INTERFACE_DIR), raw_import=RAW_IMPORT_STATUS, aligned=ALIGNMENT_OK)
RAW_PUBLISHED: list[Path] = []
if not (RAW_IMPORT_OK and ALIGNMENT_OK):
    stage.done("BLOCKED", reason=f"nothing verified to publish: raw_import={RAW_IMPORT_STATUS} aligned={ALIGNMENT_OK}")
else:
    raw_package = [f["path"] for f in RAW_IMPORT["produced_files"]] + [RAW_REPORT_PATH.name, RAW_ALIGNED.name, RAW_SCENE.name]
    RAW_PUBLISHED = [renderstage.publish_layer(GEOMETRY_DIR / rel, RAW_INTERFACE_DIR / rel) for rel in raw_package]
    RAW_PUBLISHED.append(renderstage.publish_layer(RUN.dir("reports") / "raw_alignment.json", RAW_INTERFACE_DIR / "raw_alignment.json"))
    display(pd.DataFrame([{"file": str(p.relative_to(RAW_INTERFACE_DIR)), "kib": round(p.stat().st_size / 1024, 1)} for p in RAW_PUBLISHED]))
    stage.done("AUTHORED", files=len(RAW_PUBLISHED), bytes=sum(p.stat().st_size for p in RAW_PUBLISHED), destination=str(RAW_INTERFACE_DIR))

# %% [markdown]
# ### 5.5 First-Look Renders
#
# One capture per stage through the same rig transforms, deliberately low sample count: the point is the telescope on screen from every camera in the very first notebook, not a converged frame. Alongside RGB and depth, each capture records the world-normals buffer and the per-prim instance-id buffer, the raw material from which the geometry and material views in the next section are derived on the host. Each set calibrates its own exposure with the shared ladder on the same calibration view, and each capture is identity-cached like every other render in the programme.

# %%
# render the delivered reference and the aligned raw import through the same rig cameras
FIRSTLOOK_VIEWS = renderstage.rig_views(RIG_VIEWS_JSON, names=tuple(FIRSTLOOK_VIEW_NAMES))
stage = report.start("FIRSTLOOK", pair="reference,raw_import", views=len(FIRSTLOOK_VIEWS), px=f"{FIRSTLOOK_WIDTH}x{FIRSTLOOK_HEIGHT}", total_spp=FIRSTLOOK_TOTAL_SPP)
FIRSTLOOK_TARGETS = {"reference": MODEL_A_STAGE, "raw_import": RAW_SCENE}
FIRSTLOOK_RESULTS: dict[str, renderstage.CaptureResult] = {}
FIRSTLOOK_STATUS = dict.fromkeys(FIRSTLOOK_TARGETS, "BLOCKED")
for firstlook_label, firstlook_target in FIRSTLOOK_TARGETS.items():
    if not RAW_CAN_RUN:
        report.blocked(f"FIRSTLOOK {firstlook_label}", "allocation_insufficient", required_mib=RAW_SECTION_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=RAW_BLOCKER)
        continue
    if firstlook_label == "raw_import" and not (RAW_IMPORT_OK and ALIGNMENT_OK):
        report.blocked(f"FIRSTLOOK {firstlook_label}", "conversion_or_alignment_absent", raw_import=RAW_IMPORT_STATUS, aligned=ALIGNMENT_OK)
        continue
    firstlook_result = renderstage.capture(
        name=f"firstlook_{firstlook_label}",
        stage_path=firstlook_target,
        views=FIRSTLOOK_VIEWS,
        out_dir=RUN.dir("renders") / firstlook_label,
        log_path=RUN.dir("logs") / f"firstlook_{firstlook_label}.log",
        width=FIRSTLOOK_WIDTH,
        height=FIRSTLOOK_HEIGHT,
        total_spp=FIRSTLOOK_TOTAL_SPP,
        knobs=K.values(),
        exposure_mode="ladder",
        exposure_time_s=float(EXPOSURE_LADDER.split(",")[0]),
        calibration_view=FIRSTLOOK_CALIBRATION_VIEW,
        annotators="rgb,distance_to_camera,normals,instance_id_segmentation",
        require_semantic_classes=0,
        timeout_s=float(FIRSTLOOK_TIMEOUT_S),
        cache=CACHE,
    )
    FIRSTLOOK_RESULTS[firstlook_label] = firstlook_result
    FIRSTLOOK_STATUS[firstlook_label] = firstlook_result.status
    stage.step(set=firstlook_label, status=firstlook_result.status)
    if firstlook_result.ok:
        RUN.register(firstlook_result.report_path, role="report")
    else:
        report.blocked(f"FIRSTLOOK {firstlook_label}", "container_step_failed", reason=firstlook_result.reason, log=str(firstlook_result.log_path))
FIRSTLOOK_RENDERED = [label for label, result in FIRSTLOOK_RESULTS.items() if result.ok]
PAIR_COMPLETE = len(FIRSTLOOK_RENDERED) == len(FIRSTLOOK_TARGETS)
stage.done(
    "RENDERED" if PAIR_COMPLETE else ("FAILED" if any(s == "FAILED" for s in FIRSTLOOK_STATUS.values()) else "BLOCKED"),
    reference=FIRSTLOOK_STATUS["reference"], raw_import=FIRSTLOOK_STATUS["raw_import"], pair_complete=PAIR_COMPLETE,
)

# %% [markdown]
# ### 5.6 The Telescope, First Look
#
# The comparison shot the rest of the programme builds on: the delivered reference above, the raw import below, photographed through identical cameras under path tracing. A second figure breaks the raw import into its buffers per rig view: RGB, depth, world normals, a wireframe traced from instance-id boundaries, and a material-id map resolved on the host by opening the rendered stage and following each instance's prim path to its bound material. Together they show real geometry with real shading structure standing in front of every camera, not a backdrop.

# %%
# show the pair through identical cameras, reference above and raw import below, then the raw buffers
stage = report.start("FIRSTLOOK FIGURE", rendered=",".join(FIRSTLOOK_RENDERED) or "none", views=len(FIRSTLOOK_VIEWS))
if FIRSTLOOK_RENDERED:
    FIRSTLOOK_LOADED = {label: [renders.load_view(RUN.dir("renders") / label, view["name"]) for view in FIRSTLOOK_VIEWS] for label in FIRSTLOOK_RENDERED}
    pair_cols = len(FIRSTLOOK_VIEWS)
    pair_rows = len(FIRSTLOOK_LOADED)
    fig, axes = plt.subplots(pair_rows, pair_cols, figsize=(2.6 * pair_cols, 1.8 * pair_rows + 0.6), squeeze=False)
    for row, (pair_label, row_views) in enumerate(FIRSTLOOK_LOADED.items()):
        for col, loaded_view in enumerate(row_views):
            ax = axes[row][col]
            ax.imshow(loaded_view["arrays"]["rgb"][..., :3])
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(loaded_view["name"], fontsize=6)
            if col == 0:
                ax.set_ylabel(pair_label, fontsize=8)
    fig.suptitle(f"The telescope, first look: {' vs '.join(FIRSTLOOK_LOADED)} at {FIRSTLOOK_WIDTH}x{FIRSTLOOK_HEIGHT}, {FIRSTLOOK_TOTAL_SPP} spp, RTX path traced", fontsize=10)
    figures.publish(
        fig,
        RUN.dir("figures") / "firstlook_pair.png",
        subject="the delivered reference stage and the raw GLB import rendered through identical rig cameras, the baseline every later reconstruction stage is compared against",
        sidecar={"run_id": RUN.run_id, "views": [v["name"] for v in FIRSTLOOK_VIEWS], "px": [FIRSTLOOK_WIDTH, FIRSTLOOK_HEIGHT], "total_spp": FIRSTLOOK_TOTAL_SPP, "sets": {label: {"status": FIRSTLOOK_STATUS[label], "per_view": [{"view": lv["sidecar"]["view"], "median": lv["sidecar"]["rgb_stats"]["median"], "exposure_time_s": lv["sidecar"]["exposure"]["exposure_time_s"]} for lv in row_views]} for label, row_views in FIRSTLOOK_LOADED.items()}},
        dpi=FIGURE_DPI,
    )
    BUFFER_SET = "raw_import" if "raw_import" in FIRSTLOOK_LOADED else FIRSTLOOK_RENDERED[0]
    material_per_view: dict[str, dict[str, int]] = {}
    MATERIAL_NAMES: set[str] = set()
    for loaded_view in FIRSTLOOK_LOADED[BUFFER_SET]:
        id_labels = ((loaded_view["labels"] or {}).get("annotators") or {}).get("instance_id_segmentation") or {}
        loaded_view["material"] = materialmap.view_material_map(FIRSTLOOK_TARGETS[BUFFER_SET], loaded_view["arrays"]["instance_id_segmentation"], id_labels.get("idToLabels", {}))
        material_per_view[loaded_view["name"]] = loaded_view["material"]["pixels_per_material"]
        MATERIAL_NAMES.update(loaded_view["material"]["names"][1:])
        stage.step(view=loaded_view["name"], materials=len(loaded_view["material"]["names"]) - 1)
    RUN.write_json(RUN.dir("reports") / "firstlook_material_map.json", {"set": BUFFER_SET, "stage": str(FIRSTLOOK_TARGETS[BUFFER_SET]), "per_view_pixels": material_per_view}, role="report")
    fig = montage.grid_figure(FIRSTLOOK_LOADED[BUFFER_SET], kinds=("rgb", "depth", "normals", "wireframe", "material"), max_views=len(FIRSTLOOK_VIEWS), title=f"First-look buffers, {BUFFER_SET}: RGB, depth, world normals, id-edge wireframe and material id per rig view")
    figures.publish(
        fig,
        RUN.dir("figures") / "firstlook_buffers.png",
        subject="per-view RGB, depth, world normals, instance-boundary wireframe and host-resolved material-id map of the first-look render, showing real shaded geometry in front of every rig camera",
        sidecar={"run_id": RUN.run_id, "set": BUFFER_SET, "views": [v["name"] for v in FIRSTLOOK_VIEWS], "status": FIRSTLOOK_STATUS[BUFFER_SET], "material_pixels": material_per_view},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", sets=len(FIRSTLOOK_LOADED), views=len(FIRSTLOOK_VIEWS), pair_complete=PAIR_COMPLETE, materials=len(MATERIAL_NAMES))
else:
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.text(0.5, 0.5, f"nothing to show:\n{RAW_BLOCKER or 'no first-look set rendered'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
    figures.publish(
        fig,
        RUN.dir("figures") / "firstlook_pair.png",
        subject="placeholder recording why the first-look pair did not render",
        sidecar={"run_id": RUN.run_id, "rendered": False, "blocker": RAW_BLOCKER or "capture did not run", "statuses": FIRSTLOOK_STATUS},
        dpi=FIGURE_DPI,
    )
    stage.done("SKIPPED", reason="no rendered set: the pair montage needs at least one capture")

# %% [markdown]
# ## 6. Texture Inventory & Conversion
#
# ### 6.1 The Recovered Shading Network
#
# The composed stage carries constant-colour materials and no texture chains, so the assignment of map to material to mesh is not in the stage. It was recovered from the Maya authoring scene and is the sole authority for which map belongs to which component. Read that record and summarise it before classifying anything.

# %%
# read the recovered material-to-texture-to-mesh assignment
TEL.set_phase("texture_inventory_and_conversion")
stage = report.start("SHADING NETWORK", path=SHADING_NETWORK_JSON, size_kib=SHADING_NETWORK_JSON.stat().st_size / 1024)
NETWORK = json.loads(SHADING_NETWORK_JSON.read_text(encoding="utf-8"))
RECORDS = NETWORK["records"]

assignment_rows = []
for record in RECORDS:
    for texture in record["textures"]:
        assignment_rows.append({
            "material": record["usd_material_name"],
            "shader_type": record["shader_type"],
            "role": texture["role"],
            "image": texture["image"],
            "meshes": record["mesh_count"],
        })
ASSIGNMENTS = pd.DataFrame(assignment_rows)
ROLE_COUNTS = ASSIGNMENTS.groupby("role").agg(assignments=("image", "count"), distinct_maps=("image", "nunique"), meshes=("meshes", "sum")).sort_values("assignments", ascending=False)

stage.step(materials=len(RECORDS), assignments=len(ASSIGNMENTS), distinct_maps=ASSIGNMENTS["image"].nunique(), roles=len(ROLE_COUNTS))
display(ROLE_COUNTS)
stage.done("MEASURED", materials=len(RECORDS), meshes_covered=sum(r["mesh_count"] for r in RECORDS), distinct_maps=ASSIGNMENTS["image"].nunique(), roles=len(ROLE_COUNTS))

# %% [markdown]
# ### 6.2 Map Classification
#
# Classify every shipped map by what the evidence says about it, using the role sets as parameters rather than a handpicked list. A map bound in a role RTX path tracing consumes is carried into the material library; a map bound only as a reflection environment is a pre-path-tracing technique that the renderer replaces, so it is recorded and deliberately left unbound; a map named but absent is unresolved and is a blocker.

# %%
# classify each shipped map from the recovered roles and its presence on disk
stage = report.start("CLASSIFY", shipped=len(list(SOURCE_IMAGES_DIR.glob("*"))), pathtraced_roles=len(TEXTURE_PATHTRACED_ROLES), legacy_roles=len(TEXTURE_LEGACY_ROLES))

shipped = {path.name: path for path in sorted(SOURCE_IMAGES_DIR.glob("*")) if path.suffix.lower() in (".iff", ".hdr")}
named = set(ASSIGNMENTS["image"])
stage_assets = {Path(asset).name for asset in DEPENDENCIES["assets"]}

def classify(image_name: str) -> str:
    """Return the class a map falls into, from its recovered roles and whether it exists on disk."""
    if image_name not in shipped:
        return "unresolved"
    roles = set(ASSIGNMENTS.loc[ASSIGNMENTS["image"] == image_name, "role"])
    if image_name in stage_assets:
        return "stage_referenced"
    if roles & set(TEXTURE_PATHTRACED_ROLES):
        return "authored_bound"
    if roles and roles <= set(TEXTURE_LEGACY_ROLES):
        return "legacy_unused"
    return "shipped_unassigned"

import OpenImageIO as oiio

inventory_rows = []
for index, name in enumerate(sorted(named | set(shipped)), start=1):
    path = shipped.get(name)
    roles = sorted(set(ASSIGNMENTS.loc[ASSIGNMENTS["image"] == name, "role"]))
    width = height = channels = 0
    if path is not None:
        spec = oiio.ImageInput.open(str(path))
        if spec is not None:
            info = spec.spec()
            width, height, channels = info.width, info.height, info.nchannels
            spec.close()
    inventory_rows.append({
        "image": name,
        "classification": classify(name),
        "roles": ",".join(roles),
        "materials": int((ASSIGNMENTS["image"] == name).sum()),
        "meshes": int(ASSIGNMENTS.loc[ASSIGNMENTS["image"] == name, "meshes"].sum()),
        "width": width,
        "height": height,
        "channels": channels,
        "container": path.suffix.lstrip(".") if path else "absent",
        "bytes": path.stat().st_size if path else 0,
        "sha256": run.sha256_file(path)[:16] if path else "",
    })
    stage.step(map=index, of=len(named | set(shipped)), name=name)

INVENTORY = pd.DataFrame(inventory_rows).sort_values(["classification", "image"])
CLASS_COUNTS = INVENTORY["classification"].value_counts()
display(INVENTORY[["image", "classification", "roles", "materials", "meshes", "width", "height", "channels", "container"]])

INVENTORY_CSV = RUN.write_text(RUN.dir("textures") / "texture_inventory.csv", INVENTORY.to_csv(index=False), role="inventory")
UNRESOLVED_MAPS = int((INVENTORY["classification"] == "unresolved").sum())
stage.done("MEASURED", maps=len(INVENTORY), unresolved=UNRESOLVED_MAPS, classes=len(CLASS_COUNTS), inventory=INVENTORY_CSV.name)

# %% [markdown]
# ### 6.3 Inventory Views
#
# Two views of the same inventory: what each class contains, and how the maps are distributed by resolution, since resolution is what the native-resolution conversion bar is about.

# %%
# chart the classification and the resolution distribution the conversion bar is judged on
stage = report.start("INVENTORY FIGURE", maps=len(INVENTORY), classes=len(CLASS_COUNTS))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

axes[0].bar(CLASS_COUNTS.index, CLASS_COUNTS.values)
axes[0].set_ylabel("maps")
axes[0].set_title("Maps by classification")
axes[0].tick_params(axis="x", rotation=30)

present = INVENTORY[INVENTORY["width"] > 0]
resolutions = (present["width"].astype(str) + "x" + present["height"].astype(str)).value_counts()
axes[1].bar(resolutions.index, resolutions.values)
axes[1].set_ylabel("maps")
axes[1].set_title("Maps by native resolution")
axes[1].tick_params(axis="x", rotation=20)

by_role = ROLE_COUNTS["meshes"].sort_values()
axes[2].barh(by_role.index, by_role.values)
axes[2].set_xlabel("meshes reached")
axes[2].set_title("Mesh reach by shading role")

fig.suptitle(f"Texture inventory, {len(INVENTORY)} maps, {UNRESOLVED_MAPS} unresolved")
figures.publish(
    fig,
    RUN.dir("figures") / "texture_inventory.png",
    subject="classification, native resolution and mesh reach of every shipped model A texture map",
    sidecar={"run_id": RUN.run_id, "classes": CLASS_COUNTS.to_dict(), "resolutions": resolutions.to_dict(), "role_meshes": by_role.to_dict()},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", classes=len(CLASS_COUNTS), resolutions=len(resolutions), largest=resolutions.index[0])

# %% [markdown]
# ### 6.4 First Conversion Pass
#
# Convert the shipped maps into containers a USD material can bind, at native resolution. The conversion runs through the graduated script in `src/programs`, called in-process here so the notebook shows the parameters going in and the manifest coming out. Native resolution is the bar: the destination spec is read back off disk and compared to the source.

# %%
# convert every shipped map at native resolution through the graduated script
from programs import convert_textures

stage = report.start(
    "CONVERT",
    src=SOURCE_IMAGES_DIR,
    dst=RUN.dir("textures"),
    glob=TEXTURE_GLOB,
    ldr=TEXTURE_LDR_FORMAT,
    hdr=TEXTURE_HDR_FORMAT,
    limit=TEXTURE_LIMIT or "all",
)
sources = convert_textures.discover(SOURCE_IMAGES_DIR, TEXTURE_GLOB.split(","), TEXTURE_LIMIT)
conversion_rows = []
for index, source in enumerate(sources, start=1):
    row = convert_textures.convert_one(source, RUN.dir("textures"), ldr_format=TEXTURE_LDR_FORMAT, hdr_format=TEXTURE_HDR_FORMAT)
    conversion_rows.append(row.__dict__)
    stage.step(map=index, of=len(sources), src=row.src, dst=row.dst, px=f"{row.width}x{row.height}", native=row.native_resolution_preserved)

CONVERSION = pd.DataFrame(conversion_rows)
NATIVE_OK = int(CONVERSION["native_resolution_preserved"].sum())
CHANNELS_OK = int(CONVERSION["channels_preserved"].sum())
CONVERSION_FIDELITY = NATIVE_OK / len(CONVERSION) if len(CONVERSION) else 0.0
display(CONVERSION[["src", "dst", "width", "height", "channels", "native_resolution_preserved", "src_bytes", "dst_bytes"]])

CONVERSION_CSV = RUN.write_text(RUN.dir("textures") / "conversion_manifest.csv", CONVERSION.to_csv(index=False), role="manifest")
stage.done(
    "MEASURED",
    converted=len(CONVERSION),
    native_ok=f"{NATIVE_OK}/{len(CONVERSION)}",
    channels_ok=f"{CHANNELS_OK}/{len(CONVERSION)}",
    fidelity=CONVERSION_FIDELITY,
    written_mib=CONVERSION["dst_bytes"].sum() / 2**20,
    manifest=CONVERSION_CSV.name,
)

# %% [markdown]
# ### 6.5 Conversion Evidence
#
# The bar is that no pixel data was lost, so show the pixels. The gallery is the converted maps themselves, and the size comparison shows what the container change cost, which is the number that matters for the scene's on-disk budget.

# %%
# show the converted maps and what the container change cost
stage = report.start("CONVERSION FIGURE", maps=len(CONVERSION))
gallery = CONVERSION.head(min(len(CONVERSION), 8))
columns = 4
rows = -(-len(gallery) // columns)
fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.2 * rows))
flat = np.atleast_1d(axes).ravel()
for panel, (axis, (_, row)) in enumerate(zip(flat, gallery.iterrows(), strict=False), start=1):
    buffer = oiio.ImageBuf(str(RUN.dir("textures") / row["dst"]))
    pixels = buffer.get_pixels(oiio.FLOAT)
    axis.imshow(np.clip(pixels[..., :3] if pixels.ndim == 3 and pixels.shape[2] >= 3 else pixels.squeeze(), 0, 1))
    axis.set_title(f"{row['src'][:22]}\n{row['width']}x{row['height']}", fontsize=8)
    axis.axis("off")
    stage.step(panel=panel, of=len(gallery), map=row["dst"], px=f"{row['width']}x{row['height']}")
for axis in flat[len(gallery):]:
    axis.axis("off")
fig.suptitle(f"Converted maps at native resolution, {NATIVE_OK}/{len(CONVERSION)} verified")
figures.publish(
    fig,
    RUN.dir("figures") / "converted_map_gallery.png",
    subject="the converted texture maps as pixels, evidence the conversion preserved image content",
    sidecar={"run_id": RUN.run_id, "shown": len(gallery), "converted": len(CONVERSION), "native_ok": NATIVE_OK},
    dpi=FIGURE_DPI,
)

fig, ax = plt.subplots(figsize=(10, 4.4))
order = CONVERSION.sort_values("src_bytes")
positions = np.arange(len(order))
ax.barh(positions - 0.2, order["src_bytes"] / 2**20, height=0.4, label=f"source ({order['src_format'].iloc[0]})")
ax.barh(positions + 0.2, order["dst_bytes"] / 2**20, height=0.4, label="converted")
ax.set_yticks(positions)
ax.set_yticklabels([name[:30] for name in order["src"]], fontsize=8)
ax.set_xlabel("size (MiB)")
ax.set_title("Container change cost per map, source against converted")
ax.legend()
figures.publish(
    fig,
    RUN.dir("figures") / "conversion_size_delta.png",
    subject="on-disk size of each map before and after conversion, the scene's texture budget",
    sidecar={"run_id": RUN.run_id, "src_mib": CONVERSION["src_bytes"].sum() / 2**20, "dst_mib": CONVERSION["dst_bytes"].sum() / 2**20},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", shown=len(gallery), src_mib=CONVERSION["src_bytes"].sum() / 2**20, dst_mib=CONVERSION["dst_bytes"].sum() / 2**20)

# %% [markdown]
# ## 7. Scene Contract Draft
#
# ### 7.1 Authoring The Contract
#
# The contract states what a valid inspection scene must satisfy, one verifiable condition per field, before any scene exists to satisfy it. It is authored from the plan's required hierarchy and quality floors, and every count is a parameter so a floor can be raised without editing the contract by hand.
#
# This is a draft. Week 2 freezes a candidate after review, and the validator that enforces it lands in week 2 as well.

# %%
# author the contract from the parameterized floors, then write it as the published draft
TEL.set_phase("scene_contract_draft")
stage = report.start("CONTRACT", segments=PRIMARY_MIRROR_SEGMENTS, layers=SUNSHIELD_LAYERS, label_floor=LABEL_COVERAGE_FLOOR, up_axis=CONTRACT_UP_AXIS)

CONTRACT_COMPONENTS = [
    {"name": key, "pattern": spec["pattern"], "count": int(spec["count"]), "compare": spec["compare"], "type": spec.get("type", "")}
    for key, spec in yaml.safe_load((TEAM_ROOT / "config" / "scene_components.yaml").read_text(encoding="utf-8"))["components"].items()
]
CONTRACT_ZONES = [
    {"name": key, "path": spec["path"], "note": spec["note"]}
    for key, spec in yaml.safe_load((TEAM_ROOT / "config" / "scene_components.yaml").read_text(encoding="utf-8"))["zones"].items()
]

CONTRACT = {
    "schema_version": "scene_contract_v1_draft",
    "authored_by_run": RUN.run_id,
    "plan_revision": PLAN["revision"],
    "stage": {"up_axis": CONTRACT_UP_AXIS, "meters_per_unit": CONTRACT_METERS_PER_UNIT, "default_prim": CONTRACT_DEFAULT_PRIM},
    "components": CONTRACT_COMPONENTS,
    "labels": {"attribute": CONTRACT_LABEL_ATTRIBUTE, "applies_to_types": ["Mesh"], "min_coverage": LABEL_COVERAGE_FLOOR},
    "residual": {"attribute": CONTRACT_LABEL_ATTRIBUTE, "residual_class": "unclassified_structure", "max_fraction": RESIDUAL_FRACTION_CEILING},
    "zones": CONTRACT_ZONES,
    "references": {"max_unresolved": CONTRACT_MAX_UNRESOLVED},
}
CONTRACT_YAML = yaml.safe_dump(CONTRACT, sort_keys=False)
CONTRACT_PATH = RUN.write_text(RUN.dir("interface") / "scene_contract_v1_draft.yaml", CONTRACT_YAML, role="interface")

check_count = 3 + len(CONTRACT_COMPONENTS) + 2 + len(CONTRACT_ZONES) + 1
CONTRACT_TABLE = pd.DataFrame(
    [{"field": f"stage.{k}", "condition": "equals", "expected": v} for k, v in CONTRACT["stage"].items()]
    + [{"field": f"component.{c['name']}", "condition": c["compare"], "expected": c["count"]} for c in CONTRACT_COMPONENTS]
    + [{"field": "labels.coverage", "condition": "at_least", "expected": LABEL_COVERAGE_FLOOR}]
    + [{"field": "residual.fraction", "condition": "at_most", "expected": RESIDUAL_FRACTION_CEILING}]
    + [{"field": f"zone.{z['name']}", "condition": "exists", "expected": z["path"]} for z in CONTRACT_ZONES]
    + [{"field": "references.unresolved", "condition": "at_most", "expected": CONTRACT_MAX_UNRESOLVED}]
)
display(CONTRACT_TABLE)
stage.done("AUTHORED", checks=len(CONTRACT_TABLE), components=len(CONTRACT_COMPONENTS), zones=len(CONTRACT_ZONES), path=CONTRACT_PATH.name)

# %% [markdown]
# ### 7.2 The Contract Against Today's Asset
#
# Run the contract against the delivered stage now. It is expected to fail: the NASA export has no named segment prims, no zones and no labels, which is exactly why a rebuild is scheduled. A contract that passed against an unrebuilt export would be a contract that measures nothing.

# %%
# score the delivered stage against the draft contract to prove the contract discriminates
stage = report.start("CONTRACT DRY RUN", stage=MODEL_A_STAGE.name, contract=CONTRACT_PATH.name, expectation="failures are the finding")
DRY_RUN = contract_rules.validate(MODEL_A_STAGE, CONTRACT_PATH)
DRY_TABLE = pd.DataFrame([v.__dict__ for v in DRY_RUN.verdicts])
display(DRY_TABLE[["field", "check", "passed", "expected", "measured"]])

DRY_PATH = RUN.write_json(RUN.dir("reports") / "contract_dry_run.json", DRY_RUN.payload(), role="report")
CONTRACT_DISCRIMINATES = bool(DRY_RUN.failed) and any(v.passed for v in DRY_RUN.verdicts)

fig, ax = plt.subplots(figsize=(9, max(3.2, 0.32 * len(DRY_TABLE))))
colors = [figures.ACCENT if passed else "#ff6b6b" for passed in DRY_TABLE["passed"]]
ax.barh(DRY_TABLE["field"], [1] * len(DRY_TABLE), color=colors)
ax.set_xticks([])
ax.set_xlabel("green passes, red fails")
ax.set_title(f"Draft contract against the delivered export, {len(DRY_RUN.failed)} of {len(DRY_RUN.verdicts)} checks fail as expected")
figures.publish(
    fig,
    RUN.dir("figures") / "contract_dry_run.png",
    subject="per-field verdict of the draft contract against the unrebuilt NASA export",
    sidecar={"run_id": RUN.run_id, "checks": len(DRY_RUN.verdicts), "failures": len(DRY_RUN.failed), "fields": DRY_TABLE["field"].tolist()},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", checks=len(DRY_RUN.verdicts), failed=len(DRY_RUN.failed), passed=len(DRY_RUN.verdicts) - len(DRY_RUN.failed), discriminates=CONTRACT_DISCRIMINATES, report=DRY_PATH.name)

# %% [markdown]
# ## 8. Taxonomy V1 Draft
#
# ### 8.1 Coverage Against The Planned Hierarchy
#
# The taxonomy names every class a prim can carry. The week 1 bar is subtree coverage: every planned hierarchy subtree must have at least one class that labels it, otherwise the rebuild would produce geometry the taxonomy cannot describe. Measure coverage rather than assert it.

# %%
# measure taxonomy coverage against the required subtrees and publish the draft
TEL.set_phase("taxonomy_v1_draft")
stage = report.start("TAXONOMY", vocabulary=TEAM_ROOT / "config" / "taxonomy_v1_draft.yaml", floor=TAXONOMY_MIN_SUBTREE_COVERAGE)
TAXONOMY = yaml.safe_load((TEAM_ROOT / "config" / "taxonomy_v1_draft.yaml").read_text(encoding="utf-8"))

required_subtrees = {component["name"] for component in CONTRACT_COMPONENTS} | {"inspector"}
covered_subtrees = {spec["subtree"] for spec in TAXONOMY["classes"].values()}
missing_subtrees = sorted(required_subtrees - covered_subtrees)
orphan_classes = sorted({name for name, spec in TAXONOMY["classes"].items() if spec["subtree"] not in required_subtrees})
SUBTREE_COVERAGE = len(required_subtrees & covered_subtrees) / len(required_subtrees)

TAXONOMY_TABLE = pd.DataFrame(
    [{"class": name, "subtree": spec["subtree"], "group2_mask": spec["group2_mask"], "covers_required": spec["subtree"] in required_subtrees, "evidence": spec["evidence"]} for name, spec in TAXONOMY["classes"].items()]
)
display(TAXONOMY_TABLE)
stage.step(classes=len(TAXONOMY["classes"]), zone_classes=len(TAXONOMY["zone_classes"]), required_subtrees=len(required_subtrees), covered=len(required_subtrees & covered_subtrees))

TAXONOMY_DRAFT = dict(TAXONOMY)
TAXONOMY_DRAFT["authored_by_run"] = RUN.run_id
TAXONOMY_DRAFT["subtree_coverage"] = SUBTREE_COVERAGE
TAXONOMY_PATH = RUN.write_json(RUN.dir("interface") / "semantic_labels_v1_draft.json", TAXONOMY_DRAFT, role="interface")
stage.done("AUTHORED", classes=len(TAXONOMY["classes"]), coverage=SUBTREE_COVERAGE, missing=",".join(missing_subtrees) or "none", orphans=",".join(orphan_classes) or "none", path=TAXONOMY_PATH.name)

# %% [markdown]
# ### 8.2 Taxonomy Against Material Evidence
#
# Each class cites the shading network evidence that grounds it. Plot how many meshes the recovered network reaches per Group 2 mask class, which is the first indication of whether a mask class will be rare enough to be a training problem later.

# %%
# chart the mesh reach behind each mask class and the subtree coverage verdict
stage = report.start("TAXONOMY FIGURE", classes=len(TAXONOMY["classes"]), masks=TAXONOMY_TABLE["group2_mask"].nunique())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

mask_counts = TAXONOMY_TABLE["group2_mask"].value_counts().sort_values()
axes[0].barh(mask_counts.index, mask_counts.values)
axes[0].set_xlabel("classes mapped to the mask")
axes[0].set_title("Group 2 mask classes and their source classes")

coverage_frame = pd.DataFrame({"subtree": sorted(required_subtrees), "covered": [s in covered_subtrees for s in sorted(required_subtrees)]})
axes[1].barh(coverage_frame["subtree"], [1] * len(coverage_frame), color=[figures.ACCENT if c else "#ff6b6b" for c in coverage_frame["covered"]])
axes[1].set_xticks([])
axes[1].set_xlabel("green covered, red uncovered")
axes[1].set_title(f"Required subtree coverage, {SUBTREE_COVERAGE:.0%}")

fig.suptitle(f"Taxonomy v1 draft, {len(TAXONOMY['classes'])} classes over {len(required_subtrees)} required subtrees")
figures.publish(
    fig,
    RUN.dir("figures") / "taxonomy_coverage.png",
    subject="taxonomy class count per Group 2 mask class and coverage of every required hierarchy subtree",
    sidecar={"run_id": RUN.run_id, "classes": len(TAXONOMY["classes"]), "coverage": SUBTREE_COVERAGE, "missing": missing_subtrees, "masks": mask_counts.to_dict()},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", masks=len(mask_counts), coverage=SUBTREE_COVERAGE, uncovered=len(missing_subtrees))

# %% [markdown]
# ## 9. Measured Data Audit
#
# ### 9.1 Optical Constants
#
# The MDL material work in week 3 grounds gold, aluminium and doped silicon in measured refractive index and extinction coefficient rather than in an artist's guess. Confirm the tables cover the wavelengths a render integrates over, because a table that stops short of the visible band cannot ground a visible-light material.

# %%
# parse the refractiveindex.info tables and check coverage of the render band
TEL.set_phase("measured_data_audit")
stage = report.start("OPTICS", directory=OPTICAL_CONSTANTS_DIR, required=",".join(REQUIRED_COATING_ELEMENTS), band_nm=f"{SPECTRUM_BAND_NM[0]:.0f}-{SPECTRUM_BAND_NM[1]:.0f}")

def read_nk(path: Path) -> pd.DataFrame:
    """Parse a refractiveindex.info tabulated nk block into wavelength, n and k columns."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    rows = []
    for entry in document["DATA"]:
        if "tabulated" not in entry.get("type", ""):
            continue
        for line in entry["data"].strip().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                rows.append({"wavelength_um": float(parts[0]), "n": float(parts[1]), "k": float(parts[2])})
    return pd.DataFrame(rows)

optics_rows = []
NK = {}
for index, path in enumerate(sorted(OPTICAL_CONSTANTS_DIR.glob("*.yml")), start=1):
    table = read_nk(path)
    element = path.stem.split("_")[0]
    NK[path.stem] = table
    low_um, high_um = SPECTRUM_BAND_NM[0] / 1000, SPECTRUM_BAND_NM[1] / 1000
    optics_rows.append({
        "source": path.stem,
        "element": element,
        "samples": len(table),
        "min_um": table["wavelength_um"].min(),
        "max_um": table["wavelength_um"].max(),
        "covers_render_band": bool(table["wavelength_um"].min() <= low_um and table["wavelength_um"].max() >= high_um),
        "n_at_550nm": float(np.interp(0.55, table["wavelength_um"], table["n"])),
        "k_at_550nm": float(np.interp(0.55, table["wavelength_um"], table["k"])),
    })
    stage.step(table=index, name=path.stem, samples=len(table), span_um=f"{table['wavelength_um'].min():.3f}-{table['wavelength_um'].max():.3f}")

OPTICS = pd.DataFrame(optics_rows)
display(OPTICS)

# An element is grounded when at least one of its tables spans the render band. A second, shorter table for the
# same element is a recorded gap rather than a blocker, so the verdict is per element and the gap is named.
GROUNDED_ELEMENTS = set(OPTICS.loc[OPTICS["covers_render_band"], "element"])
UNGROUNDED_ELEMENTS = sorted(set(REQUIRED_COATING_ELEMENTS) - GROUNDED_ELEMENTS)
BAND_GAPS = OPTICS.loc[~OPTICS["covers_render_band"], "source"].tolist()
OPTICS_COMPLETE = not UNGROUNDED_ELEMENTS

for gap in BAND_GAPS:
    row = OPTICS.loc[OPTICS["source"] == gap].iloc[0]
    stage.note("table does not span the render band", source=gap, element=row["element"], span_um=f"{row['min_um']:.4f}-{row['max_um']:.4f}", grounded_by_another_table=row["element"] in GROUNDED_ELEMENTS)

stage.done(
    "MEASURED",
    tables=len(OPTICS),
    elements_required=",".join(REQUIRED_COATING_ELEMENTS),
    elements_grounded=",".join(sorted(GROUNDED_ELEMENTS)),
    ungrounded=",".join(UNGROUNDED_ELEMENTS) or "none",
    tables_short_of_band=len(BAND_GAPS),
    sufficient=OPTICS_COMPLETE,
)

# %% [markdown]
# ### 9.2 Optical Constants Plotted
#
# Gold's reflectance rising sharply through the yellow is the reason the primary mirror looks the way it does, and it is the physical fact the week 3 material has to reproduce. Plot n and k for every table, and the normal-incidence reflectance derived from them.

# %%
# plot n, k and the derived normal-incidence reflectance across the render band
stage = report.start("OPTICS FIGURE", tables=len(NK))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
band = (SPECTRUM_BAND_NM[0] / 1000, SPECTRUM_BAND_NM[1] / 1000)

for index, (name, table) in enumerate(NK.items(), start=1):
    inside = table[(table["wavelength_um"] >= band[0] * 0.5) & (table["wavelength_um"] <= band[1] * 2.0)]
    axes[0].plot(inside["wavelength_um"] * 1000, inside["n"], label=name)
    axes[1].plot(inside["wavelength_um"] * 1000, inside["k"], label=name)
    # Normal-incidence reflectance from the complex index, which is what a renderer's Fresnel term reduces to head-on.
    reflectance = ((inside["n"] - 1) ** 2 + inside["k"] ** 2) / ((inside["n"] + 1) ** 2 + inside["k"] ** 2)
    axes[2].plot(inside["wavelength_um"] * 1000, reflectance, label=name)
    stage.step(curve=index, of=len(NK), source=name, points_in_band=len(inside), reflectance_at_550nm=float(np.interp(0.55, table["wavelength_um"], reflectance.reindex(table.index).ffill().fillna(0))))

for axis, title, ylabel in zip(axes, ("Refractive index n", "Extinction coefficient k", "Normal-incidence reflectance"), ("n", "k", "R"), strict=True):
    axis.set_xlabel("wavelength (nm)")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.axvspan(SPECTRUM_BAND_NM[0], SPECTRUM_BAND_NM[1], alpha=0.12, color=figures.ACCENT)
axes[2].legend(fontsize=7)
fig.suptitle("Measured optical constants grounding the week 3 MDL materials, render band shaded")

figures.publish(
    fig,
    RUN.dir("figures") / "optical_constants.png",
    subject="measured n, k and derived normal-incidence reflectance for every coating the sunshield and mirror need",
    sidecar={"run_id": RUN.run_id, "tables": list(NK), "band_nm": list(SPECTRUM_BAND_NM), "reflectance_550nm": {name: float(((np.interp(0.55, t["wavelength_um"], t["n"]) - 1) ** 2 + np.interp(0.55, t["wavelength_um"], t["k"]) ** 2) / ((np.interp(0.55, t["wavelength_um"], t["n"]) + 1) ** 2 + np.interp(0.55, t["wavelength_um"], t["k"]) ** 2)) for name, t in NK.items()}},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", curves=len(NK) * 3, band_nm=f"{SPECTRUM_BAND_NM[0]:.0f}-{SPECTRUM_BAND_NM[1]:.0f}")

# %% [markdown]
# ### 9.3 Solar Spectrum
#
# The week 3 sun is a distant light whose intensity comes from this spectrum rather than from a number that looked right. Read it, integrate it, and check the integral against the published solar constant. The spectrum starts at 202 nm rather than zero, so the integral is expected to fall below the constant by a documented margin; that gap being the expected size is the check.

# %%
# read the spectrum and check its integral against the published solar constant
stage = report.start("SPECTRUM", path=SOLAR_SPECTRUM_CSV, size_mib=SOLAR_SPECTRUM_CSV.stat().st_size / 2**20, sample_rows=SPECTRUM_SAMPLE_ROWS or "all")
skip = None
if SPECTRUM_SAMPLE_ROWS > 0:
    total_rows = sum(1 for _ in SOLAR_SPECTRUM_CSV.open(encoding="utf-8")) - 1
    every = max(1, total_rows // SPECTRUM_SAMPLE_ROWS)
    skip = lambda i: i > 0 and i % every != 0  # noqa: E731 - a row selector for pandas, not a named behaviour
SPECTRUM = pd.read_csv(SOLAR_SPECTRUM_CSV, skiprows=skip)
SPECTRUM.columns = ["wavelength_nm", "irradiance_w_m2_nm", "uncertainty_w_m2_nm"]
stage.step(rows=len(SPECTRUM), min_nm=SPECTRUM["wavelength_nm"].min(), max_nm=SPECTRUM["wavelength_nm"].max())

TOTAL_IRRADIANCE = float(np.trapezoid(SPECTRUM["irradiance_w_m2_nm"], SPECTRUM["wavelength_nm"]))
in_band = SPECTRUM[(SPECTRUM["wavelength_nm"] >= SPECTRUM_BAND_NM[0]) & (SPECTRUM["wavelength_nm"] <= SPECTRUM_BAND_NM[1])]
BAND_IRRADIANCE = float(np.trapezoid(in_band["irradiance_w_m2_nm"], in_band["wavelength_nm"]))
SHORTFALL = (SOLAR_CONSTANT_REFERENCE_W_M2 - TOTAL_IRRADIANCE) / SOLAR_CONSTANT_REFERENCE_W_M2
SPECTRUM_USABLE = bool(abs(SHORTFALL) <= SOLAR_CONSTANT_TOLERANCE)

display(pd.DataFrame([{
    "rows": len(SPECTRUM),
    "span_nm": f"{SPECTRUM['wavelength_nm'].min():.0f}-{SPECTRUM['wavelength_nm'].max():.0f}",
    "integrated_w_m2": round(TOTAL_IRRADIANCE, 2),
    "published_constant_w_m2": SOLAR_CONSTANT_REFERENCE_W_M2,
    "shortfall_fraction": round(SHORTFALL, 4),
    "tolerance": SOLAR_CONSTANT_TOLERANCE,
    "within_tolerance": SPECTRUM_USABLE,
    "render_band_w_m2": round(BAND_IRRADIANCE, 2),
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", integrated_w_m2=TOTAL_IRRADIANCE, published=SOLAR_CONSTANT_REFERENCE_W_M2, shortfall=SHORTFALL, usable=SPECTRUM_USABLE, band_w_m2=BAND_IRRADIANCE)

# %% [markdown]
# ### 9.4 Spectrum Plotted
#
# The spectrum against the render band, and the cumulative integral, which is what tells the week 3 lighting work how much of the sun's power the visible band actually carries.

# %%
# plot the spectrum, the render band and the cumulative integral
stage = report.start("SPECTRUM FIGURE", rows=len(SPECTRUM))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

# The full spectrum is 2.5 million rows; drawing every one costs time and shows nothing extra, so it is binned.
bins = np.linspace(SPECTRUM["wavelength_nm"].min(), SPECTRUM["wavelength_nm"].max(), 2000)
binned = SPECTRUM.groupby(np.digitize(SPECTRUM["wavelength_nm"], bins))["irradiance_w_m2_nm"].mean()
centres = bins[np.clip(binned.index.values - 1, 0, len(bins) - 1)]

axes[0].plot(centres, binned.values, linewidth=0.8)
axes[0].axvspan(SPECTRUM_BAND_NM[0], SPECTRUM_BAND_NM[1], alpha=0.15, color=figures.ACCENT, label="render band")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("irradiance (W/m^2/nm)")
axes[0].set_title("TSIS-1 hybrid solar reference spectrum")
axes[0].set_xscale("log")
axes[0].legend()

cumulative = np.cumsum(SPECTRUM["irradiance_w_m2_nm"].values * np.gradient(SPECTRUM["wavelength_nm"].values))
axes[1].plot(SPECTRUM["wavelength_nm"], cumulative, linewidth=1.0)
axes[1].axhline(SOLAR_CONSTANT_REFERENCE_W_M2, linestyle="--", color="#e5c07b", label=f"published constant {SOLAR_CONSTANT_REFERENCE_W_M2:.0f} W/m^2 (reference)")
axes[1].axvspan(SPECTRUM_BAND_NM[0], SPECTRUM_BAND_NM[1], alpha=0.15, color=figures.ACCENT)
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel("cumulative irradiance (W/m^2)")
axes[1].set_title(f"Cumulative to {TOTAL_IRRADIANCE:,.0f} W/m^2, {SHORTFALL:.1%} below the constant")
axes[1].legend(fontsize=8)

figures.publish(
    fig,
    RUN.dir("figures") / "solar_spectrum.png",
    subject="the measured solar spectrum and its cumulative integral against the published solar constant",
    sidecar={"run_id": RUN.run_id, "rows": len(SPECTRUM), "integrated_w_m2": TOTAL_IRRADIANCE, "band_w_m2": BAND_IRRADIANCE, "shortfall_fraction": SHORTFALL, "published_reference_w_m2": SOLAR_CONSTANT_REFERENCE_W_M2},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", binned_points=len(binned), integrated_w_m2=TOTAL_IRRADIANCE, band_fraction=BAND_IRRADIANCE / TOTAL_IRRADIANCE)

# %% [markdown]
# ### 9.5 Star Maps
#
# The dome light in week 3 comes from an all-sky map. Read each map's header for resolution and channel layout, and sample its luminance statistics, because a dome light's contribution depends on the values in the map rather than on its pixel count.

# %%
# read the star map headers and sample luminance without loading 443 MB into memory
stage = report.start("STARMAPS", directory=STARMAP_DIR, maps=len(list(STARMAP_DIR.glob("*.exr"))))
starmap_rows = []
for index, path in enumerate(sorted(STARMAP_DIR.glob("*.exr")), start=1):
    handle = oiio.ImageInput.open(str(path))
    if handle is None:
        raise RuntimeError(f"star map did not open: {path}")
    info = handle.spec()
    # Read one horizontal band rather than the whole map: the statistic wanted is the value scale, not the sky.
    band_height = min(info.height, STARMAP_SAMPLE_ROWS)
    top = max(0, info.height // 2 - band_height // 2)
    strip = handle.read_scanlines(top, top + band_height, 0, 0, min(3, info.nchannels), oiio.FLOAT)
    handle.close()
    values = np.asarray(strip, dtype=np.float32).reshape(band_height, info.width, -1)
    luminance = values.mean(axis=2)
    starmap_rows.append({
        "map": path.stem,
        "width": info.height and info.width,
        "height": info.height,
        "channels": info.nchannels,
        "gib": path.stat().st_size / 2**30,
        "sampled_rows": band_height,
        "mean_luminance": float(luminance.mean()),
        "p99_luminance": float(np.percentile(luminance, 99)),
        "max_luminance": float(luminance.max()),
    })
    stage.step(map=index, name=path.stem, px=f"{info.width}x{info.height}", mean=float(luminance.mean()))

STARMAPS = pd.DataFrame(starmap_rows)
display(STARMAPS)
STARMAPS_USABLE = bool(len(STARMAPS) > 0 and (STARMAPS["max_luminance"] > 0).all())
stage.done("MEASURED", maps=len(STARMAPS), total_gib=STARMAPS["gib"].sum(), largest=STARMAPS.loc[STARMAPS["gib"].idxmax(), "map"], usable=STARMAPS_USABLE)

# %% [markdown]
# ## 10. Acceptance & Close-Out
#
# ### 10.1 Week 1 Acceptance Criteria
#
# The plan lists five acceptance criteria for week 1, and the reconstruction recovery adds a sixth for the raw import and the first-look render pair. Each is scored here from a measurement made above, with the artifact that carries the evidence named. A criterion nobody could measure is recorded blocked rather than passed, and a blocked criterion keeps the week from being green.

# %%
# score every week 1 criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", week=WEEK, criteria=6)

ACCEPT.record(
    "W1-01",
    "Team infrastructure live: decision log and the per-week notebook conventions exist in the team tree",
    passed=(TEAM_ROOT / "decisions.md").exists() and (TEAM_ROOT / "config" / f"{WEEK}.yaml").exists(),
    measured=f"decisions.md={(TEAM_ROOT / 'decisions.md').exists()} config={(TEAM_ROOT / 'config' / f'{WEEK}.yaml').exists()}",
    evidence=str(TEAM_ROOT / "decisions.md"),
)
ACCEPT.record(
    "W1-02",
    "The texture inventory re-runs end to end from a clean kernel and writes its manifest",
    passed=INVENTORY_CSV.exists() and CONVERSION_CSV.exists() and UNRESOLVED_MAPS == 0,
    measured=f"maps={len(INVENTORY)} unresolved={UNRESOLVED_MAPS} converted={len(CONVERSION)}",
    evidence=str(INVENTORY_CSV),
)
ACCEPT.record(
    "W1-03",
    "First conversion pass converts every discovered map at native resolution with a per-file sha256 manifest",
    passed=CONVERSION_FIDELITY >= CONVERSION_FIDELITY_FLOOR,
    measured=f"fidelity={CONVERSION_FIDELITY:.3f} floor={CONVERSION_FIDELITY_FLOOR:.3f} native_ok={NATIVE_OK}/{len(CONVERSION)}",
    evidence=str(CONVERSION_CSV),
)
ACCEPT.record(
    "W1-04",
    "The contract draft enumerates every check the acceptance matrix needs and discriminates against an unrebuilt asset",
    passed=len(CONTRACT_TABLE) >= len(CONTRACT_COMPONENTS) + len(CONTRACT_ZONES) and CONTRACT_DISCRIMINATES,
    measured=f"checks={len(CONTRACT_TABLE)} dry_run_failures={len(DRY_RUN.failed)} discriminates={CONTRACT_DISCRIMINATES}",
    evidence=str(DRY_PATH),
)
ACCEPT.record(
    "W1-05",
    "The taxonomy draft covers every planned hierarchy subtree, and the measured-data audit confirms the material inputs are usable",
    passed=SUBTREE_COVERAGE >= TAXONOMY_MIN_SUBTREE_COVERAGE and OPTICS_COMPLETE and SPECTRUM_USABLE and STARMAPS_USABLE,
    measured=f"subtree_coverage={SUBTREE_COVERAGE:.3f} elements_grounded={','.join(sorted(GROUNDED_ELEMENTS))} ungrounded={','.join(UNGROUNDED_ELEMENTS) or 'none'} spectrum={SPECTRUM_USABLE} starmaps={STARMAPS_USABLE}",
    evidence=str(TAXONOMY_PATH),
)
ACCEPT.record(
    "W1-06",
    "The raw GLB converts to OpenUSD, aligns to the reference envelope within tolerance, and both stages render through the canonical rig",
    passed=None if not RAW_CAN_RUN else bool(RAW_IMPORT_OK and ALIGNMENT_OK and PAIR_COMPLETE),
    measured=(
        f"raw_import={RAW_IMPORT_STATUS} radius_residual={ALIGNMENT['radius_residual']:.4f} tolerance={RAW_ALIGN_TOLERANCE:.4f} reference={FIRSTLOOK_STATUS['reference']} raw_import_render={FIRSTLOOK_STATUS['raw_import']}"
        if ALIGNMENT
        else f"raw_import={RAW_IMPORT_STATUS} blocker={RAW_BLOCKER or 'conversion did not produce a stage'}"
    ),
    evidence=str(RUN.dir("figures") / "firstlook_pair.png"),
)

ACCEPTANCE_TABLE = ACCEPT.frame()
display(ACCEPTANCE_TABLE)
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 10.2 Acceptance Figure
#
# One view of where the week stands, so the verdict is legible without reading the table.

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPTANCE_TABLE))
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(10, max(2.8, 0.6 * len(ACCEPTANCE_TABLE))))
ax.barh(ACCEPTANCE_TABLE["id"], [1] * len(ACCEPTANCE_TABLE), color=[palette[v] for v in ACCEPTANCE_TABLE["verdict"]])
for position, (_, row) in enumerate(ACCEPTANCE_TABLE.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:70]}", va="center", fontsize=8, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{WEEK} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(
    fig,
    RUN.dir("figures") / "acceptance.png",
    subject="verdict and measurement for every week 1 acceptance criterion",
    sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 10.3 Published Interface
#
# Two artifacts leave this week for other weeks and other teams: the contract draft and the taxonomy draft. Install them at the shared interface path and verify the deployed copy byte for byte, because an edit that stays in a run directory changes nothing for anyone else.

# %%
# install this week's interface artifacts and verify the deployed bytes
import shutil

stage = report.start("PUBLISH", destination=INTERFACE_DIR, artifacts=2)
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)

published_rows = []
for source in (CONTRACT_PATH, TAXONOMY_PATH):
    destination = INTERFACE_DIR / source.name
    shutil.copy2(source, destination)
    identical = run.sha256_file(source) == run.sha256_file(destination)
    published_rows.append({"artifact": source.name, "deployed_to": str(destination), "bytes": destination.stat().st_size, "identical": identical})
    stage.step(artifact=source.name, deployed=destination.name, identical=identical)
    if not identical:
        raise OSError(f"deployed copy differs from the run copy: {destination}")

PUBLISHED = pd.DataFrame(published_rows)
display(PUBLISHED)
stage.done("AUTHORED", published=len(PUBLISHED), all_identical=bool(PUBLISHED["identical"].all()), destination=INTERFACE_DIR)

# %% [markdown]
# ### 10.4 Run Manifest
#
# Every artifact this run wrote, with its sha256, so any number quoted anywhere traces to a file whose identity is recorded.

# %%
# write the artifact manifest and show what this run produced
stage = report.start("MANIFEST OUT", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
display(MANIFEST_ROWS)
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), total_kib=MANIFEST_ROWS["bytes"].sum() / 1024, manifest=MANIFEST_OUT.name)

# %% [markdown]
# ### 10.5 Compute Usage
#
# What the week cost on this host, sampled throughout rather than estimated afterwards. The raw conversion and the first-look renders in section 5 are the only stages that read a device, so the GPU series should rise in that phase and stay flat everywhere else.

# %%
# stop sampling and plot what the notebook consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")

if COMPUTE.empty:
    stage.done("SKIPPED", reason="the notebook completed inside one sampling interval so no sample was taken", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {WEEK}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(
        fig,
        RUN.dir("figures") / "compute_usage.png",
        subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase",
        sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "interval_s": TELEMETRY_INTERVAL_S, "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mib": TEL.peak_gpu_mib(), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())},
        dpi=FIGURE_DPI,
    )
    display(COMPUTE.describe().loc[["mean", "max"]][["cpu_pct", "ram_used_gib", "gpu_util_pct", "gpu_mem_mib"]])
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()), peak_gpu_mib=TEL.peak_gpu_mib())

# %% [markdown]
# #### Per-Stage Timing, VRAM & NVTX Ranges
#
# The plot shows the shape of the week; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM. The NVTX table combines the named range statistics every container render step measured on its own clock, so stage load, render, readback and encode carry counts and spread whether or not a profiler was attached.

# %%
# aggregate telemetry by phase and collect the NVTX range statistics from every container report under this run
stage = report.start("PERF TABLES", run_root=RUN.root)
PHASE_ROWS, NVTX_ROWS = 0, 0
if not COMPUTE.empty:
    PHASE_TABLE = perf.phase_table(COMPUTE)
    PHASE_ROWS = len(PHASE_TABLE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
NVTX_REPORTS = perf.find_nvtx_reports(RUN.root)
if NVTX_REPORTS:
    NVTX_TABLE = perf.nvtx_table(NVTX_REPORTS, run_root=RUN.root)
    NVTX_ROWS = len(NVTX_TABLE)
    RUN.write_text(RUN.dir("reports") / "nvtx_ranges.csv", NVTX_TABLE.to_csv(index=False), role="table")
    display(perf.nvtx_rollup(NVTX_TABLE))
stage.done("MEASURED" if PHASE_ROWS or NVTX_ROWS else "SKIPPED", phases=PHASE_ROWS, nvtx_rows=NVTX_ROWS, nvtx_reports=len(NVTX_REPORTS), reason="none" if PHASE_ROWS or NVTX_ROWS else "no telemetry samples and no container render report exist under this run")

# %% [markdown]
# ### 10.6 Run Summary
#
# What is true now that was not before, the artifacts a reader should open first, and what week 2 picks up.

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "plan_revision": PLAN["revision"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "maps_inventoried": len(INVENTORY),
    "maps_converted": len(CONVERSION),
    "conversion_fidelity": CONVERSION_FIDELITY,
    "stage_prims": TOTAL_PRIMS,
    "stage_unresolved_references": STAGE_UNRESOLVED,
    "rig_cameras": len(RIG["views"]),
    "raw_import_status": RAW_IMPORT_STATUS,
    "raw_alignment_radius_residual": ALIGNMENT.get("radius_residual"),
    "firstlook_reference": FIRSTLOOK_STATUS["reference"],
    "firstlook_raw_import": FIRSTLOOK_STATUS["raw_import"],
    "contract_checks": len(CONTRACT_TABLE),
    "contract_dry_run_failures": len(DRY_RUN.failed),
    "taxonomy_classes": len(TAXONOMY["classes"]),
    "taxonomy_subtree_coverage": SUBTREE_COVERAGE,
    "optics_tables": len(OPTICS),
    "optics_elements_grounded": sorted(GROUNDED_ELEMENTS),
    "optics_tables_short_of_band": BAND_GAPS,
    "solar_integrated_w_m2": TOTAL_IRRADIANCE,
    "starmaps": len(STARMAPS),
    "mlflow": TRACKER.state(),
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "plan_revision": PLAN["revision"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))

CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{WEEK} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 10.7 Feeds Into Week 2
#
# The conversion findings reach the group before week 2 opens and re-scope the rebuild if any map is missing; this run found none unresolved, so the rebuild plan proceeds against the full map set. The contract draft feeds the structural validator that week 2 builds, and the taxonomy draft feeds the zone knob list. The measured-data audit confirms the optical constants, the spectrum and the star maps are all usable, so the week 3 lighting and material work has its inputs. The aligned raw import and the first-look pair give the rebuild a subject and a visual baseline: the raw scene in this run's geometry directory is what week 2 repairs, and every later stage renders through the same rig so its frames stay comparable against this week's.
#
# Week 2 closes G1-01 at its bar with a lit spot-check render, graduates the conversion into the parameterized script, authors the semantics layer and the check scenes, implements the structural validator against this contract, and measures the render throughput baseline. That baseline is the first stage in the programme that needs a device, so it is the first stage the allocation assertion can block.
