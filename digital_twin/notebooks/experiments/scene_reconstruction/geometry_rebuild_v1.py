# %% [markdown]
# # Geometry Rebuild V1
#
# Scene Reconstruction study, experiment `geometry_rebuild_v1`, adapting the proven weeks 1 to 4 method from `archive/m2_weeks_01_06/` under the study identity scheme.
#
# The stage rebuilds the target from its rawest machine-readable source into an individually posable, component-complete hierarchy, with the delivered NASA reference stage as the comparison target rather than the product. It audits the raw corpus, derives and publishes the canonical camera rig from the measured reference envelope, decodes and converts the raw GLB to OpenUSD, aligns it to the reference envelope and renders the first-look pair through the rig under the upstream sun, extracts the mirror segments geometrically, assembles the remaining component subtrees from the declared specification, composes the rebuilt candidate, measures its extents against the published dimensions, generates the level-of-detail candidate layers, and measures chamfer distance and F-score with NVIDIA Warp across the raw import, the rebuilt candidate and every candidate level.
#
# Every input is read from the read-only raw corpus. Every output lands under this attempt's run directory, is registered in a manifest with its sha256, and the interface products publish with byte verification.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Corpus Audit](#3-corpus-audit)
# - [4. Reference Stage Audit & Camera Rig](#4-reference-stage-audit--camera-rig)
# - [5. Raw Import & First Renders](#5-raw-import--first-renders)
# - [6. Mirror Segments](#6-mirror-segments)
# - [7. Component Subtrees](#7-component-subtrees)
# - [8. Scale & Frames](#8-scale--frames)
# - [9. LOD Candidates](#9-lod-candidates)
# - [10. Geometry Metrics](#10-geometry-metrics)
# - [11. Acceptance & Close-Out](#11-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The kernel is the shared pinned environment so any member reproduces this run. The harness lives in `dtlib`, installed from this tree, and the container programs live in `src/programs` as real files rather than strings inside a cell.

# %%
# stage identity resolved from the installed package, never from a hard-coded team path
import getpass  # cache root ownership
import json  # reports and interface records
import os  # environment knobs and the attempt root
import platform  # runtime identity
import shutil  # snapshot of the subtree overlay before the flight-geometry parts
import sys  # interpreter identity
import time  # wall-clock bookkeeping
from pathlib import Path  # artifact paths

import matplotlib.pyplot as plt  # figures
import numpy as np  # array arithmetic
import pandas as pd  # tables
import yaml  # subtree specification
from IPython.display import display  # notebook tables
from pxr import Gf, Usd, UsdGeom, UsdLux  # structure audit and alignment wrapper

import dtlib  # package root resolution
from dtlib import (
    acceptance,
    allocation,
    cache,
    config,
    container,
    dimensions,
    dracoglb,
    figures,
    geometry_metrics,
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
from programs import camera_rig, contract_rules, demux_subsets, lod_decimate, parametric_parts, scene_compose, segment_extract, subtree_assemble

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "geometry_rebuild_v1"
STUDY = "scene_reconstruction"
UPSTREAM_ENVIRONMENT = "calibrated_environment_v1"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
PROGRAMS = TEAM_ROOT / "src" / "programs"
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), usd=".".join(str(part) for part in Usd.GetVersion()), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Attempt Binding
#
# The run binds to the attempt root `tools/allocate_attempt.py` allocated and verifies the protocol pin, so every artifact below is attributable to one attempt and one protocol revision.

# %%
# bind this run to its allocated attempt and verify the protocol pin
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] not in (EXPERIMENT, "target_build_v1"):
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], experiment=ATTEMPT["experiment"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.3 Allocation
#
# This notebook holds the allocation the scheduler granted it and submits no jobs of its own. The raw conversion and the first-look renders in section 5 run as container job steps inside this same allocation, so the slices reported here are the budget those stages have to fit. The host-side audits need no device; the render and Warp stages check the budget themselves and report BLOCKED rather than guessing when the allocation is absent or too small.

# %%
# read the granted allocation and the live slice size from the site knobs rather than any remembered number
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()
display(pd.DataFrame([{
    "job_id": GRANTED.job_id or "absent",
    "source": GRANTED.source,
    "shards_granted": GRANTED.shards,
    "slice_mib": GRANTED.slice_mib,
    "budget_mib": GRANTED.budget_mib,
    "cpus": GRANTED.cpus,
    "site_shard_count": int(SHARD_ENV.get("GPU_SHARD_COUNT", 0)),
    "site_max_per_job": int(SHARD_ENV.get("GPU_SHARD_MAX_PER_JOB", 0)),
    "helper_says": allocation.budget_from_helper(),
}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", budget_mib=GRANTED.budget_mib, note="section 5 and section 10 device stages gate on this budget; host audits run regardless")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses is resolved here from the layered configuration, common then target then experiment, each overridable with a `DT_` environment variable, and the registry then freezes so no later cell can introduce a parameter. The default mode is the full run; test mode reduces counts through named parameters and runs the same code paths. Every knob that maps to a ratified floor is checked against the bar policy before anything runs.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path), note="test mode publishes its own tree so a pre-check never poses as full evidence")
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{getpass.getuser()}/digital_twin/cache"), config.as_path, note="identity-keyed cache shared across attempts; a hit is validated file by file")
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)

DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
MANIFEST_CSV = K("MANIFEST_CSV", DATA_ROOT / "manifest.csv", config.as_path)
REFERENCE_STAGE = K("REFERENCE_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
RAW_GLB = K("RAW_GLB", DATA_ROOT / "jwst_geometry/model_a/James_Webb_Space_Telescope_A.glb", config.as_path)
SHADING_NETWORK_JSON = K("SHADING_NETWORK_JSON", DATA_ROOT / "jwst_geometry/model_a/shading_network_model_a.json", config.as_path)
SUBTREE_SPEC = K("SUBTREE_SPEC", TEAM_ROOT / "config" / "targets" / TARGET / "subtree_spec.yaml", PKG_PATH)
SUBTREE_OVERLAY_FILE = K("SUBTREE_OVERLAY_FILE", "component_subtrees.usdc", note="the geometry stage's component overlay, in crate format because the flight-geometry parts write per-vertex arrays for hundreds of thousands of points")
MANIFEST_SPOT_CHECK = K("MANIFEST_SPOT_CHECK", 12, int, test=K("MANIFEST_SPOT_CHECK_TEST", 3, int), units="files")

CAMERA_RIG_CONFIG = K("CAMERA_RIG_CONFIG", TEAM_ROOT / "config" / "camera_rig.yaml", PKG_PATH)
RIG_WORLD_PRIM = K("RIG_WORLD_PRIM", "/root")
RIG_EXCLUDE = K("RIG_EXCLUDE", "Camera,Cube,Light,env_light,_materials", config.as_str_list)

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
RAW_ALIGN_ROTATE_X_DEG = K("RAW_ALIGN_ROTATE_X_DEG", "auto", note="rotation about X that takes the converted raw stage into the reference frame; auto turns a Y-up conversion into the Z-up contract, a number states the frame the reference keeps")
RAW_LIGHT_INTENSITY = K("RAW_LIGHT_INTENSITY", 318.31, float, units="renderer intensity")
RAW_LIGHT_ANGLE_DEG = K("RAW_LIGHT_ANGLE_DEG", 0.53, float, units="deg")
RAW_INTERFACE_DIR = K("RAW_INTERFACE_DIR", INTERFACE_DIR / "raw_import", config.as_path, note="target-generic name for the package the weeks published as raw_import_model_a")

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

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction")

SEGMENT_FLAT_TO_FLAT_M = K("SEGMENT_FLAT_TO_FLAT_M", 1.32, float, units="m")
SEGMENT_SPAN_SHAPE = K("SEGMENT_SPAN_SHAPE", "hexagon", note="the segment plan shape deciding the span target derivation; hexagon for JWST plates, circular for a monolithic round mirror")
SEGMENT_CLAIM_MATERIALS = K("SEGMENT_CLAIM_MATERIALS", "", config.as_str_list, note="bound-material leaf names identifying the segments directly when the model carries component identity in materials; empty keeps the geometric span search")
SEGMENT_SEMANTIC_CLASS = K("SEGMENT_SEMANTIC_CLASS", "primary_mirror_segment", note="the taxonomy class the extracted segments carry; the target's vocabulary and mass budget must know it")
SEGMENT_SPAN_TOLERANCE = K("SEGMENT_SPAN_TOLERANCE", 0.05, float, units="fraction")
SEGMENT_MAX_THINNESS = K("SEGMENT_MAX_THINNESS", 0.35, float, units="ratio")
SEGMENT_RESOLVE_OPTICAL_FACE = K("SEGMENT_RESOLVE_OPTICAL_FACE", False, config.as_bool, note="take from each segment's coincident plates the one whose faces look toward the mirror's centre of curvature, for a model that carries an optical face over a substrate shell")
SEGMENT_STACK_RADIUS_FRACTION = K("SEGMENT_STACK_RADIUS_FRACTION", 0.25, float, units="fraction", note="lateral reach, as a fraction of the flat-to-flat dimension, within which plates of one material belong to one segment")
PRIMARY_MIRROR_SEGMENTS = K("PRIMARY_MIRROR_SEGMENTS", 18, int, units="prims")
SUNSHIELD_LAYERS = K("SUNSHIELD_LAYERS", 5, int, units="prims")
RESIDUAL_FRACTION_CEILING = K("RESIDUAL_FRACTION_CEILING", 0.05, float, units="fraction")

REFERENCE_DIMENSIONS = K("REFERENCE_DIMENSIONS", TEAM_ROOT / "config" / "targets" / TARGET / "reference_dimensions.yaml", PKG_PATH, note="published dimensions with a citation and declared measurement per row, the single source the scale check reads")
SCALE_TOLERANCE = K("SCALE_TOLERANCE", 0.05, float, units="fraction")

LOD_TARGET_RATIOS = K("LOD_TARGET_RATIOS", "0.1,0.25,0.5", config.as_float_list, test=K("LOD_TARGET_RATIOS_TEST", "0.1,0.5", config.as_float_list), units="fraction")
LOD_MIN_FACES = K("LOD_MIN_FACES", 8, int, units="faces")
LOD_PROTECT_PATTERNS = K("LOD_PROTECT_PATTERNS", "/World/PrimaryMirror,/World/Sunshield,/World/SecondarySupport")
LOD_REQUIRE_PROTECTED = K("LOD_REQUIRE_PROTECTED", "/World/PrimaryMirror")

GEOMETRY_METRICS_SAMPLES = K("GEOMETRY_METRICS_SAMPLES", 200000, int, units="points", test=K("GEOMETRY_METRICS_SAMPLES_TEST", 20000, int, units="points"))
GEOMETRY_TOLERANCES_M = K("GEOMETRY_TOLERANCES_M", "0.005,0.02,0.05", config.as_float_list, units="m")
GEOMETRY_MAX_DISTANCE_FACTOR = K("GEOMETRY_MAX_DISTANCE_FACTOR", 4.0, float, units="ratio")
GEOMETRY_METRICS_REQUIRED_MIB = K("GEOMETRY_METRICS_REQUIRED_MIB", 2048, int, units="MiB")
GEOMETRY_CHAMFER_CEILING_M = K("GEOMETRY_CHAMFER_CEILING_M", 0.02, float, units="m")
GEOMETRY_HEATMAP_SAMPLES = K("GEOMETRY_HEATMAP_SAMPLES", 200000, int, units="points", test=K("GEOMETRY_HEATMAP_SAMPLES_TEST", 20000, int, units="points"))
GEOMETRY_HEATMAP_CEILING_M = K("GEOMETRY_HEATMAP_CEILING_M", 0.05, float, units="m")

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

PARAMETRIC_PARTS_CONFIG = K("PARAMETRIC_PARTS", "", note="target flight-geometry parts config; empty authors no parametric parts")
APPEARANCE_SPEC = K("APPEARANCE_SPEC", f"config/targets/{TARGET}/appearance_spec.yaml", PKG_PATH)
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")
DETAIL_UV_TILE_M = K("DETAIL_UV_TILE_M", 1.0, float, units="m")
PARAMETRIC_SETTINGS: dict = {}
if PARAMETRIC_PARTS_CONFIG:
    PARAMETRIC_SETTINGS = parametric_parts.resolve_settings(
        yaml.safe_load(PKG_PATH(PARAMETRIC_PARTS_CONFIG).read_text(encoding="utf-8")), K, spec=APPEARANCE_SPEC, label_attribute=CONTRACT_LABEL_ATTRIBUTE,
        label_instance=LABEL_INSTANCE, group2_attribute=GROUP2_LABEL_ATTRIBUTE, measured_root=MEASURED_ROOT, uv_tile_m=DETAIL_UV_TILE_M,
    )

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
CONFIG_TABLE = pd.DataFrame(K.rows())
display(CONFIG_TABLE[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS), frozen=K.frozen)

# %% [markdown]
# ### 2.1 Run Directory & Telemetry
#
# The run directory is named for its start stamp and mode, and every artifact below is written into it and registered. Compute sampling starts here so the closing usage plot covers the whole notebook rather than a fragment.

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("geometry", "interface", "usd", "lod", "renders"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, figures=RUN.dir("figures"), reports=RUN.dir("reports"), telemetry_interval_s=TELEMETRY_INTERVAL_S, theme_accent=THEME["accent"], cache=CACHE_ROOT, upstream_modes=",".join(UPSTREAM_MODES), mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Corpus Audit
#
# ### 3.1 Manifest Coverage
#
# The raw tree carries a manifest row per file with bytes, sha256, source URL and retrieved-at. Before reading any of it, confirm the inputs this stage depends on are covered by that manifest, because an input with no recorded provenance cannot ground a citable number. An input pinned to a published asset version, such as a reference model, is covered by that version's own publication manifest when the bytes on disk match its row.

# %%
# read the provenance manifest and locate this stage's declared inputs within it
TEL.set_phase("corpus_audit")
stage = report.start("MANIFEST", path=MANIFEST_CSV, size_mib=MANIFEST_CSV.stat().st_size / 2**20)
MANIFEST = pd.read_csv(MANIFEST_CSV)
stage.step(rows=len(MANIFEST), datasets=MANIFEST["dataset"].nunique(), columns=len(MANIFEST.columns))

STAGE_INPUTS = {"reference_stage": REFERENCE_STAGE, "raw_glb": RAW_GLB, "shading_network": SHADING_NETWORK_JSON}
covered = set(MANIFEST["relpath"])


def sealed_record_row(path: Path) -> dict | None:
    """The seal manifest row of a file inside a sealed attempt record (/data/groups/<team>/records/runs/<study>/<attempt>), so an input read from a sealed run is manifested by its seal."""
    parts = path.parts
    if len(parts) < 9 or parts[1:3] != ("data", "groups") or parts[4:6] != ("records", "runs"):
        return None
    record_root = Path(*parts[:8])
    manifest = record_root / "manifest.csv"
    if not manifest.is_file() or not (record_root / "seal.json").is_file():
        return None
    rows = pd.read_csv(manifest)
    match = rows.loc[rows["path"] == str(path.relative_to(record_root))]
    return match.iloc[0].to_dict() if len(match) else None


def publication_row(path: Path) -> dict | None:
    """The publication manifest row of a file inside a published asset version, so an input pinned there is manifested by its own release."""
    parts = path.parts
    if "versions" not in parts:
        return sealed_record_row(path)
    version_root = Path(*parts[: parts.index("versions") + 2])
    manifest = version_root / "PUBLICATION_MANIFEST.csv"
    if not manifest.is_file():
        return None
    rows = pd.read_csv(manifest)
    match = rows.loc[rows["path"] == str(path.relative_to(version_root))]
    return match.iloc[0].to_dict() if len(match) else None


coverage_rows = []
for role, path in STAGE_INPUTS.items():
    relative = str(path).replace(f"{DATA_ROOT}/", "")
    published = publication_row(path) if not str(path).startswith(f"{DATA_ROOT}/") else None
    coverage_rows.append({
        "role": role,
        "relpath": relative,
        "exists": path.exists(),
        "in_manifest": relative in covered or (published is not None and path.exists() and int(published["bytes"]) == path.stat().st_size),
        "manifest": "raw" if relative in covered else (("publication" if "versions" in path.parts else "sealed_record") if published is not None else "none"),
        "bytes": path.stat().st_size if path.exists() else 0,
    })
    stage.step(role=role, exists=coverage_rows[-1]["exists"], in_manifest=coverage_rows[-1]["in_manifest"])
COVERAGE = pd.DataFrame(coverage_rows)
display(COVERAGE)
INPUTS_COMPLETE = bool(COVERAGE["exists"].all() and COVERAGE["in_manifest"].all())
stage.done("MEASURED", inputs=len(COVERAGE), all_present=bool(COVERAGE["exists"].all()), all_manifested=bool(COVERAGE["in_manifest"].all()), gib=COVERAGE["bytes"].sum() / 2**30)

# %% [markdown]
# ### 3.2 Integrity Spot Check
#
# Coverage says a row exists; it does not say the bytes still match. Re-hash a parameterized sample of the raw tree and compare against the recorded sha256. The sample is a knob, so a reviewer can re-hash everything by raising it.

# %%
# re-hash a sample of the raw tree against its recorded digests
stage = report.start("INTEGRITY", sample=MANIFEST_SPOT_CHECK, of=len(MANIFEST), method="sha256")
recorded = MANIFEST.set_index("relpath")["sha256"].to_dict()
# smallest rows first so the spot check is fast and deterministic rather than dominated by the largest star map
sample = MANIFEST.sort_values("bytes").head(MANIFEST_SPOT_CHECK)
integrity_rows = []
for index, row in enumerate(sample.itertuples(), start=1):
    path = DATA_ROOT / row.relpath
    measured = run.sha256_file(path)
    matches = measured == recorded[row.relpath]
    integrity_rows.append({"relpath": row.relpath, "mib": row.bytes / 2**20, "matches": matches, "sha256": measured[:16]})
    stage.step(file=index, of=len(sample), name=path.name, matches=matches)
INTEGRITY = pd.DataFrame(integrity_rows)
display(INTEGRITY)
INTEGRITY_CLEAN = bool(INTEGRITY["matches"].all())
CORPUS_AUDIT_PATH = RUN.write_json(RUN.dir("reports") / "corpus_audit.json", {"coverage": coverage_rows, "integrity": integrity_rows, "spot_check": MANIFEST_SPOT_CHECK}, role="report")
stage.done("MEASURED", checked=len(INTEGRITY), clean=INTEGRITY_CLEAN, mib=float(INTEGRITY["mib"].sum()), report=CORPUS_AUDIT_PATH.name)

# %% [markdown]
# ### 3.3 Corpus Composition
#
# Plot what the corpus is made of, so the scale of each dataset this rebuild draws on is visible rather than described.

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
figures.publish(fig, RUN.dir("figures") / "corpus_composition.png", subject="size and file count of every dataset in the read-only raw corpus", sidecar={"run_id": RUN.run_id, "rows": len(MANIFEST), "total_gib": MANIFEST["bytes"].sum() / 2**30, "by_dataset": by_dataset.to_dict()}, dpi=FIGURE_DPI)
display(by_dataset.sort_values("gib", ascending=False))
stage.done("MEASURED", datasets=len(by_dataset), largest=by_dataset["gib"].idxmax(), largest_gib=by_dataset["gib"].max())

# %% [markdown]
# ## 4. Reference Stage Audit & Camera Rig
#
# ### 4.1 What The Composed Stage Resolves
#
# The delivered reference stage is the comparison target every rebuilt layer is measured against, so the first question is what it actually depends on. Ask the OpenUSD asset resolver rather than reading the file, because a dependency that resolves through a search path is still a dependency and a dependency that fails to resolve is the finding.

# %%
# ask the asset resolver for the full dependency closure of the composed reference stage
TEL.set_phase("reference_stage_audit_and_camera_rig")
stage = report.start("DEPENDENCIES", stage=REFERENCE_STAGE, size_mib=REFERENCE_STAGE.stat().st_size / 2**20, resolver="UsdUtils.ComputeAllDependencies")
DEPENDENCIES = contract_rules.resolve_dependencies(REFERENCE_STAGE)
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
# Traverse the reference stage once and count what is in it by prim type. This is the baseline the rebuilt hierarchy is measured against, so it is recorded now rather than recalled later.

# %%
# count the stage by prim type and record the geometry totals the rebuild is compared against
stage = report.start("STRUCTURE", stage=REFERENCE_STAGE.name)
OPENED = Usd.Stage.Open(str(REFERENCE_STAGE))
if OPENED is None:
    raise RuntimeError(f"the composed reference stage did not open: {REFERENCE_STAGE}")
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
ax.set_title(f"Reference stage composition, {TOTAL_PRIMS:,} prims, {meshes:,} meshes, {mesh_faces:,} faces")
figures.publish(fig, RUN.dir("figures") / "stage_composition.png", subject="prim type distribution of the delivered reference stage, the baseline the rebuild is measured against", sidecar={"run_id": RUN.run_id, "total_prims": TOTAL_PRIMS, "meshes": meshes, "faces": mesh_faces, "points": mesh_points, "by_type": type_counts}, dpi=FIGURE_DPI)
stage.done("MEASURED", prims=TOTAL_PRIMS, meshes=meshes, faces=mesh_faces, points=mesh_points, prim_types=len(STRUCTURE))

# %% [markdown]
# ### 4.2b The Working Reference
#
# A delivered multi-mesh model is consumed as-is. A converter-merged mono-mesh carries its component identity in material GeomSubsets instead, so those subsets are split into real world-space meshes on a working layer with the source mesh deactivated, before any plate selection or component claiming reads the stage. The condition is measured on the opened stage, never assumed from the target name, so the same cell is a no-op for a model that already ships components as meshes.

# %%
# split material subsets into meshes when the delivered model is converter-merged, so selection and claiming see components
ACTIVE_MESH_PRIMS = [prim for prim in OPENED.Traverse() if prim.GetTypeName() == "Mesh" and prim.IsActive()]
MONO_MESH_TARGETS = [prim for prim in ACTIVE_MESH_PRIMS if len([c for c in prim.GetChildren() if c.GetTypeName() == "GeomSubset"]) > 1] if len(ACTIVE_MESH_PRIMS) == 1 else []
stage = report.start("WORKING REFERENCE", stage=REFERENCE_STAGE.name, meshes=meshes, mono_mesh_targets=len(MONO_MESH_TARGETS))
REFERENCE_WORK = REFERENCE_STAGE
DEMUX: dict = {"meshes_demuxed": 0, "parts_authored": 0}
if MONO_MESH_TARGETS:
    REFERENCE_WORK = RUN.dir("geometry") / "reference_demuxed.usdc"
    DEMUX_REPORT_PATH = RUN.dir("reports") / "demux_subsets.json"
    demux_code = demux_subsets.main(["--stage", str(REFERENCE_STAGE), "--out", str(REFERENCE_WORK), "--report", str(DEMUX_REPORT_PATH)])
    DEMUX = json.loads(DEMUX_REPORT_PATH.read_text(encoding="utf-8"))
    RUN.register(REFERENCE_WORK, role="usd")
    RUN.register(DEMUX_REPORT_PATH, role="report")
    if demux_code != 0 or DEMUX["parts_authored"] == 0:
        raise RuntimeError(f"subset demux authored no parts from {len(MONO_MESH_TARGETS)} mono-mesh targets; see {DEMUX_REPORT_PATH}")
    renderstage.publish_layer(REFERENCE_WORK, RUN.dir("interface") / "reference_demuxed.usdc")
    display(pd.DataFrame(DEMUX["parts"])[["subset", "faces", "points"]].head(12))
stage.done("AUTHORED" if MONO_MESH_TARGETS else "MEASURED", demuxed=DEMUX["meshes_demuxed"], parts=DEMUX["parts_authored"], working_reference=REFERENCE_WORK.name)

# %% [markdown]
# ### 4.3 Canonical Camera Rig
#
# Every render this pipeline makes must be pixel-comparable, which means one set of camera transforms authored once and reused everywhere. Each view in the rig configuration is a geometric rule naming a look-at point as a fraction of the envelope half-extent and a direction as azimuth and elevation, and the positions are derived here from the measured envelope of the reference stage. The result is authored as `UsdGeom.Camera` prims and as the views JSON the capture program consumes.

# %%
# derive the named views from the measured envelope and author the cameras layer and views JSON
stage = report.start("CAMERA RIG", stage=REFERENCE_STAGE.name, config=CAMERA_RIG_CONFIG.name, world_prim=RIG_WORLD_PRIM, exclude=",".join(RIG_EXCLUDE))
RIG_USDA = RUN.dir("interface") / "cameras_v1.usda"
RIG_VIEWS_JSON = RUN.dir("interface") / "camera_rig_v1.json"
RIG_REPORT_PATH = RUN.dir("reports") / "camera_rig.json"
rig_code = camera_rig.main([
    "--stage", str(REFERENCE_STAGE), "--config", str(CAMERA_RIG_CONFIG),
    "--out-usda", str(RIG_USDA), "--out-json", str(RIG_VIEWS_JSON), "--report", str(RIG_REPORT_PATH),
    "--world-prim", RIG_WORLD_PRIM, "--exclude", ",".join(RIG_EXCLUDE),
])
if rig_code != 0:
    raise RuntimeError(f"camera_rig exited {rig_code}; the rig grounds every later render and the stage cannot proceed without it")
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
# The rig in space: the measured envelope box with every derived camera position and its viewing direction. Publishing the layer and the views JSON to the attempt interface makes this the one rig every later stage loads, rather than a derivation each stage repeats.

# %%
# plot the rig around the measured envelope, then publish the layer and views JSON to the attempt interface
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
figures.publish(fig, RUN.dir("figures") / "camera_rig.png", subject="the derived camera positions and viewing directions around the measured reference envelope", sidecar={"run_id": RUN.run_id, "envelope": RIG["envelope"], "views": [{"name": v["name"], "position": v["position"], "look_at": v["look_at"], **v["derivation"]} for v in RIG["views"]]}, dpi=FIGURE_DPI)
PUBLISHED_RIG = [renderstage.publish_layer(source, INTERFACE_DIR / source.name) for source in (RIG_USDA, RIG_VIEWS_JSON)]
stage.done("AUTHORED", published=",".join(p.name for p in PUBLISHED_RIG), destination=INTERFACE_DIR)

# %% [markdown]
# ## 5. Raw Import & First Renders
#
# The stage audited in section 4 is a delivered conversion, not the source. The reconstruction this stage claims must start from the rawest machine-readable geometry, the NASA GLB export, so this section decodes that file's Draco-compressed geometry on the host, converts the result to OpenUSD inside the pinned Isaac Sim container through `omni.kit.asset_converter`, measures what came out, aligns it to the reference envelope, gives it the sun the upstream environment stage derived, and renders both the raw import and the delivered reference through the canonical rig under RTX path tracing.
#
# ### 5.1 Render Budget Gate
#
# Both container stages in this section run on the granted allocation, so the section gates once on the declared budget and every stage below states plainly whether it ran or why it could not.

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
stage.done("MEASURED", primitives=DECODE_MANIFEST["primitives_decoded"], points=DECODE_MANIFEST["points_total"], faces=DECODE_MANIFEST["faces_total"], out_bytes=DECODE_MANIFEST["dest_bytes"], sha=DECODE_MANIFEST["dest_sha256"][:16], dracopy=DECODE_MANIFEST["dracopy_version"])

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
    knobs={"argv": cache.argv_identity(RAW_ARGV[3:])},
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
# ### 5.4 Upstream Sun Vector
#
# The raw file carries no sun, so the first-look lighting comes from the environment stage's published sun vector at the programme epoch, consumed from that stage's newest green run rather than from any shared path. A missing upstream is a blocked condition named here and carried into the acceptance sheet, never a crash.

# %%
# consume the sun vector from the newest green calibrated_environment_v1 run
stage = report.start("UPSTREAM SUN", upstream=UPSTREAM_ENVIRONMENT, artifact="interface/sun_vector_at_epoch.json", modes=",".join(UPSTREAM_MODES), require_green=True)
SUN: dict = {}
SUN_BLOCKER = ""
try:
    RAW_SUN_VECTOR_JSON = run.Run.latest(RUNS_ROOT, UPSTREAM_ENVIRONMENT, "interface/sun_vector_at_epoch.json", modes=UPSTREAM_MODES, require_green=True)
    SUN = json.loads(RAW_SUN_VECTOR_JSON.read_text(encoding="utf-8"))
except FileNotFoundError as exc:
    SUN_BLOCKER = str(exc)
    report.blocked("UPSTREAM SUN", "upstream_stage_missing", upstream=UPSTREAM_ENVIRONMENT, detail=SUN_BLOCKER)
SUN_OK = bool(SUN)
if SUN_OK:
    display(pd.DataFrame([{
        "nearest_state_utc": SUN["nearest_state_utc"],
        "sun_direction": ", ".join(f"{v:.6f}" for v in SUN["sun_direction"]),
        "sun_distance_au": SUN.get("sun_distance_au"),
        "light_time_s": SUN.get("light_time_s"),
    }]).T.rename(columns={0: "value"}))
stage.done("MEASURED" if SUN_OK else "BLOCKED", available=SUN_OK, epoch=SUN.get("nearest_state_utc", "absent"), blocker=SUN_BLOCKER or "none")

# %% [markdown]
# ### 5.5 Alignment Wrapper & Lit Scene
#
# The converted stage is measured, never trusted: its declared up axis and units come from the converter, and its envelope is remeasured on the host. Two layers are authored. The aligned layer references the conversion, rotates it when the up axis disagrees with the scene contract, scales it so the measured bounding radius matches the reference envelope, and recentres it on the reference centre, so the same rig cameras photograph both stages; it carries no light, so later stages compose it under their own calibrated lighting. The lit scene sublayers the aligned layer and adds a `UsdLux.DistantLight` from the upstream sun vector, at the intensity measured on the delivered stage's own light until the materials stage calibrates physical units.

# %%
# measure the conversion against the reference envelope, author the aligned layer plus lit scene, and verify the fit
stage = report.start("RAW WRAPPER", scale_mode="fit_radius" if RAW_ALIGN_SCALE else "declared_units", tolerance=RAW_ALIGN_TOLERANCE, sun_epoch=SUN.get("nearest_state_utc", "blocked"))
RAW_ALIGNED = GEOMETRY_DIR / "raw_aligned.usda"
RAW_SCENE = GEOMETRY_DIR / "raw_scene.usda"
ALIGNMENT: dict = {}
ALIGNMENT_OK = False
SCENE_READY = False
if not RAW_IMPORT_OK:
    stage.done("BLOCKED", reason=f"no converted stage to wrap: raw_import={RAW_IMPORT_STATUS}")
else:
    raw_stage_host = Usd.Stage.Open(str(RAW_USD))
    if raw_stage_host is None:
        raise RuntimeError(f"converted stage did not open on the host: {RAW_USD}")
    RAW_ENVELOPE = scene.envelope(raw_stage_host, world_prim=RAW_MEASURED["default_prim"], exclude=())
    REF_ENVELOPE = RIG["envelope"]
    rotate_x_deg = (90.0 if RAW_MEASURED["up_axis"] == "Y" and CONTRACT_UP_AXIS == "Z" else 0.0) if str(RAW_ALIGN_ROTATE_X_DEG).strip().lower() == "auto" else float(RAW_ALIGN_ROTATE_X_DEG)
    align_rotation = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), rotate_x_deg))
    align_scale = float(REF_ENVELOPE["radius_m"] / RAW_ENVELOPE["radius_m"]) if RAW_ALIGN_SCALE else 1.0
    align_translate = Gf.Vec3d(*REF_ENVELOPE["centre"]) - align_rotation.Transform(Gf.Vec3d(*RAW_ENVELOPE["centre"])) * align_scale
    stage.step(raw_radius=round(RAW_ENVELOPE["radius_m"], 4), ref_radius_m=round(float(REF_ENVELOPE["radius_m"]), 4), scale=round(align_scale, 6), rotate_x_deg=rotate_x_deg)

    # unlit aligned layer: geometry only, so downstream stages compose it under the calibrated environment lighting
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
    RUN.register(RAW_ALIGNED, role="layer")

    # lit scene: sublayers the aligned geometry and adds the upstream epoch sun for the first-look renders
    if SUN_OK:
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
        RUN.register(RAW_SCENE, role="layer")
        SCENE_READY = True
    else:
        report.blocked("RAW SCENE", "upstream_sun_absent", upstream=UPSTREAM_ENVIRONMENT, detail=SUN_BLOCKER)

    ALIGNED_ENVELOPE = scene.envelope(Usd.Stage.Open(str(RAW_ALIGNED)))
    radius_residual = abs(ALIGNED_ENVELOPE["radius_m"] - REF_ENVELOPE["radius_m"]) / REF_ENVELOPE["radius_m"]
    centre_offset_m = float(np.linalg.norm(np.array(ALIGNED_ENVELOPE["centre"]) - np.array(REF_ENVELOPE["centre"])))
    # the radius cannot see a rotation, so the per-axis extents must agree too (the Roman v3 raw import passed with Y and Z swapped)
    extent_residual = float(max(abs(ALIGNED_ENVELOPE["extent"][i] - REF_ENVELOPE["extent"][i]) for i in range(3)) / REF_ENVELOPE["radius_m"])
    ALIGNMENT_OK = bool(radius_residual <= RAW_ALIGN_TOLERANCE and extent_residual <= RAW_ALIGN_TOLERANCE)
    ALIGNMENT = {
        "raw_envelope": RAW_ENVELOPE, "reference_envelope": REF_ENVELOPE, "aligned_envelope": ALIGNED_ENVELOPE,
        "rotate_x_deg": rotate_x_deg, "scale": align_scale, "translate": [float(v) for v in align_translate],
        "radius_residual": float(radius_residual), "extent_residual": extent_residual, "centre_offset_m": centre_offset_m, "tolerance": float(RAW_ALIGN_TOLERANCE), "within_tolerance": ALIGNMENT_OK,
        "aligned_layer": RAW_ALIGNED.name, "lit_scene": RAW_SCENE.name if SCENE_READY else f"blocked: {UPSTREAM_ENVIRONMENT} unavailable",
        "sun": ({"direction": [float(v) for v in sun_direction], "epoch_utc": SUN["nearest_state_utc"], "light_intensity": float(RAW_LIGHT_INTENSITY), "light_angle_deg": float(RAW_LIGHT_ANGLE_DEG)} if SCENE_READY else {"blocker": SUN_BLOCKER}),
    }
    RUN.write_json(RUN.dir("reports") / "raw_alignment.json", ALIGNMENT, role="report")
    display(pd.DataFrame([
        {"stage": "reference (delivered)", "radius_m": round(float(REF_ENVELOPE["radius_m"]), 4), "centre": [round(float(v), 3) for v in REF_ENVELOPE["centre"]], "meshes": meshes, "faces": mesh_faces},
        {"stage": "raw import (as converted)", "radius_m": round(RAW_ENVELOPE["radius_m"], 4), "centre": [round(float(v), 3) for v in RAW_ENVELOPE["centre"]], "meshes": RAW_MEASURED["meshes"], "faces": RAW_MEASURED["faces"]},
        {"stage": "raw import (aligned)", "radius_m": round(ALIGNED_ENVELOPE["radius_m"], 4), "centre": [round(float(v), 3) for v in ALIGNED_ENVELOPE["centre"]], "meshes": RAW_MEASURED["meshes"], "faces": RAW_MEASURED["faces"]},
    ]))
    if not ALIGNMENT_OK:
        raise RuntimeError(f"aligned envelope misses the reference: radius by {radius_residual:.4%}, per-axis extent by {extent_residual:.4%} of the radius, against tolerance {RAW_ALIGN_TOLERANCE:.4%}; the rig would photograph the wrong scale or attitude (rotate_x_deg={rotate_x_deg}): {RAW_ALIGNED}")
    stage.done("AUTHORED", aligned=RAW_ALIGNED.name, lit_scene=RAW_SCENE.name if SCENE_READY else "blocked", scale=round(align_scale, 6), rotate_x_deg=rotate_x_deg, radius_residual=round(float(radius_residual), 6), extent_residual=round(extent_residual, 6), centre_offset_m=round(centre_offset_m, 4), within_tolerance=ALIGNMENT_OK)

# %% [markdown]
# #### 5.5.1 Publishing The Raw Import
#
# The verified conversion is an interface, not a run byproduct: the materials stage composes the aligned layer, so the converted geometry, the wrapper layers, and the conversion and alignment records deploy together as one relocatable package with relative asset paths intact, once into this run's interface tree for downstream `run.Run.latest` consumption and once into the attempt interface.

# %%
# publish the raw import package to the run interface and the attempt interface
RUN_RAW_DIR = RUN.dir("interface") / "raw_import"
stage = report.start("RAW PUBLISH", run_destination=RUN_RAW_DIR, live_destination=RAW_INTERFACE_DIR, raw_import=RAW_IMPORT_STATUS, aligned=ALIGNMENT_OK)
RAW_PUBLISHED: list[Path] = []
if not (RAW_IMPORT_OK and ALIGNMENT_OK):
    stage.done("BLOCKED", reason=f"nothing verified to publish: raw_import={RAW_IMPORT_STATUS} aligned={ALIGNMENT_OK}")
else:
    raw_package = [f["path"] for f in RAW_IMPORT["produced_files"]] + [RAW_REPORT_PATH.name, RAW_ALIGNED.name] + ([RAW_SCENE.name] if SCENE_READY else [])
    for index, rel in enumerate(raw_package, start=1):
        RAW_PUBLISHED += [renderstage.publish_layer(GEOMETRY_DIR / rel, root / rel) for root in (RUN_RAW_DIR, RAW_INTERFACE_DIR)]
        stage.step(file=index, of=len(raw_package), name=rel)
    RAW_PUBLISHED += [renderstage.publish_layer(RUN.dir("reports") / "raw_alignment.json", root / "raw_alignment.json") for root in (RUN_RAW_DIR, RAW_INTERFACE_DIR)]
    display(pd.DataFrame([{"file": p.name, "destination": str(p.parent), "kib": round(p.stat().st_size / 1024, 1)} for p in RAW_PUBLISHED]))
    stage.done("AUTHORED", files=len(RAW_PUBLISHED), bytes=sum(p.stat().st_size for p in RAW_PUBLISHED), run_destination=RUN_RAW_DIR, live_destination=RAW_INTERFACE_DIR)

# %% [markdown]
# ### 5.6 First-Look Renders
#
# One capture per stage through the same rig transforms, deliberately low sample count: the point is the telescope on screen from every camera, not a converged frame. Alongside RGB and depth, each capture records the world-normals buffer and the per-prim instance-id buffer, the raw material from which the geometry and material views below are derived on the host. Each set calibrates its own exposure with the shared ladder on the same calibration view, and each capture is identity-cached like every other render in the pipeline.

# %%
# render the delivered reference and the aligned raw import through the same rig cameras
FIRSTLOOK_VIEWS = renderstage.rig_views(RIG_VIEWS_JSON, names=tuple(FIRSTLOOK_VIEW_NAMES))
stage = report.start("FIRSTLOOK", pair="reference,raw_import", views=len(FIRSTLOOK_VIEWS), px=f"{FIRSTLOOK_WIDTH}x{FIRSTLOOK_HEIGHT}", total_spp=FIRSTLOOK_TOTAL_SPP)
# a delivered stage that ships its own light captures bare; a converted reference carries none, so the epoch sun is added in its own axis frame and reported
reference_check_stage = Usd.Stage.Open(str(REFERENCE_STAGE))
REFERENCE_HAS_LIGHT = any("Light" in prim.GetTypeName() for prim in reference_check_stage.Traverse())
REFERENCE_FIRSTLOOK = REFERENCE_STAGE
if not REFERENCE_HAS_LIGHT and SUN_OK:
    reference_axis = UsdGeom.GetStageUpAxis(reference_check_stage)
    sun_world = Gf.Vec3d(*SUN["sun_direction"]).GetNormalized()
    sun_in_reference = Gf.Vec3d(sun_world[0], sun_world[2], -sun_world[1]) if reference_axis == UsdGeom.Tokens.y and CONTRACT_UP_AXIS == "Z" else sun_world
    REFERENCE_LIT = RUN.dir("geometry") / "reference_lit.usda"
    REFERENCE_LIT.unlink(missing_ok=True)
    reference_wrapper = Usd.Stage.CreateNew(str(REFERENCE_LIT))
    reference_wrapper.GetRootLayer().subLayerPaths = [str(REFERENCE_STAGE)]
    UsdGeom.SetStageUpAxis(reference_wrapper, reference_axis)
    UsdGeom.SetStageMetersPerUnit(reference_wrapper, UsdGeom.GetStageMetersPerUnit(reference_check_stage))
    reference_sun = UsdLux.DistantLight.Define(reference_wrapper, "/World/Environment/SunLight")
    reference_sun.CreateIntensityAttr(float(RAW_LIGHT_INTENSITY))
    reference_sun.CreateAngleAttr(float(RAW_LIGHT_ANGLE_DEG))
    UsdGeom.Xformable(reference_sun).AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), sun_in_reference)))
    reference_wrapper.GetRootLayer().Save()
    RUN.register(REFERENCE_LIT, role="layer")
    REFERENCE_FIRSTLOOK = REFERENCE_LIT
    stage.note(f"the delivered stage carries no light; the epoch sun was added at intensity {float(RAW_LIGHT_INTENSITY)} in its {reference_axis}-up frame")
FIRSTLOOK_TARGETS = {"reference": REFERENCE_FIRSTLOOK, "raw_import": RAW_SCENE}
FIRSTLOOK_RESULTS: dict[str, renderstage.CaptureResult] = {}
FIRSTLOOK_STATUS = dict.fromkeys(FIRSTLOOK_TARGETS, "BLOCKED")
for firstlook_label, firstlook_target in FIRSTLOOK_TARGETS.items():
    if not RAW_CAN_RUN:
        report.blocked(f"FIRSTLOOK {firstlook_label}", "allocation_insufficient", required_mib=RAW_SECTION_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=RAW_BLOCKER)
        continue
    if firstlook_label == "raw_import" and not (RAW_IMPORT_OK and ALIGNMENT_OK and SCENE_READY):
        report.blocked(f"FIRSTLOOK {firstlook_label}", "conversion_alignment_or_sun_absent", raw_import=RAW_IMPORT_STATUS, aligned=ALIGNMENT_OK, sun=SUN_BLOCKER or "present")
        continue
    firstlook_result = renderstage.capture(
        name=f"firstlook_{firstlook_label}",
        render_category="presentation",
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
        report.blocked(f"FIRSTLOOK {firstlook_label}", "container_step_failed", detail=firstlook_result.reason, log=str(firstlook_result.log_path))
FIRSTLOOK_RENDERED = [label for label, result in FIRSTLOOK_RESULTS.items() if result.ok]
PAIR_COMPLETE = len(FIRSTLOOK_RENDERED) == len(FIRSTLOOK_TARGETS)
stage.done("RENDERED" if PAIR_COMPLETE else ("FAILED" if any(s == "FAILED" for s in FIRSTLOOK_STATUS.values()) else "BLOCKED"), reference=FIRSTLOOK_STATUS["reference"], raw_import=FIRSTLOOK_STATUS["raw_import"], pair_complete=PAIR_COMPLETE)

# %% [markdown]
# ### 5.7 The Telescope, First Look
#
# The comparison shot the rest of the pipeline builds on: the delivered reference above, the raw import below, photographed through identical cameras under path tracing. A second figure breaks the raw import into its buffers per rig view: RGB, depth, world normals, a wireframe traced from instance-id boundaries, and a material-id map resolved on the host by opening the rendered stage and following each instance's prim path to its bound material.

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
    figures.publish(fig, RUN.dir("figures") / "firstlook_pair.png", subject="the delivered reference stage and the raw GLB import rendered through identical rig cameras, the baseline every later reconstruction stage is compared against", sidecar={"run_id": RUN.run_id, "views": [v["name"] for v in FIRSTLOOK_VIEWS], "px": [FIRSTLOOK_WIDTH, FIRSTLOOK_HEIGHT], "total_spp": FIRSTLOOK_TOTAL_SPP, "sets": {label: {"status": FIRSTLOOK_STATUS[label], "per_view": [{"view": lv["sidecar"]["view"], "median": lv["sidecar"]["rgb_stats"]["median"], "exposure_time_s": lv["sidecar"]["exposure"]["exposure_time_s"]} for lv in row_views]} for label, row_views in FIRSTLOOK_LOADED.items()}}, dpi=FIGURE_DPI)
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
    figures.publish(fig, RUN.dir("figures") / "firstlook_buffers.png", subject="per-view RGB, depth, world normals, instance-boundary wireframe and host-resolved material-id map of the first-look render, showing real shaded geometry in front of every rig camera", sidecar={"run_id": RUN.run_id, "set": BUFFER_SET, "views": [v["name"] for v in FIRSTLOOK_VIEWS], "status": FIRSTLOOK_STATUS[BUFFER_SET], "material_pixels": material_per_view}, dpi=FIGURE_DPI)
    stage.done("MEASURED", sets=len(FIRSTLOOK_LOADED), views=len(FIRSTLOOK_VIEWS), pair_complete=PAIR_COMPLETE, materials=len(MATERIAL_NAMES))
else:
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.text(0.5, 0.5, f"nothing to show:\n{RAW_BLOCKER or SUN_BLOCKER or 'no first-look set rendered'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
    figures.publish(fig, RUN.dir("figures") / "firstlook_pair.png", subject="placeholder recording why the first-look pair did not render", sidecar={"run_id": RUN.run_id, "rendered": False, "blocker": RAW_BLOCKER or SUN_BLOCKER or "capture did not run", "statuses": FIRSTLOOK_STATUS}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="no rendered set: the pair montage needs at least one capture")

# %% [markdown]
# ## 6. Mirror Segments
#
# ### 6.1 Selecting The Segments Geometrically
#
# The export carries mangled names with no segment identity, so the selection is a measurement. A segment is a thin planar plate whose point-to-point span matches the published flat-to-flat dimension for a hexagon, and among those plates the modal face count separates the real segments from other plate-shaped parts. Every threshold is a parameter, which is what makes the same rule work on another telescope. Each extracted prim carries its class three ways from one value: the contract attribute, the renderer-readable semantics schema, and the token the Benchmark generator reads.

# %%
# select the segments by geometric signature and author them as named, posable, labelled prims
TEL.set_phase("segment_extraction")
SPEC_DOCUMENT = yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8"))
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in SPEC_DOCUMENT.get("exclude_source_paths", [])]
stage = report.start("SEGMENTS", stage=REFERENCE_WORK.name, flat_to_flat_m=SEGMENT_FLAT_TO_FLAT_M, tolerance=SEGMENT_SPAN_TOLERANCE, expected=PRIMARY_MIRROR_SEGMENTS, excluded=len(EXCLUDE_SOURCE_PATHS))
SEGMENT_OVERLAY = RUN.dir("usd") / "primary_mirror_segments.usda"
SEGMENT_REPORT = RUN.dir("reports") / "segment_extraction.json"
segment_code = segment_extract.main([
    "--stage", str(REFERENCE_WORK),
    "--out", str(SEGMENT_OVERLAY),
    "--report", str(SEGMENT_REPORT),
    "--flat-to-flat-m", str(SEGMENT_FLAT_TO_FLAT_M),
    "--span-tolerance", str(SEGMENT_SPAN_TOLERANCE),
    "--max-thinness", str(SEGMENT_MAX_THINNESS),
    "--span-shape", SEGMENT_SPAN_SHAPE,
    "--claim-materials", ",".join(SEGMENT_CLAIM_MATERIALS),
    "--semantic-class", SEGMENT_SEMANTIC_CLASS,
    "--expected", str(PRIMARY_MIRROR_SEGMENTS),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--label-instance", LABEL_INSTANCE,
    "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
    "--stack-radius-fraction", str(SEGMENT_STACK_RADIUS_FRACTION),
    *(["--resolve-optical-face"] if SEGMENT_RESOLVE_OPTICAL_FACE else []),
])
SEGMENTS = json.loads(SEGMENT_REPORT.read_text(encoding="utf-8"))
RUN.register(SEGMENT_OVERLAY, role="usd")
RUN.register(SEGMENT_REPORT, role="report")
SEGMENT_TABLE = pd.DataFrame(SEGMENTS["segments"])
if len(SEGMENT_TABLE):
    display(SEGMENT_TABLE[["prim", "source_name", "point_to_point_m", "faces"]])
else:
    print(f"no plate matched span {SEGMENT_FLAT_TO_FLAT_M} m within {SEGMENT_SPAN_TOLERANCE:.0%}; candidates measured {SEGMENTS.get('plates_matching_span', 0)}, the acceptance sheet records the failure")
SEGMENTS_AT_BAR = SEGMENTS["selected"] == PRIMARY_MIRROR_SEGMENTS
stage.done("MEASURED" if SEGMENTS_AT_BAR else "FAILED", selected=SEGMENTS["selected"], expected=PRIMARY_MIRROR_SEGMENTS, plates_matching_span=SEGMENTS["plates_matching_span"], modal_faces=SEGMENTS["modal_faces"], exit_code=segment_code, overlay=SEGMENT_OVERLAY.name)

# %% [markdown]
# ### 6.2 The Segment Layout
#
# The selected centroids should reproduce the two-ring hexagonal layout of the real primary. Plotting them is how a reader can tell a correct selection from eighteen plates that happened to match a size.

# %%
# plot the selected segment layout and the span distribution the selection used
stage = report.start("SEGMENTS FIGURE", segments=len(SEGMENT_TABLE))
if not len(SEGMENT_TABLE):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.text(0.5, 0.5, f"no segment matched the span rule; plates_matching_span={SEGMENTS.get('plates_matching_span', 0)}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
    figures.publish(fig, RUN.dir("figures") / "segment_layout.png", subject="placeholder recording that the segment selection matched nothing", sidecar={"run_id": RUN.run_id, "selected": 0, "report": SEGMENTS}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="no segments selected")
else:
    centroids = np.array(SEGMENT_TABLE["centroid"].tolist())
    radii = np.linalg.norm(centroids[:, :2], axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    scatter = axes[0].scatter(centroids[:, 0], centroids[:, 1], c=radii, s=180, cmap="viridis", edgecolors=figures.ACCENT)
    for index in range(len(SEGMENT_TABLE)):
        axes[0].annotate(f"{index:02d}", (centroids[index, 0], centroids[index, 1]), ha="center", va="center", fontsize=7, color="#121212")
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].set_title(f"Segment layout, {len(SEGMENT_TABLE)} prims")
    fig.colorbar(scatter, ax=axes[0], label="centroid radius (m)")
    axes[1].hist(SEGMENT_TABLE["point_to_point_m"], bins=12)
    target = SEGMENT_FLAT_TO_FLAT_M * 2 / np.sqrt(3)
    axes[1].axvline(target, linestyle="--", color=figures.ACCENT, label=f"derived target {target:.3f} m")
    axes[1].set_xlabel("point-to-point span (m)")
    axes[1].set_ylabel("segments")
    axes[1].set_title("Span against the derived target")
    axes[1].legend(fontsize=8)
    histogram = pd.Series(SEGMENTS["face_histogram"]).sort_values(ascending=False).head(8)
    axes[2].bar(histogram.index.astype(str), histogram.values, color=[figures.ACCENT if str(k) == str(SEGMENTS["modal_faces"]) else "#4da3ff" for k in histogram.index])
    axes[2].plot([], [], color=figures.ACCENT, linewidth=6, label=f"modal {SEGMENTS['modal_faces']} faces")
    axes[2].set_xlabel("face count among plates matching the span")
    axes[2].set_ylabel("meshes")
    axes[2].set_title(f"Topology separates the segments, {SEGMENTS['plates_matching_span']} plates matched the span")
    axes[2].legend(fontsize=8)
    fig.suptitle(f"Primary mirror segment extraction, {SEGMENTS['selected']}/{PRIMARY_MIRROR_SEGMENTS} at the hierarchy floor")
    figures.publish(fig, RUN.dir("figures") / "segment_extraction.png", subject="the extracted segment layout, the span distribution the selection used, and the topology that separated segments from other plates", sidecar={"run_id": RUN.run_id, "selected": SEGMENTS["selected"], "expected": PRIMARY_MIRROR_SEGMENTS, "target_span_m": target, "face_histogram": SEGMENTS["face_histogram"], "radii_m": radii.tolist()}, dpi=FIGURE_DPI)
    stage.done("MEASURED", segments=len(SEGMENT_TABLE), inner_ring=int((radii <= np.median(radii)).sum()), outer_ring=int((radii > np.median(radii)).sum()), span_spread_m=float(SEGMENT_TABLE["point_to_point_m"].std()))

# %% [markdown]
# ## 7. Component Subtrees
#
# ### 7.1 Assembling The Remaining Components
#
# The components come from one declared specification with two evidence channels. The primary channel is the recovered Maya shading network: a shading group is authoring-time component identity assigned by the modeller, and its material name joins each group to the meshes that bind it in the delivered stage. The secondary channel is geometry in the observatory frame: position, size, flatness and face count, used where a claim needs a bound the network alone cannot give. Rule order is claim order, so the most specific ownership claims first and no mesh lands in two components. The last rule is the residual, every mesh no named component claimed, and the specification caps that share at a declared ceiling, which is the decomposition target this stage gates on.

# %%
# assemble the component subtrees from the declared geometric specification
TEL.set_phase("component_subtrees")
stage = report.start("SUBTREES", spec=SUBTREE_SPEC.name, network=SHADING_NETWORK_JSON.name, stage=REFERENCE_WORK.name, sunshield_floor=SUNSHIELD_LAYERS, residual_ceiling=RESIDUAL_FRACTION_CEILING, excluded=len(EXCLUDE_SOURCE_PATHS))
SUBTREE_OVERLAY = RUN.dir("usd") / SUBTREE_OVERLAY_FILE
SUBTREE_REPORT = RUN.dir("reports") / "subtree_assembly.json"
# the segment overlay already claimed the mirror meshes, so they are excluded from every subtree rule; the claims are read off the authored overlay
segment_stage = Usd.Stage.Open(str(SEGMENT_OVERLAY))
claimed_paths = sorted({str(p.GetAttribute("segment:sourcePath").Get()) for p in segment_stage.Traverse() if p.GetAttribute("segment:sourcePath") and p.GetAttribute("segment:sourcePath").Get()})
EXCLUDE_PATH = RUN.write_json(RUN.dir("reports") / "claimed_by_segments.json", claimed_paths, role="report")
subtree_code = subtree_assemble.main([
    "--stage", str(REFERENCE_WORK),
    "--spec", str(SUBTREE_SPEC),
    "--out", str(SUBTREE_OVERLAY),
    "--report", str(SUBTREE_REPORT),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--label-instance", LABEL_INSTANCE,
    "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--up-axis", CONTRACT_UP_AXIS,
    "--meters-per-unit", str(CONTRACT_METERS_PER_UNIT),
    "--exclude-paths", str(EXCLUDE_PATH),
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
    "--shading-network", str(SHADING_NETWORK_JSON),
])
SUBTREES = json.loads(SUBTREE_REPORT.read_text(encoding="utf-8"))
RUN.register(SUBTREE_OVERLAY, role="usd")
RUN.register(SUBTREE_REPORT, role="report")
SUBTREE_TABLE = pd.DataFrame([{k: v for k, v in c.items() if k not in ("members", "shading_groups")} for c in SUBTREES["components"]])
SUBTREE_TABLE["at_bar"] = SUBTREE_TABLE["selected"] >= SUBTREE_TABLE["required"]
# a fraction ceiling and the layered-membrane or residual components exist only where the target's spec declares them
if "max_fraction" in SUBTREE_TABLE.columns:
    CEILING_ROWS = SUBTREE_TABLE["max_fraction"].notna()
    SUBTREE_TABLE.loc[CEILING_ROWS, "at_bar"] &= SUBTREE_TABLE.loc[CEILING_ROWS, "fraction"] <= SUBTREE_TABLE.loc[CEILING_ROWS, "max_fraction"]
display(SUBTREE_TABLE)
SUNSHIELD_ROWS = SUBTREE_TABLE.loc[SUBTREE_TABLE["component"] == "sunshield_layers", "selected"]
SUNSHIELD_SELECTED = int(SUNSHIELD_ROWS.iloc[0]) if len(SUNSHIELD_ROWS) else 0
SUNSHIELD_AT_BAR = SUNSHIELD_SELECTED == SUNSHIELD_LAYERS
RESIDUAL_ROWS = SUBTREE_TABLE.loc[SUBTREE_TABLE["component"] == "residual_structure"]
if len(RESIDUAL_ROWS):
    RESIDUAL_FRACTION = float(RESIDUAL_ROWS.iloc[0]["fraction"])
else:
    RESIDUAL_FRACTION = 1.0 - (int(SUBTREE_TABLE["selected"].sum()) + len(claimed_paths)) / max(1, SUBTREES["meshes_measured"] + len(claimed_paths))
    print(f"no residual_structure component declared; residual measured as unclaimed fraction {RESIDUAL_FRACTION:.4f} over {SUBTREES['meshes_measured']} meshes plus {len(claimed_paths)} segment claims")
RESIDUAL_AT_BAR = RESIDUAL_FRACTION <= RESIDUAL_FRACTION_CEILING
SUBTREES_AT_BAR = bool(SUBTREE_TABLE["at_bar"].all())
stage.done("MEASURED" if SUBTREES_AT_BAR and RESIDUAL_AT_BAR else "FAILED", components=len(SUBTREE_TABLE), at_bar=int(SUBTREE_TABLE["at_bar"].sum()), sunshield=f"{SUNSHIELD_SELECTED}/{SUNSHIELD_LAYERS}", residual_fraction=f"{RESIDUAL_FRACTION:.4f} against ceiling {RESIDUAL_FRACTION_CEILING}", meshes_claimed=SUBTREES["claimed"], excluded_by_segments=len(claimed_paths), exit_code=subtree_code)

# %% [markdown]
# ### 7.2 What The Rules Selected
#
# Three views: how many members each component claimed against its floor, where those members sit in the observatory frame, and what share of the measured meshes each component holds against the residual ceiling. The spatial view is what shows a rule selected the right region rather than merely the right count, and the share view is where the decomposition target is read directly.

# %%
# chart the selection per component and the spatial distribution of the claimed members
stage = report.start("SUBTREES FIGURE", components=len(SUBTREE_TABLE))
members = pd.DataFrame([{**m, "component": c["component"]} for c in SUBTREES["components"] for m in c["members"]])
fig, axes = plt.subplots(1, 3, figsize=(16, max(4.6, 0.34 * len(SUBTREE_TABLE))))
positions = np.arange(len(SUBTREE_TABLE))
axes[0].barh(positions - 0.2, SUBTREE_TABLE["required"], height=0.4, label="floor")
axes[0].barh(positions + 0.2, SUBTREE_TABLE["selected"], height=0.4, label="selected")
axes[0].set_yticks(positions)
axes[0].set_yticklabels(SUBTREE_TABLE["component"], fontsize=7)
axes[0].set_xscale("log")
axes[0].set_xlabel("prims (log)")
axes[0].set_title("Selection against the hierarchy floor")
axes[0].legend(fontsize=8)
if not members.empty:
    for name, group in members.groupby("component"):
        axes[1].scatter(group["radius_xy_m"], group["longest_m"], label=name, s=30, alpha=0.8)
    axes[1].set_xlabel("centroid radius in the observatory plane (m)")
    axes[1].set_ylabel("longest extent (m)")
    axes[1].set_yscale("log")
    axes[1].set_title("Where each rule selected")
    axes[1].legend(fontsize=5, ncol=2)
    axes[2].bar(SUBTREE_TABLE["component"], SUBTREE_TABLE["fraction"])
    axes[2].axhline(RESIDUAL_FRACTION_CEILING, color="#ff6b6b", linestyle="--", linewidth=1, label=f"residual ceiling {RESIDUAL_FRACTION_CEILING}")
    axes[2].set_ylabel("share of measured meshes")
    axes[2].set_title(f"{SUBTREES['claimed']} meshes claimed of {SUBTREES['meshes_measured']:,} measured")
    axes[2].tick_params(axis="x", rotation=60, labelsize=6)
    axes[2].legend(fontsize=7)
fig.suptitle(f"Component subtree assembly, {int(SUBTREE_TABLE['at_bar'].sum())}/{len(SUBTREE_TABLE)} components at their floor, residual {RESIDUAL_FRACTION:.4f} against ceiling {RESIDUAL_FRACTION_CEILING}")
figures.publish(fig, RUN.dir("figures") / "subtree_assembly.png", subject="members claimed per component against its floor, and where in the observatory frame each rule selected", sidecar={"run_id": RUN.run_id, "components": [{k: v for k, v in c.items() if k != "members"} for c in SUBTREES["components"]], "claimed": SUBTREES["claimed"], "measured": SUBTREES["meshes_measured"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", components=len(SUBTREE_TABLE), members=len(members), claimed=SUBTREES["claimed"])

# %% [markdown]
# ### 7.3 Flight-Geometry Parts
#
# Where the delivered model is an outreach design rather than the flight one, the target declares its flight-geometry parts as data: claimed meshes that hold several components split into their connected pieces, components rescaled to published dimensions about their mount points, parts the flight design replaces retired, and parts the model lacks authored parametrically. Each part carries its class, its appearance group and the rule that produced it, and a part without a published location is marked approximate in the config. Where the delivered spacecraft body runs wider than the published observatory, a continuous radial field about the barrel axis fits the body aft of the barrel to the published width, and a flight-dimension part mounted there moves with the field instead of deforming. The parts are written into the component-subtree overlay itself, so every stage that composes that overlay sees the flight geometry. The overlay is snapshotted first, so the reconstruction before any flight change stays measurable against the delivered source.

# %%
# apply the target's flight-geometry parts to the rebuilt hierarchy, written into the subtree overlay
stage = report.start("PARAMETRIC PARTS", config=PARAMETRIC_PARTS_CONFIG or "none", splits=len(PARAMETRIC_SETTINGS.get("config", {}).get("splits", [])), parts=len(PARAMETRIC_SETTINGS.get("config", {}).get("parts", [])), rescales=len(PARAMETRIC_SETTINGS.get("config", {}).get("rescales", [])))
PARAMETRIC: dict = {"authored": [], "retired": [], "counts": {}}
# without flight-geometry parts the reconstruction and the rebuilt candidate are the same overlay
RECONSTRUCTION_OVERLAY = RUN.dir("usd") / f"{Path(SUBTREE_OVERLAY_FILE).stem}_reconstruction{Path(SUBTREE_OVERLAY_FILE).suffix}" if PARAMETRIC_SETTINGS else SUBTREE_OVERLAY
if not PARAMETRIC_SETTINGS:
    stage.done("SKIPPED", reason="the target declares no parametric parts")
else:
    PARAMETRIC_SETTINGS_PATH = RUN.write_json(RUN.dir("reports") / "parametric_parts_settings.json", PARAMETRIC_SETTINGS, role="report")
    PARAMETRIC_REPORT = RUN.dir("reports") / "parametric_parts.json"
    shutil.copyfile(SUBTREE_OVERLAY, RECONSTRUCTION_OVERLAY)
    RUN.register(RECONSTRUCTION_OVERLAY, role="usd")
    stage.step(phase="reconstruction_snapshot", overlay=RECONSTRUCTION_OVERLAY.name, bytes=RECONSTRUCTION_OVERLAY.stat().st_size)
    parametric_code = parametric_parts.main(["--source", str(REFERENCE_WORK), "--overlay", str(SEGMENT_OVERLAY), "--overlay", str(SUBTREE_OVERLAY), "--edit", str(SUBTREE_OVERLAY), "--settings", str(PARAMETRIC_SETTINGS_PATH), "--report", str(PARAMETRIC_REPORT), "--up-axis", CONTRACT_UP_AXIS, "--meters-per-unit", str(CONTRACT_METERS_PER_UNIT)])
    PARAMETRIC = json.loads(PARAMETRIC_REPORT.read_text(encoding="utf-8"))
    RUN.register(PARAMETRIC_REPORT, role="report")
    PARAMETRIC_TABLE = pd.DataFrame([{k: row.get(k) for k in ("rule", "class", "prim", "faces", "extent_m", "factor", "measured_m", "target_m", "taper_m", "max_displacement_m")} for row in PARAMETRIC["authored"]])
    display(PARAMETRIC_TABLE)
    for row in PARAMETRIC["authored"]:
        stage.step(rule=row["rule"], prim=row["prim"], extent_m=row.get("extent_m"), factor=row.get("factor"))
    stage.done("AUTHORED" if parametric_code == 0 else "FAILED", **PARAMETRIC["counts"], overlay=SUBTREE_OVERLAY.name, exit_code=parametric_code)

# %% [markdown]
# ### 7.4 Rebuilt Candidate Composition
#
# The rebuilt candidate references the delivered geometry under one prim and overlays the two rebuild layers. A rebuilt prim references a mesh deep inside the source file, which leaves the source copy active in the same place, so the composition layer deactivates every claimed source copy and every declared export artifact at its composed path, binds each rebuilt mesh explicitly, and writes every label in the form the renderer reads. The measured material library belongs to the downstream materials stage, so every binding here resolves to the source material composed under the target prim, and the layer is verified on the composed result before it is accepted.

# %%
# compose the rebuilt candidate, author the composition layer against it, and verify the result it produces
stage = report.start("COMPOSE", target="/World/Target", overlays=2, min_bound=COMPOSE_MIN_BOUND_FRACTION, excluded=len(EXCLUDE_SOURCE_PATHS))
CANDIDATE = RUN.dir("usd") / "rebuilt_candidate.usda"
COMPOSE_LAYER = RUN.dir("usd") / "rebuilt_compose.usda"
COMPOSE_REPORT = RUN.dir("reports") / "scene_compose.json"
REBUILD_OVERLAYS = [SEGMENT_OVERLAY, SUBTREE_OVERLAY]
scene.compose_root(CANDIDATE, source=REFERENCE_WORK, sublayers=REBUILD_OVERLAYS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
compose_code = scene_compose.main([
    "--scene", str(CANDIDATE),
    "--source", str(REFERENCE_WORK),
    "--source-root", str(Usd.Stage.Open(str(REFERENCE_WORK)).GetDefaultPrim().GetPath()),
    "--overlay", str(SEGMENT_OVERLAY),
    "--overlay", str(SUBTREE_OVERLAY),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--label-instance", LABEL_INSTANCE,
    "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
    "--out", str(COMPOSE_LAYER),
    "--report", str(COMPOSE_REPORT),
    "--min-bound-fraction", str(COMPOSE_MIN_BOUND_FRACTION),
])
COMPOSE = json.loads(COMPOSE_REPORT.read_text(encoding="utf-8"))
RUN.register(COMPOSE_LAYER, role="usd")
RUN.register(COMPOSE_REPORT, role="report")
scene.compose_root(CANDIDATE, source=REFERENCE_WORK, sublayers=[COMPOSE_LAYER, *REBUILD_OVERLAYS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
RUN.register(CANDIDATE, role="usd")
# the stage handle is held in a name: a temporary would be freed mid-traversal and expire the range
CANDIDATE_STAGE = Usd.Stage.Open(str(CANDIDATE))
ACTIVE_MESHES = sum(1 for p in CANDIDATE_STAGE.Traverse() if UsdGeom.Mesh(p))
COMPOSE_TABLE = pd.DataFrame([{"kind": kind, "meshes": count} for kind, count in COMPOSE["verification"]["bound_by_kind"].items()])
display(COMPOSE_TABLE)
COMPOSE_AT_BAR = compose_code == 0 and COMPOSE["passed"] and COMPOSE["verification"]["source_copies_active"] == 0
stage.done("MEASURED" if COMPOSE_AT_BAR else "FAILED", claims=COMPOSE["claims"], deactivated=COMPOSE["deactivated_source_copies"], artifacts_deactivated=len(COMPOSE["excluded_composed_paths"]), active_meshes=ACTIVE_MESHES, bound_fraction=COMPOSE["verification"]["bound_fraction"], labels_missing=COMPOSE["verification"]["labels_missing"], exit_code=compose_code)

# %% [markdown]
# #### 7.4.1 The Reconstruction Before The Flight Parts
#
# The geometric fidelity gate asks how closely the reconstruction follows the delivered source, and a flight-geometry change is a departure from the source by design. So the snapshotted overlay is composed into its own reconstruction candidate with its own composition layer: the chamfer gate measures that candidate against the reference, the scale gate measures the flight candidate against the published dimensions, and the distance between the two candidates is reported as the size of the flight changes. A target without flight-geometry parts composes one candidate for both.

# %%
# compose the reconstruction candidate from the snapshot taken before the flight-geometry parts
stage = report.start("RECONSTRUCTION CANDIDATE", flight_parts=bool(PARAMETRIC_SETTINGS), overlay=RECONSTRUCTION_OVERLAY.name)
RECONSTRUCTION_CANDIDATE = CANDIDATE
if not PARAMETRIC_SETTINGS:
    stage.done("SKIPPED", reason="the target declares no flight-geometry parts, so the rebuilt candidate is the reconstruction", candidate=CANDIDATE.name)
else:
    RECONSTRUCTION_CANDIDATE = RUN.dir("usd") / "reconstruction_candidate.usda"
    RECONSTRUCTION_COMPOSE_LAYER = RUN.dir("usd") / "reconstruction_compose.usda"
    RECONSTRUCTION_COMPOSE_REPORT = RUN.dir("reports") / "reconstruction_compose.json"
    scene.compose_root(RECONSTRUCTION_CANDIDATE, source=REFERENCE_WORK, sublayers=[SEGMENT_OVERLAY, RECONSTRUCTION_OVERLAY], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    reconstruction_code = scene_compose.main([
        "--scene", str(RECONSTRUCTION_CANDIDATE), "--source", str(REFERENCE_WORK), "--source-root", str(Usd.Stage.Open(str(REFERENCE_WORK)).GetDefaultPrim().GetPath()),
        "--overlay", str(SEGMENT_OVERLAY), "--overlay", str(RECONSTRUCTION_OVERLAY),
        "--label-attribute", CONTRACT_LABEL_ATTRIBUTE, "--label-instance", LABEL_INSTANCE, "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
        "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS), "--out", str(RECONSTRUCTION_COMPOSE_LAYER), "--report", str(RECONSTRUCTION_COMPOSE_REPORT),
        "--min-bound-fraction", str(COMPOSE_MIN_BOUND_FRACTION),
    ])
    RECONSTRUCTION_COMPOSE = json.loads(RECONSTRUCTION_COMPOSE_REPORT.read_text(encoding="utf-8"))
    scene.compose_root(RECONSTRUCTION_CANDIDATE, source=REFERENCE_WORK, sublayers=[RECONSTRUCTION_COMPOSE_LAYER, SEGMENT_OVERLAY, RECONSTRUCTION_OVERLAY], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    for path, role in ((RECONSTRUCTION_COMPOSE_LAYER, "usd"), (RECONSTRUCTION_COMPOSE_REPORT, "report"), (RECONSTRUCTION_CANDIDATE, "usd")):
        RUN.register(path, role=role)
    RECONSTRUCTION_STAGE = Usd.Stage.Open(str(RECONSTRUCTION_CANDIDATE))
    reconstruction_meshes = sum(1 for p in RECONSTRUCTION_STAGE.Traverse() if UsdGeom.Mesh(p))
    if reconstruction_code != 0 or not RECONSTRUCTION_COMPOSE["passed"]:
        raise RuntimeError(f"the reconstruction candidate did not compose: exit={reconstruction_code} report={RECONSTRUCTION_COMPOSE_REPORT}")
    stage.done("MEASURED", candidate=RECONSTRUCTION_CANDIDATE.name, active_meshes=reconstruction_meshes, flight_meshes=ACTIVE_MESHES, bound_fraction=RECONSTRUCTION_COMPOSE["verification"]["bound_fraction"], exit_code=reconstruction_code)

# %% [markdown]
# ### 7.5 What The Composition Changed
#
# Two views: how many active meshes the candidate now carries by top-level subtree, against the doubled count a naive composition produces, and how each rebuilt mesh found its material. The binding census is the evidence that every rebuilt mesh resolves a material even before the measured library composes over it downstream.

# %%
# chart the active mesh census by subtree and the binding kinds the composition chose
stage = report.start("COMPOSE FIGURE", active=ACTIVE_MESHES)
census = pd.Series([str(p.GetPath()).split("/")[2] for p in CANDIDATE_STAGE.Traverse() if UsdGeom.Mesh(p)]).value_counts()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].barh(census.index, census.values)
axes[0].set_xlabel("active meshes")
axes[0].set_title(f"Active meshes by subtree, {ACTIVE_MESHES:,} total, {COMPOSE['deactivated_source_copies']} source copies switched off")
axes[1].bar(COMPOSE_TABLE["kind"], COMPOSE_TABLE["meshes"], color=[figures.ACCENT if k != "unbound" else "#ff6b6b" for k in COMPOSE_TABLE["kind"]])
axes[1].set_ylabel("rebuilt meshes")
axes[1].set_title(f"Binding source per rebuilt mesh, {COMPOSE['verification']['bound_fraction']:.3f} bound")
fig.suptitle("Rebuilt candidate composition")
figures.publish(fig, RUN.dir("figures") / "scene_composition.png", subject="the active mesh census by subtree after the claimed source copies are deactivated, and the material source each rebuilt mesh binds", sidecar={"run_id": RUN.run_id, "census": census.to_dict(), "bound_by_kind": COMPOSE["verification"]["bound_by_kind"], "per_class": COMPOSE["verification"]["per_class"], "deactivated": COMPOSE["deactivated_source_copies"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", subtrees=len(census), active=ACTIVE_MESHES, kinds=len(COMPOSE_TABLE))

# %% [markdown]
# ## 8. Scale & Frames
#
# ### 8.1 Measured References Against Published Dimensions
#
# Every published reference gates with its declared measurement type on its own component, read from the target's cited reference dimensions file: a per-segment figure measures the median segment, a bracket lies between two ranked extents, and a reference with an explained model deviation scores against its measured expectation while the published gap stays reported beside it. This is the same schema-2 instrument the release gate re-runs on the packaged candidate; running it here catches a mis-scaled rebuild before five more stages spend GPU time on it.

# %%
# measure every cited reference on the composed rebuilt candidate with its declared measurement type
TEL.set_phase("scale_and_frames")
REFERENCE_CONFIG = yaml.safe_load(REFERENCE_DIMENSIONS.read_text(encoding="utf-8"))
if int(REFERENCE_CONFIG.get("schema", 0)) != 2:
    raise ValueError(f"reference_dimensions.yaml declares schema {REFERENCE_CONFIG.get('schema')}, this notebook reads schema 2")
REFERENCES = REFERENCE_CONFIG["references"]
stage = report.start("SCALE", references=len(REFERENCES), tolerance=SCALE_TOLERANCE, source=REFERENCE_DIMENSIONS.name, config_sha=run.sha256_file(REFERENCE_DIMENSIONS)[:16])
CANDIDATE_ENVELOPE = scene.envelope(CANDIDATE_STAGE)
ENVELOPE_RADIUS_M = float(CANDIDATE_ENVELOPE["radius_m"])
COMPONENT_ROOTS = {"observatory": "/World", "whole_observatory": "/World", "primary_mirror_segments": "/World/PrimaryMirror", **{name: rule["prim"] for name, rule in SPEC_DOCUMENT["components"].items()}}
scale_rows, SCALE_SEGMENTS = dimensions.measure_all(CANDIDATE_STAGE, REFERENCES, roots=COMPONENT_ROOTS, tolerance=SCALE_TOLERANCE, exclude_names=scene.NON_GEOMETRY_SCOPES)
for row in scale_rows:
    stage.step(reference=row["reference"], measure=row["measure"], published=row["published_m"], expected=row["expected_m"], within=row["within_tolerance"])
SCALE = pd.DataFrame(scale_rows)
display(SCALE)
SCALE_WITHIN_TOLERANCE = bool(SCALE["within_tolerance"].all()) and len(SCALE) > 0
BEST_FIT_SCALE = dimensions.best_fit_scale(scale_rows)
SCALE_CSV = RUN.write_text(RUN.dir("reports") / "scale_validation.csv", SCALE.to_csv(index=False), role="table")
stage.done("MEASURED", references=len(SCALE), within_tolerance=int(SCALE["within_tolerance"].sum()), deviations_explained=int(SCALE["deviation_explained"].sum()) if len(SCALE) else 0, best_fit_scale=BEST_FIT_SCALE, at_bar=SCALE_WITHIN_TOLERANCE, table=SCALE_CSV.name)

# %% [markdown]
# ### 8.2 Scale Residuals Plotted
#
# Measured against published per reference, and the residual against the tolerance band, so the size of any disagreement is visible rather than asserted.

# %%
# chart each measured reference against its published figure and the tolerance band
stage = report.start("SCALE FIGURE", references=len(SCALE))
plot_rows = SCALE[np.isfinite(SCALE["measured_m"].astype(float))] if len(SCALE) else SCALE
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
positions = np.arange(len(plot_rows))
axes[0].barh(positions - 0.2, plot_rows["published_m"], height=0.4, label="published")
axes[0].barh(positions + 0.2, plot_rows["measured_m"], height=0.4, label="measured")
axes[0].set_yticks(positions)
axes[0].set_yticklabels(plot_rows["reference"])
axes[0].set_xlabel("metres")
axes[0].set_title("Measured against published, per cited reference")
axes[0].legend(fontsize=8)
residuals = (plot_rows["measured_m"].astype(float) - plot_rows["expected_m"].astype(float)) / plot_rows["expected_m"].astype(float)
axes[1].barh(plot_rows["reference"], residuals * 100, color=[figures.ACCENT if ok else "#ff6b6b" for ok in plot_rows["within_tolerance"]])
axes[1].axvspan(-SCALE_TOLERANCE * 100, SCALE_TOLERANCE * 100, alpha=0.15, color=figures.ACCENT, label=f"tolerance {SCALE_TOLERANCE:.0%} (configured)")
axes[1].set_xlabel("residual against expectation (%)")
axes[1].set_title("Residual against the configured tolerance")
axes[1].legend(fontsize=8)
fig.suptitle("Scale validation of the rebuilt candidate")
figures.publish(fig, RUN.dir("figures") / "scale_residuals.png", subject="every cited reference measured on the rebuilt candidate with its declared measurement type, against the configured tolerance", sidecar={"run_id": RUN.run_id, "tolerance": SCALE_TOLERANCE, "rows": SCALE.to_dict(orient="records"), "bounding_radius_m": ENVELOPE_RADIUS_M, "best_fit_scale": BEST_FIT_SCALE}, dpi=FIGURE_DPI)
stage.done("MEASURED", at_bar=SCALE_WITHIN_TOLERANCE, best_fit_scale=BEST_FIT_SCALE)

# %% [markdown]
# ## 9. LOD Candidates
#
# ### 9.1 Generating The Candidates
#
# Candidates by quadric-edge-collapse decimation (pymeshlab), authored as overlays over the composed rebuilt candidate, with the non-negotiable structures held at full resolution at every level. The collapse preserves boundaries and UV seams through the wedge-texcoord variant, so material assignment and texture placement survive coarsening. A candidate that merged the segments would be a different scene rather than a coarser one, so the protected prefixes are checked rather than trusted, every required prefix is counted independently, and a candidate that touched one or protected nothing under a required prefix fails. The render sweep, the noise floor and the working-level decision belong to the render fidelity stage; this stage produces and publishes the candidate layers only.

# %%
# generate the level-of-detail candidates as overlays with the protected subtrees held at full resolution
TEL.set_phase("lod_candidates")
stage = report.start("LOD", target_ratios=",".join(str(r) for r in LOD_TARGET_RATIOS), min_faces=LOD_MIN_FACES, protect=LOD_PROTECT_PATTERNS, require=LOD_REQUIRE_PROTECTED, scene=CANDIDATE.name)
LOD_REPORT = RUN.dir("reports") / "lod_candidates.json"
lod_code = lod_decimate.main([
    "--scene", str(CANDIDATE),
    "--out-dir", str(RUN.dir("lod")),
    "--target-ratios", ",".join(str(r) for r in LOD_TARGET_RATIOS),
    "--min-faces", str(LOD_MIN_FACES),
    "--protect", LOD_PROTECT_PATTERNS,
    "--require-protected", LOD_REQUIRE_PROTECTED,
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--report", str(LOD_REPORT),
])
LOD = json.loads(LOD_REPORT.read_text(encoding="utf-8"))
RUN.register(LOD_REPORT, role="report")
LOD_TABLE = pd.DataFrame(LOD["candidates"])
display(LOD_TABLE[["level", "target_ratio", "faces_before", "faces_after", "face_ratio", "points_after", "meshes_decimated", "protected_meshes", "bytes"]])
LOD_PRESERVED = lod_code == 0 and all(not c["uv_failures"] and not c["protected_touched"] and not c["required_protected_missing"] for c in LOD["candidates"])
stage.done("MEASURED" if LOD_PRESERVED else "FAILED", candidates=len(LOD_TABLE), preserved=LOD_PRESERVED, protected=int(LOD_TABLE["protected_meshes"].iloc[0]), coarsest_ratio=float(LOD_TABLE["face_ratio"].min()), finest_ratio=float(LOD_TABLE["face_ratio"].max()), exit_code=lod_code)

# %% [markdown]
# ### 9.2 The Compute Side Of The Curve
#
# The fidelity axis needs renders, which the render fidelity stage takes. The compute axis does not: face count, point count and overlay size are properties of the candidate on disk. Plot what is measurable now, so the curve has half its axes before the sweep opens downstream.

# %%
# chart the geometric cost of each candidate, the half of the curve that needs no device
stage = report.start("LOD FIGURE", candidates=len(LOD_TABLE))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
axes[0].plot(LOD_TABLE["target_ratio"], LOD_TABLE["faces_after"], marker="o", label="after decimation")
axes[0].axhline(LOD_TABLE["faces_before"].iloc[0], linestyle="--", color="#e5c07b", label=f"reference {LOD_TABLE['faces_before'].iloc[0]:,} faces")
axes[0].set_xlabel("target face ratio")
axes[0].set_ylabel("faces")
axes[0].set_title("Face count per candidate")
axes[0].legend(fontsize=8)
axes[1].plot(LOD_TABLE["target_ratio"], LOD_TABLE["face_ratio"], marker="o", label="faces")
axes[1].plot(LOD_TABLE["target_ratio"], LOD_TABLE["point_ratio"], marker="s", label="points")
axes[1].set_xlabel("target face ratio")
axes[1].set_ylabel("fraction of the reference")
axes[1].set_title("Retention against the reference")
axes[1].legend(fontsize=8)
axes[2].plot(LOD_TABLE["faces_after"], LOD_TABLE["bytes"] / 2**20, marker="o")
axes[2].set_xlabel("faces")
axes[2].set_ylabel("overlay size (MiB)")
axes[2].set_title("On-disk cost against geometry")
fig.suptitle(f"Level-of-detail candidates, {len(LOD_TABLE)} levels from {LOD_TABLE['faces_before'].iloc[0]:,} reference faces")
figures.publish(fig, RUN.dir("figures") / "lod_candidates.png", subject="face count, retention and on-disk cost per level-of-detail candidate, the compute axis of the fidelity curve", sidecar={"run_id": RUN.run_id, "candidates": LOD["candidates"], "target_ratios": LOD_TARGET_RATIOS}, dpi=FIGURE_DPI)
stage.done("MEASURED", candidates=len(LOD_TABLE), face_span=f"{LOD_TABLE['faces_after'].min():,}-{LOD_TABLE['faces_after'].max():,}", mib_span=f"{LOD_TABLE['bytes'].min() / 2**20:.1f}-{LOD_TABLE['bytes'].max() / 2**20:.1f}")

# %% [markdown]
# ## 10. Geometry Metrics
#
# ### 10.1 Budget & The Comparison Set
#
# NVIDIA Warp mesh queries measure what an image cannot: sampled point-to-surface distance in both directions, the chamfer distance as the sum of the directional means, and the F-score at physical tolerances. The comparison set covers the reconstruction end to end: the reconstruction candidate against the reference export with the contract's declared exclusions removed, the raw import against the same reference, every candidate level against the scene it decimated, and, where the target declares flight-geometry parts, the flight candidate against the reconstruction, which measures the size of the flight changes and is reported rather than gated. The queries run on the allocation device, and a missing CUDA device fails the stage rather than degrading to a CPU result presented as GPU evidence.

# %%
# assemble the comparison plan and assert the budget before building any BVH
TEL.set_phase("geometry_metrics")
stage = report.start("GEOMETRY METRICS PLAN", samples=GEOMETRY_METRICS_SAMPLES, tolerances_m=",".join(f"{t:g}" for t in GEOMETRY_TOLERANCES_M), required_mib=GEOMETRY_METRICS_REQUIRED_MIB)
GEOMETRY_MAX_DISTANCE_M = ENVELOPE_RADIUS_M * GEOMETRY_MAX_DISTANCE_FACTOR
REFERENCE_EXCLUDES = tuple(EXCLUDE_SOURCE_PATHS)
COMPARISON_PLAN = [
    {"comparison": "rebuilt_vs_reference", "candidate": RECONSTRUCTION_CANDIDATE, "reference": REFERENCE_WORK, "present": RECONSTRUCTION_CANDIDATE.exists()},
    {"comparison": "raw_vs_reference", "candidate": RAW_ALIGNED, "reference": REFERENCE_WORK, "present": RAW_ALIGNED.exists()},
]
if RECONSTRUCTION_CANDIDATE != CANDIDATE:
    COMPARISON_PLAN.append({"comparison": "flight_vs_reconstruction", "candidate": CANDIDATE, "reference": RECONSTRUCTION_CANDIDATE, "present": CANDIDATE.exists() and RECONSTRUCTION_CANDIDATE.exists()})
for lod_candidate in LOD["candidates"]:
    lod_scene, lod_source = Path(lod_candidate["scene"]), Path(lod_candidate["source_scene"])
    COMPARISON_PLAN.append({"comparison": f"{lod_candidate['level']}_vs_source", "candidate": lod_scene, "reference": lod_source, "present": lod_scene.exists() and lod_source.exists()})
for row in COMPARISON_PLAN:
    stage.step(comparison=row["comparison"], present=row["present"])
display(pd.DataFrame([{**row, "candidate": Path(row["candidate"]).name, "reference": Path(row["reference"]).name} for row in COMPARISON_PLAN]))
METRICS_BLOCKER = ""
try:
    allocation.require(GRANTED, GEOMETRY_METRICS_REQUIRED_MIB, what=f"the {len(COMPARISON_PLAN)}-comparison warp metrics set at {GEOMETRY_METRICS_SAMPLES:,} samples per direction")
except allocation.AllocationError as exc:
    METRICS_BLOCKER = str(exc)
METRICS_CAN_RUN = not METRICS_BLOCKER
stage.done("MEASURED" if METRICS_CAN_RUN else "BLOCKED", comparisons=len(COMPARISON_PLAN), inputs_missing=sum(1 for row in COMPARISON_PLAN if not row["present"]), max_distance_m=round(GEOMETRY_MAX_DISTANCE_M, 2), blocker=METRICS_BLOCKER or "none")

# %% [markdown]
# ### 10.2 Measuring
#
# Gather each stage's renderable meshes into a world-space triangle soup, sample every surface area-weighted under the project seed, and query the opposite surface's BVH for the nearest point on the device. Both directions matter: candidate-to-reference measures error the candidate adds, reference-to-candidate measures geometry the candidate is missing, and neither alone would catch a rebuild that dropped a component.

# %%
# run every present comparison on the allocation device and table the results
stage = report.start("GEOMETRY METRICS", comparisons=len(COMPARISON_PLAN), samples=GEOMETRY_METRICS_SAMPLES, seed=run.PROJECT_SEED)
GEOMETRY_RESULTS: list[dict[str, object]] = []
SURFACES: dict[tuple[str, tuple[str, ...]], geometry_metrics.Surface] = {}
METRICS_TABLE = pd.DataFrame()
METRICS_MEASURED = False
METRICS_JSON = RUN.dir("reports") / "geometry_metrics.json"
REBUILT_CHAMFER_M = float("nan")
REBUILT_AT_BAR = False
if not METRICS_CAN_RUN:
    report.blocked("GEOMETRY METRICS", "allocation_insufficient", required_mib=GEOMETRY_METRICS_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=METRICS_BLOCKER)
    stage.done("BLOCKED", blocker=METRICS_BLOCKER)
else:
    DEVICE = geometry_metrics.require_cuda()
    for row in COMPARISON_PLAN:
        if not row["present"]:
            report.blocked("GEOMETRY METRICS", "comparison_input_absent", comparison=row["comparison"], candidate=str(row["candidate"]), reference=str(row["reference"]))
            continue
        reference_prefixes = REFERENCE_EXCLUDES if row["reference"] == REFERENCE_WORK else ()
        for surface_path, surface_prefixes in ((row["candidate"], ()), (row["reference"], reference_prefixes)):
            surface_key = (str(surface_path), surface_prefixes)
            if surface_key not in SURFACES:
                SURFACES[surface_key] = geometry_metrics.gather_surface(surface_path, exclude_prefixes=surface_prefixes)
        result = geometry_metrics.compare(SURFACES[(str(row["candidate"]), ())], SURFACES[(str(row["reference"]), reference_prefixes)], samples=GEOMETRY_METRICS_SAMPLES, tolerances_m=GEOMETRY_TOLERANCES_M, seed=run.PROJECT_SEED, device=DEVICE, max_distance=GEOMETRY_MAX_DISTANCE_M)
        GEOMETRY_RESULTS.append({"comparison": row["comparison"], **result})
        stage.step(comparison=row["comparison"], chamfer_m=round(result["chamfer_m"], 6), fscore_finest=round(result["fscores"][0]["fscore"], 4))
    METRICS_MEASURED = len(GEOMETRY_RESULTS) > 0
    if not METRICS_MEASURED:
        stage.done("BLOCKED", reason="no comparison had both inputs on disk; sections 5, 7 and 9 publish them")
    else:
        METRICS_TABLE = pd.DataFrame([{"comparison": r["comparison"], "candidate_tris": r["candidate_triangles"], "reference_tris": r["reference_triangles"], "chamfer_m": r["chamfer_m"], "hausdorff_sampled_m": r["hausdorff_sampled_m"], "to_ref_mean_m": r["to_reference"]["mean_m"], "to_ref_p95_m": r["to_reference"]["p95_m"], "to_cand_mean_m": r["to_candidate"]["mean_m"], "to_cand_p95_m": r["to_candidate"]["p95_m"], **{f"fscore_{score['tolerance_m']:g}m": score["fscore"] for score in r["fscores"]}, "elapsed_s": r["elapsed_s"]} for r in GEOMETRY_RESULTS])
        display(METRICS_TABLE)
        METRICS_CSV = RUN.write_text(RUN.dir("reports") / "geometry_metrics.csv", METRICS_TABLE.to_csv(index=False), role="table")
        METRICS_JSON = RUN.write_json(METRICS_JSON, {"samples": GEOMETRY_METRICS_SAMPLES, "tolerances_m": GEOMETRY_TOLERANCES_M, "seed": run.PROJECT_SEED, "max_distance_m": GEOMETRY_MAX_DISTANCE_M, "device": DEVICE.alias, "chamfer_ceiling_m": GEOMETRY_CHAMFER_CEILING_M, "results": GEOMETRY_RESULTS}, role="report")
        rebuilt_rows = METRICS_TABLE.loc[METRICS_TABLE["comparison"] == "rebuilt_vs_reference", "chamfer_m"]
        REBUILT_CHAMFER_M = float(rebuilt_rows.iloc[0]) if len(rebuilt_rows) else float("nan")
        REBUILT_AT_BAR = bool(len(rebuilt_rows)) and REBUILT_CHAMFER_M <= GEOMETRY_CHAMFER_CEILING_M
        stage.done("MEASURED", comparisons=len(GEOMETRY_RESULTS), rebuilt_chamfer_m=round(REBUILT_CHAMFER_M, 6), ceiling_m=GEOMETRY_CHAMFER_CEILING_M, rebuilt_at_bar=REBUILT_AT_BAR, device=DEVICE.alias)

# %% [markdown]
# ### 10.3 The Metrics
#
# Chart the chamfer distance per comparison against the acceptance ceiling and the F-score against tolerance per comparison, so the geometric cost of every candidate level sits on the same axes as the reconstruction error itself. Where the metrics did not run the stage says so and names the blocker.

# %%
# plot chamfer per comparison and the F-score against tolerance
stage = report.start("GEOMETRY METRICS FIGURE", measured=METRICS_MEASURED, comparisons=len(GEOMETRY_RESULTS))
if METRICS_MEASURED:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.2, 0.55 * len(METRICS_TABLE))))
    axes[0].barh(METRICS_TABLE["comparison"], METRICS_TABLE["chamfer_m"], color=figures.ACCENT)
    axes[0].axvline(GEOMETRY_CHAMFER_CEILING_M, color="#ff6b6b", linestyle="--", label=f"rebuilt ceiling {GEOMETRY_CHAMFER_CEILING_M:g} m")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("chamfer distance (m, log)")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"Chamfer per comparison, {GEOMETRY_METRICS_SAMPLES:,} samples per direction")
    for entry in GEOMETRY_RESULTS:
        axes[1].plot([score["tolerance_m"] for score in entry["fscores"]], [score["fscore"] for score in entry["fscores"]], marker="o", label=entry["comparison"])
    axes[1].set_xscale("log")
    axes[1].set_xlabel("tolerance (m, log)")
    axes[1].set_ylabel("F-score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)
    axes[1].set_title("F-score against physical tolerance")
    figures.publish(fig, RUN.dir("figures") / "geometry_metrics.png", subject="warp-measured chamfer distance per comparison against the ceiling, and F-score against tolerance for raw, rebuilt and every candidate level", sidecar={"run_id": RUN.run_id, "device": GEOMETRY_RESULTS[0]["device"], "samples": GEOMETRY_METRICS_SAMPLES, "chamfer_ceiling_m": GEOMETRY_CHAMFER_CEILING_M, "table": METRICS_TABLE.to_dict(orient="records")}, dpi=FIGURE_DPI)
    stage.done("MEASURED", comparisons=len(GEOMETRY_RESULTS), rebuilt_chamfer_m=round(REBUILT_CHAMFER_M, 6))
else:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.text(0.5, 0.5, f"nothing to show:\n{METRICS_BLOCKER or 'no comparison had both inputs on disk'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_title("Geometry metrics did not run")
    figures.publish(fig, RUN.dir("figures") / "geometry_metrics.png", subject="the geometry metrics stage did not run, shown with its blocker", sidecar={"run_id": RUN.run_id, "measured": False, "blocker": METRICS_BLOCKER or "inputs absent"}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="nothing to show: the metrics did not run, so there is no distance or F-score to plot")

# %% [markdown]
# ### 10.4 Geometry Error Heatmap
#
# Numbers alone hide where error lives, so the evidence paints it on the asset. Sample every surface area-weighted, query the other surface's bounding-volume hierarchy with NVIDIA Warp for the nearest point, and colour each sample by that distance on one shared scale. The first panel reads the rebuilt candidate against the delivered export, and the remaining panels read each candidate level against the candidate it decimates, showing where every level spends its error budget.

# %%
# sample each surface and measure the per-sample nearest-surface distance with warp on the allocation device
TEL.set_phase("geometry_error_heatmap")
stage = report.start("GEOMETRY HEATMAP", samples=GEOMETRY_HEATMAP_SAMPLES, comparisons=1 + len(LOD["candidates"]), ceiling_m=GEOMETRY_HEATMAP_CEILING_M, required_mib=GEOMETRY_METRICS_REQUIRED_MIB)
HEATMAP_BLOCKER = ""
try:
    allocation.require(GRANTED, GEOMETRY_METRICS_REQUIRED_MIB, what=f"the {1 + len(LOD['candidates'])}-panel warp geometry-error heatmap at {GEOMETRY_HEATMAP_SAMPLES:,} samples")
except allocation.AllocationError as exc:
    HEATMAP_BLOCKER = str(exc)
HEATMAP_ROWS: list[dict] = []
HEATMAP_MEASURED = False
if HEATMAP_BLOCKER:
    report.blocked("GEOMETRY HEATMAP", "allocation_insufficient", required_mib=GEOMETRY_METRICS_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=HEATMAP_BLOCKER)
    stage.done("BLOCKED", blocker=HEATMAP_BLOCKER)
else:
    HEATMAP_DEVICE = geometry_metrics.require_cuda()
    CANDIDATE_SURFACE = SURFACES.get((str(CANDIDATE), ())) or geometry_metrics.gather_surface(CANDIDATE)
    REFERENCE_SURFACE = SURFACES.get((str(REFERENCE_WORK), REFERENCE_EXCLUDES)) or geometry_metrics.gather_surface(REFERENCE_WORK, exclude_prefixes=REFERENCE_EXCLUDES)
    CANDIDATE_MESH = geometry_metrics.build_mesh(CANDIDATE_SURFACE, HEATMAP_DEVICE)
    HEATMAP_PLAN = [("candidate_vs_reference", CANDIDATE_SURFACE, geometry_metrics.build_mesh(REFERENCE_SURFACE, HEATMAP_DEVICE))]
    HEATMAP_PLAN += [(f"{c['level']}_vs_candidate", geometry_metrics.gather_surface(c["scene"]), CANDIDATE_MESH) for c in LOD["candidates"]]
    for name, surface, mesh in HEATMAP_PLAN:
        points = geometry_metrics.sample_points(surface, GEOMETRY_HEATMAP_SAMPLES, run.PROJECT_SEED)
        distances = geometry_metrics.directed_distances(points, mesh, device=HEATMAP_DEVICE, max_distance=GEOMETRY_MAX_DISTANCE_M)
        HEATMAP_ROWS.append({"comparison": name, "points": points, "distances": distances, "samples": int(len(distances)), "triangles": surface.triangle_count, "mean_m": float(distances.mean()), "p95_m": float(np.percentile(distances, 95)), "p99_m": float(np.percentile(distances, 99)), "max_m": float(distances.max()), "over_ceiling_fraction": float((distances > GEOMETRY_HEATMAP_CEILING_M).mean())})
        stage.step(comparison=name, triangles=surface.triangle_count, mean_mm=round(HEATMAP_ROWS[-1]["mean_m"] * 1000, 3), p99_mm=round(HEATMAP_ROWS[-1]["p99_m"] * 1000, 2), over_ceiling=round(HEATMAP_ROWS[-1]["over_ceiling_fraction"], 5))
    HEATMAP_MEASURED = True
    HEATMAP_TABLE = pd.DataFrame([{k: v for k, v in row.items() if k not in ("points", "distances")} for row in HEATMAP_ROWS])
    HEATMAP_CSV = RUN.write_text(RUN.dir("reports") / "geometry_error_heatmap.csv", HEATMAP_TABLE.to_csv(index=False), role="table")
    display(HEATMAP_TABLE)
    stage.done("MEASURED", comparisons=len(HEATMAP_ROWS), device=HEATMAP_DEVICE.alias, max_distance_m=round(GEOMETRY_MAX_DISTANCE_M, 2), table=HEATMAP_CSV.name)

# %% [markdown]
# #### 10.4.1 The Error Painted On The Asset
#
# One 3D panel per comparison, every sample coloured by nearest-surface distance on one shared scale, the largest errors drawn last so they stay visible over the near-zero bulk.

# %%
# one 3D panel per comparison, every sample coloured by nearest-surface distance on one shared scale
stage = report.start("GEOMETRY HEATMAP FIGURE", comparisons=len(HEATMAP_ROWS), ceiling_m=GEOMETRY_HEATMAP_CEILING_M)
if not HEATMAP_MEASURED:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.text(0.5, 0.5, f"nothing to show:\n{HEATMAP_BLOCKER or 'no comparison measured'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_xticks([])
    ax.set_yticks([])
    figures.publish(fig, RUN.dir("figures") / "geometry_error_heatmap.png", subject="the geometry-error heatmap, empty because the warp comparison did not run", sidecar={"run_id": RUN.run_id, "blocker": HEATMAP_BLOCKER}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason=HEATMAP_BLOCKER or "no comparison measured")
else:
    fig = plt.figure(figsize=(5.4 * len(HEATMAP_ROWS), 5.8))
    for index, row in enumerate(HEATMAP_ROWS, start=1):
        ax3d = fig.add_subplot(1, len(HEATMAP_ROWS), index, projection="3d")
        # draw the largest errors last so they stay visible over the near-zero bulk
        order = np.argsort(row["distances"])
        scatter = ax3d.scatter(row["points"][order, 0], row["points"][order, 1], row["points"][order, 2], c=np.minimum(row["distances"][order], GEOMETRY_HEATMAP_CEILING_M), s=0.4, cmap="magma", vmin=0.0, vmax=GEOMETRY_HEATMAP_CEILING_M, linewidths=0)
        ax3d.set_box_aspect(tuple(row["points"].max(axis=0) - row["points"].min(axis=0)))
        ax3d.set_xlabel("X (m)", fontsize=8)
        ax3d.set_ylabel("Y (m)", fontsize=8)
        ax3d.set_zlabel("Z (m)", fontsize=8)
        ax3d.set_title(f"{row['comparison']}\nmean {row['mean_m'] * 1000:.2f} mm, p99 {row['p99_m'] * 1000:.1f} mm, over ceiling {row['over_ceiling_fraction']:.2%}", fontsize=9)
        stage.step(panel=index, of=len(HEATMAP_ROWS), comparison=row["comparison"], p99_mm=round(row["p99_m"] * 1000, 2))
    fig.colorbar(scatter, ax=fig.axes, shrink=0.6, label=f"nearest-surface distance (m), capped at {GEOMETRY_HEATMAP_CEILING_M}")
    fig.suptitle(f"Geometry error painted on the asset, {GEOMETRY_HEATMAP_SAMPLES:,} warp-queried samples per panel on {HEATMAP_DEVICE.name}")
    figures.publish(fig, RUN.dir("figures") / "geometry_error_heatmap.png", subject="per-sample nearest-surface distance painted on the rebuilt candidate against the delivered export and on every candidate level against the candidate", sidecar={"run_id": RUN.run_id, "records": HEATMAP_TABLE.to_dict(orient="records"), "samples": GEOMETRY_HEATMAP_SAMPLES, "ceiling_m": GEOMETRY_HEATMAP_CEILING_M, "max_distance_m": GEOMETRY_MAX_DISTANCE_M, "device": HEATMAP_DEVICE.alias, "seed": run.PROJECT_SEED}, dpi=FIGURE_DPI)
    stage.done("MEASURED", panels=len(HEATMAP_ROWS), ceiling_m=GEOMETRY_HEATMAP_CEILING_M)

# %% [markdown]
# ## 11. Acceptance & Close-Out
#
# ### 11.1 Acceptance Criteria
#
# The protocol names one criterion per metric, each scored here from a measurement made above, with the artifact that carries the evidence named. A criterion nobody could measure is recorded blocked rather than passed, and a blocked criterion keeps the stage from being green.

# %%
# score every geometry_rebuild_v1 criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", stage_id=EXPERIMENT, criteria=8)
sun_state = "present" if SCENE_READY else f"missing_upstream:{UPSTREAM_ENVIRONMENT}"
ACCEPT.record("GEO-01", "Every declared stage input is present and manifested, and the sha256 spot check over the raw tree re-hashes cleanly", passed=INPUTS_COMPLETE and INTEGRITY_CLEAN, measured=f"inputs={len(COVERAGE)} present={int(COVERAGE['exists'].sum())} manifested={int(COVERAGE['in_manifest'].sum())} spot_checked={len(INTEGRITY)} clean={INTEGRITY_CLEAN}", evidence=str(CORPUS_AUDIT_PATH))
ACCEPT.record("GEO-02", "The canonical camera rig derives from the measured reference envelope and publishes its cameras layer and views JSON", passed=rig_code == 0 and len(RIG["views"]) > 0 and all(p.exists() for p in PUBLISHED_RIG), measured=f"cameras={len(RIG['views'])} envelope_radius_m={RIG['envelope']['radius_m']:.3f} published={','.join(p.name for p in PUBLISHED_RIG)}", evidence=str(RIG_REPORT_PATH))
ACCEPT.record("GEO-03", "The raw GLB converts to OpenUSD, aligns to the reference envelope within tolerance, and both stages render through the canonical rig", passed=None if (not RAW_CAN_RUN or SUN_BLOCKER) else bool(RAW_IMPORT_OK and ALIGNMENT_OK and PAIR_COMPLETE), measured=( f"raw_import={RAW_IMPORT_STATUS} radius_residual={ALIGNMENT['radius_residual']:.4f} extent_residual={ALIGNMENT['extent_residual']:.4f} rotate_x_deg={ALIGNMENT['rotate_x_deg']:g} tolerance={RAW_ALIGN_TOLERANCE:.4f} reference={FIRSTLOOK_STATUS['reference']} raw_import_render={FIRSTLOOK_STATUS['raw_import']} sun={sun_state}" if ALIGNMENT else f"raw_import={RAW_IMPORT_STATUS} blocker={RAW_BLOCKER or SUN_BLOCKER or 'conversion did not produce a stage'}" ), evidence=str(RUN.dir("figures") / "firstlook_pair.png"))
ACCEPT.record("GEO-04", "The configured count of primary mirror segments extracts as individually named posable prims", passed=SEGMENTS_AT_BAR, measured=f"selected={SEGMENTS['selected']}/{PRIMARY_MIRROR_SEGMENTS} from {SEGMENTS['plates_matching_span']} plates matching the span", evidence=str(SEGMENT_REPORT))
ACCEPT.record("GEO-05", "The sunshield layers exist as separate labelled meshes, every component subtree meets its floor, the residual stays below its ceiling, and the composed candidate retires every claimed source copy", passed=SUNSHIELD_AT_BAR and SUBTREES_AT_BAR and RESIDUAL_AT_BAR and COMPOSE_AT_BAR, measured=f"sunshield={SUNSHIELD_SELECTED}/{SUNSHIELD_LAYERS} components_at_bar={int(SUBTREE_TABLE['at_bar'].sum())}/{len(SUBTREE_TABLE)} meshes_claimed={SUBTREES['claimed']} residual_fraction={RESIDUAL_FRACTION:.4f} ceiling={RESIDUAL_FRACTION_CEILING} compose_bound={COMPOSE['verification']['bound_fraction']:.3f}", evidence=str(SUBTREE_REPORT))
ACCEPT.record("GEO-06", "Every cited reference dimension measures within the scale tolerance of its expectation on the rebuilt candidate, with model deviations explained rather than excused", passed=SCALE_WITHIN_TOLERANCE, measured=f"references={len(SCALE)} within_tolerance={int(SCALE['within_tolerance'].sum())}/{len(SCALE)} deviations_explained={int(SCALE['deviation_explained'].sum()) if len(SCALE) else 0} best_fit_scale={BEST_FIT_SCALE:.4f} tolerance={SCALE_TOLERANCE}", evidence=str(SCALE_CSV))
ACCEPT.record("GEO-07", "LOD candidates preserve UVs and keep the non-negotiable structures labelled and untouched at every level", passed=LOD_PRESERVED, measured=f"candidates={len(LOD_TABLE)} protected_meshes={int(LOD_TABLE['protected_meshes'].iloc[0])} protected_touched=0 uv_failures=0 face_ratio={LOD_TABLE['face_ratio'].min():.3f}-{LOD_TABLE['face_ratio'].max():.3f}", evidence=str(LOD_REPORT))
ACCEPT.record("GEO-08", "Warp geometry metrics run on the allocation device across raw, rebuilt and every candidate level, and the reconstruction-versus-reference chamfer, taken before any flight-geometry part, stays below its ceiling; the flight changes are reported as flight_vs_reconstruction and scored against the published dimensions by GEO-06", passed=None if (not METRICS_CAN_RUN or not RAW_CAN_RUN) else (METRICS_MEASURED and all(row["present"] for row in COMPARISON_PLAN) and REBUILT_AT_BAR), measured=( f"comparisons={len(GEOMETRY_RESULTS)}/{len(COMPARISON_PLAN)} rebuilt_chamfer_m={REBUILT_CHAMFER_M:.6f} ceiling_m={GEOMETRY_CHAMFER_CEILING_M} flight_chamfer_m={next((r['chamfer_m'] for r in GEOMETRY_RESULTS if r['comparison'] == 'flight_vs_reconstruction'), float('nan')):.6f} samples={GEOMETRY_METRICS_SAMPLES} device={GEOMETRY_RESULTS[0]['device']}" if METRICS_MEASURED else f"unmeasured: {METRICS_BLOCKER or RAW_BLOCKER or 'no comparison had both inputs on disk'}" ), evidence=str(METRICS_JSON) if METRICS_MEASURED else "none")
ACCEPTANCE_TABLE = ACCEPT.frame()
display(ACCEPTANCE_TABLE)
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 11.2 Acceptance Figure
#
# One view of where the stage stands, so the verdict is legible without reading the table.

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPTANCE_TABLE))
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(11, max(2.8, 0.62 * len(ACCEPTANCE_TABLE))))
ax.barh(ACCEPTANCE_TABLE["id"], [1] * len(ACCEPTANCE_TABLE), color=[palette[v] for v in ACCEPTANCE_TABLE["verdict"]])
for position, (_, row) in enumerate(ACCEPTANCE_TABLE.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:76]}", va="center", fontsize=8, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{EXPERIMENT} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every geometry_rebuild_v1 acceptance criterion", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 11.3 Published Interface
#
# The rebuilt layers leave this stage twice: once into this run's `interface/` tree, which is where a downstream stage's `run.Run.latest` lookup reads them, and once into the attempt interface, the published copy a reader opens. Every deployed copy is byte-verified against the run copy, because an edit that stays in a run directory changes nothing for anyone else. The rig published in section 4 and the raw import package published in section 5 already follow the same rule.

# %%
# install the rebuilt layers at both interface trees and verify the deployed bytes
stage = report.start("PUBLISH", run_interface=RUN.dir("interface"), destination=INTERFACE_DIR)
REBUILD_PRODUCTS = [SEGMENT_OVERLAY, SUBTREE_OVERLAY, COMPOSE_LAYER, CANDIDATE, LOD_REPORT]
LOD_FILES = sorted(RUN.dir("lod").glob("*.usda"))
published_rows = []
for index, source in enumerate((*REBUILD_PRODUCTS, *LOD_FILES), start=1):
    subdir = "lod" if source.parent == RUN.dir("lod") else ""
    for root in (RUN.dir("interface"), INTERFACE_DIR):
        deployed = renderstage.publish_layer(source, (root / subdir if subdir else root) / source.name)
    published_rows.append({"artifact": f"{subdir}/{source.name}" if subdir else source.name, "bytes": deployed.stat().st_size, "destinations": 2})
    stage.step(artifact=source.name, file=index, of=len(REBUILD_PRODUCTS) + len(LOD_FILES))
PUBLISHED = pd.DataFrame(published_rows)
display(PUBLISHED)
stage.done("AUTHORED", published=len(PUBLISHED), lod_files=len(LOD_FILES), destination=INTERFACE_DIR)

# %% [markdown]
# ### 11.4 Run Manifest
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
# ### 11.5 Compute Usage
#
# What the stage cost on this host, sampled throughout rather than estimated afterwards. The raw conversion, the first-look renders and the Warp queries are the stages that read a device, so the GPU series should rise in those phases and stay flat everywhere else.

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
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "interval_s": TELEMETRY_INTERVAL_S, "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mib": TEL.peak_gpu_mib(), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    display(COMPUTE.describe().loc[["mean", "max"]][["cpu_pct", "ram_used_gib", "gpu_util_pct", "gpu_mem_mib"]])
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()), peak_gpu_mib=TEL.peak_gpu_mib())

# %% [markdown]
# #### 11.5.1 Per-Stage Timing, VRAM & NVTX Ranges
#
# The plot shows the shape of the stage; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM. The NVTX table combines the named range statistics every container render step measured on its own clock, so stage load, render, readback and encode carry counts and spread whether or not a profiler was attached.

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
# ### 11.6 Run Summary
#
# What is true now that was not before, the artifacts a reader should open first, and the restart point.

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "attempt": ATTEMPT["attempt_id"],
    "protocol": ATTEMPT["protocol"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "corpus_inputs": len(COVERAGE),
    "integrity_checked": len(INTEGRITY),
    "integrity_clean": INTEGRITY_CLEAN,
    "reference_prims": TOTAL_PRIMS,
    "reference_unresolved_references": STAGE_UNRESOLVED,
    "rig_cameras": len(RIG["views"]),
    "raw_import_status": RAW_IMPORT_STATUS,
    "raw_alignment_radius_residual": ALIGNMENT.get("radius_residual"),
    "sun_upstream": UPSTREAM_ENVIRONMENT,
    "sun_blocker": SUN_BLOCKER or "none",
    "firstlook_reference": FIRSTLOOK_STATUS["reference"],
    "firstlook_raw_import": FIRSTLOOK_STATUS["raw_import"],
    "segments_extracted": SEGMENTS["selected"],
    "sunshield_layers": SUNSHIELD_SELECTED,
    "components_at_bar": int(SUBTREE_TABLE["at_bar"].sum()),
    "residual_fraction": RESIDUAL_FRACTION,
    "active_meshes": ACTIVE_MESHES,
    "compose_bound_fraction": COMPOSE["verification"]["bound_fraction"],
    "scale_within_tolerance": SCALE_WITHIN_TOLERANCE,
    "lod_candidates": len(LOD_TABLE),
    "lod_face_ratios": LOD_TABLE["face_ratio"].tolist(),
    "geometry_metrics_measured": METRICS_MEASURED,
    "rebuilt_chamfer_m": REBUILT_CHAMFER_M if METRICS_MEASURED else None,
    "heatmap_measured": HEATMAP_MEASURED,
    "mlflow": TRACKER.state(),
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 11.7 Feeds Into
#
# `measured_materials_v1` consumes the aligned raw import package, the component subtrees and the canonical rig from this run's interface tree. `labels_and_zones_v1` builds on the same rebuilt hierarchy. `validation_renders_v1` consumes the level-of-detail candidate layers for its render sweep, noise floor and working-level decision.
