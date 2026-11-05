# %% [markdown]
# # Labels And Zones V1: Semantics, Zones & Label Coverage
#
# Digital Twin, study `semantics_zones_anomalies`, experiment `labels_and_zones_v1`, adapted from the frozen weeks 1, 2 and 4 notebooks pinned under `archive/m2_weeks_01_06/`.
#
# This experiment carries the proven method under the study identity: the week 1 taxonomy work becomes a validation of the tracked target vocabulary against the component specification, the week 2 semantics and zone authoring lands the class vocabulary and the envelope-derived safety shells as prims, the week 2 validator gating runs the structural contract check and the NVIDIA Asset Validator against the frozen contract, and the week 4 labels, composition and coverage work promotes the vocabulary to labels v1, composes the full hierarchy from the upstream rebuild and material layers, and scores label coverage on the masks the renderer actually produces.
#
# Upstream products come from the newest green sibling runs under this attempt: `geometry_rebuild_v1` supplies the segment and component overlays and the canonical camera rig, and `measured_materials_v1` supplies the textured library and the measured material layer. The frozen contract at `interface/v1/scene_contract_v1.yaml` is consumed as published and never re-authored.
#
# Every input is read from the raw corpus, the tracked configuration, or an upstream run; every output lands under this run's directory, is registered with its sha256, and the published layers deploy to the attempt interface with their deployed bytes verified.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Taxonomy Validation](#3-taxonomy-validation)
# - [4. Semantics Layer & Zones](#4-semantics-layer--zones)
# - [5. Contract & Validator Gates](#5-contract--validator-gates)
# - [6. Composition & Labels V1](#6-composition--labels-v1)
# - [7. Label Coverage On Renderer Masks](#7-label-coverage-on-renderer-masks)
# - [8. Acceptance & Close-Out](#8-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The kernel is the shared pinned environment so any member reproduces this run. The harness lives in `dtlib`, installed from this tree, and the container programs live in `src/programs` as real files rather than strings inside a cell.

# %%
# imports
import getpass
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display
from pxr import Sdf, Usd, UsdGeom, UsdLux

import dtlib
from dtlib import (
    acceptance,
    allocation,
    cache,
    config,
    figures,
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
from programs import asset_validate, contract_rules, scene_compose, semantics, validation_sun

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "labels_and_zones_v1"
STUDY = "semantics_zones_anomalies"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
PROGRAMS = TEAM_ROOT / "src" / "programs"
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined(
    "ENV",
    experiment=EXPERIMENT,
    study=STUDY,
    target=TARGET,
    python=platform.python_version(),
    executable=sys.executable,
    platform=platform.platform(terse=True),
    usd=".".join(str(part) for part in Usd.GetVersion()),
    numpy=np.__version__,
    pandas=pd.__version__,
    team_root=TEAM_ROOT,
)

# %% [markdown]
# ### 1.2 Allocation
#
# This notebook submits no job. The label coverage render in section 7 runs as a container job step inside the allocation reported here, so these slices are the ceiling that stage works within; the host-side authoring and validation need no device.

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
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, gpu_stages=1, note="section 7 gates on this budget; every other stage runs on the host")

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt root `tools/allocate_attempt.py` granted it and verifies the protocol pin, so every artifact below is attributable to one attempt and one frozen protocol revision.

# %%
# bind this run to its allocated attempt and verify the protocol pin
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] not in (EXPERIMENT, "target_build_v1"):
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined(
    "ATTEMPT",
    attempt=ATTEMPT["attempt_id"],
    experiment=ATTEMPT["experiment"],
    protocol=ATTEMPT["protocol"],
    protocol_sha256=ATTEMPT["protocol_sha256"][:16],
    seed=run.PROJECT_SEED,
    seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()),
    code_commit=GIT["commit"][:12],
    worktree=GIT["state"],
)

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses is resolved here from the layered configuration, common then target then experiment, each overridable with a `DT_` environment variable, and the registry then freezes so no later cell can introduce a parameter. The default mode is the full run; test mode reduces counts through named parameters and runs the same code.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path), note="test mode publishes its own tree so a pre-check never poses as full evidence")
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{getpass.getuser()}/digital_twin/cache"), config.as_path, note="identity-keyed cache shared across attempts; a hit is validated file by file")
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool, note="true forces every stage to recompute and re-store")

REFERENCE_STAGE = K("REFERENCE_STAGE", "/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path, note="the delivered NASA reference stage the rebuild is measured against; for JWST this is the model A conversion")
TAXONOMY_CONFIG = K("TAXONOMY", "config/targets/jwst/taxonomy.yaml", PKG_PATH, note="semantic vocabulary with stable ids, the authoring source of the frozen labels; a relative value resolves against the package root")
SCENE_COMPONENTS_CONFIG = K("SCENE_COMPONENTS", "config/targets/jwst/scene_components.yaml", PKG_PATH, note="required hierarchy and safety regions with count floors and prim-path patterns; a relative value resolves against the package root")
SUBTREE_SPEC = K("SUBTREE_SPEC", "config/targets/jwst/subtree_spec.yaml", PKG_PATH)
SUBTREE_OVERLAY_FILE = K("SUBTREE_OVERLAY_FILE", "component_subtrees.usdc", note="the geometry stage's component overlay, in crate format because the flight-geometry parts write per-vertex arrays for hundreds of thousands of points")
SCENE_CONTRACT = K("SCENE_CONTRACT", "interface/v1/scene_contract_v1.yaml", PKG_PATH, note="the frozen scene contract this stage consumes and never re-authors; a relative value resolves against the package root")

TAXONOMY_MIN_SUBTREE_COVERAGE = K("TAXONOMY_MIN_SUBTREE_COVERAGE", 1.0, float, units="fraction", note="the week 1 taxonomy draft must name every planned hierarchy subtree")
LABEL_COVERAGE_FLOOR = K("LABEL_COVERAGE_FLOOR", 1.0, float, units="fraction")

ZONE_RATIOS = {
    "keep_out_shell": K("ZONE_KEEPOUT_ENVELOPE_RATIO", 1.15, float, units="ratio"),
    "standoff_shell": K("ZONE_STANDOFF_ENVELOPE_RATIO", 1.6, float, units="ratio"),
    "approach_corridor": K("ZONE_CORRIDOR_ENVELOPE_RATIO", 2.4, float, units="ratio"),
    "mirror_survey_zone": K("ZONE_SURVEY_ENVELOPE_RATIO", 1.35, float, units="ratio"),
    "sunshield_survey_zone": K("ZONE_SUNSHIELD_SURVEY_ENVELOPE_RATIO", 1.35, float, units="ratio"),
}

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
VALIDATOR_MAX_ERRORS = K("VALIDATOR_MAX_ERRORS", 0, int, units="issues", note="error severity tolerated on the release candidate; warnings are counted against the allowlist instead")
VALIDATOR_ALLOWLIST = K("VALIDATOR_ALLOWLIST", f"config/targets/{TARGET}/validator_allowlist.yaml", PKG_PATH, note="the mesh- and issue-specific allowlist that governs explained findings; anything unmatched fails the bar regardless of severity")

LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary", note="where the textured library composes; rebuilt meshes bind it by source material name")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class", note="the UsdSemantics LabelsAPI instance name the renderer reads")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass", note="the token attribute the Benchmark generator bridge reads")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction", note="every active rebuilt mesh must bind a material that resolves; a shortfall fails the composition")
REQUIRE_SEMANTIC_CLASSES = K("REQUIRE_SEMANTIC_CLASSES", 2, int, units="classes", note="a rendered semantic mask must carry at least this many distinct foreground class ids, which is what proves the labels reach the renderer")
MAX_UNLABELLED_FRACTION = K("MAX_UNLABELLED_FRACTION", 0.01, float, units="fraction", note="share of non-background pixels the renderer may report as unlabelled")

RENDER_VALIDATE_VIEW_NAMES = K("RENDER_VALIDATE_VIEW_NAMES", "", config.as_str_list, test=K("RENDER_VALIDATE_VIEW_NAMES_TEST", "mirror_face_on,sunshield_top,three_quarter_upper", config.as_str_list), note="empty renders every rig view")
RENDER_VALIDATE_WIDTH = K("RENDER_VALIDATE_WIDTH", 1920, int, units="px")
RENDER_VALIDATE_HEIGHT = K("RENDER_VALIDATE_HEIGHT", 1080, int, units="px")
RENDER_VALIDATE_TOTAL_SPP = K("RENDER_VALIDATE_TOTAL_SPP", 128, int, units="samples")
RENDER_VALIDATE_TIMEOUT_S = K("RENDER_VALIDATE_TIMEOUT_S", 7200.0, float, units="s")
RENDER_VALIDATE_REQUIRED_MIB = K("RENDER_VALIDATE_REQUIRED_MIB", 11602, int, units="MiB")
RENDER_EXPOSURE_CALIBRATION_VIEW = K("RENDER_EXPOSURE_CALIBRATION_VIEW", "three_quarter_upper")
RENDER_EXPOSURE_SCOPE = K("RENDER_EXPOSURE_SCOPE", "view", note="exposure ladder scope for the coverage set; view calibrates each camera separately, set carries one calibrated time to every view")
RENDER_SUN_AZIMUTH_OFFSET_DEG = K("RENDER_SUN_AZIMUTH_OFFSET_DEG", 30.0, float, units="deg", note="validation sun azimuth offset from each camera direction; nonzero keeps shading form-revealing and steers the mirror's specular lobe off the lens")
RENDER_SUN_ELEVATION_OFFSET_DEG = K("RENDER_SUN_ELEVATION_OFFSET_DEG", 15.0, float, units="deg", note="validation sun elevation offset from each camera direction")
RENDER_SUN_ELEVATION_LIMIT_DEG = K("RENDER_SUN_ELEVATION_LIMIT_DEG", 85.0, float, units="deg", note="ceiling on the validation sun elevation magnitude, keeping the direction off the spherical parameterisation pole")
RENDER_VARIANT_SETTLE_UPDATES = K("RENDER_VARIANT_SETTLE_UPDATES", 8, int, units="updates", note="app updates after each validationSun switch so composition and the RTX scene settle before posing")
RAW_LIGHT_INTENSITY = K("RAW_LIGHT_INTENSITY", 318.31, float, units="renderer intensity", note="matches the delivered reference SphereLight, the week 1 stand-in the coverage sun reuses; the calibrated environment belongs to a later stage")
RAW_LIGHT_ANGLE_DEG = K("RAW_LIGHT_ANGLE_DEG", 0.53, float, units="degrees")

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

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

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
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "interface", "renders"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined(
    "RUN",
    run_id=RUN.run_id,
    root=RUN.root,
    figures=RUN.dir("figures"),
    reports=RUN.dir("reports"),
    telemetry_interval_s=TELEMETRY_INTERVAL_S,
    theme_accent=THEME["accent"],
    cache=CACHE_ROOT,
    mlflow=TRACKER.reason,
)

# %% [markdown]
# ### 2.2 Upstream Artifacts
#
# This stage consumes the geometry rebuild's overlays and rig and the measured materials' library through the newest green sibling runs under this attempt's runs root, never through a shared interface path. A missing upstream blocks the sections that need it and the acceptance criteria they feed, rather than crashing a run whose other sections can still produce evidence.

# %%
# locate the upstream products in their newest green runs, blocking rather than crashing on an absent stage
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)
stage = report.start("UPSTREAM", runs_root=RUNS_ROOT, geometry="geometry_rebuild_v1", materials="measured_materials_v1", require_green=True)
UPSTREAM_SPEC = {
    "segments_overlay": ("geometry_rebuild_v1", "interface/primary_mirror_segments.usda"),
    "subtree_overlay": ("geometry_rebuild_v1", f"interface/{SUBTREE_OVERLAY_FILE}"),
    "camera_rig": ("geometry_rebuild_v1", "interface/camera_rig_v1.json"),
    "material_library": ("measured_materials_v1", "interface/material_library_v1.usda"),
    "measured_materials": ("measured_materials_v1", "interface/measured_materials_v1.usda"),
}
UPSTREAM_OPTIONAL = {"reference_demuxed": ("geometry_rebuild_v1", "interface/reference_demuxed.usdc")}
UPSTREAM: dict[str, Path] = {}
UPSTREAM_MISSING: list[str] = []
for role, (producer, relative) in UPSTREAM_SPEC.items():
    try:
        found = run.Run.latest(RUNS_ROOT, producer, relative, modes=UPSTREAM_MODES, require_green=True)
    except FileNotFoundError as exc:
        UPSTREAM_MISSING.append(f"{producer}:{relative}")
        report.blocked("UPSTREAM", "upstream_artifact_absent", producer=producer, artifact=relative, detail=str(exc))
        continue
    UPSTREAM[role] = found
    stage.step(role=role, producer=producer, artifact=found.name, kib=found.stat().st_size / 1024)
for role, (producer, relative) in UPSTREAM_OPTIONAL.items():
    try:
        UPSTREAM[role] = run.Run.latest(RUNS_ROOT, producer, relative, modes=UPSTREAM_MODES, require_green=True)
        stage.step(role=role, producer=producer, artifact=UPSTREAM[role].name, optional=True)
    except FileNotFoundError:
        pass
# a converter-merged model rebuilds from the demuxed working reference the geometry stage published
REFERENCE_FOR_COMPOSE = UPSTREAM.get("reference_demuxed", REFERENCE_STAGE)
GEOMETRY_READY = all(role in UPSTREAM for role in ("segments_overlay", "subtree_overlay", "camera_rig"))
MATERIALS_READY = all(role in UPSTREAM for role in ("material_library", "measured_materials"))
if UPSTREAM:
    display(pd.DataFrame([{"role": role, "artifact": path.name, "bytes": path.stat().st_size, "sha256": run.sha256_file(path)[:16]} for role, path in UPSTREAM.items()]))
stage.done(
    "MEASURED" if not UPSTREAM_MISSING else "BLOCKED",
    found=len(UPSTREAM),
    missing=",".join(UPSTREAM_MISSING) or "none",
    geometry_ready=GEOMETRY_READY,
    materials_ready=MATERIALS_READY,
)

# %% [markdown]
# ## 3. Taxonomy Validation
#
# ### 3.1 Coverage Against The Component Specification
#
# The taxonomy is no longer drafted here: it is the tracked target configuration this stage validates. The bar carried from week 1 is subtree coverage, that every planned hierarchy subtree has at least one class that labels it, otherwise the rebuild would produce geometry the vocabulary cannot describe, and the ids must be unique and never reuse the background value. Measure coverage rather than assert it.

# %%
# measure the tracked vocabulary against the required subtrees and record the verdict
TEL.set_phase("taxonomy_validation")
stage = report.start("TAXONOMY", vocabulary=TAXONOMY_CONFIG.name, spec=SCENE_COMPONENTS_CONFIG.name, floor=TAXONOMY_MIN_SUBTREE_COVERAGE)
TAXONOMY = yaml.safe_load(TAXONOMY_CONFIG.read_text(encoding="utf-8"))
COMPONENT_SPEC = yaml.safe_load(SCENE_COMPONENTS_CONFIG.read_text(encoding="utf-8"))

required_subtrees = set(COMPONENT_SPEC["components"]) | set(COMPONENT_SPEC.get("extra_required_subtrees", []))
covered_subtrees = {spec["subtree"] for spec in TAXONOMY["classes"].values()}
missing_subtrees = sorted(required_subtrees - covered_subtrees)
orphan_classes = sorted({name for name, spec in TAXONOMY["classes"].items() if spec["subtree"] not in required_subtrees})
SUBTREE_COVERAGE = len(required_subtrees & covered_subtrees) / len(required_subtrees)

TAXONOMY_TABLE = pd.DataFrame(
    [{"class": name, "id": int(spec["id"]), "subtree": spec["subtree"], "group2_mask": spec["group2_mask"], "covers_required": spec["subtree"] in required_subtrees, "evidence": spec["evidence"]} for name, spec in TAXONOMY["classes"].items()]
)
display(TAXONOMY_TABLE)
stage.step(classes=len(TAXONOMY["classes"]), zone_classes=len(TAXONOMY["zone_classes"]), required_subtrees=len(required_subtrees), covered=len(required_subtrees & covered_subtrees))

IDS_UNIQUE = bool(not TAXONOMY_TABLE["id"].duplicated().any() and not (TAXONOMY_TABLE["id"] == int(TAXONOMY["background_id"])).any())
TAXONOMY_VALID = SUBTREE_COVERAGE >= TAXONOMY_MIN_SUBTREE_COVERAGE and IDS_UNIQUE
TAXONOMY_REPORT = RUN.write_json(
    RUN.dir("reports") / "taxonomy_validation.json",
    {"vocabulary": str(TAXONOMY_CONFIG), "vocabulary_sha256": run.sha256_file(TAXONOMY_CONFIG), "classes": len(TAXONOMY["classes"]), "subtree_coverage": SUBTREE_COVERAGE, "floor": TAXONOMY_MIN_SUBTREE_COVERAGE, "missing_subtrees": missing_subtrees, "orphan_classes": orphan_classes, "ids_unique": IDS_UNIQUE, "valid": TAXONOMY_VALID},
    role="report",
)
stage.done(
    "MEASURED" if TAXONOMY_VALID else "FAILED",
    classes=len(TAXONOMY["classes"]),
    coverage=SUBTREE_COVERAGE,
    missing=",".join(missing_subtrees) or "none",
    orphans=",".join(orphan_classes) or "none",
    ids_unique=IDS_UNIQUE,
    report=TAXONOMY_REPORT.name,
)

# %% [markdown]
# ### 3.2 Vocabulary Views
#
# Each class cites the shading network evidence that grounds it. Plot how many classes feed each Group 2 mask family, which is the first indication of whether a mask class will be rare enough to be a training problem later, beside the subtree coverage verdict itself.

# %%
# chart the mask families behind the vocabulary and the subtree coverage verdict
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

fig.suptitle(f"Tracked taxonomy against the component specification, {len(TAXONOMY['classes'])} classes over {len(required_subtrees)} required subtrees")
figures.publish(
    fig,
    RUN.dir("figures") / "taxonomy_coverage.png",
    subject="taxonomy class count per Group 2 mask class and coverage of every required hierarchy subtree",
    sidecar={"run_id": RUN.run_id, "classes": len(TAXONOMY["classes"]), "coverage": SUBTREE_COVERAGE, "missing": missing_subtrees, "masks": mask_counts.to_dict()},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", masks=len(mask_counts), coverage=SUBTREE_COVERAGE, uncovered=len(missing_subtrees))

# %% [markdown]
# ## 4. Semantics Layer & Zones
#
# ### 4.1 The Measured Observatory Envelope
#
# The zone radii are not chosen; they are derived. Measure the delivered geometry's bounding extent first, because every zone dimension below is a documented ratio of that envelope. Expressing them as ratios rather than lengths is what lets the same zones follow a different target spacecraft, which is the target-agnostic requirement.

# %%
# measure the observatory bounding envelope the zone radii are derived from
TEL.set_phase("semantics_layer_and_zones")
stage = report.start("ENVELOPE", stage=REFERENCE_STAGE.name, up_axis=CONTRACT_UP_AXIS)
delivered = Usd.Stage.Open(str(REFERENCE_STAGE))
if delivered is None:
    raise RuntimeError(f"the delivered reference stage did not open: {REFERENCE_STAGE}")
bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
world_bound = bbox_cache.ComputeWorldBound(delivered.GetPseudoRoot())
box = world_bound.ComputeAlignedRange()
extent = np.array([box.GetMax()[i] - box.GetMin()[i] for i in range(3)], dtype=float)
centre = np.array([(box.GetMax()[i] + box.GetMin()[i]) / 2 for i in range(3)], dtype=float)
BOUNDING_RADIUS_M = float(np.linalg.norm(extent) / 2)

display(pd.DataFrame([{
    "extent_x_m": extent[0], "extent_y_m": extent[1], "extent_z_m": extent[2],
    "centre_x_m": centre[0], "centre_y_m": centre[1], "centre_z_m": centre[2],
    "bounding_radius_m": BOUNDING_RADIUS_M,
    "longest_axis_m": float(extent.max()),
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", bounding_radius_m=BOUNDING_RADIUS_M, longest_axis_m=float(extent.max()), extent_m=",".join(f"{v:.2f}" for v in extent))

# %% [markdown]
# ### 4.2 Authoring The Semantics Layer & Zones
#
# Author one layer carrying the semantic class vocabulary and the safety and survey zones as real prims. Every zone radius is its ratio times the measured envelope, and both the ratio and the derived length are written onto the prim so a reader can trace the number without re-deriving it.

# %%
# author the semantics and zone layer, writing each zone's ratio and derived radius onto the prim
stage = report.start("SEMANTICS", classes=len(TAXONOMY["classes"]), zones=len(ZONE_RATIOS), envelope_m=BOUNDING_RADIUS_M)
SEMANTICS_LAYER = RUN.dir("usd") / "semantics_and_zones.usda"
semantics_stage = Usd.Stage.CreateNew(str(SEMANTICS_LAYER))
UsdGeom.SetStageUpAxis(semantics_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(semantics_stage, CONTRACT_METERS_PER_UNIT)
world = UsdGeom.Xform.Define(semantics_stage, "/World")
semantics_stage.SetDefaultPrim(world.GetPrim())

UsdGeom.Scope.Define(semantics_stage, "/World/SemanticClasses")
for class_name, spec in TAXONOMY["classes"].items():
    prim = semantics_stage.DefinePrim(f"/World/SemanticClasses/{class_name}", "Scope")
    prim.CreateAttribute(CONTRACT_LABEL_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(class_name)
    prim.CreateAttribute("semantic:subtree", Sdf.ValueTypeNames.String).Set(spec["subtree"])
    prim.CreateAttribute("semantic:group2Mask", Sdf.ValueTypeNames.String).Set(spec["group2_mask"])
    prim.CreateAttribute("semantic:id", Sdf.ValueTypeNames.Int).Set(int(spec["id"]))

zone_rows = []
UsdGeom.Scope.Define(semantics_stage, "/World/Zones")
for index, (zone_name, zone_spec) in enumerate(COMPONENT_SPEC["zones"].items(), start=1):
    ratio = ZONE_RATIOS[zone_name]
    radius = ratio * BOUNDING_RADIUS_M
    sphere = UsdGeom.Sphere.Define(semantics_stage, zone_spec["path"])
    sphere.GetRadiusAttr().Set(radius)
    zone_prim = sphere.GetPrim()
    zone_prim.CreateAttribute("zone:envelopeRatio", Sdf.ValueTypeNames.Float).Set(float(ratio))
    zone_prim.CreateAttribute("zone:derivedRadiusMeters", Sdf.ValueTypeNames.Float).Set(float(radius))
    zone_prim.CreateAttribute("zone:provenance", Sdf.ValueTypeNames.String).Set(zone_spec["note"])
    zone_prim.CreateAttribute(CONTRACT_LABEL_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(zone_name)
    # A zone is a constraint volume, not scene dressing, so it loads as a prim but never renders.
    sphere.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    zone_rows.append({"zone": zone_name, "path": zone_spec["path"], "envelope_ratio": ratio, "radius_m": radius, "provenance": zone_spec["note"]})
    stage.step(zone=index, of=len(COMPONENT_SPEC["zones"]), name=zone_name, ratio=ratio, radius_m=radius)

semantics_stage.GetRootLayer().Save()
RUN.register(SEMANTICS_LAYER, role="usd")
ZONES = pd.DataFrame(zone_rows)
display(ZONES)
stage.done("AUTHORED", classes=len(TAXONOMY["classes"]), zones=len(ZONES), layer=SEMANTICS_LAYER.name, kib=SEMANTICS_LAYER.stat().st_size / 1024)

# %% [markdown]
# ### 4.3 Zone Geometry
#
# The zones are nested shells around the target. Plot them against the measured envelope so the ordering is visible: keep-out inside standoff inside the corridor, with the survey shells between.

# %%
# plot the derived zone shells against the measured observatory envelope
stage = report.start("ZONES FIGURE", zones=len(ZONES), envelope_m=BOUNDING_RADIUS_M)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

order = ZONES.sort_values("radius_m")
axes[0].barh(order["zone"], order["radius_m"])
axes[0].axvline(BOUNDING_RADIUS_M, linestyle="--", color="#e5c07b", label=f"measured envelope {BOUNDING_RADIUS_M:.1f} m")
axes[0].set_xlabel("derived radius (m)")
axes[0].set_title("Zone radii derived from the envelope")
axes[0].legend(fontsize=8)

angles = np.linspace(0, 2 * np.pi, 240)
for _, row in order.iterrows():
    axes[1].plot(row["radius_m"] * np.cos(angles), row["radius_m"] * np.sin(angles), label=f"{row['zone']} {row['radius_m']:.1f} m")
axes[1].plot(BOUNDING_RADIUS_M * np.cos(angles), BOUNDING_RADIUS_M * np.sin(angles), linestyle="--", color="#e5c07b", label=f"envelope {BOUNDING_RADIUS_M:.1f} m")
axes[1].set_aspect("equal")
axes[1].set_xlabel("x (m)")
axes[1].set_ylabel("y (m)")
axes[1].set_title("Nested zone shells in the observatory plane")
axes[1].legend(fontsize=7, loc="upper right")

fig.suptitle(f"Safety and survey zones, every radius a documented ratio of the {BOUNDING_RADIUS_M:.1f} m envelope")
figures.publish(
    fig,
    RUN.dir("figures") / "zone_geometry.png",
    subject="derived radius of every safety and survey zone against the measured observatory envelope",
    sidecar={"run_id": RUN.run_id, "envelope_radius_m": BOUNDING_RADIUS_M, "zones": ZONES.to_dict(orient="records")},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", zones=len(ZONES), innermost=order.iloc[0]["zone"], outermost=order.iloc[-1]["zone"], span_m=float(order["radius_m"].max() - order["radius_m"].min()))

# %% [markdown]
# ## 5. Contract & Validator Gates
#
# ### 5.1 The Frozen Contract
#
# The contract this stage gates on was frozen by the M2 chain and lives in the tracked interface tree. It is consumed as published, its identity pinned by the digest recorded here, and it is never re-authored: a change to it is a versioned interface change, not something an experiment run performs.

# %%
# read the frozen contract and record the identity this run gates on
TEL.set_phase("contract_and_validator_gates")
stage = report.start("FROZEN CONTRACT", contract=SCENE_CONTRACT.name, source="tracked interface v1")
CONTRACT = yaml.safe_load(SCENE_CONTRACT.read_text(encoding="utf-8"))
CONTRACT_SHA = run.sha256_file(SCENE_CONTRACT)
display(pd.DataFrame([{
    "schema_version": CONTRACT["schema_version"],
    "frozen_by_run": CONTRACT.get("frozen_by_run", "unrecorded"),
    "components": len(CONTRACT["components"]),
    "zones": len(CONTRACT["zones"]),
    "label_floor": CONTRACT["labels"]["min_coverage"],
    "residual_ceiling": CONTRACT["residual"]["max_fraction"],
    "content_sha256": CONTRACT_SHA[:16],
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", schema=CONTRACT["schema_version"], components=len(CONTRACT["components"]), zones=len(CONTRACT["zones"]), content_sha256=CONTRACT_SHA[:16])

# %% [markdown]
# ### 5.2 The Authored Check Scene
#
# Compose a check scene that references the delivered geometry, the upstream textured library and this run's semantics layer. This is the scene the validator gates are proven against before the composed candidate is scored, and it is authored from the raw corpus rather than consumed from any stub.

# %%
# compose the check scene from the delivered geometry plus the authored and upstream layers
stage = report.start("CHECK SCENE", sublayers=2, materials_ready=MATERIALS_READY)
CHECK_SCENE = RUN.dir("usd") / "scene_check_model_a.usda"
COMPOSED_PRIMS = 0
COMPOSED_ZONES = 0
CHECK_SCENE_READY = False
if not MATERIALS_READY:
    report.blocked("CHECK SCENE", "materials_upstream_absent", producer="measured_materials_v1", needed="interface/material_library_v1.usda")
    stage.done("BLOCKED", reason="the check scene composes the delivered geometry with the semantics layer and the upstream textured library")
else:
    check_stage = Usd.Stage.CreateNew(str(CHECK_SCENE))
    UsdGeom.SetStageUpAxis(check_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(check_stage, CONTRACT_METERS_PER_UNIT)
    check_root = UsdGeom.Xform.Define(check_stage, "/World")
    check_stage.SetDefaultPrim(check_root.GetPrim())
    geometry = check_stage.DefinePrim("/World/Target", "Xform")
    geometry.GetReferences().AddReference(str(REFERENCE_FOR_COMPOSE))
    check_stage.GetRootLayer().subLayerPaths = [str(SEMANTICS_LAYER), str(UPSTREAM["material_library"])]
    check_stage.GetRootLayer().Save()
    RUN.register(CHECK_SCENE, role="usd")
    # The stage handle is held in a name: a temporary would be freed mid-traversal and expire the range.
    composed_check = Usd.Stage.Open(str(CHECK_SCENE))
    COMPOSED_PRIMS = len(list(composed_check.Traverse()))
    COMPOSED_ZONES = sum(1 for prim in composed_check.Traverse() if prim.HasAttribute("zone:derivedRadiusMeters"))
    CHECK_SCENE_READY = True
    display(pd.DataFrame([{"check_scene": CHECK_SCENE.name, "composed_prims": COMPOSED_PRIMS, "zones_present": COMPOSED_ZONES, "sublayers": len(check_stage.GetRootLayer().subLayerPaths), "kib": CHECK_SCENE.stat().st_size / 1024}]).T.rename(columns={0: "value"}))
    stage.done("MEASURED", prims=COMPOSED_PRIMS, zones=COMPOSED_ZONES, scene=CHECK_SCENE.name)

# %% [markdown]
# ### 5.3 Validator Discrimination
#
# The validator has to discriminate, not rubber-stamp. Run it twice: once against the authored check scene under the frozen contract, and once against a deliberately broken copy of that contract with a check the scene currently passes contradicted. A validator that returns the same verdict for both is measuring nothing, and its exit status is asserted because the release gate consumes it.

# %%
# run the structural validator against the check scene and against a deliberately broken contract probe
stage = report.start("STRUCTURAL", scene=CHECK_SCENE.name, contract=SCENE_CONTRACT.name, mode="headless CPU-only", ready=CHECK_SCENE_READY)
STRUCTURAL_REPORT = RUN.dir("reports") / "structural_verdict.json"
SCENE_VERDICT: dict = {}
BROKEN_VERDICT: dict = {}
VERDICT_CHECK_TABLE = pd.DataFrame()
VALIDATOR_DISCRIMINATES = False
EXPECTED_GAPS: list[str] = []
if not CHECK_SCENE_READY:
    report.blocked("STRUCTURAL", "check_scene_absent", materials_ready=MATERIALS_READY)
    stage.done("BLOCKED", reason="no check scene composed, so there is nothing to validate")
else:
    scene_code = contract_rules.main(["--stage", str(CHECK_SCENE), "--contract", str(SCENE_CONTRACT), "--out", str(STRUCTURAL_REPORT), "--allow-fail"])
    SCENE_VERDICT = json.loads(STRUCTURAL_REPORT.read_text(encoding="utf-8"))
    RUN.register(STRUCTURAL_REPORT, role="report")
    stage.step(pass_="authored check scene", checks=SCENE_VERDICT["checks"], failures=SCENE_VERDICT["failures"], exit_code=scene_code)

    # The probe has to break a check the scene currently passes, so the up-axis is contradicted instead of a count inflated.
    broken = json.loads(json.dumps(CONTRACT))
    broken["stage"]["up_axis"] = "X" if CONTRACT_UP_AXIS != "X" else "Y"
    broken["references"]["max_unresolved"] = -1
    BROKEN_PATH = RUN.write_text(RUN.dir("reports") / "contract_broken_probe.yaml", yaml.safe_dump(broken, sort_keys=False), role="probe")
    BROKEN_REPORT = RUN.dir("reports") / "structural_verdict_broken.json"
    broken_code = contract_rules.main(["--stage", str(CHECK_SCENE), "--contract", str(BROKEN_PATH), "--out", str(BROKEN_REPORT), "--allow-fail"])
    BROKEN_VERDICT = json.loads(BROKEN_REPORT.read_text(encoding="utf-8"))
    stage.step(pass_="broken contract probe", checks=BROKEN_VERDICT["checks"], failures=BROKEN_VERDICT["failures"], exit_code=broken_code)

    VERDICT_CHECK_TABLE = pd.DataFrame(SCENE_VERDICT["verdicts"])
    display(VERDICT_CHECK_TABLE[["field", "check", "passed", "expected", "measured"]])

    # Exit status is part of the contract with the release gate, so it is asserted rather than assumed.
    STRICT_CODE = contract_rules.main(["--stage", str(CHECK_SCENE), "--contract", str(BROKEN_PATH), "--out", str(BROKEN_REPORT)])
    VALIDATOR_DISCRIMINATES = BROKEN_VERDICT["failures"] > SCENE_VERDICT["failures"] and STRICT_CODE != 0
    EXPECTED_GAPS = [v["field"] for v in SCENE_VERDICT["verdicts"] if not v["passed"]]
    stage.done(
        "MEASURED",
        scene_failures=SCENE_VERDICT["failures"],
        broken_failures=BROKEN_VERDICT["failures"],
        discriminates=VALIDATOR_DISCRIMINATES,
        nonzero_on_failure=STRICT_CODE != 0,
        expected_gaps=len(EXPECTED_GAPS),
    )

# %% [markdown]
# ### 5.4 The Governed Expected-Gap Allowlist
#
# The check scene fails the component and label checks by construction, because it composes the delivered geometry without the rebuild overlays. Those failures are governed rather than hidden: each one is listed with the section of this run that closes it, so a reader can tell a known gap from a regression.

# %%
# record which check-scene failures are expected and where this run closes each one
stage = report.start("ALLOWLIST", failures=len(EXPECTED_GAPS), ready=CHECK_SCENE_READY)
UNGOVERNED_GAPS: list[str] = []
STRUCTURAL_GREEN = False
if not SCENE_VERDICT:
    stage.done("SKIPPED", reason="nothing to show: the structural verdict did not run, so there are no gaps to govern")
else:
    # every contract component is authored by the composition this run performs, so component gaps on the
    # pre-composition check scene are governed by construction for any target; the closure notes are derived
    CLOSES_IN = {
        f"component.{spec['name']}": ("section 6, composition of the upstream segment overlay" if spec["name"] == "primary_mirror_segments" else "section 6, composition of the upstream subtree overlay")
        for spec in CONTRACT["components"]
    }
    CLOSES_IN["labels.coverage"] = "section 6, labels v1 on the composed hierarchy"
    CLOSES_IN["residual.fraction"] = "section 6, shading-network decomposition composed from the subtree overlay"
    allowlist_rows = [{"field": field, "closes_in": CLOSES_IN.get(field, "unassigned"), "governed": field in CLOSES_IN} for field in EXPECTED_GAPS]
    ALLOWLIST = pd.DataFrame(allowlist_rows)
    display(ALLOWLIST if len(ALLOWLIST) else pd.DataFrame([{"gaps": 0, "note": "every check passed on the check scene"}]))
    UNGOVERNED_GAPS = ALLOWLIST.loc[~ALLOWLIST["governed"], "field"].tolist() if len(ALLOWLIST) else []
    ALLOWLIST_PATH = RUN.write_json(RUN.dir("reports") / "expected_gap_allowlist.json", {"gaps": allowlist_rows, "ungoverned": UNGOVERNED_GAPS}, role="report")
    STRUCTURAL_GREEN = not UNGOVERNED_GAPS

    fig, ax = plt.subplots(figsize=(11, max(3.0, 0.42 * max(len(VERDICT_CHECK_TABLE), 1))))
    governed_fields = {row["field"] for row in allowlist_rows if row["governed"]}
    colours = [figures.ACCENT if row["passed"] else ("#e5c07b" if row["field"] in governed_fields else "#ff6b6b") for _, row in VERDICT_CHECK_TABLE.iterrows()]
    ax.barh(VERDICT_CHECK_TABLE["field"], [1] * len(VERDICT_CHECK_TABLE), color=colours)
    ax.set_xticks([])
    ax.set_xlabel("green passes, amber a governed gap this run closes, red ungoverned")
    ax.set_title(f"Structural verdict on the check scene, {SCENE_VERDICT['failures']} gaps, {len(UNGOVERNED_GAPS)} ungoverned")
    figures.publish(
        fig,
        RUN.dir("figures") / "structural_verdict.png",
        subject="per-field structural verdict on the check scene with governed gaps distinguished from ungoverned failures",
        sidecar={"run_id": RUN.run_id, "checks": SCENE_VERDICT["checks"], "failures": SCENE_VERDICT["failures"], "governed": sorted(governed_fields), "ungoverned": UNGOVERNED_GAPS},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED" if STRUCTURAL_GREEN else "FAILED", gaps=len(EXPECTED_GAPS), governed=len(governed_fields), ungoverned=len(UNGOVERNED_GAPS), allowlist=ALLOWLIST_PATH.name)

# %% [markdown]
# ### 5.5 NVIDIA Asset Validator
#
# The structural validator answers whether the scene satisfies this project's contract. The Asset Validator answers whether the USD itself is sound, which is a different question and one this team does not have to reimplement. Its issue profile on the delivered geometry is the baseline the composed candidate inherits, and its error count is budgeted.

# %%
# run the NVIDIA Asset Validator over the delivered geometry and record the issue profile
stage = report.start("ASSET VALIDATOR", stage=REFERENCE_STAGE.name, engine="usd_validation_nvidia", max_errors=VALIDATOR_MAX_ERRORS)
VALIDATOR_SUMMARY = asset_validate.run(REFERENCE_STAGE)
# a governed finding is explained, not spent against the budget; the scope-matching is the gate's own scorer
VALIDATOR_ALLOWLIST_DOC = yaml.safe_load(VALIDATOR_ALLOWLIST.read_text(encoding="utf-8")) if VALIDATOR_ALLOWLIST.exists() else {"rules": {}}
# mesh-set scopes come from the release repair report, which does not exist yet at this stage; an empty scope matches nothing
PRE_REPAIR_MESH_SETS = {str(rule.get("mesh_set")): set() for rule in (VALIDATOR_ALLOWLIST_DOC.get("rules") or {}).values() if isinstance(rule, dict) and rule.get("mesh_set")}
VALIDATOR_SCORE = asset_validate.score_allowlist(VALIDATOR_SUMMARY["records"], VALIDATOR_ALLOWLIST_DOC, PRE_REPAIR_MESH_SETS)
print(f"validator findings={VALIDATOR_SUMMARY['total']} governed={VALIDATOR_SUMMARY['total'] - VALIDATOR_SCORE['unexplained']} unexplained={VALIDATOR_SCORE['unexplained']} unexplained_errors={VALIDATOR_SCORE['unexplained_errors']}", flush=True)
for severity, count in VALIDATOR_SUMMARY["by_severity"].items():
    stage.step(severity=severity, issues=count)
VALIDATOR_PATH = RUN.write_json(RUN.dir("reports") / "asset_validator.json", VALIDATOR_SUMMARY, role="report")

BY_RULE = pd.Series(VALIDATOR_SUMMARY["by_rule"]).sort_values(ascending=False)
display(BY_RULE.head(10).rename("issues").to_frame())
fig, ax = plt.subplots(figsize=(10, 4.6))
top_rules = BY_RULE.head(10).iloc[::-1]
ax.barh(top_rules.index, top_rules.values)
ax.set_xscale("log")
ax.set_xlabel("issues (log scale)")
ax.set_title(f"Asset Validator on the delivered geometry, {VALIDATOR_SUMMARY['total']:,} issues, {VALIDATOR_SUMMARY['errors']} error-severity")
figures.publish(
    fig,
    RUN.dir("figures") / "asset_validator.png",
    subject="issue count per Asset Validator rule on the delivered geometry, the baseline the composed candidate inherits",
    sidecar={"run_id": RUN.run_id, **{k: v for k, v in VALIDATOR_SUMMARY.items() if k != "by_rule"}, "by_rule": VALIDATOR_SUMMARY["by_rule"]},
    dpi=FIGURE_DPI,
)
VALIDATOR_WITHIN_BUDGET = VALIDATOR_SCORE["unexplained_errors"] <= VALIDATOR_MAX_ERRORS
stage.done("MEASURED", issues=VALIDATOR_SUMMARY["total"], errors=VALIDATOR_SUMMARY["errors"], warnings=VALIDATOR_SUMMARY["warnings"], within_budget=VALIDATOR_WITHIN_BUDGET, rules=len(BY_RULE))

# %% [markdown]
# ## 6. Composition & Labels V1
#
# ### 6.1 Promoting The Vocabulary To Labels V1
#
# The vocabulary becomes labels v1 against a hierarchy that exists: every class is checked against the labels the upstream overlays actually carry, and every class keeps the stable integer id a mask consumer indexes. The published record names the renderer schema, the UsdSemantics LabelsAPI instance beside the contract attribute and the bridge token, so no consumer has to guess how the label is written.

# %%
# promote the tracked vocabulary to labels v1 against the upstream assembled hierarchy
TEL.set_phase("composition_and_labels_v1")
stage = report.start("LABELS", vocabulary=TAXONOMY_CONFIG.name, overlays=2, geometry_ready=GEOMETRY_READY)
assembled_classes: set[str] = set()
if not GEOMETRY_READY:
    report.blocked("LABELS", "geometry_upstream_absent", producer="geometry_rebuild_v1", needed=f"interface/primary_mirror_segments.usda,interface/{SUBTREE_OVERLAY_FILE}")
else:
    for overlay_path in (UPSTREAM["segments_overlay"], UPSTREAM["subtree_overlay"]):
        overlay_stage = Usd.Stage.Open(str(overlay_path))
        if overlay_stage is None:
            raise RuntimeError(f"upstream overlay did not open: {overlay_path}")
        found_before = len(assembled_classes)
        for prim in overlay_stage.Traverse():
            label = semantics.read_label(prim, label_attribute=CONTRACT_LABEL_ATTRIBUTE, label_instance=LABEL_INSTANCE)
            if label:
                assembled_classes.add(label)
        stage.step(overlay=overlay_path.name, classes_found=len(assembled_classes) - found_before, classes_total=len(assembled_classes))

LABELS = pd.DataFrame(
    [{"class": name, "id": int(spec["id"]), "subtree": spec["subtree"], "group2_mask": spec["group2_mask"], "present_in_hierarchy": name in assembled_classes} for name, spec in TAXONOMY["classes"].items()]
)
display(LABELS)
if LABELS["id"].duplicated().any() or (LABELS["id"] == int(TAXONOMY["background_id"])).any():
    raise ValueError("semantic class ids must be unique and must not reuse the background id")

PRESENT_CLASSES = int(LABELS["present_in_hierarchy"].sum())
CLASS_IDS = {name: int(spec["id"]) for name, spec in TAXONOMY["classes"].items()}
LABELS_PATH = RUN.dir("interface") / "semantic_labels_v1.json"
if GEOMETRY_READY:
    LABELS_V1 = {
        "schema_version": "semantic_labels_v1",
        "frozen_by_run": RUN.run_id,
        "change_control": "a change after the September 4 freeze is a versioned interface change announced at the all-hands",
        "background_id": TAXONOMY["background_id"],
        "label_attribute": CONTRACT_LABEL_ATTRIBUTE,
        "renderer_schema": f"UsdSemantics LabelsAPI instance {LABEL_INSTANCE} (semantics:labels:{LABEL_INSTANCE}) authored beside the label attribute; the {GROUP2_LABEL_ATTRIBUTE} token carries the same value for the Benchmark generator",
        "group2_mapping": {"rule": "group2_mask is the mask family the Benchmark schema consumes; ids here are v1 ids and are never reused once published"},
        "classes": TAXONOMY["classes"],
        "zone_classes": TAXONOMY["zone_classes"],
        "classes_present_in_hierarchy": PRESENT_CLASSES,
        "classes_total": len(LABELS),
    }
    LABELS_PATH = RUN.write_json(LABELS_PATH, LABELS_V1, role="interface")
stage.done(
    "MEASURED" if GEOMETRY_READY else "BLOCKED",
    classes=len(LABELS),
    present_in_hierarchy=PRESENT_CLASSES,
    zone_classes=len(TAXONOMY["zone_classes"]),
    ids=len(CLASS_IDS),
    path=LABELS_PATH.name if GEOMETRY_READY else "unwritten",
)

# %% [markdown]
# ### 6.2 Composing The Full Hierarchy
#
# Compose the full hierarchy the way every later stage composes it: the delivered geometry under one prim, the upstream rebuild overlays on top, and the composition layer that switches every claimed source copy off at its composed path, binds every rebuilt mesh to the measured material for its class or the textured library by source name, and writes every label in the form the renderer reads. The layer is verified on the composed result before the contract is scored against it.

# %%
# compose the full hierarchy, author the composition layer, and verify what it produced
UPSTREAM_READY = GEOMETRY_READY and MATERIALS_READY
stage = report.start("COMPOSE", overlays=2, library_root=LIBRARY_ROOT, min_bound=COMPOSE_MIN_BOUND_FRACTION, ready=UPSTREAM_READY)
SPEC_DOCUMENT = yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8"))
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in SPEC_DOCUMENT.get("exclude_source_paths", [])]
SCENE_CANDIDATE = RUN.dir("usd") / "scene_v1_1_candidate.usda"
COMPOSE_LAYER = RUN.dir("usd") / "scene_compose_v1.usda"
COMPOSE_REPORT = RUN.dir("reports") / "scene_compose.json"
COMPOSE: dict = {}
COMPOSE_AT_BAR = False
COMPOSED_READY = False
ACTIVE_MESHES = 0
BOUND_FRACTION = 0.0
if not UPSTREAM_READY:
    report.blocked("COMPOSE", "upstream_absent", geometry_ready=GEOMETRY_READY, materials_ready=MATERIALS_READY)
    stage.done("BLOCKED", reason="the composition needs the geometry overlays and the material layers from the upstream stages")
else:
    CANDIDATE_SUBLAYERS = [UPSTREAM["segments_overlay"], UPSTREAM["subtree_overlay"], SEMANTICS_LAYER, UPSTREAM["material_library"], UPSTREAM["measured_materials"]]
    scene.compose_root(SCENE_CANDIDATE, source=REFERENCE_FOR_COMPOSE, sublayers=CANDIDATE_SUBLAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    compose_code = scene_compose.main([
        "--scene", str(SCENE_CANDIDATE),
        "--source", str(REFERENCE_FOR_COMPOSE),
        "--source-root", str(Usd.Stage.Open(str(REFERENCE_FOR_COMPOSE)).GetDefaultPrim().GetPath()),
        "--overlay", str(UPSTREAM["segments_overlay"]),
        "--overlay", str(UPSTREAM["subtree_overlay"]),
        "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
        "--label-instance", LABEL_INSTANCE,
        "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
        "--material-library-root", LIBRARY_ROOT,
        "--measured-material-layer", str(UPSTREAM["measured_materials"]),
        "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
        "--out", str(COMPOSE_LAYER),
        "--report", str(COMPOSE_REPORT),
        "--min-bound-fraction", str(COMPOSE_MIN_BOUND_FRACTION),
    ])
    COMPOSE = json.loads(COMPOSE_REPORT.read_text(encoding="utf-8"))
    RUN.register(COMPOSE_LAYER, role="usd")
    RUN.register(COMPOSE_REPORT, role="report")
    scene.compose_root(SCENE_CANDIDATE, source=REFERENCE_FOR_COMPOSE, sublayers=[COMPOSE_LAYER, *CANDIDATE_SUBLAYERS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    RUN.register(SCENE_CANDIDATE, role="usd")
    # The stage handle is held in a name: a temporary would be freed mid-traversal and expire the range.
    composed = Usd.Stage.Open(str(SCENE_CANDIDATE))
    # a deliberate residual mesh still carries the vocabulary: label every unclaimed active mesh with the residual class,
    # so coverage measures a complete labelling and the residual fraction stays the decomposition verdict
    RESIDUAL_CLASS = str(CONTRACT.get("residual", {}).get("residual_class", "unclassified_structure"))
    residual_overlay = RUN.dir("usd") / "residual_labels.usda"
    residual_overlay.unlink(missing_ok=True)
    residual_stage = Usd.Stage.CreateNew(str(residual_overlay))
    UsdGeom.SetStageUpAxis(residual_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(residual_stage, CONTRACT_METERS_PER_UNIT)
    residual_count = 0
    for prim in composed.Traverse():
        if UsdGeom.Mesh(prim) and prim.IsActive() and not semantics.read_label(prim, label_attribute=CONTRACT_LABEL_ATTRIBUTE, label_instance=LABEL_INSTANCE):
            semantics.author_labels(residual_stage.OverridePrim(prim.GetPath()), RESIDUAL_CLASS, label_attribute=CONTRACT_LABEL_ATTRIBUTE, label_instance=LABEL_INSTANCE, group2_attribute=GROUP2_LABEL_ATTRIBUTE)
            residual_count += 1
    if residual_count:
        residual_stage.GetRootLayer().Save()
        RUN.register(residual_overlay, role="usd")
        CANDIDATE_SUBLAYERS = [residual_overlay, *CANDIDATE_SUBLAYERS]
        scene.compose_root(SCENE_CANDIDATE, source=REFERENCE_FOR_COMPOSE, sublayers=[COMPOSE_LAYER, *CANDIDATE_SUBLAYERS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
        composed = Usd.Stage.Open(str(SCENE_CANDIDATE))
    stage.step(residual_meshes=residual_count, residual_class=RESIDUAL_CLASS, overlay=residual_overlay.name if residual_count else "unwritten")
    ACTIVE_MESHES = sum(1 for p in composed.Traverse() if UsdGeom.Mesh(p))
    BOUND_FRACTION = float(COMPOSE["verification"]["bound_fraction"])
    COMPOSE_AT_BAR = compose_code == 0 and COMPOSE["passed"] and COMPOSE["verification"]["source_copies_active"] == 0
    COMPOSED_READY = True
    display(pd.DataFrame([{"kind": kind, "meshes": count} for kind, count in COMPOSE["verification"]["bound_by_kind"].items()]))
    stage.done(
        "MEASURED" if COMPOSE_AT_BAR else "FAILED",
        claims=COMPOSE["claims"],
        deactivated=COMPOSE["deactivated_source_copies"],
        active_meshes=ACTIVE_MESHES,
        bound_fraction=BOUND_FRACTION,
        labels_missing=COMPOSE["verification"]["labels_missing"],
        exit_code=compose_code,
    )

# %% [markdown]
# ### 6.3 Scoring The Composed Hierarchy
#
# Score the composed hierarchy against the frozen contract. The label-coverage floor is enforceable on this candidate because every mesh the overlays claim now carries its class, so the component and label gaps the check scene showed should close here.

# %%
# score the composed hierarchy against the frozen contract
stage = report.start("COVERAGE", contract=SCENE_CONTRACT.name, floor=LABEL_COVERAGE_FLOOR, ready=COMPOSED_READY)
COVERAGE_REPORT = RUN.dir("reports") / "contract_v1_1_verdict.json"
VERDICT: dict = {}
VERDICT_TABLE = pd.DataFrame()
COMPONENT_FIELDS = pd.DataFrame()
COMPONENTS_PASSING = 0
LABEL_PASSES = False
PER_CLASS = pd.DataFrame()
if not COMPOSED_READY:
    report.blocked("COVERAGE", "composed_scene_absent", geometry_ready=GEOMETRY_READY, materials_ready=MATERIALS_READY)
    stage.done("BLOCKED", reason="no composed candidate exists, so the contract has nothing to score")
else:
    coverage_code = contract_rules.main(["--stage", str(SCENE_CANDIDATE), "--contract", str(SCENE_CONTRACT), "--out", str(COVERAGE_REPORT), "--allow-fail"])
    VERDICT = json.loads(COVERAGE_REPORT.read_text(encoding="utf-8"))
    RUN.register(COVERAGE_REPORT, role="report")
    VERDICT_TABLE = pd.DataFrame(VERDICT["verdicts"])
    display(VERDICT_TABLE[["field", "check", "passed", "expected", "measured"]])

    COMPONENT_FIELDS = VERDICT_TABLE[VERDICT_TABLE["field"].str.startswith("component.")]
    COMPONENTS_PASSING = int(COMPONENT_FIELDS["passed"].sum())
    LABEL_ROW = VERDICT_TABLE[VERDICT_TABLE["field"] == "labels.coverage"]
    LABEL_PASSES = bool(LABEL_ROW["passed"].all()) if not LABEL_ROW.empty else False
    PER_CLASS = pd.DataFrame([{"class": name, "meshes": count} for name, count in COMPOSE["verification"]["per_class"].items()])
    display(PER_CLASS)
    stage.done(
        "MEASURED",
        checks=VERDICT["checks"],
        failures=VERDICT["failures"],
        components_passing=f"{COMPONENTS_PASSING}/{len(COMPONENT_FIELDS)}",
        label_coverage_passes=LABEL_PASSES,
        classes_in_scene=len(PER_CLASS),
        exit_code=coverage_code,
    )

# %% [markdown]
# ### 6.4 Gate Progress Within The Run
#
# The gate's value is that it moves. Plot each contract field's verdict on the composed candidate against the check-scene baseline from section 5, so the composition's effect is a measured trajectory rather than a claim that things improved.

# %%
# chart the composed verdict against the check-scene baseline, field by field
stage = report.start("GATE FIGURE", baseline="check_scene", candidate="composed_hierarchy", ready=bool(SCENE_VERDICT) and bool(VERDICT))
CLOSED: list[str] = []
STILL_OPEN: list[str] = []
REGRESSED: list[str] = []
NO_REGRESSION = False
if not (SCENE_VERDICT and VERDICT):
    stage.done("SKIPPED", reason="nothing to show: the trajectory needs both the check-scene and the composed verdicts")
else:
    was_failing = {v["field"] for v in SCENE_VERDICT["verdicts"] if not v["passed"]}
    now_failing = {v["field"] for v in VERDICT["verdicts"] if not v["passed"]}
    CLOSED = sorted(was_failing - now_failing)
    STILL_OPEN = sorted(now_failing)
    REGRESSED = sorted(now_failing - was_failing)
    NO_REGRESSION = not REGRESSED

    def verdict_colour(field: str, passed: bool) -> str:
        """Colour a contract field by whether it passes and whether composition changed it."""
        if passed:
            return figures.ACCENT if field in CLOSED else "#4da3ff"
        return "#ff6b6b" if field in REGRESSED else "#e5c07b"

    fig, ax = plt.subplots(figsize=(11, max(3.0, 0.42 * len(VERDICT_TABLE))))
    colours = [verdict_colour(row["field"], row["passed"]) for _, row in VERDICT_TABLE.iterrows()]
    ax.barh(VERDICT_TABLE["field"], [1] * len(VERDICT_TABLE), color=colours)
    ax.set_xticks([])
    ax.set_xlabel("green closed by composition, blue already passing, amber still open, red regressed")
    ax.set_title(f"Frozen contract against the composed candidate, {len(CLOSED)} closed by composition, {len(STILL_OPEN)} open, {len(REGRESSED)} regressed")
    figures.publish(
        fig,
        RUN.dir("figures") / "gate_progress.png",
        subject="per-field contract verdict with the fields composition closed distinguished from those already passing, still open or regressed",
        sidecar={"run_id": RUN.run_id, "closed_by_composition": CLOSED, "still_open": STILL_OPEN, "regressed": REGRESSED, "checks": VERDICT["checks"]},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", closed=len(CLOSED), still_open=len(STILL_OPEN), regressed=len(REGRESSED), no_regression=NO_REGRESSION)

# %% [markdown]
# ## 7. Label Coverage On Renderer Masks
#
# ### 7.1 Budget, Rig & Per-View Validation Lighting
#
# Label coverage is scored on the masks the renderer produces, not on an attribute the renderer never reads, so the composed candidate renders through the canonical rig the geometry stage published and every view carries its own validation sun. The variant layer swings one distant sun toward each camera by a configured azimuth and elevation offset, and a base layer authors the sun's intensity and angular size at the week 1 stand-in values, because the calibrated environment belongs to a later stage this one may not consume and a mask needs a lit subject only for the exposure ladder to bracket against.

# %%
# load the canonical rig, author the coverage sun and per-view variants, and assert the budget
TEL.set_phase("label_coverage_on_renderer_masks")
stage = report.start(
    "COVERAGE RIG",
    views=",".join(RENDER_VALIDATE_VIEW_NAMES) or "all",
    px=f"{RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}",
    total_spp=RENDER_VALIDATE_TOTAL_SPP,
    required_mib=RENDER_VALIDATE_REQUIRED_MIB,
    sun_offsets_deg=f"az={RENDER_SUN_AZIMUTH_OFFSET_DEG},el={RENDER_SUN_ELEVATION_OFFSET_DEG}",
)
SCENE_COVERAGE = RUN.dir("usd") / "scene_v1_1_validation.usda"
VIEWS: list[dict] = []
VALIDATION_SUN_DIRECTIONS: dict[str, list[float]] = {}
ENVELOPE_RADIUS_M = 0.0
RENDER_BLOCKER = ""
if not COMPOSED_READY:
    RENDER_BLOCKER = f"composed scene or rig absent: geometry_ready={GEOMETRY_READY} composed_ready={COMPOSED_READY}"
    report.blocked("COVERAGE RIG", "inputs_absent", geometry_ready=GEOMETRY_READY, composed_ready=COMPOSED_READY)
else:
    ENVELOPE = scene.envelope(composed)
    ENVELOPE_RADIUS_M = float(ENVELOPE["radius_m"])
    VIEWS = renderstage.rig_views(UPSTREAM["camera_rig"], names=tuple(RENDER_VALIDATE_VIEW_NAMES))
    COVERAGE_SUN_BASE = RUN.dir("usd") / "coverage_sun_base.usda"
    sun_base_stage = Usd.Stage.CreateNew(str(COVERAGE_SUN_BASE))
    UsdGeom.SetStageUpAxis(sun_base_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(sun_base_stage, CONTRACT_METERS_PER_UNIT)
    sun_world = UsdGeom.Xform.Define(sun_base_stage, "/World")
    sun_base_stage.SetDefaultPrim(sun_world.GetPrim())
    UsdGeom.Xform.Define(sun_base_stage, "/World/Environment")
    coverage_sun = UsdLux.DistantLight.Define(sun_base_stage, "/World/Environment/Sun")
    coverage_sun.CreateIntensityAttr(float(RAW_LIGHT_INTENSITY))
    coverage_sun.CreateAngleAttr(float(RAW_LIGHT_ANGLE_DEG))
    sun_base_stage.GetRootLayer().Save()
    RUN.register(COVERAGE_SUN_BASE, role="usd")
    stage.step(sun_base=COVERAGE_SUN_BASE.name, intensity=float(RAW_LIGHT_INTENSITY), angle_deg=float(RAW_LIGHT_ANGLE_DEG))

    VALIDATION_SUN_LAYER = RUN.dir("usd") / "validation_sun_v1.usda"
    VALIDATION_SUN_DIRECTIONS = validation_sun.author(
        VALIDATION_SUN_LAYER, VIEWS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT,
        azimuth_offset_deg=RENDER_SUN_AZIMUTH_OFFSET_DEG, elevation_offset_deg=RENDER_SUN_ELEVATION_OFFSET_DEG,
        elevation_limit_deg=RENDER_SUN_ELEVATION_LIMIT_DEG, default_selection=RENDER_EXPOSURE_CALIBRATION_VIEW, step=stage.step,
    )
    RUN.register(VALIDATION_SUN_LAYER, role="usd")
    validation_sun.wrap(SCENE_COVERAGE, [VALIDATION_SUN_LAYER, COVERAGE_SUN_BASE, SCENE_CANDIDATE], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    RUN.register(SCENE_COVERAGE, role="usd")
    VIEWS = [dict(view, variant={"set": "validationSun", "selection": view["name"]}) for view in VIEWS]
    display(pd.DataFrame(VIEWS))
    try:
        allocation.require(GRANTED, RENDER_VALIDATE_REQUIRED_MIB, what=f"the {len(VIEWS)}-view label coverage set at {RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}")
    except allocation.AllocationError as exc:
        RENDER_BLOCKER = str(exc)
RENDER_CAN_RUN = bool(VIEWS) and not RENDER_BLOCKER
stage.done(
    "MEASURED" if RENDER_CAN_RUN else "BLOCKED",
    views=len(VIEWS),
    sun_variants=len(VALIDATION_SUN_DIRECTIONS),
    coverage_scene=SCENE_COVERAGE.name,
    envelope_radius_m=ENVELOPE_RADIUS_M,
    can_run=RENDER_CAN_RUN,
    required_mib=RENDER_VALIDATE_REQUIRED_MIB,
    granted_mib=GRANTED.budget_mib,
    blocker=RENDER_BLOCKER or "none",
)

# %% [markdown]
# ### 7.2 Running The Set
#
# The capture runs as a container job step inside this allocation. The renderer switches each view's validationSun variant before posing, brackets the exposure per view under that view's sun, chooses the time inside the band, then renders the view with every annotator and keeps the renderer's own label map beside each mask; the sidecar records the variant selection and the chosen ladder alongside the settings. A finished set with unchanged inputs is reused from the cache and reported as such. Where the budget cannot carry it, the stage blocks with its deficit; it does not render fewer views at a lower resolution and call the floor met.

# %%
# run the label coverage render set as an in-allocation container step, or record why it could not run
stage = report.start("CAPTURE", views=len(VIEWS), mode="in-allocation job step", timeout_s=RENDER_VALIDATE_TIMEOUT_S, calibration_view=RENDER_EXPOSURE_CALIBRATION_VIEW, exposure_scope=RENDER_EXPOSURE_SCOPE)
RENDER_DIR = RUN.dir("renders")
CAPTURE_REPORT = RENDER_DIR / "capture_report.json"
RENDERS_MEASURED = False
CAPTURE: dict = {}
CAPTURE_STATUS = "BLOCKED"
if not RENDER_CAN_RUN:
    report.blocked("CAPTURE", "coverage_render_blocked", detail=RENDER_BLOCKER or "no rig views resolved", required_mib=RENDER_VALIDATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
else:
    result = renderstage.capture(
        name="label_coverage",
        render_category="presentation",
        stage_path=SCENE_COVERAGE,
        views=VIEWS,
        out_dir=RENDER_DIR,
        log_path=RUN.dir("logs") / "label_coverage.log",
        width=RENDER_VALIDATE_WIDTH,
        height=RENDER_VALIDATE_HEIGHT,
        total_spp=RENDER_VALIDATE_TOTAL_SPP,
        knobs=K.values(),
        exposure_mode="ladder",
        exposure_time_s=float(EXPOSURE_LADDER.split(",")[0]),
        calibration_view=RENDER_EXPOSURE_CALIBRATION_VIEW,
        exposure_scope=RENDER_EXPOSURE_SCOPE,
        require_semantic_classes=REQUIRE_SEMANTIC_CLASSES,
        max_unlabelled_fraction=MAX_UNLABELLED_FRACTION,
        timeout_s=RENDER_VALIDATE_TIMEOUT_S,
        cache=CACHE,
        extra_flags=["--variant-prim", "/World/Environment", "--variant-settle-updates", str(RENDER_VARIANT_SETTLE_UPDATES)],
    )
    CAPTURE_STATUS = result.status
    if result.ok:
        CAPTURE = result.report
        RUN.register(CAPTURE_REPORT, role="report")
        RENDERS_MEASURED = True
    else:
        report.blocked("CAPTURE", "container_step_failed", detail=result.reason, log=str(result.log_path))
SIDECARS_COMPLETE = bool(CAPTURE.get("views", 0) == len(VIEWS)) if RENDERS_MEASURED else False
stage.done(CAPTURE_STATUS if RENDERS_MEASURED else "BLOCKED", rendered=CAPTURE.get("views", 0), expected=len(VIEWS), sidecars_complete=SIDECARS_COMPLETE)

# %% [markdown]
# ### 7.3 The Frames, Masks & Coverage
#
# The evidence of the coverage claim is the masks. Show every view with its depth, semantic and instance masks, score the rendered classes and the unlabelled fraction per view against the configured bars, and plot the subject luminance per view against the exposure band. Where the set did not render the stage says so and draws nothing, because a coverage number without a mask behind it would be an invention.

# %%
# show the rendered frames and masks, score mask coverage per view, and plot the exposure per view
stage = report.start("COVERAGE FIGURE", rendered=RENDERS_MEASURED, views=len(VIEWS))
RENDERED_CLASSES: list[str] = []
MASKS_AT_BAR = False
EXPOSURE_IN_BAND = 0
MASK_COVERAGE_MIN = 0.0
if RENDERS_MEASURED:
    LOADED = [renders.load_view(RENDER_DIR, v["name"]) for v in VIEWS]
    RENDERED_CLASSES = sorted({cls for view in LOADED for cls in view["sidecar"]["semantic"]["classes_present"]})
    UNLABELLED = pd.DataFrame([
        {"view": v["name"], "sun_variant": (view["sidecar"].get("variant") or {}).get("selection", "none"), "classes_present": len(view["sidecar"]["semantic"]["classes_present"]), "unlabelled_fraction": view["sidecar"]["semantic"]["unlabelled_fraction"], "median": view["sidecar"]["rgb_stats"]["median"], "clipped_fraction": view["sidecar"]["rgb_stats"]["clipped_fraction"], "exposure_time_s": view["sidecar"]["exposure"]["exposure_time_s"]}
        for v, view in zip(VIEWS, LOADED, strict=True)
    ])
    UNLABELLED["mask_coverage"] = 1.0 - UNLABELLED["unlabelled_fraction"]
    display(UNLABELLED)
    MASK_COVERAGE_MIN = float(UNLABELLED["mask_coverage"].min())
    EXPOSURE_IN_BAND = int(((UNLABELLED["median"] >= EXPOSURE_BAND_LOW) & (UNLABELLED["median"] <= EXPOSURE_BAND_HIGH) & (UNLABELLED["clipped_fraction"] <= EXPOSURE_CLIPPED_MAX)).sum())
    MASKS_AT_BAR = bool((UNLABELLED["classes_present"] >= REQUIRE_SEMANTIC_CLASSES).all() and (UNLABELLED["unlabelled_fraction"] <= MAX_UNLABELLED_FRACTION).all())
    fig = montage.grid_figure(LOADED, kinds=("rgb", "depth", "semantic", "instance"), max_views=len(LOADED), title=f"Label coverage set, {len(LOADED)} views at {RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}, {RENDER_VALIDATE_TOTAL_SPP} spp")
    figures.publish(
        fig,
        RUN.dir("figures") / "render_montage.png",
        subject="every rendered view with its depth, semantic mask with the renderer's class legend, and instance mask",
        sidecar={"run_id": RUN.run_id, "views": [v["name"] for v in VIEWS], "rendered_classes": RENDERED_CLASSES, "per_view": UNLABELLED.to_dict(orient="records")},
        dpi=FIGURE_DPI,
    )
    fig = montage.exposure_histogram_figure({view["sidecar"]["view"]: renders.subject_luminance(view, EXPOSURE_DEPTH_BACKGROUND_FACTOR) for view in LOADED}, band=(EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH), medians={row["view"]: row["median"] for _, row in UNLABELLED.iterrows()})
    figures.publish(
        fig,
        RUN.dir("figures") / "render_exposure.png",
        subject="subject-pixel luminance distribution per rendered view against the exposure band, each view under its own validation sun and calibrated exposure",
        sidecar={"run_id": RUN.run_id, "band": [EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH], "per_view": UNLABELLED.to_dict(orient="records"), "in_band": EXPOSURE_IN_BAND, "sun_directions": VALIDATION_SUN_DIRECTIONS},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", views=len(LOADED), rendered_classes=len(RENDERED_CLASSES), hierarchy_classes=len(PER_CLASS), masks_at_bar=MASKS_AT_BAR, mask_coverage_min=MASK_COVERAGE_MIN, exposure_in_band=f"{EXPOSURE_IN_BAND}/{len(UNLABELLED)}")
else:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.text(0.5, 0.5, f"nothing to show:\n{RENDER_BLOCKER or 'the coverage set did not render'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
    figures.publish(
        fig,
        RUN.dir("figures") / "render_montage.png",
        subject="placeholder recording why the label coverage set did not render",
        sidecar={"run_id": RUN.run_id, "rendered": False, "blocker": RENDER_BLOCKER or "capture did not run", "status": CAPTURE_STATUS},
        dpi=FIGURE_DPI,
    )
    stage.done("SKIPPED", reason="nothing to show: the coverage set did not render, so there are no frames, masks or exposures to plot")

# %% [markdown]
# ## 8. Acceptance & Close-Out
#
# ### 8.1 Acceptance Criteria
#
# The protocol's criteria are scored here from measurements made above, each carrying the artifact its evidence lives in. A criterion nobody could measure is recorded blocked rather than passed, and a blocked criterion keeps the run from being green.

# %%
# score every criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=6)
ACCEPT.record(
    "LAB-01",
    "The tracked taxonomy covers every planned hierarchy subtree at the configured floor with unique ids that never reuse the background",
    passed=TAXONOMY_VALID,
    measured=f"subtree_coverage={SUBTREE_COVERAGE:.3f} floor={TAXONOMY_MIN_SUBTREE_COVERAGE:.3f} missing={','.join(missing_subtrees) or 'none'} orphans={len(orphan_classes)} ids_unique={IDS_UNIQUE}",
    evidence=str(TAXONOMY_REPORT),
)
ACCEPT.record(
    "LAB-02",
    "The semantics layer and zones load as prims with every radius derived from the measured envelope by a documented ratio",
    passed=(len(ZONES) == COMPOSED_ZONES and len(ZONES) > 0) if CHECK_SCENE_READY else None,
    measured=(f"zones_authored={len(ZONES)} zones_in_check_scene={COMPOSED_ZONES} envelope_m={BOUNDING_RADIUS_M:.2f}" if CHECK_SCENE_READY else f"zones_authored={len(ZONES)} unmeasured on a composed scene: materials_ready={MATERIALS_READY}"),
    evidence=str(SEMANTICS_LAYER),
)
ACCEPT.record(
    "LAB-03",
    "The structural stage exits nonzero on a broken contract, is green on the governed expected-gap allowlist, and the Asset Validator stays within its error budget",
    passed=(VALIDATOR_DISCRIMINATES and STRUCTURAL_GREEN and VALIDATOR_WITHIN_BUDGET) if CHECK_SCENE_READY else None,
    measured=(f"discriminates={VALIDATOR_DISCRIMINATES} gaps={len(EXPECTED_GAPS)} ungoverned={len(UNGOVERNED_GAPS)} validator_unexplained={VALIDATOR_SCORE['unexplained_errors']} governed={VALIDATOR_SUMMARY['errors'] - VALIDATOR_SCORE['unexplained_errors']} budget={VALIDATOR_MAX_ERRORS}" if CHECK_SCENE_READY else f"unmeasured: check scene blocked, materials_ready={MATERIALS_READY}; validator_unexplained={VALIDATOR_SCORE['unexplained_errors']}"),
    evidence=str(STRUCTURAL_REPORT) if CHECK_SCENE_READY else "none",
)
ACCEPT.record(
    "LAB-04",
    "Labels v1 is frozen with stable ids and every class present in the upstream hierarchy corresponds to a subtree",
    passed=(PRESENT_CLASSES > 0 and LABELS_PATH.exists() and len(CLASS_IDS) == len(LABELS)) if GEOMETRY_READY else None,
    measured=(f"classes={len(LABELS)} present_in_hierarchy={PRESENT_CLASSES} ids={len(CLASS_IDS)} zone_classes={len(TAXONOMY['zone_classes'])}" if GEOMETRY_READY else f"unmeasured: geometry upstream absent, missing={','.join(UPSTREAM_MISSING) or 'none'}"),
    evidence=str(LABELS_PATH) if GEOMETRY_READY else "none",
)
ACCEPT.record(
    "LAB-05",
    "The full hierarchy composes with every active rebuilt mesh bound and labelled, and the contract's component and label checks close on the composed candidate without regression",
    passed=(COMPOSE_AT_BAR and LABEL_PASSES and NO_REGRESSION and len(COMPONENT_FIELDS) == COMPONENTS_PASSING) if COMPOSED_READY else None,
    measured=(f"compose_at_bar={COMPOSE_AT_BAR} bound_fraction={BOUND_FRACTION:.3f} label_coverage_passes={LABEL_PASSES} components_passing={COMPONENTS_PASSING}/{len(COMPONENT_FIELDS)} closed={len(CLOSED)} regressed={len(REGRESSED)}" if COMPOSED_READY else f"unmeasured: geometry_ready={GEOMETRY_READY} materials_ready={MATERIALS_READY}"),
    evidence=str(COVERAGE_REPORT) if COMPOSED_READY else "none",
)
ACCEPT.record(
    "LAB-06",
    "The labels reach the renderer: every coverage view carries at least the required classes with at most the configured unlabelled fraction, under a calibrated in-band exposure with a complete sidecar per render",
    passed=(SIDECARS_COMPLETE and MASKS_AT_BAR and len(VIEWS) == EXPOSURE_IN_BAND) if RENDERS_MEASURED else None,
    measured=(f"rendered={CAPTURE.get('views', 0)}/{len(VIEWS)} status={CAPTURE_STATUS} sidecars_complete={SIDECARS_COMPLETE} rendered_classes={len(RENDERED_CLASSES)} mask_coverage_min={MASK_COVERAGE_MIN:.4f} masks_at_bar={MASKS_AT_BAR} exposure_in_band={EXPOSURE_IN_BAND}/{len(VIEWS)}" if RENDERS_MEASURED else f"unmeasured: {RENDER_BLOCKER or 'capture failed or was blocked'}"),
    evidence=str(CAPTURE_REPORT) if RENDERS_MEASURED else "none",
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 8.2 Acceptance Figure
#
# One view of where the run stands, so the verdict is legible without reading the table.

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPT.criteria))
table = ACCEPT.frame()
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(11, max(2.8, 0.62 * len(table))))
ax.barh(table["id"], [1] * len(table), color=[palette[v] for v in table["verdict"]])
for position, (_, row) in enumerate(table.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:76]}", va="center", fontsize=8, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{EXPERIMENT} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(
    fig,
    RUN.dir("figures") / "acceptance.png",
    subject="verdict and measurement for every acceptance criterion of this stage",
    sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 8.3 Published Interface
#
# Four artifacts leave this stage under the names the frozen weeks published: the semantics and zone layer, the labels v1 record, the composition layer, and the composed candidate. A target whose composition labelled residual meshes also publishes its residual overlay, so every downstream composition carries the complete labelling rather than rediscovering the gap. Each is installed into this run's interface directory, where the downstream stages read it through the run lookup, and into the attempt interface, with the deployed bytes verified after every copy.

# %%
# install the published artifacts into the run and attempt interfaces and verify the deployed bytes
PUBLISH_ARTIFACTS = [SEMANTICS_LAYER, LABELS_PATH, COMPOSE_LAYER, SCENE_CANDIDATE]
RESIDUAL_OVERLAY = RUN.dir("usd") / "residual_labels.usda"
if RESIDUAL_OVERLAY.exists():
    PUBLISH_ARTIFACTS.append(RESIDUAL_OVERLAY)
stage = report.start("PUBLISH", destination=INTERFACE_DIR, candidates=len(PUBLISH_ARTIFACTS))
published_rows = []
for source in PUBLISH_ARTIFACTS:
    if not source.exists():
        report.blocked("PUBLISH", "artifact_absent", artifact=source.name, detail="its producing section was blocked upstream")
        continue
    if source.parent != RUN.dir("interface"):
        renderstage.publish_layer(source, RUN.dir("interface") / source.name)
    deployed = renderstage.publish_layer(source, INTERFACE_DIR / source.name)
    published_rows.append({"artifact": source.name, "deployed_to": str(deployed), "bytes": deployed.stat().st_size, "sha256": run.sha256_file(deployed)[:16]})
    stage.step(artifact=source.name, kib=deployed.stat().st_size / 1024)
PUBLISHED = pd.DataFrame(published_rows)
display(PUBLISHED if len(PUBLISHED) else pd.DataFrame([{"published": 0, "note": "every candidate artifact was blocked upstream"}]))
stage.done("AUTHORED" if len(PUBLISHED) else "BLOCKED", published=len(PUBLISHED), of=len(PUBLISH_ARTIFACTS), destination=INTERFACE_DIR)

# %% [markdown]
# ### 8.4 Run Manifest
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
# #### Compute Across The Run
#
# What the run cost on this host, sampled throughout rather than estimated afterwards. The coverage render in section 7 is the only stage that reads a device, so the GPU series should rise in that phase and stay flat everywhere else.

# %%
# stop sampling and plot what the notebook consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="nothing to show: the notebook completed inside one sampling interval", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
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
# The plot shows the shape of the run; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM. The NVTX table combines the named range statistics every container render step measured on its own clock, so stage load, render, readback and encode carry counts and spread whether or not a profiler was attached.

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
# ### 8.5 Run Summary
#
# What is true now that was not before, the artifacts a reader should open first, and the verdict the downstream stages will gate on.

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "upstream_missing": UPSTREAM_MISSING,
    "taxonomy_classes": len(TAXONOMY["classes"]),
    "taxonomy_subtree_coverage": SUBTREE_COVERAGE,
    "taxonomy_valid": TAXONOMY_VALID,
    "zones_authored": len(ZONES),
    "envelope_radius_m": BOUNDING_RADIUS_M,
    "check_scene_ready": CHECK_SCENE_READY,
    "structural_gaps": len(EXPECTED_GAPS),
    "ungoverned_gaps": UNGOVERNED_GAPS,
    "validator_discriminates": VALIDATOR_DISCRIMINATES,
    "validator_issues": VALIDATOR_SUMMARY["total"],
    "validator_errors": VALIDATOR_SUMMARY["errors"],
    "label_classes": len(LABELS),
    "labels_present_in_hierarchy": PRESENT_CLASSES,
    "composed_ready": COMPOSED_READY,
    "compose_at_bar": COMPOSE_AT_BAR,
    "compose_bound_fraction": BOUND_FRACTION,
    "active_meshes": ACTIVE_MESHES,
    "contract_checks": VERDICT.get("checks", 0),
    "gaps_closed_by_composition": CLOSED,
    "gaps_open": STILL_OPEN,
    "regressed": REGRESSED,
    "label_coverage_passes": LABEL_PASSES,
    "renders_measured": RENDERS_MEASURED,
    "render_status": CAPTURE_STATUS,
    "rendered_classes": RENDERED_CLASSES,
    "mask_coverage_min": MASK_COVERAGE_MIN if RENDERS_MEASURED else None,
    "masks_at_bar": MASKS_AT_BAR,
    "exposure_in_band": EXPOSURE_IN_BAND,
    "render_blocker": RENDER_BLOCKER or "none",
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
# ### 8.6 Feeds Into
#
# `physics_overlay_v1` consumes the composed labelled candidate and the zone layer this run published, and `validation_renders_v1` consumes the labels v1 record and the same composed scene through the attempt chain; `release_gate_v1` re-runs the frozen contract against whatever those stages assemble, so the verdicts recorded here are the baseline the release gate compares against.
