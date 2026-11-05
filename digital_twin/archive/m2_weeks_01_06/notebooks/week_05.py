# %% [markdown]
# # Week 5: Release Candidate & Gate Dry Run
#
# Digital Twin, Phase 2, week 5, covering Monday August 24 to Sunday August 30, with G1-02 and G1-04 both targeted for Friday August 28 and DP-G1-A on the same day.
#
# Assemble the release candidate entirely from published layers and run it against the G1-02 acceptance checks: eighteen individually posable segments, five separate sunshield layers, a renderer-readable class on every active mesh, and an asset-validator pass scored after a topology repair overlay brings the export's defect classes to zero, with every remaining finding matched to a mesh- and issue-specific allowlist entry. Attempt G1-04 by rendering each named lighting preset under an exposure calibrated on the scene itself, checking subject-pixel luminance against the band, carrying the calibration on the variant and in every sidecar, and reproducing one render from its sidecar alone.
#
# Gate every published reference dimension on the candidate, each with a declared measurement type, coordinate frame and deployment state, scoring documented model deviations against their measured expectation and drawing the measurement endpoints on the asset itself, and evaluate DP-G1-A by reading the level-of-detail curve weeks 3 and 4 measured against the noise floor, then paint the remaining geometric error onto the asset with NVIDIA Warp nearest-surface queries for the candidate against the delivered export and for every regenerated level-of-detail overlay. Author the rebuildStage variant set over the published layer stack and render the reconstruction filmstrip through the canonical rig at one calibrated exposure, so the telescope's rebuild from raw import to release candidate is visible stage by stage with difference heatmaps between consecutive stages. Then run the eight-dimension acceptance gate in dry-run mode against the candidate and this week's release render set; the acceptance cells at the end compute PASS, FAIL or BLOCKED from the run's own artifacts.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Parameters](#1-setup--parameters)
# - [2. Rebuild Closure](#2-rebuild-closure)
# - [3. Scale & Frames Validation](#3-scale--frames-validation)
# - [4. Lighting Closure](#4-lighting-closure)
# - [5. Reconstruction Filmstrip](#5-reconstruction-filmstrip)
# - [6. Working LOD Decision](#6-working-lod-decision)
# - [7. Gate Dry Run](#7-gate-dry-run)
# - [8. Acceptance & Close-Out](#8-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Parameters
#
# ### 1.1 Imports, Allocation & Baseline

# %%
# imports
import json
import platform
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from dtlib import (
    acceptance,
    allocation,
    cache,
    config,
    dimensions,
    figures,
    geometry_metrics,
    imagecompare,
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
from programs import (
    acceptance_report,
    asset_validate,
    contract_rules,
    exposure,
    lod_decimate,
    physics_overlay,
    rebuild_stages,
    scene_compose,
    topology_repair,
    validation_sun,
)

NOTEBOOK_STARTED = time.perf_counter()
WEEK = "week_05"
TEAM_ROOT = Path("/data/groups/digital_twin")
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()
PLAN = run.assert_plan_baseline(TEAM_ROOT / "plans" / "plan_revision.json")
SEEDED = run.seed_everything()
report.defined("ENV", week=WEEK, python=platform.python_version(), usd=".".join(str(p) for p in Usd.GetVersion()), plan_revision=PLAN["revision"], seed=run.PROJECT_SEED, allocation=GRANTED.source, budget_mib=GRANTED.budget_mib)

# %% [markdown]
# ### 1.2 Parameters

# %%
# resolve every parameter, then freeze the registry
K = config.Registry(WEEK, TEAM_ROOT / "config" / f"{WEEK}.yaml")
RUNS_ROOT = K("RUNS_ROOT", TEAM_ROOT / "runs", config.as_path)
MLFLOW_TASK_ID = K("MLFLOW_TASK_ID", "G1-04")
DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", TEAM_ROOT / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", TEAM_ROOT / "interface_test", config.as_path), note="test mode reads and publishes its own tree so a pre-check can never overwrite the live interface")
MODEL_A_STAGE = K("MODEL_A_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
SUBTREE_SPEC = K("SUBTREE_SPEC", TEAM_ROOT / "config" / "subtree_spec.yaml", config.as_path)
RELEASE_PROVENANCE = K("RELEASE_PROVENANCE", TEAM_ROOT / "config" / "release_provenance.yaml", config.as_path, note="the source, licence and intended use the candidate manifest records per file, the same rules the release manifest uses")
REFERENCE_DIMENSIONS = K("REFERENCE_DIMENSIONS", TEAM_ROOT / "config" / "reference_dimensions.yaml", config.as_path)
LIGHTING_PRESETS = K("LIGHTING_PRESETS", TEAM_ROOT / "config" / "lighting_presets.yaml", config.as_path)
OWNERS = K("OWNERS", TEAM_ROOT / "config" / "owners.yaml", config.as_path)
VALIDATOR_ALLOWLIST = K("VALIDATOR_ALLOWLIST", TEAM_ROOT / "config" / "validator_allowlist.yaml", config.as_path)

PRIMARY_MIRROR_SEGMENTS = K("PRIMARY_MIRROR_SEGMENTS", 18, int, units="prims")
SUNSHIELD_LAYERS = K("SUNSHIELD_LAYERS", 5, int, units="prims")
LABEL_COVERAGE_FLOOR = K("LABEL_COVERAGE_FLOOR", 1.0, float, units="fraction")
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction")

SCALE_TOLERANCE_FRACTION = K("SCALE_TOLERANCE_FRACTION", 0.05, float, units="fraction")
SCALE_OVERLAY_POINTS = K("SCALE_OVERLAY_POINTS", 20000, int, test=K("SCALE_OVERLAY_POINTS_TEST", 4000, int), units="points")
VALIDATOR_MAX_ERRORS = K("VALIDATOR_MAX_ERRORS", 0, int, units="issues")
VALIDATOR_ISSUE_SAMPLE = K("VALIDATOR_ISSUE_SAMPLE", 25, int, units="messages")
REPAIR_DEFECT_REGIONS = K("REPAIR_DEFECT_REGIONS", 3, int, units="regions")

CAMERA_RIG_VIEWS = K("CAMERA_RIG_VIEWS", INTERFACE_DIR / "camera_rig_v1.json", config.as_path)
RELEASE_RENDER_VIEW_NAMES = K("RELEASE_RENDER_VIEW_NAMES", "", config.as_str_list, test=K("RELEASE_RENDER_VIEW_NAMES_TEST", "mirror_face_on,sunshield_top,three_quarter_upper", config.as_str_list), note="empty renders every rig view")
RELEASE_RENDER_PRESETS = K("RELEASE_RENDER_PRESETS", 0, int, test=K("RELEASE_RENDER_PRESETS_TEST", 1, int), units="presets", note="zero renders every preset")
LIGHTING_WIDTH = K("LIGHTING_WIDTH", 1920, int, test=K("LIGHTING_WIDTH_TEST", 640, int), units="px")
LIGHTING_HEIGHT = K("LIGHTING_HEIGHT", 1080, int, test=K("LIGHTING_HEIGHT_TEST", 360, int), units="px")
LIGHTING_TOTAL_SPP = K("LIGHTING_TOTAL_SPP", 128, int, test=K("LIGHTING_TOTAL_SPP_TEST", 16, int), units="samples")
LIGHTING_TIMEOUT_S = K("LIGHTING_TIMEOUT_S", 7200.0, float, units="s")
LIGHTING_REQUIRED_MIB = K("LIGHTING_REQUIRED_MIB", 11602, int, units="MiB")
RELEASE_CAPTURE_WORKERS = K("RELEASE_CAPTURE_WORKERS", 3, int, test=K("RELEASE_CAPTURE_WORKERS_TEST", 2, int), units="workers")
FILMSTRIP_CAPTURE_WORKERS = K("FILMSTRIP_CAPTURE_WORKERS", 1, int, test=K("FILMSTRIP_CAPTURE_WORKERS_TEST", 1, int), units="workers")
CAPTURE_CPUS_PER_WORKER = K("CAPTURE_CPUS_PER_WORKER", 4, int, units="CPU threads per worker")
LIGHTING_REPRODUCTION_CHECK = K("LIGHTING_REPRODUCTION_CHECK", True, config.as_bool)
RELEASE_CALIBRATION_VIEW = K("RELEASE_CALIBRATION_VIEW", "three_quarter_upper", note="the filmstrip view bracketed first and probed; preset metering views are computed per preset from the sun geometry instead")
REQUIRE_SEMANTIC_CLASSES = K("REQUIRE_SEMANTIC_CLASSES", 2, int, units="classes")
MAX_UNLABELLED_FRACTION = K("MAX_UNLABELLED_FRACTION", 0.01, float, units="fraction")

REBUILD_VARIANT_SET = K("REBUILD_VARIANT_SET", "rebuildStage")
RAW_INTERFACE_DIR = K("RAW_INTERFACE_DIR", INTERFACE_DIR / "raw_import_model_a", config.as_path)
REBUILD_INTERFACE_DIR = K("REBUILD_INTERFACE_DIR", INTERFACE_DIR / "rebuild_stages_v1", config.as_path)
FILMSTRIP_VIEW_NAMES = K("FILMSTRIP_VIEW_NAMES", "", config.as_str_list, test=K("FILMSTRIP_VIEW_NAMES_TEST", "mirror_face_on,three_quarter_upper", config.as_str_list), note="empty renders every rig view")
FILMSTRIP_WIDTH = K("FILMSTRIP_WIDTH", 1280, int, test=K("FILMSTRIP_WIDTH_TEST", 480, int), units="px")
FILMSTRIP_HEIGHT = K("FILMSTRIP_HEIGHT", 720, int, test=K("FILMSTRIP_HEIGHT_TEST", 270, int), units="px")
FILMSTRIP_TOTAL_SPP = K("FILMSTRIP_TOTAL_SPP", 64, int, test=K("FILMSTRIP_TOTAL_SPP_TEST", 16, int), units="samples")
FILMSTRIP_REQUIRED_MIB = K("FILMSTRIP_REQUIRED_MIB", LIGHTING_REQUIRED_MIB, int, units="MiB")
FILMSTRIP_SUN_AZIMUTH_OFFSET_DEG = K("FILMSTRIP_SUN_AZIMUTH_OFFSET_DEG", 30.0, float, units="deg", note="filmstrip sun azimuth offset from each camera direction; nonzero keeps shading form-revealing and steers the mirror's specular lobe off the lens")
FILMSTRIP_SUN_ELEVATION_OFFSET_DEG = K("FILMSTRIP_SUN_ELEVATION_OFFSET_DEG", 15.0, float, units="deg", note="filmstrip sun elevation offset from each camera direction")
FILMSTRIP_SUN_ELEVATION_LIMIT_DEG = K("FILMSTRIP_SUN_ELEVATION_LIMIT_DEG", 85.0, float, units="deg", note="ceiling on the filmstrip sun elevation magnitude, keeping the direction off the spherical parameterisation pole")
FILMSTRIP_VARIANT_SETTLE_UPDATES = K("FILMSTRIP_VARIANT_SETTLE_UPDATES", 8, int, units="updates", note="app updates after each validationSun switch so composition and the RTX scene settle before posing")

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
EXPOSURE_REPRODUCTION_TOLERANCE = K("EXPOSURE_REPRODUCTION_TOLERANCE", 0.02, float, units="fraction")
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
CACHE_ROOT = K("CACHE_ROOT", RUNS_ROOT / "_cache", config.as_path)
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)

LOD_FIDELITY_THRESHOLD = K("LOD_FIDELITY_THRESHOLD", 0.02, float, units="fraction")
LOD_DETECT_RATIO = K("LOD_DETECT_RATIO", 3.0, float, units="ratio")
LOD_TARGET_RATIOS = K("LOD_TARGET_RATIOS", "0.1,0.25,0.5", config.as_float_list, test=K("LOD_TARGET_RATIOS_TEST", "0.1,0.5", config.as_float_list), units="fraction")
LOD_MIN_FACES = K("LOD_MIN_FACES", 8, int, units="faces")
LOD_PROTECT_PATTERNS = K("LOD_PROTECT_PATTERNS", "/World/PrimaryMirror,/World/Sunshield,/World/SecondarySupport")
LOD_REQUIRE_PROTECTED = K("LOD_REQUIRE_PROTECTED", "/World/PrimaryMirror,/World/Sunshield,/World/SecondarySupport")
GEOMETRY_HEATMAP_SAMPLES = K("GEOMETRY_HEATMAP_SAMPLES", 200000, int, units="points", test=K("GEOMETRY_HEATMAP_SAMPLES_TEST", 20000, int, units="points"))
GEOMETRY_HEATMAP_CEILING_M = K("GEOMETRY_HEATMAP_CEILING_M", 0.05, float, units="m")
GEOMETRY_MAX_DISTANCE_FACTOR = K("GEOMETRY_MAX_DISTANCE_FACTOR", 4.0, float, units="ratio")
GEOMETRY_METRICS_REQUIRED_MIB = K("GEOMETRY_METRICS_REQUIRED_MIB", 2048, int, units="MiB")

PHYSICS_LEVELS = K("PHYSICS_LEVELS", "convexHull,boundingCube,boundingSphere")
PHYSICS_DEFAULT_APPROXIMATION = K("PHYSICS_DEFAULT_APPROXIMATION", "convexHull")
PHYSICS_CLASS_APPROXIMATIONS = K("PHYSICS_CLASS_APPROXIMATIONS", "primary_mirror_segment=convexHull,sunshield_membrane=meshSimplification", config.as_str_list)
PHYSICS_CLASS_FIDELITY_LIMITS = K("PHYSICS_CLASS_FIDELITY_LIMITS", "primary_mirror_segment=0.05,sunshield_membrane=0.02", config.as_str_list)
PHYSICS_DEFAULT_FIDELITY_LIMIT = K("PHYSICS_DEFAULT_FIDELITY_LIMIT", 0.1, float, units="fraction")
PHYSICS_FIDELITY_FLOOR_M = K("PHYSICS_FIDELITY_FLOOR_M", 0.25, float, units="m")
PHYSICS_MIN_LEVELS = K("PHYSICS_MIN_LEVELS", 2, int, units="levels")
PHYSICS_COLLIDER_COVERAGE_FLOOR = K("PHYSICS_COLLIDER_COVERAGE_FLOOR", 1.0, float, units="fraction")
PHYSICS_MASS_BUDGET = K("PHYSICS_MASS_BUDGET", TEAM_ROOT / "config" / "mass_budget.yaml", config.as_path)
PHYSICS_DEVICE = K("PHYSICS_DEVICE", "cpu", valid="cpu|gpu")

ACCEPTANCE_MIN_RENDERS = K("ACCEPTANCE_MIN_RENDERS", 12, int, test=K("ACCEPTANCE_MIN_RENDERS_TEST", 3, int), units="renders")
ACCEPTANCE_MIN_BOUND_FRACTION = K("ACCEPTANCE_MIN_BOUND_FRACTION", 0.95, float, units="fraction")
OPEN_ITEM_DUE = K("OPEN_ITEM_DUE", "2026-09-04")

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
CAPTURE_CPU_REQUIRED = max(RELEASE_CAPTURE_WORKERS, FILMSTRIP_CAPTURE_WORKERS) * CAPTURE_CPUS_PER_WORKER
if GRANTED.in_allocation and GRANTED.cpus < CAPTURE_CPU_REQUIRED:
    raise RuntimeError(f"capture worker CPU mismatch: release_workers={RELEASE_CAPTURE_WORKERS} filmstrip_workers={FILMSTRIP_CAPTURE_WORKERS} cpus_per_worker={CAPTURE_CPUS_PER_WORKER} required={CAPTURE_CPU_REQUIRED} allocated={GRANTED.cpus}")
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this week maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", week=WEEK, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 1.3 Run Directory & Inherited Interface

# %%
# open the run tree and read what weeks 1 to 4 published
RUN = run.Run.open(WEEK, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "lod", "interface", "renders", "docs"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = PLAN["sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
ACCEPT = acceptance.Sheet(WEEK)
TRACKER = mlflow_run.Tracker.open(MLFLOW_TASK_ID, tags={"week": WEEK, "run_id": RUN.run_id, "run_mode": K.run_mode})
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)

CONTRACT_V1 = INTERFACE_DIR / "scene_contract_v1.yaml"
LABELS_V1 = INTERFACE_DIR / "semantic_labels_v1.json"
SEGMENT_OVERLAY = INTERFACE_DIR / "primary_mirror_segments.usda"
SUBTREE_OVERLAY = INTERFACE_DIR / "component_subtrees.usda"
SEMANTIC_ZONES_LAYER = INTERFACE_DIR / "semantics_and_zones.usda"
ENVIRONMENT_LAYER = INTERFACE_DIR / "environment_epoch.usda"
MATERIAL_LIBRARY_LAYER = INTERFACE_DIR / "material_library_model_a.usda"
MEASURED_LAYERS = [INTERFACE_DIR / "measured_materials_v1.usda", INTERFACE_DIR / "mli_and_truss_v1.usda"]
RELEASE_LAYERS = [SEGMENT_OVERLAY, SUBTREE_OVERLAY, SEMANTIC_ZONES_LAYER, ENVIRONMENT_LAYER, MATERIAL_LIBRARY_LAYER, *MEASURED_LAYERS]
for required in (CONTRACT_V1, LABELS_V1, CAMERA_RIG_VIEWS, *RELEASE_LAYERS):
    if not required.exists():
        raise FileNotFoundError(f"week 5 needs {required.name} published under {INTERFACE_DIR}; run weeks 1 to 4 first")
# the raw package needs a full in-container conversion run, so its absence blocks the filmstrip lane rather than the week
RAW_PACKAGE_PRESENT = (RAW_INTERFACE_DIR / "raw_import_report.json").exists() and (RAW_INTERFACE_DIR / "raw_alignment.json").exists()
RAW_IMPORT_REPORT: dict = {}
RAW_ALIGNMENT: dict = {}
RAW_IMPORT_USD: Path | None = None
RAW_ALIGNED_LAYER: Path | None = None
if RAW_PACKAGE_PRESENT:
    RAW_IMPORT_REPORT = json.loads((RAW_INTERFACE_DIR / "raw_import_report.json").read_text(encoding="utf-8"))
    RAW_ALIGNMENT = json.loads((RAW_INTERFACE_DIR / "raw_alignment.json").read_text(encoding="utf-8"))
    RAW_IMPORT_USD = RAW_INTERFACE_DIR / Path(RAW_IMPORT_REPORT["out_usd"]).name
    RAW_ALIGNED_LAYER = RAW_INTERFACE_DIR / RAW_ALIGNMENT["aligned_layer"]
    for required in (RAW_IMPORT_USD, RAW_ALIGNED_LAYER):
        if not required.exists():
            raise FileNotFoundError(f"the raw import package names {required.name} but it is absent from {RAW_INTERFACE_DIR}")
else:
    print(f"[RUN raw package] absent from {RAW_INTERFACE_DIR}: week 1 publishes it from a full conversion run, and the rebuild filmstrip lane reports BLOCKED until it exists", flush=True)
CONTRACT = yaml.safe_load(CONTRACT_V1.read_text(encoding="utf-8"))
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8")).get("exclude_source_paths", [])]
RAW_LAYERS_PRESENT = [RAW_IMPORT_USD, RAW_ALIGNED_LAYER] if RAW_PACKAGE_PRESENT else []
display(pd.DataFrame([{"layer": p.name, "kib": p.stat().st_size / 1024, "sha256": run.sha256_file(p)[:16]} for p in (CONTRACT_V1, LABELS_V1, *RAW_LAYERS_PRESENT, *RELEASE_LAYERS)]))
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, layers=len(RELEASE_LAYERS), raw_meshes=RAW_IMPORT_REPORT["stage"]["meshes"] if RAW_PACKAGE_PRESENT else "absent", contract_components=len(CONTRACT["components"]), excluded_source_paths=len(EXCLUDE_SOURCE_PATHS), cache=CACHE_ROOT, mlflow=TRACKER.reason)

# %% [markdown]
# ## 2. Rebuild Closure
#
# ### 2.1 The Release Candidate
#
# The candidate composes from published layers only, because a release readable only while one run directory survives is not a release. The composition layer is authored against the published rebuild overlays, verified on the composed result, published, and only then named by the candidate; the topology repair overlay is then authored on that composed candidate and the physics overlay follows, each published the same way. Every sublayer is then checked to resolve under the interface.

# %%
# compose the release candidate from published layers, author and publish the composition layer, and check self-containment
TEL.set_phase("rebuild_closure")
stage = report.start("CANDIDATE", destination=INTERFACE_DIR, overlays=2, measured_layers=len(MEASURED_LAYERS), min_bound=COMPOSE_MIN_BOUND_FRACTION)
CANDIDATE = RUN.dir("usd") / "scene_v1_1_release_candidate.usda"
COMPOSE_LAYER = RUN.dir("usd") / "scene_compose_v1.usda"
COMPOSE_REPORT = RUN.dir("reports") / "scene_compose.json"
scene.compose_root(CANDIDATE, source=MODEL_A_STAGE, sublayers=RELEASE_LAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
compose_code = scene_compose.main([
    "--scene", str(CANDIDATE), "--source", str(MODEL_A_STAGE),
    "--overlay", str(SEGMENT_OVERLAY), "--overlay", str(SUBTREE_OVERLAY),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE, "--label-instance", LABEL_INSTANCE, "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--material-library-root", LIBRARY_ROOT,
    *[part for layer in MEASURED_LAYERS for part in ("--measured-material-layer", str(layer))],
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
    "--out", str(COMPOSE_LAYER), "--report", str(COMPOSE_REPORT), "--min-bound-fraction", str(COMPOSE_MIN_BOUND_FRACTION),
])
COMPOSE = json.loads(COMPOSE_REPORT.read_text(encoding="utf-8"))
RUN.register(COMPOSE_LAYER, role="usd")
RUN.register(COMPOSE_REPORT, role="report")
PUBLISHED_COMPOSE = renderstage.publish_layer(COMPOSE_LAYER, INTERFACE_DIR / COMPOSE_LAYER.name)
CANDIDATE_LAYERS = [PUBLISHED_COMPOSE, *RELEASE_LAYERS]
scene.compose_root(CANDIDATE, source=MODEL_A_STAGE, sublayers=CANDIDATE_LAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
COMPOSE_AT_BAR = compose_code == 0 and COMPOSE["passed"] and COMPOSE["verification"]["source_copies_active"] == 0
display(pd.DataFrame([{"kind": kind, "meshes": count} for kind, count in COMPOSE["verification"]["bound_by_kind"].items()]))
stage.done("AUTHORED" if COMPOSE_AT_BAR else "FAILED", claims=COMPOSE["claims"], deactivated=COMPOSE["deactivated_source_copies"], active_meshes=COMPOSE["verification"]["meshes_active"], bound_fraction=COMPOSE["verification"]["bound_fraction"], labels_missing=COMPOSE["verification"]["labels_missing"], exit_code=compose_code)

# %% [markdown]
# #### The Topology Repair Overlay
#
# The delivered export carries measurable geometry defects: zero-area faces, non-unit and unrecomputable normals, duplicate values inside indexed primvars, and coincident points. Rather than allowlisting them, the repair pass removes the degenerate faces, renormalises or recomputes the normals, deduplicates and compacts the primvar arrays, and welds coincident points under a manifold constraint, so a weld that would author non-manifold topology is reverted and recorded as an intentional seam instead. The overlay composes strongest, which means every later measurement, collider and render reads repaired geometry, and the validator in 2.3 is scored on what genuinely remains.

# %%
# repair the export's geometry defects on the composed candidate and recompose with the overlay strongest
stage = report.start("TOPOLOGY REPAIR", stage=CANDIDATE.name, defect_regions=REPAIR_DEFECT_REGIONS)
REPAIR_LAYER = RUN.dir("usd") / "topology_repairs.usdc"
REPAIR_REPORT_PATH = RUN.dir("reports") / "topology_repair.json"
repair_code = topology_repair.main(["--stage", str(CANDIDATE), "--out", str(REPAIR_LAYER), "--report", str(REPAIR_REPORT_PATH), "--defect-regions", str(REPAIR_DEFECT_REGIONS)])
REPAIR = json.loads(REPAIR_REPORT_PATH.read_text(encoding="utf-8"))
RUN.register(REPAIR_LAYER, role="usd")
RUN.register(REPAIR_REPORT_PATH, role="report")
PUBLISHED_REPAIR = renderstage.publish_layer(REPAIR_LAYER, INTERFACE_DIR / REPAIR_LAYER.name)
CANDIDATE_LAYERS = [PUBLISHED_REPAIR, PUBLISHED_COMPOSE, *RELEASE_LAYERS]
scene.compose_root(CANDIDATE, source=MODEL_A_STAGE, sublayers=CANDIDATE_LAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
for kind, count in REPAIR["post"].items():
    stage.step(post_class=kind, remaining=count)
REPAIR_CLEAN = repair_code == 0
display(pd.DataFrame([{**REPAIR["before"], "meshes": REPAIR["meshes"], "meshes_repaired": REPAIR["meshes_repaired"], "inherent_manifold_vertices": REPAIR["manifold_inherent_vertices"], "seam_meshes": len(REPAIR["seam_meshes"])}]).T.rename(columns={0: "count"}))
stage.done("VALIDATED" if REPAIR_CLEAN else "FAILED", meshes_repaired=REPAIR["meshes_repaired"], faces_removed=REPAIR["before"]["faces_removed"], points_welded=REPAIR["before"]["points_welded"], seams_kept=REPAIR["before"]["seams_kept"], inherent_manifold=REPAIR["manifold_inherent_vertices"], overlay=REPAIR_LAYER.name, exit_code=repair_code)

# %% [markdown]
# ##### The Defect Classes, Before & After
#
# The left panel counts every repair the overlay authors, and zero on the right of each pair is the bar the validator then holds. The right panel places the worst defect regions on the asset in world space, sized by defect count, over a surface sample of the repaired candidate, so a reader sees where the export was broken rather than only how much.

# %%
# chart the repair totals against their post-repair residue and place the worst defect regions on the asset
stage = report.start("REPAIR FIGURE", regions=len(REPAIR["defect_regions"]), points=SCALE_OVERLAY_POINTS)
REPAIR_CLASSES = [("zero-area faces", REPAIR["before"]["faces_removed"], REPAIR["post"]["zero_area_faces"]), ("invalid normals", REPAIR["before"]["normals_renormalised"] + REPAIR["before"]["normals_recomputed"], REPAIR["post"]["invalid_normals"]), ("points welded", REPAIR["before"]["points_welded"], 0), ("primvars re-indexed", REPAIR["before"]["primvars_indexed"], REPAIR["post"]["unindexed_primvars"]), ("primvar values compacted", REPAIR["before"]["primvars_compacted"], REPAIR["post"]["unreferenced_values"]), ("seams kept (intentional)", REPAIR["before"]["seams_kept"], REPAIR["post"]["seam_groups"])]
fig = plt.figure(figsize=(14, 5.6))
ax = fig.add_subplot(1, 2, 1)
positions = np.arange(len(REPAIR_CLASSES))
ax.barh(positions - 0.2, [max(row[1], 0.1) for row in REPAIR_CLASSES], height=0.4, label="repaired")
ax.barh(positions + 0.2, [max(row[2], 0.1) for row in REPAIR_CLASSES], height=0.4, label="remaining after repair", color="#e5c07b")
ax.set_yticks(positions)
ax.set_yticklabels([row[0] for row in REPAIR_CLASSES], fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("count (log), 0.1 drawn where the count is zero")
ax.set_title(f"Repairs across {REPAIR['meshes_repaired']}/{REPAIR['meshes']} meshes, clean={REPAIR_CLEAN}")
ax.legend(fontsize=8)
ax3d = fig.add_subplot(1, 2, 2, projection="3d")
DEFECT_SURFACE = geometry_metrics.gather_surface(CANDIDATE)
DEFECT_POINTS = geometry_metrics.sample_points(DEFECT_SURFACE, SCALE_OVERLAY_POINTS, run.PROJECT_SEED)
ax3d.scatter(DEFECT_POINTS[:, 0], DEFECT_POINTS[:, 1], DEFECT_POINTS[:, 2], s=0.3, c="#5c6370", alpha=0.3, linewidths=0)
for region in REPAIR["defect_regions"]:
    centre = np.asarray(region["centre_m"], dtype=np.float64)
    ax3d.scatter([centre[0]], [centre[1]], [centre[2]], s=40 + 6 * np.log1p(region["defects"]), color="#ff6b6b", depthshade=False)
    ax3d.text(*centre, f"{Path(region['path']).name}\n{region['defects']} defects", fontsize=7, color="#ff6b6b")
    stage.step(region=Path(region["path"]).name, defects=region["defects"], radius_m=round(region["radius_m"], 3))
ax3d.set_box_aspect(tuple(DEFECT_POINTS.max(axis=0) - DEFECT_POINTS.min(axis=0)))
ax3d.set_xlabel("X (m)", fontsize=8)
ax3d.set_ylabel("Y (m)", fontsize=8)
ax3d.set_zlabel("Z (m)", fontsize=8)
ax3d.set_title(f"Worst {len(REPAIR['defect_regions'])} defect regions on the asset")
fig.suptitle(f"Topology repair, {REPAIR['before']['faces_removed']} zero-area faces removed and {REPAIR['before']['points_welded']:,} points welded under the manifold constraint")
figures.publish(
    fig,
    RUN.dir("figures") / "topology_repair.png",
    subject="every geometry defect class the repair overlay closes, its post-repair residue, and the worst defect regions placed on the repaired candidate in world space",
    sidecar={"run_id": RUN.run_id, "before": REPAIR["before"], "post": REPAIR["post"], "manifold_inherent_vertices": REPAIR["manifold_inherent_vertices"], "defect_regions": REPAIR["defect_regions"], "seam_meshes": len(REPAIR["seam_meshes"]), "manifold_meshes": len(REPAIR["manifold_meshes"]), "sampled_points": int(len(DEFECT_POINTS))},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", classes=len(REPAIR_CLASSES), regions=len(REPAIR["defect_regions"]), clean=REPAIR_CLEAN)

# %% [markdown]
# #### The Physics Overlay On The Candidate
#
# Mass comes from the cited budget file, whose groups carry published element masses onto semantic classes; a group's mass spreads across its meshes by convex-hull-volume share, and each group's centre of mass and principal inertia are integrated from the world-space hulls, so nothing rides on an invented per-part number.

# %%
# author the physics overlay on the composed candidate, publish it, and finish the candidate from published layers alone
stage = report.start("PHYSICS", default=PHYSICS_DEFAULT_APPROXIMATION, levels=PHYSICS_LEVELS, per_class=len(PHYSICS_CLASS_APPROXIMATIONS), budget=PHYSICS_MASS_BUDGET.name, device=PHYSICS_DEVICE)
PHYSICS_LAYER = RUN.dir("usd") / "physics_v1.usda"
PHYSICS_REPORT = RUN.dir("reports") / "physics_overlay.json"
physics_argv = [
    "--scene", str(CANDIDATE), "--out", str(PHYSICS_LAYER), "--report", str(PHYSICS_REPORT),
    "--default-approximation", PHYSICS_DEFAULT_APPROXIMATION, "--levels", PHYSICS_LEVELS,
    "--default-fidelity-limit", str(PHYSICS_DEFAULT_FIDELITY_LIMIT), "--fidelity-floor-m", str(PHYSICS_FIDELITY_FLOOR_M), "--min-levels", str(PHYSICS_MIN_LEVELS),
    "--mass-budget", str(PHYSICS_MASS_BUDGET), "--physics-device", PHYSICS_DEVICE,
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE, "--label-instance", LABEL_INSTANCE, "--min-coverage", str(PHYSICS_COLLIDER_COVERAGE_FLOOR),
]
physics_argv += [part for pair in PHYSICS_CLASS_APPROXIMATIONS for part in ("--class-approximation", pair)]
physics_argv += [part for pair in PHYSICS_CLASS_FIDELITY_LIMITS for part in ("--class-fidelity-limit", pair)]
physics_code = physics_overlay.main(physics_argv)
PHYSICS = json.loads(PHYSICS_REPORT.read_text(encoding="utf-8"))
RUN.register(PHYSICS_LAYER, role="usd")
RUN.register(PHYSICS_REPORT, role="report")
PUBLISHED_PHYSICS = renderstage.publish_layer(PHYSICS_LAYER, INTERFACE_DIR / PHYSICS_LAYER.name)
CANDIDATE_LAYERS = [PUBLISHED_REPAIR, PUBLISHED_COMPOSE, *RELEASE_LAYERS, PUBLISHED_PHYSICS]
scene.compose_root(CANDIDATE, source=MODEL_A_STAGE, sublayers=CANDIDATE_LAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
RUN.register(CANDIDATE, role="usd")

MASS_BY_GROUP = pd.DataFrame([{k: v for k, v in row.items() if k not in ("classes", "com_m", "principal_axes_quat_wxyz")} | {"com_m": tuple(round(v, 2) for v in row["com_m"]), "principal_inertia_kg_m2": tuple(round(v) for v in row["principal_inertia_kg_m2"])} for row in PHYSICS["mass_by_group"]])
display(MASS_BY_GROUP)
SUBLAYERS = pd.DataFrame([{"sublayer": Path(p).name, "under_interface": str(p).startswith(str(INTERFACE_DIR)), "kib": Path(p).stat().st_size / 1024} for p in CANDIDATE_LAYERS])
display(SUBLAYERS)
SELF_CONTAINED = bool(SUBLAYERS["under_interface"].all())
MASS_DISTRIBUTED_KG = sum(row["distributed_mass_kg"] for row in PHYSICS["mass_by_group"])
MASS_AT_BAR = abs(MASS_DISTRIBUTED_KG - PHYSICS["total_mass_kg"]) <= PHYSICS["mass_tolerance_kg"] and PHYSICS["massless_meshes"] == 0
PHYSICS_CLASSES_AT_BAR = PHYSICS["classes"] - len(PHYSICS["classes_failed"])
PHYSICS_AT_BAR = physics_code == 0 and PHYSICS["collider_coverage"] >= PHYSICS_COLLIDER_COVERAGE_FLOOR and PHYSICS["physics_device"] == PHYSICS_DEVICE and not PHYSICS["classes_failed_configured_limit"] and MASS_AT_BAR
stage.done("AUTHORED" if PHYSICS_AT_BAR and SELF_CONTAINED else "FAILED", colliders=PHYSICS["colliders"], coverage=PHYSICS["collider_coverage"], classes=PHYSICS["classes"], classes_at_bar=PHYSICS_CLASSES_AT_BAR, groups=len(PHYSICS["mass_by_group"]), mass_distributed_kg=round(MASS_DISTRIBUTED_KG, 1), massless=PHYSICS["massless_meshes"], device=PHYSICS["physics_device"], sublayers=len(SUBLAYERS), self_contained=SELF_CONTAINED, exit_code=physics_code)

# %% [markdown]
# ### 2.2 The Hierarchy Bar
#
# G1-02 asks for four things at once: eighteen segments that are individually posable, five separated layers, a class on every prim, and a load with no errors. Posability is the one that is easy to claim and easy to get wrong, so it is measured directly: a segment counts only where it carries its own transform, which is what lets a later week move one segment without moving the array.

# %%
# score the candidate against the frozen contract and measure segment posability directly
stage = report.start("HIERARCHY", contract=CONTRACT_V1.name, segments=PRIMARY_MIRROR_SEGMENTS, layers=SUNSHIELD_LAYERS)
HIERARCHY_REPORT = RUN.dir("reports") / "contract_verdict.json"
hierarchy_code = contract_rules.main(["--stage", str(CANDIDATE), "--contract", str(CONTRACT_V1), "--out", str(HIERARCHY_REPORT), "--allow-fail"])
VERDICT = json.loads(HIERARCHY_REPORT.read_text(encoding="utf-8"))
RUN.register(HIERARCHY_REPORT, role="report")

candidate_stage = Usd.Stage.Open(str(CANDIDATE))
segment_prims = [p for p in candidate_stage.Traverse() if "/PrimaryMirror/Segment_" in str(p.GetPath()) and UsdGeom.Xformable(p) and not UsdGeom.Mesh(p)]
posable = [p for p in segment_prims if UsdGeom.Xformable(p).GetOrderedXformOps()]
ACTIVE_MESHES = sum(1 for p in candidate_stage.Traverse() if UsdGeom.Mesh(p))
VERDICT_TABLE = pd.DataFrame(VERDICT["verdicts"])
display(VERDICT_TABLE[["field", "check", "passed", "expected", "measured"]])

SEGMENTS_POSABLE = len(posable)
CONTRACT_GREEN = bool(VERDICT["green"])
HIERARCHY_AT_BAR = CONTRACT_GREEN and SEGMENTS_POSABLE == PRIMARY_MIRROR_SEGMENTS and COMPOSE_AT_BAR
stage.done("VALIDATED" if HIERARCHY_AT_BAR else "FAILED", checks=VERDICT["checks"], failures=VERDICT["failures"], segments_found=len(segment_prims), segments_posable=f"{SEGMENTS_POSABLE}/{PRIMARY_MIRROR_SEGMENTS}", active_meshes=ACTIVE_MESHES, exit_code=hierarchy_code)

# %% [markdown]
# ### 2.3 The Validator & Its Mesh-Specific Allowlist
#
# The validator runs after the topology repair overlay composes, so it scores what genuinely remains rather than what the export delivered. Every finding must match one allowlist entry on rule, severity and the entry's scope: a mesh-scoped entry only matches prims the repair report placed in that named set, and a message-scoped entry only matches findings carrying one of the listed identifiers. Anything unmatched is unexplained and fails the bar regardless of severity, so a regression in a repaired defect class can never pass silently behind a large allowed total.

# %%
# run the asset validator on the repaired candidate and score every finding against the mesh- and issue-specific allowlist
stage = report.start("VALIDATOR", stage=CANDIDATE.name, engine="usd_validation_nvidia", max_errors=VALIDATOR_MAX_ERRORS, allowlist=VALIDATOR_ALLOWLIST.name)
VALIDATOR = asset_validate.run(CANDIDATE, sample=VALIDATOR_ISSUE_SAMPLE)
for severity, count in VALIDATOR["by_severity"].items():
    stage.step(severity=severity, issues=count)
VALIDATOR_PATH = RUN.write_json(RUN.dir("reports") / "asset_validator.json", VALIDATOR, role="report")

CURATED = yaml.safe_load(VALIDATOR_ALLOWLIST.read_text(encoding="utf-8"))
MESH_SETS = {"seam_meshes": {r["path"] for r in REPAIR["seam_meshes"]}, "manifold_inherent_meshes": {r["path"] for r in REPAIR["manifold_meshes"]}}
SCORE = asset_validate.score_allowlist(VALIDATOR["records"], CURATED, MESH_SETS)
BY_RULE = pd.Series(VALIDATOR["by_rule"], dtype="int64").sort_values(ascending=False)
RULE_TABLE = pd.DataFrame([
    {"rule": rule, "issues": int(count), "allowed": int(SCORE["allowed_by_rule"].get(rule, 0)), "unexplained": int(count) - int(SCORE["allowed_by_rule"].get(rule, 0)), "meshes": len(SCORE["affected_meshes"].get(rule, [])), "reason": CURATED["rules"].get(rule, {}).get("reason", "not on the allowlist"), "sample": (VALIDATOR["samples"].get(rule) or [""])[0]}
    for rule, count in BY_RULE.items()
])
display(RULE_TABLE)
UNEXPLAINED = pd.DataFrame(SCORE["unexplained_records"], columns=["rule", "severity", "path", "message"])
VALIDATOR_AT_BAR = SCORE["unexplained"] == 0 and SCORE["unexplained_errors"] <= VALIDATOR_MAX_ERRORS
ALLOWLIST_PATH = RUN.write_json(RUN.dir("interface") / "validator_allowlist_v1.json", {"schema": "validator_allowlist_v2", "max_errors": VALIDATOR_MAX_ERRORS, "rules": CURATED["rules"], "measured_on_run": RUN.run_id, "measured_counts": {rule: int(count) for rule, count in BY_RULE.items()}, "allowed": SCORE["allowed"], "allowed_by_rule": SCORE["allowed_by_rule"], "affected_meshes": SCORE["affected_meshes"], "unexplained": SCORE["unexplained"], "unexplained_rules": sorted(UNEXPLAINED["rule"].unique().tolist()), "errors": VALIDATOR["errors"], "warnings": VALIDATOR["warnings"]}, role="interface")
stage.done("VALIDATED" if VALIDATOR_AT_BAR else "FAILED", issues=VALIDATOR["total"], errors=VALIDATOR["errors"], warnings=VALIDATOR["warnings"], allowed=SCORE["allowed"], unexplained=SCORE["unexplained"], unexplained_errors=SCORE["unexplained_errors"])

# %% [markdown]
# #### 2.3.1 The Bars Beside The Validator Profile

# %%
# chart the hierarchy bar and the validator profile side by side
stage = report.start("HIERARCHY FIGURE", checks=len(VERDICT_TABLE), rules=len(BY_RULE))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
bars = pd.DataFrame([
    {"bar": "segments posable", "measured": SEGMENTS_POSABLE, "floor": PRIMARY_MIRROR_SEGMENTS},
    {"bar": "sunshield layers", "measured": len([p for p in candidate_stage.Traverse() if "/Sunshield/Layer_" in str(p.GetPath()) and UsdGeom.Mesh(p)]), "floor": SUNSHIELD_LAYERS},
    {"bar": "contract checks", "measured": VERDICT["checks"] - VERDICT["failures"], "floor": VERDICT["checks"]},
    {"bar": "meshes bound", "measured": COMPOSE["verification"]["meshes_active"] - COMPOSE["verification"]["bound_by_kind"].get("unbound", 0), "floor": COMPOSE["verification"]["meshes_active"]},
])
positions = np.arange(len(bars))
axes[0].barh(positions - 0.2, bars["floor"], height=0.4, label="floor")
axes[0].barh(positions + 0.2, bars["measured"], height=0.4, label="measured")
axes[0].set_yticks(positions)
axes[0].set_yticklabels(bars["bar"])
axes[0].set_xscale("log")
axes[0].set_xlabel("count (log)")
axes[0].set_title(f"G1-02 bar, hierarchy at bar={HIERARCHY_AT_BAR}")
axes[0].legend(fontsize=8)

top_rules = RULE_TABLE.head(8).iloc[::-1]
axes[1].barh(top_rules["rule"], top_rules["issues"], color=[figures.ACCENT if u == 0 else "#ff6b6b" for u in top_rules["unexplained"]])
axes[1].set_xscale("log")
axes[1].set_xlabel("issues (log scale), green fully explained, red carries unexplained findings")
axes[1].set_title(f"Validator after repair, {VALIDATOR['total']:,} findings, {SCORE['allowed']} explained, {SCORE['unexplained']} unexplained")
fig.suptitle(f"Rebuild closure on the release candidate, {VERDICT['checks'] - VERDICT['failures']}/{VERDICT['checks']} contract checks pass")
figures.publish(
    fig,
    RUN.dir("figures") / "rebuild_closure.png",
    subject="the hierarchy bars against their floors and the validator issue profile by rule after the topology repair, fully explained rules distinguished from ones carrying unexplained findings",
    sidecar={"run_id": RUN.run_id, "bars": bars.to_dict(orient="records"), "contract_checks": VERDICT["checks"], "contract_failures": VERDICT["failures"], "validator": {k: v for k, v in VALIDATOR.items() if k not in ("by_rule", "samples", "records")}, "rules": RULE_TABLE.to_dict(orient="records"), "allowed": SCORE["allowed"], "unexplained": SCORE["unexplained"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", hierarchy_at_bar=HIERARCHY_AT_BAR, validator_at_bar=VALIDATOR_AT_BAR)

# %% [markdown]
# ## 3. Scale & Frames Validation
#
# ### 3.1 The Published References
#
# Each reference is a published figure, the page it came from, and the sentence it came from. Print the source and its age before using it, because a cached reference nobody re-read is the kind of number that quietly goes stale. Every reference gates: each declares its measurement type, coordinate frame and deployment state, and where the published figure describes a state the delivered model is not in, the entry carries a measured expectation with the explanation, so the discrepancy is scored rather than excused.

# %%
# read the published references and report the provenance of each before any comparison
TEL.set_phase("scale_and_frames_validation")
stage = report.start("REFERENCES", path=REFERENCE_DIMENSIONS.name, tolerance=SCALE_TOLERANCE_FRACTION)
REFERENCE_CONFIG = yaml.safe_load(REFERENCE_DIMENSIONS.read_text(encoding="utf-8"))
if int(REFERENCE_CONFIG.get("schema", 0)) != 2:
    raise ValueError(f"reference_dimensions.yaml declares schema {REFERENCE_CONFIG.get('schema')}, this notebook reads schema 2")
REFERENCES = REFERENCE_CONFIG["references"]
REFERENCE_TABLE = pd.DataFrame([
    {"reference": name, "value": spec["value"], "units": spec["units"], "component": spec["component"], "measure": spec["measure"], "published_state": spec["published_state"], "model_state": spec["model_state"], "deviation_explained": bool(spec.get("model_deviation")), "retrieved_at_utc": spec["retrieved_at_utc"]}
    for name, spec in REFERENCES.items()
])
for name, spec in REFERENCES.items():
    stage.step(reference=name, value=spec["value"], measure=spec["measure"], source=spec["source_url"], retrieved=spec["retrieved_at_utc"])
display(REFERENCE_TABLE)
DEVIATED_REFERENCES = REFERENCE_TABLE[REFERENCE_TABLE["deviation_explained"]]
stage.done("MEASURED", references=len(REFERENCE_TABLE), gating=len(REFERENCE_TABLE), deviations_explained=len(DEVIATED_REFERENCES), config_sha=run.sha256_file(REFERENCE_DIMENSIONS)[:16])

# %% [markdown]
# ### 3.2 Measuring The Asset Against Them
#
# Extents come from the composed stage with a bounding-box cache over the default purpose, so what is measured is what a renderer would draw. A per-segment reference is compared against the median segment rather than against the array, so one malformed member cannot pass the bar on the strength of the other seventeen; the effective aperture is a bracket check between the array's flat-to-flat and corner-to-corner spans; and a reference with an explained model deviation is scored against its measured expectation while the published gap stays reported beside it.

# %%
# measure every reference on the composed candidate with its declared measurement type and score it against its expectation
stage = report.start("SCALE", references=len(REFERENCES), tolerance=SCALE_TOLERANCE_FRACTION)
SPEC = yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8"))["components"]
# The segments come from their own overlay rather than from the subtree specification, so their root is named here.
COMPONENT_ROOTS = {"observatory": "/World", "primary_mirror_segments": "/World/PrimaryMirror", **{name: rule["prim"] for name, rule in SPEC.items()}}
scale_rows, SCALE_SEGMENTS = dimensions.measure_all(candidate_stage, REFERENCES, roots=COMPONENT_ROOTS, tolerance=SCALE_TOLERANCE_FRACTION, exclude_names=scene.NON_GEOMETRY_SCOPES)
for row in scale_rows:
    stage.step(reference=row["reference"], measure=row["measure"], published=row["published_m"], expected=row["expected_m"], measured=round(row["measured_m"], 4) if np.isfinite(row["measured_m"]) else f"{row['measured_low_m']:.4f}..{row['measured_high_m']:.4f}", within=row["within_tolerance"])

SCALE = pd.DataFrame(scale_rows)
display(SCALE)
BEST_FIT_SCALE = dimensions.best_fit_scale(scale_rows)
SCALE_AT_BAR = bool(SCALE["within_tolerance"].all()) and len(SCALE) > 0
SCALE_PATH = RUN.write_text(RUN.dir("reports") / "scale_validation.csv", SCALE.to_csv(index=False), role="table")
stage.done("MEASURED", gating=len(SCALE), within_tolerance=int(SCALE["within_tolerance"].sum()), deviations_explained=int(SCALE["deviation_explained"].sum()), best_fit_scale=BEST_FIT_SCALE, at_bar=SCALE_AT_BAR, table=SCALE_PATH.name)

# %% [markdown]
# #### 3.2.1 Measured Against Published

# %%
# chart every reference against its published figure with the tolerance band drawn
stage = report.start("SCALE FIGURE", references=len(SCALE))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
positions = np.arange(len(SCALE))
brackets = (SCALE["measure"] == "bracket").to_numpy()
axes[0].barh(positions - 0.2, SCALE["published_m"], height=0.4, label="published")
axes[0].barh(positions[~brackets] + 0.2, SCALE.loc[~brackets, "measured_m"], height=0.4, color="#61afef", label="measured")
axes[0].barh(positions[brackets] + 0.2, SCALE.loc[brackets, "measured_high_m"] - SCALE.loc[brackets, "measured_low_m"], left=SCALE.loc[brackets, "measured_low_m"], height=0.4, color="#61afef", alpha=0.55, label="measured bracket")
for position, (_, row) in zip(positions, SCALE.iterrows(), strict=True):
    if row["deviation_explained"]:
        axes[0].plot([row["expected_m"]], [position + 0.2], marker="D", color="#e5c07b", markersize=6)
axes[0].set_yticks(positions)
axes[0].set_yticklabels([f"{row['reference']}{' (deviation explained)' if row['deviation_explained'] else ''}" for _, row in SCALE.iterrows()], fontsize=8)
axes[0].set_xlabel("metres, diamond marks the measured expectation of an explained model deviation")
axes[0].set_title("Published dimension against the measured extent")
axes[0].legend(fontsize=8)

for position, (_, row) in zip(positions, SCALE.iterrows(), strict=True):
    colour = figures.ACCENT if row["within_tolerance"] else "#ff6b6b"
    if row["measure"] == "bracket":
        axes[1].barh(position, (row["measured_high_m"] - row["measured_low_m"]) / row["expected_m"], left=row["measured_low_m"] / row["expected_m"], height=0.6, color=colour, alpha=0.7)
    else:
        axes[1].barh(position, row["ratio_expected"], height=0.6, color=colour)
axes[1].set_yticks(positions)
axes[1].set_yticklabels(SCALE["reference"], fontsize=8)
axes[1].axvline(1.0, color="#e5c07b", linestyle="--", label="expectation")
axes[1].axvspan(1 - SCALE_TOLERANCE_FRACTION, 1 + SCALE_TOLERANCE_FRACTION, alpha=0.18, color=figures.ACCENT, label=f"tolerance {SCALE_TOLERANCE_FRACTION:.0%}")
axes[1].set_xlabel("measured / expectation, a bracket passes when the expectation line sits inside its span")
axes[1].set_title(f"Ratio against tolerance, best fit {BEST_FIT_SCALE:.3f}")
axes[1].legend(fontsize=8)
fig.suptitle(f"Scale validation, {int(SCALE['within_tolerance'].sum())}/{len(SCALE)} gating references within {SCALE_TOLERANCE_FRACTION:.0%}")
figures.publish(
    fig,
    RUN.dir("figures") / "scale_validation.png",
    subject="each published JWST dimension against the extent measured on the release candidate, with the tolerance band, the best-fit uniform scale, bracket measurements as spans and explained model deviations marked",
    sidecar={"run_id": RUN.run_id, "rows": SCALE.to_dict(orient="records"), "tolerance": SCALE_TOLERANCE_FRACTION, "best_fit_scale": BEST_FIT_SCALE, "references": {k: {"source_url": v["source_url"], "source_quote": v["source_quote"], "retrieved_at_utc": v["retrieved_at_utc"], "measure": v["measure"], "published_state": v["published_state"], "model_state": v["model_state"], "model_deviation": v.get("model_deviation")} for k, v in REFERENCES.items()}},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", within_tolerance=int(SCALE["within_tolerance"].sum()), of=len(SCALE), best_fit_scale=BEST_FIT_SCALE)

# %% [markdown]
# #### 3.2.2 The Measurement Endpoints On The Asset
#
# Every number above is a line in world space, and drawing those lines over the asset is what makes a wrong frame or a wrong component root visible at a glance: a mirror diameter measured across the sunshield would be obvious here and invisible in a table. The endpoints come from the same bounding boxes the gate scored, over a surface sample of the repaired candidate.

# %%
# draw each measurement's endpoints in world space over a surface sample of the candidate
stage = report.start("SCALE OVERLAY", references=len(SCALE_SEGMENTS), points=int(len(DEFECT_POINTS)))
fig = plt.figure(figsize=(12, 9))
ax3d = fig.add_subplot(projection="3d")
# the repair figure sampled the same repaired candidate at the default purpose, so the sample is reused as the backdrop
ax3d.scatter(DEFECT_POINTS[:, 0], DEFECT_POINTS[:, 1], DEFECT_POINTS[:, 2], s=0.3, c="#5c6370", alpha=0.25, linewidths=0)
colour_cycle = plt.cm.tab10(np.linspace(0, 1, max(len(SCALE_SEGMENTS), 1)))
SEGMENT_COUNT = 0
for colour, (name, reference_segments) in zip(colour_cycle, SCALE_SEGMENTS.items(), strict=True):
    for segment in reference_segments:
        a, b = np.asarray(segment["points"][0], dtype=np.float64), np.asarray(segment["points"][1], dtype=np.float64)
        ax3d.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=colour, linewidth=2.2)
        ax3d.scatter([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=colour, s=16, depthshade=False)
        ax3d.text(*((a + b) / 2), f"{name}\n{segment['role']} {segment['measured_m']:.2f} m", fontsize=6.5, color=colour)
        SEGMENT_COUNT += 1
        stage.step(reference=name, role=segment["role"], measured_m=round(segment["measured_m"], 4))
ax3d.set_box_aspect(tuple(DEFECT_POINTS.max(axis=0) - DEFECT_POINTS.min(axis=0)))
ax3d.set_xlabel("X (m)", fontsize=8)
ax3d.set_ylabel("Y (m)", fontsize=8)
ax3d.set_zlabel("Z (m)", fontsize=8)
ax3d.set_title(f"The {SEGMENT_COUNT} measurement segments behind the {len(SCALE)} gating references, on the asset they measured")
figures.publish(
    fig,
    RUN.dir("figures") / "scale_measurement_overlay.png",
    subject="the world-space endpoint segments behind every gating reference dimension drawn over a surface sample of the release candidate",
    sidecar={"run_id": RUN.run_id, "segments": SCALE_SEGMENTS, "rows": SCALE.to_dict(orient="records"), "sampled_points": int(len(DEFECT_POINTS))},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", segments=SEGMENT_COUNT, references=len(SCALE_SEGMENTS))

# %% [markdown]
# ### 3.3 The Frames Document
#
# Every consumer of this scene needs to know where the origin sits, which way is up, and what one unit means, and none of that is discoverable from a render. The document is written from the measurement rather than from the intent, so the offset a consumer has to apply is the offset the asset actually carries.

# %%
# write the coordinate frames document from measured values
stage = report.start("FRAMES", up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
ENVELOPE = scene.envelope(candidate_stage)
centre = ENVELOPE["centre"]
extent = ENVELOPE["extent"]
ENVELOPE_RADIUS_M = float(ENVELOPE["radius_m"])
FRAMES_ROWS = pd.DataFrame([
    {"property": "up_axis", "value": UsdGeom.GetStageUpAxis(candidate_stage)},
    {"property": "meters_per_unit", "value": f"{UsdGeom.GetStageMetersPerUnit(candidate_stage):g}"},
    {"property": "default_prim", "value": candidate_stage.GetDefaultPrim().GetName()},
    {"property": "target_centre_m", "value": ", ".join(f"{c:.3f}" for c in centre)},
    {"property": "target_extent_m", "value": ", ".join(f"{e:.3f}" for e in extent)},
    {"property": "envelope_radius_m", "value": f"{ENVELOPE_RADIUS_M:.3f}"},
])
display(FRAMES_ROWS)

deviations = [f"- **{row['reference']}:** published {row['published_m']:g} m describes the {row['published_state']} state; the gate scores the {row['model_state']} model against its measured expectation of {row['expected_m']:g} m. {REFERENCES[row['reference']]['model_deviation']['explanation']}" for _, row in SCALE[SCALE["deviation_explained"]].iterrows()]
FRAMES_DOC = RUN.dir("docs") / "coordinate_frames.md"
frames_lines = [
    "# Coordinate Frames",
    "",
    f"Measured on the release candidate by run {RUN.run_id}. Values here are read from the composed stage rather than declared, so a consumer applying them is applying what the asset carries.",
    "",
    "## Stage Convention",
    "",
    *[f"- **{row['property']}:** {row['value']}" for _, row in FRAMES_ROWS.iterrows()],
    "",
    "## Reading The Origin",
    "",
    "The observatory frame origin sits at the sunshield end of the stack rather than at the optics, which is a property of the delivered export rather than a choice this team made. A consumer placing a camera relative to the primary mirror works from the measured target centre above, not from the origin. The centre and extent are measured over the rebuilt component subtrees under the default prim; the delivered source copies under the target prim are deactivated by the composition layer and carry no extent.",
    "",
    "## Scale Against Published Dimensions",
    "",
    f"Every reference in `config/reference_dimensions.yaml` gates, compared against a measured extent in `reports/scale_validation.csv` of this run at a tolerance of {SCALE_TOLERANCE_FRACTION:.0%}, each with its declared measurement type, coordinate frame and deployment state. The best-fit uniform scale across the undeviated references is {BEST_FIT_SCALE:.3f}, where 1.000 means the asset is at published scale.",
    "",
    "## Explained Model Deviations",
    "",
    *(deviations or ["- **none:** every reference matches its published figure within tolerance"]),
    "",
    "## Zones",
    "",
    "The safety and survey zones are authored in `semantics_and_zones.usda` and their radii derive from the measured envelope above, so they move with the asset rather than being fixed numbers.",
    "",
    "## Exposure",
    "",
    "Each lighting variant carries the exposure it was calibrated at as `dt:exposure:*` attributes on `/World/Environment`, duplicated in `lighting_exposure_v1.json` and in every render sidecar, so a consumer re-rendering a preset starts from the exposure the release was validated under.",
]
FRAMES_PATH = RUN.write_text(FRAMES_DOC, "\n".join(frames_lines) + "\n", role="doc")
stage.done("AUTHORED", rows=len(FRAMES_ROWS), envelope_radius_m=ENVELOPE_RADIUS_M, deviations_explained=len(deviations), doc=FRAMES_PATH.name, kib=FRAMES_PATH.stat().st_size / 1024)

# %% [markdown]
# ## 4. Lighting Closure
#
# ### 4.1 Named Presets As A Variant Set
#
# A preset is a named lighting condition a release can be re-rendered under, so it belongs in the scene as a variant set rather than in a script that produced one image once. The sun's photometric illuminance, angular diameter and spectrum-derived colour stay as week 3 derived and calibrated them; a preset chooses only where the sun is. Week 3's Lambertian calibration verdict is read from the interface here, because rendering a release under a light that failed its calibration would measure the failure, not the scene. The calibrated exposure is written onto each variant once it is measured below.

# %%
# author the lighting presets as a variant set over the environment layer, carrying the photometric sun
TEL.set_phase("lighting_closure")
stage = report.start("PRESETS", path=LIGHTING_PRESETS.name)
PRESETS = yaml.safe_load(LIGHTING_PRESETS.read_text(encoding="utf-8"))["presets"]
ENVIRONMENT = Usd.Stage.Open(str(ENVIRONMENT_LAYER))
sun_source = UsdLux.DistantLight(ENVIRONMENT.GetPrimAtPath("/World/Environment/Sun"))
SUN_INTENSITY = float(sun_source.GetIntensityAttr().Get())
SUN_ANGLE_DEG = float(sun_source.GetAngleAttr().Get())
SUN_COLOR = Gf.Vec3f(sun_source.GetColorAttr().Get())
SUN_NORMALIZE = bool(sun_source.GetNormalizeAttr().Get())
if not SUN_NORMALIZE:
    raise RuntimeError(f"the published sun at {ENVIRONMENT_LAYER} is not normalized, so its intensity is not the photometric illuminance week 3 derived; re-run week 3")
LIGHTING_CALIBRATION_PATH = INTERFACE_DIR / "lighting_calibration_v1.json"
LIGHTING_CALIBRATION = json.loads(LIGHTING_CALIBRATION_PATH.read_text(encoding="utf-8")) if LIGHTING_CALIBRATION_PATH.exists() else {"verdict": "BLOCKED", "blocker": f"no calibration report at {LIGHTING_CALIBRATION_PATH}"}
CALIBRATION_VERDICT = str(LIGHTING_CALIBRATION.get("verdict", "BLOCKED"))
print(f"week 3 lighting calibration verdict={CALIBRATION_VERDICT} ratio={LIGHTING_CALIBRATION.get('ratio', 'absent')} report={LIGHTING_CALIBRATION_PATH}")

PRESET_LAYER = RUN.dir("usd") / "lighting_presets_v1.usda"

def author_presets(path: Path, exposures: dict[str, dict[str, object]]) -> Path:
    """Write the lighting variant set, carrying each preset's calibrated exposure where one is known."""
    preset_stage = Usd.Stage.CreateNew(str(path)) if not path.exists() else Usd.Stage.Open(str(path))
    preset_stage.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(preset_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(preset_stage, CONTRACT_METERS_PER_UNIT)
    preset_world = UsdGeom.Xform.Define(preset_stage, "/World")
    preset_stage.SetDefaultPrim(preset_world.GetPrim())
    environment_prim = UsdGeom.Xform.Define(preset_stage, "/World/Environment").GetPrim()
    variants = environment_prim.GetVariantSets().AddVariantSet("lighting")
    for name, spec in PRESETS.items():
        stage.step(preset=name, azimuth_deg=spec["sun_azimuth_deg"], elevation_deg=spec["sun_elevation_deg"], dome_scale=spec["dome_intensity_scale"], exposure_authored=name in exposures)
        azimuth, elevation = np.radians(spec["sun_azimuth_deg"]), np.radians(spec["sun_elevation_deg"])
        direction = Gf.Vec3d(float(np.cos(elevation) * np.cos(azimuth)), float(np.cos(elevation) * np.sin(azimuth)), float(np.sin(elevation)))
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            sun = UsdLux.DistantLight.Define(preset_stage, "/World/Environment/Sun")
            sun.CreateIntensityAttr().Set(SUN_INTENSITY)
            sun.CreateAngleAttr().Set(SUN_ANGLE_DEG)
            sun.CreateColorAttr().Set(SUN_COLOR)
            sun.CreateNormalizeAttr().Set(True)
            sun.CreateEnableColorTemperatureAttr().Set(False)
            sun_xform = UsdGeom.Xformable(sun.GetPrim())
            sun_xform.ClearXformOpOrder()
            sun_xform.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), direction).GetQuat()))
            dome = UsdLux.DomeLight.Define(preset_stage, "/World/Environment/StarDome")
            dome.CreateIntensityAttr().Set(float(spec["dome_intensity_scale"]))
            environment_prim.CreateAttribute("lighting:presetName", Sdf.ValueTypeNames.String).Set(name)
            environment_prim.CreateAttribute("lighting:sunDirection", Sdf.ValueTypeNames.Double3).Set(direction)
            for field, attr_name in exposure.STAGE_EXPOSURE_ATTRS.items():
                if name in exposures:
                    value = exposures[name][field]
                    value_type = Sdf.ValueTypeNames.Bool if isinstance(value, bool) else (Sdf.ValueTypeNames.Int if isinstance(value, int) else Sdf.ValueTypeNames.Float)
                    environment_prim.CreateAttribute(attr_name, value_type).Set(value)
    variants.SetVariantSelection(next(iter(PRESETS)))
    preset_stage.GetRootLayer().Save()
    return path

author_presets(PRESET_LAYER, {})
RUN.register(PRESET_LAYER, role="usd")
PRESET_TABLE = pd.DataFrame([{"preset": name, "azimuth_deg": spec["sun_azimuth_deg"], "elevation_deg": spec["sun_elevation_deg"], "dome_scale": spec["dome_intensity_scale"], "note": spec.get("note", "")} for name, spec in PRESETS.items()])
display(PRESET_TABLE)
readback = Usd.Stage.Open(str(PRESET_LAYER))
AUTHORED_VARIANTS = readback.GetPrimAtPath("/World/Environment").GetVariantSet("lighting").GetVariantNames()
stage.done("AUTHORED", presets=len(PRESET_TABLE), variants_readback=len(AUTHORED_VARIANTS), sun_intensity=SUN_INTENSITY, layer=PRESET_LAYER.name)

# %% [markdown]
# ### 4.2 One Scene Per Preset, The Calibration Ladder & The Release Set
#
# Each preset composes into its own stage with the variant already selected, so the thing rendered is a file on disk that anyone can open and re-render. The views are the canonical rig week 1 published, so the release set is pixel-comparable across presets and across weeks. For each preset the capture brackets the exposure on that preset's metering view, chooses the exposure inside the band closest to the target, proves the renderer honours it with a darker probe, then renders the full preset view set at that exposure with every annotator. The metering view is computed from the preset's own sun geometry: the rig camera whose optical axis lies closest to the sun direction is the one photographing a lit subject, and metering anywhere else measures shadow rather than the light. The chain proved that the hard way when the backlit preset's ladder, metered on an anti-sun camera, returned zero at every point. A preset whose ladder never reaches the band fails this bar with its curve recorded rather than being rendered at whatever came out.

# %%
# compose one stage per preset, load the canonical rig views, and assert the budget
PRESET_NAMES = list(PRESETS)[:RELEASE_RENDER_PRESETS] if RELEASE_RENDER_PRESETS > 0 else list(PRESETS)
stage = report.start("LIGHTING SCENES", presets=len(PRESET_NAMES), of=len(PRESETS), rig=CAMERA_RIG_VIEWS.name, views=",".join(RELEASE_RENDER_VIEW_NAMES) or "all", px=f"{LIGHTING_WIDTH}x{LIGHTING_HEIGHT}", total_spp=LIGHTING_TOTAL_SPP, required_mib=LIGHTING_REQUIRED_MIB)
PUBLISHED_PRESETS = renderstage.publish_layer(PRESET_LAYER, INTERFACE_DIR / PRESET_LAYER.name)
VIEWS = renderstage.rig_views(CAMERA_RIG_VIEWS, names=tuple(RELEASE_RENDER_VIEW_NAMES))

def preset_sun_direction(spec: dict) -> np.ndarray:
    """Return the unit vector from the scene toward the preset's sun, matching the variant authoring convention."""
    azimuth, elevation = np.radians(float(spec["sun_azimuth_deg"])), np.radians(float(spec["sun_elevation_deg"]))
    return np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])

def frontlit_view(views: list[dict], direction: np.ndarray) -> tuple[str, float]:
    """Return the rig view whose camera direction is closest to the sun direction, with the angle between them."""
    best_name, best_angle = "", 180.0
    for view in views:
        camera_dir = np.asarray(view["position"], dtype=float) - np.asarray(view["look_at"], dtype=float)
        camera_dir = camera_dir / np.linalg.norm(camera_dir)
        angle = float(np.degrees(np.arccos(np.clip(np.dot(camera_dir, direction), -1.0, 1.0))))
        if angle < best_angle:
            best_name, best_angle = view["name"], angle
    return best_name, best_angle

PRESET_CALIBRATION_VIEWS: dict[str, str] = {}
for name in PRESET_NAMES:
    view_name, angle_deg = frontlit_view(VIEWS, preset_sun_direction(PRESETS[name]))
    PRESET_CALIBRATION_VIEWS[name] = view_name
    stage.step(preset=name, calibration_view=view_name, camera_sun_angle_deg=round(angle_deg, 1))

def preset_scene(name: str) -> Path:
    """Compose the candidate under one lighting preset into its own stage file."""
    path = RUN.dir("usd") / f"scene_lighting_{name}.usda"
    lit = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(lit, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(lit, CONTRACT_METERS_PER_UNIT)
    lit.GetRootLayer().subLayerPaths = [str(PUBLISHED_PRESETS), str(CANDIDATE)]
    lit.OverridePrim("/World/Environment").GetVariantSet("lighting").SetVariantSelection(name)
    lit.SetDefaultPrim(lit.GetPrimAtPath("/World"))
    lit.GetRootLayer().Save()
    return path

PRESET_SCENES = {name: preset_scene(name) for name in PRESET_NAMES}
for name, path in PRESET_SCENES.items():
    stage.step(preset=name, scene=path.name, kib=path.stat().st_size / 1024)
LIGHTING_WORKERS = min(RELEASE_CAPTURE_WORKERS, len(PRESET_SCENES))
LIGHTING_AGGREGATE_REQUIRED_MIB = LIGHTING_REQUIRED_MIB * LIGHTING_WORKERS
LIGHTING_BLOCKER = ""
try:
    allocation.require(GRANTED, LIGHTING_AGGREGATE_REQUIRED_MIB, what=f"{LIGHTING_WORKERS} concurrent release-preset workers at {LIGHTING_WIDTH}x{LIGHTING_HEIGHT}")
except allocation.AllocationError as exc:
    LIGHTING_BLOCKER = str(exc)
if not LIGHTING_BLOCKER and CALIBRATION_VERDICT != "PASS":
    LIGHTING_BLOCKER = f"week 3 lighting calibration verdict is {CALIBRATION_VERDICT} ({LIGHTING_CALIBRATION.get('blocker', 'no detail')}); a release rendered under an unvalidated light would measure the light's error, not the scene"
LIGHTING_CAN_RUN = not LIGHTING_BLOCKER
display(pd.DataFrame(VIEWS))
stage.done("MEASURED" if LIGHTING_CAN_RUN else "BLOCKED", scenes=len(PRESET_SCENES), views=len(VIEWS), workers=LIGHTING_WORKERS, required_mib=LIGHTING_AGGREGATE_REQUIRED_MIB, calibration_views=",".join(f"{k}={v}" for k, v in PRESET_CALIBRATION_VIEWS.items()), can_run=LIGHTING_CAN_RUN, granted_mib=GRANTED.budget_mib, blocker=LIGHTING_BLOCKER or "none")

# %% [markdown]
# #### Running The Presets

# %%
# render each preset's release set under a ladder-calibrated exposure as in-allocation container steps, or record why not
stage = report.start("LIGHTING RENDERS", presets=len(PRESET_SCENES), views=len(VIEWS), timeout_s=LIGHTING_TIMEOUT_S, ladder=EXPOSURE_LADDER, band=f"{EXPOSURE_BAND_LOW}-{EXPOSURE_BAND_HIGH}")
RENDER_POOL = RUN.dir("renders") / "validation"
RENDERED: dict[str, renderstage.CaptureResult] = {}
RENDER_FAILURES: dict[str, str] = {}
if not LIGHTING_CAN_RUN:
    report.blocked("LIGHTING RENDERS", "admission_failed", required_mib=LIGHTING_AGGREGATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, calibration=CALIBRATION_VERDICT, detail=LIGHTING_BLOCKER)
else:
    release_requests = {
        name: {
            "name": f"release_{name}", "stage_path": scene_path, "views": [{**view, "tag": name} for view in VIEWS],
            "out_dir": RENDER_POOL / name, "log_path": RUN.dir("logs") / f"capture_{name}.log",
            "width": LIGHTING_WIDTH, "height": LIGHTING_HEIGHT, "total_spp": LIGHTING_TOTAL_SPP, "knobs": K.values(),
            "exposure_mode": "ladder", "exposure_time_s": float(EXPOSURE_LADDER.split(",")[0]), "calibration_view": PRESET_CALIBRATION_VIEWS[name],
            "require_semantic_classes": REQUIRE_SEMANTIC_CLASSES, "max_unlabelled_fraction": MAX_UNLABELLED_FRACTION,
            "timeout_s": LIGHTING_TIMEOUT_S, "cache": CACHE,
        }
        for name, scene_path in PRESET_SCENES.items()
    }
    release_results = renderstage.capture_many(release_requests, workers=LIGHTING_WORKERS)
    for index, (name, result) in enumerate(release_results.items(), start=1):
        if result.ok:
            RENDERED[name] = result
        else:
            RENDER_FAILURES[name] = f"{result.reason} log={result.log_path}"
        stage.step(preset=index, of=len(PRESET_SCENES), name=name, status=result.status, views=result.report.get("views", 0))
LIGHTING_MEASURED = len(RENDERED) == len(PRESET_SCENES) and bool(RENDERED)
stage.done("RENDERED" if LIGHTING_MEASURED else "BLOCKED", rendered=len(RENDERED), expected=len(PRESET_SCENES), failures=",".join(RENDER_FAILURES) or "none")

# %% [markdown]
# ### 4.3 Exposure Evidence On The Target
#
# Exposure is measured over the pixels the depth buffer says hit the observatory, not over the whole frame, and it is read from each preset's metering view sidecar, which carries the ladder the choice was made from, the chosen exposure, the renderer's readback of it and the probe. The metering view differs per preset because it is the camera the preset's sun actually lights, and it travels with the calibration in the published evidence. The calibration is then written onto each lighting variant and published beside the presets, so the release carries the exposure it was validated under.

# %%
# read the exposure each preset was rendered at, score it against the band, and publish the calibration
stage = report.start("EXPOSURE", presets=len(RENDERED), band=f"{EXPOSURE_BAND_LOW}-{EXPOSURE_BAND_HIGH}", clipped_max=EXPOSURE_CLIPPED_MAX)
exposure_rows = []
LADDERS: dict[str, dict[str, object]] = {}
CALIBRATION: dict[str, dict[str, object]] = {}
for name, result in RENDERED.items():
    view = renders.load_view(result.out_dir, PRESET_CALIBRATION_VIEWS[name])
    sidecar = view["sidecar"]
    stats, exposure_block = sidecar["rgb_stats"], sidecar["exposure"]
    LADDERS[name] = exposure_block.get("ladder") or {}
    CALIBRATION[name] = {field: exposure_block[field] for field in exposure.STAGE_EXPOSURE_ATTRS}
    at_bar = stats["subject_fraction"] >= EXPOSURE_SUBJECT_MIN_FRACTION and EXPOSURE_BAND_LOW <= stats["median"] <= EXPOSURE_BAND_HIGH and stats["clipped_fraction"] <= EXPOSURE_CLIPPED_MAX and bool(exposure_block.get("readback_matches")) and not exposure_block.get("auto_exposure_enabled")
    exposure_rows.append({
        "preset": name, "calibration_view": PRESET_CALIBRATION_VIEWS[name], "exposure_time_s": exposure_block["exposure_time_s"], "ev_rel_base": exposure_block.get("ev_rel_base"), "subject_fraction": stats["subject_fraction"], "median": stats["median"], "clipped_fraction": stats["clipped_fraction"], "p01": stats["p01"], "p99": stats["p99"],
        "ladder_points": len(LADDERS[name].get("points", [])), "reached_band": LADDERS[name].get("reached_band"), "probe_responded": (exposure_block.get("probe") or {}).get("responded"), "readback_matches": exposure_block.get("readback_matches"), "at_bar": at_bar,
    })
    stage.step(preset=name, view=PRESET_CALIBRATION_VIEWS[name], time_s=exposure_block["exposure_time_s"], subject_fraction=stats["subject_fraction"], median=stats["median"], clipped=stats["clipped_fraction"], at_bar=at_bar)
for name, reason in RENDER_FAILURES.items():
    exposure_rows.append({"preset": name, "calibration_view": PRESET_CALIBRATION_VIEWS.get(name), "exposure_time_s": None, "ev_rel_base": None, "subject_fraction": None, "median": None, "clipped_fraction": None, "p01": None, "p99": None, "ladder_points": None, "reached_band": False, "probe_responded": None, "readback_matches": None, "at_bar": False})
    stage.step(preset=name, at_bar=False, reason=reason)

EXPOSURE = pd.DataFrame(exposure_rows) if exposure_rows else pd.DataFrame(columns=["preset", "exposure_time_s", "median", "clipped_fraction", "at_bar"])
display(EXPOSURE)
EXPOSURE_AT_BAR = bool(len(EXPOSURE)) and bool(EXPOSURE["at_bar"].all()) and len(EXPOSURE) == len(PRESET_SCENES)
EXPOSURE_PATH = RUN.write_text(RUN.dir("reports") / "exposure_metrics.csv", EXPOSURE.to_csv(index=False), role="table")
LADDER_ROWS = pd.DataFrame([{"preset": name, **point} for name, ladder in LADDERS.items() for point in ladder.get("points", [])])
LADDER_PATH = RUN.write_text(RUN.dir("reports") / "exposure_ladder.csv", LADDER_ROWS.to_csv(index=False), role="table")
EXPOSURE_V1 = {
    "schema": "lighting_exposure_v1", "measured_on_run": RUN.run_id, "band": [EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH], "target_median": EXPOSURE_TARGET_MEDIAN,
    "presets": {name: {**CALIBRATION[name], "calibration_view": PRESET_CALIBRATION_VIEWS[name], "median": float(EXPOSURE.loc[EXPOSURE["preset"] == name, "median"].iloc[0]), "clipped_fraction": float(EXPOSURE.loc[EXPOSURE["preset"] == name, "clipped_fraction"].iloc[0]), "reached_band": bool(LADDERS[name].get("reached_band")), "ladder": LADDERS[name]} for name in CALIBRATION},
    "presets_failed": RENDER_FAILURES,
}
EXPOSURE_V1_PATH = RUN.write_json(RUN.dir("interface") / "lighting_exposure_v1.json", EXPOSURE_V1, role="interface")
author_presets(PRESET_LAYER, CALIBRATION)
PUBLISHED_PRESETS = renderstage.publish_layer(PRESET_LAYER, INTERFACE_DIR / PRESET_LAYER.name)
stage.done("MEASURED" if len(EXPOSURE) else "BLOCKED", presets=len(EXPOSURE), at_bar=EXPOSURE_AT_BAR, calibrated_variants=len(CALIBRATION), table=EXPOSURE_PATH.name, ladder_rows=len(LADDER_ROWS), published=PUBLISHED_PRESETS.name)

# %% [markdown]
# #### 4.3.1 The Frames, Ladders & Luminance Distributions
#
# The frames per preset with their masks, each preset's ladder with the chosen point, and the luminance histogram per preset against the band. The histogram is the evidence the bar is written in, so it is drawn rather than summarised into a single number.

# %%
# show the release frames, the ladders and the luminance distributions per preset
stage = report.start("EXPOSURE FIGURE", presets=len(RENDERED))
if not RENDERED:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.text(0.5, 0.5, f"nothing to show:\n{LIGHTING_BLOCKER or ','.join(RENDER_FAILURES) or 'no preset rendered'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_xticks([])
    ax.set_yticks([])
    figures.publish(fig, RUN.dir("figures") / "exposure_evidence.png", subject="the lighting evidence panel, empty because no preset rendered", sidecar={"run_id": RUN.run_id, "rendered": False, "blocker": LIGHTING_BLOCKER, "failures": RENDER_FAILURES}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="nothing to show: no preset rendered, so there are no frames, ladders or histograms to plot")
else:
    LOADED = {name: [renders.load_view(result.out_dir, v["name"]) for v in VIEWS] for name, result in RENDERED.items()}
    VIEW_INDEX = {v["name"]: i for i, v in enumerate(VIEWS)}
    calibration_views = [dict(LOADED[name][VIEW_INDEX[PRESET_CALIBRATION_VIEWS[name]]], name=f"{name}/{PRESET_CALIBRATION_VIEWS[name]}") for name in LOADED]
    fig = montage.grid_figure(calibration_views, kinds=("rgb", "depth", "semantic", "instance"), max_views=len(calibration_views), title=f"Metering view per preset at {LIGHTING_WIDTH}x{LIGHTING_HEIGHT}, {LIGHTING_TOTAL_SPP} spp")
    figures.publish(fig, RUN.dir("figures") / "preset_frames.png", subject="the metering view of every lighting preset with its depth, semantic mask and instance mask under the calibrated exposure", sidecar={"run_id": RUN.run_id, "presets": list(LOADED), "calibration_views": PRESET_CALIBRATION_VIEWS, "rows": EXPOSURE.to_dict(orient="records")}, dpi=FIGURE_DPI)
    for name, ladder in LADDERS.items():
        stage.step(preset=name, ladder_points=len(ladder.get("points", [])), reached_band=ladder.get("reached_band"))
        if ladder.get("points"):
            fig = montage.ladder_figure(ladder["points"], band=(EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH), chosen=ladder.get("chosen"), title=f"Exposure ladder, preset {name}, reached_band={ladder.get('reached_band')}")
            figures.publish(fig, RUN.dir("figures") / f"exposure_ladder_{name}.png", subject=f"subject median, clipped fraction and subject fraction against exposure time for preset {name}, with the band and the chosen point", sidecar={"run_id": RUN.run_id, "preset": name, "ladder": ladder}, dpi=FIGURE_DPI)
    samples = {}
    for name, views_loaded in LOADED.items():
        view = views_loaded[VIEW_INDEX[PRESET_CALIBRATION_VIEWS[name]]]
        rgb = view["arrays"]["rgb"].astype(np.float64)[..., :3] / 255.0
        depth = view["arrays"]["distance_to_camera"]
        cut = view["sidecar"]["rgb_stats"]["background_cut_m"]
        mask = np.isfinite(depth) & (depth > 0) & (depth < cut)
        samples[name] = (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722)[mask]
    fig = montage.exposure_histogram_figure(samples, band=(EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH), medians={row["preset"]: row["median"] for _, row in EXPOSURE.iterrows() if row["median"] is not None})
    figures.publish(fig, RUN.dir("figures") / "exposure_evidence.png", subject="subject-pixel luminance distribution for each lighting preset under its calibrated exposure against the band", sidecar={"run_id": RUN.run_id, "rows": EXPOSURE.to_dict(orient="records"), "band": [EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH], "clipped_max": EXPOSURE_CLIPPED_MAX}, dpi=FIGURE_DPI)
    stage.done("MEASURED", presets=len(LOADED), at_bar=EXPOSURE_AT_BAR, ladders=sum(1 for ladder in LADDERS.values() if ladder.get("points")))

# %% [markdown]
# ### 4.4 Reproducing A Render From Its Sidecar Alone
#
# The bar says a render is reproducible from its sidecar. That is a claim about a file, so it is tested against the file: the stage, the camera, the sample count and the exposure are read back out of the sidecar with nothing else in scope, the frame is rendered again at that fixed exposure, and the two are compared on the same statistic the bar is written in.

# %%
# re-render one preset's calibration view using only what its sidecar carries, and compare the result
stage = report.start("REPRODUCTION", enabled=LIGHTING_REPRODUCTION_CHECK, tolerance=EXPOSURE_REPRODUCTION_TOLERANCE)
REPRODUCTION = pd.DataFrame(columns=["preset", "original_median", "replay_median", "delta", "replay_exposure_time_s"])
if not (LIGHTING_REPRODUCTION_CHECK and RENDERED):
    report.blocked("REPRODUCTION", "no_render_to_reproduce" if not RENDERED else "check_disabled", enabled=LIGHTING_REPRODUCTION_CHECK, rendered=len(RENDERED))
else:
    subject = next(iter(RENDERED))
    subject_view = PRESET_CALIBRATION_VIEWS[subject]
    sidecar = json.loads((RENDERED[subject].out_dir / f"{subject_view}.sidecar.json").read_text(encoding="utf-8"))
    replay_knobs = {**K.values(), "EXPOSURE_TONEMAP_OP": sidecar["exposure"]["tonemap_op"], "EXPOSURE_FILM_ISO": sidecar["exposure"]["film_iso"], "EXPOSURE_F_NUMBER": sidecar["exposure"]["f_number"], "EXPOSURE_RESPONSIVITY": sidecar["exposure"]["responsivity"], "EXPOSURE_SRGB_TO_GAMMA": sidecar["exposure"]["srgb_to_gamma"], "RENDER_DENOISER": bool(sidecar["denoiser"])}
    stage.step(phase="read_sidecar", preset=subject, stage_path=Path(sidecar["stage"]).name, spp=sidecar["total_spp"], px=f"{sidecar['width']}x{sidecar['height']}", time_s=sidecar["exposure"]["exposure_time_s"])
    replay = renderstage.capture(
        name=f"replay_{subject}", stage_path=Path(sidecar["stage"]), views=[{"name": f"{subject_view}_replay", "position": sidecar["position"], "look_at": sidecar["look_at"], "focal_length_mm": sidecar["focal_length_mm"], "horizontal_aperture_mm": sidecar["horizontal_aperture_mm"]}],
        out_dir=RUN.dir("renders") / f"{subject}_replay", log_path=RUN.dir("logs") / f"capture_{subject}_replay.log",
        width=int(sidecar["width"]), height=int(sidecar["height"]), total_spp=int(sidecar["total_spp"]), knobs=replay_knobs,
        exposure_mode="fixed", exposure_time_s=float(sidecar["exposure"]["exposure_time_s"]), exposure_scope="set", annotators="rgb,distance_to_camera",
        require_semantic_classes=0, timeout_s=LIGHTING_TIMEOUT_S, cache=CACHE,
    )
    if not replay.ok:
        report.blocked("REPRODUCTION", "replay_step_failed", preset=subject, detail=replay.reason)
    else:
        replay_view = renders.load_view(replay.out_dir, f"{subject_view}_replay")
        original_median = float(EXPOSURE.loc[EXPOSURE["preset"] == subject, "median"].iloc[0])
        replay_median = float(replay_view["sidecar"]["rgb_stats"]["median"])
        REPRODUCTION = pd.DataFrame([{"preset": subject, "original_median": original_median, "replay_median": replay_median, "delta": abs(replay_median - original_median), "replay_exposure_time_s": replay_view["sidecar"]["exposure"]["exposure_time_s"]}])
REPRODUCIBLE = bool(len(REPRODUCTION)) and bool((REPRODUCTION["delta"] <= EXPOSURE_REPRODUCTION_TOLERANCE).all())
display(REPRODUCTION if len(REPRODUCTION) else pd.DataFrame([{"reproduction": "not measured", "reason": "no render to reproduce or the check is disabled"}]))
stage.done("MEASURED" if len(REPRODUCTION) else "BLOCKED", reproduced=len(REPRODUCTION), reproducible=REPRODUCIBLE, tolerance=EXPOSURE_REPRODUCTION_TOLERANCE)

# %% [markdown]
# ## 5. Reconstruction Filmstrip
#
# ### 5.1 The rebuildStage Variant Set
#
# The release claims the telescope was reconstructed from raw source data in auditable steps, so the steps are authored into the scene itself as a `rebuildStage` variant set rather than narrated. Each variant references a per-stage root composing a cumulative subset of the published stack, from the delivered export and the untouched GLB conversion up to the full candidate. The `topology_repaired` stage composes the repair overlay from section 2 over the rebuilt hierarchy, the paths its overs were authored against, and the repair layer stays in every later stage so no downstream transition smuggles a geometry change. The last two stages compose identical layer stacks by construction, because the physics overlay moves no pixels, so their rendered difference measures pure sampler noise and becomes the significance floor every other transition is read against.

# %%
# assemble the stage sequence from published layers, author the per-stage roots and the variant set, and verify switching
TEL.set_phase("reconstruction_filmstrip")
stage = report.start("REBUILD STAGES", variant_set=REBUILD_VARIANT_SET, raw_package=str(RAW_INTERFACE_DIR), raw_present=RAW_PACKAGE_PRESENT)
REBUILD_DIR = RUN.dir("usd") / "rebuild"
HIERARCHY_LAYERS = [PUBLISHED_COMPOSE, SEGMENT_OVERLAY, SUBTREE_OVERLAY]
REBUILD_REPORT_PATH = RUN.dir("reports") / "rebuild_stages.json"
REBUILD: dict = {"variant_checks": []}
REBUILD_SEQUENCE: list[dict] = []
STAGE_ROOTS: dict[str, Path] = {}
REBUILD_PASSED = False
rebuild_code = -1
if not RAW_PACKAGE_PRESENT:
    stage.done("BLOCKED", reason=f"the raw import package is absent from {RAW_INTERFACE_DIR}; week 1 publishes it from a full conversion run")
REBUILD_SEQUENCE = [] if not RAW_PACKAGE_PRESENT else [
    {"name": "source_reference", "source": str(MODEL_A_STAGE), "sublayers": [str(ENVIRONMENT_LAYER)], "note": "the delivered usdc export under the calibrated sun, the target every rebuild stage is read against"},
    {"name": "raw_import", "source": str(RAW_IMPORT_USD), "sublayers": [str(ENVIRONMENT_LAYER)], "note": "the GLB conversion exactly as omni.kit.asset_converter wrote it, axes and scale untouched"},
    {"name": "normalized", "source": None, "sublayers": [str(RAW_ALIGNED_LAYER), str(ENVIRONMENT_LAYER)], "note": "the conversion rotated to the contract up axis and scaled onto the reference envelope"},
    {"name": "segments_extracted", "source": None, "sublayers": [str(SEGMENT_OVERLAY), str(ENVIRONMENT_LAYER)], "note": "the eighteen posable primary mirror segments alone, rebuilt from source geometry"},
    {"name": "hierarchy_rebuilt", "source": str(MODEL_A_STAGE), "sublayers": [str(p) for p in (*HIERARCHY_LAYERS, ENVIRONMENT_LAYER)], "note": "the full component hierarchy with claimed source copies deactivated, unshaded"},
    {"name": "topology_repaired", "source": str(MODEL_A_STAGE), "sublayers": [str(p) for p in (PUBLISHED_REPAIR, *HIERARCHY_LAYERS, ENVIRONMENT_LAYER)], "note": "the export's zero-area faces removed, normals repaired and duplicate points welded under the manifold constraint, composed as an overlay on the rebuilt hierarchy"},
    {"name": "materials_bound", "source": str(MODEL_A_STAGE), "sublayers": [str(p) for p in (PUBLISHED_REPAIR, *HIERARCHY_LAYERS, ENVIRONMENT_LAYER, *MEASURED_LAYERS)], "note": "measured physical materials bound on the repaired geometry, untextured"},
    {"name": "textures_bound", "source": str(MODEL_A_STAGE), "sublayers": [str(p) for p in (PUBLISHED_REPAIR, *HIERARCHY_LAYERS, ENVIRONMENT_LAYER, MATERIAL_LIBRARY_LAYER, *MEASURED_LAYERS)], "note": "the recovered textured library composed over the measured materials"},
    {"name": "semantics_bound", "source": str(MODEL_A_STAGE), "sublayers": [str(p) for p in (PUBLISHED_REPAIR, *HIERARCHY_LAYERS, SEMANTIC_ZONES_LAYER, ENVIRONMENT_LAYER, MATERIAL_LIBRARY_LAYER, *MEASURED_LAYERS)], "note": "semantic classes and invisible safety zones authored on every active mesh"},
    {"name": "physics_bound", "source": str(MODEL_A_STAGE), "sublayers": [str(p) for p in CANDIDATE_LAYERS], "note": "colliders and mass on the candidate; physics moves no pixels"},
    {"name": "final", "source": str(MODEL_A_STAGE), "sublayers": [str(p) for p in CANDIDATE_LAYERS], "note": "the release candidate stack exactly as section 2 composed it; its delta against physics_bound is the sampler noise floor"},
]
if RAW_PACKAGE_PRESENT:
    REBUILD_CONFIG = RUN.write_json(RUN.dir("reports") / "rebuild_stages_config.json", {"schema": rebuild_stages.SCHEMA, "variant_set": REBUILD_VARIANT_SET, "default_variant": "final", "stages": REBUILD_SEQUENCE}, role="report")
    rebuild_code = rebuild_stages.main(["--config", str(REBUILD_CONFIG), "--out-dir", str(REBUILD_DIR), "--up-axis", CONTRACT_UP_AXIS, "--meters-per-unit", str(CONTRACT_METERS_PER_UNIT), "--report", str(REBUILD_REPORT_PATH)])
    REBUILD = json.loads(REBUILD_REPORT_PATH.read_text(encoding="utf-8"))
    RUN.register(REBUILD_REPORT_PATH, role="report")
    REBUILD_VARIANT_LAYER = Path(REBUILD["variant_layer"])
    RUN.register(REBUILD_VARIANT_LAYER, role="usd")
    STAGE_ROOTS = {row["stage"]: REBUILD_DIR / row["root"] for row in REBUILD["stages"]}
    REBUILD_PASSED = rebuild_code == 0 and bool(REBUILD["passed"])
    display(pd.DataFrame(REBUILD["stages"])[["stage", "root", "meshes_active", "radius_m", "note"]])
    stage.done("AUTHORED" if REBUILD_PASSED else "FAILED", stages=len(STAGE_ROOTS), variant_checks=sum(1 for c in REBUILD["variant_checks"] if c["matches"]), of=len(REBUILD["variant_checks"]), layer=REBUILD_VARIANT_LAYER.name, exit_code=rebuild_code)

# %% [markdown]
# ### 5.2 Rendering Every Stage Under Per-View Suns At Per-View Exposures
#
# The filmstrip is pixel-comparable down each column only if nothing but the scene changes between rows, so every stage renders through the canonical rig at one resolution, with each view under its own validation sun orientation and its own calibrated exposure held fixed across all stages. The epoch environment carries one straight-down sun, and the chain measured that leaving whole cameras staring at unlit geometry no exposure can recover, so a validationSun variant swings the same calibrated light toward each camera through a wrapper stage that composes over the untouched rebuild roots. The final stage calibrates one exposure per view with the shared ladder, then every other stage renders fixed at the times the final stage chose, so a dark raw import reads as a property of that stage rather than of the metering. Annotators stay at rgb and depth and the semantic-class gate is off, because the early stages carry no semantic labels yet.

# %%
# author the per-view filmstrip suns, wrap the rebuild roots, then render final under the ladder and every other stage fixed per view
stage = report.start("FILMSTRIP RENDERS", stages=len(STAGE_ROOTS), views=",".join(FILMSTRIP_VIEW_NAMES) or "all", px=f"{FILMSTRIP_WIDTH}x{FILMSTRIP_HEIGHT}", total_spp=FILMSTRIP_TOTAL_SPP, required_mib=FILMSTRIP_REQUIRED_MIB, sun_offsets_deg=f"{FILMSTRIP_SUN_AZIMUTH_OFFSET_DEG:g}/{FILMSTRIP_SUN_ELEVATION_OFFSET_DEG:g}")
FILMSTRIP_RIG_VIEWS = renderstage.rig_views(CAMERA_RIG_VIEWS, names=tuple(FILMSTRIP_VIEW_NAMES))
FILMSTRIP_VIEWS = [dict(view, variant={"set": validation_sun.VARIANT_SET, "selection": view["name"]}) for view in FILMSTRIP_RIG_VIEWS]
if RELEASE_CALIBRATION_VIEW not in [v["name"] for v in FILMSTRIP_VIEWS]:
    raise ValueError(f"filmstrip views {[v['name'] for v in FILMSTRIP_VIEWS]} must include the calibration view {RELEASE_CALIBRATION_VIEW}")
FILMSTRIP_WORKERS = min(FILMSTRIP_CAPTURE_WORKERS, max(1, len(STAGE_ROOTS) - 1))
FILMSTRIP_AGGREGATE_REQUIRED_MIB = FILMSTRIP_REQUIRED_MIB * FILMSTRIP_WORKERS
FILMSTRIP_BLOCKER = ""
try:
    allocation.require(GRANTED, FILMSTRIP_AGGREGATE_REQUIRED_MIB, what=f"{FILMSTRIP_WORKERS} concurrent filmstrip workers at {FILMSTRIP_WIDTH}x{FILMSTRIP_HEIGHT}")
except allocation.AllocationError as exc:
    FILMSTRIP_BLOCKER = str(exc)
FILMSTRIP_POOL = RUN.dir("renders") / "rebuild"
FILMSTRIP_RENDERS: dict[str, renderstage.CaptureResult] = {}
FILMSTRIP_FAILURES: dict[str, str] = {}
FILMSTRIP_EXPOSURE_BY_VIEW: dict[str, float] = {}
if FILMSTRIP_BLOCKER:
    report.blocked("FILMSTRIP RENDERS", "allocation_insufficient", required_mib=FILMSTRIP_AGGREGATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=FILMSTRIP_BLOCKER)
elif not REBUILD_PASSED:
    report.blocked("FILMSTRIP RENDERS", "variant_set_not_at_bar", exit_code=rebuild_code)
else:
    FILMSTRIP_SUN_LAYER = RUN.dir("usd") / "filmstrip_validation_sun_v1.usda"
    FILMSTRIP_SUN_DIRECTIONS = validation_sun.author(
        FILMSTRIP_SUN_LAYER, FILMSTRIP_RIG_VIEWS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT,
        azimuth_offset_deg=FILMSTRIP_SUN_AZIMUTH_OFFSET_DEG, elevation_offset_deg=FILMSTRIP_SUN_ELEVATION_OFFSET_DEG,
        elevation_limit_deg=FILMSTRIP_SUN_ELEVATION_LIMIT_DEG, default_selection=RELEASE_CALIBRATION_VIEW, step=stage.step,
    )
    RUN.register(FILMSTRIP_SUN_LAYER, role="usd")
    FILMSTRIP_STAGE_ROOTS = {name: validation_sun.wrap(RUN.dir("usd") / f"filmstrip_{name}.usda", [FILMSTRIP_SUN_LAYER, STAGE_ROOTS[name]], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT) for name in STAGE_ROOTS}
    for wrapper_path in FILMSTRIP_STAGE_ROOTS.values():
        RUN.register(wrapper_path, role="usd")
    FILMSTRIP_ORDER = [REBUILD_SEQUENCE[-1]["name"], *[s["name"] for s in REBUILD_SEQUENCE[:-1]]]
    calibration_name = FILMSTRIP_ORDER[0]
    calibration_result = renderstage.capture(
        name=f"rebuild_{calibration_name}", stage_path=FILMSTRIP_STAGE_ROOTS[calibration_name],
        views=[{**view, "tag": calibration_name} for view in FILMSTRIP_VIEWS],
        out_dir=FILMSTRIP_POOL / calibration_name, log_path=RUN.dir("logs") / f"capture_rebuild_{calibration_name}.log",
        width=FILMSTRIP_WIDTH, height=FILMSTRIP_HEIGHT, total_spp=FILMSTRIP_TOTAL_SPP, knobs=K.values(),
        exposure_mode="ladder", exposure_scope="view", exposure_time_s=float(EXPOSURE_LADDER.split(",")[0]),
        calibration_view=RELEASE_CALIBRATION_VIEW, annotators="rgb,distance_to_camera", require_semantic_classes=0,
        extra_flags=["--variant-prim", validation_sun.ENVIRONMENT_PATH, "--variant-settle-updates", str(FILMSTRIP_VARIANT_SETTLE_UPDATES)],
        timeout_s=LIGHTING_TIMEOUT_S, cache=CACHE,
    )
    stage.step(stage_index=1, of=len(FILMSTRIP_ORDER), name=calibration_name, status=calibration_result.status, views=calibration_result.report.get("views", 0), exposure="ladder_per_view")
    if not calibration_result.ok:
        FILMSTRIP_FAILURES[calibration_name] = f"{calibration_result.reason} log={calibration_result.log_path}"
        report.blocked("FILMSTRIP RENDERS", "calibration_stage_failed", stage_name=calibration_name, detail=calibration_result.reason)
    else:
        FILMSTRIP_RENDERS[calibration_name] = calibration_result
        for view in FILMSTRIP_VIEWS:
            FILMSTRIP_EXPOSURE_BY_VIEW[view["name"]] = float(json.loads((calibration_result.out_dir / f"{view['name']}.sidecar.json").read_text(encoding="utf-8"))["exposure"]["exposure_time_s"])
            stage.step(calibrated_view=view["name"], time_s=FILMSTRIP_EXPOSURE_BY_VIEW[view["name"]])
        filmstrip_requests = {
            name: {
                "name": f"rebuild_{name}", "stage_path": FILMSTRIP_STAGE_ROOTS[name],
                "views": [{**view, "tag": name, "exposure_time_s": FILMSTRIP_EXPOSURE_BY_VIEW[view["name"]]} for view in FILMSTRIP_VIEWS],
                "out_dir": FILMSTRIP_POOL / name, "log_path": RUN.dir("logs") / f"capture_rebuild_{name}.log",
                "width": FILMSTRIP_WIDTH, "height": FILMSTRIP_HEIGHT, "total_spp": FILMSTRIP_TOTAL_SPP, "knobs": K.values(),
                "exposure_mode": "fixed", "exposure_scope": "set", "exposure_time_s": FILMSTRIP_EXPOSURE_BY_VIEW[RELEASE_CALIBRATION_VIEW],
                "calibration_view": RELEASE_CALIBRATION_VIEW, "annotators": "rgb,distance_to_camera", "require_semantic_classes": 0,
                "extra_flags": ["--variant-prim", validation_sun.ENVIRONMENT_PATH, "--variant-settle-updates", str(FILMSTRIP_VARIANT_SETTLE_UPDATES)],
                "timeout_s": LIGHTING_TIMEOUT_S, "cache": CACHE,
            }
            for name in FILMSTRIP_ORDER[1:]
        }
        filmstrip_results = renderstage.capture_many(filmstrip_requests, workers=FILMSTRIP_WORKERS)
        for index, (name, result) in enumerate(filmstrip_results.items(), start=2):
            stage.step(stage_index=index, of=len(FILMSTRIP_ORDER), name=name, status=result.status, views=result.report.get("views", 0), exposure="fixed_per_view")
            if result.ok:
                FILMSTRIP_RENDERS[name] = result
            else:
                FILMSTRIP_FAILURES[name] = f"{result.reason} log={result.log_path}"
FILMSTRIP_COMPLETE = len(FILMSTRIP_RENDERS) == len(STAGE_ROOTS) and bool(FILMSTRIP_RENDERS)
stage.done("RENDERED" if FILMSTRIP_COMPLETE else "BLOCKED", rendered=len(FILMSTRIP_RENDERS), expected=len(STAGE_ROOTS), workers=FILMSTRIP_WORKERS, required_mib=FILMSTRIP_AGGREGATE_REQUIRED_MIB, exposure_times=",".join(f"{k}={v:.3g}s" for k, v in FILMSTRIP_EXPOSURE_BY_VIEW.items()) or "uncalibrated", failures=",".join(FILMSTRIP_FAILURES) or "none")

# %% [markdown]
# #### 5.2.1 The Filmstrip & Its Difference Heatmaps
#
# One row per stage in rebuild order, one column per rig view, every column under its own validation sun at its own calibrated exposure held fixed down the strip; below it, the absolute luma difference between consecutive stages with the per-panel mean printed in the corner. Deltas compare panels within a column, where sun and exposure never change, so a difference is a property of the stage transition alone. The physics_bound to final transition differences two renders of the same layer stack, so its mean delta is the sampler noise floor, and a transition reads as a visual change only where its mean clears that floor.

# %%
# assemble the filmstrip and the consecutive-stage difference heatmaps from the rendered buffers
stage = report.start("FILMSTRIP FIGURE", rendered=len(FILMSTRIP_RENDERS), of=len(STAGE_ROOTS))
FILMSTRIP_ROWS = [s["name"] for s in REBUILD_SEQUENCE if s["name"] in FILMSTRIP_RENDERS]
DELTAS = pd.DataFrame(columns=["transition", "view", "mean_abs_luma_delta", "max_abs_luma_delta", "changed_fraction_gt_1pct"])
NOISE_FLOOR_DELTA = float("nan")
if len(FILMSTRIP_ROWS) < 2:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.text(0.5, 0.5, f"nothing to show:\n{FILMSTRIP_BLOCKER or ','.join(FILMSTRIP_FAILURES) or 'fewer than two rebuild stages rendered'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_xticks([])
    ax.set_yticks([])
    figures.publish(fig, RUN.dir("figures") / "reconstruction_filmstrip.png", subject="the reconstruction filmstrip, empty because fewer than two rebuild stages rendered", sidecar={"run_id": RUN.run_id, "rendered": FILMSTRIP_ROWS, "blocker": FILMSTRIP_BLOCKER, "failures": FILMSTRIP_FAILURES}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason=f"fewer than two rebuild stages rendered: blocker={FILMSTRIP_BLOCKER or 'none'} failures={','.join(FILMSTRIP_FAILURES) or 'none'}")
else:
    FILMSTRIP_STAGES = [{"name": name, "views": [renders.load_view(FILMSTRIP_RENDERS[name].out_dir, v["name"]) for v in FILMSTRIP_VIEWS]} for name in FILMSTRIP_ROWS]
    fig = montage.filmstrip_figure(FILMSTRIP_STAGES, title=f"Reconstruction filmstrip, {len(FILMSTRIP_ROWS)} stages x {len(FILMSTRIP_VIEWS)} views at {FILMSTRIP_WIDTH}x{FILMSTRIP_HEIGHT}, {FILMSTRIP_TOTAL_SPP} spp, per-view suns and exposures")
    figures.publish(fig, RUN.dir("figures") / "reconstruction_filmstrip.png", subject="the telescope rebuilt stage by stage through the canonical rig, each view under its own validation sun at the exposure calibrated on the final stage and held fixed down its column", sidecar={"run_id": RUN.run_id, "stages": FILMSTRIP_ROWS, "views": [v["name"] for v in FILMSTRIP_VIEWS], "px": [FILMSTRIP_WIDTH, FILMSTRIP_HEIGHT], "total_spp": FILMSTRIP_TOTAL_SPP, "exposure_time_s_by_view": FILMSTRIP_EXPOSURE_BY_VIEW, "sun_directions": FILMSTRIP_SUN_DIRECTIONS, "notes": {s["name"]: s["note"] for s in REBUILD_SEQUENCE}}, dpi=FIGURE_DPI)
    fig, DELTAS = montage.delta_figure(FILMSTRIP_STAGES, title="Consecutive-stage luma deltas, per-panel mean printed in the corner")
    noise_rows = DELTAS[DELTAS["transition"] == "physics_bound -> final"]
    NOISE_FLOOR_DELTA = float(noise_rows["mean_abs_luma_delta"].mean()) if len(noise_rows) else float("nan")
    figures.publish(fig, RUN.dir("figures") / "reconstruction_deltas.png", subject="absolute luma difference between consecutive rebuild stages per view, with the physics_bound to final panel measuring the sampler noise floor", sidecar={"run_id": RUN.run_id, "records": DELTAS.to_dict(orient="records"), "noise_floor_mean_delta": NOISE_FLOOR_DELTA if np.isfinite(NOISE_FLOOR_DELTA) else None}, dpi=FIGURE_DPI)
    DELTAS_PATH = RUN.write_text(RUN.dir("reports") / "reconstruction_deltas.csv", DELTAS.to_csv(index=False), role="table")
    transitions = DELTAS.groupby("transition", sort=False)["mean_abs_luma_delta"].mean()
    for transition, mean_delta in transitions.items():
        stage.step(transition=transition, mean_delta=round(float(mean_delta), 5), above_noise=bool(mean_delta > NOISE_FLOOR_DELTA) if np.isfinite(NOISE_FLOOR_DELTA) else "unmeasured")
    display(transitions.to_frame())
    stage.done("MEASURED", transitions=len(transitions), noise_floor=round(NOISE_FLOOR_DELTA, 6) if np.isfinite(NOISE_FLOOR_DELTA) else "unmeasured", table=DELTAS_PATH.name)

# %% [markdown]
# #### 5.2.2 Raw Against Final
#
# The two ends of the filmstrip isolated into the release-set summary panel: the untouched GLB conversion on the top row and the finished candidate below it, through the same rig with each view under the same sun and calibrated exposure in both rows, so the whole reconstruction reads in a single before-and-after.

# %%
# isolate the raw import and the finished candidate from the filmstrip buffers into one montage
stage = report.start("RAW VS FINAL", raw_rendered="raw_import" in FILMSTRIP_RENDERS, final_rendered="final" in FILMSTRIP_RENDERS)
if "raw_import" in FILMSTRIP_RENDERS and "final" in FILMSTRIP_RENDERS:
    RAW_FINAL_PAIR = [{"name": name, "views": [renders.load_view(FILMSTRIP_RENDERS[name].out_dir, v["name"]) for v in FILMSTRIP_VIEWS]} for name in ("raw_import", "final")]
    fig = montage.filmstrip_figure(RAW_FINAL_PAIR, title=f"Raw import against the release candidate, {len(FILMSTRIP_VIEWS)} views at {FILMSTRIP_WIDTH}x{FILMSTRIP_HEIGHT}, {FILMSTRIP_TOTAL_SPP} spp, per-view suns and exposures")
    figures.publish(fig, RUN.dir("figures") / "raw_vs_final.png", subject="the untouched GLB conversion above the finished release candidate through the same rig, each view under its own validation sun at its calibrated exposure", sidecar={"run_id": RUN.run_id, "stages": ["raw_import", "final"], "views": [v["name"] for v in FILMSTRIP_VIEWS], "px": [FILMSTRIP_WIDTH, FILMSTRIP_HEIGHT], "total_spp": FILMSTRIP_TOTAL_SPP, "exposure_time_s_by_view": FILMSTRIP_EXPOSURE_BY_VIEW}, dpi=FIGURE_DPI)
    stage.done("RENDERED", views=len(FILMSTRIP_VIEWS), exposure_times=",".join(f"{k}={v:.3g}s" for k, v in FILMSTRIP_EXPOSURE_BY_VIEW.items()))
else:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.text(0.5, 0.5, f"nothing to show:\n{FILMSTRIP_BLOCKER or ','.join(FILMSTRIP_FAILURES) or 'raw_import or final did not render'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_xticks([])
    ax.set_yticks([])
    figures.publish(fig, RUN.dir("figures") / "raw_vs_final.png", subject="the raw-versus-final montage, empty because one of its two stages did not render", sidecar={"run_id": RUN.run_id, "blocker": FILMSTRIP_BLOCKER, "failures": FILMSTRIP_FAILURES}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason=f"raw_import rendered={'raw_import' in FILMSTRIP_RENDERS} final rendered={'final' in FILMSTRIP_RENDERS}")

# %% [markdown]
# ### 5.3 Publishing The Variant Layer
#
# The variant set is an interface: week 6's assembly animation and any consumer wanting a specific rebuild stage select it by name instead of reassembling sublayers. The stage roots and the variant layer publish together as one directory, with the variant layer referencing its roots relatively, so the package relocates as a unit while the roots keep resolving the published interface layers beneath them.

# %%
# publish the variant layer, its stage roots, the verification report and the config to the interface
stage = report.start("REBUILD PUBLISH", destination=str(REBUILD_INTERFACE_DIR), at_bar=REBUILD_PASSED)
REBUILD_PUBLISHED: list[Path] = []
if not REBUILD_PASSED:
    stage.done("BLOCKED", reason=f"variant set not verified: exit_code={rebuild_code}")
else:
    for source_path in sorted(REBUILD_DIR.glob("*.usda")) + [REBUILD_REPORT_PATH, REBUILD_CONFIG]:
        REBUILD_PUBLISHED.append(renderstage.publish_layer(source_path, REBUILD_INTERFACE_DIR / source_path.name))
    display(pd.DataFrame([{"file": p.name, "kib": round(p.stat().st_size / 1024, 1)} for p in REBUILD_PUBLISHED]))
    stage.done("AUTHORED", files=len(REBUILD_PUBLISHED), bytes=sum(p.stat().st_size for p in REBUILD_PUBLISHED), destination=str(REBUILD_INTERFACE_DIR))

# %% [markdown]
# ## 6. Working LOD Decision
#
# ### 6.1 The Curve, The Gate & The Release Overlays
#
# DP-G1-A picks the coarsest level whose renders are indistinguishable from the reference at the rung where the instrument can tell. That needs the fidelity axis week 3 measured against its noise floor and week 4 assembled. The level-of-detail overlays are also regenerated over the release candidate here, with every protected structure required, so the level the decision names exists as a layer the package can ship.

# %%
# read the sweep gate and the curve the earlier weeks published, and regenerate the overlays on the release candidate
TEL.set_phase("working_lod_decision")
stage = report.start("LOD GATE", threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO, target_ratios=",".join(str(r) for r in LOD_TARGET_RATIOS))
GATE_PATH = run.Run.latest(RUNS_ROOT, "week_03", "reports/sweep_gate.json", modes=UPSTREAM_MODES)
CURVE_PATH = run.Run.latest(RUNS_ROOT, "week_04", "reports/lod_curve.csv", modes=UPSTREAM_MODES)
GATE = json.loads(GATE_PATH.read_text(encoding="utf-8"))
CURVE = pd.read_csv(CURVE_PATH)
FIDELITY_AVAILABLE = bool(GATE.get("noise_floor_measured")) and "image_delta" in CURVE.columns and "noise_floor" in CURVE.columns
LOD_REPORT = RUN.dir("reports") / "lod_candidates.json"
lod_code = lod_decimate.main([
    "--scene", str(CANDIDATE), "--out-dir", str(RUN.dir("lod")), "--target-ratios", ",".join(str(r) for r in LOD_TARGET_RATIOS),
    "--min-faces", str(LOD_MIN_FACES),
    "--protect", LOD_PROTECT_PATTERNS, "--require-protected", LOD_REQUIRE_PROTECTED, "--label-attribute", CONTRACT_LABEL_ATTRIBUTE, "--report", str(LOD_REPORT),
])
LOD = json.loads(LOD_REPORT.read_text(encoding="utf-8"))
RUN.register(LOD_REPORT, role="report")
LOD_OVERLAYS = {c["level"]: Path(c["overlay"]) for c in LOD["candidates"]}
LOD_PRESERVED = lod_code == 0 and all(not c["uv_failures"] and not c["protected_touched"] and not c["required_protected_missing"] for c in LOD["candidates"])
display(CURVE)
stage.done("MEASURED" if LOD_PRESERVED else "FAILED", rows=len(CURVE), levels=int(CURVE["level"].nunique()), sweep_admissible=bool(GATE.get("sweep_admissible")), fidelity_available=FIDELITY_AVAILABLE, release_overlays=len(LOD_OVERLAYS), protected_preserved=LOD_PRESERVED, lod_exit_code=lod_code, blocker=str(GATE.get("blocker", "")))

# %% [markdown]
# ### 6.2 The Decision

# %%
# decide the working level where the curve supports it, and defer with the blocker named where it does not
stage = report.start("DP-G1-A", fidelity_available=FIDELITY_AVAILABLE, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO)
if FIDELITY_AVAILABLE:
    CURVE.attrs["reference"] = "reference"
    VERDICT_LOD = imagecompare.decide_working_lod(CURVE, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO)
    WORKING_LOD = str(VERDICT_LOD["working_lod"])
    DECISION_STATE = str(VERDICT_LOD["state"])
    DECISION_REASON = str(VERDICT_LOD["reason"])
else:
    VERDICT_LOD = {}
    WORKING_LOD = ""
    DECISION_STATE = "deferred"
    DECISION_REASON = f"the fidelity axis is not measured: {GATE.get('blocker', 'sweep gate closed')}"
WORKING_OVERLAY = LOD_OVERLAYS.get(WORKING_LOD)
DECISION = {
    "decision": "DP-G1-A", "question": "which level of detail is the working level for downstream consumers",
    "state": DECISION_STATE, "working_lod": WORKING_LOD, "working_overlay": str(WORKING_OVERLAY) if WORKING_OVERLAY else ("reference geometry, no overlay" if WORKING_LOD == "reference" else "absent"),
    "reason": DECISION_REASON, "threshold": LOD_FIDELITY_THRESHOLD, "detect_ratio": LOD_DETECT_RATIO, "rung_spp": VERDICT_LOD.get("rung_spp"), "admissible": VERDICT_LOD.get("admissible", []), "per_rung_floor": VERDICT_LOD.get("per_rung_floor", {}),
    "curve_cited": str(CURVE_PATH), "curve_sha256": run.sha256_file(CURVE_PATH), "gate_cited": str(GATE_PATH), "gate_sha256": run.sha256_file(GATE_PATH),
    "release_overlays": {k: str(v) for k, v in LOD_OVERLAYS.items()}, "decided_by_run": RUN.run_id,
}
DECISION_PATH = RUN.write_json(RUN.dir("interface") / "dp_g1_a_working_lod.json", DECISION, role="interface")
display(pd.DataFrame([{k: v for k, v in DECISION.items() if k not in ("admissible", "per_rung_floor", "release_overlays")}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", state=DECISION_STATE, working_lod=WORKING_LOD or "none", rung_spp=VERDICT_LOD.get("rung_spp"), record=DECISION_PATH.name)

# %% [markdown]
# #### The Curve Behind The Decision

# %%
# plot the curve with the decision, or the compute axis alone with the missing axis named
stage = report.start("LOD FIGURE", rows=len(CURVE), fidelity=FIDELITY_AVAILABLE)
if FIDELITY_AVAILABLE:
    fig = montage.lod_curve_figure(CURVE, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO, title=f"DP-G1-A, {DECISION_STATE}: working level {WORKING_LOD} at spp {VERDICT_LOD.get('rung_spp')}")
else:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    axes[0].plot(CURVE["faces_after"], CURVE["bytes"] / 2**20, marker="o")
    axes[0].set_xlabel("faces")
    axes[0].set_ylabel("layer size (MiB)")
    axes[0].set_title("Compute axis, measured")
    axes[1].text(0.5, 0.5, f"nothing to show:\n{DECISION_REASON}", ha="center", va="center", transform=axes[1].transAxes, fontsize=9, color="#e5c07b")
    axes[1].set_title("Fidelity axis, not measured")
    fig.suptitle(f"DP-G1-A, {DECISION_STATE}")
figures.publish(
    fig,
    RUN.dir("figures") / "working_lod_decision.png",
    subject="the level-of-detail curve behind DP-G1-A with the noise floor, the detect ratio, the threshold and the decision",
    sidecar={"run_id": RUN.run_id, "decision": {k: v for k, v in DECISION.items() if k != "release_overlays"}, "curve": CURVE.to_dict(orient="records")},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", state=DECISION_STATE, rows=len(CURVE))

# %% [markdown]
# ### 6.3 Geometry Error On The Release Asset
#
# Numbers alone hide where error lives, so the release evidence paints it on the asset. Sample every surface area-weighted, query the other surface's bounding-volume hierarchy with NVIDIA Warp for the nearest point, and colour each sample by that distance on one shared scale. The first panel reads the candidate against the delivered export, near zero everywhere except where the topology repair moved geometry, and the remaining panels read each regenerated level-of-detail overlay against the candidate it decimates, showing where every level spends its error budget.

# %%
# sample each surface and measure the per-sample nearest-surface distance with warp on the allocation device
TEL.set_phase("geometry_error_heatmap")
stage = report.start("GEOMETRY HEATMAP", samples=GEOMETRY_HEATMAP_SAMPLES, comparisons=1 + len(LOD_OVERLAYS), ceiling_m=GEOMETRY_HEATMAP_CEILING_M, required_mib=GEOMETRY_METRICS_REQUIRED_MIB)
GEOMETRY_MAX_DISTANCE_M = ENVELOPE_RADIUS_M * GEOMETRY_MAX_DISTANCE_FACTOR
HEATMAP_BLOCKER = ""
try:
    allocation.require(GRANTED, GEOMETRY_METRICS_REQUIRED_MIB, what=f"the {1 + len(LOD_OVERLAYS)}-panel warp geometry-error heatmap at {GEOMETRY_HEATMAP_SAMPLES:,} samples")
except allocation.AllocationError as exc:
    HEATMAP_BLOCKER = str(exc)
HEATMAP_ROWS: list[dict] = []
HEATMAP_MEASURED = False
if HEATMAP_BLOCKER:
    report.blocked("GEOMETRY HEATMAP", "allocation_insufficient", required_mib=GEOMETRY_METRICS_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=HEATMAP_BLOCKER)
    stage.done("BLOCKED", blocker=HEATMAP_BLOCKER)
else:
    HEATMAP_DEVICE = geometry_metrics.require_cuda()
    CANDIDATE_SURFACE = geometry_metrics.gather_surface(CANDIDATE)
    REFERENCE_SURFACE = geometry_metrics.gather_surface(MODEL_A_STAGE, exclude_prefixes=tuple(EXCLUDE_SOURCE_PATHS))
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
# #### The Error Painted On The Asset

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
    figures.publish(fig, RUN.dir("figures") / "geometry_error_heatmap.png", subject="per-sample nearest-surface distance painted on the candidate against the delivered export and on every level-of-detail overlay against the candidate", sidecar={"run_id": RUN.run_id, "records": HEATMAP_TABLE.to_dict(orient="records"), "samples": GEOMETRY_HEATMAP_SAMPLES, "ceiling_m": GEOMETRY_HEATMAP_CEILING_M, "max_distance_m": GEOMETRY_MAX_DISTANCE_M, "device": HEATMAP_DEVICE.alias, "seed": run.PROJECT_SEED}, dpi=FIGURE_DPI)
    stage.done("MEASURED", panels=len(HEATMAP_ROWS), ceiling_m=GEOMETRY_HEATMAP_CEILING_M)

# %% [markdown]
# ## 7. Gate Dry Run
#
# ### 7.1 The Eight Dimensions
#
# Week 6 publishes only on a green report across all eight acceptance dimensions. Running that same script here, a week early and against the candidate and this week's release render set, is what turns week 6 from a hope into a checklist: whatever fails now is a named item with an owner rather than a surprise on release day.

# %%
# assemble the package manifest the gate reads, then dry-run the acceptance script
TEL.set_phase("gate_dry_run")
stage = report.start("DRY RUN", dimensions=len(acceptance_report.DIMENSIONS), min_renders=ACCEPTANCE_MIN_RENDERS, render_pool=str(RENDER_POOL))
RENDER_POOL.mkdir(parents=True, exist_ok=True)
POOL_SIDECARS = sorted(RENDER_POOL.rglob("*.sidecar.json"))
stage.step(phase="renders", sidecars=len(POOL_SIDECARS), pool=str(RENDER_POOL))

PACKAGE_ROOT = RUN.dir("interface")
for source in (CANDIDATE, FRAMES_PATH, LABELS_V1, PUBLISHED_PRESETS):
    shutil.copy2(source, PACKAGE_ROOT / source.name)
CANDIDATE_PROVENANCE = yaml.safe_load(RELEASE_PROVENANCE.read_text(encoding="utf-8"))
CANDIDATE_ROW = acceptance.provenance_row("package", CANDIDATE_PROVENANCE, produced_by_run=RUN.run_id, created_at_utc=run.utc_stamp())
manifest_rows = [{"path": p.name, "role": "package", "bytes": p.stat().st_size, "sha256": run.sha256_file(p), **CANDIDATE_ROW} for p in sorted(PACKAGE_ROOT.glob("*")) if p.is_file() and p.name != "package_manifest.csv"]
PACKAGE_MANIFEST = RUN.write_text(PACKAGE_ROOT / "package_manifest.csv", pd.DataFrame(manifest_rows).to_csv(index=False), role="manifest")
stage.step(phase="manifest", entries=len(manifest_rows), manifest=PACKAGE_MANIFEST.name, provenance_columns=len(contract_rules.MANIFEST_PROVENANCE_COLUMNS), license_review=CANDIDATE_PROVENANCE["license_review_status"])

DRY_RUN_REPORT = RUN.dir("reports") / "acceptance_dry_run.json"
dry_code = acceptance_report.main([
    "--stage", str(CANDIDATE), "--contract", str(CONTRACT_V1), "--renders", str(RENDER_POOL),
    "--manifest", str(PACKAGE_MANIFEST), "--package-root", str(PACKAGE_ROOT), "--frames-doc", str(PACKAGE_ROOT / FRAMES_PATH.name),
    "--min-renders", str(ACCEPTANCE_MIN_RENDERS), "--min-bound-fraction", str(ACCEPTANCE_MIN_BOUND_FRACTION),
    "--out", str(DRY_RUN_REPORT), "--allow-fail",
])
DRY_RUN = json.loads(DRY_RUN_REPORT.read_text(encoding="utf-8"))
RUN.register(DRY_RUN_REPORT, role="report")
DIMENSIONS = pd.DataFrame(DRY_RUN["dimensions"])
display(DIMENSIONS[["dimension", "passed", "measured"]])
DRY_RUN_GREEN = bool(DRY_RUN["green"])
stage.done("MEASURED", dimensions=DRY_RUN["dimensions_total"], passing=DRY_RUN["dimensions_passing"], green=DRY_RUN_GREEN, exit_code=dry_code)

# %% [markdown]
# ### 7.2 Open Items With Owners And Dates
#
# Every dimension or bar that did not pass becomes one row with an owner from the plan's responsibility table and the M2 date. An item without an owner is a wish, so the table is generated from the failures rather than written by hand, and it is empty when nothing failed.

# %%
# turn every failed dimension or bar into a dated, owned open item
stage = report.start("OPEN ITEMS", due=OPEN_ITEM_DUE, failures=int((~DIMENSIONS["passed"]).sum()))
AREA_OWNERS = yaml.safe_load(OWNERS.read_text(encoding="utf-8"))["areas"]
open_rows = [
    {"item": f"OI-{index:02d}", "area": row["dimension"], "owner": AREA_OWNERS.get(row["dimension"], {}).get("owner", "unassigned"), "due": OPEN_ITEM_DUE, "measured": row["measured"], "first_detail": (row["detail"][0] if row["detail"] else "")}
    for index, (_, row) in enumerate(DIMENSIONS[~DIMENSIONS["passed"]].iterrows(), start=1)
]
BARS = (
    ("hierarchy", HIERARCHY_AT_BAR and VALIDATOR_AT_BAR and SELF_CONTAINED, f"hierarchy={HIERARCHY_AT_BAR} validator={VALIDATOR_AT_BAR} self_contained={SELF_CONTAINED}"),
    ("lighting", EXPOSURE_AT_BAR and REPRODUCIBLE, f"presets at bar={int(EXPOSURE['at_bar'].sum()) if len(EXPOSURE) else 0}/{len(PRESET_SCENES)} reproducible={REPRODUCIBLE}"),
    ("scale", SCALE_AT_BAR, f"references within tolerance={int(SCALE['within_tolerance'].sum())}/{len(SCALE)} deviations_explained={int(SCALE['deviation_explained'].sum())}"),
    ("working_lod", DECISION_STATE == "decided" and LOD_PRESERVED, f"{DECISION_REASON}; release overlays protected structures preserved={LOD_PRESERVED}"),
    ("physics", PHYSICS_AT_BAR, f"coverage={PHYSICS['collider_coverage']:.3f} classes_at_bar={PHYSICS_CLASSES_AT_BAR}/{PHYSICS['classes']} mass_kg={MASS_DISTRIBUTED_KG:,.1f}/{PHYSICS['total_mass_kg']:,.1f}"),
)
for area, at_bar, measured in BARS:
    if not at_bar:
        open_rows.append({"item": f"OI-{len(open_rows) + 1:02d}", "area": area, "owner": AREA_OWNERS.get(area, {}).get("owner", "unassigned"), "due": OPEN_ITEM_DUE, "measured": measured, "first_detail": ""})
    stage.step(area=area, at_bar=at_bar, opened=not at_bar)
OPEN_ITEMS = pd.DataFrame(open_rows) if open_rows else pd.DataFrame(columns=["item", "area", "owner", "due", "measured", "first_detail"])
display(OPEN_ITEMS if len(OPEN_ITEMS) else pd.DataFrame([{"open_items": 0, "note": "every dimension and every bar passed on the dry run"}]))
OPEN_ITEMS_PATH = RUN.write_text(RUN.dir("docs") / "v1_1_open_items.csv", OPEN_ITEMS.to_csv(index=False), role="table")
ALL_OWNED = bool(len(OPEN_ITEMS) == 0 or (OPEN_ITEMS["owner"] != "unassigned").all())
stage.done("MEASURED", open_items=len(OPEN_ITEMS), all_owned=ALL_OWNED, due=OPEN_ITEM_DUE, table=OPEN_ITEMS_PATH.name)

# %% [markdown]
# #### The Dry Run At A Glance

# %%
# chart the eight dimensions and the bars this week closes
stage = report.start("DRY RUN FIGURE", dimensions=len(DIMENSIONS))
rows = [*[{"name": r["dimension"], "passed": bool(r["passed"]), "measured": r["measured"]} for _, r in DIMENSIONS.iterrows()], *[{"name": f"bar: {area}", "passed": bool(at_bar), "measured": measured} for area, at_bar, measured in BARS]]
frame = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(11, max(3.2, 0.5 * len(frame))))
ax.barh(frame["name"], [1] * len(frame), color=[figures.ACCENT if p else "#ff6b6b" for p in frame["passed"]])
for position, row in enumerate(rows):
    ax.text(0.02, position, f"{'PASS' if row['passed'] else 'FAIL'}  {row['measured'][:78]}", va="center", fontsize=8, color="#121212" if row["passed"] else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"v1.1 gate dry run, {DRY_RUN['dimensions_passing']}/{DRY_RUN['dimensions_total']} dimensions and {int(frame['passed'].sum())}/{len(frame)} rows green")
figures.publish(
    fig,
    RUN.dir("figures") / "gate_dry_run.png",
    subject="each acceptance dimension and each week 5 bar with the measurement that decided it, one week before the release gate runs for real",
    sidecar={"run_id": RUN.run_id, "dimensions": DRY_RUN["dimensions"], "bars": rows[len(DIMENSIONS):], "open_items": OPEN_ITEMS.to_dict(orient="records")},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", green_rows=int(frame["passed"].sum()), rows=len(frame), open_items=len(OPEN_ITEMS))

# %% [markdown]
# ## 8. Acceptance & Close-Out
#
# ### 8.1 Week 5 Acceptance Criteria

# %%
# score every week 5 criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", week=WEEK, criteria=7)
ACCEPT.record("W5-01", "The G1-02 bar is green through the acceptance checks: segments posable, layers separate, every active mesh labelled and bound, a zero-error load, the export's geometry defects repaired to zero, and every remaining validator finding explained by the mesh-specific allowlist", passed=HIERARCHY_AT_BAR and REPAIR_CLEAN and VALIDATOR_AT_BAR and SELF_CONTAINED, measured=f"segments_posable={SEGMENTS_POSABLE}/{PRIMARY_MIRROR_SEGMENTS} contract={VERDICT['checks'] - VERDICT['failures']}/{VERDICT['checks']} bound={COMPOSE['verification']['bound_fraction']:.3f} repair_clean={REPAIR_CLEAN} validator_unexplained={SCORE['unexplained']} self_contained={SELF_CONTAINED}", evidence=str(HIERARCHY_REPORT))
ACCEPT.record("W5-02", "The G1-04 bar is green on histogram evidence under a calibrated exposure carried on the variant and in the sidecar, and the render reproduces from its sidecar alone", passed=(EXPOSURE_AT_BAR and REPRODUCIBLE) if RENDERED else None, measured=(f"presets_at_bar={int(EXPOSURE['at_bar'].sum())}/{len(PRESET_SCENES)} calibrated_variants={len(CALIBRATION)} reproducible={REPRODUCIBLE}" if RENDERED else f"unmeasured: {LIGHTING_BLOCKER or ','.join(RENDER_FAILURES) or 'no preset rendered'}"), evidence=str(EXPOSURE_PATH) if RENDERED else "none")
ACCEPT.record("W5-03", "DP-G1-A is decided against the measured noise floor and logged with the curve and gate it cites, and the release overlays keep every protected structure present and untouched", passed=(True if DECISION_STATE == "decided" else None) if LOD_PRESERVED else False, measured=f"state={DECISION_STATE} working_lod={WORKING_LOD or 'none'} rung_spp={VERDICT_LOD.get('rung_spp')} protected_preserved={LOD_PRESERVED} reason={DECISION_REASON}", evidence=str(DECISION_PATH))
ACCEPT.record("W5-04", "The physics overlay on the release candidate covers every active mesh with measured collider fidelity per class, and the cited mass budget distributes onto the meshes with group inertia integrated from the hulls", passed=PHYSICS_AT_BAR, measured=f"colliders={PHYSICS['colliders']:,} coverage={PHYSICS['collider_coverage']:.3f} classes_at_bar={PHYSICS_CLASSES_AT_BAR}/{PHYSICS['classes']} groups={len(PHYSICS['mass_by_group'])} mass_kg={MASS_DISTRIBUTED_KG:,.1f}/{PHYSICS['total_mass_kg']:,.1f} massless={PHYSICS['massless_meshes']} device={PHYSICS['physics_device']}", evidence=str(PHYSICS_REPORT))
ACCEPT.record("W5-05", "The v1.1 candidate passes the eight-dimension dry run on this week's release render set and every open item carries an owner and a date", passed=(CONTRACT_GREEN and DRY_RUN_GREEN and ALL_OWNED) if RENDERED else None, measured=(f"structural_green={CONTRACT_GREEN} dry_run={DRY_RUN['dimensions_passing']}/{DRY_RUN['dimensions_total']} renders={len(POOL_SIDECARS)} open_items={len(OPEN_ITEMS)} all_owned={ALL_OWNED}" if RENDERED else f"render dimension unmeasured: {LIGHTING_BLOCKER or 'no preset rendered'}; dry_run={DRY_RUN['dimensions_passing']}/{DRY_RUN['dimensions_total']}"), evidence=str(DRY_RUN_REPORT))
ACCEPT.record("W5-06", "The rebuildStage variant set is authored and verified, every stage rendered through the canonical rig with each view under its own validation sun at its own calibrated exposure held fixed across stages, and the stage deltas measured against the sampler noise floor", passed=(REBUILD_PASSED and FILMSTRIP_COMPLETE and np.isfinite(NOISE_FLOOR_DELTA)) if not FILMSTRIP_BLOCKER else None, measured=(f"stages={len(STAGE_ROOTS)} variant_checks={sum(1 for c in REBUILD['variant_checks'] if c['matches'])}/{len(REBUILD['variant_checks'])} rendered={len(FILMSTRIP_RENDERS)}/{len(STAGE_ROOTS)} transitions={len(DELTAS.groupby('transition')) if len(DELTAS) else 0} noise_floor={NOISE_FLOOR_DELTA:.6f}" if np.isfinite(NOISE_FLOOR_DELTA) else f"unmeasured: {FILMSTRIP_BLOCKER or ','.join(FILMSTRIP_FAILURES) or 'variant set or renders incomplete'}"), evidence=str(REBUILD_REPORT_PATH))
ACCEPT.record("W5-07", "Every published reference dimension gates with a declared measurement type, coordinate frame and deployment state, the candidate is within tolerance of each expectation, and the measurement endpoints are drawn on the asset", passed=SCALE_AT_BAR, measured=f"within_tolerance={int(SCALE['within_tolerance'].sum())}/{len(SCALE)} deviations_explained={int(SCALE['deviation_explained'].sum())} best_fit_scale={BEST_FIT_SCALE:.4f} segments_drawn={SEGMENT_COUNT}", evidence=str(SCALE_PATH))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 8.2 Acceptance Figure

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
ax.set_title(f"{WEEK} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every week 5 acceptance criterion", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 8.3 Publish, Manifest & Compute

# %%
# install this week's artifacts, write the manifest and close the compute record
stage = report.start("PUBLISH", destination=INTERFACE_DIR)
published_rows = []
for source in (CANDIDATE, FRAMES_PATH, DECISION_PATH, ALLOWLIST_PATH, EXPOSURE_V1_PATH):
    destination = renderstage.publish_layer(source, INTERFACE_DIR / source.name)
    published_rows.append({"artifact": source.name, "bytes": destination.stat().st_size, "identical": True})
    stage.step(artifact=source.name)
for already in (PUBLISHED_REPAIR, PUBLISHED_COMPOSE, PUBLISHED_PHYSICS, PUBLISHED_PRESETS, *REBUILD_PUBLISHED):
    published_rows.append({"artifact": already.name, "bytes": already.stat().st_size, "identical": True})
display(pd.DataFrame(published_rows))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", published=len(published_rows), artifacts=len(MANIFEST_ROWS), manifest=MANIFEST_OUT.name)

# %% [markdown]
# #### Compute Across The Week

# %%
# stop sampling and plot what the week consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="nothing to show: the notebook completed inside one sampling interval", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {WEEK}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mem_mib": float(COMPUTE["gpu_mem_mib"].max()), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()))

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
# ### 8.4 Run Summary & Feeds Into Week 6

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(), "run_mode": K.run_mode, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts,
    "segments_posable": SEGMENTS_POSABLE, "hierarchy_at_bar": HIERARCHY_AT_BAR, "self_contained": SELF_CONTAINED, "active_meshes": ACTIVE_MESHES, "compose_bound_fraction": COMPOSE["verification"]["bound_fraction"],
    "repair_clean": REPAIR_CLEAN, "repair_faces_removed": REPAIR["before"]["faces_removed"], "repair_points_welded": REPAIR["before"]["points_welded"], "repair_seams_kept": REPAIR["before"]["seams_kept"], "repair_inherent_manifold": REPAIR["manifold_inherent_vertices"],
    "validator_issues": VALIDATOR["total"], "validator_errors": VALIDATOR["errors"], "validator_allowed": SCORE["allowed"], "validator_unexplained": SCORE["unexplained"], "validator_unexplained_rules": sorted(UNEXPLAINED["rule"].unique().tolist()) if len(UNEXPLAINED) else [],
    "physics_colliders": PHYSICS["colliders"], "physics_coverage": PHYSICS["collider_coverage"], "physics_mass_groups": len(PHYSICS["mass_by_group"]), "physics_mass_distributed_kg": round(MASS_DISTRIBUTED_KG, 1), "physics_massless_meshes": PHYSICS["massless_meshes"],
    "scale_best_fit": BEST_FIT_SCALE, "scale_at_bar": SCALE_AT_BAR, "scale_within_tolerance": int(SCALE["within_tolerance"].sum()), "scale_deviations_explained": int(SCALE["deviation_explained"].sum()),
    "presets_rendered": len(RENDERED), "presets_expected": len(PRESET_SCENES), "release_renders": len(POOL_SIDECARS), "exposure_at_bar": EXPOSURE_AT_BAR, "calibrated_exposures": {k: v["exposure_time_s"] for k, v in CALIBRATION.items()}, "reproducible": REPRODUCIBLE, "lighting_blocker": LIGHTING_BLOCKER or "none",
    "rebuild_stages": len(STAGE_ROOTS), "rebuild_verified": REBUILD_PASSED, "filmstrip_rendered": len(FILMSTRIP_RENDERS), "filmstrip_exposure_s_by_view": FILMSTRIP_EXPOSURE_BY_VIEW or None, "filmstrip_noise_floor": NOISE_FLOOR_DELTA if np.isfinite(NOISE_FLOOR_DELTA) else None, "filmstrip_blocker": FILMSTRIP_BLOCKER or "none",
    "dp_g1_a_state": DECISION_STATE, "working_lod": WORKING_LOD, "dry_run_passing": DRY_RUN["dimensions_passing"], "dry_run_green": DRY_RUN_GREEN,
    "open_items": len(OPEN_ITEMS), "mlflow": TRACKER.state(), "artifacts": len(RUN.artifacts), "elapsed_s": round(ELAPSED_S, 1),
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
# ### 8.5 What Week 6 Picks Up
#
# The candidate is composed from published layers, scored on eight dimensions against this week's release render set, and carries a dated open item for anything that did not pass. Week 6 closes the material library, re-runs the composition so the last material binds, packages the candidate with these renders and the textures to the shared asset tree, and runs the same gate against the package rather than the run, which is the difference between a scene that validates where it was built and one that validates where a consumer will find it. The assembly animation consumes the published rebuild_stages_v1 package directly, selecting each rebuildStage variant by name and interpolating between the filmstrip frames this week rendered.
#
# The two cross-team criteria in week 6 are exercised by this team on the published package: the labelled sample against the Benchmark schema and a scripted episode adapted from the Autonomous controller, plus the glare consistency measurement, each recorded with the executing user and reviewers present, with slots for the other teams' own runs.
