# %% [markdown]
# # Release Gate V1: Package, Verify & Publish
#
# Final stage of the target build chain, owned by the reuse_reproduction study and adapted from the frozen weeks 1, 5 and 6 notebooks under `archive/m2_weeks_01_06/`.
#
# Assemble the release candidate from the layers every prior stage published, repair the export's topology on the composed result, verify the candidate against the frozen v1 scene contract and the mesh-specific validator allowlist, and gate the measured extents against every published reference dimension. Package the candidate with the textures, the validation renders and the documents, run the eight-dimension acceptance gate against the package rather than the run, and promote to the publish root only on a green report, writing the stable pointer beside the versioned package. The default publish root is attempt-local; promotion to the shared asset tree is a separate administrator step and the published v1.1 release is never written by this stage.
#
# Exercise downstream consumability on the packaged candidate: a labelled sample rendered along a scripted approach and validated against the Benchmark team's published schema, one scripted inspection episode adapted from the Autonomous team's frozen controller, and a glare consistency measurement from the real masks of the release renders. An assembly animation then renders the observatory assembling component by component from the published rebuild stages to the final lit release, encoded with ffmpeg and published with a sidecar. The acceptance cells at the end report the actual outcome of each step.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Release Candidate & Topology](#3-release-candidate--topology)
# - [4. Contract & Validator Verification](#4-contract--validator-verification)
# - [5. Scale & Frames](#5-scale--frames)
# - [6. Packaging & Manifest](#6-packaging--manifest)
# - [7. Eight-Dimension Gate](#7-eight-dimension-gate)
# - [8. Publication](#8-publication)
# - [9. Downstream Consumability](#9-downstream-consumability)
# - [10. Glare Consistency](#10-glare-consistency)
# - [11. Assembly Animation](#11-assembly-animation)
# - [12. Acceptance & Close-Out](#12-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# stdlib and third-party imports, one role each; dtlib is the stage harness and programs the container-side tools
import getpass  # invoking account for records and cache paths
import json  # upstream records and report payloads
import os  # environment knobs and the attempt binding
import platform  # environment identity in the run record
import shutil  # package tree assembly and tool discovery
import subprocess  # ffmpeg encode and probe of the assembly animation
import sys  # interpreter identity in the run record
import time  # wall-clock for the whole notebook
from pathlib import Path  # every artifact location is a Path

import matplotlib.pyplot as plt  # figures
import numpy as np  # geometry arrays and finite checks
import pandas as pd  # tables and displays
import yaml  # layered configs, contract and allowlist
from IPython.display import display  # dataframe display
from pxr import Usd, UsdGeom, UsdLux  # stage inspection, pointer authoring, sun intensity

import dtlib  # package root discovery for the checkout identity
from dtlib import (
    acceptance,
    allocation,
    appearance_audit,
    benchmark_sample,
    cache,
    composition,
    config,
    container,
    dimensions,
    figures,
    geometry_metrics,
    glare,
    lookdev,
    mlflow_run,
    montage,
    package_manifest,
    perf,
    publication,
    render_category,
    renders,
    renderstage,
    report,
    run,
    scene,
    telemetry,
    thinfilm,
)
from programs import (
    acceptance_report,
    appearance_fixes,
    assembly_steps,
    asset_validate,
    contract_rules,
    golden_gate,
    named_checks,
    rebuild_stages,
    scene_compose,
    scripted_episode,
    topology_repair,
)

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "release_gate_v1"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
PROGRAMS = TEAM_ROOT / "src" / "programs"
TARGET = os.environ.get("DT_TARGET", "jwst")
GRANTED = allocation.detect()

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Attempt Binding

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
# ## 2. Parameters
#
# Every tunable resolves through the layered config, common then target then experiment, each overridable with its `DT_<NAME>` environment variable, and the registry freezes so no knob can appear later. Test mode runs the same code paths on reduced counts through the named `*_TEST` knobs and publishes into its own interface tree.

# %%
# resolve every parameter from the layered config, then freeze the registry
# the appearance audit's own layer rides along so the gate applies the audit's limits from one file
# the per-target gate layer, read last, pins the golden set this target's candidates are judged against
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / "appearance_audit_v1.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml", TEAM_ROOT / "config" / "targets" / TARGET / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path), note="test mode publishes its own tree so a pre-check never poses as full evidence")
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{getpass.getuser()}/digital_twin/cache"), config.as_path, note="identity-keyed cache shared across attempts; a hit is validated file by file")
DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
REFERENCE_STAGE = K("REFERENCE_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path, note="the delivered source stage the candidate composes over; its raw-tree path is the one absolute reference the package keeps")
ASSETS_ROOT = K("ASSETS_ROOT", WORKSPACE / "publish", config.as_path, note="attempt-local by default; promotion to /data/shared/assets happens only when an administrator overrides DT_ASSETS_ROOT, and the published v1.1 release is never overwritten")
RELEASE_NAME = K("RELEASE_NAME", "jwst_inspect_scene_v1_2")
RELEASE_POINTER_NAME = K("RELEASE_POINTER_NAME", "jwst_inspect_scene_v1.usd")
SCENE_CONTRACT = K("SCENE_CONTRACT", "interface/v1/scene_contract_v1.yaml", PKG_PATH, note="the frozen v1 contract this stage consumes and verifies against; it is never re-drafted here")
SUBTREE_SPEC = K("SUBTREE_SPEC", f"config/targets/{TARGET}/subtree_spec.yaml", PKG_PATH)
SUBTREE_OVERLAY_FILE = K("SUBTREE_OVERLAY_FILE", "component_subtrees.usdc", note="the geometry stage's component overlay, in crate format because the flight-geometry parts write per-vertex arrays for hundreds of thousands of points")
REFERENCE_DIMENSIONS = K("REFERENCE_DIMENSIONS", f"config/targets/{TARGET}/reference_dimensions.yaml", PKG_PATH)
LIGHTING_PRESETS = K("LIGHTING_PRESETS", f"config/targets/{TARGET}/lighting_presets.yaml", PKG_PATH)
OWNERS = K("OWNERS", f"config/targets/{TARGET}/owners.yaml", PKG_PATH)
VALIDATOR_ALLOWLIST = K("VALIDATOR_ALLOWLIST", f"config/targets/{TARGET}/validator_allowlist.yaml", PKG_PATH)
RELEASE_PROVENANCE = K("RELEASE_PROVENANCE", f"config/targets/{TARGET}/release_provenance.yaml", PKG_PATH, note="the source, licence and intended use the manifest records per file, so the package carries provenance and not only checksums")
CUSTODY_ASSETS_ROOT = K("CUSTODY_ASSETS_ROOT", "/data/shared/assets", config.as_path, note="the custody tree an approved staged version lands in; the named checks judge a contract naming the staged release's destination through the staged copy")
NAMED_CHECK_FRAME_GRAPH = K("NAMED_CHECK_FRAME_GRAPH", "/data/shared/assets/digital_twin/frame_reference/versions/v1/interface/frame_graph.json", config.as_path, note="the published G1-22 frame graph the mission-frames check reads, by its pinned version path")
NAMED_CHECK_ANOMALY_SCENES_TEXT = K("NAMED_CHECK_ANOMALY_SCENES", f"/data/shared/assets/digital_twin/{TARGET}_anomaly_scenes/versions/v1", note="the target's published anomaly set the fault-truth check reads, by its pinned version path; a target without one has its fault truth reported and not judged")
NAMED_CHECK_ANOMALY_SCENES = Path(NAMED_CHECK_ANOMALY_SCENES_TEXT) if NAMED_CHECK_ANOMALY_SCENES_TEXT else None
BENCHMARK_SCHEMA = K("BENCHMARK_SCHEMA", "/data/groups/benchmark/jwst_inspect/benchmark/interface/synthetic_schema_v0.json", config.as_path, note="the Benchmark team's published schema the labelled sample is validated against")

PRIMARY_MIRROR_SEGMENTS = K("PRIMARY_MIRROR_SEGMENTS", 18, int, units="prims")
SUNSHIELD_LAYERS = K("SUNSHIELD_LAYERS", 5, int, units="prims")
BUS_SEMANTIC_CLASS = K("BUS_SEMANTIC_CLASS", "spacecraft_bus")
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction")
REPAIR_DEFECT_REGIONS = K("REPAIR_DEFECT_REGIONS", 3, int, units="regions")
VALIDATOR_MAX_ERRORS = K("VALIDATOR_MAX_ERRORS", 0, int, units="issues")
VALIDATOR_ISSUE_SAMPLE = K("VALIDATOR_ISSUE_SAMPLE", 25, int, units="messages")
SCALE_TOLERANCE_FRACTION = K("SCALE_TOLERANCE_FRACTION", 0.05, float, units="fraction")
SCALE_OVERLAY_POINTS = K("SCALE_OVERLAY_POINTS", 20000, int, test=K("SCALE_OVERLAY_POINTS_TEST", 4000, int), units="points")

ACCEPTANCE_MIN_RENDERS = K("ACCEPTANCE_MIN_RENDERS", 12, int, test=K("ACCEPTANCE_MIN_RENDERS_TEST", 3, int), units="renders")
ACCEPTANCE_MIN_BOUND_FRACTION = K("ACCEPTANCE_MIN_BOUND_FRACTION", 0.95, float, units="fraction")
MANIFEST_CONVERGENCE_MAX_PASSES = K("MANIFEST_CONVERGENCE_MAX_PASSES", 4, int, units="passes")
PUBLISH_ON_GREEN_ONLY = K("PUBLISH_ON_GREEN_ONLY", True, config.as_bool)
LOOKDEV_APPROVED_RUN = K("LOOKDEV_APPROVED_RUN", "", note="the lookdev_review_v1 run whose contact sheets the owner approved; the gate stands only on that run's review of this candidate (D-apmc5-169)")
PUBLISH_ENABLED = K("PUBLISH_ENABLED", True, config.as_bool, test=K("PUBLISH_ENABLED_TEST", False, config.as_bool))
RELEASE_GROUP = K("RELEASE_GROUP", "digital_twin", note="the custody group the staged version is requested under")
RELEASE_DELIVERABLE = K("RELEASE_DELIVERABLE", publication.split_release(RELEASE_NAME)[0], note="derived from the release name unless set")
RELEASE_VERSION = K("RELEASE_VERSION", publication.split_release(RELEASE_NAME)[1], note="derived from the release name unless set")
PUBLICATION_RECORDS_ROOT = K("PUBLICATION_RECORDS_ROOT", "/data/groups/digital_twin/records/runs", config.as_path, note="where tools/seal_attempts.py seals this attempt; the staged copy's provenance paths cite that sealed record")
PUBLISHED_PACKAGE_ROOT = K("PUBLISHED_PACKAGE_ROOT", "/data/groups/digital_twin", config.as_path, note="the published group root that tools/seal_attempts.py writes in place of a clone path; an upstream run seeded from a sealed record names package files there, and staging rewrites them to the commit like a clone path, keeping the sealed records")
PUBLICATION_REPOSITORY = K("PUBLICATION_REPOSITORY", "jwst-inspect/jwst_inspect")
PUBLICATION_CONTAINER = K("PUBLICATION_CONTAINER", str(container.DEFAULT_IMAGE), note="the pinned image the render and physics steps ran in, named in the reproduction record")
PUBLICATION_TEXT_MAX_BYTES = K("PUBLICATION_TEXT_MAX_BYTES", 64 << 20, int, units="bytes", note="matches the custody scan's text ceiling so every file it reads is rewritten here")
PUBLICATION_SCAN = K("PUBLICATION_SCAN", True, config.as_bool, note="run jwst-asset-publish scan on the staged version and refuse a defect")

DOWNSTREAM_RECORDS = K("DOWNSTREAM_RECORDS", INTERFACE_DIR / "downstream_smoke_records.json", config.as_path, test=K("DOWNSTREAM_RECORDS_TEST", INTERFACE_DIR / "downstream_smoke_records.json", config.as_path))
GLARE_REVIEW_RECORD = K("GLARE_REVIEW_RECORD", INTERFACE_DIR / "glare_review_record.json", config.as_path, test=K("GLARE_REVIEW_RECORD_TEST", INTERFACE_DIR / "glare_review_record.json", config.as_path))
CONSUMABILITY_SAMPLE_FRAMES = K("CONSUMABILITY_SAMPLE_FRAMES", 10, int, test=K("CONSUMABILITY_SAMPLE_FRAMES_TEST", 3, int), units="frames")
SAMPLE_FRAME_DT_S = K("SAMPLE_FRAME_DT_S", 2.0, float, units="s")
SAMPLE_TASK_LABEL = K("SAMPLE_TASK_LABEL", "mirror_inspection", valid="approach_hold|sunshield_survey|mirror_inspection|anomaly_detection")
SAMPLE_PRESET = K("SAMPLE_PRESET", "mirror_specular")
SAMPLE_RENDER_CATEGORY = K("SAMPLE_RENDER_CATEGORY", "mission_physics", valid="mission_physics|controlled_variation|presentation")
ASSEMBLY_RENDER_CATEGORY = K("ASSEMBLY_RENDER_CATEGORY", "presentation", valid="mission_physics|controlled_variation|presentation")
SAMPLE_WIDTH = K("SAMPLE_WIDTH", 1920, int, test=K("SAMPLE_WIDTH_TEST", 640, int), units="px")
SAMPLE_HEIGHT = K("SAMPLE_HEIGHT", 1080, int, test=K("SAMPLE_HEIGHT_TEST", 360, int), units="px")
SAMPLE_TOTAL_SPP = K("SAMPLE_TOTAL_SPP", 128, int, test=K("SAMPLE_TOTAL_SPP_TEST", 16, int), units="samples")
SAMPLE_TIMEOUT_S = K("SAMPLE_TIMEOUT_S", 7200.0, float, units="s")
SAMPLE_REQUIRED_MIB = K("SAMPLE_REQUIRED_MIB", 11602, int, units="MiB")
SAMPLE_START_RADIUS_FRACTION = K("SAMPLE_START_RADIUS_FRACTION", 0.9, float, units="fraction of the corridor radius")
SAMPLE_ELEVATION_DEG = K("SAMPLE_ELEVATION_DEG", 15.0, float, units="deg")
SAMPLE_AZIMUTH_START_DEG = K("SAMPLE_AZIMUTH_START_DEG", 20.0, float, units="deg")
SAMPLE_AZIMUTH_SWEEP_DEG = K("SAMPLE_AZIMUTH_SWEEP_DEG", 120.0, float, units="deg")
SAMPLE_SPECULAR_SCALE = K("SAMPLE_SPECULAR_SCALE", 1.0, float)
SEGMENT_SEMANTIC_CLASS = K("SEGMENT_SEMANTIC_CLASS", "primary_mirror_segment", note="the taxonomy class the mirror family binds to; selects the library row whose roughness the sample metadata carries")
EPISODE_STEPS = K("EPISODE_STEPS", 2400, int, test=K("EPISODE_STEPS_TEST", 200, int), units="steps")
EPISODE_SEED = K("EPISODE_SEED", 50, int)
EPISODE_ABORT_INJECT_STEP = K("EPISODE_ABORT_INJECT_STEP", 600, int, test=K("EPISODE_ABORT_INJECT_STEP_TEST", 50, int), units="step")
EPISODE_ABORT_FRACTION = K("EPISODE_ABORT_FRACTION", 0.9, float, units="fraction")
GLARE_REVIEWERS = K("GLARE_REVIEWERS", "", config.as_str_list)
GLARE_REVIEWERS_MIN = K("GLARE_REVIEWERS_MIN", 1, int, units="reviewers")
GLARE_RATIO_TOL_STOPS = K("GLARE_RATIO_TOL_STOPS", 1.0, float, units="stops")
# the target layer is the only source of the baseline record: an empty value means this target has none ratified yet
GLARE_BASELINE_RECORD_TEXT = K("GLARE_BASELINE_RECORD", "", note="the certified release's glare review record, declared by the target layer; the release gates against its per-render ratios")
GLARE_BASELINE_RECORD = Path(GLARE_BASELINE_RECORD_TEXT) if GLARE_BASELINE_RECORD_TEXT else None
GLARE_ESTIMATOR = K("GLARE_ESTIMATOR", "stratified_paired_log2", note="stratified_paired_log2 pairs each lit render with the same render of the certified record within its lighting preset (G1-11S); median_per_render_ratio is the estimator before G1-11S and stays reported beside it")
GLARE_UNLIT_QUANTA = K("GLARE_UNLIT_QUANTA", 1.0, float, units="quanta", note="a render is lit for a group when the group's mean linear luminance reaches this many eight-bit quanta in both renders")
GLARE_MIN_GROUP_PIXELS = K("GLARE_MIN_GROUP_PIXELS", 1, int, units="pixels")
GLARE_MIN_PAIRS_PER_STRATUM = K("GLARE_MIN_PAIRS_PER_STRATUM", 3, int, units="pairs")
GLARE_UNMEASURED_FRAME_EQUIVALENCE = K("GLARE_UNMEASURED_FRAME_EQUIVALENCE", True, config.as_bool, note="where the configured estimator finds no measurable stratum, the verdict rests on every shipped frame equalling the in-job certified baseline's frame within that baseline's own repeat, which carries its ratio under any grouping; false leaves the unmeasured ratio failing")
# the target layer declares the certified package the glare check renders beside the candidate; empty until a target has one
GLARE_BASELINE_PACKAGE_TEXT = K("GLARE_BASELINE_PACKAGE", "", note="the certified release package root rendered twice in this allocation at the candidate's views and exposure, so the glare check pairs scenes rather than a record")
GLARE_BASELINE_PACKAGE = Path(GLARE_BASELINE_PACKAGE_TEXT) if GLARE_BASELINE_PACKAGE_TEXT else None
GLARE_EXPECTED_CHANGE_TEXT = K("GLARE_EXPECTED_CHANGE", "", note="a declared appearance change against the certified baseline; a shift beyond tolerance passes only when the record names this release and that baseline, cites a decision, its classes lie in the ratio's groups, the ratio is measurable and the baseline's own repeat holds")
GLARE_EXPECTED_CHANGE = PKG_PATH(GLARE_EXPECTED_CHANGE_TEXT) if GLARE_EXPECTED_CHANGE_TEXT else None
LIGHTING_VARIANT_PRIM = K("LIGHTING_VARIANT_PRIM", "/World/Environment", note="the prim carrying the lighting preset variant set on every packaged root")
LIGHTING_VARIANT_SET = K("LIGHTING_VARIANT_SET", "lighting")
RELEASE_RENDER_WORKERS = K("RELEASE_RENDER_WORKERS", 1, int, units="workers", note="Kit owners rendering the package and baseline arms at once; one owner per grant is the operating point the G1-11S sizing record measured, and a larger value needs a matched throughput comparison")
RELEASE_RENDER_REQUIRED_MIB = K("RELEASE_RENDER_REQUIRED_MIB", 11602, int, units="MiB", note="one 1080p release capture owner, the validation stage's admission figure")
GOLDEN_SET_TEXT = K("RELEASE_GOLDEN_SET", "", note="GATE-10: the published golden set of the release this candidate supersedes, by its pinned versions/<version> path; empty blocks GATE-10 and publication")
REGRESSION_ANNOTATORS = K("RELEASE_REGRESSION_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation", note="GATE-10: the buffers of the regression capture, those the golden set carries; the label check reads both segmentations")
GOLDEN_ANNOTATION = K("RELEASE_GOLDEN_ANNOTATION", "", note="GATE-10: the expected change this candidate carries against its golden set, by its annotation id; empty means any detected change is a regression")
RELEASE_RENDER_TIMEOUT_S = K("RELEASE_RENDER_TIMEOUT_S", 7200.0, float, units="s", note="the container step's stall bound, matching the sample capture")
RELEASE_EXPOSURE_MODE = K("RELEASE_EXPOSURE_MODE", "fixed", note="fixed renders every arm at the exposure validation metered on the candidate; ladder meters each arm on its own scene at the preset's calibration view, for a package whose appearance layers change its brightness from the candidate's (the glare ratios are per render, so exposure cancels)")
GLARE_ESTIMATORS = ("stratified_paired_log2", "median_per_render_ratio")
if GLARE_ESTIMATOR not in GLARE_ESTIMATORS:
    raise ValueError(f"GLARE_ESTIMATOR={GLARE_ESTIMATOR!r} is not one of {GLARE_ESTIMATORS}")
GLARE_HIGHLIGHT_LEVEL = K("GLARE_HIGHLIGHT_LEVEL", 0.9, float, units="fraction")
RELEASE_EXTERNAL_ROOTS = tuple(K("RELEASE_EXTERNAL_ROOTS", "/data/shared/raw", config.as_str_list))
RELEASE_CARRIED_LAYERS = [Path(p) for p in K("RELEASE_CARRIED_LAYERS", "", config.as_str_list, note="published layers the release root sublayers last, at their pinned versions paths, so the package carries upstream metadata without copying it; empty for a target that carries none")]
RELEASE_NATIVE_MODULES = frozenset(K("RELEASE_NATIVE_MODULES", "OmniPBR.mdl,OmniPBR_ClearCoat.mdl,OmniSurface.mdl,pbr.mdl", config.as_str_list))
GLARE_NUMERATOR_CLASSES = K("GLARE_NUMERATOR_CLASSES", "primary_mirror_segment", config.as_str_list)
GLARE_DENOMINATOR_CLASSES = K("GLARE_DENOMINATOR_CLASSES", "thermal_blanket,spacecraft_bus", config.as_str_list)

ASSEMBLY_VARIANT_SET = K("ASSEMBLY_VARIANT_SET", "assemblyStep")
ASSEMBLY_BASE_STAGE = K("ASSEMBLY_BASE_STAGE", "hierarchy_rebuilt")
ASSEMBLY_TAIL_STAGES = K("ASSEMBLY_TAIL_STAGES", "materials_bound,textures_bound,semantics_bound,physics_bound,final", config.as_str_list)
ASSEMBLY_CLASS_ORDER = K("ASSEMBLY_CLASS_ORDER", "primary_mirror_segment,secondary_support_strut,secondary_mirror,sunshield_boom,sunshield_membrane,spacecraft_bus,solar_array_panel,antenna_dish", config.as_str_list)
ASSEMBLY_VIEW = K("ASSEMBLY_VIEW", "three_quarter_upper")
ASSEMBLY_WIDTH = K("ASSEMBLY_WIDTH", 1280, int, test=K("ASSEMBLY_WIDTH_TEST", 480, int), units="px")
ASSEMBLY_HEIGHT = K("ASSEMBLY_HEIGHT", 720, int, test=K("ASSEMBLY_HEIGHT_TEST", 270, int), units="px")
ASSEMBLY_TOTAL_SPP = K("ASSEMBLY_TOTAL_SPP", 64, int, test=K("ASSEMBLY_TOTAL_SPP_TEST", 16, int), units="samples")
ASSEMBLY_FRAME_S = K("ASSEMBLY_FRAME_S", 0.8, float, units="s")
ASSEMBLY_FPS = K("ASSEMBLY_FPS", 30, int, units="fps")
ASSEMBLY_CRF = K("ASSEMBLY_CRF", 18, int, units="crf")
ASSEMBLY_FIGURE_COLUMNS = K("ASSEMBLY_FIGURE_COLUMNS", 6, int, units="panels")
ASSEMBLY_TIMEOUT_S = K("ASSEMBLY_TIMEOUT_S", 7200.0, float, units="s")
ASSEMBLY_REQUIRED_MIB = K("ASSEMBLY_REQUIRED_MIB", 11602, int, units="MiB")
ASSEMBLY_INTERFACE_DIR = K("ASSEMBLY_INTERFACE_DIR", INTERFACE_DIR / "assembly_animation_v1", config.as_path)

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
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)
REQUIRE_SEMANTIC_CLASSES = K("REQUIRE_SEMANTIC_CLASSES", 2, int, units="classes")
BASELINE_REQUIRE_SEMANTIC_CLASSES = K("BASELINE_REQUIRE_SEMANTIC_CLASSES", 1, int, units="classes", note="the certified baseline renders through the candidate's cameras, where its own geometry can fill a frame with one class; its buffer must still carry labels, and the glare estimator skips a frame without both groups")
SAMPLE_REQUIRE_SEMANTIC_CLASSES = K("SAMPLE_REQUIRE_SEMANTIC_CLASSES", 1, int, units="classes", note="the downstream sample flies a scripted inspection path, where a close approach can fill a frame with one component; one labelled class still refuses an unlabelled frame, and the schema export validates every field of every frame")
MAX_UNLABELLED_FRACTION = K("MAX_UNLABELLED_FRACTION", 0.01, float, units="fraction")

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

APPEARANCE_GATE = K("APPEARANCE_GATE", False, config.as_bool, note="adds the appearance_integrity dimension; on for releases built under a schema-2 appearance specification")
APPEARANCE_SPEC = K("APPEARANCE_SPEC", f"config/targets/{TARGET}/appearance_spec.yaml", PKG_PATH)
APPEARANCE_OPTICAL_CLASSES = set(K("APPEARANCE_OPTICAL_CLASSES", "", config.as_str_list))
APPEARANCE_FACETING_CLASSES = set(K("APPEARANCE_FACETING_CLASSES", "", config.as_str_list))
APPEARANCE_COATED_FAMILIES = set(K("AUDIT_COATED_FAMILIES", "", config.as_str_list))
SHADING_NETWORK_JSON = K("SHADING_NETWORK_JSON", "", config.as_path)
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")
APPEARANCE_THRESHOLDS = appearance_audit.Thresholds(
    grayscale_spread_max=K("AUDIT_GRAYSCALE_SPREAD_MAX", 0.02, float, units="fraction"),
    below_surface_fraction_max=K("AUDIT_BELOW_SURFACE_MAX", 0.01, float, units="fraction"),
    uv_abs_max=K("AUDIT_UV_ABS_MAX", 100.0, float, units="texture units"),
    coincident_tolerance_m=K("AUDIT_COINCIDENT_TOLERANCE_M", 0.001, float, units="m"),
    footprint_iou_min=K("AUDIT_FOOTPRINT_IOU_MIN", 0.8, float, units="fraction"),
    tint_hue_low_deg=K("AUDIT_TINT_HUE_LOW_DEG", 250.0, float, units="deg"),
    tint_hue_high_deg=K("AUDIT_TINT_HUE_HIGH_DEG", 355.0, float, units="deg"),
    tint_saturation_min=K("AUDIT_TINT_SATURATION_MIN", 0.05, float, units="fraction"),
    faceted_fraction_max=K("AUDIT_FACETED_FRACTION_MAX", 0.1, float, units="fraction"),
    faceted_angle_deg=K("AUDIT_FACETED_ANGLE_DEG", 1.0, float, units="deg"),
    faceted_crease_deg=K("AUDIT_FACETED_CREASE_DEG", 30.0, float, units="deg"),
)
APPEARANCE_FIXES_CONFIG = K("APPEARANCE_FIXES", "", note="target appearance-fixes config; empty composes no fixes overlay")
DETAIL_UV_TILE_M = K("DETAIL_UV_TILE_M", 1.0, float, units="m")
APPEARANCE_FIXES_SETTINGS: dict = {}
if APPEARANCE_FIXES_CONFIG:
    APPEARANCE_FIXES_SETTINGS = appearance_fixes.resolve_settings(
        yaml.safe_load(PKG_PATH(APPEARANCE_FIXES_CONFIG).read_text(encoding="utf-8")), K, spec=APPEARANCE_SPEC,
        shading_network=SHADING_NETWORK_JSON if SHADING_NETWORK_JSON and SHADING_NETWORK_JSON.is_file() else None,
        thresholds=APPEARANCE_THRESHOLDS, optical_classes=APPEARANCE_OPTICAL_CLASSES, smooth_classes=APPEARANCE_FACETING_CLASSES,
        label_attribute=CONTRACT_LABEL_ATTRIBUTE, measured_root=MEASURED_ROOT, uv_tile_m=DETAIL_UV_TILE_M,
    )

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 2.1 Run Directory, Telemetry & Trackers

# %%
# open the run tree under the shared attempt root and start the evidence surfaces
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "package", "renders", "sample", "docs", "interface", "media"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)
EXECUTED_BY = getpass.getuser()
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, release=RELEASE_NAME, theme=THEME["accent"], allocation=GRANTED.source, budget_mib=GRANTED.budget_mib, cache=CACHE_ROOT, mlflow=TRACKER.reason, executed_by=EXECUTED_BY)

# %% [markdown]
# ### 2.2 Upstream Artifacts
#
# This stage consumes every prior stage of the chain through its newest green run under the shared attempt root, never through a shared interface path, so the provenance of every input is a completed, green upstream run. A missing upstream blocks the lanes that need it and is named on the acceptance sheet rather than crashing the notebook; the rebuild filmstrip package is the one optional input, because the assembly lane blocks on its own when it is absent.

# %%
# resolve every upstream artifact through the newest green run of its producing stage
stage = report.start("UPSTREAM", runs_root=RUNS_ROOT, modes=",".join(UPSTREAM_MODES), require_green=True)
UPSTREAM_SPEC = [
    ("environment_epoch", "calibrated_environment_v1", "interface/environment_epoch.usda", True),
    ("lighting_presets_layer", "calibrated_environment_v1", "interface/lighting_presets_v1.usda", True),
    ("segment_overlay", "geometry_rebuild_v1", "interface/primary_mirror_segments.usda", True),
    ("subtree_overlay", "geometry_rebuild_v1", f"interface/{SUBTREE_OVERLAY_FILE}", True),
    ("camera_rig_views", "geometry_rebuild_v1", "interface/camera_rig_v1.json", True),
    ("material_library_layer", "measured_materials_v1", "interface/material_library_v1.usda", True),
    ("measured_materials_layer", "measured_materials_v1", "interface/measured_materials_v1.usda", True),
    ("mli_and_truss_layer", "measured_materials_v1", "interface/mli_and_truss_v1.usda", True),
    ("bus_surface_layer", "measured_materials_v1", "interface/bus_surface_v1.usda", True),
    ("material_library_record", "measured_materials_v1", "interface/material_library_v1.json", True),
    ("textures_dir", "measured_materials_v1", "interface/textures", True),
    ("semantic_labels", "labels_and_zones_v1", "interface/semantic_labels_v1.json", True),
    ("zones_layer", "labels_and_zones_v1", "interface/semantics_and_zones.usda", True),
    ("physics_layer", "physics_overlay_v1", "interface/physics_v1.usda", True),
    ("render_pool", "validation_renders_v1", "renders/validation", True),
    ("lighting_exposure", "validation_renders_v1", "interface/lighting_exposure_v1.json", True),
    ("working_lod_decision", "validation_renders_v1", "interface/dp_g1_a_working_lod.json", True),
    ("rebuild_stages_dir", "validation_renders_v1", "interface/rebuild_stages_v1", False),
    ("reference_demuxed", "geometry_rebuild_v1", "interface/reference_demuxed.usdc", False),
    ("residual_labels", "labels_and_zones_v1", "interface/residual_labels.usda", False),
]
UPSTREAM: dict[str, Path | None] = {}
upstream_rows = []
MISSING_UPSTREAM: list[str] = []
for name, producer, relative, required in UPSTREAM_SPEC:
    try:
        found = run.Run.latest(RUNS_ROOT, producer, relative, modes=UPSTREAM_MODES, require_green=True)
    except FileNotFoundError as exc:
        found = None
        if required:
            MISSING_UPSTREAM.append(f"{producer}:{relative}")
        stage.note("absent", artifact=name, producer=producer, required=required, detail=str(exc))
    UPSTREAM[name] = found
    upstream_rows.append({"artifact": name, "producer": producer, "relative": relative, "required": required, "resolved": found is not None, "kib": (found.stat().st_size / 1024 if found is not None and found.is_file() else float("nan"))})
    stage.step(artifact=name, producer=producer, resolved=found is not None)
display(pd.DataFrame(upstream_rows))
CHAIN_BLOCKER = "" if not MISSING_UPSTREAM else f"upstream artifacts absent: {', '.join(MISSING_UPSTREAM)}"
if CHAIN_BLOCKER:
    report.blocked("UPSTREAM", "upstream_absent", missing=len(MISSING_UPSTREAM), detail=CHAIN_BLOCKER)
stage.done("MEASURED" if not CHAIN_BLOCKER else "BLOCKED", resolved=sum(1 for r in upstream_rows if r["resolved"]), of=len(UPSTREAM_SPEC), missing=len(MISSING_UPSTREAM))

# %% [markdown]
# ### 2.3 Publishing The Layer Stack Into The Interface
#
# Every layer and record the candidate composes is copied byte-verified into this attempt's interface tree, so the candidate is self-contained under one root a consumer can relocate, and the textures the library reads by relative path sit beside the library layer exactly as the release ships them.

# %%
# install the upstream layers, records and textures into the interface tree, byte-verified
stage = report.start("INTERFACE INSTALL", destination=INTERFACE_DIR, blocked=bool(CHAIN_BLOCKER))
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
TEXTURES_IF = INTERFACE_DIR / "textures"
TEXTURES_SHIPPED = 0
installed_rows = []
if CHAIN_BLOCKER:
    report.blocked("INTERFACE INSTALL", "upstream_absent", detail=CHAIN_BLOCKER)
else:
    file_keys = ("segment_overlay", "subtree_overlay", "zones_layer", "environment_epoch", "material_library_layer", "measured_materials_layer", "mli_and_truss_layer", "bus_surface_layer", "physics_layer", "lighting_presets_layer", "camera_rig_views", "material_library_record", "semantic_labels", "lighting_exposure", "working_lod_decision")
    # the residual overlay exists only for a target whose composition labelled unclaimed meshes, so it installs when its producer published one
    optional_keys = tuple(key for key in ("residual_labels",) if UPSTREAM[key] is not None)
    for key in (*file_keys, *optional_keys):
        source = UPSTREAM[key]
        published = renderstage.publish_layer(source, INTERFACE_DIR / source.name)
        installed_rows.append({"artifact": published.name, "kib": published.stat().st_size / 1024, "sha256": run.sha256_file(published)[:16]})
        stage.step(artifact=published.name, kib=round(published.stat().st_size / 1024, 1))
    shutil.copytree(UPSTREAM["textures_dir"], TEXTURES_IF, dirs_exist_ok=True)
    TEXTURES_SHIPPED = sum(1 for p in TEXTURES_IF.iterdir() if p.is_file())
    stage.step(phase="textures", shipped=TEXTURES_SHIPPED)
    display(pd.DataFrame(installed_rows))
SEGMENT_OVERLAY = INTERFACE_DIR / "primary_mirror_segments.usda"
SUBTREE_OVERLAY = INTERFACE_DIR / SUBTREE_OVERLAY_FILE
ZONES_LAYER = INTERFACE_DIR / "semantics_and_zones.usda"
ENVIRONMENT_LAYER = INTERFACE_DIR / "environment_epoch.usda"
MATERIAL_LIBRARY_LAYER = INTERFACE_DIR / "material_library_v1.usda"
MEASURED_LAYERS = [INTERFACE_DIR / "measured_materials_v1.usda", INTERFACE_DIR / "mli_and_truss_v1.usda", INTERFACE_DIR / "bus_surface_v1.usda"]
PHYSICS_V1 = INTERFACE_DIR / "physics_v1.usda"
PRESETS_V1 = INTERFACE_DIR / "lighting_presets_v1.usda"
CAMERA_RIG_VIEWS = INTERFACE_DIR / "camera_rig_v1.json"
LABELS_V1 = INTERFACE_DIR / "semantic_labels_v1.json"
EXPOSURE_V1 = INTERFACE_DIR / "lighting_exposure_v1.json"
DECISION_V1 = INTERFACE_DIR / "dp_g1_a_working_lod.json"
LIBRARY_RECORD = INTERFACE_DIR / "material_library_v1.json"
RESIDUAL_LAYER = INTERFACE_DIR / "residual_labels.usda"
RELEASE_LAYERS = [*([RESIDUAL_LAYER] if RESIDUAL_LAYER.exists() else []), SEGMENT_OVERLAY, SUBTREE_OVERLAY, ZONES_LAYER, ENVIRONMENT_LAYER, MATERIAL_LIBRARY_LAYER, *MEASURED_LAYERS]
stage.done("MEASURED" if not CHAIN_BLOCKER else "BLOCKED", installed=len(installed_rows), textures=TEXTURES_SHIPPED, release_layers=len(RELEASE_LAYERS))

# %% [markdown]
# ### 2.4 Records, Contract & What The Chain Measured
#
# The exposure calibration, the working level-of-detail decision, the labels and the material library record are read back off the published files rather than trusted from memory, and the frozen contract is read from its tracked source, because what this gate verifies is what exists on disk.

# %%
# read the upstream records and the frozen contract this stage consumes
stage = report.start("RECORDS", contract=SCENE_CONTRACT.name, blocked=bool(CHAIN_BLOCKER))
CONTRACT_V1 = SCENE_CONTRACT
CONTRACT = yaml.safe_load(CONTRACT_V1.read_text(encoding="utf-8"))
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8")).get("exclude_source_paths", [])]
EXPOSURE_CAL = json.loads(EXPOSURE_V1.read_text(encoding="utf-8")) if EXPOSURE_V1.is_file() else {"presets": {}}
DECISION = json.loads(DECISION_V1.read_text(encoding="utf-8")) if DECISION_V1.is_file() else {"working_lod": None, "working_overlay": ""}
LABELS = json.loads(LABELS_V1.read_text(encoding="utf-8")) if LABELS_V1.is_file() else {"classes": {}}
LIBRARY = pd.DataFrame(json.loads(LIBRARY_RECORD.read_text(encoding="utf-8"))["materials"]) if LIBRARY_RECORD.is_file() else pd.DataFrame(columns=["material", "table", "reflectance", "roughness", "applies_to_class"])
# a schema-2 family names every class it binds, comma-separated, so class lookups test membership
LIBRARY["classes"] = LIBRARY["applies_to_class"].fillna("").map(lambda value: {name for name in str(value).split(",") if name})


def library_rows(classes: list[str] | str) -> pd.DataFrame:
    """Library families that bind any of the named classes."""
    wanted = {classes} if isinstance(classes, str) else set(classes)
    return LIBRARY[LIBRARY["classes"].map(lambda bound: bool(bound & wanted))]
SCHEMA_PRESENT = BENCHMARK_SCHEMA.is_file()
input_rows = [{"input": p.name, "kib": p.stat().st_size / 1024, "sha256": run.sha256_file(p)[:16]} for p in (CONTRACT_V1, LABELS_V1, EXPOSURE_V1, DECISION_V1, LIBRARY_RECORD, BENCHMARK_SCHEMA) if p.is_file()]
display(pd.DataFrame(input_rows))
stage.done("MEASURED", contract_components=len(CONTRACT["components"]), contract_zones=len(CONTRACT["zones"]), excluded_source_paths=len(EXCLUDE_SOURCE_PATHS), calibrated_presets=len(EXPOSURE_CAL["presets"]), working_lod=DECISION["working_lod"] or "undecided", library_materials=len(LIBRARY), benchmark_schema=SCHEMA_PRESENT)

# %% [markdown]
# ## 3. Release Candidate & Topology
#
# ### 3.1 Composing From Published Layers
#
# The candidate composes from published layers only, because a release readable only while one run directory survives is not a release. The composition layer is authored against the published rebuild overlays with all three measured material layers declared, verified on the composed result, published, and only then named by the candidate, so the bus binds its surface and the candidate the package ships is the candidate that was verified.

# %%
# compose the release candidate from the published layer stack and verify the binding on the composed result
TEL.set_phase("release_candidate_and_topology")
stage = report.start("CANDIDATE", release=RELEASE_NAME, layers=len(RELEASE_LAYERS), measured_layers=len(MEASURED_LAYERS), min_bound=COMPOSE_MIN_BOUND_FRACTION)
CANDIDATE = RUN.dir("usd") / f"{RELEASE_NAME}_release_candidate.usda"
COMPOSE_LAYER = RUN.dir("usd") / "scene_compose_v1.usda"
COMPOSE_REPORT = RUN.dir("reports") / "scene_compose.json"
COMPOSE: dict = {"claims": 0, "verification": {"meshes_active": 0, "bound_fraction": 0.0, "bound_by_kind": {}, "labels_missing": -1, "per_class": {}, "source_copies_active": -1}}
COMPOSE_AT_BAR = False
PUBLISHED_COMPOSE = INTERFACE_DIR / COMPOSE_LAYER.name
compose_code = -1
if CHAIN_BLOCKER:
    report.blocked("CANDIDATE", "upstream_absent", detail=CHAIN_BLOCKER)
else:
    # a converter-merged model rebuilds from the demuxed working reference the geometry stage published
    REFERENCE_FOR_COMPOSE = UPSTREAM["reference_demuxed"] or REFERENCE_STAGE
    scene.compose_root(CANDIDATE, source=REFERENCE_FOR_COMPOSE, sublayers=RELEASE_LAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    compose_code = scene_compose.main([
        "--scene", str(CANDIDATE), "--source", str(REFERENCE_FOR_COMPOSE),
        "--source-root", str(Usd.Stage.Open(str(REFERENCE_FOR_COMPOSE)).GetDefaultPrim().GetPath()),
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
    scene.compose_root(CANDIDATE, source=REFERENCE_FOR_COMPOSE, sublayers=[PUBLISHED_COMPOSE, *RELEASE_LAYERS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    COMPOSE_AT_BAR = compose_code == 0 and COMPOSE["passed"] and COMPOSE["verification"]["source_copies_active"] == 0
    display(pd.DataFrame([{"kind": kind, "meshes": count} for kind, count in COMPOSE["verification"]["bound_by_kind"].items()]))
BUS_BOUND = int(COMPOSE["verification"]["per_class"].get(BUS_SEMANTIC_CLASS, 0))
stage.done("AUTHORED" if COMPOSE_AT_BAR else ("BLOCKED" if CHAIN_BLOCKER else "FAILED"), claims=COMPOSE["claims"], active_meshes=COMPOSE["verification"]["meshes_active"], bound_fraction=COMPOSE["verification"]["bound_fraction"], measured_bound=COMPOSE["verification"]["bound_by_kind"].get("measured", 0), bus_class_meshes=BUS_BOUND, labels_missing=COMPOSE["verification"]["labels_missing"], exit_code=compose_code)

# %% [markdown]
# ### 3.2 The Topology Repair Overlay
#
# The delivered export carries measurable geometry defects: zero-area faces, non-unit and unrecomputable normals, duplicate values inside indexed primvars, and coincident points. Rather than allowlisting them, the repair pass removes the degenerate faces, renormalises or recomputes the normals, deduplicates and compacts the primvar arrays, and welds coincident points under a manifold constraint, so a weld that would author non-manifold topology is reverted and recorded as an intentional seam. The overlay composes strongest, the published physics overlay closes the stack, and every candidate sublayer must resolve under the interface, so the validator and every later measurement read repaired geometry from a self-contained root.

# %%
# repair the export's geometry defects on the composed candidate and finish the candidate from published layers alone
stage = report.start("TOPOLOGY REPAIR", stage=CANDIDATE.name, defect_regions=REPAIR_DEFECT_REGIONS, blocked=bool(CHAIN_BLOCKER))
REPAIR_LAYER = RUN.dir("usd") / "topology_repairs.usdc"
REPAIR_REPORT_PATH = RUN.dir("reports") / "topology_repair.json"
REPAIR: dict = {"before": {}, "post": {}, "meshes": 0, "meshes_repaired": 0, "manifold_inherent_vertices": 0, "seam_meshes": [], "manifold_meshes": [], "defect_regions": []}
REPAIR_CLEAN = False
PUBLISHED_REPAIR = INTERFACE_DIR / REPAIR_LAYER.name
SELF_CONTAINED = False
CANDIDATE_LAYERS: list[Path] = []
repair_code = -1
if CHAIN_BLOCKER:
    report.blocked("TOPOLOGY REPAIR", "upstream_absent", detail=CHAIN_BLOCKER)
else:
    repair_code = topology_repair.main(["--stage", str(CANDIDATE), "--out", str(REPAIR_LAYER), "--report", str(REPAIR_REPORT_PATH), "--defect-regions", str(REPAIR_DEFECT_REGIONS)])
    REPAIR = json.loads(REPAIR_REPORT_PATH.read_text(encoding="utf-8"))
    RUN.register(REPAIR_LAYER, role="usd")
    RUN.register(REPAIR_REPORT_PATH, role="report")
    PUBLISHED_REPAIR = renderstage.publish_layer(REPAIR_LAYER, INTERFACE_DIR / REPAIR_LAYER.name)
    CANDIDATE_LAYERS = [PUBLISHED_REPAIR, PUBLISHED_COMPOSE, *RELEASE_LAYERS, PHYSICS_V1]
    scene.compose_root(CANDIDATE, source=REFERENCE_FOR_COMPOSE, sublayers=CANDIDATE_LAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    RUN.register(CANDIDATE, role="usd")
    for kind, count in REPAIR["post"].items():
        stage.step(post_class=kind, remaining=count)
    REPAIR_CLEAN = repair_code == 0
    SUBLAYERS = pd.DataFrame([{"sublayer": p.name, "under_interface": str(p).startswith(str(INTERFACE_DIR)), "kib": p.stat().st_size / 1024} for p in CANDIDATE_LAYERS])
    display(SUBLAYERS)
    SELF_CONTAINED = bool(SUBLAYERS["under_interface"].all())
stage.done("VALIDATED" if REPAIR_CLEAN and SELF_CONTAINED else ("BLOCKED" if CHAIN_BLOCKER else "FAILED"), meshes_repaired=REPAIR["meshes_repaired"], faces_removed=REPAIR["before"].get("faces_removed"), points_welded=REPAIR["before"].get("points_welded"), seams_kept=REPAIR["before"].get("seams_kept"), inherent_manifold=REPAIR["manifold_inherent_vertices"], sublayers=len(CANDIDATE_LAYERS), self_contained=SELF_CONTAINED, exit_code=repair_code)

# %% [markdown]
# #### The Defect Classes, Before & After
#
# The left panel counts every repair the overlay authors, and zero on the right of each pair is the bar the validator then holds. The right panel places the worst defect regions on the asset in world space, sized by defect count, over a surface sample of the repaired candidate.

# %%
# chart the repair totals against their post-repair residue and place the worst defect regions on the asset
stage = report.start("REPAIR FIGURE", regions=len(REPAIR["defect_regions"]), points=SCALE_OVERLAY_POINTS)
DEFECT_POINTS = np.zeros((0, 3), dtype=np.float64)
if CHAIN_BLOCKER:
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
    fig.suptitle("Topology repair")
    figures.publish(fig, RUN.dir("figures") / "topology_repair.png", subject="the topology repair panel, empty because the upstream chain is incomplete", sidecar={"run_id": RUN.run_id, "blocker": CHAIN_BLOCKER}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason=CHAIN_BLOCKER)
else:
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
    figures.publish(fig, RUN.dir("figures") / "topology_repair.png", subject="every geometry defect class the repair overlay closes, its post-repair residue, and the worst defect regions placed on the repaired candidate in world space", sidecar={"run_id": RUN.run_id, "before": REPAIR["before"], "post": REPAIR["post"], "manifold_inherent_vertices": REPAIR["manifold_inherent_vertices"], "defect_regions": REPAIR["defect_regions"], "seam_meshes": len(REPAIR["seam_meshes"]), "manifold_meshes": len(REPAIR["manifold_meshes"]), "sampled_points": int(len(DEFECT_POINTS))}, dpi=FIGURE_DPI)
    stage.done("MEASURED", classes=len(REPAIR_CLASSES), regions=len(REPAIR["defect_regions"]), clean=REPAIR_CLEAN)

# %% [markdown]
# ### 3.3 The Appearance Fixes Overlay
#
# The appearance audit found reconstruction defects no material can hide: optical faces flush with the bodies behind them, a Sun-side coated membrane coincident with its aluminised twin, one shading group covering both faces of the secondary disc, flat-shaded normals across curved mirror faces, and UVs that cannot carry a detail map at physical scale. The fixes overlay is measured on the repaired candidate with the audit's own rules and composes strongest: each coincident pair separates by the declared distance, the disc splits by which way each face looks, curved faces take smoothed normals with creases kept, and every surface whose family carries crinkle or seam detail gets box-projected UVs in metres.

# %%
# measure the fixes on the repaired candidate, publish the overlay, and recompose the candidate with it strongest
stage = report.start("APPEARANCE FIXES", config=APPEARANCE_FIXES_CONFIG or "none", recess_m=APPEARANCE_FIXES_SETTINGS.get("recess_m"), tile_m=APPEARANCE_FIXES_SETTINGS.get("uv_tile_m"), blocked=bool(CHAIN_BLOCKER))
# crate format: the overlay carries per-corner arrays for over a thousand meshes, which text layers store slowly
FIXES_LAYER = RUN.dir("usd") / "appearance_fixes_v1.usdc"
FIXES_REPORT_PATH = RUN.dir("reports") / "appearance_fixes.json"
FIXES: dict = {"counts": {}, "pairs_total": 0, "pairs_unresolved": 0, "smoothed": [], "pairs": []}
PUBLISHED_FIXES: list[Path] = []
FIXES_CLEAN = not APPEARANCE_FIXES_SETTINGS
if CHAIN_BLOCKER:
    report.blocked("APPEARANCE FIXES", "upstream_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
elif not APPEARANCE_FIXES_SETTINGS:
    stage.done("SKIPPED", reason="the target declares no appearance fixes")
else:
    FIXES_SETTINGS_PATH = RUN.write_json(RUN.dir("reports") / "appearance_fixes_settings.json", APPEARANCE_FIXES_SETTINGS, role="report")
    fixes_code = appearance_fixes.main(["--stage", str(CANDIDATE), "--settings", str(FIXES_SETTINGS_PATH), "--out", str(FIXES_LAYER), "--report", str(FIXES_REPORT_PATH)])
    FIXES = json.loads(FIXES_REPORT_PATH.read_text(encoding="utf-8"))
    RUN.register(FIXES_LAYER, role="usd")
    RUN.register(FIXES_REPORT_PATH, role="report")
    PUBLISHED_FIXES = [renderstage.publish_layer(FIXES_LAYER, INTERFACE_DIR / FIXES_LAYER.name)]
    CANDIDATE_LAYERS = [*PUBLISHED_FIXES, PUBLISHED_REPAIR, PUBLISHED_COMPOSE, *RELEASE_LAYERS, PHYSICS_V1]
    scene.compose_root(CANDIDATE, source=REFERENCE_FOR_COMPOSE, sublayers=CANDIDATE_LAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    for operation, count in FIXES["counts"].items():
        stage.step(operation=operation, prims=count)
    FIXES_CLEAN = fixes_code == 0 and FIXES["pairs_unresolved"] == 0
    display(pd.DataFrame(FIXES["pairs"]))
    stage.done("AUTHORED" if FIXES_CLEAN else "FAILED", pairs=FIXES["pairs_total"], unresolved=FIXES["pairs_unresolved"], **FIXES["counts"], overlay=PUBLISHED_FIXES[0].name, exit_code=fixes_code)

# %% [markdown]
# #### What The Fixes Changed
#
# How many prims each operation touched, and how faceted each curved mirror face was before its normals were smoothed; the appearance-integrity dimension of the gate below re-measures the packaged release with the same rules.

# %%
# chart the operations the fixes overlay authored and the faceting it removed
stage = report.start("FIXES FIGURE", operations=len(FIXES["counts"]))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
axes[0].bar(list(FIXES["counts"]) or ["none"], list(FIXES["counts"].values()) or [0], color=figures.ACCENT)
axes[0].set_ylabel("prims")
axes[0].set_title(f"Fixes authored, {FIXES['pairs_total']} coincident pairs, {FIXES['pairs_unresolved']} unresolved")
faceted = [row["faceted_before"] for row in FIXES["smoothed"]]
axes[1].hist(faceted or [0.0], bins=20, color="#e5c07b")
axes[1].set_xlabel("faceted corner fraction before smoothing")
axes[1].set_ylabel("mirror meshes")
axes[1].set_title(f"{len(faceted)} curved mirror meshes smoothed")
fig.suptitle("Appearance fixes overlay")
figures.publish(fig, RUN.dir("figures") / "appearance_fixes.png", subject="the prims each appearance fix touched and the faceting removed from the curved mirror faces", sidecar={"run_id": RUN.run_id, "counts": FIXES["counts"], "pairs": FIXES["pairs"], "faceted_before": faceted}, dpi=FIGURE_DPI)
stage.done("MEASURED", operations=len(FIXES["counts"]), smoothed=len(faceted), clean=FIXES_CLEAN)

# %% [markdown]
# ## 4. Contract & Validator Verification
#
# ### 4.1 The Frozen Contract On The Candidate
#
# The scene contract was drafted in week 1 before any scene existed and frozen in week 3; this stage consumes it from its tracked source at `interface/v1/` and never re-drafts it. Display the checks the frozen contract carries, then score the release candidate against every one of them, and measure segment posability directly, because a segment counts only where it carries its own transform.

# %%
# display the frozen contract's checks, score the candidate against them, and measure posability directly
TEL.set_phase("contract_and_validator")
stage = report.start("CONTRACT", contract=CONTRACT_V1.name, frozen_by=CONTRACT.get("frozen_by_run", "unrecorded"), segments=PRIMARY_MIRROR_SEGMENTS, layers=SUNSHIELD_LAYERS)
CONTRACT_TABLE = pd.DataFrame(
    [{"field": f"stage.{k}", "condition": "equals", "expected": v} for k, v in CONTRACT["stage"].items()]
    + [{"field": f"component.{c['name']}", "condition": c["compare"], "expected": c["count"]} for c in CONTRACT["components"]]
    + [{"field": "labels.coverage", "condition": "at_least", "expected": CONTRACT["labels"]["min_coverage"]}]
    + [{"field": "residual.fraction", "condition": "at_most", "expected": CONTRACT["residual"]["max_fraction"]}]
    + [{"field": f"zone.{z['name']}", "condition": "exists", "expected": z["path"]} for z in CONTRACT["zones"]]
    + [{"field": "references.unresolved", "condition": "at_most", "expected": CONTRACT["references"]["max_unresolved"]}]
)
display(CONTRACT_TABLE)
HIERARCHY_REPORT = RUN.dir("reports") / "contract_verdict.json"
VERDICT: dict = {"green": False, "checks": 0, "failures": 0, "verdicts": []}
SEGMENTS_POSABLE = 0
ACTIVE_MESHES = 0
candidate_stage = None
hierarchy_code = -1
if CHAIN_BLOCKER:
    report.blocked("CONTRACT", "upstream_absent", detail=CHAIN_BLOCKER)
else:
    hierarchy_code = contract_rules.main(["--stage", str(CANDIDATE), "--contract", str(CONTRACT_V1), "--out", str(HIERARCHY_REPORT), "--allow-fail"])
    VERDICT = json.loads(HIERARCHY_REPORT.read_text(encoding="utf-8"))
    RUN.register(HIERARCHY_REPORT, role="report")
    candidate_stage = Usd.Stage.Open(str(CANDIDATE))
    segment_prims = [p for p in candidate_stage.Traverse() if "/PrimaryMirror/Segment_" in str(p.GetPath()) and UsdGeom.Xformable(p) and not UsdGeom.Mesh(p)]
    SEGMENTS_POSABLE = len([p for p in segment_prims if UsdGeom.Xformable(p).GetOrderedXformOps()])
    ACTIVE_MESHES = sum(1 for p in candidate_stage.Traverse() if UsdGeom.Mesh(p))
    display(pd.DataFrame(VERDICT["verdicts"])[["field", "check", "passed", "expected", "measured"]])
CONTRACT_GREEN = bool(VERDICT["green"])
HIERARCHY_AT_BAR = CONTRACT_GREEN and SEGMENTS_POSABLE == PRIMARY_MIRROR_SEGMENTS and COMPOSE_AT_BAR
stage.done("VALIDATED" if HIERARCHY_AT_BAR else ("BLOCKED" if CHAIN_BLOCKER else "FAILED"), checks=VERDICT["checks"], failures=VERDICT["failures"], segments_posable=f"{SEGMENTS_POSABLE}/{PRIMARY_MIRROR_SEGMENTS}", active_meshes=ACTIVE_MESHES, contract_checks_declared=len(CONTRACT_TABLE), exit_code=hierarchy_code)

# %% [markdown]
# ### 4.2 The Validator & Its Mesh-Specific Allowlist
#
# The validator runs after the topology repair overlay composes, so it scores what genuinely remains rather than what the export delivered. Every finding must match one allowlist entry on rule, severity and the entry's scope: a mesh-scoped entry only matches prims the repair report placed in that named set, and a message-scoped entry only matches findings carrying one of the listed identifiers. Anything unmatched is unexplained and fails the bar regardless of severity.

# %%
# run the asset validator on the repaired candidate and score every finding against the mesh- and issue-specific allowlist
stage = report.start("VALIDATOR", stage=CANDIDATE.name, engine="usd_validation_nvidia", max_errors=VALIDATOR_MAX_ERRORS, allowlist=VALIDATOR_ALLOWLIST.name, blocked=bool(CHAIN_BLOCKER))
VALIDATOR: dict = {"by_severity": {}, "by_rule": {}, "samples": {}, "records": [], "total": 0, "errors": 0, "warnings": 0}
SCORE: dict = {"allowed": 0, "allowed_by_rule": {}, "affected_meshes": {}, "unexplained": -1, "unexplained_errors": -1, "unexplained_records": []}
RULE_TABLE = pd.DataFrame(columns=["rule", "issues", "allowed", "unexplained", "meshes", "reason", "sample"])
VALIDATOR_AT_BAR = False
ALLOWLIST_PATH = RUN.dir("interface") / "validator_allowlist_v1.json"
if CHAIN_BLOCKER:
    report.blocked("VALIDATOR", "upstream_absent", detail=CHAIN_BLOCKER)
else:
    VALIDATOR = asset_validate.run(CANDIDATE, sample=VALIDATOR_ISSUE_SAMPLE)
    for severity, count in VALIDATOR["by_severity"].items():
        stage.step(severity=severity, issues=count)
    RUN.write_json(RUN.dir("reports") / "asset_validator.json", VALIDATOR, role="report")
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
stage.done("VALIDATED" if VALIDATOR_AT_BAR else ("BLOCKED" if CHAIN_BLOCKER else "FAILED"), issues=VALIDATOR["total"], errors=VALIDATOR["errors"], warnings=VALIDATOR["warnings"], allowed=SCORE["allowed"], unexplained=SCORE["unexplained"], unexplained_errors=SCORE["unexplained_errors"])

# %% [markdown]
# #### The Bars Beside The Validator Profile

# %%
# chart the hierarchy bar and the validator profile side by side
stage = report.start("VERIFICATION FIGURE", checks=VERDICT["checks"], rules=len(RULE_TABLE))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
if candidate_stage is None:
    axes[0].text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER}", ha="center", va="center", transform=axes[0].transAxes, color="#e5c07b")
    axes[1].text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER}", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
else:
    # the layered-membrane bar derives from the target's component spec, so a target without one skips it honestly
    layer_rule = yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8"))["components"].get("sunshield_layers", {})
    layer_prefix = f"{layer_rule.get('prim', '')}/{layer_rule.get('member_prefix', '')}" if layer_rule else ""
    bar_rows = [
        {"bar": "segments posable", "measured": SEGMENTS_POSABLE, "floor": PRIMARY_MIRROR_SEGMENTS},
        {"bar": "contract checks", "measured": VERDICT["checks"] - VERDICT["failures"], "floor": VERDICT["checks"]},
        {"bar": "meshes bound", "measured": COMPOSE["verification"]["meshes_active"] - COMPOSE["verification"]["bound_by_kind"].get("unbound", 0), "floor": COMPOSE["verification"]["meshes_active"]},
    ]
    if layer_prefix and SUNSHIELD_LAYERS:
        bar_rows.insert(1, {"bar": "sunshield layers", "measured": len([p for p in candidate_stage.Traverse() if str(p.GetPath()).startswith(layer_prefix) and UsdGeom.Mesh(p)]), "floor": SUNSHIELD_LAYERS})
    bars = pd.DataFrame(bar_rows)
    positions = np.arange(len(bars))
    axes[0].barh(positions - 0.2, bars["floor"], height=0.4, label="floor")
    axes[0].barh(positions + 0.2, bars["measured"], height=0.4, label="measured")
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(bars["bar"])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("count (log)")
    axes[0].set_title(f"Frozen contract bar, hierarchy at bar={HIERARCHY_AT_BAR}")
    axes[0].legend(fontsize=8)
    top_rules = RULE_TABLE.head(8).iloc[::-1]
    axes[1].barh(top_rules["rule"], top_rules["issues"], color=[figures.ACCENT if u == 0 else "#ff6b6b" for u in top_rules["unexplained"]])
    axes[1].set_xscale("log")
    axes[1].set_xlabel("issues (log scale), green fully explained, red carries unexplained findings")
    axes[1].set_title(f"Validator after repair, {VALIDATOR['total']:,} findings, {SCORE['allowed']} explained, {SCORE['unexplained']} unexplained")
fig.suptitle(f"Candidate verification against the frozen contract, {VERDICT['checks'] - VERDICT['failures']}/{VERDICT['checks']} checks pass")
figures.publish(fig, RUN.dir("figures") / "contract_and_validator.png", subject="the hierarchy bars against their frozen-contract floors and the validator issue profile by rule after the topology repair", sidecar={"run_id": RUN.run_id, "contract_checks": VERDICT["checks"], "contract_failures": VERDICT["failures"], "segments_posable": SEGMENTS_POSABLE, "validator": {k: v for k, v in VALIDATOR.items() if k not in ("by_rule", "samples", "records")}, "rules": RULE_TABLE.to_dict(orient="records"), "allowed": SCORE["allowed"], "unexplained": SCORE["unexplained"], "blocker": CHAIN_BLOCKER or None}, dpi=FIGURE_DPI)
stage.done("MEASURED" if candidate_stage is not None else "SKIPPED", hierarchy_at_bar=HIERARCHY_AT_BAR, validator_at_bar=VALIDATOR_AT_BAR)

# %% [markdown]
# #### Look-Dev Standing
#
# A candidate can pass every structural check and still render wrong: the v1.1 release and the first v1.3 attempt both rendered the primary mirror's substrate where its gold faces belong. The gate therefore stands on the look-dev review of this very candidate: every look-dev criterion green, every installed upstream layer byte-identical to the one this gate installed, and the owner's approval naming that run. Without all three the candidate is not promoted.

# %%
# find the newest look-dev review in the attempt and check that it stands for this candidate
stage = report.start("LOOKDEV STANDING", approved_run=LOOKDEV_APPROVED_RUN or "none")
LOOKDEV_STANDING: dict = {"stands": False}
LOOKDEV_BLOCKER = CHAIN_BLOCKER
if not LOOKDEV_BLOCKER:
    try:
        LOOKDEV_SUMMARY = run.Run.latest(RUNS_ROOT, "lookdev_review_v1", "reports/run_summary.json", modes=UPSTREAM_MODES)
    except FileNotFoundError as exc:
        LOOKDEV_BLOCKER = str(exc)
if not LOOKDEV_BLOCKER:
    LOOKDEV_STANDING = lookdev.review_standing(LOOKDEV_SUMMARY, INTERFACE_DIR, generated={COMPOSE_LAYER.name, REPAIR_LAYER.name, FIXES_LAYER.name}, approved_run=str(LOOKDEV_APPROVED_RUN))
    display(pd.DataFrame(LOOKDEV_STANDING["layers"]))
    display(pd.DataFrame([{k: LOOKDEV_STANDING[k] for k in ("run_id", "green", "failed_criteria", "layers_matched", "approved_run", "approved", "optical_min_share", "stands")}]).T.rename(columns={0: "value"}))
else:
    report.blocked("LOOKDEV STANDING", "no_review", detail=LOOKDEV_BLOCKER)
LOOKDEV_STANDS = bool(LOOKDEV_STANDING.get("stands"))
stage.done("MEASURED" if not LOOKDEV_BLOCKER else "BLOCKED", stands=LOOKDEV_STANDS, run=LOOKDEV_STANDING.get("run_id", "none"), layers_matched=LOOKDEV_STANDING.get("layers_matched"), approved=LOOKDEV_STANDING.get("approved"), blocker=LOOKDEV_BLOCKER or "none")

# %% [markdown]
# ## 5. Scale & Frames
#
# ### 5.1 The Published References
#
# Each reference is a published figure, the page it came from, and the sentence it came from. Print the source and its age before using it, because a cached reference nobody re-read is the kind of number that quietly goes stale. Every reference gates: each declares its measurement type, coordinate frame and deployment state, and where the published figure describes a state the delivered model is not in, the entry carries a measured expectation with the explanation, so the discrepancy is scored rather than excused.

# %%
# read the published references and report the provenance of each before any comparison
TEL.set_phase("scale_and_frames")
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
# ### 5.2 Measuring The Asset Against Them
#
# Extents come from the composed stage with a bounding-box cache over the default purpose, so what is measured is what a renderer would draw. A per-segment reference is compared against the median segment rather than against the array, the effective aperture is a bracket check between the array's flat-to-flat and corner-to-corner spans, and a reference with an explained model deviation is scored against its measured expectation while the published gap stays reported beside it.

# %%
# measure every reference on the composed candidate with its declared measurement type and score it against its expectation
stage = report.start("SCALE", references=len(REFERENCES), tolerance=SCALE_TOLERANCE_FRACTION, blocked=bool(CHAIN_BLOCKER))
SCALE = pd.DataFrame(columns=["reference", "measure", "published_m", "expected_m", "measured_m", "measured_low_m", "measured_high_m", "ratio_expected", "within_tolerance", "deviation_explained"])
SCALE_SEGMENTS: dict = {}
BEST_FIT_SCALE = float("nan")
SCALE_AT_BAR = False
SCALE_PATH = RUN.dir("reports") / "scale_validation.csv"
if candidate_stage is None:
    report.blocked("SCALE", "candidate_absent", detail=CHAIN_BLOCKER)
else:
    SPEC = yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8"))["components"]
    # the segments come from their own overlay rather than from the subtree specification, so their root is named here
    COMPONENT_ROOTS = {"observatory": "/World", "whole_observatory": "/World", "primary_mirror_segments": "/World/PrimaryMirror", **{name: rule["prim"] for name, rule in SPEC.items()}}
    scale_rows, SCALE_SEGMENTS = dimensions.measure_all(candidate_stage, REFERENCES, roots=COMPONENT_ROOTS, tolerance=SCALE_TOLERANCE_FRACTION, exclude_names=scene.NON_GEOMETRY_SCOPES)
    for row in scale_rows:
        stage.step(reference=row["reference"], measure=row["measure"], published=row["published_m"], expected=row["expected_m"], measured=round(row["measured_m"], 4) if np.isfinite(row["measured_m"]) else f"{row['measured_low_m']:.4f}..{row['measured_high_m']:.4f}", within=row["within_tolerance"])
    SCALE = pd.DataFrame(scale_rows)
    display(SCALE)
    BEST_FIT_SCALE = dimensions.best_fit_scale(scale_rows)
    SCALE_AT_BAR = bool(SCALE["within_tolerance"].all()) and len(SCALE) > 0
    SCALE_PATH = RUN.write_text(RUN.dir("reports") / "scale_validation.csv", SCALE.to_csv(index=False), role="table")
stage.done("MEASURED" if candidate_stage is not None else "BLOCKED", gating=len(SCALE), within_tolerance=int(SCALE["within_tolerance"].sum()) if len(SCALE) else 0, deviations_explained=int(SCALE["deviation_explained"].sum()) if len(SCALE) else 0, best_fit_scale=BEST_FIT_SCALE, at_bar=SCALE_AT_BAR, table=SCALE_PATH.name)

# %% [markdown]
# #### Measured Against Published

# %%
# chart every reference against its published figure with the tolerance band drawn
stage = report.start("SCALE FIGURE", references=len(SCALE))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
if not len(SCALE):
    axes[0].text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER or 'no reference measured'}", ha="center", va="center", transform=axes[0].transAxes, color="#e5c07b")
    axes[1].set_axis_off()
else:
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
fig.suptitle(f"Scale validation, {int(SCALE['within_tolerance'].sum()) if len(SCALE) else 0}/{len(SCALE)} gating references within {SCALE_TOLERANCE_FRACTION:.0%}")
figures.publish(fig, RUN.dir("figures") / "scale_validation.png", subject="each published dimension against the extent measured on the release candidate, with the tolerance band, the best-fit uniform scale, bracket measurements as spans and explained model deviations marked", sidecar={"run_id": RUN.run_id, "rows": SCALE.to_dict(orient="records"), "tolerance": SCALE_TOLERANCE_FRACTION, "best_fit_scale": BEST_FIT_SCALE if np.isfinite(BEST_FIT_SCALE) else None, "references": {k: {"source_url": v["source_url"], "source_quote": v["source_quote"], "retrieved_at_utc": v["retrieved_at_utc"], "measure": v["measure"], "published_state": v["published_state"], "model_state": v["model_state"], "model_deviation": v.get("model_deviation")} for k, v in REFERENCES.items()}}, dpi=FIGURE_DPI)
stage.done("MEASURED" if len(SCALE) else "SKIPPED", within_tolerance=int(SCALE["within_tolerance"].sum()) if len(SCALE) else 0, of=len(SCALE), best_fit_scale=BEST_FIT_SCALE)

# %% [markdown]
# #### The Measurement Endpoints On The Asset
#
# Every number above is a line in world space, and drawing those lines over the asset is what makes a wrong frame or a wrong component root visible at a glance. The endpoints come from the same bounding boxes the gate scored, over the surface sample the repair figure drew.

# %%
# draw each measurement's endpoints in world space over a surface sample of the candidate
stage = report.start("SCALE OVERLAY", references=len(SCALE_SEGMENTS), points=int(len(DEFECT_POINTS)))
SEGMENT_COUNT = 0
fig = plt.figure(figsize=(12, 9))
if not len(DEFECT_POINTS) or not SCALE_SEGMENTS:
    ax = fig.add_subplot()
    ax.text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER or 'no measurement segments exist'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
else:
    ax3d = fig.add_subplot(projection="3d")
    # the repair figure sampled the same repaired candidate at the default purpose, so its sample is reused as the backdrop
    ax3d.scatter(DEFECT_POINTS[:, 0], DEFECT_POINTS[:, 1], DEFECT_POINTS[:, 2], s=0.3, c="#5c6370", alpha=0.25, linewidths=0)
    colour_cycle = plt.cm.tab10(np.linspace(0, 1, max(len(SCALE_SEGMENTS), 1)))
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
figures.publish(fig, RUN.dir("figures") / "scale_measurement_overlay.png", subject="the world-space endpoint segments behind every gating reference dimension drawn over a surface sample of the release candidate", sidecar={"run_id": RUN.run_id, "segments": SCALE_SEGMENTS, "rows": SCALE.to_dict(orient="records"), "sampled_points": int(len(DEFECT_POINTS)), "blocker": CHAIN_BLOCKER or None}, dpi=FIGURE_DPI)
stage.done("MEASURED" if SEGMENT_COUNT else "SKIPPED", segments=SEGMENT_COUNT, references=len(SCALE_SEGMENTS))

# %% [markdown]
# ### 5.3 The Frames Document
#
# Every consumer of this scene needs to know where the origin sits, which way is up, and what one unit means, and none of that is discoverable from a render. The document is written from the measurement rather than from the intent, so the offset a consumer has to apply is the offset the asset actually carries.

# %%
# write the coordinate frames document from measured values
stage = report.start("FRAMES", up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT, blocked=bool(CHAIN_BLOCKER))
FRAMES_DOC = RUN.dir("docs") / "coordinate_frames.md"
FRAMES_PATH = None
ENVELOPE_RADIUS_M = float("nan")
if candidate_stage is None:
    report.blocked("FRAMES", "candidate_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
else:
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
        f"Every reference in `{REFERENCE_DIMENSIONS.name}` gates, compared against a measured extent in `reports/scale_validation.csv` of this run at a tolerance of {SCALE_TOLERANCE_FRACTION:.0%}, each with its declared measurement type, coordinate frame and deployment state. The best-fit uniform scale across the undeviated references is {BEST_FIT_SCALE:.3f}, where 1.000 means the asset is at published scale.",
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
# ## 6. Packaging & Manifest
#
# ### 6.1 The Package Tree
#
# A package is not a folder of copies pointing back at where they came from. The layers are copied in with the textures the library reads by relative path, every asset path in a copied layer that names a file the package ships is rewritten to that copy, and the release root layer names every layer relatively, so the scene opens from wherever a consumer puts the package. The package check then walks every layer and asset the packaged root depends on and refuses any that resolves outside the package and the shared raw tree, whoever runs it; GATE-01 holds to it. The one absolute path that remains is the delivered geometry in the shared raw tree, which is the canonical location of the source rather than an artifact of this build; a converter-merged model ships its demuxed working reference beside the layers and the release root references that copy, which itself sublayers the shared raw stage. The working level-of-detail overlay the upstream decision names ships beside the layers when it is not the reference.

# %%
# bring every layer and the textures into the package and author a release root layer that names them relatively
TEL.set_phase("packaging_and_manifest")
RELEASE_SUBLAYERS = [PRESETS_V1, *PUBLISHED_FIXES, PUBLISHED_COMPOSE, PUBLISHED_REPAIR, *RELEASE_LAYERS, PHYSICS_V1]
stage = report.start("PACKAGE", release=RELEASE_NAME, sublayers=len(RELEASE_SUBLAYERS), working_lod=DECISION["working_lod"] or "undecided", blocked=bool(CHAIN_BLOCKER))
PACKAGE = RUN.dir("package") / RELEASE_NAME
LAYER_DIR = PACKAGE / "layers"
RENDER_DIR = PACKAGE / "validation_renders"
RELEASE_SCENE = PACKAGE / f"{RELEASE_NAME}.usda"
RELEASE_MESHES = -1
PACKAGE_TEXTURES = 0
RELOCATED: list[dict] = []
PACKAGE_ESCAPES: list[str] = []
PACKAGE_SELF_CONTAINED = False
if CHAIN_BLOCKER:
    report.blocked("PACKAGE", "upstream_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
else:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    for directory in (PACKAGE, LAYER_DIR, RENDER_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    copied = []
    for source in RELEASE_SUBLAYERS:
        destination = LAYER_DIR / source.name
        shutil.copy2(source, destination)
        copied.append({"layer": source.name, "kib": destination.stat().st_size / 1024})
        stage.step(layer=source.name, kib=destination.stat().st_size / 1024)
    shutil.copytree(TEXTURES_IF, LAYER_DIR / TEXTURES_IF.name)
    PACKAGE_TEXTURES = sum(1 for p in (LAYER_DIR / TEXTURES_IF.name).iterdir() if p.is_file())
    stage.step(phase="textures", shipped=PACKAGE_TEXTURES)
    WORKING_OVERLAY = Path(DECISION["working_overlay"]) if DECISION.get("working_overlay", "").endswith(".usda") else None
    if WORKING_OVERLAY is not None and WORKING_OVERLAY.is_file():
        shutil.copy2(WORKING_OVERLAY, LAYER_DIR / WORKING_OVERLAY.name)
        stage.step(phase="working_lod_overlay", layer=WORKING_OVERLAY.name)
    # a converter-merged model's demuxed working reference ships in the package, so the release opens the same shape every stage measured
    PACKAGE_TARGET_REFERENCE = str(REFERENCE_STAGE)
    if UPSTREAM["reference_demuxed"] is not None:
        shutil.copy2(UPSTREAM["reference_demuxed"], LAYER_DIR / UPSTREAM["reference_demuxed"].name)
        PACKAGE_TARGET_REFERENCE = f"./layers/{UPSTREAM['reference_demuxed'].name}"
        stage.step(phase="working_reference", layer=UPSTREAM["reference_demuxed"].name)
    # a copied layer still names its dependencies where the build wrote them; point every shipped one at its copy
    SHIPPED = {source.resolve(): LAYER_DIR / source.name for source in RELEASE_SUBLAYERS}
    if UPSTREAM["reference_demuxed"] is not None:
        SHIPPED[Path(UPSTREAM["reference_demuxed"]).resolve()] = LAYER_DIR / UPSTREAM["reference_demuxed"].name
    if WORKING_OVERLAY is not None and WORKING_OVERLAY.is_file():
        SHIPPED[WORKING_OVERLAY.resolve()] = LAYER_DIR / WORKING_OVERLAY.name
    RELOCATED = []
    for source in RELEASE_SUBLAYERS:
        for old, new in composition.relocate_layer(LAYER_DIR / source.name, source.resolve().parent, SHIPPED):
            RELOCATED.append({"layer": source.name, "from": old, "to": new})
    stage.step(phase="relocate", rewrites=len(RELOCATED), layers=len({r["layer"] for r in RELOCATED}))
    release = Usd.Stage.CreateNew(str(RELEASE_SCENE))
    UsdGeom.SetStageUpAxis(release, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(release, CONTRACT_METERS_PER_UNIT)
    release_world = UsdGeom.Xform.Define(release, "/World")
    release.SetDefaultPrim(release_world.GetPrim())
    release.DefinePrim("/World/Target", "Xform").GetReferences().AddReference(PACKAGE_TARGET_REFERENCE)
    missing_carried = [str(p) for p in RELEASE_CARRIED_LAYERS if not p.is_file()]
    if missing_carried:
        raise FileNotFoundError(f"carried layers are absent: {missing_carried}")
    # carried layers sit weakest, so the build's own lights and materials keep every opinion they author
    release.GetRootLayer().subLayerPaths = [f"./layers/{p.name}" for p in RELEASE_SUBLAYERS] + [str(p) for p in RELEASE_CARRIED_LAYERS]
    release.GetRootLayer().Save()
    stage.step(phase="carried_layers", layers=len(RELEASE_CARRIED_LAYERS), names=",".join(p.name for p in RELEASE_CARRIED_LAYERS) or "none")
    RUN.register(RELEASE_SCENE, role="usd")
    release_check = Usd.Stage.Open(str(RELEASE_SCENE))
    RELEASE_MESHES = sum(1 for p in release_check.Traverse() if UsdGeom.Mesh(p))
    display(pd.DataFrame(copied))
    if RELOCATED:
        display(pd.DataFrame(RELOCATED).groupby(["layer", "from", "to"]).size().rename("paths").reset_index())
    PACKAGE_ESCAPES = composition.package_escapes(RELEASE_SCENE, (str(PACKAGE), *RELEASE_EXTERNAL_ROOTS), RELEASE_NATIVE_MODULES)
    PACKAGE_SELF_CONTAINED = not PACKAGE_ESCAPES
    stage.step(phase="package_check", escapes=len(PACKAGE_ESCAPES), allowed=",".join((str(PACKAGE), *RELEASE_EXTERNAL_ROOTS)), native=",".join(sorted(RELEASE_NATIVE_MODULES)), first=PACKAGE_ESCAPES[:3])
    stage.done("MEASURED" if PACKAGE_SELF_CONTAINED else "FAILED", layers=len(copied), textures=PACKAGE_TEXTURES, scene=RELEASE_SCENE.name, release_meshes=RELEASE_MESHES, candidate_meshes=COMPOSE["verification"]["meshes_active"], relocated=len(RELOCATED), escapes=len(PACKAGE_ESCAPES))

# %% [markdown]
# ### 6.2 Release Renders From The Package
#
# The renders the package ships are rendered here from the packaged release root. The upstream validation stage renders before this gate authors the topology repairs, so its frames cannot describe the package this gate certifies; they supply only the cameras, the frame size, the sample count and the calibrated exposure of every preset, and each preset is selected through the lighting variant on the packaged root. Where the target declares a certified package, the same views render from it twice in this allocation: the glare check then pairs the candidate with the certified scene under identical cameras and exposure, and the repeat measures the instrument's noise inside the same job.

# %%
# read the recorded release views, then render the packaged root and, where declared, the certified package twice
TEL.set_phase("release_renders")
stage = report.start("RELEASE RENDERS", package=RELEASE_SCENE.name, baseline=str(GLARE_BASELINE_PACKAGE or "none"), workers=RELEASE_RENDER_WORKERS, blocked=bool(CHAIN_BLOCKER))
RELEASE_VIEW_SETS: dict[str, list[dict]] = {}
RELEASE_RENDER_META: dict[str, dict] = {}
RELEASE_RENDER_RESULTS: dict[str, renderstage.CaptureResult] = {}
RELEASE_RENDER_ARMS: dict[str, Path] = {}
BASELINE_FIXITY: dict = {}
RELEASE_RENDER_BLOCKER = CHAIN_BLOCKER
if not RELEASE_RENDER_BLOCKER:
    for report_path in sorted(UPSTREAM["render_pool"].glob("*/capture_report.json")):
        preset = report_path.parent.name
        payload = renders.read_capture_report(report_path)
        calibration = EXPOSURE_CAL["presets"].get(preset)
        if not calibration:
            raise RuntimeError(f"preset {preset!r} rendered upstream but carries no calibration in {EXPOSURE_V1.name}; calibrated presets are {sorted(EXPOSURE_CAL['presets'])}")
        if calibration.get("calibration_view") not in {capture["view"] for capture in payload["captures"]}:
            raise RuntimeError(f"preset {preset!r} was calibrated on view {calibration.get('calibration_view')!r}, which its recorded release set does not carry")
        views = []
        for capture in payload["captures"]:
            view = {"name": capture["view"], "position": capture["position"], "look_at": capture["look_at"], "focal_length_mm": float(capture["focal_length_mm"]), "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]), "tag": preset, "variant": {"set": LIGHTING_VARIANT_SET, "selection": preset}}
            if capture.get("up"):
                view["up"] = capture["up"]
            views.append(view)
        RELEASE_VIEW_SETS[preset] = views
        RELEASE_RENDER_META[preset] = {"width": int(payload["width"]), "height": int(payload["height"]), "total_spp": int(payload["total_spp"]), "calibration": calibration}
        stage.step(preset=preset, views=len(views), px=f"{payload['width']}x{payload['height']}", spp=payload["total_spp"], exposure_time_s=calibration["exposure_time_s"])
    RELEASE_RENDER_ARMS = {"release": RELEASE_SCENE}
    if GLARE_BASELINE_PACKAGE is not None:
        # the certified root must still be the bytes its own manifest recorded before it can stand as a baseline
        baseline_manifest = pd.read_csv(GLARE_BASELINE_PACKAGE.parent / "asset_manifest.csv")
        recorded = baseline_manifest.loc[baseline_manifest["path"] == GLARE_BASELINE_PACKAGE.name, "sha256"]
        BASELINE_FIXITY = {"package_root": str(GLARE_BASELINE_PACKAGE), "sha256": run.sha256_file(GLARE_BASELINE_PACKAGE), "manifest_sha256": str(recorded.iloc[0]) if len(recorded) else None}
        if BASELINE_FIXITY["sha256"] != BASELINE_FIXITY["manifest_sha256"]:
            raise RuntimeError(f"the certified package root {GLARE_BASELINE_PACKAGE} hashes {BASELINE_FIXITY['sha256'][:16]} but its manifest records {BASELINE_FIXITY['manifest_sha256']}; it cannot stand as the glare baseline")
        RELEASE_RENDER_ARMS.update({"baseline": GLARE_BASELINE_PACKAGE, "baseline_repeat": GLARE_BASELINE_PACKAGE})
        stage.step(baseline=GLARE_BASELINE_PACKAGE.name, fixity="verified", sha256=BASELINE_FIXITY["sha256"][:16])
    try:
        allocation.require(GRANTED, RELEASE_RENDER_REQUIRED_MIB * RELEASE_RENDER_WORKERS, what=f"{RELEASE_RENDER_WORKERS} release capture owner(s) at the recorded release frame size")
    except allocation.AllocationError as exc:
        RELEASE_RENDER_BLOCKER = str(exc)
if RELEASE_RENDER_BLOCKER:
    report.blocked("RELEASE RENDERS", "upstream_or_allocation_missing", required_mib=RELEASE_RENDER_REQUIRED_MIB * RELEASE_RENDER_WORKERS, granted_mib=GRANTED.budget_mib, detail=RELEASE_RENDER_BLOCKER)
    stage.done("BLOCKED", blocker=RELEASE_RENDER_BLOCKER)
else:
    release_requests = {}
    for arm, scene_path in RELEASE_RENDER_ARMS.items():
        for preset, views in RELEASE_VIEW_SETS.items():
            meta = RELEASE_RENDER_META[preset]
            calibration = meta["calibration"]
            arm_knobs = {**K.values(), "EXPOSURE_TONEMAP_OP": calibration["tonemap_op"], "EXPOSURE_FILM_ISO": calibration["film_iso"], "EXPOSURE_F_NUMBER": calibration["f_number"], "EXPOSURE_RESPONSIVITY": calibration["responsivity"], "EXPOSURE_SRGB_TO_GAMMA": calibration["srgb_to_gamma"]}
            # every arm is a fresh launch: the repeat must not be satisfied by the baseline's frames
            release_requests[f"{arm}__{preset}"] = {
                "name": f"{arm}_{preset}", "stage_path": scene_path, "views": views, "out_dir": (RENDER_DIR if arm == "release" else RUN.dir("renders") / arm) / preset, "log_path": RUN.dir("logs") / f"capture_{arm}_{preset}.log",
                # the exposure probe reads the view the calibration metered, the one this preset's sun lights
                "width": meta["width"], "height": meta["height"], "total_spp": meta["total_spp"], "knobs": arm_knobs, "calibration_view": calibration["calibration_view"],
                **({"exposure_mode": "ladder", "exposure_scope": "set", "exposure_time_s": float(EXPOSURE_LADDER.split(",")[0])} if RELEASE_EXPOSURE_MODE == "ladder" else {"exposure_mode": "fixed", "exposure_time_s": float(calibration["exposure_time_s"])}),
                "require_semantic_classes": REQUIRE_SEMANTIC_CLASSES if arm == "release" else BASELINE_REQUIRE_SEMANTIC_CLASSES, "max_unlabelled_fraction": MAX_UNLABELLED_FRACTION, "timeout_s": RELEASE_RENDER_TIMEOUT_S, "cache": None, "extra_flags": ["--variant-prim", LIGHTING_VARIANT_PRIM],
            }
    if RELEASE_EXPOSURE_MODE not in ("fixed", "ladder"):
        raise ValueError(f"RELEASE_EXPOSURE_MODE must be fixed or ladder, got {RELEASE_EXPOSURE_MODE!r}")
    print(f"[RELEASE RENDERS] requests={len(release_requests)} arms={','.join(RELEASE_RENDER_ARMS)} presets={len(RELEASE_VIEW_SETS)} views={sum(len(v) for v in RELEASE_VIEW_SETS.values())} workers={RELEASE_RENDER_WORKERS} exposure={RELEASE_EXPOSURE_MODE}", flush=True)
    RELEASE_RENDER_RESULTS = renderstage.capture_many(release_requests, workers=RELEASE_RENDER_WORKERS)
    for key, result in RELEASE_RENDER_RESULTS.items():
        stage.step(request=key, status=result.status, views=result.report.get("views", 0), elapsed_s=round(result.elapsed_s, 1))
    failed = [key for key, result in RELEASE_RENDER_RESULTS.items() if not result.ok]
    if failed:
        RELEASE_RENDER_BLOCKER = f"release captures failed: {failed}; see capture logs under {RUN.dir('logs')}"
    display(pd.DataFrame([{"request": key, "status": r.status, "views": r.report.get("views", 0), "elapsed_s": round(r.elapsed_s, 1), "reason": r.reason or ""} for key, r in RELEASE_RENDER_RESULTS.items()]))
    stage.done("BLOCKED" if failed else "RENDERED", requests=len(RELEASE_RENDER_RESULTS), failed=",".join(failed) or "none", sidecars=len(list(RENDER_DIR.rglob("*.sidecar.json"))))
if RELEASE_RENDER_BLOCKER and not CHAIN_BLOCKER:
    CHAIN_BLOCKER = RELEASE_RENDER_BLOCKER

# %% [markdown]
# ### 6.3 Documents & The Manifest
#
# The package ships every render of section 6.2 with every buffer, the PNGs, the labels and the sidecars, so a consumer can check the exposure, the masks and the camera of every frame without re-rendering. The manifest is generated from the tree that exists rather than from the list of things this notebook meant to write, and every row carries a sha256 taken after the copy.

# %%
# bring in the documents and the release render set, then hash the whole tree
stage = report.start("MANIFEST", package=str(PACKAGE), min_renders=ACCEPTANCE_MIN_RENDERS, blocked=bool(CHAIN_BLOCKER))
ASSET_MANIFEST = PACKAGE / "asset_manifest.csv"
MANIFEST = pd.DataFrame(columns=["path", "role", "bytes", "sha256"])
SIDECARS_SHIPPED = 0
PROVENANCE = yaml.safe_load(RELEASE_PROVENANCE.read_text(encoding="utf-8"))


def package_manifest_rows() -> list[dict]:
    """Hash every non-manifest package file with its governed provenance."""
    return package_manifest.build_rows(PACKAGE, ASSET_MANIFEST, PROVENANCE, produced_by_run=RUN.run_id, created_at_utc=run.utc_stamp())


if CHAIN_BLOCKER:
    report.blocked("MANIFEST", "upstream_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
else:
    for document in (LABELS_V1, FRAMES_PATH, CONTRACT_V1, EXPOSURE_V1, DECISION_V1, ALLOWLIST_PATH, LIBRARY_RECORD):
        shutil.copy2(document, PACKAGE / document.name)
        stage.step(phase="documents", document=document.name)
    shipped = sum(1 for artifact in RENDER_DIR.rglob("*") if artifact.is_file())
    stage.step(phase="renders", source=str(RELEASE_SCENE), shipped=shipped)
    MANIFEST = pd.DataFrame(package_manifest_rows())
    package_manifest.write_rows(ASSET_MANIFEST, MANIFEST.to_dict(orient="records"))
    SIDECARS_SHIPPED = len(list(RENDER_DIR.rglob("*.sidecar.json")))
    display(MANIFEST.head(12))
    stage.done("MEASURED", phase="pre_gate_seed", files=len(MANIFEST), mib=float(MANIFEST["bytes"].sum() / 2**20), sidecars=SIDECARS_SHIPPED, render_presets=len([d for d in RENDER_DIR.iterdir() if d.is_dir()]), license_review=PROVENANCE["license_review_status"], manifest=ASSET_MANIFEST.name)

# %% [markdown]
# ## 7. Eight-Dimension Gate
#
# ### 7.1 The Gate On The Package
#
# The same acceptance script the weeks ratified, pointed at the package rather than the run. Nothing about it is relaxed: the render floor, the binding floor and the manifest check are the ratified values, and because the deterministic report is itself a package file, the manifest is re-hashed until the row recording the report matches the report on disk, within a fail-fast ceiling of passes.

# %%
# run the acceptance gate against the packaged release until the manifest converges on its own report
TEL.set_phase("eight_dimension_gate")
stage = report.start("GATE", dimensions=len(acceptance_report.DIMENSIONS), min_renders=ACCEPTANCE_MIN_RENDERS, min_bound=ACCEPTANCE_MIN_BOUND_FRACTION, blocked=bool(CHAIN_BLOCKER))
GATE_REPORT = RUN.dir("reports") / "acceptance_report.json"
PACKAGE_GATE_REPORT = PACKAGE / GATE_REPORT.name
GATE: dict = {"green": False, "dimensions": [], "dimensions_total": 0, "dimensions_passing": 0}
DIMENSIONS = pd.DataFrame(columns=["dimension", "passed", "measured", "detail"])
GATE_GREEN = False
MANIFEST_CONVERGED = False
PROVENANCE_COMPLETE = 0
gate_code = -1
if CHAIN_BLOCKER:
    report.blocked("GATE", "upstream_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
else:
    APPEARANCE_ARGS: list[str] = []
    if APPEARANCE_GATE:
        APPEARANCE_CONFIG = appearance_audit.write_gate_config(
            RUN.dir("reports") / "appearance_gate.json", spec=APPEARANCE_SPEC, thresholds=APPEARANCE_THRESHOLDS,
            optical_classes=APPEARANCE_OPTICAL_CLASSES, faceting_classes=APPEARANCE_FACETING_CLASSES, coated_families=APPEARANCE_COATED_FAMILIES,
            shading_network=SHADING_NETWORK_JSON if SHADING_NETWORK_JSON and SHADING_NETWORK_JSON.is_file() else None,
            label_attribute=CONTRACT_LABEL_ATTRIBUTE, measured_root=MEASURED_ROOT, library_root=LIBRARY_ROOT,
        )
        RUN.register(APPEARANCE_CONFIG, role="report")
        APPEARANCE_ARGS = ["--appearance-config", str(APPEARANCE_CONFIG)]
        stage.step(phase="appearance_gate", config=APPEARANCE_CONFIG, spec=APPEARANCE_SPEC.name)
    for manifest_pass in range(1, MANIFEST_CONVERGENCE_MAX_PASSES + 1):
        MANIFEST = pd.DataFrame(package_manifest_rows())
        package_manifest.write_rows(ASSET_MANIFEST, MANIFEST.to_dict(orient="records"))
        recorded_report = MANIFEST[MANIFEST["path"] == GATE_REPORT.name]
        recorded_report_hash = str(recorded_report.iloc[0]["sha256"]) if len(recorded_report) else ""
        gate_code = acceptance_report.main([
            "--stage", str(RELEASE_SCENE), "--contract", str(PACKAGE / CONTRACT_V1.name), "--renders", str(RENDER_DIR),
            "--manifest", str(ASSET_MANIFEST), "--package-root", str(PACKAGE), "--frames-doc", str(PACKAGE / FRAMES_DOC.name),
            "--min-renders", str(ACCEPTANCE_MIN_RENDERS), "--min-bound-fraction", str(ACCEPTANCE_MIN_BOUND_FRACTION),
            "--out", str(GATE_REPORT), "--allow-fail", *APPEARANCE_ARGS,
        ])
        GATE = json.loads(GATE_REPORT.read_text(encoding="utf-8"))
        shutil.copy2(GATE_REPORT, PACKAGE_GATE_REPORT)
        current_report_hash = run.sha256_file(PACKAGE_GATE_REPORT)
        MANIFEST_CONVERGED = bool(recorded_report_hash) and recorded_report_hash == current_report_hash
        stage.step(phase="manifest_convergence", manifest_pass=manifest_pass, files=len(MANIFEST), gate_green=GATE["green"], report_listed=bool(recorded_report_hash), report_hash_matches=recorded_report_hash == current_report_hash)
        if MANIFEST_CONVERGED:
            break
    if not MANIFEST_CONVERGED:
        raise RuntimeError(f"the package manifest did not converge with its deterministic acceptance report in {MANIFEST_CONVERGENCE_MAX_PASSES} passes")
    RUN.register(ASSET_MANIFEST, role="manifest")
    RUN.register(GATE_REPORT, role="report")
    DIMENSIONS = pd.DataFrame(GATE["dimensions"])
    display(DIMENSIONS[["dimension", "passed", "measured"]])
    GATE_GREEN = bool(GATE["green"])
    PROVENANCE_COMPLETE = int(MANIFEST[list(contract_rules.MANIFEST_PROVENANCE_COLUMNS)].notna().all(axis=1).sum())
    display(MANIFEST.groupby("role").agg(files=("path", "count"), mib=("bytes", lambda s: s.sum() / 2**20), licenses=("license", "nunique")).reset_index())
    stage.done("MEASURED" if GATE_GREEN else "FAILED", dimensions=GATE["dimensions_total"], passing=GATE["dimensions_passing"], green=GATE_GREEN, exit_code=gate_code, manifest_files=len(MANIFEST), manifest_converged=MANIFEST_CONVERGED, provenance_complete=f"{PROVENANCE_COMPLETE}/{len(MANIFEST)}")

# %% [markdown]
# #### The Gate At A Glance

# %%
# chart the release gate with the measurement behind every dimension
stage = report.start("GATE FIGURE", dimensions=len(DIMENSIONS))
if not len(DIMENSIONS):
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER or 'the gate did not run'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
else:
    fig, ax = plt.subplots(figsize=(11, max(3.0, 0.55 * len(DIMENSIONS))))
    ax.barh(DIMENSIONS["dimension"], [1] * len(DIMENSIONS), color=[figures.ACCENT if p else "#ff6b6b" for p in DIMENSIONS["passed"]])
    for position, (_, row) in enumerate(DIMENSIONS.iterrows()):
        ax.text(0.02, position, f"{'PASS' if row['passed'] else 'FAIL'}  {row['measured'][:78]}", va="center", fontsize=8, color="#121212" if row["passed"] else "#e8e8e8")
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title(f"{RELEASE_NAME} release gate, {GATE['dimensions_passing']}/{GATE['dimensions_total']} dimensions green")
figures.publish(fig, RUN.dir("figures") / "release_gate.png", subject="every acceptance dimension scored against the packaged release with the measurement that decided it", sidecar={"run_id": RUN.run_id, "green": GATE_GREEN, "dimensions": GATE["dimensions"], "package": str(PACKAGE), "blocker": CHAIN_BLOCKER or None}, dpi=FIGURE_DPI)
stage.done("MEASURED" if len(DIMENSIONS) else "SKIPPED", green=GATE_GREEN, passing=GATE["dimensions_passing"])

# %% [markdown]
# ### 7.2 Render Regression Against The Golden Set
#
# GATE-10 renders the candidate once more with the golden set's own capture parameters, its views, fixed exposure per preset, sample count, frame size and buffers, and compares those renders with the golden set of the release this candidate supersedes, one regression check per lighting preset at that preset's frozen thresholds. The release renders of section 6.2 are not judged, because their exposure mode follows the target and frames captured another way differ from the golden set beyond its floor even when the scene is unchanged. A deliberate change passes only with an expected-change annotation whose region it lands in. In the same run the golden set's unannotated segment-tilt fixture must be refused, so a green verdict is never a check that cannot fail. Without a pinned golden set the criterion is blocked and publication with it.

# %%
# judge the package's renders against the pinned golden set, with the canary in the same run
TEL.set_phase("render_regression")
stage = report.start("GATE-10", golden=GOLDEN_SET_TEXT or "none", annotation=GOLDEN_ANNOTATION or "none", renders=str(RUN.dir("renders") / "regression"))
GOLDEN_GATE: dict = {}
GOLDEN_GATE_REPORT = RUN.dir("reports") / "golden_gate" / "gate_report.json"
GOLDEN_GATE_BLOCKER = CHAIN_BLOCKER or ("" if GOLDEN_SET_TEXT else f"no golden set is pinned for {TARGET} (RELEASE_GOLDEN_SET)")
if GOLDEN_GATE_BLOCKER:
    report.blocked("GATE-10", "golden_set_or_upstream_missing", detail=GOLDEN_GATE_BLOCKER)
    stage.done("BLOCKED", blocker=GOLDEN_GATE_BLOCKER)
else:
    if "current" in Path(GOLDEN_SET_TEXT).parts:
        raise ValueError(f"RELEASE_GOLDEN_SET names a current pointer ({GOLDEN_SET_TEXT}); a gate verdict is pinned to the version it was judged against")
    golden_index = json.loads((Path(GOLDEN_SET_TEXT) / "golden_index.json").read_text(encoding="utf-8"))
    missing_presets = sorted(set(golden_index["presets"]) - set(RELEASE_RENDER_META))
    if missing_presets:
        raise RuntimeError(f"the golden set's presets {missing_presets} are not among the candidate's presets {sorted(RELEASE_RENDER_META)}")
    REGRESSION_DIR = RUN.dir("renders") / "regression"
    regression_requests = {}
    for preset, entry in golden_index["presets"].items():
        calibration = RELEASE_RENDER_META[preset]["calibration"]
        regression_requests[preset] = {
            "name": f"regression_{preset}", "stage_path": RELEASE_SCENE, "views": json.loads((Path(GOLDEN_SET_TEXT) / entry["golden"] / "views.json").read_text(encoding="utf-8")),
            "out_dir": REGRESSION_DIR / preset, "log_path": RUN.dir("logs") / f"capture_regression_{preset}.log", "width": int(golden_index["width"]), "height": int(golden_index["height"]), "total_spp": int(golden_index["spp"]),
            "knobs": {**K.values(), "EXPOSURE_TONEMAP_OP": calibration["tonemap_op"], "EXPOSURE_FILM_ISO": calibration["film_iso"], "EXPOSURE_F_NUMBER": calibration["f_number"], "EXPOSURE_RESPONSIVITY": calibration["responsivity"], "EXPOSURE_SRGB_TO_GAMMA": calibration["srgb_to_gamma"]},
            "calibration_view": calibration["calibration_view"], "exposure_mode": "fixed", "exposure_time_s": float(entry["exposure_time_s"]), "annotators": REGRESSION_ANNOTATORS,
            "timeout_s": RELEASE_RENDER_TIMEOUT_S, "cache": None, "extra_flags": ["--variant-prim", LIGHTING_VARIANT_PRIM],
        }
        stage.step(preset=preset, views=len(regression_requests[preset]["views"]), exposure_time_s=entry["exposure_time_s"], spp=golden_index["spp"])
        print(f"[GATE-10 capture] preset={preset} views={len(regression_requests[preset]['views'])} exposure_time_s={entry['exposure_time_s']} spp={golden_index['spp']} out={REGRESSION_DIR / preset}", flush=True)
    REGRESSION_RESULTS = renderstage.capture_many(regression_requests, workers=RELEASE_RENDER_WORKERS)
    regression_failed = [preset for preset, result in REGRESSION_RESULTS.items() if not result.ok]
    if regression_failed:
        raise RuntimeError(f"GATE-10 regression captures did not complete for {regression_failed}; see {RUN.dir('logs')}/capture_regression_*.log")
    GOLDEN_GATE = golden_gate.gate(Path(GOLDEN_SET_TEXT), REGRESSION_DIR, GOLDEN_GATE_REPORT.parent, annotation=GOLDEN_ANNOTATION or None)
    RUN.register(GOLDEN_GATE_REPORT, role="report")
    display(pd.DataFrame([{"preset": preset, **{k: v for k, v in row.items() if k != "report"}} for preset, row in GOLDEN_GATE["presets"].items()]))
    stage.done("MEASURED" if GOLDEN_GATE["passed"] else "FAILED", passed=GOLDEN_GATE["passed"], canary_refused=GOLDEN_GATE["canary"]["refused"], exposure_mismatch=",".join(GOLDEN_GATE["exposure_mismatch"]) or "none")
GOLDEN_GATE_PASSED = bool(GOLDEN_GATE.get("passed"))
print(f"[GATE-10] passed={GOLDEN_GATE_PASSED} golden={GOLDEN_SET_TEXT or 'none'} presets={ {p: r['passed'] for p, r in GOLDEN_GATE.get('presets', {}).items()} } canary_refused={GOLDEN_GATE.get('canary', {}).get('refused')} blocker={GOLDEN_GATE_BLOCKER or 'none'} report={GOLDEN_GATE_REPORT}")

# %% [markdown]
# ## 8. Publication
#
# ### 8.1 Promotion On Green Only & The Stable Pointer
#
# Promotion is the one step that must not be advisory. A red report leaves the publish root untouched and says which dimension stopped it. On green, the package is staged in the shared-asset custody layout, `<group>/<deliverable>/versions/<version>/`, under this attempt's workspace. Every provenance path that names this attempt is rewritten to the record `tools/seal_attempts.py` seals it into, and every path into a private checkout is rewritten to the commit. The manifest is re-hashed, the reproduction record is written, and the custody scan must come back without a defect. Then every manifest row is re-hashed at its staged path, the gate is re-run against the staged tree, and the stable pointer is written beside the versions folder and opened to prove it composes the same meshes. Nothing here writes to `/data/shared/assets`: a member submits the staged version with `jwst-asset-publish request`, and the administrator approves it. A test run does not stage at all.

# %%
# stage the package in the custody layout on a green report, rewrite private provenance, write the reproduction record, scan, verify every byte, and write the stable pointer
TEL.set_phase("publication")
stage = report.start("PUBLISH", destination=ASSETS_ROOT, green=GATE_GREEN, gated=PUBLISH_ON_GREEN_ONLY, enabled=PUBLISH_ENABLED, pointer=RELEASE_POINTER_NAME, group=RELEASE_GROUP, deliverable=RELEASE_DELIVERABLE, version=RELEASE_VERSION)
DELIVERABLE_DIR = ASSETS_ROOT / RELEASE_GROUP / RELEASE_DELIVERABLE
PUBLISHED_AT = DELIVERABLE_DIR / "versions" / RELEASE_VERSION
POINTER = DELIVERABLE_DIR / RELEASE_POINTER_NAME
SEALED_RECORD = PUBLICATION_RECORDS_ROOT / ATTEMPT["study"] / ATTEMPT["attempt_id"]
SCAN_LOG = RUN.dir("logs") / "publication_scan.log"
REWRITES: list[dict] = []
SCAN_CLEAN = False
PUBLISHED = False
POINTER_MESHES = -1
DEPLOY_GATE_REPORT = RUN.dir("reports") / "deployed_acceptance_report.json"
DEPLOY_GATE_GREEN = False
if CHAIN_BLOCKER:
    report.blocked("PUBLISH", "upstream_absent", detail=CHAIN_BLOCKER)
elif not PUBLISH_ENABLED:
    report.blocked("PUBLISH", "publish_disabled_in_this_mode", run_mode=K.run_mode, destination=str(PUBLISHED_AT))
elif PUBLISH_ON_GREEN_ONLY and not GATE_GREEN:
    blocking = [row["dimension"] for _, row in DIMENSIONS.iterrows() if not row["passed"]]
    report.blocked("PUBLISH", "gate_not_green", dimensions_failing=",".join(blocking), destination=str(PUBLISHED_AT))
elif not GOLDEN_GATE_PASSED:
    report.blocked("PUBLISH", "render_regression_not_passed", detail=GOLDEN_GATE_BLOCKER or f"GATE-10 refused the renders, see {GOLDEN_GATE_REPORT}", destination=str(PUBLISHED_AT))
elif not LOOKDEV_STANDS:
    report.blocked("PUBLISH", "lookdev_not_standing", run=LOOKDEV_STANDING.get("run_id", "none"), green=LOOKDEV_STANDING.get("green"), layers_matched=LOOKDEV_STANDING.get("layers_matched"), approved=LOOKDEV_STANDING.get("approved"), detail=LOOKDEV_BLOCKER or "none")
else:
    if GIT["state"] != "clean" or len(GIT["commit"]) != 40:
        raise RuntimeError(f"the reproduction record names a commit, so the gate must run from a clean checkout; worktree={GIT['state']} commit={GIT['commit']}")
    publication.stage_version(PACKAGE, ASSETS_ROOT, group=RELEASE_GROUP, deliverable=RELEASE_DELIVERABLE, version=RELEASE_VERSION)
    stage.step(phase="staged", destination=str(PUBLISHED_AT))
    # this attempt's paths become the sealed record's; any private checkout path, or the published root a seal wrote for one, becomes the commit it ran
    REWRITES = publication.rewrite_tree(PUBLISHED_AT, [(str(ATTEMPT_ROOT), str(SEALED_RECORD / "attempt"))], max_bytes=PUBLICATION_TEXT_MAX_BYTES,
                                        patterns=[(publication.clone_pattern(TEAM_ROOT.name), f"git:{GIT['commit']}:{TEAM_ROOT.name}/"),
                                                  (publication.published_root_pattern(str(PUBLISHED_PACKAGE_ROOT), [str(PUBLICATION_RECORDS_ROOT.relative_to(PUBLISHED_PACKAGE_ROOT)).split("/")[0]]), f"git:{GIT['commit']}:{TEAM_ROOT.name}/")])
    stage.step(phase="rewrote_provenance", files=len(REWRITES), replacements=sum(r["replacements"] for r in REWRITES), record=str(SEALED_RECORD))
    remaining = publication.private_mentions(PUBLISHED_AT, max_bytes=PUBLICATION_TEXT_MAX_BYTES)
    if remaining:
        raise RuntimeError(f"the staged version still names {len(remaining)} private paths after the rewrite, first {remaining[:3]}")
    refreshed = publication.refresh_manifest(PUBLISHED_AT, ASSET_MANIFEST.name)
    stage.step(phase="manifest_refreshed", rows_changed=refreshed)
    shared_inputs = sorted({*publication.shared_dependencies(PUBLISHED_AT / RELEASE_SCENE.name, str(DATA_ROOT.parent) + "/"),
                            *[Path(p) for p in (REFERENCE_STAGE, SHADING_NETWORK_JSON) if str(p) and Path(p).is_file() and Path(p).is_relative_to(DATA_ROOT.parent)]})
    publication.write_reproduce(
        PUBLISHED_AT, repository=PUBLICATION_REPOSITORY, commit=GIT["commit"],
        entry_point=(f"git-temu clone && cd jwst_inspect/{TEAM_ROOT.name} && git checkout {GIT['commit']} && "
                     f"ROOT=$(python tools/allocate_attempt.py --study {ATTEMPT['study']} --experiment {ATTEMPT['experiment']} | tail -1) && "
                     f"DT_ATTEMPT_ROOT=\"$ROOT\" DT_TARGET={TARGET} DT_RELEASE_NAME={RELEASE_NAME} sbatch --comment=\"$(jwst-gpu-plan comment <plan.json>)\" sbatch/run_pipeline.sbatch"),
        environment=f"kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; Isaac Sim container {PUBLICATION_CONTAINER}; Python {platform.python_version()}",
        run_record=str(SEALED_RECORD), inputs=shared_inputs,
        note=f"built by attempt {ATTEMPT['attempt_id']} ({ATTEMPT['experiment']}); gate run {RUN.run_id}; slurm job {os.environ.get('SLURM_JOB_ID', 'absent')}; the run record is the attempt sealed by tools/seal_attempts.py before the request")
    publication.add_manifest_row(PUBLISHED_AT, ASSET_MANIFEST.name, publication.REPRODUCE, role="root", source=f"written by run {RUN.run_id} from commit {GIT['commit']}",
                                 license="project documentation, no upstream licence", retrieved_at_utc=run.utc_stamp(),
                                 intended_use="the commit, clean-clone command, environment, pinned inputs and sealed run record the custody gate reads before accepting this version")
    stage.step(phase="reproduce_written", inputs=len(shared_inputs), commit=GIT["commit"][:12])
    if PUBLICATION_SCAN:
        scanner = shutil.which("jwst-asset-publish")
        if not scanner:
            raise RuntimeError("jwst-asset-publish is not on PATH, so the staged version cannot be scanned; set DT_PUBLICATION_SCAN=0 only where the custody tool does not exist")
        scan = subprocess.run([scanner, "scan", str(PUBLISHED_AT)], capture_output=True, text=True)
        SCAN_LOG.write_text(scan.stdout + scan.stderr, encoding="utf-8")
        RUN.register(SCAN_LOG, role="log")
        defects = [line for line in (scan.stdout + scan.stderr).splitlines() if " DEFECT " in f" {line} " or " REFUSE " in f" {line} "]
        SCAN_CLEAN = scan.returncode == 0 and not defects
        stage.step(phase="custody_scan", clean=SCAN_CLEAN, defects=len(defects), log=str(SCAN_LOG))
        if not SCAN_CLEAN:
            raise RuntimeError(f"the custody scan found {len(defects)} defect(s) in the staged version, first {defects[:3]}; log {SCAN_LOG}")
    PUBLISHED = True
    stage.step(phase="promoted", destination=str(PUBLISHED_AT))
    POINTER.unlink(missing_ok=True)
    pointer_stage = Usd.Stage.CreateNew(str(POINTER))
    UsdGeom.SetStageUpAxis(pointer_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(pointer_stage, CONTRACT_METERS_PER_UNIT)
    pointer_world = UsdGeom.Xform.Define(pointer_stage, "/World")
    pointer_stage.SetDefaultPrim(pointer_world.GetPrim())
    pointer_stage.GetRootLayer().subLayerPaths = [f"./versions/{RELEASE_VERSION}/{RELEASE_NAME}.usda"]
    pointer_stage.GetRootLayer().customLayerData = {"release": RELEASE_NAME, "published_by_run": RUN.run_id, "gate_report": str(PUBLISHED_AT / GATE_REPORT.name)}
    pointer_stage.GetRootLayer().Save()
    pointer_check = Usd.Stage.Open(str(POINTER))
    POINTER_MESHES = sum(1 for p in pointer_check.Traverse() if UsdGeom.Mesh(p))
    stage.step(phase="pointer", path=str(POINTER), meshes=POINTER_MESHES, release_meshes=RELEASE_MESHES)
    if POINTER_MESHES != RELEASE_MESHES:
        raise RuntimeError(f"the pointer composes {POINTER_MESHES} meshes against {RELEASE_MESHES} in the package scene")
# every staged row matches the staged manifest, and a file the rewrite left alone still matches the package byte for byte
REWRITTEN = {row["path"] for row in REWRITES}
PACKAGE_SHA = dict(zip(MANIFEST["path"], MANIFEST["sha256"], strict=True))
STAGED_MANIFEST = pd.read_csv(PUBLISHED_AT / ASSET_MANIFEST.name) if PUBLISHED else pd.DataFrame(columns=["path", "sha256"])
VERIFY = pd.DataFrame([
    {"path": row["path"], "deployed": (PUBLISHED_AT / row["path"]).exists(), "rewritten": row["path"] in REWRITTEN,
     "identical": (PUBLISHED_AT / row["path"]).exists() and run.sha256_file(PUBLISHED_AT / row["path"]) == row["sha256"]
     and (row["path"] in REWRITTEN or row["path"] not in PACKAGE_SHA or PACKAGE_SHA[row["path"]] == row["sha256"])}
    for _, row in STAGED_MANIFEST.iterrows()
]) if PUBLISHED else pd.DataFrame(columns=["path", "deployed", "rewritten", "identical"])
if PUBLISHED:
    deploy_gate_code = acceptance_report.main([
        "--stage", str(PUBLISHED_AT / RELEASE_SCENE.name), "--contract", str(PUBLISHED_AT / CONTRACT_V1.name), "--renders", str(PUBLISHED_AT / "validation_renders"),
        "--manifest", str(PUBLISHED_AT / ASSET_MANIFEST.name), "--package-root", str(PUBLISHED_AT), "--frames-doc", str(PUBLISHED_AT / FRAMES_DOC.name),
        "--min-renders", str(ACCEPTANCE_MIN_RENDERS), "--min-bound-fraction", str(ACCEPTANCE_MIN_BOUND_FRACTION),
        "--out", str(DEPLOY_GATE_REPORT),
    ])
    DEPLOY_GATE = json.loads(DEPLOY_GATE_REPORT.read_text(encoding="utf-8"))
    DEPLOY_GATE_GREEN = deploy_gate_code == 0 and bool(DEPLOY_GATE["green"])
    RUN.register(DEPLOY_GATE_REPORT, role="report")
DEPLOY_VERIFIED = bool(len(VERIFY)) and bool(VERIFY["identical"].all()) and DEPLOY_GATE_GREEN and (SCAN_CLEAN or not PUBLICATION_SCAN)
display(VERIFY.head(12) if len(VERIFY) else pd.DataFrame([{"published": False, "reason": CHAIN_BLOCKER or ("publishing is disabled in this mode" if not PUBLISH_ENABLED else "the gate was not green, so the publish root was left untouched")}]))
stage.done("MEASURED" if PUBLISHED and DEPLOY_VERIFIED else ("FAILED" if PUBLISHED else ("SKIPPED" if not PUBLISH_ENABLED else "BLOCKED")), published=PUBLISHED, verified=DEPLOY_VERIFIED, files=len(VERIFY), rewritten=len(REWRITTEN), scan_clean=SCAN_CLEAN, deployed_gate_green=DEPLOY_GATE_GREEN, pointer_meshes=POINTER_MESHES, destination=str(PUBLISHED_AT))

# %% [markdown]
# ### 8.2 The Named Checks On The Staged Release
#
# The eight dimensions judge the package on its own. A consumer meets it through its target adapter, its telemetry schema, its fault truth, its mission frames and its provenance, so each of those is judged under its own name, with what was expected, what was measured, the threshold and the status on every line. The checks read the staged version, because that is the tree a consumer receives: its provenance has been rewritten to the sealed record, and the mission contract and the frame calibration are compared against its root by bytes. Where nothing was staged the package is judged so the lines are still shown, and the criterion stays unmeasured.

# %%
# run every named check on the staged release and show each line with its expected value, measurement, threshold and status
TEL.set_phase("named_checks")
NAMED_SUBJECT = PUBLISHED_AT if PUBLISHED else PACKAGE
stage = report.start("NAMED CHECKS", subject=NAMED_SUBJECT, staged=PUBLISHED, frame_graph=NAMED_CHECK_FRAME_GRAPH, anomaly_scenes=NAMED_CHECK_ANOMALY_SCENES or "none", blocked=bool(CHAIN_BLOCKER))
NAMED_REPORT = RUN.dir("reports") / "named_checks.json"
NAMED: dict = {"green": False, "checks": [], "checks_total": 0, "checks_passing": 0, "checks_not_judged": []}
NAMED_LINES = pd.DataFrame(columns=["check", "status", "expected", "measured", "threshold"])
if CHAIN_BLOCKER:
    report.blocked("NAMED CHECKS", "upstream_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
else:
    named_code = named_checks.main([
        "--target", TARGET, "--package", str(NAMED_SUBJECT), "--root", str(TEAM_ROOT), "--frame-graph", str(NAMED_CHECK_FRAME_GRAPH),
        *(["--anomaly-scenes", str(NAMED_CHECK_ANOMALY_SCENES)] if NAMED_CHECK_ANOMALY_SCENES else []),
        *(["--published-as", str(CUSTODY_ASSETS_ROOT / RELEASE_GROUP / RELEASE_DELIVERABLE / "versions" / RELEASE_VERSION)] if PUBLISHED else []), "--out", str(NAMED_REPORT), "--allow-fail",
    ])
    NAMED = json.loads(NAMED_REPORT.read_text(encoding="utf-8"))
    RUN.register(NAMED_REPORT, role="report")
    display(pd.DataFrame([{"check": check["check"], "status": check["status"], "lines": check["rows_total"], "failing": len(check["rows_failing"])} for check in NAMED["checks"]]))
    NAMED_LINES = pd.DataFrame([line for check in NAMED["checks"] for line in check["rows"]])
    display(NAMED_LINES[NAMED_LINES["status"] != "PASS"][["check", "status", "expected", "measured", "threshold"]])
    stage.done("MEASURED" if NAMED["green"] else "FAILED", green=NAMED["green"], passing=f"{NAMED['checks_passing']}/{NAMED['checks_total']}", not_judged=",".join(NAMED["checks_not_judged"]) or "none", lines=len(NAMED_LINES), exit_code=named_code, staged=PUBLISHED)
NAMED_GREEN = bool(NAMED["green"])

# %% [markdown]
# ## 9. Downstream Consumability
#
# ### 9.1 Opening The Package As A Consumer
#
# Open the package the way a consumer would, from its own root layer with no knowledge of this run, and confirm it composes, that every active mesh carries the label a sampling script reads, and that the zones the episode needs are present in the right order.

# %%
# open the package as a consumer would and measure what a downstream smoke needs from it
TEL.set_phase("downstream_consumability")
stage = report.start("CONSUMABILITY", frames=CONSUMABILITY_SAMPLE_FRAMES, source=str(PUBLISHED_AT if PUBLISHED else PACKAGE), blocked=bool(CHAIN_BLOCKER))
CONSUMER_ROOT = PUBLISHED_AT if PUBLISHED else PACKAGE
CONSUMER_SCENE = CONSUMER_ROOT / f"{RELEASE_NAME}.usda"
CONSUMABLE = False
ZONES: dict = {}
classes: list[str] = []
if CHAIN_BLOCKER:
    report.blocked("CONSUMABILITY", "upstream_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
else:
    consumer_stage = Usd.Stage.Open(str(CONSUMER_SCENE))
    OPENS = consumer_stage is not None
    prims = list(consumer_stage.Traverse()) if OPENS else []
    meshes = [p for p in prims if UsdGeom.Mesh(p)]
    labelled = [p for p in meshes if p.GetAttribute(CONTRACT_LABEL_ATTRIBUTE) and p.GetAttribute(CONTRACT_LABEL_ATTRIBUTE).Get()]
    classes = sorted({str(p.GetAttribute(CONTRACT_LABEL_ATTRIBUTE).Get()) for p in labelled})
    ZONES = scripted_episode.read_zones(CONSUMER_SCENE, zones_scope="/World/Zones", keepout_prim="KeepOutShell", standoff_prim="StandoffShell", corridor_prim="ApproachCorridor", world_prim="/World", centre_exclude=("Zones", "Environment", "Looks"), relative_tolerance=1e-3)
    CONSUMABLE = OPENS and bool(labelled) and len(labelled) == len(meshes) and ZONES["keepout_m"] < ZONES["standoff_m"] < ZONES["corridor_m"]
    display(pd.DataFrame([{"opens": OPENS, "prims": len(prims), "meshes": len(meshes), "labelled_meshes": len(labelled), "classes": len(classes), "keepout_m": ZONES["keepout_m"], "standoff_m": ZONES["standoff_m"], "corridor_m": ZONES["corridor_m"], "target_centre": ", ".join(f"{c:.3f}" for c in ZONES["target_centre"]), "consumable": CONSUMABLE}]).T.rename(columns={0: "value"}))
    stage.done("VALIDATED" if CONSUMABLE else "FAILED", opens=OPENS, meshes=len(meshes), labelled=len(labelled), classes=len(classes), consumable=CONSUMABLE)

# %% [markdown]
# ### 9.2 The Labelled Sample Against The Benchmark Schema
#
# Render the frames a Benchmark smoke asks for along a scripted approach from the corridor to the standoff shell and an orbit at standoff, under the lighting preset's calibrated exposure, with RGB, depth, semantic and instance masks and tight boxes. Where the calibration, the schema or the allocation cannot carry the render, the lane blocks with its deficit rather than shrinking the sample.

# %%
# render the labelled sample along a scripted trajectory under the calibrated exposure, or record why it could not run
stage = report.start("SAMPLE RENDER", frames=CONSUMABILITY_SAMPLE_FRAMES, preset=SAMPLE_PRESET, px=f"{SAMPLE_WIDTH}x{SAMPLE_HEIGHT}", total_spp=SAMPLE_TOTAL_SPP, required_mib=SAMPLE_REQUIRED_MIB)
PRESET_CAL = EXPOSURE_CAL["presets"].get(SAMPLE_PRESET) or {}
SAMPLE_BLOCKER = CHAIN_BLOCKER
if not SAMPLE_BLOCKER and not SCHEMA_PRESENT:
    SAMPLE_BLOCKER = f"the Benchmark schema is absent at {BENCHMARK_SCHEMA}"
if not SAMPLE_BLOCKER and not PRESET_CAL:
    SAMPLE_BLOCKER = f"preset {SAMPLE_PRESET!r} carries no calibration in {EXPOSURE_V1.name}; calibrated presets are {sorted(EXPOSURE_CAL['presets'])}"
SAMPLE_RENDER_DIR = RUN.dir("renders") / "sample"
SAMPLE_CAPTURE = None
SAMPLE_VIEWS: list[dict] = []
if not SAMPLE_BLOCKER:
    SAMPLE_SCENE = RUN.dir("usd") / f"scene_sample_{SAMPLE_PRESET}.usda"
    sample_stage = Usd.Stage.CreateNew(str(SAMPLE_SCENE))
    UsdGeom.SetStageUpAxis(sample_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(sample_stage, CONTRACT_METERS_PER_UNIT)
    sample_stage.GetRootLayer().subLayerPaths = [str(CONSUMER_SCENE)]
    sample_stage.OverridePrim("/World/Environment").GetVariantSet("lighting").SetVariantSelection(SAMPLE_PRESET)
    sample_stage.SetDefaultPrim(sample_stage.GetPrimAtPath("/World"))
    sample_stage.GetRootLayer().Save()
    SAMPLE_VIEWS = benchmark_sample.trajectory_views(
        CONSUMABILITY_SAMPLE_FRAMES, standoff_m=ZONES["standoff_m"], keepout_m=ZONES["keepout_m"], corridor_m=ZONES["corridor_m"], target_centre=ZONES["target_centre"],
        start_radius_m=SAMPLE_START_RADIUS_FRACTION * ZONES["corridor_m"], elevation_deg=SAMPLE_ELEVATION_DEG, azimuth_start_deg=SAMPLE_AZIMUTH_START_DEG, azimuth_sweep_deg=SAMPLE_AZIMUTH_SWEEP_DEG, frame_dt_s=SAMPLE_FRAME_DT_S,
    )
    display(pd.DataFrame(SAMPLE_VIEWS))
    try:
        allocation.require(GRANTED, SAMPLE_REQUIRED_MIB, what=f"the {CONSUMABILITY_SAMPLE_FRAMES}-frame labelled sample at {SAMPLE_WIDTH}x{SAMPLE_HEIGHT}")
    except allocation.AllocationError as exc:
        SAMPLE_BLOCKER = str(exc)
LIGHTING_PRESET_SPECS = yaml.safe_load(LIGHTING_PRESETS.read_text(encoding="utf-8"))
SAMPLE_PRESET_SPEC = LIGHTING_PRESET_SPECS["presets"][SAMPLE_PRESET]
SAMPLE_PRESET_CATEGORY = render_category.validate_render_category(SAMPLE_PRESET_SPEC["category"])
if SAMPLE_PRESET_CATEGORY != SAMPLE_RENDER_CATEGORY:
    raise ValueError(f"sample preset {SAMPLE_PRESET!r} is {SAMPLE_PRESET_CATEGORY!r}, but SAMPLE_RENDER_CATEGORY is {SAMPLE_RENDER_CATEGORY!r}")
MISSION_POLICY_BASE = {
    "render_category": "mission_physics",
    "gallery_fill_intensity": 0.0,
    "variant": None,
    "view_exposure_override": None,
    "exposure": {"scope": "set"},
}
MISSION_POLICY_FIXTURES = {
    "gallery_fill": {**MISSION_POLICY_BASE, "gallery_fill_intensity": 0.1},
    "sun_variant": {**MISSION_POLICY_BASE, "variant": {"set": "validationSun", "selection": "view_1"}},
    "per_view_exposure": {**MISSION_POLICY_BASE, "view_exposure_override": "ev"},
    "non_mission_preset": {**MISSION_POLICY_BASE, "variant": {"set": "lighting", "selection": "grazing_relief"}},
}
MISSION_POLICY_FIXTURE_RESULTS = {}
for fixture_name, fixture in MISSION_POLICY_FIXTURES.items():
    try:
        render_category.validate_mission_physics_sidecar(fixture, LIGHTING_PRESET_SPECS)
    except ValueError as exc:
        MISSION_POLICY_FIXTURE_RESULTS[fixture_name] = True
        stage.step(fixture=fixture_name, rejected=True, reason=str(exc))
    else:
        MISSION_POLICY_FIXTURE_RESULTS[fixture_name] = False
        stage.step(fixture=fixture_name, rejected=False)
SAMPLE_POLICY_FIXTURES_PASS = all(MISSION_POLICY_FIXTURE_RESULTS.values())
if not SAMPLE_POLICY_FIXTURES_PASS:
    raise AssertionError(f"mission render gate accepted broken fixtures: {MISSION_POLICY_FIXTURE_RESULTS}")
SAMPLE_POLICY_CLEAN = False
if SAMPLE_BLOCKER:
    report.blocked("SAMPLE RENDER", "input_or_allocation_missing", required_mib=SAMPLE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=SAMPLE_BLOCKER)
else:
    sample_knobs = {**K.values(), "EXPOSURE_TONEMAP_OP": PRESET_CAL["tonemap_op"], "EXPOSURE_FILM_ISO": PRESET_CAL["film_iso"], "EXPOSURE_F_NUMBER": PRESET_CAL["f_number"], "EXPOSURE_RESPONSIVITY": PRESET_CAL["responsivity"], "EXPOSURE_SRGB_TO_GAMMA": PRESET_CAL["srgb_to_gamma"]}
    # a release metered on its own scene renders the sample at the exposure its own release set chose for this preset
    SAMPLE_EXPOSURE_S = float(PRESET_CAL["exposure_time_s"])
    if RELEASE_EXPOSURE_MODE == "ladder":
        released = sorted((RENDER_DIR / SAMPLE_PRESET).glob("*.sidecar.json"))
        if not released:
            raise RuntimeError(f"RELEASE_EXPOSURE_MODE is ladder but the release set rendered no {SAMPLE_PRESET} sidecar under {RENDER_DIR / SAMPLE_PRESET} to take the sample exposure from")
        SAMPLE_EXPOSURE_S = float(json.loads(released[0].read_text(encoding="utf-8"))["exposure"]["exposure_time_s"])
    print(f"[SAMPLE exposure] preset={SAMPLE_PRESET} mode={RELEASE_EXPOSURE_MODE} exposure_time_s={SAMPLE_EXPOSURE_S:.4g} validation_calibration_s={float(PRESET_CAL['exposure_time_s']):.4g}", flush=True)
    result = renderstage.capture(
        name="benchmark_sample", stage_path=SAMPLE_SCENE, views=[{**v, "tag": SAMPLE_PRESET} for v in SAMPLE_VIEWS], out_dir=SAMPLE_RENDER_DIR, log_path=RUN.dir("logs") / "capture_sample.log",
        width=SAMPLE_WIDTH, height=SAMPLE_HEIGHT, total_spp=SAMPLE_TOTAL_SPP, knobs=sample_knobs, exposure_mode="fixed", exposure_time_s=SAMPLE_EXPOSURE_S, render_category=SAMPLE_RENDER_CATEGORY,
        annotators="rgb,distance_to_camera,semantic_segmentation,instance_segmentation,bounding_box_2d_tight", require_semantic_classes=SAMPLE_REQUIRE_SEMANTIC_CLASSES, max_unlabelled_fraction=MAX_UNLABELLED_FRACTION, timeout_s=SAMPLE_TIMEOUT_S, cache=CACHE,
    )
    if result.ok:
        SAMPLE_CAPTURE = result.report
    else:
        report.blocked("SAMPLE RENDER", "container_step_failed", detail=result.reason, log=str(result.log_path))
SAMPLE_RENDERED = SAMPLE_CAPTURE is not None and SAMPLE_CAPTURE.get("views", 0) == CONSUMABILITY_SAMPLE_FRAMES
stage.done("RENDERED" if SAMPLE_RENDERED else "BLOCKED", frames=SAMPLE_CAPTURE.get("views", 0) if SAMPLE_CAPTURE else 0, expected=CONSUMABILITY_SAMPLE_FRAMES, exposure_time_s=SAMPLE_EXPOSURE_S if SAMPLE_CAPTURE else PRESET_CAL.get("exposure_time_s"), blocker=SAMPLE_BLOCKER or "none")

# %% [markdown]
# #### Export & Validation

# %%
# export the rendered frames in the Benchmark schema and validate every field of every frame against it
stage = report.start("SAMPLE EXPORT", rendered=SAMPLE_RENDERED, schema=BENCHMARK_SCHEMA.name, task=SAMPLE_TASK_LABEL)
SAMPLE_DIR = RUN.dir("sample") / f"{RELEASE_NAME}_{SAMPLE_PRESET}"
SAMPLE_VALID = False
SAMPLE_VALIDATION = pd.DataFrame(columns=["frame", "field", "present", "dtype_ok", "shape_ok", "keys_ok", "pass", "detail"])
if not SAMPLE_RENDERED:
    report.blocked("SAMPLE EXPORT", "nothing_rendered", detail=SAMPLE_BLOCKER or "the capture step did not produce the full frame set")
    stage.done("BLOCKED", blocker=SAMPLE_BLOCKER or "capture incomplete")
else:
    SCHEMA = json.loads(BENCHMARK_SCHEMA.read_text(encoding="utf-8"))
    # the schema's gold_roughness key is the Benchmark team's published field name; it carries whichever family the target binds to its mirror class
    mirror_rows = library_rows(SEGMENT_SEMANTIC_CLASS)
    if len(mirror_rows) > 1:
        raise ValueError(f"the material library binds {len(mirror_rows)} families to the mirror class {SEGMENT_SEMANTIC_CLASS!r} ({', '.join(mirror_rows['material'])}); the sample metadata carries one mirror roughness")
    if not len(mirror_rows):
        raise ValueError(f"the material library names no family for the mirror class {SEGMENT_SEMANTIC_CLASS!r}; classes present: {sorted(LIBRARY['applies_to_class'])}")
    for index, sample_view in enumerate(SAMPLE_VIEWS, start=1):
        sidecar_path = SAMPLE_RENDER_DIR / f"{sample_view['name']}.sidecar.json"
        render_category.validate_mission_physics_sidecar(json.loads(sidecar_path.read_text(encoding="utf-8")), LIGHTING_PRESET_SPECS)
        stage.step(frame=f"{index}/{len(SAMPLE_VIEWS)}", view=sample_view["name"], mission_physics=True)
    SAMPLE_POLICY_CLEAN = True
    gold = mirror_rows.iloc[0]
    preset_spec = SAMPLE_PRESET_SPEC
    environment_stage = Usd.Stage.Open(str(ENVIRONMENT_LAYER))
    sun_intensity = float(UsdLux.DistantLight(environment_stage.GetPrimAtPath("/World/Environment/Sun")).GetIntensityAttr().Get())
    EPISODE_META = benchmark_sample.export_sample(
        SAMPLE_RENDER_DIR, SAMPLE_CAPTURE, SAMPLE_DIR, schema=SCHEMA,
        episode={"episode_id": f"{RELEASE_NAME}_{SAMPLE_PRESET}_{RUN.run_id}", "seed": run.PROJECT_SEED, "scene_usd": str(CONSUMER_SCENE), "scene_sha256": run.sha256_file(CONSUMER_SCENE)},
        preset={"variant": SAMPLE_PRESET, "sun_intensity": sun_intensity, "sun_azimuth_deg": preset_spec["sun_azimuth_deg"], "sun_elevation_deg": preset_spec["sun_elevation_deg"], "dome_intensity": preset_spec["dome_intensity_scale"]},
        material={"gold_roughness": float(gold["roughness"]), "specular_scale": SAMPLE_SPECULAR_SCALE},
        task_label=SAMPLE_TASK_LABEL, frame_dt_s=SAMPLE_FRAME_DT_S, zones=ZONES, image_tag=renderstage.image_identity(), code_sha=run.tree_digest(sorted((TEAM_ROOT / "src").rglob("*.py"))),
        class_ids={name: int(spec["id"]) for name, spec in LABELS["classes"].items()},
    )
    SAMPLE_VALIDATION = benchmark_sample.validate_sample(SAMPLE_DIR, SCHEMA)
    display(SAMPLE_VALIDATION[["frame", "field", "pass", "detail"]])
    SAMPLE_VALID = bool(SAMPLE_VALIDATION["pass"].all()) and int(EPISODE_META["num_frames"]) == CONSUMABILITY_SAMPLE_FRAMES and SAMPLE_POLICY_CLEAN and SAMPLE_POLICY_FIXTURES_PASS
    LOADED_SAMPLE = [renders.load_view(SAMPLE_RENDER_DIR, v["name"]) for v in SAMPLE_VIEWS]
    fig = montage.grid_figure(LOADED_SAMPLE, kinds=("rgb", "depth", "semantic", "instance"), max_views=len(LOADED_SAMPLE), title=f"Labelled sample, {len(LOADED_SAMPLE)} frames along the approach under preset {SAMPLE_PRESET}")
    figures.publish(fig, RUN.dir("figures") / "benchmark_sample.png", subject="every frame of the labelled sample with its depth, semantic mask and instance mask, exported in the Benchmark schema", sidecar={"run_id": RUN.run_id, "frames": [v["name"] for v in SAMPLE_VIEWS], "episode": {k: v for k, v in EPISODE_META.items() if k != "frames"}, "validation_pass": SAMPLE_VALID}, dpi=FIGURE_DPI)
    stage.done("VALIDATED" if SAMPLE_VALID else "FAILED", valid=SAMPLE_VALID, rows=len(SAMPLE_VALIDATION), failing_rows=int((~SAMPLE_VALIDATION["pass"].fillna(True)).sum()) if len(SAMPLE_VALIDATION) else 0, sample_dir=str(SAMPLE_DIR))

# %% [markdown]
# ### 9.3 The Scripted Episode
#
# One scripted inspection episode adapted from the Autonomous team's frozen controller runs against the published scene: the zone radii are read off the scene's own spheres, the target centre off its composed bound, an abort trigger is injected at a known step, and the episode passes only with no keep-out entry, speed under the limit and the abort fired where it was injected. The record carries the executing user, the scene hash, the frames counted from the labelled sample, and empty slots for the other teams' own runs.

# %%
# run the scripted episode against the published scene and write the downstream record
stage = report.start("EPISODE", scene=CONSUMER_SCENE.name, steps=EPISODE_STEPS, seed=EPISODE_SEED, abort_inject_step=EPISODE_ABORT_INJECT_STEP, abort_fraction=EPISODE_ABORT_FRACTION, frames_required=CONSUMABILITY_SAMPLE_FRAMES)
DOWNSTREAM: dict = {"episodes": []}
EPISODES = pd.DataFrame(columns=["pass", "coverage_fraction", "abort_fired_step", "keepout_entries"])
BENCHMARK_SAMPLE_FRAMES = 0
AUTONOMOUS_EPISODES = 0
EPISODE_PASS = False
DOWNSTREAM_RECORDED = False
episode_code = -1
if CHAIN_BLOCKER:
    report.blocked("EPISODE", "upstream_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
else:
    episode_argv = [
        "--scene", str(CONSUMER_SCENE), "--episodes", "1", "--steps", str(EPISODE_STEPS), "--seed", str(EPISODE_SEED),
        "--abort-inject-step", str(EPISODE_ABORT_INJECT_STEP), "--abort-fraction", str(EPISODE_ABORT_FRACTION),
        "--out", str(DOWNSTREAM_RECORDS), "--executed-by", EXECUTED_BY, "--frames-required", str(CONSUMABILITY_SAMPLE_FRAMES),
    ]
    if SAMPLE_RENDERED:
        episode_argv += ["--frames-dir", str(SAMPLE_RENDER_DIR)]
    episode_code = scripted_episode.main(episode_argv)
    DOWNSTREAM = json.loads(DOWNSTREAM_RECORDS.read_text(encoding="utf-8"))
    RUN.register(DOWNSTREAM_RECORDS, role="interface")
    EPISODES = pd.DataFrame([{k: v for k, v in e.items() if k != "trace"} for e in DOWNSTREAM["episodes"]])
    display(EPISODES)
    BENCHMARK_SAMPLE_FRAMES = int(DOWNSTREAM.get("benchmark_labelled_frames", 0))
    AUTONOMOUS_EPISODES = int(DOWNSTREAM.get("autonomous_scripted_episodes", 0))
    EPISODE_PASS = bool(DOWNSTREAM.get("all_episodes_pass"))
    DOWNSTREAM_RECORDED = EPISODE_PASS and AUTONOMOUS_EPISODES >= 1 and SAMPLE_VALID and BENCHMARK_SAMPLE_FRAMES >= CONSUMABILITY_SAMPLE_FRAMES
    stage.done("MEASURED" if DOWNSTREAM_RECORDED else ("BLOCKED" if not SAMPLE_RENDERED else "FAILED"), episodes=AUTONOMOUS_EPISODES, episodes_pass=EPISODE_PASS, frames=BENCHMARK_SAMPLE_FRAMES, abort_fired=EPISODES.iloc[0]["abort_fired_step"] if len(EPISODES) else None, keepout_entries=int(EPISODES.iloc[0]["keepout_entries"]) if len(EPISODES) else None, exit_code=episode_code, record=DOWNSTREAM_RECORDS.name)

# %% [markdown]
# #### The Episode & The Sample At A Glance

# %%
# chart the episode trace and the sample validation outcome
stage = report.start("EPISODE FIGURE", episodes=len(EPISODES))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
if len(EPISODES):
    trace = pd.DataFrame(DOWNSTREAM["episodes"][0]["trace"])
    axes[0].plot(trace["step"], trace["distance_m"], label="distance to target centre")
    axes[0].axhline(ZONES["keepout_m"], color="#ff6b6b", linestyle="--", label=f"keep-out {ZONES['keepout_m']:.1f} m")
    axes[0].axhline(ZONES["standoff_m"], color=figures.ACCENT, linestyle="--", label=f"standoff {ZONES['standoff_m']:.1f} m")
    axes[0].axhline(ZONES["corridor_m"], color="#e5c07b", linestyle=":", label=f"corridor {ZONES['corridor_m']:.1f} m")
    if DOWNSTREAM["episodes"][0].get("abort_fired_step") is not None:
        axes[0].axvline(DOWNSTREAM["episodes"][0]["abort_fired_step"], color="#ff6b6b", linestyle=":", label=f"abort fired at {DOWNSTREAM['episodes'][0]['abort_fired_step']}")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("metres")
    axes[0].set_title(f"Scripted episode, pass={EPISODES.iloc[0]['pass']}, coverage {EPISODES.iloc[0]['coverage_fraction']:.3f}")
    axes[0].legend(fontsize=7)
else:
    axes[0].text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER or 'no episode ran'}", ha="center", va="center", transform=axes[0].transAxes, color="#e5c07b")
if len(SAMPLE_VALIDATION):
    by_field = SAMPLE_VALIDATION.groupby("field")["pass"].apply(lambda s: float(s.fillna(True).mean())).sort_values()
    axes[1].barh(by_field.index, by_field.values, color=[figures.ACCENT if v == 1.0 else "#ff6b6b" for v in by_field.values])
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("fraction of frames passing")
    axes[1].set_title(f"Sample validation against the Benchmark schema, valid={SAMPLE_VALID}")
else:
    axes[1].text(0.5, 0.5, f"nothing to show:\n{SAMPLE_BLOCKER or 'no sample rendered'}", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
fig.suptitle("Downstream consumability exercised by this team on the published package")
figures.publish(fig, RUN.dir("figures") / "downstream_smoke.png", subject="the scripted episode's distance trace against the zones with the abort, and the per-field validation of the labelled sample against the Benchmark schema", sidecar={"run_id": RUN.run_id, "episode": {k: v for k, v in (DOWNSTREAM["episodes"][0] if DOWNSTREAM.get("episodes") else {}).items() if k != "trace"}, "zones": {k: ZONES[k] for k in ("keepout_m", "standoff_m", "corridor_m")} if ZONES else {}, "sample_valid": SAMPLE_VALID}, dpi=FIGURE_DPI)
stage.done("MEASURED", episodes=len(EPISODES), sample_rows=len(SAMPLE_VALIDATION))

# %% [markdown]
# ## 10. Glare Consistency
#
# ### 10.1 Per-Class Highlights From The Real Masks
#
# Glare is measured where it is, on the release renders, per class from the renderer's own semantic masks: the mean, the highlight fraction and the clipped fraction of the gold segments against the aluminium-coated classes across every preset. Where the target declares a certified package, the candidate's exposure-free gold-to-aluminium ratio is paired render by render with the certified package rendered in this job at the same cameras and exposure, under the configured estimator and tolerance; the certified package's repeat must lie within the same tolerance, so a noisier instrument fails the check rather than widening it, and every shipped sidecar must name the packaged root. The sealed baseline record, when declared, is paired and reported beside. The diffuse reflectance ratio stays as context. The record names the reviewers present and the executing user. A release that changes appearance on purpose declares the change in a record that names the release, the certified baseline, the decision and the classes it touches; a shift beyond tolerance then passes as that change only while the certified package's own repeat holds, and the measured shift is written into the review record.

# %%
# measure per-class highlight statistics on the release renders and check the gold-to-aluminium ratio against the measured reflectances
TEL.set_phase("glare_consistency")
stage = report.start("GLARE", renders_root=str(RENDER_DIR), numerator=",".join(GLARE_NUMERATOR_CLASSES), denominator=",".join(GLARE_DENOMINATOR_CLASSES), tol_stops=GLARE_RATIO_TOL_STOPS)
SIDECAR_PATHS = sorted(RENDER_DIR.rglob("*.sidecar.json")) if RENDER_DIR.is_dir() else []
LINEAR_VALID = all(json.loads(p.read_text(encoding="utf-8"))["exposure"]["tonemap_op"] == 1 for p in SIDECAR_PATHS) if SIDECAR_PATHS else False
per_class_rows: list[dict] = []
render_rows: list[dict] = []
expected_ratio = None
RATIO: dict = {"within_tol": None, "reason": CHAIN_BLOCKER or "no renders"}
GLARE_CONSISTENT = False
GLARE_RECORDED = False
GLARE_VERDICT_GATED = K.run_mode == "full"
REVIEWERS = GLARE_REVIEWERS or [EXECUTED_BY]
RENDER_PROVENANCE: dict = {"shipped": 0, "foreign": []}


def render_class_rows(root: Path, label: str) -> tuple[list[dict], list[dict], list[str]]:
    """Per-class statistics, per-render rows and the rendered stage of every sidecar under one render root."""
    class_rows, rows, stages = [], [], []
    paths = sorted(root.rglob("*.sidecar.json"))
    linear = all(json.loads(p.read_text(encoding="utf-8"))["exposure"]["tonemap_op"] == 1 for p in paths) if paths else False
    for index, sidecar_path in enumerate(paths, start=1):
        view = renders.load_view(sidecar_path.parent, sidecar_path.name.replace(".sidecar.json", ""))
        labels = ((view["labels"] or {}).get("annotators") or {}).get("semantic_segmentation") or {}
        stats = glare.class_highlight_stats(view["arrays"]["rgb"], view["arrays"]["semantic_segmentation"], labels.get("idToLabels", {}), highlight_level=GLARE_HIGHLIGHT_LEVEL, linear_valid=linear)
        name = f"{sidecar_path.parent.name}/{view['name']}"
        class_rows.extend({"render": name, **row} for row in stats)
        rows.append({"render": name, "preset": sidecar_path.parent.name, "view": view["name"], "classes": len(stats), "sidecar": str(sidecar_path), "exposure_time_s": view["sidecar"]["exposure"]["exposure_time_s"]})
        stages.append(str(view["sidecar"]["stage"]))
        if index % max(1, len(paths) // 6) == 0 or index == len(paths):
            stage.step(arm=label, render=index, of=len(paths), view=view["name"], classes=len(stats))
    return class_rows, rows, stages


if CHAIN_BLOCKER:
    report.blocked("GLARE", "upstream_absent", detail=CHAIN_BLOCKER)
    stage.done("BLOCKED", blocker=CHAIN_BLOCKER)
else:
    per_class_rows, render_rows, shipped_stages = render_class_rows(RENDER_DIR, "release")
    # a shipped frame counts only if it was rendered from the root this package ships
    RENDER_PROVENANCE = {"package_root": str(RELEASE_SCENE), "package_root_sha256": run.sha256_file(RELEASE_SCENE), "shipped": len(shipped_stages), "foreign": sorted({s for s in shipped_stages if Path(s).resolve() != RELEASE_SCENE.resolve()})}
    BASELINE_ARM_ROWS: dict[str, list[dict]] = {}
    BASELINE_RENDER_ROWS: dict[str, list[dict]] = {}
    for arm in ("baseline", "baseline_repeat") if GLARE_BASELINE_PACKAGE is not None else ():
        arm_rows, BASELINE_RENDER_ROWS[arm], arm_stages = render_class_rows(RUN.dir("renders") / arm, arm)
        foreign = sorted({s for s in arm_stages if Path(s).resolve() != GLARE_BASELINE_PACKAGE.resolve()})
        if foreign or not arm_stages:
            raise RuntimeError(f"the {arm} arm carries {len(arm_stages)} frames and {len(foreign)} rendered from another stage ({foreign[:2]}); the pairing would not compare the certified package")
        BASELINE_ARM_ROWS[arm] = arm_rows
    print(f"[GLARE provenance] shipped={RENDER_PROVENANCE['shipped']} foreign={len(RENDER_PROVENANCE['foreign'])} package_sha256={RENDER_PROVENANCE['package_root_sha256'][:16]} baseline_arms={','.join(f'{k}:{len(v)}' for k, v in BASELINE_ARM_ROWS.items()) or 'none'}")
    PER_CLASS = pd.DataFrame(per_class_rows)
    if len(PER_CLASS):
        display(PER_CLASS.groupby("class").agg(pixels=("pixels", "sum"), mean_display=("mean_display", "mean"), p99=("p99", "mean"), clipped_fraction=("clipped_fraction", "mean"), highlight_fraction=("highlight_fraction", "mean")).reset_index())
        # the diffuse reflectance ratio stays reported as context; specular metals do not gate on it
        numerator_reflectance = library_rows(GLARE_NUMERATOR_CLASSES)["reflectance"].astype(float).mean()
        denominator_reflectance = library_rows(GLARE_DENOMINATOR_CLASSES)["reflectance"].astype(float).mean()
        expected_ratio = float(numerator_reflectance / denominator_reflectance)
        CONTEXT_RATIO = glare.reflectance_ratio_check(per_class_rows, {"gold": GLARE_NUMERATOR_CLASSES, "aluminium": GLARE_DENOMINATOR_CLASSES}, expected_ratio, tolerance_stops=GLARE_RATIO_TOL_STOPS)
        # both estimators are exposure-free; the knob names the one that gates and the other is reported beside it
        GLARE_GROUPS = {"gold": GLARE_NUMERATOR_CLASSES, "aluminium": GLARE_DENOMINATOR_CLASSES}
        GLARE_KW = {"unlit_floor": GLARE_UNLIT_QUANTA * glare.linear_quantum(), "min_group_pixels": GLARE_MIN_GROUP_PIXELS, "min_pairs_per_stratum": GLARE_MIN_PAIRS_PER_STRATUM}


        def estimate(candidate_rows: list[dict], baseline_rows: list[dict]) -> dict:
            """Both estimators on one pairing, the configured one first."""
            return {
                "median_per_render_ratio": glare.baseline_ratio_check(candidate_rows, GLARE_GROUPS, baseline_rows, tolerance_stops=GLARE_RATIO_TOL_STOPS),
                "stratified_paired_log2": glare.stratified_ratio_check(candidate_rows, GLARE_GROUPS, baseline_rows, tolerance_stops=GLARE_RATIO_TOL_STOPS, **GLARE_KW),
            }


        def brief(estimates: dict) -> dict:
            """The headline fields of each estimator result."""
            return {name: {k: est.get(k) for k in ("measured", "expected", "log2_error", "worst_stratum", "within_tol")} for name, est in estimates.items()}


        RECORD_ESTIMATES = {}
        if GLARE_BASELINE_RECORD is not None:
            if not GLARE_BASELINE_RECORD.is_file():
                raise FileNotFoundError(f"GLARE_BASELINE_RECORD {GLARE_BASELINE_RECORD} does not exist; the target layer names a record that must be present")
            RECORD_ESTIMATES = estimate(per_class_rows, json.loads(GLARE_BASELINE_RECORD.read_text(encoding="utf-8")).get("per_class", []))
        if GLARE_BASELINE_PACKAGE is not None:
            estimates = estimate(per_class_rows, BASELINE_ARM_ROWS["baseline"])
            NOISE = glare.stratified_ratio_check(BASELINE_ARM_ROWS["baseline_repeat"], GLARE_GROUPS, BASELINE_ARM_ROWS["baseline"], tolerance_stops=GLARE_RATIO_TOL_STOPS, **GLARE_KW)
            RATIO = dict(estimates[GLARE_ESTIMATOR])
            RATIO["estimator"] = GLARE_ESTIMATOR
            RATIO["baseline"] = {"kind": "certified_package_rendered_in_job", **BASELINE_FIXITY}
            RATIO["repeat_noise"] = {k: NOISE.get(k) for k in ("log2_error", "worst_stratum", "within_tol", "strata_measurable", "strata")}
            RATIO["reported_beside"] = {"package": brief({k: v for k, v in estimates.items() if k != GLARE_ESTIMATOR}), "sealed_record": {"record": str(GLARE_BASELINE_RECORD), **brief(RECORD_ESTIMATES)} if RECORD_ESTIMATES else None}
            # the candidate, the instrument's own repeat and the provenance of every shipped frame must all hold
            RATIO["within_tol"] = None if RATIO.get("within_tol") is None else bool(RATIO["within_tol"] and NOISE.get("within_tol") and not RENDER_PROVENANCE["foreign"])
            if RATIO["within_tol"] is None and GLARE_UNMEASURED_FRAME_EQUIVALENCE:
                # no lit stratum measures a ratio; frames equal to the certified baseline's within its repeat carry that baseline's ratio exactly
                EQUIVALENCE = glare.frame_equivalence(RENDER_DIR, RUN.dir("renders") / "baseline", RUN.dir("renders") / "baseline_repeat", xp=thinfilm.array_module(bool(GRANTED.device_uuids)))
                RATIO["frame_equivalence"] = EQUIVALENCE
                RATIO["verdict_basis"] = "frame_equivalence"
                RATIO["within_tol"] = bool(EQUIVALENCE["within"] and not RENDER_PROVENANCE["foreign"])
                print(f"[GLARE frame equivalence] frames={EQUIVALENCE['frames']} identical={EQUIVALENCE['identical']} missing={len(EQUIVALENCE['missing'])} candidate_max_abs={EQUIVALENCE['candidate_max_abs']} repeat_max_abs={EQUIVALENCE['repeat_max_abs']} within={EQUIVALENCE['within']} device={bool(GRANTED.device_uuids)}")
            print(f"[GLARE package] estimator={GLARE_ESTIMATOR} tolerance_stops={GLARE_RATIO_TOL_STOPS} candidate_log2={estimates[GLARE_ESTIMATOR].get('log2_error')} candidate_within={estimates[GLARE_ESTIMATOR].get('within_tol')} repeat_log2={NOISE.get('log2_error')} repeat_within={NOISE.get('within_tol')} foreign_frames={len(RENDER_PROVENANCE['foreign'])} sealed_record={brief(RECORD_ESTIMATES).get(GLARE_ESTIMATOR) if RECORD_ESTIMATES else 'undeclared'}")
        elif RECORD_ESTIMATES:
            RATIO = dict(RECORD_ESTIMATES[GLARE_ESTIMATOR])
            RATIO["estimator"] = GLARE_ESTIMATOR
            RATIO["baseline"] = {"kind": "sealed_record", "record": str(GLARE_BASELINE_RECORD), "sha256": run.sha256_file(GLARE_BASELINE_RECORD)}
            RATIO["reported_beside"] = brief({k: v for k, v in RECORD_ESTIMATES.items() if k != GLARE_ESTIMATOR})
            RATIO["within_tol"] = None if RATIO.get("within_tol") is None else bool(RATIO["within_tol"] and not RENDER_PROVENANCE["foreign"])
            print(f"[GLARE record] estimator={GLARE_ESTIMATOR} tolerance_stops={GLARE_RATIO_TOL_STOPS} log2_error={RATIO.get('log2_error')} within_tol={RATIO['within_tol']} foreign_frames={len(RENDER_PROVENANCE['foreign'])}")
        else:
            RATIO = {"within_tol": None, "measured": None, "expected": None, "estimator": GLARE_ESTIMATOR, "reason": f"the {TARGET} target layer declares neither GLARE_BASELINE_PACKAGE nor GLARE_BASELINE_RECORD; the first certified release for this target ratifies one"}
        RATIO["render_provenance"] = RENDER_PROVENANCE
        RATIO["diffuse_reflectance_context"] = {k: CONTEXT_RATIO.get(k) for k in ("measured", "expected", "log2_error")}
        display(pd.DataFrame([{k: v for k, v in RATIO.items() if k not in ("per_render", "pairs", "strata")}]).T.rename(columns={0: "value"}))
        if RATIO.get("strata"):
            display(pd.DataFrame(RATIO["strata"]))
    GLARE_CONSISTENT = bool(RATIO.get("within_tol"))
    GLARE_MEASURABLE = RATIO.get("within_tol") is not None
    # a declared change stands in for consistency only where the instrument's own repeat holds and the change touches the ratio
    EXPECTED_CHANGE = None
    if GLARE_EXPECTED_CHANGE is not None and GLARE_MEASURABLE and not GLARE_CONSISTENT:
        EXPECTED_CHANGE = {"record": str(GLARE_EXPECTED_CHANGE), "sha256": run.sha256_file(GLARE_EXPECTED_CHANGE), "tolerance_stops": GLARE_RATIO_TOL_STOPS,
                           **glare.expected_change(yaml.safe_load(GLARE_EXPECTED_CHANGE.read_text(encoding="utf-8")), release=RELEASE_NAME, baseline_package=GLARE_BASELINE_PACKAGE,
                                                   groups=[*GLARE_NUMERATOR_CLASSES, *GLARE_DENOMINATOR_CLASSES], ratio=RATIO, foreign_frames=len(RENDER_PROVENANCE["foreign"]))}
        RATIO["expected_change"] = EXPECTED_CHANGE
        if EXPECTED_CHANGE["accepted"]:
            RATIO["verdict_basis"] = "expected_change"
            GLARE_CONSISTENT = True
        print(f"[GLARE expected change] record={GLARE_EXPECTED_CHANGE.name} decision={EXPECTED_CHANGE['decision']} classes_in_ratio={','.join(EXPECTED_CHANGE['classes_in_ratio'])} measured_log2={EXPECTED_CHANGE['measured_log2_shift']} repeat_log2={EXPECTED_CHANGE['repeat_log2']} tolerance_stops={GLARE_RATIO_TOL_STOPS} accepted={EXPECTED_CHANGE['accepted']} problems={EXPECTED_CHANGE['problems'] or 'none'}")
    GLARE_RECORD = glare.record_glare_review(GLARE_REVIEW_RECORD, renders=render_rows, per_class=per_class_rows, ratio=RATIO, reviewers=REVIEWERS, executed_by=EXECUTED_BY, scene_sha256=run.sha256_file(RELEASE_SCENE), tonemap_op=EXPOSURE_TONEMAP_OP, linear_valid=LINEAR_VALID)
    RUN.register(GLARE_REVIEW_RECORD, role="interface")
    # the certified package's own measurement in this job, reproducible from its digest, the container identity and this commit
    BASELINE_PACKAGE_RECORD = None
    if GLARE_BASELINE_PACKAGE is not None and BASELINE_ARM_ROWS:
        BASELINE_PACKAGE_RECORD = RUN.dir("interface") / "glare_baseline_package_record.json"
        BASELINE_RATIO = {"within_tol": (RATIO.get("repeat_noise") or {}).get("within_tol"), "kind": "certified_package_measured_in_job", "package": BASELINE_FIXITY, "image": renderstage.image_identity(), "code": GIT, "repeat_noise": RATIO.get("repeat_noise"), "tolerance_stops": GLARE_RATIO_TOL_STOPS, "verdict_basis": RATIO.get("verdict_basis", "estimator")}
        if BASELINE_RATIO["within_tol"] is None and RATIO.get("frame_equivalence"):
            # where the estimator measures nothing, the package's own repeat is read frame by frame, as the gate's verdict is
            EQ = RATIO["frame_equivalence"]
            BASELINE_RATIO["frame_equivalence_repeat"] = {"frames": EQ["frames"], "missing": len(EQ["missing"]), "repeat_identical": sum(1 for row in EQ["per_render"] if row["repeat_max_abs"] == 0.0), "repeat_max_abs": EQ["repeat_max_abs"]}
            BASELINE_RATIO["within_tol"] = bool(EQ["frames"]) and not EQ["missing"] and all(row["repeat_max_abs"] is not None for row in EQ["per_render"])
        glare.record_glare_review(BASELINE_PACKAGE_RECORD, renders=BASELINE_RENDER_ROWS["baseline"], per_class=BASELINE_ARM_ROWS["baseline"], ratio=BASELINE_RATIO, reviewers=REVIEWERS, executed_by=EXECUTED_BY, scene_sha256=BASELINE_FIXITY["sha256"], tonemap_op=EXPOSURE_TONEMAP_OP, linear_valid=LINEAR_VALID)
        RUN.register(BASELINE_PACKAGE_RECORD, role="interface")
        print(f"[GLARE baseline record] path={BASELINE_PACKAGE_RECORD} renders={len(BASELINE_RENDER_ROWS['baseline'])} package_sha256={BASELINE_FIXITY['sha256'][:16]} basis={BASELINE_RATIO['verdict_basis']} within_tol={BASELINE_RATIO['within_tol']} repeat={BASELINE_RATIO.get('frame_equivalence_repeat') or BASELINE_RATIO.get('repeat_noise', {})} image={Path(renderstage.image_identity().split(':', 1)[0]).name}")
    # a view-conditioned luminance ratio is measurable only on the full render pool against a certified baseline;
    # the reduced test pool runs the same instrument on real masks and records, and the verdict gates in full mode
    # a declared baseline makes the verdict required, so an unmeasurable ratio fails the gate rather than passing on the per-class rows (G1-06)
    GLARE_BASELINE_DECLARED = GLARE_BASELINE_PACKAGE is not None or GLARE_BASELINE_RECORD is not None
    GLARE_VERDICT_GATED = K.run_mode == "full" and (GLARE_MEASURABLE or GLARE_BASELINE_DECLARED)
    GLARE_RECORDED = len(REVIEWERS) >= GLARE_REVIEWERS_MIN and bool(render_rows) and glare.gate_verdict(full_mode=K.run_mode == "full", measurable=GLARE_MEASURABLE, consistent=GLARE_CONSISTENT, baseline_declared=GLARE_BASELINE_DECLARED, per_class_recorded=bool(per_class_rows))
    stage.done("MEASURED" if GLARE_RECORDED else ("BLOCKED" if not render_rows else "FAILED"), renders=len(render_rows), classes=int(PER_CLASS["class"].nunique()) if len(PER_CLASS) else 0, linear_valid=LINEAR_VALID, estimator=RATIO.get("estimator", "unmeasured"), expected=RATIO.get("expected"), measured=RATIO.get("measured"), within_tol=RATIO.get("within_tol"), reviewers=",".join(REVIEWERS), record=GLARE_REVIEW_RECORD.name)

# %% [markdown]
# #### The Measurement At A Glance

# %%
# chart the per-class highlight statistics and the ratio against the measured reflectances
PER_CLASS = pd.DataFrame(per_class_rows)
stage = report.start("GLARE FIGURE", classes=int(PER_CLASS["class"].nunique()) if len(PER_CLASS) else 0)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
if len(PER_CLASS):
    summary = PER_CLASS.groupby("class").agg(mean_display=("mean_display", "mean"), highlight_fraction=("highlight_fraction", "mean"), clipped_fraction=("clipped_fraction", "mean")).sort_values("mean_display")
    positions = np.arange(len(summary))
    axes[0].barh(positions - 0.25, summary["mean_display"], height=0.25, label="mean display luma")
    axes[0].barh(positions, summary["highlight_fraction"], height=0.25, label=f"highlight fraction (>{GLARE_HIGHLIGHT_LEVEL})")
    axes[0].barh(positions + 0.25, summary["clipped_fraction"], height=0.25, label="clipped fraction")
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(summary.index, fontsize=8)
    axes[0].set_xlabel("fraction")
    axes[0].set_title(f"Per-class highlights over {len(render_rows)} release renders")
    axes[0].legend(fontsize=7)
    if RATIO.get("strata"):
        strata = [st for st in RATIO["strata"] if st["measurable"]]
        axes[1].bar([st["stratum"] for st in strata], [st["median_log2_diff"] for st in strata], color=[figures.ACCENT if st["within_tol"] else "#ff6b6b" for st in strata])
        axes[1].axhspan(-GLARE_RATIO_TOL_STOPS, GLARE_RATIO_TOL_STOPS, alpha=0.15, color=figures.ACCENT, label=f"tolerance {GLARE_RATIO_TOL_STOPS:.2e} stop(s)")
        axes[1].set_ylabel("median paired log2 ratio against the certified record")
        axes[1].set_title(f"Per-preset glare against the certified record, within_tol={GLARE_CONSISTENT}")
        axes[1].legend(fontsize=8)
    elif RATIO.get("measured") is not None and expected_ratio:
        axes[1].bar(["measured", "expected"], [RATIO["measured"], expected_ratio], color=[figures.ACCENT if GLARE_CONSISTENT else "#ff6b6b", "#e5c07b"])
        axes[1].axhspan(expected_ratio / 2**GLARE_RATIO_TOL_STOPS, expected_ratio * 2**GLARE_RATIO_TOL_STOPS, alpha=0.15, color=figures.ACCENT, label=f"tolerance {GLARE_RATIO_TOL_STOPS} stop(s)")
        axes[1].set_ylabel("gold / aluminium mean linear luminance")
        axes[1].set_title(f"Ratio consistency, log2 error {RATIO.get('log2_error', float('nan')):.2f}, within_tol={GLARE_CONSISTENT}")
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, f"nothing to show:\n{RATIO.get('reason', 'ratio not measured')}", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
else:
    axes[0].text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER or 'no release renders with masks'}", ha="center", va="center", transform=axes[0].transAxes, color="#e5c07b")
    axes[1].text(0.5, 0.5, f"nothing to show:\n{CHAIN_BLOCKER or 'no release renders with masks'}", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
fig.suptitle("Glare consistency on the release renders, measured on the renderer's own masks")
figures.publish(fig, RUN.dir("figures") / "glare_consistency.png", subject="per-class mean, highlight and clipped fractions on the release renders, and the gold-to-aluminium luminance ratio against the measured reflectance ratio", sidecar={"run_id": RUN.run_id, "ratio": RATIO, "expected_ratio": expected_ratio, "per_class": per_class_rows, "reviewers": REVIEWERS}, dpi=FIGURE_DPI)
stage.done("MEASURED", consistent=GLARE_CONSISTENT, renders=len(render_rows))

# %% [markdown]
# ## 11. Assembly Animation
#
# ### 11.1 Steps From The Published Rebuild Stages
#
# The animation shows the observatory itself being built. The release's own semantic classes order the build: one cumulative deactivation overlay per class, authored against the composed package, so each step enables the classes assembled so far and hides the rest. The configured order leads with the mirror segments, then the secondary structure, the sunshield, the bus and the appendages, and any remaining scene classes append alphabetically. The lane blocks rather than fails while the upstream full run has not published the rebuild stages the animation composes over.

# %%
# group the release's meshes by semantic class and author one cumulative deactivation overlay per assembly step
TEL.set_phase("assembly_animation")
REBUILD_INTERFACE_DIR = UPSTREAM["rebuild_stages_dir"]
stage = report.start("ASSEMBLY STEPS", scene=CONSUMER_SCENE.name, order=",".join(ASSEMBLY_CLASS_ORDER), rebuild_interface=str(REBUILD_INTERFACE_DIR))
ASSEMBLY_DIR = RUN.dir("usd") / "assembly"
ASSEMBLY_OVERLAY_DIR = ASSEMBLY_DIR / "overlays"
ASSEMBLY_STEPS_REPORT = RUN.dir("reports") / "assembly_steps.json"
ASSEMBLY_STEPS: dict = {"steps": []}
ASSEMBLY_BLOCKER = ""
if CHAIN_BLOCKER:
    ASSEMBLY_BLOCKER = CHAIN_BLOCKER
elif REBUILD_INTERFACE_DIR is None or not ((REBUILD_INTERFACE_DIR / "rebuild_stages_config.json").is_file() and (REBUILD_INTERFACE_DIR / "rebuild_stages.json").is_file()):
    ASSEMBLY_BLOCKER = "the rebuild stages are not published by a green validation_renders_v1 full run, and the animation composes over their layer stacks"
elif not CONSUMABLE:
    ASSEMBLY_BLOCKER = f"the package at {CONSUMER_SCENE} is not consumable, so its semantic classes cannot order the assembly"
if ASSEMBLY_BLOCKER:
    report.blocked("ASSEMBLY STEPS", "upstream_absent", detail=ASSEMBLY_BLOCKER)
else:
    steps_code = assembly_steps.main(["--scene", str(CONSUMER_SCENE), "--order", ",".join(ASSEMBLY_CLASS_ORDER), "--out-dir", str(ASSEMBLY_OVERLAY_DIR), "--report", str(ASSEMBLY_STEPS_REPORT), "--label-attribute", CONTRACT_LABEL_ATTRIBUTE])
    if steps_code != 0:
        raise RuntimeError(f"assembly_steps exited {steps_code}; the overlay set is incomplete")
    ASSEMBLY_STEPS = json.loads(ASSEMBLY_STEPS_REPORT.read_text(encoding="utf-8"))
    RUN.register(ASSEMBLY_STEPS_REPORT, role="report")
    for row in ASSEMBLY_STEPS["steps"]:
        stage.step(step=row["step"], semantic_class=row["class"], meshes_enabled=row["meshes_enabled"])
    display(pd.DataFrame(ASSEMBLY_STEPS["steps"]))
stage.done("AUTHORED" if ASSEMBLY_STEPS["steps"] else "BLOCKED", steps=len(ASSEMBLY_STEPS["steps"]), classes=len(ASSEMBLY_STEPS.get("classes", {})), meshes=ASSEMBLY_STEPS.get("total_meshes", 0), blocker=ASSEMBLY_BLOCKER or "none")

# %% [markdown]
# ### 11.2 The Frame Variant Set
#
# Each component step composes its deactivation overlay, strongest, over the unshaded hierarchy stage the rebuild interface published, so geometry appears piece by piece before any shading; the published materials, textures, semantics and physics stages then follow unchanged, ending on the final lit release. The same program that authored the upstream variant set authors these frames as a variant set and verifies every selection recomposes, and every frame's active mesh count must equal the count predicted from the class grouping.

# %%
# author one root per animation frame and the variant set switching between them, then check every count against its prediction
stage = report.start("ASSEMBLY FRAMES", variant_set=ASSEMBLY_VARIANT_SET, base=ASSEMBLY_BASE_STAGE, tails=",".join(ASSEMBLY_TAIL_STAGES))
ASSEMBLY_REPORT_PATH = RUN.dir("reports") / "assembly_stages.json"
ASSEMBLY_VARIANT_LAYER = ASSEMBLY_DIR / "assembly_stages.usda"
ASSEMBLY: dict = {"stages": [], "variant_checks": []}
ASSEMBLY_SEQUENCE: list[dict] = []
ASSEMBLY_MESHES_BY_FRAME: dict[str, int] = {}
ASSEMBLY_AT_BAR = False
assembly_code = -1
if ASSEMBLY_BLOCKER:
    report.blocked("ASSEMBLY FRAMES", "upstream_absent", detail=ASSEMBLY_BLOCKER)
else:
    rebuild_config = json.loads((REBUILD_INTERFACE_DIR / "rebuild_stages_config.json").read_text(encoding="utf-8"))
    rebuild_report = json.loads((REBUILD_INTERFACE_DIR / "rebuild_stages.json").read_text(encoding="utf-8"))
    stage_config = {item["name"]: item for item in rebuild_config["stages"]}
    stage_measured = {row["stage"]: row for row in rebuild_report["stages"]}
    missing_stages = [name for name in (ASSEMBLY_BASE_STAGE, *ASSEMBLY_TAIL_STAGES) if name not in stage_config or name not in stage_measured]
    if missing_stages:
        raise ValueError(f"stages {missing_stages} are absent from the published rebuild interface {REBUILD_INTERFACE_DIR}; published stages are {sorted(stage_config)}")
    base_stage = stage_config[ASSEMBLY_BASE_STAGE]
    expected_meshes: dict[str, int] = {}
    for row in ASSEMBLY_STEPS["steps"]:
        frame = f"step_{row['step']:02d}_{row['class']}"
        ASSEMBLY_SEQUENCE.append({"name": frame, "source": base_stage.get("source"), "sublayers": [str(ASSEMBLY_OVERLAY_DIR / row["overlay"]), *base_stage["sublayers"]], "note": f"components through {row['class']} on the unshaded hierarchy"})
        expected_meshes[frame] = int(row["meshes_enabled"])
        stage.step(frame=frame, meshes_expected=expected_meshes[frame])
    for name in ASSEMBLY_TAIL_STAGES:
        ASSEMBLY_SEQUENCE.append({"name": name, "source": stage_config[name].get("source"), "sublayers": list(stage_config[name]["sublayers"]), "note": stage_config[name]["note"]})
        expected_meshes[name] = int(stage_measured[name]["meshes_active"])
        stage.step(frame=name, meshes_expected=expected_meshes[name])
    ASSEMBLY_CONFIG = RUN.write_json(RUN.dir("reports") / "assembly_stages_config.json", {"schema": rebuild_stages.SCHEMA, "variant_set": ASSEMBLY_VARIANT_SET, "default_variant": ASSEMBLY_SEQUENCE[-1]["name"], "stages": ASSEMBLY_SEQUENCE}, role="config")
    assembly_code = rebuild_stages.main(["--config", str(ASSEMBLY_CONFIG), "--out-dir", str(ASSEMBLY_DIR), "--variant-layer", ASSEMBLY_VARIANT_LAYER.name, "--up-axis", CONTRACT_UP_AXIS, "--meters-per-unit", str(CONTRACT_METERS_PER_UNIT), "--report", str(ASSEMBLY_REPORT_PATH)])
    ASSEMBLY = json.loads(ASSEMBLY_REPORT_PATH.read_text(encoding="utf-8"))
    RUN.register(ASSEMBLY_REPORT_PATH, role="report")
    RUN.register(ASSEMBLY_VARIANT_LAYER, role="usd")
    ASSEMBLY_MESHES_BY_FRAME = {row["stage"]: int(row["meshes_active"]) for row in ASSEMBLY["stages"]}
    frame_table = pd.DataFrame([{"frame": row["stage"], "meshes_active": row["meshes_active"], "meshes_expected": expected_meshes[row["stage"]], "matches": int(row["meshes_active"]) == expected_meshes[row["stage"]], "radius_m": row["radius_m"], "root": row["root"]} for row in ASSEMBLY["stages"]])
    display(frame_table)
    counts_match = bool(frame_table["matches"].all())
    ASSEMBLY_AT_BAR = assembly_code == 0 and bool(ASSEMBLY["passed"]) and counts_match
    if not ASSEMBLY_AT_BAR:
        ASSEMBLY_BLOCKER = f"the {ASSEMBLY_VARIANT_SET} variant set is not at bar: exit_code={assembly_code} passed={ASSEMBLY.get('passed')} count_mismatches={frame_table[~frame_table['matches']]['frame'].tolist() or 'none'}"
stage.done("BLOCKED" if not ASSEMBLY_SEQUENCE else ("AUTHORED" if ASSEMBLY_AT_BAR else "FAILED"), frames=len(ASSEMBLY_SEQUENCE), variant_checks=sum(1 for c in ASSEMBLY["variant_checks"] if c["matches"]), of=len(ASSEMBLY["variant_checks"]), layer=ASSEMBLY_VARIANT_LAYER.name, exit_code=assembly_code, blocker=ASSEMBLY_BLOCKER or "none")

# %% [markdown]
# ### 11.3 Rendering The Frames
#
# Every frame renders through one canonical rig camera at one resolution in a single container session, the variant set switching between frames. The final frame calibrates the exposure with the shared ladder and every other frame holds that time, so an early unshaded step reads dark or bright as a property of that stage rather than of the metering. Annotators stay at rgb and depth with the semantic gate off, because the component steps compose the unlabelled hierarchy.

# %%
# render every frame in one session, the exposure calibrated on the final frame and held for the rest
stage = report.start("ASSEMBLY RENDERS", frames=len(ASSEMBLY_SEQUENCE), view=ASSEMBLY_VIEW, px=f"{ASSEMBLY_WIDTH}x{ASSEMBLY_HEIGHT}", total_spp=ASSEMBLY_TOTAL_SPP, required_mib=ASSEMBLY_REQUIRED_MIB)
ASSEMBLY_RENDER_DIR = RUN.dir("renders") / "assembly"
ASSEMBLY_FRAME_NAMES = [item["name"] for item in ASSEMBLY_SEQUENCE]
ASSEMBLY_CAPTURE = None
ASSEMBLY_EXPOSURE_S = float("nan")
if ASSEMBLY_BLOCKER:
    report.blocked("ASSEMBLY RENDERS", "assembly_not_at_bar", detail=ASSEMBLY_BLOCKER)
else:
    try:
        allocation.require(GRANTED, ASSEMBLY_REQUIRED_MIB, what=f"the {len(ASSEMBLY_FRAME_NAMES)}-frame assembly animation at {ASSEMBLY_WIDTH}x{ASSEMBLY_HEIGHT}")
    except allocation.AllocationError as exc:
        ASSEMBLY_BLOCKER = str(exc)
        report.blocked("ASSEMBLY RENDERS", "allocation_insufficient", required_mib=ASSEMBLY_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=ASSEMBLY_BLOCKER)
if not ASSEMBLY_BLOCKER:
    assembly_rig_view = renderstage.rig_views(CAMERA_RIG_VIEWS, names=(ASSEMBLY_VIEW,))[0]
    ASSEMBLY_FRAME_VIEWS = [{**assembly_rig_view, "name": frame, "tag": frame, "variant": {"set": ASSEMBLY_VARIANT_SET, "selection": frame}} for frame in ASSEMBLY_FRAME_NAMES]
    result = renderstage.capture(
        name="assembly_animation", stage_path=ASSEMBLY_VARIANT_LAYER, render_category=ASSEMBLY_RENDER_CATEGORY, views=ASSEMBLY_FRAME_VIEWS, out_dir=ASSEMBLY_RENDER_DIR, log_path=RUN.dir("logs") / "capture_assembly.log",
        width=ASSEMBLY_WIDTH, height=ASSEMBLY_HEIGHT, total_spp=ASSEMBLY_TOTAL_SPP, knobs=K.values(),
        exposure_mode="ladder", exposure_time_s=float(EXPOSURE_LADDER.split(",")[0]), calibration_view=ASSEMBLY_FRAME_NAMES[-1],
        annotators="rgb,distance_to_camera", require_semantic_classes=0, timeout_s=ASSEMBLY_TIMEOUT_S, cache=CACHE,
    )
    if result.ok:
        ASSEMBLY_CAPTURE = result
        ASSEMBLY_EXPOSURE_S = float(json.loads((ASSEMBLY_RENDER_DIR / f"{ASSEMBLY_FRAME_NAMES[-1]}.sidecar.json").read_text(encoding="utf-8"))["exposure"]["exposure_time_s"])
    else:
        ASSEMBLY_BLOCKER = f"the assembly capture failed: {result.reason}"
        report.blocked("ASSEMBLY RENDERS", "container_step_failed", detail=result.reason, log=str(result.log_path))
ASSEMBLY_FRAMES_RENDERED = int(ASSEMBLY_CAPTURE.report.get("views", 0)) if ASSEMBLY_CAPTURE else 0
ASSEMBLY_RENDERED = bool(ASSEMBLY_FRAME_NAMES) and len(ASSEMBLY_FRAME_NAMES) == ASSEMBLY_FRAMES_RENDERED
stage.done("RENDERED" if ASSEMBLY_RENDERED else "BLOCKED", rendered=ASSEMBLY_FRAMES_RENDERED, expected=len(ASSEMBLY_FRAME_NAMES), exposure_time_s=ASSEMBLY_EXPOSURE_S, blocker=ASSEMBLY_BLOCKER or "none")

# %% [markdown]
# #### The Assembly At A Glance

# %%
# lay the rendered frames out in build order so the assembly reads at a glance
stage = report.start("ASSEMBLY FIGURE", rendered=ASSEMBLY_FRAMES_RENDERED, of=len(ASSEMBLY_FRAME_NAMES))
if not ASSEMBLY_RENDERED:
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.text(0.5, 0.5, f"nothing to show:\n{ASSEMBLY_BLOCKER or 'the assembly frames did not render'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_axis_off()
    fig.suptitle("Assembly animation frames")
    figures.publish(fig, RUN.dir("figures") / "assembly_frames.png", subject="the assembly animation contact sheet, empty because the frames did not render", sidecar={"run_id": RUN.run_id, "blocker": ASSEMBLY_BLOCKER}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason=ASSEMBLY_BLOCKER or "the assembly frames did not render")
else:
    assembly_columns = min(ASSEMBLY_FIGURE_COLUMNS, len(ASSEMBLY_FRAME_NAMES))
    assembly_rows = -(-len(ASSEMBLY_FRAME_NAMES) // assembly_columns)
    fig, axes = plt.subplots(assembly_rows, assembly_columns, figsize=(2.7 * assembly_columns, 2.0 * assembly_rows))
    panel_grid = np.atleast_1d(axes).ravel()
    for index, frame in enumerate(ASSEMBLY_FRAME_NAMES):
        loaded = renders.load_view(ASSEMBLY_RENDER_DIR, frame)
        panel_grid[index].imshow(loaded["arrays"]["rgb"][..., :3])
        panel_grid[index].set_title(f"{frame}\n{ASSEMBLY_MESHES_BY_FRAME.get(frame, 0):,} meshes", fontsize=5.5)
        panel_grid[index].set_axis_off()
        if (index + 1) % assembly_columns == 0 or index + 1 == len(ASSEMBLY_FRAME_NAMES):
            stage.step(loaded=index + 1, of=len(ASSEMBLY_FRAME_NAMES))
    for axis in panel_grid[len(ASSEMBLY_FRAME_NAMES):]:
        axis.set_axis_off()
    fig.suptitle(f"The observatory assembling over {len(ASSEMBLY_FRAME_NAMES)} frames, one camera, exposure {ASSEMBLY_EXPOSURE_S:.3g} s calibrated on the final frame")
    figures.publish(fig, RUN.dir("figures") / "assembly_frames.png", subject="every frame of the assembly animation in build order, component steps on the unshaded hierarchy then materials, textures, semantics, physics and the final lit release", sidecar={"run_id": RUN.run_id, "frames": ASSEMBLY_FRAME_NAMES, "meshes_active": ASSEMBLY_MESHES_BY_FRAME, "view": ASSEMBLY_VIEW, "px": [ASSEMBLY_WIDTH, ASSEMBLY_HEIGHT], "total_spp": ASSEMBLY_TOTAL_SPP, "exposure_time_s": ASSEMBLY_EXPOSURE_S}, dpi=FIGURE_DPI)
    stage.done("MEASURED", frames=len(ASSEMBLY_FRAME_NAMES), columns=assembly_columns)

# %% [markdown]
# ### 11.4 Encoding & Publishing
#
# ffmpeg holds each frame for a configured time and encodes the sequence at the configured rate and quality; the measured container duration must land within one hold period of the frame count times the hold, or the cell fails with the log path. The animation publishes with a sidecar recording the scene hash, the variant layer, the camera, the exposure, the encoder settings and every frame's mesh count and png hash, beside the step and frame reports, so a reviewer can trace any frame of the video back to the layer stack that produced it.

# %%
# encode the frame sequence with ffmpeg, verify the duration, and publish the animation with its sidecar
stage = report.start("ASSEMBLY ENCODE", rendered=ASSEMBLY_FRAMES_RENDERED, fps=ASSEMBLY_FPS, hold_s=ASSEMBLY_FRAME_S, crf=ASSEMBLY_CRF, destination=str(ASSEMBLY_INTERFACE_DIR))
ASSEMBLY_MP4 = RUN.dir("media") / "assembly_animation.mp4"
ASSEMBLY_SIDECAR = RUN.dir("media") / "assembly_animation.sidecar.json"
ASSEMBLY_ENCODED = False
ASSEMBLY_DURATION_S = float("nan")
ASSEMBLY_PUBLISHED: list[Path] = []
if not ASSEMBLY_RENDERED:
    report.blocked("ASSEMBLY ENCODE", "nothing_rendered", detail=ASSEMBLY_BLOCKER or "the frame set is incomplete")
    stage.done("BLOCKED", blocker=ASSEMBLY_BLOCKER or "the frame set is incomplete")
else:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} is absent from PATH on this host; the assembly animation cannot encode without it")
    frame_pngs = [ASSEMBLY_RENDER_DIR / f"{frame}__rgb.png" for frame in ASSEMBLY_FRAME_NAMES]
    missing_pngs = [p.name for p in frame_pngs if not p.is_file()]
    if missing_pngs:
        raise FileNotFoundError(f"{len(missing_pngs)} rendered frame pngs are absent from {ASSEMBLY_RENDER_DIR}, first {missing_pngs[0]}")
    concat_list = RUN.dir("media") / "assembly_frames.txt"
    concat_list.write_text("\n".join([line for png in frame_pngs for line in (f"file '{png}'", f"duration {ASSEMBLY_FRAME_S}")] + [f"file '{frame_pngs[-1]}'"]) + "\n", encoding="utf-8")
    encode_log = RUN.dir("logs") / "assembly_ffmpeg.log"
    encode_argv = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", "-r", str(ASSEMBLY_FPS), "-c:v", "libx264", "-crf", str(ASSEMBLY_CRF), str(ASSEMBLY_MP4)]
    print(f"[ASSEMBLY encode] frames={len(frame_pngs)} hold_s={ASSEMBLY_FRAME_S} fps={ASSEMBLY_FPS} crf={ASSEMBLY_CRF} out={ASSEMBLY_MP4}", flush=True)
    encoded = subprocess.run(encode_argv, capture_output=True, text=True, timeout=ASSEMBLY_TIMEOUT_S, check=False)
    encode_log.write_text((encoded.stdout or "") + (encoded.stderr or ""), encoding="utf-8")
    if encoded.returncode != 0 or not ASSEMBLY_MP4.is_file():
        raise RuntimeError(f"ffmpeg exited {encoded.returncode} encoding {ASSEMBLY_MP4.name}; the full log is at {encode_log}")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(ASSEMBLY_MP4)], capture_output=True, text=True, timeout=ASSEMBLY_TIMEOUT_S, check=False)
    if probe.returncode != 0 or not probe.stdout.strip():
        raise RuntimeError(f"ffprobe exited {probe.returncode} on {ASSEMBLY_MP4}: {probe.stderr.strip()}")
    ASSEMBLY_DURATION_S = float(probe.stdout.strip())
    expected_duration_s = len(frame_pngs) * ASSEMBLY_FRAME_S
    ASSEMBLY_ENCODED = abs(ASSEMBLY_DURATION_S - expected_duration_s) <= ASSEMBLY_FRAME_S
    print(f"[ASSEMBLY encode] duration_s={ASSEMBLY_DURATION_S:.2f} expected_s={expected_duration_s:.2f} within_one_hold={ASSEMBLY_ENCODED} mib={ASSEMBLY_MP4.stat().st_size / 2**20:.2f}", flush=True)
    if not ASSEMBLY_ENCODED:
        raise RuntimeError(f"encoded duration {ASSEMBLY_DURATION_S:.2f} s is more than one hold period from the expected {expected_duration_s:.2f} s; the full log is at {encode_log}")
    RUN.register(ASSEMBLY_MP4, role="media")
    ffmpeg_banner = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=ASSEMBLY_TIMEOUT_S, check=False).stdout.splitlines()[0]
    RUN.write_json(ASSEMBLY_SIDECAR, {
        "run_id": RUN.run_id, "schema": "assembly_animation_v1", "scene": str(CONSUMER_SCENE), "scene_sha256": run.sha256_file(CONSUMER_SCENE),
        "variant_layer": str(ASSEMBLY_VARIANT_LAYER), "variant_set": ASSEMBLY_VARIANT_SET, "camera_view": ASSEMBLY_VIEW, "rig": str(CAMERA_RIG_VIEWS),
        "px": [ASSEMBLY_WIDTH, ASSEMBLY_HEIGHT], "total_spp": ASSEMBLY_TOTAL_SPP, "exposure_time_s": ASSEMBLY_EXPOSURE_S, "tonemap_op": EXPOSURE_TONEMAP_OP,
        "fps": ASSEMBLY_FPS, "frame_hold_s": ASSEMBLY_FRAME_S, "crf": ASSEMBLY_CRF, "duration_s": ASSEMBLY_DURATION_S, "expected_duration_s": expected_duration_s,
        "ffmpeg": ffmpeg_banner, "image": renderstage.image_identity(), "executed_by": EXECUTED_BY,
        "frames": [{"index": index, "name": frame, "meshes_active": ASSEMBLY_MESHES_BY_FRAME.get(frame, 0), "png": f"{frame}__rgb.png", "sha256": run.sha256_file(ASSEMBLY_RENDER_DIR / f"{frame}__rgb.png")} for index, frame in enumerate(ASSEMBLY_FRAME_NAMES)],
    }, role="report")
    for source_path in (ASSEMBLY_MP4, ASSEMBLY_SIDECAR, ASSEMBLY_STEPS_REPORT, ASSEMBLY_REPORT_PATH):
        ASSEMBLY_PUBLISHED.append(renderstage.publish_layer(source_path, ASSEMBLY_INTERFACE_DIR / source_path.name))
        stage.step(artifact=source_path.name)
    display(pd.DataFrame([{"mp4": ASSEMBLY_MP4.name, "mib": round(ASSEMBLY_MP4.stat().st_size / 2**20, 2), "duration_s": round(ASSEMBLY_DURATION_S, 2), "expected_s": round(expected_duration_s, 2), "frames": len(frame_pngs), "published": len(ASSEMBLY_PUBLISHED), "destination": str(ASSEMBLY_INTERFACE_DIR)}]).T.rename(columns={0: "value"}))
    stage.done("MEASURED", duration_s=round(ASSEMBLY_DURATION_S, 2), mib=round(ASSEMBLY_MP4.stat().st_size / 2**20, 2), published=len(ASSEMBLY_PUBLISHED), destination=str(ASSEMBLY_INTERFACE_DIR))

# %% [markdown]
# ## 12. Acceptance & Close-Out
#
# ### 12.1 Release Gate Acceptance Criteria

# %%
# score every release gate criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", stage_id=EXPERIMENT, criteria=10)
ACCEPT.record("GATE-01", "The release candidate composes from published layers only, the export's geometry defects are repaired to zero, the frozen contract is green with every segment posable, every remaining validator finding is explained by the mesh-specific allowlist, every sublayer resolves under the interface, and the packaged root depends on nothing outside the package and the shared raw tree", passed=(COMPOSE_AT_BAR and REPAIR_CLEAN and HIERARCHY_AT_BAR and VALIDATOR_AT_BAR and SELF_CONTAINED and PACKAGE_SELF_CONTAINED) if not CHAIN_BLOCKER else None, measured=(f"compose_at_bar={COMPOSE_AT_BAR} bound={COMPOSE['verification']['bound_fraction']:.3f} repair_clean={REPAIR_CLEAN} contract={VERDICT['checks'] - VERDICT['failures']}/{VERDICT['checks']} segments_posable={SEGMENTS_POSABLE}/{PRIMARY_MIRROR_SEGMENTS} validator_unexplained={SCORE['unexplained']} self_contained={SELF_CONTAINED} package_escapes={len(PACKAGE_ESCAPES)} relocated={len(RELOCATED)}" if not CHAIN_BLOCKER else f"unmeasured: {CHAIN_BLOCKER}"), evidence=str(HIERARCHY_REPORT))
ACCEPT.record("GATE-02", "Every published reference dimension gates with a declared measurement type, coordinate frame and deployment state, the candidate is within tolerance of each expectation, the measurement endpoints are drawn on the asset, and the frames document is written from measured values", passed=(SCALE_AT_BAR and FRAMES_PATH is not None) if not CHAIN_BLOCKER else None, measured=(f"within_tolerance={int(SCALE['within_tolerance'].sum())}/{len(SCALE)} deviations_explained={int(SCALE['deviation_explained'].sum())} best_fit_scale={BEST_FIT_SCALE:.4f} segments_drawn={SEGMENT_COUNT} frames_doc={FRAMES_PATH.name if FRAMES_PATH else 'absent'}" if not CHAIN_BLOCKER else f"unmeasured: {CHAIN_BLOCKER}"), evidence=str(SCALE_PATH))
ACCEPT.record("GATE-03", "The acceptance report is green on every dimension against the packaged candidate, the manifest converged on its own deterministic report, and the report is archived with the release", passed=(GATE_GREEN and PACKAGE_GATE_REPORT.exists() and MANIFEST_CONVERGED) if not CHAIN_BLOCKER else None, measured=(f"green={GATE_GREEN} dimensions={GATE['dimensions_passing']}/{GATE['dimensions_total']} manifest_converged={MANIFEST_CONVERGED} provenance_complete={PROVENANCE_COMPLETE}/{len(MANIFEST)} archived={PACKAGE_GATE_REPORT.exists()}" if not CHAIN_BLOCKER else f"unmeasured: {CHAIN_BLOCKER}"), evidence=str(GATE_REPORT))
ACCEPT.record("GATE-04", "The release is staged in the custody layout group/deliverable/versions/version with a complete manifest verified byte for byte at its staged paths, private provenance rewritten to the sealed record and the commit, a reproduction record, a custody scan without a defect, a stable pointer that composes the same meshes, and at least the render floor of sidecar-complete renders; nothing is written to the shared tree, which moves only on the administrator's approval of a member's request", passed=((PUBLISHED and DEPLOY_VERIFIED and POINTER_MESHES == RELEASE_MESHES and SIDECARS_SHIPPED >= ACCEPTANCE_MIN_RENDERS) if PUBLISH_ENABLED else None) if not CHAIN_BLOCKER else None, measured=((f"staged={PUBLISHED} verified={DEPLOY_VERIFIED} scan_clean={SCAN_CLEAN} rewritten={len(REWRITTEN)} pointer_meshes={POINTER_MESHES}/{RELEASE_MESHES} files={len(VERIFY)} sidecars={SIDECARS_SHIPPED}/{ACCEPTANCE_MIN_RENDERS} destination={PUBLISHED_AT}" if PUBLISH_ENABLED else f"publishing disabled in {K.run_mode} mode; package files={len(MANIFEST)} sidecars={SIDECARS_SHIPPED}/{ACCEPTANCE_MIN_RENDERS} gate_green={GATE_GREEN}") if not CHAIN_BLOCKER else f"unmeasured: {CHAIN_BLOCKER}"), evidence=str(ASSET_MANIFEST))
ACCEPT.record("GATE-05", "A labelled sample validated against the Benchmark schema and a scripted episode adapted from the Autonomous controller ran against the release, while the mission-render guard rejects gallery fill, Sun variants and per-view exposure before any episode is accepted", passed=(DOWNSTREAM_RECORDED and SAMPLE_VALID and SAMPLE_POLICY_FIXTURES_PASS) if SAMPLE_RENDERED else None, measured=(f"frames={BENCHMARK_SAMPLE_FRAMES}/{CONSUMABILITY_SAMPLE_FRAMES} sample_valid={SAMPLE_VALID} policy_clean={SAMPLE_POLICY_CLEAN} broken_fixtures_rejected={MISSION_POLICY_FIXTURE_RESULTS} episodes={AUTONOMOUS_EPISODES} episodes_pass={EPISODE_PASS} executed_by={EXECUTED_BY}" if SAMPLE_RENDERED else f"unmeasured: {SAMPLE_BLOCKER or 'sample render failed'}; episodes={AUTONOMOUS_EPISODES} episodes_pass={EPISODE_PASS}"), evidence=str(DOWNSTREAM_RECORDS))
ACCEPT.record("GATE-06", "Every shipped render is rendered from the packaged root, and its exposure-free glare ratio is consistent with the certified baseline under the configured estimator and tolerance, or departs from it as a declared expected change that names this release and baseline, cites a decision, touches the ratio's classes and is measured while the baseline's own repeat holds, where a certified package is declared paired with that package rendered in this job at the same cameras and exposure and with the package's own repeat inside the same tolerance, or, where the estimator finds no measurable stratum, with every shipped frame equal to that package's frame within its own repeat, recorded with the reviewers present; the verdict gates on the full render pool where a baseline is ratified", passed=GLARE_RECORDED if render_rows else None, measured=(f"renders={len(render_rows)} estimator={RATIO.get('estimator')} measured={RATIO.get('measured')} expected={RATIO.get('expected')} log2_error={RATIO.get('log2_error')} worst_stratum={RATIO.get('worst_stratum')} tolerance_stops={GLARE_RATIO_TOL_STOPS} baseline={RATIO.get('baseline', {}).get('kind')} repeat_log2={(RATIO.get('repeat_noise') or {}).get('log2_error')} verdict_basis={RATIO.get('verdict_basis', 'estimator')} expected_change={({k: RATIO['expected_change'][k] for k in ('decision', 'accepted', 'measured_log2_shift')}) if RATIO.get('expected_change') else None} frame_equivalence={({k: v for k, v in RATIO['frame_equivalence'].items() if k != 'per_render'}) if RATIO.get('frame_equivalence') else None} foreign_frames={len(RENDER_PROVENANCE.get('foreign', []))} reported_beside={RATIO.get('reported_beside')} within_tol={GLARE_CONSISTENT} verdict_gated={GLARE_VERDICT_GATED} diffuse_context={RATIO.get('diffuse_reflectance_context', {}).get('measured')} reviewers={len(REVIEWERS)}" if render_rows else f"unmeasured: {CHAIN_BLOCKER or 'no release renders with masks in the package'}"), evidence=str(GLARE_REVIEW_RECORD))
ACCEPT.record("GATE-07", "The assembly animation renders the observatory assembling component by component from the published rebuild stages to the final lit release, encodes within one hold of its expected duration, and publishes with its sidecar", passed=(ASSEMBLY_ENCODED and len(ASSEMBLY_PUBLISHED) >= 4) if not ASSEMBLY_BLOCKER else None, measured=(f"frames={ASSEMBLY_FRAMES_RENDERED}/{len(ASSEMBLY_FRAME_NAMES)} duration_s={ASSEMBLY_DURATION_S:.2f} encoded={ASSEMBLY_ENCODED} published={len(ASSEMBLY_PUBLISHED)} exposure_time_s={ASSEMBLY_EXPOSURE_S}" if not ASSEMBLY_BLOCKER else f"unmeasured: {ASSEMBLY_BLOCKER}"), evidence=str(ASSEMBLY_SIDECAR))
ACCEPT.record("GATE-08", "A green look-dev review of this candidate stands behind the release: every look-dev criterion passed, every installed upstream layer byte-identical to the gate's, and the owner's approval naming the reviewed run", passed=LOOKDEV_STANDS if not LOOKDEV_BLOCKER else None, measured=(f"run={LOOKDEV_STANDING['run_id']} green={LOOKDEV_STANDING['green']} failed={','.join(LOOKDEV_STANDING['failed_criteria']) or 'none'} layers_identical={sum(r['identical'] for r in LOOKDEV_STANDING['layers'])}/{len(LOOKDEV_STANDING['layers'])} approved_run={LOOKDEV_STANDING['approved_run'] or 'none'} optical_min_share={LOOKDEV_STANDING['optical_min_share']}" if not LOOKDEV_BLOCKER else f"unmeasured: {LOOKDEV_BLOCKER}"), evidence=str(LOOKDEV_SUMMARY) if not LOOKDEV_BLOCKER else "none")
ACCEPT.record("GATE-09", "Every separately named check that judged the staged release passed: target adapter, telemetry schema, fault truth, mission frames and provenance, each line carrying its expected value, measurement, threshold and status", passed=NAMED_GREEN if PUBLISHED else None, measured=(f"green={NAMED_GREEN} passing={NAMED['checks_passing']}/{NAMED['checks_total']} not_judged={','.join(NAMED['checks_not_judged']) or 'none'} failing={','.join(row for check in NAMED['checks'] for row in check['rows_failing'][:3]) or 'none'}" if PUBLISHED else f"unmeasured: nothing was staged, so the package was shown and not judged; {CHAIN_BLOCKER or 'publishing did not run'}"), evidence=str(NAMED_REPORT))
GOLDEN_PRESET_COUNTS = " ".join(f"{preset}:{row['failed_views']}/{row['views']} failed" for preset, row in GOLDEN_GATE.get("presets", {}).items())
GOLDEN_MEASURED = (f"golden={GOLDEN_SET_TEXT} presets={GOLDEN_PRESET_COUNTS} exposure_mismatch={','.join(GOLDEN_GATE['exposure_mismatch']) or 'none'} canary_refused={GOLDEN_GATE['canary']['refused']} annotation={GOLDEN_ANNOTATION or 'none'}"
                   if GOLDEN_GATE else f"unmeasured: {GOLDEN_GATE_BLOCKER}")
ACCEPT.record("GATE-10", "The candidate, rendered with the golden set's own capture parameters, passes the regression check against the pinned golden set of the release it supersedes, at each preset's frozen thresholds, a deliberate change only with an expected-change annotation it lands in, and the golden set's unannotated segment-tilt fixture is refused in the same run",
              passed=(GOLDEN_GATE_PASSED if GOLDEN_GATE else None), measured=GOLDEN_MEASURED, evidence=str(GOLDEN_GATE_REPORT))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 12.2 Acceptance Figure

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
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every release gate acceptance criterion", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 12.3 Publish The Interface, Manifest & Compute

# %%
# install this stage's records into the interface, byte-verified, then close the artifact manifest
stage = report.start("INTERFACE", destination=INTERFACE_DIR)
published_rows = []
for source in [p for p in (FRAMES_PATH, ALLOWLIST_PATH, GATE_REPORT, ACCEPTANCE_PATH) if p is not None and p.is_file()]:
    destination = renderstage.publish_layer(source, INTERFACE_DIR / source.name)
    published_rows.append({"artifact": source.name, "bytes": destination.stat().st_size, "identical": True})
    stage.step(artifact=source.name)
for already in [p for p in (*PUBLISHED_FIXES, PUBLISHED_COMPOSE, PUBLISHED_REPAIR, DOWNSTREAM_RECORDS, GLARE_REVIEW_RECORD, *ASSEMBLY_PUBLISHED) if p.is_file()]:
    published_rows.append({"artifact": already.name, "bytes": already.stat().st_size, "identical": True})
display(pd.DataFrame(published_rows))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", published=len(published_rows), artifacts=len(MANIFEST_ROWS), manifest=MANIFEST_OUT.name)

# %% [markdown]
# #### Compute Across The Stage

# %%
# stop sampling and plot what the stage consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="nothing to show: the notebook completed inside one sampling interval", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mem_mib": float(COMPUTE["gpu_mem_mib"].max()), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()))

# %% [markdown]
# #### Per-Stage Timing, VRAM & NVTX Ranges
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
# ### 12.4 Run Summary

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(), "run_mode": K.run_mode, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "chain_blocker": CHAIN_BLOCKER or None,
    "compose_at_bar": COMPOSE_AT_BAR, "compose_bound_fraction": COMPOSE["verification"]["bound_fraction"], "bus_meshes_bound": BUS_BOUND, "repair_clean": REPAIR_CLEAN, "self_contained": SELF_CONTAINED, "package_self_contained": PACKAGE_SELF_CONTAINED, "package_escapes": PACKAGE_ESCAPES, "relocated_paths": len(RELOCATED),
    "contract_green": CONTRACT_GREEN, "segments_posable": SEGMENTS_POSABLE, "active_meshes": ACTIVE_MESHES, "validator_unexplained": SCORE["unexplained"], "validator_at_bar": VALIDATOR_AT_BAR,
    "scale_at_bar": SCALE_AT_BAR, "scale_within_tolerance": int(SCALE["within_tolerance"].sum()) if len(SCALE) else 0, "scale_best_fit": BEST_FIT_SCALE if np.isfinite(BEST_FIT_SCALE) else None, "envelope_radius_m": ENVELOPE_RADIUS_M if np.isfinite(ENVELOPE_RADIUS_M) else None,
    "package_files": len(MANIFEST), "package_mib": float(MANIFEST["bytes"].sum() / 2**20) if len(MANIFEST) else 0.0, "sidecars_shipped": SIDECARS_SHIPPED, "textures_shipped": PACKAGE_TEXTURES, "release_meshes": RELEASE_MESHES,
    "gate_green": GATE_GREEN, "gate_passing": GATE["dimensions_passing"], "gate_total": GATE["dimensions_total"], "manifest_converged": MANIFEST_CONVERGED,
    "publish_enabled": PUBLISH_ENABLED, "published": PUBLISHED, "published_at": str(PUBLISHED_AT), "pointer": str(POINTER), "pointer_meshes": POINTER_MESHES, "deploy_verified": DEPLOY_VERIFIED, "deployed_gate_green": DEPLOY_GATE_GREEN,
    "consumable": CONSUMABLE, "sample_rendered": SAMPLE_RENDERED, "sample_valid": SAMPLE_VALID, "episodes_pass": EPISODE_PASS, "downstream_recorded": DOWNSTREAM_RECORDED, "glare_consistent": GLARE_CONSISTENT, "glare_recorded": GLARE_RECORDED, "executed_by": EXECUTED_BY,
    "assembly_frames": ASSEMBLY_FRAMES_RENDERED, "assembly_encoded": ASSEMBLY_ENCODED, "assembly_duration_s": (round(ASSEMBLY_DURATION_S, 2) if np.isfinite(ASSEMBLY_DURATION_S) else None), "assembly_published": len(ASSEMBLY_PUBLISHED),
    "mlflow": TRACKER.state(), "artifacts": len(RUN.artifacts), "elapsed_s": round(ELAPSED_S, 1),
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
# ### 12.5 Feeds Into
#
# release_gate_v1 ends the target_build_v1 chain; no downstream experiment consumes this run. A green run's package, gate report and downstream records are the evidence the chain verdict cites, sealed with the attempt under the study's records, and the packaged release is what an administrator promotes to the shared asset tree for the Benchmark and Autonomous teams.
