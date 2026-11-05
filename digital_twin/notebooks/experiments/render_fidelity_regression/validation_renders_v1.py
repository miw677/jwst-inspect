# %% [markdown]
# # Validation Renders V1
#
# Render fidelity regression study, stage `validation_renders_v1`, the render evidence stage of the pipeline chain, consuming every prior stage through the run lookup.
#
# This stage produces the render evidence the release gate scores: the throughput baseline that sizes every sweep, the noise-floor pilot and level-of-detail sweep on the consumed candidates, the DP-G1-A working-level decision against the measured floor, the sidecar-complete path-traced validation set through the canonical rig, the per-preset release renders under a ladder-calibrated exposure with the sidecar-only reproduction check, and the reconstruction filmstrip with its difference heatmaps. The method is the proven weeks 2, 3, 4 and 5 pipeline, reorganised under this experiment's identity; the frozen originals stay pinned under `archive/m2_weeks_01_06/` and the protocol is `research/studies/render_fidelity_regression/protocols/validation_renders_v1.md`.
#
# Every render runs as a container job step inside the allocation this notebook already holds, and where the granted budget cannot carry a stage the stage reports blocked with the measured deficit rather than rendering something smaller. Upstream products come from the newest green sibling runs under this attempt: `calibrated_environment_v1` supplies the environment layer, the preset variant layer and the calibration verdict, `geometry_rebuild_v1` supplies the canonical rig, the level-of-detail candidates and the raw import package, `measured_materials_v1` supplies the material layers, and `labels_and_zones_v1` supplies the composed labelled scene.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Throughput Baseline](#3-throughput-baseline)
# - [4. Noise Floor & LOD Sweep](#4-noise-floor--lod-sweep)
# - [5. Working-LOD Decision](#5-working-lod-decision)
# - [6. Validation Render Set](#6-validation-render-set)
# - [7. Preset Renders & Reproduction Check](#7-preset-renders--reproduction-check)
# - [8. Rebuild Filmstrip](#8-rebuild-filmstrip)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The same harness and the same pinned kernel as the frozen weeks, so a reviewer who can re-run one stage can re-run any of them.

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
from pxr import Sdf, Usd, UsdGeom

import dtlib
from dtlib import (
    acceptance,
    allocation,
    cache,
    config,
    container,
    figures,
    imagecompare,
    kitcontract,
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
from programs import exposure, rebuild_stages, validation_sun

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "validation_renders_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
PROGRAMS = TEAM_ROOT / "src" / "programs"
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# This notebook submits no job. The baseline, the sweep pair, the validation set, the preset renders, the reproduction replay and the filmstrip all run as job steps inside the allocation reported here, so these slices are the ceiling every render in the run works within.

# %%
# read the granted allocation and the live slice size from the site knobs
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
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, gpu_stages_this_run=6)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt root `tools/allocate_attempt.py` allocated for this experiment, verifying the protocol pin, and every library that takes a seed is seeded from the project seed.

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
# Every tunable this stage uses, resolved from the layered config (common pipeline, target, experiment) and frozen. The baseline configuration, the sweep ladder and its floors, the validation set resolution and sun offsets, the preset render set and its workers, the reproduction tolerance, the filmstrip shape and the exposure contract are all parameters, so a reviewer changes any of them by setting a `DT_<NAME>` variable and re-running.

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
REFERENCE_STAGE = K("REFERENCE_STAGE", "/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
LIGHTING_PRESETS = K("LIGHTING_PRESETS", f"config/targets/{TARGET}/lighting_presets.yaml", PKG_PATH)

RENDER_BASELINE_FRAMES = K("RENDER_BASELINE_FRAMES", 8, int, test=K("RENDER_BASELINE_FRAMES_TEST", 2, int), units="frames")
RENDER_BASELINE_WARMUP_FRAMES = K("RENDER_BASELINE_WARMUP_FRAMES", 1, int, units="frames")
RENDER_BASELINE_WIDTH = K("RENDER_BASELINE_WIDTH", 1024, int, units="px")
RENDER_BASELINE_HEIGHT = K("RENDER_BASELINE_HEIGHT", 1024, int, units="px")
RENDER_BASELINE_TOTAL_SPP = K("RENDER_BASELINE_TOTAL_SPP", 64, int, units="samples")
RENDER_BASELINE_TIMEOUT_S = K("RENDER_BASELINE_TIMEOUT_S", 3600.0, float, units="s")
RENDER_REQUIRED_MIB = K("RENDER_REQUIRED_MIB", 11602, int, units="MiB")

LOD_RENDER_WIDTH = K("LOD_RENDER_WIDTH", 1024, int, units="px")
LOD_RENDER_HEIGHT = K("LOD_RENDER_HEIGHT", 1024, int, units="px")
LOD_RENDER_TOTAL_SPP = K("LOD_RENDER_TOTAL_SPP", 64, int, units="samples", note="where the harness starts rather than where it is fixed; the count that resolves an LOD difference is measured by the noise-floor pilot")
NOISE_FLOOR_REPEATS = K("NOISE_FLOOR_REPEATS", 3, int, test=K("NOISE_FLOOR_REPEATS_TEST", 2, int), units="renders")
LOD_DENOISER_OFF_REPEATS = K("LOD_DENOISER_OFF_REPEATS", 2, int, test=K("LOD_DENOISER_OFF_REPEATS_TEST", 2, int), units="renders")
LOD_SWEEP_VIEW_NAMES = K("LOD_SWEEP_VIEW_NAMES", "mirror_face_on,mirror_oblique,mirror_closeup,secondary_instrument_side", config.as_str_list, test=K("LOD_SWEEP_VIEW_NAMES_TEST", "mirror_face_on", config.as_str_list), note="rig views the pilot and sweep render; mirror-facing for the JWST segment array, and a target whose mirror sits in a baffled barrel names sunlit views in its target layer")
SUBTREE_OVERLAY_FILE = K("SUBTREE_OVERLAY_FILE", "component_subtrees.usdc", note="the geometry stage's component overlay, in crate format because the flight-geometry parts write per-vertex arrays for hundreds of thousands of points")
LOD_SWEEP_SPP_LADDER = K("LOD_SWEEP_SPP_LADDER", "64,256,1024", config.as_int_list, test=K("LOD_SWEEP_SPP_LADDER_TEST", "64,256,1024", config.as_int_list))
LOD_FLOOR_ANCHOR_FACTOR = K("LOD_FLOOR_ANCHOR_FACTOR", 4, int, units="ratio")
LOD_DETECT_RATIO = K("LOD_DETECT_RATIO", 3.0, float, units="ratio")
LOD_FIDELITY_THRESHOLD = K("LOD_FIDELITY_THRESHOLD", 0.02, float, units="fraction")
LOD_DELTA_REGION = K("LOD_DELTA_REGION", "subject", valid="subject|frame")
LOD_SWEEP_TIMEOUT_S = K("LOD_SWEEP_TIMEOUT_S", 7200.0, float, units="s")
LOD_REQUIRED_MIB = K("LOD_REQUIRED_MIB", 11602, int, units="MiB")
LOD_REQUIRE_PROTECTED = K("LOD_REQUIRE_PROTECTED", "/World/PrimaryMirror,/World/Sunshield/Layer_000,/World/Sunshield/Layer_001,/World/Sunshield/Layer_002,/World/Sunshield/Layer_003,/World/Sunshield/Layer_004,/World/SecondarySupport", note="prefixes that must each protect at least one mesh on the consumed candidates, counted independently")
LOD_CURVE_METRICS = K("LOD_CURVE_METRICS", "faces,points,bytes", config.as_str_list, note="the compute axes available without a device; the fidelity axes need the sweep")

RENDER_VALIDATE_VIEW_NAMES = K("RENDER_VALIDATE_VIEW_NAMES", "", config.as_str_list, test=K("RENDER_VALIDATE_VIEW_NAMES_TEST", "mirror_face_on,sunshield_top,three_quarter_upper", config.as_str_list), note="empty renders every rig view")
RENDER_VALIDATE_WIDTH = K("RENDER_VALIDATE_WIDTH", 1920, int, units="px")
RENDER_VALIDATE_HEIGHT = K("RENDER_VALIDATE_HEIGHT", 1080, int, units="px")
RENDER_VALIDATE_TOTAL_SPP = K("RENDER_VALIDATE_TOTAL_SPP", 128, int, units="samples")
RENDER_VALIDATE_TIMEOUT_S = K("RENDER_VALIDATE_TIMEOUT_S", 7200.0, float, units="s")
RENDER_VALIDATE_REQUIRED_MIB = K("RENDER_VALIDATE_REQUIRED_MIB", 11602, int, units="MiB")
RENDER_EXPOSURE_CALIBRATION_VIEW = K("RENDER_EXPOSURE_CALIBRATION_VIEW", "three_quarter_upper")
RENDER_EXPOSURE_SCOPE = K("RENDER_EXPOSURE_SCOPE", "view", note="exposure ladder scope for the validation set; view calibrates each camera separately, set carries one calibrated time to every view")
RENDER_SUN_AZIMUTH_OFFSET_DEG = K("RENDER_SUN_AZIMUTH_OFFSET_DEG", 30.0, float, units="deg", note="validation sun azimuth offset from each camera direction; nonzero keeps shading form-revealing and steers the mirror's specular lobe off the lens")
RENDER_SUN_ELEVATION_OFFSET_DEG = K("RENDER_SUN_ELEVATION_OFFSET_DEG", 15.0, float, units="deg")
RENDER_SUN_ELEVATION_LIMIT_DEG = K("RENDER_SUN_ELEVATION_LIMIT_DEG", 85.0, float, units="deg", note="ceiling on the validation sun elevation magnitude, keeping the direction off the spherical parameterisation pole")
RENDER_VARIANT_SETTLE_UPDATES = K("RENDER_VARIANT_SETTLE_UPDATES", 8, int, units="updates", note="app updates after each validationSun switch so composition and the RTX scene settle before posing")
NSYS_STAGE = K("NSYS_STAGE", "validation_set", note="capture stage wrapped in an in-container Nsight Systems profile; empty disables profiling")
NSYS_STATS_REPORTS = K("NSYS_STATS_REPORTS", "nvtx_pushpop_sum,cuda_api_sum,osrt_sum", config.as_str_list, note="nsys stats reports exported to CSV beside the profile; the RTX renderer submits GPU work via Vulkan so CUPTI kernel reports carry no rows")
REQUIRE_SEMANTIC_CLASSES = K("REQUIRE_SEMANTIC_CLASSES", 2, int, units="classes")
MAX_UNLABELLED_FRACTION = K("MAX_UNLABELLED_FRACTION", 0.01, float, units="fraction")

RELEASE_RENDER_VIEW_NAMES = K("RELEASE_RENDER_VIEW_NAMES", "", config.as_str_list, test=K("RELEASE_RENDER_VIEW_NAMES_TEST", "mirror_face_on,sunshield_top,three_quarter_upper", config.as_str_list), note="empty renders every rig view")
RELEASE_RENDER_PRESETS = K("RELEASE_RENDER_PRESETS", 0, int, test=K("RELEASE_RENDER_PRESETS_TEST", 1, int), units="presets", note="zero renders every preset")
LIGHTING_WIDTH = K("LIGHTING_WIDTH", 1920, int, test=K("LIGHTING_WIDTH_TEST", 640, int), units="px")
LIGHTING_HEIGHT = K("LIGHTING_HEIGHT", 1080, int, test=K("LIGHTING_HEIGHT_TEST", 360, int), units="px")
LIGHTING_TOTAL_SPP = K("LIGHTING_TOTAL_SPP", 128, int, test=K("LIGHTING_TOTAL_SPP_TEST", 16, int), units="samples")
LIGHTING_TIMEOUT_S = K("LIGHTING_TIMEOUT_S", 7200.0, float, units="s")
LIGHTING_REQUIRED_MIB = K("LIGHTING_REQUIRED_MIB", 11602, int, units="MiB")
RELEASE_CAPTURE_WORKERS = K("RELEASE_CAPTURE_WORKERS", 3, int, test=K("RELEASE_CAPTURE_WORKERS_TEST", 2, int), units="workers")
LIGHTING_REPRODUCTION_CHECK = K("LIGHTING_REPRODUCTION_CHECK", True, config.as_bool)
RELEASE_CALIBRATION_VIEW = K("RELEASE_CALIBRATION_VIEW", "three_quarter_upper", note="the filmstrip view bracketed first and probed; preset metering views are computed per preset from the sun geometry instead")
CAPTURE_CPUS_PER_WORKER = K("CAPTURE_CPUS_PER_WORKER", 4, int, units="CPU threads per worker")

REBUILD_VARIANT_SET = K("REBUILD_VARIANT_SET", "rebuildStage")
FILMSTRIP_VIEW_NAMES = K("FILMSTRIP_VIEW_NAMES", "", config.as_str_list, test=K("FILMSTRIP_VIEW_NAMES_TEST", "mirror_face_on,three_quarter_upper", config.as_str_list), note="empty renders every rig view")
FILMSTRIP_WIDTH = K("FILMSTRIP_WIDTH", 1280, int, test=K("FILMSTRIP_WIDTH_TEST", 480, int), units="px")
FILMSTRIP_HEIGHT = K("FILMSTRIP_HEIGHT", 720, int, test=K("FILMSTRIP_HEIGHT_TEST", 270, int), units="px")
FILMSTRIP_TOTAL_SPP = K("FILMSTRIP_TOTAL_SPP", 64, int, test=K("FILMSTRIP_TOTAL_SPP_TEST", 16, int), units="samples")
FILMSTRIP_REQUIRED_MIB = K("FILMSTRIP_REQUIRED_MIB", LIGHTING_REQUIRED_MIB, int, units="MiB")
FILMSTRIP_CAPTURE_WORKERS = K("FILMSTRIP_CAPTURE_WORKERS", 1, int, test=K("FILMSTRIP_CAPTURE_WORKERS_TEST", 1, int), units="workers")
FILMSTRIP_SUN_AZIMUTH_OFFSET_DEG = K("FILMSTRIP_SUN_AZIMUTH_OFFSET_DEG", 30.0, float, units="deg")
FILMSTRIP_SUN_ELEVATION_OFFSET_DEG = K("FILMSTRIP_SUN_ELEVATION_OFFSET_DEG", 15.0, float, units="deg")
FILMSTRIP_SUN_ELEVATION_LIMIT_DEG = K("FILMSTRIP_SUN_ELEVATION_LIMIT_DEG", 85.0, float, units="deg")
FILMSTRIP_VARIANT_SETTLE_UPDATES = K("FILMSTRIP_VARIANT_SETTLE_UPDATES", 8, int, units="updates")
FILMSTRIP_OWN_EXPOSURE_STAGES = K("FILMSTRIP_OWN_EXPOSURE_STAGES", "", config.as_str_list, note="filmstrip stages whose subject differs from the final stage's, so they bracket one exposure of their own instead of reusing the final stage's per-view exposures")
FILMSTRIP_OWN_EXPOSURE_CALIBRATION_VIEW = K("FILMSTRIP_OWN_EXPOSURE_CALIBRATION_VIEW", "", note="the view those stages bracket on, one that frames their partial subject; empty uses the release calibration view")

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
CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
CAPTURE_CPU_REQUIRED = max(RELEASE_CAPTURE_WORKERS, FILMSTRIP_CAPTURE_WORKERS) * CAPTURE_CPUS_PER_WORKER
if GRANTED.in_allocation and GRANTED.cpus < CAPTURE_CPU_REQUIRED:
    raise RuntimeError(f"capture worker CPU mismatch: release_workers={RELEASE_CAPTURE_WORKERS} filmstrip_workers={FILMSTRIP_CAPTURE_WORKERS} cpus_per_worker={CAPTURE_CPUS_PER_WORKER} required={CAPTURE_CPU_REQUIRED} allocated={GRANTED.cpus}")
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 2.1 Run Directory, Cache & Telemetry

# %%
# open the run tree, the cache, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "interface", "renders"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, usd=RUN.dir("usd"), renders=RUN.dir("renders"), cache=CACHE_ROOT, cache_enabled=CACHE_ENABLED, theme_accent=THEME["accent"], mlflow=TRACKER.reason)

# %% [markdown]
# ### 2.2 Upstream Artifacts
#
# This stage consumes every prior stage of the chain through the newest green sibling runs under this attempt's runs root, never through a shared interface path. A missing upstream blocks the sections that need it and the acceptance criteria they feed, rather than crashing a run whose other sections can still produce evidence; the raw import package is the one optional input, because the filmstrip lane blocks on its own when it is absent.

# %%
# locate the upstream products in their newest green runs, blocking rather than crashing on an absent stage
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)
stage = report.start("UPSTREAM", runs_root=RUNS_ROOT, modes=",".join(UPSTREAM_MODES), require_green=True)
UPSTREAM_SPEC = [
    ("environment_epoch", "calibrated_environment_v1", "interface/environment_epoch.usda", True),
    ("lighting_presets_layer", "calibrated_environment_v1", "interface/lighting_presets_v1.usda", True),
    ("lighting_calibration", "calibrated_environment_v1", "interface/lighting_calibration_v1.json", True),
    ("camera_rig", "geometry_rebuild_v1", "interface/camera_rig_v1.json", True),
    ("lod_candidates", "geometry_rebuild_v1", "interface/lod_candidates.json", True),
    ("segments_overlay", "geometry_rebuild_v1", "interface/primary_mirror_segments.usda", True),
    ("subtree_overlay", "geometry_rebuild_v1", f"interface/{SUBTREE_OVERLAY_FILE}", True),
    ("rebuilt_compose", "geometry_rebuild_v1", "interface/rebuilt_compose.usda", True),
    ("raw_package", "geometry_rebuild_v1", "interface/raw_import", False),
    ("reference_demuxed", "geometry_rebuild_v1", "interface/reference_demuxed.usdc", False),
    ("material_library", "measured_materials_v1", "interface/material_library_v1.usda", True),
    ("measured_materials", "measured_materials_v1", "interface/measured_materials_v1.usda", True),
    ("mli_and_truss", "measured_materials_v1", "interface/mli_and_truss_v1.usda", True),
    ("bus_surface", "measured_materials_v1", "interface/bus_surface_v1.usda", True),
    ("labelled_scene", "labels_and_zones_v1", "interface/scene_v1_1_candidate.usda", True),
    ("semantics_layer", "labels_and_zones_v1", "interface/semantics_and_zones.usda", True),
    ("physics_layer", "physics_overlay_v1", "interface/physics_v1.usda", True),
]
UPSTREAM: dict[str, Path] = {}
UPSTREAM_MISSING: list[str] = []
for role, producer, relative, required in UPSTREAM_SPEC:
    try:
        found = run.Run.latest(RUNS_ROOT, producer, relative, modes=UPSTREAM_MODES, require_green=True)
    except FileNotFoundError as exc:
        if required:
            UPSTREAM_MISSING.append(f"{producer}:{relative}")
        report.blocked("UPSTREAM", "upstream_artifact_absent", producer=producer, artifact=relative, required=required, detail=str(exc))
        continue
    UPSTREAM[role] = found
    stage.step(role=role, producer=producer, artifact=found.name, kib=(found.stat().st_size / 1024 if found.is_file() else float("nan")))
ENV_READY = all(role in UPSTREAM for role in ("environment_epoch", "lighting_presets_layer", "lighting_calibration"))
RIG_READY = "camera_rig" in UPSTREAM
LOD_READY = "lod_candidates" in UPSTREAM
SCENE_READY = "labelled_scene" in UPSTREAM
GEOMETRY_LAYERS_READY = all(role in UPSTREAM for role in ("segments_overlay", "subtree_overlay", "rebuilt_compose"))
MATERIALS_READY = all(role in UPSTREAM for role in ("material_library", "measured_materials", "mli_and_truss", "bus_surface"))
RAW_PACKAGE_PRESENT = "raw_package" in UPSTREAM and (UPSTREAM["raw_package"] / "raw_import_report.json").exists() and (UPSTREAM["raw_package"] / "raw_alignment.json").exists()
LIGHTING_CALIBRATION = json.loads(UPSTREAM["lighting_calibration"].read_text(encoding="utf-8")) if ENV_READY else {"verdict": "BLOCKED", "blocker": "calibrated_environment_v1 published no calibration record"}
CALIBRATION_VERDICT = str(LIGHTING_CALIBRATION.get("verdict", "BLOCKED"))
if UPSTREAM:
    display(pd.DataFrame([{"role": role, "artifact": path.name, "bytes": (path.stat().st_size if path.is_file() else -1), "sha256": (run.sha256_file(path)[:16] if path.is_file() else "directory")} for role, path in UPSTREAM.items()]))
stage.done("MEASURED" if not UPSTREAM_MISSING else "BLOCKED", found=len(UPSTREAM), missing=",".join(UPSTREAM_MISSING) or "none", calibration_verdict=CALIBRATION_VERDICT, raw_package=RAW_PACKAGE_PRESENT)

# %% [markdown]
# ### 2.3 The Composed Scene This Stage Renders
#
# Open the consumed labelled scene once, measure its envelope and count its active meshes, so every render section below frames a scene this run proved it can load.

# %%
# open the labelled scene and measure the envelope the cameras and zones were derived from
stage = report.start("SCENE OPEN", ready=SCENE_READY, scene=(UPSTREAM["labelled_scene"].name if SCENE_READY else "absent"))
ENVELOPE_RADIUS_M = float("nan")
LABELLED_ACTIVE_MESHES = 0
if not SCENE_READY:
    report.blocked("SCENE OPEN", "labelled_scene_absent", producer="labels_and_zones_v1", needed="interface/scene_v1_1_candidate.usda")
    stage.done("BLOCKED", reason="the labelled scene is not published by a green labels_and_zones_v1 run under this attempt")
else:
    # the stage handle is held in a name: a temporary would be freed mid-traversal and expire the range
    LABELLED_STAGE_OPEN = Usd.Stage.Open(str(UPSTREAM["labelled_scene"]))
    ENVELOPE = scene.envelope(LABELLED_STAGE_OPEN)
    ENVELOPE_RADIUS_M = float(ENVELOPE["radius_m"])
    LABELLED_ACTIVE_MESHES = sum(1 for p in LABELLED_STAGE_OPEN.Traverse() if UsdGeom.Mesh(p))
    display(pd.DataFrame([{"scene": UPSTREAM["labelled_scene"].name, "active_meshes": LABELLED_ACTIVE_MESHES, "radius_m": round(ENVELOPE_RADIUS_M, 4), "centre": [round(float(v), 3) for v in ENVELOPE["centre"]]}]))
    stage.done("MEASURED", active_meshes=LABELLED_ACTIVE_MESHES, radius_m=ENVELOPE_RADIUS_M)

# %% [markdown]
# ## 3. Throughput Baseline
#
# ### 3.1 Budget Assertion & The Baseline Scene
#
# The baseline is the first device stage of the run. The labelled scene carries no lights of its own, so the baseline wraps it under the calibrated epoch environment, and the budget is asserted before anything launches. A shortfall blocks the stage with its measured deficit; it does not shrink the render to fit, because a baseline measured at a smaller configuration would size every later sweep wrongly.

# %%
# wrap the labelled scene under the epoch environment and assert the granted budget covers the configured render
TEL.set_phase("throughput_baseline")
stage = report.start("RENDER BUDGET", required_mib=RENDER_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, shards=GRANTED.shards, slice_mib=GRANTED.slice_mib, px=f"{RENDER_BASELINE_WIDTH}x{RENDER_BASELINE_HEIGHT}", total_spp=RENDER_BASELINE_TOTAL_SPP)
RENDER_BLOCKED_REASON = ""
BASELINE_SCENE = RUN.dir("usd") / "baseline_scene.usda"
if not (SCENE_READY and ENV_READY):
    RENDER_BLOCKED_REASON = f"upstream absent: labelled_scene_ready={SCENE_READY} environment_ready={ENV_READY}"
else:
    validation_sun.wrap(BASELINE_SCENE, [UPSTREAM["environment_epoch"], UPSTREAM["labelled_scene"]], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    RUN.register(BASELINE_SCENE, role="usd")
    try:
        allocation.require(GRANTED, RENDER_REQUIRED_MIB, what=f"the {RENDER_BASELINE_WIDTH}x{RENDER_BASELINE_HEIGHT} render baseline at {RENDER_BASELINE_TOTAL_SPP} spp")
    except allocation.AllocationError as exc:
        RENDER_BLOCKED_REASON = str(exc)
RENDER_CAN_RUN = not RENDER_BLOCKED_REASON
display(pd.DataFrame([{
    "required_mib": RENDER_REQUIRED_MIB,
    "granted_mib": GRANTED.budget_mib,
    "covered_by_profile": allocation.profile_for(RENDER_REQUIRED_MIB, GRANTED.slice_mib or int(SHARD_ENV["GPU_SHARD_BUDGET_MIB"])),
    "baseline_scene": BASELINE_SCENE.name if BASELINE_SCENE.exists() else "not authored",
    "can_run": RENDER_CAN_RUN,
    "blocker": RENDER_BLOCKED_REASON or "none",
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED" if RENDER_CAN_RUN else "BLOCKED", can_run=RENDER_CAN_RUN, required_mib=RENDER_REQUIRED_MIB, granted_mib=GRANTED.budget_mib)

# %% [markdown]
# ### 3.2 The Baseline Measurement
#
# The render runs as a container job step inside this notebook's own allocation, taking no additional slices. Where the allocation cannot carry it the stage records blocked with the exact deficit, and the acceptance criterion below stays blocked rather than passing on an unmeasured number.

# %%
# run the render baseline as an in-allocation container step, or record precisely why it could not run
stage = report.start("RENDER BASELINE", frames=RENDER_BASELINE_FRAMES, warmup=RENDER_BASELINE_WARMUP_FRAMES, total_spp=RENDER_BASELINE_TOTAL_SPP, px=f"{RENDER_BASELINE_WIDTH}x{RENDER_BASELINE_HEIGHT}", mode="in-allocation job step")
RENDER_SIDECAR = RUN.dir("renders") / "render_baseline.json"
RENDER_RESULT: dict[str, object] = {}
RENDER_MEASURED = False
if not RENDER_CAN_RUN:
    report.blocked("RENDER BASELINE", "admission_failed", required_mib=RENDER_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=RENDER_BLOCKED_REASON)
else:
    kit_contract = kitcontract.build(exposure=exposure.ExposureSettings(), denoiser=RENDER_DENOISER, experience=KIT_EXPERIENCE)
    contract_path = RUN.write_json(RUN.dir("renders") / "kit_contract.json", kit_contract, role="config")
    try:
        step = container.run_step(
            [
                container.PYTHON, "-m", "programs.render_baseline",
                "--stage", str(BASELINE_SCENE),
                "--out", str(RENDER_SIDECAR),
                "--frames", str(RENDER_BASELINE_FRAMES),
                "--warmup-frames", str(RENDER_BASELINE_WARMUP_FRAMES),
                "--total-spp", str(RENDER_BASELINE_TOTAL_SPP),
                "--width", str(RENDER_BASELINE_WIDTH),
                "--height", str(RENDER_BASELINE_HEIGHT),
                "--contract", str(contract_path),
            ],
            log_path=RUN.dir("logs") / "render_baseline.log",
            timeout_s=RENDER_BASELINE_TIMEOUT_S,
            env={"DT_KIT_CONTRACT": str(contract_path)},
            check=False,
        )
        if RENDER_SIDECAR.exists():
            RENDER_RESULT = json.loads(RENDER_SIDECAR.read_text(encoding="utf-8"))
            RUN.register(RENDER_SIDECAR, role="sidecar")
            RENDER_MEASURED = True
            stage.step(s_per_frame_median=RENDER_RESULT["s_per_frame_median"], peak_mib=RENDER_RESULT["peak_mib"], frames=RENDER_RESULT["frames_measured"])
        else:
            report.blocked("RENDER BASELINE", "container_step_failed", returncode=step.returncode, log=step.log_path)
    except container.ContainerError as exc:
        report.blocked("RENDER BASELINE", "container_step_unavailable", detail=str(exc))
if RENDER_MEASURED:
    display(pd.DataFrame([RENDER_RESULT]).T.rename(columns={0: "value"}))
    TRACKER.metrics({"s_per_frame_median": float(RENDER_RESULT["s_per_frame_median"]), "peak_mib": float(RENDER_RESULT["peak_mib"])})
    TRACKER.artifact(RENDER_SIDECAR)
    stage.done("MEASURED", s_per_frame_median=RENDER_RESULT["s_per_frame_median"], peak_mib=RENDER_RESULT["peak_mib"], sidecar=RENDER_SIDECAR.name)
else:
    stage.done("BLOCKED", reason="no GPU measurement was taken, so no throughput number exists to cite", scheduler_reachable=GRANTED.in_allocation)

# %% [markdown]
# ### 3.3 Baseline Figure
#
# Per-frame timings with the median marked, which is the number that sizes every later sweep. Where the baseline is blocked the stage says so in its output and draws nothing, because a chart of an unmeasured quantity would be an invention.

# %%
# plot the per-frame timings, or state why there is nothing to show
stage = report.start("BASELINE FIGURE", measured=RENDER_MEASURED)
if not RENDER_MEASURED:
    stage.done("SKIPPED", reason="nothing to show: the render baseline did not run, so there are no timings to plot")
else:
    timings = RENDER_RESULT.get("per_frame_s", [])
    fig, ax = plt.subplots(figsize=(10, 4.4))
    if timings:
        ax.plot(range(1, len(timings) + 1), timings, marker="o")
    ax.axhline(float(RENDER_RESULT["s_per_frame_median"]), linestyle="--", color=figures.ACCENT, label=f"median {RENDER_RESULT['s_per_frame_median']:.3f} s")
    ax.set_xlabel("measured frame")
    ax.set_ylabel("seconds per frame")
    ax.set_title(f"Render throughput at {RENDER_BASELINE_WIDTH}x{RENDER_BASELINE_HEIGHT}, {RENDER_BASELINE_TOTAL_SPP} spp")
    ax.legend(fontsize=8)
    figures.publish(
        fig,
        RUN.dir("figures") / "render_baseline.png",
        subject="per-frame render time at the fixed baseline configuration with the median that sizes later sweeps",
        sidecar={"run_id": RUN.run_id, **{k: v for k, v in RENDER_RESULT.items() if k != "kit"}},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", frames=RENDER_RESULT["frames_measured"], median_s=RENDER_RESULT["s_per_frame_median"])

# %% [markdown]
# ## 4. Noise Floor & LOD Sweep
#
# ### 4.1 Consumed Candidates & Protected Structures
#
# The level-of-detail candidates are consumed from the geometry rebuild's newest green run rather than regenerated, so the sweep measures the layers the release will actually ship. The consumed report already proves UV preservation and that no protected mesh moved; what this stage adds is the release requirement that every configured prefix protects at least one mesh on every candidate, counted independently so the mirror, every sunshield layer and the secondary support are proven present.

# %%
# read the consumed candidate report and count the protected meshes under every required prefix on every candidate
TEL.set_phase("noise_floor_and_lod_sweep")
stage = report.start("LOD CANDIDATES", ready=LOD_READY, require=LOD_REQUIRE_PROTECTED)
LOD: dict = {"candidates": []}
LOD_TABLE = pd.DataFrame()
PROTECTED_TABLE = pd.DataFrame()
LOD_PRESERVED = False
CANDIDATE_FILES_PRESENT = False
SWEEP_SOURCE_SCENE: Path | None = None
REQUIRED_PREFIXES = [part.strip() for part in LOD_REQUIRE_PROTECTED.split(",") if part.strip()]
if not LOD_READY:
    report.blocked("LOD CANDIDATES", "geometry_upstream_absent", producer="geometry_rebuild_v1", needed="interface/lod_candidates.json")
    stage.done("BLOCKED", reason="no green geometry_rebuild_v1 run under this attempt publishes the candidate report")
else:
    LOD = json.loads(UPSTREAM["lod_candidates"].read_text(encoding="utf-8"))
    LOD_TABLE = pd.DataFrame(LOD["candidates"])
    source_scenes = {c["source_scene"] for c in LOD["candidates"]}
    if len(source_scenes) != 1:
        raise ValueError(f"the consumed candidates name {len(source_scenes)} source scenes; a sweep needs exactly one reference arm")
    SWEEP_SOURCE_SCENE = Path(next(iter(source_scenes)))
    CANDIDATE_FILES_PRESENT = SWEEP_SOURCE_SCENE.exists() and all(Path(c["scene"]).exists() for c in LOD["candidates"])
    protected_rows = []
    for candidate in LOD["candidates"]:
        candidate_scene_path = Path(candidate["scene"])
        counts = dict.fromkeys(REQUIRED_PREFIXES, 0)
        if candidate_scene_path.exists():
            candidate_stage_open = Usd.Stage.Open(str(candidate_scene_path))
            for prim in candidate_stage_open.Traverse():
                if not UsdGeom.Mesh(prim):
                    continue
                for prefix in REQUIRED_PREFIXES:
                    if prim.GetPath().HasPrefix(Sdf.Path(prefix)):
                        counts[prefix] += 1
        report_clean = not candidate["uv_failures"] and not candidate["protected_touched"] and not candidate["required_protected_missing"]
        protected_rows.append({"level": candidate["level"], "scene_present": candidate_scene_path.exists(), "report_clean": report_clean, "prefixes_missing": sum(1 for n in counts.values() if n == 0), **counts})
        stage.step(level=candidate["level"], scene_present=candidate_scene_path.exists(), report_clean=report_clean, prefixes_missing=protected_rows[-1]["prefixes_missing"])
    PROTECTED_TABLE = pd.DataFrame(protected_rows)
    LOD_PRESERVED = bool(len(PROTECTED_TABLE)) and CANDIDATE_FILES_PRESENT and bool(PROTECTED_TABLE["report_clean"].all()) and int(PROTECTED_TABLE["prefixes_missing"].sum()) == 0
    display(LOD_TABLE[["level", "target_ratio", "faces_before", "faces_after", "face_ratio", "points_after", "meshes_decimated", "protected_meshes", "bytes"]])
    display(PROTECTED_TABLE)
    stage.done("MEASURED" if LOD_PRESERVED else "FAILED", candidates=len(LOD_TABLE), preserved=LOD_PRESERVED, files_present=CANDIDATE_FILES_PRESENT, required_prefixes=len(REQUIRED_PREFIXES), source_scene=SWEEP_SOURCE_SCENE.name)

# %% [markdown]
# ### 4.2 The Compute Side Of The Curve
#
# The fidelity axis needs renders, which the sweep below takes. The compute axis does not: the configured metrics are properties of the candidates on disk, so plot and publish what is measurable now and the curve has half its axes before the sweep opens.

# %%
# chart and publish the geometric cost of each candidate, the half of the curve that needs no device
stage = report.start("LOD COMPUTE AXIS", candidates=len(LOD_TABLE), metrics=",".join(LOD_CURVE_METRICS))
if not len(LOD_TABLE):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.text(0.5, 0.5, "nothing to show:\nno candidate report is published by a green geometry_rebuild_v1 run", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_xticks([])
    ax.set_yticks([])
    figures.publish(fig, RUN.dir("figures") / "lod_compute_axis.png", subject="the compute axis of the fidelity curve, empty because no candidates were consumed", sidecar={"run_id": RUN.run_id, "candidates": 0}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="nothing to show: no consumed candidates, so there is no compute axis to plot")
else:
    # the metric names are schema handles into the candidate table; an unknown name fails loudly
    metric_columns = {"faces": "faces_after", "points": "points_after", "bytes": "bytes"}
    COMPUTE_AXIS = LOD_TABLE[["level", "target_ratio", *[metric_columns[m] for m in LOD_CURVE_METRICS]]]
    COMPUTE_AXIS_PATH = RUN.write_text(RUN.dir("reports") / "lod_compute_axis.csv", COMPUTE_AXIS.to_csv(index=False), role="table")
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
    fig.suptitle(f"Consumed level-of-detail candidates, {len(LOD_TABLE)} levels from {LOD_TABLE['faces_before'].iloc[0]:,} reference faces")
    figures.publish(fig, RUN.dir("figures") / "lod_compute_axis.png", subject="face count, retention and on-disk cost per consumed candidate, the compute axis of the fidelity curve", sidecar={"run_id": RUN.run_id, "candidates": LOD["candidates"], "metrics": LOD_CURVE_METRICS}, dpi=FIGURE_DPI)
    stage.done("MEASURED", candidates=len(LOD_TABLE), table=COMPUTE_AXIS_PATH.name, face_span=f"{LOD_TABLE['faces_after'].min():,}-{LOD_TABLE['faces_after'].max():,}")

# %% [markdown]
# ### 4.3 Sweep Cameras & Budget
#
# The sweep renders every arm at the same fixed cameras from the canonical rig, so the sweep frames match every other capture in the programme. Each arm wraps under the calibrated epoch environment because the rebuilt candidate carries no lights of its own, and the sweep is admissible only after the upstream Lambertian calibration gate passed; a shortfall, a missing upstream or an uncalibrated light blocks the sweep rather than shrinking it.

# %%
# load the mirror-facing views from the canonical rig and assert the budget and the calibration verdict
stage = report.start("SWEEP CAMERAS", rig=(UPSTREAM["camera_rig"].name if RIG_READY else "absent"), cameras=",".join(LOD_SWEEP_VIEW_NAMES), px=f"{LOD_RENDER_WIDTH}x{LOD_RENDER_HEIGHT}", ladder=",".join(str(s) for s in LOD_SWEEP_SPP_LADDER), repeats=NOISE_FLOOR_REPEATS, required_mib=LOD_REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
SWEEP_VIEWS: list[dict] = []
SWEEP_VIEWS_PATH: Path | None = None
SWEEP_BLOCKER = ""
if not (LOD_READY and CANDIDATE_FILES_PRESENT):
    SWEEP_BLOCKER = f"candidates unavailable: report_present={LOD_READY} files_present={CANDIDATE_FILES_PRESENT}"
elif not RIG_READY:
    SWEEP_BLOCKER = "no green geometry_rebuild_v1 run publishes interface/camera_rig_v1.json"
elif not ENV_READY:
    SWEEP_BLOCKER = "no green calibrated_environment_v1 run publishes the environment layer and calibration record"
else:
    SWEEP_VIEWS = renderstage.rig_views(UPSTREAM["camera_rig"], names=tuple(LOD_SWEEP_VIEW_NAMES))
    SWEEP_VIEWS_PATH = RUN.write_json(RUN.dir("renders") / "sweep_cameras.json", SWEEP_VIEWS, role="config")
    display(pd.DataFrame(SWEEP_VIEWS))
    try:
        allocation.require(GRANTED, LOD_REQUIRED_MIB, what=f"the noise-floor pilot and sweep at {LOD_RENDER_WIDTH}x{LOD_RENDER_HEIGHT}")
    except allocation.AllocationError as exc:
        SWEEP_BLOCKER = str(exc)
    if not SWEEP_BLOCKER and CALIBRATION_VERDICT != "PASS":
        SWEEP_BLOCKER = f"the upstream lighting calibration gate returned {CALIBRATION_VERDICT}, and an exposure calibrated against an unvalidated light measures nothing"
SWEEP_CAN_RUN = not SWEEP_BLOCKER
stage.done("MEASURED" if SWEEP_CAN_RUN else "BLOCKED", cameras=len(SWEEP_VIEWS), envelope_radius_m=ENVELOPE_RADIUS_M, can_run=SWEEP_CAN_RUN, blocker=SWEEP_BLOCKER or "none")

# %% [markdown]
# ### 4.4 The Pilot And The Sweep
#
# One container step renders the reference and every candidate at every camera, climbing the samples-per-pixel ladder by raising the path tracer's accumulation target per rung; the reference also renders one anchor frame past the top rung, because the measured accumulator is deterministic and repeats of a converged rung are identical. A second step renders the reference with the denoiser off, so the denoiser is a declared and measured condition rather than an undocumented default. Where the sweep cannot run the stage records the reason and the curve stays closed.

# %%
# run the pilot and sweep as in-allocation container steps, or record precisely why they could not run
stage = report.start("SWEEP", arms=1 + len(LOD_TABLE), cameras=len(SWEEP_VIEWS), repeats=NOISE_FLOOR_REPEATS, anchor_factor=LOD_FLOOR_ANCHOR_FACTOR, denoiser_off_repeats=LOD_DENOISER_OFF_REPEATS, harness_start_spp=LOD_RENDER_TOTAL_SPP, timeout_s=LOD_SWEEP_TIMEOUT_S)
SWEEP_DIR = RUN.dir("renders") / "sweep"
SWEEP_OFF_DIR = RUN.dir("renders") / "sweep_denoiser_off"
SWEEP_REPORT = SWEEP_DIR / "lod_sweep_report.json"
SWEEP_OFF_REPORT = SWEEP_OFF_DIR / "lod_sweep_report.json"
EXPOSURE_BASE = renderstage.exposure_from_knobs(K.values(), exposure_time_s=float(EXPOSURE_LADDER.split(",")[0]))
SWEEP_RESULTS: dict[str, object] = {}

def run_sweep(out_dir: Path, report_path: Path, *, arms: list[tuple[str, Path]], repeats: int, denoiser: bool, tag: str) -> dict[str, object]:
    """Run lod_sweep over the given arms, reusing a cached result when every input is unchanged."""
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = kitcontract.build(exposure=EXPOSURE_BASE, denoiser=denoiser, experience=KIT_EXPERIENCE)
    contract_path = out_dir / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    argv = [container.PYTHON, "-m", "programs.lod_sweep"]
    for name, stage_path in arms:
        argv += ["--arm", f"{name}={stage_path}"]
    argv += [
        "--cameras", str(SWEEP_VIEWS_PATH), "--repeats", str(repeats), "--spp-ladder", ",".join(str(s) for s in LOD_SWEEP_SPP_LADDER),
        "--floor-anchor-factor", str(LOD_FLOOR_ANCHOR_FACTOR),
        "--width", str(LOD_RENDER_WIDTH), "--height", str(LOD_RENDER_HEIGHT), "--denoiser", "on" if denoiser else "off",
        "--fidelity-threshold", str(LOD_FIDELITY_THRESHOLD), "--detect-ratio", str(LOD_DETECT_RATIO), "--stop-rule", "all",
        "--out-dir", str(out_dir), "--report", str(report_path), "--contract", str(contract_path),
        *renderstage.exposure_flags(K.values(), mode="ladder", exposure_time_s=EXPOSURE_BASE.exposure_time_s, scope=None),
    ]
    key = cache.cache_key(
        inputs=[*[p for _, s in arms for p in renderstage.stage_inputs(s)], SWEEP_VIEWS_PATH],
        knobs={"argv": cache.argv_identity(argv[3:]), "warmup": KIT_WARMUP_STEPS},
        image=renderstage.image_identity(),
        code=[PROGRAMS / name for name in renderstage.PROGRAM_FILES if (PROGRAMS / name).exists()],
    )
    hit = CACHE.lookup(key)
    if hit is not None:
        cache.Cache.materialise(hit, out_dir)
        stage.step(sweep=tag, status="CACHED", age_h=hit.age_s / 3600)
        return json.loads(report_path.read_text(encoding="utf-8"))
    step = container.run_step(argv, log_path=RUN.dir("logs") / f"lod_sweep_{tag}.log", timeout_s=LOD_SWEEP_TIMEOUT_S, env={"DT_KIT_CONTRACT": str(contract_path), "DT_KIT_WARMUP_STEPS": str(KIT_WARMUP_STEPS)}, check=False, cache_name="lod_sweep")
    # the report written before Kit closes is the verdict, not the exit code of a close that may be killed after it
    payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    if payload.get("status") != "MEASURED":
        raise RuntimeError(f"lod_sweep {tag} failed: report_status={payload.get('status', 'absent')} failure={payload.get('failure', '')} returncode={step.returncode} log={step.log_path}")
    CACHE.store(key, sorted(p for p in out_dir.iterdir() if p.is_file()), meta={"producer": f"{EXPERIMENT} sweep {tag}", "arms": [a for a, _ in arms]}, elapsed_s=step.elapsed_s)
    stage.step(sweep=tag, status="MEASURED", elapsed_s=step.elapsed_s, log=str(step.log_path))
    return json.loads(report_path.read_text(encoding="utf-8"))

if not SWEEP_CAN_RUN:
    report.blocked("SWEEP", "admission_failed", required_mib=LOD_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, calibration=CALIBRATION_VERDICT, detail=SWEEP_BLOCKER)
else:
    # each arm wraps under the epoch environment so the unlit candidate stack renders under the calibrated sun
    ARM_SOURCES = [("reference", SWEEP_SOURCE_SCENE), *[(str(c["level"]), Path(c["scene"])) for c in LOD["candidates"]]]
    ARMS = [(name, validation_sun.wrap(RUN.dir("usd") / f"sweep_{name}.usda", [UPSTREAM["environment_epoch"], scene_path], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)) for name, scene_path in ARM_SOURCES]
    for _, wrapper_path in ARMS:
        RUN.register(wrapper_path, role="usd")
    SWEEP_RESULTS["on"] = run_sweep(SWEEP_DIR, SWEEP_REPORT, arms=ARMS, repeats=NOISE_FLOOR_REPEATS, denoiser=RENDER_DENOISER, tag="denoiser_on" if RENDER_DENOISER else "denoiser_off")
    SWEEP_RESULTS["off"] = run_sweep(SWEEP_OFF_DIR, SWEEP_OFF_REPORT, arms=ARMS[:1], repeats=LOD_DENOISER_OFF_REPEATS, denoiser=False, tag="reference_denoiser_off")
    RUN.register(SWEEP_REPORT, role="report")
    RUN.register(SWEEP_OFF_REPORT, role="report")
SWEEP_MEASURED = "on" in SWEEP_RESULTS
stage.done("MEASURED" if SWEEP_MEASURED else "BLOCKED", measured=SWEEP_MEASURED, frames=len(SWEEP_RESULTS.get("on", {}).get("frames", [])), denoiser_off_frames=len(SWEEP_RESULTS.get("off", {}).get("frames", [])))

# %% [markdown]
# ### 4.5 Noise Floor, Fidelity Axis & Gate
#
# The noise floor per camera and rung is the repeat spread of the reference where repeats differ, and otherwise the convergence residual of the rung against the anchor frame; the rung at which the floor times the detect ratio drops below the fidelity threshold is the rung at which the instrument can resolve the question. The candidates' differences against the reference mean are measured on the subject pixels and published beside the floor, which is what the curve assembly and the decision below read.

# %%
# compute the noise floor, the candidate deltas and the gate, and publish them
stage = report.start("NOISE FLOOR", measured=SWEEP_MEASURED, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO, region=LOD_DELTA_REGION)
if SWEEP_MEASURED:
    LOD_GEOMETRY = {"reference": {"faces_after": LOD["candidates"][0]["faces_before"], "points_after": LOD["candidates"][0]["points_before"]}, **{c["level"]: c for c in LOD["candidates"]}}
    CURVE = imagecompare.build_lod_curve(SWEEP_RESULTS["on"], SWEEP_DIR, LOD_GEOMETRY, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO, region=LOD_DELTA_REGION)
    CURVE_OFF = imagecompare.build_lod_curve(SWEEP_RESULTS["off"], SWEEP_OFF_DIR, {"reference": LOD_GEOMETRY["reference"]}, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO, region=LOD_DELTA_REGION)
    reference_rows = CURVE[CURVE["level"] == "reference"]
    floors_by_rung = {int(row["spp"]): (float(row["noise_floor"]) if pd.notna(row["noise_floor"]) else None) for _, row in reference_rows.iterrows()}
    RESOLUTION_RUNG = imagecompare.resolution_rung(floors_by_rung, LOD_FIDELITY_THRESHOLD, LOD_DETECT_RATIO)
    NOISE_FLOOR_MEASURED = bool(len(reference_rows))
    SWEEP_ADMISSIBLE = RESOLUTION_RUNG is not None
    NOISE_FLOOR = {
        "per_rung": floors_by_rung,
        "estimator": reference_rows["noise_floor_estimator"].iloc[-1] if len(reference_rows) else "none",
        "repeats_identical": bool(reference_rows["repeats_identical"].any()) if len(reference_rows) else None,
        "denoiser_off_floor_per_rung": {int(r["spp"]): (float(r["noise_floor"]) if pd.notna(r["noise_floor"]) else None) for _, r in CURVE_OFF[CURVE_OFF["level"] == "reference"].iterrows()},
        "resolution_rung_spp": RESOLUTION_RUNG,
    }
    CURVE_PATH = RUN.write_text(RUN.dir("reports") / "lod_sweep_curve.csv", CURVE.to_csv(index=False), role="table")
    CURVE_OFF_PATH = RUN.write_text(RUN.dir("reports") / "lod_sweep_curve_denoiser_off.csv", CURVE_OFF.to_csv(index=False), role="table")
    display(CURVE[["level", "spp", "image_delta", "ssim", "noise_floor", "noise_floor_estimator", "detect_ratio", "detected", "s_per_frame", "peak_mib"]])
    for candidate in LOD["candidates"]:
        rows = CURVE[(CURVE["level"] == candidate["level"]) & (CURVE["spp"] == (RESOLUTION_RUNG if RESOLUTION_RUNG else CURVE["spp"].max()))]
        candidate["image_delta"] = float(rows["image_delta"].iloc[0]) if len(rows) and pd.notna(rows["image_delta"].iloc[0]) else None
        candidate["detect_ratio"] = float(rows["detect_ratio"].iloc[0]) if len(rows) and pd.notna(rows["detect_ratio"].iloc[0]) else None
        candidate["detected"] = bool(rows["detected"].iloc[0]) if len(rows) and pd.notna(rows["detected"].iloc[0]) else None
        candidate["s_per_frame"] = float(rows["s_per_frame"].iloc[0]) if len(rows) and pd.notna(rows["s_per_frame"].iloc[0]) else None
        candidate["peak_mib"] = float(rows["peak_mib"].iloc[0]) if len(rows) and pd.notna(rows["peak_mib"].iloc[0]) else None
        stage.step(level=candidate["level"], image_delta=candidate["image_delta"], detect_ratio=candidate["detect_ratio"], detected=candidate["detected"], s_per_frame=candidate["s_per_frame"])
else:
    NOISE_FLOOR_MEASURED = False
    SWEEP_ADMISSIBLE = False
    RESOLUTION_RUNG = None
    NOISE_FLOOR = {}
    CURVE = pd.DataFrame()
    CURVE_PATH = None
NOISE_FLOOR_PATH = RUN.write_json(RUN.dir("reports") / "noise_floor.json", {"measured": NOISE_FLOOR_MEASURED, **NOISE_FLOOR, "blocker": SWEEP_BLOCKER or "none"}, role="report")
GATE = {
    "sweep_admissible": SWEEP_ADMISSIBLE,
    "noise_floor_measured": NOISE_FLOOR_MEASURED,
    "resolution_rung_spp": RESOLUTION_RUNG,
    "entry_condition": f"the reference noise floor (repeat spread, or convergence residual against the {LOD_FLOOR_ANCHOR_FACTOR}x anchor when repeats are identical) times {LOD_DETECT_RATIO} must fall below the fidelity threshold {LOD_FIDELITY_THRESHOLD}",
    "blocker": SWEEP_BLOCKER or ("the ladder did not resolve the threshold at any rung" if NOISE_FLOOR_MEASURED and not SWEEP_ADMISSIBLE else "none"),
    "candidates_ready": len(LOD_TABLE),
    "configured_ladder": LOD_SWEEP_SPP_LADDER,
    "configured_resolution": [LOD_RENDER_WIDTH, LOD_RENDER_HEIGHT],
    "sweep_curve": str(CURVE_PATH) if CURVE_PATH else "absent",
}
GATE_PATH = RUN.write_json(RUN.dir("reports") / "sweep_gate.json", GATE, role="report")
display(pd.DataFrame([GATE]).T.rename(columns={0: "value"}))
stage.done("MEASURED" if NOISE_FLOOR_MEASURED else "BLOCKED", admissible=SWEEP_ADMISSIBLE, resolution_rung=RESOLUTION_RUNG or "none", floor=NOISE_FLOOR.get("per_rung", {}), gate=GATE_PATH.name)

# %% [markdown]
# ### 4.6 What The Sweep Rendered
#
# The frames themselves and the floor against the candidate separations per rung. A stage that produces a number and no picture is incomplete, so the reference renders are shown beside the curve they produced.

# %%
# show the reference frames and plot the floor against the candidate deltas per rung
stage = report.start("SWEEP FIGURE", measured=SWEEP_MEASURED)
if not SWEEP_MEASURED:
    stage.done("SKIPPED", reason="nothing to show: the sweep did not run, so there are no frames or deltas to plot")
else:
    views_loaded = [renders.load_sweep_frame(SWEEP_DIR, f) for f in SWEEP_RESULTS["on"]["frames"] if f["arm"] == "reference" and f["repeat"] == 0 and f["spp"] == max(LOD_SWEEP_SPP_LADDER)]
    fig = montage.grid_figure(views_loaded, kinds=("rgb", "depth"), max_views=len(SWEEP_VIEWS), title=f"Reference renders at {max(LOD_SWEEP_SPP_LADDER)} spp, {len(views_loaded)} cameras")
    figures.publish(fig, RUN.dir("figures") / "sweep_reference_frames.png", subject="the reference arm's rendered frames and depth at the top rung, one per sweep camera", sidecar={"run_id": RUN.run_id, "frames": [f["rgb"] for f in SWEEP_RESULTS["on"]["frames"] if f["arm"] == "reference" and f["repeat"] == 0]}, dpi=FIGURE_DPI)
    fig = montage.lod_curve_figure(CURVE, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO)
    figures.publish(fig, RUN.dir("figures") / "lod_sweep_curve.png", subject="candidate image difference against the reference and the measured noise floor per samples-per-pixel rung, with the detect ratio and the threshold", sidecar={"run_id": RUN.run_id, "curve": CURVE.to_dict(orient="records"), "resolution_rung_spp": RESOLUTION_RUNG, "noise_floor": NOISE_FLOOR}, dpi=FIGURE_DPI)
    stage.done("MEASURED", frames_shown=len(views_loaded), rungs=int(CURVE["spp"].nunique()), resolution_rung=RESOLUTION_RUNG or "none")

# %% [markdown]
# ## 5. Working-LOD Decision
#
# ### 5.1 Assembling Both Axes
#
# The compute axis is on disk from the consumed candidates and the fidelity axis comes from the sweep against its measured noise floor. Assemble the curve from both, stating plainly if the sweep did not run, because a curve presented as complete when half of it is absent would be the misleading result this gate exists to prevent.

# %%
# assemble the fidelity-versus-compute curve from the consumed candidates and the sweep
TEL.set_phase("working_lod_decision")
stage = report.start("LOD CURVE", threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO)
FIDELITY_AVAILABLE = NOISE_FLOOR_MEASURED and CURVE_PATH is not None
if FIDELITY_AVAILABLE:
    LOD_CURVE = CURVE.copy()
elif len(LOD_TABLE):
    LOD_CURVE = LOD_TABLE[["level", "target_ratio", "faces_after", "points_after", "bytes", "face_ratio", "point_ratio"]].copy()
else:
    LOD_CURVE = pd.DataFrame()
LOD_CURVE["fidelity_measured"] = FIDELITY_AVAILABLE
LOD_CURVE["sweep_admissible"] = bool(GATE.get("sweep_admissible"))
LOD_CURVE["resolution_rung_spp"] = GATE.get("resolution_rung_spp")
display(LOD_CURVE if len(LOD_CURVE) else pd.DataFrame([{"curve": "empty", "reason": "no candidates and no sweep frames"}]))
LOD_CURVE_PATH = RUN.write_text(RUN.dir("reports") / "lod_curve.csv", LOD_CURVE.to_csv(index=False), role="table")
stage.done("MEASURED", rows=len(LOD_CURVE), fidelity_axis_available=FIDELITY_AVAILABLE, sweep_admissible=bool(GATE.get("sweep_admissible")), blocker=str(GATE.get("blocker", "")), curve=LOD_CURVE_PATH.name)

# %% [markdown]
# ### 5.2 The Decision
#
# DP-G1-A picks the coarsest level whose renders are indistinguishable from the reference at the rung where the instrument can tell. Where the fidelity axis is not measured the decision defers with the blocker named, and the record cites the exact curve and gate files it was decided against so the number never floats free of its evidence.

# %%
# decide the working level where the curve supports it, and defer with the blocker named where it does not
stage = report.start("DP-G1-A", fidelity_available=FIDELITY_AVAILABLE, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO)
LOD_OVERLAYS = {str(c["level"]): Path(c["overlay"]) for c in LOD["candidates"]}
if FIDELITY_AVAILABLE:
    LOD_CURVE.attrs["reference"] = "reference"
    VERDICT_LOD = imagecompare.decide_working_lod(LOD_CURVE, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO)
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
    "curve_cited": str(LOD_CURVE_PATH), "curve_sha256": run.sha256_file(LOD_CURVE_PATH), "gate_cited": str(GATE_PATH), "gate_sha256": run.sha256_file(GATE_PATH),
    "candidate_report_cited": str(UPSTREAM["lod_candidates"]) if LOD_READY else "absent",
    "release_overlays": {k: str(v) for k, v in LOD_OVERLAYS.items()}, "decided_by_run": RUN.run_id,
}
DECISION_PATH = RUN.write_json(RUN.dir("interface") / "dp_g1_a_working_lod.json", DECISION, role="interface")
display(pd.DataFrame([{k: v for k, v in DECISION.items() if k not in ("admissible", "per_rung_floor", "release_overlays")}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", state=DECISION_STATE, working_lod=WORKING_LOD or "none", rung_spp=VERDICT_LOD.get("rung_spp"), record=DECISION_PATH.name)

# %% [markdown]
# ### 5.3 The Curve Behind The Decision

# %%
# plot the curve with the decision, or the compute axis alone with the missing axis named
stage = report.start("DECISION FIGURE", rows=len(LOD_CURVE), fidelity=FIDELITY_AVAILABLE)
if FIDELITY_AVAILABLE:
    fig = montage.lod_curve_figure(LOD_CURVE, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO, title=f"DP-G1-A, {DECISION_STATE}: working level {WORKING_LOD} at spp {VERDICT_LOD.get('rung_spp')}")
else:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    if len(LOD_CURVE):
        axes[0].plot(LOD_CURVE["faces_after"], LOD_CURVE["bytes"] / 2**20, marker="o")
    axes[0].set_xlabel("faces")
    axes[0].set_ylabel("layer size (MiB)")
    axes[0].set_title("Compute axis, measured" if len(LOD_CURVE) else "Compute axis, no candidates")
    axes[1].text(0.5, 0.5, f"nothing to show:\n{DECISION_REASON}", ha="center", va="center", transform=axes[1].transAxes, fontsize=9, color="#e5c07b")
    axes[1].set_title("Fidelity axis, not measured")
    fig.suptitle(f"DP-G1-A, {DECISION_STATE}")
figures.publish(
    fig,
    RUN.dir("figures") / "working_lod_decision.png",
    subject="the level-of-detail curve behind DP-G1-A with the noise floor, the detect ratio, the threshold and the decision",
    sidecar={"run_id": RUN.run_id, "decision": {k: v for k, v in DECISION.items() if k != "release_overlays"}, "curve": LOD_CURVE.to_dict(orient="records")},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", state=DECISION_STATE, rows=len(LOD_CURVE))

# %% [markdown]
# ## 6. Validation Render Set
#
# ### 6.1 Budget, Views & Per-View Validation Lighting
#
# The validation set is the release floor every package from here on must carry: every rig view path traced at the configured resolution and samples, each with a sidecar carrying the settings that produced it, because the floor is that a render reproduces from its sidecar rather than from someone's memory of how it was made.
#
# The epoch environment carries one distant sun, so any single direction leaves the cameras on the anti-sun side staring at unlit geometry that no exposure can recover; the frozen chain measured exactly that when the bus and lower three-quarter views returned zero subject radiance at every ladder point. Validation therefore authors a validationSun variant set beside the scene, one variant per rig view, each swinging the same calibrated light toward that camera by a configured azimuth and elevation offset from the camera direction. The variant carries orientation only; the calibrated intensity, colour and angular diameter compose unchanged from the upstream environment layer, and the labelled scene itself is untouched because the variants live in a separate layer composed by a wrapper stage.

# %%
# load the canonical rig views, author the per-view validationSun variant set beside the scene, and assert the budget
TEL.set_phase("validation_render_set")
stage = report.start("RENDER VALIDATE", rig=(UPSTREAM["camera_rig"].name if RIG_READY else "absent"), views=",".join(RENDER_VALIDATE_VIEW_NAMES) or "all", px=f"{RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}", total_spp=RENDER_VALIDATE_TOTAL_SPP, required_mib=RENDER_VALIDATE_REQUIRED_MIB, sun_offsets_deg=f"az={RENDER_SUN_AZIMUTH_OFFSET_DEG},el={RENDER_SUN_ELEVATION_OFFSET_DEG}")
VALIDATION_VIEWS: list[dict] = []
VALIDATION_SUN_DIRECTIONS: dict[str, list[float]] = {}
SCENE_VALIDATION = RUN.dir("usd") / "scene_v1_1_validation.usda"
RENDER_BLOCKER = ""
if not (SCENE_READY and RIG_READY and ENV_READY):
    RENDER_BLOCKER = f"upstream absent: labelled_scene_ready={SCENE_READY} rig_ready={RIG_READY} environment_ready={ENV_READY}"
    report.blocked("RENDER VALIDATE", "upstream_absent", detail=RENDER_BLOCKER)
else:
    VALIDATION_VIEWS = renderstage.rig_views(UPSTREAM["camera_rig"], names=tuple(RENDER_VALIDATE_VIEW_NAMES))
    VALIDATION_SUN_LAYER = RUN.dir("usd") / "validation_sun_v1.usda"
    VALIDATION_SUN_DIRECTIONS = validation_sun.author(
        VALIDATION_SUN_LAYER, VALIDATION_VIEWS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT,
        azimuth_offset_deg=RENDER_SUN_AZIMUTH_OFFSET_DEG, elevation_offset_deg=RENDER_SUN_ELEVATION_OFFSET_DEG,
        elevation_limit_deg=RENDER_SUN_ELEVATION_LIMIT_DEG, default_selection=RENDER_EXPOSURE_CALIBRATION_VIEW, step=stage.step,
    )
    RUN.register(VALIDATION_SUN_LAYER, role="usd")
    validation_sun.wrap(SCENE_VALIDATION, [VALIDATION_SUN_LAYER, UPSTREAM["environment_epoch"], UPSTREAM["labelled_scene"]], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
    RUN.register(SCENE_VALIDATION, role="usd")
    VALIDATION_VIEWS = [dict(view, variant={"set": validation_sun.VARIANT_SET, "selection": view["name"]}) for view in VALIDATION_VIEWS]
    display(pd.DataFrame(VALIDATION_VIEWS))
    try:
        allocation.require(GRANTED, RENDER_VALIDATE_REQUIRED_MIB, what=f"the {len(VALIDATION_VIEWS)}-view validation set at {RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}")
    except allocation.AllocationError as exc:
        RENDER_BLOCKER = str(exc)
RENDER_CAN_RUN = bool(VALIDATION_VIEWS) and not RENDER_BLOCKER
stage.done("MEASURED" if RENDER_CAN_RUN else "BLOCKED", views=len(VALIDATION_VIEWS), sun_variants=len(VALIDATION_SUN_DIRECTIONS), validation_scene=SCENE_VALIDATION.name, envelope_radius_m=ENVELOPE_RADIUS_M, can_run=RENDER_CAN_RUN, required_mib=RENDER_VALIDATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, blocker=RENDER_BLOCKER or "none")

# %% [markdown]
# ### 6.2 Running The Set
#
# The capture runs as a container job step inside this allocation, wrapped in an in-container Nsight Systems profile because this set is the configured representative stage. The renderer switches each view's validationSun variant before posing, brackets the exposure per view under that view's sun, chooses the time inside the band, then renders the view with every annotator and keeps the renderer's own label map beside each mask; the sidecar records the variant selection and the chosen ladder alongside the settings. A finished set with unchanged inputs is reused from the cache and reported as such. Where the budget cannot carry it, the stage blocks with its deficit; it does not silently render fewer views at a lower resolution and call the floor met.

# %%
# run the validation render set as an in-allocation container step, or record why it could not run
stage = report.start("CAPTURE", views=len(VALIDATION_VIEWS), mode="in-allocation job step", timeout_s=RENDER_VALIDATE_TIMEOUT_S, calibration_view=RENDER_EXPOSURE_CALIBRATION_VIEW, exposure_scope=RENDER_EXPOSURE_SCOPE, nsys=NSYS_STAGE or "off")
RENDER_DIR = RUN.dir("renders")
CAPTURE_REPORT = RENDER_DIR / "capture_report.json"
RENDERS_MEASURED = False
CAPTURE: dict = {}
CAPTURE_STATUS = "BLOCKED"
if not RENDER_CAN_RUN:
    report.blocked("CAPTURE", "admission_failed", detail=RENDER_BLOCKER or "no rig views resolved", required_mib=RENDER_VALIDATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
else:
    result = renderstage.capture(
        name="validation_set",
        render_category="presentation",
        stage_path=SCENE_VALIDATION,
        views=VALIDATION_VIEWS,
        out_dir=RENDER_DIR,
        log_path=RUN.dir("logs") / "capture.log",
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
        extra_flags=["--variant-prim", validation_sun.ENVIRONMENT_PATH, "--variant-settle-updates", str(RENDER_VARIANT_SETTLE_UPDATES)],
        nsys=NSYS_STAGE == "validation_set",
    )
    CAPTURE_STATUS = result.status
    if result.ok:
        CAPTURE = result.report
        RUN.register(CAPTURE_REPORT, role="report")
        RENDERS_MEASURED = True
        if result.nsys_rep is not None:
            RUN.register(result.nsys_rep, role="profile")
            NSYS_CSVS = perf.export_nsys_stats(result.nsys_rep, RUN.dir("reports") / "nsys", reports=tuple(NSYS_STATS_REPORTS))
            for csv_path in NSYS_CSVS:
                RUN.register(csv_path, role="table")
            stage.step(phase="nsys_stats", rep=result.nsys_rep.name, rep_mib=result.nsys_rep.stat().st_size / 2**20, csv_files=len(NSYS_CSVS))
    else:
        report.blocked("CAPTURE", "container_step_failed", detail=result.reason, log=str(result.log_path))
SIDECARS_COMPLETE = bool(CAPTURE.get("views", 0) == len(VALIDATION_VIEWS)) if RENDERS_MEASURED else False
stage.done(CAPTURE_STATUS if RENDERS_MEASURED else "BLOCKED", rendered=CAPTURE.get("views", 0), expected=len(VALIDATION_VIEWS), sidecars_complete=SIDECARS_COMPLETE)

# %% [markdown]
# ### 6.3 The Frames, Masks & Exposure
#
# The evidence of a render stage is the frames. Show every view with its depth, semantic and instance masks, list the classes the renderer produced, and plot the subject luminance per view against the exposure band. Where the set did not render the stage says so and draws the camera geometry only.

# %%
# show the rendered frames and masks, score the rendered classes, and plot the exposure per view
stage = report.start("RENDER FIGURE", rendered=RENDERS_MEASURED, views=len(VALIDATION_VIEWS))
RENDERED_CLASSES: list[str] = []
MASKS_AT_BAR = False
EXPOSURE_IN_BAND = 0
if RENDERS_MEASURED:
    LOADED = [renders.load_view(RENDER_DIR, v["name"]) for v in VALIDATION_VIEWS]
    RENDERED_CLASSES = sorted({cls for view in LOADED for cls in view["sidecar"]["semantic"]["classes_present"]})
    PER_VIEW = pd.DataFrame([{"view": v["name"], "sun_variant": (view["sidecar"].get("variant") or {}).get("selection", "none"), "classes_present": len(view["sidecar"]["semantic"]["classes_present"]), "unlabelled_fraction": view["sidecar"]["semantic"]["unlabelled_fraction"], "median": view["sidecar"]["rgb_stats"]["median"], "clipped_fraction": view["sidecar"]["rgb_stats"]["clipped_fraction"], "exposure_time_s": view["sidecar"]["exposure"]["exposure_time_s"]} for v, view in zip(VALIDATION_VIEWS, LOADED, strict=True)])
    display(PER_VIEW)
    EXPOSURE_IN_BAND = int(((PER_VIEW["median"] >= EXPOSURE_BAND_LOW) & (PER_VIEW["median"] <= EXPOSURE_BAND_HIGH) & (PER_VIEW["clipped_fraction"] <= EXPOSURE_CLIPPED_MAX)).sum())
    MASKS_AT_BAR = bool((PER_VIEW["classes_present"] >= REQUIRE_SEMANTIC_CLASSES).all() and (PER_VIEW["unlabelled_fraction"] <= MAX_UNLABELLED_FRACTION).all())
    fig = montage.grid_figure(LOADED, kinds=("rgb", "depth", "semantic", "instance"), max_views=len(LOADED), title=f"Validation render set, {len(LOADED)} views at {RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}, {RENDER_VALIDATE_TOTAL_SPP} spp")
    figures.publish(fig, RUN.dir("figures") / "render_montage.png", subject="every rendered view with its depth, semantic mask with the renderer's class legend, and instance mask", sidecar={"run_id": RUN.run_id, "views": [v["name"] for v in VALIDATION_VIEWS], "rendered_classes": RENDERED_CLASSES, "per_view": PER_VIEW.to_dict(orient="records")}, dpi=FIGURE_DPI)
    fig = montage.exposure_histogram_figure({view["sidecar"]["view"]: renders.subject_luminance(view, EXPOSURE_DEPTH_BACKGROUND_FACTOR) for view in LOADED}, band=(EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH), medians={row["view"]: row["median"] for _, row in PER_VIEW.iterrows()})
    figures.publish(fig, RUN.dir("figures") / "render_exposure.png", subject="subject-pixel luminance distribution per rendered view against the exposure band, each view under its own validation sun and calibrated exposure", sidecar={"run_id": RUN.run_id, "band": [EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH], "per_view": PER_VIEW.to_dict(orient="records"), "in_band": EXPOSURE_IN_BAND, "sun_directions": VALIDATION_SUN_DIRECTIONS}, dpi=FIGURE_DPI)
    stage.done("MEASURED", views=len(LOADED), rendered_classes=len(RENDERED_CLASSES), masks_at_bar=MASKS_AT_BAR, exposure_in_band=f"{EXPOSURE_IN_BAND}/{len(PER_VIEW)}")
elif VALIDATION_VIEWS:
    positions = np.array([v["position"] for v in VALIDATION_VIEWS])
    fig = plt.figure(figsize=(13, 4.8))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=60, color=figures.ACCENT)
    ax3d.set_xlabel("x (m)")
    ax3d.set_ylabel("y (m)")
    ax3d.set_zlabel("z (m)")
    ax3d.set_title(f"{len(VALIDATION_VIEWS)} camera presets around the target, nothing rendered")
    ax = fig.add_subplot(1, 2, 2)
    ax.text(0.5, 0.5, f"nothing to show:\n{RENDER_BLOCKER or 'the capture step did not produce a report'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    figures.publish(fig, RUN.dir("figures") / "render_montage.png", subject="camera preset positions for the validation render set, shown because the set did not render", sidecar={"run_id": RUN.run_id, "views": VALIDATION_VIEWS, "rendered": False, "blocker": RENDER_BLOCKER}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="nothing to show: the render set did not run, so there are no frames, masks or exposures to plot")
else:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.text(0.5, 0.5, f"nothing to show:\n{RENDER_BLOCKER or 'no rig views resolved'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_xticks([])
    ax.set_yticks([])
    figures.publish(fig, RUN.dir("figures") / "render_montage.png", subject="the validation render panel, empty because no rig views resolved", sidecar={"run_id": RUN.run_id, "views": [], "rendered": False, "blocker": RENDER_BLOCKER}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="nothing to show: no rig views resolved, so there is not even camera geometry to draw")

# %% [markdown]
# ## 7. Preset Renders & Reproduction Check
#
# ### 7.1 One Scene Per Preset, Metering Views & Budget
#
# Each preset composes into its own stage with the upstream lighting variant already selected, so the thing rendered is a file on disk that anyone can open and re-render. The views are the canonical rig, so the release set is pixel-comparable across presets and across stages. For each preset the capture brackets the exposure on that preset's metering view, chooses the exposure inside the band closest to the target, proves the renderer honours it with a darker probe, then renders the full preset view set at that exposure with every annotator. The metering view is computed from the preset's own sun geometry: the rig camera whose optical axis lies closest to the sun direction is the one photographing a lit subject, and metering anywhere else measures shadow rather than the light. The frozen chain proved that the hard way when the backlit preset's ladder, metered on an anti-sun camera, returned zero at every point.

# %%
# bring in the upstream preset layer, compose one stage per preset, compute the metering views, and assert the budget
TEL.set_phase("preset_renders_and_reproduction")
PRESETS = yaml.safe_load(LIGHTING_PRESETS.read_text(encoding="utf-8"))["presets"]
PRESET_NAMES = list(PRESETS)[:RELEASE_RENDER_PRESETS] if RELEASE_RENDER_PRESETS > 0 else list(PRESETS)
stage = report.start("LIGHTING SCENES", presets=len(PRESET_NAMES), of=len(PRESETS), views=",".join(RELEASE_RENDER_VIEW_NAMES) or "all", px=f"{LIGHTING_WIDTH}x{LIGHTING_HEIGHT}", total_spp=LIGHTING_TOTAL_SPP, required_mib=LIGHTING_REQUIRED_MIB, calibration_verdict=CALIBRATION_VERDICT)
PRESET_LAYER = RUN.dir("usd") / "lighting_presets_v1.usda"
PRESET_VIEWS: list[dict] = []
PRESET_SCENES: dict[str, Path] = {}
PRESET_CALIBRATION_VIEWS: dict[str, str] = {}
AUTHORED_VARIANTS: list[str] = []
LIGHTING_BLOCKER = ""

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

def preset_scene(name: str) -> Path:
    """Compose the labelled scene and every measured material layer the release ships under one lighting preset."""
    path = RUN.dir("usd") / f"scene_lighting_{name}.usda"
    lit = Usd.Stage.CreateNew(str(path)) if not path.exists() else Usd.Stage.Open(str(path))
    UsdGeom.SetStageUpAxis(lit, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(lit, CONTRACT_METERS_PER_UNIT)
    # the measured layers sit weaker than the labelled scene exactly as the release root orders them; without them the blankets, trusses and bus render on base materials
    lit.GetRootLayer().subLayerPaths = [validation_sun.sublayer_path(layer, path) for layer in (PRESET_LAYER, UPSTREAM["environment_epoch"], UPSTREAM["labelled_scene"], UPSTREAM["mli_and_truss"], UPSTREAM["bus_surface"], UPSTREAM["physics_layer"])]
    lit.OverridePrim("/World/Environment").GetVariantSet("lighting").SetVariantSelection(name)
    lit.SetDefaultPrim(lit.GetPrimAtPath("/World"))
    lit.GetRootLayer().Save()
    return path

if not (SCENE_READY and RIG_READY and ENV_READY and MATERIALS_READY and "physics_layer" in UPSTREAM):
    LIGHTING_BLOCKER = f"upstream absent: labelled_scene_ready={SCENE_READY} rig_ready={RIG_READY} environment_ready={ENV_READY} materials_ready={MATERIALS_READY} physics_ready={'physics_layer' in UPSTREAM}"
    report.blocked("LIGHTING SCENES", "upstream_absent", detail=LIGHTING_BLOCKER)
else:
    renderstage.publish_layer(UPSTREAM["lighting_presets_layer"], PRESET_LAYER)
    RUN.register(PRESET_LAYER, role="usd")
    # hold the stage in a name: a chained temporary drops the stage refcount and expires the prim handle
    preset_stage_open = Usd.Stage.Open(str(PRESET_LAYER))
    AUTHORED_VARIANTS = preset_stage_open.GetPrimAtPath("/World/Environment").GetVariantSet("lighting").GetVariantNames()
    if sorted(AUTHORED_VARIANTS) != sorted(PRESETS):
        raise RuntimeError(f"the upstream preset layer carries variants {sorted(AUTHORED_VARIANTS)} but the presets file names {sorted(PRESETS)}; the two must agree before anything renders")
    PRESET_VIEWS = renderstage.rig_views(UPSTREAM["camera_rig"], names=tuple(RELEASE_RENDER_VIEW_NAMES))
    for name in PRESET_NAMES:
        view_name, angle_deg = frontlit_view(PRESET_VIEWS, preset_sun_direction(PRESETS[name]))
        PRESET_CALIBRATION_VIEWS[name] = view_name
        stage.step(preset=name, calibration_view=view_name, camera_sun_angle_deg=round(angle_deg, 1))
    PRESET_SCENES = {name: preset_scene(name) for name in PRESET_NAMES}
    for name, path in PRESET_SCENES.items():
        RUN.register(path, role="usd")
        stage.step(preset=name, scene=path.name, kib=path.stat().st_size / 1024)
    display(pd.DataFrame(PRESET_VIEWS))
LIGHTING_WORKERS = min(RELEASE_CAPTURE_WORKERS, len(PRESET_SCENES)) if PRESET_SCENES else RELEASE_CAPTURE_WORKERS
LIGHTING_AGGREGATE_REQUIRED_MIB = LIGHTING_REQUIRED_MIB * LIGHTING_WORKERS
if not LIGHTING_BLOCKER:
    try:
        allocation.require(GRANTED, LIGHTING_AGGREGATE_REQUIRED_MIB, what=f"{LIGHTING_WORKERS} concurrent release-preset workers at {LIGHTING_WIDTH}x{LIGHTING_HEIGHT}")
    except allocation.AllocationError as exc:
        LIGHTING_BLOCKER = str(exc)
if not LIGHTING_BLOCKER and CALIBRATION_VERDICT != "PASS":
    LIGHTING_BLOCKER = f"the upstream lighting calibration verdict is {CALIBRATION_VERDICT} ({LIGHTING_CALIBRATION.get('blocker', 'no detail')}); a release rendered under an unvalidated light would measure the light's error, not the scene"
LIGHTING_CAN_RUN = not LIGHTING_BLOCKER
stage.done("MEASURED" if LIGHTING_CAN_RUN else "BLOCKED", scenes=len(PRESET_SCENES), views=len(PRESET_VIEWS), workers=LIGHTING_WORKERS, required_mib=LIGHTING_AGGREGATE_REQUIRED_MIB, calibration_views=",".join(f"{k}={v}" for k, v in PRESET_CALIBRATION_VIEWS.items()) or "none", can_run=LIGHTING_CAN_RUN, granted_mib=GRANTED.budget_mib, blocker=LIGHTING_BLOCKER or "none")

# %% [markdown]
# ### 7.2 Running The Presets
#
# One worker per independent lighting preset, because the frozen chain measured that independent presets reduce wall time without duplicating outputs while same-stage workers starve each other. A preset whose ladder never reaches the band fails this bar with its curve recorded rather than being rendered at whatever came out.

# %%
# render each preset's release set under a ladder-calibrated exposure as in-allocation container steps, or record why not
stage = report.start("LIGHTING RENDERS", presets=len(PRESET_SCENES), views=len(PRESET_VIEWS), timeout_s=LIGHTING_TIMEOUT_S, ladder=EXPOSURE_LADDER, band=f"{EXPOSURE_BAND_LOW}-{EXPOSURE_BAND_HIGH}")
RENDER_POOL = RUN.dir("renders") / "validation"
RENDERED: dict[str, renderstage.CaptureResult] = {}
RENDER_FAILURES: dict[str, str] = {}
if not LIGHTING_CAN_RUN:
    report.blocked("LIGHTING RENDERS", "admission_failed", required_mib=LIGHTING_AGGREGATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, calibration=CALIBRATION_VERDICT, detail=LIGHTING_BLOCKER)
else:
    release_requests = {
        name: {
            "name": f"release_{name}", "stage_path": scene_path, "views": [{**view, "tag": name} for view in PRESET_VIEWS],
            "render_category": PRESETS[name]["category"],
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
# ### 7.3 Exposure Evidence & The Calibrated Variants
#
# Exposure is measured over the pixels the depth buffer says hit the observatory, not over the whole frame, and it is read from each preset's metering view sidecar, which carries the ladder the choice was made from, the chosen exposure, the renderer's readback of it and the probe. The metering view differs per preset because it is the camera the preset's sun actually lights, and it travels with the calibration in the published evidence. The calibration is then written onto each lighting variant of this run's preset layer copy and published beside the exposure record, so the release carries the exposure it was validated under.

# %%
# read the exposure each preset was rendered at, score it against the band, author it onto the variants, and publish
stage = report.start("EXPOSURE", presets=len(RENDERED), band=f"{EXPOSURE_BAND_LOW}-{EXPOSURE_BAND_HIGH}", clipped_max=EXPOSURE_CLIPPED_MAX, target_median=EXPOSURE_TARGET_MEDIAN)
exposure_rows = []
LADDERS: dict[str, dict] = {}
CALIBRATION: dict[str, dict] = {}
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
EXPOSURE_TABLE = pd.DataFrame(exposure_rows) if exposure_rows else pd.DataFrame(columns=["preset", "exposure_time_s", "median", "clipped_fraction", "at_bar"])
display(EXPOSURE_TABLE)
EXPOSURE_AT_BAR = bool(len(EXPOSURE_TABLE)) and bool(EXPOSURE_TABLE["at_bar"].all()) and len(EXPOSURE_TABLE) == len(PRESET_SCENES)
EXPOSURE_PATH = RUN.write_text(RUN.dir("reports") / "exposure_metrics.csv", EXPOSURE_TABLE.to_csv(index=False), role="table")
LADDER_ROWS = pd.DataFrame([{"preset": name, **point} for name, ladder in LADDERS.items() for point in ladder.get("points", [])])
LADDER_PATH = RUN.write_text(RUN.dir("reports") / "exposure_ladder.csv", LADDER_ROWS.to_csv(index=False), role="table")
EXPOSURE_V1 = {
    "schema": "lighting_exposure_v1", "measured_on_run": RUN.run_id, "band": [EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH], "target_median": EXPOSURE_TARGET_MEDIAN,
    "presets": {name: {**CALIBRATION[name], "calibration_view": PRESET_CALIBRATION_VIEWS[name], "median": float(EXPOSURE_TABLE.loc[EXPOSURE_TABLE["preset"] == name, "median"].iloc[0]), "clipped_fraction": float(EXPOSURE_TABLE.loc[EXPOSURE_TABLE["preset"] == name, "clipped_fraction"].iloc[0]), "reached_band": bool(LADDERS[name].get("reached_band")), "ladder": LADDERS[name]} for name in CALIBRATION},
    "presets_failed": RENDER_FAILURES,
    "blocker": LIGHTING_BLOCKER or "none",
}
EXPOSURE_V1_PATH = RUN.write_json(RUN.dir("interface") / "lighting_exposure_v1.json", EXPOSURE_V1, role="interface")
if CALIBRATION and PRESET_LAYER.exists():
    # write the measured exposure onto each calibrated variant of this run's preset layer copy
    calibrated_stage = Usd.Stage.Open(str(PRESET_LAYER))
    environment_prim = calibrated_stage.GetPrimAtPath("/World/Environment")
    variant_set = environment_prim.GetVariantSet("lighting")
    for name, values in CALIBRATION.items():
        variant_set.SetVariantSelection(name)
        with variant_set.GetVariantEditContext():
            for field, attr_name in exposure.STAGE_EXPOSURE_ATTRS.items():
                value = values[field]
                value_type = Sdf.ValueTypeNames.Bool if isinstance(value, bool) else (Sdf.ValueTypeNames.Int if isinstance(value, int) else Sdf.ValueTypeNames.Float)
                environment_prim.CreateAttribute(attr_name, value_type).Set(value)
        stage.step(calibrated_variant=name, exposure_time_s=values["exposure_time_s"])
    variant_set.SetVariantSelection(next(iter(PRESETS)))
    calibrated_stage.GetRootLayer().Save()
stage.done("MEASURED" if len(EXPOSURE_TABLE) else "BLOCKED", presets=len(EXPOSURE_TABLE), at_bar=EXPOSURE_AT_BAR, calibrated_variants=len(CALIBRATION), table=EXPOSURE_PATH.name, ladder_rows=len(LADDER_ROWS), record=EXPOSURE_V1_PATH.name)

# %% [markdown]
# ### 7.4 The Frames, Ladders & Luminance Distributions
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
    LOADED_PRESETS = {name: [renders.load_view(result.out_dir, v["name"]) for v in PRESET_VIEWS] for name, result in RENDERED.items()}
    VIEW_INDEX = {v["name"]: i for i, v in enumerate(PRESET_VIEWS)}
    calibration_views = [dict(LOADED_PRESETS[name][VIEW_INDEX[PRESET_CALIBRATION_VIEWS[name]]], name=f"{name}/{PRESET_CALIBRATION_VIEWS[name]}") for name in LOADED_PRESETS]
    fig = montage.grid_figure(calibration_views, kinds=("rgb", "depth", "semantic", "instance"), max_views=len(calibration_views), title=f"Metering view per preset at {LIGHTING_WIDTH}x{LIGHTING_HEIGHT}, {LIGHTING_TOTAL_SPP} spp")
    figures.publish(fig, RUN.dir("figures") / "preset_frames.png", subject="the metering view of every lighting preset with its depth, semantic mask and instance mask under the calibrated exposure", sidecar={"run_id": RUN.run_id, "presets": list(LOADED_PRESETS), "calibration_views": PRESET_CALIBRATION_VIEWS, "rows": EXPOSURE_TABLE.to_dict(orient="records")}, dpi=FIGURE_DPI)
    for name, ladder in LADDERS.items():
        stage.step(preset=name, ladder_points=len(ladder.get("points", [])), reached_band=ladder.get("reached_band"))
        if ladder.get("points"):
            fig = montage.ladder_figure(ladder["points"], band=(EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH), chosen=ladder.get("chosen"), title=f"Exposure ladder, preset {name}, reached_band={ladder.get('reached_band')}")
            figures.publish(fig, RUN.dir("figures") / f"exposure_ladder_{name}.png", subject=f"subject median, clipped fraction and subject fraction against exposure time for preset {name}, with the band and the chosen point", sidecar={"run_id": RUN.run_id, "preset": name, "ladder": ladder}, dpi=FIGURE_DPI)
    samples = {}
    for name, views_loaded in LOADED_PRESETS.items():
        view = views_loaded[VIEW_INDEX[PRESET_CALIBRATION_VIEWS[name]]]
        rgb = view["arrays"]["rgb"].astype(np.float64)[..., :3] / 255.0
        depth = view["arrays"]["distance_to_camera"]
        cut = view["sidecar"]["rgb_stats"]["background_cut_m"]
        mask = np.isfinite(depth) & (depth > 0) & (depth < cut)
        samples[name] = (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722)[mask]
    fig = montage.exposure_histogram_figure(samples, band=(EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH), medians={row["preset"]: row["median"] for _, row in EXPOSURE_TABLE.iterrows() if pd.notna(row["median"])})
    figures.publish(fig, RUN.dir("figures") / "exposure_evidence.png", subject="subject-pixel luminance distribution for each lighting preset under its calibrated exposure against the band", sidecar={"run_id": RUN.run_id, "rows": EXPOSURE_TABLE.to_dict(orient="records"), "band": [EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH], "clipped_max": EXPOSURE_CLIPPED_MAX}, dpi=FIGURE_DPI)
    stage.done("MEASURED", presets=len(LOADED_PRESETS), at_bar=EXPOSURE_AT_BAR, ladders=sum(1 for ladder in LADDERS.values() if ladder.get("points")))

# %% [markdown]
# ### 7.5 Reproducing A Render From Its Sidecar Alone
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
        width=int(sidecar["width"]), height=int(sidecar["height"]), total_spp=int(sidecar["total_spp"]), knobs=replay_knobs, render_category=sidecar["render_category"],
        exposure_mode="fixed", exposure_time_s=float(sidecar["exposure"]["exposure_time_s"]), exposure_scope="set", annotators="rgb,distance_to_camera",
        require_semantic_classes=0, timeout_s=LIGHTING_TIMEOUT_S, cache=CACHE,
    )
    if not replay.ok:
        report.blocked("REPRODUCTION", "replay_step_failed", preset=subject, detail=replay.reason)
    else:
        replay_view = renders.load_view(replay.out_dir, f"{subject_view}_replay")
        original_median = float(EXPOSURE_TABLE.loc[EXPOSURE_TABLE["preset"] == subject, "median"].iloc[0])
        replay_median = float(replay_view["sidecar"]["rgb_stats"]["median"])
        REPRODUCTION = pd.DataFrame([{"preset": subject, "original_median": original_median, "replay_median": replay_median, "delta": abs(replay_median - original_median), "replay_exposure_time_s": replay_view["sidecar"]["exposure"]["exposure_time_s"]}])
REPRODUCIBLE = bool(len(REPRODUCTION)) and bool((REPRODUCTION["delta"] <= EXPOSURE_REPRODUCTION_TOLERANCE).all())
display(REPRODUCTION if len(REPRODUCTION) else pd.DataFrame([{"reproduction": "not measured", "reason": "no render to reproduce or the check is disabled"}]))
stage.done("MEASURED" if len(REPRODUCTION) else "BLOCKED", reproduced=len(REPRODUCTION), reproducible=REPRODUCIBLE, tolerance=EXPOSURE_REPRODUCTION_TOLERANCE)

# %% [markdown]
# ## 8. Rebuild Filmstrip
#
# ### 8.1 The rebuildStage Variant Set
#
# The release claims the telescope was reconstructed from raw source data in auditable steps, so the steps are authored into the scene itself as a `rebuildStage` variant set rather than narrated. Each variant references a per-stage root composing a cumulative subset of the consumed upstream stack, from the delivered export and the untouched GLB conversion up to the full labelled candidate. The last two stages compose identical layer stacks by construction, so their rendered difference measures pure sampler noise and becomes the significance floor every other transition is read against.

# %%
# assemble the stage sequence from the consumed layers, author the per-stage roots and the variant set, and verify switching
TEL.set_phase("rebuild_filmstrip")
FILMSTRIP_STACK_READY = RAW_PACKAGE_PRESENT and GEOMETRY_LAYERS_READY and MATERIALS_READY and SCENE_READY and ENV_READY
stage = report.start("REBUILD STAGES", variant_set=REBUILD_VARIANT_SET, raw_present=RAW_PACKAGE_PRESENT, stack_ready=FILMSTRIP_STACK_READY)
REBUILD_DIR = RUN.dir("usd") / "rebuild"
REBUILD_REPORT_PATH = RUN.dir("reports") / "rebuild_stages.json"
REBUILD: dict = {"variant_checks": []}
REBUILD_SEQUENCE: list[dict] = []
STAGE_ROOTS: dict[str, Path] = {}
REBUILD_CONFIG: Path | None = None
REBUILD_PASSED = False
rebuild_code = -1
if not FILMSTRIP_STACK_READY:
    stage.done("BLOCKED", reason=f"upstream stack incomplete: raw={RAW_PACKAGE_PRESENT} geometry_layers={GEOMETRY_LAYERS_READY} materials={MATERIALS_READY} scene={SCENE_READY} environment={ENV_READY}")
else:
    RAW_DIR = UPSTREAM["raw_package"]
    RAW_IMPORT_REPORT = json.loads((RAW_DIR / "raw_import_report.json").read_text(encoding="utf-8"))
    RAW_ALIGNMENT = json.loads((RAW_DIR / "raw_alignment.json").read_text(encoding="utf-8"))
    RAW_IMPORT_USD = RAW_DIR / Path(RAW_IMPORT_REPORT["out_usd"]).name
    RAW_ALIGNED_LAYER = RAW_DIR / RAW_ALIGNMENT["aligned_layer"]
    for required_file in (RAW_IMPORT_USD, RAW_ALIGNED_LAYER):
        if not required_file.exists():
            raise FileNotFoundError(f"the raw import package names {required_file.name} but it is absent from {RAW_DIR}")
    # a converter-merged model rebuilds over the demuxed working reference the geometry stage published, the same source every other stage composes
    REFERENCE_FOR_COMPOSE = UPSTREAM.get("reference_demuxed", REFERENCE_STAGE)
    # the final stack is the labelled scene's own sublayer stack read from its root layer, plus the epoch environment
    labelled_root = Usd.Stage.Open(str(UPSTREAM["labelled_scene"])).GetRootLayer()
    LABELLED_SUBLAYERS = [Path(p) if Path(p).is_absolute() else (UPSTREAM["labelled_scene"].parent / p).resolve() for p in labelled_root.subLayerPaths]
    FINAL_STACK = [str(p) for p in (*LABELLED_SUBLAYERS, UPSTREAM["environment_epoch"])]
    # the finished scene carries the physics overlay; physics_bound and final share this stack so their delta is the sampler noise floor
    PHYSICS_STACK = [*FINAL_STACK, str(UPSTREAM["physics_layer"])]
    ENV_LAYER = str(UPSTREAM["environment_epoch"])
    HIERARCHY_LAYERS = [str(UPSTREAM["rebuilt_compose"]), str(UPSTREAM["segments_overlay"]), str(UPSTREAM["subtree_overlay"])]
    MEASURED_LAYERS = [str(UPSTREAM["measured_materials"]), str(UPSTREAM["mli_and_truss"])]
    REBUILD_SEQUENCE = [
        {"name": "source_reference", "source": str(REFERENCE_FOR_COMPOSE), "sublayers": [ENV_LAYER], "note": "the delivered reference export under the calibrated sun, the target every rebuild stage is read against"},
        {"name": "raw_import", "source": str(RAW_IMPORT_USD), "sublayers": [ENV_LAYER], "note": "the GLB conversion exactly as omni.kit.asset_converter wrote it, axes and scale untouched, framed by the rig fit onto the raw envelope"},
        {"name": "normalized", "source": None, "sublayers": [str(RAW_ALIGNED_LAYER), ENV_LAYER], "note": "the conversion rotated to the contract up axis and scaled onto the reference envelope"},
        {"name": "segments_extracted", "source": None, "sublayers": [str(UPSTREAM["segments_overlay"]), ENV_LAYER], "note": "the posable primary mirror segments alone, rebuilt from source geometry"},
        {"name": "hierarchy_rebuilt", "source": str(REFERENCE_FOR_COMPOSE), "sublayers": [*HIERARCHY_LAYERS, ENV_LAYER], "note": "the full component hierarchy with claimed source copies deactivated, unshaded"},
        {"name": "materials_bound", "source": str(REFERENCE_FOR_COMPOSE), "sublayers": [*HIERARCHY_LAYERS, ENV_LAYER, *MEASURED_LAYERS], "note": "measured physical materials bound on the rebuilt hierarchy, untextured"},
        {"name": "textures_bound", "source": str(REFERENCE_FOR_COMPOSE), "sublayers": [*HIERARCHY_LAYERS, ENV_LAYER, str(UPSTREAM["material_library"]), *MEASURED_LAYERS], "note": "the recovered textured library composed over the measured materials"},
        {"name": "semantics_bound", "source": str(REFERENCE_FOR_COMPOSE), "sublayers": FINAL_STACK, "note": "the labelled candidate's own stack under the calibrated sun, semantic classes and invisible safety zones on every active mesh"},
        {"name": "physics_bound", "source": str(REFERENCE_FOR_COMPOSE), "sublayers": PHYSICS_STACK, "note": "the labelled stack with the physics overlay composed, colliders and cited masses on every active mesh"},
        {"name": "final", "source": str(REFERENCE_FOR_COMPOSE), "sublayers": PHYSICS_STACK, "note": "the identical physics-bound stack again; its delta against physics_bound is the sampler noise floor"},
    ]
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
# ### 8.2 Rendering Every Stage Under Per-View Suns At Per-View Exposures
#
# The filmstrip is pixel-comparable down each column only if nothing but the scene changes between rows, so every stage renders through the canonical rig at one resolution, with each view under its own validation sun orientation and its own calibrated exposure held fixed across all stages. The one exception is framing on the raw row: the conversion keeps its source axes and units, which for an arbitrary source scale places it entirely outside the rig, so its row maps the same rig onto the raw envelope recorded by the alignment instead of metering a blind black frame. The final stage calibrates one exposure per view with the shared ladder, then every other stage renders fixed at the times the final stage chose, so a dark stage reads as a property of that stage rather than of the metering. Annotators stay at rgb and depth and the semantic-class gate is off, because the early stages carry no semantic labels yet.

# %%
# author the per-view filmstrip suns, wrap the rebuild roots, then render final under the ladder and every other stage fixed per view
stage = report.start("FILMSTRIP RENDERS", stages=len(STAGE_ROOTS), views=",".join(FILMSTRIP_VIEW_NAMES) or "all", px=f"{FILMSTRIP_WIDTH}x{FILMSTRIP_HEIGHT}", total_spp=FILMSTRIP_TOTAL_SPP, required_mib=FILMSTRIP_REQUIRED_MIB, sun_offsets_deg=f"{FILMSTRIP_SUN_AZIMUTH_OFFSET_DEG:g}/{FILMSTRIP_SUN_ELEVATION_OFFSET_DEG:g}")
FILMSTRIP_POOL = RUN.dir("renders") / "rebuild"
FILMSTRIP_VIEWS: list[dict] = []
FILMSTRIP_RENDERS: dict[str, renderstage.CaptureResult] = {}
FILMSTRIP_FAILURES: dict[str, str] = {}
FILMSTRIP_EXPOSURE_BY_VIEW: dict[str, float] = {}
FILMSTRIP_WORKERS = min(FILMSTRIP_CAPTURE_WORKERS, max(1, len(STAGE_ROOTS) - 1))
FILMSTRIP_AGGREGATE_REQUIRED_MIB = FILMSTRIP_REQUIRED_MIB * FILMSTRIP_WORKERS
FILMSTRIP_BLOCKER = "" if FILMSTRIP_STACK_READY else "the rebuild stack is incomplete, so there are no roots to render"
if not FILMSTRIP_BLOCKER and not RIG_READY:
    FILMSTRIP_BLOCKER = "no green geometry_rebuild_v1 run publishes interface/camera_rig_v1.json"
if not FILMSTRIP_BLOCKER:
    try:
        allocation.require(GRANTED, FILMSTRIP_AGGREGATE_REQUIRED_MIB, what=f"{FILMSTRIP_WORKERS} concurrent filmstrip workers at {FILMSTRIP_WIDTH}x{FILMSTRIP_HEIGHT}")
    except allocation.AllocationError as exc:
        FILMSTRIP_BLOCKER = str(exc)
if FILMSTRIP_BLOCKER:
    report.blocked("FILMSTRIP RENDERS", "admission_failed", required_mib=FILMSTRIP_AGGREGATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=FILMSTRIP_BLOCKER)
elif not REBUILD_PASSED:
    report.blocked("FILMSTRIP RENDERS", "variant_set_not_at_bar", exit_code=rebuild_code)
else:
    FILMSTRIP_RIG_VIEWS = renderstage.rig_views(UPSTREAM["camera_rig"], names=tuple(FILMSTRIP_VIEW_NAMES))
    FILMSTRIP_VIEWS = [dict(view, variant={"set": validation_sun.VARIANT_SET, "selection": view["name"]}) for view in FILMSTRIP_RIG_VIEWS]
    if RELEASE_CALIBRATION_VIEW not in [v["name"] for v in FILMSTRIP_VIEWS]:
        raise ValueError(f"filmstrip views {[v['name'] for v in FILMSTRIP_VIEWS]} must include the calibration view {RELEASE_CALIBRATION_VIEW}")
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
        name=f"rebuild_{calibration_name}", stage_path=FILMSTRIP_STAGE_ROOTS[calibration_name], render_category="presentation",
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
        # the rig is authored against the aligned envelope; the raw conversion keeps its source units, so its row scales the rig about the aligned centre onto the raw envelope, an orientation-free bounding-sphere fit that leaves the model untouched
        RAW_FIT_FACTOR = float(RAW_ALIGNMENT["raw_envelope"]["radius_m"]) / float(RAW_ALIGNMENT["aligned_envelope"]["radius_m"])
        RAW_FIT_CENTRE = np.array(RAW_ALIGNMENT["raw_envelope"]["centre"], dtype=float)
        RAW_ALIGNED_CENTRE = np.array(RAW_ALIGNMENT["aligned_envelope"]["centre"], dtype=float)

        def rig_fit_to_raw(view: dict) -> dict:
            """Map one rig view onto the raw conversion's own envelope so the untouched import is framable at any source scale."""
            mapped = {axis: (RAW_FIT_CENTRE + (np.array(view[axis], dtype=float) - RAW_ALIGNED_CENTRE) * RAW_FIT_FACTOR).tolist() for axis in ("position", "look_at")}
            return {**view, **mapped}

        stage.step(raw_fit_factor=round(RAW_FIT_FACTOR, 4), raw_radius_m=round(float(RAW_ALIGNMENT["raw_envelope"]["radius_m"]), 2), aligned_radius_m=round(float(RAW_ALIGNMENT["aligned_envelope"]["radius_m"]), 2))
        if FILMSTRIP_OWN_EXPOSURE_STAGES and FILMSTRIP_OWN_EXPOSURE_CALIBRATION_VIEW and FILMSTRIP_OWN_EXPOSURE_CALIBRATION_VIEW not in {v["name"] for v in FILMSTRIP_VIEWS}:
            raise ValueError(f"FILMSTRIP_OWN_EXPOSURE_CALIBRATION_VIEW {FILMSTRIP_OWN_EXPOSURE_CALIBRATION_VIEW!r} is not a filmstrip view {[v['name'] for v in FILMSTRIP_VIEWS]}")
        unknown_own = sorted(set(FILMSTRIP_OWN_EXPOSURE_STAGES) - set(FILMSTRIP_ORDER[1:]))
        if unknown_own:
            raise ValueError(f"FILMSTRIP_OWN_EXPOSURE_STAGES names {unknown_own}, which are not filmstrip stages after the calibration stage {FILMSTRIP_ORDER[1:]}")
        filmstrip_requests = {
            name: {
                "name": f"rebuild_{name}", "stage_path": FILMSTRIP_STAGE_ROOTS[name],
                "views": [{**(rig_fit_to_raw(view) if name == "raw_import" else view), "tag": name, **({} if name in FILMSTRIP_OWN_EXPOSURE_STAGES else {"exposure_time_s": FILMSTRIP_EXPOSURE_BY_VIEW[view["name"]]})} for view in FILMSTRIP_VIEWS],
                "out_dir": FILMSTRIP_POOL / name, "log_path": RUN.dir("logs") / f"capture_rebuild_{name}.log",
                "width": FILMSTRIP_WIDTH, "height": FILMSTRIP_HEIGHT, "total_spp": FILMSTRIP_TOTAL_SPP, "knobs": K.values(),
                **({"exposure_mode": "ladder", "exposure_scope": "set", "exposure_time_s": float(EXPOSURE_LADDER.split(",")[0])} if name in FILMSTRIP_OWN_EXPOSURE_STAGES else {"exposure_mode": "fixed", "exposure_scope": "set", "exposure_time_s": FILMSTRIP_EXPOSURE_BY_VIEW[RELEASE_CALIBRATION_VIEW]}),
                # a partial stage (segments alone) leaves most views nearly empty, so it brackets once on a view that frames what it has
                "calibration_view": (FILMSTRIP_OWN_EXPOSURE_CALIBRATION_VIEW or RELEASE_CALIBRATION_VIEW) if name in FILMSTRIP_OWN_EXPOSURE_STAGES else RELEASE_CALIBRATION_VIEW, "annotators": "rgb,distance_to_camera", "require_semantic_classes": 0,
                "extra_flags": ["--variant-prim", validation_sun.ENVIRONMENT_PATH, "--variant-settle-updates", str(FILMSTRIP_VARIANT_SETTLE_UPDATES)],
                "timeout_s": LIGHTING_TIMEOUT_S, "cache": CACHE,
            }
            for name in FILMSTRIP_ORDER[1:]
        }
        filmstrip_results = renderstage.capture_many(filmstrip_requests, workers=FILMSTRIP_WORKERS)
        for index, (name, result) in enumerate(filmstrip_results.items(), start=2):
            stage.step(stage_index=index, of=len(FILMSTRIP_ORDER), name=name, status=result.status, views=result.report.get("views", 0), exposure="ladder_own_set" if name in FILMSTRIP_OWN_EXPOSURE_STAGES else "fixed_per_view")
            if result.ok:
                FILMSTRIP_RENDERS[name] = result
            else:
                FILMSTRIP_FAILURES[name] = f"{result.reason} log={result.log_path}"
FILMSTRIP_COMPLETE = len(FILMSTRIP_RENDERS) == len(STAGE_ROOTS) and bool(FILMSTRIP_RENDERS)
stage.done("RENDERED" if FILMSTRIP_COMPLETE else "BLOCKED", rendered=len(FILMSTRIP_RENDERS), expected=len(STAGE_ROOTS), workers=FILMSTRIP_WORKERS, required_mib=FILMSTRIP_AGGREGATE_REQUIRED_MIB, exposure_times=",".join(f"{k}={v:.3g}s" for k, v in FILMSTRIP_EXPOSURE_BY_VIEW.items()) or "uncalibrated", failures=",".join(FILMSTRIP_FAILURES) or "none")

# %% [markdown]
# ### 8.3 The Filmstrip & Its Difference Heatmaps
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
    figures.publish(fig, RUN.dir("figures") / "reconstruction_filmstrip.png", subject="the telescope rebuilt stage by stage through the canonical rig, fit onto the raw envelope for the raw conversion row, each view under its own validation sun at the exposure calibrated on the final stage and held fixed down its column", sidecar={"run_id": RUN.run_id, "stages": FILMSTRIP_ROWS, "views": [v["name"] for v in FILMSTRIP_VIEWS], "px": [FILMSTRIP_WIDTH, FILMSTRIP_HEIGHT], "total_spp": FILMSTRIP_TOTAL_SPP, "exposure_time_s_by_view": FILMSTRIP_EXPOSURE_BY_VIEW, "sun_directions": FILMSTRIP_SUN_DIRECTIONS, "notes": {s["name"]: s["note"] for s in REBUILD_SEQUENCE}}, dpi=FIGURE_DPI)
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
# ### 8.4 Raw Against Final
#
# The two ends of the filmstrip isolated into one summary panel: the untouched GLB conversion on the top row, framed by the rig fit onto its raw envelope, and the finished labelled candidate below it through the canonical rig, each view under the same sun and calibrated exposure in both rows, so the whole reconstruction reads in a single before-and-after.

# %%
# isolate the raw import and the finished candidate from the filmstrip buffers into one montage
stage = report.start("RAW VS FINAL", raw_rendered="raw_import" in FILMSTRIP_RENDERS, final_rendered="final" in FILMSTRIP_RENDERS)
if "raw_import" in FILMSTRIP_RENDERS and "final" in FILMSTRIP_RENDERS:
    RAW_FINAL_PAIR = [{"name": name, "views": [renders.load_view(FILMSTRIP_RENDERS[name].out_dir, v["name"]) for v in FILMSTRIP_VIEWS]} for name in ("raw_import", "final")]
    fig = montage.filmstrip_figure(RAW_FINAL_PAIR, title=f"Raw import against the labelled candidate, {len(FILMSTRIP_VIEWS)} views at {FILMSTRIP_WIDTH}x{FILMSTRIP_HEIGHT}, {FILMSTRIP_TOTAL_SPP} spp, per-view suns and exposures")
    figures.publish(fig, RUN.dir("figures") / "raw_vs_final.png", subject="the untouched GLB conversion, framed by the rig fit onto its raw envelope, above the finished labelled candidate through the canonical rig, each view under its own validation sun at its calibrated exposure", sidecar={"run_id": RUN.run_id, "stages": ["raw_import", "final"], "views": [v["name"] for v in FILMSTRIP_VIEWS], "px": [FILMSTRIP_WIDTH, FILMSTRIP_HEIGHT], "total_spp": FILMSTRIP_TOTAL_SPP, "exposure_time_s_by_view": FILMSTRIP_EXPOSURE_BY_VIEW}, dpi=FIGURE_DPI)
    stage.done("RENDERED", views=len(FILMSTRIP_VIEWS), exposure_times=",".join(f"{k}={v:.3g}s" for k, v in FILMSTRIP_EXPOSURE_BY_VIEW.items()))
else:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.text(0.5, 0.5, f"nothing to show:\n{FILMSTRIP_BLOCKER or ','.join(FILMSTRIP_FAILURES) or 'raw_import or final did not render'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_xticks([])
    ax.set_yticks([])
    figures.publish(fig, RUN.dir("figures") / "raw_vs_final.png", subject="the raw-versus-final montage, empty because one of its two stages did not render", sidecar={"run_id": RUN.run_id, "blocker": FILMSTRIP_BLOCKER, "failures": FILMSTRIP_FAILURES}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason=f"raw_import rendered={'raw_import' in FILMSTRIP_RENDERS} final rendered={'final' in FILMSTRIP_RENDERS}")

# %% [markdown]
# ### 8.5 Publishing The Variant Layer
#
# The variant set is an interface: the release gate's assembly lane and any consumer wanting a specific rebuild stage select it by name instead of reassembling sublayers. The stage roots and the variant layer publish together as one directory named exactly as the frozen weeks published it, with the variant layer referencing its roots relatively, so the package relocates as a unit.

# %%
# publish the variant layer, its stage roots, the verification report and the config to both interface trees
stage = report.start("REBUILD PUBLISH", run_destination=RUN.dir("interface") / "rebuild_stages_v1", live_destination=INTERFACE_DIR / "rebuild_stages_v1", at_bar=REBUILD_PASSED)
REBUILD_PUBLISHED: list[Path] = []
if not REBUILD_PASSED:
    stage.done("BLOCKED", reason=f"variant set not verified: exit_code={rebuild_code} stack_ready={FILMSTRIP_STACK_READY}")
else:
    rebuild_package = [*sorted(REBUILD_DIR.glob("*.usda")), REBUILD_REPORT_PATH, REBUILD_CONFIG]
    for index, source in enumerate(rebuild_package, start=1):
        for destination_root in (RUN.dir("interface") / "rebuild_stages_v1", INTERFACE_DIR / "rebuild_stages_v1"):
            deployed = renderstage.publish_layer(source, destination_root / source.name)
        REBUILD_PUBLISHED.append(deployed)
        stage.step(file=index, of=len(rebuild_package), name=source.name)
    display(pd.DataFrame([{"file": p.name, "kib": round(p.stat().st_size / 1024, 1)} for p in REBUILD_PUBLISHED]))
    stage.done("AUTHORED", files=len(REBUILD_PUBLISHED), bytes=sum(p.stat().st_size for p in REBUILD_PUBLISHED), destination=INTERFACE_DIR / "rebuild_stages_v1")

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance Criteria
#
# The protocol names six measurable outcomes for this stage, each scored from a measurement above and each adapted from the frozen week criterion whose method it carries. A criterion whose device stage could not run is blocked rather than failed, because a gate that could not run has not failed at anything.

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=6)
ACCEPT.record(
    "REN-01",
    "The render throughput baseline is measured at the fixed configuration with its sidecar archived",
    passed=True if RENDER_MEASURED else None,
    measured=(f"s_per_frame_median={RENDER_RESULT['s_per_frame_median']:.3f} peak_mib={RENDER_RESULT['peak_mib']:.0f}" if RENDER_MEASURED else f"unmeasured: {RENDER_BLOCKED_REASON or 'container step unavailable'}"),
    evidence=str(RENDER_SIDECAR) if RENDER_MEASURED else "none",
)
ACCEPT.record(
    "REN-02",
    "The sweep opens only after the noise-floor pilot publishes the instrument resolution",
    passed=(SWEEP_ADMISSIBLE if NOISE_FLOOR_MEASURED else None),
    measured=(f"floor_per_rung={NOISE_FLOOR.get('per_rung', {})} estimator={NOISE_FLOOR.get('estimator')} resolution_rung_spp={RESOLUTION_RUNG} admissible={SWEEP_ADMISSIBLE}" if NOISE_FLOOR_MEASURED else f"unmeasured: {SWEEP_BLOCKER or 'the sweep did not run'}"),
    evidence=str(GATE_PATH),
)
ACCEPT.record(
    "REN-03",
    "DP-G1-A is decided against the measured noise floor and logged with the curve and gate it cites, and the consumed overlays keep every protected structure present and untouched",
    passed=(True if DECISION_STATE == "decided" else None) if LOD_PRESERVED else False,
    measured=f"state={DECISION_STATE} working_lod={WORKING_LOD or 'none'} rung_spp={VERDICT_LOD.get('rung_spp')} protected_preserved={LOD_PRESERVED} required_prefixes={len(REQUIRED_PREFIXES)} reason={DECISION_REASON}",
    evidence=str(DECISION_PATH),
)
ACCEPT.record(
    "REN-04",
    "Render-validate produces the full view set headless, each view under its own validation sun and calibrated exposure, with a complete sidecar and a labelled mask per render",
    passed=(SIDECARS_COMPLETE and MASKS_AT_BAR and len(VALIDATION_VIEWS) == EXPOSURE_IN_BAND) if RENDERS_MEASURED else None,
    measured=(f"rendered={CAPTURE.get('views', 0)}/{len(VALIDATION_VIEWS)} status={CAPTURE_STATUS} sidecars_complete={SIDECARS_COMPLETE} exposure_in_band={EXPOSURE_IN_BAND}/{len(VALIDATION_VIEWS)} classes={len(RENDERED_CLASSES)}" if RENDERS_MEASURED else f"unmeasured: {RENDER_BLOCKER or 'container step failed'}"),
    evidence=str(CAPTURE_REPORT) if RENDERS_MEASURED else "none",
)
ACCEPT.record(
    "REN-05",
    "Every preset renders at bar on histogram evidence under a calibrated exposure carried on the variant and in the sidecar, and the render reproduces from its sidecar alone",
    passed=(EXPOSURE_AT_BAR and REPRODUCIBLE) if RENDERED else None,
    measured=(f"presets_at_bar={int(EXPOSURE_TABLE['at_bar'].sum())}/{len(PRESET_SCENES)} calibrated_variants={len(CALIBRATION)} reproducible={REPRODUCIBLE} tolerance={EXPOSURE_REPRODUCTION_TOLERANCE}" if RENDERED else f"unmeasured: {LIGHTING_BLOCKER or ','.join(RENDER_FAILURES) or 'no preset rendered'}"),
    evidence=str(EXPOSURE_PATH) if RENDERED else "none",
)
ACCEPT.record(
    "REN-06",
    "The rebuildStage variant set is authored and verified, every stage rendered through the canonical rig (fit onto the raw envelope for the raw conversion row) with each view under its own validation sun at its own calibrated exposure held fixed across stages, and the stage deltas measured against the sampler noise floor",
    passed=(REBUILD_PASSED and FILMSTRIP_COMPLETE and np.isfinite(NOISE_FLOOR_DELTA)) if not FILMSTRIP_BLOCKER else None,
    measured=(f"stages={len(STAGE_ROOTS)} variant_checks={sum(1 for c in REBUILD['variant_checks'] if c['matches'])}/{len(REBUILD['variant_checks'])} rendered={len(FILMSTRIP_RENDERS)}/{len(STAGE_ROOTS)} transitions={len(DELTAS.groupby('transition')) if len(DELTAS) else 0} noise_floor={NOISE_FLOOR_DELTA:.6f}" if np.isfinite(NOISE_FLOOR_DELTA) else f"unmeasured: {FILMSTRIP_BLOCKER or ','.join(FILMSTRIP_FAILURES) or 'variant set or renders incomplete'}"),
    evidence=str(REBUILD_REPORT_PATH),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.2 Acceptance Figure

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
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every acceptance criterion of this stage", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.3 Interface Publish & Verify
#
# The stage's products install under this run's `interface/` subtree, which is the path downstream stages consume through the run lookup, and into the attempt interface tree, with every deployed byte verified against the run copy. The exposure record, the decision record and the calibrated preset layer keep the names the frozen weeks published; the rebuild package already deployed under `rebuild_stages_v1/` in section 8.5, and the preset render pool is consumed in place at `renders/validation`.

# %%
# publish the interface artifacts to the run and attempt interface trees and verify every deployed byte
stage = report.start("PUBLISH", run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR, candidates=3)
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
published_rows = []
for source in (EXPOSURE_V1_PATH, DECISION_PATH, PRESET_LAYER):
    if not source.exists():
        report.blocked("PUBLISH", "artifact_absent", artifact=source.name, detail="its producing section was blocked upstream")
        continue
    source_sha = run.sha256_file(source)
    for destination_dir in (RUN.dir("interface"), INTERFACE_DIR):
        destination = destination_dir / source.name
        if destination == source:
            continue
        renderstage.publish_layer(source, destination)
    published_rows.append({"artifact": source.name, "bytes": source.stat().st_size, "sha256": source_sha[:16]})
    stage.step(artifact=source.name, bytes=source.stat().st_size, sha256=source_sha[:16])
PUBLISHED = pd.DataFrame(published_rows)
display(PUBLISHED if len(PUBLISHED) else pd.DataFrame([{"published": 0, "note": "every candidate artifact was blocked upstream"}]))
stage.done("MEASURED" if len(PUBLISHED) else "BLOCKED", published=len(PUBLISHED), rebuild_package_files=len(REBUILD_PUBLISHED), render_pool=RENDER_POOL, attempt_interface=INTERFACE_DIR)

# %% [markdown]
# ### 9.4 Run Manifest & Compute

# %%
# write the artifact manifest
stage = report.start("MANIFEST OUT", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
display(MANIFEST_ROWS)
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), total_kib=MANIFEST_ROWS["bytes"].sum() / 1024, manifest=MANIFEST_OUT.name)

# %% [markdown]
# #### Compute Across The Run

# %%
# stop sampling and plot what the run consumed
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
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()), peak_gpu_mib=TEL.peak_gpu_mib())

# %% [markdown]
# #### Per-Stage Timing, VRAM & NVTX Ranges
#
# The plot shows the shape of the run; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM. The NVTX table combines the named range statistics every container render step measured on its own clock, so stage load, render, readback and encode carry counts and spread whether or not the profiler was attached.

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
# ### 9.5 Run Summary

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "target": TARGET,
    "attempt": ATTEMPT["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "baseline_s_per_frame_median": RENDER_RESULT.get("s_per_frame_median"),
    "noise_floor_measured": NOISE_FLOOR_MEASURED,
    "resolution_rung_spp": RESOLUTION_RUNG,
    "working_lod": WORKING_LOD or "none",
    "working_lod_state": DECISION_STATE,
    "validation_rendered": CAPTURE.get("views", 0),
    "validation_expected": len(VALIDATION_VIEWS),
    "exposure_in_band": EXPOSURE_IN_BAND,
    "presets_rendered": len(RENDERED),
    "presets_expected": len(PRESET_SCENES),
    "exposure_at_bar": EXPOSURE_AT_BAR,
    "reproducible": REPRODUCIBLE,
    "filmstrip_rendered": len(FILMSTRIP_RENDERS),
    "filmstrip_expected": len(STAGE_ROOTS),
    "filmstrip_noise_floor_delta": NOISE_FLOOR_DELTA if np.isfinite(NOISE_FLOOR_DELTA) else None,
    "interface_published": len(PUBLISHED),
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
# ### 9.6 Feeds Into
#
# `release_gate_v1` consumes this run's preset render pool at `renders/validation`, the exposure record at `interface/lighting_exposure_v1.json`, the working-level decision at `interface/dp_g1_a_working_lod.json`, and the rebuild filmstrip package at `interface/rebuild_stages_v1`. Downstream stages read these products through the run lookup on this experiment id, never through a shared path.
