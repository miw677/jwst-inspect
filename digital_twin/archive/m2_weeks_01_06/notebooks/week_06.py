# %% [markdown]
# # Week 6: Release Packaging & Gate Execution
#
# Digital Twin, Phase 2, week 6, covering Monday August 31 to Friday September 4, with G1-05 and the v1.1 release both due Friday September 4, which is M2.
#
# Complete the measured material library with the spacecraft bus surface and re-run the composition so the last material binds, closing G1-05. Package the release candidate week 5 assembled with every layer, the textures the library reads, the calibrated validation renders with every buffer and sidecar, the documents and the manifest; run the gate against the package rather than the run; and promote to the shared asset tree, alongside the stable `jwst_inspect_scene_v1.usd` pointer, only if the gate returns green. The acceptance cells at the end report the actual outcome of each step.
#
# Exercise the two cross-team criteria against the packaged candidate: a labelled sample rendered along a scripted approach and validated against the Benchmark team's published schema, one scripted inspection episode adapted from the Autonomous team's frozen controller, and a glare consistency measurement from the real masks of the release renders. Each record carries the executing user and the reviewers present, with slots for the other teams' own runs.
#
# Two further pieces of physical evidence run against the published scene. A PhysX episode drives the inspector as a dynamic rigid body through the same corridor-to-standoff profile inside the container, with the authored colliders active, an OmniPVD trace recorded, a raycast and a contact probe against the collision surface, and the collider-to-render-surface distance measured on the GPU. An assembly animation then renders the observatory assembling component by component from the published rebuild stages through materials, textures, semantics and physics to the final lit release, encoded with ffmpeg and published with a sidecar.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Parameters](#1-setup--parameters)
# - [2. Material Library V1](#2-material-library-v1)
# - [3. Release Packaging](#3-release-packaging)
# - [4. The Release Gate](#4-the-release-gate)
# - [5. Publish](#5-publish)
# - [6. Downstream Consumability](#6-downstream-consumability)
# - [7. Glare Consistency](#7-glare-consistency)
# - [8. Assembly Animation](#8-assembly-animation)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Parameters
#
# ### 1.1 Imports, Allocation & Baseline

# %%
# imports
import getpass
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display
from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

from dtlib import (
    acceptance,
    allocation,
    benchmark_sample,
    cache,
    config,
    container,
    figures,
    geometry_metrics,
    glare,
    kitcontract,
    materials,
    mlflow_run,
    montage,
    package_manifest,
    perf,
    renders,
    renderstage,
    report,
    run,
    scene,
    spectral,
    telemetry,
)
from programs import acceptance_report, assembly_steps, contract_rules, rebuild_stages, scene_compose, scripted_episode

NOTEBOOK_STARTED = time.perf_counter()
WEEK = "week_06"
TEAM_ROOT = Path("/data/groups/digital_twin")
GRANTED = allocation.detect()
PLAN = run.assert_plan_baseline(TEAM_ROOT / "plans" / "plan_revision.json")
SEEDED = run.seed_everything()
report.defined("ENV", week=WEEK, python=platform.python_version(), usd=".".join(str(p) for p in Usd.GetVersion()), plan_revision=PLAN["revision"], seed=run.PROJECT_SEED, allocation=GRANTED.source, budget_mib=GRANTED.budget_mib, user=getpass.getuser())

# %% [markdown]
# ### 1.2 Parameters

# %%
# resolve every parameter, then freeze the registry
K = config.Registry(WEEK, TEAM_ROOT / "config" / f"{WEEK}.yaml")
RUNS_ROOT = K("RUNS_ROOT", TEAM_ROOT / "runs", config.as_path)
MLFLOW_TASK_ID = K("MLFLOW_TASK_ID", "G1-05")
DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", TEAM_ROOT / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", TEAM_ROOT / "interface_test", config.as_path), note="test mode reads and publishes its own tree so a pre-check can never overwrite the live interface")
ASSETS_ROOT = K("ASSETS_ROOT", "/data/shared/assets", config.as_path)
RELEASE_NAME = K("RELEASE_NAME", "jwst_inspect_scene_v1_1")
RELEASE_POINTER_NAME = K("RELEASE_POINTER_NAME", "jwst_inspect_scene_v1.usd")
MODEL_A_STAGE = K("MODEL_A_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
OPTICAL_CONSTANTS_DIR = K("OPTICAL_CONSTANTS_DIR", DATA_ROOT / "env_lighting/optical_constants", config.as_path)
SUBTREE_SPEC = K("SUBTREE_SPEC", TEAM_ROOT / "config" / "subtree_spec.yaml", config.as_path)
OWNERS = K("OWNERS", TEAM_ROOT / "config" / "owners.yaml", config.as_path)
RELEASE_PROVENANCE = K("RELEASE_PROVENANCE", TEAM_ROOT / "config" / "release_provenance.yaml", config.as_path, note="the source, licence and intended use the manifest records per file, so the package carries provenance and not only checksums")
BENCHMARK_SCHEMA = K("BENCHMARK_SCHEMA", "/data/groups/benchmark/jwst_inspect/benchmark/interface/synthetic_schema_v0.json", config.as_path)

BUS_ALUMINIUM_TABLE = K("BUS_ALUMINIUM_TABLE", "Al_McPeak")
BUS_ROUGHNESS = K("BUS_ROUGHNESS", 0.45, float)
BUS_SEMANTIC_CLASS = K("BUS_SEMANTIC_CLASS", "spacecraft_bus")
MATERIAL_REFERENCE_WAVELENGTH_NM = K("MATERIAL_REFERENCE_WAVELENGTH_NM", 550.0, float, units="nm")
TEAM_DATA_DIR = K("TEAM_DATA_DIR", TEAM_ROOT / "data", config.as_path)
CIE_CMF_URL = K("CIE_CMF_URL", "https://files.cie.co.at/CIE_xyz_1931_2deg.csv")
CIE_ILLUMINANT_URL = K("CIE_ILLUMINANT_URL", "https://files.cie.co.at/CIE_std_illum_D65.csv")
LIBRARY_SIZE_FLOOR = K("LIBRARY_SIZE_FLOOR", 5, int, units="materials")
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction")
FIGURE_BAND_NM_LOW = K("FIGURE_BAND_NM_LOW", 380.0, float, units="nm")
FIGURE_BAND_NM_HIGH = K("FIGURE_BAND_NM_HIGH", 780.0, float, units="nm")

ACCEPTANCE_MIN_RENDERS = K("ACCEPTANCE_MIN_RENDERS", 12, int, test=K("ACCEPTANCE_MIN_RENDERS_TEST", 3, int), units="renders")
ACCEPTANCE_MIN_BOUND_FRACTION = K("ACCEPTANCE_MIN_BOUND_FRACTION", 0.95, float, units="fraction")
MANIFEST_CONVERGENCE_MAX_PASSES = K("MANIFEST_CONVERGENCE_MAX_PASSES", 4, int, units="passes")
PUBLISH_ON_GREEN_ONLY = K("PUBLISH_ON_GREEN_ONLY", True, config.as_bool)
PUBLISH_ENABLED = K("PUBLISH_ENABLED", True, config.as_bool, test=K("PUBLISH_ENABLED_TEST", False, config.as_bool))

DOWNSTREAM_RECORDS = K("DOWNSTREAM_RECORDS", INTERFACE_DIR / "downstream_smoke_records.json", config.as_path, test=K("DOWNSTREAM_RECORDS_TEST", INTERFACE_DIR / "downstream_smoke_records.json", config.as_path))
GLARE_REVIEW_RECORD = K("GLARE_REVIEW_RECORD", INTERFACE_DIR / "glare_review_record.json", config.as_path, test=K("GLARE_REVIEW_RECORD_TEST", INTERFACE_DIR / "glare_review_record.json", config.as_path))
CONSUMABILITY_SAMPLE_FRAMES = K("CONSUMABILITY_SAMPLE_FRAMES", 10, int, test=K("CONSUMABILITY_SAMPLE_FRAMES_TEST", 3, int), units="frames")
SAMPLE_FRAME_DT_S = K("SAMPLE_FRAME_DT_S", 1.0, float, units="s")
SAMPLE_TASK_LABEL = K("SAMPLE_TASK_LABEL", "mirror_inspection", valid="approach_hold|sunshield_survey|mirror_inspection|anomaly_detection")
SAMPLE_PRESET = K("SAMPLE_PRESET", "mirror_specular")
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
EPISODE_STEPS = K("EPISODE_STEPS", 2400, int, test=K("EPISODE_STEPS_TEST", 200, int), units="steps")
EPISODE_SEED = K("EPISODE_SEED", 50, int)
EPISODE_ABORT_INJECT_STEP = K("EPISODE_ABORT_INJECT_STEP", 600, int, test=K("EPISODE_ABORT_INJECT_STEP_TEST", 50, int), units="step")
EPISODE_ABORT_FRACTION = K("EPISODE_ABORT_FRACTION", 0.9, float, units="fraction")
GLARE_REVIEWERS = K("GLARE_REVIEWERS", "", config.as_str_list)
GLARE_REVIEWERS_MIN = K("GLARE_REVIEWERS_MIN", 1, int, units="reviewers")
GLARE_RATIO_TOL_STOPS = K("GLARE_RATIO_TOL_STOPS", 1.0, float, units="stops")
GLARE_HIGHLIGHT_LEVEL = K("GLARE_HIGHLIGHT_LEVEL", 0.9, float, units="fraction")
GLARE_NUMERATOR_CLASSES = K("GLARE_NUMERATOR_CLASSES", "primary_mirror_segment", config.as_str_list)
GLARE_DENOMINATOR_CLASSES = K("GLARE_DENOMINATOR_CLASSES", "thermal_blanket,spacecraft_bus", config.as_str_list)

PHYSX_STEPS = K("PHYSX_STEPS", 600, int, test=K("PHYSX_STEPS_TEST", 120, int), units="steps")
PHYSX_DT_S = K("PHYSX_DT_S", 1.0 / 60.0, float, units="s")
PHYSX_TRACE_EVERY = K("PHYSX_TRACE_EVERY", 50, int, units="steps")
PHYSX_TIMEOUT_S = K("PHYSX_TIMEOUT_S", 3600.0, float, units="s")
PHYSX_REQUIRED_MIB = K("PHYSX_REQUIRED_MIB", 11602, int, units="MiB")
COLLIDER_METRIC_SAMPLES = K("COLLIDER_METRIC_SAMPLES", 200000, int, test=K("COLLIDER_METRIC_SAMPLES_TEST", 20000, int), units="points")
COLLIDER_TOLERANCES_M = K("COLLIDER_TOLERANCES_M", "0.05,0.1,0.25,0.5", config.as_float_list, units="m")
COLLIDER_MAX_DISTANCE_M = K("COLLIDER_MAX_DISTANCE_M", 100.0, float, units="m")
COLLIDER_METRICS_REQUIRED_MIB = K("COLLIDER_METRICS_REQUIRED_MIB", 2048, int, units="MiB")

CAMERA_RIG_VIEWS = K("CAMERA_RIG_VIEWS", INTERFACE_DIR / "camera_rig_v1.json", config.as_path)
REBUILD_INTERFACE_DIR = K("REBUILD_INTERFACE_DIR", INTERFACE_DIR / "rebuild_stages_v1", config.as_path)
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
CACHE_ROOT = K("CACHE_ROOT", RUNS_ROOT / "_cache", config.as_path)
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)
REQUIRE_SEMANTIC_CLASSES = K("REQUIRE_SEMANTIC_CLASSES", 2, int, units="classes")
MAX_UNLABELLED_FRACTION = K("MAX_UNLABELLED_FRACTION", 0.01, float, units="fraction")

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this week maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", week=WEEK, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 1.3 Run Directory & What Week 5 Published

# %%
# open the run tree and read the candidate and calibration week 5 published
RUN = run.Run.open(WEEK, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "package", "renders", "sample", "docs", "interface"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = PLAN["sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
ACCEPT = acceptance.Sheet(WEEK)
TRACKER = mlflow_run.Tracker.open(MLFLOW_TASK_ID, tags={"week": WEEK, "run_id": RUN.run_id, "run_mode": K.run_mode})
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)
EXECUTED_BY = getpass.getuser()

CANDIDATE = INTERFACE_DIR / "scene_v1_1_release_candidate.usda"
CONTRACT_V1 = INTERFACE_DIR / "scene_contract_v1.yaml"
LABELS_V1 = INTERFACE_DIR / "semantic_labels_v1.json"
FRAMES_DOC = INTERFACE_DIR / "coordinate_frames.md"
EXPOSURE_V1 = INTERFACE_DIR / "lighting_exposure_v1.json"
DECISION_V1 = INTERFACE_DIR / "dp_g1_a_working_lod.json"
ALLOWLIST_V1 = INTERFACE_DIR / "validator_allowlist_v1.json"
PRESETS_V1 = INTERFACE_DIR / "lighting_presets_v1.usda"
TEXTURES_DIR = INTERFACE_DIR / "textures_model_a"
for required in (CANDIDATE, CONTRACT_V1, LABELS_V1, FRAMES_DOC, EXPOSURE_V1, DECISION_V1, ALLOWLIST_V1, PRESETS_V1, TEXTURES_DIR, BENCHMARK_SCHEMA):
    if not required.exists():
        raise FileNotFoundError(f"week 6 needs {required} present; run weeks 1 to 5 first and confirm the Benchmark schema path")
CANDIDATE_LAYER = Sdf.Layer.FindOrOpen(str(CANDIDATE))
CANDIDATE_SUBLAYERS = [Path(p) for p in CANDIDATE_LAYER.subLayerPaths]
EXPOSURE_CAL = json.loads(EXPOSURE_V1.read_text(encoding="utf-8"))
DECISION = json.loads(DECISION_V1.read_text(encoding="utf-8"))
LABELS = json.loads(LABELS_V1.read_text(encoding="utf-8"))
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8")).get("exclude_source_paths", [])]
display(pd.DataFrame([{"input": p.name, "kib": p.stat().st_size / 1024, "sha256": run.sha256_file(p)[:16]} for p in (CANDIDATE, CONTRACT_V1, LABELS_V1, FRAMES_DOC, EXPOSURE_V1, DECISION_V1, BENCHMARK_SCHEMA)]))
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, candidate=CANDIDATE.name, sublayers=len(CANDIDATE_SUBLAYERS), calibrated_presets=len(EXPOSURE_CAL["presets"]), working_lod=DECISION["working_lod"] or "undecided", cache=CACHE_ROOT, mlflow=TRACKER.reason)

# %% [markdown]
# ## 2. Material Library V1
#
# ### 2.1 The Fifth Material
#
# Four materials came from weeks 3 and 4. The fifth dresses the spacecraft bus, and the honest grounding for it is the same aluminium table the blankets use: the bus is multilayer-insulation covered, so it shares the optical constants and differs in how the surface is finished. The table is integrated against the cached CIE data to a linear colour and authored as an MDL OmniPBR surface with a UsdPreviewSurface fallback under the shared materialModel variant set, matching the four earlier materials. Roughness is a parameter with a note, and the reflectance is derived rather than chosen. It lives under the scene's default prim beside the other measured materials, so a consumer who references the scene keeps it.

# %%
# author the bus surface as an MDL material from the measured aluminium table and the cached CIE data
TEL.set_phase("material_library_v1")
stage = report.start("BUS MATERIAL", table=BUS_ALUMINIUM_TABLE, reference_nm=MATERIAL_REFERENCE_WAVELENGTH_NM, roughness=BUS_ROUGHNESS, root=MEASURED_ROOT)

CIE_DIR = TEAM_DATA_DIR / "cie"
CMF_ENTRY = spectral.fetch(CIE_CMF_URL, CIE_DIR / Path(CIE_CMF_URL).name, CIE_DIR / "manifest.json")
ILLUMINANT_ENTRY = spectral.fetch(CIE_ILLUMINANT_URL, CIE_DIR / Path(CIE_ILLUMINANT_URL).name, CIE_DIR / "manifest.json")
CMF = spectral.load_cmf(CIE_DIR / Path(CIE_CMF_URL).name)
ILLUMINANT = spectral.load_illuminant(CIE_DIR / Path(CIE_ILLUMINANT_URL).name)

BUS_TABLE = spectral.read_nk(OPTICAL_CONSTANTS_DIR / f"{BUS_ALUMINIUM_TABLE}.yml")
BUS_COLOUR = spectral.reflectance_to_linear_rgb(BUS_TABLE, CMF, ILLUMINANT)
BUS_REFLECTANCE = spectral.reflectance_at(BUS_TABLE, MATERIAL_REFERENCE_WAVELENGTH_NM)
BUS_RGB = BUS_COLOUR["rgb_linear"]
stage.step(phase="table_read", table=BUS_ALUMINIUM_TABLE, samples=len(BUS_TABLE), span_um=f"{BUS_TABLE['wavelength_um'].min():.3f}-{BUS_TABLE['wavelength_um'].max():.3f}", reflectance=BUS_REFLECTANCE, rgb=tuple(round(v, 4) for v in BUS_RGB), extrapolated_fraction=round(BUS_COLOUR["extrapolated_fraction"], 4))
BUS_LAYER = RUN.dir("usd") / "bus_surface_v1.usda"
bus_stage = Usd.Stage.CreateNew(str(BUS_LAYER))
UsdGeom.SetStageUpAxis(bus_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(bus_stage, CONTRACT_METERS_PER_UNIT)
bus_world = UsdGeom.Xform.Define(bus_stage, "/World")
bus_stage.SetDefaultPrim(bus_world.GetPrim())
UsdGeom.Scope.Define(bus_stage, str(Path(MEASURED_ROOT).parent))
UsdGeom.Scope.Define(bus_stage, MEASURED_ROOT)
bus_material = materials.author_material(
    bus_stage,
    f"{MEASURED_ROOT}/bus_surface",
    mdl_module="OmniPBR.mdl",
    mdl_identifier="OmniPBR",
    mdl_inputs=[
        ("diffuse_color_constant", Sdf.ValueTypeNames.Color3f, BUS_RGB),
        ("metallic_constant", Sdf.ValueTypeNames.Float, 1.0),
        ("reflection_roughness_constant", Sdf.ValueTypeNames.Float, float(BUS_ROUGHNESS)),
    ],
    preview_color=BUS_RGB,
    preview_roughness=float(BUS_ROUGHNESS),
    preview_metallic=1.0,
)
bus_prim = bus_material.GetPrim()
bus_prim.CreateAttribute("material:opticalConstantsTable", Sdf.ValueTypeNames.String).Set(BUS_ALUMINIUM_TABLE)
bus_prim.CreateAttribute("material:derivedReflectance", Sdf.ValueTypeNames.Float).Set(float(BUS_REFLECTANCE))
bus_prim.CreateAttribute("material:referenceWavelengthNanometres", Sdf.ValueTypeNames.Float).Set(float(MATERIAL_REFERENCE_WAVELENGTH_NM))
bus_prim.CreateAttribute("material:roughnessIsConfigured", Sdf.ValueTypeNames.Bool).Set(True)
bus_prim.CreateAttribute("material:appliesToClass", Sdf.ValueTypeNames.String).Set(BUS_SEMANTIC_CLASS)
bus_prim.CreateAttribute("material:cieLinearRgb", Sdf.ValueTypeNames.Color3f).Set(tuple(BUS_RGB))
bus_prim.CreateAttribute("material:cieIlluminant", Sdf.ValueTypeNames.String).Set(Path(CIE_ILLUMINANT_URL).stem)
bus_prim.CreateAttribute("material:mdlModule", Sdf.ValueTypeNames.String).Set("OmniPBR.mdl")
bus_prim.CreateAttribute("material:configuredRoughness", Sdf.ValueTypeNames.Float).Set(float(BUS_ROUGHNESS))
bus_stage.GetRootLayer().Save()
RUN.register(BUS_LAYER, role="usd")
PUBLISHED_BUS = renderstage.publish_layer(BUS_LAYER, INTERFACE_DIR / BUS_LAYER.name)
display(pd.DataFrame([{"material": "bus_surface", "table": BUS_ALUMINIUM_TABLE, "samples": len(BUS_TABLE), "reflectance": BUS_REFLECTANCE, "rgb_linear": tuple(round(v, 4) for v in BUS_RGB), "roughness_configured": BUS_ROUGHNESS, "extrapolated_fraction": round(BUS_COLOUR["extrapolated_fraction"], 4), "applies_to": BUS_SEMANTIC_CLASS}]))
stage.done("AUTHORED", reflectance=BUS_REFLECTANCE, samples=len(BUS_TABLE), mdl="OmniPBR", layer=BUS_LAYER.name, published=PUBLISHED_BUS.name)

# %% [markdown]
# ### 2.2 The Library & Its Provenance
#
# Read every material back off the layers rather than from the notebook that wrote them, so the library the release ships is the library that exists on disk. Each row carries the table its reflectance came from and the class it dresses, which is what makes the provenance note a record rather than a claim.

# %%
# collect every measured material from its layer and record the library provenance
stage = report.start("LIBRARY", floor=LIBRARY_SIZE_FLOOR)
LIBRARY_LAYERS = [INTERFACE_DIR / "measured_materials_v1.usda", INTERFACE_DIR / "mli_and_truss_v1.usda", PUBLISHED_BUS]
library_rows = []
for layer_path in LIBRARY_LAYERS:
    material_stage = Usd.Stage.Open(str(layer_path))
    for prim in material_stage.Traverse():
        if not UsdShade.Material(prim):
            continue
        table = prim.GetAttribute("material:opticalConstantsTable")
        reflectance = prim.GetAttribute("material:derivedReflectance")
        applies = prim.GetAttribute("material:appliesToClass")
        roughness = prim.GetAttribute("material:configuredRoughness")
        mdl_module = prim.GetAttribute("material:mdlModule")
        # measured materials expose their surface in the mdl render context; the universal context covers the preview fallback
        composed = UsdShade.Material(prim)
        library_rows.append({
            "material": prim.GetName(), "path": str(prim.GetPath()), "layer": layer_path.name,
            "table": str(table.Get()) if table and table.Get() else "",
            "reflectance": float(reflectance.Get()) if reflectance and reflectance.Get() is not None else float("nan"),
            "roughness": float(roughness.Get()) if roughness and roughness.Get() is not None else float("nan"),
            "mdl_module": str(mdl_module.Get()) if mdl_module and mdl_module.Get() else "",
            "applies_to_class": str(applies.Get()) if applies and applies.Get() else "",
            "surface_source": bool(composed.ComputeSurfaceSource("mdl")[0] or composed.ComputeSurfaceSource()[0]),
            "under_default_prim": str(prim.GetPath()).startswith("/World/"),
        })
    stage.step(layer=layer_path.name, materials_so_far=len(library_rows))

LIBRARY = pd.DataFrame(library_rows)
display(LIBRARY)
LIBRARY_AT_BAR = len(LIBRARY) >= LIBRARY_SIZE_FLOOR and bool(LIBRARY["surface_source"].all()) and bool((LIBRARY["applies_to_class"] != "").all()) and bool((LIBRARY["table"] != "").all()) and bool((LIBRARY["mdl_module"] != "").all()) and bool(LIBRARY["under_default_prim"].all())
LIBRARY_PATH = RUN.write_json(RUN.dir("interface") / "material_library_v1.json", {"schema": "material_library_v1", "floor": LIBRARY_SIZE_FLOOR, "reference_nm": MATERIAL_REFERENCE_WAVELENGTH_NM, "materials": LIBRARY.to_dict(orient="records"), "shading_model": "mdl_with_preview_fallback", "textured_library_root": LIBRARY_ROOT, "authored_by_run": RUN.run_id}, role="interface")
stage.done("MEASURED" if LIBRARY_AT_BAR else "FAILED", materials=len(LIBRARY), at_bar=LIBRARY_AT_BAR, classes=int((LIBRARY["applies_to_class"] != "").sum()), record=LIBRARY_PATH.name)

# %% [markdown]
# #### The Library At A Glance

# %%
# chart the library reflectance against the finish configured for each surface
stage = report.start("LIBRARY FIGURE", materials=len(LIBRARY))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
axes[0].barh(LIBRARY["material"], LIBRARY["reflectance"], color=figures.ACCENT, label="derived reflectance")
axes[0].plot(LIBRARY["roughness"], LIBRARY["material"], marker="o", linestyle="none", color="#e5c07b", label="configured roughness")
axes[0].set_xlim(0, 1)
axes[0].set_xlabel("fraction")
axes[0].set_title(f"Measured library, {len(LIBRARY)} materials against a floor of {LIBRARY_SIZE_FLOOR}")
axes[0].legend(fontsize=8)
grid_nm = np.linspace(FIGURE_BAND_NM_LOW, FIGURE_BAND_NM_HIGH, 200)
for table_name in sorted(LIBRARY["table"].unique()):
    if not table_name:
        continue
    table = spectral.read_nk(OPTICAL_CONSTANTS_DIR / f"{table_name}.yml")
    axes[1].plot(grid_nm, spectral.reflectance_curve(table, grid_nm), label=table_name)
axes[1].axvline(MATERIAL_REFERENCE_WAVELENGTH_NM, linestyle="--", color="#e5c07b", label=f"reference {MATERIAL_REFERENCE_WAVELENGTH_NM:.0f} nm")
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel("reflectance")
axes[1].set_title("Tables behind the library")
axes[1].legend(fontsize=7)
fig.suptitle("Material library v1, every material derived from a measured table and bound to a class")
figures.publish(fig, RUN.dir("figures") / "material_library.png", subject="the reflectance and roughness of every material in the released library and the measured tables those values were derived from", sidecar={"run_id": RUN.run_id, "materials": LIBRARY.to_dict(orient="records"), "floor": LIBRARY_SIZE_FLOOR, "reference_nm": MATERIAL_REFERENCE_WAVELENGTH_NM}, dpi=FIGURE_DPI)
stage.done("MEASURED", materials=len(LIBRARY), tables=int(LIBRARY["table"].nunique()))

# %% [markdown]
# ### 2.3 Re-Composing So The Last Material Binds
#
# A material that exists but reaches no mesh is not in the library in any sense a renderer respects. The composition layer is re-authored against the published rebuild overlays with all three measured layers declared, verified on the composed result, and published in place of week 5's, so the bus binds the bus surface and the candidate the interface carries is the candidate the package ships.

# %%
# re-run the composition with the bus layer declared and publish the composition layer in place
stage = report.start("COMPOSE", overlays=2, measured_layers=3, min_bound=COMPOSE_MIN_BOUND_FRACTION)
MEASURED_LAYERS = [INTERFACE_DIR / "measured_materials_v1.usda", INTERFACE_DIR / "mli_and_truss_v1.usda", PUBLISHED_BUS]
COMPOSE_NAME = "scene_compose_v1.usda"
BASE_LAYERS = [p for p in CANDIDATE_SUBLAYERS if p.name not in (COMPOSE_NAME, PUBLISHED_BUS.name, "physics_v1.usda", PRESETS_V1.name)]
PHYSICS_V1 = INTERFACE_DIR / "physics_v1.usda"
WORKING = RUN.dir("usd") / "scene_v1_1_working.usda"
COMPOSE_LAYER = RUN.dir("usd") / COMPOSE_NAME
COMPOSE_REPORT = RUN.dir("reports") / "scene_compose.json"
scene.compose_root(WORKING, source=MODEL_A_STAGE, sublayers=[*BASE_LAYERS, PUBLISHED_BUS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
compose_code = scene_compose.main([
    "--scene", str(WORKING), "--source", str(MODEL_A_STAGE),
    "--overlay", str(INTERFACE_DIR / "primary_mirror_segments.usda"), "--overlay", str(INTERFACE_DIR / "component_subtrees.usda"),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE, "--label-instance", LABEL_INSTANCE, "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--material-library-root", LIBRARY_ROOT,
    *[part for layer in MEASURED_LAYERS for part in ("--measured-material-layer", str(layer))],
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
    "--out", str(COMPOSE_LAYER), "--report", str(COMPOSE_REPORT), "--min-bound-fraction", str(COMPOSE_MIN_BOUND_FRACTION),
])
COMPOSE = json.loads(COMPOSE_REPORT.read_text(encoding="utf-8"))
RUN.register(COMPOSE_LAYER, role="usd")
RUN.register(COMPOSE_REPORT, role="report")
PUBLISHED_COMPOSE = renderstage.publish_layer(COMPOSE_LAYER, INTERFACE_DIR / COMPOSE_NAME)
scene.compose_root(CANDIDATE, source=MODEL_A_STAGE, sublayers=[PUBLISHED_COMPOSE, *BASE_LAYERS, PUBLISHED_BUS, PHYSICS_V1], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
# The release root carries the lighting variant set on top of the candidate, so a consumer opens a lit scene and can switch presets.
RELEASE_SUBLAYERS = [PRESETS_V1, PUBLISHED_COMPOSE, *BASE_LAYERS, PUBLISHED_BUS, PHYSICS_V1]
COMPOSE_AT_BAR = compose_code == 0 and COMPOSE["passed"] and COMPOSE["verification"]["source_copies_active"] == 0
BUS_BOUND = int(COMPOSE["verification"]["per_class"].get(BUS_SEMANTIC_CLASS, 0))
display(pd.DataFrame([{"kind": kind, "meshes": count} for kind, count in COMPOSE["verification"]["bound_by_kind"].items()]))
stage.done("AUTHORED" if COMPOSE_AT_BAR else "FAILED", claims=COMPOSE["claims"], active_meshes=COMPOSE["verification"]["meshes_active"], bound_fraction=COMPOSE["verification"]["bound_fraction"], measured_bound=COMPOSE["verification"]["bound_by_kind"].get("measured", 0), bus_class_meshes=BUS_BOUND, labels_missing=COMPOSE["verification"]["labels_missing"], release_sublayers=len(RELEASE_SUBLAYERS), exit_code=compose_code)

# %% [markdown]
# ## 3. Release Packaging
#
# ### 3.1 The Package Tree
#
# A package is not a folder of copies pointing back at where they came from. The layers are copied in with the textures the library reads by relative path, and the release root layer names every layer relatively, so the scene opens from wherever a consumer puts the package. The one absolute path that remains is the delivered geometry in the shared raw tree, which is the canonical location of the source rather than an artifact of this build. The working level-of-detail overlay DP-G1-A decided ships beside the layers when it is not the reference.

# %%
# bring every layer and the textures into the package and author a release root layer that names them relatively
TEL.set_phase("release_packaging")
stage = report.start("PACKAGE", release=RELEASE_NAME, sublayers=len(RELEASE_SUBLAYERS), textures=TEXTURES_DIR.name, working_lod=DECISION["working_lod"] or "undecided")
PACKAGE = RUN.dir("package") / RELEASE_NAME
LAYER_DIR = PACKAGE / "layers"
RENDER_DIR = PACKAGE / "validation_renders"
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
shutil.copytree(TEXTURES_DIR, LAYER_DIR / TEXTURES_DIR.name)
TEXTURES_SHIPPED = sum(1 for p in (LAYER_DIR / TEXTURES_DIR.name).iterdir() if p.is_file())
stage.step(phase="textures", shipped=TEXTURES_SHIPPED)
WORKING_OVERLAY = Path(DECISION["working_overlay"]) if DECISION.get("working_overlay", "").endswith(".usda") else None
if WORKING_OVERLAY is not None and WORKING_OVERLAY.is_file():
    shutil.copy2(WORKING_OVERLAY, LAYER_DIR / WORKING_OVERLAY.name)
    stage.step(phase="working_lod_overlay", layer=WORKING_OVERLAY.name)

RELEASE_SCENE = PACKAGE / f"{RELEASE_NAME}.usda"
release = Usd.Stage.CreateNew(str(RELEASE_SCENE))
UsdGeom.SetStageUpAxis(release, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(release, CONTRACT_METERS_PER_UNIT)
release_world = UsdGeom.Xform.Define(release, "/World")
release.SetDefaultPrim(release_world.GetPrim())
release.DefinePrim("/World/Target", "Xform").GetReferences().AddReference(str(MODEL_A_STAGE))
release.GetRootLayer().subLayerPaths = [f"./layers/{p.name}" for p in RELEASE_SUBLAYERS]
release.GetRootLayer().Save()
RUN.register(RELEASE_SCENE, role="usd")
release_check = Usd.Stage.Open(str(RELEASE_SCENE))
RELEASE_MESHES = sum(1 for p in release_check.Traverse() if UsdGeom.Mesh(p))
display(pd.DataFrame(copied))
stage.done("MEASURED", layers=len(copied), textures=TEXTURES_SHIPPED, scene=RELEASE_SCENE.name, release_meshes=RELEASE_MESHES, candidate_meshes=COMPOSE["verification"]["meshes_active"])

# %% [markdown]
# ### 3.2 Documents, Renders & The Manifest
#
# The renders the package ships are week 5's release validation set, every preset, with every buffer, the PNGs, the labels and the sidecars, so a consumer can check the exposure, the masks and the camera of every frame without re-rendering. The manifest is generated from the tree that exists rather than from the list of things this notebook meant to write, and every row carries a sha256 taken after the copy.

# %%
# bring in the documents and the release render set, then hash the whole tree
stage = report.start("MANIFEST", package=str(PACKAGE), min_renders=ACCEPTANCE_MIN_RENDERS)
for document in (LABELS_V1, FRAMES_DOC, CONTRACT_V1, EXPOSURE_V1, DECISION_V1, ALLOWLIST_V1, LIBRARY_PATH):
    shutil.copy2(document, PACKAGE / document.name)
RENDER_SOURCE = run.Run.latest(RUNS_ROOT, "week_05", "renders/validation", modes=UPSTREAM_MODES)
shipped = 0
for artifact in sorted(RENDER_SOURCE.rglob("*")):
    if artifact.is_file() and artifact.suffix in (".json", ".npy", ".png"):
        destination = RENDER_DIR / artifact.relative_to(RENDER_SOURCE)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(artifact, destination)
        shipped += 1
stage.step(phase="renders", source=str(RENDER_SOURCE), shipped=shipped)

PROVENANCE = yaml.safe_load(RELEASE_PROVENANCE.read_text(encoding="utf-8"))


def package_manifest_rows() -> list[dict]:
    """Hash every non-manifest package file with its governed provenance."""
    return package_manifest.build_rows(PACKAGE, ASSET_MANIFEST, PROVENANCE, produced_by_run=RUN.run_id, created_at_utc=run.utc_stamp())


ASSET_MANIFEST = PACKAGE / "asset_manifest.csv"
MANIFEST = pd.DataFrame(package_manifest_rows())
package_manifest.write_rows(ASSET_MANIFEST, MANIFEST.to_dict(orient="records"))
SIDECARS_SHIPPED = len(list(RENDER_DIR.rglob("*.sidecar.json")))
stage.done("MEASURED", phase="pre_gate_seed", files=len(MANIFEST), mib=float(MANIFEST["bytes"].sum() / 2**20), sidecars=SIDECARS_SHIPPED, render_presets=len([d for d in RENDER_DIR.iterdir() if d.is_dir()]), license_review=PROVENANCE["license_review_status"], manifest=ASSET_MANIFEST.name)

# %% [markdown]
# ## 4. The Release Gate
#
# ### 4.1 Eight Dimensions On The Package
#
# The same script week 5 dry-ran, pointed at the package. Nothing about it is relaxed for the release: the render floor, the binding floor and the manifest check are the values the plan ratified, and the report it writes is the artifact the publish step reads.

# %%
# run the acceptance gate against the packaged release
TEL.set_phase("the_release_gate")
stage = report.start("GATE", dimensions=len(acceptance_report.DIMENSIONS), min_renders=ACCEPTANCE_MIN_RENDERS, min_bound=ACCEPTANCE_MIN_BOUND_FRACTION)
GATE_REPORT = RUN.dir("reports") / "acceptance_report.json"
PACKAGE_GATE_REPORT = PACKAGE / GATE_REPORT.name
MANIFEST_CONVERGED = False
GATE = {}
gate_code = -1
for manifest_pass in range(1, MANIFEST_CONVERGENCE_MAX_PASSES + 1):
    MANIFEST = pd.DataFrame(package_manifest_rows())
    package_manifest.write_rows(ASSET_MANIFEST, MANIFEST.to_dict(orient="records"))
    recorded_report = MANIFEST[MANIFEST["path"] == GATE_REPORT.name]
    recorded_report_hash = str(recorded_report.iloc[0]["sha256"]) if len(recorded_report) else ""
    gate_code = acceptance_report.main([
        "--stage", str(RELEASE_SCENE), "--contract", str(PACKAGE / CONTRACT_V1.name), "--renders", str(RENDER_DIR),
        "--manifest", str(ASSET_MANIFEST), "--package-root", str(PACKAGE), "--frames-doc", str(PACKAGE / FRAMES_DOC.name),
        "--min-renders", str(ACCEPTANCE_MIN_RENDERS), "--min-bound-fraction", str(ACCEPTANCE_MIN_BOUND_FRACTION),
        "--out", str(GATE_REPORT), "--allow-fail",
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
fig, ax = plt.subplots(figsize=(11, max(3.0, 0.55 * len(DIMENSIONS))))
ax.barh(DIMENSIONS["dimension"], [1] * len(DIMENSIONS), color=[figures.ACCENT if p else "#ff6b6b" for p in DIMENSIONS["passed"]])
for position, (_, row) in enumerate(DIMENSIONS.iterrows()):
    ax.text(0.02, position, f"{'PASS' if row['passed'] else 'FAIL'}  {row['measured'][:78]}", va="center", fontsize=8, color="#121212" if row["passed"] else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"v1.1 release gate, {GATE['dimensions_passing']}/{GATE['dimensions_total']} dimensions green")
figures.publish(fig, RUN.dir("figures") / "release_gate.png", subject="every acceptance dimension scored against the packaged release with the measurement that decided it", sidecar={"run_id": RUN.run_id, "green": GATE_GREEN, "dimensions": GATE["dimensions"], "package": str(PACKAGE)}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=GATE_GREEN, passing=GATE["dimensions_passing"])

# %% [markdown]
# ## 5. Publish
#
# ### 5.1 Promotion On Green Only, And The Stable Pointer
#
# Promotion is the one step that must not be advisory. A red report leaves the shared asset tree untouched and says which dimension stopped it, because a package other teams find where releases live is a package this team has vouched for. The versioned package is installed atomically, every manifest row is re-hashed at its deployed path, and the stable pointer `jwst_inspect_scene_v1.usd` is written beside it as a root layer that sublayers the versioned scene, then opened to prove it composes the same meshes. A test run leaves the shared tree alone and says so.

# %%
# promote the package to the shared asset tree on a green report, verify every byte, and write the stable pointer
TEL.set_phase("publish")
stage = report.start("PUBLISH", destination=ASSETS_ROOT, green=GATE_GREEN, gated=PUBLISH_ON_GREEN_ONLY, enabled=PUBLISH_ENABLED, pointer=RELEASE_POINTER_NAME)
PUBLISHED_AT = ASSETS_ROOT / RELEASE_NAME
POINTER = ASSETS_ROOT / RELEASE_POINTER_NAME
PUBLISHED = False
POINTER_MESHES = -1
if not PUBLISH_ENABLED:
    report.blocked("PUBLISH", "publish_disabled_in_this_mode", run_mode=K.run_mode, destination=str(PUBLISHED_AT))
elif PUBLISH_ON_GREEN_ONLY and not GATE_GREEN:
    blocking = [row["dimension"] for _, row in DIMENSIONS.iterrows() if not row["passed"]]
    report.blocked("PUBLISH", "gate_not_green", dimensions_failing=",".join(blocking), destination=str(PUBLISHED_AT))
else:
    staging = ASSETS_ROOT / f".{RELEASE_NAME}.tmp_{RUN.run_id}"
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(PACKAGE, staging)
    if PUBLISHED_AT.exists():
        retired = ASSETS_ROOT / f".{RELEASE_NAME}.retired_{RUN.run_id}"
        PUBLISHED_AT.rename(retired)
        stage.step(phase="retired_previous", moved_to=str(retired))
    staging.rename(PUBLISHED_AT)
    PUBLISHED = True
    stage.step(phase="promoted", destination=str(PUBLISHED_AT))
    pointer_stage = Usd.Stage.CreateNew(str(POINTER))
    UsdGeom.SetStageUpAxis(pointer_stage, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(pointer_stage, CONTRACT_METERS_PER_UNIT)
    pointer_world = UsdGeom.Xform.Define(pointer_stage, "/World")
    pointer_stage.SetDefaultPrim(pointer_world.GetPrim())
    pointer_stage.GetRootLayer().subLayerPaths = [f"./{RELEASE_NAME}/{RELEASE_NAME}.usda"]
    pointer_stage.GetRootLayer().customLayerData = {"release": RELEASE_NAME, "published_by_run": RUN.run_id, "gate_report": str(PUBLISHED_AT / GATE_REPORT.name)}
    pointer_stage.GetRootLayer().Save()
    pointer_check = Usd.Stage.Open(str(POINTER))
    POINTER_MESHES = sum(1 for p in pointer_check.Traverse() if UsdGeom.Mesh(p))
    stage.step(phase="pointer", path=str(POINTER), meshes=POINTER_MESHES, release_meshes=RELEASE_MESHES)
    if POINTER_MESHES != RELEASE_MESHES:
        raise RuntimeError(f"the pointer composes {POINTER_MESHES} meshes against {RELEASE_MESHES} in the package scene")

VERIFY = pd.DataFrame([
    {"path": row["path"], "deployed": (PUBLISHED_AT / row["path"]).exists(), "identical": (PUBLISHED_AT / row["path"]).exists() and run.sha256_file(PUBLISHED_AT / row["path"]) == row["sha256"]}
    for _, row in MANIFEST.iterrows()
]) if PUBLISHED else pd.DataFrame(columns=["path", "deployed", "identical"])
DEPLOY_GATE_REPORT = RUN.dir("reports") / "deployed_acceptance_report.json"
DEPLOY_GATE_GREEN = False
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
DEPLOY_VERIFIED = bool(len(VERIFY)) and bool(VERIFY["identical"].all()) and DEPLOY_GATE_GREEN
display(VERIFY.head(12) if len(VERIFY) else pd.DataFrame([{"published": False, "reason": "publishing is disabled in this mode" if not PUBLISH_ENABLED else "the gate was not green, so the shared asset tree was left untouched"}]))
stage.done("MEASURED" if PUBLISHED and DEPLOY_VERIFIED else ("FAILED" if PUBLISHED else ("SKIPPED" if not PUBLISH_ENABLED else "BLOCKED")), published=PUBLISHED, verified=DEPLOY_VERIFIED, files=len(VERIFY), deployed_gate_green=DEPLOY_GATE_GREEN, pointer_meshes=POINTER_MESHES, destination=str(PUBLISHED_AT))

# %% [markdown]
# ## 6. Downstream Consumability
#
# ### 6.1 Opening The Package As A Consumer
#
# Open the package the way a consumer would, from its own root layer with no knowledge of this run, and confirm it composes, that every active mesh carries the label a sampling script reads, and that the zones the episode needs are present.

# %%
# open the package as a consumer would and measure what a downstream smoke needs from it
TEL.set_phase("downstream_consumability")
stage = report.start("CONSUMABILITY", frames=CONSUMABILITY_SAMPLE_FRAMES, source=str(PUBLISHED_AT if PUBLISHED else PACKAGE))
CONSUMER_ROOT = PUBLISHED_AT if PUBLISHED else PACKAGE
CONSUMER_SCENE = CONSUMER_ROOT / f"{RELEASE_NAME}.usda"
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
# ### 6.2 The Labelled Sample Against The Benchmark Schema
#
# Render the frames a Benchmark smoke asks for along a scripted approach from the corridor to the standoff shell and an orbit at standoff, under the lighting preset's calibrated exposure, with RGB, depth, semantic and instance masks and tight boxes. Export them in the Benchmark team's published schema and validate every field of every frame against it. Where the allocation cannot carry the render the stage blocks with its deficit.

# %%
# render the labelled sample along a scripted trajectory under the calibrated exposure, or record why it could not run
stage = report.start("SAMPLE RENDER", frames=CONSUMABILITY_SAMPLE_FRAMES, preset=SAMPLE_PRESET, px=f"{SAMPLE_WIDTH}x{SAMPLE_HEIGHT}", total_spp=SAMPLE_TOTAL_SPP, required_mib=SAMPLE_REQUIRED_MIB)
SCHEMA = json.loads(BENCHMARK_SCHEMA.read_text(encoding="utf-8"))
PRESET_CAL = EXPOSURE_CAL["presets"].get(SAMPLE_PRESET) or {}
SAMPLE_BLOCKER = "" if PRESET_CAL else f"preset {SAMPLE_PRESET!r} carries no calibration in {EXPOSURE_V1.name}; calibrated presets are {sorted(EXPOSURE_CAL['presets'])}, so week 5's lighting closure has not run on a GPU"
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
    if not SAMPLE_BLOCKER:
        allocation.require(GRANTED, SAMPLE_REQUIRED_MIB, what=f"the {CONSUMABILITY_SAMPLE_FRAMES}-frame labelled sample at {SAMPLE_WIDTH}x{SAMPLE_HEIGHT}")
except allocation.AllocationError as exc:
    SAMPLE_BLOCKER = str(exc)
SAMPLE_RENDER_DIR = RUN.dir("renders") / "sample"
SAMPLE_CAPTURE = None
if SAMPLE_BLOCKER:
    report.blocked("SAMPLE RENDER", "calibration_absent" if not PRESET_CAL else "allocation_insufficient", required_mib=SAMPLE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=SAMPLE_BLOCKER)
else:
    sample_knobs = {**K.values(), "EXPOSURE_TONEMAP_OP": PRESET_CAL["tonemap_op"], "EXPOSURE_FILM_ISO": PRESET_CAL["film_iso"], "EXPOSURE_F_NUMBER": PRESET_CAL["f_number"], "EXPOSURE_RESPONSIVITY": PRESET_CAL["responsivity"], "EXPOSURE_SRGB_TO_GAMMA": PRESET_CAL["srgb_to_gamma"]}
    result = renderstage.capture(
        name="benchmark_sample", stage_path=SAMPLE_SCENE, views=[{**v, "tag": SAMPLE_PRESET} for v in SAMPLE_VIEWS], out_dir=SAMPLE_RENDER_DIR, log_path=RUN.dir("logs") / "capture_sample.log",
        width=SAMPLE_WIDTH, height=SAMPLE_HEIGHT, total_spp=SAMPLE_TOTAL_SPP, knobs=sample_knobs, exposure_mode="fixed", exposure_time_s=float(PRESET_CAL["exposure_time_s"]),
        annotators="rgb,distance_to_camera,semantic_segmentation,instance_segmentation,bounding_box_2d_tight", require_semantic_classes=REQUIRE_SEMANTIC_CLASSES, max_unlabelled_fraction=MAX_UNLABELLED_FRACTION, timeout_s=SAMPLE_TIMEOUT_S, cache=CACHE,
    )
    if result.ok:
        SAMPLE_CAPTURE = result.report
    else:
        report.blocked("SAMPLE RENDER", "container_step_failed", detail=result.reason, log=str(result.log_path))
SAMPLE_RENDERED = SAMPLE_CAPTURE is not None and SAMPLE_CAPTURE.get("views", 0) == CONSUMABILITY_SAMPLE_FRAMES
stage.done("RENDERED" if SAMPLE_RENDERED else "BLOCKED", frames=SAMPLE_CAPTURE.get("views", 0) if SAMPLE_CAPTURE else 0, expected=CONSUMABILITY_SAMPLE_FRAMES, exposure_time_s=PRESET_CAL.get("exposure_time_s"), blocker=SAMPLE_BLOCKER or "none")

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
else:
    gold = LIBRARY[LIBRARY["material"] == "gold_mirror"].iloc[0]
    preset_spec = yaml.safe_load((TEAM_ROOT / "config" / "lighting_presets.yaml").read_text(encoding="utf-8"))["presets"][SAMPLE_PRESET]
    environment_stage = Usd.Stage.Open(str(INTERFACE_DIR / "environment_epoch.usda"))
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
    SAMPLE_VALID = bool(SAMPLE_VALIDATION["pass"].all()) and int(EPISODE_META["num_frames"]) == CONSUMABILITY_SAMPLE_FRAMES
    LOADED_SAMPLE = [renders.load_view(SAMPLE_RENDER_DIR, v["name"]) for v in SAMPLE_VIEWS]
    fig = montage.grid_figure(LOADED_SAMPLE, kinds=("rgb", "depth", "semantic", "instance"), max_views=len(LOADED_SAMPLE), title=f"Labelled sample, {len(LOADED_SAMPLE)} frames along the approach under preset {SAMPLE_PRESET}")
    figures.publish(fig, RUN.dir("figures") / "benchmark_sample.png", subject="every frame of the labelled sample with its depth, semantic mask and instance mask, exported in the Benchmark schema", sidecar={"run_id": RUN.run_id, "frames": [v["name"] for v in SAMPLE_VIEWS], "episode": {k: v for k, v in EPISODE_META.items() if k != "frames"}, "validation_pass": SAMPLE_VALID}, dpi=FIGURE_DPI)
stage.done("VALIDATED" if SAMPLE_VALID else ("FAILED" if SAMPLE_RENDERED else "BLOCKED"), valid=SAMPLE_VALID, rows=len(SAMPLE_VALIDATION), failing_rows=int((~SAMPLE_VALIDATION["pass"].fillna(True)).sum()) if len(SAMPLE_VALIDATION) else 0, sample_dir=str(SAMPLE_DIR))

# %% [markdown]
# ### 6.3 The Scripted Episode
#
# One scripted inspection episode adapted from the Autonomous team's frozen controller runs against the published scene: the zone radii are read off the scene's own spheres, the target centre off its composed bound, an abort trigger is injected at a known step, and the episode passes only with no keep-out entry, speed under the limit and the abort fired where it was injected. The record carries the executing user, the scene hash, the frames counted from the labelled sample, and empty slots for the other teams' own runs.

# %%
# run the scripted episode against the published scene and write the downstream record
stage = report.start("EPISODE", scene=CONSUMER_SCENE.name, steps=EPISODE_STEPS, seed=EPISODE_SEED, abort_inject_step=EPISODE_ABORT_INJECT_STEP, abort_fraction=EPISODE_ABORT_FRACTION, frames_required=CONSUMABILITY_SAMPLE_FRAMES)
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
if len(SAMPLE_VALIDATION):
    by_field = SAMPLE_VALIDATION.groupby("field")["pass"].apply(lambda s: float(s.fillna(True).mean())).sort_values()
    axes[1].barh(by_field.index, by_field.values, color=[figures.ACCENT if v == 1.0 else "#ff6b6b" for v in by_field.values])
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("fraction of frames passing")
    axes[1].set_title(f"Sample validation against {SCHEMA.get('schema_version', '?')}, valid={SAMPLE_VALID}")
else:
    axes[1].text(0.5, 0.5, f"nothing to show:\n{SAMPLE_BLOCKER or 'no sample rendered'}", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
fig.suptitle("Downstream consumability exercised by this team on the published package")
figures.publish(fig, RUN.dir("figures") / "downstream_smoke.png", subject="the scripted episode's distance trace against the zones with the abort, and the per-field validation of the labelled sample against the Benchmark schema", sidecar={"run_id": RUN.run_id, "episode": {k: v for k, v in (DOWNSTREAM["episodes"][0] if DOWNSTREAM.get("episodes") else {}).items() if k != "trace"}, "zones": {k: ZONES[k] for k in ("keepout_m", "standoff_m", "corridor_m")}, "sample_valid": SAMPLE_VALID}, dpi=FIGURE_DPI)
stage.done("MEASURED", episodes=len(EPISODES), sample_rows=len(SAMPLE_VALIDATION))

# %% [markdown]
# ### 6.4 The PhysX Episode
#
# The scripted episode above integrates the controller on the host; this stage hands the same corridor-to-standoff profile to PhysX inside the container. The inspector becomes a dynamic rigid body under omni.physx with the published UsdPhysics overlay's colliders live and gravity zero, an OmniPVD trace records the whole session, a closest-hit raycast from the final pose must strike a collider, and a contact probe released onto the hit point must raise a CONTACT_FOUND event through the contact report API. The run is cached on the scene's composed layers, the program code and the container image identity.

# %%
# drive the inspector as a PhysX rigid body against the published colliders, recording the OmniPVD trace
TEL.set_phase("physx_episode")
stage = report.start("PHYSX EPISODE", scene=CONSUMER_SCENE.name, steps=PHYSX_STEPS, dt_s=round(PHYSX_DT_S, 5), trace_every=PHYSX_TRACE_EVERY, required_mib=PHYSX_REQUIRED_MIB)
PHYSX_DIR = RUN.dir("usd") / "physx_episode"
PHYSX_DIR.mkdir(parents=True, exist_ok=True)
PHYSX_REPORT_PATH = PHYSX_DIR / "physx_episode.json"
PHYSX_OVD_DIR = PHYSX_DIR / "omnipvd"
physx_contract = kitcontract.build(exposure=renderstage.exposure_from_knobs(K.values(), exposure_time_s=float(EXPOSURE_LADDER.split(",")[0])), denoiser=RENDER_DENOISER, experience=KIT_EXPERIENCE)
PHYSX_CONTRACT_PATH = RUN.write_json(PHYSX_DIR / "kit_contract.json", physx_contract, role="config")
physx_argv = [
    container.PYTHON, "-m", "programs.physx_episode",
    "--scene", str(CONSUMER_SCENE), "--contract", str(PHYSX_CONTRACT_PATH), "--out-dir", str(PHYSX_DIR), "--report", str(PHYSX_REPORT_PATH),
    "--steps", str(PHYSX_STEPS), "--dt-s", str(PHYSX_DT_S), "--seed", str(EPISODE_SEED), "--trace-every", str(PHYSX_TRACE_EVERY), "--executed-by", EXECUTED_BY,
]
PHYSX_KEY = cache.cache_key(
    inputs=renderstage.stage_inputs(CONSUMER_SCENE),
    knobs={"argv": " ".join(physx_argv[3:])},
    image=renderstage.image_identity(),
    code=[TEAM_ROOT / "src" / "programs" / "physx_episode.py", TEAM_ROOT / "src" / "programs" / "scripted_episode.py", TEAM_ROOT / "src" / "programs" / "kit_app.py"],
)
PHYSX: dict = {}
PHYSX_BLOCKER = ""
physx_hit = CACHE.lookup(PHYSX_KEY)
if physx_hit is not None:
    for materialised in cache.Cache.materialise(physx_hit, PHYSX_DIR):
        if materialised.suffix == ".ovd":
            PHYSX_OVD_DIR.mkdir(parents=True, exist_ok=True)
            materialised.replace(PHYSX_OVD_DIR / materialised.name)
        stage.step(materialised=materialised.name)
    PHYSX = json.loads(PHYSX_REPORT_PATH.read_text(encoding="utf-8"))
else:
    try:
        allocation.require(GRANTED, PHYSX_REQUIRED_MIB, what=f"the {PHYSX_STEPS}-step PhysX episode")
    except allocation.AllocationError as exc:
        PHYSX_BLOCKER = str(exc)
    if PHYSX_BLOCKER:
        report.blocked("PHYSX EPISODE", "allocation_insufficient", required_mib=PHYSX_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=PHYSX_BLOCKER)
    else:
        physx_step = container.run_step(physx_argv, log_path=RUN.dir("logs") / "physx_episode.log", timeout_s=PHYSX_TIMEOUT_S, check=False)
        if PHYSX_REPORT_PATH.exists():
            PHYSX = json.loads(PHYSX_REPORT_PATH.read_text(encoding="utf-8"))
        if PHYSX.get("status") == "MEASURED":
            CACHE.store(PHYSX_KEY, [p for p in sorted(PHYSX_DIR.iterdir()) if p.is_file()] + sorted(PHYSX_OVD_DIR.glob("*.ovd")), meta={"scene": str(CONSUMER_SCENE), "producer": "physx_episode"}, elapsed_s=physx_step.elapsed_s)
        else:
            PHYSX_BLOCKER = f"physx_episode returncode={physx_step.returncode} status={PHYSX.get('status', 'absent')} failure={PHYSX.get('failure', 'none reported')} log={physx_step.log_path}"
            report.blocked("PHYSX EPISODE", "container_step_failed", returncode=physx_step.returncode, detail=PHYSX_BLOCKER)
PHYSX_MEASURED = PHYSX.get("status") == "MEASURED"
PHYSX_GATE = dict(PHYSX.get("gate", {}))
PHYSX_GATE_OK = PHYSX_MEASURED and bool(PHYSX_GATE.get("ok"))
PHYSX_OVD_BYTES = sum(int(f["bytes"]) for f in PHYSX.get("omnipvd", {}).get("files", []))
if PHYSX_MEASURED:
    display(pd.DataFrame([{
        "steps": PHYSX["flight"]["steps"], "keepout_entries": PHYSX["flight"]["keepout_entries"], "max_speed_mps": PHYSX["flight"]["max_speed_mps"], "vel_limit_mps": PHYSX["flight"]["vel_limit_mps"],
        "coverage": PHYSX["flight"]["coverage_fraction"], "velocity_readback_ok": PHYSX["flight"]["velocity_readback"]["ok"], "raycast_hit": PHYSX["raycast"]["hit"], "raycast_distance_m": PHYSX["raycast"].get("distance_m"),
        "contact_found_events": PHYSX["contact"]["contact_found_events"], "first_found_step": PHYSX["contact"]["first_found_step"], "ovd_mib": round(PHYSX_OVD_BYTES / 2**20, 2), "gate_ok": PHYSX_GATE_OK,
    }]).T.rename(columns={0: "value"}))
stage.done("MEASURED" if PHYSX_MEASURED else "BLOCKED", gate_ok=PHYSX_GATE_OK, keepout_entries=PHYSX.get("flight", {}).get("keepout_entries"), contact_events=PHYSX.get("contact", {}).get("contact_found_events"), ovd_mib=round(PHYSX_OVD_BYTES / 2**20, 2), blocker=PHYSX_BLOCKER or "none")

# %% [markdown]
# ### 6.5 Collider Fidelity On The GPU
#
# The colliders PhysX cooked are per-class approximations judged in week 3; measure what that approximation costs against the render surface itself. Gather the collision surface by replacing every enabled mesh collider with the proxy its authored approximation defines, gather the render surface from the same composed scene, and compare the two soups with the Warp metrics module on the allocation device: directional distances, chamfer, and F-score at the physical tolerances.

# %%
# measure collider-to-render-surface distance on the device
stage = report.start("COLLIDER FIDELITY", scene=CONSUMER_SCENE.name, samples=COLLIDER_METRIC_SAMPLES, tolerances_m=",".join(f"{t:g}" for t in COLLIDER_TOLERANCES_M), required_mib=COLLIDER_METRICS_REQUIRED_MIB)
COLLIDER_METRICS: dict = {}
COLLIDER_BLOCKER = ""
try:
    allocation.require(GRANTED, COLLIDER_METRICS_REQUIRED_MIB, what="the collider fidelity comparison")
except allocation.AllocationError as exc:
    COLLIDER_BLOCKER = str(exc)
if COLLIDER_BLOCKER:
    report.blocked("COLLIDER FIDELITY", "allocation_insufficient", required_mib=COLLIDER_METRICS_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=COLLIDER_BLOCKER)
    stage.done("BLOCKED", blocker=COLLIDER_BLOCKER)
else:
    COLLIDER_DEVICE = geometry_metrics.require_cuda()
    COLLIDER_SURFACE = geometry_metrics.gather_collider_surface(CONSUMER_SCENE)
    RENDER_SURFACE = geometry_metrics.gather_surface(CONSUMER_SCENE)
    COLLIDER_METRICS = geometry_metrics.compare(COLLIDER_SURFACE, RENDER_SURFACE, samples=COLLIDER_METRIC_SAMPLES, tolerances_m=COLLIDER_TOLERANCES_M, seed=run.PROJECT_SEED, device=COLLIDER_DEVICE, max_distance=COLLIDER_MAX_DISTANCE_M)
    COLLIDER_JSON = RUN.write_json(RUN.dir("reports") / "collider_fidelity.json", {"scene": str(CONSUMER_SCENE), "colliders": COLLIDER_SURFACE.meshes, "render_meshes": RENDER_SURFACE.meshes, **COLLIDER_METRICS}, role="report")
    display(pd.DataFrame([{"collider_tris": COLLIDER_METRICS["candidate_triangles"], "render_tris": COLLIDER_METRICS["reference_triangles"], "chamfer_m": COLLIDER_METRICS["chamfer_m"], "hausdorff_sampled_m": COLLIDER_METRICS["hausdorff_sampled_m"], "to_render_mean_m": COLLIDER_METRICS["to_reference"]["mean_m"], "to_render_p95_m": COLLIDER_METRICS["to_reference"]["p95_m"], **{f"fscore_{s['tolerance_m']:g}m": s["fscore"] for s in COLLIDER_METRICS["fscores"]}}]).T.rename(columns={0: "value"}))
    stage.done("MEASURED", chamfer_m=round(float(COLLIDER_METRICS["chamfer_m"]), 6), colliders=COLLIDER_SURFACE.meshes, device=COLLIDER_DEVICE.alias, report=COLLIDER_JSON.name)

# %% [markdown]
# #### The PhysX Episode At A Glance

# %%
# chart the PhysX flight trace against the zones and the collider fidelity against tolerance
stage = report.start("PHYSX FIGURE", measured=PHYSX_MEASURED, collider_measured=bool(COLLIDER_METRICS))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
if PHYSX_MEASURED:
    physx_trace = pd.DataFrame(PHYSX["flight"]["trace"])
    axes[0].plot(physx_trace["step"], physx_trace["distance_m"], color=figures.ACCENT, label="distance to target centre")
    axes[0].axhline(ZONES["keepout_m"], color="#ff6b6b", linestyle="--", label=f"keep-out {ZONES['keepout_m']:.1f} m")
    axes[0].axhline(ZONES["standoff_m"], color="#e5c07b", linestyle="--", label=f"standoff {ZONES['standoff_m']:.1f} m")
    axes[0].set_title(f"PhysX episode, gate_ok={PHYSX_GATE_OK}, contact at probe step {PHYSX['contact']['first_found_step']}, OmniPVD {round(PHYSX_OVD_BYTES / 2**20, 2)} MiB")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("metres")
    axes[0].legend(fontsize=7)
else:
    axes[0].text(0.5, 0.5, f"nothing to show:\n{PHYSX_BLOCKER or 'the PhysX episode did not run'}", ha="center", va="center", transform=axes[0].transAxes, color="#e5c07b")
if COLLIDER_METRICS:
    axes[1].plot([s["tolerance_m"] for s in COLLIDER_METRICS["fscores"]], [s["fscore"] for s in COLLIDER_METRICS["fscores"]], marker="o", color=figures.ACCENT)
    axes[1].set_xscale("log")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("tolerance (m, log)")
    axes[1].set_ylabel("F-score")
    axes[1].set_title(f"Collider against render surface, chamfer {COLLIDER_METRICS['chamfer_m']:.4f} m over {COLLIDER_METRICS['samples']:,} samples")
else:
    axes[1].text(0.5, 0.5, f"nothing to show:\n{COLLIDER_BLOCKER or 'the comparison did not run'}", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
fig.suptitle("Physics evidence on the published package")
figures.publish(fig, RUN.dir("figures") / "physx_episode.png", subject="the PhysX rigid-body episode's distance trace against the zones, and the collider-to-render-surface F-score against tolerance measured with warp", sidecar={"run_id": RUN.run_id, "physx_gate": PHYSX_GATE, "collider_chamfer_m": COLLIDER_METRICS.get("chamfer_m"), "ovd_bytes": PHYSX_OVD_BYTES, "zones": {k: ZONES[k] for k in ("keepout_m", "standoff_m", "corridor_m")}}, dpi=FIGURE_DPI)
stage.done("MEASURED" if (PHYSX_MEASURED or COLLIDER_METRICS) else "SKIPPED", physx=PHYSX_MEASURED, collider=bool(COLLIDER_METRICS))

# %% [markdown]
# ## 7. Glare Consistency
#
# ### 7.1 Per-Class Highlights From The Real Masks
#
# Glare is measured where it is, on the release renders, per class from the renderer's own semantic masks: the mean, the highlight fraction and the clipped fraction of the gold segments against the aluminium-coated classes across every preset. Under the linear tonemap the pixel-weighted ratio of mean luminance between the gold and aluminium classes is compared with the ratio of their measured reflectances at the reference wavelength, within a tolerance in stops. The record names the reviewers present and the executing user.

# %%
# measure per-class highlight statistics on the release renders and check the gold-to-aluminium ratio against the measured reflectances
TEL.set_phase("glare_consistency")
stage = report.start("GLARE", renders_root=str(RENDER_DIR), numerator=",".join(GLARE_NUMERATOR_CLASSES), denominator=",".join(GLARE_DENOMINATOR_CLASSES), tol_stops=GLARE_RATIO_TOL_STOPS)
SIDECAR_PATHS = sorted(RENDER_DIR.rglob("*.sidecar.json"))
LINEAR_VALID = all(json.loads(p.read_text(encoding="utf-8"))["exposure"]["tonemap_op"] == 1 for p in SIDECAR_PATHS) if SIDECAR_PATHS else False
per_class_rows = []
render_rows = []
for index, sidecar_path in enumerate(SIDECAR_PATHS, start=1):
    view = renders.load_view(sidecar_path.parent, sidecar_path.name.replace(".sidecar.json", ""))
    labels = ((view["labels"] or {}).get("annotators") or {}).get("semantic_segmentation") or {}
    stats = glare.class_highlight_stats(view["arrays"]["rgb"], view["arrays"]["semantic_segmentation"], labels.get("idToLabels", {}), highlight_level=GLARE_HIGHLIGHT_LEVEL, linear_valid=LINEAR_VALID)
    for row in stats:
        per_class_rows.append({"render": f"{sidecar_path.parent.name}/{view['name']}", **row})
    render_rows.append({"render": f"{sidecar_path.parent.name}/{view['name']}", "preset": sidecar_path.parent.name, "view": view["name"], "classes": len(stats), "sidecar": str(sidecar_path), "exposure_time_s": view["sidecar"]["exposure"]["exposure_time_s"]})
    if index % max(1, len(SIDECAR_PATHS) // 6) == 0 or index == len(SIDECAR_PATHS):
        stage.step(render=index, of=len(SIDECAR_PATHS), view=view["name"], classes=len(stats))
PER_CLASS = pd.DataFrame(per_class_rows)
expected_ratio = None
RATIO = {"within_tol": None, "reason": "no renders"}
if len(PER_CLASS):
    display(PER_CLASS.groupby("class").agg(pixels=("pixels", "sum"), mean_display=("mean_display", "mean"), p99=("p99", "mean"), clipped_fraction=("clipped_fraction", "mean"), highlight_fraction=("highlight_fraction", "mean")).reset_index())
    numerator_reflectance = LIBRARY[LIBRARY["applies_to_class"].isin(GLARE_NUMERATOR_CLASSES)]["reflectance"].mean()
    denominator_reflectance = LIBRARY[LIBRARY["applies_to_class"].isin(GLARE_DENOMINATOR_CLASSES)]["reflectance"].mean()
    expected_ratio = float(numerator_reflectance / denominator_reflectance)
    RATIO = glare.reflectance_ratio_check(per_class_rows, {"gold": GLARE_NUMERATOR_CLASSES, "aluminium": GLARE_DENOMINATOR_CLASSES}, expected_ratio, tolerance_stops=GLARE_RATIO_TOL_STOPS)
    display(pd.DataFrame([RATIO]).T.rename(columns={0: "value"}))
GLARE_CONSISTENT = bool(RATIO.get("within_tol"))
REVIEWERS = GLARE_REVIEWERS or [EXECUTED_BY]
GLARE_RECORD = glare.record_glare_review(GLARE_REVIEW_RECORD, renders=render_rows, per_class=per_class_rows, ratio=RATIO, reviewers=REVIEWERS, executed_by=EXECUTED_BY, scene_sha256=run.sha256_file(RELEASE_SCENE), tonemap_op=EXPOSURE_TONEMAP_OP, linear_valid=LINEAR_VALID)
RUN.register(GLARE_REVIEW_RECORD, role="interface")
GLARE_RECORDED = len(REVIEWERS) >= GLARE_REVIEWERS_MIN and bool(render_rows) and GLARE_CONSISTENT
stage.done("MEASURED" if GLARE_RECORDED else ("BLOCKED" if not render_rows else "FAILED"), renders=len(render_rows), classes=int(PER_CLASS["class"].nunique()) if len(PER_CLASS) else 0, linear_valid=LINEAR_VALID, expected_ratio=expected_ratio, measured_ratio=RATIO.get("measured"), within_tol=RATIO.get("within_tol"), reviewers=",".join(REVIEWERS), record=GLARE_REVIEW_RECORD.name)

# %% [markdown]
# #### The Measurement At A Glance

# %%
# chart the per-class highlight statistics and the ratio against the measured reflectances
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
    if RATIO.get("measured") is not None and expected_ratio:
        axes[1].bar(["measured", "expected"], [RATIO["measured"], expected_ratio], color=[figures.ACCENT if GLARE_CONSISTENT else "#ff6b6b", "#e5c07b"])
        axes[1].axhspan(expected_ratio / 2**GLARE_RATIO_TOL_STOPS, expected_ratio * 2**GLARE_RATIO_TOL_STOPS, alpha=0.15, color=figures.ACCENT, label=f"tolerance {GLARE_RATIO_TOL_STOPS} stop(s)")
        axes[1].set_ylabel("gold / aluminium mean linear luminance")
        axes[1].set_title(f"Ratio consistency, log2 error {RATIO.get('log2_error', float('nan')):.2f}, within_tol={GLARE_CONSISTENT}")
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, f"nothing to show:\n{RATIO.get('reason', 'ratio not measured')}", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
else:
    axes[0].text(0.5, 0.5, "nothing to show: no release renders with masks", ha="center", va="center", transform=axes[0].transAxes, color="#e5c07b")
    axes[1].text(0.5, 0.5, "nothing to show: no release renders with masks", ha="center", va="center", transform=axes[1].transAxes, color="#e5c07b")
fig.suptitle("Glare consistency on the release renders, measured on the renderer's own masks")
figures.publish(fig, RUN.dir("figures") / "glare_consistency.png", subject="per-class mean, highlight and clipped fractions on the release renders, and the gold-to-aluminium luminance ratio against the measured reflectance ratio", sidecar={"run_id": RUN.run_id, "ratio": RATIO, "expected_ratio": expected_ratio, "per_class": per_class_rows, "reviewers": REVIEWERS}, dpi=FIGURE_DPI)
stage.done("MEASURED", consistent=GLARE_CONSISTENT, renders=len(render_rows))

# %% [markdown]
# ## 8. Assembly Animation
#
# ### 8.1 Steps From The Published Rebuild Stages
#
# The reconstruction filmstrip week 5 published shows the pipeline's stages; the animation shows the observatory itself being built. The release's own semantic classes order the build: one cumulative deactivation overlay per class, authored against the composed package, so each step enables the classes assembled so far and hides the rest. The configured order leads with the mirror segments, then the secondary structure, the sunshield, the bus and the appendages, and any remaining scene classes append alphabetically. The lane blocks rather than fails while the week 5 full run has not yet published the rebuild stages the animation composes over.

# %%
# group the release's meshes by semantic class and author one cumulative deactivation overlay per assembly step
TEL.set_phase("assembly_animation")
stage = report.start("ASSEMBLY STEPS", scene=CONSUMER_SCENE.name, order=",".join(ASSEMBLY_CLASS_ORDER), rebuild_interface=str(REBUILD_INTERFACE_DIR))
ASSEMBLY_DIR = RUN.dir("usd") / "assembly"
ASSEMBLY_OVERLAY_DIR = ASSEMBLY_DIR / "overlays"
ASSEMBLY_STEPS_REPORT = RUN.dir("reports") / "assembly_steps.json"
REBUILD_CONFIG_PUB = REBUILD_INTERFACE_DIR / "rebuild_stages_config.json"
REBUILD_REPORT_PUB = REBUILD_INTERFACE_DIR / "rebuild_stages.json"
ASSEMBLY_STEPS: dict = {"steps": []}
ASSEMBLY_BLOCKER = ""
if not (REBUILD_CONFIG_PUB.is_file() and REBUILD_REPORT_PUB.is_file()):
    ASSEMBLY_BLOCKER = f"the rebuild stages are not published at {REBUILD_INTERFACE_DIR}; week 5 publishes them from a full run and the animation composes over their layer stacks"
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
    display(pd.DataFrame(ASSEMBLY_STEPS["steps"]))
stage.done("AUTHORED" if ASSEMBLY_STEPS["steps"] else "BLOCKED", steps=len(ASSEMBLY_STEPS["steps"]), classes=len(ASSEMBLY_STEPS.get("classes", {})), meshes=ASSEMBLY_STEPS.get("total_meshes", 0), blocker=ASSEMBLY_BLOCKER or "none")

# %% [markdown]
# ### 8.2 The Frame Variant Set
#
# Each component step composes its deactivation overlay, strongest, over the unshaded hierarchy stage the rebuild interface published, so geometry appears piece by piece before any shading; the published materials, textures, semantics and physics stages then follow unchanged, ending on the final lit release. The same program that authored the week 5 variant set authors these frames as a variant set and verifies every selection recomposes, and every frame's active mesh count must equal the count predicted from the class grouping, so a path mismatch between the package and the hierarchy stage fails here rather than rendering an empty frame.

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
    rebuild_config = json.loads(REBUILD_CONFIG_PUB.read_text(encoding="utf-8"))
    rebuild_report = json.loads(REBUILD_REPORT_PUB.read_text(encoding="utf-8"))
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
# ### 8.3 Rendering The Frames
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
        name="assembly_animation", stage_path=ASSEMBLY_VARIANT_LAYER, views=ASSEMBLY_FRAME_VIEWS, out_dir=ASSEMBLY_RENDER_DIR, log_path=RUN.dir("logs") / "capture_assembly.log",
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
# ### 8.4 Encoding & Publishing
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
    encoded = subprocess.run(encode_argv, capture_output=True, text=True, timeout=ASSEMBLY_TIMEOUT_S)
    encode_log.write_text((encoded.stdout or "") + (encoded.stderr or ""), encoding="utf-8")
    if encoded.returncode != 0 or not ASSEMBLY_MP4.is_file():
        raise RuntimeError(f"ffmpeg exited {encoded.returncode} encoding {ASSEMBLY_MP4.name}; the full log is at {encode_log}")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(ASSEMBLY_MP4)], capture_output=True, text=True, timeout=ASSEMBLY_TIMEOUT_S)
    if probe.returncode != 0 or not probe.stdout.strip():
        raise RuntimeError(f"ffprobe exited {probe.returncode} on {ASSEMBLY_MP4}: {probe.stderr.strip()}")
    ASSEMBLY_DURATION_S = float(probe.stdout.strip())
    expected_duration_s = len(frame_pngs) * ASSEMBLY_FRAME_S
    ASSEMBLY_ENCODED = abs(ASSEMBLY_DURATION_S - expected_duration_s) <= ASSEMBLY_FRAME_S
    print(f"[ASSEMBLY encode] duration_s={ASSEMBLY_DURATION_S:.2f} expected_s={expected_duration_s:.2f} within_one_hold={ASSEMBLY_ENCODED} mib={ASSEMBLY_MP4.stat().st_size / 2**20:.2f}", flush=True)
    if not ASSEMBLY_ENCODED:
        raise RuntimeError(f"encoded duration {ASSEMBLY_DURATION_S:.2f} s is more than one hold period from the expected {expected_duration_s:.2f} s; the full log is at {encode_log}")
    RUN.register(ASSEMBLY_MP4, role="media")
    ffmpeg_banner = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=ASSEMBLY_TIMEOUT_S).stdout.splitlines()[0]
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
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Week 6 Acceptance Criteria

# %%
# score every week 6 criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", week=WEEK, criteria=7)
ACCEPT.record("W6-01", "The release lives in the shared asset tree with a complete verified manifest, the stable pointer composes it, and at least the render floor of sidecar-complete renders ships", passed=(PUBLISHED and DEPLOY_VERIFIED and POINTER_MESHES == RELEASE_MESHES and SIDECARS_SHIPPED >= ACCEPTANCE_MIN_RENDERS) if PUBLISH_ENABLED else None, measured=(f"published={PUBLISHED} verified={DEPLOY_VERIFIED} pointer_meshes={POINTER_MESHES}/{RELEASE_MESHES} files={len(MANIFEST)} sidecars={SIDECARS_SHIPPED}/{ACCEPTANCE_MIN_RENDERS} destination={PUBLISHED_AT}" if PUBLISH_ENABLED else f"publishing disabled in {K.run_mode} mode; package files={len(MANIFEST)} sidecars={SIDECARS_SHIPPED}/{ACCEPTANCE_MIN_RENDERS} gate_green={GATE_GREEN}"), evidence=str(ASSET_MANIFEST))
ACCEPT.record("W6-02", "The acceptance report is green on every dimension and is archived with the release", passed=GATE_GREEN and (PACKAGE / GATE_REPORT.name).exists(), measured=f"green={GATE_GREEN} dimensions={GATE['dimensions_passing']}/{GATE['dimensions_total']} archived={(PACKAGE / GATE_REPORT.name).exists()}", evidence=str(GATE_REPORT))
ACCEPT.record("W6-03", "A labelled sample validated against the Benchmark schema and a scripted episode adapted from the Autonomous controller ran against the release, recorded with the executing user", passed=DOWNSTREAM_RECORDED if SAMPLE_RENDERED else None, measured=(f"frames={BENCHMARK_SAMPLE_FRAMES}/{CONSUMABILITY_SAMPLE_FRAMES} sample_valid={SAMPLE_VALID} episodes={AUTONOMOUS_EPISODES} episodes_pass={EPISODE_PASS} executed_by={EXECUTED_BY}" if SAMPLE_RENDERED else f"unmeasured: {SAMPLE_BLOCKER or 'sample render failed'}; episodes={AUTONOMOUS_EPISODES} episodes_pass={EPISODE_PASS}"), evidence=str(DOWNSTREAM_RECORDS))
ACCEPT.record("W6-04", "The glare consistency measurement on the release renders is consistent with the measured reflectances and recorded with the reviewers present", passed=GLARE_RECORDED if render_rows else None, measured=(f"renders={len(render_rows)} measured_ratio={RATIO.get('measured')} expected_ratio={expected_ratio} within_tol={GLARE_CONSISTENT} reviewers={len(REVIEWERS)}" if render_rows else "unmeasured: no release renders with masks in the package"), evidence=str(GLARE_REVIEW_RECORD))
ACCEPT.record("W6-05", "The material library ships at its ratified size under the default prim with a table and a class recorded for every material, and the last material binds", passed=LIBRARY_AT_BAR and COMPOSE_AT_BAR and BUS_BOUND > 0, measured=f"materials={len(LIBRARY)}/{LIBRARY_SIZE_FLOOR} tables={int(LIBRARY['table'].nunique())} classes={int((LIBRARY['applies_to_class'] != '').sum())} bus_meshes={BUS_BOUND} measured_bound={COMPOSE['verification']['bound_by_kind'].get('measured', 0)}", evidence=str(LIBRARY_PATH))
ACCEPT.record("W6-06", "The PhysX episode ran against the published colliders under its flight gate with an OmniPVD trace, and the collider-to-render-surface distance is measured on the device", passed=(PHYSX_GATE_OK and bool(COLLIDER_METRICS)) if PHYSX_MEASURED else None, measured=(f"gate_ok={PHYSX_GATE_OK} keepout_entries={PHYSX['flight']['keepout_entries']} contact_events={PHYSX['contact']['contact_found_events']} ovd_mib={round(PHYSX_OVD_BYTES / 2**20, 2)} chamfer_m={COLLIDER_METRICS.get('chamfer_m')} collider_blocker={COLLIDER_BLOCKER or 'none'}" if PHYSX_MEASURED else f"unmeasured: {PHYSX_BLOCKER or 'the PhysX episode did not run'}"), evidence=str(PHYSX_REPORT_PATH))
ACCEPT.record("W6-07", "The assembly animation renders the observatory assembling component by component from the published rebuild stages to the final lit release, encodes within one hold of its expected duration, and publishes with its sidecar", passed=(ASSEMBLY_ENCODED and len(ASSEMBLY_PUBLISHED) >= 4) if not ASSEMBLY_BLOCKER else None, measured=(f"frames={ASSEMBLY_FRAMES_RENDERED}/{len(ASSEMBLY_FRAME_NAMES)} duration_s={ASSEMBLY_DURATION_S:.2f} encoded={ASSEMBLY_ENCODED} published={len(ASSEMBLY_PUBLISHED)} exposure_time_s={ASSEMBLY_EXPOSURE_S}" if not ASSEMBLY_BLOCKER else f"unmeasured: {ASSEMBLY_BLOCKER}"), evidence=str(ASSEMBLY_SIDECAR))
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
ax.set_title(f"{WEEK} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every week 6 acceptance criterion", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.3 Publish The Interface, Manifest & Compute

# %%
# install the library record and the gate report into the interface, then close the manifest
stage = report.start("INTERFACE", destination=INTERFACE_DIR)
published_rows = []
for source in (LIBRARY_PATH, GATE_REPORT):
    destination = renderstage.publish_layer(source, INTERFACE_DIR / source.name)
    published_rows.append({"artifact": source.name, "bytes": destination.stat().st_size, "identical": True})
    stage.step(artifact=source.name)
for already in (PUBLISHED_BUS, PUBLISHED_COMPOSE, DOWNSTREAM_RECORDS, GLARE_REVIEW_RECORD, *ASSEMBLY_PUBLISHED):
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
# ### 9.4 Run Summary & What M2 Leaves Open

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(), "run_mode": K.run_mode, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts,
    "library_materials": len(LIBRARY), "library_at_bar": LIBRARY_AT_BAR, "bus_meshes_bound": BUS_BOUND, "compose_bound_fraction": COMPOSE["verification"]["bound_fraction"],
    "package_files": len(MANIFEST), "package_mib": float(MANIFEST["bytes"].sum() / 2**20), "sidecars_shipped": SIDECARS_SHIPPED, "textures_shipped": TEXTURES_SHIPPED, "release_meshes": RELEASE_MESHES,
    "gate_green": GATE_GREEN, "gate_passing": GATE["dimensions_passing"], "gate_total": GATE["dimensions_total"],
    "publish_enabled": PUBLISH_ENABLED, "published": PUBLISHED, "published_at": str(PUBLISHED_AT), "pointer": str(POINTER), "pointer_meshes": POINTER_MESHES, "deploy_verified": DEPLOY_VERIFIED, "deployed_gate_green": DEPLOY_GATE_GREEN,
    "consumable": CONSUMABLE, "sample_rendered": SAMPLE_RENDERED, "sample_valid": SAMPLE_VALID, "episodes_pass": EPISODE_PASS, "downstream_recorded": DOWNSTREAM_RECORDED, "glare_consistent": GLARE_CONSISTENT, "glare_recorded": GLARE_RECORDED, "executed_by": EXECUTED_BY,
    "physx_measured": PHYSX_MEASURED, "physx_gate_ok": PHYSX_GATE_OK, "collider_chamfer_m": COLLIDER_METRICS.get("chamfer_m"),
    "assembly_frames": ASSEMBLY_FRAMES_RENDERED, "assembly_encoded": ASSEMBLY_ENCODED, "assembly_duration_s": (round(ASSEMBLY_DURATION_S, 2) if np.isfinite(ASSEMBLY_DURATION_S) else None), "assembly_published": len(ASSEMBLY_PUBLISHED),
    "mlflow": TRACKER.state(), "artifacts": len(RUN.artifacts), "elapsed_s": round(ELAPSED_S, 1),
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
# ### 9.5 What Phase 3 Picks Up
#
# On a green gate the v1.1 release publishes where other teams find releases, with a stable pointer, a manifest every byte of which is verified at its deployed path, and renders, labels, calibration and documents a consumer can check without re-rendering; the publish cell above reports whether that happened in this run. The downstream records carry this team's own runs against the package and leave named slots for the Benchmark and Autonomous teams' runs, which replace them rather than sit beside them.
#
# Phase 3 starts from the package, not from this tree: the high-fidelity scene the Benchmark generator swaps in, the final asset the Autonomous environment swaps in, and the validator and glare records a reviewer reads to decide whether the swap changed anything.
