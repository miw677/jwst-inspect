# %% [markdown]
# # Week 3: LOD Sweep, Physical Lighting, Materials Start
#
# Digital Twin, Phase 2, week 3, covering Monday August 10 to Sunday August 16.
#
# Week 2 turned the contract into a gate and put every gap it found under governance with a named closing week. Week 3 closes the first of them and opens the physics, lighting and level-of-detail lanes on a scene composed the way every later week composes it.
#
# Five tasks run here. G1-02 extracts the eighteen primary mirror segments as individually named, individually posable prims, selected by a geometric signature rather than by a name the export does not carry, and composes them into a working scene in which every claimed source copy is switched off at its composed path and every rebuilt mesh binds a material that resolves. G1-04 authors the environment layer, a star-map dome plus a sun at the measured irradiance and its real angular diameter. G1-05 begins the gold mirror and aluminised kapton materials from the measured optical constants. G1-20 authors the physics overlay on that composed scene with per-class colliders whose fidelity is measured rather than asserted. G1-17 generates the level-of-detail candidates as overlays over the composed scene, measures the render noise floor on repeated renders of the reference, and sweeps the candidates only once the floor resolves the fidelity threshold.
#
# The sweep is gated on its own instrument. A claim that added geometry does not change a render is a claim about the renderer's noise as much as about the geometry, so the pilot publishes the noise floor first and the sweep is admissible only above it.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Parameters](#1-setup--parameters)
# - [2. Segment Extraction](#2-segment-extraction)
# - [3. Environment Layer](#3-environment-layer)
# - [4. Measured Materials](#4-measured-materials)
# - [5. Working Scene Composition](#5-working-scene-composition)
# - [6. Physics Overlay](#6-physics-overlay)
# - [7. Level Of Detail Candidates](#7-level-of-detail-candidates)
# - [8. Noise Floor & Sweep](#8-noise-floor--sweep)
# - [9. Contract V1 Freeze](#9-contract-v1-freeze)
# - [10. Acceptance & Close-Out](#10-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Parameters
#
# ### 1.1 Imports, Allocation & Baseline

# %%
# imports
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from dtlib import (
    acceptance,
    allocation,
    cache,
    config,
    container,
    figures,
    imagecompare,
    kitcontract,
    materials,
    mlflow_run,
    montage,
    perf,
    renders,
    renderstage,
    report,
    run,
    scene,
    spectral,
    telemetry,
)
from programs import contract_rules, lod_decimate, physics_overlay, scene_compose, segment_extract

NOTEBOOK_STARTED = time.perf_counter()
WEEK = "week_03"
TEAM_ROOT = Path("/data/groups/digital_twin")
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()
PLAN = run.assert_plan_baseline(TEAM_ROOT / "plans" / "plan_revision.json")
SEEDED = run.seed_everything()

report.defined(
    "ENV",
    week=WEEK,
    python=platform.python_version(),
    usd=".".join(str(part) for part in Usd.GetVersion()),
    plan_revision=PLAN["revision"],
    plan_sha256=PLAN["sha256"][:16],
    seed=run.PROJECT_SEED,
    seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()),
    allocation=GRANTED.source,
    budget_mib=GRANTED.budget_mib,
    executable=sys.executable,
)

# %% [markdown]
# ### 1.2 Parameters
#
# Every tunable this week uses, resolved here and frozen. The level-of-detail grids, the sun's angular diameter, the collider approximation per class, the fidelity limit per class, the exposure the renders are taken at and the noise-floor repeat count are all parameters, so a reviewer changes any of them by setting a variable, and every knob that maps to a ratified floor is checked against it here.

# %%
# resolve every parameter, then freeze the registry
K = config.Registry(WEEK, TEAM_ROOT / "config" / f"{WEEK}.yaml")
RUNS_ROOT = K("RUNS_ROOT", TEAM_ROOT / "runs", config.as_path)
MLFLOW_TASK_ID = K("MLFLOW_TASK_ID", "G1-02")
DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", TEAM_ROOT / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", TEAM_ROOT / "interface_test", config.as_path), note="test mode reads and publishes its own tree so a pre-check can never overwrite the live interface")
MODEL_A_STAGE = K("MODEL_A_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
OPTICAL_CONSTANTS_DIR = K("OPTICAL_CONSTANTS_DIR", DATA_ROOT / "env_lighting/optical_constants", config.as_path)
SOLAR_SPECTRUM_CSV = K("SOLAR_SPECTRUM_CSV", DATA_ROOT / "env_lighting/solar/tsis1_hsrs.csv", config.as_path)
STARMAP_DIR = K("STARMAP_DIR", DATA_ROOT / "env_lighting/starmaps", config.as_path)
SUBTREE_SPEC = K("SUBTREE_SPEC", TEAM_ROOT / "config" / "subtree_spec.yaml", config.as_path)

SEGMENT_FLAT_TO_FLAT_M = K("SEGMENT_FLAT_TO_FLAT_M", 1.32, float, units="m")
SEGMENT_SPAN_TOLERANCE = K("SEGMENT_SPAN_TOLERANCE", 0.05, float, units="fraction")
SEGMENT_MAX_THINNESS = K("SEGMENT_MAX_THINNESS", 0.35, float, units="ratio")
PRIMARY_MIRROR_SEGMENTS = K("PRIMARY_MIRROR_SEGMENTS", 18, int, units="prims")

LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction")

LOD_TARGET_RATIOS = K("LOD_TARGET_RATIOS", "0.1,0.25,0.5", config.as_float_list, test=K("LOD_TARGET_RATIOS_TEST", "0.1,0.5", config.as_float_list), units="fraction")
LOD_MIN_FACES = K("LOD_MIN_FACES", 8, int, units="faces")
LOD_PROTECT_PATTERNS = K("LOD_PROTECT_PATTERNS", "/World/PrimaryMirror,/World/Sunshield,/World/SecondarySupport")
LOD_REQUIRE_PROTECTED = K("LOD_REQUIRE_PROTECTED", "/World/PrimaryMirror")
LOD_RENDER_WIDTH = K("LOD_RENDER_WIDTH", 1024, int, units="px")
LOD_RENDER_HEIGHT = K("LOD_RENDER_HEIGHT", 1024, int, units="px")
LOD_RENDER_TOTAL_SPP = K("LOD_RENDER_TOTAL_SPP", 64, int, units="samples")
NOISE_FLOOR_REPEATS = K("NOISE_FLOOR_REPEATS", 3, int, test=K("NOISE_FLOOR_REPEATS_TEST", 2, int), units="renders")
LOD_DENOISER_OFF_REPEATS = K("LOD_DENOISER_OFF_REPEATS", 2, int, test=K("LOD_DENOISER_OFF_REPEATS_TEST", 2, int), units="renders")
CAMERA_RIG_VIEWS = K("CAMERA_RIG_VIEWS", INTERFACE_DIR / "camera_rig_v1.json", config.as_path)
LOD_SWEEP_VIEW_NAMES = K("LOD_SWEEP_VIEW_NAMES", "mirror_face_on,mirror_oblique,mirror_closeup,secondary_instrument_side", config.as_str_list, test=K("LOD_SWEEP_VIEW_NAMES_TEST", "mirror_face_on", config.as_str_list))
LOD_SWEEP_SPP_LADDER = K("LOD_SWEEP_SPP_LADDER", "64,256,1024", config.as_int_list, test=K("LOD_SWEEP_SPP_LADDER_TEST", "64", config.as_int_list))
LOD_FLOOR_ANCHOR_FACTOR = K("LOD_FLOOR_ANCHOR_FACTOR", 4, int, units="ratio")
LOD_DETECT_RATIO = K("LOD_DETECT_RATIO", 3.0, float, units="ratio")
LOD_FIDELITY_THRESHOLD = K("LOD_FIDELITY_THRESHOLD", 0.02, float, units="fraction")
LOD_DELTA_REGION = K("LOD_DELTA_REGION", "subject", valid="subject|frame")
LOD_SWEEP_TIMEOUT_S = K("LOD_SWEEP_TIMEOUT_S", 7200.0, float, units="s")
LOD_REQUIRED_MIB = K("LOD_REQUIRED_MIB", 11602, int, units="MiB")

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

SUN_ANGULAR_DIAMETER_DEG = K("SUN_ANGULAR_DIAMETER_DEG", 0.53, float, units="deg")
ENVIRONMENT_BAND_NM = (K("ENVIRONMENT_BAND_NM_LOW", 400.0, float, units="nm"), K("ENVIRONMENT_BAND_NM_HIGH", 700.0, float, units="nm"))
STARMAP_SELECTION = K("STARMAP_SELECTION", "starmap_2020_16k")
DOME_INTENSITY_SCALE = K("DOME_INTENSITY_SCALE", 1.0, float, units="multiplier")
CAL_TARGET_REFLECTANCE = K("CAL_TARGET_REFLECTANCE", 0.18, float, units="fraction")
CAL_TARGET_SIZE_M = K("CAL_TARGET_SIZE_M", 1.0, float, units="m")
CAL_CAMERA_DISTANCE_M = K("CAL_CAMERA_DISTANCE_M", 3.0, float, units="m")
CAL_TOLERANCE = K("CAL_TOLERANCE", 0.10, float, units="fraction")
CAL_RENDER_WIDTH = K("CAL_RENDER_WIDTH", 512, int, units="px")
CAL_RENDER_HEIGHT = K("CAL_RENDER_HEIGHT", 512, int, units="px")
CAL_RENDER_SPP = K("CAL_RENDER_SPP", 256, int, test=K("CAL_RENDER_SPP_TEST", 64, int), units="samples")
CAL_REQUIRED_MIB = K("CAL_REQUIRED_MIB", 11602, int, units="MiB")
CAL_TIMEOUT_S = K("CAL_TIMEOUT_S", 3600.0, float, units="s")
CAL_TONEMAP_OP = K("CAL_TONEMAP_OP", 0, int)
CAL_EXPOSURE_TIME_S = K("CAL_EXPOSURE_TIME_S", 0.02, float, units="s")
CAL_EXPOSURE_CONSTANT = K("CAL_EXPOSURE_CONSTANT", 31.831, float)

GOLD_TABLE = K("GOLD_TABLE", "Au_Johnson")
KAPTON_ALUMINIUM_TABLE = K("KAPTON_ALUMINIUM_TABLE", "Al_McPeak")
MATERIAL_REFERENCE_WAVELENGTH_NM = K("MATERIAL_REFERENCE_WAVELENGTH_NM", 550.0, float, units="nm")
TEAM_DATA_DIR = K("TEAM_DATA_DIR", TEAM_ROOT / "data", config.as_path)
CIE_CMF_URL = K("CIE_CMF_URL", "https://files.cie.co.at/CIE_xyz_1931_2deg.csv")
CIE_ILLUMINANT_URL = K("CIE_ILLUMINANT_URL", "https://files.cie.co.at/CIE_std_illum_D65.csv")
GOLD_ROUGHNESS = K("GOLD_ROUGHNESS", 0.08, float, units="dimensionless")
KAPTON_ROUGHNESS = K("KAPTON_ROUGHNESS", 0.25, float, units="dimensionless")
KAPTON_NORMAL_MAP = K("KAPTON_NORMAL_MAP", "textures_model_a/09_jwst_a_shield_wrinkled_v4_2k.png")
KAPTON_NORMAL_STRENGTH = K("KAPTON_NORMAL_STRENGTH", 1.0, float, units="multiplier")

PHYSICS_MASS_BUDGET = K("PHYSICS_MASS_BUDGET", TEAM_ROOT / "config" / "mass_budget.yaml", config.as_path)
PHYSICS_DEVICE = K("PHYSICS_DEVICE", "cpu", valid="cpu|gpu")
PHYSICS_DEFAULT_APPROXIMATION = K("PHYSICS_DEFAULT_APPROXIMATION", "convexHull")
PHYSICS_CLASS_APPROXIMATIONS = K("PHYSICS_CLASS_APPROXIMATIONS", "primary_mirror_segment=convexHull,sunshield_membrane=meshSimplification", config.as_str_list)
PHYSICS_CLASS_FIDELITY_LIMITS = K("PHYSICS_CLASS_FIDELITY_LIMITS", "primary_mirror_segment=0.05,sunshield_membrane=0.02", config.as_str_list)
PHYSICS_LEVELS = K("PHYSICS_LEVELS", "convexHull,boundingCube,boundingSphere")
PHYSICS_DEFAULT_FIDELITY_LIMIT = K("PHYSICS_DEFAULT_FIDELITY_LIMIT", 0.1, float, units="fraction")
PHYSICS_FIDELITY_FLOOR_M = K("PHYSICS_FIDELITY_FLOOR_M", 0.25, float, units="m")
PHYSICS_MIN_LEVELS = K("PHYSICS_MIN_LEVELS", 2, int, units="levels")
PHYSICS_COLLIDER_COVERAGE_FLOOR = K("PHYSICS_COLLIDER_COVERAGE_FLOOR", 1.0, float, units="fraction")

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_DEFAULT_PRIM = K("CONTRACT_DEFAULT_PRIM", "World")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
CONTRACT_MAX_UNRESOLVED = K("CONTRACT_MAX_UNRESOLVED", 0, int, units="references")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this week maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", week=WEEK, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 1.3 Run Directory, Cache & Telemetry

# %%
# open the run tree, the cache, apply the theme, and start sampling compute
RUN = run.Run.open(WEEK, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "lod", "interface", "docs", "renders"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = PLAN["sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
ACCEPT = acceptance.Sheet(WEEK)
TRACKER = mlflow_run.Tracker.open(MLFLOW_TASK_ID, tags={"week": WEEK, "run_id": RUN.run_id, "run_mode": K.run_mode})
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
EXCLUDE_SOURCE_PATHS = yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8")).get("exclude_source_paths", [])
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in EXCLUDE_SOURCE_PATHS]
for required in (INTERFACE_DIR / "scene_contract_v1_candidate.yaml", INTERFACE_DIR / "semantics_and_zones.usda", INTERFACE_DIR / "material_library_model_a.usda", CAMERA_RIG_VIEWS):
    if not required.exists():
        raise FileNotFoundError(f"week 3 needs {required.name} published at {INTERFACE_DIR}; run weeks 1 and 2 first")
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, lod=RUN.dir("lod"), usd=RUN.dir("usd"), cache=CACHE_ROOT, cache_enabled=CACHE_ENABLED, excluded_source_paths=len(EXCLUDE_SOURCE_PATHS), mlflow=TRACKER.reason)

# %% [markdown]
# ## 2. Segment Extraction
#
# ### 2.1 Selecting The Segments Geometrically
#
# The export carries Blender-mangled names with no segment identity, so the selection is a measurement. A segment is a thin planar plate whose point-to-point span matches the published flat-to-flat dimension for a hexagon, and among those plates the modal face count separates the real segments from other plate-shaped parts. Every threshold is a parameter, which is what makes the same rule work on another telescope. Each extracted prim carries its class three ways from one value: the contract attribute, the renderer-readable semantics schema, and the token the Benchmark generator reads.

# %%
# select the segments by geometric signature and author them as named, posable, labelled prims
TEL.set_phase("segment_extraction")
stage = report.start("SEGMENTS", stage=MODEL_A_STAGE.name, flat_to_flat_m=SEGMENT_FLAT_TO_FLAT_M, tolerance=SEGMENT_SPAN_TOLERANCE, expected=PRIMARY_MIRROR_SEGMENTS, excluded=len(EXCLUDE_SOURCE_PATHS))
SEGMENT_OVERLAY = RUN.dir("usd") / "primary_mirror_segments.usda"
SEGMENT_REPORT = RUN.dir("reports") / "segment_extraction.json"
segment_code = segment_extract.main([
    "--stage", str(MODEL_A_STAGE),
    "--out", str(SEGMENT_OVERLAY),
    "--report", str(SEGMENT_REPORT),
    "--flat-to-flat-m", str(SEGMENT_FLAT_TO_FLAT_M),
    "--span-tolerance", str(SEGMENT_SPAN_TOLERANCE),
    "--max-thinness", str(SEGMENT_MAX_THINNESS),
    "--expected", str(PRIMARY_MIRROR_SEGMENTS),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--label-instance", LABEL_INSTANCE,
    "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
])
SEGMENTS = json.loads(SEGMENT_REPORT.read_text(encoding="utf-8"))
RUN.register(SEGMENT_OVERLAY, role="usd")
RUN.register(SEGMENT_REPORT, role="report")

SEGMENT_TABLE = pd.DataFrame(SEGMENTS["segments"])
display(SEGMENT_TABLE[["prim", "source_name", "point_to_point_m", "faces"]])
SEGMENTS_AT_BAR = SEGMENTS["selected"] == PRIMARY_MIRROR_SEGMENTS
stage.done(
    "MEASURED" if SEGMENTS_AT_BAR else "FAILED",
    selected=SEGMENTS["selected"],
    expected=PRIMARY_MIRROR_SEGMENTS,
    plates_matching_span=SEGMENTS["plates_matching_span"],
    modal_faces=SEGMENTS["modal_faces"],
    exit_code=segment_code,
    overlay=SEGMENT_OVERLAY.name,
)

# %% [markdown]
# ### 2.2 The Segment Layout
#
# The selected centroids should reproduce the two-ring hexagonal layout of the real primary. Plotting them is how a reader can tell a correct selection from eighteen plates that happened to match a size.

# %%
# plot the selected segment layout and the span distribution the selection used
stage = report.start("SEGMENTS FIGURE", segments=len(SEGMENT_TABLE))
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
figures.publish(
    fig,
    RUN.dir("figures") / "segment_extraction.png",
    subject="the extracted segment layout, the span distribution the selection used, and the topology that separated segments from other plates",
    sidecar={"run_id": RUN.run_id, "selected": SEGMENTS["selected"], "expected": PRIMARY_MIRROR_SEGMENTS, "target_span_m": target, "face_histogram": SEGMENTS["face_histogram"], "radii_m": radii.tolist()},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", segments=len(SEGMENT_TABLE), inner_ring=int((radii <= np.median(radii)).sum()), outer_ring=int((radii > np.median(radii)).sum()), span_spread_m=float(SEGMENT_TABLE["point_to_point_m"].std()))

# %% [markdown]
# ## 3. Environment Layer
#
# ### 3.1 CIE Colour Data
#
# Turning a measured spectrum into a renderable quantity needs the CIE 1931 2-degree colour matching functions and a reference illuminant, so fetch both published tables from the CIE file service into the team data cache with a manifest before any light or material is authored. The ybar column of the matching functions is the photopic luminous efficiency function, which is what converts the measured solar irradiance into the photometric illuminance the renderer's lights are authored in below.

# %%
# fetch the CIE colour matching functions and the D65 illuminant into the team cache and audit them
TEL.set_phase("cie_data")
stage = report.start("CIE DATA", cmf=Path(CIE_CMF_URL).name, illuminant=Path(CIE_ILLUMINANT_URL).name, cache=TEAM_DATA_DIR / "cie")
CIE_DIR = TEAM_DATA_DIR / "cie"
CIE_MANIFEST = CIE_DIR / "manifest.json"
CMF_ENTRY = spectral.fetch(CIE_CMF_URL, CIE_DIR / Path(CIE_CMF_URL).name, CIE_MANIFEST)
ILLUMINANT_ENTRY = spectral.fetch(CIE_ILLUMINANT_URL, CIE_DIR / Path(CIE_ILLUMINANT_URL).name, CIE_MANIFEST)
CMF = spectral.load_cmf(CIE_DIR / Path(CIE_CMF_URL).name)
ILLUMINANT = spectral.load_illuminant(CIE_DIR / Path(CIE_ILLUMINANT_URL).name)
# Audit the raw tables: strictly increasing wavelengths and no duplicates, or the integration grid is invalid.
for label, frame in (("cmf", CMF), ("illuminant", ILLUMINANT)):
    duplicates = int(frame["wavelength_nm"].duplicated().sum())
    if duplicates or not frame["wavelength_nm"].is_monotonic_increasing:
        raise ValueError(f"{label} table has {duplicates} duplicate wavelengths or a non-monotonic grid")
    stage.step(table=label, rows=len(frame), low_nm=float(frame["wavelength_nm"].min()), high_nm=float(frame["wavelength_nm"].max()), duplicates=duplicates)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for column, colour in (("xbar", "#e06c75"), ("ybar", figures.ACCENT), ("zbar", "#61afef")):
    axes[0].plot(CMF["wavelength_nm"], CMF[column], color=colour, label=column)
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("tristimulus weight")
axes[0].set_title("CIE 1931 2-degree colour matching functions")
axes[0].legend(fontsize=8)
axes[1].plot(ILLUMINANT["wavelength_nm"], ILLUMINANT["power"], color="#e5c07b")
axes[1].axvspan(*ENVIRONMENT_BAND_NM, alpha=0.15, color=figures.ACCENT)
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel("relative spectral power")
axes[1].set_title(f"{Path(CIE_ILLUMINANT_URL).stem} illuminant with the render band marked")
fig.suptitle("Reference colour data fetched for spectral integration")
figures.publish(
    fig,
    RUN.dir("figures") / "cie_reference_data.png",
    subject="the CIE colour matching functions and the reference illuminant used to integrate measured spectra to photometric and colour values",
    sidecar={"run_id": RUN.run_id, "cmf": CMF_ENTRY, "illuminant": ILLUMINANT_ENTRY, "cmf_rows": len(CMF), "illuminant_rows": len(ILLUMINANT)},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", cmf_rows=len(CMF), illuminant_rows=len(ILLUMINANT), cmf_sha=CMF_ENTRY["sha256"][:16], illuminant_sha=ILLUMINANT_ENTRY["sha256"][:16])

# %% [markdown]
# ### 3.2 Sun Illuminance From The Measured Spectrum
#
# The sun's intensity is derived from the TSIS-1 spectrum over the render band rather than chosen to look right. A normalised UsdLux distant light reads its intensity as the illuminance in lux it delivers to a facing surface, so the spectrum is integrated against the photopic luminous efficiency function to lux and against all three matching functions to the light's linear colour, replacing a blackbody colour temperature with the measured spectrum itself. The angular diameter sets how soft the shadows are, which on a segmented mirror is the difference between eighteen crisp shadow lines and a smear.

# %%
# integrate the measured spectrum to the photometric illuminance and colour the light is authored with
TEL.set_phase("environment_layer")
stage = report.start("SUN", spectrum=SOLAR_SPECTRUM_CSV.name, band_nm=f"{ENVIRONMENT_BAND_NM[0]:.0f}-{ENVIRONMENT_BAND_NM[1]:.0f}", angular_deg=SUN_ANGULAR_DIAMETER_DEG)
SPECTRUM = pd.read_csv(SOLAR_SPECTRUM_CSV)
SPECTRUM.columns = ["wavelength_nm", "irradiance_w_m2_nm", "uncertainty_w_m2_nm"]
in_band = SPECTRUM[(SPECTRUM["wavelength_nm"] >= ENVIRONMENT_BAND_NM[0]) & (SPECTRUM["wavelength_nm"] <= ENVIRONMENT_BAND_NM[1])]
BAND_IRRADIANCE_W_M2 = float(np.trapezoid(in_band["irradiance_w_m2_nm"], in_band["wavelength_nm"]))
TOTAL_IRRADIANCE_W_M2 = float(np.trapezoid(SPECTRUM["irradiance_w_m2_nm"], SPECTRUM["wavelength_nm"]))
BAND_FRACTION = BAND_IRRADIANCE_W_M2 / TOTAL_IRRADIANCE_W_M2

# Photometric conversion: ybar weights the spectrum to lux, all three bars give the colour the light carries at luma one.
SUN_PHOTOMETRY = spectral.irradiance_to_illuminance(SPECTRUM, CMF, band_nm=ENVIRONMENT_BAND_NM)
SUN_ILLUMINANCE_LUX = SUN_PHOTOMETRY["illuminance_lux"]
SUN_RGB_LUMA1 = SUN_PHOTOMETRY["rgb_linear_luma1"]

# The radiometric diagnostic kept beside the photometric value: the radiance a cone of the sun's angular size implies.
half_angle_rad = np.radians(SUN_ANGULAR_DIAMETER_DEG / 2)
SUN_SOLID_ANGLE_SR = float(2 * np.pi * (1 - np.cos(half_angle_rad)))
SUN_RADIANCE_W_M2_SR = BAND_IRRADIANCE_W_M2 / SUN_SOLID_ANGLE_SR

display(pd.DataFrame([{
    "band_irradiance_w_m2": BAND_IRRADIANCE_W_M2,
    "total_irradiance_w_m2": TOTAL_IRRADIANCE_W_M2,
    "band_fraction_of_total": BAND_FRACTION,
    "illuminance_lux": SUN_ILLUMINANCE_LUX,
    "rgb_linear_luma1": ", ".join(f"{v:.4f}" for v in SUN_RGB_LUMA1),
    "chromaticity_xy": ", ".join(f"{v:.4f}" for v in SUN_PHOTOMETRY["chromaticity_xy"]),
    "angular_diameter_deg": SUN_ANGULAR_DIAMETER_DEG,
    "solid_angle_sr": SUN_SOLID_ANGLE_SR,
    "derived_radiance_w_m2_sr": SUN_RADIANCE_W_M2_SR,
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", band_irradiance_w_m2=BAND_IRRADIANCE_W_M2, band_fraction=BAND_FRACTION, illuminance_lux=SUN_ILLUMINANCE_LUX, solid_angle_sr=SUN_SOLID_ANGLE_SR, radiance_w_m2_sr=SUN_RADIANCE_W_M2_SR)

# %% [markdown]
# ### 3.3 Authoring The Environment
#
# One layer carrying the star-map dome as a camera-visible background and a normalised distant light whose intensity is the derived illuminance in lux. The star map has no established absolute radiometric scale, so the dome's diffuse and specular contributions are zeroed: it stays in every frame as the background but illuminates nothing, which is what lets the calibration target below measure the sun alone. Every value written onto the lights also carries the quantity it came from, so a later reader can trace the number without re-deriving it.

# %%
# author the background dome and the photometric sun with their derived values and provenance attached
stage = report.start("ENVIRONMENT", starmap=STARMAP_SELECTION, dome_scale=DOME_INTENSITY_SCALE, sun_lux=f"{SUN_ILLUMINANCE_LUX:,.0f}")
starmap_path = STARMAP_DIR / f"{STARMAP_SELECTION}.exr"
if not starmap_path.exists():
    raise FileNotFoundError(f"selected star map absent: {starmap_path}")

ENVIRONMENT_LAYER = RUN.dir("usd") / "environment_epoch.usda"
env_stage = Usd.Stage.CreateNew(str(ENVIRONMENT_LAYER))
UsdGeom.SetStageUpAxis(env_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(env_stage, CONTRACT_METERS_PER_UNIT)
env_world = UsdGeom.Xform.Define(env_stage, "/World")
env_stage.SetDefaultPrim(env_world.GetPrim())
UsdGeom.Xform.Define(env_stage, "/World/Environment")

dome = UsdLux.DomeLight.Define(env_stage, "/World/Environment/StarDome")
dome.CreateTextureFileAttr().Set(Sdf.AssetPath(str(starmap_path)))
dome.CreateIntensityAttr().Set(float(DOME_INTENSITY_SCALE))
dome.CreateDiffuseAttr().Set(0.0)
dome.CreateSpecularAttr().Set(0.0)
dome.GetPrim().CreateAttribute("environment:starmapSource", Sdf.ValueTypeNames.String).Set(str(starmap_path))
dome.GetPrim().CreateAttribute("environment:domeRole", Sdf.ValueTypeNames.String).Set("background_only")
dome.GetPrim().CreateAttribute("environment:domeRationale", Sdf.ValueTypeNames.String).Set("the star map has no established absolute radiometric scale, so it stays camera-visible but contributes no illumination")

sun = UsdLux.DistantLight.Define(env_stage, "/World/Environment/Sun")
sun.CreateAngleAttr().Set(float(SUN_ANGULAR_DIAMETER_DEG))
sun.CreateIntensityAttr().Set(float(SUN_ILLUMINANCE_LUX))
sun.CreateNormalizeAttr().Set(True)
sun.CreateColorAttr().Set(Gf.Vec3f(*[float(v) for v in SUN_RGB_LUMA1]))
sun.CreateEnableColorTemperatureAttr().Set(False)
sun_prim = sun.GetPrim()
sun_prim.CreateAttribute("sun:bandIrradianceWattsPerSquareMetre", Sdf.ValueTypeNames.Float).Set(float(BAND_IRRADIANCE_W_M2))
sun_prim.CreateAttribute("sun:illuminanceLux", Sdf.ValueTypeNames.Float).Set(float(SUN_ILLUMINANCE_LUX))
sun_prim.CreateAttribute("sun:solidAngleSteradians", Sdf.ValueTypeNames.Float).Set(float(SUN_SOLID_ANGLE_SR))
sun_prim.CreateAttribute("sun:derivedFrom", Sdf.ValueTypeNames.String).Set(f"TSIS-1 spectrum integrated against the CIE 1931 ybar over {ENVIRONMENT_BAND_NM[0]:.0f}-{ENVIRONMENT_BAND_NM[1]:.0f} nm at {spectral.LUMINOUS_EFFICACY_LM_PER_W} lm/W")
sun_prim.CreateAttribute("sun:colourDerivation", Sdf.ValueTypeNames.String).Set("spectrum integrated against the CIE 1931 matching functions to luma-normalised linear Rec.709")
env_stage.GetRootLayer().Save()
RUN.register(ENVIRONMENT_LAYER, role="usd")

ENVIRONMENT_TABLE = pd.DataFrame([
    {"light": "StarDome", "type": "DomeLight", "intensity": DOME_INTENSITY_SCALE, "role": "background only, no illumination", "source": starmap_path.name},
    {"light": "Sun", "type": "DistantLight", "intensity": SUN_ILLUMINANCE_LUX, "role": "sole illuminant, normalised lux", "source": f"angle {SUN_ANGULAR_DIAMETER_DEG} deg, TSIS-1 spectrum colour"},
])
display(ENVIRONMENT_TABLE)
stage.done("AUTHORED", lights=2, layer=ENVIRONMENT_LAYER.name, sun_illuminance_lux=SUN_ILLUMINANCE_LUX, dome_texture=starmap_path.name, kib=ENVIRONMENT_LAYER.stat().st_size / 1024)

# %% [markdown]
# ### 3.4 Lighting Evidence
#
# The lighting claim itself is tested by the calibration gate below and rendered by the sweep in section 8. What can be shown host-side is the basis: how much of the sun's power the render band carries, the radiance the angular size implies, and how the angular diameter maps to shadow softness.

# %%
# plot the radiometric basis of the authored lighting
stage = report.start("ENVIRONMENT FIGURE", band_nm=f"{ENVIRONMENT_BAND_NM[0]:.0f}-{ENVIRONMENT_BAND_NM[1]:.0f}")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

bins = np.linspace(SPECTRUM["wavelength_nm"].min(), 2500, 1200)
binned = SPECTRUM.groupby(np.digitize(SPECTRUM["wavelength_nm"], bins))["irradiance_w_m2_nm"].mean()
centres = bins[np.clip(binned.index.values - 1, 0, len(bins) - 1)]
axes[0].plot(centres, binned.values, linewidth=0.8)
axes[0].axvspan(*ENVIRONMENT_BAND_NM, alpha=0.18, color=figures.ACCENT, label=f"render band, {BAND_FRACTION:.1%} of total")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("irradiance (W/m^2/nm)")
axes[0].set_title("Spectrum behind the sun intensity")
axes[0].legend(fontsize=8)

angles = np.linspace(0.05, 2.0, 200)
solid = 2 * np.pi * (1 - np.cos(np.radians(angles / 2)))
axes[1].plot(angles, BAND_IRRADIANCE_W_M2 / solid, linewidth=1.2)
axes[1].axvline(SUN_ANGULAR_DIAMETER_DEG, linestyle="--", color=figures.ACCENT, label=f"sun {SUN_ANGULAR_DIAMETER_DEG} deg")
axes[1].set_yscale("log")
axes[1].set_xlabel("angular diameter (deg)")
axes[1].set_ylabel("radiance (W/m^2/sr, log)")
axes[1].set_title("Radiance depends on the angular size")
axes[1].legend(fontsize=8)

penumbra = np.tan(np.radians(angles / 2)) * 2 * np.array([1.0, 5.0, 20.0])[:, None]
for distance, curve in zip((1.0, 5.0, 20.0), penumbra, strict=True):
    axes[2].plot(angles, curve, label=f"{distance:.0f} m from the occluder")
axes[2].axvline(SUN_ANGULAR_DIAMETER_DEG, linestyle="--", color=figures.ACCENT)
axes[2].set_xlabel("angular diameter (deg)")
axes[2].set_ylabel("penumbra width (m)")
axes[2].set_title("Shadow softness the angle implies")
axes[2].legend(fontsize=7)

fig.suptitle(f"Basis of the environment layer, sun illuminance {SUN_ILLUMINANCE_LUX:,.0f} lux")
figures.publish(
    fig,
    RUN.dir("figures") / "environment_radiometry.png",
    subject="the measured spectrum behind the sun illuminance, the radiance the angular size implies, and the shadow softness that follows",
    sidecar={"run_id": RUN.run_id, "band_irradiance_w_m2": BAND_IRRADIANCE_W_M2, "band_fraction": BAND_FRACTION, "illuminance_lux": SUN_ILLUMINANCE_LUX, "rgb_linear_luma1": list(SUN_RGB_LUMA1), "solid_angle_sr": SUN_SOLID_ANGLE_SR, "radiance_w_m2_sr": SUN_RADIANCE_W_M2_SR, "angular_diameter_deg": SUN_ANGULAR_DIAMETER_DEG},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", band_fraction=BAND_FRACTION, illuminance_lux=SUN_ILLUMINANCE_LUX, penumbra_at_5m=float(np.tan(np.radians(SUN_ANGULAR_DIAMETER_DEG / 2)) * 2 * 5))

# %% [markdown]
# ### 3.5 Lambertian Calibration Gate
#
# The authored illuminance is a claim about what the renderer will do with it, so a gate measures it before any exposure work builds on the light. A one-metre Lambertian plate of known reflectance faces the sun in an otherwise empty copy of the environment; under an illuminance E its luminance is exactly reflectance times E over pi, and the dome contributes nothing by construction. Two chain measurements and a dedicated in-container probe established that the HdrColor buffer is post-exposure under every tonemap operator, including Clamp: the probe swept exposure time, ISO, f-number, responsivity, light intensity, normalize, and sun angle one factor at a time and found the buffer scales exactly linearly with each, matching the camera equation buffer = luminance times time times ISO times responsivity over f-number squared times a fixed constant, with the delta-sun case landing on 100 over pi within a seventh of a percent. The gate therefore renders in fixed exposure mode with the Clamp operator, divides the buffer by the exposure factor built from its own declared settings and the measured constant, and compares the recovered scene-referred luminance against the analytic expectation inside a configured tolerance. The constant is a knob with the probe report as its provenance, so a renderer update that shifts the response fails the gate instead of silently rescaling the scene. The exposure sweep in section 8 runs only after this gate passes, because an exposure calibrated against an uncalibrated light is a number about nothing.

# %%
# author the calibration layer: the environment plus a Lambertian plate of known reflectance facing the sun
stage = report.start("CALIBRATION TARGET", reflectance=CAL_TARGET_REFLECTANCE, size_m=CAL_TARGET_SIZE_M, camera_m=CAL_CAMERA_DISTANCE_M)
EXPECTED_LUMINANCE_NITS = float(CAL_TARGET_REFLECTANCE * SUN_ILLUMINANCE_LUX / np.pi)
CALIBRATION_LAYER = RUN.dir("usd") / "calibration_target.usda"
cal_usd = Usd.Stage.CreateNew(str(CALIBRATION_LAYER))
UsdGeom.SetStageUpAxis(cal_usd, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(cal_usd, CONTRACT_METERS_PER_UNIT)
cal_world = UsdGeom.Xform.Define(cal_usd, "/World")
cal_usd.SetDefaultPrim(cal_world.GetPrim())
cal_usd.GetRootLayer().subLayerPaths = [str(ENVIRONMENT_LAYER)]

# The plate: a single quad at the origin, normal along +Z into the default distant-light direction.
half_size = CAL_TARGET_SIZE_M / 2
plate = UsdGeom.Mesh.Define(cal_usd, "/World/CalibrationTarget")
plate.CreatePointsAttr([(-half_size, -half_size, 0.0), (half_size, -half_size, 0.0), (half_size, half_size, 0.0), (-half_size, half_size, 0.0)])
plate.CreateFaceVertexCountsAttr([4])
plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
plate.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
plate.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
plate.CreateExtentAttr([(-half_size, -half_size, 0.0), (half_size, half_size, 0.0)])

# A pure Lambertian response: flat grey diffuse at the configured reflectance, no specular lobe at all.
lambert = UsdShade.Material.Define(cal_usd, "/World/Looks/CalibrationLambert")
lambert_shader = UsdShade.Shader.Define(cal_usd, "/World/Looks/CalibrationLambert/Preview")
lambert_shader.CreateIdAttr("UsdPreviewSurface")
lambert_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*([float(CAL_TARGET_REFLECTANCE)] * 3)))
lambert_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
lambert_shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
lambert_shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
lambert_shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
lambert.CreateSurfaceOutput().ConnectToSource(lambert_shader.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(lambert)
plate.GetPrim().CreateAttribute("calibration:reflectance", Sdf.ValueTypeNames.Float).Set(float(CAL_TARGET_REFLECTANCE))
plate.GetPrim().CreateAttribute("calibration:expectedLuminanceNits", Sdf.ValueTypeNames.Float).Set(EXPECTED_LUMINANCE_NITS)
cal_usd.GetRootLayer().Save()
RUN.register(CALIBRATION_LAYER, role="usd")
print(f"calibration layer {CALIBRATION_LAYER.name}: plate {CAL_TARGET_SIZE_M} m at reflectance {CAL_TARGET_REFLECTANCE}, expected luminance {EXPECTED_LUMINANCE_NITS:,.1f} nit under {SUN_ILLUMINANCE_LUX:,.0f} lux")
stage.done("AUTHORED", layer=CALIBRATION_LAYER.name, expected_nits=EXPECTED_LUMINANCE_NITS, kib=CALIBRATION_LAYER.stat().st_size / 1024)

# %% [markdown]
# #### Rendering & Scoring The Plate
#
# Render the plate through the same capture path every other render this week uses, in fixed exposure mode with the Clamp tonemap operator and the ladder probe off, so the exposure factor is exactly the declared settings and nothing auto-tunes it. Read the HDR buffer back, select the plate's pixels by depth, divide the buffer by the exposure factor to recover scene-referred luminance, and gate that against the analytic expectation.

# %%
# render the calibration plate under fixed exposure, undo the measured camera response, and gate the recovered luminance against the photometric expectation
stage = report.start("CALIBRATION GATE", expected_nits=f"{EXPECTED_LUMINANCE_NITS:,.1f}", tolerance=CAL_TOLERANCE, px=f"{CAL_RENDER_WIDTH}x{CAL_RENDER_HEIGHT}", spp=CAL_RENDER_SPP, tonemap_op=int(CAL_TONEMAP_OP), exposure_constant=float(CAL_EXPOSURE_CONSTANT))
CAL_DIR = RUN.dir("renders") / "calibration"
# buffer = luminance * time * iso * responsivity / (fnumber^2 * constant), measured by the light-response probe
CAL_EXPOSURE_FACTOR = float(CAL_EXPOSURE_TIME_S) * float(EXPOSURE_FILM_ISO) * float(EXPOSURE_RESPONSIVITY) / (float(EXPOSURE_F_NUMBER) ** 2 * float(CAL_EXPOSURE_CONSTANT))
print(f"exposure factor {CAL_EXPOSURE_FACTOR:.6e} from time {float(CAL_EXPOSURE_TIME_S)} s, iso {float(EXPOSURE_FILM_ISO)}, responsivity {float(EXPOSURE_RESPONSIVITY)}, f/{float(EXPOSURE_F_NUMBER)}, constant {float(CAL_EXPOSURE_CONSTANT)}")
CAL_BLOCKER = ""
try:
    allocation.require(GRANTED, CAL_REQUIRED_MIB, what="the Lambertian calibration render")
except allocation.AllocationError as exc:
    CAL_BLOCKER = str(exc)
CAL_VERDICT, CAL_MEASURED_NITS, CAL_RATIO, CAL_SPREAD_NITS, CAL_TARGET_PIXELS, CAL_BUFFER_MEAN = "BLOCKED", None, None, None, 0, None
if not CAL_BLOCKER:
    cal_views = [{"name": "calibration_target", "position": [0.0, 0.0, float(CAL_CAMERA_DISTANCE_M)], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]}]
    # Clamp overrides the week's Linear operator for this one capture; the probe is off because Clamp skips the exposure the probe varies.
    cal_knobs = {**K.values(), "EXPOSURE_TONEMAP_OP": int(CAL_TONEMAP_OP)}
    cal_result = renderstage.capture(
        name="calibration",
        stage_path=CALIBRATION_LAYER,
        views=cal_views,
        out_dir=CAL_DIR,
        log_path=RUN.dir("logs") / "calibration_capture.log",
        width=CAL_RENDER_WIDTH,
        height=CAL_RENDER_HEIGHT,
        total_spp=CAL_RENDER_SPP,
        knobs=cal_knobs,
        exposure_mode="fixed",
        exposure_time_s=float(CAL_EXPOSURE_TIME_S),
        annotators="rgb,distance_to_camera,HdrColor",
        require_semantic_classes=0,
        max_unlabelled_fraction=1.0,
        timeout_s=CAL_TIMEOUT_S,
        cache=CACHE,
        extra_flags=["--no-exposure-probe"],
    )
    if not cal_result.ok:
        raise RuntimeError(f"calibration capture failed: {cal_result.reason}")
    hdr = np.load(CAL_DIR / "calibration_target__HdrColor.npy").astype(np.float64)
    plate_depth = np.load(CAL_DIR / "calibration_target__distance_to_camera.npy")
    on_plate = np.isfinite(plate_depth) & (plate_depth < CAL_CAMERA_DISTANCE_M * EXPOSURE_DEPTH_BACKGROUND_FACTOR)
    CAL_TARGET_PIXELS = int(on_plate.sum())
    if CAL_TARGET_PIXELS == 0:
        raise RuntimeError(f"no plate pixels below {CAL_CAMERA_DISTANCE_M * EXPOSURE_DEPTH_BACKGROUND_FACTOR:.1f} m in the depth buffer; the calibration camera missed the plate")
    cal_buffer = hdr[..., :3] @ spectral.REC709_LUMA_WEIGHTS
    CAL_BUFFER_MEAN = float(cal_buffer[on_plate].mean())
    # divide the post-exposure buffer by the exposure factor to recover scene-referred luminance in nits
    cal_luminance = cal_buffer / CAL_EXPOSURE_FACTOR
    CAL_MEASURED_NITS = float(cal_luminance[on_plate].mean())
    CAL_SPREAD_NITS = float(cal_luminance[on_plate].std())
    CAL_RATIO = CAL_MEASURED_NITS / EXPECTED_LUMINANCE_NITS
    CAL_VERDICT = "PASS" if abs(CAL_RATIO - 1.0) <= CAL_TOLERANCE else "FAIL"
    print(f"calibration buffer mean {CAL_BUFFER_MEAN:.4f} recovers {CAL_MEASURED_NITS:,.1f} nit against expected {EXPECTED_LUMINANCE_NITS:,.1f} nit, ratio {CAL_RATIO:.4f}, spread {CAL_SPREAD_NITS:,.2f} nit over {CAL_TARGET_PIXELS} plate pixels, verdict {CAL_VERDICT}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].imshow(plt.imread(CAL_DIR / "calibration_target__rgb.png"))
    axes[0].set_title("Rendered plate (clamped LDR)")
    axes[0].axis("off")
    shown = axes[1].imshow(cal_luminance, cmap="magma")
    fig.colorbar(shown, ax=axes[1], label="luminance (nit)")
    axes[1].set_title(f"Recovered luminance, plate mean {CAL_MEASURED_NITS:,.0f} nit")
    axes[1].axis("off")
    fig.suptitle(f"Lambertian calibration: measured/expected = {CAL_RATIO:.4f}, tolerance {CAL_TOLERANCE:.0%}, {CAL_VERDICT}")
    figures.publish(
        fig,
        RUN.dir("figures") / "lighting_calibration.png",
        subject="the rendered Lambertian plate and the scene-referred luminance recovered through the measured camera response against the analytic expectation from the authored illuminance",
        sidecar={"run_id": RUN.run_id, "expected_nits": EXPECTED_LUMINANCE_NITS, "measured_nits": CAL_MEASURED_NITS, "buffer_mean": CAL_BUFFER_MEAN, "exposure_factor": CAL_EXPOSURE_FACTOR, "exposure_constant": float(CAL_EXPOSURE_CONSTANT), "ratio": CAL_RATIO, "spread_nits": CAL_SPREAD_NITS, "target_pixels": CAL_TARGET_PIXELS, "tolerance": CAL_TOLERANCE, "verdict": CAL_VERDICT},
        dpi=FIGURE_DPI,
    )
else:
    print(f"calibration BLOCKED: {CAL_BLOCKER}")
CAL_REPORT_PATH = RUN.write_json(RUN.dir("reports") / "lighting_calibration_v1.json", {
    "verdict": CAL_VERDICT,
    "expected_luminance_nits": EXPECTED_LUMINANCE_NITS,
    "measured_luminance_nits": CAL_MEASURED_NITS,
    "buffer_mean": CAL_BUFFER_MEAN,
    "exposure_factor": CAL_EXPOSURE_FACTOR,
    "exposure_constant": float(CAL_EXPOSURE_CONSTANT),
    "exposure_time_s": float(CAL_EXPOSURE_TIME_S),
    "film_iso": float(EXPOSURE_FILM_ISO),
    "f_number": float(EXPOSURE_F_NUMBER),
    "responsivity": float(EXPOSURE_RESPONSIVITY),
    "ratio": CAL_RATIO,
    "spread_nits": CAL_SPREAD_NITS,
    "target_pixels": CAL_TARGET_PIXELS,
    "tolerance": CAL_TOLERANCE,
    "reflectance": CAL_TARGET_REFLECTANCE,
    "sun_illuminance_lux": SUN_ILLUMINANCE_LUX,
    "tonemap_op": int(CAL_TONEMAP_OP),
    "exposure_mode": "fixed",
    "probe_evidence": "/data/groups/digital_twin/data/calibration/light_response_verdict.json",
    "layer": str(CALIBRATION_LAYER),
    "blocker": CAL_BLOCKER or "none",
}, role="report")
stage.done({"PASS": "VALIDATED", "FAIL": "FAILED", "BLOCKED": "BLOCKED"}[CAL_VERDICT], verdict=CAL_VERDICT, measured_nits=CAL_MEASURED_NITS, expected_nits=EXPECTED_LUMINANCE_NITS, ratio=CAL_RATIO, report=CAL_REPORT_PATH.name, blocker=CAL_BLOCKER or "none")

# %% [markdown]
# ## 4. Measured Materials
#
# ### 4.1 Gold And Aluminised Kapton From n And k
#
# The mirror is gold and the sunshield is aluminised kapton, and both have measured optical constants in the corpus. Integrate each nk-derived reflectance spectrum against the illuminant and the matching functions to a linear Rec.709 colour instead of choosing one, then author each material as an MDL surface for the RTX path tracer with a UsdPreviewSurface interchange fallback under a materialModel variant set. Surface roughness is an independent configured knob per finish, never derived from reflectance, and the sunshield reuses the wrinkle normal map the source model ships. The materials live under the scene's default prim, so a consumer who references the scene keeps them.

# %%
# integrate measured reflectance to linear RGB and author the MDL materials with preview fallbacks
TEL.set_phase("measured_materials")
stage = report.start("MATERIALS", gold=GOLD_TABLE, aluminium=KAPTON_ALUMINIUM_TABLE, reference_nm=MATERIAL_REFERENCE_WAVELENGTH_NM, root=MEASURED_ROOT, gold_roughness=GOLD_ROUGHNESS, kapton_roughness=KAPTON_ROUGHNESS)

MATERIAL_LAYER = RUN.dir("usd") / "measured_materials_v1.usda"
KAPTON_NORMAL_PATH = INTERFACE_DIR / KAPTON_NORMAL_MAP
if not KAPTON_NORMAL_PATH.exists():
    raise FileNotFoundError(f"sunshield normal map missing at {KAPTON_NORMAL_PATH}; week 1 publishes the texture set")
# The normal map is referenced layer-relative, so mirror the interface texture folder next to the run layer with a symlink.
TEXTURE_LINK = RUN.dir("usd") / Path(KAPTON_NORMAL_MAP).parent.name
if not TEXTURE_LINK.is_symlink():
    TEXTURE_LINK.symlink_to(KAPTON_NORMAL_PATH.parent)
    print(f"linked {TEXTURE_LINK} -> {KAPTON_NORMAL_PATH.parent}")
mat_stage = Usd.Stage.CreateNew(str(MATERIAL_LAYER))
UsdGeom.SetStageUpAxis(mat_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(mat_stage, CONTRACT_METERS_PER_UNIT)
mat_world = UsdGeom.Xform.Define(mat_stage, "/World")
mat_stage.SetDefaultPrim(mat_world.GetPrim())
UsdGeom.Scope.Define(mat_stage, str(Path(MEASURED_ROOT).parent))
UsdGeom.Scope.Define(mat_stage, MEASURED_ROOT)

NK_TABLES = {"gold_mirror": spectral.read_nk(OPTICAL_CONSTANTS_DIR / f"{GOLD_TABLE}.yml"), "aluminised_kapton": spectral.read_nk(OPTICAL_CONSTANTS_DIR / f"{KAPTON_ALUMINIUM_TABLE}.yml")}
# The class each material dresses, so the composition step binds the library by evidence rather than by a lookup it invents.
MATERIAL_CLASSES = {"gold_mirror": "primary_mirror_segment", "aluminised_kapton": "sunshield_membrane"}
MATERIAL_TABLES = {"gold_mirror": GOLD_TABLE, "aluminised_kapton": KAPTON_ALUMINIUM_TABLE}
MATERIAL_ROUGHNESS = {"gold_mirror": GOLD_ROUGHNESS, "aluminised_kapton": KAPTON_ROUGHNESS}
MATERIAL_COLOURS = {}
material_rows = []
for index, (material_name, table) in enumerate(NK_TABLES.items(), start=1):
    colour = spectral.reflectance_to_linear_rgb(table, CMF, ILLUMINANT)
    MATERIAL_COLOURS[material_name] = colour
    reflect = spectral.reflectance_at(table, MATERIAL_REFERENCE_WAVELENGTH_NM)
    rough = float(MATERIAL_ROUGHNESS[material_name])
    rgb = colour["rgb_linear"]
    if material_name == "aluminised_kapton":
        # OmniSurface carries the thin-walled membrane response and the wrinkle normal map the OmniPBR base model lacks.
        mdl_module, mdl_identifier = "OmniSurface.mdl", "OmniSurface"
        mdl_inputs = [
            ("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f, rgb),
            ("metalness", Sdf.ValueTypeNames.Float, 1.0),
            ("specular_reflection_roughness", Sdf.ValueTypeNames.Float, rough),
            ("thin_walled", Sdf.ValueTypeNames.Bool, True),
            ("geometry_normal_image", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(f"./{KAPTON_NORMAL_MAP}")),
            ("geometry_normal_strength", Sdf.ValueTypeNames.Float, float(KAPTON_NORMAL_STRENGTH)),
        ]
    else:
        mdl_module, mdl_identifier = "OmniPBR.mdl", "OmniPBR"
        mdl_inputs = [
            ("diffuse_color_constant", Sdf.ValueTypeNames.Color3f, rgb),
            ("metallic_constant", Sdf.ValueTypeNames.Float, 1.0),
            ("reflection_roughness_constant", Sdf.ValueTypeNames.Float, rough),
        ]
    material = materials.author_material(
        mat_stage,
        f"{MEASURED_ROOT}/{material_name}",
        mdl_module=mdl_module,
        mdl_identifier=mdl_identifier,
        mdl_inputs=mdl_inputs,
        preview_color=rgb,
        preview_roughness=rough,
        preview_metallic=1.0,
    )
    prim = material.GetPrim()
    source_table = MATERIAL_TABLES[material_name]
    prim.CreateAttribute("material:opticalConstantsTable", Sdf.ValueTypeNames.String).Set(source_table)
    prim.CreateAttribute("material:derivedReflectance", Sdf.ValueTypeNames.Float).Set(float(reflect))
    prim.CreateAttribute("material:referenceWavelengthNanometres", Sdf.ValueTypeNames.Float).Set(float(MATERIAL_REFERENCE_WAVELENGTH_NM))
    prim.CreateAttribute("material:appliesToClass", Sdf.ValueTypeNames.String).Set(MATERIAL_CLASSES[material_name])
    prim.CreateAttribute("material:cieLinearRgb", Sdf.ValueTypeNames.Color3f).Set(tuple(rgb))
    prim.CreateAttribute("material:cieIlluminant", Sdf.ValueTypeNames.String).Set(Path(CIE_ILLUMINANT_URL).stem)
    prim.CreateAttribute("material:mdlModule", Sdf.ValueTypeNames.String).Set(mdl_module)
    prim.CreateAttribute("material:configuredRoughness", Sdf.ValueTypeNames.Float).Set(rough)
    material_rows.append(
        {
            "material": material_name,
            "table": source_table,
            "samples": len(table),
            "applies_to": MATERIAL_CLASSES[material_name],
            "reflectance_at_reference": reflect,
            "rgb_linear": tuple(round(v, 4) for v in rgb),
            "mdl": mdl_identifier,
            "roughness": rough,
            "band_nm": colour["band_nm"],
            "clipped_low": colour["clipped_low"],
            "clipped_high": colour["clipped_high"],
        }
    )
    stage.step(material=index, of=len(NK_TABLES), name=material_name, mdl=mdl_identifier, rgb=tuple(round(v, 4) for v in rgb), reflectance=reflect, roughness=rough)

mat_stage.GetRootLayer().Save()
RUN.register(MATERIAL_LAYER, role="usd")
MEASURED_MATERIALS = pd.DataFrame(material_rows)
display(MEASURED_MATERIALS)
stage.done("AUTHORED", materials=len(MEASURED_MATERIALS), layer=MATERIAL_LAYER.name, gold_reflectance=float(MEASURED_MATERIALS.iloc[0]["reflectance_at_reference"]))

# %% [markdown]
# ### 4.2 Reflectance And Integrated Colour
#
# Gold's reflectance climbing through the yellow is why the primary looks gold, and it is the physical behaviour these materials have to reproduce. Plot both curves across the band with the reference wavelength marked, show the colour each spectrum integrates to, and record the single-wavelength reflectance each material carries as provenance.

# %%
# plot derived reflectance, the CIE-integrated colours and the reference reflectance
stage = report.start("MATERIALS FIGURE", materials=len(NK_TABLES))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
grid_nm = np.linspace(ENVIRONMENT_BAND_NM[0] * 0.7, ENVIRONMENT_BAND_NM[1] * 1.4, 300)
for name, table in NK_TABLES.items():
    axes[0].plot(grid_nm, spectral.reflectance_curve(table, grid_nm), label=f"{name} ({MATERIAL_TABLES[name]})")
axes[0].axvspan(*ENVIRONMENT_BAND_NM, alpha=0.15, color=figures.ACCENT)
axes[0].axvline(MATERIAL_REFERENCE_WAVELENGTH_NM, linestyle="--", color="#e5c07b", label=f"reference {MATERIAL_REFERENCE_WAVELENGTH_NM:.0f} nm")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("normal-incidence reflectance")
axes[0].set_title("Derived reflectance from measured n and k")
axes[0].legend(fontsize=7)

# IEC 61966-2-1 sRGB encoding for the display swatch only; the authored values stay linear.
def srgb_encode(linear: np.ndarray) -> np.ndarray:
    """Encode linear Rec.709 values with the sRGB transfer function for display."""
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)

swatch = np.array([[srgb_encode(np.array(MATERIAL_COLOURS[name]["rgb_linear"])) for name in NK_TABLES]])
axes[1].imshow(swatch, aspect="auto")
axes[1].set_xticks(range(len(NK_TABLES)))
axes[1].set_xticklabels([f"{name}\n{MATERIAL_COLOURS[name]['rgb_linear'][0]:.3f} {MATERIAL_COLOURS[name]['rgb_linear'][1]:.3f} {MATERIAL_COLOURS[name]['rgb_linear'][2]:.3f}" for name in NK_TABLES], fontsize=7)
axes[1].set_yticks([])
axes[1].set_title(f"Linear RGB integrated under {Path(CIE_ILLUMINANT_URL).stem}")

axes[2].bar(MEASURED_MATERIALS["material"], MEASURED_MATERIALS["reflectance_at_reference"])
axes[2].set_ylabel(f"reflectance at {MATERIAL_REFERENCE_WAVELENGTH_NM:.0f} nm")
axes[2].set_ylim(0, 1)
axes[2].set_title("Reference reflectance recorded as provenance")
fig.suptitle("Measured-optics materials for the mirror and the sunshield coating")
figures.publish(
    fig,
    RUN.dir("figures") / "measured_materials.png",
    subject="reflectance derived from measured optical constants, the CIE-integrated linear colours, and the reference reflectance for the gold mirror and the aluminised kapton",
    sidecar={"run_id": RUN.run_id, "reference_nm": MATERIAL_REFERENCE_WAVELENGTH_NM, "materials": MEASURED_MATERIALS.to_dict(orient="records"), "colours": {name: MATERIAL_COLOURS[name] for name in NK_TABLES}},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", curves=len(NK_TABLES), reference_nm=MATERIAL_REFERENCE_WAVELENGTH_NM)

# %% [markdown]
# ## 5. Working Scene Composition
#
# ### 5.1 Composing And Rebinding
#
# The working scene references the delivered geometry under one prim and sublayers everything this team authored. A rebuilt segment references its source mesh, which leaves the source copy active in the same place and strips the mesh of the material binding it carried, because that binding points outside the reference. The composition layer fixes both at the paths where they compose: every claimed source copy and every export artifact is deactivated, every rebuilt mesh binds the measured material for its class or else the textured library by the source material's name, and every label is written in the form the renderer reads. The layer is verified on the composed result before it is accepted.

# %%
# compose the working scene, author the composition layer against it, and verify the result it produces
TEL.set_phase("working_scene_composition")
stage = report.start("COMPOSE", target="/World/Target", overlays=1, library_root=LIBRARY_ROOT, min_bound=COMPOSE_MIN_BOUND_FRACTION, excluded=len(EXCLUDE_SOURCE_PATHS))
PUBLISHED_LIBRARY = INTERFACE_DIR / "material_library_model_a.usda"
SCENE_V1 = RUN.dir("usd") / "scene_v1_working.usda"
COMPOSE_LAYER = RUN.dir("usd") / "scene_compose_working.usda"
COMPOSE_REPORT = RUN.dir("reports") / "scene_compose.json"
WORKING_SUBLAYERS = [SEGMENT_OVERLAY, INTERFACE_DIR / "semantics_and_zones.usda", ENVIRONMENT_LAYER, PUBLISHED_LIBRARY, MATERIAL_LAYER]
scene.compose_root(SCENE_V1, source=MODEL_A_STAGE, sublayers=WORKING_SUBLAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
compose_code = scene_compose.main([
    "--scene", str(SCENE_V1),
    "--source", str(MODEL_A_STAGE),
    "--overlay", str(SEGMENT_OVERLAY),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--label-instance", LABEL_INSTANCE,
    "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--material-library-root", LIBRARY_ROOT,
    "--measured-material-layer", str(MATERIAL_LAYER),
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
    "--out", str(COMPOSE_LAYER),
    "--report", str(COMPOSE_REPORT),
    "--min-bound-fraction", str(COMPOSE_MIN_BOUND_FRACTION),
])
COMPOSE = json.loads(COMPOSE_REPORT.read_text(encoding="utf-8"))
RUN.register(COMPOSE_LAYER, role="usd")
RUN.register(COMPOSE_REPORT, role="report")
scene.compose_root(SCENE_V1, source=MODEL_A_STAGE, sublayers=[COMPOSE_LAYER, *WORKING_SUBLAYERS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
RUN.register(SCENE_V1, role="usd")

composed_scene = Usd.Stage.Open(str(SCENE_V1))
ACTIVE_MESHES = sum(1 for p in composed_scene.Traverse() if UsdGeom.Mesh(p))
COMPOSE_TABLE = pd.DataFrame([{"kind": kind, "meshes": count} for kind, count in COMPOSE["verification"]["bound_by_kind"].items()])
display(COMPOSE_TABLE)
COMPOSE_AT_BAR = compose_code == 0 and COMPOSE["passed"] and COMPOSE["verification"]["source_copies_active"] == 0
stage.done(
    "MEASURED" if COMPOSE_AT_BAR else "FAILED",
    claims=COMPOSE["claims"],
    deactivated=COMPOSE["deactivated_source_copies"],
    artifacts_deactivated=len(COMPOSE["excluded_composed_paths"]),
    active_meshes=ACTIVE_MESHES,
    bound_fraction=COMPOSE["verification"]["bound_fraction"],
    labels_missing=COMPOSE["verification"]["labels_missing"],
    exit_code=compose_code,
)

# %% [markdown]
# ### 5.2 What The Composition Changed
#
# Two views: how many active meshes the scene now carries by top-level subtree, against the doubled count a naive composition produces, and how each rebuilt mesh found its material. The second is the evidence that the textured library reaches the geometry.

# %%
# chart the active mesh census by subtree and the binding kinds the composition chose
stage = report.start("COMPOSE FIGURE", active=ACTIVE_MESHES)
census = pd.Series([str(p.GetPath()).split("/")[2] for p in composed_scene.Traverse() if UsdGeom.Mesh(p)]).value_counts()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].barh(census.index, census.values)
axes[0].set_xlabel("active meshes")
axes[0].set_title(f"Active meshes by subtree, {ACTIVE_MESHES:,} total, {COMPOSE['deactivated_source_copies']} source copies switched off")
axes[1].bar(COMPOSE_TABLE["kind"], COMPOSE_TABLE["meshes"], color=[figures.ACCENT if k != "unbound" else "#ff6b6b" for k in COMPOSE_TABLE["kind"]])
axes[1].set_ylabel("rebuilt meshes")
axes[1].set_title(f"Binding source per rebuilt mesh, {COMPOSE['verification']['bound_fraction']:.3f} bound")
fig.suptitle("Working scene composition")
figures.publish(
    fig,
    RUN.dir("figures") / "scene_composition.png",
    subject="the active mesh census by subtree after the claimed source copies are deactivated, and the material source each rebuilt mesh binds",
    sidecar={"run_id": RUN.run_id, "census": census.to_dict(), "bound_by_kind": COMPOSE["verification"]["bound_by_kind"], "per_class": COMPOSE["verification"]["per_class"], "deactivated": COMPOSE["deactivated_source_copies"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", subtrees=len(census), active=ACTIVE_MESHES, kinds=len(COMPOSE_TABLE))

# %% [markdown]
# ## 6. Physics Overlay
#
# ### 6.1 Colliders, Cited Mass & The Device Decision
#
# The overlay gives every active mesh a collision approximation chosen per class from levels whose fidelity is measured against the mesh's own volume, distributes the cited per-element mass budget across each group's meshes by hull-volume share with hull-integrated group inertia, and records which device the physics scene is configured for. It is authored against the composed scene, so the colliders land on the meshes a consumer actually loads.

# %%
# author the physics overlay on the composed scene with measured collider fidelity per class
TEL.set_phase("physics_overlay")
stage = report.start("PHYSICS", default=PHYSICS_DEFAULT_APPROXIMATION, levels=PHYSICS_LEVELS, per_class=len(PHYSICS_CLASS_APPROXIMATIONS), budget=PHYSICS_MASS_BUDGET.name, device=PHYSICS_DEVICE)
PHYSICS_LAYER = RUN.dir("usd") / "physics_working.usda"
PHYSICS_REPORT = RUN.dir("reports") / "physics_overlay.json"
physics_argv = [
    "--scene", str(SCENE_V1),
    "--out", str(PHYSICS_LAYER),
    "--report", str(PHYSICS_REPORT),
    "--default-approximation", PHYSICS_DEFAULT_APPROXIMATION,
    "--levels", PHYSICS_LEVELS,
    "--default-fidelity-limit", str(PHYSICS_DEFAULT_FIDELITY_LIMIT),
    "--fidelity-floor-m", str(PHYSICS_FIDELITY_FLOOR_M),
    "--min-levels", str(PHYSICS_MIN_LEVELS),
    "--mass-budget", str(PHYSICS_MASS_BUDGET),
    "--physics-device", PHYSICS_DEVICE,
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--label-instance", LABEL_INSTANCE,
    "--min-coverage", str(PHYSICS_COLLIDER_COVERAGE_FLOOR),
]
physics_argv += [part for pair in PHYSICS_CLASS_APPROXIMATIONS for part in ("--class-approximation", pair)]
physics_argv += [part for pair in PHYSICS_CLASS_FIDELITY_LIMITS for part in ("--class-fidelity-limit", pair)]
physics_code = physics_overlay.main(physics_argv)
PHYSICS = json.loads(PHYSICS_REPORT.read_text(encoding="utf-8"))
RUN.register(PHYSICS_LAYER, role="usd")
RUN.register(PHYSICS_REPORT, role="report")
scene.compose_root(SCENE_V1, source=MODEL_A_STAGE, sublayers=[COMPOSE_LAYER, *WORKING_SUBLAYERS, PHYSICS_LAYER], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)

MASS_TABLE = pd.DataFrame(PHYSICS["mass_by_class"])
display(MASS_TABLE)
PHYSICS_CLASSES = pd.DataFrame([{k: v for k, v in verdict.items() if k != "levels"} for verdict in PHYSICS["class_verdicts"]])
display(PHYSICS_CLASSES)
MASS_DISTRIBUTED_KG = sum(row["distributed_mass_kg"] for row in PHYSICS["mass_by_group"])
MASS_AT_BAR = abs(MASS_DISTRIBUTED_KG - PHYSICS["total_mass_kg"]) <= PHYSICS["mass_tolerance_kg"] and PHYSICS["massless_meshes"] == 0
PHYSICS_CLASSES_AT_BAR = PHYSICS["classes"] - len(PHYSICS["classes_failed"])
PHYSICS_AT_BAR = physics_code == 0 and PHYSICS["collider_coverage"] >= PHYSICS_COLLIDER_COVERAGE_FLOOR and PHYSICS["physics_device"] == PHYSICS_DEVICE and not PHYSICS["classes_failed_configured_limit"] and MASS_AT_BAR
stage.done(
    "MEASURED" if PHYSICS_AT_BAR else "FAILED",
    colliders=PHYSICS["colliders"],
    active_meshes=PHYSICS["meshes_active"],
    coverage=PHYSICS["collider_coverage"],
    classes=PHYSICS["classes"],
    classes_at_bar=PHYSICS_CLASSES_AT_BAR,
    classes_failed=",".join(PHYSICS["classes_failed"]) or "none",
    groups=len(PHYSICS["mass_by_group"]),
    mass_distributed_kg=round(MASS_DISTRIBUTED_KG, 1),
    massless=PHYSICS["massless_meshes"],
    device=PHYSICS["physics_device"],
    exit_code=physics_code,
)

# %% [markdown]
# ### 6.2 Mass Distribution & Collider Fidelity
#
# How the cited total is spread across the classes present, and what each collider level costs in excess volume against the mesh's own. A level two classes cannot tell apart has been de-duplicated before it is counted, so the levels shown are the levels that measure something.

# %%
# chart the mass distribution and the measured collider fidelity per class and level
stage = report.start("PHYSICS FIGURE", classes=len(MASS_TABLE))
LEVELS = pd.DataFrame([{"class": verdict["component_class"], **level} for verdict in PHYSICS["class_verdicts"] for level in verdict["levels"]])
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
order = MASS_TABLE.sort_values("mass_kg")
axes[0].barh(order["component_class"], order["mass_kg"])
axes[0].set_xlabel("mass (kg)")
axes[0].set_title(f"Cited {PHYSICS['total_mass_kg']:,.0f} kg by hull-volume share")
for name, group in LEVELS.groupby("class"):
    axes[1].plot(group["level"], group["excess_fraction"], marker="o", label=name)
axes[1].axhline(PHYSICS_DEFAULT_FIDELITY_LIMIT, linestyle="--", color=figures.ACCENT, label=f"default limit {PHYSICS_DEFAULT_FIDELITY_LIMIT:.2f}")
axes[1].set_yscale("symlog")
axes[1].set_ylabel("excess volume over the reference (fraction)")
axes[1].set_title(f"Collider fidelity per level, {PHYSICS_CLASSES_AT_BAR}/{PHYSICS['classes']} classes at bar")
axes[1].legend(fontsize=7)
fig.suptitle(f"Physics overlay on the composed scene, {PHYSICS['colliders']:,} colliders, coverage {PHYSICS['collider_coverage']:.3f}, device '{PHYSICS['physics_device']}'")
figures.publish(
    fig,
    RUN.dir("figures") / "physics_overlay.png",
    subject="mass distribution by component class and the measured excess volume of every collider level per class",
    sidecar={"run_id": RUN.run_id, "colliders": PHYSICS["colliders"], "mass_by_class": PHYSICS["mass_by_class"], "class_verdicts": PHYSICS["class_verdicts"], "device": PHYSICS["physics_device"], "citation": PHYSICS["mass_citation"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", classes=len(MASS_TABLE), heaviest=order.iloc[-1]["component_class"], levels=len(LEVELS))

# %% [markdown]
# ## 7. Level Of Detail Candidates
#
# ### 7.1 Generating The Candidates
#
# Three candidates by quadric-edge-collapse decimation (pymeshlab), authored as overlays over the composed working scene so every candidate renders with the real materials and lighting, with the non-negotiable structures held at full resolution at every level. The collapse preserves boundaries and UV seams through the wedge-texcoord variant, so material assignment and texture placement survive coarsening. A candidate that merged the segments would be a different scene rather than a coarser one, so the protected prefixes are checked rather than trusted, every required prefix is counted independently, and a candidate that touched one or protected nothing under a required prefix fails.

# %%
# generate the level-of-detail candidates as overlays with the protected subtrees held at full resolution
TEL.set_phase("level_of_detail_candidates")
stage = report.start("LOD", target_ratios=",".join(str(r) for r in LOD_TARGET_RATIOS), min_faces=LOD_MIN_FACES, protect=LOD_PROTECT_PATTERNS, require=LOD_REQUIRE_PROTECTED, scene=SCENE_V1.name)
LOD_REPORT = RUN.dir("reports") / "lod_candidates.json"
lod_code = lod_decimate.main([
    "--scene", str(SCENE_V1),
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
# ### 7.2 The Compute Side Of The Curve
#
# The fidelity axis needs renders, which the sweep below takes. The compute axis does not: face count, point count and overlay size are properties of the candidate on disk. Plot what is measurable now, so the curve has half its axes before the sweep opens.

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
figures.publish(
    fig,
    RUN.dir("figures") / "lod_candidates.png",
    subject="face count, retention and on-disk cost per level-of-detail candidate, the compute axis of the fidelity curve",
    sidecar={"run_id": RUN.run_id, "candidates": LOD["candidates"], "target_ratios": LOD_TARGET_RATIOS},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", candidates=len(LOD_TABLE), face_span=f"{LOD_TABLE['faces_after'].min():,}-{LOD_TABLE['faces_after'].max():,}", mib_span=f"{LOD_TABLE['bytes'].min() / 2**20:.1f}-{LOD_TABLE['bytes'].max() / 2**20:.1f}")

# %% [markdown]
# ## 8. Noise Floor & Sweep
#
# ### 8.1 Cameras & Budget
#
# The sweep renders every arm at the same fixed cameras, drawn from the canonical rig week 1 derived from the measured envelope and published to the interface tree, so the sweep frames match every other capture in the programme. The budget is asserted before anything is launched, and the sweep is admissible only after the Lambertian calibration gate in section 3 passed; a shortfall or an uncalibrated light blocks the sweep rather than shrinking it.

# %%
# load the mirror-facing views from the published canonical rig and assert the budget
TEL.set_phase("noise_floor_and_sweep")
stage = report.start("SWEEP CAMERAS", rig=CAMERA_RIG_VIEWS.name, cameras=",".join(LOD_SWEEP_VIEW_NAMES), px=f"{LOD_RENDER_WIDTH}x{LOD_RENDER_HEIGHT}", ladder=",".join(str(s) for s in LOD_SWEEP_SPP_LADDER), repeats=NOISE_FLOOR_REPEATS, required_mib=LOD_REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
ENVELOPE = scene.envelope(composed_scene)
ENVELOPE_RADIUS_M = float(ENVELOPE["radius_m"])
SWEEP_VIEWS = renderstage.rig_views(CAMERA_RIG_VIEWS, names=tuple(LOD_SWEEP_VIEW_NAMES))
SWEEP_VIEWS_PATH = RUN.write_json(RUN.dir("renders") / "sweep_cameras.json", SWEEP_VIEWS, role="config")
display(pd.DataFrame(SWEEP_VIEWS))
SWEEP_BLOCKER = ""
try:
    allocation.require(GRANTED, LOD_REQUIRED_MIB, what=f"the noise-floor pilot and sweep at {LOD_RENDER_WIDTH}x{LOD_RENDER_HEIGHT}")
except allocation.AllocationError as exc:
    SWEEP_BLOCKER = str(exc)
if not SWEEP_BLOCKER and CAL_VERDICT != "PASS":
    SWEEP_BLOCKER = f"the lighting calibration gate returned {CAL_VERDICT}, and an exposure calibrated against an unvalidated light measures nothing"
SWEEP_CAN_RUN = not SWEEP_BLOCKER
stage.done("MEASURED" if SWEEP_CAN_RUN else "BLOCKED", cameras=len(SWEEP_VIEWS), envelope_radius_m=ENVELOPE_RADIUS_M, can_run=SWEEP_CAN_RUN, blocker=SWEEP_BLOCKER or "none")

# %% [markdown]
# ### 8.2 The Pilot And The Sweep
#
# One container step renders the reference and every candidate at every camera, climbing the samples-per-pixel ladder by raising the path tracer's accumulation target per rung; the reference also renders one anchor frame past the top rung, because the measured accumulator is deterministic and repeats of a converged rung are identical. A second step renders the reference with the denoiser off, so the denoiser is a declared and measured condition rather than an undocumented default. Where the allocation cannot carry the sweep the stage records the deficit and the curve stays closed.

# %%
# run the pilot and sweep as in-allocation container steps, or record precisely why they could not run
stage = report.start("SWEEP", arms=1 + len(LOD_TABLE), cameras=len(SWEEP_VIEWS), repeats=NOISE_FLOOR_REPEATS, anchor_factor=LOD_FLOOR_ANCHOR_FACTOR, denoiser_off_repeats=LOD_DENOISER_OFF_REPEATS, timeout_s=LOD_SWEEP_TIMEOUT_S)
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
        knobs={"argv": " ".join(argv[3:]), "warmup": KIT_WARMUP_STEPS},
        image=renderstage.image_identity(),
        code=[TEAM_ROOT / "src" / "programs" / name for name in renderstage.PROGRAM_FILES if (TEAM_ROOT / "src" / "programs" / name).exists()],
    )
    hit = CACHE.lookup(key)
    if hit is not None:
        cache.Cache.materialise(hit, out_dir)
        stage.step(sweep=tag, status="CACHED", age_h=hit.age_s / 3600)
        return json.loads(report_path.read_text(encoding="utf-8"))
    step = container.run_step(argv, log_path=RUN.dir("logs") / f"lod_sweep_{tag}.log", timeout_s=LOD_SWEEP_TIMEOUT_S, env={"DT_KIT_CONTRACT": str(contract_path), "DT_KIT_WARMUP_STEPS": str(KIT_WARMUP_STEPS)}, check=False, cache_name="lod_sweep")
    # The report written before Kit closes is the verdict, not the exit code of a close that may be killed after it.
    payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    if payload.get("status") != "MEASURED":
        raise RuntimeError(f"lod_sweep {tag} failed: report_status={payload.get('status', 'absent')} failure={payload.get('failure', '')} returncode={step.returncode} log={step.log_path}")
    CACHE.store(key, sorted(p for p in out_dir.iterdir() if p.is_file()), meta={"producer": f"week_03 sweep {tag}", "arms": [a for a, _ in arms]}, elapsed_s=step.elapsed_s)
    stage.step(sweep=tag, status="MEASURED", elapsed_s=step.elapsed_s, log=str(step.log_path))
    return json.loads(report_path.read_text(encoding="utf-8"))

if not SWEEP_CAN_RUN:
    report.blocked("SWEEP", "allocation_insufficient", required_mib=LOD_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=SWEEP_BLOCKER)
else:
    ARMS = [("reference", SCENE_V1), *[(c["level"], Path(c["scene"])) for c in LOD["candidates"]]]
    SWEEP_RESULTS["on"] = run_sweep(SWEEP_DIR, SWEEP_REPORT, arms=ARMS, repeats=NOISE_FLOOR_REPEATS, denoiser=RENDER_DENOISER, tag="denoiser_on" if RENDER_DENOISER else "denoiser_off")
    SWEEP_RESULTS["off"] = run_sweep(SWEEP_OFF_DIR, SWEEP_OFF_REPORT, arms=[("reference", SCENE_V1)], repeats=LOD_DENOISER_OFF_REPEATS, denoiser=False, tag="reference_denoiser_off")
    RUN.register(SWEEP_REPORT, role="report")
    RUN.register(SWEEP_OFF_REPORT, role="report")
SWEEP_MEASURED = "on" in SWEEP_RESULTS
stage.done("MEASURED" if SWEEP_MEASURED else "BLOCKED", measured=SWEEP_MEASURED, frames=len(SWEEP_RESULTS.get("on", {}).get("frames", [])), denoiser_off_frames=len(SWEEP_RESULTS.get("off", {}).get("frames", [])))

# %% [markdown]
# ### 8.3 Noise Floor, Fidelity Axis & Gate
#
# The noise floor per camera and rung is the repeat spread of the reference where repeats differ, and otherwise the convergence residual of the rung against the anchor frame; the rung at which the floor times the detect ratio drops below the fidelity threshold is the rung at which the instrument can resolve the question. The candidates' differences against the reference mean are measured on the subject pixels and published beside the floor, which is what the week 4 curve and the week 5 decision read.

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
    LOD["noise_floor"] = NOISE_FLOOR
    LOD["sweep_curve"] = str(CURVE_PATH)
    LOD_REPORT = RUN.write_json(LOD_REPORT, LOD, role="report")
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
# ### 8.4 What The Sweep Rendered
#
# The frames themselves, the floor against the candidate separations per rung, and the fidelity curve. A stage that produces a number and no picture is incomplete, so the reference renders are shown beside the curve they produced.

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
# ## 9. Contract V1 Freeze
#
# ### 9.1 Freezing And Re-Scoring
#
# The contract freezes at v1 this week. Run the frozen contract against the composed working scene and record which gaps the week closed. The segment check should now pass; the remaining component gaps close in week 4.

# %%
# freeze the contract and score the working scene against it
TEL.set_phase("contract_v1_freeze")
stage = report.start("CONTRACT V1", candidate=(INTERFACE_DIR / "scene_contract_v1_candidate.yaml").name)
CANDIDATE_PATH = INTERFACE_DIR / "scene_contract_v1_candidate.yaml"
FROZEN = yaml.safe_load(CANDIDATE_PATH.read_text(encoding="utf-8"))
FROZEN["schema_version"] = "scene_contract_v1"
FROZEN["frozen_by_run"] = RUN.run_id
FROZEN["change_control"] = "a change after this freeze is a versioned interface change announced at the all-hands"
FROZEN_YAML = yaml.safe_dump(FROZEN, sort_keys=False)
FROZEN_PATH = RUN.write_text(RUN.dir("interface") / "scene_contract_v1.yaml", FROZEN_YAML, role="interface")

V1_REPORT = RUN.dir("reports") / "contract_v1_verdict.json"
v1_code = contract_rules.main(["--stage", str(SCENE_V1), "--contract", str(FROZEN_PATH), "--out", str(V1_REPORT), "--allow-fail"])
V1_VERDICT = json.loads(V1_REPORT.read_text(encoding="utf-8"))
RUN.register(V1_REPORT, role="report")
V1_TABLE = pd.DataFrame(V1_VERDICT["verdicts"])
display(V1_TABLE[["field", "check", "passed", "expected", "measured"]])

SEGMENT_CHECK_PASSES = bool(V1_TABLE.loc[V1_TABLE["field"] == "component.primary_mirror_segments", "passed"].all()) if (V1_TABLE["field"] == "component.primary_mirror_segments").any() else False
stage.done("MEASURED", frozen=FROZEN_PATH.name, checks=V1_VERDICT["checks"], failures=V1_VERDICT["failures"], segment_check_passes=SEGMENT_CHECK_PASSES, exit_code=v1_code)

# %% [markdown]
# ### 9.2 Gaps Closed This Week
#
# Compare the verdict against week 2's, so the week's contribution to the gate is visible as a number rather than a claim.

# %%
# chart which contract fields week 3 closed and which remain open
stage = report.start("GAP FIGURE", checks=len(V1_TABLE))
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)
previous = json.loads(run.Run.latest(RUNS_ROOT, "week_02", "reports/structural_verdict.json", modes=UPSTREAM_MODES).read_text(encoding="utf-8"))
was_failing = {v["field"] for v in previous.get("verdicts", []) if not v["passed"]}
now_failing = {v["field"] for v in V1_VERDICT["verdicts"] if not v["passed"]}
CLOSED = sorted(was_failing - now_failing)
STILL_OPEN = sorted(now_failing)

fig, ax = plt.subplots(figsize=(11, max(3.0, 0.42 * len(V1_TABLE))))
colours = [figures.ACCENT if row["passed"] else "#e5c07b" for _, row in V1_TABLE.iterrows()]
ax.barh(V1_TABLE["field"], [1] * len(V1_TABLE), color=colours)
ax.set_xticks([])
ax.set_xlabel("green passes, amber still open")
ax.set_title(f"Frozen contract v1 against the working scene, {len(CLOSED)} gap(s) closed this week, {len(STILL_OPEN)} open")
figures.publish(
    fig,
    RUN.dir("figures") / "contract_v1_gaps.png",
    subject="per-field verdict of the frozen contract with the gaps week 3 closed distinguished from those still open",
    sidecar={"run_id": RUN.run_id, "closed_this_week": CLOSED, "still_open": STILL_OPEN, "checks": V1_VERDICT["checks"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", closed=len(CLOSED), still_open=len(STILL_OPEN), closed_fields=",".join(CLOSED) or "none")

# %% [markdown]
# ## 10. Acceptance & Close-Out
#
# ### 10.1 Week 3 Acceptance Criteria

# %%
# score every week 3 criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", week=WEEK, criteria=8)
ACCEPT.record("W3-01", "The 18 primary mirror segments extract as individually named posable prims", passed=SEGMENTS_AT_BAR, measured=f"selected={SEGMENTS['selected']}/{PRIMARY_MIRROR_SEGMENTS} from {SEGMENTS['plates_matching_span']} plates matching the span", evidence=str(SEGMENT_REPORT))
ACCEPT.record("W3-02", "LOD candidates preserve UVs and keep the non-negotiable structures labelled and untouched at every level", passed=LOD_PRESERVED, measured=f"candidates={len(LOD_TABLE)} protected_meshes={int(LOD_TABLE['protected_meshes'].iloc[0])} protected_touched=0 uv_failures=0 face_ratio={LOD_TABLE['face_ratio'].min():.3f}-{LOD_TABLE['face_ratio'].max():.3f}", evidence=str(LOD_REPORT))
ACCEPT.record("W3-03", "The sweep opens only after the noise-floor pilot publishes the instrument resolution", passed=(SWEEP_ADMISSIBLE if NOISE_FLOOR_MEASURED else None), measured=(f"floor_per_rung={NOISE_FLOOR.get('per_rung', {})} estimator={NOISE_FLOOR.get('estimator')} resolution_rung_spp={RESOLUTION_RUNG} admissible={SWEEP_ADMISSIBLE}" if NOISE_FLOOR_MEASURED else f"unmeasured: {SWEEP_BLOCKER or 'the sweep did not run'}"), evidence=str(GATE_PATH))
ACCEPT.record("W3-04", "The environment layer carries a background-only star-map dome and a normalised sun at the illuminance integrated from the measured spectrum", passed=ENVIRONMENT_LAYER.exists() and SUN_ILLUMINANCE_LUX > 0, measured=f"illuminance={SUN_ILLUMINANCE_LUX:,.0f} lux angle={SUN_ANGULAR_DIAMETER_DEG} deg band_fraction={BAND_FRACTION:.3f} dome=background_only", evidence=str(ENVIRONMENT_LAYER))
ACCEPT.record("W3-05", "The physics overlay gives every active mesh of the composed scene a collision approximation with measured fidelity and records its device decision", passed=PHYSICS_AT_BAR, measured=f"colliders={PHYSICS['colliders']:,} coverage={PHYSICS['collider_coverage']:.3f} classes={PHYSICS['classes']} classes_at_bar={PHYSICS_CLASSES_AT_BAR} device={PHYSICS['physics_device']}", evidence=str(PHYSICS_REPORT))
ACCEPT.record("W3-06", "Contract v1 is frozen and change-controlled, and the segment gap it closed is verified", passed=FROZEN_PATH.exists() and SEGMENT_CHECK_PASSES, measured=f"frozen={FROZEN_PATH.name} segment_check={SEGMENT_CHECK_PASSES} closed={len(CLOSED)} open={len(STILL_OPEN)}", evidence=str(V1_REPORT))
ACCEPT.record("W3-07", "The working scene composes with every claimed source copy deactivated and every rebuilt mesh bound and labelled for the renderer", passed=COMPOSE_AT_BAR, measured=f"active_meshes={ACTIVE_MESHES} deactivated={COMPOSE['deactivated_source_copies']} bound_fraction={COMPOSE['verification']['bound_fraction']:.3f} labels_missing={COMPOSE['verification']['labels_missing']}", evidence=str(COMPOSE_REPORT))
ACCEPT.record("W3-08", "A rendered Lambertian plate measures the authored illuminance within tolerance in the linear HDR buffer", passed=(CAL_VERDICT == "PASS" if CAL_VERDICT != "BLOCKED" else None), measured=(f"measured={CAL_MEASURED_NITS:,.1f} nit expected={EXPECTED_LUMINANCE_NITS:,.1f} nit ratio={CAL_RATIO:.4f} tolerance={CAL_TOLERANCE:.0%} pixels={CAL_TARGET_PIXELS}" if CAL_VERDICT != "BLOCKED" else f"unmeasured: {CAL_BLOCKER}"), evidence=str(CAL_REPORT_PATH))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 10.2 Acceptance Figure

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
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every week 3 acceptance criterion", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 10.3 Publish, Manifest & Compute

# %%
# install this week's artifacts, write the manifest and close the compute record
stage = report.start("PUBLISH", destination=INTERFACE_DIR)
published_rows = []
for source in (FROZEN_PATH, SEGMENT_OVERLAY, ENVIRONMENT_LAYER, MATERIAL_LAYER, PHYSICS_LAYER, COMPOSE_LAYER, SCENE_V1, CAL_REPORT_PATH):
    destination = INTERFACE_DIR / source.name
    shutil.copy2(source, destination)
    identical = run.sha256_file(source) == run.sha256_file(destination)
    published_rows.append({"artifact": source.name, "bytes": destination.stat().st_size, "identical": identical})
    stage.step(artifact=source.name, identical=identical)
    if not identical:
        raise OSError(f"deployed copy differs from the run copy: {destination}")
PUBLISHED = pd.DataFrame(published_rows)
display(PUBLISHED)
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", published=len(PUBLISHED), artifacts=len(MANIFEST_ROWS), manifest=MANIFEST_OUT.name)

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
# ### 10.4 Run Summary & Feeds Into Week 4

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(), "run_mode": K.run_mode, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts,
    "segments_extracted": SEGMENTS["selected"], "active_meshes": ACTIVE_MESHES, "compose_bound_fraction": COMPOSE["verification"]["bound_fraction"],
    "lod_candidates": len(LOD_TABLE), "lod_face_ratios": LOD_TABLE["face_ratio"].tolist(),
    "sweep_measured": SWEEP_MEASURED, "sweep_admissible": SWEEP_ADMISSIBLE, "resolution_rung_spp": RESOLUTION_RUNG, "noise_floor": NOISE_FLOOR.get("per_rung", {}), "sweep_blocker": SWEEP_BLOCKER or "none",
    "sun_illuminance_lux": SUN_ILLUMINANCE_LUX, "sun_radiance_w_m2_sr": SUN_RADIANCE_W_M2_SR, "band_fraction": BAND_FRACTION,
    "lighting_calibration": CAL_VERDICT, "calibration_ratio": CAL_RATIO,
    "measured_materials": len(MEASURED_MATERIALS), "colliders": PHYSICS["colliders"], "collider_coverage": PHYSICS["collider_coverage"], "physics_device": PHYSICS["physics_device"],
    "contract_frozen": FROZEN_PATH.name, "gaps_closed": CLOSED, "gaps_open": STILL_OPEN,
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
# ### 10.5 What Week 4 Picks Up
#
# The segments are named, posable and composed into a scene whose source copies are switched off and whose rebuilt meshes bind materials that resolve, so the hierarchy floor is met for the mirror and week 4 takes the remaining subtrees through the same composition: the five sunshield layers as separate meshes, then the bus, ISIM, antenna and star tracker assemblies. Labels v1 lands on that rebuilt hierarchy and is scored on the masks the renderer actually produces.
#
# The level-of-detail candidates exist with both axes measured where the sweep ran: the compute axis from the overlays on disk and the fidelity axis from the sweep against the measured noise floor. Week 4 assembles the curve and week 5 decides the working level from it.
