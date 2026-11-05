# %% [markdown]
# # Sim To Real Gap Analysis
#
# Lighting and epochs study, experiment `sim_to_real_gap_analysis`, task card G1-04. This notebook compares a real clean-room photograph of the telescope with path-traced renders of the current JWST release scene in the feature space of an ImageNet ResNet-50, using the pooled output of its final convolutional stage as the embedding.
#
# The camera is matched to the photograph first: its intrinsics and exposure come from the photograph's EXIF, and its pose is fitted so the projected primary mirror silhouette overlays the gold mirror in the photograph. Lighting is then the only free variable: a seeded cross-entropy search over a uniform clean-room dome, evenly lit as the photographs are (the `dome_key` rig adds one soft key light), minimises the embedding distance to the photograph. With the best lighting fixed, the gold coating's colour is matched photometrically to the photograph's mirror (the embedding barely sees hue), and a second search tunes the remaining shader parameters the same way. Every candidate also records its mirror colour distance to the photograph, which `S2R_COLOUR_WEIGHT` can add to the search score. The best renders and the convergence of the distance are the outputs a reader wants. Protocol `research/studies/lighting_epochs/protocols/sim_to_real_gap_analysis_v1.md`.
#
# The clean-room rig found here is diagnostic evidence about the twin's appearance, never a mission lighting case.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inputs & Integrity](#3-inputs--integrity)
# - [4. Photograph Mirror Mask](#4-photograph-mirror-mask)
# - [5. Scene Geometry & Configuration](#5-scene-geometry--configuration)
# - [6. Camera Fit](#6-camera-fit)
# - [7. Lighting Search](#7-lighting-search)
# - [8. Results](#8-results)
# - [9. Gold Material Search](#9-gold-material-search)
# - [10. Report & Close-Out](#10-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness every stage of this package starts from.

# %%
# imports
import csv  # the asset index
import json  # records, labels and sidecars
import math  # angle and exposure arithmetic
import os  # environment knobs and attempt binding
import platform  # runtime identity
import subprocess  # the embedding step in the torch environment
import sys  # interpreter identity
import time  # wall-clock for the notebook and each phase
from pathlib import Path  # every path in this stage

import cupy as cp  # device arrays for masks, rasterisation and distances
import cupyx.scipy.ndimage as cnd  # device morphology and connected components
import matplotlib.pyplot as plt  # every figure
import numpy as np  # host-side geometry and tables
import pandas as pd  # evidence tables
from IPython.display import display  # dataframe display
from PIL import ExifTags, Image  # the photograph and its EXIF
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # stage reading, wrapper and material authoring
from scipy import optimize  # simplex camera fit
from scipy.spatial import ConvexHull  # projected segment outlines
from tqdm.auto import tqdm  # generation progress

import dtlib  # package root for the checkout location
from dtlib import allocation, config, figures, perf, renderstage, report, run, telemetry  # harness
from dtlib import cache as cache_lib  # content-addressed render and embedding cache

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "sim_to_real_gap_analysis"
STUDY = "lighting_epochs"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, cupy=cp.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The renders run as container steps and the mask and distance work runs on the device of this job's shard grant; the grant is read, not assumed.

# %%
# read the granted allocation and the device the array work runs on
GRANTED = allocation.detect()
DEVICE_PROPS = cp.cuda.runtime.getDeviceProperties(0)
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards_granted": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "devices": len(GRANTED.device_uuids), "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"), "device_name": DEVICE_PROPS["name"].decode(), "device_total_mib": round(DEVICE_PROPS["totalGlobalMem"] / 2**20), "cuda_runtime": cp.cuda.runtime.runtimeGetVersion()}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, devices=len(GRANTED.device_uuids), device=DEVICE_PROPS["name"].decode())

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt `tools/allocate_attempt.py` allocated for it and seeds every library that takes a seed.

# %%
# bind this run to its allocated attempt and seed every library
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
cp.random.seed(run.PROJECT_SEED)
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()) + ",cupy:ok", code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler for the whole notebook, bound to the granted device
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid or 'host only'} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the common layer and this experiment's layer, then frozen. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
PHOTO_PATH = K("S2R_PHOTO", "/data/shared/raw/telescope_photos/jwst_clean_room/JWST_Full_Mirror.jpg", config.as_path)
PHOTO_PIN = K("S2R_PHOTO_SHA256", "6e9fc8f530bf70c338e1c7a74c9c2e94f3f8c8f0deb74b7daf9a7109ac2e87e4")
RAW_MANIFEST = K("MANIFEST_CSV", "/data/shared/raw/manifest.csv", config.as_path)
EXPORT_SCALE = K("S2R_EXPORT_SCALE", 1.0, float, units="export px per sensor px", note="1 when the photograph is a crop at the sensor's native pitch; a whole-frame downscale states its factor")
CURRENT_CSV = K("S2R_CURRENT_CSV", "/data/shared/assets/CURRENT.csv", config.as_path)
SCENE_DELIVERABLE = K("S2R_SCENE_DELIVERABLE", "jwst_inspect_scene")
SCENE_VERSION = K("S2R_SCENE_VERSION", "current")
SCENE_FILE = K("S2R_SCENE_FILE", "")
RELEASE_EXPOSURE_FILE = K("S2R_RELEASE_EXPOSURE_FILE", "lighting_exposure_v1.json")
RELEASE_PRESET = K("S2R_RELEASE_PRESET", "mirror_specular")
RELEASE_VARIANT_PRIM = K("S2R_RELEASE_VARIANT_PRIM", "/World/Environment")
MIRROR_PRIM = K("S2R_MIRROR_PRIM", "/World/PrimaryMirror")
MIRROR_CLASS = K("S2R_MIRROR_CLASS", "primary_mirror_segment")
SECONDARY_PRIM = K("S2R_SECONDARY_PRIM", "/World/SecondaryMirror")
HIDE_CLASSES = K("S2R_HIDE_CLASSES", "", config.as_str_list)
HIDE_BELOW_MIRROR_CLASSES = K("S2R_HIDE_BELOW_MIRROR_CLASSES", "", config.as_str_list, note="classes whose direct children wholly below the primary mirror are hidden; empty hides none")
VARIANT_SET = K("S2R_LIGHTING_VARIANT_SET", "s2r_lighting")
GOLD_HUE = (K("S2R_GOLD_HUE_LOW", 0.10, float), K("S2R_GOLD_HUE_HIGH", 0.18, float))
GOLD_SAT_MIN = K("S2R_GOLD_SAT_MIN", 0.45, float)
GOLD_VAL_MIN = K("S2R_GOLD_VAL_MIN", 0.35, float)
MASK_MIN_COMPONENT = K("S2R_MASK_MIN_COMPONENT_FRACTION", 0.002, float, units="fraction of frame")
MASK_CLOSE_RADIUS = K("S2R_MASK_CLOSE_RADIUS_PX", 20, int, units="px")
MASK_KEEP_LARGEST = K("S2R_MASK_KEEP_LARGEST", False, config.as_bool, note="keep only the largest closed silhouette, for photographs with other gold-coloured objects in frame")
FIT_START_AZ = K("S2R_FIT_START_AZIMUTH_DEG", "-20,0,20", config.as_float_list, units="deg")
FIT_START_EL = K("S2R_FIT_START_ELEVATION_DEG", "-20,-5", config.as_float_list, units="deg")
FIT_STEP = np.array(K("S2R_FIT_STEP", "10,10,3,0.1,1.0,1.0", config.as_float_list))
SECONDARY_PX = np.array(K("S2R_SECONDARY_PX", "", config.as_float_list, units="px", note="secondary mirror centre measured on the photograph"))
KEYPOINT_WEIGHT = K("S2R_FIT_KEYPOINT_WEIGHT", 10.0, float, note="weight of the secondary-mirror pixel error, as a fraction of image width, against outline IoU")
FIT_MAXFEV = K("S2R_FIT_MAXFEV", 600, int, units="evaluations")
FIT_XATOL = K("S2R_FIT_XATOL", 0.001, float)
FIT_FATOL = K("S2R_FIT_FATOL", 0.000001, float)
MIN_RENDER_IOU = K("S2R_MIN_RENDER_IOU", 0.90, float, units="fraction")
WIDTH_KNOB = K("S2R_WIDTH", 0, int, units="px")
HEIGHT_KNOB = K("S2R_HEIGHT", 0, int, units="px")
TOTAL_SPP = K("S2R_TOTAL_SPP", 128, int, units="samples", test=K("S2R_TOTAL_SPP_TEST", 16, int, units="samples"))
ANNOTATORS = K("S2R_ANNOTATORS", "rgb,distance_to_camera,semantic_segmentation")
RENDER_WORKERS = K("S2R_RENDER_WORKERS", 1, int, units="owners")
KIT_SESSION = K("S2R_KIT_SESSION", False, config.as_bool, note="one Kit process per worker serves a phase's generations, a third less wall time; off, the default for runs of record, starts Kit for every generation, because a session's first views of a generation differ from a fresh launch's beyond the repeat floor (D-apmc5-727)")
RENDER_REQUIRED_MIB = K("S2R_RENDER_REQUIRED_MIB", 17000, int, units="MiB")
STALL_WINDOW_S = K("S2R_STALL_WINDOW_S", 1800.0, float, units="s")
LIGHTING_RIG = K("S2R_LIGHTING_RIG", "uniform", note="uniform lights the room with the dome alone, as the clean-room photographs are; dome_key adds one distant key light")
if LIGHTING_RIG not in ("uniform", "dome_key"):
    raise ValueError(f"S2R_LIGHTING_RIG={LIGHTING_RIG!r}; expected uniform or dome_key")
BOUNDS = {
    "dome_log10_intensity": K("S2R_DOME_LOG10_INTENSITY", "0,4", config.as_float_list),
    "dome_cct_k": K("S2R_DOME_CCT_K", "2700,7500", config.as_float_list, units="K"),
    "key_log10_intensity": K("S2R_KEY_LOG10_INTENSITY", "1,5", config.as_float_list),
    "key_azimuth_deg": K("S2R_KEY_AZIMUTH_DEG", "-180,180", config.as_float_list, units="deg"),
    "key_elevation_deg": K("S2R_KEY_ELEVATION_DEG", "-30,85", config.as_float_list, units="deg"),
    "key_angle_deg": K("S2R_KEY_ANGLE_DEG", "0.53,60", config.as_float_list, units="deg"),
    "key_cct_k": K("S2R_KEY_CCT_K", "2700,7500", config.as_float_list, units="K"),
}
# the uniform rig searches the dome alone
if LIGHTING_RIG == "uniform":
    BOUNDS = {name: bounds for name, bounds in BOUNDS.items() if name.startswith("dome_")}
DOME_EXPOSURE = K("S2R_DOME_EXPOSURE", "photo_match", note="photo_match sets the dome intensity so the rendered mirror's median luma matches the photograph's and searches colour temperature only; search leaves the intensity to the search")
if DOME_EXPOSURE not in ("photo_match", "search"):
    raise ValueError(f"S2R_DOME_EXPOSURE={DOME_EXPOSURE!r}; expected photo_match or search")
if DOME_EXPOSURE == "photo_match" and LIGHTING_RIG != "uniform":
    raise ValueError(f"S2R_DOME_EXPOSURE=photo_match needs S2R_LIGHTING_RIG=uniform, where the dome is the only light; got {LIGHTING_RIG}")
DOME_MATCH_LADDER = K("S2R_DOME_MATCH_LADDER", "1.5,2,2.5,3,3.5", config.as_float_list, note="dome log10 intensities rendered to bracket the photograph's mirror luma")
DOME_MATCH_TOLERANCE = K("S2R_DOME_MATCH_TOLERANCE", 0.03, float, units="fraction of photograph luma")
DOME_MATCH_MAX_ROUNDS = K("S2R_DOME_MATCH_MAX_ROUNDS", 4, int, units="rounds")
DOME_MATCH_CCT_K = sum(BOUNDS["dome_cct_k"]) / 2
DOME_SWEEP_OFFSETS = K("S2R_DOME_SWEEP_OFFSETS", "-0.5,-0.25,0,0.25,0.5,0.75,1", config.as_float_list, units="log10 intensity", note="offsets from the best lighting's dome intensity rendered with everything else held, for a visual brightness sweep; empty skips it")
if DOME_EXPOSURE == "photo_match":
    BOUNDS = {name: bounds for name, bounds in BOUNDS.items() if name != "dome_log10_intensity"}
LIGHTING_SOURCE = K("S2R_LIGHTING_SOURCE_RUN", "", note="a finished full run whose lighting search this run reuses; empty runs the lighting search here")
GOLD_REFERENCE = K("S2R_GOLD_REFERENCE_RUN", "", note="a finished full run whose tuned gold this run renders beside the measured gold under its own best lighting; empty skips the comparison")
GENERATIONS = K("S2R_CEM_GENERATIONS", 12, int, units="generations", test=K("S2R_CEM_GENERATIONS_TEST", 2, int, units="generations"))
POPULATION = K("S2R_CEM_POPULATION", 16, int, units="candidates", test=K("S2R_CEM_POPULATION_TEST", 4, int, units="candidates"))
ELITE_FRACTION = K("S2R_CEM_ELITE_FRACTION", 0.25, float)
MATERIAL_PRIM = K("S2R_MATERIAL_PRIM", "/World/Looks/MeasuredMaterials/gold_overcoated")
MATERIAL_VARIANT_SET = K("S2R_MATERIAL_VARIANT_SET", "materialModel")
MATERIAL_SHADER = K("S2R_MATERIAL_SHADER", "MdlSurface")
MAT_BOUNDS = {
    "gold_value": K("S2R_GOLD_VALUE", "0.5,1", config.as_float_list),
    "gold_green_ratio": K("S2R_GOLD_GREEN_RATIO", "0.4,0.9", config.as_float_list),
    "gold_blue_ratio": K("S2R_GOLD_BLUE_RATIO", "0.05,0.5", config.as_float_list),
    "gold_roughness": K("S2R_GOLD_ROUGHNESS", "0.02,0.4", config.as_float_list),
    "gold_metallic": K("S2R_GOLD_METALLIC", "0.6,1", config.as_float_list),
}
GOLD_COLOUR = K("S2R_GOLD_COLOUR", "photo_match", note="photo_match sets the gold's green and blue ratios so the rendered mirror's mean colour ratios match the photograph's, then its brightness so the mirror luma matches, and searches roughness and metallic only; search leaves colour to the search")
if GOLD_COLOUR not in ("photo_match", "search"):
    raise ValueError(f"S2R_GOLD_COLOUR={GOLD_COLOUR!r}; expected photo_match or search")
COLOUR_REGION = K("S2R_COLOUR_REGION", "outline", note="outline reads mirror colour and luma over every pixel inside the photograph's closed mirror outline, struts and enclosure included; gold_pixels reads the photograph's gold-band pixels and each render's mirror-segment pixels inside that outline")
if COLOUR_REGION not in ("outline", "gold_pixels"):
    raise ValueError(f"S2R_COLOUR_REGION={COLOUR_REGION!r}; expected outline or gold_pixels")
COLOUR_ERODE_PX = K("S2R_COLOUR_ERODE_PX", 2, int, units="px", note="gold_pixels only: erodes both pixel sets so anti-aliased boundary pixels against struts and seams stay out")
GOLD_EMBED_FILL = K("S2R_GOLD_EMBED_FILL", "none", note="none embeds the gold candidates over the mirror region; artifacts also fills, in the photograph and every gold render alike, every pixel that is not gold in the photograph or not mirror segment in the render, as the background is filled")
if GOLD_EMBED_FILL not in ("none", "artifacts"):
    raise ValueError(f"S2R_GOLD_EMBED_FILL={GOLD_EMBED_FILL!r}; expected none or artifacts")
GOLD_MATCH_LADDER = K("S2R_GOLD_MATCH_LADDER", "0,0.25,0.5,0.75,1", config.as_float_list, units="fraction of the ratio bounds", note="green and blue ratio positions rendered together to bracket the photograph's colour ratios")
GOLD_MATCH_VALUE_LADDER = K("S2R_GOLD_MATCH_VALUE_LADDER", "0,0.25,0.5,0.75,1", config.as_float_list, units="fraction of the gold value bounds", note="gold brightness positions rendered at the matched ratios to bracket the photograph's mirror luma")
GOLD_MATCH_TOLERANCE = K("S2R_GOLD_MATCH_TOLERANCE", 0.03, float, units="fraction of the photograph's ratio or luma")
GOLD_MATCH_MAX_ROUNDS = K("S2R_GOLD_MATCH_MAX_ROUNDS", 4, int, units="rounds")
COLOUR_WEIGHT = K("S2R_COLOUR_WEIGHT", 0.0, float, note="weight of the mirror colour distance against the cosine distance in the search score, each divided by its value at the search's first mean candidate; 0 ranks by cosine alone and records the colour distance as a diagnostic")
if COLOUR_WEIGHT < 0:
    raise ValueError(f"S2R_COLOUR_WEIGHT={COLOUR_WEIGHT}; expected 0 or more")
MAT_GENERATIONS = K("S2R_MAT_GENERATIONS", 12, int, units="generations", test=K("S2R_MAT_GENERATIONS_TEST", 2, int, units="generations"))
MAT_POPULATION = K("S2R_MAT_POPULATION", 16, int, units="candidates", test=K("S2R_MAT_POPULATION_TEST", 4, int, units="candidates"))
MAT_INIT_STD = K("S2R_MAT_INIT_STD", 0.15, float)
INIT_STD = K("S2R_CEM_INIT_STD", 0.25, float)
MIN_STD = K("S2R_CEM_MIN_STD", 0.02, float)
SMOOTHING = K("S2R_CEM_SMOOTHING", 0.7, float)
EMBED_PYTHON = K("S2R_EMBED_PYTHON", "/data/shared/env/miniforge3/envs/jwst-base/bin/python", config.as_path)
EMBED_WEIGHTS = K("S2R_EMBED_WEIGHTS", "", config.as_path)
EMBED_WEIGHTS_SHA256 = K("S2R_EMBED_WEIGHTS_SHA256", "")
EMBED_SHORT_SIDE = K("S2R_EMBED_SHORT_SIDE", 224, int, units="px")
EMBED_BATCH = K("S2R_EMBED_BATCH", 12, int, units="views")
EMBED_PRECISION = K("S2R_EMBED_PRECISION", "fp32")
EMBED_REGION = K("S2R_EMBED_REGION", "frame", note="frame embeds the whole frame; mirror fills everything outside the dilated photograph mirror mask with the normalisation mean and crops to its box, on the photograph and every render alike")
EMBED_DILATE_FRACTION = K("S2R_EMBED_MASK_DILATE_FRACTION", 0.01, float, units="fraction of mask box short side", note="grows the embedding mask so specular segment edges the gold band misses stay in")
EMBED_CROP_MARGIN_FRACTION = K("S2R_EMBED_CROP_MARGIN_FRACTION", 0.05, float, units="fraction of mask box side")
if EMBED_REGION not in ("frame", "mirror"):
    raise ValueError(f"S2R_EMBED_REGION={EMBED_REGION!r}; expected frame or mirror")
if GOLD_EMBED_FILL == "artifacts" and EMBED_REGION != "mirror":
    raise ValueError(f"S2R_GOLD_EMBED_FILL=artifacts needs S2R_EMBED_REGION=mirror; got {EMBED_REGION!r}")
# the capture contract reads these by name; the photograph's EXIF replaces ISO and f-number below
EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
EXPOSURE_LADDER = K("EXPOSURE_LADDER", "2.0,2e-9,1")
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
CONFIG_HASH = K.freeze()
PARAM_NAMES = list(BOUNDS)
LOWS = np.array([BOUNDS[name][0] for name in PARAM_NAMES])
HIGHS = np.array([BOUNDS[name][1] for name in PARAM_NAMES])
MAT_NAMES = list(MAT_BOUNDS)
MAT_LOWS = np.array([MAT_BOUNDS[name][0] for name in MAT_NAMES])
MAT_HIGHS = np.array([MAT_BOUNDS[name][1] for name in MAT_NAMES])
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] lighting_rig={LIGHTING_RIG} gold_colour={GOLD_COLOUR} colour_weight={COLOUR_WEIGHT} colour_region={COLOUR_REGION} colour_erode_px={COLOUR_ERODE_PX} gold_embed_fill={GOLD_EMBED_FILL} run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} generations={GENERATIONS} population={POPULATION} total_spp={TOTAL_SPP} workers={RENDER_WORKERS} search_dims={len(PARAM_NAMES)}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory tree under the attempt, so every table, figure and render is registered against one run id.

# %%
# open the run this notebook writes through
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("renders", "stages", "embeddings"), resolved_config_yaml=K.to_yaml())
CACHE = cache_lib.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
SESSIONS = renderstage.SessionPool(ATTEMPT_ROOT / "kit_sessions" / RUN.run_id, family="s2r", timeout_s=STALL_WINDOW_S) if KIT_SESSION else None
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} cache={WORKSPACE / 'cache'} kit_session={KIT_SESSION} sessions={SESSIONS.root if SESSIONS else 'off'} job={os.environ.get('SLURM_JOB_ID', 'absent')}")

# %% [markdown]
# ## 3. Inputs & Integrity
#
# ### 3.1 The Photograph
#
# The photograph is read once, hashed, refused unless it matches its pin, and kept as the 8-bit RGB array the embedding sees. Its source URL and retrieval time come from the raw manifest row that ingested it. Its EXIF is the camera specification the render uses.

# %%
# load the photograph, check it against its pin and record its identity and source
SAMPLER.set_phase("inputs")
if not PHOTO_PATH.is_file():
    raise FileNotFoundError(f"S2R_PHOTO names no photograph: {PHOTO_PATH}; set DT_S2R_PHOTO to the JWST_Full_Mirror.jpg file the experiment record names")
stage = report.start("PHOTO", path=str(PHOTO_PATH), pin=PHOTO_PIN[:16])
PHOTO_SHA256 = run.sha256_file(PHOTO_PATH)
PHOTO_OK = PHOTO_SHA256 == PHOTO_PIN
if not PHOTO_OK:
    raise ValueError(f"photograph sha256 {PHOTO_SHA256} does not match the pin S2R_PHOTO_SHA256={PHOTO_PIN}; {PHOTO_PATH} is not the photograph this experiment compares against")
with RAW_MANIFEST.open(encoding="utf-8", newline="") as handle:
    PHOTO_SOURCE = next((row for row in csv.DictReader(handle) if row["sha256"] == PHOTO_SHA256), None)
print(f"[PHOTO source] manifest={RAW_MANIFEST} row={'found' if PHOTO_SOURCE else 'absent'} url={PHOTO_SOURCE['source_url'] if PHOTO_SOURCE else 'none'} retrieved_at_utc={PHOTO_SOURCE['retrieved_at_utc'] if PHOTO_SOURCE else 'none'} sha256={PHOTO_SHA256[:16]}")
PHOTO_BYTES = PHOTO_PATH.stat().st_size
PHOTO_IMAGE = Image.open(PHOTO_PATH)
PHOTO_RGB = np.asarray(PHOTO_IMAGE.convert("RGB"))
PHOTO_H, PHOTO_W = PHOTO_RGB.shape[:2]
stage.done("MEASURED", sha256=PHOTO_SHA256[:16], bytes=PHOTO_BYTES, shape=PHOTO_RGB.shape, dtype=str(PHOTO_RGB.dtype), mean_rgb=",".join(f"{v:.1f}" for v in PHOTO_RGB.reshape(-1, 3).mean(0)))

# %% [markdown]
# #### 3.1.1 EXIF Camera & Exposure
#
# The focal-plane resolution names the sensor's native pixel pitch. A crop exported at that pitch covers its EXIF pixel width over that resolution; a whole-frame downscale covers `S2R_EXPORT_SCALE` times less pitch per exported pixel, so the knob divides the resolution. Exposure time, f-number and ISO set the render's fixed exposure.

# %%
# derive intrinsics and exposure from the EXIF tags
EXIF_BASE = PHOTO_IMAGE.getexif()
EXIF = {ExifTags.TAGS.get(k, k): v for k, v in {**EXIF_BASE, **EXIF_BASE.get_ifd(0x8769)}.items()}
FOCAL_MM = float(EXIF["FocalLength"])
UNIT_MM = {2: 25.4, 3: 10.0, 4: 1.0}[int(EXIF["FocalPlaneResolutionUnit"])]
APERTURE_W_MM = float(EXIF["ExifImageWidth"]) / (float(EXIF["FocalPlaneXResolution"]) * EXPORT_SCALE) * UNIT_MM
APERTURE_H_MM = APERTURE_W_MM * PHOTO_H / PHOTO_W
FOCAL_PX = PHOTO_W * FOCAL_MM / APERTURE_W_MM
EXIF_EXPOSURE_S = float(EXIF["ExposureTime"])
EXIF_F_NUMBER = float(EXIF["FNumber"])
EXIF_ISO = float(EXIF["ISOSpeedRatings"])
WIDTH = WIDTH_KNOB or PHOTO_W
HEIGHT = HEIGHT_KNOB or PHOTO_H
CAMERA_SPEC = {"make": EXIF.get("Make"), "model": EXIF.get("Model"), "lens": EXIF.get("LensModel"), "taken": EXIF.get("DateTimeOriginal"), "focal_mm": FOCAL_MM, "export_scale": EXPORT_SCALE, "horizontal_aperture_mm": round(APERTURE_W_MM, 4), "vertical_aperture_mm": round(APERTURE_H_MM, 4), "focal_px": round(FOCAL_PX, 2), "exposure_s": EXIF_EXPOSURE_S, "f_number": EXIF_F_NUMBER, "iso": EXIF_ISO, "render_px": f"{WIDTH}x{HEIGHT}"}
display(pd.DataFrame([CAMERA_SPEC]).T.rename(columns={0: "value"}))
if (WIDTH, HEIGHT) != (PHOTO_W, PHOTO_H):
    raise ValueError(f"render size {WIDTH}x{HEIGHT} differs from the photograph {PHOTO_W}x{PHOTO_H}; the fit and the embedding compare like frames only")
print(f"[EXIF] focal_mm={FOCAL_MM} export_scale={EXPORT_SCALE} aperture_mm={APERTURE_W_MM:.3f}x{APERTURE_H_MM:.3f} focal_px={FOCAL_PX:.1f} hfov_deg={math.degrees(2 * math.atan(APERTURE_W_MM / 2 / FOCAL_MM)):.2f} exposure_s={EXIF_EXPOSURE_S} f_number={EXIF_F_NUMBER} iso={EXIF_ISO}")

# %% [markdown]
# ### 3.2 Scene Version & Weights
#
# The scene is resolved through the asset index so the run renders the current release, and the embedding weights are checked against their pin before anything is embedded (S2R-01).

# %%
# resolve the current scene version and verify the weights pin
with CURRENT_CSV.open(encoding="utf-8") as handle:
    CURRENT_ROW = next(row for row in csv.DictReader(handle) if row["deliverable"] == SCENE_DELIVERABLE)
if SCENE_VERSION != "current":
    # a pinned version resolves beside the current one, so a comparison holds the scene an earlier run rendered
    CURRENT_ROW = {**CURRENT_ROW, "current_version": SCENE_VERSION, "pin_path": str(Path(CURRENT_ROW["pin_path"]).parent / SCENE_VERSION)}
SCENE_ROOT = Path(CURRENT_ROW["pin_path"])
SCENE_PATH = SCENE_ROOT / (SCENE_FILE or f"{SCENE_DELIVERABLE}_{CURRENT_ROW['current_version']}.usda")
if not SCENE_PATH.is_file():
    raise FileNotFoundError(f"{SCENE_DELIVERABLE} version {CURRENT_ROW['current_version']} (S2R_SCENE_VERSION={SCENE_VERSION}) has no {SCENE_PATH.name} at {SCENE_ROOT}")
SCENE_PUBLICATION = json.loads((SCENE_ROOT / "PUBLICATION.json").read_text(encoding="utf-8"))
WEIGHTS_SHA256 = run.sha256_file(EMBED_WEIGHTS)
WEIGHTS_OK = WEIGHTS_SHA256 == EMBED_WEIGHTS_SHA256
INPUTS = pd.DataFrame([
    {"role": "photograph", "path": str(PHOTO_PATH), "sha256": PHOTO_SHA256, "bytes": PHOTO_BYTES, "note": f"pin match={PHOTO_OK}; source {PHOTO_SOURCE['source_url']} retrieved {PHOTO_SOURCE['retrieved_at_utc']}" if PHOTO_SOURCE else f"pin match={PHOTO_OK}; no raw manifest row, the source URL is not recorded"},
    {"role": "scene", "path": str(SCENE_PATH), "sha256": run.sha256_file(SCENE_PATH), "bytes": SCENE_PATH.stat().st_size, "note": f"{SCENE_DELIVERABLE} {CURRENT_ROW['current_version']} manifest_sha256={SCENE_PUBLICATION['manifest_sha256']}"},
    {"role": "weights", "path": str(EMBED_WEIGHTS), "sha256": WEIGHTS_SHA256, "bytes": EMBED_WEIGHTS.stat().st_size, "note": f"pin match={WEIGHTS_OK}"},
])
display(INPUTS)
INPUTS_PATH = RUN.dir("tables") / "inputs.csv"
INPUTS.to_csv(INPUTS_PATH, index=False)
RUN.register(INPUTS_PATH, role="table")
if not WEIGHTS_OK:
    raise ValueError(f"weights sha256 {WEIGHTS_SHA256} does not match the pin {EMBED_WEIGHTS_SHA256}")
print(f"[INPUTS] scene_version={CURRENT_ROW['current_version']} requested={SCENE_VERSION} scene={SCENE_PATH} weights_ok={WEIGHTS_OK} table={INPUTS_PATH}")

# %% [markdown]
# ## 4. Photograph Mirror Mask
#
# ### 4.1 Device Helpers
#
# Colour conversion, hole filling and silhouette rasterisation run on the granted device, because the camera fit evaluates them hundreds of times over full-resolution frames.

# %%
# device helpers for HSV, hole filling, closing and convex-polygon rasterisation
def hsv_device(rgb: cp.ndarray) -> cp.ndarray:
    """Convert a float RGB frame in [0, 1] to HSV on the device."""
    maxc, minc = rgb.max(axis=2), rgb.min(axis=2)
    delta = maxc - minc
    safe = cp.where(delta > 0, delta, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = cp.where(maxc == r, ((g - b) / safe) % 6.0, cp.where(maxc == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0)) / 6.0
    hue = cp.where(delta > 0, hue, 0.0)
    sat = cp.where(maxc > 0, delta / cp.where(maxc > 0, maxc, 1.0), 0.0)
    return cp.stack([hue, sat, maxc], axis=2)


def fill_holes_device(mask: cp.ndarray) -> cp.ndarray:
    """Fill every background region that does not touch the frame border."""
    labels, _ = cnd.label(~mask)
    border = cp.unique(cp.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return ~cp.isin(labels, border[border > 0])


def close_device(mask: cp.ndarray, radius: int) -> cp.ndarray:
    """Binary closing with a disk, padded so the frame edge does not erode the silhouette."""
    yy, xx = cp.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = (xx * xx + yy * yy) <= radius * radius
    padded = cp.pad(mask, radius)
    return cnd.binary_closing(padded, structure=disk)[radius:-radius, radius:-radius]


GRID_X = cp.arange(WIDTH, dtype=cp.float32)[None, :] + 0.5
GRID_Y = cp.arange(HEIGHT, dtype=cp.float32)[:, None] + 0.5


def rasterise_hulls(hulls: list[np.ndarray]) -> cp.ndarray:
    """Union of counter-clockwise convex polygons in pixel coordinates, rasterised on the device."""
    mask = cp.zeros((HEIGHT, WIDTH), dtype=bool)
    for hull in hulls:
        x0, y0 = np.maximum(np.floor(hull.min(0)).astype(int), 0)
        x1, y1 = np.ceil(hull.max(0)).astype(int)
        x1, y1 = min(x1, WIDTH), min(y1, HEIGHT)
        if x1 <= x0 or y1 <= y0:
            continue
        sx, sy = GRID_X[:, x0:x1], GRID_Y[y0:y1, :]
        inside = cp.ones((y1 - y0, x1 - x0), dtype=bool)
        for (ax, ay), (bx, by) in zip(hull, np.roll(hull, -1, axis=0), strict=True):
            inside &= ((bx - ax) * (sy - ay) - (by - ay) * (sx - ax)) >= 0
        mask[y0:y1, x0:x1] |= inside
    return mask


def iou_device(a: cp.ndarray, b: cp.ndarray) -> float:
    """Intersection over union of two boolean device masks."""
    return float(cp.count_nonzero(a & b)) / max(float(cp.count_nonzero(a | b)), 1.0)


report.defined("HELPERS", device=DEVICE_PROPS["name"].decode(), grid=f"{WIDTH}x{HEIGHT}", helpers="hsv,fill_holes,close,rasterise,iou")

# %% [markdown]
# ### 4.2 Gold Band, Components & Closing
#
# The gold coating is selected by a hue, saturation and value band; small gold components (tape, reflections) are dropped by area; a disk closing bridges the struts that cross the segments, and filling recovers the centre the instrument enclosure hides.

# %%
# segment the photographed mirror on the device
SAMPLER.set_phase("photo_mask")
stage = report.start("PHOTO MASK", hue=GOLD_HUE, sat_min=GOLD_SAT_MIN, val_min=GOLD_VAL_MIN, min_component=MASK_MIN_COMPONENT, close_radius_px=MASK_CLOSE_RADIUS)
PHOTO_DEVICE = cp.asarray(PHOTO_RGB, dtype=cp.float32) / 255.0
PHOTO_HSV = hsv_device(PHOTO_DEVICE)
GOLD_RAW = (PHOTO_HSV[..., 0] >= GOLD_HUE[0]) & (PHOTO_HSV[..., 0] <= GOLD_HUE[1]) & (PHOTO_HSV[..., 1] >= GOLD_SAT_MIN) & (PHOTO_HSV[..., 2] >= GOLD_VAL_MIN)
GOLD_LABELS, GOLD_COUNT = cnd.label(GOLD_RAW)
GOLD_SIZES = cp.bincount(GOLD_LABELS.ravel())
GOLD_SIZES[0] = 0
GOLD_KEEP_IDS = cp.nonzero(GOLD_SIZES >= MASK_MIN_COMPONENT * GOLD_RAW.size)[0]
GOLD_KEPT = cp.isin(GOLD_LABELS, GOLD_KEEP_IDS)
stage.step(raw_fraction=float(GOLD_RAW.mean()), components=int(GOLD_COUNT), kept=int(GOLD_KEEP_IDS.size), kept_fraction=float(GOLD_KEPT.mean()))
PHOTO_MASK = fill_holes_device(close_device(GOLD_KEPT, MASK_CLOSE_RADIUS))
if MASK_KEEP_LARGEST:
    closed_labels, closed_count = cnd.label(PHOTO_MASK)
    closed_sizes = cp.bincount(closed_labels.ravel())
    closed_sizes[0] = 0
    PHOTO_MASK = closed_labels == int(cp.argmax(closed_sizes))
    stage.step(keep_largest=True, closed_components=int(closed_count), kept_fraction=float(PHOTO_MASK.mean()))
MASK_YS, MASK_XS = (v.get() for v in cp.nonzero(PHOTO_MASK))
PHOTO_MASK_STATS = {"fraction": float(PHOTO_MASK.mean()), "x_min": int(MASK_XS.min()), "x_max": int(MASK_XS.max()), "y_min": int(MASK_YS.min()), "y_max": int(MASK_YS.max()), "centroid_x": float(MASK_XS.mean()), "centroid_y": float(MASK_YS.mean())}
stage.done("MEASURED", **{k: round(v, 4) if isinstance(v, float) else v for k, v in PHOTO_MASK_STATS.items()})

# %% [markdown]
# ### 4.3 Mask Review
#
# The photograph, the raw gold band and the closed silhouette side by side, so a reader can see what the fit is aligned to.

# %%
# show the mask stages beside the photograph
print(f"[FIGURE mask start] panels=photo,gold_band,closed_silhouette px={PHOTO_W}x{PHOTO_H} out={RUN.dir('figures') / 'photo_mirror_mask.png'}")
fig, axes = plt.subplots(1, 3, figsize=(15, 7.5))
axes[0].imshow(PHOTO_RGB)
axes[0].set_title("Photograph")
axes[1].imshow(GOLD_RAW.get(), cmap="gray")
axes[1].set_title(f"Gold band, {int(GOLD_COUNT)} components")
overlay = PHOTO_RGB.astype(np.float32) / 255.0 * 0.5
overlay[PHOTO_MASK.get()] = overlay[PHOTO_MASK.get()] * 0.4 + np.array([0.0, 0.6, 0.0])
axes[2].imshow(np.clip(overlay, 0, 1))
axes[2].set_title(f"Closed silhouette, {PHOTO_MASK_STATS['fraction']:.3f} of frame")
for axis in axes:
    axis.axis("off")
fig.tight_layout()
FIGURE_MASK = figures.publish(fig, RUN.dir("figures") / "photo_mirror_mask.png", subject="the photograph, its gold hue band and the closed, hole-filled mirror silhouette the camera fit aligns to", sidecar={"photo_sha256": PHOTO_SHA256, "thresholds": {"hue": GOLD_HUE, "sat_min": GOLD_SAT_MIN, "val_min": GOLD_VAL_MIN}, "min_component_fraction": MASK_MIN_COMPONENT, "close_radius_px": MASK_CLOSE_RADIUS, "components": int(GOLD_COUNT), "kept": int(GOLD_KEEP_IDS.size), **PHOTO_MASK_STATS})
print(f"[FIGURE mask] path={FIGURE_MASK}")

# %% [markdown]
# ## 5. Scene Geometry & Configuration
#
# ### 5.1 Mirror Segments
#
# The world-space vertices of every primary mirror segment define the projected silhouette; their centroid and best-fit plane normal anchor the camera parameterisation.

# %%
# read the segment vertices from the composed release stage
SAMPLER.set_phase("geometry")
stage = report.start("GEOMETRY", stage=str(SCENE_PATH), mirror_prim=MIRROR_PRIM)
SCENE_STAGE = Usd.Stage.Open(str(SCENE_PATH))
stage.step(opened=True, layers=len(SCENE_STAGE.GetUsedLayers()))
XFORMS = UsdGeom.XformCache()
SEGMENTS = []
for segment in SCENE_STAGE.GetPrimAtPath(MIRROR_PRIM).GetChildren():
    points = [(np.c_[np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float), np.ones(len(UsdGeom.Mesh(p).GetPointsAttr().Get()))] @ np.asarray(XFORMS.GetLocalToWorldTransform(p)))[:, :3] for p in Usd.PrimRange(segment) if p.IsA(UsdGeom.Mesh)]
    if points:
        SEGMENTS.append((segment.GetName(), np.vstack(points)))
ALL_POINTS = np.vstack([pts for _, pts in SEGMENTS])
MIRROR_CENTRE = ALL_POINTS.mean(0)
UP_AXIS = np.array([0.0, 0.0, 1.0]) if UsdGeom.GetStageUpAxis(SCENE_STAGE) == UsdGeom.Tokens.z else np.array([0.0, 1.0, 0.0])
_, SINGULAR, VT = np.linalg.svd(ALL_POINTS - MIRROR_CENTRE, full_matrices=False)
SECONDARY = SCENE_STAGE.GetPrimAtPath(SECONDARY_PRIM)
SECONDARY_CENTRE = np.array(UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(SECONDARY).ComputeCentroid())
MIRROR_NORMAL = VT[2] * np.sign(np.dot(VT[2], SECONDARY_CENTRE - MIRROR_CENTRE))
MIRROR_SIDE = np.cross(UP_AXIS, MIRROR_NORMAL)
MIRROR_SIDE /= np.linalg.norm(MIRROR_SIDE)
SEGMENT_TABLE = pd.DataFrame([{"segment": name, "vertices": len(pts), "cx_m": pts[:, 0].mean(), "cy_m": pts[:, 1].mean(), "cz_m": pts[:, 2].mean()} for name, pts in SEGMENTS]).round(3)
display(SEGMENT_TABLE.head(6))
stage.done("MEASURED", segments=len(SEGMENTS), vertices=len(ALL_POINTS), centre=np.round(MIRROR_CENTRE, 3).tolist(), normal=np.round(MIRROR_NORMAL, 4).tolist(), planarity=round(float(SINGULAR[2] / SINGULAR[0]), 4), secondary_centre=np.round(SECONDARY_CENTRE, 3).tolist())

# %% [markdown]
# ### 5.2 Components Absent From The Photograph
#
# The top-level components whose semantic class is in `S2R_HIDE_CLASSES` are hidden in the wrapper stage, because the photograph shows the telescope element in ground test without the spacecraft element. Components of a class in `S2R_HIDE_BELOW_MIRROR_CLASSES` mix telescope-element and spacecraft-side parts, so only their direct children lying wholly below the primary mirror's lowest point along the up axis are hidden; this matters for views from below the mirror face. Every hidden prim is counted and listed.

# %%
# select the hidden components by class, and the below-mirror children of the mixed classes, then author the configuration layer
stage = report.start("CONFIGURATION", hide_classes=",".join(HIDE_CLASSES), hide_below_mirror_classes=",".join(HIDE_BELOW_MIRROR_CLASSES) or "none", scene=SCENE_PATH.name)
HIDDEN = [{"prim": str(p.GetPath()), "class": p.GetAttribute("semantic:class").Get()} for p in SCENE_STAGE.GetPrimAtPath("/World").GetChildren() if p.HasAttribute("semantic:class") and p.GetAttribute("semantic:class").Get() in HIDE_CLASSES]
KEPT = [{"prim": str(p.GetPath()), "class": p.GetAttribute("semantic:class").Get()} for p in SCENE_STAGE.GetPrimAtPath("/World").GetChildren() if p.HasAttribute("semantic:class") and p.GetAttribute("semantic:class").Get() not in HIDE_CLASSES]
BOUNDS_CACHE = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
UP_INDEX = int(np.argmax(UP_AXIS))
MIRROR_LOWEST = float(ALL_POINTS[:, UP_INDEX].min())
HIDDEN_BELOW = []
for item in KEPT:
    if item["class"] not in HIDE_BELOW_MIRROR_CLASSES:
        continue
    children = [c for c in SCENE_STAGE.GetPrimAtPath(item["prim"]).GetChildren() if not BOUNDS_CACHE.ComputeWorldBound(c).ComputeAlignedRange().IsEmpty()]
    below = [c for c in children if BOUNDS_CACHE.ComputeWorldBound(c).ComputeAlignedRange().GetMax()[UP_INDEX] < MIRROR_LOWEST]
    HIDDEN_BELOW.extend({"prim": str(c.GetPath()), "class": item["class"]} for c in below)
    stage.step(component=item["prim"], children=len(children), hidden_below_mirror=len(below), mirror_lowest_m=round(MIRROR_LOWEST, 3))
display(pd.DataFrame(HIDDEN).assign(state="hidden"))
display(pd.DataFrame(KEPT).assign(state="kept"))
if HIDDEN_BELOW:
    display(pd.DataFrame(HIDDEN_BELOW).groupby("class").size().rename("children hidden below the mirror").to_frame())
CONFIG_LAYER_PATH = RUN.dir("stages") / "telescope_element_configuration.usda"
config_layer = Sdf.Layer.CreateAnonymous(".usda")
config_stage = Usd.Stage.Open(config_layer)
config_stage.SetDefaultPrim(config_stage.OverridePrim("/World"))
for item in HIDDEN:
    UsdGeom.Imageable(config_stage.OverridePrim(item["prim"])).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    stage.step(hidden=item["prim"], semantic_class=item["class"])
for item in HIDDEN_BELOW:
    UsdGeom.Imageable(config_stage.OverridePrim(item["prim"])).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
config_layer.Export(str(CONFIG_LAYER_PATH))
RUN.register(CONFIG_LAYER_PATH, role="layer")
missing_classes = sorted(set(HIDE_CLASSES) - {item["class"] for item in HIDDEN})
stage.done("AUTHORED", hidden=len(HIDDEN), hidden_below_mirror=len(HIDDEN_BELOW), kept=len(KEPT), layer=str(CONFIG_LAYER_PATH), classes_not_found=",".join(missing_classes) or "none")

# %% [markdown]
# ## 6. Camera Fit
#
# ### 6.1 Camera Model
#
# The camera sits on a sphere about the mirror centre at an azimuth and elevation measured from the mirror normal, rolls about its view axis, and looks at the centre shifted in its own image plane. The projection uses the same look-at convention the capture program authors, with the EXIF focal length in pixels.

# %%
# pose and projection functions shared by the fit and the rendered views
def camera_pose(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eye, look-at and up vectors for azimuth, elevation, roll, distance and two image-plane look-at offsets."""
    az, el, roll, distance, shift_right, shift_up = params
    a, e, r = np.radians(az), np.radians(el), np.radians(roll)
    direction = np.cos(e) * (np.cos(a) * MIRROR_NORMAL + np.sin(a) * MIRROR_SIDE) + np.sin(e) * UP_AXIS
    eye = MIRROR_CENTRE + direction * distance
    right0 = np.cross(-direction, UP_AXIS)
    right0 /= np.linalg.norm(right0)
    up0 = np.cross(right0, -direction)
    look = MIRROR_CENTRE + shift_right * right0 + shift_up * up0
    forward = (look - eye) / np.linalg.norm(look - eye)
    side = np.cross(forward, UP_AXIS)
    up = np.cos(r) * UP_AXIS + np.sin(r) * side / np.linalg.norm(side)
    return eye, look, up


def project_silhouette(params: np.ndarray) -> cp.ndarray:
    """Filled union of the projected segment hulls on the device."""
    eye, look, up = camera_pose(params)
    forward = (look - eye) / np.linalg.norm(look - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    hulls = []
    for _, pts in SEGMENTS:
        rel = pts - eye
        depth = rel @ forward
        if np.any(depth <= 0):
            return cp.zeros((HEIGHT, WIDTH), dtype=bool)
        px = np.c_[WIDTH / 2 + FOCAL_PX * (rel @ right) / depth, HEIGHT / 2 - FOCAL_PX * (rel @ true_up) / depth]
        hulls.append(px[ConvexHull(px).vertices])
    return fill_holes_device(rasterise_hulls(hulls))


def project_point(params: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Pixel position of one world point through the camera."""
    eye, look, up = camera_pose(params)
    forward = (look - eye) / np.linalg.norm(look - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    rel = point - eye
    return np.array([WIDTH / 2 + FOCAL_PX * (rel @ right) / (rel @ forward), HEIGHT / 2 - FOCAL_PX * (rel @ true_up) / (rel @ forward)])


def fit_objective(params: np.ndarray) -> float:
    """Outline IoU minus the weighted secondary-mirror pixel error over the image width."""
    return iou_device(project_silhouette(params), PHOTO_MASK) - KEYPOINT_WEIGHT * float(np.linalg.norm(project_point(params, SECONDARY_CENTRE) - SECONDARY_PX)) / WIDTH


INITIAL_DISTANCE = float(np.ptp(ALL_POINTS @ MIRROR_SIDE)) * FOCAL_PX / (PHOTO_MASK_STATS["x_max"] - PHOTO_MASK_STATS["x_min"])
INITIAL_SHIFT_RIGHT = -(PHOTO_MASK_STATS["centroid_x"] - WIDTH / 2) * INITIAL_DISTANCE / FOCAL_PX
INITIAL_SHIFT_UP = (HEIGHT / 2 - PHOTO_MASK_STATS["centroid_y"]) * INITIAL_DISTANCE / FOCAL_PX
t0 = time.perf_counter()
probe_iou = iou_device(project_silhouette(np.array([0.0, 0.0, 0.0, INITIAL_DISTANCE, INITIAL_SHIFT_RIGHT, INITIAL_SHIFT_UP])), PHOTO_MASK)
cp.cuda.Device().synchronize()
report.defined("CAMERA MODEL", initial_distance_m=round(INITIAL_DISTANCE, 2), shift_right_m=round(INITIAL_SHIFT_RIGHT, 3), shift_up_m=round(INITIAL_SHIFT_UP, 3), face_on_iou=round(probe_iou, 4), eval_s=round(time.perf_counter() - t0, 3))

# %% [markdown]
# ### 6.2 Multi-Start Simplex Fit
#
# Each start runs a bounded Nelder-Mead search in step-scaled coordinates on the outline IoU minus the weighted secondary-mirror pixel error; the outline alone is near-symmetric and leaves the azimuth ambiguous, so the secondary mirror measured on the photograph pins it. The best objective wins. The hexagonal outline is nearly symmetric, so starts on both sides of the normal are kept in the table.

# %%
# fit the camera pose to the photograph silhouette from every start
SAMPLER.set_phase("camera_fit")
SCALE = np.array([FIT_STEP[0], FIT_STEP[1], FIT_STEP[2], FIT_STEP[3] * INITIAL_DISTANCE, FIT_STEP[4], FIT_STEP[5]])
STARTS = [(az, el) for az in FIT_START_AZ for el in FIT_START_EL]
stage = report.start("CAMERA FIT", starts=len(STARTS), maxfev=FIT_MAXFEV, scale=np.round(SCALE, 3).tolist())
FIT_ROWS = []
for az0, el0 in tqdm(STARTS, desc="camera fit starts"):
    z0 = np.array([az0, el0, 0.0, INITIAL_DISTANCE, INITIAL_SHIFT_RIGHT, INITIAL_SHIFT_UP]) / SCALE
    simplex = np.vstack([z0, z0 + np.eye(len(z0))])
    t0 = time.perf_counter()
    result = optimize.minimize(lambda z: -fit_objective(z * SCALE), z0, method="Nelder-Mead", options={"maxfev": FIT_MAXFEV, "xatol": FIT_XATOL, "fatol": FIT_FATOL, "initial_simplex": simplex})
    params = result.x * SCALE
    FIT_ROWS.append({"start_az_deg": az0, "start_el_deg": el0, "az_deg": params[0], "el_deg": params[1], "roll_deg": params[2], "distance_m": params[3], "shift_right_m": params[4], "shift_up_m": params[5], "objective": -result.fun, "iou": iou_device(project_silhouette(params), PHOTO_MASK), "secondary_error_px": float(np.linalg.norm(project_point(params, SECONDARY_CENTRE) - SECONDARY_PX)), "evaluations": result.nfev, "elapsed_s": time.perf_counter() - t0})
    stage.step(start=f"{az0:+.0f},{el0:+.0f}", objective=round(-result.fun, 4), iou=round(FIT_ROWS[-1]["iou"], 4), secondary_error_px=round(FIT_ROWS[-1]["secondary_error_px"], 1), evaluations=result.nfev, elapsed_s=round(time.perf_counter() - t0, 1))
FIT_TABLE = pd.DataFrame(FIT_ROWS).sort_values("objective", ascending=False).reset_index(drop=True)
BEST_FIT = FIT_TABLE.iloc[0]
FIT_PARAMS = BEST_FIT[["az_deg", "el_deg", "roll_deg", "distance_m", "shift_right_m", "shift_up_m"]].to_numpy(float)
FIT_EYE, FIT_LOOK, FIT_UP = camera_pose(FIT_PARAMS)
display(FIT_TABLE.round(4))
FIT_PATH = RUN.dir("tables") / "camera_fit.csv"
FIT_TABLE.to_csv(FIT_PATH, index=False)
RUN.register(FIT_PATH, role="table")
stage.done("MEASURED", best_iou=round(float(BEST_FIT["iou"]), 4), secondary_error_px=round(float(BEST_FIT["secondary_error_px"]), 1), eye=np.round(FIT_EYE, 3).tolist(), look_at=np.round(FIT_LOOK, 3).tolist(), up=np.round(FIT_UP, 4).tolist(), table=str(FIT_PATH))

# %% [markdown]
# ### 6.3 Fit Overlay
#
# Green is agreement, red is projected mirror the photograph does not show, blue is photographed mirror the projection misses.

# %%
# overlay the fitted projection on the photograph
print(f"[FIGURE fit start] params={np.round(FIT_PARAMS, 3).tolist()} out={RUN.dir('figures') / 'camera_fit_overlay.png'}")
FIT_MASK = project_silhouette(FIT_PARAMS)
fit_mask_host, photo_mask_host = FIT_MASK.get(), PHOTO_MASK.get()
overlay = PHOTO_RGB.astype(np.float32) / 255.0 * 0.6
overlay[fit_mask_host & ~photo_mask_host] = [1.0, 0.0, 0.0]
overlay[photo_mask_host & ~fit_mask_host] = [0.0, 0.0, 1.0]
overlay[fit_mask_host & photo_mask_host] = overlay[fit_mask_host & photo_mask_host] * 0.5 + np.array([0.0, 0.5, 0.0])
SECONDARY_FIT_PX = project_point(FIT_PARAMS, SECONDARY_CENTRE)
fig, axis = plt.subplots(figsize=(9 * WIDTH / max(WIDTH, HEIGHT), 9 * HEIGHT / max(WIDTH, HEIGHT)))
axis.imshow(np.clip(overlay, 0, 1))
axis.scatter(*SECONDARY_PX, marker="x", s=80, c="yellow", label="secondary, photo")
axis.scatter(*SECONDARY_FIT_PX, marker="o", s=60, facecolors="none", edgecolors="yellow", label="secondary, fit")
# the fitted secondary may project off-frame; the frame stays the photograph's
axis.set_xlim(0, WIDTH)
axis.set_ylim(HEIGHT, 0)
axis.legend(loc="lower right", fontsize=8)
axis.set_title(f"Projected fit, IoU {BEST_FIT['iou']:.4f}, secondary error {BEST_FIT['secondary_error_px']:.1f} px")
axis.axis("off")
FIGURE_FIT = figures.publish(fig, RUN.dir("figures") / "camera_fit_overlay.png", subject="the fitted projected primary mirror silhouette over the photograph, agreement in green, excess in red, misses in blue", sidecar={"fit": BEST_FIT.to_dict(), "eye": FIT_EYE.tolist(), "look_at": FIT_LOOK.tolist(), "up": FIT_UP.tolist(), "focal_px": FOCAL_PX})
print(f"[FIGURE fit] path={FIGURE_FIT} iou={BEST_FIT['iou']:.4f} excess_px={int((fit_mask_host & ~photo_mask_host).sum())} missed_px={int((photo_mask_host & ~fit_mask_host).sum())}")

# %% [markdown]
# ## 7. Lighting Search
#
# ### 7.1 Clean-Room Rig & Variant Layer
#
# Each candidate is a variant on `/World` that hides the release sun and star dome and authors a uniform camera-visible dome (the room); the `dome_key` rig adds one distant key light, while the default `uniform` rig lights the room with the dome alone, as the clean-room photographs are evenly lit, so the only shadows are the soft occlusion of the dome by the scene itself. A `release` variant leaves the release preset untouched. Parameters fixed before the search, such as a photometrically matched dome intensity, are merged into every candidate. The key's orientation maps its local +Z onto the light direction, the convention the release preset's own sun follows, which is checked here.

# %%
# light-direction convention check and the variant layer author
SCENE_STAGE.SetEditTarget(SCENE_STAGE.GetSessionLayer())
release_variant = SCENE_STAGE.GetPrimAtPath(RELEASE_VARIANT_PRIM).GetVariantSets().GetVariantSet("lighting")
release_variant.SetVariantSelection(RELEASE_PRESET)
release_sun = UsdLux.DistantLight(SCENE_STAGE.GetPrimAtPath(f"{RELEASE_VARIANT_PRIM}/Sun"))
release_quat = release_sun.GetPrim().GetAttribute("xformOp:orient").Get()
release_axis = np.array(Gf.Rotation(Gf.Quatd(release_quat)).TransformDir(Gf.Vec3d(0, 0, 1)))
release_direction = np.array(SCENE_STAGE.GetPrimAtPath(RELEASE_VARIANT_PRIM).GetAttribute("lighting:sunDirection").Get())
CONVENTION_ERROR = float(np.linalg.norm(release_axis - release_direction))
if CONVENTION_ERROR > 1e-4:
    raise ValueError(f"the release sun's +Z axis {release_axis} does not match its recorded sunDirection {release_direction}; the key orientation convention is unverified")


FIXED_LIGHTING: dict[str, float] = {}


def to_physical(unit: np.ndarray) -> dict[str, float]:
    """Map a unit-cube point onto the lighting bounds, plus any parameter fixed before the search."""
    values = LOWS + np.clip(unit, 0.0, 1.0) * (HIGHS - LOWS)
    return dict(zip(PARAM_NAMES, (float(v) for v in values), strict=True)) | FIXED_LIGHTING


def key_direction(physical: dict[str, float]) -> np.ndarray:
    """Unit vector toward the key light, azimuth from the mirror normal about the up axis."""
    a, e = math.radians(physical["key_azimuth_deg"]), math.radians(physical["key_elevation_deg"])
    return math.cos(e) * (math.cos(a) * MIRROR_NORMAL + math.sin(a) * MIRROR_SIDE) + math.sin(e) * UP_AXIS


def write_lighting_layer(path: Path, candidates: dict[str, dict[str, float]]) -> Path:
    """Author one variant per candidate plus the untouched release variant on /World."""
    layer = Sdf.Layer.CreateAnonymous(".usda")
    stage_ = Usd.Stage.Open(layer)
    world = stage_.OverridePrim("/World")
    stage_.SetDefaultPrim(world)
    vset = world.GetVariantSets().AddVariantSet(VARIANT_SET)
    vset.AddVariant("release")
    for name, physical in candidates.items():
        vset.AddVariant(name)
        vset.SetVariantSelection(name)
        with vset.GetVariantEditContext():
            for light in ("Sun", "StarDome"):
                UsdGeom.Imageable(stage_.OverridePrim(f"{RELEASE_VARIANT_PRIM}/{light}")).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            dome = UsdLux.DomeLight.Define(stage_, "/World/SimToRealLighting/Room")
            dome.CreateIntensityAttr(10.0 ** physical["dome_log10_intensity"])
            dome.CreateEnableColorTemperatureAttr(True)
            dome.CreateColorTemperatureAttr(physical["dome_cct_k"])
            if LIGHTING_RIG == "uniform":
                continue
            key = UsdLux.DistantLight.Define(stage_, "/World/SimToRealLighting/Key")
            key.CreateIntensityAttr(10.0 ** physical["key_log10_intensity"])
            key.CreateAngleAttr(physical["key_angle_deg"])
            key.CreateNormalizeAttr(True)
            key.CreateEnableColorTemperatureAttr(True)
            key.CreateColorTemperatureAttr(physical["key_cct_k"])
            quat = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*key_direction(physical))).GetQuat()
            UsdGeom.Xformable(key).AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(quat))
    vset.SetVariantSelection("release")
    layer.Export(str(path))
    return path


def write_wrapper(path: Path, lighting_layer: Path, stronger: tuple[Path, ...] = ()) -> Path:
    """Wrapper stage: any stronger layers, the lighting variants, the configuration layer, then the release scene."""
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [*(str(extra) for extra in stronger), str(lighting_layer), str(CONFIG_LAYER_PATH), str(SCENE_PATH)]
    layer.defaultPrim = "World"
    root = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(root, UsdGeom.GetStageUpAxis(SCENE_STAGE))
    UsdGeom.SetStageMetersPerUnit(root, UsdGeom.GetStageMetersPerUnit(SCENE_STAGE))
    layer.Save()
    return path


report.defined("RIG", lighting_rig=LIGHTING_RIG, convention_error=f"{CONVENTION_ERROR:.2e}", release_preset=RELEASE_PRESET, variant_set=VARIANT_SET, dims=",".join(PARAM_NAMES))

# %% [markdown]
# ### 7.2 Exposure
#
# Candidates render at the photograph's exposure. The release preset renders at the exposure it was validated at, converted to the photograph's ISO and f-number at equal photographic exposure, so the baseline shows the release as published.

# %%
# fixed exposure from the EXIF, and the release preset's equivalent exposure time
RELEASE_EXPOSURE = json.loads((SCENE_ROOT / RELEASE_EXPOSURE_FILE).read_text(encoding="utf-8"))["presets"][RELEASE_PRESET]
RELEASE_EXPOSURE_S = RELEASE_EXPOSURE["exposure_time_s"] * (RELEASE_EXPOSURE["film_iso"] / EXIF_ISO) * (EXIF_F_NUMBER / RELEASE_EXPOSURE["f_number"]) ** 2
CAPTURE_KNOBS = {**K.values(), "EXPOSURE_FILM_ISO": EXIF_ISO, "EXPOSURE_F_NUMBER": EXIF_F_NUMBER}
display(pd.DataFrame([{"set": "candidates", "exposure_time_s": EXIF_EXPOSURE_S, "iso": EXIF_ISO, "f_number": EXIF_F_NUMBER, "source": "photograph EXIF"}, {"set": "release", "exposure_time_s": RELEASE_EXPOSURE_S, "iso": EXIF_ISO, "f_number": EXIF_F_NUMBER, "source": f"{RELEASE_EXPOSURE_FILE} {RELEASE_PRESET} at t={RELEASE_EXPOSURE['exposure_time_s']} iso={RELEASE_EXPOSURE['film_iso']} N={RELEASE_EXPOSURE['f_number']}"}]))
print(f"[EXPOSURE] candidates_s={EXIF_EXPOSURE_S} release_equivalent_s={RELEASE_EXPOSURE_S:.4g} iso={EXIF_ISO} f_number={EXIF_F_NUMBER} tonemap_op={EXPOSURE_TONEMAP_OP}")

# %% [markdown]
# ### 7.3 Render & Embed Helpers
#
# One generation is one wrapper stage and one Kit launch per worker. The embedding step runs the pinned ResNet-50 in the torch environment on the granted device and is cached by the content of the frames it embeds.

# %%
# budget check and the generation render and embed helpers
BUDGET_OK = bool(GRANTED.in_allocation and GRANTED.device_uuids and GRANTED.budget_mib >= RENDER_REQUIRED_MIB * RENDER_WORKERS)
print(f"[BUDGET] required_mib={RENDER_REQUIRED_MIB}x{RENDER_WORKERS} granted_mib={GRANTED.budget_mib} slices={GRANTED.shards} ok={BUDGET_OK}")
if not BUDGET_OK:
    raise RuntimeError(f"allocation cannot carry the renders: granted {GRANTED.budget_mib} MiB against {RENDER_REQUIRED_MIB} MiB x {RENDER_WORKERS} workers, devices={len(GRANTED.device_uuids)}, in_allocation={GRANTED.in_allocation}")


def view(name: str, variant: str, exposure_s: float) -> dict:
    """One capture view through the fitted camera with the given lighting variant and exposure."""
    return {"name": name, "position": FIT_EYE.tolist(), "look_at": FIT_LOOK.tolist(), "up": FIT_UP.tolist(), "focal_length_mm": FOCAL_MM, "horizontal_aperture_mm": APERTURE_W_MM, "vertical_aperture_mm": APERTURE_H_MM, "exposure_time_s": exposure_s, "variant": {"set": VARIANT_SET, "selection": variant}}


def render_generation(generation: int, views: list[dict], stage_path: Path) -> dict[str, dict]:
    """Render a generation's views across the configured workers and return each view's buffer paths and stats."""
    chunks = [views[i::RENDER_WORKERS] for i in range(RENDER_WORKERS)]
    requests = {f"g{generation:02d}_w{i}": {"name": f"s2r_g{generation:02d}_w{i}", "render_category": "controlled_variation", "stage_path": stage_path, "views": chunk, "out_dir": RUN.dir("renders") / f"g{generation:02d}_w{i}", "log_path": ATTEMPT_ROOT / "logs" / f"capture_g{generation:02d}_w{i}.log", "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": CAPTURE_KNOBS, "exposure_mode": "fixed", "exposure_time_s": EXIF_EXPOSURE_S, "annotators": ANNOTATORS, "require_semantic_classes": 1, "timeout_s": STALL_WINDOW_S, "cache": CACHE, "cache_family": "s2r", "session_pool": SESSIONS, "extra_flags": ["--no-exposure-probe", "--no-fail-on-saturated"]} for i, chunk in enumerate(chunks) if chunk}
    results = renderstage.capture_many(requests, workers=RENDER_WORKERS)
    frames = {}
    for key, result in results.items():
        if not result.ok:
            raise RuntimeError(f"capture {key} failed: {result.reason} log={result.log_path}")
        frames.update(frames_from_report(result.out_dir, result.report, result.status))
    return frames


def frames_from_report(out_dir: Path, payload: dict, status: str) -> dict[str, dict]:
    """Buffer paths and stats of every view in one capture report."""
    return {capture["view"]: {"rgb_path": out_dir / capture["buffers"]["rgb"]["path"], "semantic_path": out_dir / capture["buffers"]["semantic_segmentation"]["path"], "labels_path": out_dir / capture["labels_json"] if capture.get("labels_json") else None, "rgb_stats": capture.get("rgb_stats", {}), "view_total_s": capture["timing"]["view_total_s"], "status": status, "intrinsics": capture.get("camera_intrinsics", {})} for capture in payload["captures"]}


def embed(name: str, entries: list[dict], region: tuple[Path, str] | None = None) -> dict[str, np.ndarray]:
    """Embed listed RGB buffers with the pinned ResNet-50 over the embedding region or the given (mask npy, sha256), reusing a cached result for identical frames."""
    manifest = RUN.write_json(RUN.dir("embeddings") / f"{name}_manifest.json", entries, role="report")
    mask_npy, mask_sha256 = region if region is not None else (EMBED_MASK_NPY, EMBED_MASK_SHA256)
    region_knobs = {"region": EMBED_REGION, "region_mask": mask_sha256, "crop": EMBED_CROP_ARG} if EMBED_REGION == "mirror" else {}
    key = cache_lib.cache_key(inputs=[Path(e["path"]) for e in entries], knobs={"keys": ",".join(e["key"] for e in entries), "short_side": EMBED_SHORT_SIDE, "precision": EMBED_PRECISION, "weights": EMBED_WEIGHTS_SHA256, **region_knobs}, code=[TEAM_ROOT / "src" / "programs" / "embed_views.py"])
    out = RUN.dir("embeddings") / f"{name}.npz"
    hit = CACHE.lookup(key)
    if hit is not None:
        cache_lib.Cache.materialise(hit, RUN.dir("embeddings") / f"{name}_cached")
        loaded = np.load(RUN.dir("embeddings") / f"{name}_cached" / out.name)
    else:
        ledger, log_path = RUN.dir("embeddings") / f"{name}_ledger.jsonl", RUN.dir("logs") / f"embed_{name}.log"
        argv = [str(EMBED_PYTHON), "-m", "programs.embed_views", "--manifest", str(manifest), "--weights", str(EMBED_WEIGHTS), "--weights-sha256", EMBED_WEIGHTS_SHA256, "--short-side", str(EMBED_SHORT_SIDE), "--batch", str(EMBED_BATCH), "--precision", EMBED_PRECISION, "--out", str(out), "--ledger", str(ledger)] + (["--region-mask", str(mask_npy), "--crop", EMBED_CROP_ARG] if EMBED_REGION == "mirror" else [])
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log, subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONPATH": str(TEAM_ROOT / "src"), "DT_SEED": str(run.PROJECT_SEED)}) as process:
            for line in process.stdout:
                log.write(line)
                print(line.rstrip(), flush=True)
            returncode = process.wait()
        if returncode != 0 or not out.is_file():
            raise RuntimeError(f"embedding {name} failed: returncode={returncode} log={log_path}")
        for path, role in ((out, "table"), (ledger, "report"), (log_path, "log")):
            RUN.register(path, role=role)
        CACHE.store(key, [out], meta={"producer": "embed_views", "frames": len(entries)}, elapsed_s=time.perf_counter() - t0)
        loaded = np.load(out)
    return {str(k): v for k, v in zip(loaded["keys"], loaded["embeddings"], strict=True)}


def distances(reference: np.ndarray, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cosine and L2 distances from one embedding to many, on the device."""
    ref, vec = cp.asarray(reference, dtype=cp.float64), cp.asarray(vectors, dtype=cp.float64)
    cosine = 1.0 - (vec @ ref) / (cp.linalg.norm(vec, axis=1) * cp.linalg.norm(ref))
    return cosine.get(), cp.linalg.norm(vec - ref, axis=1).get()


report.defined("HELPERS render", workers=RENDER_WORKERS, spp=TOTAL_SPP, px=f"{WIDTH}x{HEIGHT}", annotators=ANNOTATORS, stall_window_s=STALL_WINDOW_S)

# %% [markdown]
# ### 7.4 Embedding Region
#
# With `S2R_EMBED_REGION=mirror` the distance compares the primary mirror only. The photograph's mirror mask, grown by a small dilation, is applied to the photograph and to every render, and everything outside it is filled with the normalisation mean so it reaches the network as zero. Both are then cropped to the mask's box plus a margin before the resize, so the mirror fills the network input. One mask from the photograph serves every render, so the silhouette is identical on both sides of the distance and pose error stays in the S2R-02 check rather than in the distance. With `frame` the whole frame is embedded, as in the runs before this option.

# %%
# build the embedding region from the photograph mask
EMBED_MASK_NPY, EMBED_MASK_SHA256, EMBED_CROP, EMBED_CROP_ARG = None, None, None, ""
if EMBED_REGION == "frame":
    print("[EMBED REGION] frame; the whole frame reaches the network")
else:
    stage = report.start("EMBED REGION", dilate_fraction=EMBED_DILATE_FRACTION, margin_fraction=EMBED_CROP_MARGIN_FRACTION)
    box_w, box_h = PHOTO_MASK_STATS["x_max"] - PHOTO_MASK_STATS["x_min"] + 1, PHOTO_MASK_STATS["y_max"] - PHOTO_MASK_STATS["y_min"] + 1
    dilate_px = max(1, round(EMBED_DILATE_FRACTION * min(box_w, box_h)))
    yy, xx = cp.mgrid[-dilate_px:dilate_px + 1, -dilate_px:dilate_px + 1]
    EMBED_MASK = cnd.binary_dilation(PHOTO_MASK, structure=(xx * xx + yy * yy) <= dilate_px * dilate_px)
    ys, xs = (v.get() for v in cp.nonzero(EMBED_MASK))
    margin_x, margin_y = round(EMBED_CROP_MARGIN_FRACTION * box_w), round(EMBED_CROP_MARGIN_FRACTION * box_h)
    EMBED_CROP = (max(0, int(xs.min()) - margin_x), max(0, int(ys.min()) - margin_y), min(WIDTH, int(xs.max()) + 1 + margin_x), min(HEIGHT, int(ys.max()) + 1 + margin_y))
    EMBED_CROP_ARG = ",".join(str(v) for v in EMBED_CROP)
    EMBED_MASK_NPY = RUN.dir("embeddings") / "embed_region_mask.npy"
    np.save(EMBED_MASK_NPY, EMBED_MASK.get())
    RUN.register(EMBED_MASK_NPY, role="table")
    EMBED_MASK_SHA256 = run.sha256_file(EMBED_MASK_NPY)
    crop_w, crop_h = EMBED_CROP[2] - EMBED_CROP[0], EMBED_CROP[3] - EMBED_CROP[1]
    stage.done("AUTHORED", dilate_px=dilate_px, mask_fraction=round(float(EMBED_MASK.mean()), 4), crop=EMBED_CROP_ARG, crop_px=f"{crop_w}x{crop_h}", mirror_fraction_of_crop=round(float(EMBED_MASK[EMBED_CROP[1]:EMBED_CROP[3], EMBED_CROP[0]:EMBED_CROP[2]].mean()), 4), network_px=f"{round(crop_w * EMBED_SHORT_SIDE / min(crop_w, crop_h))}x{round(crop_h * EMBED_SHORT_SIDE / min(crop_w, crop_h))}", sha256=EMBED_MASK_SHA256[:16])


def network_view(rgb: np.ndarray, mask: cp.ndarray | None = None) -> np.ndarray:
    """The frame as the embedding step sees it before the resize, over the embedding region or the given mask, for figures."""
    if EMBED_REGION == "frame":
        return rgb[..., :3]
    filled = np.where((EMBED_MASK if mask is None else mask).get()[..., None], rgb[..., :3].astype(np.float32) / 255.0, np.array([0.485, 0.456, 0.406], dtype=np.float32))
    return filled[EMBED_CROP[1]:EMBED_CROP[3], EMBED_CROP[0]:EMBED_CROP[2]]


# %%
# show the photograph as the network receives it
print(f"[FIGURE embed region start] region={EMBED_REGION} out={RUN.dir('figures') / 'embed_region.png'}")
fig, axes = plt.subplots(1, 2, figsize=(12, 7))
axes[0].imshow(PHOTO_RGB)
if EMBED_CROP is not None:
    axes[0].add_patch(plt.Rectangle((EMBED_CROP[0], EMBED_CROP[1]), EMBED_CROP[2] - EMBED_CROP[0], EMBED_CROP[3] - EMBED_CROP[1], fill=False, edgecolor="#76b900", linewidth=2))
axes[0].set_title("Photograph and embedding window")
axes[1].imshow(network_view(PHOTO_RGB))
axes[1].set_title(f"Network input before resize, region={EMBED_REGION}")
for axis in axes:
    axis.axis("off")
fig.tight_layout()
FIGURE_EMBED_REGION = figures.publish(fig, RUN.dir("figures") / "embed_region.png", subject="the photograph with the embedding window and the masked, cropped frame the network receives", sidecar={"region": EMBED_REGION, "crop": EMBED_CROP_ARG or None, "mask_sha256": EMBED_MASK_SHA256, "dilate_fraction": EMBED_DILATE_FRACTION, "margin_fraction": EMBED_CROP_MARGIN_FRACTION, "photo_sha256": PHOTO_SHA256})
print(f"[FIGURE embed region] path={FIGURE_EMBED_REGION}")

# %% [markdown]
# ### 7.5 Photograph Embedding
#
# The photograph is embedded once through the same step and preprocessing as every render.

# %%
# embed the photograph
print(f"[PHOTO EMBED start] shape={PHOTO_RGB.shape} weights={EMBED_WEIGHTS.name} short_side={EMBED_SHORT_SIDE} precision={EMBED_PRECISION}")
SAMPLER.set_phase("photo_embed")
PHOTO_NPY = RUN.dir("embeddings") / "photo_rgb.npy"
np.save(PHOTO_NPY, PHOTO_RGB)
RUN.register(PHOTO_NPY, role="table")
PHOTO_EMBEDDING = embed("photo", [{"key": "photo", "path": str(PHOTO_NPY)}])["photo"]
print(f"[PHOTO EMBED] dims={PHOTO_EMBEDDING.shape[0]} norm={np.linalg.norm(PHOTO_EMBEDDING):.4f} npy={PHOTO_NPY} sha256={run.sha256_file(PHOTO_NPY)[:16]}")

# %% [markdown]
# ### 7.6 Lighting Source
#
# A run that names `S2R_LIGHTING_SOURCE_RUN` reuses the lighting search of that finished full run instead of searching again, so the gold search starts from exactly the lighting that run found. The source is accepted only when it passed every criterion and used the same photograph, scene version and fitted camera as this run; its search table and baseline are copied into this run and its frames are read from its own capture reports.

# %%
# load and verify the lighting search of the source run, when one is named
SAMPLER.set_phase("lighting_source")
SOURCE_RUN = Path(LIGHTING_SOURCE) if LIGHTING_SOURCE else None
FRAMES = {}
if SOURCE_RUN is None:
    print(f"[LIGHTING SOURCE] none; this run searches the lighting itself over {GENERATIONS} generations of {POPULATION}")
else:
    stage = report.start("LIGHTING SOURCE", run=str(SOURCE_RUN))
    source_summary = json.loads((SOURCE_RUN / "reports" / "run_summary.json").read_text(encoding="utf-8"))
    source_fit = pd.read_csv(SOURCE_RUN / "tables" / "camera_fit.csv").iloc[0]
    source_checks = {
        "run_mode_full": source_summary["run_mode"] == "full",
        "acceptance_all": source_summary["acceptance_passed"] == source_summary["acceptance_total"],
        "photo_sha256": source_summary["photo_sha256"] == PHOTO_SHA256,
        "scene_manifest": source_summary["scene_manifest_sha256"] == SCENE_PUBLICATION["manifest_sha256"],
        "same_embed_region": source_summary.get("embed_region", "frame") == EMBED_REGION,
        "same_lighting_rig": source_summary.get("lighting_rig", "dome_key") == LIGHTING_RIG,
        "same_dome_exposure": source_summary.get("dome_exposure", "search") == DOME_EXPOSURE,
        "same_colour_weight": float(source_summary.get("colour_weight", 0.0)) == COLOUR_WEIGHT,
        "same_colour_region": source_summary.get("colour_region", "outline") == COLOUR_REGION,
        "camera_fit": bool(np.allclose(source_fit[["az_deg", "el_deg", "roll_deg", "distance_m", "shift_right_m", "shift_up_m"]].to_numpy(float), FIT_PARAMS, atol=1e-6)),
    }
    for check, ok in source_checks.items():
        stage.step(check=check, ok=ok)
    if not all(source_checks.values()):
        raise ValueError(f"lighting source {SOURCE_RUN} does not match this run: {source_checks}")
    for report_path in sorted((SOURCE_RUN / "renders").glob("g[0-9][0-9]_w*/capture_report.json")):
        FRAMES.update(frames_from_report(report_path.parent, json.loads(report_path.read_text(encoding="utf-8")), "SOURCE"))
    stage.done("VALIDATED", run_id=source_summary["run_id"], job=source_summary["slurm_job_id"], best=source_summary["best_view"], best_cosine=round(source_summary["best_cosine"], 5), frames=len(FRAMES))

# %% [markdown]
# ### 7.7 Dome Exposure Match
#
# Mirror luma and colour are read over the pixels `S2R_COLOUR_REGION` names. `outline` takes every pixel inside the photograph's closed mirror outline, so the photograph's struts and enclosure count toward its colour while the render shows its own parts in other places. `gold_pixels` takes the photograph's gold-band pixels and each render's mirror-segment pixels inside the outline, both eroded by `S2R_COLOUR_ERODE_PX`, so each side is read over coating only.
#
# With the dome as the only light its intensity acts as exposure, and the embedding distance is nearly flat across it, so the search cannot set it. With `S2R_DOME_EXPOSURE=photo_match` it is set photometrically: a ladder of dome intensities at the middle of the colour-temperature range is rendered, the median luma of the pixels inside the photograph's mirror mask is read from each, and the intensity whose render matches the photograph's median luma is interpolated in log intensity and confirmed by a render, refined until it lands within `S2R_DOME_MATCH_TOLERANCE`. The search then varies colour temperature only. A run that reuses a source run's lighting takes its intensity from that run's table.

# %%
# set the dome intensity so the rendered mirror matches the photograph's brightness
SAMPLER.set_phase("dome_match")
LUMA_WEIGHTS = cp.asarray([0.2126, 0.7152, 0.0722])  # Rec. 709 luma on display-encoded values


def erode(mask: cp.ndarray, radius: int) -> cp.ndarray:
    """Binary erosion by a disk, or the mask unchanged for a zero radius."""
    if radius <= 0:
        return mask
    yy, xx = cp.mgrid[-radius:radius + 1, -radius:radius + 1]
    return cnd.binary_erosion(mask, structure=(xx * xx + yy * yy) <= radius * radius)


def render_mirror_pixels(rgb_path: str | Path) -> cp.ndarray:
    """Mirror-segment pixels of one render, read from the semantic buffer and labels written beside its RGB buffer."""
    rgb_path = Path(rgb_path)
    stem = rgb_path.name.removesuffix("__rgb.npy")
    labels = json.loads((rgb_path.parent / f"{stem}.labels.json").read_text(encoding="utf-8"))["annotators"]["semantic_segmentation"]["idToLabels"]
    ids = [int(k) for k, v in labels.items() if v.get("class") == MIRROR_CLASS]
    if not ids:
        raise ValueError(f"no {MIRROR_CLASS} class in the labels of {rgb_path}")
    return cp.isin(cp.asarray(np.load(rgb_path.parent / f"{stem}__semantic_segmentation.npy")), cp.asarray(ids))


# the photograph's gold-band pixels inside its outline, eroded so blended boundary pixels stay out
PHOTO_GOLD_PIXELS = erode(GOLD_RAW & PHOTO_MASK, COLOUR_ERODE_PX)


def colour_pixels(rgb_path: str | Path | None) -> cp.ndarray:
    """Pixels the colour and luma are read over: the outline, or the gold pixels of the photograph (no path) or of the render at rgb_path."""
    if COLOUR_REGION == "outline":
        return PHOTO_MASK
    if rgb_path is None:
        return PHOTO_GOLD_PIXELS
    return erode(render_mirror_pixels(rgb_path) & PHOTO_MASK, COLOUR_ERODE_PX)


print(f"[COLOUR REGION] region={COLOUR_REGION} erode_px={COLOUR_ERODE_PX} outline_px={int(PHOTO_MASK.sum())} photo_gold_px={int(PHOTO_GOLD_PIXELS.sum())} photo_gold_fraction_of_outline={float(PHOTO_GOLD_PIXELS.sum() / PHOTO_MASK.sum()):.4f}")


def mirror_luma(rgb: np.ndarray, rgb_path: str | Path | None = None) -> float:
    """Median display luma over the colour pixels of the photograph or of the render at rgb_path."""
    luma = (cp.asarray(rgb[..., :3], dtype=cp.float64) / 255.0) @ LUMA_WEIGHTS
    return float(cp.median(luma[colour_pixels(rgb_path)]))


SRGB_TO_XYZ = cp.asarray([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])  # IEC 61966-2-1 primaries, D65 white
LAB_EPSILON = (6.0 / 29.0) ** 3  # CIE 1976 L*a*b* knee


def rgb_of(path: str | Path) -> np.ndarray:
    """Load an RGB buffer and flatten alpha onto black as the embedding step does."""
    frame = np.load(path)
    rgb = frame[..., :3].astype(np.float32)
    if frame.shape[-1] == 4:
        rgb = rgb * (frame[..., 3:4].astype(np.float32) / 255.0)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def srgb_to_linear(values: cp.ndarray) -> cp.ndarray:
    """Decode display-encoded sRGB values in [0, 1] to linear light."""
    return cp.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def mirror_colour(rgb: np.ndarray, rgb_path: str | Path | None = None) -> dict[str, float]:
    """Mean display and linear-light colour ratios, clipped fraction and CIELAB over the colour pixels of the photograph or of the render at rgb_path."""
    pixels = cp.asarray(rgb[..., :3], dtype=cp.float64)[colour_pixels(rgb_path)] / 255.0
    mean = pixels.mean(axis=0)
    linear = srgb_to_linear(pixels).mean(axis=0)
    xyz = (SRGB_TO_XYZ @ linear) / SRGB_TO_XYZ.sum(axis=1)
    f = cp.where(xyz > LAB_EPSILON, cp.cbrt(xyz), xyz / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    return {"mean_r": float(mean[0]), "mean_g": float(mean[1]), "mean_b": float(mean[2]), "g_over_r": float(mean[1] / mean[0]), "b_over_r": float(mean[2] / mean[0]), "linear_g_over_r": float(linear[1] / linear[0]), "linear_b_over_r": float(linear[2] / linear[0]), "lab_l": float(116.0 * f[1] - 16.0), "lab_a": float(500.0 * (f[0] - f[1])), "lab_b": float(200.0 * (f[1] - f[2])), "clipped_fraction": float((pixels >= 254.5 / 255.0).any(axis=1).mean()), "pixels": int(pixels.shape[0])}


def colour_distance(colour: dict[str, float]) -> float:
    """CIELAB chroma distance between a mirror's mean colour and the photograph's, lightness excluded."""
    return float(math.hypot(colour["lab_a"] - PHOTO_COLOUR["lab_a"], colour["lab_b"] - PHOTO_COLOUR["lab_b"]))


def search_score(cosine: float, colour: float, reference: tuple[float, float]) -> float:
    """Rank value of a candidate: its cosine distance plus the weighted colour distance, each relative to the search's first mean candidate."""
    if COLOUR_WEIGHT == 0:
        return cosine / reference[0]
    if reference[1] <= 0:
        raise ValueError(f"colour weight {COLOUR_WEIGHT} needs a positive reference colour distance; the first mean candidate has {reference[1]}")
    return cosine / reference[0] + COLOUR_WEIGHT * colour / reference[1]


PHOTO_MIRROR_LUMA = mirror_luma(PHOTO_RGB)
PHOTO_COLOUR = mirror_colour(PHOTO_RGB)
print(f"[PHOTO COLOUR] mirror_luma={PHOTO_MIRROR_LUMA:.4f} g_over_r={PHOTO_COLOUR['g_over_r']:.4f} b_over_r={PHOTO_COLOUR['b_over_r']:.4f} linear_g_over_r={PHOTO_COLOUR['linear_g_over_r']:.4f} linear_b_over_r={PHOTO_COLOUR['linear_b_over_r']:.4f} lab={PHOTO_COLOUR['lab_l']:.2f},{PHOTO_COLOUR['lab_a']:.2f},{PHOTO_COLOUR['lab_b']:.2f} colour_weight={COLOUR_WEIGHT}")
MATCH_ROWS, DOME_MATCH = [], {}


def match_round(round_index: int, log10_values: list[float]) -> None:
    """Render one round of dome intensities at the match colour temperature and record each mirror luma."""
    names = [f"d{round_index:02d}_l{i:02d}" for i in range(len(log10_values))]
    candidates = {name: {"dome_log10_intensity": float(value), "dome_cct_k": DOME_MATCH_CCT_K} for name, value in zip(names, log10_values, strict=True)}
    layer = write_lighting_layer(RUN.dir("stages") / f"lighting_d{round_index:02d}.usda", candidates)
    frames = render_generation(200 + round_index, [view(name, name, EXIF_EXPOSURE_S) for name in names], write_wrapper(RUN.dir("stages") / f"stage_d{round_index:02d}.usda", layer))
    for name in names:
        luma = mirror_luma(np.load(frames[name]["rgb_path"]), frames[name]["rgb_path"])
        MATCH_ROWS.append({"round": round_index, "view": name, **candidates[name], "mirror_luma": luma, "relative_error": (luma - PHOTO_MIRROR_LUMA) / PHOTO_MIRROR_LUMA, "rgb_path": str(frames[name]["rgb_path"]), "capture_status": frames[name]["status"]})
        print(f"[DOME MATCH render] round={round_index} view={name} log10_intensity={candidates[name]['dome_log10_intensity']:.4f} mirror_luma={luma:.4f} photo={PHOTO_MIRROR_LUMA:.4f} relative_error={(luma - PHOTO_MIRROR_LUMA) / PHOTO_MIRROR_LUMA:+.4f}", flush=True)


if DOME_EXPOSURE == "search" or SOURCE_RUN is not None:
    print(f"[DOME MATCH] skipped; dome_exposure={DOME_EXPOSURE} source_run={SOURCE_RUN.name if SOURCE_RUN else 'none'} photo_mirror_luma={PHOTO_MIRROR_LUMA:.4f}")
else:
    stage = report.start("DOME MATCH", photo_mirror_luma=round(PHOTO_MIRROR_LUMA, 4), ladder=",".join(str(v) for v in DOME_MATCH_LADDER), cct_k=DOME_MATCH_CCT_K, tolerance=DOME_MATCH_TOLERANCE, max_rounds=DOME_MATCH_MAX_ROUNDS)
    match_round(0, DOME_MATCH_LADDER)
    for round_index in tqdm(range(1, DOME_MATCH_MAX_ROUNDS + 1), desc="dome match rounds"):
        table = pd.DataFrame(MATCH_ROWS).sort_values("dome_log10_intensity")
        if not table["mirror_luma"].is_monotonic_increasing:
            raise RuntimeError(f"mirror luma does not rise with dome intensity, so it cannot be inverted: {table[['dome_log10_intensity', 'mirror_luma']].round(4).to_dict('records')}")
        if not table["mirror_luma"].iloc[0] <= PHOTO_MIRROR_LUMA <= table["mirror_luma"].iloc[-1]:
            raise ValueError(f"photograph mirror luma {PHOTO_MIRROR_LUMA:.4f} lies outside the ladder's {table['mirror_luma'].iloc[0]:.4f} to {table['mirror_luma'].iloc[-1]:.4f}; widen S2R_DOME_MATCH_LADDER")
        guess = float(np.interp(PHOTO_MIRROR_LUMA, table["mirror_luma"], table["dome_log10_intensity"]))
        match_round(round_index, [guess])
        error = abs(MATCH_ROWS[-1]["relative_error"])
        stage.step(round=f"{round_index}/{DOME_MATCH_MAX_ROUNDS}", log10_intensity=round(guess, 4), mirror_luma=round(MATCH_ROWS[-1]["mirror_luma"], 4), relative_error=round(MATCH_ROWS[-1]["relative_error"], 4), tolerance=DOME_MATCH_TOLERANCE)
        if error <= DOME_MATCH_TOLERANCE:
            break
    else:
        raise RuntimeError(f"dome match did not reach {DOME_MATCH_TOLERANCE} in {DOME_MATCH_MAX_ROUNDS} rounds; last relative error {MATCH_ROWS[-1]['relative_error']:+.4f}")
    FIXED_LIGHTING = {"dome_log10_intensity": guess}
    DOME_MATCH = {"log10_intensity": guess, "mirror_luma": MATCH_ROWS[-1]["mirror_luma"], "relative_error": MATCH_ROWS[-1]["relative_error"], "renders": len(MATCH_ROWS)}
    MATCH_PATH = RUN.dir("tables") / "dome_match.csv"
    pd.DataFrame(MATCH_ROWS).to_csv(MATCH_PATH, index=False)
    RUN.register(MATCH_PATH, role="table")
    display(pd.DataFrame(MATCH_ROWS).drop(columns=["rgb_path"]).round(4))
    stage.done("MEASURED", log10_intensity=round(guess, 4), intensity=round(10 ** guess, 2), mirror_luma=round(DOME_MATCH["mirror_luma"], 4), photo_mirror_luma=round(PHOTO_MIRROR_LUMA, 4), relative_error=round(DOME_MATCH["relative_error"], 4), renders=len(MATCH_ROWS), table=str(MATCH_PATH))

# %% [markdown]
# ### 7.8 Cross-Entropy Search
#
# Every generation samples its population around the current mean in the unit cube, seeded from the project seed plus the generation index, with the mean itself as candidate zero. Generation zero also renders the release preset and a repeat of its mean in the same launch, which are the before-search baseline and the noise floor. The elite fraction updates the mean and spread. Renders and embeddings are cached, so a rerun replays finished generations from disk.

# %%
# run the seeded lighting search, one launch per generation
SAMPLER.set_phase("lighting_search")
if SOURCE_RUN is not None:
    SEARCH = pd.read_parquet(SOURCE_RUN / "tables" / "lighting_search.parquet")
    BASELINE = json.loads((SOURCE_RUN / "reports" / "baseline.json").read_text(encoding="utf-8"))
    # a source run from before the colour term is scored here from its own saved renders
    if "score" not in SEARCH.columns:
        colours = [mirror_colour(rgb_of(path), path) for path in tqdm(SEARCH["rgb_path"], desc="source colour")]
        SEARCH["g_over_r"], SEARCH["b_over_r"], SEARCH["colour_distance"] = [c["g_over_r"] for c in colours], [c["b_over_r"] for c in colours], [colour_distance(c) for c in colours]
    first_mean = SEARCH[(SEARCH["generation"] == 0) & SEARCH["is_mean"]].iloc[0]
    SCORE_REFERENCE = (float(first_mean["cosine_distance"]), float(first_mean["colour_distance"]))
    SEARCH["score"] = [search_score(c, d, SCORE_REFERENCE) for c, d in zip(SEARCH["cosine_distance"], SEARCH["colour_distance"], strict=True)]
    SEARCH_PATH = RUN.dir("tables") / "lighting_search.parquet"
    SEARCH.to_parquet(SEARCH_PATH, index=False)
    RUN.register(SEARCH_PATH, role="table")
    BASELINE_PATH = RUN.write_json(RUN.dir("reports") / "baseline.json", {**BASELINE, "source_run": str(SOURCE_RUN)}, role="report")
    print(f"[SEARCH reused] source={SOURCE_RUN.name} candidates={len(SEARCH)} best={SEARCH['cosine_distance'].min():.5f} release={BASELINE['release_cosine']:.5f} table={SEARCH_PATH}")
else:
    stage = report.start("SEARCH", generations=GENERATIONS, population=POPULATION, elite_fraction=ELITE_FRACTION, init_std=INIT_STD, min_std=MIN_STD, smoothing=SMOOTHING)
    MEAN = np.full(len(PARAM_NAMES), 0.5)
    STD = np.full(len(PARAM_NAMES), INIT_STD)
    ELITES = max(1, int(round(ELITE_FRACTION * POPULATION)))
    ROWS, BASELINE = [], {}
    progress = tqdm(range(GENERATIONS), desc="lighting generations")
    for generation in progress:
        rng = np.random.default_rng(run.PROJECT_SEED + generation)
        units = np.vstack([MEAN, np.clip(MEAN + STD * rng.standard_normal((POPULATION - 1, len(PARAM_NAMES))), 0.0, 1.0)])
        names = [f"g{generation:02d}_c{i:02d}" for i in range(POPULATION)]
        candidates = {name: to_physical(unit) for name, unit in zip(names, units, strict=True)}
        lighting_layer = write_lighting_layer(RUN.dir("stages") / f"lighting_g{generation:02d}.usda", candidates)
        stage_path = write_wrapper(RUN.dir("stages") / f"stage_g{generation:02d}.usda", lighting_layer)
        views = [view(name, name, EXIF_EXPOSURE_S) for name in names]
        if generation == 0:
            views = [view("g00_release", "release", RELEASE_EXPOSURE_S), *views, view("g00_c00_repeat", names[0], EXIF_EXPOSURE_S)]
        t0 = time.perf_counter()
        frames = render_generation(generation, views, stage_path)
        FRAMES.update(frames)
        embeddings = embed(f"g{generation:02d}", [{"key": v["name"], "path": str(frames[v["name"]]["rgb_path"])} for v in views])
        cosine, l2 = distances(PHOTO_EMBEDDING, np.vstack([embeddings[v["name"]] for v in views]))
        by_view = {v["name"]: (c, d) for v, c, d in zip(views, cosine, l2, strict=True)}
        colours = {v["name"]: mirror_colour(rgb_of(frames[v["name"]]["rgb_path"]), frames[v["name"]]["rgb_path"]) for v in views}
        if generation == 0:
            BASELINE = {"release_cosine": float(by_view["g00_release"][0]), "release_l2": float(by_view["g00_release"][1]), "release_colour_distance": colour_distance(colours["g00_release"]), "noise_floor_cosine": float(1.0 - np.dot(embeddings["g00_c00"], embeddings["g00_c00_repeat"]) / (np.linalg.norm(embeddings["g00_c00"]) * np.linalg.norm(embeddings["g00_c00_repeat"]))), "repeat_cosine": float(by_view["g00_c00_repeat"][0])}
            SCORE_REFERENCE = (float(by_view["g00_c00"][0]), colour_distance(colours["g00_c00"]))
        for index, (name, unit) in enumerate(zip(names, units, strict=True)):
            stats = frames[name]["rgb_stats"]
            colour = colours[name]
            ROWS.append({"generation": generation, "candidate": index, "view": name, "is_mean": index == 0, **{f"u_{k}": float(v) for k, v in zip(PARAM_NAMES, unit, strict=True)}, **candidates[name], "cosine_distance": float(by_view[name][0]), "l2_distance": float(by_view[name][1]), "g_over_r": colour["g_over_r"], "b_over_r": colour["b_over_r"], "colour_distance": colour_distance(colour), "score": search_score(float(by_view[name][0]), colour_distance(colour), SCORE_REFERENCE), "rgb_path": str(frames[name]["rgb_path"]), "rgb_mean": stats.get("mean"), "rgb_clipped_fraction": stats.get("clipped_fraction"), "view_total_s": frames[name]["view_total_s"], "capture_status": frames[name]["status"]})
        gen_rows = [r for r in ROWS if r["generation"] == generation]
        order = np.argsort([r["score"] for r in gen_rows])
        elite_units = units[order[:ELITES]]
        MEAN = (1 - SMOOTHING) * MEAN + SMOOTHING * elite_units.mean(0)
        STD = np.maximum((1 - SMOOTHING) * STD + SMOOTHING * elite_units.std(0), MIN_STD)
        best_so_far = min(r["cosine_distance"] for r in ROWS)
        progress.set_postfix(best=f"{best_so_far:.4f}", gen_min=f"{gen_rows[order[0]]['cosine_distance']:.4f}")
        stage.step(generation=f"{generation + 1}/{GENERATIONS}", gen_best_score=round(gen_rows[order[0]]["score"], 5), gen_best_colour=round(gen_rows[order[0]]["colour_distance"], 3), gen_min=round(min(r["cosine_distance"] for r in gen_rows), 5), gen_median=round(float(np.median([r["cosine_distance"] for r in gen_rows])), 5), mean_candidate=round(gen_rows[0]["cosine_distance"], 5), best_so_far=round(best_so_far, 5), mean_std=round(float(STD.mean()), 4), elapsed_s=round(time.perf_counter() - t0, 1))
    SEARCH = pd.DataFrame(ROWS)
    SEARCH_PATH = RUN.dir("tables") / "lighting_search.parquet"
    SEARCH.to_parquet(SEARCH_PATH, index=False)
    RUN.register(SEARCH_PATH, role="table")
    BASELINE_PATH = RUN.write_json(RUN.dir("reports") / "baseline.json", BASELINE, role="report")
    stage.done("MEASURED", candidates=len(SEARCH), best=round(float(SEARCH["cosine_distance"].min()), 5), **{k: round(v, 5) for k, v in BASELINE.items()}, table=str(SEARCH_PATH))

# %% [markdown]
# ### 7.9 Rendered Silhouette Check
#
# The release render's primary-mirror segmentation, closed and filled the same way as the photograph mask, is scored against it (S2R-02). This checks the fitted pose through the renderer itself, including occlusion by the parts the projection ignores, and cross-checks the renderer's focal length against the EXIF one.

# %%
# score the rendered mirror silhouette against the photograph mask
print(f"[SILHOUETTE start] view=g00_release class={MIRROR_CLASS} close_radius_px={MASK_CLOSE_RADIUS} floor={MIN_RENDER_IOU}")
release = FRAMES["g00_release"]
labels = json.loads(release["labels_path"].read_text(encoding="utf-8"))["annotators"]["semantic_segmentation"]["idToLabels"]
mirror_ids = [int(k) for k, v in labels.items() if v.get("class") == MIRROR_CLASS]
semantic = cp.asarray(np.load(release["semantic_path"]))
RENDER_MASK = fill_holes_device(close_device(cp.isin(semantic, cp.asarray(mirror_ids)), MASK_CLOSE_RADIUS))
RENDER_IOU = iou_device(RENDER_MASK, PHOTO_MASK)
PROJECTION_VS_RENDER_IOU = iou_device(RENDER_MASK, FIT_MASK)
renderer_fx = release["intrinsics"].get("fx")
FX_RELATIVE = abs(float(renderer_fx) - FOCAL_PX) / FOCAL_PX if renderer_fx else float("nan")
print(f"[SILHOUETTE] mirror_ids={mirror_ids} render_vs_photo_iou={RENDER_IOU:.4f} floor={MIN_RENDER_IOU} projection_vs_render_iou={PROJECTION_VS_RENDER_IOU:.4f} renderer_fx={renderer_fx} exif_fx={FOCAL_PX:.2f} fx_relative={FX_RELATIVE:.2e} pass={RENDER_IOU >= MIN_RENDER_IOU}")

# %% [markdown]
# ## 8. Results
#
# ### 8.1 Convergence Of The Embedding Distance
#
# The left panel tracks the best distance found so far, each generation's minimum and median, and the mean candidate, against the release preset's distance and the repeat-render noise floor. The right panel shows every candidate's distance in evaluation order.

# %%
# plot the convergence of the cosine distance
print(f"[FIGURE convergence start] candidates={len(SEARCH)} generations={GENERATIONS} out={RUN.dir('figures') / 'embedding_convergence.png'}")
SAMPLER.set_phase("results")
by_gen = SEARCH.groupby("generation")["cosine_distance"].agg(["min", "median"])
mean_track = SEARCH[SEARCH["is_mean"]].set_index("generation")["cosine_distance"]
best_track = by_gen["min"].cummin()
BEST = SEARCH.loc[SEARCH["score"].idxmin()]
print(f"[BEST pick] view={BEST['view']} score={BEST['score']:.5f} cosine={BEST['cosine_distance']:.5f} colour_distance={BEST['colour_distance']:.3f} colour_weight={COLOUR_WEIGHT} cosine_argmin={SEARCH.loc[SEARCH['cosine_distance'].idxmin(), 'view']}")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(best_track.index, best_track.values, marker="o", label="best so far")
axes[0].plot(by_gen.index, by_gen["min"], marker=".", alpha=0.7, label="generation minimum")
axes[0].plot(by_gen.index, by_gen["median"], marker=".", alpha=0.7, label="generation median")
axes[0].plot(mean_track.index, mean_track.values, marker="s", alpha=0.7, label="mean candidate")
axes[0].axhline(BASELINE["release_cosine"], color="tab:red", linestyle="--", label="release preset")
axes[0].fill_between(best_track.index, best_track.values - BASELINE["noise_floor_cosine"], best_track.values + BASELINE["noise_floor_cosine"], color="tab:blue", alpha=0.15, label="noise floor about best")
axes[0].set_xlabel("generation")
axes[0].set_ylabel("cosine distance to photograph")
axes[0].set_title("Embedding distance convergence")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)
axes[1].scatter(np.arange(len(SEARCH)), SEARCH["cosine_distance"], c=SEARCH["generation"], cmap="viridis", s=14)
axes[1].plot(np.arange(len(SEARCH)), SEARCH["cosine_distance"].cummin(), color="black", label="running best")
axes[1].axhline(BASELINE["release_cosine"], color="tab:red", linestyle="--", label="release preset")
axes[1].set_xlabel("evaluation")
axes[1].set_ylabel("cosine distance to photograph")
axes[1].set_title("Every candidate")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)
fig.tight_layout()
FIGURE_CONVERGENCE = figures.publish(fig, RUN.dir("figures") / "embedding_convergence.png", subject="cosine distance between the photograph's and each render's ResNet-50 embedding across the lighting search, against the release preset and the noise floor", sidecar={"best_so_far": best_track.round(6).to_dict(), "generation_min": by_gen["min"].round(6).to_dict(), "generation_median": by_gen["median"].round(6).to_dict(), "mean_candidate": mean_track.round(6).to_dict(), **BASELINE, "best_view": BEST["view"], "best_cosine": float(BEST["cosine_distance"]), "table": str(SEARCH_PATH)})
print(f"[FIGURE convergence] path={FIGURE_CONVERGENCE} release={BASELINE['release_cosine']:.5f} best={BEST['cosine_distance']:.5f} floor={BASELINE['noise_floor_cosine']:.5f}")

# %% [markdown]
# ### 8.2 Search Trajectory
#
# The mean of the search per generation in physical units, so a reader sees which lighting choices the distance settled on and which stayed loose.

# %%
# plot the search mean per generation for every lighting parameter
stage = report.start("TRAJECTORY", parameters=len(PARAM_NAMES), generations=GENERATIONS)
mean_rows = SEARCH[SEARCH["is_mean"]].set_index("generation")
# one panel per searched parameter, four to a row
traj_cols = min(4, len(PARAM_NAMES))
traj_rows = math.ceil(len(PARAM_NAMES) / traj_cols)
fig, axes = plt.subplots(traj_rows, traj_cols, figsize=(4 * traj_cols, 3.25 * traj_rows), squeeze=False)
for axis, name in zip(axes.ravel(), PARAM_NAMES, strict=False):
    axis.scatter(SEARCH["generation"], SEARCH[name], s=8, alpha=0.3, color="tab:gray")
    axis.plot(mean_rows.index, mean_rows[name], marker="o")
    axis.axhline(BEST[name], color="tab:green", linestyle=":")
    axis.set_title(name, fontsize=9)
    axis.set_xlabel("generation", fontsize=8)
    axis.grid(alpha=0.3)
    stage.step(parameter=name, mean_last=round(float(mean_rows[name].iloc[-1]), 4), best=round(float(BEST[name]), 4))
for axis in axes.ravel()[len(PARAM_NAMES):]:
    axis.axis("off")
fig.tight_layout()
FIGURE_TRAJECTORY = figures.publish(fig, RUN.dir("figures") / "search_trajectory.png", subject="every candidate's lighting parameters by generation, the search mean, and the best candidate's value dotted", sidecar={"mean": mean_rows[PARAM_NAMES].round(4).to_dict(), "best": BEST[PARAM_NAMES].to_dict()})
stage.done("MEASURED", figure=str(FIGURE_TRAJECTORY))

# %% [markdown]
# ### 8.3 Best Match
#
# The photograph, the release preset from the fitted camera, and the closest render the search found, each labelled with its distance.

# %%
# show the photograph beside the release render and the best render
print(f"[BEST start] view={BEST['view']} release_view=g00_release out={RUN.dir('figures') / 'best_match.png'}")
BEST_RGB = rgb_of(BEST["rgb_path"])
RELEASE_RGB = rgb_of(FRAMES["g00_release"]["rgb_path"])
# the mirror region adds a second row with each frame as the network receives it
BEST_ROWS = [(PHOTO_RGB, RELEASE_RGB, BEST_RGB)] + ([tuple(network_view(i) for i in (PHOTO_RGB, RELEASE_RGB, BEST_RGB))] if EMBED_REGION == "mirror" else [])
fig, axes = plt.subplots(len(BEST_ROWS), 3, figsize=(16, 8.5 * len(BEST_ROWS)), squeeze=False)
for row, images in zip(axes, BEST_ROWS, strict=True):
    for axis, image, title in zip(row, images, ("Photograph", f"Release {RELEASE_PRESET}, cosine {BASELINE['release_cosine']:.4f}", f"Best {BEST['view']}, cosine {BEST['cosine_distance']:.4f}"), strict=True):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
fig.tight_layout()
FIGURE_BEST = figures.publish(fig, RUN.dir("figures") / "best_match.png", subject="the photograph, the release preset rendered from the fitted camera, and the render with the smallest embedding distance", sidecar={"best": {k: (v.item() if hasattr(v, "item") else v) for k, v in BEST.to_dict().items()}, **BASELINE, "camera": {"eye": FIT_EYE.tolist(), "look_at": FIT_LOOK.tolist(), "up": FIT_UP.tolist(), **CAMERA_SPEC}, "total_spp": TOTAL_SPP, "scene": str(SCENE_PATH), "run_id": RUN.run_id})
BEST_PNG = RUN.dir("figures") / "best_render.png"
Image.fromarray(BEST_RGB).save(BEST_PNG)
RUN.register(BEST_PNG, role="figure")
print(f"[BEST] view={BEST['view']} cosine={BEST['cosine_distance']:.5f} l2={BEST['l2_distance']:.3f} png={BEST_PNG} sha256={run.sha256_file(BEST_PNG)[:16]}")

# %% [markdown]
# #### 8.3.1 Best Render At Full Resolution

# %%
# display the best render at its native resolution with its lighting
display(Image.open(BEST_PNG))
display(pd.DataFrame([{name: BEST[name] for name in PARAM_NAMES} | {"dome_intensity": 10 ** BEST["dome_log10_intensity"], **({"key_intensity": 10 ** BEST["key_log10_intensity"]} if "key_log10_intensity" in PARAM_NAMES else {}), "cosine_distance": BEST["cosine_distance"], "l2_distance": BEST["l2_distance"]}]).T.rename(columns={0: "best"}))
BEST_MIRROR_LUMA = mirror_luma(BEST_RGB, BEST["rgb_path"])
print(f"[BEST luma] best_mirror_luma={BEST_MIRROR_LUMA:.4f} photo_mirror_luma={PHOTO_MIRROR_LUMA:.4f} relative_error={(BEST_MIRROR_LUMA - PHOTO_MIRROR_LUMA) / PHOTO_MIRROR_LUMA:+.4f} dome_exposure={DOME_EXPOSURE}")
print(f"[BEST render] px={BEST_RGB.shape[1]}x{BEST_RGB.shape[0]} mean_rgb={','.join(f'{v:.1f}' for v in BEST_RGB.reshape(-1, 3).mean(0))} clipped_fraction={BEST['rgb_clipped_fraction']}")

# %% [markdown]
# ### 8.4 Dome Intensity Sweep
#
# The best lighting is rendered again at a ladder of dome intensities around its own, with colour temperature, camera, exposure and the measured gold held, so brightness can be judged by eye against the photograph. Each render reports the mirror's median luma, its green and blue to red ratios and clipped fraction inside the photograph mask, and its embedding distance. The sweep is a diagnostic: it changes neither the best lighting nor the gold search. `S2R_DOME_SWEEP_OFFSETS` sets the offsets in log10 intensity; empty skips it.

# %%
# render the best lighting across dome intensities and measure the mirror in each
SAMPLER.set_phase("dome_sweep")
SWEEP_ROWS = []
if not DOME_SWEEP_OFFSETS:
    print(f"[DOME SWEEP] skipped; S2R_DOME_SWEEP_OFFSETS empty photo_g_over_r={PHOTO_COLOUR['g_over_r']:.4f} photo_b_over_r={PHOTO_COLOUR['b_over_r']:.4f}")
else:
    stage = report.start("DOME SWEEP", base_view=BEST["view"], base_log10_intensity=round(float(BEST["dome_log10_intensity"]), 4), offsets=",".join(str(v) for v in DOME_SWEEP_OFFSETS), photo_mirror_luma=round(PHOTO_MIRROR_LUMA, 4), photo_g_over_r=round(PHOTO_COLOUR["g_over_r"], 4), photo_b_over_r=round(PHOTO_COLOUR["b_over_r"], 4))
    base = {name: float(BEST[name]) for name in dict.fromkeys(["dome_log10_intensity", *PARAM_NAMES])}
    names = [f"s00_o{i:02d}" for i in range(len(DOME_SWEEP_OFFSETS))]
    candidates = {name: base | {"dome_log10_intensity": base["dome_log10_intensity"] + offset} for name, offset in zip(names, DOME_SWEEP_OFFSETS, strict=True)}
    layer = write_lighting_layer(RUN.dir("stages") / "lighting_s00.usda", candidates)
    t0 = time.perf_counter()
    frames = render_generation(300, [view(name, name, EXIF_EXPOSURE_S) for name in names], write_wrapper(RUN.dir("stages") / "stage_s00.usda", layer))
    embeddings = embed("s00", [{"key": name, "path": str(frames[name]["rgb_path"])} for name in names])
    cosine, l2 = distances(PHOTO_EMBEDDING, np.vstack([embeddings[name] for name in names]))
    for name, offset, c, d in tqdm(list(zip(names, DOME_SWEEP_OFFSETS, cosine, l2, strict=True)), desc="dome sweep renders"):
        rgb = rgb_of(frames[name]["rgb_path"])
        colour = mirror_colour(rgb, frames[name]["rgb_path"])
        row = {"view": name, "offset_log10": offset, "dome_log10_intensity": candidates[name]["dome_log10_intensity"], "dome_cct_k": candidates[name]["dome_cct_k"], "mirror_luma": mirror_luma(rgb, frames[name]["rgb_path"]), **colour, "colour_distance": colour_distance(colour), "cosine_distance": float(c), "l2_distance": float(d), "rgb_path": str(frames[name]["rgb_path"]), "capture_status": frames[name]["status"]}
        SWEEP_ROWS.append(row)
        print(f"[DOME SWEEP render] view={name} offset={offset:+.2f} log10_intensity={row['dome_log10_intensity']:.4f} mirror_luma={row['mirror_luma']:.4f} photo={PHOTO_MIRROR_LUMA:.4f} g_over_r={row['g_over_r']:.4f} photo={PHOTO_COLOUR['g_over_r']:.4f} b_over_r={row['b_over_r']:.4f} photo={PHOTO_COLOUR['b_over_r']:.4f} clipped={row['clipped_fraction']:.4f} cosine={row['cosine_distance']:.5f}", flush=True)
    SWEEP = pd.DataFrame(SWEEP_ROWS)
    SWEEP_PATH = RUN.dir("tables") / "dome_sweep.csv"
    SWEEP.to_csv(SWEEP_PATH, index=False)
    RUN.register(SWEEP_PATH, role="table")
    display(SWEEP.drop(columns=["rgb_path"]).round(4))
    stage.done("MEASURED", renders=len(SWEEP), elapsed_s=round(time.perf_counter() - t0, 1), luma_range=f"{SWEEP['mirror_luma'].min():.4f}..{SWEEP['mirror_luma'].max():.4f}", g_over_r_range=f"{SWEEP['g_over_r'].min():.4f}..{SWEEP['g_over_r'].max():.4f}", table=str(SWEEP_PATH))

# %% [markdown]
# #### 8.4.1 Sweep Against The Photograph

# %%
# show the photograph beside every sweep render as the network sees it, and the mirror measures against intensity
if SWEEP_ROWS:
    print(f"[DOME SWEEP figure start] renders={len(SWEEP)} out={RUN.dir('figures') / 'dome_sweep.png'}")
    panels = [("Photograph", PHOTO_RGB, PHOTO_MIRROR_LUMA, PHOTO_COLOUR["g_over_r"])] + [(f"log10 {r.dome_log10_intensity:.2f} ({r.offset_log10:+.2f})", rgb_of(r.rgb_path), r.mirror_luma, r.g_over_r) for r in SWEEP.itertuples()]
    columns = min(4, len(panels))
    image_rows = -(-len(panels) // columns)
    fig = plt.figure(figsize=(4.5 * columns, 5.2 * image_rows + 4.5))
    grid = fig.add_gridspec(image_rows + 1, columns, height_ratios=[5.2] * image_rows + [4.5])
    for index, (title, image, luma, g_over_r) in enumerate(panels):
        axis = fig.add_subplot(grid[index // columns, index % columns])
        axis.imshow(network_view(image))
        axis.set_title(f"{title}\nluma {luma:.3f}, G/R {g_over_r:.3f}", fontsize=10)
        axis.axis("off")
    axis = fig.add_subplot(grid[image_rows, :])
    for column, label, colour, photo_value in (("mirror_luma", "median luma", "#76b900", PHOTO_MIRROR_LUMA), ("g_over_r", "G/R", "#d4a017", PHOTO_COLOUR["g_over_r"]), ("b_over_r", "B/R", "#3b78c2", PHOTO_COLOUR["b_over_r"]), ("clipped_fraction", "clipped", "#b0413e", PHOTO_COLOUR["clipped_fraction"])):
        axis.plot(SWEEP["dome_log10_intensity"], SWEEP[column], marker="o", color=colour, label=f"render {label}")
        axis.axhline(photo_value, color=colour, linestyle="--", linewidth=1, label=f"photo {label}")
    axis.axvline(float(BEST["dome_log10_intensity"]), color="#3a3a3a", linestyle=":", label="best lighting")
    axis.set_xlabel("dome log10 intensity")
    axis.set_ylabel("inside the mirror mask")
    axis.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    FIGURE_SWEEP = figures.publish(fig, RUN.dir("figures") / "dome_sweep.png", subject="the photograph and the best lighting at each swept dome intensity as the network sees them, with mirror luma, colour ratios and clipping against intensity", sidecar={"base_view": BEST["view"], "photo": {"mirror_luma": PHOTO_MIRROR_LUMA, **PHOTO_COLOUR}, "sweep": SWEEP.drop(columns=["rgb_path"]).to_dict("records"), "run_id": RUN.run_id})
    print(f"[DOME SWEEP figure] path={FIGURE_SWEEP} panels={len(panels)}")
else:
    print("[DOME SWEEP figure] skipped; no sweep renders")

# %% [markdown]
# ## 9. Gold Material Search
#
# ### 9.1 Measured Gold & Candidate Variants
#
# The lighting is fixed at the best candidate of section 7 and only the gold coating varies. The coating's shader parameters are authored inside the material's own `materialModel` variant set, which outranks any variant on `/World`, so each candidate is a new variant of that same set, selected per view as an auxiliary variant. The search starts at the published measured values, so its first candidate reproduces the best lighting render, and the difference between the two distances is printed as a reproduction check. Colour is parameterised as a brightness and two channel ratios to red, which keeps the hue search separate from the reflectance search.

# %%
# read the measured gold, map it into the search cube and define the material variant author
SAMPLER.set_phase("material_setup")
measured_shader = SCENE_STAGE.GetPrimAtPath(f"{MATERIAL_PRIM}/{MATERIAL_SHADER}")
MEASURED_COLOR = np.array(measured_shader.GetAttribute("inputs:diffuse_color_constant").Get(), dtype=float)
MEASURED_MATERIAL = {"gold_value": float(MEASURED_COLOR.max()), "gold_green_ratio": float(MEASURED_COLOR[1] / MEASURED_COLOR[0]), "gold_blue_ratio": float(MEASURED_COLOR[2] / MEASURED_COLOR[0]), "gold_roughness": float(measured_shader.GetAttribute("inputs:reflection_roughness_constant").Get()), "gold_metallic": float(measured_shader.GetAttribute("inputs:metallic_constant").Get())}
BEST_LIGHTING = {name: float(BEST[name]) for name in dict.fromkeys(["dome_log10_intensity", *PARAM_NAMES])}
# the colour match fixes some gold inputs before the search; the search spans the rest
FIXED_MATERIAL: dict[str, float] = {}
MAT_SEARCH_NAMES = list(MAT_NAMES)


def search_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of the gold inputs the search currently spans."""
    return np.array([MAT_BOUNDS[n][0] for n in MAT_SEARCH_NAMES]), np.array([MAT_BOUNDS[n][1] for n in MAT_SEARCH_NAMES])


def unit_of(material: dict[str, float]) -> np.ndarray:
    """A gold's position in the unit cube of the searched inputs."""
    lows, highs = search_bounds()
    return np.clip((np.array([material[n] for n in MAT_SEARCH_NAMES]) - lows) / (highs - lows), 0.0, 1.0)


def to_material(unit: np.ndarray) -> dict[str, float]:
    """Map a unit-cube point onto the searched gold bounds, plus every input fixed before the search."""
    lows, highs = search_bounds()
    values = lows + np.clip(unit, 0.0, 1.0) * (highs - lows)
    return dict(zip(MAT_SEARCH_NAMES, (float(v) for v in values), strict=True)) | FIXED_MATERIAL


MEASURED_UNIT = unit_of(MEASURED_MATERIAL)


def gold_color(material: dict[str, float]) -> tuple[float, float, float]:
    """Linear RGB of the coating from brightness and channel ratios."""
    return (material["gold_value"], material["gold_value"] * material["gold_green_ratio"], material["gold_value"] * material["gold_blue_ratio"])


def write_material_layer(path: Path, candidates: dict[str, dict[str, float]]) -> Path:
    """Author one materialModel variant per candidate on the gold material, each a full OmniPBR shader."""
    layer = Sdf.Layer.CreateAnonymous(".usda")
    stage_ = Usd.Stage.Open(layer)
    stage_.SetDefaultPrim(stage_.OverridePrim("/World"))
    material_prim = stage_.OverridePrim(MATERIAL_PRIM)
    vset = material_prim.GetVariantSets().AddVariantSet(MATERIAL_VARIANT_SET)
    for name, material in candidates.items():
        vset.AddVariant(name)
        vset.SetVariantSelection(name)
        with vset.GetVariantEditContext():
            shader = UsdShade.Shader.Define(stage_, f"{MATERIAL_PRIM}/{MATERIAL_SHADER}")
            shader.SetSourceAsset(measured_shader.GetAttribute("info:mdl:sourceAsset").Get(), "mdl")
            shader.SetSourceAssetSubIdentifier(measured_shader.GetAttribute("info:mdl:sourceAsset:subIdentifier").Get(), "mdl")
            shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*gold_color(material)))
            shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(material["gold_metallic"])
            shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(material["gold_roughness"])
            UsdShade.Material(stage_.GetPrimAtPath(MATERIAL_PRIM)).CreateSurfaceOutput("mdl").ConnectToSource(shader.CreateOutput("out", Sdf.ValueTypeNames.Token))
    layer.Export(str(path))
    return path


def material_view(name: str) -> dict:
    """A view through the fitted camera under the best lighting with one gold candidate selected."""
    return {**view(name, "best_lighting", EXIF_EXPOSURE_S), "auxiliary_variants": [{"prim": MATERIAL_PRIM, "set": MATERIAL_VARIANT_SET, "selection": name}]}


MATERIAL_LIGHTING_LAYER = write_lighting_layer(RUN.dir("stages") / "lighting_best.usda", {"best_lighting": BEST_LIGHTING})
display(pd.DataFrame([MEASURED_MATERIAL | {"source": f"{MATERIAL_PRIM}/{MATERIAL_SHADER}"}]).T.rename(columns={0: "measured"}))
report.defined("MATERIAL SETUP", measured_color=np.round(MEASURED_COLOR, 4).tolist(), measured_unit=np.round(MEASURED_UNIT, 3).tolist(), lighting=BEST["view"], lighting_layer=str(MATERIAL_LIGHTING_LAYER))

# %% [markdown]
# #### 9.1.1 Reference Gold From Another Photograph
#
# A run that names `S2R_GOLD_REFERENCE_RUN` renders the best gold of that finished full run beside the measured gold, under this run's own best lighting, in the first gold generation. The reference was tuned to a different photograph, so its distance here against the measured gold tests whether that tuning transfers or was fitted to one photograph's colour rendering. The reference is accepted only from a full run that passed every criterion on the same scene version.

# %%
# load and verify the reference gold, when one is named
REFERENCE_RUN = Path(GOLD_REFERENCE) if GOLD_REFERENCE else None
REFERENCE_MATERIAL = {}
if REFERENCE_RUN is None:
    print("[GOLD REFERENCE] none; the gold search runs without a held-out comparison")
else:
    stage = report.start("GOLD REFERENCE", run=str(REFERENCE_RUN))
    reference_summary = json.loads((REFERENCE_RUN / "reports" / "run_summary.json").read_text(encoding="utf-8"))
    reference_search = pd.read_parquet(REFERENCE_RUN / "tables" / "material_search.parquet")
    reference_best = reference_search.loc[reference_search["cosine_distance"].idxmin()]
    reference_checks = {
        "run_mode_full": reference_summary["run_mode"] == "full",
        "acceptance_all": reference_summary["acceptance_passed"] == reference_summary["acceptance_total"],
        "scene_manifest": reference_summary["scene_manifest_sha256"] == SCENE_PUBLICATION["manifest_sha256"],
        "best_view": reference_best["view"] == reference_summary["material_best_view"],
        "different_photo": reference_summary["photo_sha256"] != PHOTO_SHA256,
        "same_embed_region": reference_summary.get("embed_region", "frame") == EMBED_REGION,
        "same_lighting_rig": reference_summary.get("lighting_rig", "dome_key") == LIGHTING_RIG,
        "same_dome_exposure": reference_summary.get("dome_exposure", "search") == DOME_EXPOSURE,
        "same_gold_colour": reference_summary.get("gold_colour", "search") == GOLD_COLOUR,
        "same_colour_region": reference_summary.get("colour_region", "outline") == COLOUR_REGION,
        "same_gold_embed_fill": reference_summary.get("gold_embed_fill", "none") == GOLD_EMBED_FILL,
    }
    for check, ok in reference_checks.items():
        stage.step(check=check, ok=ok)
    if not all(reference_checks.values()):
        raise ValueError(f"gold reference {REFERENCE_RUN} does not qualify: {reference_checks}")
    REFERENCE_MATERIAL = {name: float(reference_best[name]) for name in MAT_NAMES}
    display(pd.DataFrame([{"parameter": n, "measured": MEASURED_MATERIAL[n], "reference": REFERENCE_MATERIAL[n]} for n in MAT_NAMES]).round(4))
    stage.done("VALIDATED", run_id=reference_summary["run_id"], job=reference_summary["slurm_job_id"], view=reference_best["view"], reference_photo=reference_summary["photo_sha256"][:16], cosine_on_its_photo=round(float(reference_best["cosine_distance"]), 5), color=tuple(round(c, 4) for c in gold_color(REFERENCE_MATERIAL)))

# %% [markdown]
# ### 9.2 Composition Check
#
# A candidate variant must reach the composed shader, which the release scene authors inside its own `mdl` variant. One wrapper is opened on the host and the composed roughness is read back for the measured selection and for a probe candidate before any render is spent.

# %%
# verify that a candidate variant reaches the composed shader
stage = report.start("MATERIAL COMPOSITION", prim=MATERIAL_PRIM, variant_set=MATERIAL_VARIANT_SET, shader=MATERIAL_SHADER)
probe_material = to_material(np.full(len(MAT_NAMES), 0.5))
probe_layer = write_material_layer(RUN.dir("stages") / "material_probe.usda", {"probe": probe_material})
probe_stage = Usd.Stage.Open(str(write_wrapper(RUN.dir("stages") / "stage_material_probe.usda", MATERIAL_LIGHTING_LAYER, (probe_layer,))))
probe_stage.SetEditTarget(probe_stage.GetSessionLayer())
probe_set = probe_stage.GetPrimAtPath(MATERIAL_PRIM).GetVariantSets().GetVariantSet(MATERIAL_VARIANT_SET)
composed = {}
for selection in ("mdl", "probe"):
    probe_set.SetVariantSelection(selection)
    composed[selection] = float(probe_stage.GetPrimAtPath(f"{MATERIAL_PRIM}/{MATERIAL_SHADER}").GetAttribute("inputs:reflection_roughness_constant").Get())
    stage.step(selection=selection, composed_roughness=round(composed[selection], 4))
COMPOSITION_OK = abs(composed["probe"] - probe_material["gold_roughness"]) < 1e-6 and abs(composed["mdl"] - MEASURED_MATERIAL["gold_roughness"]) < 1e-6
if not COMPOSITION_OK:
    raise RuntimeError(f"material candidate variants do not reach the composed shader: {composed}")
stage.done("VALIDATED", mdl=round(composed["mdl"], 4), expected_mdl=round(MEASURED_MATERIAL["gold_roughness"], 4), probe=round(composed["probe"], 4), expected_probe=round(probe_material["gold_roughness"], 4))

# %% [markdown]
# ### 9.3 Colour Source Check
#
# The rendered mirror's colour is the dome's colour reflected by the coating and then display-encoded. A neutral mirror (the measured gold with its green and blue ratios set to one, so its colour is white) is rendered beside the measured gold under the best lighting. The neutral render isolates the dome and the display transform; dividing the measured gold's linear-light ratios by the neutral's gives the coating ratios the renderer actually applied, which are compared with the authored ones. A transfer near one means the coating colour alone sets the mirror's hue and nothing else in the scene adds colour. Dividing the photograph's linear-light ratios by the neutral's gives the coating ratios the photograph implies under this lighting. Linear light here is the sRGB decode of the display values, so it equals scene-linear only where the tone mapper is close to identity. With `S2R_GOLD_COLOUR=photo_match` the ratio ladder of the next section renders in the same launch.

# %%
# render a neutral mirror and the measured gold under the best lighting and split the mirror colour into dome and coating
SAMPLER.set_phase("colour_source")
COLOUR_ROWS = []


def colour_round(generation: int, label: str, materials: dict[str, dict[str, float]], phase: str) -> dict[str, dict]:
    """Render one launch of gold variants under the best lighting and record each mirror's colour, luma and errors against the photograph."""
    layer = write_material_layer(RUN.dir("stages") / f"material_{label}.usda", materials)
    frames = render_generation(generation, [material_view(name) for name in materials], write_wrapper(RUN.dir("stages") / f"stage_{label}.usda", MATERIAL_LIGHTING_LAYER, (layer,)))
    FRAMES.update(frames)
    rows = {}
    for name, material in tqdm(materials.items(), total=len(materials), desc=f"colour {label}"):
        rgb = rgb_of(frames[name]["rgb_path"])
        colour, luma = mirror_colour(rgb, frames[name]["rgb_path"]), mirror_luma(rgb, frames[name]["rgb_path"])
        row = {"phase": phase, "launch": label, "view": name, **material, "mirror_luma": luma, **colour, "colour_distance": colour_distance(colour), "g_error": (colour["g_over_r"] - PHOTO_COLOUR["g_over_r"]) / PHOTO_COLOUR["g_over_r"], "b_error": (colour["b_over_r"] - PHOTO_COLOUR["b_over_r"]) / PHOTO_COLOUR["b_over_r"], "luma_error": (luma - PHOTO_MIRROR_LUMA) / PHOTO_MIRROR_LUMA, "rgb_path": str(frames[name]["rgb_path"]), "capture_status": frames[name]["status"]}
        COLOUR_ROWS.append(row)
        rows[name] = row
        print(f"[COLOUR render] phase={phase} view={name} value={material['gold_value']:.4f} green_ratio={material['gold_green_ratio']:.4f} blue_ratio={material['gold_blue_ratio']:.4f} g_over_r={colour['g_over_r']:.4f} photo={PHOTO_COLOUR['g_over_r']:.4f} b_over_r={colour['b_over_r']:.4f} photo={PHOTO_COLOUR['b_over_r']:.4f} luma={luma:.4f} photo={PHOTO_MIRROR_LUMA:.4f} colour_distance={row['colour_distance']:.3f} clipped={colour['clipped_fraction']:.4f}", flush=True)
    return rows


NEUTRAL_MATERIAL = MEASURED_MATERIAL | {"gold_green_ratio": 1.0, "gold_blue_ratio": 1.0}
RATIO_LADDER = {f"k00_l{i:02d}": MEASURED_MATERIAL | {"gold_green_ratio": MAT_BOUNDS["gold_green_ratio"][0] + f * (MAT_BOUNDS["gold_green_ratio"][1] - MAT_BOUNDS["gold_green_ratio"][0]), "gold_blue_ratio": MAT_BOUNDS["gold_blue_ratio"][0] + f * (MAT_BOUNDS["gold_blue_ratio"][1] - MAT_BOUNDS["gold_blue_ratio"][0])} for i, f in enumerate(GOLD_MATCH_LADDER)} if GOLD_COLOUR == "photo_match" else {}
stage = report.start("COLOUR SOURCE", lighting=BEST["view"], neutral_color=gold_color(NEUTRAL_MATERIAL), measured_color=tuple(round(c, 4) for c in gold_color(MEASURED_MATERIAL)), ladder_points=len(RATIO_LADDER))
t0 = time.perf_counter()
source_rows = colour_round(400, "k00", {"k00_neutral": NEUTRAL_MATERIAL, "k00_measured": MEASURED_MATERIAL, **RATIO_LADDER}, "source")
for name in RATIO_LADDER:
    source_rows[name]["phase"] = "ratio_ladder"
neutral, measured = source_rows["k00_neutral"], source_rows["k00_measured"]
COLOUR_SOURCE = {
    "dome_linear_g_over_r": neutral["linear_g_over_r"],
    "dome_linear_b_over_r": neutral["linear_b_over_r"],
    "coating_green_rendered": measured["linear_g_over_r"] / neutral["linear_g_over_r"],
    "coating_blue_rendered": measured["linear_b_over_r"] / neutral["linear_b_over_r"],
    "coating_green_authored": MEASURED_MATERIAL["gold_green_ratio"],
    "coating_blue_authored": MEASURED_MATERIAL["gold_blue_ratio"],
    "photo_implied_green": PHOTO_COLOUR["linear_g_over_r"] / neutral["linear_g_over_r"],
    "photo_implied_blue": PHOTO_COLOUR["linear_b_over_r"] / neutral["linear_b_over_r"],
    "measured_display_b_over_r": measured["b_over_r"],
    "measured_linear_b_over_r": measured["linear_b_over_r"],
}
COLOUR_SOURCE["green_transfer"] = COLOUR_SOURCE["coating_green_rendered"] / COLOUR_SOURCE["coating_green_authored"]
COLOUR_SOURCE["blue_transfer"] = COLOUR_SOURCE["coating_blue_rendered"] / COLOUR_SOURCE["coating_blue_authored"]
display(pd.DataFrame([COLOUR_SOURCE]).T.rename(columns={0: "value"}).round(4))
stage.done("MEASURED", dome_linear=f"{COLOUR_SOURCE['dome_linear_g_over_r']:.4f},{COLOUR_SOURCE['dome_linear_b_over_r']:.4f}", green_transfer=round(COLOUR_SOURCE["green_transfer"], 4), blue_transfer=round(COLOUR_SOURCE["blue_transfer"], 4), photo_implied=f"{COLOUR_SOURCE['photo_implied_green']:.4f},{COLOUR_SOURCE['photo_implied_blue']:.4f}", green_bounds=MAT_BOUNDS["gold_green_ratio"], blue_bounds=MAT_BOUNDS["gold_blue_ratio"], elapsed_s=round(time.perf_counter() - t0, 1))

# %% [markdown]
# ### 9.4 Gold Colour Match
#
# The embedding distance hardly responds to the mirror's hue, so the search cannot set the coating colour. With `S2R_GOLD_COLOUR=photo_match` it is set photometrically, as the dome intensity is in section 7.7. The green and blue ratios are rendered together on a ladder; because the red channel is fixed, the rendered G/R follows the green ratio alone and B/R the blue ratio alone, so each is interpolated against the photograph's mean mirror ratio on its own and confirmed by a render, refined until both land within `S2R_GOLD_MATCH_TOLERANCE`. A higher green ratio brightens the mirror, so the gold brightness is then matched to the photograph's median mirror luma the same way with the ratios held. The gold search then varies roughness and metallic only. `search` skips this section and leaves colour to the search.

# %%
# set the gold's colour ratios, then its brightness, so the rendered mirror matches the photograph
SAMPLER.set_phase("gold_colour_match")
GOLD_MATCH = {}


def interpolate(rows: list[dict], parameter: str, measure: str, target: float, bounds_knob: str) -> float:
    """Invert a rising measure of the rendered mirror for the gold input that reaches the photograph's value."""
    table = pd.DataFrame(rows).sort_values(parameter)
    if not table[measure].is_monotonic_increasing:
        raise RuntimeError(f"{measure} does not rise with {parameter}, so it cannot be inverted: {table[[parameter, measure]].round(4).to_dict('records')}")
    if not table[measure].iloc[0] <= target <= table[measure].iloc[-1]:
        raise ValueError(f"photograph {measure} {target:.4f} lies outside the rendered {table[measure].iloc[0]:.4f} to {table[measure].iloc[-1]:.4f} over {parameter} {table[parameter].iloc[0]:.4f} to {table[parameter].iloc[-1]:.4f}; widen {bounds_knob}")
    return float(np.interp(target, table[measure], table[parameter]))


if GOLD_COLOUR == "search":
    print(f"[GOLD COLOUR MATCH] skipped; gold_colour=search photo_g_over_r={PHOTO_COLOUR['g_over_r']:.4f} photo_b_over_r={PHOTO_COLOUR['b_over_r']:.4f} the gold search spans {','.join(MAT_SEARCH_NAMES)}")
else:
    stage = report.start("GOLD COLOUR MATCH", photo_g_over_r=round(PHOTO_COLOUR["g_over_r"], 4), photo_b_over_r=round(PHOTO_COLOUR["b_over_r"], 4), photo_mirror_luma=round(PHOTO_MIRROR_LUMA, 4), ladder=",".join(str(v) for v in GOLD_MATCH_LADDER), tolerance=GOLD_MATCH_TOLERANCE, max_rounds=GOLD_MATCH_MAX_ROUNDS)
    for round_index in tqdm(range(1, GOLD_MATCH_MAX_ROUNDS + 1), desc="gold ratio rounds"):
        ratio_rows = [r for r in COLOUR_ROWS if r["phase"] in ("ratio_ladder", "ratio_refine")]
        green = interpolate(ratio_rows, "gold_green_ratio", "g_over_r", PHOTO_COLOUR["g_over_r"], "S2R_GOLD_GREEN_RATIO")
        blue = interpolate(ratio_rows, "gold_blue_ratio", "b_over_r", PHOTO_COLOUR["b_over_r"], "S2R_GOLD_BLUE_RATIO")
        row = colour_round(410 + round_index, f"k{round_index:02d}", {f"k{round_index:02d}_ratio": MEASURED_MATERIAL | {"gold_green_ratio": green, "gold_blue_ratio": blue}}, "ratio_refine")[f"k{round_index:02d}_ratio"]
        stage.step(round=f"{round_index}/{GOLD_MATCH_MAX_ROUNDS}", green_ratio=round(green, 4), blue_ratio=round(blue, 4), g_error=round(row["g_error"], 4), b_error=round(row["b_error"], 4), tolerance=GOLD_MATCH_TOLERANCE)
        if max(abs(row["g_error"]), abs(row["b_error"])) <= GOLD_MATCH_TOLERANCE:
            break
    else:
        raise RuntimeError(f"gold ratio match did not reach {GOLD_MATCH_TOLERANCE} in {GOLD_MATCH_MAX_ROUNDS} rounds; last errors g={row['g_error']:+.4f} b={row['b_error']:+.4f}")
    lows, highs = MAT_BOUNDS["gold_value"]
    colour_round(420, "v00", {f"v00_l{i:02d}": MEASURED_MATERIAL | {"gold_green_ratio": green, "gold_blue_ratio": blue, "gold_value": lows + f * (highs - lows)} for i, f in enumerate(GOLD_MATCH_VALUE_LADDER)}, "value_ladder")
    for round_index in tqdm(range(1, GOLD_MATCH_MAX_ROUNDS + 1), desc="gold value rounds"):
        value = interpolate([r for r in COLOUR_ROWS if r["phase"] in ("value_ladder", "value_refine")], "gold_value", "mirror_luma", PHOTO_MIRROR_LUMA, "S2R_GOLD_VALUE")
        row = colour_round(420 + round_index, f"v{round_index:02d}", {f"v{round_index:02d}_value": MEASURED_MATERIAL | {"gold_green_ratio": green, "gold_blue_ratio": blue, "gold_value": value}}, "value_refine")[f"v{round_index:02d}_value"]
        stage.step(round=f"{round_index}/{GOLD_MATCH_MAX_ROUNDS}", value=round(value, 4), luma_error=round(row["luma_error"], 4), g_error=round(row["g_error"], 4), b_error=round(row["b_error"], 4), tolerance=GOLD_MATCH_TOLERANCE)
        if abs(row["luma_error"]) <= GOLD_MATCH_TOLERANCE:
            break
    else:
        raise RuntimeError(f"gold value match did not reach {GOLD_MATCH_TOLERANCE} in {GOLD_MATCH_MAX_ROUNDS} rounds; last luma error {row['luma_error']:+.4f}")
    FIXED_MATERIAL = {"gold_value": value, "gold_green_ratio": green, "gold_blue_ratio": blue}
    MAT_SEARCH_NAMES = [n for n in MAT_NAMES if n not in FIXED_MATERIAL]
    GOLD_MATCH = {**FIXED_MATERIAL, "view": row["view"], "g_error": row["g_error"], "b_error": row["b_error"], "luma_error": row["luma_error"], "max_error": max(abs(row["g_error"]), abs(row["b_error"]), abs(row["luma_error"])), "colour_distance": row["colour_distance"], "measured_colour_distance": measured["colour_distance"], "renders": len(COLOUR_ROWS)}
    stage.done("MEASURED", color=tuple(round(c, 4) for c in gold_color(FIXED_MATERIAL)), g_error=round(row["g_error"], 4), b_error=round(row["b_error"], 4), luma_error=round(row["luma_error"], 4), colour_distance=round(row["colour_distance"], 3), measured_colour_distance=round(measured["colour_distance"], 3), search_dims=",".join(MAT_SEARCH_NAMES), renders=len(COLOUR_ROWS))
COLOUR_PATH = RUN.dir("tables") / "gold_colour_match.csv"
pd.DataFrame(COLOUR_ROWS).to_csv(COLOUR_PATH, index=False)
RUN.register(COLOUR_PATH, role="table")
display(pd.DataFrame(COLOUR_ROWS)[["phase", "view", "gold_value", "gold_green_ratio", "gold_blue_ratio", "g_over_r", "b_over_r", "linear_g_over_r", "linear_b_over_r", "mirror_luma", "colour_distance", "clipped_fraction"]].round(4))
print(f"[GOLD COLOUR table] rows={len(COLOUR_ROWS)} path={COLOUR_PATH} fixed={ {k: round(v, 4) for k, v in FIXED_MATERIAL.items()} } search_dims={','.join(MAT_SEARCH_NAMES)}")

# %% [markdown]
# #### 9.4.1 Colour Against The Photograph

# %%
# show the photograph beside the neutral, measured and matched mirror as the network sees them
print(f"[FIGURE colour start] out={RUN.dir('figures') / 'gold_colour_match.png'}")
colour_views = ["k00_neutral", "k00_measured"] + ([GOLD_MATCH["view"]] if GOLD_MATCH else [])
colour_by_view = {r["view"]: r for r in COLOUR_ROWS}
panels = [("Photograph", PHOTO_RGB, PHOTO_COLOUR["g_over_r"], PHOTO_COLOUR["b_over_r"], 0.0)] + [({"k00_neutral": "Neutral mirror", "k00_measured": "Measured gold"}.get(v, "Matched gold"), rgb_of(colour_by_view[v]["rgb_path"]), colour_by_view[v]["g_over_r"], colour_by_view[v]["b_over_r"], colour_by_view[v]["colour_distance"]) for v in colour_views]
fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 8.5))
for axis, (title, image, g_over_r, b_over_r, distance) in zip(axes, panels, strict=True):
    axis.imshow(network_view(image))
    axis.set_title(f"{title}\nG/R {g_over_r:.3f}, B/R {b_over_r:.3f}, colour distance {distance:.2f}", fontsize=10)
    axis.axis("off")
fig.tight_layout()
FIGURE_COLOUR = figures.publish(fig, RUN.dir("figures") / "gold_colour_match.png", subject="the photograph beside the neutral mirror, the measured gold and, under photo_match, the colour-matched gold, under the best lighting as the network sees them", sidecar={"photo": {"mirror_luma": PHOTO_MIRROR_LUMA, **PHOTO_COLOUR}, "colour_source": COLOUR_SOURCE, "gold_match": GOLD_MATCH or None, "views": [{k: v for k, v in colour_by_view[v].items() if k != "rgb_path"} for v in colour_views], "lighting": BEST_LIGHTING, "run_id": RUN.run_id})
print(f"[FIGURE colour] path={FIGURE_COLOUR} panels={len(panels)}")

# %% [markdown]
# #### 9.4.2 Embedding Fill For The Gold Search
#
# The photograph and the render differ on the mirror in more than the coating: the photograph shows struts, the instrument enclosure and blanket edges the scene places elsewhere or not at all. With `S2R_GOLD_EMBED_FILL=artifacts` the gold search embeds over a narrower region: the embedding region less every pixel that is not gold in the photograph or not mirror segment in the measured-gold render, filled in both images with the normalisation mean as the background is. Render geometry is the same for every gold candidate, so one mask serves the photograph and every gold render, and both sides lose the same pixels. The search ranks by the filled distance; the unfilled distance of every candidate is recorded beside it. The lighting search is unchanged, because the tower's shadow on the mirror is what it matches.

# %%
# build the gold-search embedding region with artifacts filled, and embed the photograph through it
SAMPLER.set_phase("gold_embed_fill")
GOLD_REGION, GOLD_FILL_MASK, PHOTO_EMBEDDING_GOLD, GOLD_FILL_STATS = None, None, PHOTO_EMBEDDING, {}
if GOLD_EMBED_FILL == "none":
    print(f"[GOLD EMBED FILL] none; the gold search embeds over the region={EMBED_REGION} mask sha256={EMBED_MASK_SHA256}")
else:
    measured_path = COLOUR_ROWS[[r["view"] for r in COLOUR_ROWS].index("k00_measured")]["rgb_path"]
    stage = report.start("GOLD EMBED FILL", render=measured_path)
    render_mirror = render_mirror_pixels(measured_path)
    GOLD_FILL_MASK = EMBED_MASK & GOLD_RAW & render_mirror
    GOLD_FILL_STATS = {"embed_region_px": int(EMBED_MASK.sum()), "kept_px": int(GOLD_FILL_MASK.sum()), "kept_fraction": float(GOLD_FILL_MASK.sum() / EMBED_MASK.sum()), "photo_artifact_px": int((EMBED_MASK & ~GOLD_RAW).sum()), "render_artifact_px": int((EMBED_MASK & ~render_mirror).sum())}
    stage.step(**GOLD_FILL_STATS)
    fill_npy = RUN.dir("embeddings") / "gold_fill_mask.npy"
    np.save(fill_npy, GOLD_FILL_MASK.get())
    RUN.register(fill_npy, role="table")
    GOLD_REGION = (fill_npy, run.sha256_file(fill_npy))
    PHOTO_EMBEDDING_GOLD = embed("photo_fill", [{"key": "photo", "path": str(PHOTO_NPY)}], GOLD_REGION)["photo"]
    stage.done("AUTHORED", kept_fraction=round(GOLD_FILL_STATS["kept_fraction"], 4), sha256=GOLD_REGION[1][:16], photo_norm=round(float(np.linalg.norm(PHOTO_EMBEDDING_GOLD)), 4))
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.5))
    for axis, (title, image) in zip(axes, (("Photograph", PHOTO_RGB), ("Measured gold", rgb_of(measured_path))), strict=True):
        axis.imshow(network_view(image, GOLD_FILL_MASK))
        axis.set_title(f"{title}, artifacts filled", fontsize=10)
        axis.axis("off")
    fig.tight_layout()
    FIGURE_GOLD_FILL = figures.publish(fig, RUN.dir("figures") / "gold_embed_fill.png", subject="the photograph and the measured-gold render as the gold search's network receives them, with every pixel that is not gold in both filled", sidecar={**GOLD_FILL_STATS, "mask_sha256": GOLD_REGION[1], "render": str(measured_path), "photo_sha256": PHOTO_SHA256, "run_id": RUN.run_id})
    print(f"[FIGURE gold fill] path={FIGURE_GOLD_FILL}")

# %% [markdown]
# ### 9.5 Cross-Entropy Search Over The Gold
#
# The same search as section 7, seeded from the project seed plus a generation offset past the lighting generations, with the mean starting at the measured gold in the searched inputs and any input fixed by the colour match held. Generation zero repeats its first candidate in the same launch as the noise floor of this phase, and under `photo_match` also renders the measured gold, so the matched start and the measured gold are compared under the same lighting. Candidates rank by the same score as the lighting search.

# %%
# run the seeded gold search under the best lighting, one launch per generation
SAMPLER.set_phase("material_search")
# the search's first generation reproduces the lighting best in a fresh Kit process, which S2R-06's cross-launch floor needs
if SESSIONS is not None:
    SESSIONS.close()
    print(f"[SESSION phase] closed the lighting and colour sessions before the gold search; lanes={len(SESSIONS.sessions)}")
stage = report.start("MATERIAL SEARCH", generations=MAT_GENERATIONS, population=MAT_POPULATION, init_std=MAT_INIT_STD, lighting=BEST["view"], search_dims=",".join(MAT_SEARCH_NAMES), fixed=",".join(FIXED_MATERIAL) or "none", colour_weight=COLOUR_WEIGHT)
MAT_MEAN = unit_of(MEASURED_MATERIAL)
MAT_STD = np.full(len(MAT_SEARCH_NAMES), MAT_INIT_STD)
MAT_ELITES = max(1, int(round(ELITE_FRACTION * MAT_POPULATION)))
MAT_ROWS, MAT_BASELINE = [], {}
progress = tqdm(range(MAT_GENERATIONS), desc="material generations")
for generation in progress:
    rng = np.random.default_rng(run.PROJECT_SEED + GENERATIONS + generation)
    units = np.vstack([MAT_MEAN, np.clip(MAT_MEAN + MAT_STD * rng.standard_normal((MAT_POPULATION - 1, len(MAT_SEARCH_NAMES))), 0.0, 1.0)])
    names = [f"m{generation:02d}_c{i:02d}" for i in range(MAT_POPULATION)]
    candidates = {name: to_material(unit) for name, unit in zip(names, units, strict=True)}
    # generation zero also renders the reference gold and, when the colour is matched, the measured gold
    extras = ({"m00_reference": REFERENCE_MATERIAL} if REFERENCE_MATERIAL else {}) | ({"m00_measured": MEASURED_MATERIAL} if FIXED_MATERIAL else {}) if generation == 0 else {}
    material_layer = write_material_layer(RUN.dir("stages") / f"material_m{generation:02d}.usda", {**candidates, **extras})
    stage_path = write_wrapper(RUN.dir("stages") / f"stage_m{generation:02d}.usda", MATERIAL_LIGHTING_LAYER, (material_layer,))
    views = [material_view(name) for name in names]
    if generation == 0:
        views = [*views, {**material_view(names[0]), "name": "m00_c00_repeat"}, *(material_view(name) for name in extras)]
    t0 = time.perf_counter()
    frames = render_generation(100 + generation, views, stage_path)
    FRAMES.update(frames)
    entries = [{"key": v["name"], "path": str(frames[v["name"]]["rgb_path"])} for v in views]
    embeddings = embed(f"m{generation:02d}", entries)
    unfilled, _ = distances(PHOTO_EMBEDDING, np.vstack([embeddings[v["name"]] for v in views]))
    # with the fill on, candidates rank by the filled distance and the unfilled one rides beside it
    if GOLD_REGION is not None:
        embeddings = embed(f"m{generation:02d}_fill", entries, GOLD_REGION)
    cosine, l2 = distances(PHOTO_EMBEDDING_GOLD, np.vstack([embeddings[v["name"]] for v in views]))
    by_view = {v["name"]: (c, d) for v, c, d in zip(views, cosine, l2, strict=True)}
    unfilled_by_view = {v["name"]: float(u) for v, u in zip(views, unfilled, strict=True)}
    colours = {v["name"]: mirror_colour(rgb_of(frames[v["name"]]["rgb_path"]), frames[v["name"]]["rgb_path"]) for v in views}
    if generation == 0:
        a, b = embeddings["m00_c00"], embeddings["m00_c00_repeat"]
        measured_view = "m00_measured" if FIXED_MATERIAL else "m00_c00"
        MAT_BASELINE = {"start_cosine": float(by_view["m00_c00"][0]), "start_colour_distance": colour_distance(colours["m00_c00"]), "measured_cosine": float(by_view[measured_view][0]), "measured_colour_distance": colour_distance(colours[measured_view]), "measured_view": measured_view, "noise_floor_cosine": float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), "lighting_best_cosine": float(BEST["cosine_distance"]), "measured_cosine_unfilled": unfilled_by_view[measured_view], "start_cosine_unfilled": unfilled_by_view["m00_c00"]}
        MAT_SCORE_REFERENCE = (MAT_BASELINE["start_cosine"], MAT_BASELINE["start_colour_distance"])
        # a repeat inside one launch renders near bit for bit, so S2R-06 is judged against the largest spread this run measures: that repeat, the lighting phase's repeat, and the same lit candidate rendered in another launch
        MAT_FLOORS = {"in_launch_repeat": MAT_BASELINE["noise_floor_cosine"], "lighting_repeat": float(BASELINE["noise_floor_cosine"]), "cross_launch_reproduction": abs(MAT_BASELINE["measured_cosine_unfilled"] - MAT_BASELINE["lighting_best_cosine"])}
        MAT_BASELINE["floor_basis"] = max(MAT_FLOORS, key=MAT_FLOORS.get)
        MAT_BASELINE["floor_cosine"] = MAT_FLOORS[MAT_BASELINE["floor_basis"]]
        MAT_BASELINE["floors"] = MAT_FLOORS
        stage.note("measured gold under the fixed lighting against the lighting search's best", measured_unfilled=round(MAT_BASELINE["measured_cosine_unfilled"], 6), lighting_best=round(MAT_BASELINE["lighting_best_cosine"], 6), delta=f"{MAT_BASELINE['measured_cosine_unfilled'] - MAT_BASELINE['lighting_best_cosine']:.2e}", gold_embed_fill=GOLD_EMBED_FILL, floor=f"{MAT_BASELINE['floor_cosine']:.2e}", floor_basis=MAT_BASELINE["floor_basis"], floors=",".join(f"{k}:{v:.2e}" for k, v in MAT_FLOORS.items()))
        if FIXED_MATERIAL:
            stage.note("colour-matched start against the measured gold, same lighting", start=round(MAT_BASELINE["start_cosine"], 6), measured=round(MAT_BASELINE["measured_cosine"], 6), start_colour=round(MAT_BASELINE["start_colour_distance"], 3), measured_colour=round(MAT_BASELINE["measured_colour_distance"], 3), noise_floor=f"{MAT_BASELINE['noise_floor_cosine']:.2e}")
        if REFERENCE_MATERIAL:
            MAT_BASELINE["reference_cosine"] = float(by_view["m00_reference"][0])
            MAT_BASELINE["reference_cosine_unfilled"] = unfilled_by_view["m00_reference"]
            MAT_BASELINE["reference_colour_distance"] = colour_distance(colours["m00_reference"])
            MAT_BASELINE["reference_g_over_r"], MAT_BASELINE["reference_b_over_r"] = colours["m00_reference"]["g_over_r"], colours["m00_reference"]["b_over_r"]
            stage.note("reference gold tuned on another photograph against the measured gold, same lighting", reference=round(MAT_BASELINE["reference_cosine"], 6), measured=round(MAT_BASELINE["measured_cosine"], 6), measured_minus_reference=f"{MAT_BASELINE['measured_cosine'] - MAT_BASELINE['reference_cosine']:.2e}", reference_colour=round(MAT_BASELINE["reference_colour_distance"], 3), measured_colour=round(MAT_BASELINE["measured_colour_distance"], 3), noise_floor=f"{MAT_BASELINE['noise_floor_cosine']:.2e}")
    for index, (name, unit) in enumerate(zip(names, units, strict=True)):
        stats = frames[name]["rgb_stats"]
        colour = colours[name]
        MAT_ROWS.append({"generation": generation, "candidate": index, "view": name, "is_mean": index == 0, **{f"u_{k}": float(v) for k, v in zip(MAT_SEARCH_NAMES, unit, strict=True)}, **candidates[name], "color_r": gold_color(candidates[name])[0], "color_g": gold_color(candidates[name])[1], "color_b": gold_color(candidates[name])[2], "cosine_distance": float(by_view[name][0]), "cosine_distance_unfilled": unfilled_by_view[name], "l2_distance": float(by_view[name][1]), "g_over_r": colour["g_over_r"], "b_over_r": colour["b_over_r"], "colour_distance": colour_distance(colour), "score": search_score(float(by_view[name][0]), colour_distance(colour), MAT_SCORE_REFERENCE), "rgb_path": str(frames[name]["rgb_path"]), "rgb_mean": stats.get("mean"), "rgb_clipped_fraction": stats.get("clipped_fraction"), "view_total_s": frames[name]["view_total_s"]})
    gen_rows = [r for r in MAT_ROWS if r["generation"] == generation]
    order = np.argsort([r["score"] for r in gen_rows])
    elite_units = units[order[:MAT_ELITES]]
    MAT_MEAN = (1 - SMOOTHING) * MAT_MEAN + SMOOTHING * elite_units.mean(0)
    MAT_STD = np.maximum((1 - SMOOTHING) * MAT_STD + SMOOTHING * elite_units.std(0), MIN_STD)
    best_so_far = min(r["cosine_distance"] for r in MAT_ROWS)
    progress.set_postfix(best=f"{best_so_far:.4f}")
    stage.step(generation=f"{generation + 1}/{MAT_GENERATIONS}", gen_best_score=round(gen_rows[order[0]]["score"], 5), gen_best_colour=round(gen_rows[order[0]]["colour_distance"], 3), gen_min=round(min(r["cosine_distance"] for r in gen_rows), 5), gen_median=round(float(np.median([r["cosine_distance"] for r in gen_rows])), 5), mean_candidate=round(gen_rows[0]["cosine_distance"], 5), best_so_far=round(best_so_far, 5), mean_std=round(float(MAT_STD.mean()), 4), elapsed_s=round(time.perf_counter() - t0, 1))
MAT_SEARCH = pd.DataFrame(MAT_ROWS)
MAT_SEARCH_PATH = RUN.dir("tables") / "material_search.parquet"
MAT_SEARCH.to_parquet(MAT_SEARCH_PATH, index=False)
RUN.register(MAT_SEARCH_PATH, role="table")
MAT_BEST = MAT_SEARCH.loc[MAT_SEARCH["score"].idxmin()]
stage.done("MEASURED", candidates=len(MAT_SEARCH), best_view=MAT_BEST["view"], best=round(float(MAT_BEST["cosine_distance"]), 5), best_colour=round(float(MAT_BEST["colour_distance"]), 3), start=round(MAT_BASELINE["start_cosine"], 5), measured=round(MAT_BASELINE["measured_cosine"], 5), noise_floor=f"{MAT_BASELINE['noise_floor_cosine']:.2e}", table=str(MAT_SEARCH_PATH))

# %% [markdown]
# ### 9.6 Convergence Of The Gold Search
#
# The gold search's distance by generation against the measured gold under the same lighting, which is the starting point, and the release lighting for scale.

# %%
# plot the convergence of the gold search
print(f"[FIGURE material convergence start] candidates={len(MAT_SEARCH)} generations={MAT_GENERATIONS} out={RUN.dir('figures') / 'material_convergence.png'}")
mat_by_gen = MAT_SEARCH.groupby("generation")["cosine_distance"].agg(["min", "median"])
mat_mean_track = MAT_SEARCH[MAT_SEARCH["is_mean"]].set_index("generation")["cosine_distance"]
mat_best_track = mat_by_gen["min"].cummin()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(mat_best_track.index, mat_best_track.values, marker="o", label="best so far")
axes[0].plot(mat_by_gen.index, mat_by_gen["min"], marker=".", alpha=0.7, label="generation minimum")
axes[0].plot(mat_by_gen.index, mat_by_gen["median"], marker=".", alpha=0.7, label="generation median")
axes[0].plot(mat_mean_track.index, mat_mean_track.values, marker="s", alpha=0.7, label="mean candidate")
axes[0].axhline(MAT_BASELINE["measured_cosine"], color="tab:orange", linestyle="--", label="measured gold, best lighting")
if FIXED_MATERIAL:
    axes[0].axhline(MAT_BASELINE["start_cosine"], color="tab:purple", linestyle="-.", label="colour-matched start")
axes[0].set_xlabel("generation")
axes[0].set_ylabel("cosine distance to photograph")
axes[0].set_title("Gold search convergence")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)
axes[1].scatter(np.arange(len(MAT_SEARCH)), MAT_SEARCH["cosine_distance"], c=MAT_SEARCH["generation"], cmap="viridis", s=14)
axes[1].plot(np.arange(len(MAT_SEARCH)), MAT_SEARCH["cosine_distance"].cummin(), color="black", label="running best")
axes[1].axhline(MAT_BASELINE["measured_cosine"], color="tab:orange", linestyle="--", label="measured gold")
# the release distance is on the unfilled region, so it only shares the axis when the fill is off
if GOLD_REGION is None:
    axes[1].axhline(BASELINE["release_cosine"], color="tab:red", linestyle=":", label="release lighting")
axes[1].set_xlabel("evaluation")
axes[1].set_ylabel("cosine distance to photograph")
axes[1].set_title("Every gold candidate")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)
fig.tight_layout()
FIGURE_MAT_CONVERGENCE = figures.publish(fig, RUN.dir("figures") / "material_convergence.png", subject="cosine distance to the photograph across the gold material search under the best lighting, against the measured gold", sidecar={"best_so_far": mat_best_track.round(6).to_dict(), "generation_min": mat_by_gen["min"].round(6).to_dict(), "generation_median": mat_by_gen["median"].round(6).to_dict(), "mean_candidate": mat_mean_track.round(6).to_dict(), **MAT_BASELINE, "release_cosine": BASELINE["release_cosine"], "best_view": MAT_BEST["view"], "best_cosine": float(MAT_BEST["cosine_distance"]), "table": str(MAT_SEARCH_PATH)})
print(f"[FIGURE material convergence] path={FIGURE_MAT_CONVERGENCE} measured={MAT_BASELINE['measured_cosine']:.5f} best={MAT_BEST['cosine_distance']:.5f}")

# %% [markdown]
# ### 9.7 Measured Against Tuned Gold
#
# The photograph beside the best lighting with the measured gold and with the tuned gold, and the parameter change. The tuned values are an appearance fit to one photograph under a diagnostic rig, not new optical constants; the material library is not changed.

# %%
# show the photograph beside the measured and tuned gold and tabulate the change
print(f"[MATERIAL BEST start] view={MAT_BEST['view']} measured_view=m00_c00 out={RUN.dir('figures') / 'material_best_match.png'}")
MAT_BEST_RGB = rgb_of(MAT_BEST["rgb_path"])
MEASURED_GOLD_RGB = rgb_of(FRAMES[MAT_BASELINE["measured_view"]]["rgb_path"])
panels = [(PHOTO_RGB, "Photograph"), (MEASURED_GOLD_RGB, f"Measured gold, cosine {MAT_BASELINE['measured_cosine']:.4f}, colour {MAT_BASELINE['measured_colour_distance']:.2f}")]
if FIXED_MATERIAL:
    panels.append((rgb_of(FRAMES["m00_c00"]["rgb_path"]), f"Colour-matched start, cosine {MAT_BASELINE['start_cosine']:.4f}, colour {MAT_BASELINE['start_colour_distance']:.2f}"))
panels.append((MAT_BEST_RGB, f"Tuned gold {MAT_BEST['view']}, cosine {MAT_BEST['cosine_distance']:.4f}, colour {MAT_BEST['colour_distance']:.2f}"))
if REFERENCE_MATERIAL:
    panels.append((rgb_of(FRAMES["m00_reference"]["rgb_path"]), f"Reference gold, cosine {MAT_BASELINE['reference_cosine']:.4f}, colour {MAT_BASELINE['reference_colour_distance']:.2f}"))
fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 8.5))
for axis, (image, title) in zip(axes, panels, strict=True):
    # the gold differs only on the mirror, so the mirror region shows the network's window
    axis.imshow(network_view(image, GOLD_FILL_MASK))
    axis.set_title(title)
    axis.axis("off")
fig.tight_layout()
MAT_TABLE = pd.DataFrame([{"parameter": n, "measured": MEASURED_MATERIAL[n], **({"matched": FIXED_MATERIAL.get(n, MEASURED_MATERIAL[n])} if FIXED_MATERIAL else {}), "tuned": float(MAT_BEST[n]), "searched": n in MAT_SEARCH_NAMES, **({"reference": REFERENCE_MATERIAL[n]} if REFERENCE_MATERIAL else {}), "lower": MAT_BOUNDS[n][0], "upper": MAT_BOUNDS[n][1]} for n in MAT_NAMES])
FIGURE_MAT_BEST = figures.publish(fig, RUN.dir("figures") / "material_best_match.png", subject="the photograph, the best lighting with the measured gold, with the tuned gold and, when named, with the reference gold tuned on another photograph", sidecar={"best": {k: (v.item() if hasattr(v, "item") else v) for k, v in MAT_BEST.to_dict().items()}, "measured": MEASURED_MATERIAL, "reference": REFERENCE_MATERIAL or None, "reference_run": str(REFERENCE_RUN) if REFERENCE_RUN else None, "lighting": BEST_LIGHTING, **MAT_BASELINE, "run_id": RUN.run_id})
MAT_BEST_PNG = RUN.dir("figures") / "material_best_render.png"
Image.fromarray(MAT_BEST_RGB).save(MAT_BEST_PNG)
RUN.register(MAT_BEST_PNG, role="figure")
MAT_TABLE_PATH = RUN.dir("tables") / "material_measured_vs_tuned.csv"
MAT_TABLE.to_csv(MAT_TABLE_PATH, index=False)
RUN.register(MAT_TABLE_PATH, role="table")
display(MAT_TABLE.round(4))
print(f"[MATERIAL BEST] view={MAT_BEST['view']} cosine={MAT_BEST['cosine_distance']:.5f} measured_cosine={MAT_BASELINE['measured_cosine']:.5f} color={tuple(round(c, 4) for c in gold_color(MAT_BEST))} png={MAT_BEST_PNG} table={MAT_TABLE_PATH}")
if REFERENCE_MATERIAL:
    print(f"[MATERIAL REFERENCE] reference_cosine={MAT_BASELINE['reference_cosine']:.5f} measured_cosine={MAT_BASELINE['measured_cosine']:.5f} measured_minus_reference={MAT_BASELINE['measured_cosine'] - MAT_BASELINE['reference_cosine']:.5f} noise_floor={MAT_BASELINE['noise_floor_cosine']:.2e} transfers={MAT_BASELINE['measured_cosine'] - MAT_BASELINE['reference_cosine'] > MAT_BASELINE['noise_floor_cosine']} reference_run={REFERENCE_RUN}")

# %% [markdown]
# ### 9.8 Cosine Against Colour Distance
#
# Every lighting and gold candidate, the colour-match renders and the reference gold placed by embedding distance against mirror colour distance. The Spearman rank correlation within each search says whether the embedding ranks candidates the way their colour does; a correlation near zero means the cosine cannot steer the hue and the colour term or the colour match has to. With `S2R_COLOUR_WEIGHT` above zero the picked candidates are the lowest score, not the lowest cosine.

# %%
# place every candidate by cosine against colour distance and measure their rank agreement
print(f"[FIGURE score space start] lighting={len(SEARCH)} gold={len(MAT_SEARCH)} colour_rows={len(COLOUR_ROWS)} colour_weight={COLOUR_WEIGHT} out={RUN.dir('figures') / 'score_space.png'}")
RANK_AGREEMENT = {name: float(table[["cosine_distance", "colour_distance"]].corr(method="spearman").iloc[0, 1]) if table["colour_distance"].nunique() > 1 and table["cosine_distance"].nunique() > 1 else float("nan") for name, table in (("lighting", SEARCH), ("gold", MAT_SEARCH))}
fig, axis = plt.subplots(figsize=(9, 6.5))
axis.scatter(SEARCH["colour_distance"], SEARCH["cosine_distance"], s=18, alpha=0.6, color="#3b78c2", label=f"lighting candidates, rank r {RANK_AGREEMENT['lighting']:+.2f}")
axis.scatter(MAT_SEARCH["colour_distance"], MAT_SEARCH["cosine_distance"], s=18, alpha=0.6, color="#d4a017", label=f"gold candidates, rank r {RANK_AGREEMENT['gold']:+.2f}")
axis.scatter([BEST["colour_distance"]], [BEST["cosine_distance"]], marker="*", s=220, color="#3b78c2", edgecolor="black", label=f"picked lighting {BEST['view']}")
axis.scatter([MAT_BEST["colour_distance"]], [MAT_BEST["cosine_distance"]], marker="*", s=220, color="#d4a017", edgecolor="black", label=f"picked gold {MAT_BEST['view']}")
axis.scatter([MAT_BASELINE["measured_colour_distance"]], [MAT_BASELINE["measured_cosine"]], marker="s", s=70, color="#b0413e", label="measured gold")
if FIXED_MATERIAL:
    axis.scatter([MAT_BASELINE["start_colour_distance"]], [MAT_BASELINE["start_cosine"]], marker="D", s=70, color="#76b900", label="colour-matched gold")
if REFERENCE_MATERIAL:
    axis.scatter([MAT_BASELINE["reference_colour_distance"]], [MAT_BASELINE["reference_cosine"]], marker="P", s=90, color="#7b4fa0", label="reference gold")
axis.set_xlabel("mirror colour distance to photograph (CIELAB a*b*)")
axis.set_ylabel("cosine distance to photograph" + (", gold with artifacts filled" if GOLD_REGION is not None else ""))
axis.grid(alpha=0.3)
axis.legend(fontsize=8)
fig.tight_layout()
FIGURE_SCORE_SPACE = figures.publish(fig, RUN.dir("figures") / "score_space.png", subject="every lighting and gold candidate by embedding cosine distance against mirror colour distance, with the picked, measured, matched and reference golds", sidecar={"rank_agreement": RANK_AGREEMENT, "colour_weight": COLOUR_WEIGHT, "photo_lab": [PHOTO_COLOUR["lab_l"], PHOTO_COLOUR["lab_a"], PHOTO_COLOUR["lab_b"]], "best_lighting": {"view": BEST["view"], "cosine": float(BEST["cosine_distance"]), "colour_distance": float(BEST["colour_distance"])}, "best_gold": {"view": MAT_BEST["view"], "cosine": float(MAT_BEST["cosine_distance"]), "colour_distance": float(MAT_BEST["colour_distance"])}, **MAT_BASELINE, "run_id": RUN.run_id})
print(f"[FIGURE score space] path={FIGURE_SCORE_SPACE} rank_lighting={RANK_AGREEMENT['lighting']:+.3f} rank_gold={RANK_AGREEMENT['gold']:+.3f} best_lighting_colour={BEST['colour_distance']:.3f} best_gold_colour={MAT_BEST['colour_distance']:.3f} measured_colour={MAT_BASELINE['measured_colour_distance']:.3f}")

# %% [markdown]
# ## 10. Report & Close-Out
#
# ### 10.1 Acceptance

# %%
# evaluate the protocol acceptance criteria
SAMPLER.set_phase("report")
if SESSIONS is not None:
    SESSIONS.close()
    print(f"[SESSION phase] every render is done; sessions closed lanes={len(SESSIONS.sessions)} launches={sum(session.launches for session in SESSIONS.sessions.values())}")
EXPECTED_CANDIDATES = (source_summary["candidates"] if SOURCE_RUN is not None else GENERATIONS * POPULATION) + MAT_GENERATIONS * MAT_POPULATION
GAP_CLOSED = BASELINE["release_cosine"] - float(BEST["cosine_distance"])
ACCEPTANCE = pd.DataFrame([
    {"id": "S2R-01", "criterion": "photograph, scene and weights hashed; photograph and weights match their pins", "detected": WEIGHTS_OK and PHOTO_OK, "configured": True, "passed": WEIGHTS_OK and PHOTO_OK},
    {"id": "S2R-02", "criterion": "rendered silhouette IoU against the photograph mask", "detected": round(RENDER_IOU, 4), "configured": MIN_RENDER_IOU, "passed": RENDER_IOU >= MIN_RENDER_IOU},
    {"id": "S2R-03", "criterion": "every lighting and gold candidate rendered and embedded", "detected": int(SEARCH["cosine_distance"].notna().sum()) + int(MAT_SEARCH["cosine_distance"].notna().sum()), "configured": EXPECTED_CANDIDATES, "passed": int(SEARCH["cosine_distance"].notna().sum()) + int(MAT_SEARCH["cosine_distance"].notna().sum()) == EXPECTED_CANDIDATES},
    {"id": "S2R-04", "criterion": "release minus best cosine distance exceeds the noise floor", "detected": round(GAP_CLOSED, 6), "configured": round(BASELINE["noise_floor_cosine"], 6), "passed": GAP_CLOSED > BASELINE["noise_floor_cosine"]},
    {"id": "S2R-06", "criterion": f"gold search start minus tuned gold cosine distance exceeds the largest measured floor ({MAT_BASELINE['floor_basis']})", "detected": round(MAT_BASELINE["start_cosine"] - float(MAT_BEST["cosine_distance"]), 6), "configured": round(MAT_BASELINE["floor_cosine"], 8), "passed": MAT_BASELINE["start_cosine"] - float(MAT_BEST["cosine_distance"]) > MAT_BASELINE["floor_cosine"]},
    {"id": "S2R-05", "criterion": "convergence, best-match, colour and score-space figures published with sidecars", "detected": all(Path(str(p) + ".sidecar.json").is_file() for p in (FIGURE_CONVERGENCE, FIGURE_BEST, FIGURE_MAT_CONVERGENCE, FIGURE_MAT_BEST, FIGURE_COLOUR, FIGURE_SCORE_SPACE)), "configured": True, "passed": all(Path(str(p) + ".sidecar.json").is_file() for p in (FIGURE_CONVERGENCE, FIGURE_BEST, FIGURE_MAT_CONVERGENCE, FIGURE_MAT_BEST, FIGURE_COLOUR, FIGURE_SCORE_SPACE))},
] + ([{"id": "S2R-07", "criterion": "matched dome renders the mirror at the photograph's median luma", "detected": round(abs(DOME_MATCH["relative_error"]), 4), "configured": DOME_MATCH_TOLERANCE, "passed": abs(DOME_MATCH["relative_error"]) <= DOME_MATCH_TOLERANCE}] if DOME_MATCH else []) + ([{"id": "S2R-08", "criterion": "matched gold renders the mirror at the photograph's mean G/R, B/R and median luma", "detected": round(GOLD_MATCH["max_error"], 4), "configured": GOLD_MATCH_TOLERANCE, "passed": GOLD_MATCH["max_error"] <= GOLD_MATCH_TOLERANCE}] if GOLD_MATCH else []))
display(ACCEPTANCE)
ACCEPTANCE_PATH = RUN.dir("reports") / "acceptance.csv"
ACCEPTANCE.to_csv(ACCEPTANCE_PATH, index=False)
RUN.register(ACCEPTANCE_PATH, role="report")
print(f"[ACCEPTANCE] passed={int(ACCEPTANCE['passed'].sum())}/{len(ACCEPTANCE)} gap_closed={GAP_CLOSED:.6f} floor={BASELINE['noise_floor_cosine']:.6f} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 10.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase of this run.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this run", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 10.3 Close-Out
#
# The headline numbers, the artifact paths a reader cites, and the restart point.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "photo_sha256": PHOTO_SHA256,
    "scene_version": CURRENT_ROW["current_version"],
    "scene_manifest_sha256": SCENE_PUBLICATION["manifest_sha256"],
    "fit_projected_iou": float(BEST_FIT["iou"]),
    "fit_rendered_iou": RENDER_IOU,
    "release_cosine": BASELINE["release_cosine"],
    "best_cosine": float(BEST["cosine_distance"]),
    "best_view": BEST["view"],
    "noise_floor_cosine": BASELINE["noise_floor_cosine"],
    "gap_closed_cosine": GAP_CLOSED,
    "candidates": int(len(SEARCH)),
    "material_measured_cosine": MAT_BASELINE["measured_cosine"],
    "material_best_cosine": float(MAT_BEST["cosine_distance"]),
    "material_best_view": MAT_BEST["view"],
    "material_noise_floor_cosine": MAT_BASELINE["noise_floor_cosine"],
    "material_floor_cosine": MAT_BASELINE["floor_cosine"],
    "material_floor_basis": MAT_BASELINE["floor_basis"],
    "material_candidates": int(len(MAT_SEARCH)),
    "lighting_rig": LIGHTING_RIG,
    "dome_exposure": DOME_EXPOSURE,
    "dome_log10_intensity": float(BEST["dome_log10_intensity"]),
    "dome_match_relative_error": DOME_MATCH.get("relative_error"),
    "photo_mirror_luma": PHOTO_MIRROR_LUMA,
    "best_mirror_luma": BEST_MIRROR_LUMA,
    "lighting_source_run": str(SOURCE_RUN) if SOURCE_RUN else "searched",
    "export_scale": EXPORT_SCALE,
    "embed_region": EMBED_REGION,
    "embed_crop": EMBED_CROP_ARG or None,
    "embed_mask_sha256": EMBED_MASK_SHA256,
    "gold_reference_run": str(REFERENCE_RUN) if REFERENCE_RUN else "none",
    "gold_reference_cosine": MAT_BASELINE.get("reference_cosine"),
    "gold_reference_colour_distance": MAT_BASELINE.get("reference_colour_distance"),
    "gold_colour": GOLD_COLOUR,
    "colour_weight": COLOUR_WEIGHT,
    "photo_g_over_r": PHOTO_COLOUR["g_over_r"],
    "photo_b_over_r": PHOTO_COLOUR["b_over_r"],
    "photo_lab": [PHOTO_COLOUR["lab_l"], PHOTO_COLOUR["lab_a"], PHOTO_COLOUR["lab_b"]],
    "release_colour_distance": BASELINE.get("release_colour_distance"),
    "best_colour_distance": float(BEST["colour_distance"]),
    "material_start_cosine": MAT_BASELINE["start_cosine"],
    "material_measured_colour_distance": MAT_BASELINE["measured_colour_distance"],
    "material_start_colour_distance": MAT_BASELINE["start_colour_distance"],
    "material_best_colour_distance": float(MAT_BEST["colour_distance"]),
    "gold_match": GOLD_MATCH or None,
    "colour_source": COLOUR_SOURCE,
    "rank_agreement": RANK_AGREEMENT,
    "lighting_reproduction_delta": MAT_BASELINE["measured_cosine_unfilled"] - MAT_BASELINE["lighting_best_cosine"],
    "colour_region": COLOUR_REGION,
    "colour_erode_px": COLOUR_ERODE_PX,
    "photo_colour_pixels": PHOTO_COLOUR["pixels"],
    "gold_embed_fill": GOLD_EMBED_FILL,
    "gold_fill": {**GOLD_FILL_STATS, "mask_sha256": GOLD_REGION[1]} if GOLD_REGION else None,
    "material_cosine_unfilled": {"measured": MAT_BASELINE["measured_cosine_unfilled"], "start": MAT_BASELINE["start_cosine_unfilled"], "best": float(MAT_BEST["cosine_distance_unfilled"]), "reference": MAT_BASELINE.get("reference_cosine_unfilled")},
    "acceptance_passed": int(ACCEPTANCE["passed"].sum()),
    "acceptance_total": int(len(ACCEPTANCE)),
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "peak_gpu_mib_sampled": round(SAMPLER.peak_gpu_mib(), 1),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE headline] release_cosine={BASELINE['release_cosine']:.5f} best_cosine={BEST['cosine_distance']:.5f} gap_closed={GAP_CLOSED:.5f} noise_floor={BASELINE['noise_floor_cosine']:.5f} render_iou={RENDER_IOU:.4f}")
print(f"[CLOSE material] measured_cosine={MAT_BASELINE['measured_cosine']:.5f} tuned_cosine={MAT_BEST['cosine_distance']:.5f} tuned_view={MAT_BEST['view']} table={MAT_TABLE_PATH} search={MAT_SEARCH_PATH}")
print(f"[CLOSE artifacts] search={SEARCH_PATH} fit={FIT_PATH} convergence={FIGURE_CONVERGENCE} best={FIGURE_BEST} best_png={BEST_PNG} acceptance={ACCEPTANCE_PATH} telemetry={TELEMETRY_PATH}")
print(f"[CLOSE restart] cache={WORKSPACE / 'cache'} stages={RUN.dir('stages')} renders={RUN.dir('renders')}; a rerun with the same knobs replays every generation from the cache")
print(f"[{EXPERIMENT} done] status={'VALIDATED' if SUMMARY['acceptance_passed'] == SUMMARY['acceptance_total'] else 'FAILED'} acceptance={SUMMARY['acceptance_passed']}/{SUMMARY['acceptance_total']} run_id={RUN.run_id} elapsed_s={ELAPSED_S:,.1f}")
