# %% [markdown]
# # Lane Explainer V1
#
# Render fidelity regression study, stage `lane_explainer_v1`, serving G1-27 and G1-15S. `raster_verdict_v1` read which lanes rasterize from their GPU work, `lane_fixtures_v1` measured where each lane puts an edge, and `raster_tradeoff_v1` measured what each lane is worth against the path tracer, all on JWST v1.1. This stage renders the seven main lanes on the current release, JWST v2, and makes the mechanisms visible: the stills of every lane side by side, one pixel window resolved at sub-pixel precision, the rasterizer's intermediate buffers and a prim-by-prim build-up, the path tracer's sample ladder and the real-time lane's settle ladder, the trace evidence, the fixture edges, a scorecard of what "rasterizing better" means, and one camera move rendered by all seven lanes side by side. Protocol `research/studies/render_fidelity_regression/protocols/lane_explainer_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Views, Stages & Gain](#3-views-stages--gain)
# - [4. Seven Lanes, Same Views](#4-seven-lanes-same-views)
# - [5. Two Ways To Find What The Camera Sees](#5-two-ways-to-find-what-the-camera-sees)
# - [6. Inside The Rasterizers](#6-inside-the-rasterizers)
# - [7. Watch It Rasterize](#7-watch-it-rasterize)
# - [8. How The Ray Tracers Converge](#8-how-the-ray-tracers-converge)
# - [9. How We Know Who Rasterizes](#9-how-we-know-who-rasterizes)
# - [10. Geometry On The Fixtures](#10-geometry-on-the-fixtures)
# - [11. What Rasterizing Better Means](#11-what-rasterizing-better-means)
# - [12. The Film](#12-the-film)
# - [13. Report & Close-Out](#13-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness and the device array module.

# %%
# imports
import json  # sidecar and report parsing
import math  # Lambert radiance of the fixture targets
import os  # environment knobs and attempt binding
import platform  # runtime identity for the provenance row
import shutil  # free space on the attempt's volume
import sys  # interpreter identity
import time  # wall-clock for the stage and each phase
from concurrent.futures import ThreadPoolExecutor  # film frames composed across the granted CPUs
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # every figure
import numpy as np  # buffers read from disk
import pandas as pd  # evidence tables
from IPython.display import display  # dataframe display
from PIL import Image, ImageDraw, ImageFont  # build-up film frames
from tqdm.auto import tqdm  # one progress bar over the launches

import dtlib  # package root for the checkout location
from dtlib import (  # harness
    allocation,
    cache,
    config,
    figures,
    film,
    gputrace,
    lanefixtures,
    lanemetrics,
    lanes,
    materialvariant,
    perf,
    raster,
    regression,
    report,
    run,
    telemetry,
)

try:
    import cupy as cp  # device arrays for the per-pixel comparisons
    from cupyx.scipy import ndimage as cp_ndimage  # device Gaussian window for structural similarity
except ImportError:
    cp = None
    cp_ndimage = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "lane_explainer_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# Every capture runs inside the allocation reported here, alone on its granted device, and the per-pixel comparisons run on the same device. A run with no device stops here.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"), "helper_says": allocation.budget_from_helper()}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids and cp is not None):
    raise RuntimeError(f"lane_explainer_v1 needs a granted device and CuPy: in_allocation={GRANTED.in_allocation} devices={len(GRANTED.device_uuids)} cupy={'present' if cp else 'absent'}")
xp = cp
GAUSSIAN = cp_ndimage.gaussian_filter
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0], array_module=xp.__name__, device_name=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The stage binds to the attempt `tools/allocate_attempt.py` allocated for it and seeds every library that takes a seed from the project seed.

# %%
# bind this run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler for the whole stage
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses, resolved from the common pipeline layer and this experiment's layer, then frozen.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
RELEASE_STAGE = K("EXPLAINER_RELEASE_STAGE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda", config.as_path)
RENDERS_ROOT = K("EXPLAINER_RENDERS_ROOT", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/validation_renders", config.as_path)
CATALOGUE_PATH = K("EXPLAINER_LANE_CATALOGUE", "config/lanes/raster_lanes_v1.yaml", config.as_path)
LANE_IDS = K("EXPLAINER_LANES", "pt_mdl,pt_preview_normals,rt2,legacy,minimal_m3,storm_preview_normals,nvdiffrast_preview_normals", config.as_str_list)
PRESETS = K("EXPLAINER_PRESETS", "mirror_specular,grazing_relief,sunshield_backlit", config.as_str_list, test=K("EXPLAINER_PRESETS_TEST", "mirror_specular", config.as_str_list))
VARIANT_PRIM = K("EXPLAINER_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("EXPLAINER_VARIANT_SET", "lighting")
VIEW_COUNT = K("EXPLAINER_VIEWS", 12, int, test=K("EXPLAINER_VIEWS_TEST", 2, int), units="views")
WIDTH = K("EXPLAINER_WIDTH", 1920, int, units="px")
HEIGHT = K("EXPLAINER_HEIGHT", 1080, int, units="px")
TOTAL_SPP = K("EXPLAINER_TOTAL_SPP", 128, int, units="samples")
SETTLE_FRAMES = K("EXPLAINER_SETTLE_FRAMES", 16, int, units="frames")
TEMPORAL_MODES = K("EXPLAINER_TEMPORAL_MODES", "RealTimePathTracing,RaytracedLighting", config.as_str_list)
ANNOTATORS = K("EXPLAINER_ANNOTATORS", "rgb,HdrColor,distance_to_camera,semantic_segmentation")
REGION_CLASSES = K("EXPLAINER_REGION_CLASSES", "primary_mirror_segment,sunshield_membrane,spacecraft_bus", config.as_str_list)
TILE_PX = K("EXPLAINER_TILE_PX", 16, int, units="px")
FIXTURE_CERTIFICATE = K("EXPLAINER_FIXTURE_CERTIFICATE", "", str, note="the v2 lane_fixtures_v1 certificate")
GAIN_EDGE_WINDOW_PX = K("EXPLAINER_GAIN_EDGE_WINDOW_PX", 12, float, units="px")
FOCUS_VIEW = K("EXPLAINER_FOCUS_VIEW", "mirror_specular__mirror_oblique")
WINDOWS = [tuple(int(v) for v in part.split(",")) for part in K("EXPLAINER_WINDOWS", "536,466,48,48").split(";") if part.strip()]
WINDOW_SSAA = K("EXPLAINER_WINDOW_SSAA", 33, int, units="sub-samples per axis")
WINDOW_MATCH_MIN = K("EXPLAINER_WINDOW_MATCH_MIN", 0.99, float)
BUILDUP_STEPS = K("EXPLAINER_BUILDUP_STEPS", 240, int, test=K("EXPLAINER_BUILDUP_STEPS_TEST", 12, int), units="steps")
BUILDUP_HOLD_S = K("EXPLAINER_BUILDUP_HOLD_S", 2.0, float, units="s")
SPP_LADDER = K("EXPLAINER_SPP_LADDER", "1,4,16,64,256", config.as_int_list, test=K("EXPLAINER_SPP_LADDER_TEST", "1,16", config.as_int_list), units="samples")
SETTLE_LADDER = K("EXPLAINER_SETTLE_LADDER", "0,1,2,4,8,16,32", config.as_int_list, test=K("EXPLAINER_SETTLE_LADDER_TEST", "0,4", config.as_int_list), units="frames")
UNRECONSTRUCTED_ID = K("EXPLAINER_UNRECONSTRUCTED_LANE", "legacy_unlimited_rr_off_aa0")
TRACE_FRAMES = tuple(K("EXPLAINER_TRACE_FRAMES", "1,2,4", config.as_int_list, test=K("EXPLAINER_TRACE_FRAMES_TEST", "1,2", config.as_int_list), units="frames"))
TRACE_SPP_PER_FRAME = K("EXPLAINER_TRACE_SPP_PER_FRAME", 128, int, units="samples")
CONTROLS = dict(part.split(":", 1) for part in K("EXPLAINER_TRACE_CONTROLS", "pt_mdl:traces,storm_preview_normals:rasterizes,nvdiffrast_preview_normals:rasterizes", config.as_str_list))
STORM_DRAW_MODE = K("EXPLAINER_STORM_DRAW_MODE", "DRAW_WIREFRAME_ON_SURFACE")
FILM_PRESET = K("EXPLAINER_FILM_PRESET", "mirror_specular")
FILM_KEYFRAMES = K("EXPLAINER_FILM_KEYFRAMES", "approach,mirror_face_on,mirror_oblique,three_quarter_upper,secondary_instrument_side,sunshield_top,array_antenna_side,three_quarter_lower,sunshield_backlit,approach", config.as_str_list)
FILM_FPS = K("EXPLAINER_FILM_FPS", 24, int, units="frames per second")
FILM_SECONDS = K("EXPLAINER_FILM_SECONDS", 30.0, float, test=K("EXPLAINER_FILM_SECONDS_TEST", 0.5, float), units="s")
FILM_EASE = K("EXPLAINER_FILM_EASE_FRACTION", 0.1, float)
FILM_SPLINE_SAMPLES = K("EXPLAINER_FILM_SPLINE_SAMPLES", 20000, int)
FILM_CELL = tuple(int(v) for v in K("EXPLAINER_FILM_CELL", "960,540", config.as_str_list))
FILM_COLUMNS = K("EXPLAINER_FILM_COLUMNS", 4, int)
FILM_INSET = K("EXPLAINER_FILM_INSET", 64, int, units="px")
FILM_INSET_SMOOTH = K("EXPLAINER_FILM_INSET_SMOOTH_FRAMES", 25, int, units="frames")
DETAIL_CROP = tuple(int(v) for v in K("EXPLAINER_DETAIL_CROP", "900,690,200", config.as_str_list))
FILM_INSET_SCALE = K("EXPLAINER_FILM_INSET_SCALE", 3, int)
FILM_MIN_CLEARANCE_M = K("EXPLAINER_FILM_MIN_CLEARANCE_M", 1.0, float, units="m")
FILM_CRF = K("EXPLAINER_FILM_CRF", 16, int)
FFMPEG = K("EXPLAINER_FFMPEG", "/usr/bin/ffmpeg", config.as_path)
FONT_PATH = K("EXPLAINER_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", config.as_path)
CLIPPING = tuple(float(v) for v in K("EXPLAINER_CLIPPING", "0.5,2000", config.as_str_list))
REQUIRED_MIB = K("EXPLAINER_REQUIRED_MIB", 11000, int, units="MiB")
REQUIRED_FREE_GIB = K("EXPLAINER_REQUIRED_FREE_GIB", 150, int, units="GiB")
TIMEOUT_S = K("EXPLAINER_TIMEOUT_S", 7200.0, float, units="s")
FILM_TIMEOUT_S = K("EXPLAINER_FILM_TIMEOUT_S", 14400.0, float, units="s")
STALL_WINDOW_S = K("EXPLAINER_STALL_WINDOW_S", 900.0, float, units="s")
SHADOW_DARK_FRACTION = K("EXPLAINER_SHADOW_DARK_FRACTION", 0.1, float)
FIXTURE_LANE_MAP = dict(part.split(":", 1) for part in K("EXPLAINER_FIXTURE_LANE_MAP", "pt_mdl:pt_mdl,rt2:rt2,legacy:legacy,minimal_m3:minimal_m3,storm_preview_normals:storm_preview,nvdiffrast_preview_normals:nvdiffrast_preview", config.as_str_list))
RESUME = K("EXPLAINER_RESUME", True, config.as_bool)
EXPOSURE_KNOBS = {name: K(name, default, cast) for name, default, cast in (
    ("EXPOSURE_TONEMAP_OP", 1, int), ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 5.0, float), ("EXPOSURE_RESPONSIVITY", 1.0, float), ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool),
    ("EXPOSURE_LADDER", "2.0,2e-9,1", str), ("EXPOSURE_LADDER_SPP", 32, int), ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float), ("EXPOSURE_TARGET_MEDIAN", 0.2121, float),
    ("EXPOSURE_CLIPPED_MAX", 0.25, float), ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float), ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float), ("EXPOSURE_SETTLE_STEPS", 1, int),
)}
KIT_KNOBS = {"RENDER_DENOISER": K("RENDER_DENOISER", True, config.as_bool), "KIT_EXPERIENCE": K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit"), "KIT_WARMUP_STEPS": K("KIT_WARMUP_STEPS", 2, int, units="steps")}
RTX_KNOBS = {**EXPOSURE_KNOBS, **KIT_KNOBS}
FILM_FRAMES = max(1, int(round(FILM_FPS * FILM_SECONDS)))
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} lanes={LANE_IDS} presets={PRESETS} views_per_preset={VIEW_COUNT} focus={FOCUS_VIEW} windows={WINDOWS} spp_ladder={SPP_LADDER} settle_ladder={SETTLE_LADDER} film_frames={FILM_FRAMES}")

# %% [markdown]
# ### 2.1 Run Identity, Lanes, Budget & Space
#
# The run opens its own directory tree under the attempt. The reference and the preview path tracer are the first two lanes, since every other lane is measured against both. The grant and the free space on the attempt's volume are checked before any launch.

# %%
# open the run, resolve the lanes and assert the budget and the free space
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("reports", "figures", "film", "logs"), resolved_config_yaml=K.to_yaml())
CATALOGUE = lanes.load_catalogue(TEAM_ROOT / CATALOGUE_PATH if not CATALOGUE_PATH.is_absolute() else CATALOGUE_PATH)
LANES = lanes.select(CATALOGUE, LANE_IDS)
REFERENCE_ID, PREVIEW_ID = LANES[0].id, LANES[1].id
if CATALOGUE[REFERENCE_ID].role != "reference" or CATALOGUE[PREVIEW_ID].material_model != "preview" or CATALOGUE[PREVIEW_ID].backend != "rtx" or CATALOGUE[PREVIEW_ID].mode != "PathTracing":
    raise ValueError(f"the first two lanes must be the reference and the path tracer on the preview materials, got {REFERENCE_ID} ({CATALOGUE[REFERENCE_ID].role}) and {PREVIEW_ID}")
for lane_id in (UNRECONSTRUCTED_ID, *CONTROLS):
    if lane_id not in CATALOGUE:
        raise KeyError(f"lane {lane_id!r} is not in the catalogue {CATALOGUE_PATH}")
if GRANTED.budget_mib < REQUIRED_MIB:
    report.blocked("BUDGET", f"granted {GRANTED.budget_mib} MiB against required {REQUIRED_MIB} MiB", slices=GRANTED.shards)
    raise RuntimeError(f"budget {GRANTED.budget_mib} MiB is below the {REQUIRED_MIB} MiB one launch needs; resubmit with more slices")
FREE_GIB = shutil.disk_usage(WORKSPACE).free / 2**30
if FREE_GIB < REQUIRED_FREE_GIB:
    report.blocked("SPACE", f"{FREE_GIB:,.0f} GiB free on the attempt's volume against required {REQUIRED_FREE_GIB} GiB", path=str(WORKSPACE))
    raise RuntimeError(f"{FREE_GIB:,.0f} GiB free under {WORKSPACE}, below the {REQUIRED_FREE_GIB} GiB this stage needs; free space rather than shrink the film")
display(pd.DataFrame([{"lane": lane.id, "backend": lane.backend, "mode": lane.mode, "material_model": lane.material_model, "normal_inputs": lane.preview_normal_inputs if lane.material_model == "preview" else "", "role": lane.role, "temporal": lane.mode in TEMPORAL_MODES} for lane in LANES]))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} lanes={len(LANES)} reference={REFERENCE_ID} preview={PREVIEW_ID} budget_mib={GRANTED.budget_mib} free_gib={FREE_GIB:,.0f} resume={RESUME}")

# %% [markdown]
# ## 3. Views, Stages & Gain
#
# ### 3.1 Retained Views Per Preset
#
# Each lighting preset's retained cameras and calibrated exposure come from its own validation report on this release, and each view names the preset it is rendered under.

# %%
# read every preset's retained views and tag them with their lighting variant
VIEWS_BY_PRESET = {}
PRESET_STAGE = report.start("VIEWS", presets=len(PRESETS), views_per_preset=VIEW_COUNT)
for preset in report.track(PRESET_STAGE, PRESETS):
    report_path = RENDERS_ROOT / preset / "capture_report.json"
    VIEWS_BY_PRESET[preset] = [{**view, "name": f"{preset}__{view['name']}", "variant": {"set": VARIANT_SET, "selection": preset}} for view in raster.retained_views(report_path, count=VIEW_COUNT)]
    print(f"[VIEWS preset] preset={preset} views={len(VIEWS_BY_PRESET[preset])} exposure_s={VIEWS_BY_PRESET[preset][0]['exposure_time_s']} report={report_path} sha256={run.sha256_file(report_path)[:16]}")
ALL_VIEWS = [view for preset in PRESETS for view in VIEWS_BY_PRESET[preset]]
VIEW_BY_NAME = {view["name"]: view for view in ALL_VIEWS}
if FOCUS_VIEW not in VIEW_BY_NAME:
    raise KeyError(f"focus view {FOCUS_VIEW!r} is not among the rendered views {sorted(VIEW_BY_NAME)}")
FOCUS = VIEW_BY_NAME[FOCUS_VIEW]
FOCUS_PRESET = FOCUS["variant"]["selection"]
PRESET_STAGE.done("MEASURED", views=len(ALL_VIEWS), focus=FOCUS_VIEW)
display(pd.DataFrame(ALL_VIEWS)[["name", "focal_length_mm", "exposure_time_s"]])

# %% [markdown]
# ### 3.2 Lighting Wrappers For The Raster Lanes
#
# Storm and nvdiffrast read a composed stage and cannot switch a variant between views, so each preset gets a wrapper that selects its lighting variant over the release. Each wrapper is reopened and its selection read back.

# %%
# author and verify one lighting wrapper per preset
from pxr import Usd  # noqa: E402 - the USD bindings, needed only from here

LIT_PRESETS = sorted({*PRESETS, FILM_PRESET})
LIT = {}
LIT_STAGE = report.start("LIGHTING WRAPPERS", presets=len(LIT_PRESETS), variant_prim=VARIANT_PRIM, variant_set=VARIANT_SET)
for preset in report.track(LIT_STAGE, LIT_PRESETS):
    path = WORKSPACE / "stages" / preset / f"release_lit_{preset}.usda"
    record = materialvariant.author_wrapper(RELEASE_STAGE, path, selection=preset, variant_set=VARIANT_SET)
    # the stage must outlive the prim read from it
    wrapper = Usd.Stage.Open(str(path))
    held = wrapper.GetPrimAtPath(VARIANT_PRIM).GetVariantSets().GetVariantSet(VARIANT_SET).GetVariantSelection()
    if held != preset:
        raise RuntimeError(f"lighting wrapper {path} holds {held!r}, not {preset!r}")
    LIT[preset] = path
    print(f"[LIT] preset={preset} wrapper={path} prims={len(record['prims'])} held={held}")
LIT_STAGE.done("MEASURED", wrappers=len(LIT))

# %% [markdown]
# ### 3.3 Display Gain From The v2 Fixtures
#
# RTX writes its frame linear in radiance at a ratio to the exposure-gain model that `lane_fixtures_v1` measured on this release's fixture targets. The reference renders the nearest fixture range at each preset's exposure, and each preset's display gain for Storm and nvdiffrast is the model gain times the ratio the reference showed, as `raster_tradeoff_v1` does.

# %%
# measure the reference's gain on the v2 fixture targets at each preset's exposure
SAMPLER.set_phase("gain")
if not FIXTURE_CERTIFICATE or not Path(FIXTURE_CERTIFICATE).is_file():
    raise FileNotFoundError(f"EXPLAINER_FIXTURE_CERTIFICATE={FIXTURE_CERTIFICATE!r} is not a file; the raster lanes' display gain is calibrated on a lane_fixtures_v1 fixture stage of this release")
CERT_FILE = Path(FIXTURE_CERTIFICATE)
CERT = json.loads(CERT_FILE.read_text(encoding="utf-8"))
FIXTURE_RUN = CERT_FILE.parent.parent
FIXTURE_STAGE, FIXTURE_PLAN_PATH = FIXTURE_RUN / "fixture" / "fixtures.usda", FIXTURE_RUN / "fixture" / "plan.json"
RELEASE_SHA = run.sha256_file(RELEASE_STAGE)
if CERT["release"]["sha256"] != RELEASE_SHA:
    raise ValueError(f"fixture certificate measured release sha256 {CERT['release']['sha256'][:16]}, this stage renders {RELEASE_SHA[:16]}")
if CERT["encoding"].get(CERT["reference"], {}).get("encoding") != "linear":
    raise ValueError(f"fixture certificate reads its reference {CERT['reference']} as {CERT['encoding'].get(CERT['reference'])}; the display gain assumes a linear frame")
for path in (CERT_FILE, FIXTURE_STAGE, FIXTURE_PLAN_PATH):
    RUN.register(path, role="input")
FIXTURE_PLAN = json.loads(FIXTURE_PLAN_PATH.read_text(encoding="utf-8"))
FIXTURE_SENSOR = lanefixtures.Sensor(**CERT["sensor"])
GAIN_GROUP = min(FIXTURE_PLAN["groups"], key=lambda g: g["range_m"])
GAIN_PRESETS = LIT_PRESETS
PRESET_EXPOSURE = {preset: raster.retained_views(RENDERS_ROOT / preset / "capture_report.json", count=1)[0]["exposure_time_s"] for preset in GAIN_PRESETS}
MODEL_GAINS = {preset: lanefixtures.rtx_exposure_gain(PRESET_EXPOSURE[preset], EXPOSURE_KNOBS["EXPOSURE_FILM_ISO"], EXPOSURE_KNOBS["EXPOSURE_F_NUMBER"], EXPOSURE_KNOBS["EXPOSURE_RESPONSIVITY"]) for preset in GAIN_PRESETS}
GAIN_VIEWS = [{**lanefixtures.views({"groups": [GAIN_GROUP]}, FIXTURE_SENSOR, PRESET_EXPOSURE[preset])[0], "name": f"gain_{preset}", "settle_frames": 0} for preset in GAIN_PRESETS]
print(f"[GAIN start] certificate={CERT_FILE} sha256={run.sha256_file(CERT_FILE)[:16]} fixture_stage_sha256={run.sha256_file(FIXTURE_STAGE)[:16]} reference={REFERENCE_ID} range_m={GAIN_GROUP['range_m']} views={len(GAIN_VIEWS)} certificate_ratio={CERT.get('reference_gain_ratio')}", flush=True)
reference_lane = CATALOGUE[REFERENCE_ID]
GAIN_RESULT = raster.capture_lane(reference_lane, release=FIXTURE_STAGE, views=GAIN_VIEWS, out_dir=WORKSPACE / "captures" / "gain" / REFERENCE_ID, work_dir=WORKSPACE / "stages" / "fixture", knobs=RTX_KNOBS, width=FIXTURE_SENSOR.width, height=FIXTURE_SENSOR.height, total_spp=TOTAL_SPP, clipping=CLIPPING, annotators=ANNOTATORS, require_semantic_classes=2, timeout_s=TIMEOUT_S, cache=cache.Cache(WORKSPACE / "cache" / "gain", enabled=RESUME), repeat=0, resume=RESUME)
if not GAIN_RESULT.ok:
    raise RuntimeError(f"the fixture gain launch failed: {GAIN_RESULT.status} {GAIN_RESULT.reason}")
GAIN_ROWS = []
GAIN_STAGE = report.start("DISPLAY GAIN", presets=len(GAIN_PRESETS), launch=GAIN_RESULT.status)
for preset, view in report.track(GAIN_STAGE, list(zip(GAIN_PRESETS, GAIN_VIEWS, strict=True))):
    frame = raster.load_view(reference_lane, GAIN_RESULT, view["name"], gain=MODEL_GAINS[preset])
    luma = np.clip(np.nan_to_num(np.asarray(frame["hdr"][..., :3], dtype=np.float64)), 0, None) @ np.asarray(regression.LUMA_WEIGHTS, dtype=np.float64)
    expected = {k: CERT["albedo"][k] * CERT["sun"]["irradiance_luma"] / math.pi * MODEL_GAINS[preset] for k in ("target", "backdrop")}
    measured = pd.DataFrame(lanefixtures.measure(luma, frame["distance"], GAIN_GROUP, FIXTURE_SENSOR, window_px=GAIN_EDGE_WINDOW_PX, expected_linear=expected))
    GAIN_ROWS.append({"preset": preset, "exposure_time_s": view["exposure_time_s"], "model_gain": MODEL_GAINS[preset], "target_ratio_median": float(measured["target_radiometric_ratio"].median()), "target_ratio_spread": float(measured["target_radiometric_ratio"].max() - measured["target_radiometric_ratio"].min()), "worst_edge_error_px": float(measured["worst_edge_error_px"].max())})
GAIN_STAGE.done("MEASURED", presets=len(GAIN_ROWS))
GAIN_TABLE = pd.DataFrame(GAIN_ROWS)
GAIN_TABLE["over_certificate_ratio"] = GAIN_TABLE["target_ratio_median"] / float(CERT["reference_gain_ratio"])
GAINS = {row.preset: row.model_gain * row.target_ratio_median for row in GAIN_TABLE.itertuples()}
display(GAIN_TABLE)
print(f"[GAIN] ratios={GAIN_TABLE.set_index('preset')['target_ratio_median'].round(5).to_dict()} over_certificate={GAIN_TABLE.set_index('preset')['over_certificate_ratio'].round(5).to_dict()} display_gains={ {k: f'{v:.4g}' for k, v in GAINS.items()} }")

# %% [markdown]
# ## 4. Seven Lanes, Same Views
#
# ### 4.1 Still Captures
#
# Every RTX lane renders every preset's views in one launch, the temporal lanes after the settle frames at each pose; every raster lane renders once per preset on that preset's wrapper. Launches resume from a cache or an identity marker.

# %%
# capture every lane on every retained view
SAMPLER.set_phase("stills")


def views_for(lane: lanes.Lane, views: list[dict]) -> list[dict]:
    """The views as one lane renders them, with the settle frames when it accumulates."""
    return [{**v, "settle_frames": SETTLE_FRAMES if lane.mode in TEMPORAL_MODES else 0} for v in views]


def capture(lane: lanes.Lane, views: list[dict], out_dir: Path, *, stage_path: Path | None = None, annotators: str = ANNOTATORS, timeout_s: float = TIMEOUT_S, knobs: dict | None = None, **extra) -> raster.ProbeResult:
    """One launch of one lane: the release for RTX with the lighting variant switched per view, the preset wrapper for the raster lanes."""
    rtx = lane.backend == "rtx"
    stage = stage_path or (RELEASE_STAGE if rtx else LIT[views[0]["variant"]["selection"]])
    work_dir = WORKSPACE / "stages" / ("release" if rtx else views[0]["variant"]["selection"])
    flags = [*(["--variant-prim", VARIANT_PRIM] if rtx and any("variant" in v for v in views) else []), *extra.pop("extra_flags", [])]
    return raster.capture_lane(lane, release=stage, views=views, out_dir=out_dir, work_dir=work_dir, knobs=knobs or RTX_KNOBS, width=WIDTH, height=HEIGHT, total_spp=extra.pop("total_spp", TOTAL_SPP), clipping=CLIPPING, annotators=annotators, require_semantic_classes=2 if "semantic_segmentation" in annotators else 0, timeout_s=timeout_s, cache=cache.Cache(WORKSPACE / "cache" / out_dir.name, enabled=RESUME), repeat=0, resume=RESUME, extra_flags=flags or None, **extra)


STILL_JOBS = []
for lane in LANES:
    if lane.backend == "rtx":
        STILL_JOBS.append((lane, "all", views_for(lane, ALL_VIEWS)))
    else:
        STILL_JOBS.extend((lane, preset, views_for(lane, VIEWS_BY_PRESET[preset])) for preset in PRESETS)
STILLS: dict[tuple[str, str], raster.ProbeResult] = {}
LAUNCH_ROWS = []
STILL_STAGE = report.start("STILL CAPTURES", launches=len(STILL_JOBS), px=f"{WIDTH}x{HEIGHT}", views=len(ALL_VIEWS))
bar = tqdm(STILL_JOBS, desc="still launches", unit="launch")
for lane, preset, views in bar:
    result = capture(lane, views, WORKSPACE / "captures" / "stills" / preset / lane.id)
    STILLS[(lane.id, preset)] = result
    LAUNCH_ROWS.append({"part": "stills", "lane": lane.id, "preset": preset, "status": result.status, "reason": result.reason, "launch_s": round(result.elapsed_s, 2), "views": len(views)})
    bar.set_postfix_str(f"{lane.id} {preset} {result.status} ok={sum(r.ok for r in STILLS.values())}/{len(STILLS)}")
    print(f"[STILL done] lane={lane.id} preset={preset} status={result.status} launch_s={result.elapsed_s:,.1f} reason={result.reason or 'none'}", flush=True)
bar.close()
STILL_STAGE.done("MEASURED" if all(r.ok for r in STILLS.values()) else "FAILED", ok=sum(r.ok for r in STILLS.values()), failed=[k for k, r in STILLS.items() if not r.ok])
display(pd.DataFrame(LAUNCH_ROWS))

# %% [markdown]
# ### 4.2 Frames & Comparison With Both Anchors
#
# Every capture is read as the eight-bit display frame each lane delivers, the raster lanes under the preset's display gain, and compared with the reference and with the path tracer on the preview materials. For the preview lanes the distance from the reference splits into a material part and a renderer part. The dark-region agreement asks, of the reference's dark target pixels, what share the lane also renders dark: shadows and dark materials both count, so a lane that casts no shadow scores low.

# %%
# load every frame and compare every lane with both anchors on every view
FRAMES: dict[tuple[str, str], dict] = {}
LOAD_STAGE = report.start("FRAMES", launches=sum(r.ok for r in STILLS.values()))
for (lane_id, preset), result in report.track(LOAD_STAGE, [(k, r) for k, r in STILLS.items() if r.ok]):
    for view in (ALL_VIEWS if preset == "all" else VIEWS_BY_PRESET[preset]):
        FRAMES[(lane_id, view["name"])] = raster.load_view(CATALOGUE[lane_id], result, view["name"], gain=GAINS[view["variant"]["selection"]])
LOAD_STAGE.done("MEASURED", frames=len(FRAMES))


def dark_agreement(reference: dict, candidate: dict) -> float:
    """Share of the reference's dark target pixels the lane also renders dark."""
    target = np.isfinite(reference["distance"])
    ref_luma, lane_luma = lanemetrics.luma_linear(reference["rgba"]), lanemetrics.luma_linear(candidate["rgba"])
    if not target.any():
        return float("nan")
    median = float(np.median(ref_luma[target]))
    dark = target & (ref_luma < SHADOW_DARK_FRACTION * median)
    lane_median = float(np.median(lane_luma[target])) if target.any() else 0.0
    return float((lane_luma[dark] < SHADOW_DARK_FRACTION * max(lane_median, 1e-9)).mean()) if dark.any() else float("nan")


PER_VIEW_ROWS = []
COMPARE_STAGE = report.start("COMPARE", lanes=len(LANES), views=len(ALL_VIEWS), anchors=f"{REFERENCE_ID},{PREVIEW_ID}")
for lane in report.track(COMPARE_STAGE, LANES):
    for view in ALL_VIEWS:
        cand = FRAMES.get((lane.id, view["name"]))
        if cand is None:
            continue
        row = {"lane": lane.id, "view": view["name"], "preset": view["variant"]["selection"], "renderer_s": cand.get("renderer_s"), "delivered_s": cand.get("delivered_s")}
        for anchor_id, tag in ((REFERENCE_ID, "ref"), (PREVIEW_ID, "preview")):
            anchor = FRAMES.get((anchor_id, view["name"]))
            if anchor is None:
                continue
            metrics = lanemetrics.compare(anchor["rgba"], cand["rgba"], xp=xp, gaussian=GAUSSIAN, tile=TILE_PX, reference_distance=anchor["distance"], lane_distance=cand["distance"], reference_classes=anchor["semantic"], class_names=anchor["class_names"], lane_classes=cand.get("semantic"), lane_class_names=cand.get("class_names") or None)
            row.update({f"{k}__{tag}": v for k, v in metrics.items() if not k.startswith("class_pixels") and (not k.startswith("class_mad") or k.split("::")[1] in REGION_CLASSES)})
        row["dark_agreement__ref"] = dark_agreement(FRAMES[(REFERENCE_ID, view["name"])], cand)
        PER_VIEW_ROWS.append(row)
PER_VIEW = pd.DataFrame(PER_VIEW_ROWS)
COMPARE_STAGE.done("MEASURED", rows=len(PER_VIEW))
LANE_MEANS = PER_VIEW.groupby("lane", sort=False)[["mapd_levels__ref", "ssim__ref", "mapd_levels__preview", "dark_agreement__ref", "renderer_s"]].agg({"mapd_levels__ref": "mean", "ssim__ref": "mean", "mapd_levels__preview": "mean", "dark_agreement__ref": "mean", "renderer_s": "median"})
display(LANE_MEANS.round(4))
print(f"[COMPARE] rows={len(PER_VIEW)} lanes={PER_VIEW['lane'].nunique()} mapd_vs_ref={LANE_MEANS['mapd_levels__ref'].round(3).to_dict()}")

# %% [markdown]
# ### 4.3 The Same View In Every Lane
#
# One view per preset, every lane in its own column: the frame, its difference from the reference, a magnified crop where the reference shows its strongest edges, and on the focus view a second crop on the lower mirror segments, where the gold mirror shows what it reflects. Each crop's sidecar names the classes the reference labels inside it.

# %%
# draw the side-by-side for one view per preset


def edge_crop(reference: np.ndarray, side: int) -> tuple[int, int]:
    """Top-left corner of the square window with the most edge energy in the reference, found on the device."""
    luma = xp.asarray(lanemetrics.luma_linear(reference))
    energy = xp.abs(xp.diff(luma, axis=0))[:, :-1] + xp.abs(xp.diff(luma, axis=1))[:-1, :]
    pooled = cp_ndimage.uniform_filter(energy, size=side, mode="constant")
    y, x = (int(v) for v in np.unravel_index(int(xp.argmax(pooled)), pooled.shape))
    return int(np.clip(y - side // 2, 0, reference.shape[0] - side)), int(np.clip(x - side // 2, 0, reference.shape[1] - side))


def crop_classes(frame: dict, y0: int, x0: int, side: int) -> dict[str, float]:
    """Share of each class the reference labels inside a square crop, largest first."""
    ids, counts = xp.unique(xp.asarray(frame["semantic"])[y0:y0 + side, x0:x0 + side], return_counts=True)
    shares = sorted(zip((int(c) for c in counts.tolist()), (int(i) for i in ids.tolist()), strict=True), reverse=True)
    return {frame["class_names"].get(i, "UNLABELLED"): round(c / side**2, 4) for c, i in shares}


SIDE_FIGURES = {}
CROP_SIDE = 64
for preset in tqdm(PRESETS, desc="side-by-side views", unit="view"):
    view = FOCUS if preset == FOCUS_PRESET else VIEWS_BY_PRESET[preset][min(1, len(VIEWS_BY_PRESET[preset]) - 1)]
    ref = FRAMES[(REFERENCE_ID, view["name"])]["rgba"]
    y0, x0 = edge_crop(ref, CROP_SIDE)
    detail = view is FOCUS
    classes = {"crop": crop_classes(FRAMES[(REFERENCE_ID, view["name"])], y0, x0, CROP_SIDE)}
    if detail:
        classes["detail_crop"] = crop_classes(FRAMES[(REFERENCE_ID, view["name"])], DETAIL_CROP[1], DETAIL_CROP[0], DETAIL_CROP[2])
    print(f"[SIDE start] preset={preset} view={view['name']} crop=({x0},{y0},{CROP_SIDE}) lanes={len(LANES)} classes={classes}")
    fig, axes = plt.subplots(4 if detail else 3, len(LANES), figsize=(3.3 * len(LANES), 10.6 if detail else 7.4), gridspec_kw={"height_ratios": [HEIGHT / WIDTH, HEIGHT / WIDTH, 1.0, 1.0] if detail else [HEIGHT / WIDTH, HEIGHT / WIDTH, 1.0]})
    for i, lane in enumerate(LANES):
        frame = FRAMES[(lane.id, view["name"])]["rgba"][..., :3]
        diff = np.abs(frame.astype(np.float32) - ref[..., :3].astype(np.float32)).mean(axis=2)
        row = PER_VIEW[(PER_VIEW["lane"] == lane.id) & (PER_VIEW["view"] == view["name"])].iloc[0]
        kind = "rasterized" if lane.backend != "rtx" else "ray traced"
        axes[0, i].imshow(frame)
        axes[0, i].add_patch(plt.Rectangle((x0, y0), CROP_SIDE, CROP_SIDE, fill=False, ec="#76b900", lw=1.0))
        axes[0, i].set_title(f"{lane.id}\n{kind}, {row['mapd_levels__ref']:.2f} levels", fontsize=8, color="#3d7a00" if kind == "rasterized" else "black")
        axes[1, i].imshow(np.clip(diff / 64.0, 0, 1), cmap="magma", vmin=0, vmax=1)
        axes[2, i].imshow(frame[y0:y0 + CROP_SIDE, x0:x0 + CROP_SIDE], interpolation="nearest")
        if detail:
            dx, dy, dside = DETAIL_CROP
            axes[0, i].add_patch(plt.Rectangle((dx, dy), dside, dside, fill=False, ec="#c0392b", lw=1.0))
            axes[3, i].imshow(frame[dy:dy + dside, dx:dx + dside], interpolation="nearest")
        for a in axes[:, i]:
            a.set_xticks([])
            a.set_yticks([])
    axes[1, 0].set_ylabel("difference, 0 to 64 levels", fontsize=8)
    axes[2, 0].set_ylabel(f"{CROP_SIDE} px crop, strongest edges", fontsize=8)
    if detail:
        axes[3, 0].set_ylabel(f"{DETAIL_CROP[2]} px crop, mirror detail", fontsize=8)
    fig.suptitle(f"{view['name']} on JWST v2: every lane's eight-bit display frame", fontsize=11)
    fig.tight_layout()
    rows = PER_VIEW[PER_VIEW["view"] == view["name"]][["lane", "mapd_levels__ref", "ssim__ref", "mapd_levels__preview", "renderer_s"]]
    SIDE_FIGURES[preset] = figures.publish(fig, RUN.dir("figures") / f"side_by_side__{view['name']}.png", subject=f"every lane's display frame of {view['name']}, its difference from the reference and a crop at the reference's strongest edges", sidecar={"view": view["name"], "crop": {"x0": x0, "y0": y0, "side": CROP_SIDE}, "detail_crop": list(DETAIL_CROP) if detail else None, "crop_classes": classes, "rows": rows.round(6).to_dict(orient="records")})
    print(f"[SIDE] preset={preset} figure={SIDE_FIGURES[preset]}")

# %% [markdown]
# ## 5. Two Ways To Find What The Camera Sees
#
# A rasterizer loops over triangles: it projects each triangle's corners onto the image, fills every pixel whose centre falls inside, and keeps the nearest triangle per pixel in a depth buffer. A ray tracer loops over pixels: it sends rays from the camera through each pixel and asks an acceleration structure which surface each ray meets first. Both answer the same question, which surface each pixel shows, and on one sample per pixel both give a hard staircase along an edge. The difference shows in how the answer is found, which the traces in section 9 read, and in how many samples each pixel averages, which this section resolves.
#
# ### 5.1 The Rasterizers' Focus Captures
#
# nvdiffrast renders the focus view once more with its intermediate buffers, one pixel window per configured window at K by K sub-samples, and the prim-by-prim build-up; Storm renders it with its colour, prim codes, eye-space normals and the configured draw mode.

# %%
# capture the focus view through both rasterizers with their intermediate outputs
SAMPLER.set_phase("focus")
NVDR_LANE = next(lane for lane in LANES if lane.backend == "nvdiffrast")
STORM_LANE = next(lane for lane in LANES if lane.backend == "storm")
FOCUS_GAIN = GAINS[FOCUS_PRESET]
nvdr_views = [{**FOCUS, "name": "focus", "buffers": True, "window": {"px": list(WINDOWS[0]), "ssaa": WINDOW_SSAA}, "build_up": {"steps": BUILDUP_STEPS, "gain": FOCUS_GAIN}}]
nvdr_views += [{**FOCUS, "name": f"focus_window_{i}", "window": {"px": list(window), "ssaa": WINDOW_SSAA}} for i, window in enumerate(WINDOWS[1:], start=1)]
storm_views = [{**FOCUS, "name": "focus", "buffers": True, "draw_mode": STORM_DRAW_MODE}]
FOCUS_STAGE = report.start("FOCUS CAPTURES", view=FOCUS_VIEW, windows=len(WINDOWS), ssaa=WINDOW_SSAA, build_up_steps=BUILDUP_STEPS, draw_mode=STORM_DRAW_MODE)
NVDR_FOCUS = capture(NVDR_LANE, nvdr_views, WORKSPACE / "captures" / "focus" / NVDR_LANE.id)
STORM_FOCUS = capture(STORM_LANE, storm_views, WORKSPACE / "captures" / "focus" / STORM_LANE.id)
for result in (NVDR_FOCUS, STORM_FOCUS):
    LAUNCH_ROWS.append({"part": "focus", "lane": result.lane, "preset": FOCUS_PRESET, "status": result.status, "reason": result.reason, "launch_s": round(result.elapsed_s, 2), "views": len(result.payload.get("captures", []))})
    FOCUS_STAGE.step(lane=result.lane, status=result.status, launch_s=round(result.elapsed_s, 2), views=len(result.payload.get("captures", [])))
    if not result.ok:
        raise RuntimeError(f"the focus capture of {result.lane} failed: {result.status} {result.reason}; log={result.log_path}")
FOCUS_STAGE.done("MEASURED", nvdiffrast_s=round(NVDR_FOCUS.elapsed_s, 1), storm_s=round(STORM_FOCUS.elapsed_s, 1))
NVDR_CAPTURES = {c["view"]: c for c in NVDR_FOCUS.payload["captures"]}
STORM_CAPTURES = {c["view"]: c for c in STORM_FOCUS.payload["captures"]}


def buffer(result: raster.ProbeResult, entry: dict) -> np.ndarray:
    """One saved buffer of a capture record, .npy or .npz."""
    path = result.out_dir / entry["path"]
    return np.load(path)["array"] if path.suffix == ".npz" else np.load(path)


print(f"[FOCUS] nvdiffrast stage buffers={sorted(NVDR_CAPTURES['focus'].get('stage_buffers', {}))} windows={[v for v in NVDR_CAPTURES if 'window' in NVDR_CAPTURES[v]]} build_up_steps={len(NVDR_CAPTURES['focus'].get('build_up', {}).get('steps', []))} storm draw_mode={STORM_CAPTURES['focus'].get('draw_mode')} storm offers={STORM_FOCUS.payload.get('features', {}).get('draw_modes')}")

# %% [markdown]
# ### 5.2 One Pixel Window, Resolved
#
# The window render gives, for every pixel, the triangle under each of K by K sub-samples. The middle sub-sample is the pixel centre, so it is exactly what a one-sample rasterizer shows; the share of sub-samples on the window's subject is the pixel's true coverage. Beside them: nvdiffrast's own frame (a 2 by 2 supersample), Storm's and Minimal's one-sample frames, and the path tracer's frame, which averages many rays per pixel.

# %%
# measure coverage four ways in every window and check the window against the full-frame raster
WINDOW_ROWS, WINDOW_DATA = [], []
WINDOW_STAGE = report.start("WINDOWS", windows=len(WINDOWS), ssaa=WINDOW_SSAA)
full_tri = buffer(NVDR_FOCUS, NVDR_CAPTURES["focus"]["stage_buffers"]["triangle_id"])
full_inst = buffer(NVDR_FOCUS, NVDR_CAPTURES["focus"]["buffers"]["instance_id"])
for index, window in report.track(WINDOW_STAGE, list(enumerate(WINDOWS))):
    record = NVDR_CAPTURES["focus" if index == 0 else f"focus_window_{index}"]["window"]
    data = {name: buffer(NVDR_FOCUS, entry) for name, entry in record["buffers"].items()}
    x0, y0, w, h = window
    k = WINDOW_SSAA
    tri_hi, inst_hi = data["window_triangle_id"], data["window_instance_id"]
    covered_inst = inst_hi[inst_hi >= 0]
    subject = int(np.bincount(covered_inst).argmax()) if covered_inst.size else -1
    blocks = (inst_hi == subject).reshape(h, k, w, k)
    coverage = blocks.mean(axis=(1, 3))
    centre_tri = tri_hi[k // 2::k, k // 2::k]
    centre_inst = inst_hi[k // 2::k, k // 2::k]
    centre_raster = (centre_inst == subject).astype(float)
    triangle_match = float((centre_tri == full_tri[y0:y0 + h, x0:x0 + w]).mean())
    prim_match = float((centre_inst == full_inst[y0:y0 + h, x0:x0 + w]).mean())
    edge_mask = (coverage > 0) & (coverage < 1)
    partial = int(edge_mask.sum())
    # each lane's value is read between its own levels just inside and just outside the edge, so shading across the subject does not scale it
    near = cp.asnumpy(cp_ndimage.binary_dilation(cp.asarray(edge_mask), iterations=2, brute_force=True))
    inside_near, outside_near = near & (coverage >= 1.0), near & (coverage <= 0.0)
    lane_values, lane_levels = {}, {}
    for lane in LANES:
        luma = lanemetrics.luma_linear(FRAMES[(lane.id, FOCUS_VIEW)]["rgba"])[y0:y0 + h, x0:x0 + w]
        level_in = float(np.median(luma[inside_near])) if inside_near.any() else float("nan")
        level_out = float(np.median(luma[outside_near])) if outside_near.any() else float("nan")
        lane_levels[lane.id] = (level_in, level_out)
        lane_values[lane.id] = (luma - level_out) / (level_in - level_out) if np.isfinite(level_in) and np.isfinite(level_out) and level_in > level_out else luma * np.nan
    instance = NVDR_FOCUS.payload["instances"][subject] if subject >= 0 else {"prim": "none", "class": "none"}
    subject_prim = instance["prim"]
    row = {"window": index, "x0": x0, "y0": y0, "w": w, "h": h, "ssaa": k, "subject_instance": subject, "subject_prim": subject_prim, "subject_class": instance["class"], "partial_pixels": partial, "centre_prim_matches_full_frame": prim_match, "centre_triangle_matches_full_frame": triangle_match, "triangles_touching": int(len(data["window_triangles"]))}
    for lane in LANES:
        values = lane_values[lane.id]
        row[f"{lane.id}__edge_abs_error_vs_coverage"] = float(np.nanmean(np.abs(values[edge_mask] - coverage[edge_mask]))) if edge_mask.any() and np.isfinite(values[edge_mask]).any() else float("nan")
        row[f"{lane.id}__levels_in_out"] = f"{lane_levels[lane.id][0]:.4f},{lane_levels[lane.id][1]:.4f}"
    row["centre_raster__edge_abs_error_vs_coverage"] = float(np.abs(centre_raster[edge_mask] - coverage[edge_mask]).mean()) if partial else float("nan")
    WINDOW_ROWS.append(row)
    WINDOW_DATA.append({"coverage": coverage, "centre_raster": centre_raster, "lanes": lane_values, "vertices": data["window_vertices_px"], "triangle_instance": data["window_triangle_instance"], "subject": subject, "window": window, "color_hi": data["window_color"]})
WINDOW_TABLE = pd.DataFrame(WINDOW_ROWS)
WINDOW_STAGE.done("MEASURED", windows=len(WINDOW_TABLE))
display(WINDOW_TABLE.T)
LE04 = bool((WINDOW_TABLE["partial_pixels"] > 0).all() and (WINDOW_TABLE["centre_prim_matches_full_frame"] >= WINDOW_MATCH_MIN).all())
print(f"[WINDOW] LE-04={'PASS' if LE04 else 'FAIL'} partial_pixels={WINDOW_TABLE['partial_pixels'].tolist()} centre_prim_match={WINDOW_TABLE['centre_prim_matches_full_frame'].round(4).tolist()} centre_triangle_match={WINDOW_TABLE['centre_triangle_matches_full_frame'].round(4).tolist()} min={WINDOW_MATCH_MIN} subject={WINDOW_TABLE['subject_class'].tolist()} {WINDOW_TABLE['subject_prim'].tolist()}")

# %% [markdown]
# ### 5.3 The Window, Seen
#
# The top row magnifies the same pixels in five renderings. The bottom row draws the pixel grid with the triangle edges the rasterizer projected and the pixel centres it tested, the true coverage of each pixel, and each lane's value along the edge against that true coverage: a one-sample lane sits at zero or one, a supersampled lane steps between, and the path tracer follows the line.

# %%
# draw the first window: crops, the projected triangles over the pixel grid, the coverage and the per-lane values
data = WINDOW_DATA[0]
x0, y0, w, h = data["window"]
print(f"[WINDOW FIGURE start] window={data['window']} subject={data['subject']} triangles={len(data['vertices'])}")
shown = [REFERENCE_ID, "minimal_m3" if "minimal_m3" in LANE_IDS else LANES[2].id, STORM_LANE.id, NVDR_LANE.id]
fig = plt.figure(figsize=(18, 9.5))
grid = fig.add_gridspec(2, 5)
for column, lane_id in enumerate(shown):
    ax = fig.add_subplot(grid[0, column])
    ax.imshow(FRAMES[(lane_id, FOCUS_VIEW)]["rgba"][y0:y0 + h, x0:x0 + w, :3], interpolation="nearest", extent=(x0, x0 + w, y0 + h, y0))
    ax.set_title(f"{lane_id}\n{'rasterized' if CATALOGUE[lane_id].backend != 'rtx' else 'ray traced'}", fontsize=9)
ax = fig.add_subplot(grid[0, 4])
ax.imshow(data["coverage"], cmap="gray", vmin=0, vmax=1, interpolation="nearest", extent=(x0, x0 + w, y0 + h, y0))
ax.set_title(f"true coverage of the subject\n{WINDOW_SSAA} x {WINDOW_SSAA} sub-samples per pixel", fontsize=9)
ax = fig.add_subplot(grid[1, 0:2])
ax.imshow(data["centre_raster"], cmap="Greens", vmin=0, vmax=1.6, interpolation="nearest", extent=(x0, x0 + w, y0 + h, y0), alpha=0.8)
for tri, instance in zip(data["vertices"], data["triangle_instance"], strict=True):
    if instance != data["subject"]:
        continue
    loop = np.vstack([tri, tri[:1]])
    ax.plot(loop[:, 0], loop[:, 1], color="#c0392b", lw=0.8)
gx, gy = np.meshgrid(np.arange(x0, x0 + w) + 0.5, np.arange(y0, y0 + h) + 0.5)
ax.scatter(gx.ravel(), gy.ravel(), s=3, c=np.where(data["centre_raster"].ravel() > 0, "#1a1a1a", "#9a9a9a").tolist())
ax.set_xlim(x0, x0 + w)
ax.set_ylim(y0 + h, y0)
ax.set_xticks(np.arange(x0, x0 + w + 1, 8))
ax.set_yticks(np.arange(y0, y0 + h + 1, 8))
ax.grid(color="0.8", lw=0.3)
ax.set_title("rasterization: triangle edges projected onto the pixel grid (red); a pixel is filled when its centre (dot) is inside", fontsize=9)
ax = fig.add_subplot(grid[1, 2:4])
edge = (data["coverage"] > 0) & (data["coverage"] < 1)
order = np.argsort(data["coverage"][edge])
for lane_id, marker in zip(shown, ("o", "s", "^", "D"), strict=True):
    ax.scatter(data["coverage"][edge][order], data["lanes"][lane_id][edge][order], s=12, marker=marker, label=lane_id, alpha=0.75)
ax.scatter(data["coverage"][edge], data["centre_raster"][edge], s=10, marker="x", color="k", label="pixel-centre raster", alpha=0.5)
ax.plot([0, 1], [0, 1], color="0.5", ls="--", lw=1)
ax.set_xlabel("true coverage of the pixel")
ax.set_ylabel("lane value between its own levels just outside (0) and inside (1) the edge")
ax.set_title("edge pixels: each lane's value against the true coverage", fontsize=9)
ax.legend(fontsize=7)
ax = fig.add_subplot(grid[1, 4])
ax.imshow(np.clip(data["color_hi"] * FOCUS_GAIN, 0, 1), interpolation="nearest")
ax.set_title(f"nvdiffrast at {WINDOW_SSAA} x {WINDOW_SSAA} per pixel", fontsize=9)
ax.set_xticks([])
ax.set_yticks([])
fig.suptitle(f"{FOCUS_VIEW}, window x {x0}..{x0 + w}, y {y0}..{y0 + h}: the subject is {WINDOW_TABLE.loc[0, 'subject_class']} {WINDOW_TABLE.loc[0, 'subject_prim'].split('/')[-2]}", fontsize=11)
fig.tight_layout()
FIGURE_WINDOW = figures.publish(fig, RUN.dir("figures") / "pixel_window.png", subject="one pixel window of the focus view: five renderings, the projected triangles over the pixel grid with the pixel centres, the true coverage and each lane's edge values against it", sidecar={"window": list(data["window"]), "ssaa": WINDOW_SSAA, "rows": WINDOW_TABLE.round(6).to_dict(orient="records"), "focus_view": FOCUS_VIEW, "gain": FOCUS_GAIN})
print(f"[WINDOW FIGURE] figure={FIGURE_WINDOW}")

# %% [markdown]
# ## 6. Inside The Rasterizers
#
# ### 6.1 nvdiffrast, Stage By Stage
#
# The rasterizer's first output is, per pixel, which triangle covers it and where inside that triangle (the barycentric weights) and how deep it is. Interpolating the corners' attributes with those weights gives the normal and the texture coordinates; the material's colour and the sun's direction give the diffuse and specular terms; a second rasterization from the sun, the shadow map, decides which points the sun reaches. The final frame is the sum, averaged over a 2 by 2 supersample.

# %%
# draw nvdiffrast's intermediate buffers for the focus view
stage = {name: buffer(NVDR_FOCUS, entry) for name, entry in NVDR_CAPTURES["focus"]["stage_buffers"].items()}
distance = buffer(NVDR_FOCUS, NVDR_CAPTURES["focus"]["buffers"]["distance_to_camera"])
print(f"[STAGES start] buffers={sorted(stage)} shapes={ {k: v.shape for k, v in stage.items()} }")


def hashed_colours(ids: np.ndarray) -> np.ndarray:
    """A distinct colour per id, black where the id is negative, by the build-up's multiplicative hash."""
    hashed = (np.clip(ids, 0, None).astype(np.int64) * 2654435761) % (2 ** 32)
    rgb = np.stack([(hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255], axis=-1).astype(np.float32) * 0.75 + 48.0
    return np.where((ids >= 0)[..., None], rgb, 0).astype(np.uint8)


def unit_to_rgb(vectors: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Unit vectors shown as colour, x red, y green, z blue, with a mid grey at zero."""
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.where(covered[..., None], np.clip(vectors / np.maximum(norm, 1e-9) * 0.5 + 0.5, 0, 1), 0)


covered = stage["triangle_id"] >= 0
bary = stage["barycentric"]
# empty pixels show black, as the rasterizer leaves them
SCALAR_MAP = plt.get_cmap("viridis").copy()
SCALAR_MAP.set_bad("black")
DEPTH_MAP = plt.get_cmap("cividis").copy()
DEPTH_MAP.set_bad("black")
panels = [
    ("1. triangle id per pixel", hashed_colours(stage["triangle_id"])),
    ("2. barycentric weights (u, v, 1-u-v)", np.where(covered[..., None], np.dstack([bary[..., 0], bary[..., 1], 1 - bary.sum(-1)]), 0)),
    ("3. depth: distance to camera", np.where(covered, distance, np.nan)),
    ("4. interpolated shading normal", unit_to_rgb(stage["shading_normal"], covered)),
    ("5. texture coordinates (u, v)", np.where(covered[..., None], np.dstack([np.mod(stage["uv"][..., 0], 1), np.mod(stage["uv"][..., 1], 1), np.zeros_like(stage["uv"][..., 0])]), 0)),
    ("6. material albedo", np.clip(stage["albedo"], 0, 1)),
    ("7. sun visibility from the shadow map", stage["sun_visibility"]),
    ("8. diffuse term (display gain)", np.clip(stage["diffuse"] * FOCUS_GAIN, 0, 1)),
    ("9. specular term (display gain)", np.clip(stage["specular"] * FOCUS_GAIN, 0, 1)),
    ("10. one sample at the pixel centre", np.clip(stage["color_centre_sample"] * FOCUS_GAIN, 0, 1)),
    ("11. final: 2 x 2 supersample average", FRAMES[(NVDR_LANE.id, FOCUS_VIEW)]["rgba"][..., :3]),
]
shadow_maps = NVDR_FOCUS.payload.get("shadow_maps", [])
fig, axes = plt.subplots(3, 4, figsize=(20, 9.6))
for ax, (title, image) in zip(axes.flat, panels, strict=False):
    ax.imshow(image, cmap=SCALAR_MAP if image.ndim == 2 else None, interpolation="nearest")
    ax.set_title(title, fontsize=9)
if shadow_maps:
    depth_map = np.load(NVDR_FOCUS.out_dir / shadow_maps[0]["path"])
    axes.flat[11].imshow(np.where(depth_map < 1.5, depth_map, np.nan), cmap=DEPTH_MAP)
    axes.flat[11].set_title(f"12. shadow map: depth seen from the sun ({shadow_maps[0]['reduction']}x min-pooled)", fontsize=9)
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle(f"nvdiffrast's pipeline on {FOCUS_VIEW}, JWST v2", fontsize=12)
fig.tight_layout()
FIGURE_STAGES = figures.publish(fig, RUN.dir("figures") / "raster_stages.png", subject="nvdiffrast's intermediate buffers for the focus view, from triangle ids to the final supersampled frame, with the sun's shadow map", sidecar={"view": FOCUS_VIEW, "buffers": NVDR_CAPTURES["focus"]["stage_buffers"], "shadow_maps": shadow_maps, "gain": FOCUS_GAIN, "covered_fraction": float(covered.mean()), "triangles_in_view": int(len(np.unique(stage["triangle_id"][covered])))})
print(f"[STAGES] figure={FIGURE_STAGES} covered_fraction={covered.mean():.4f} triangles_in_view={len(np.unique(stage['triangle_id'][covered])):,}")

# %% [markdown]
# ### 6.2 Storm's Buffers
#
# Storm, the OpenGL rasterizer inside USD, reports per pixel which prim it drew (its prim codes), the eye-space normal, the depth and the colour. When the build offers a wireframe draw mode, the same view is drawn once more with the triangle edges over the shaded surface.

# %%
# draw Storm's buffers for the focus view
storm_record = STORM_CAPTURES["focus"]
storm = {name: buffer(STORM_FOCUS, entry) for name, entry in storm_record["buffers"].items()}
print(f"[STORM BUFFERS start] buffers={sorted(storm)} draw_mode={storm_record.get('draw_mode')}")
storm_covered = np.isfinite(storm["distance_to_camera"])
panels = [("colour (display gain)", lanemetrics.display_from_linear(storm["HdrColor"], FOCUS_GAIN)[..., :3])]
if "prim_id_code" in storm:
    codes = storm["prim_id_code"].astype(np.int64)
    panels.append(("prim code per pixel", hashed_colours(np.where(storm_covered, codes, -1))))
panels.append(("depth: distance to camera", np.where(storm_covered, storm["distance_to_camera"], np.nan)))
if "Neye" in storm:
    panels.append(("eye-space normal", unit_to_rgb(storm["Neye"][..., :3], storm_covered)))
wire = (storm_record.get("draw_mode") or {}).get("buffer")
if wire and wire in storm:
    wire_frame = lanemetrics.display_from_linear(storm[wire], FOCUS_GAIN)[..., :3]
    dx, dy, dside = DETAIL_CROP
    panels.append((f"draw mode {STORM_DRAW_MODE}", wire_frame))
    # the triangle edges are a pixel wide, so the draw mode is shown magnified on the detail crop, with the shaded frame beside it at four times the gain
    panels.append((f"{STORM_DRAW_MODE}, detail crop, 4x gain", np.clip(lanemetrics.display_from_linear(storm[wire], 4 * FOCUS_GAIN)[dy:dy + dside, dx:dx + dside, :3], 0, 255)))
    panels.append(("shaded, detail crop, 4x gain", lanemetrics.display_from_linear(storm["HdrColor"], 4 * FOCUS_GAIN)[dy:dy + dside, dx:dx + dside, :3]))
    # the drawn edges alone: the wireframe frame minus the shaded frame, whatever the surface under them
    edges_only = np.abs(storm[wire][..., :3].astype(np.float64) - storm["HdrColor"][..., :3].astype(np.float64)).max(axis=-1)
    panels.append(("triangle edges Storm drew on the surfaces: wireframe minus shaded", (edges_only > 0) & storm_covered))
fig, axes = plt.subplots(2, -(-len(panels) // 2), figsize=(5 * -(-len(panels) // 2), 6.8))
for ax in np.atleast_1d(axes).flat:
    ax.axis("off")
for ax, (title, image) in zip(np.atleast_1d(axes).flat, panels, strict=False):
    ax.axis("on")
    ax.imshow(image, cmap=SCALAR_MAP if image.ndim == 2 else None, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle(f"Hydra Storm on {FOCUS_VIEW}, JWST v2" + ("" if wire else f"; the build offers no {STORM_DRAW_MODE}, so no wireframe is drawn"), fontsize=11)
fig.tight_layout()
FIGURE_STORM = figures.publish(fig, RUN.dir("figures") / "storm_buffers.png", subject="Storm's colour, prim codes, depth, eye-space normals and draw-mode frame for the focus view", sidecar={"view": FOCUS_VIEW, "buffers": storm_record["buffers"], "draw_mode": storm_record.get("draw_mode"), "draw_modes_offered": STORM_FOCUS.payload.get("features", {}).get("draw_modes"), "gain": FOCUS_GAIN})
print(f"[STORM BUFFERS] figure={FIGURE_STORM} panels={[p[0] for p in panels]}")

# %% [markdown]
# ## 7. Watch It Rasterize
#
# nvdiffrast draws the scene prim by prim in the order the stage stores it, and after each step the colour, the depth buffer and the triangle ids show what the depth test kept. A nearer prim drawn later overwrites a farther one; a farther prim drawn later leaves the nearer one standing. The shadow map is rebuilt at each step from the casters drawn so far, so shadows appear as their casters do.

# %%
# compose the build-up frames into a film and verify it
SAMPLER.set_phase("build_up")
BUILD = NVDR_CAPTURES["focus"]["build_up"]
BUILD_ROWS = pd.DataFrame([{k: v for k, v in row.items() if k != "files"} for row in BUILD["steps"]])
BUILD_DIR = RUN.dir("film") / "buildup_frames"
BUILD_DIR.mkdir(parents=True, exist_ok=True)
PANEL = (FILM_CELL[0], FILM_CELL[1])
FONTS = {size: ImageFont.truetype(str(FONT_PATH), size) for size in (20, 24)}
HOLD = int(round(BUILDUP_HOLD_S * FILM_FPS))
print(f"[BUILD-UP start] steps={len(BUILD['steps'])} hold_frames={HOLD} panel={PANEL} dir={BUILD_DIR}")


def compose_build(index: int) -> Path:
    """Compose build-up frame index from the colour, depth and triangle frames of its step."""
    step = BUILD["steps"][min(index, len(BUILD["steps"]) - 1)]
    canvas = Image.new("RGB", (PANEL[0] * 3, PANEL[1] + 96), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), f"nvdiffrast drawing {FOCUS_VIEW} on JWST v2 prim by prim, in stored order", fill=(240, 240, 240), font=FONTS[24])
    draw.text((14, 42), f"step {step['step']}/{len(BUILD['steps'])}: {step['triangles']:,} triangles, {step['prims']:,} prims drawn; last {step['last_class']} {step['last_prim'].split('/')[-1]}", fill=(200, 200, 200), font=FONTS[20])
    for column, (kind, label) in enumerate((("color", "colour"), ("depth", "depth buffer, nearer is brighter"), ("triangle", "triangle id"))):
        image = Image.open(NVDR_FOCUS.out_dir / step["files"][kind]).convert("RGB").resize(PANEL, Image.LANCZOS)
        canvas.paste(image, (column * PANEL[0], 96))
        draw.text((column * PANEL[0] + 12, 72), label, fill=(118, 185, 0), font=FONTS[20])
    out = BUILD_DIR / f"frame_{index:04d}.png"
    canvas.save(out, compress_level=3)
    return out


total_build = len(BUILD["steps"]) + HOLD
with ThreadPoolExecutor(max_workers=max(1, GRANTED.cpus or 1)) as pool:
    list(tqdm(pool.map(compose_build, range(total_build)), total=total_build, desc="build-up frames"))
BUILD_FILM = RUN.dir("film") / "buildup.mp4"
BUILD_PROBE = film.encode(BUILD_DIR / "frame_%04d.png", BUILD_FILM, fps=FILM_FPS, crf=FILM_CRF, ffmpeg=FFMPEG)
BUILD_OK = int(BUILD_PROBE["nb_read_frames"]) == total_build and BUILD_PROBE["r_frame_rate"] == f"{FILM_FPS}/1"
BUILD_SIDECAR = RUN.write_json(RUN.dir("film") / "buildup.sidecar.json", {"schema": "dt-buildup-film-v1", "run": RUN.identity(), "view": FOCUS_VIEW, "scene": str(RELEASE_STAGE), "lane": NVDR_LANE.id, "build_up": {k: v for k, v in BUILD.items() if k != "steps"}, "steps": BUILD_ROWS.to_dict(orient="records"), "hold_frames": HOLD, "film": {"path": str(BUILD_FILM), "bytes": BUILD_FILM.stat().st_size, "sha256": run.sha256_file(BUILD_FILM), "decoded": {k: v for k, v in BUILD_PROBE.items() if k != "command"}, "planned_frames": total_build}, "job_id": os.environ.get("SLURM_JOB_ID", "absent")}, role="report")
RUN.register(BUILD_FILM, role="film")
display(BUILD_ROWS.iloc[:: max(1, len(BUILD_ROWS) // 12)])
print(f"[BUILD-UP] film={BUILD_FILM} decoded_frames={BUILD_PROBE['nb_read_frames']}/{total_build} rate={BUILD_PROBE['r_frame_rate']} ok={BUILD_OK} bytes={BUILD_FILM.stat().st_size:,} sidecar={BUILD_SIDECAR}")

# %% [markdown]
# ### 7.1 Build-Up Key Frames
#
# Six steps of the build-up, from the first prims to the finished frame.

# %%
# show six build-up steps
picks = sorted({int(round(i)) for i in np.linspace(0, len(BUILD["steps"]) - 1, 6)})
print(f"[BUILD-UP FIGURE start] steps={[BUILD['steps'][i]['step'] for i in picks]}")
fig, axes = plt.subplots(2, len(picks), figsize=(3.6 * len(picks), 4.6))
for column, index in enumerate(picks):
    step = BUILD["steps"][index]
    axes[0, column].imshow(Image.open(NVDR_FOCUS.out_dir / step["files"]["color"]))
    axes[1, column].imshow(Image.open(NVDR_FOCUS.out_dir / step["files"]["triangle"]))
    axes[0, column].set_title(f"step {step['step']}: {step['triangles']:,} triangles", fontsize=8)
    for ax in axes[:, column]:
        ax.set_xticks([])
        ax.set_yticks([])
axes[0, 0].set_ylabel("colour", fontsize=8)
axes[1, 0].set_ylabel("triangle id", fontsize=8)
fig.tight_layout()
FIGURE_BUILD = figures.publish(fig, RUN.dir("figures") / "buildup_steps.png", subject="six steps of nvdiffrast drawing the focus view prim by prim, colour over triangle ids", sidecar={"steps": [BUILD_ROWS.iloc[i].to_dict() for i in picks], "film": str(BUILD_FILM)})
print(f"[BUILD-UP FIGURE] figure={FIGURE_BUILD}")

# %% [markdown]
# ## 8. How The Ray Tracers Converge
#
# A path tracer estimates each pixel by averaging random light paths, so its frame starts as noise and settles as samples accumulate; the reference uses the retained sample count. RTX Real-Time 2.0 traces a few rays per pixel per frame and reuses earlier frames at a still pose, so its frame settles over frames after the camera stops. Real-Time Legacy reconstructs its frame with DLSS and Ray Reconstruction, which smooth edges and noise at a cost in detail.
#
# ### 8.1 Ladder Captures
#
# Each path tracer rung is its own launch of the focus view with the per-iteration sample count set to the rung, or with the accumulation limit raised when the rung exceeds one iteration, once with the denoiser the reference uses and once without it, so the raw Monte Carlo noise is seen as well as what the denoiser leaves; the denoised 128-sample rung is the reference still. Real-Time 2.0 renders the focus pose once per settle rung, each after a cut to another retained camera so no history carries over. Legacy renders the focus view with every reconstruction switch off.

# %%
# capture the path tracer's sample ladder, Real-Time 2.0's settle ladder and Legacy without reconstruction
SAMPLER.set_phase("ladders")
PT_LANE, RT2_LANE = CATALOGUE[REFERENCE_ID], next(lane for lane in LANES if lane.mode == "RealTimePathTracing")
SPP_PER_ITERATION = int(os.environ.get("DT_KIT_SPP_PER_ITERATION", "128"))
LADDER_RESULTS = {}
LADDER_STAGE = report.start("LADDERS", spp=SPP_LADDER, settle=SETTLE_LADDER, unreconstructed=UNRECONSTRUCTED_ID)
RAW_KNOBS = {**RTX_KNOBS, "RENDER_DENOISER": False}
SPP_RUNGS = [(spp, denoised) for denoised in (True, False) for spp in (SPP_LADDER if denoised else sorted({*SPP_LADDER, TOTAL_SPP}))]
for spp, denoised in report.track(LADDER_STAGE, SPP_RUNGS):
    flags = ["--accumulate-total"] if spp > SPP_PER_ITERATION else []
    tag = "denoised" if denoised else "raw"
    LADDER_RESULTS[("spp", spp, tag)] = capture(PT_LANE, [{**FOCUS, "name": f"spp_{spp:04d}", "settle_frames": 0}], WORKSPACE / "captures" / "ladder" / f"pt_spp_{spp:04d}_{tag}", total_spp=spp, samples_per_pixel_per_frame=min(spp, SPP_PER_ITERATION), extra_flags=flags, annotators="rgb,HdrColor,distance_to_camera", knobs=RTX_KNOBS if denoised else RAW_KNOBS)
    print(f"[LADDER spp] spp={spp} {tag} per_iteration={min(spp, SPP_PER_ITERATION)} accumulate_total={bool(flags)} status={LADDER_RESULTS[('spp', spp, tag)].status}", flush=True)
cut_view = next(v for v in VIEWS_BY_PRESET[FOCUS_PRESET] if v["name"] != FOCUS_VIEW)
settle_views = []
for frames in SETTLE_LADDER:
    settle_views += [{**cut_view, "name": f"cut_before_{frames:03d}", "settle_frames": 0}, {**FOCUS, "name": f"settle_{frames:03d}", "settle_frames": frames}]
LADDER_RESULTS[("settle", 0, "")] = capture(RT2_LANE, settle_views, WORKSPACE / "captures" / "ladder" / f"{RT2_LANE.id}_settle", annotators="rgb,HdrColor,distance_to_camera")
UNRECONSTRUCTED = CATALOGUE[UNRECONSTRUCTED_ID]
LADDER_RESULTS[("unreconstructed", 0, "")] = capture(UNRECONSTRUCTED, views_for(UNRECONSTRUCTED, [{**FOCUS}]), WORKSPACE / "captures" / "ladder" / UNRECONSTRUCTED_ID, annotators="rgb,HdrColor,distance_to_camera")
for key, result in LADDER_RESULTS.items():
    LAUNCH_ROWS.append({"part": f"ladder_{key[0]}", "lane": result.lane, "preset": FOCUS_PRESET, "status": result.status, "reason": result.reason, "launch_s": round(result.elapsed_s, 2), "views": len(result.payload.get("captures", []))})
    if not result.ok:
        raise RuntimeError(f"ladder launch {key} of {result.lane} failed: {result.status} {result.reason}; log={result.log_path}")
LADDER_STAGE.done("MEASURED", launches=len(LADDER_RESULTS))

# %% [markdown]
# ### 8.2 Samples Reached & Convergence
#
# Each rung's report records the samples its frames reached, which must equal the rung asked for. Each rung and each settle count is then measured against the ladder's last rung and against the reference still.

# %%
# check every rung reached its samples and measure convergence against the last rung and the reference
LADDER_ROWS = []
reference_focus = FRAMES[(REFERENCE_ID, FOCUS_VIEW)]
for spp, denoised in SPP_RUNGS:
    tag = "denoised" if denoised else "raw"
    result = LADDER_RESULTS[("spp", spp, tag)]
    effective = int((result.payload["captures"][0].get("accumulation") or {}).get("effective_spp") or 0)
    LADDER_ROWS.append({"ladder": f"path_tracer_samples_{tag}", "rung": spp, "effective_spp": effective, "reached": effective == spp, "frame": raster.load_view(PT_LANE, result, f"spp_{spp:04d}", gain=FOCUS_GAIN)})
LADDER_ROWS.append({"ladder": "path_tracer_samples_denoised", "rung": TOTAL_SPP, "effective_spp": TOTAL_SPP, "reached": True, "frame": reference_focus, "note": "the reference still"})
for frames in SETTLE_LADDER:
    LADDER_ROWS.append({"ladder": "rt2_settle_frames", "rung": frames, "frame": raster.load_view(RT2_LANE, LADDER_RESULTS[("settle", 0, "")], f"settle_{frames:03d}", gain=FOCUS_GAIN)})
LADDER_ROWS.append({"ladder": "legacy_reconstruction", "rung": 1, "frame": FRAMES[("legacy", FOCUS_VIEW)], "note": "held reconstruction"})
LADDER_ROWS.append({"ladder": "legacy_reconstruction", "rung": 0, "frame": raster.load_view(UNRECONSTRUCTED, LADDER_RESULTS[("unreconstructed", 0, "")], FOCUS_VIEW, gain=FOCUS_GAIN), "note": "every reconstruction switch off"})
LADDER_NAMES = ("path_tracer_samples_raw", "path_tracer_samples_denoised", "rt2_settle_frames", "legacy_reconstruction")
for ladder in tqdm(LADDER_NAMES, desc="ladders", unit="ladder"):
    rows = sorted([r for r in LADDER_ROWS if r["ladder"] == ladder], key=lambda r: r["rung"])
    last = rows[-1]["frame"]["rgba"]
    for r in rows:
        r["mapd_levels_vs_last"] = float(regression.mapd(xp.asarray(last), xp.asarray(r["frame"]["rgba"]), xp=xp) * 255.0)
        r["mapd_levels_vs_reference"] = float(regression.mapd(xp.asarray(reference_focus["rgba"]), xp.asarray(r["frame"]["rgba"]), xp=xp) * 255.0)
        r["renderer_s"] = r["frame"].get("renderer_s")
LADDERS = pd.DataFrame([{k: v for k, v in r.items() if k != "frame"} for r in LADDER_ROWS]).sort_values(["ladder", "rung"])
LE03 = bool(LADDERS.loc[LADDERS["ladder"].str.startswith("path_tracer_samples"), "reached"].all())
display(LADDERS)
print(f"[LADDERS] LE-03={'PASS' if LE03 else 'FAIL'} effective_spp={LADDERS.loc[LADDERS['ladder'].str.startswith('path_tracer_samples'), ['ladder', 'rung', 'effective_spp']].values.tolist()} rt2_vs_last={LADDERS.loc[LADDERS['ladder'] == 'rt2_settle_frames', ['rung', 'mapd_levels_vs_last']].round(3).values.tolist()}")

# %% [markdown]
# ### 8.3 The Ladders, Seen
#
# The same crop of the focus view at every rung: the path tracer's noise falling with samples, Real-Time 2.0 settling over frames, and Legacy with and without its reconstruction, each with its distance from the ladder's last rung.

# %%
# draw the four ladders on the detail crop of the focus view with their convergence curves
crop_x, crop_y, crop_side = DETAIL_CROP
print(f"[LADDER FIGURE start] crop=({crop_x},{crop_y},{crop_side}) rungs={len(LADDER_ROWS)}")
ladders = [(name, sorted([r for r in LADDER_ROWS if r["ladder"] == name], key=lambda r: r["rung"])) for name in LADDER_NAMES]
columns = max(len(rows) for _, rows in ladders) + 1
fig, axes = plt.subplots(len(ladders), columns, figsize=(2.5 * columns, 2.9 * len(ladders)))
units = {"path_tracer_samples_raw": "spp raw", "path_tracer_samples_denoised": "spp denoised", "rt2_settle_frames": "frames", "legacy_reconstruction": "reconstruction"}
for row_index, (name, rows) in enumerate(ladders):
    for column in range(columns):
        axes[row_index, column].axis("off")
    labels = []
    for column, r in enumerate(rows):
        ax = axes[row_index, column]
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.imshow(r["frame"]["rgba"][crop_y:crop_y + crop_side, crop_x:crop_x + crop_side, :3], interpolation="nearest")
        label = ("on" if r["rung"] else "off") if name == "legacy_reconstruction" else f"{r['rung']} {units[name]}"
        labels.append(label.split()[0])
        ax.set_title(f"{label}\n{r['mapd_levels_vs_last']:.2f} levels from last", fontsize=8)
    ax = axes[row_index, columns - 1]
    ax.axis("on")
    ax.plot(range(len(rows)), [r["mapd_levels_vs_last"] for r in rows], marker="o", label="from the last rung")
    ax.plot(range(len(rows)), [r["mapd_levels_vs_reference"] for r in rows], marker="s", ls="--", label="from the reference")
    ax.set_xticks(range(len(rows)), labels, fontsize=7)
    ax.set_title(name.replace("_", " "), fontsize=8)
    ax.set_ylabel("levels", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6)
fig.suptitle(f"How the ray tracers converge on {FOCUS_VIEW}, JWST v2, on the lower mirror segments", fontsize=11)
fig.tight_layout()
FIGURE_LADDERS = figures.publish(fig, RUN.dir("figures") / "ladders.png", subject="the path tracer's sample ladder raw and denoised, Real-Time 2.0's settle ladder and Legacy with and without reconstruction on the detail crop of the focus view", sidecar={"crop": {"x0": crop_x, "y0": crop_y, "side": crop_side}, "rows": LADDERS.round(6).to_dict(orient="records")})
print(f"[LADDER FIGURE] figure={FIGURE_LADDERS}")

# %% [markdown]
# ## 9. How We Know Who Rasterizes
#
# A frame cannot say how it was made, so each lane renders the focus view once more under Nsight Systems, and the trace is read for the GPU work that found each pixel's surface: ray-traced G-buffer passes and ray generation for RTX, OpenGL draw calls for Storm, CUDA rasterizer kernels for nvdiffrast. The verdicts count only if the control lanes, whose answer is known, show their own signature under the same instrument.

# %%
# trace every lane on the focus view and read the controlled verdicts
SAMPLER.set_phase("traces")
PROBES: dict[str, raster.ProbeResult] = {}
TRACE_STAGE = report.start("TRACES", lanes=len(LANES), frames=",".join(map(str, TRACE_FRAMES)), controls=CONTROLS)
plain_focus = {k: v for k, v in FOCUS.items() if k != "variant"}
for lane in report.track(TRACE_STAGE, LANES):
    release = RELEASE_STAGE if lane.backend == "rtx" else LIT[FOCUS_PRESET]
    PROBES[lane.id] = raster.probe_lane(lane, release=release, views=[{**plain_focus, "name": "trace_focus"}], out_dir=WORKSPACE / "probes" / lane.id, work_dir=WORKSPACE / "stages" / ("release" if lane.backend == "rtx" else FOCUS_PRESET), knobs=RTX_KNOBS, width=WIDTH, height=HEIGHT, capture_frames=TRACE_FRAMES, clipping=CLIPPING, samples_per_pixel_per_frame=TRACE_SPP_PER_FRAME if lane.mode == "PathTracing" else None, nsys=True, resume=RESUME, timeout_s=TIMEOUT_S)
    LAUNCH_ROWS.append({"part": "trace", "lane": lane.id, "preset": FOCUS_PRESET, "status": PROBES[lane.id].status, "reason": PROBES[lane.id].reason, "launch_s": round(PROBES[lane.id].elapsed_s, 2), "views": 1})
    print(f"[TRACE done] lane={lane.id} status={PROBES[lane.id].status} profile={PROBES[lane.id].nsys_rep} reason={PROBES[lane.id].reason or 'none'}", flush=True)
SIGNATURES = {}
for lane_id, result in PROBES.items():
    if result.ok and result.nsys_rep is not None:
        SIGNATURES[lane_id] = gputrace.signature(gputrace.census(gputrace.export_sqlite(result.nsys_rep)))
VERDICTS = gputrace.controlled_verdicts(SIGNATURES, CONTROLS)
LE02 = bool(VERDICTS["controls_ok"])
TRACE_STAGE.done("MEASURED" if LE02 else "CONTROLS_FAILED", traced=len(SIGNATURES), controls_ok=LE02)
SIGNATURE_TABLE = pd.DataFrame([{"lane": k, **{c: v for c, v in s.items() if not isinstance(v, dict | list)}, "verdict": VERDICTS["lanes"].get(k, {}).get("verdict")} for k, s in SIGNATURES.items()])
display(SIGNATURE_TABLE)
print(f"[TRACES] LE-02={'PASS' if LE02 else 'FAIL'} controls={VERDICTS['controls']} verdicts={ {k: v['verdict'] for k, v in VERDICTS['lanes'].items()} }")

# %% [markdown]
# ### 9.1 The Signatures, Seen
#
# Per delivered frame: the ray-traced G-buffer passes and the rays generated to find primary visibility on the RTX lanes, the draw calls on Storm and the rasterizer kernels on nvdiffrast. A lane that rasterizes shows draw calls or raster kernels and no ray-traced G-buffer; a lane that traces shows the reverse.

# %%
# plot each lane's primary-visibility signature per delivered frame
columns = [("gbuffer_ray_traced_per_frame", "ray-traced G-buffer passes"), ("synthetic_ray_generated_per_frame", "ray generation passes"), ("gbuffer_rasterized_per_frame", "rasterized G-buffer passes"), ("gl_draw_calls_per_frame", "OpenGL draw calls"), ("cuda_raster_kernels_per_frame", "CUDA raster kernels")]
print(f"[SIGNATURE FIGURE start] lanes={len(SIGNATURE_TABLE)}")
fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 4.2), sharey=True)
order = [lane.id for lane in LANES if lane.id in set(SIGNATURE_TABLE["lane"])]
table = SIGNATURE_TABLE.set_index("lane").loc[order]
for ax, (column, label) in zip(axes, columns, strict=True):
    values = table[column] if column in table else pd.Series(0.0, index=table.index)
    ax.barh(range(len(order)), values, color=["#76b900" if table.loc[lane_id, "verdict"] == "rasterizes" else "#4a6fa5" for lane_id in order])
    ax.set_title(label, fontsize=9)
    ax.set_yticks(range(len(order)), [f"{lane_id} ({table.loc[lane_id, 'verdict']})" for lane_id in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=1)
fig.suptitle(f"What each lane's GPU did per delivered frame on {FOCUS_VIEW}, JWST v2; controls {'held' if LE02 else 'FAILED'}", fontsize=11)
fig.tight_layout()
FIGURE_SIGNATURES = figures.publish(fig, RUN.dir("figures") / "trace_signatures.png", subject="each lane's primary-visibility work per delivered frame from its Nsight Systems trace, with the controlled verdict", sidecar={"rows": SIGNATURE_TABLE.round(6).to_dict(orient="records"), "controls": VERDICTS["controls"], "controls_ok": LE02})
print(f"[SIGNATURE FIGURE] figure={FIGURE_SIGNATURES}")

# %% [markdown]
# ## 10. Geometry On The Fixtures
#
# The v2 fixture run rendered a square Lambert target at every published range in every lane, where the pinhole projection says exactly where each edge must fall. The crops show one edge of the nearest centre target in each lane's frame, with the projected edge and the edge the measurement found. A lane places geometry well when the two lines coincide within the half-pixel bar.

# %%
# crop one fixture edge in every lane and draw the expected and measured edge positions
SAMPLER.set_phase("fixtures")
FIXTURE_TARGETS = pd.read_csv(FIXTURE_RUN / "reports" / "fixture_targets.csv")
FIXTURE_CERT_TABLE = pd.read_csv(FIXTURE_RUN / "reports" / "certificate.csv").set_index("lane")
FIXTURE_CAPTURES = FIXTURE_RUN.parent.parent / "captures" / "repeat_0"
near_range = float(FIXTURE_TARGETS["range_m"].min())
centre = FIXTURE_TARGETS[(FIXTURE_TARGETS["range_m"] == near_range) & (FIXTURE_TARGETS["grid_x"] == 0) & (FIXTURE_TARGETS["grid_y"] == 0) & (FIXTURE_TARGETS["repeat"] == 0)]
print(f"[FIXTURES start] run={FIXTURE_RUN} range_m={near_range} lanes={sorted(set(FIXTURE_LANE_MAP.values()) & set(FIXTURE_CERT_TABLE.index))}")


def fixture_luma(lane_id: str, view: str, encoding: str) -> np.ndarray:
    """One lane's linear fixture luma of one view in the encoding its certificate records: HdrColor when linear, the eight-bit frame decoded when sRGB."""
    directory = FIXTURE_CAPTURES / lane_id
    report_path = next(p for p in (directory / "capture_report.json", directory / "nvdiffrast_capture.json", directory / "storm_capture.json") if p.is_file())
    captures = {c["view"]: c for c in json.loads(report_path.read_text(encoding="utf-8"))["captures"]}
    name = "rgb" if encoding == "srgb" else "HdrColor"
    path = directory / captures[view]["buffers"][name]["path"]
    array = np.load(path)["array"] if path.suffix == ".npz" else np.load(path)
    rgb = lanefixtures.srgb_decode(array[..., :3].astype(np.float64) / 255.0) if encoding == "srgb" else np.nan_to_num(array[..., :3].astype(np.float64))
    return rgb @ np.asarray(regression.LUMA_WEIGHTS)


EDGE_ROWS = []
shown_lanes = [lane for lane in LANES if lane.id in FIXTURE_LANE_MAP]
fig, axes = plt.subplots(1, len(shown_lanes), figsize=(2.9 * len(shown_lanes), 3.6))
for ax, lane in zip(np.atleast_1d(axes), shown_lanes, strict=True):
    fixture_lane = FIXTURE_LANE_MAP[lane.id]
    rows = centre[centre["lane"] == fixture_lane]
    rows = rows[rows["settled"] == rows["settled"].min()]
    if rows.empty:
        ax.set_title(f"{lane.id}\nnot in the fixture run", fontsize=8)
        continue
    row = rows.iloc[0]
    luma = fixture_luma(fixture_lane, row["view"], str(FIXTURE_CERT_TABLE.loc[fixture_lane, "encoding"]))
    u, v = float(row["expected_u_left"]), float(0.5 * (row["expected_v_top"] + row["expected_v_bottom"]))
    u0, v0 = int(u) - 8, int(v) - 8
    ax.imshow(luma[v0:v0 + 16, u0:u0 + 16], cmap="gray", interpolation="nearest", extent=(u0, u0 + 16, v0 + 16, v0))
    ax.axvline(u, color="#c0392b", lw=1.2, label="projected edge")
    ax.axvline(float(row["measured_u_left"]), color="#76b900", lw=1.2, ls="--", label="measured edge")
    verdict = FIXTURE_CERT_TABLE.loc[fixture_lane, "verdict"]
    worst = float(FIXTURE_CERT_TABLE.loc[fixture_lane, "worst_edge_error_px"])
    ax.set_title(f"{lane.id}\nthis edge {row['error_u_left']:+.3f} px; worst {worst:.3f} px, {verdict}", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    EDGE_ROWS.append({"lane": lane.id, "fixture_lane": fixture_lane, "view": row["view"], "target": row["target"], "expected_u_left": u, "measured_u_left": float(row["measured_u_left"]), "error_u_left_px": float(row["error_u_left"]), "worst_edge_error_px": worst, "edge_floor_px": FIXTURE_CERT_TABLE.loc[fixture_lane, "edge_floor_px"], "encoding": FIXTURE_CERT_TABLE.loc[fixture_lane, "encoding"], "verdict": verdict})
np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower left")
fig.suptitle(f"The left edge of the {near_range:g} m centre fixture target in every lane, JWST v2 fixture run", fontsize=11)
fig.tight_layout()
EDGES = pd.DataFrame(EDGE_ROWS)
FIGURE_EDGES = figures.publish(fig, RUN.dir("figures") / "fixture_edges.png", subject="one fixture edge in every lane with its projected and measured positions, and each lane's certificate", sidecar={"fixture_run": str(FIXTURE_RUN), "certificate": str(CERT_FILE), "rows": EDGES.round(6).to_dict(orient="records")})
display(EDGES)
print(f"[FIXTURES] figure={FIGURE_EDGES} verdicts={EDGES.set_index('lane')['verdict'].to_dict()}")

# %% [markdown]
# ## 11. What Rasterizing Better Means
#
# Only Storm and nvdiffrast rasterize, so "rasterizing better" compares those two, and each against the ray-traced lanes it could stand in for. A better rasterized lane places edges within the bar, is close to the reference in appearance once the preview materials' own distance is set aside, renders dark where the reference is dark (shadows), labels pixels the way the reference does, and costs little. The scorecard puts every lane on those axes with numbers from this run and the v2 fixture run. The material part (the path tracer on the preview materials against the reference) and the renderer part (the lane against the path tracer on the preview materials) are two distances measured separately, so they do not add up to the lane's distance from the reference.

# %%
# build the scorecard from this run's stills, traces and the v2 fixture certificate
material = PER_VIEW[PER_VIEW["lane"] == PREVIEW_ID].set_index("view")["mapd_levels__ref"]
SCORE_ROWS = []
for lane in tqdm(LANES, desc="scorecard lanes", unit="lane"):
    rows = PER_VIEW[PER_VIEW["lane"] == lane.id]
    edge = EDGES.set_index("lane").loc[lane.id] if lane.id in set(EDGES["lane"]) else None
    preview = lane.material_model == "preview"
    SCORE_ROWS.append({
        "lane": lane.id, "backend": lane.backend, "visibility": VERDICTS["lanes"].get(lane.id, {}).get("verdict", "untraced"),
        "fixture_worst_edge_px": float(edge["worst_edge_error_px"]) if edge is not None else float("nan"), "fixture_verdict": edge["verdict"] if edge is not None else "not in fixture run",
        "mapd_levels_vs_reference": float(rows["mapd_levels__ref"].mean()),
        "material_part_levels": float(material.loc[rows["view"]].mean()) if preview and lane.id != PREVIEW_ID else (float(rows["mapd_levels__ref"].mean()) if lane.id == PREVIEW_ID else 0.0),
        "renderer_part_levels": float(rows["mapd_levels__preview"].mean()) if preview and lane.id != PREVIEW_ID else (0.0 if lane.id == PREVIEW_ID else float(rows["mapd_levels__ref"].mean())),
        "dark_agreement": float(rows["dark_agreement__ref"].mean()),
        "label_agreement": float(rows["label_agreement__ref"].mean()) if "label_agreement__ref" in rows else float("nan"),
        "renderer_s_median": float(rows["renderer_s"].median()),
    })
SCORECARD = pd.DataFrame(SCORE_ROWS)
display(SCORECARD.round(4))
axes_spec = [("fixture_worst_edge_px", "worst fixture edge error (px)", 0.5), ("renderer_part_levels", "distance (levels)\nthree separate measurements, not a sum", None), ("dark_agreement", "dark-region agreement\nwith the reference", None), ("renderer_s_median", "renderer seconds per view", None)]
print(f"[SCORECARD start] lanes={len(SCORECARD)} axes={[a[0] for a in axes_spec]}")
fig, axes = plt.subplots(1, len(axes_spec), figsize=(4.4 * len(axes_spec), 4.4), sharey=True)
for ax, (column, label, bar) in zip(axes, axes_spec, strict=True):
    colours = ["#76b900" if v == "rasterizes" else "#4a6fa5" for v in SCORECARD["visibility"]]
    if column == "renderer_part_levels":
        positions = np.arange(len(SCORECARD))
        ax.barh(positions - 0.27, SCORECARD["mapd_levels_vs_reference"], height=0.26, color=colours, label="to the reference")
        ax.barh(positions, SCORECARD["material_part_levels"], height=0.26, color="white", edgecolor=colours, hatch="///", label="material part")
        ax.barh(positions + 0.27, SCORECARD["renderer_part_levels"], height=0.26, color="white", edgecolor=colours, hatch="...", label="renderer part")
        ax.legend(fontsize=7, loc="lower right")
    else:
        ax.barh(range(len(SCORECARD)), SCORECARD[column], color=colours)
    if bar is not None:
        ax.axvline(bar, color="#c0392b", ls="--", lw=1, label=f"bar {bar} px")
        ax.legend(fontsize=7)
    if column == "renderer_s_median":
        ax.set_xscale("log")
    ax.set_title(label, fontsize=9)
    ax.set_yticks(range(len(SCORECARD)), [f"{r.lane} ({r.visibility})" for r in SCORECARD.itertuples()], fontsize=8)
    ax.invert_yaxis()
fig.suptitle("What each lane is worth on JWST v2: green lanes rasterize, blue lanes trace", fontsize=11)
fig.tight_layout()
FIGURE_SCORECARD = figures.publish(fig, RUN.dir("figures") / "scorecard.png", subject="each lane's fixture edge error, its distance from the reference with the material and renderer parts beside it, dark-region agreement and renderer time", sidecar={"rows": SCORECARD.round(6).to_dict(orient="records"), "fixture_certificate": str(CERT_FILE), "dark_fraction": SHADOW_DARK_FRACTION})
print(f"[SCORECARD] figure={FIGURE_SCORECARD}")

# %% [markdown]
# ## 12. The Film
#
# ### 12.1 Camera Path
#
# The camera passes through the configured retained cameras of the film preset on a centripetal Catmull-Rom spline, resampled by path length under a trapezoidal speed profile so it starts and ends at rest. Every frame keeps the retained cameras' focal length and calibrated exposure.

# %%
# build the film's camera path from the retained cameras
SAMPLER.set_phase("film_path")
FILM_RETAINED = {v["name"]: v for v in raster.retained_views(RENDERS_ROOT / FILM_PRESET / "capture_report.json", count=10**6)}
missing = [name for name in FILM_KEYFRAMES if name not in FILM_RETAINED]
if missing:
    raise KeyError(f"film keyframes {missing} are not retained views of {FILM_PRESET}; it carries {sorted(FILM_RETAINED)}")
optics = {(FILM_RETAINED[n]["focal_length_mm"], FILM_RETAINED[n]["horizontal_aperture_mm"], FILM_RETAINED[n]["exposure_time_s"]) for n in FILM_KEYFRAMES}
if len(optics) != 1:
    raise ValueError(f"film keyframes carry {len(optics)} focal, aperture and exposure combinations {sorted(optics)}; one is required so the shot does not change lens or exposure")
FOCAL_MM, APERTURE_MM, FILM_EXPOSURE_S = optics.pop()
print(f"[FILM PATH start] preset={FILM_PRESET} keyframes={len(FILM_KEYFRAMES)} distinct={len(set(FILM_KEYFRAMES))} frames={FILM_FRAMES} fps={FILM_FPS} ease={FILM_EASE} spline_samples={FILM_SPLINE_SAMPLES}")
PATH = film.camera_path(np.array([FILM_RETAINED[n]["position"] for n in FILM_KEYFRAMES]), np.array([FILM_RETAINED[n]["look_at"] for n in FILM_KEYFRAMES]), FILM_FRAMES, ease=FILM_EASE, samples=FILM_SPLINE_SAMPLES)
FILM_VIEWS = [{"name": f"film_{i:04d}", "position": [float(v) for v in PATH.positions[i]], "look_at": [float(v) for v in PATH.looks[i]], "focal_length_mm": FOCAL_MM, "horizontal_aperture_mm": APERTURE_MM, "exposure_time_s": FILM_EXPOSURE_S, "variant": {"set": VARIANT_SET, "selection": FILM_PRESET}} for i in range(FILM_FRAMES)]
CAMERA_PATH = pd.DataFrame({"frame": np.arange(FILM_FRAMES), "time_s": np.arange(FILM_FRAMES) / FILM_FPS, "x_m": PATH.positions[:, 0], "y_m": PATH.positions[:, 1], "z_m": PATH.positions[:, 2], "look_x_m": PATH.looks[:, 0], "look_y_m": PATH.looks[:, 1], "look_z_m": PATH.looks[:, 2], "segment": PATH.segment})
fig, (top, side) = plt.subplots(1, 2, figsize=(13, 5))
for ax, (a, b, la, lb) in ((top, ("x_m", "y_m", "x (m)", "y (m)")), (side, ("x_m", "z_m", "x (m)", "z (m)"))):
    ax.plot(CAMERA_PATH[a], CAMERA_PATH[b], lw=1.2, color="#4a6fa5")
    ax.scatter([FILM_RETAINED[n]["position"][0] for n in FILM_KEYFRAMES], [FILM_RETAINED[n]["position"][1 if b == "y_m" else 2] for n in FILM_KEYFRAMES], color="#c0392b", s=20, zorder=3)
    for n in dict.fromkeys(FILM_KEYFRAMES):
        ax.annotate(n, (FILM_RETAINED[n]["position"][0], FILM_RETAINED[n]["position"][1 if b == "y_m" else 2]), fontsize=7)
    ax.set_xlabel(la)
    ax.set_ylabel(lb)
    ax.set_aspect("equal")
top.set_title("plan")
side.set_title("elevation")
fig.tight_layout()
FIGURE_PATH = figures.publish(fig, RUN.dir("figures") / "film_path.png", subject="the film camera's path in plan and elevation with its keyframe cameras", sidecar={"keyframes": FILM_KEYFRAMES, "frames": FILM_FRAMES, "fps": FILM_FPS, "length_m": PATH.length_m, "ease": FILM_EASE, "keyframe_to_nearest_frame_m": PATH.keyframe_to_nearest_frame_m.round(4).tolist()})
print(f"[FILM PATH] frames={FILM_FRAMES} length_m={PATH.length_m:.2f} step_m_max={PATH.step_m.max():.3f} keyframe_to_nearest_frame_m_max={PATH.keyframe_to_nearest_frame_m.max():.3f} focal_mm={FOCAL_MM} exposure_s={FILM_EXPOSURE_S} figure={FIGURE_PATH}")

# %% [markdown]
# ### 12.2 Clearance Check With The Rasterizer
#
# nvdiffrast renders the whole path first, in seconds, and the nearest visible surface in every frame is read from its depth. A path that brings the camera closer than the configured clearance stops here, before any lane spends an hour on it.

# %%
# render the path through nvdiffrast and check the camera keeps its clearance in every frame
SAMPLER.set_phase("film")
FILM_RESULTS: dict[str, raster.ProbeResult] = {}
raster_film_views = [{**v, "write": ["HdrColor", "distance_to_camera"], "compress": True, "labels": False} for v in FILM_VIEWS]
FILM_RESULTS[NVDR_LANE.id] = capture(NVDR_LANE, raster_film_views, WORKSPACE / "captures" / "film" / NVDR_LANE.id, timeout_s=FILM_TIMEOUT_S)
if not FILM_RESULTS[NVDR_LANE.id].ok:
    raise RuntimeError(f"the nvdiffrast film pass failed: {FILM_RESULTS[NVDR_LANE.id].reason}")
print(f"[CLEARANCE start] lane={NVDR_LANE.id} status={FILM_RESULTS[NVDR_LANE.id].status} launch_s={FILM_RESULTS[NVDR_LANE.id].elapsed_s:.1f} frames={len(FILM_VIEWS)} clearance_m={FILM_MIN_CLEARANCE_M}")
nearest = []
for view in tqdm(FILM_VIEWS, desc="clearance"):
    d = raster.load_view(NVDR_LANE, FILM_RESULTS[NVDR_LANE.id], view["name"], gain=GAINS[FILM_PRESET])["distance"]
    nearest.append(float(np.nanmin(np.where(np.isfinite(d), d, np.nan))) if np.isfinite(d).any() else float("inf"))
CAMERA_PATH["nearest_surface_m"] = nearest
LE06 = bool(min(nearest) >= FILM_MIN_CLEARANCE_M)
print(f"[CLEARANCE] LE-06={'PASS' if LE06 else 'FAIL'} nearest_m_min={min(nearest):.3f} at_frame={int(np.argmin(nearest))} clearance_m={FILM_MIN_CLEARANCE_M}")
if not LE06:
    raise RuntimeError(f"the film camera comes within {min(nearest):.3f} m of a surface at frame {int(np.argmin(nearest))}, inside the {FILM_MIN_CLEARANCE_M} m clearance; change the keyframes rather than render a camera inside the model")

# %% [markdown]
# ### 12.3 Every Lane Renders The Path
#
# The other six lanes render the same frames, one launch each, the temporal lanes after their settle frames at every pose. RTX lanes keep only their eight-bit frame; Storm keeps its radiance and depth, compressed, and skips the label picks a film does not need.

# %%
# render the path through every other lane
bar = tqdm([lane for lane in LANES if lane.id != NVDR_LANE.id], desc="film launches", unit="launch")
for lane in bar:
    if lane.backend == "rtx":
        FILM_RESULTS[lane.id] = capture(lane, views_for(lane, FILM_VIEWS), WORKSPACE / "captures" / "film" / lane.id, annotators="rgb", timeout_s=FILM_TIMEOUT_S)
    else:
        FILM_RESULTS[lane.id] = capture(lane, raster_film_views, WORKSPACE / "captures" / "film" / lane.id, timeout_s=FILM_TIMEOUT_S)
    bar.set_postfix_str(f"{lane.id} {FILM_RESULTS[lane.id].status}")
    print(f"[FILM launch] lane={lane.id} status={FILM_RESULTS[lane.id].status} launch_s={FILM_RESULTS[lane.id].elapsed_s:,.1f} reason={FILM_RESULTS[lane.id].reason or 'none'}", flush=True)
for lane_id, result in FILM_RESULTS.items():
    LAUNCH_ROWS.append({"part": "film", "lane": lane_id, "preset": FILM_PRESET, "status": result.status, "reason": result.reason, "launch_s": round(result.elapsed_s, 2), "views": len(result.payload.get("captures", []))})
FILM_COUNTS = {lane_id: len(result.payload.get("captures", [])) for lane_id, result in FILM_RESULTS.items()}
LE01 = bool(all(r.ok for r in STILLS.values()) and all(r.ok for r in FILM_RESULTS.values()) and set(FILM_COUNTS.values()) == {FILM_FRAMES})
print(f"[FILM renders] LE-01={'PASS' if LE01 else 'FAIL'} frames_per_lane={FILM_COUNTS} planned={FILM_FRAMES}")
if not LE01:
    raise RuntimeError(f"not every lane rendered every film frame: {FILM_COUNTS} against {FILM_FRAMES}")

# %% [markdown]
# ### 12.4 Compose, Encode & Verify
#
# Each film frame sets the seven lanes on a grid at the same moment of the move, each labelled with its renderer, whether it rasterizes or traces, that frame's renderer time and its difference from the path tracer. The same window is magnified in every cell: it sits on the reference frame's strongest edges and glides with them, median-smoothed over frames, so every lane is compared on the same pixels. The eighth cell is the legend.

# %%
# measure every frame against the reference, compose the grid frames, encode the film and decode it back
FRAME_DIR = RUN.dir("film") / "frames"
FRAME_DIR.mkdir(parents=True, exist_ok=True)
raw_windows = np.array([edge_crop(raster.load_view(CATALOGUE[REFERENCE_ID], FILM_RESULTS[REFERENCE_ID], v["name"], gain=GAINS[FILM_PRESET])["rgba"], FILM_INSET) for v in tqdm(FILM_VIEWS, desc="inset windows")])
INSET_WINDOWS = pd.DataFrame(raw_windows, columns=["y0", "x0"]).rolling(max(1, FILM_INSET_SMOOTH), center=True, min_periods=1).median().round().astype(int).to_numpy()
CAMERA_PATH["inset_y0"], CAMERA_PATH["inset_x0"] = INSET_WINDOWS[:, 0], INSET_WINDOWS[:, 1]
print(f"[INSET] side={FILM_INSET} smooth_frames={FILM_INSET_SMOOTH} windows={len(INSET_WINDOWS)} x0_range=({INSET_WINDOWS[:, 1].min()},{INSET_WINDOWS[:, 1].max()}) y0_range=({INSET_WINDOWS[:, 0].min()},{INSET_WINDOWS[:, 0].max()})")
DISPLAY_NAME = {"pt_mdl": "Path tracer, MDL (reference)", PREVIEW_ID: "Path tracer, preview materials", "rt2": "RTX Real-Time 2.0", "legacy": "RTX Real-Time Legacy", "minimal_m3": "RTX Minimal", STORM_LANE.id: "Hydra Storm (OpenGL)", NVDR_LANE.id: "nvdiffrast (CUDA)"}
FILM_ROWS = []
LEGEND = ["Same scene, cameras, exposure and frame in every cell.", "Green title: the lane rasterizes (trace verdict).", "White title: the lane ray traces.", "Bottom line: renderer time and difference", "from the path tracer, in 8-bit levels.", "Green box: the same pixels in every cell,", "magnified in the inset, on the reference's", "strongest edges.", f"JWST v2, preset {FILM_PRESET}, {FILM_FRAMES} frames at {FILM_FPS} fps."]


def compose_film(i: int) -> dict:
    """Load frame i of every lane, measure it against the reference, and write the composed grid frame."""
    view = FILM_VIEWS[i]["name"]
    loaded = {lane.id: raster.load_view(lane, FILM_RESULTS[lane.id], view, gain=GAINS[FILM_PRESET]) for lane in LANES}
    reference = xp.asarray(loaded[REFERENCE_ID]["rgba"])
    row = {"frame": i}
    cells = []
    for lane in LANES:
        frame = loaded[lane.id]
        mapd = float(regression.mapd(reference, xp.asarray(frame["rgba"]), xp=xp) * 255.0)
        row[f"{lane.id}__mapd_levels"] = mapd
        row[f"{lane.id}__renderer_s"] = frame.get("renderer_s")
        verdict = VERDICTS["lanes"].get(lane.id, {}).get("verdict", "untraced")
        detail = "the reference" if lane.id == REFERENCE_ID else f"{mapd:.1f} levels from the path tracer"
        cost = f"{frame['renderer_s'] * 1000:.1f} ms" if frame.get("renderer_s") is not None else "time not read"
        cells.append(film.Cell(frame["rgba"], DISPLAY_NAME.get(lane.id, lane.id), f"{lane.id}: {verdict}", f"renderer {cost}; {detail}", (118, 185, 0) if verdict == "rasterizes" else (240, 240, 240)))
    canvas = film.compose_grid(cells, columns=FILM_COLUMNS, cell_px=FILM_CELL, title="One camera move around JWST v2, rendered by seven lanes", stamp=f"t {i / FILM_FPS:5.2f} s  frame {i + 1:04d}/{FILM_FRAMES}", font_path=FONT_PATH, inset=(int(INSET_WINDOWS[i, 0]), int(INSET_WINDOWS[i, 1]), FILM_INSET), inset_scale=FILM_INSET_SCALE, legend=LEGEND)
    canvas.save(FRAME_DIR / f"frame_{i:04d}.png", compress_level=3)
    return row


with ThreadPoolExecutor(max_workers=max(1, GRANTED.cpus or 1)) as pool:
    FILM_ROWS = list(tqdm(pool.map(compose_film, range(FILM_FRAMES)), total=FILM_FRAMES, desc="film frames"))
FILM_TABLE = pd.DataFrame(FILM_ROWS).merge(CAMERA_PATH, on="frame")
FILM_PATH = RUN.dir("film") / "lane_film.mp4"
FILM_PROBE = film.encode(FRAME_DIR / "frame_%04d.png", FILM_PATH, fps=FILM_FPS, crf=FILM_CRF, ffmpeg=FFMPEG)
LE05 = bool(int(FILM_PROBE["nb_read_frames"]) == FILM_FRAMES and FILM_PROBE["r_frame_rate"] == f"{FILM_FPS}/1" and BUILD_OK)
FILM_SIDECAR = RUN.write_json(RUN.dir("film") / "lane_film.sidecar.json", {
    "schema": "dt-lane-film-v2", "run": RUN.identity(), "attempt": ATTEMPT["attempt_id"], "scene": str(RELEASE_STAGE), "scene_sha256": RELEASE_SHA, "preset": FILM_PRESET,
    "camera_path": {"keyframes": FILM_KEYFRAMES, "frames": FILM_FRAMES, "fps": FILM_FPS, "length_m": PATH.length_m, "ease_fraction": FILM_EASE, "focal_length_mm": FOCAL_MM, "exposure_time_s": FILM_EXPOSURE_S, "nearest_surface_m_min": min(nearest)},
    "lanes": {lane.id: {"backend": lane.backend, "mode": lane.mode, "material_model": lane.material_model, "verdict": VERDICTS["lanes"].get(lane.id, {}).get("verdict"), "report": str(FILM_RESULTS[lane.id].report_path), "report_sha256": run.sha256_file(FILM_RESULTS[lane.id].report_path)} for lane in LANES},
    "display": {"gain": GAINS[FILM_PRESET], "fixture_certificate": str(CERT_FILE)}, "render": {"width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "settle_frames": SETTLE_FRAMES},
    "grid": {"cell_px": list(FILM_CELL), "columns": FILM_COLUMNS, "inset_side_px": FILM_INSET, "inset_scale": FILM_INSET_SCALE, "inset_rule": f"the reference frame's strongest-edge window, median-smoothed over {FILM_INSET_SMOOTH} frames"},
    "film": {"path": str(FILM_PATH), "bytes": FILM_PATH.stat().st_size, "sha256": run.sha256_file(FILM_PATH), "decoded": {k: v for k, v in FILM_PROBE.items() if k != "command"}, "codec": "libx264", "crf": FILM_CRF},
    "job_id": os.environ.get("SLURM_JOB_ID", "absent"),
}, role="report")
RUN.register(FILM_PATH, role="film")
display(FILM_TABLE[[c for c in FILM_TABLE.columns if c.endswith("__mapd_levels")]].describe().round(3))
print(f"[FILM] LE-05={'PASS' if LE05 else 'FAIL'} film={FILM_PATH} decoded_frames={FILM_PROBE['nb_read_frames']}/{FILM_FRAMES} rate={FILM_PROBE['r_frame_rate']} px={FILM_PROBE['width']}x{FILM_PROBE['height']} bytes={FILM_PATH.stat().st_size:,} sidecar={FILM_SIDECAR}")

# %% [markdown]
# ### 12.5 Film Key Frames & Per-Frame Distance
#
# Three moments of the film, and every lane's distance from the path tracer along the whole move with the camera's nearest surface beneath.

# %%
# show three film frames and plot the per-frame distance along the move
picks = [0, FILM_FRAMES // 2, FILM_FRAMES - 1]
print(f"[FILM FIGURE start] frames={picks}")
fig = plt.figure(figsize=(18, 12))
grid = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1.2])
for index, frame_index in enumerate(picks):
    ax = fig.add_subplot(grid[index, :])
    ax.imshow(Image.open(FRAME_DIR / f"frame_{frame_index:04d}.png"))
    ax.set_xticks([])
    ax.set_yticks([])
ax = fig.add_subplot(grid[3, :])
for lane in LANES[1:]:
    ax.plot(FILM_TABLE["time_s"], FILM_TABLE[f"{lane.id}__mapd_levels"], label=lane.id, color="#76b900" if VERDICTS["lanes"].get(lane.id, {}).get("verdict") == "rasterizes" else None)
ax.set_xlabel("film time (s)")
ax.set_ylabel("difference from the path tracer (levels)")
ax.legend(fontsize=7, ncol=3)
twin = ax.twinx()
twin.plot(FILM_TABLE["time_s"], FILM_TABLE["nearest_surface_m"], color="0.6", ls=":", label="nearest surface (m)")
twin.set_ylabel("nearest surface (m)")
fig.tight_layout()
FIGURE_FILM = figures.publish(fig, RUN.dir("figures") / "film_frames.png", subject="three frames of the seven-lane film and every lane's per-frame difference from the path tracer along the move", sidecar={"frames": picks, "film": str(FILM_PATH), "per_lane_mean_mapd_levels": {lane.id: float(FILM_TABLE[f"{lane.id}__mapd_levels"].mean()) for lane in LANES}})
print(f"[FILM FIGURE] figure={FIGURE_FILM}")

# %% [markdown]
# ## 13. Report & Close-Out
#
# ### 13.1 Tables
#
# Every table the guide and the finding cite, written where they cite it.

# %%
# write the stage's tables
SAMPLER.set_phase("report")
LAUNCHES = pd.DataFrame(LAUNCH_ROWS)
TABLES = {"per_view.csv": PER_VIEW, "window.csv": WINDOW_TABLE, "ladders.csv": LADDERS, "signatures.csv": SIGNATURE_TABLE, "fixture_edges.csv": EDGES, "scorecard.csv": SCORECARD, "film_frames.csv": FILM_TABLE, "buildup_steps.csv": BUILD_ROWS, "display_gain.csv": GAIN_TABLE, "launches.csv": LAUNCHES}
TABLE_STAGE = report.start("TABLES", tables=len(TABLES), root=RUN.dir("reports"))
for name, frame in report.track(TABLE_STAGE, list(TABLES.items())):
    path = RUN.dir("reports") / name
    frame.to_csv(path, index=False)
    RUN.register(path, role="report")
    print(f"[TABLE] {name} rows={len(frame)} sha256={run.sha256_file(path)[:16]}")
TABLE_STAGE.done("MEASURED", tables=len(TABLES))

# %% [markdown]
# ### 13.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this stage", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 13.3 Close-Out
#
# The acceptance checks, the lanes measured against the lanes asked for, the sizing record, and where every table, figure, film and capture lives.

# %%
# close the run with the acceptance, the counts and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SIZING = sorted((WORKSPACE / "reports").glob(f"sizing_{os.environ.get('SLURM_JOB_ID', '')}*.json"))
ACCEPTANCE = {"LE-01": LE01, "LE-02": LE02, "LE-03": LE03, "LE-04": LE04, "LE-05": LE05, "LE-06": LE06}
measured = [lane.id for lane in LANES if all(r.ok for (lane_id, _), r in STILLS.items() if lane_id == lane.id) and FILM_RESULTS.get(lane.id) is not None and FILM_RESULTS[lane.id].ok and FILM_COUNTS.get(lane.id) == FILM_FRAMES]
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "lanes_expected": len(LANES),
    "lanes_measured": len(measured),
    "controls_ok": bool(all(ACCEPTANCE.values())),
    "acceptance": ACCEPTANCE,
    "verdicts": {k: v["verdict"] for k, v in VERDICTS["lanes"].items()},
    "views": len(ALL_VIEWS),
    "film": str(FILM_PATH),
    "film_sha256": run.sha256_file(FILM_PATH),
    "buildup_film": str(BUILD_FILM),
    "buildup_film_sha256": run.sha256_file(BUILD_FILM),
    "fixture_certificate": str(CERT_FILE),
    "captures_root": str(WORKSPACE / "captures"),
    "sizing_record": str(SIZING[-1]) if SIZING else "absent",
    "device_uuid": GRANTED.device_uuids[0],
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE] acceptance={ACCEPTANCE} lanes={SUMMARY['lanes_measured']}/{SUMMARY['lanes_expected']} verdicts={SUMMARY['verdicts']} sizing={SUMMARY['sizing_record']}")
print(f"[CLOSE artifacts] film={FILM_PATH} buildup={BUILD_FILM} figures={RUN.dir('figures')} tables={RUN.dir('reports')} captures={WORKSPACE / 'captures'} checkpoint=resume from the capture caches under {WORKSPACE / 'cache'} and the identity markers beside each raster capture")
print(f"[{EXPERIMENT} done] status={'MEASURED' if SUMMARY['controls_ok'] and SUMMARY['lanes_measured'] == SUMMARY['lanes_expected'] else 'INCOMPLETE'} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
