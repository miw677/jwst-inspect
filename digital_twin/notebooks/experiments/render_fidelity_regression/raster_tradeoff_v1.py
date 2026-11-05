# %% [markdown]
# # Raster Tradeoff V1
#
# Render fidelity regression study, stage `raster_tradeoff_v1`, serving G1-27. raster_verdict_v1 established which lanes rasterize primary visibility; this stage measures what each lane is worth. Every lane renders the release's twelve retained views under each of its three lighting presets, and each frame is compared with the reference path tracer and with the path tracer on the preview materials, so a raster lane's distance splits into the part its material model causes and the part its renderer causes.
#
# The Legacy lane runs through its reconstruction ladder and its effect ablation, so what each Real-Time pass buys in fidelity is priced in time. Appearance is measured with the G1-18 regression metrics on the device, inside the mirror, sunshield and bus regions as well as over the frame, beside label and depth parity and the reference's own repeat floor. Cost is each lane's renderer and delivered time per view, its peak memory and first-use compile, at the retained frame and at the sensor frame. Protocol `research/studies/render_fidelity_regression/protocols/raster_tradeoff_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Views & Stages](#3-views--stages)
# - [4. Captures](#4-captures)
# - [5. Frames](#5-frames)
# - [6. Fidelity](#6-fidelity)
# - [7. Cost](#7-cost)
# - [8. Trade-Off](#8-trade-off)
# - [9. Report & Close-Out](#9-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness and the device array module; the embedding network runs in the torch environment as a separate step, as in the G1-18 suite.

# %%
# imports
import contextlib  # the no-op guard for launches that share no cache
import json  # sidecar and report parsing
import math  # Lambert radiance of the fixture targets
import os  # environment knobs and attempt binding
import platform  # runtime identity for the provenance row
import queue  # the pool of Kit shader cache lanes the concurrent launches draw from
import subprocess  # the embedding step in the torch environment
import sys  # interpreter identity
import threading  # serializes the Storm launches, which share one cache
import time  # wall-clock for the stage and each phase
from collections import Counter  # the rgb encodings the RTX captures recorded
from concurrent.futures import ThreadPoolExecutor, as_completed  # concurrent appearance launches
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # comparison, cost and Pareto figures
import numpy as np  # buffers read from disk
import pandas as pd  # evidence tables
from IPython.display import display  # dataframe display
from tqdm.auto import tqdm  # one progress bar over the launches

import dtlib  # package root for the checkout location
from dtlib import (  # harness
    allocation,
    cache,
    config,
    container,
    figures,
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
EXPERIMENT = "raster_tradeoff_v1"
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
    raise RuntimeError(f"raster_tradeoff_v1 needs a granted device and CuPy: in_allocation={GRANTED.in_allocation} devices={len(GRANTED.device_uuids)} cupy={'present' if cp else 'absent'}")
xp = cp
GAUSSIAN = cp_ndimage.gaussian_filter
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0], array_module=xp.__name__)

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
RELEASE_STAGE = K("TRADEOFF_RELEASE_STAGE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda", config.as_path)
RENDERS_ROOT = K("TRADEOFF_RENDERS_ROOT", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/validation_renders", config.as_path)
CATALOGUE_PATH = K("TRADEOFF_LANE_CATALOGUE", "config/lanes/raster_lanes_v1.yaml", config.as_path)
LANE_IDS = K("TRADEOFF_LANES", "pt_mdl,pt_preview,legacy,storm_preview,nvdiffrast_preview", config.as_str_list, test=K("TRADEOFF_LANES_TEST", "pt_mdl,pt_preview,legacy,storm_preview,nvdiffrast_preview", config.as_str_list))
PRESETS = K("TRADEOFF_PRESETS", "mirror_specular,grazing_relief,sunshield_backlit", config.as_str_list, test=K("TRADEOFF_PRESETS_TEST", "mirror_specular", config.as_str_list))
VARIANT_PRIM = K("TRADEOFF_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("TRADEOFF_VARIANT_SET", "lighting")
VIEW_COUNT = K("TRADEOFF_VIEWS", 12, int, test=K("TRADEOFF_VIEWS_TEST", 2, int), units="views")
WIDTH = K("TRADEOFF_WIDTH", 1920, int, units="px")
HEIGHT = K("TRADEOFF_HEIGHT", 1080, int, units="px")
TOTAL_SPP = K("TRADEOFF_TOTAL_SPP", 128, int, units="samples")
SETTLE_FRAMES = K("TRADEOFF_SETTLE_FRAMES", 16, int, units="frames")
TEMPORAL_MODES = K("TRADEOFF_TEMPORAL_MODES", "RealTimePathTracing,RaytracedLighting", config.as_str_list)
REFERENCE_REPEATS = K("TRADEOFF_REFERENCE_REPEATS", 2, int, units="launches")
ANNOTATORS = K("TRADEOFF_ANNOTATORS", "rgb,HdrColor,distance_to_camera,semantic_segmentation")
REGION_CLASSES = K("TRADEOFF_REGION_CLASSES", "primary_mirror_segment,sunshield_membrane,spacecraft_bus", config.as_str_list)
NORMAL_INPUT_PAIRS = [tuple(p.split(":")) for p in K("TRADEOFF_NORMAL_INPUT_PAIRS", "pt_preview:pt_preview_normals,storm_preview:storm_preview_normals,nvdiffrast_preview:nvdiffrast_preview_normals", config.as_str_list, note="drop:keep lane pairs whose frames must match where the bound preview materials connect no normal input")]
DETAIL_PAIRS = [tuple(p.split(":")) for p in K("TRADEOFF_DETAIL_PAIRS", "pt_preview:pt_preview_detail,storm_preview_normals:storm_preview_detail,nvdiffrast_preview_normals:nvdiffrast_preview_detail", config.as_str_list, note="flat:detail lane pairs measuring what the declared detail normal maps recover in the preview variant (OI-16)")]
DETAIL_CLASSES = K("TRADEOFF_DETAIL_CLASSES", "sunshield_membrane,thermal_blanket,spacecraft_bus,primary_mirror_segment", config.as_str_list, note="classes the detail-map materials dress, and the mirror that reflects them")
TILE_PX = K("TRADEOFF_TILE_PX", 16, int, units="px")
COST_LANE_IDS = K("TRADEOFF_COST_LANES", "pt_mdl,legacy,storm_preview,nvdiffrast_preview", config.as_str_list, test=K("TRADEOFF_COST_LANES_TEST", "legacy,nvdiffrast_preview", config.as_str_list))
COST_WIDTH = K("TRADEOFF_COST_WIDTH", 2464, int, units="px")
COST_HEIGHT = K("TRADEOFF_COST_HEIGHT", 2056, int, units="px")
COST_VIEWS = K("TRADEOFF_COST_VIEWS", 12, int, test=K("TRADEOFF_COST_VIEWS_TEST", 2, int), units="views")
CLIPPING = tuple(float(v) for v in K("TRADEOFF_CLIPPING", "0.5,2000", config.as_str_list))
REQUIRED_MIB = K("TRADEOFF_REQUIRED_MIB", 11000, int, units="MiB")
TIMEOUT_S = K("TRADEOFF_TIMEOUT_S", 7200.0, float, units="s")
STALL_WINDOW_S = K("TRADEOFF_STALL_WINDOW_S", 900.0, float, units="s")
FIXTURE_CERTIFICATE = K("TRADEOFF_FIXTURE_CERTIFICATE", "", str, note="lane_fixtures_v1 fixture_certificate.json; its run's fixture stage calibrates the raster lanes' display gain at this stage's exposures")
GAIN_EDGE_WINDOW_PX = K("TRADEOFF_GAIN_EDGE_WINDOW_PX", 12, float, units="px", note="the fixture measurement's edge window, as lane_fixtures_v1 uses it")
RESUME = K("TRADEOFF_RESUME", True, config.as_bool, note="reuse a finished capture of the identical lane, stage, views, frame, program, image and repeat")
DISPLAY_ENCODING_RULE = K("TRADEOFF_DISPLAY_ENCODING", "reference", str, note="encoding the raster lanes' display frames are written in: reference follows the single encoding the RTX captures recorded, linear or srgb forces one")
RENDER_WORKERS = K("TRADEOFF_RENDER_WORKERS", 1, int, units="workers", note="concurrent appearance launches, each RTX launch on its own Kit shader cache lane; the cost and gain captures stay one at a time; the full-run operating point comes from the measured worker ladder")
LANE_WARMUP = K("TRADEOFF_LANE_WARMUP", True, config.as_bool, note="warm every cold shader cache lane this run renders on with one discarded single-view launch before any measured launch, since a cold start moves pixels (D-apmc5-041)")
EMBED_PYTHON = K("REGRESSION_EMBED_PYTHON", "/data/shared/env/miniforge3/envs/jwst-base/bin/python", config.as_path)
EMBED_WEIGHTS = K("REGRESSION_EMBED_WEIGHTS", "/data/shared/assets/digital_twin/resnet50_imagenet1k_weights/versions/v2/resnet50-0676ba61.pth", config.as_path)
EMBED_WEIGHTS_SHA256 = K("REGRESSION_EMBED_WEIGHTS_SHA256", "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a")
EMBED_SHORT_SIDE = K("REGRESSION_EMBED_SHORT_SIDE", 224, int, units="px")
EMBED_BATCH = K("REGRESSION_EMBED_BATCH", 12, int, units="views")
EMBED_PRECISION = K("REGRESSION_EMBED_PRECISION", "fp32")
EXPOSURE_KNOBS = {name: K(name, default, cast) for name, default, cast in (
    ("EXPOSURE_TONEMAP_OP", 1, int), ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 5.0, float), ("EXPOSURE_RESPONSIVITY", 1.0, float), ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool),
    ("EXPOSURE_LADDER", "2.0,2e-9,1", str), ("EXPOSURE_LADDER_SPP", 32, int), ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float), ("EXPOSURE_TARGET_MEDIAN", 0.2121, float),
    ("EXPOSURE_CLIPPED_MAX", 0.25, float), ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float), ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float), ("EXPOSURE_SETTLE_STEPS", 1, int),
)}
KIT_KNOBS = {"RENDER_DENOISER": K("RENDER_DENOISER", True, config.as_bool), "KIT_EXPERIENCE": K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit"), "KIT_WARMUP_STEPS": K("KIT_WARMUP_STEPS", 2, int, units="steps")}
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} lanes={len(LANE_IDS)} presets={PRESETS} views_per_preset={VIEW_COUNT} cost_lanes={COST_LANE_IDS}")

# %% [markdown]
# ### 2.1 Run Identity & Lanes
#
# The run opens its own directory tree under the attempt; the reference and the preview path tracer must be the first two lanes, since every other lane is measured against both.

# %%
# open the run, resolve the lanes and assert the budget
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("reports", "figures", "embeddings", "logs"), resolved_config_yaml=K.to_yaml())
CATALOGUE = lanes.load_catalogue(TEAM_ROOT / CATALOGUE_PATH if not CATALOGUE_PATH.is_absolute() else CATALOGUE_PATH)
LANES = lanes.select(CATALOGUE, LANE_IDS)
COST_LANES = lanes.select(CATALOGUE, COST_LANE_IDS)
REFERENCE_ID, PREVIEW_ID = LANES[0].id, LANES[1].id
if CATALOGUE[REFERENCE_ID].role != "reference" or CATALOGUE[PREVIEW_ID].role != "reference_preview":
    raise ValueError(f"the first two lanes must be the reference and the preview reference, got {REFERENCE_ID} ({CATALOGUE[REFERENCE_ID].role}) and {PREVIEW_ID} ({CATALOGUE[PREVIEW_ID].role})")
if RENDER_WORKERS < 1:
    raise ValueError(f"TRADEOFF_RENDER_WORKERS must be positive, got {RENDER_WORKERS}")
if GRANTED.budget_mib < REQUIRED_MIB * RENDER_WORKERS:
    report.blocked("BUDGET", f"granted {GRANTED.budget_mib} MiB against required {REQUIRED_MIB * RENDER_WORKERS} MiB for {RENDER_WORKERS} concurrent launch(es)", slices=GRANTED.shards)
    raise RuntimeError(f"budget {GRANTED.budget_mib} MiB is below the {REQUIRED_MIB} MiB each of {RENDER_WORKERS} concurrent launch(es) needs; resubmit with more slices or fewer workers")
display(pd.DataFrame([{"lane": lane.id, "backend": lane.backend, "mode": lane.mode, "material_model": lane.material_model, "role": lane.role, "temporal": lane.mode in TEMPORAL_MODES, "cost_arm": lane.id in COST_LANE_IDS} for lane in LANES]))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} lanes={len(LANES)} reference={REFERENCE_ID} preview={PREVIEW_ID} budget_mib={GRANTED.budget_mib} workers={RENDER_WORKERS} required_mib={REQUIRED_MIB * RENDER_WORKERS} resume={RESUME}")

# %% [markdown]
# ## 3. Views & Stages
#
# ### 3.1 Retained Views Per Preset
#
# Each lighting preset's retained cameras and calibrated exposure come from its own validation report, and each view names the preset it is rendered under, so one RTX launch covers every preset by switching the variant between views.

# %%
# read every preset's retained views and tag them with their lighting variant
VIEWS_BY_PRESET = {}
PRESET_STAGE = report.start("VIEWS", presets=len(PRESETS), views_per_preset=VIEW_COUNT)
for preset in report.track(PRESET_STAGE, PRESETS):
    report_path = RENDERS_ROOT / preset / "capture_report.json"
    VIEWS_BY_PRESET[preset] = [{**view, "name": f"{preset}__{view['name']}", "variant": {"set": VARIANT_SET, "selection": preset}} for view in raster.retained_views(report_path, count=VIEW_COUNT)]
    print(f"[VIEWS preset] preset={preset} views={len(VIEWS_BY_PRESET[preset])} exposure_s={VIEWS_BY_PRESET[preset][0]['exposure_time_s']} report={report_path} sha256={run.sha256_file(report_path)[:16]}")
ALL_VIEWS = [view for preset in PRESETS for view in VIEWS_BY_PRESET[preset]]
PRESET_STAGE.done("MEASURED", views=len(ALL_VIEWS))
display(pd.DataFrame(ALL_VIEWS)[["name", "focal_length_mm", "exposure_time_s"]].head(12))

# %% [markdown]
# ### 3.2 Lighting Wrappers For The Raster Lanes
#
# Storm and nvdiffrast read a composed stage and cannot switch a variant between views, so each preset gets a wrapper that selects its lighting variant over the release. Each wrapper is reopened and its selection read back.

# %%
# author and verify one lighting wrapper per preset
from pxr import Usd  # noqa: E402 - the USD bindings, needed only from here

LIT = {}
LIT_STAGE = report.start("LIGHTING WRAPPERS", presets=len(PRESETS), variant_prim=VARIANT_PRIM, variant_set=VARIANT_SET)
for preset in report.track(LIT_STAGE, PRESETS):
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
# ## 4. Captures
#
# ### 4.1 Appearance Captures
#
# Every RTX lane renders every preset's views in one launch, temporal lanes after the settle frames at each pose, and the reference renders twice. Each preview-material lane declares what its wrapper does with the UsdPreviewSurface normal inputs: drops them, keeps them as the release wires them, or wires each material's declared detail normal map into them, so section 6.6 can measure what each choice changes. Every raster lane renders once per preset on that preset's wrapper. Launches resume from a per-repeat cache or an identity marker, and a launch whose Kit shader cache was empty when it started is marked cold, so first-use compile is separated from steady cost.
#
# Appearance launches are independent, so `TRADEOFF_RENDER_WORKERS` of them run at once, each RTX launch on its own Kit shader cache lane. Their per-view times are then read under that contention, and the cost table records the worker count beside them; the sensor-frame cost captures in 4.2 and the gain launch in 4.3 still run one at a time.

# %%
# list the appearance launches and the shader cache lanes they render on
SAMPLER.set_phase("appearance")
RTX_KNOBS = {**EXPOSURE_KNOBS, **KIT_KNOBS}


def kit_cache_cold(lane: lanes.Lane, cache_lane: int) -> bool:
    """True when the capture shader cache this lane's launch mounts on its cache lane holds nothing yet."""
    directory = container.OV_CACHE_ROOT / f"capture_suite_raster_{str(lane.mode).lower()}_lane{cache_lane}"
    return not directory.exists() or not any(directory.iterdir())


def views_for(lane: lanes.Lane, views: list[dict]) -> list[dict]:
    """The views as one lane renders them, with the settle frames when it accumulates."""
    return [{**v, "settle_frames": SETTLE_FRAMES if lane.mode in TEMPORAL_MODES else 0} for v in views]


JOBS = []
PLAN_STAGE = report.start("LAUNCH PLAN", lanes=len(LANES), presets=len(PRESETS))
for lane in report.track(PLAN_STAGE, LANES, total=len(LANES)):
    repeats = REFERENCE_REPEATS if lane.id == REFERENCE_ID else 1
    for repeat in range(repeats):
        if lane.backend == "rtx":
            JOBS.append((lane, repeat, "all", views_for(lane, ALL_VIEWS), RELEASE_STAGE, WORKSPACE / "stages" / "release"))
        else:
            JOBS.extend((lane, repeat, preset, views_for(lane, VIEWS_BY_PRESET[preset]), LIT[preset], WORKSPACE / "stages" / preset) for preset in PRESETS)
ACTIVE_WORKERS = min(RENDER_WORKERS, len(JOBS))
CACHE_LANES = list(range(ACTIVE_WORKERS))
RTX_MODES = {str(lane.mode): lane for lane in LANES if lane.backend == "rtx"}
display(pd.DataFrame([{"lane": lane.id, "repeat": repeat, "preset": preset, "backend": lane.backend, "views": len(views)} for lane, repeat, preset, views, _, _ in JOBS]))
PLAN_STAGE.done(launches=len(JOBS), workers_requested=RENDER_WORKERS, workers_effective=ACTIVE_WORKERS, cache_lanes=CACHE_LANES, rtx_modes=sorted(RTX_MODES), required_mib=REQUIRED_MIB * ACTIVE_WORKERS, budget_mib=GRANTED.budget_mib)

# %% [markdown]
# #### 4.1.1 Shader Cache Lane Warm-Up
#
# Each cache lane a measured RTX launch can draw is warmed, per render mode, by one discarded single-view launch when its cache is cold, so no measured frame comes from a first-use compile. Warm lanes are reused across jobs, so a resumed run warms nothing.

# %%
# warm every cold shader cache lane the measured launches can draw, one discarded launch per lane and mode
WARMUPS = [(lane, cache_lane) for lane in RTX_MODES.values() for cache_lane in CACHE_LANES if LANE_WARMUP and kit_cache_cold(lane, cache_lane)]
WARM_STAGE = report.start("CACHE LANE WARM-UP", warmups=len(WARMUPS), lanes=CACHE_LANES, modes=sorted(RTX_MODES))


def warm(lane: lanes.Lane, cache_lane: int) -> dict:
    """One discarded single-view launch that compiles a cache lane's shaders for a render mode."""
    result = raster.capture_lane(lane, release=RELEASE_STAGE, views=views_for(lane, ALL_VIEWS[:1]), out_dir=WORKSPACE / "captures" / "warmup" / f"lane{cache_lane}" / lane.id, work_dir=WORKSPACE / "stages" / "release", knobs=RTX_KNOBS, width=WIDTH, height=HEIGHT, total_spp=TOTAL_SPP, clipping=CLIPPING, annotators=ANNOTATORS, require_semantic_classes=2, timeout_s=TIMEOUT_S, cache=cache.Cache(WORKSPACE / "cache" / "warmup", enabled=False), repeat=0, resume=False, extra_flags=["--variant-prim", VARIANT_PRIM], cache_lane=cache_lane)
    if not result.ok:
        raise RuntimeError(f"warm-up of cache lane {cache_lane} for {lane.mode} failed: {result.reason} log={result.log_path}")
    return {"mode": str(lane.mode), "lane": lane.id, "cache_lane": cache_lane, "launch_s": round(result.elapsed_s, 2), "warm_after": not kit_cache_cold(lane, cache_lane)}


WARM_ROWS = []
if WARMUPS:
    with ThreadPoolExecutor(max_workers=ACTIVE_WORKERS, thread_name_prefix="warmup") as pool:
        for future in as_completed([pool.submit(warm, lane, cache_lane) for lane, cache_lane in WARMUPS]):
            WARM_ROWS.append(future.result())
            WARM_STAGE.step(warmed=len(WARM_ROWS), of=len(WARMUPS), last=WARM_ROWS[-1])
WARM_STAGE.done("MEASURED", warmed=len(WARM_ROWS), already_warm=len(RTX_MODES) * len(CACHE_LANES) - len(WARMUPS))
display(pd.DataFrame(WARM_ROWS) if WARM_ROWS else pd.DataFrame([{"warmups": 0, "lane_warmup": LANE_WARMUP, "cache_lanes": CACHE_LANES}]))

# %% [markdown]
# #### 4.1.2 Measured Launches
#
# The launches run on the worker pool; each takes a free cache lane for its duration and returns it, so no two concurrent launches write one Kit cache. Storm launches share one cache and run one at a time. The table keeps the launch order of the list above.

# %%
# capture every lane at the retained frame, and the reference a second time, on the worker pool
SLOTS: queue.Queue = queue.Queue()
for cache_lane in CACHE_LANES:
    SLOTS.put(cache_lane)
STORM_LOCK = threading.Lock()
NO_LOCK = contextlib.nullcontext()


def launch(index: int) -> tuple[int, int, bool, raster.ProbeResult]:
    """One appearance launch on a free cache lane; the lane returns to the pool when the launch ends."""
    lane, repeat, preset, views, stage_path, work_dir = JOBS[index]
    cache_lane = SLOTS.get()
    try:
        cold = lane.backend == "rtx" and kit_cache_cold(lane, cache_lane)
        out_dir = WORKSPACE / "captures" / f"repeat_{repeat}" / preset / lane.id
        with STORM_LOCK if lane.backend == "storm" else NO_LOCK:
            result = raster.capture_lane(lane, release=stage_path, views=views, out_dir=out_dir, work_dir=work_dir, knobs=RTX_KNOBS, width=WIDTH, height=HEIGHT, total_spp=TOTAL_SPP, clipping=CLIPPING, annotators=ANNOTATORS, require_semantic_classes=2, timeout_s=TIMEOUT_S, cache=cache.Cache(WORKSPACE / "cache" / f"repeat_{repeat}", enabled=RESUME), repeat=repeat, resume=RESUME, extra_flags=["--variant-prim", VARIANT_PRIM] if lane.backend == "rtx" else None, cache_lane=cache_lane)
        return index, cache_lane, cold, result
    finally:
        SLOTS.put(cache_lane)


DONE: dict[int, tuple[int, bool, raster.ProbeResult]] = {}
CAPTURE_STAGE = report.start("APPEARANCE CAPTURES", launches=len(JOBS), px=f"{WIDTH}x{HEIGHT}", views=len(ALL_VIEWS), workers=ACTIVE_WORKERS)
APPEARANCE_STARTED = time.perf_counter()
bar = tqdm(total=len(JOBS), desc="launches", unit="launch")
with ThreadPoolExecutor(max_workers=ACTIVE_WORKERS, thread_name_prefix="launch") as pool:
    for future in as_completed([pool.submit(launch, index) for index in range(len(JOBS))]):
        index, cache_lane, cold, result = future.result()
        DONE[index] = (cache_lane, cold, result)
        lane, repeat, preset = JOBS[index][:3]
        bar.update(1)
        bar.set_postfix_str(f"{lane.id} r{repeat} {preset} {result.status} ok={sum(r.ok for _, _, r in DONE.values())}/{len(DONE)}")
        print(f"[CAPTURE done] lane={lane.id} repeat={repeat} preset={preset} cache_lane={cache_lane} status={result.status} launch_s={result.elapsed_s:,.1f} cold={cold} elapsed_s={time.perf_counter() - APPEARANCE_STARTED:,.1f} reason={result.reason or 'none'}", flush=True)
bar.close()
APPEARANCE_WALL_S = time.perf_counter() - APPEARANCE_STARTED
CAPTURES: dict[tuple[str, int, str], raster.ProbeResult] = {}
LAUNCH_ROWS = []
for index, (lane, repeat, preset, views, _, _) in enumerate(JOBS):
    cache_lane, cold, result = DONE[index]
    CAPTURES[(lane.id, repeat, preset)] = result
    LAUNCH_ROWS.append({"lane": lane.id, "repeat": repeat, "preset": preset, "status": result.status, "reason": result.reason, "launch_s": round(result.elapsed_s, 2), "cold_kit_cache": cold, "views": len(views), "workers": ACTIVE_WORKERS, "cache_lane": cache_lane})
LAUNCHES = pd.DataFrame(LAUNCH_ROWS)
print(f"[APPEARANCE] launches={len(LAUNCHES)} workers={ACTIVE_WORKERS} wall_s={APPEARANCE_WALL_S:,.1f} summed_launch_s={LAUNCHES['launch_s'].sum():,.1f} overlap={LAUNCHES['launch_s'].sum() / max(APPEARANCE_WALL_S, 1e-9):.2f} launches_per_hour={3600.0 * len(LAUNCHES) / max(APPEARANCE_WALL_S, 1e-9):.2f}")
CAPTURE_STAGE.done("MEASURED" if LAUNCHES["status"].isin(["MEASURED"]).all() else "FAILED", ok=int(LAUNCHES["status"].eq("MEASURED").sum()), failed=LAUNCHES.loc[~LAUNCHES["status"].eq("MEASURED"), "lane"].tolist(), wall_s=round(APPEARANCE_WALL_S, 1))
display(LAUNCHES)

# %% [markdown]
# ### 4.2 Cost Captures At The Sensor Frame
#
# One lane per renderer family renders the first preset's views again at the published inspector camera's frame, so each lane's cost is read at the resolution the mission's sensor delivers as well as at the retained frame.

# %%
# time the cost lanes at the sensor frame
SAMPLER.set_phase("cost")
COST_VIEW_LIST = VIEWS_BY_PRESET[PRESETS[0]][:COST_VIEWS]
COST_CAPTURES: dict[str, raster.ProbeResult] = {}
COST_STAGE = report.start("COST CAPTURES", lanes=len(COST_LANES), px=f"{COST_WIDTH}x{COST_HEIGHT}", views=len(COST_VIEW_LIST))
for lane in report.track(COST_STAGE, COST_LANES):
    stage_path, work_dir = (RELEASE_STAGE, WORKSPACE / "stages" / "release") if lane.backend == "rtx" else (LIT[PRESETS[0]], WORKSPACE / "stages" / PRESETS[0])
    result = raster.capture_lane(lane, release=stage_path, views=views_for(lane, COST_VIEW_LIST), out_dir=WORKSPACE / "captures" / "cost" / lane.id, work_dir=work_dir, knobs=RTX_KNOBS, width=COST_WIDTH, height=COST_HEIGHT, total_spp=TOTAL_SPP, clipping=CLIPPING, annotators=ANNOTATORS, require_semantic_classes=2, timeout_s=TIMEOUT_S, cache=cache.Cache(WORKSPACE / "cache" / "cost", enabled=RESUME), repeat=0, resume=RESUME, extra_flags=["--variant-prim", VARIANT_PRIM] if lane.backend == "rtx" else None)
    COST_CAPTURES[lane.id] = result
    print(f"[COST done] lane={lane.id} status={result.status} launch_s={result.elapsed_s:,.1f} reason={result.reason or 'none'}", flush=True)
COST_STAGE.done("MEASURED" if all(r.ok for r in COST_CAPTURES.values()) else "FAILED", ok=sum(r.ok for r in COST_CAPTURES.values()))

# %% [markdown]
# ### 4.3 Display Gain On The Fixtures
#
# RTX writes its frame linear in radiance at a ratio to the exposure-gain model that `lane_fixtures_v1` measured at the inspector camera's exposure. This stage's presets use their own exposure times and f-number, so the reference renders that stage's fixture stage once more, at the nearest range and at each preset's exposure, and the ratio each exposure gives on Lambert targets of known albedo is the ratio the raster lanes are displayed with. The certificate's own ratio is the cross-check.

# %%
# measure the reference's gain on the fixture targets at each preset's exposure
SAMPLER.set_phase("gain")
if not FIXTURE_CERTIFICATE or not Path(FIXTURE_CERTIFICATE).is_file():
    raise FileNotFoundError(f"TRADEOFF_FIXTURE_CERTIFICATE={FIXTURE_CERTIFICATE!r} is not a file; the raster lanes' display gain is calibrated on a lane_fixtures_v1 fixture stage")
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
MODEL_GAINS = {preset: lanefixtures.rtx_exposure_gain(VIEWS_BY_PRESET[preset][0]["exposure_time_s"], EXPOSURE_KNOBS["EXPOSURE_FILM_ISO"], EXPOSURE_KNOBS["EXPOSURE_F_NUMBER"], EXPOSURE_KNOBS["EXPOSURE_RESPONSIVITY"]) for preset in PRESETS}
GAIN_VIEWS = [{**lanefixtures.views({"groups": [GAIN_GROUP]}, FIXTURE_SENSOR, VIEWS_BY_PRESET[preset][0]["exposure_time_s"])[0], "name": f"gain_{preset}", "settle_frames": 0} for preset in PRESETS]
print(f"[GAIN start] certificate={CERT_FILE} sha256={run.sha256_file(CERT_FILE)[:16]} fixture_stage_sha256={run.sha256_file(FIXTURE_STAGE)[:16]} reference={REFERENCE_ID} range_m={GAIN_GROUP['range_m']} views={len(GAIN_VIEWS)} certificate_ratio={CERT.get('reference_gain_ratio')}", flush=True)
reference_lane = CATALOGUE[REFERENCE_ID]
GAIN_RESULT = raster.capture_lane(reference_lane, release=FIXTURE_STAGE, views=GAIN_VIEWS, out_dir=WORKSPACE / "captures" / "gain" / REFERENCE_ID, work_dir=WORKSPACE / "stages" / "fixture", knobs=RTX_KNOBS, width=FIXTURE_SENSOR.width, height=FIXTURE_SENSOR.height, total_spp=TOTAL_SPP, clipping=CLIPPING, annotators=ANNOTATORS, require_semantic_classes=2, timeout_s=TIMEOUT_S, cache=cache.Cache(WORKSPACE / "cache" / "gain", enabled=RESUME), repeat=0, resume=RESUME)
if not GAIN_RESULT.ok:
    raise RuntimeError(f"the fixture gain launch failed: {GAIN_RESULT.status} {GAIN_RESULT.reason}")
GAIN_ROWS = []
GAIN_STAGE = report.start("DISPLAY GAIN", presets=len(PRESETS), launch=GAIN_RESULT.status)
for preset, view in report.track(GAIN_STAGE, list(zip(PRESETS, GAIN_VIEWS, strict=True))):
    frame = raster.load_view(reference_lane, GAIN_RESULT, view["name"], gain=MODEL_GAINS[preset])
    luma = np.clip(np.nan_to_num(np.asarray(frame["hdr"][..., :3], dtype=np.float64)), 0, None) @ np.asarray(regression.LUMA_WEIGHTS, dtype=np.float64)
    expected = {k: CERT["albedo"][k] * CERT["sun"]["irradiance_luma"] / math.pi * MODEL_GAINS[preset] for k in ("target", "backdrop")}
    measured = pd.DataFrame(lanefixtures.measure(luma, frame["distance"], GAIN_GROUP, FIXTURE_SENSOR, window_px=GAIN_EDGE_WINDOW_PX, expected_linear=expected))
    GAIN_ROWS.append({"preset": preset, "exposure_time_s": view["exposure_time_s"], "f_number": EXPOSURE_KNOBS["EXPOSURE_F_NUMBER"], "model_gain": MODEL_GAINS[preset], "target_ratio_median": float(measured["target_radiometric_ratio"].median()), "target_ratio_spread": float(measured["target_radiometric_ratio"].max() - measured["target_radiometric_ratio"].min()), "backdrop_ratio_median": float((measured["backdrop_linear"] / expected["backdrop"]).median()), "worst_edge_error_px": float(measured["worst_edge_error_px"].max())})
GAIN_STAGE.done("MEASURED", presets=len(GAIN_ROWS))
GAIN_TABLE = pd.DataFrame(GAIN_ROWS)
GAIN_TABLE["over_certificate_ratio"] = GAIN_TABLE["target_ratio_median"] / float(CERT["reference_gain_ratio"]) if CERT.get("reference_gain_ratio") else float("nan")
GAINS = {row.preset: row.model_gain * row.target_ratio_median for row in GAIN_TABLE.itertuples()}
display(GAIN_TABLE)
print(f"[GAIN] ratios={GAIN_TABLE.set_index('preset')['target_ratio_median'].round(5).to_dict()} over_certificate={GAIN_TABLE.set_index('preset')['over_certificate_ratio'].round(5).to_dict()} display_gains={ {k: f'{v:.4g}' for k, v in GAINS.items()} }")

# %% [markdown]
# ## 5. Frames
#
# ### 5.1 Load Every View As A Display Frame
#
# Every capture is read as the eight-bit display frame each lane delivers: the RTX rgb annotator as written, and Storm and nvdiffrast radiance under the gain RTX's reference frame was measured to carry. Each preset's model gain is multiplied by the ratio the reference showed on the fixtures at that preset's exposure, read from HdrColor, and the raster frames are written in the encoding the RTX captures recorded for their rgb before they are clamped to eight bits. A capture that rendered HdrColor on the rgb render product wrote rgb linear; since HdrColor renders on its own product rgb carries the declared sRGB transfer. Labels come from each lane's own semantic output where it writes one, and distance from its own depth.

# %%
# the raster lanes are written in the encoding the RTX captures recorded, so every lane reaches the metrics as the same kind of frame
RTX_ENCODINGS = Counter((capture.get("rgb_encoding") or {}).get("encoding") or "unrecorded" for (lane_id, _, _), result in CAPTURES.items() if result.ok and CATALOGUE[lane_id].backend == "rtx" for capture in result.payload.get("captures", []))
ENCODING_STAGE = report.start("ENCODING", rule=DISPLAY_ENCODING_RULE, rtx_recorded=dict(RTX_ENCODINGS))
DETERMINED = sorted(e for e in RTX_ENCODINGS if e in lanemetrics.DISPLAY_ENCODINGS)
if DISPLAY_ENCODING_RULE == "reference":
    if len(DETERMINED) != 1:
        raise RuntimeError(f"the RTX captures record {dict(RTX_ENCODINGS)}; the raster frames follow one recorded encoding, so set TRADEOFF_DISPLAY_ENCODING to linear or srgb for these captures")
    DISPLAY_ENCODING = DETERMINED[0]
elif DISPLAY_ENCODING_RULE in lanemetrics.DISPLAY_ENCODINGS:
    DISPLAY_ENCODING = DISPLAY_ENCODING_RULE
else:
    raise ValueError(f"TRADEOFF_DISPLAY_ENCODING={DISPLAY_ENCODING_RULE!r} is not reference, linear or srgb")
ENCODING_STAGE.done(raster_frames=DISPLAY_ENCODING)

# %%
# load every lane's frames under the retained exposure of each preset
SAMPLER.set_phase("frames")
FRAMES: dict[tuple[str, int, str], dict] = {}
FRAME_DIR = WORKSPACE / "frames"
FRAME_DIR.mkdir(parents=True, exist_ok=True)
FRAME_STAGE = report.start("FRAMES", launches=sum(r.ok for r in CAPTURES.values()), gains={k: f"{v:.3g}" for k, v in GAINS.items()})
for (lane_id, repeat, preset), result in report.track(FRAME_STAGE, [(k, r) for k, r in CAPTURES.items() if r.ok]):
    lane = CATALOGUE[lane_id]
    for view in (ALL_VIEWS if preset == "all" else VIEWS_BY_PRESET[preset]):
        view_preset = view["variant"]["selection"]
        frame = raster.load_view(lane, result, view["name"], gain=GAINS[view_preset], encoding=DISPLAY_ENCODING)
        rgb_path = FRAME_DIR / f"{lane_id}__r{repeat}__{view['name']}__rgb.npy"
        np.save(rgb_path, frame["rgba"])
        # the radiance buffers stay in the lane's capture on disk; no fidelity metric reads them from this table
        FRAMES[(lane_id, repeat, view["name"])] = {**{k: v for k, v in frame.items() if k not in ("hdr", "linear")}, "rgb_path": rgb_path, "preset": view_preset}
RESIDENT_GIB = sum(v.nbytes for f in FRAMES.values() for v in f.values() if isinstance(v, np.ndarray)) / 2**30
FRAME_STAGE.done("MEASURED", frames=len(FRAMES), resident_gib=f"{RESIDENT_GIB:.2f}")
print(f"[FRAMES] frames={len(FRAMES)} lanes={len({k[0] for k in FRAMES})} views={len({k[2] for k in FRAMES})} resident_gib={RESIDENT_GIB:.2f} dir={FRAME_DIR}")

# %% [markdown]
# ## 6. Fidelity
#
# ### 6.1 Reference Repeat Floor
#
# The reference against its own second launch, view by view, is the smallest distance this sample count can resolve; every lane's distance is read beside it.

# %%
# measure the reference's repeat distance on every view
names_of = {}
FLOOR_ROWS = []
FLOOR_STAGE = report.start("FLOOR", views=len(ALL_VIEWS), reference=REFERENCE_ID)
for view in report.track(FLOOR_STAGE, ALL_VIEWS):
    first, second = FRAMES.get((REFERENCE_ID, 0, view["name"])), FRAMES.get((REFERENCE_ID, 1, view["name"]))
    if first is None or second is None:
        continue
    metrics = lanemetrics.compare(first["rgba"], second["rgba"], xp=xp, gaussian=GAUSSIAN, tile=TILE_PX, reference_distance=first["distance"], lane_distance=second["distance"], reference_classes=first["semantic"], class_names=first["class_names"])
    FLOOR_ROWS.append({"view": view["name"], "preset": view["variant"]["selection"], **{k: v for k, v in metrics.items() if not k.startswith("class_pixels")}})
FLOOR = pd.DataFrame(FLOOR_ROWS)
FLOOR_STAGE.done("MEASURED", rows=len(FLOOR))
display(FLOOR[["view", "mapd_levels", "ssim", "worst_tile_mad_levels"]].describe())
print(f"[FLOOR] views={len(FLOOR)} mapd_levels_max={FLOOR['mapd_levels'].max() if not FLOOR.empty else 'none'} ssim_min={FLOOR['ssim'].min() if not FLOOR.empty else 'none'} worst_tile_max={FLOOR['worst_tile_mad_levels'].max() if not FLOOR.empty else 'none'}")

# %% [markdown]
# ### 6.2 Every Lane Against Both Anchors
#
# Each lane's frame against the reference and against the path tracer on the preview materials, with the region distances inside the reference's mirror, sunshield and bus classes, label agreement where the lane writes labels and depth parity.

# %%
# compare every lane with the reference and with the preview path tracer on every view
PER_VIEW_ROWS = []
COMPARE_STAGE = report.start("COMPARE", lanes=len(LANES), views=len(ALL_VIEWS), anchors=f"{REFERENCE_ID},{PREVIEW_ID}")
# one step per lane and view, so the progress log moves at the pace of the device work
for lane, view in report.track(COMPARE_STAGE, [(lane, view) for lane in LANES for view in ALL_VIEWS]):
    cand = FRAMES.get((lane.id, 0, view["name"]))
    if cand is None:
        continue
    row = {"lane": lane.id, "view": view["name"], "preset": view["variant"]["selection"], "renderer_s": cand.get("renderer_s"), "delivered_s": cand.get("delivered_s"), "exposure_settled": bool(cand.get("exposure_settle_steps") or 0)}
    for anchor_id, tag in ((REFERENCE_ID, "ref"), (PREVIEW_ID, "preview")):
        anchor = FRAMES.get((anchor_id, 0, view["name"]))
        if anchor is None:
            continue
        metrics = lanemetrics.compare(anchor["rgba"], cand["rgba"], xp=xp, gaussian=GAUSSIAN, tile=TILE_PX, reference_distance=anchor["distance"], lane_distance=cand["distance"], reference_classes=anchor["semantic"], class_names=anchor["class_names"], lane_classes=cand.get("semantic"), lane_class_names=cand.get("class_names") or None)
        row.update({f"{k}__{tag}": v for k, v in metrics.items() if not k.startswith("class_pixels") and (not k.startswith("class_mad") or k.split("::")[1] in {*REGION_CLASSES, *DETAIL_CLASSES})})
    PER_VIEW_ROWS.append(row)
PER_VIEW = pd.DataFrame(PER_VIEW_ROWS)


def timed_median(rows: pd.DataFrame, column: str) -> float:
    """A timing column's median over the views not preceded by an exposure settle, whose accumulation the render timer misses."""
    return float(rows.loc[~rows["exposure_settled"].astype(bool), column].median())


COMPARE_STAGE.done("MEASURED", rows=len(PER_VIEW))
display(PER_VIEW.groupby("lane")[["mapd_levels__ref", "ssim__ref", "worst_tile_mad_levels__ref", "mapd_levels__preview", "ssim__preview"]].mean().round(4))
print(f"[COMPARE] rows={len(PER_VIEW)} lanes={PER_VIEW['lane'].nunique() if not PER_VIEW.empty else 0}")

# %% [markdown]
# ### 6.3 Embeddings
#
# Every frame is embedded with the pinned ResNet-50 in the torch environment on the granted device, one ledger record per batch, and each lane's embedding distance from the reference is read beside the reference's own repeat distance.

# %%
# run the embedding step in the torch environment and read each lane's distance from the reference
SAMPLER.set_phase("embeddings")
EMBED_MANIFEST = RUN.write_json(RUN.dir("embeddings") / "manifest.json", [{"key": f"{lane_id}::{repeat}::{view}", "path": str(frame["rgb_path"])} for (lane_id, repeat, view), frame in FRAMES.items()], role="report")
EMBED_OUT = RUN.dir("embeddings") / "embeddings.npz"
EMBED_LEDGER = RUN.dir("embeddings") / "ledger.jsonl"
EMBED_LOG = RUN.dir("logs") / "embed_views.log"
argv = [str(EMBED_PYTHON), "-m", "programs.embed_views", "--manifest", str(EMBED_MANIFEST), "--weights", str(EMBED_WEIGHTS), "--weights-sha256", EMBED_WEIGHTS_SHA256, "--short-side", str(EMBED_SHORT_SIDE), "--batch", str(EMBED_BATCH), "--precision", EMBED_PRECISION, "--out", str(EMBED_OUT), "--ledger", str(EMBED_LEDGER)]
EMBED_STAGE = report.start("EMBED", frames=len(FRAMES), python=str(EMBED_PYTHON), weights=EMBED_WEIGHTS.name, short_side=EMBED_SHORT_SIDE)
env = {**os.environ, "PYTHONPATH": str(TEAM_ROOT / "src"), "DT_SEED": str(run.PROJECT_SEED)}
with EMBED_LOG.open("w", encoding="utf-8") as log, subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) as process:
    for line in process.stdout:
        log.write(line)
        print(line.rstrip(), flush=True)
        if line.startswith("[EMBED batch]"):
            EMBED_STAGE.step(batch=line.split()[2])
    returncode = process.wait()
if returncode != 0 or not EMBED_OUT.is_file():
    raise RuntimeError(f"the embedding step failed: returncode={returncode} log={EMBED_LOG}")
loaded = np.load(EMBED_OUT)
EMBEDDINGS = {str(k): v for k, v in zip(loaded["keys"], loaded["embeddings"], strict=True)}
for path, role in ((EMBED_OUT, "table"), (EMBED_LEDGER, "report"), (EMBED_LOG, "log")):
    RUN.register(path, role=role)
PER_VIEW["embedding_rmse__ref"] = [regression.embedding_rmse(EMBEDDINGS[f"{row.lane}::0::{row.view}"], EMBEDDINGS[f"{REFERENCE_ID}::0::{row.view}"]) for row in PER_VIEW.itertuples()]
FLOOR["embedding_rmse"] = [regression.embedding_rmse(EMBEDDINGS[f"{REFERENCE_ID}::1::{row.view}"], EMBEDDINGS[f"{REFERENCE_ID}::0::{row.view}"]) for row in FLOOR.itertuples()]
EMBED_STAGE.done("MEASURED", embeddings=len(EMBEDDINGS), floor_max=float(FLOOR["embedding_rmse"].max()) if not FLOOR.empty else None)
display(PER_VIEW.groupby("lane")["embedding_rmse__ref"].agg(["median", "max"]))

# %% [markdown]
# ### 6.4 Material & Renderer Decomposition
#
# For each lane rendering the preview materials, the distance from the reference splits into the material part (the path tracer on preview against the reference) and the renderer part (the lane against the path tracer on preview). For the MDL lanes the whole distance is renderer.

# %%
# split each lane's distance into its material and renderer parts
DECOMP_ROWS = []
material_part = PER_VIEW[PER_VIEW["lane"] == PREVIEW_ID].set_index("view")
DECOMP_STAGE = report.start("DECOMPOSITION", lanes=PER_VIEW["lane"].nunique())
for lane_id, group in report.track(DECOMP_STAGE, [(k, g) for k, g in PER_VIEW.groupby("lane") if CATALOGUE[k].role != "diagnostic"]):
    preview = CATALOGUE[lane_id].material_model == "preview"
    for metric in ("mapd_levels", "ssim", "embedding_rmse"):
        total = float(group[f"{metric}__ref"].mean())
        material = float(material_part.loc[group["view"], f"{metric}__ref"].mean()) if preview and lane_id != PREVIEW_ID and f"{metric}__ref" in material_part else (total if lane_id == PREVIEW_ID else 0.0)
        renderer = float(group[f"{metric}__preview"].mean()) if preview and lane_id != PREVIEW_ID and f"{metric}__preview" in group else (0.0 if lane_id == PREVIEW_ID else total)
        DECOMP_ROWS.append({"lane": lane_id, "material_model": CATALOGUE[lane_id].material_model, "metric": metric, "total_vs_reference": total, "material_part": material, "renderer_part": renderer, "reference_floor": float(FLOOR[metric].mean()) if metric in FLOOR else float("nan")})
DECOMPOSITION = pd.DataFrame(DECOMP_ROWS)
DECOMP_STAGE.done("MEASURED", rows=len(DECOMPOSITION))
display(DECOMPOSITION[DECOMPOSITION["metric"] == "mapd_levels"])
print(f"[DECOMPOSITION] rows={len(DECOMPOSITION)} material_part_mapd={DECOMPOSITION.loc[(DECOMPOSITION['lane'] == PREVIEW_ID) & (DECOMPOSITION['metric'] == 'mapd_levels'), 'material_part'].tolist()}")

# %% [markdown]
# ### 6.5 Reconstruction Ladder & Effect Ablation
#
# Every Legacy variant against the held Legacy lane and against the reference, so each reconstruction setting and each effect is priced: what it changes in the frame, and what the lane costs without it.

# %%
# read the Legacy ladder and ablation against the held lane and the reference
legacy_ids = [lane.id for lane in LANES if lane.mode == "RaytracedLighting"]
LEGACY_ROWS = []
LEGACY_STAGE = report.start("LEGACY", variants=len(legacy_ids))
held = PER_VIEW[PER_VIEW["lane"] == "legacy"].set_index("view") if "legacy" in legacy_ids else None
for lane_id in report.track(LEGACY_STAGE, legacy_ids):
    rows = PER_VIEW[PER_VIEW["lane"] == lane_id]
    lane = CATALOGUE[lane_id]
    kind = "held" if lane_id == "legacy" else ("ablation" if lane.role == "ablation" else "reconstruction")
    LEGACY_ROWS.append({"lane": lane_id, "kind": kind, "settings": json.dumps({**lane.launch_settings, **lane.runtime_settings}), "mapd_levels__ref": float(rows["mapd_levels__ref"].mean()), "ssim__ref": float(rows["ssim__ref"].mean()), "embedding_rmse__ref": float(rows["embedding_rmse__ref"].mean()), **{f"class_mad_levels::{c}__ref": float(rows[f"class_mad_levels::{c}__ref"].mean()) for c in REGION_CLASSES if f"class_mad_levels::{c}__ref" in rows}, "renderer_s_median": timed_median(rows, "renderer_s"), "delta_mapd_vs_held": float(rows["mapd_levels__ref"].mean() - held["mapd_levels__ref"].mean()) if held is not None else float("nan"), "delta_renderer_s_vs_held": timed_median(rows, "renderer_s") - timed_median(held, "renderer_s") if held is not None else float("nan")})
LEGACY = pd.DataFrame(LEGACY_ROWS)
LEGACY_STAGE.done("MEASURED", rows=len(LEGACY))
display(LEGACY)
print(f"[LEGACY] variants={len(LEGACY)} kinds={LEGACY['kind'].value_counts().to_dict() if not LEGACY.empty else {}}")

# %% [markdown]
# ### 6.6 Normal Inputs & Detail Normals
#
# Two checks on the preview materials. Where the scene's bound preview materials connect no normal input, a lane that drops the inputs and the same lane that keeps them must deliver the same frame; the raster lanes are deterministic, so their frames must be identical, and the path tracer's pair is read beside its own repeat floor. The detail lanes wire each material's declared detail normal map, which only the MDL variant reads, into its preview normal input, and their distance from the reference is read beside the flat lanes' overall and inside the classes those materials dress (open item OI-16).

# %%
# measure the drop and keep pairs, then the flat and detail pairs, on every view


def pair_distance(a_id: str, b_id: str, view_name: str) -> float | None:
    """Mean absolute display-frame difference of two lanes on one view, in eight-bit levels, on the device."""
    a, b = FRAMES.get((a_id, 0, view_name)), FRAMES.get((b_id, 0, view_name))
    if a is None or b is None:
        return None
    return float(regression.mapd(xp.asarray(a["rgba"]), xp.asarray(b["rgba"]), xp=xp) * 255.0)


SAMPLER.set_phase("normals")
present = set(LANE_IDS)
equality_pairs = [(drop, keep) for drop, keep in NORMAL_INPUT_PAIRS if drop in present and keep in present]
detail_pairs = [(flat, detail) for flat, detail in DETAIL_PAIRS if flat in present and detail in present]
NORMALS_STAGE = report.start("NORMAL INPUTS", equality_pairs=len(equality_pairs), detail_pairs=len(detail_pairs), views=len(ALL_VIEWS), detail_classes=DETAIL_CLASSES)
EQUALITY_ROWS = []
for drop, keep in report.track(NORMALS_STAGE, equality_pairs):
    distances = [d for d in (pair_distance(drop, keep, v["name"]) for v in ALL_VIEWS) if d is not None]
    deterministic = CATALOGUE[drop].backend != "rtx"
    EQUALITY_ROWS.append({"drop_lane": drop, "keep_lane": keep, "backend": CATALOGUE[drop].backend, "views": len(distances), "mapd_levels_mean": float(np.mean(distances)) if distances else float("nan"), "mapd_levels_max": float(np.max(distances)) if distances else float("nan"), "reference_floor_mapd_levels_mean": float(FLOOR["mapd_levels"].mean()) if not FLOOR.empty else float("nan"), "identical": bool(deterministic and distances and max(distances) == 0.0), "check": "bit-identical frames" if deterministic else "beside the reference repeat floor"})
NORMAL_EQUALITY = pd.DataFrame(EQUALITY_ROWS)
release_detail_maps = materialvariant.detail_normal_maps(Usd.Stage.Open(str(RELEASE_STAGE)))
wrapper_records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((WORKSPACE / "stages").glob("**/release_preview_detail.json"))]
detail_counts = sorted({int(r["normal_inputs"]["detail_count"]) for r in wrapper_records})
DETAIL_ROWS = []
for flat, detail in detail_pairs:
    flat_rows, detail_rows = PER_VIEW[PER_VIEW["lane"] == flat].set_index("view"), PER_VIEW[PER_VIEW["lane"] == detail].set_index("view")
    views = sorted(set(flat_rows.index) & set(detail_rows.index))
    row = {"flat_lane": flat, "detail_lane": detail, "backend": CATALOGUE[detail].backend, "views": len(views), "flat_mapd_levels__ref": float(flat_rows.loc[views, "mapd_levels__ref"].mean()), "detail_mapd_levels__ref": float(detail_rows.loc[views, "mapd_levels__ref"].mean())}
    row["change_mapd_levels__ref"] = row["detail_mapd_levels__ref"] - row["flat_mapd_levels__ref"]
    if CATALOGUE[detail].backend != "rtx" and "pt_preview_detail" in present:
        against = [d for d in (pair_distance("pt_preview_detail", detail, v) for v in views) if d is not None]
        row["renderer_part_detail_mapd_levels"] = float(np.mean(against)) if against else float("nan")
    for cls in DETAIL_CLASSES:
        column = f"class_mad_levels::{cls}__ref"
        if column in PER_VIEW:
            row[f"flat::{cls}"] = float(flat_rows.loc[views, column].mean())
            row[f"detail::{cls}"] = float(detail_rows.loc[views, column].mean())
    DETAIL_ROWS.append(row)
DETAIL = pd.DataFrame(DETAIL_ROWS)
NORMALS_STAGE.done("MEASURED", equality_rows=len(NORMAL_EQUALITY), detail_rows=len(DETAIL), release_detail_maps=len(release_detail_maps), wrapper_detail_counts=detail_counts)
display(NORMAL_EQUALITY)
display(DETAIL.round(3) if not DETAIL.empty else pd.DataFrame([{"detail": "no detail lanes in this run"}]))
print(f"[NORMALS] raster_pairs_identical={NORMAL_EQUALITY.loc[NORMAL_EQUALITY['backend'] != 'rtx', 'identical'].tolist()} rtx_pair_mapd={NORMAL_EQUALITY.loc[NORMAL_EQUALITY['backend'] == 'rtx', 'mapd_levels_mean'].round(4).tolist()} floor={NORMAL_EQUALITY['reference_floor_mapd_levels_mean'].round(4).tolist()[:1]} release_detail_maps={len(release_detail_maps)} wrapper_detail_counts={detail_counts}")

# %%
# draw the detail lanes against the flat lanes, overall and inside the detail classes
if DETAIL.empty:
    FIGURE_DETAIL = None
    print("[DETAIL figure] skipped: this run renders no detail lanes")
else:
    groups = ["overall", *[c for c in DETAIL_CLASSES if f"flat::{c}" in DETAIL]]
    print(f"[DETAIL figure start] pairs={len(DETAIL)} groups={groups}")
    fig, axes = plt.subplots(1, len(DETAIL), figsize=(5.2 * len(DETAIL), 4.4), sharey=True, squeeze=False)
    for ax, row in zip(axes[0], DETAIL.itertuples(), strict=True):
        flat_values = [row.flat_mapd_levels__ref, *[DETAIL.loc[row.Index, f"flat::{c}"] for c in groups[1:]]]
        detail_values = [row.detail_mapd_levels__ref, *[DETAIL.loc[row.Index, f"detail::{c}"] for c in groups[1:]]]
        positions = np.arange(len(groups))
        ax.bar(positions - 0.2, flat_values, width=0.4, label=f"{row.flat_lane} (flat)", color="#9aa5b1")
        ax.bar(positions + 0.2, detail_values, width=0.4, label=f"{row.detail_lane} (detail)", color="#76b900")
        ax.set_xticks(positions, groups, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{row.backend}: detail changes {row.change_mapd_levels__ref:+.2f} levels", fontsize=9)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("mean absolute difference from the reference (levels)")
    fig.suptitle("Preview materials with and without the declared detail normal maps (OI-16)", fontsize=11)
    fig.tight_layout()
    FIGURE_DETAIL = figures.publish(fig, RUN.dir("figures") / "detail_normals.png", subject="each preview lane's distance from the reference with and without the declared detail normal maps, overall and inside the classes those materials dress", sidecar={"rows": DETAIL.round(6).to_dict(orient="records"), "release_detail_maps": release_detail_maps, "wrapper_detail_counts": detail_counts, "equality": NORMAL_EQUALITY.round(6).to_dict(orient="records")})
    print(f"[DETAIL figure] figure={FIGURE_DETAIL}")

# %% [markdown]
# ## 7. Cost
#
# ### 7.1 Time, Memory & Compile Per Lane
#
# Each lane's renderer time per view and delivered time per view at the retained frame and at the sensor frame, its peak device memory, its launch time with the cold-cache flag, and valid frames per GPU-hour from its delivered time. `retained_frame_workers` is the number of appearance launches that ran at once while the retained-frame times were taken; the sensor-frame times always come from one launch at a time.

# %%
# tabulate each lane's cost at both frames
COST_ROWS = []
COST_TABLE_STAGE = report.start("COST TABLE", lanes=len(LANES))
for lane in report.track(COST_TABLE_STAGE, LANES):
    rows = PER_VIEW[PER_VIEW["lane"] == lane.id]
    launches = LAUNCHES[(LAUNCHES["lane"] == lane.id) & (LAUNCHES["repeat"] == 0)]
    peak = []
    for (lane_id, repeat, _), result in CAPTURES.items():
        if lane_id == lane.id and repeat == 0 and result.ok:
            peak.extend(float((c.get("device_memory") or {}).get("process_mib") or 0.0) for c in result.payload.get("captures", []))
            peak.append(float((result.payload.get("timing") or {}).get("peak_allocated_mib") or 0.0))
    sensor = COST_CAPTURES.get(lane.id)
    sensor_s = [((c.get("timing") or {}).get("render_s") or (c.get("timing") or {}).get("median_render_s") or ((c.get("timing") or {}).get("median_total_ms") or 0) / 1e3) for c in (sensor.payload.get("captures", []) if sensor is not None and sensor.ok else []) if not (c.get("timing") or {}).get("exposure_settle_steps")]
    delivered = timed_median(rows, "delivered_s") if rows["delivered_s"].notna().any() else timed_median(rows, "renderer_s")
    COST_ROWS.append({"lane": lane.id, "backend": lane.backend, "renderer_s_median": timed_median(rows, "renderer_s"), "delivered_s_median": delivered, "frames_per_gpu_hour": 3600.0 / delivered if delivered else float("nan"), "renderer_s_sensor_median": float(np.median(sensor_s)) if sensor_s else float("nan"), "launch_s": float(launches["launch_s"].sum()), "cold_kit_cache": bool(launches["cold_kit_cache"].any()), "peak_process_mib": max(peak) if peak else float("nan"), "retained_frame_workers": ACTIVE_WORKERS})
COST = pd.DataFrame(COST_ROWS)
COST_TABLE_STAGE.done("MEASURED", rows=len(COST), retained_frame_workers=ACTIVE_WORKERS)
display(COST)
print(f"[COST] retained_frame_workers={ACTIVE_WORKERS} sensor_frame_workers=1 {COST.set_index('lane')[['renderer_s_median', 'renderer_s_sensor_median', 'frames_per_gpu_hour']].round(4).to_dict(orient='index')}")

# %% [markdown]
# ## 8. Trade-Off
#
# ### 8.1 Fidelity Against Cost
#
# One row per lane: its mean distance from the reference over every view and preset, its region distances, its reference floor, and its renderer time per view. The Pareto front is the set of lanes no other lane beats on both fidelity and cost.

# %%
# build the trade-off table and draw the Pareto front
TRADE = PER_VIEW[PER_VIEW["lane"].map(lambda lane_id: CATALOGUE[lane_id].role != "diagnostic")].groupby("lane").agg(mapd_levels__ref=("mapd_levels__ref", "mean"), ssim__ref=("ssim__ref", "mean"), embedding_rmse__ref=("embedding_rmse__ref", "mean"), **{f"mad::{c}": (f"class_mad_levels::{c}__ref", "mean") for c in REGION_CLASSES if f"class_mad_levels::{c}__ref" in PER_VIEW}).reset_index().merge(COST, on="lane", how="left")
TRADE["pareto"] = [not any((o.renderer_s_median <= r.renderer_s_median) and (o.mapd_levels__ref <= r.mapd_levels__ref) and ((o.renderer_s_median < r.renderer_s_median) or (o.mapd_levels__ref < r.mapd_levels__ref)) for o in TRADE.itertuples() if o.lane != r.lane) for r in TRADE.itertuples()]
print(f"[TRADE start] lanes={len(TRADE)} pareto={TRADE.loc[TRADE['pareto'], 'lane'].tolist()} floor_mapd={FLOOR['mapd_levels'].mean() if not FLOOR.empty else 'none'}")
fig, ax = plt.subplots(figsize=(11, 6.5))
for row in TRADE.itertuples():
    ax.scatter(row.renderer_s_median, row.mapd_levels__ref, s=60 if row.pareto else 25, color="tab:green" if CATALOGUE[row.lane].backend != "rtx" else ("tab:red" if row.pareto else "tab:blue"))
    ax.annotate(row.lane, (row.renderer_s_median, row.mapd_levels__ref), fontsize=7, xytext=(3, 3), textcoords="offset points")
front = TRADE[TRADE["pareto"]].sort_values("renderer_s_median")
ax.plot(front["renderer_s_median"], front["mapd_levels__ref"], color="tab:red", lw=1)
if not FLOOR.empty:
    ax.axhline(FLOOR["mapd_levels"].mean(), color="0.5", ls="--", label="reference repeat floor")
ax.set_xscale("log")
ax.set_xlabel(f"renderer seconds per view at the retained frame, {ACTIVE_WORKERS} concurrent launch(es) (log)")
ax.set_ylabel("mean absolute pixel difference from the reference (levels)")
ax.set_title("Fidelity against cost, every lane over every view and preset")
ax.legend(fontsize=8)
FIGURE_PARETO = figures.publish(fig, RUN.dir("figures") / "pareto.png", subject="each lane's mean distance from the reference against its renderer time per view, with the Pareto front", sidecar={"rows": TRADE.round(6).to_dict(orient="records"), "floor_mapd_levels": float(FLOOR["mapd_levels"].mean()) if not FLOOR.empty else None})
display(TRADE)
print(f"[TRADE] figure={FIGURE_PARETO}")

# %% [markdown]
# ### 8.2 Region Distances
#
# Each lane's distance inside the mirror, sunshield and bus regions, where inspection looks, beside the reference floor in the same regions.

# %%
# plot each lane's region distances
region_columns = [c for c in TRADE.columns if c.startswith("mad::")]
print(f"[REGIONS start] lanes={len(TRADE)} regions={region_columns}")
fig, ax = plt.subplots(figsize=(14, 5))
width = 0.8 / max(1, len(region_columns))
for i, column in enumerate(region_columns):
    ax.bar(np.arange(len(TRADE)) + i * width, TRADE[column], width=width, label=column.split("::")[1])
ax.set_xticks(np.arange(len(TRADE)) + 0.4 - width / 2, TRADE["lane"], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("mean absolute difference from the reference (levels)")
ax.legend(fontsize=8)
FIGURE_REGIONS = figures.publish(fig, RUN.dir("figures") / "region_distances.png", subject="each lane's mean distance from the reference inside the mirror, sunshield and bus regions", sidecar={"rows": TRADE[["lane", *region_columns]].round(6).to_dict(orient="records")})
print(f"[REGIONS] figure={FIGURE_REGIONS}")

# %% [markdown]
# ## 9. Report & Close-Out
#
# ### 9.1 Tables
#
# The per-view comparison, the floor, the decomposition, the Legacy ladder and ablation, the cost and the trade-off are written where the finding cites them.

# %%
# write the stage's tables
SAMPLER.set_phase("report")
TABLES = {"per_view.csv": PER_VIEW, "reference_floor.csv": FLOOR, "decomposition.csv": DECOMPOSITION, "legacy_variants.csv": LEGACY, "cost.csv": COST, "tradeoff.csv": TRADE, "launches.csv": LAUNCHES, "display_gain.csv": GAIN_TABLE, "normal_inputs_equality.csv": NORMAL_EQUALITY, "detail_normals.csv": DETAIL}
TABLE_STAGE = report.start("TABLES", tables=len(TABLES), root=RUN.dir("reports"))
for name, frame in report.track(TABLE_STAGE, list(TABLES.items())):
    path = RUN.dir("reports") / name
    frame.to_csv(path, index=False)
    RUN.register(path, role="report")
    print(f"[TABLE] {name} rows={len(frame)} sha256={run.sha256_file(path)[:16]}")
TABLE_STAGE.done("MEASURED", tables=len(TABLES))

# %% [markdown]
# ### 9.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across the captures, the embeddings and the analysis.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this stage", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 9.3 Close-Out
#
# The launches measured against the launches asked for, the reference floor, the Pareto lanes, the sizing record and where every table, figure and capture lives.

# %%
# close the run with the trade-off, the counts and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SIZING = sorted((WORKSPACE / "reports").glob(f"sizing_{os.environ.get('SLURM_JOB_ID', '')}*.json"))
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "lanes_expected": len(JOBS) + len(COST_LANES),
    "lanes_measured": int(LAUNCHES["status"].eq("MEASURED").sum()) + sum(r.ok for r in COST_CAPTURES.values()),
    "controls_ok": bool(not FLOOR.empty and len(FLOOR) == len(ALL_VIEWS)),
    "views": len(ALL_VIEWS),
    "pareto": TRADE.loc[TRADE["pareto"], "lane"].tolist(),
    "reference_floor_mapd_levels": float(FLOOR["mapd_levels"].mean()) if not FLOOR.empty else None,
    "release": {"path": str(RELEASE_STAGE), "sha256": RELEASE_SHA},
    "raster_normal_pairs_identical": bool(NORMAL_EQUALITY.loc[NORMAL_EQUALITY["backend"] != "rtx", "identical"].all()) if not NORMAL_EQUALITY.empty else None,
    "detail_wired_all": bool(detail_counts == [len(release_detail_maps)]) if wrapper_records else None,
    "detail_change_mapd_levels": DETAIL.set_index("detail_lane")["change_mapd_levels__ref"].round(6).to_dict() if not DETAIL.empty else {},
    "captures_root": str(WORKSPACE / "captures"),
    "sizing_record": str(SIZING[-1]) if SIZING else "absent",
    "device_uuid": GRANTED.device_uuids[0],
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE] launches={SUMMARY['lanes_measured']}/{SUMMARY['lanes_expected']} floor_views={len(FLOOR)} pareto={SUMMARY['pareto']} sizing={SUMMARY['sizing_record']}")
print(f"[CLOSE artifacts] figures={FIGURE_PARETO},{FIGURE_REGIONS},{FIGURE_COMPUTE},{FIGURE_DETAIL or 'no detail figure'} summary={SUMMARY_PATH} captures={WORKSPACE / 'captures'}")
print(f"[CLOSE normals] raster_pairs_identical={SUMMARY['raster_normal_pairs_identical']} detail_wired_all={SUMMARY['detail_wired_all']} detail_change_mapd_levels={SUMMARY['detail_change_mapd_levels']}")
print(f"[{EXPERIMENT} done] status={'MEASURED' if SUMMARY['lanes_measured'] == SUMMARY['lanes_expected'] else 'INCOMPLETE'} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
