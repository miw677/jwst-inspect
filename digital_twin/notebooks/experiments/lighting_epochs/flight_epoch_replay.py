# %% [markdown]
# # Flight Epoch Replay
#
# Lighting epochs study, experiment `flight_epoch_replay`, protocol `research/studies/lighting_epochs/protocols/flight_epoch_replay_v1.md`.
#
# This experiment replays the real Horizons trajectories of the James Webb Space Telescope and the Nancy Grace Roman Space Telescope into epoch-correct flight stages. The sun light composes from the published calibrated environment layer and is oriented and inverse-square scaled from the ephemeris at every sample, the star dome is held inertially fixed with the equatorial-to-ecliptic obliquity tilt, the spacecraft state carries a time-sampled constrained science attitude built from the sun-target geometry, and angularly exact Earth and Moon proxies ride at a declared display distance. The JWST states load from the raw Horizons CSV tree; Roman and Moon states fetch from the Horizons API into the attempt raw cache with a manifest, because Roman launched on 2026-08-30 and its reconstructed trajectory only exists behind that service.
#
# One section needs a GPU: the rendered evidence that light arrives from the authored direction. It runs as a container job step inside the allocation this notebook already holds, and where the granted budget cannot carry it the criterion reports blocked with the measured deficit rather than rendering something smaller. The physics implementation guide `docs/methods/omniverse_physics.md` documents the conventions this stage authors.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Ephemeris & Flight States](#3-ephemeris--flight-states)
# - [4. Attitude & Pointing](#4-attitude--pointing)
# - [5. Flight Stages](#5-flight-stages)
# - [6. Rendered Evidence](#6-rendered-evidence)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The same harness and the same pinned kernel as every stage of the chain, plus the flight-state service this experiment introduces.

# %%
# imports
import getpass
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from IPython.display import display
from pxr import Usd, UsdLux

import dtlib
from dtlib import acceptance, allocation, cache, config, container, figures, flightstate, framereference, mlflow_run, perf, publication, renderstage, report, run, spectral, telemetry

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "flight_epoch_replay"
STUDY = "lighting_epochs"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# This notebook submits no job. The flight renders in section 6 run as job steps inside the allocation reported here, so these slices are the ceiling for the whole run.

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
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, gpu_stages_this_run=1)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt root `tools/allocate_attempt.py` allocated for this experiment, verifying the protocol pin, and every library that takes a seed is seeded from the project seed.

# %%
# bind this run to its allocated attempt and verify the protocol pin
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], experiment=ATTEMPT["experiment"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses, resolved from the layered config (common pipeline, target, experiment) and frozen. The replay window, epoch, target pointing, elongation windows, Horizons endpoints, proxy geometry, star dome tilt, render contract, and every tolerance are parameters, so a reviewer changes any of them by setting a `DT_<NAME>` variable and re-running.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path), note="test mode publishes its own tree so a pre-check never poses as full evidence")
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{getpass.getuser()}/digital_twin/cache"), config.as_path, note="identity-keyed cache shared across attempts; a hit is validated file by file")
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)
STAGE_ENABLED = K("FLT_STAGE_ENABLED", True, config.as_bool, test=K("FLT_STAGE_ENABLED_TEST", False, config.as_bool), note="stage a versioned copy for the shared-asset custody; test mode never stages")
STAGE_ROOT = K("FLT_STAGE_ROOT", WORKSPACE / "publish", config.as_path, note="attempt-local staging; the custody tool copies from here on approval")
STAGE_GROUP = K("FLT_STAGE_GROUP", "digital_twin")
STAGE_DELIVERABLE = K("FLT_STAGE_DELIVERABLE", "flight_stages")
STAGE_VERSION = K("FLT_STAGE_VERSION", "v7", note="the version id the staged copy is requested under")
ENTRY_SLURM = K("FLT_ENTRY_SLURM", "-p interactive --time=01:00:00 --gres=shard:user:6 --cpus-per-task=24 --mem=72G", note="the job a member submits to rebuild: one capture owner, whose 11,602 MiB fits six slices; job 37790 took 11:25 on six slices with 72 GiB, and an interactive job of at most three hours carries no plan")
PUBLICATION_RECORDS_ROOT = K("PUBLICATION_RECORDS_ROOT", "/data/groups/digital_twin/records/runs", config.as_path, note="where tools/seal_attempts.py seals this attempt; the staged copy's provenance paths cite that sealed record")
PUBLICATION_REPOSITORY = K("PUBLICATION_REPOSITORY", "jwst-inspect/jwst_inspect")
PUBLICATION_CONTAINER = K("PUBLICATION_CONTAINER", str(container.DEFAULT_IMAGE), note="the pinned image the capture steps ran in, named in the reproduction record")
PUBLICATION_TEXT_MAX_BYTES = K("PUBLICATION_TEXT_MAX_BYTES", 64 << 20, int, units="bytes", note="matches the custody scan's text ceiling so every file it reads is rewritten here")
PUBLICATION_SCAN = K("PUBLICATION_SCAN", True, config.as_bool, note="run jwst-asset-publish scan on the staged version and refuse a defect")
SHARED_PREFIX = K("PUBLICATION_SHARED_PREFIX", "/data/shared/", note="inputs under this read-only tree are pinned by sha256 in the reproduction record")

DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
EPHEMERIS_DIR = K("EPHEMERIS_DIR", DATA_ROOT / "jwst_ephemeris", config.as_path)
AU_IN_METRES = K("AU_IN_METRES", 149597870700.0, float, units="m")
FLIGHT_EPOCH_TDB = K("FLIGHT_EPOCH_TDB", "2026-09-10 00:00:00")
REPLAY_START_TDB = K("REPLAY_START_TDB", "2026-01-01 00:00:00")
REPLAY_STOP_TDB = K("REPLAY_STOP_TDB", "2026-12-31 00:00:00")
REPLAY_STRIDE = K("REPLAY_STRIDE", 1, int, test=K("REPLAY_STRIDE_TEST", 28, int), units="rows")

FETCH_ENABLED = K("FETCH_ENABLED", True, config.as_bool)
HORIZONS_API_URL = K("HORIZONS_API_URL", "https://ssd.jpl.nasa.gov/api/horizons.api")
HORIZONS_TIMEOUT_S = K("HORIZONS_TIMEOUT_S", 120.0, float, units="s", note="HTTP client deadline the transport requires; the API answers in under a second when reachable")
HORIZONS_STEP = K("HORIZONS_STEP", "6 h")
ROMAN_HORIZONS_STEP = K("ROMAN_HORIZONS_STEP", "90 m")
MOON_HORIZONS_STEP = K("MOON_HORIZONS_STEP", "90 m")
ROMAN_MID_STEP = K("ROMAN_MID_STEP", "45 m")
INTERPOLANT_TOL_M = K("INTERPOLANT_TOLERANCE_M", 100.0, float, units="m")
ROMAN_HORIZONS_COMMAND = K("ROMAN_HORIZONS_COMMAND", "-211")
MOON_HORIZONS_COMMAND = K("MOON_HORIZONS_COMMAND", "301")
ROMAN_FETCH_START_TDB = K("ROMAN_FETCH_START_TDB", "2026-08-31 00:00:00")
ROMAN_FETCH_STOP_TDB = K("ROMAN_FETCH_STOP_TDB", "2026-12-31 00:00:00", note="last on-grid Roman epoch inside the replay window; the merged arc ended 2028-10-18 13:01 TDB when probed on 2026-10-26, so REPLAY_STOP_TDB binds")

OBLIQUITY_J2000_DEG = K("OBLIQUITY_J2000_DEG", 23.4392794444, float, units="deg")
TARGET_RA_DEG = K("TARGET_RA_DEG", 270.0, float, units="deg")
TARGET_DEC_DEG = K("TARGET_DEC_DEG", 66.5607206, float, units="deg")
ROLL_DEG = K("ROLL_DEG", 0.0, float, units="deg")
JWST_ELONGATION = (K("JWST_ELONGATION_MIN_DEG", 85.0, float, units="deg"), K("JWST_ELONGATION_MAX_DEG", 135.0, float, units="deg"))
ROMAN_ELONGATION = (K("ROMAN_ELONGATION_MIN_DEG", 54.0, float, units="deg"), K("ROMAN_ELONGATION_MAX_DEG", 126.0, float, units="deg"))
SUN_VECTOR_TOLERANCE = K("SUN_VECTOR_TOLERANCE", 1e-9, float)
ATTITUDE_TOLERANCE_DEG = K("ATTITUDE_TOLERANCE_DEG", 1e-6, float, units="deg")
SAMPLE_EPOCH_COUNT = K("SAMPLE_EPOCH_COUNT", 12, int)
AMPLITUDE_MIN_KM = K("AMPLITUDE_MIN_KM", 250000.0, float, units="km")
AMPLITUDE_MAX_KM = K("AMPLITUDE_MAX_KM", 832000.0, float, units="km")
VERTICAL_MAX_KM = K("VERTICAL_MAX_KM", 520000.0, float, units="km")
RANGE_TOLERANCE = K("RANGE_TOLERANCE", 0.15, float, units="fraction")
GM_SUN = K("GM_SUN_M3_S2", 1.32712440041279419e20, float, units="m^3/s^2")
GM_EARTH = K("GM_EARTH_M3_S2", 3.98600435507e14, float, units="m^3/s^2")
GM_MOON = K("GM_MOON_M3_S2", 4.902800118e12, float, units="m^3/s^2")

SCENE_PACKAGES = {"JWST": K("SCENE_PACKAGE_JWST", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/jwst_inspect_scene_v4.usda", config.as_path), "Roman": K("SCENE_PACKAGE_ROMAN", "/data/shared/assets/digital_twin/roman_inspect_scene/versions/v5/roman_inspect_scene_v5.usda", config.as_path)}
PKG_PATH = config.path_resolver(TEAM_ROOT)
CALIBRATION_JSONS = {"JWST": K("CALIBRATION_JSON_JWST", "data/calibration/mission_frames_jwst_v4.json", PKG_PATH, note="mission_frames_v1 calibration of the JWST v4 root promoted from its green run; absent means the provisional bounding-box alignment"), "Roman": K("CALIBRATION_JSON_ROMAN", "data/calibration/mission_frames_roman_v5.json", PKG_PATH, note="mission_frames_v1 calibration of the Roman v5 root promoted from its green run")}
CAMERA_MOUNTS = {
    "JWST": tuple(float(v) for v in K("CAMERA_CHASE_JWST_M", "40,14,7", config.as_str_list, units="m", note="chase-camera mount in the body frame, sized to the craft's extent")),
    "Roman": tuple(float(v) for v in K("CAMERA_CHASE_ROMAN_M", "28,10,5", config.as_str_list, units="m")),
}
CAMERA_FOCAL_MM = K("CAMERA_FOCAL_MM", 24.0, float, units="mm", note="chase-camera focal length; the boresight camera shares it")
CAMERA_BORESIGHT_CLEARANCE_M = K("CAMERA_BORESIGHT_CLEARANCE_M", 4.0, float, units="m", note="boresight-camera mount clearance beyond the body bound along the pointing axis; the mount was 18 m from the origin before and sat inside the JWST hull, whose bound reaches past 18 m along the boresight")
ENVIRONMENT_LAYERS = {"JWST": K("ENVIRONMENT_LAYER_JWST", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/layers/environment_epoch.usda", config.as_path), "Roman": K("ENVIRONMENT_LAYER_ROMAN", "/data/shared/assets/digital_twin/roman_inspect_scene/versions/v5/layers/environment_epoch.usda", config.as_path)}
SOLAR_CONSTANT_REFERENCE_W_M2 = K("SOLAR_CONSTANT_REFERENCE_W_M2", 1361.0, float, units="W/m^2")
SUN_RADIUS_M = K("SUN_RADIUS_M", 6.957e8, float, units="m")
EARTH_RADIUS_M = K("EARTH_RADIUS_M", 6378137.0, float, units="m")
MOON_RADIUS_M = K("MOON_RADIUS_M", 1737400.0, float, units="m")
PROXY_DISTANCE_M = K("PROXY_DISTANCE_M", 50000.0, float, units="m")
TIMECODES_PER_SECOND = K("TIMECODES_PER_SECOND", 24.0, float)
STARDOME_RA_OFFSET_DEG = K("STARDOME_RA_OFFSET_DEG", 180.0, float, units="deg", note="measured by stardome_alignment_v1: pure pole spin at 0.001 deg tilt, 29 of 30 blobs at 0.0016 deg median; data/calibration/stardome_alignment.json")

FLT_RENDER_WIDTH = K("FLT_RENDER_WIDTH", 1280, int, units="px")
FLT_RENDER_HEIGHT = K("FLT_RENDER_HEIGHT", 720, int, units="px")
FLT_RENDER_SPP = K("FLT_RENDER_SPP", 256, int, test=K("FLT_RENDER_SPP_TEST", 64, int), units="samples")
FLT_REQUIRED_MIB = K("FLT_REQUIRED_MIB", 11602, int, units="MiB")
FLT_REQUIRED_HOST_MIB = K("FLT_REQUIRED_HOST_MIB", 16384, int, units="MiB", note="host memory per capture owner, above the 15,935 MiB peak of step 7086.1; job 7073 lost two of four launches to OUT_OF_MEMORY on a 32 GiB grant")
FLT_KERNEL_HOST_MIB = K("FLT_KERNEL_HOST_MIB", 1024, int, units="MiB", note="host memory for the notebook kernel beside its owners, above the 533 MiB peak of step 7086.batch")
FLT_TIMEOUT_S = K("FLT_TIMEOUT_S", 3600.0, float, units="s")
FLT_CAPTURE_WORKERS = K("FLT_CAPTURE_WORKERS", 4, int, units="workers", note="concurrent capture owners; each view of each craft is an independent launch under the same fixed exposure contract, so one owner per launch renders all four at once")
FLT_EXPOSURE_TIME_S = K("FLT_EXPOSURE_TIME_S", 0.02, float, units="s")
CAMERA_DISTANCE_FACTOR = K("CAMERA_DISTANCE_FACTOR", 2.2, float)
SHADING_RATIO_MIN = K("SHADING_RATIO_MIN", 1.2, float)

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 0, int, note="Clamp for the fixed-exposure evidence captures, matching the calibration gate contract")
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

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 2.1 Run Directory, Cache & Telemetry

# %%
# open the run tree, the cache, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "interface", "renders", "raw"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, usd=RUN.dir("usd"), interface=RUN.dir("interface"), cache=CACHE_ROOT, cache_enabled=CACHE_ENABLED, mlflow=TRACKER.reason, experiment=TRACKER.experiment)

# %% [markdown]
# ## 3. Ephemeris & Flight States
#
# ### 3.1 Load & Merge The JWST States
#
# The raw tree carries five years of JWST vectors on one 6-hour TDB grid, sun-centered and earth-centered, retrieved from Horizons and pinned in `/data/shared/raw/manifest.csv`. Both tables load, prove one shared grid, convert to metres, and merge into one parquet that also derives the earth-from-sun state the rotating-frame view and the L2 marker need. Horizons vector timestamps are TDB; the roughly 69 second offset from UTC moves the sun direction by under a thousandth of a degree and is carried as a documented convention rather than silently mixed.

# %%
# load both JWST Horizons tables, prove one grid, merge to metres, and persist the parquet
TEL.set_phase("ephemeris_states")
stage = report.start("EPHEMERIS", directory=EPHEMERIS_DIR, window=f"{REPLAY_START_TDB}..{REPLAY_STOP_TDB}", stride=REPLAY_STRIDE)
sun_csv = sorted(EPHEMERIS_DIR.glob("*sun*.csv"))
earth_csv = sorted(EPHEMERIS_DIR.glob("*earth*.csv"))
if not sun_csv or not earth_csv:
    raise FileNotFoundError(f"expected sun-centered and earth-centered CSVs under {EPHEMERIS_DIR}")
JWST_SUN_RAW = flightstate.load_horizons_csv(sun_csv[0])
JWST_EARTH_RAW = flightstate.load_horizons_csv(earth_csv[0])
JWST_STATES = flightstate.merge_states(JWST_SUN_RAW, JWST_EARTH_RAW, AU_IN_METRES)
ROW_IDENTITY = {"sun_rows": len(JWST_SUN_RAW), "earth_rows": len(JWST_EARTH_RAW), "merged_rows": len(JWST_STATES), "grids_identical": bool(np.array_equal(JWST_SUN_RAW["datetime_jd"].to_numpy(), JWST_EARTH_RAW["datetime_jd"].to_numpy()))}
STATES_PARQUET = RUN.dir("raw") / "ephemeris_states.parquet"
JWST_STATES.to_parquet(STATES_PARQUET, index=False)
RUN.register(STATES_PARQUET, role="data")
display(pd.DataFrame([ROW_IDENTITY]))
stage.done("MEASURED", **ROW_IDENTITY, parquet=STATES_PARQUET.name, first=str(JWST_STATES["datetime_tdb"].min()), last=str(JWST_STATES["datetime_tdb"].max()))

# %% [markdown]
# ### 3.2 Fetch Roman & Moon States
#
# Roman flies: Horizons resolves the Nancy Grace Roman Space Telescope as spacecraft -211 with GSFC FDF's merged post-launch solution, reconstructed to its last tracking and predicted after. Fetch its object record, its sun-centered and earth-centered vectors on its replay grid, its sun-centered vectors on the grid midway between those knots, and the geocentric Moon on a grid that holds both crafts' epochs, into the attempt raw cache, each with URL, retrieved-at, sha256, and row count in the manifest. An unreachable service blocks these products with the transport error; nothing substitutes an invented trajectory.

# %%
# fetch Roman and Moon vector tables from Horizons into the attempt raw cache, connectivity gated
stage = report.start("HORIZONS FETCH", enabled=FETCH_ENABLED, api=HORIZONS_API_URL, roman=ROMAN_HORIZONS_COMMAND, moon=MOON_HORIZONS_COMMAND, roman_step=ROMAN_HORIZONS_STEP, mid_step=ROMAN_MID_STEP, moon_step=MOON_HORIZONS_STEP)
RAW_DIR = RUN.dir("raw")
RAW_MANIFEST = RAW_DIR / "manifest.csv"
ROMAN_STATES, ROMAN_MIDS, ROMAN_SOLUTION, MOON_EARTH, FETCH_BLOCKER = None, None, {}, None, ""
if FETCH_ENABLED:
    try:
        roman_sun = flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command=ROMAN_HORIZONS_COMMAND, center="500@10", start_tdb=ROMAN_FETCH_START_TDB, stop_tdb=ROMAN_FETCH_STOP_TDB, step=ROMAN_HORIZONS_STEP, dataset="roman_vectors_sun", out_csv=RAW_DIR / "roman_horizons_vectors_sun.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
        roman_earth = flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command=ROMAN_HORIZONS_COMMAND, center="500@399", start_tdb=ROMAN_FETCH_START_TDB, stop_tdb=ROMAN_FETCH_STOP_TDB, step=ROMAN_HORIZONS_STEP, dataset="roman_vectors_earth", out_csv=RAW_DIR / "roman_horizons_vectors_earth.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
        moon_earth_raw = flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command=MOON_HORIZONS_COMMAND, center="500@399", start_tdb=REPLAY_START_TDB, stop_tdb=REPLAY_STOP_TDB, step=MOON_HORIZONS_STEP, dataset="moon_vectors_earth", out_csv=RAW_DIR / "moon_horizons_vectors_earth.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
        ROMAN_STATES = flightstate.merge_states(roman_sun, roman_earth, AU_IN_METRES)
        roman_mid = flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command=ROMAN_HORIZONS_COMMAND, center="500@10", start_tdb=ROMAN_FETCH_START_TDB, stop_tdb=ROMAN_FETCH_STOP_TDB, step=ROMAN_MID_STEP, dataset="roman_vectors_sun_mid", out_csv=RAW_DIR / "roman_horizons_vectors_sun_mid.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
        ROMAN_MIDS = framereference.single_states(roman_mid, AU_IN_METRES, "sc_sun")
        ROMAN_SOLUTION = flightstate.fetch_horizons_object(api_url=HORIZONS_API_URL, command=ROMAN_HORIZONS_COMMAND, dataset="roman_object", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
        MOON_EARTH = moon_earth_raw
        stage.done("MEASURED", roman_rows=len(ROMAN_STATES), roman_mid_rows=len(ROMAN_MIDS), moon_rows=len(MOON_EARTH), solution=ROMAN_SOLUTION.get("revised"), last_tracking=ROMAN_SOLUTION.get("last_tracking"), manifest=RAW_MANIFEST.name)
    except (requests.RequestException, RuntimeError) as exc:
        FETCH_BLOCKER = f"{type(exc).__name__}: {exc}"
        stage.done("BLOCKED", blocker=FETCH_BLOCKER[:160])
else:
    FETCH_BLOCKER = "fetch disabled by DT_FETCH_ENABLED"
    stage.done("SKIPPED", reason=FETCH_BLOCKER)

# %% [markdown]
# #### 3.2.1 Roman Impulsive Events
#
# The replay grid's Hermite interpolant is tested at the fetched epochs midway between its knots. Where a mid epoch misses the replay tolerance, a burn sits inside the step: those windows are the impulsive events the grid is broken at, listed with their peak error, and the replay tolerance is claimed only clear of them, as frame_reference_v1 defined it.

# %%
# find the windows where Roman's replay grid cannot hold the replay tolerance
ROMAN_EVENTS = pd.DataFrame(columns=["window_start_tdb", "window_end_tdb", "peak_error_m"])
ROMAN_CLEAR = {"mids": 0, "clear_mids": 0, "clear_max_m": float("nan"), "all_max_m": float("nan")}
if ROMAN_STATES is not None and ROMAN_MIDS is not None:
    stage = report.start("ROMAN EVENTS", grid=ROMAN_HORIZONS_STEP, mids=ROMAN_MID_STEP, tolerance_m=INTERPOLANT_TOL_M)
    mid_jd, mid_err = framereference.mid_errors(ROMAN_STATES, ROMAN_MIDS, "sc_sun")
    step_days = float(np.median(np.diff(ROMAN_STATES["jd_tdb"].to_numpy())))
    windows = framereference.event_windows(mid_jd, mid_err, step_days, INTERPOLANT_TOL_M)
    clear = framereference.clear_of(mid_jd, step_days, windows)
    # a Julian date on the TDB scale labelled as a TDB calendar epoch, counted from the Julian date of 1970-01-01
    tdb_label = lambda jd: pd.to_datetime(jd - 2440587.5, unit="D").strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
    ROMAN_EVENTS = pd.DataFrame([{"window_start_tdb": tdb_label(lo), "window_end_tdb": tdb_label(hi), "window_start_jd": lo, "window_end_jd": hi, "peak_error_m": peak} for lo, hi, peak in windows],
                                columns=["window_start_tdb", "window_end_tdb", "window_start_jd", "window_end_jd", "peak_error_m"])
    ROMAN_CLEAR = {"mids": int(len(mid_jd)), "clear_mids": int(clear.sum()), "clear_max_m": float(mid_err[clear].max()) if clear.any() else float("nan"), "all_max_m": float(mid_err.max()), "step_days": step_days}
    RUN.write_text(RUN.dir("interface") / "roman_impulsive_events.csv", ROMAN_EVENTS.to_csv(index=False), role="table")
    stage.done("MEASURED", events=len(ROMAN_EVENTS), mids=ROMAN_CLEAR["mids"], clear_mids=ROMAN_CLEAR["clear_mids"], clear_max_m=round(ROMAN_CLEAR["clear_max_m"], 3), all_max_m=round(ROMAN_CLEAR["all_max_m"], 1), peaks_m=[round(float(p), 1) for p in ROMAN_EVENTS["peak_error_m"]])
    display(ROMAN_EVENTS)
else:
    print(f"[ROMAN EVENTS] skipped: Roman states absent ({FETCH_BLOCKER or 'no fetch'})")

# %% [markdown]
# ### 3.3 Replay Windows & Independent Sun-Vector Check
#
# Cut each craft's replay window from its grid, then check the merged states against an independent recomputation: at seeded sample epochs, the sun direction from the parquet must match the negated unit position built straight from the raw CSV rows, axis by axis.

# %%
# select the replay windows and verify the parquet sun vectors against the raw rows
stage = report.start("SUN VECTOR CHECK", samples=SAMPLE_EPOCH_COUNT, tolerance=SUN_VECTOR_TOLERANCE)
def replay_window(states: pd.DataFrame, start: str, stop: str, stride: int) -> pd.DataFrame:
    """Cut one inclusive TDB window from a merged state table and apply the stride."""
    mask = (states["datetime_tdb"] >= pd.Timestamp(start)) & (states["datetime_tdb"] <= pd.Timestamp(stop))
    window = states.loc[mask].iloc[::stride].reset_index(drop=True)
    if window.empty:
        raise ValueError(f"replay window {start}..{stop} selects no states")
    return window

JWST_WINDOW = replay_window(JWST_STATES, REPLAY_START_TDB, REPLAY_STOP_TDB, REPLAY_STRIDE)
ROMAN_WINDOW = replay_window(ROMAN_STATES, ROMAN_FETCH_START_TDB, ROMAN_FETCH_STOP_TDB, REPLAY_STRIDE) if ROMAN_STATES is not None else None
WINDOWS = {"JWST": JWST_WINDOW} | ({"Roman": ROMAN_WINDOW} if ROMAN_WINDOW is not None else {})

rng = np.random.default_rng(run.PROJECT_SEED)
picks = rng.choice(len(JWST_WINDOW), size=min(SAMPLE_EPOCH_COUNT, len(JWST_WINDOW)), replace=False)
raw_positions = JWST_SUN_RAW.set_index("datetime_jd")
deltas = []
for index in sorted(picks):
    row = JWST_WINDOW.iloc[index]
    raw = raw_positions.loc[row["jd_tdb"]]
    independent = -flightstate.unit(np.array([raw["x"], raw["y"], raw["z"]]) * AU_IN_METRES)
    merged_dir = -flightstate.unit(flightstate.positions(JWST_WINDOW.iloc[[index]], "sc_sun")[0])
    deltas.append({"jd_tdb": float(row["jd_tdb"]), "epoch_tdb": str(row["datetime_tdb"]), "max_axis_delta": float(np.max(np.abs(independent - merged_dir)))})
    stage.step(epoch=deltas[-1]["epoch_tdb"], max_axis_delta=deltas[-1]["max_axis_delta"])
SUN_CHECK = pd.DataFrame(deltas)
SUN_CHECK_MAX = float(SUN_CHECK["max_axis_delta"].max())
display(SUN_CHECK)
print(f"sun-vector agreement over {len(SUN_CHECK)} seeded epochs: max per-axis delta {SUN_CHECK_MAX:.3e} against tolerance {SUN_VECTOR_TOLERANCE:.1e}")
stage.done("MEASURED", samples=len(SUN_CHECK), max_axis_delta=SUN_CHECK_MAX, jwst_window_rows=len(JWST_WINDOW), roman_window_rows=len(ROMAN_WINDOW) if ROMAN_WINDOW is not None else 0)

# %% [markdown]
# ### 3.4 Trajectories Plotted
#
# The heliocentric view shows both observatories accompanying Earth; the rotating sun-earth view shows the JWST halo loop around the instantaneous L2 marker with equal axis scale per projection, which is where the documented amplitude ranges become measurable checks.

# %%
# plot the heliocentric tracks and the rotating-frame loop, then score the loop against the documented ranges
stage = report.start("TRAJECTORY FIGURE", jwst_rows=len(JWST_WINDOW), roman_rows=len(ROMAN_WINDOW) if ROMAN_WINDOW is not None else 0)
MU_RATIO = (GM_EARTH + GM_MOON) / GM_SUN
jwst_track_km = flightstate.l2_marker_track(flightstate.positions(JWST_WINDOW, "sc_sun"), flightstate.positions(JWST_WINDOW, "earth_sun"), flightstate.velocities(JWST_WINDOW, "earth_sun"), MU_RATIO) / 1000.0
L2_RANGE_KM = np.linalg.norm(jwst_track_km, axis=1)
TRACK_MEASURED = {"range_min_km": float(L2_RANGE_KM.min()), "range_max_km": float(L2_RANGE_KM.max()), "vertical_max_km": float(np.abs(jwst_track_km[:, 2]).max())}

fig = plt.figure(figsize=(15, 8.5))
ax3d = fig.add_subplot(2, 3, 1, projection="3d")
for name, window in WINDOWS.items():
    au_track = flightstate.positions(window, "sc_sun") / AU_IN_METRES
    ax3d.plot(au_track[:, 0], au_track[:, 1], au_track[:, 2], linewidth=0.8, label=name)
earth_au = flightstate.positions(JWST_WINDOW, "earth_sun") / AU_IN_METRES
ax3d.plot(earth_au[:, 0], earth_au[:, 1], earth_au[:, 2], linewidth=0.5, label="Earth")
ax3d.scatter([0], [0], [0], s=50, color="#e5c07b", label="Sun")
ax3d.set_xlabel("x (AU)")
ax3d.set_ylabel("y (AU)")
ax3d.set_zlabel("z (AU)")
ax3d.set_title("Sun-centered J2000 ecliptic tracks")
ax3d.legend(fontsize=7)

for panel, (a, b, labels) in enumerate(((0, 1, ("x", "y")), (0, 2, ("x", "z")), (1, 2, ("y", "z"))), start=2):
    ax = fig.add_subplot(2, 3, panel)
    ax.plot(jwst_track_km[:, a] / 1000.0, jwst_track_km[:, b] / 1000.0, linewidth=0.8)
    ax.scatter([0], [0], s=40, marker="+", color=figures.ACCENT, label="L2 marker")
    ax.set_xlabel(f"{labels[0]} (thousand km)")
    ax.set_ylabel(f"{labels[1]} (thousand km)")
    ax.set_aspect("equal")
    ax.set_title(f"Rotating frame {labels[0]}{labels[1]} projection")
    ax.legend(fontsize=7)

ax = fig.add_subplot(2, 3, 5)
ax.plot(JWST_WINDOW["datetime_tdb"], L2_RANGE_KM / 1000.0, linewidth=0.9)
for bound, label in ((AMPLITUDE_MIN_KM, "documented min"), (AMPLITUDE_MAX_KM, "documented max")):
    ax.axhline(bound / 1000.0, linestyle="--", linewidth=0.8, color=figures.ACCENT, label=label)
ax.set_xlabel("date (TDB)")
ax.set_ylabel("distance from L2 marker (thousand km)")
ax.set_title("JWST distance from the instantaneous L2 marker")
ax.tick_params(axis="x", rotation=30)
ax.legend(fontsize=7)

ax = fig.add_subplot(2, 3, 6)
sun_distance_au = np.linalg.norm(flightstate.positions(JWST_WINDOW, "sc_sun"), axis=1) / AU_IN_METRES
ax.plot(JWST_WINDOW["datetime_tdb"], SOLAR_CONSTANT_REFERENCE_W_M2 / sun_distance_au**2, linewidth=0.9, label="JWST")
if ROMAN_WINDOW is not None:
    roman_distance_au = np.linalg.norm(flightstate.positions(ROMAN_WINDOW, "sc_sun"), axis=1) / AU_IN_METRES
    ax.plot(ROMAN_WINDOW["datetime_tdb"], SOLAR_CONSTANT_REFERENCE_W_M2 / roman_distance_au**2, linewidth=0.9, label="Roman")
ax.set_xlabel("date (TDB)")
ax.set_ylabel("irradiance (W/m^2)")
ax.set_title("Inverse-square irradiance at each craft")
ax.tick_params(axis="x", rotation=30)
ax.legend(fontsize=7)

fig.suptitle(f"Flight trajectories over {len(JWST_WINDOW):,} JWST states, L2 range {TRACK_MEASURED['range_min_km']:,.0f} to {TRACK_MEASURED['range_max_km']:,.0f} km")
figures.publish(
    fig,
    RUN.dir("figures") / "flight_trajectories.png",
    subject="heliocentric tracks of both observatories, the JWST rotating-frame loop about the L2 marker with equal-scale projections, its distance history against the documented range, and the inverse-square irradiance",
    sidecar={"run_id": RUN.run_id, "jwst_rows": len(JWST_WINDOW), "roman_rows": len(ROMAN_WINDOW) if ROMAN_WINDOW is not None else 0, "mu_ratio": MU_RATIO, **TRACK_MEASURED, "documented": {"range_min_km": AMPLITUDE_MIN_KM, "range_max_km": AMPLITUDE_MAX_KM, "vertical_max_km": VERTICAL_MAX_KM}, "range_tolerance": RANGE_TOLERANCE},
    dpi=FIGURE_DPI,
)
RANGE_OK = (TRACK_MEASURED["range_min_km"] >= AMPLITUDE_MIN_KM * (1 - RANGE_TOLERANCE)) and (TRACK_MEASURED["range_max_km"] <= AMPLITUDE_MAX_KM * (1 + RANGE_TOLERANCE)) and (TRACK_MEASURED["vertical_max_km"] <= VERTICAL_MAX_KM * (1 + RANGE_TOLERANCE))
stage.done("MEASURED", **TRACK_MEASURED, range_ok=RANGE_OK)

# %% [markdown]
# ### 3.5 Epoch Geometry
#
# The displayed epoch's scalar geometry: distances, light times, angular diameters, and the separation between the two observatories, each traceable to the parquet and the fetched tables.

# %%
# derive the epoch indices and the scalar geometry both flight stages will carry
stage = report.start("EPOCH GEOMETRY", epoch=FLIGHT_EPOCH_TDB)
def epoch_index_of(window: pd.DataFrame) -> int:
    """Index of the grid state nearest the configured epoch."""
    return int((window["datetime_tdb"] - pd.Timestamp(FLIGHT_EPOCH_TDB)).abs().argmin())

EPOCH_INDEX = {name: epoch_index_of(window) for name, window in WINDOWS.items()}
rows = []
for name, window in WINDOWS.items():
    at = window.iloc[EPOCH_INDEX[name]]
    sun_distance = float(np.linalg.norm(flightstate.positions(window, "sc_sun")[EPOCH_INDEX[name]]))
    earth_distance = float(np.linalg.norm(flightstate.positions(window, "sc_earth")[EPOCH_INDEX[name]]))
    rows.append({
        "craft": name,
        "epoch_tdb": str(at["datetime_tdb"]),
        "sun_distance_au": sun_distance / AU_IN_METRES,
        "earth_distance_km": earth_distance / 1000.0,
        "sun_angular_diameter_deg": float(np.degrees(2 * np.arcsin(SUN_RADIUS_M / sun_distance))),
        "earth_angular_diameter_deg": float(np.degrees(2 * np.arcsin(EARTH_RADIUS_M / earth_distance))),
        "irradiance_w_m2": SOLAR_CONSTANT_REFERENCE_W_M2 / (sun_distance / AU_IN_METRES) ** 2,
    })
    stage.step(craft=name, epoch_tdb=rows[-1]["epoch_tdb"], sun_distance_au=rows[-1]["sun_distance_au"], earth_distance_km=rows[-1]["earth_distance_km"])
EPOCH_TABLE = pd.DataFrame(rows)
# Sun-centered positions at different dates differ by millions of kilometres of shared heliocentric motion,
# so the separation is only meaningful at one shared grid epoch.
SEPARATION_KM = float("nan")
if ROMAN_WINDOW is not None:
    shared_jd = float(JWST_WINDOW["jd_tdb"].iloc[EPOCH_INDEX["JWST"]])
    # A relative tolerance on a Julian date of two million days admits weeks; the grid match must be absolute.
    roman_match = ROMAN_WINDOW.index[np.isclose(ROMAN_WINDOW["jd_tdb"].to_numpy(), shared_jd, rtol=0.0, atol=1e-6)]
    if len(roman_match):
        jwst_at = flightstate.positions(JWST_WINDOW, "sc_sun")[EPOCH_INDEX["JWST"]]
        roman_at = flightstate.positions(ROMAN_WINDOW, "sc_sun")[int(roman_match[0])]
        SEPARATION_KM = float(np.linalg.norm(jwst_at - roman_at) / 1000.0)
        print(f"observatory separation at shared epoch jd {shared_jd}: {SEPARATION_KM:,.0f} km; the two close views keep separate floating origins rather than sharing one metre-precision region")
    else:
        print(f"observatory separation unmeasured: the strided Roman window carries no state at shared epoch jd {shared_jd}")
display(EPOCH_TABLE)
stage.done("MEASURED", craft=len(EPOCH_TABLE), separation_km=SEPARATION_KM)

# %% [markdown]
# ## 4. Attitude & Pointing
#
# ### 4.1 Constrained Attitude Series
#
# The adapter body frame points +Z at the configured target and keeps +X in the sun-target plane on the sunward side, with a roll about the boresight. The default target is the north ecliptic pole, so solar elongation stays near 90 degrees for both craft all year. The catalog right ascension and declination convert explicitly from the equatorial to the ecliptic frame through the documented obliquity. The elongation windows are the missions' documented science constraints; Roman is in transfer and commissioning at these epochs, so its window scores the constructed attitude against the operational constraint rather than reconstructing its actual commissioning attitude, and the stage sidecar records exactly that.

# %%
# build the per-craft attitude series and score elongation against the mission windows
TEL.set_phase("attitude_and_pointing")
stage = report.start("ATTITUDE", target_ra_deg=TARGET_RA_DEG, target_dec_deg=TARGET_DEC_DEG, roll_deg=ROLL_DEG)
TARGET_ECL = flightstate.equatorial_to_ecliptic_matrix(OBLIQUITY_J2000_DEG) @ flightstate.radec_unit(TARGET_RA_DEG, TARGET_DEC_DEG)
ATTITUDES, ELONGATIONS, WINDOW_BOUNDS = {}, {}, {"JWST": JWST_ELONGATION, "Roman": ROMAN_ELONGATION}
for name, window in WINDOWS.items():
    sun_dirs = -flightstate.positions(window, "sc_sun") / np.linalg.norm(flightstate.positions(window, "sc_sun"), axis=1)[:, None]
    quats, elongations = flightstate.attitude_series(sun_dirs, TARGET_ECL, np.radians(ROLL_DEG))
    ATTITUDES[name], ELONGATIONS[name] = quats, elongations
    low, high = WINDOW_BOUNDS[name]
    inside = float(np.mean((elongations >= low) & (elongations <= high)))
    stage.step(craft=name, samples=len(quats), elongation_min=float(elongations.min()), elongation_max=float(elongations.max()), inside_window_fraction=inside)
ELONGATION_OK = all(bool(np.all((ELONGATIONS[name] >= WINDOW_BOUNDS[name][0]) & (ELONGATIONS[name] <= WINDOW_BOUNDS[name][1]))) for name in WINDOWS)
stage.done("MEASURED", crafts=len(ATTITUDES), all_inside_windows=ELONGATION_OK)

# %% [markdown]
# ### 4.2 Elongation Evidence

# %%
# plot the solar elongation of the constructed attitude against each mission window
stage = report.start("ELONGATION FIGURE", crafts=len(ELONGATIONS))
fig, axes = plt.subplots(1, max(2, len(ELONGATIONS)), figsize=(13, 4.2))
for ax, (name, elongations) in zip(np.atleast_1d(axes), ELONGATIONS.items(), strict=False):
    window = WINDOWS[name]
    low, high = WINDOW_BOUNDS[name]
    ax.plot(window["datetime_tdb"], elongations, linewidth=0.9)
    ax.axhspan(low, high, alpha=0.15, color=figures.ACCENT, label=f"window {low:.0f} to {high:.0f} deg")
    ax.axvline(window["datetime_tdb"].iloc[EPOCH_INDEX[name]], linestyle="--", linewidth=0.8, color=figures.ACCENT)
    ax.set_xlabel("date (TDB)")
    ax.set_ylabel("solar elongation (deg)")
    ax.set_title(f"{name} elongation of the constructed attitude")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=7)
fig.suptitle(f"Solar elongation for target RA {TARGET_RA_DEG:.1f} deg, Dec {TARGET_DEC_DEG:.3f} deg")
figures.publish(
    fig,
    RUN.dir("figures") / "elongation_windows.png",
    subject="solar elongation of the constructed attitude across each craft's replay window against its documented science constraint band",
    sidecar={"run_id": RUN.run_id, "target_ra_deg": TARGET_RA_DEG, "target_dec_deg": TARGET_DEC_DEG, "roll_deg": ROLL_DEG, "windows": {name: {"min_deg": float(ELONGATIONS[name].min()), "max_deg": float(ELONGATIONS[name].max()), "bounds": list(WINDOW_BOUNDS[name])} for name in ELONGATIONS}},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", all_inside_windows=ELONGATION_OK)

# %% [markdown]
# ## 5. Flight Stages
#
# ### 5.1 Author Replay & Epoch Stages
#
# Each flight stage sublayers its craft's published calibrated environment layer, references the published rebuilt scene as the geometry asset with the package's own environment and physics scene deactivated, and authors the epoch defaults plus the full time-sampled replay: sun orientation, angular diameter, and inverse-square intensity; the inertial star dome tilt; angularly exact Earth and Moon proxies; and the constrained state attitude. The zero-gravity physics scene declares the free-fall convention. When the promoted `mission_frames_v1` calibration exists, the geometry alignment rotates asset axes into the measured body frame and centres on the measured centre of mass, so the shield's sun side genuinely faces the sunward body axis; without it the provisional bounding-box centring is authored and labeled.
#
# Each craft gets two artifacts: the replay stage whose time codes span the window, and an epoch companion stage carrying exactly one sample. Value resolution puts time samples above defaults at any numeric time code, and the capture path renders at numeric time, so a render of the replay stage would show the window start rather than the configured epoch; the companion stage makes time code zero the epoch by construction.

# %%
# read each environment layer's photometric sun and author replay plus epoch stages per craft
TEL.set_phase("flight_stages")
stage = report.start("FLIGHT STAGES", crafts=len(WINDOWS), proxy_distance_m=PROXY_DISTANCE_M, timecodes_per_second=TIMECODES_PER_SECOND)
STAGE_RESULTS, STAGE_PATHS, EPOCH_STAGE_PATHS, SIDECARS, CALIBRATIONS = {}, {}, {}, {}, {}
for name, window in WINDOWS.items():
    # The mission-frame calibration rotates asset axes into the body frame and centres on the measured mass; its
    # own run proved the shield shades the cold side across the science window, which FLT-08 scores below.
    if CALIBRATION_JSONS[name].exists():
        CALIBRATIONS[name] = json.loads(CALIBRATION_JSONS[name].read_text(encoding="utf-8"))
        print(f"[CALIBRATION] craft={name} source={CALIBRATION_JSONS[name]} shading={CALIBRATIONS[name]['shading_verdict']} produced_by={CALIBRATIONS[name]['produced_by']['run_id']}", flush=True)
    else:
        print(f"[CALIBRATION] craft={name} absent at {CALIBRATION_JSONS[name]}; authoring the provisional bounding-box alignment", flush=True)
    environment_readback = Usd.Stage.Open(str(ENVIRONMENT_LAYERS[name]))
    sun_source = UsdLux.DistantLight(environment_readback.GetPrimAtPath("/World/Environment/Sun"))
    base_intensity = float(sun_source.GetIntensityAttr().Get())
    if not bool(sun_source.GetNormalizeAttr().Get()):
        raise RuntimeError(f"the published sun in {ENVIRONMENT_LAYERS[name]} is not normalized, so its intensity is not the photometric illuminance this stage scales")
    sun_positions = flightstate.positions(window, "sc_sun")
    sun_distances = np.linalg.norm(sun_positions, axis=1)
    sun_dirs = -sun_positions / sun_distances[:, None]
    earth_positions = flightstate.positions(window, "sc_earth")
    earth_distances = np.linalg.norm(earth_positions, axis=1)
    earth_dirs = -earth_positions / earth_distances[:, None]
    moon_dirs, moon_distances = None, None
    if MOON_EARTH is not None:
        moon_by_jd = MOON_EARTH.set_index("datetime_jd")
        shared = window["jd_tdb"].round(9).isin(moon_by_jd.index.to_series().round(9))
        if bool(shared.all()):
            moon_geo = moon_by_jd.loc[window["jd_tdb"].to_numpy()][["x", "y", "z"]].to_numpy() * AU_IN_METRES
            moon_relative = moon_geo - (-earth_positions)
            moon_distances = np.linalg.norm(moon_relative, axis=1)
            moon_dirs = moon_relative / moon_distances[:, None]
        else:
            print(f"[FLIGHT STAGES] moon proxy skipped for {name}: {int((~shared).sum())} window states missing from the fetched moon grid", flush=True)
    shared = {
        "name": name,
        "scene_package": SCENE_PACKAGES[name],
        "scene_default_prim": "/World",
        "environment_layer": ENVIRONMENT_LAYERS[name],
        "sun_base_intensity_lux": base_intensity,
        "solar_constant_w_m2": SOLAR_CONSTANT_REFERENCE_W_M2,
        "au_m": AU_IN_METRES,
        "sun_radius_m": SUN_RADIUS_M,
        "earth_radius_m": EARTH_RADIUS_M,
        "moon_radius_m": MOON_RADIUS_M,
        "proxy_distance_m": PROXY_DISTANCE_M,
        "obliquity_deg": OBLIQUITY_J2000_DEG,
        "stardome_ra_offset_deg": STARDOME_RA_OFFSET_DEG,
        "timecodes_per_second": TIMECODES_PER_SECOND,
        "up_axis": CONTRACT_UP_AXIS,
        "meters_per_unit": CONTRACT_METERS_PER_UNIT,
        "calibration": CALIBRATIONS.get(name),
        "cameras": [
            {"name": "ChaseCam", "position_m": CAMERA_MOUNTS[name], "look_at_m": (0.0, 0.0, 0.0), "focal_mm": CAMERA_FOCAL_MM},
            {"name": "BoresightCam", "along_axis": (0.0, 0.0, 1.0), "clearance_m": CAMERA_BORESIGHT_CLEARANCE_M, "look_at_m": (0.0, 0.0, 1.0e6), "focal_mm": CAMERA_FOCAL_MM},
        ],
    }
    result = flightstate.author_flight_stage(
        RUN.dir("usd") / f"flight_stage_{name.lower()}.usda",
        jd_tdb=window["jd_tdb"].to_numpy(),
        datetime_tdb=[str(value) for value in window["datetime_tdb"]],
        epoch_index=EPOCH_INDEX[name],
        sun_dirs=sun_dirs,
        sun_distances_m=sun_distances,
        state_quats_wxyz=ATTITUDES[name],
        earth_dirs=earth_dirs,
        earth_distances_m=earth_distances,
        moon_dirs=moon_dirs,
        moon_distances_m=moon_distances,
        **shared,
    )
    STAGE_RESULTS[name] = result
    STAGE_PATHS[name] = Path(result["path"])
    RUN.register(STAGE_PATHS[name], role="usd")
    # The epoch companion stage carries exactly one sample so numeric time code zero is the displayed epoch.
    at = EPOCH_INDEX[name]
    epoch_result = flightstate.author_flight_stage(
        RUN.dir("usd") / f"flight_stage_{name.lower()}_epoch.usda",
        jd_tdb=window["jd_tdb"].to_numpy()[at:at + 1],
        datetime_tdb=[str(window["datetime_tdb"].iloc[at])],
        epoch_index=0,
        sun_dirs=sun_dirs[at:at + 1],
        sun_distances_m=sun_distances[at:at + 1],
        state_quats_wxyz=ATTITUDES[name][at:at + 1],
        earth_dirs=earth_dirs[at:at + 1],
        earth_distances_m=earth_distances[at:at + 1],
        moon_dirs=moon_dirs[at:at + 1] if moon_dirs is not None else None,
        moon_distances_m=moon_distances[at:at + 1] if moon_distances is not None else None,
        **shared,
    )
    EPOCH_STAGE_PATHS[name] = Path(epoch_result["path"])
    RUN.register(EPOCH_STAGE_PATHS[name], role="usd")
    sidecar = {
        "craft": name,
        "epoch_tdb": result["epoch_tdb"],
        "samples": result["samples"],
        "frame": "sun-centered J2000 ecliptic, local axes parallel, origin following the spacecraft",
        "trajectory_source": str(EPHEMERIS_DIR) if name == "JWST" else f"{HORIZONS_API_URL} (COMMAND={ROMAN_HORIZONS_COMMAND}, RST_merged)",
        "trajectory_kind": "horizons merged reconstructed and predicted vectors",
        **({"replay_step": ROMAN_HORIZONS_STEP, "solution": ROMAN_SOLUTION, "replay_tolerance_m": INTERPOLANT_TOL_M, "impulsive_events": ROMAN_EVENTS.to_dict(orient="records"), "clear_of_events": ROMAN_CLEAR} if name == "Roman" else {}),
        "attitude": {"kind": "constructed target-constrained adapter frame, not recovered mission telemetry", "target_ra_deg": TARGET_RA_DEG, "target_dec_deg": TARGET_DEC_DEG, "roll_deg": ROLL_DEG, "elongation_window_deg": list(WINDOW_BOUNDS[name])},
        "scene_package": str(SCENE_PACKAGES[name]),
        "environment_layer": str(ENVIRONMENT_LAYERS[name]),
        "sun_base_intensity_lux": base_intensity,
        "alignment": {"method": result["alignment_method"], "center_m": result["alignment_center_m"], "size_m": result["bbox_size_m"], "calibration": CALIBRATIONS[name]["produced_by"] if name in CALIBRATIONS else "provisional bounding-box centring"},
        "deactivated_under_asset": result["deactivated_under_asset"],
        "cameras": {"paths": result["cameras"], "intrinsic_units": result["camera_intrinsic_units"], "focal_mm": CAMERA_FOCAL_MM, "boresight_clearance_m": CAMERA_BORESIGHT_CLEARANCE_M},
        "body_bound_m": result["body_bound_m"],
        "moon_proxy": moon_dirs is not None,
        "timecodes_per_second": TIMECODES_PER_SECOND,
        "replay_stage": str(STAGE_PATHS[name].name),
        "epoch_stage": str(EPOCH_STAGE_PATHS[name].name),
        "epoch_stage_rationale": "time samples outrank defaults at numeric time codes and the capture path renders numeric time, so the single-sample companion makes time code zero the epoch",
    }
    SIDECARS[name] = RUN.write_json(RUN.dir("usd") / f"flight_state_{name.lower()}.json", sidecar, role="interface")
    stage.step(craft=name, samples=result["samples"], layer=Path(result["path"]).name, deactivated=",".join(result["deactivated_under_asset"]), sun_intensity_epoch_lux=result["sun_intensity_epoch_lux"], moon_proxy=moon_dirs is not None)
display(pd.DataFrame([{**{"craft": name}, **{k: v for k, v in result.items() if k not in ("dome_quat_wxyz",)}} for name, result in STAGE_RESULTS.items()]))
stage.done("AUTHORED", stages=len(STAGE_RESULTS))

# %% [markdown]
# ### 5.2 Composition Audit
#
# Open each stage as a consumer would and measure what composes: exactly one active sun, one active dome, one active physics scene, the boresight recomputed from the authored quaternion against the requested target, the sun light's world direction against the epoch state, and the dome's celestial-pole mapping with zero time samples. The replay stage and the epoch companion both go through the same audit.

# %%
# audit every composed flight stage and score the composition checks
stage = report.start("COMPOSITION AUDIT", stages=len(STAGE_PATHS) + len(EPOCH_STAGE_PATHS))
AUDITS, audit_rows = {}, []
eps = np.radians(OBLIQUITY_J2000_DEG)
NCP_ECLIPTIC = np.array([0.0, np.sin(eps), np.cos(eps)])
for name, kind, path in [(craft, "replay", STAGE_PATHS[craft]) for craft in STAGE_PATHS] + [(craft, "epoch", EPOCH_STAGE_PATHS[craft]) for craft in EPOCH_STAGE_PATHS]:
    audit = flightstate.audit_flight_stage(path, name)
    window = WINDOWS[name]
    sun_dir_epoch = -flightstate.unit(flightstate.positions(window, "sc_sun")[EPOCH_INDEX[name]])
    boresight_angle = float(np.degrees(np.arccos(np.clip(np.dot(flightstate.unit(np.array(audit["boresight_world"])), TARGET_ECL), -1, 1))))
    sun_angle = float(np.degrees(np.arccos(np.clip(np.dot(flightstate.unit(np.array(audit["sun_direction_world"])), sun_dir_epoch), -1, 1))))
    dome_pole = flightstate.matrix_from_quat_wxyz(np.array(audit["dome_quat_wxyz"])) @ np.array([0.0, 0.0, 1.0])
    dome_pole_delta = float(np.max(np.abs(dome_pole - NCP_ECLIPTIC)))
    AUDITS[f"{name}_{kind}"] = {**audit, "boresight_target_angle_deg": boresight_angle, "sun_direction_angle_deg": sun_angle, "dome_pole_delta": dome_pole_delta}
    audit_rows.append({
        "stage": f"{name} {kind}",
        "distant_lights": len(audit["active_distant_lights"]),
        "dome_lights": len(audit["active_dome_lights"]),
        "physics_scenes": len(audit["active_physics_scenes"]),
        "state_time_samples": audit["state_orient_time_samples"],
        "dome_time_samples": audit["dome_orient_time_samples"],
        "boresight_target_angle_deg": boresight_angle,
        "sun_direction_angle_deg": sun_angle,
        "dome_pole_delta": dome_pole_delta,
    })
    stage.step(**audit_rows[-1])
AUDIT_TABLE = pd.DataFrame(audit_rows)
display(AUDIT_TABLE)
COMPOSITION_OK = bool(((AUDIT_TABLE["distant_lights"] == 1) & (AUDIT_TABLE["dome_lights"] == 1) & (AUDIT_TABLE["physics_scenes"] == 1) & (AUDIT_TABLE["dome_time_samples"] == 0) & (AUDIT_TABLE["state_time_samples"] > 0)).all())
ATTITUDE_OK = bool((AUDIT_TABLE["boresight_target_angle_deg"] <= ATTITUDE_TOLERANCE_DEG).all() and (AUDIT_TABLE["sun_direction_angle_deg"] <= ATTITUDE_TOLERANCE_DEG).all())
DOME_OK = bool((AUDIT_TABLE["dome_pole_delta"] <= 1e-9).all())
stage.done("MEASURED" if COMPOSITION_OK and ATTITUDE_OK and DOME_OK else "FAILED", composition_ok=COMPOSITION_OK, attitude_ok=ATTITUDE_OK, dome_ok=DOME_OK)

# %% [markdown]
# ## 6. Rendered Evidence
#
# ### 6.1 Sunward & Anti-Sun Captures
#
# Two views per craft through the same capture path every pipeline render uses, under one fixed exposure contract with the probe off, so the two buffers share one scene-referred scale. The captures render the epoch companion stages, whose time code zero is the configured epoch by construction. The sunward camera sits on the epoch sun line looking back; the anti-sun camera mirrors it. With the dome contributing no illumination the anti-sun side is genuinely dark, which is the physics: light arrives from one sun. A missing budget blocks the captures with the measured deficit; it never renders smaller.

# %%
# render the sunward and anti-sun views of each flight stage under one fixed exposure contract
TEL.set_phase("rendered_evidence")
stage = report.start("FLIGHT RENDERS", crafts=len(STAGE_PATHS), px=f"{FLT_RENDER_WIDTH}x{FLT_RENDER_HEIGHT}", spp=FLT_RENDER_SPP, exposure="fixed")
RENDER_BLOCKER = ""
OWNERS = min(FLT_CAPTURE_WORKERS, 2 * len(EPOCH_STAGE_PATHS))
try:
    allocation.require(GRANTED, FLT_REQUIRED_MIB * OWNERS, what=f"{OWNERS} flight-stage evidence capture owner(s)")
    # each owner is its own Kit process on the host, so the host grant must carry all of them at once
    allocation.require_host(GRANTED, FLT_REQUIRED_HOST_MIB * OWNERS + FLT_KERNEL_HOST_MIB, what=f"{OWNERS} flight-stage evidence capture owner(s) and the kernel")
    print(f"[FLIGHT RENDERS budget] owners={OWNERS} vram_required_mib={FLT_REQUIRED_MIB * OWNERS} vram_granted_mib={GRANTED.budget_mib} host_required_mib={FLT_REQUIRED_HOST_MIB * OWNERS + FLT_KERNEL_HOST_MIB} host_granted_mib={GRANTED.host_mib} cpus={GRANTED.cpus}", flush=True)
except allocation.AllocationError as exc:
    RENDER_BLOCKER = str(exc)
RENDER_RESULTS, SHADING, EFFECTIVE_SPP = {}, {}, 0
if not RENDER_BLOCKER:
    render_knobs = {**K.values(), "EXPOSURE_TONEMAP_OP": int(EXPOSURE_TONEMAP_OP)}
    # each view of each craft is an independent launch; the requests are built first and rendered concurrently
    requests, geometry = {}, {}
    for name, path in EPOCH_STAGE_PATHS.items():
        window = WINDOWS[name]
        sun_dir = -flightstate.unit(flightstate.positions(window, "sc_sun")[EPOCH_INDEX[name]])
        camera_distance = CAMERA_DISTANCE_FACTOR * float(np.linalg.norm(STAGE_RESULTS[name]["bbox_size_m"]))
        up = [0.0, 0.0, 1.0] if abs(sun_dir[2]) < 0.9 else [0.0, 1.0, 0.0]
        views = [
            {"name": "sunward", "position": [float(part) for part in sun_dir * camera_distance], "look_at": [0.0, 0.0, 0.0], "up": up},
            {"name": "antisun", "position": [float(part) for part in -sun_dir * camera_distance], "look_at": [0.0, 0.0, 0.0], "up": up},
        ]
        geometry[name] = {"camera_distance": camera_distance}
        for view in views:
            requests[f"{name}__{view['name']}"] = {
                "name": f"flight_{name.lower()}_{view['name']}",
                "stage_path": path,
                "views": [view],
                "out_dir": RUN.dir("renders") / name.lower() / view["name"],
                "log_path": RUN.dir("logs") / f"flight_capture_{name.lower()}_{view['name']}.log",
                "width": FLT_RENDER_WIDTH,
                "height": FLT_RENDER_HEIGHT,
                "total_spp": FLT_RENDER_SPP,
                "knobs": render_knobs,
                "exposure_mode": "fixed",
                "exposure_time_s": FLT_EXPOSURE_TIME_S,
                "annotators": "rgb,distance_to_camera,HdrColor",
                "require_semantic_classes": 0,
                "max_unlabelled_fraction": 1.0,
                "timeout_s": FLT_TIMEOUT_S,
                "cache": CACHE,
                # the flag, unlike the environment switch, enters the cache key, so a frame that stopped short never satisfies this request
                "extra_flags": ["--no-exposure-probe", "--accumulate-total"],
            }
    RENDER_RESULTS = renderstage.capture_many(requests, workers=FLT_CAPTURE_WORKERS)
    for key, result in RENDER_RESULTS.items():
        if not result.ok:
            raise RuntimeError(f"flight capture failed for {key}: {result.reason}")
    # the renderer's own read-back of the samples each frame accumulated, refused below the requested count
    ACCUMULATION = pd.DataFrame([{"launch": key, **{k: json.loads((RUN.dir("renders") / key.split("__")[0].lower() / key.split("__")[1] / f"{key.split('__')[1]}.sidecar.json").read_text(encoding="utf-8"))["accumulation"][k] for k in ("requested_spp", "per_iteration_spp", "total_spp_limit", "clamp_spp_limit", "effective_spp")}} for key in RENDER_RESULTS])
    display(ACCUMULATION)
    EFFECTIVE_SPP = int(ACCUMULATION["effective_spp"].min())
    print(f"[FLIGHT RENDERS samples] requested_spp={FLT_RENDER_SPP} effective_spp_min={EFFECTIVE_SPP} launches={len(ACCUMULATION)}", flush=True)
    if EFFECTIVE_SPP < FLT_RENDER_SPP:
        raise RuntimeError(f"flight frames accumulated {EFFECTIVE_SPP} samples against the {FLT_RENDER_SPP} FLT_RENDER_SPP requests: {ACCUMULATION.to_dict('records')}")
    for name in EPOCH_STAGE_PATHS:
        camera_distance = geometry[name]["camera_distance"]
        means = {}
        for view in ("sunward", "antisun"):
            view_dir = RUN.dir("renders") / name.lower() / view
            hdr = np.load(view_dir / f"{view}__HdrColor.npy").astype(np.float64)
            depth = np.load(view_dir / f"{view}__distance_to_camera.npy")
            on_craft = np.isfinite(depth) & (depth < camera_distance * 2.0)
            luma = hdr[..., :3] @ spectral.REC709_LUMA_WEIGHTS
            means[view] = {"mean_luma": float(luma[on_craft].mean()) if on_craft.any() else 0.0, "pixels": int(on_craft.sum())}
        ratio = means["sunward"]["mean_luma"] / means["antisun"]["mean_luma"] if means["antisun"]["mean_luma"] > 0 else float("inf")
        SHADING[name] = {"sunward": means["sunward"], "antisun": means["antisun"], "ratio": ratio, "camera_distance_m": camera_distance}
        stage.step(craft=name, status=",".join(RENDER_RESULTS[f"{name}__{v}"].status for v in ("sunward", "antisun")), sunward_luma=means["sunward"]["mean_luma"], antisun_luma=means["antisun"]["mean_luma"], ratio=ratio)
    stage.done("MEASURED", crafts=len(SHADING), effective_spp_min=EFFECTIVE_SPP)
else:
    print(f"flight renders BLOCKED: {RENDER_BLOCKER}")
    stage.done("BLOCKED", blocker=RENDER_BLOCKER[:160])

# %% [markdown]
# ### 6.2 Render Evidence Figure

# %%
# montage the captured views with their measured shading asymmetry
stage = report.start("RENDER FIGURE", crafts=len(SHADING))
if SHADING:
    fig, axes = plt.subplots(len(SHADING), 2, figsize=(12, 4.2 * len(SHADING)), squeeze=False)
    for row, name in enumerate(SHADING):
        for col, view in enumerate(("sunward", "antisun")):
            image = plt.imread(RUN.dir("renders") / name.lower() / view / f"{view}__rgb.png")
            axes[row][col].imshow(image)
            axes[row][col].set_title(f"{name} {view}, mean luma {SHADING[name][view]['mean_luma']:.4f}")
            axes[row][col].axis("off")
    fig.suptitle("Fixed-exposure evidence: the lit side faces the authored sun direction")
    figures.publish(
        fig,
        RUN.dir("figures") / "flight_renders.png",
        subject="sunward and anti-sun captures of each flight stage under one fixed exposure contract with their measured mean luminances",
        sidecar={"run_id": RUN.run_id, "shading": SHADING, "exposure_time_s": FLT_EXPOSURE_TIME_S, "tonemap_op": int(EXPOSURE_TONEMAP_OP), "spp": FLT_RENDER_SPP, "effective_spp_min": EFFECTIVE_SPP, "ratio_min": SHADING_RATIO_MIN},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", crafts=len(SHADING), min_ratio=min(entry["ratio"] for entry in SHADING.values()))
else:
    stage.done("SKIPPED", reason=RENDER_BLOCKER or "no captures ran")

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance Criteria
#
# The protocol names the measurable outcomes, each scored from a measurement above. Render criteria report blocked rather than failed when no device budget was granted, the Roman criterion reports blocked with the transport error when the fetch could not run, and the shield criterion reports blocked until the mission-frame calibration is promoted.

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=8)
ACCEPT.record(
    "FLT-01",
    "The merged ephemeris parquet reproduces the raw tables with zero row loss on one shared TDB grid",
    passed=ROW_IDENTITY["grids_identical"] and ROW_IDENTITY["merged_rows"] == ROW_IDENTITY["sun_rows"] == ROW_IDENTITY["earth_rows"],
    measured=f"sun_rows={ROW_IDENTITY['sun_rows']} earth_rows={ROW_IDENTITY['earth_rows']} merged_rows={ROW_IDENTITY['merged_rows']} grids_identical={ROW_IDENTITY['grids_identical']}",
    evidence=str(STATES_PARQUET),
)
ACCEPT.record(
    "FLT-02",
    "The parquet sun direction agrees per axis with the independent recomputation from raw rows at every seeded epoch",
    passed=SUN_CHECK_MAX <= SUN_VECTOR_TOLERANCE,
    measured=f"epochs={len(SUN_CHECK)} max_axis_delta={SUN_CHECK_MAX:.3e} tolerance={SUN_VECTOR_TOLERANCE:.1e}",
    evidence=str(STATES_PARQUET),
)
ACCEPT.record(
    "FLT-03",
    "The constructed attitude keeps solar elongation inside each mission window and the authored boresight maps to the target",
    passed=ELONGATION_OK and ATTITUDE_OK,
    measured=f"elongation_ok={ELONGATION_OK} max_boresight_angle_deg={float(AUDIT_TABLE['boresight_target_angle_deg'].max()):.2e} tolerance_deg={ATTITUDE_TOLERANCE_DEG:.1e}",
    evidence=str(RUN.dir("figures") / "elongation_windows.png"),
)
ACCEPT.record(
    "FLT-04",
    "Each composed flight stage carries exactly one active sun, dome, and physics scene, and the sun's world direction matches the epoch state",
    passed=COMPOSITION_OK and bool((AUDIT_TABLE["sun_direction_angle_deg"] <= ATTITUDE_TOLERANCE_DEG).all()),
    measured=" ".join(f"{row['stage']}:lights={row['distant_lights']},domes={row['dome_lights']},physics={row['physics_scenes']},sun_angle_deg={row['sun_direction_angle_deg']:.2e}" for row in AUDIT_TABLE.to_dict(orient="records")),
    evidence=" ".join(str(path) for path in [*STAGE_PATHS.values(), *EPOCH_STAGE_PATHS.values()]),
)
ACCEPT.record(
    "FLT-05",
    "The star dome is inertially fixed with the documented obliquity tilt and holds no time samples",
    passed=DOME_OK and bool((AUDIT_TABLE["dome_time_samples"] == 0).all()),
    measured=f"max_pole_delta={float(AUDIT_TABLE['dome_pole_delta'].max()):.2e} dome_time_samples={AUDIT_TABLE['dome_time_samples'].tolist()}",
    evidence=" ".join(str(path) for path in STAGE_PATHS.values()),
)
ACCEPT.record(
    "FLT-06",
    "The measured rotating-frame loop stays inside the documented JWST amplitude ranges widened by the tolerance",
    passed=RANGE_OK,
    measured=f"range_km={TRACK_MEASURED['range_min_km']:,.0f}..{TRACK_MEASURED['range_max_km']:,.0f} vertical_max_km={TRACK_MEASURED['vertical_max_km']:,.0f} documented={AMPLITUDE_MIN_KM:,.0f}..{AMPLITUDE_MAX_KM:,.0f} vertical={VERTICAL_MAX_KM:,.0f} tolerance={RANGE_TOLERANCE:.0%}",
    evidence=str(RUN.dir("figures") / "flight_trajectories.png"),
)
if RENDER_BLOCKER:
    ACCEPT.record("FLT-07", "The sunward capture is brighter than the anti-sun capture under one fixed exposure", passed=None, measured=f"unmeasured: {RENDER_BLOCKER}", evidence=str(RUN.dir("renders")))
else:
    worst_ratio = min(entry["ratio"] for entry in SHADING.values())
    ACCEPT.record(
        "FLT-07",
        "The sunward capture is brighter than the anti-sun capture under one fixed exposure",
        passed=worst_ratio >= SHADING_RATIO_MIN,
        measured=" ".join(f"{name}:ratio={entry['ratio']:.2f}" for name, entry in SHADING.items()) + f" required={SHADING_RATIO_MIN} effective_spp_min={EFFECTIVE_SPP}/{FLT_RENDER_SPP}",
        evidence=str(RUN.dir("figures") / "flight_renders.png"),
    )
if len(CALIBRATIONS) < len(WINDOWS):
    missing = [name for name in WINDOWS if name not in CALIBRATIONS]
    ACCEPT.record("FLT-08", "Every stage is authored with the mission-frame calibration whose sweep proved the cold side shaded", passed=None, measured=f"unmeasured: calibration absent for {missing}", evidence=" ".join(str(CALIBRATION_JSONS[name]) for name in missing))
else:
    calibrated = all(STAGE_RESULTS[name]["alignment_method"] == "mission_frames_v1" for name in WINDOWS)
    shaded = all(CALIBRATIONS[name]["shading_verdict"] == "PASS" for name in WINDOWS)
    scene_match = all(CALIBRATIONS[name]["scene_package_sha256"] == run.sha256_file(SCENE_PACKAGES[name]) for name in WINDOWS)
    ACCEPT.record(
        "FLT-08",
        "Every stage is authored with the mission-frame calibration whose sweep proved the cold side shaded",
        passed=calibrated and shaded and scene_match,
        measured=" ".join(f"{name}:method={STAGE_RESULTS[name]['alignment_method']},shading={CALIBRATIONS[name]['shading_verdict']},scene_match={CALIBRATIONS[name]['scene_package_sha256'] == run.sha256_file(SCENE_PACKAGES[name])}" for name in WINDOWS),
        evidence=" ".join(str(CALIBRATION_JSONS[name]) for name in WINDOWS),
    )
if ROMAN_STATES is None or ROMAN_MIDS is None:
    ACCEPT.record("FLT-09", "Clear of Roman's listed impulsive events, the replay grid's interpolant holds the replay tolerance at every mid epoch", passed=None, measured=f"unmeasured: {FETCH_BLOCKER or 'Roman mids absent'}", evidence="interface/roman_impulsive_events.csv")
else:
    ACCEPT.record(
        "FLT-09",
        "Clear of Roman's listed impulsive events, the replay grid's interpolant holds the replay tolerance at every mid epoch",
        passed=bool(ROMAN_CLEAR["clear_mids"] > 0 and ROMAN_CLEAR["clear_max_m"] <= INTERPOLANT_TOL_M),
        measured=f"grid={ROMAN_HORIZONS_STEP} clear_max_m={ROMAN_CLEAR['clear_max_m']:.3f} clear_mids={ROMAN_CLEAR['clear_mids']} of {ROMAN_CLEAR['mids']} events={len(ROMAN_EVENTS)} all_max_m={ROMAN_CLEAR['all_max_m']:.1f} tolerance_m={INTERPOLANT_TOL_M} solution={ROMAN_SOLUTION.get('revised')} last_tracking={ROMAN_SOLUTION.get('last_tracking')}",
        evidence="interface/roman_impulsive_events.csv raw/roman_horizons_vectors_sun_mid.csv raw/roman_object.txt",
    )
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
if ROMAN_STATES is None:
    print(f"roman products blocked this run: {FETCH_BLOCKER}")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 7.2 Acceptance Figure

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
# ### 7.3 Interface Publish & Verify
#
# The stage's products install under this run's `interface/` subtree, which is the path downstream stages consume through the run lookup, and into the attempt interface tree, with every deployed byte verified against the run copy.

# %%
# publish the interface artifacts to the run and attempt interface trees and verify every deployed byte
stage = report.start("PUBLISH", run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR)
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
publish_sources = [STATES_PARQUET, ACCEPTANCE_PATH, *STAGE_PATHS.values(), *EPOCH_STAGE_PATHS.values(), *SIDECARS.values()]
if RAW_MANIFEST.exists():
    publish_sources.append(RAW_MANIFEST)
published_rows = []
for source in publish_sources:
    source_sha = run.sha256_file(source)
    for destination_dir in (RUN.dir("interface"), INTERFACE_DIR):
        destination = destination_dir / source.name
        if destination == source:
            continue
        renderstage.publish_layer(source, destination)
    published_rows.append({"artifact": source.name, "bytes": source.stat().st_size, "sha256": source_sha[:16]})
    stage.step(artifact=source.name, bytes=source.stat().st_size, sha256=source_sha[:16])
PUBLISHED = pd.DataFrame(published_rows)
display(PUBLISHED)
stage.done("MEASURED", published=len(PUBLISHED), run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR)

# %% [markdown]
# #### Versioned Staging & Reproduction Record
#
# A green full run stages its interface tree as one version of the flight-stages deliverable for the shared-asset custody. Attempt paths in the staged text become the sealed record's, any private checkout path becomes the commit, a remaining private path refuses the staging, and the reproduction record pins the commit, the clean-clone command, the environment and every shared input by sha256.

# %%
# stage the interface tree as a custody version with its reproduction record and scan it
STAGED_AT = STAGE_ROOT / STAGE_GROUP / STAGE_DELIVERABLE / "versions" / STAGE_VERSION
SEALED_RECORD = PUBLICATION_RECORDS_ROOT / ATTEMPT["study"] / ATTEMPT["attempt_id"]
stage = report.start("STAGE VERSION", destination=STAGED_AT, sealed_record=SEALED_RECORD, commit=GIT["commit"][:12], worktree=GIT["state"])
STAGED = False
SHARED_INPUTS: list[Path] = []
if not STAGE_ENABLED:
    report.blocked("STAGE VERSION", "staging_disabled_in_this_mode", run_mode=K.run_mode, destination=str(STAGED_AT))
elif not ACCEPT.green:
    report.blocked("STAGE VERSION", "acceptance_not_green", counts=ACCEPT.counts, destination=str(STAGED_AT))
else:
    if GIT["state"] != "clean" or len(GIT["commit"]) != 40:
        raise RuntimeError(f"the reproduction record names a commit, so the replay must run from a clean checkout; worktree={GIT['state']} commit={GIT['commit']}")
    publication.stage_version(RUN.dir("interface"), STAGE_ROOT, group=STAGE_GROUP, deliverable=STAGE_DELIVERABLE, version=STAGE_VERSION)
    stage.step(phase="staged", files=sum(1 for p in STAGED_AT.rglob("*") if p.is_file()))
    rewrites = publication.rewrite_tree(STAGED_AT, [(str(ATTEMPT_ROOT), str(SEALED_RECORD / "attempt"))], max_bytes=PUBLICATION_TEXT_MAX_BYTES, patterns=[(publication.clone_pattern(TEAM_ROOT.name), f"git:{GIT['commit']}:{TEAM_ROOT.name}/")])
    stage.step(phase="rewrote_provenance", files=len(rewrites), replacements=sum(r["replacements"] for r in rewrites), record=str(SEALED_RECORD))
    remaining = publication.private_mentions(STAGED_AT, max_bytes=PUBLICATION_TEXT_MAX_BYTES)
    if remaining:
        raise RuntimeError(f"the staged version still names {len(remaining)} private paths after the rewrite, first {remaining[:3]}")
    SHARED_INPUTS = sorted({dep for layer in sorted(STAGED_AT.glob("*.usda")) for dep in publication.shared_dependencies(layer, SHARED_PREFIX)} | {p for p in (*sun_csv, *earth_csv) if str(p).startswith(SHARED_PREFIX)})
    stage.step(phase="shared_inputs", inputs=len(SHARED_INPUTS))
    publication.write_reproduce(
        STAGED_AT, repository=PUBLICATION_REPOSITORY, commit=GIT["commit"],
        entry_point=(f"git-temu clone && cd jwst_inspect/{TEAM_ROOT.name} && git checkout {GIT['commit']} && "
                     f"ROOT=$(python tools/allocate_attempt.py --study {ATTEMPT['study']} --experiment {ATTEMPT['experiment']} | tail -1) && "
                     f"DT_ATTEMPT_ROOT=\"$ROOT\" DT_CACHE_REFRESH=true DT_FLT_CAPTURE_WORKERS=1 sbatch {ENTRY_SLURM} sbatch/run_flight_epoch_replay.sbatch"),
        environment=f"kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; Isaac Sim container {PUBLICATION_CONTAINER}; Python {platform.python_version()}",
        run_record=str(SEALED_RECORD), inputs=SHARED_INPUTS,
        note=f"built by attempt {ATTEMPT['attempt_id']} ({ATTEMPT['experiment']}); run {RUN.run_id}; slurm job {os.environ.get('SLURM_JOB_ID', 'absent')}; the Roman and Moon states come from {HORIZONS_API_URL}, recorded with their source, sha256 and retrieval time in manifest.csv and kept in the sealed run record; the run record is the attempt sealed by tools/seal_attempts.py before the request")
    stage.step(phase="reproduce_written", inputs=len(SHARED_INPUTS), commit=GIT["commit"][:12])
    if PUBLICATION_SCAN:
        scanner = shutil.which("jwst-asset-publish")
        if not scanner:
            raise RuntimeError("jwst-asset-publish is not on PATH, so the staged version cannot be scanned; set DT_PUBLICATION_SCAN=0 only where the custody tool does not exist")
        scan = subprocess.run([scanner, "scan", str(STAGED_AT)], capture_output=True, text=True)
        scan_log = RUN.write_text(RUN.dir("logs") / "publication_scan.log", scan.stdout + scan.stderr, role="log")
        defects = [line for line in (scan.stdout + scan.stderr).splitlines() if " DEFECT " in f" {line} " or " REFUSE " in f" {line} "]
        stage.step(phase="custody_scan", returncode=scan.returncode, defects=len(defects), log=str(scan_log))
        if scan.returncode != 0 or defects:
            raise RuntimeError(f"the custody scan found {len(defects)} defect(s) in the staged version, first {defects[:3]}; log {scan_log}")
    STAGED = True
    display(pd.DataFrame([{"file": p.relative_to(STAGED_AT).as_posix(), "bytes": p.stat().st_size} for p in sorted(STAGED_AT.rglob("*")) if p.is_file()]))
stage.done("VALIDATED" if STAGED else "SKIPPED", destination=str(STAGED_AT), inputs=len(SHARED_INPUTS), reason="none" if STAGED else ("test mode" if not STAGE_ENABLED else "acceptance not green"))

# %% [markdown]
# ### 7.4 Run Manifest & Compute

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
# ### 7.5 Run Summary

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "attempt": ATTEMPT["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "jwst_replay_samples": len(JWST_WINDOW),
    "roman_replay_samples": len(ROMAN_WINDOW) if ROMAN_WINDOW is not None else 0,
    "roman_blocker": FETCH_BLOCKER or "none",
    "sun_vector_max_delta": SUN_CHECK_MAX,
    "l2_range_km": [TRACK_MEASURED["range_min_km"], TRACK_MEASURED["range_max_km"]],
    "separation_km": SEPARATION_KM,
    "render_blocker": RENDER_BLOCKER or "none",
    "shading_ratios": {name: entry["ratio"] for name, entry in SHADING.items()},
    "interface_published": len(PUBLISHED),
    "staged_version": str(STAGED_AT) if STAGED else "none",
    "staged_shared_inputs": len(SHARED_INPUTS),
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
# ### 7.6 Feeds Into
#
# The flight stages and their sidecars are the epoch-correct foundation the physics guide `docs/methods/omniverse_physics.md` builds on: replay-mode spacecraft state, oriented sun, inertial starfield, and body proxies, ready for the guide's later force, attitude-dynamics, and thermal stages. `validation_renders_v1` can re-render the stages under the calibrated exposure contract, and the mission-frame calibration that replaces the provisional bounding-box alignment is the named follow-up in the guide's execution sequence.
