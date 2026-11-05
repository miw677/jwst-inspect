# %% [markdown]
# # Dynamics Reference V1
#
# Inspector physics study, experiment `dynamics_reference_v1` (task card G1-22), protocol `research/studies/inspector_physics/protocols/dynamics_reference_v1.md`.
#
# The G1-22 card asks that a rendered telescope, a measured sensor ray and a propagated inspector describe the same physical event, with independent reference agreement and timestep convergence measured over the whole declared episode horizon. `frame_reference_v1` settled the frame graph, the transform functions and the epoch fixtures. This notebook supplies the dynamics half that Group 3's solver comparison (G3-05) and Group 2's sensor fixtures (G2-03) are scored against: relative motion about JWST and Roman with differential point gravity in a cancellation-free form and differential radiation pressure from the target's own measured acceleration, three independent formulations of the same motion, fixed-step ladders on the device, burns from the inspector's actual lever arms against the rocket equation, torque-free rotation against its closed form, state transforms that carry the frame-rate terms, time-scale fixtures against the NAIF kernel, and an error budget whose every line names its cause.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inputs & Windows](#3-inputs--windows)
# - [4. Force Model Against Real Data](#4-force-model-against-real-data)
# - [5. Fixture Cases](#5-fixture-cases)
# - [6. Reference Trajectories](#6-reference-trajectories)
# - [7. Fixed-Step Ladder On The Device](#7-fixed-step-ladder-on-the-device)
# - [8. Burns & Attitude](#8-burns--attitude)
# - [9. Frames & Time](#9-frames--time)
# - [10. Force Inventory, Controls & Error Budget](#10-force-inventory-controls--error-budget)
# - [11. Acceptance & Close-Out](#11-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports, each with its role
import dataclasses  # case variants
import datetime as dt  # time-scale epochs
import getpass  # private cache root
import json  # sidecars and contract export
import multiprocessing  # fork context for the worker pool, whose workers never touch the device
import os  # environment knobs
import platform  # environment record
import sys  # interpreter record
import time  # wall clocks
from concurrent.futures import ProcessPoolExecutor  # adaptive propagations in parallel
from pathlib import Path  # paths

import matplotlib.pyplot as plt  # figures
import numpy as np  # arithmetic
import pandas as pd  # tables
import scipy  # integrator version record
import yaml  # inspector sheet
from IPython.display import display  # tables in the notebook

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, flightstate, mission_contract, perf, report, run, telemetry  # harness
from dtlib import dynamicsreference as dr  # the G1-22 dynamics reference

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "dynamics_reference_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation & Device
#
# The fixed-step ladders run every fixture case at once on the granted device, one CUDA thread per case with the whole time loop inside one launch; the adaptive references run in CPU worker processes inside the same allocation. The device is read from the grant and asserted before any GPU work.

# %%
# read the allocation and assert the granted device before any GPU work
GRANTED = allocation.detect()
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
DEVICE = {"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards_granted": GRANTED.shards, "budget_gib": round(GRANTED.budget_gib, 2), "cpus": GRANTED.cpus, "device_uuids": ",".join(GRANTED.device_uuids)}
try:
    import cupy as cp  # the fused fixed-step kernel

    DEVICE.update(visible_gpus=cp.cuda.runtime.getDeviceCount(), name=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), vram_total_gib=round(cp.cuda.Device(0).mem_info[1] / 2**30, 2),
                  cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), compute_capability=cp.cuda.Device(0).compute_capability, cupy=cp.__version__)
except Exception as exc:  # recorded below and refused unless the ladder is forced onto the CPU
    DEVICE.update(visible_gpus=0, device_error=f"{type(exc).__name__}: {exc}")
display(pd.DataFrame([DEVICE]).T.rename(columns={0: "value"}))
if os.environ.get("DT_LADDER_BACKEND", "auto") != "numpy" and DEVICE["visible_gpus"] != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} visible GPU, detected {DEVICE['visible_gpus']} ({DEVICE.get('device_error', 'no error')}); run inside a shard grant or set DT_LADDER_BACKEND=numpy")
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, visible_gpus=DEVICE["visible_gpus"], expected_gpus=EXPECTED_GPUS, device=DEVICE.get("name", "none"))

# %% [markdown]
# ### 1.3 Attempt Binding & Seed

# %%
# bind this run to its allocated attempt and seed every generator
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# ### 2.1 Knobs
#
# Every tolerance, grid, endpoint and sample count is a knob resolved from the layered config and frozen; a reviewer moves any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path))
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{getpass.getuser()}/digital_twin/cache"), config.as_path)
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)
STAGE_ROOT = K("FLIGHT_STAGE_ROOT", "/data/shared/assets/digital_twin/flight_stages/versions/v5", config.as_path)
ROMAN_SUN_CSV = K("ROMAN_SUN_CSV", "/data/shared/raw/roman_ephemeris/roman_horizons_vectors_sun.csv", config.as_path)
FRAME_REFERENCE_ROOT = K("FRAME_REFERENCE_ROOT", "/data/shared/assets/digital_twin/frame_reference/versions/v1", config.as_path)
INSPECTOR_ROOT = K("INSPECTOR_ROOT", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2", config.as_path)
CALIBRATION_JSONS = {"JWST": K("CALIBRATION_JSON_JWST", "data/calibration/mission_frames_jwst.json", PKG_PATH), "Roman": K("CALIBRATION_JSON_ROMAN", "data/calibration/mission_frames_roman.json", PKG_PATH)}
CONTRACT_PATH = K("MISSION_CONTRACT", "interface/v2/mission_contract_v1_1.yaml", PKG_PATH)
LSK_PATH = K("LSK_PATH", "/data/shared/raw/naif_spice/naif0012.tls", config.as_path)
AU_IN_METRES = K("AU_IN_METRES", 149597870700.0, float, units="m")
GM = {"Sun": K("GM_SUN_M3_S2", 1.32712440041279419e20, float, units="m^3/s^2"), "Earth": K("GM_EARTH_M3_S2", 3.98600435507e14, float, units="m^3/s^2"), "Moon": K("GM_MOON_M3_S2", 4.902800118e12, float, units="m^3/s^2")}
PERTURBERS = [entry.split(":") for entry in K("PERTURBERS", "Jupiter:599:1.266865319e17", config.as_str_list)]
OBLIQUITY_DEG = K("OBLIQUITY_J2000_DEG", 23.4392794444, float, units="deg")
TARGET_RA_DEG = K("TARGET_RA_DEG", 270.0, float, units="deg")
TARGET_DEC_DEG = K("TARGET_DEC_DEG", 66.5607206, float, units="deg")
ROLL_DEG = K("ROLL_DEG", 0.0, float, units="deg")
HORIZONS_API_URL = K("HORIZONS_API_URL", "https://ssd.jpl.nasa.gov/api/horizons.api")
HORIZONS_TIMEOUT_S = K("HORIZONS_TIMEOUT_S", 120.0, float, units="s")
BODY_IDS = dict(pair.split(":") for pair in K("HORIZONS_BODY_IDS", "JWST:-170,Roman:-211", config.as_str_list))
SUN_CENTER = K("HORIZONS_SUN_CENTER", "500@10")
HALF_SPAN_S = K("WINDOW_HALF_SPAN_S", 43200.0, float, units="s")
WINDOW_STEP = K("WINDOW_STEP", "10 m")
WINDOW_STEP_S = K("WINDOW_STEP_S", 600.0, float, units="s")
EPOCH_FRACTIONS = K("EPOCH_FRACTIONS", "0.0,0.5,1.0", config.as_float_list, test=K("EPOCH_FRACTIONS_TEST", "0.5", config.as_float_list))
KNOT_OFFSET_S = K("EPOCH_KNOT_OFFSET_S", 3600.0, float, units="s")
SCORED = {"JWST": (K("JWST_SCORED_FROM_TDB", "2022-07-12 00:00:00"), K("JWST_SCORED_UNTIL_TDB", "2026-07-02 00:00:00")), "Roman": (K("ROMAN_SCORED_FROM_TDB", "2026-09-05 00:00:00"), K("ROMAN_SCORED_UNTIL_TDB", "2026-10-01 00:00:00"))}
MANEUVER_M_S2 = K("MANEUVER_RESIDUAL_M_S2", 2.0e-6, float, units="m/s^2")
RESIDUAL_FRACTION_MAX = K("RESIDUAL_FRACTION_MAX", 1.0e-4, float)
RESIDUAL_ANGLE_MAX_DEG = K("RESIDUAL_ANTISUN_ANGLE_MAX_DEG", 30.0, float, units="deg")
RESIDUAL_BAND = tuple(K("RESIDUAL_SRP_RATIO_BAND", "0.33,3.0", config.as_float_list))
ILLUSTRATIVE_CR_AM = {"JWST": K("SRP_CR_AREA_OVER_MASS_JWST_M2_KG", 0.0633, float, units="m^2/kg"), "Roman": K("SRP_CR_AREA_OVER_MASS_ROMAN_M2_KG", 0.01, float, units="m^2/kg")}
SOLAR_CONSTANT = K("SOLAR_CONSTANT_REFERENCE_W_M2", 1361.0, float, units="W/m^2")
INSPECTOR_CR_ID = K("INSPECTOR_CR_ID", "srp_reflectivity_proximity")
INSPECTOR_CR_ALTERNATE = K("INSPECTOR_CR_ALTERNATE", 1.0, float)
RANGE_IDS = K("FIXTURE_RANGE_IDS", "minimum_clearance,survey_clearance,initial_clearance", config.as_str_list)
EXTRA_RANGES_M = K("FIXTURE_EXTRA_RANGES_M", "100.0", config.as_float_list, units="m")
OUT_RANGES_M = K("OUT_OF_ENVELOPE_RANGES_M", "1000.0", config.as_float_list, units="m")
SPEED_IDS = K("FIXTURE_SPEED_IDS", "survey_speed,approach_speed,maximum_relative_speed", config.as_str_list)
DIRECTIONS = K("FIXTURE_DIRECTIONS", 3, int, test=K("FIXTURE_DIRECTIONS_TEST", 1, int))
HORIZON_IDS = K("HORIZON_IDS", "mission_horizon_sensitivity_min,mission_horizon,mission_horizon_sensitivity_max", config.as_str_list)
CADENCE_ID = K("CADENCE_ID", "survey_capture_rate")
RTOL_LADDER = K("REFERENCE_RTOL_LADDER", "1e-10,1e-12,1e-13", config.as_float_list)
ATOL_POS_M = K("REFERENCE_ATOL_POS_M", 1.0e-9, float, units="m")
ATOL_VEL_M_S = K("REFERENCE_ATOL_VEL_M_S", 1.0e-12, float, units="m/s")
MAX_STEP_S = K("REFERENCE_MAX_STEP_S", 600.0, float, units="s")
PAIR_RTOL = K("PAIR_RTOL", 2.3e-14, float)
PAIR_ATOL_POS_M = K("PAIR_ATOL_POS_M", 1.0e-6, float, units="m")
PAIR_ATOL_VEL_M_S = K("PAIR_ATOL_VEL_M_S", 1.0e-9, float, units="m/s")
PAIR_TOL_M = K("PAIR_TOL_M", 1.0e-3, float, units="m")
ULP_FACTOR = K("ROUND_TRIP_ULP_FACTOR", 8.0, float)
RATE_STEP_S = K("FRAME_RATE_STEP_S", 10.0, float, units="s")
WORKERS_REQUESTED = K("REFERENCE_WORKERS", 0, int)
REF_TOL_M = K("REFERENCE_TOL_M", 1.0e-6, float, units="m")
REF_TOL_M_S = K("REFERENCE_TOL_M_S", 1.0e-9, float, units="m/s")
DECIMATE_EVERY = K("DECIMATE_EVERY", 6, int)
LADDER_STEPS_S = K("LADDER_STEPS_S", "60,30,10,5,1,0.2,0.05,0.01", config.as_float_list, units="s", test=K("LADDER_STEPS_S_TEST", "60,0.2,0.01", config.as_float_list, units="s"))
LADDER_OUTPUT_S = K("LADDER_OUTPUT_S", 60.0, float, units="s")
LADDER_SCHEMES = K("LADDER_SCHEMES", "rk4,symplectic_euler", config.as_str_list)
LADDER_BACKEND = K("LADDER_BACKEND", "auto")
LADDER_PROBE_S = K("LADDER_PROBE_S", 60.0, float, units="s")
LADDER_BLOCK = K("LADDER_BLOCK", 64, int)
INTEGRATION_STEP_ID = K("INTEGRATION_STEP_ID", "integration_step")
CONTROL_PERIOD_ID = K("CONTROL_PERIOD_ID", "control_period")
BURN_DV_ID = K("BURN_DELTA_V_ID", "approach_speed")
BURN_START_S = K("BURN_START_S", 300.0, float, units="s")
BURN_DIRECTIONS = K("BURN_DIRECTIONS", "+X,-X,+Y,-Y,+Z,-Z", config.as_str_list, test=K("BURN_DIRECTIONS_TEST", "+Y", config.as_str_list))
G0 = K("STANDARD_GRAVITY_M_S2", 9.80665, float, units="m/s^2")
FORCE_FIXTURE_TOL = K("FORCE_FIXTURE_TOL", 0.01, float)
STRAIGHT_LINE_TOL_M = K("STRAIGHT_LINE_TOL_M", 1.0e-9, float, units="m")
ALLOCATION_TORQUE_TOL = K("ALLOCATION_TORQUE_TOL_NM", 1.0e-9, float, units="N m")
ATT_RTOL = K("ATTITUDE_RTOL", 1.0e-12, float)
ATT_ATOL = K("ATTITUDE_ATOL", 1.0e-14, float)
ATT_MAX_STEP_S = K("ATTITUDE_MAX_STEP_S", 5.0, float, units="s")
ATT_RATE_ID = K("ATTITUDE_RATE_ID", "maximum_command_angular_rate")
ATT_TORQUE_ID = K("ATTITUDE_TORQUE_ID", "maximum_command_torque")
WOBBLE = K("ATTITUDE_WOBBLE_FRACTION", 0.2, float)
OMEGA_TOL = K("ATTITUDE_OMEGA_TOL_RAD_S", 1.0e-9, float, units="rad/s")
CONSERVATION_TOL = K("ATTITUDE_CONSERVATION_TOL", 1.0e-10, float)
ROTATION_TOL_RAD = K("ROTATION_TOL_RAD", 1.0e-6, float, units="rad")
TRANSFORM_POS_TOL = K("TRANSFORM_POSITION_TOL_M", 1.0e-6, float, units="m")
TRANSFORM_VEL_TOL = K("TRANSFORM_VELOCITY_TOL_M_S", 1.0e-9, float, units="m/s")
TIME_FIXTURE_UTC = K("TIME_FIXTURE_UTC", "2016-12-31 23:59:59,2017-01-01 00:00:00,2000-01-01 11:58:55.816", config.as_str_list)
TIMESTAMP_FLOOR_M = K("TIMESTAMP_POSITION_FLOOR_M", 1.0e-3, float, units="m")
G3_POS_TARGET = K("G3_POSITION_TARGET_M", 0.10, float, units="m")
G3_VEL_TARGET = K("G3_VELOCITY_TARGET_M_S", 0.001, float, units="m/s")
PERCENTILE = K("SCORE_PERCENTILE", 95.0, float)
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %% [markdown]
# ### 2.2 Mission Quantities From The Contract
#
# Ranges, speeds, horizons, steps, rates, torque, cadence and the inspector's radiation coefficient are read from the frozen mission contract by id, so a contract revision moves every fixture with it.

# %%
# read every mission quantity the fixtures use from the contract by id
CONTRACT = mission_contract.load(CONTRACT_PATH)
QUANTITY = {row["id"]: row for row in CONTRACT["quantities"]}


def contract_value(identifier: str) -> float:
    """Return a contract quantity's value by id, refusing an id the contract does not carry."""
    if identifier not in QUANTITY:
        raise KeyError(f"{CONTRACT_PATH.name} carries no quantity {identifier}")
    return float(QUANTITY[identifier]["value"])


USED_IDS = [*RANGE_IDS, *SPEED_IDS, *HORIZON_IDS, CADENCE_ID, INTEGRATION_STEP_ID, CONTROL_PERIOD_ID, BURN_DV_ID, ATT_RATE_ID, ATT_TORQUE_ID, INSPECTOR_CR_ID]
CONTRACT_ROWS = pd.DataFrame([{k: QUANTITY[i][k] for k in ("id", "value", "units", "classification", "source")} for i in dict.fromkeys(USED_IDS)])
display(CONTRACT_ROWS)
RANGES_IN = [contract_value(i) for i in RANGE_IDS] + list(EXTRA_RANGES_M)
SPEEDS = [0.0] + [contract_value(i) for i in SPEED_IDS]
HORIZONS_S = [contract_value(i) for i in HORIZON_IDS]
HORIZON_MAX_S = max(HORIZONS_S)
CADENCE_S = 1.0 / contract_value(CADENCE_ID)
DT_INTEGRATION_S = contract_value(INTEGRATION_STEP_ID)
CONTROL_PERIOD_S = contract_value(CONTROL_PERIOD_ID)
BURN_DV = contract_value(BURN_DV_ID)
ATT_RATE = contract_value(ATT_RATE_ID)
ATT_TORQUE = contract_value(ATT_TORQUE_ID)
INSPECTOR_CR = contract_value(INSPECTOR_CR_ID)
V_MAX = max(SPEEDS)
TIMESTAMP_TOL_S = TIMESTAMP_FLOOR_M / V_MAX
T_EVAL = np.arange(0.0, HORIZON_MAX_S + 0.5 * CADENCE_S, CADENCE_S)
report.defined("CONTRACT", file=CONTRACT_PATH.name, version=CONTRACT.get("version"), ranges_m=RANGES_IN, out_of_envelope_m=list(OUT_RANGES_M), speeds_m_s=SPEEDS, horizons_s=HORIZONS_S, cadence_s=CADENCE_S, integration_step_s=DT_INTEGRATION_S, control_period_s=CONTROL_PERIOD_S, samples=len(T_EVAL), timestamp_tol_s=TIMESTAMP_TOL_S)

# %% [markdown]
# ### 2.3 Run Directory, Cache & Telemetry

# %%
# open the run tree, the identity cache, the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("interface", "raw", "tables"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
RAW_DIR = RUN.dir("raw")
RAW_MANIFEST = RAW_DIR / "manifest.csv"
CODE_FILES = [Path(dr.__file__), TEAM_ROOT / "notebooks" / "experiments" / STUDY / f"{EXPERIMENT}.py"]
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, raw=RAW_DIR, cache_root=CACHE_ROOT, cache_enabled=CACHE_ENABLED)

# %% [markdown]
# ## 3. Inputs & Windows
#
# ### 3.1 Inputs By Path And Hash
#
# The flight stages bound each craft's grid, the frame bundle gives the Roman impulsive-event windows to keep clear of, the inspector package gives mass, inertia, thrusters, exhaust speed and bounds, and the calibrations give each target's asset frame. Every input is read by path and its sha256 recorded.

# %%
# load every input by path and record its digest
TEL.set_phase("inputs")
stage = report.start("INPUTS", stage_root=STAGE_ROOT, frame_reference=FRAME_REFERENCE_ROOT, inspector=INSPECTOR_ROOT)
INPUT_PATHS = {"ephemeris_states.parquet": STAGE_ROOT / "ephemeris_states.parquet", "roman_horizons_vectors_sun.csv": ROMAN_SUN_CSV, "roman_impulsive_events.csv": FRAME_REFERENCE_ROOT / "interface" / "roman_impulsive_events.csv",
               "frame_graph.json": FRAME_REFERENCE_ROOT / "interface" / "frame_graph.json", "inspector_spec.yaml": INSPECTOR_ROOT / "inspector_spec.yaml", "engineering.json": INSPECTOR_ROOT / "engineering.json",
               "inspector_frame_graph.json": INSPECTOR_ROOT / "frame_graph.json", "mission_contract": CONTRACT_PATH, "naif0012.tls": LSK_PATH, **{f"calibration_{c.lower()}": p for c, p in CALIBRATION_JSONS.items()}}
INPUT_DIGESTS = {name: run.sha256_file(path) for name, path in INPUT_PATHS.items()}
GRIDS = {"JWST": pd.read_parquet(INPUT_PATHS["ephemeris_states.parquet"])["jd_tdb"].to_numpy(), "Roman": flightstate.load_horizons_csv(ROMAN_SUN_CSV)["datetime_jd"].to_numpy()}
EVENTS = pd.read_csv(INPUT_PATHS["roman_impulsive_events.csv"])
FRAME_GRAPH = json.loads(INPUT_PATHS["frame_graph.json"].read_text(encoding="utf-8"))
SPEC = yaml.safe_load(INPUT_PATHS["inspector_spec.yaml"].read_text(encoding="utf-8"))
ENGINEERING = json.loads(INPUT_PATHS["engineering.json"].read_text(encoding="utf-8"))
INSPECTOR_GRAPH = json.loads(INPUT_PATHS["inspector_frame_graph.json"].read_text(encoding="utf-8"))
CALIBRATIONS = {craft: json.loads(Path(path).read_text(encoding="utf-8")) for craft, path in CALIBRATION_JSONS.items()}
LSK = dr.parse_lsk(LSK_PATH.read_text(encoding="utf-8"))
display(pd.DataFrame([{"input": name, "path": str(INPUT_PATHS[name]), "sha256": digest[:16]} for name, digest in INPUT_DIGESTS.items()]))
stage.done("MEASURED", inputs=len(INPUT_DIGESTS), jwst_knots=len(GRIDS["JWST"]), roman_knots=len(GRIDS["Roman"]), roman_events=len(EVENTS), conventions=FRAME_GRAPH["conventions"]["quaternion"], scene_packages=",".join(Path(c["scene_package"]).name for c in CALIBRATIONS.values()))

# %% [markdown]
# ### 3.2 Window Epochs
#
# Each craft gets windows at the start, middle and end of its scored span, each epoch one offset past a stage knot so the whole sensitivity horizon sits inside one stage interval. A Roman window must keep its full fetched span clear of the impulsive events `frame_reference_v1` found, since no interpolant bridges them.

# %%
# choose the window epochs of each craft by the parameterized rule
stage = report.start("EPOCHS", crafts=len(GRIDS), fractions=EPOCH_FRACTIONS, offset_s=KNOT_OFFSET_S, horizon_s=HORIZON_MAX_S)
HALF_DAYS = HALF_SPAN_S / dr.SECONDS_PER_DAY
BLOCKED = {"JWST": [], "Roman": [(pd.Timestamp(r.window_start_tdb).to_julian_date() - HALF_DAYS, pd.Timestamp(r.window_end_tdb).to_julian_date() + HALF_DAYS) for r in EVENTS.itertuples()]}
EPOCH_ROWS = []
for craft, grid in GRIDS.items():
    lo, hi = (pd.Timestamp(s).to_julian_date() for s in SCORED[craft])
    picks = dr.window_epochs(grid, lo + HALF_DAYS, hi - HALF_DAYS, EPOCH_FRACTIONS, KNOT_OFFSET_S, HORIZON_MAX_S, BLOCKED[craft])
    for fraction, jd in zip(EPOCH_FRACTIONS, picks, strict=True):
        EPOCH_ROWS.append({"craft": craft, "fraction": fraction, "epoch_tdb": pd.to_datetime(jd - 2440587.5, unit="D").round("s"), "jd_tdb": jd})
    stage.step(craft=craft, epochs=len(picks), blocked_windows=len(BLOCKED[craft]))
EPOCHS = pd.DataFrame(EPOCH_ROWS)
display(EPOCHS)
stage.done("MEASURED", windows=len(EPOCHS))

# %% [markdown]
# ### 3.3 Horizons Windows
#
# Each window fetches the target and every gravitating body sun-centred on one 10 minute grid from today's Horizons solution, cached under the run's raw manifest with URL, retrieval time and sha256. The windows carry the target's own track, the Earth, the Moon and the planets PV-01 models.

# %%
# fetch every window's tables and build the windows
TEL.set_phase("windows")
BODY_TABLE = [("Earth", "399"), ("Moon", "301"), *[(name, body_id) for name, body_id, _ in PERTURBERS]]
GM.update({name: float(gm) for name, _, gm in PERTURBERS})
stage = report.start("WINDOWS", windows=len(EPOCHS), bodies=len(BODY_TABLE) + 1, step=WINDOW_STEP, api=HORIZONS_API_URL)
WINDOWS, WINDOW_FILES = [], []
for row in report.track(stage, EPOCHS.itertuples(index=False), total=len(EPOCHS)):
    start = (row.epoch_tdb - pd.Timedelta(seconds=HALF_SPAN_S)).strftime("%Y-%m-%d %H:%M")
    stop = (row.epoch_tdb + pd.Timedelta(seconds=HALF_SPAN_S)).strftime("%Y-%m-%d %H:%M")
    tag = f"{row.craft.lower()}_{row.epoch_tdb.strftime('%Y%m%dT%H%M')}"

    def fetch(command: str, name: str, tag: str = tag, start: str = start, stop: str = stop) -> pd.DataFrame:
        out = RAW_DIR / f"{tag}_{name}.csv"
        WINDOW_FILES.append(out)
        return flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command=command, center=SUN_CENTER, start_tdb=start, stop_tdb=stop, step=WINDOW_STEP, dataset=f"{tag}_{name}", out_csv=out, raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)

    target_table = fetch(BODY_IDS[row.craft], "target")
    tables = {"Sun": None, **{name: fetch(body_id, name.lower()) for name, body_id in BODY_TABLE}}
    window = dr.window_from_tables(row.craft, row.epoch_tdb, target_table, tables, GM, AU_IN_METRES)
    if not np.allclose(np.diff(window.t_knots_s), WINDOW_STEP_S, rtol=0.0, atol=1e-6):
        raise ValueError(f"{tag}: fetched grid step differs from the declared {WINDOW_STEP_S} s")
    WINDOWS.append(window)
    stage.step(window=tag, knots=len(window.t_knots_s), first_s=window.t_knots_s[0], last_s=window.t_knots_s[-1])
stage.done("MEASURED", windows=len(WINDOWS), tables=len(WINDOW_FILES), bodies=",".join(WINDOWS[0].bodies))

# %% [markdown]
# ### 3.4 Windows Against The Published Stage
#
# The window's target position at its epoch is compared with the published stage interpolant at the same epoch. The JWST stage table is a July retrieval and Roman's is September's, so a difference here is drift of the orbit solution since retrieval; the relative motion depends on it only through the tidal terms.

# %%
# compare each window's target position with the published stage at the epoch
stage = report.start("STAGE COMPARE", windows=len(WINDOWS))
JWST_STATES = pd.read_parquet(INPUT_PATHS["ephemeris_states.parquet"])
ROMAN_TABLE = flightstate.load_horizons_csv(ROMAN_SUN_CSV)
STAGE_HERMITE = {"JWST": dr.dynamics.HermiteEphemeris(JWST_STATES["jd_tdb"].to_numpy(), flightstate.positions(JWST_STATES, "sc_sun"), flightstate.velocities(JWST_STATES, "sc_sun")),
                 "Roman": dr.dynamics.HermiteEphemeris(ROMAN_TABLE["datetime_jd"].to_numpy(), ROMAN_TABLE[["x", "y", "z"]].to_numpy() * AU_IN_METRES, ROMAN_TABLE[["vx", "vy", "vz"]].to_numpy() * AU_IN_METRES / dr.SECONDS_PER_DAY)}
COMPARE_ROWS = []
for index, window in report.track(stage, list(enumerate(WINDOWS))):
    hermite = STAGE_HERMITE[window.craft]
    staged = hermite((window.epoch_jd_tdb - hermite.jd0) * dr.SECONDS_PER_DAY)
    COMPARE_ROWS.append({"window": index, "craft": window.craft, "epoch_tdb": str(EPOCHS.iloc[index]["epoch_tdb"]), "stage_minus_window_m": float(np.linalg.norm(staged - window.target_state(0.0)[0]))})
COMPARE = pd.DataFrame(COMPARE_ROWS)
display(COMPARE)
stage.done("MEASURED", max_m=f"{COMPARE['stage_minus_window_m'].max():.3f}")

# %% [markdown]
# ## 4. Force Model Against Real Data
#
# ### 4.1 The Target's Own Non-Gravitational Acceleration
#
# A propagator that matches another integrator of the same force law proves nothing about the law. Here the law meets the real trajectory: at every interior knot of each window, the central difference of the target's tabulated velocity minus the modelled point-mass gravity of the Sun, Earth, Moon and planets is the acceleration the model does not carry. It must be a small fraction of gravity, point away from the Sun as radiation pressure does, and sit inside PV-01's band of the illustrative cannonball scale. Its quiet median is the target's non-gravitational acceleration in every fixture.

# %%
# measure the target's non-gravitational acceleration in every window
TEL.set_phase("force_model")
stage = report.start("TARGET NON-GRAVITATIONAL", windows=len(WINDOWS), maneuver_m_s2=MANEUVER_M_S2)
NG_ROWS = []
for index, window in enumerate(WINDOWS):
    ng = dr.measured_non_gravitational(window, maneuver_m_s2=MANEUVER_M_S2)
    pressure = SOLAR_CONSTANT / dr.SPEED_OF_LIGHT_M_S * (AU_IN_METRES / np.linalg.norm(window.target_state(0.0)[0])) ** 2
    illustrative = pressure * ILLUSTRATIVE_CR_AM[window.craft]
    NG_ROWS.append({"window": index, "craft": window.craft, "epoch_tdb": str(EPOCHS.iloc[index]["epoch_tdb"]), **{f"a_ng_{a}_m_s2": float(v) for a, v in zip("xyz", ng["vector_m_s2"], strict=True)},
                    **{k: v for k, v in ng.items() if k != "vector_m_s2"}, "illustrative_cannonball_m_s2": illustrative, "ratio_to_illustrative": ng["magnitude_m_s2"] / illustrative})
    stage.step(window=index, craft=window.craft, magnitude=f"{ng['magnitude_m_s2']:.3e}", antisun_deg=f"{ng['antisun_angle_median_deg']:.2f}", quiet=ng["quiet_knots"], events=ng["event_knots"])
NG = pd.DataFrame(NG_ROWS)
NG_CSV = RUN.write_text(RUN.dir("interface") / "target_non_gravitational.csv", NG.to_csv(index=False), role="interface")
display(NG[["craft", "epoch_tdb", "magnitude_m_s2", "antisun_angle_median_deg", "fraction_of_gravity_median", "ratio_to_illustrative", "quiet_knots", "event_knots", "spread_p95_m_s2"]])
stage.done("MEASURED", windows=len(NG), fraction_max=f"{NG['fraction_of_gravity_median'].max():.2e}", angle_max_deg=f"{NG['antisun_angle_median_deg'].max():.2f}", ratio_range=f"{NG['ratio_to_illustrative'].min():.2f}..{NG['ratio_to_illustrative'].max():.2f}")

# %% [markdown]
# ### 4.2 The Measured Acceleration, Seen
#
# The residual at every knot of every window, with the quiet median each fixture uses, and its angle from the anti-sun direction.

# %%
# plot the per-knot residual magnitude and direction of every window
print(f"[FIGURE residual start] windows={len(WINDOWS)}")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for index, window in enumerate(WINDOWS):
    t = window.t_knots_s
    measured = (window.target_vel[2:] - window.target_vel[:-2]) / (t[2:] - t[:-2])[:, None]
    modelled = np.array([dr.heliocentric_gravity(window.target_pos[i], window.body_pos[:, i], window.gm, window.sun_index) for i in range(1, len(t) - 1)])
    residual = measured - modelled
    outward = window.target_pos[1:-1] / np.linalg.norm(window.target_pos[1:-1], axis=1)[:, None]
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(residual, outward), axis=1), np.einsum("ij,ij->i", residual, outward)))
    label = f"{window.craft} {EPOCHS.iloc[index]['epoch_tdb']:%Y-%m-%d}"
    axes[0].plot(t[1:-1] / 3600.0, np.linalg.norm(residual, axis=1), lw=1, label=label)
    axes[1].plot(t[1:-1] / 3600.0, angle, lw=1, label=label)
axes[0].set_yscale("log")
axes[0].set_xlabel("hours from window epoch")
axes[0].set_title("Target acceleration the point-mass model does not carry, m/s^2", fontsize=9)
axes[1].axhline(RESIDUAL_ANGLE_MAX_DEG, color="#ff6b6b", lw=1)
axes[1].set_xlabel("hours from window epoch")
axes[1].set_title("Its angle from the anti-sun direction, deg", fontsize=9)
axes[0].legend(fontsize=7)
FIGURE_RESIDUAL = figures.publish(fig, RUN.dir("figures") / "target_non_gravitational.png", subject="per-knot non-gravitational acceleration of each target from its own Horizons track and its angle from anti-sun", sidecar={"windows": NG.to_dict(orient="records"), "angle_max_deg": RESIDUAL_ANGLE_MAX_DEG}, dpi=FIGURE_DPI)
print(f"[FIGURE residual] path={FIGURE_RESIDUAL}")

# %% [markdown]
# ## 5. Fixture Cases
#
# ### 5.1 Inspector Physical Parameters
#
# The inspector's wet mass, inertia, cold-gas thrusters and exhaust speed come from its published sheet; its radiation-pressure area is the mean projected area of its measured bounds, never typed.

# %%
# derive the inspector's mass, inertia, area, radiation constant and exhaust speed from the published package
stage = report.start("INSPECTOR", package=INSPECTOR_ROOT.name)
MASS0 = float(SPEC["mass"]["initial_wet_kg"])
INERTIA = np.asarray(SPEC["mass"]["inertia_wet_com_body_kg_m2"], dtype=np.float64)
COM_BODY = np.asarray(SPEC["mass"]["center_of_mass_wet_body_m"], dtype=np.float64)
AREA_M2 = dr.mean_projected_area(np.asarray(ENGINEERING["body_bounds_m"]))
K_SRP = dr.srp_coefficient(SOLAR_CONSTANT, AU_IN_METRES, INSPECTOR_CR, AREA_M2, MASS0)
K_SRP_ALT = dr.srp_coefficient(SOLAR_CONSTANT, AU_IN_METRES, INSPECTOR_CR_ALTERNATE, AREA_M2, MASS0)
COLD_GAS = SPEC["actuators"]["cold_gas"]
EXHAUST = float(COLD_GAS["specific_impulse_s"]) * G0
THRUSTERS = SPEC["actuators"]["thrusters"]
MOMENTS, PRINCIPAL = dr.dynamics.principal_inertia(INERTIA)
INSPECTOR_ROW = {"mass0_kg": MASS0, "area_m2": AREA_M2, "cr": INSPECTOR_CR, "cr_alternate": INSPECTOR_CR_ALTERNATE, "k_srp_m3_s2": K_SRP, "exhaust_speed_m_s": EXHAUST, "thrusters": len(THRUSTERS), "minimum_impulse_n_s": float(COLD_GAS["minimum_impulse_ns"]),
                 "minimum_delta_v_m_s": float(COLD_GAS["minimum_impulse_ns"]) / MASS0, **{f"principal_moment_{i + 1}_kg_m2": float(m) for i, m in enumerate(MOMENTS)}}
display(pd.DataFrame([INSPECTOR_ROW]).T.rename(columns={0: "value"}))
stage.done("MEASURED", mass_kg=f"{MASS0:.3f}", area_m2=f"{AREA_M2:.3f}", srp_at_1au_m_s2=f"{K_SRP / AU_IN_METRES**2:.3e}", exhaust_m_s=f"{EXHAUST:.2f}", moments=",".join(f"{m:.2f}" for m in MOMENTS))

# %% [markdown]
# ### 5.2 Free-Drift Grid
#
# The same seeded relative states run in every window: each contract range and the extra range at every contract speed and at rest, with independent position and velocity directions, plus the out-of-envelope range scored apart.

# %%
# build the free-drift cases of every window from the seeded state grid
stage = report.start("FREE DRIFT", ranges=RANGES_IN + list(OUT_RANGES_M), speeds=SPEEDS, directions=DIRECTIONS)
STATES = dr.fixture_states(RANGES_IN + list(OUT_RANGES_M), SPEEDS, DIRECTIONS, run.PROJECT_SEED)
CASES, CASE_META = [], {}
for index, window in report.track(stage, list(enumerate(WINDOWS))):
    a_ng = tuple(float(NG.iloc[index][f"a_ng_{a}_m_s2"]) for a in "xyz")
    for s in STATES:
        case_id = f"{window.craft}_w{index}_fd_r{s['range_m']:g}_v{s['speed_m_s']:g}_d{s['direction']}"
        CASES.append(dr.Case(case_id=case_id, craft=window.craft, window=index, rho0_m=s["rho0_m"], v0_m_s=s["v0_m_s"], mass0_kg=MASS0, k_srp=K_SRP, a_ng_target_m_s2=a_ng))
        CASE_META[case_id] = {"family": "free_drift", "range_m": s["range_m"], "speed_m_s": s["speed_m_s"], "in_envelope": s["range_m"] not in OUT_RANGES_M, "window": index, "craft": window.craft}
FREE = [c for c in CASES if CASE_META[c.case_id]["family"] == "free_drift"]
stage.done("MEASURED", cases=len(FREE), per_window=len(STATES), in_envelope=sum(CASE_META[c.case_id]["in_envelope"] for c in FREE))

# %% [markdown]
# ### 5.3 Burns From The Actual Lever Arms
#
# For each inspector body axis, a linear program finds the duty cycles in zero to one that give the largest force along it with no torque and no off-axis force from the published thruster positions and directions about the wet centre of mass. Each feasible axis yields three burns from the same rest state 25 m sunward of the target: an impulse of the contract's approach speed, a finite burn of exactly the rocket-equation duration, and one rounded up to whole control periods, so one burn edge falls inside a step and one on a step boundary. The inspector body is aligned with the target body at the epoch and held inertially during the burn.

# %%
# allocate a pure force per body axis from the actual thrusters and build the burn cases
stage = report.start("BURNS", directions=BURN_DIRECTIONS, thrusters=len(THRUSTERS), delta_v_m_s=BURN_DV, start_s=BURN_START_S)
MATRIX = dr.thruster_matrix(THRUSTERS, COM_BODY)
MAX_THRUST = np.array([float(t["maximum_thrust_n"]) for t in THRUSTERS])
AXES = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "-Y": [0, -1, 0], "+Z": [0, 0, 1], "-Z": [0, 0, -1]}
TARGET_DIR = flightstate.equatorial_to_ecliptic_matrix(OBLIQUITY_DEG) @ flightstate.radec_unit(TARGET_RA_DEG, TARGET_DEC_DEG)
FRAMES = {craft: dr.FrameSet(target_dir_ecl=TARGET_DIR, roll_rad=np.radians(ROLL_DEG), r_ba=np.asarray(cal["r_ba_rows"]), com_asset_m=np.asarray(cal["com_m"]), mu_ratio=(GM["Earth"] + GM["Moon"]) / GM["Sun"], rate_step_s=RATE_STEP_S) for craft, cal in CALIBRATIONS.items()}
ALLOC_ROWS = []
for name in BURN_DIRECTIONS:
    alloc = dr.allocate_pure_force(MATRIX, MAX_THRUST, np.asarray(AXES[name], float))
    ALLOC_ROWS.append({"direction": name, "feasible": alloc["feasible"], "force_n": float(np.linalg.norm(alloc["force_body_n"])), "torque_residual_nm": float(np.linalg.norm(alloc["torque_body_nm"])), "active_thrusters": int((alloc["duty"] > 1e-9).sum()), "duty_sum": float(alloc["duty"].sum()), "force_body_n": alloc["force_body_n"].tolist(), "status": alloc["status"]})
    stage.step(direction=name, feasible=alloc["feasible"], force_n=f"{ALLOC_ROWS[-1]['force_n']:.4f}", torque_nm=f"{ALLOC_ROWS[-1]['torque_residual_nm']:.1e}")
ALLOCATIONS = pd.DataFrame(ALLOC_ROWS)
BURN_META = {}
for index, window in enumerate(WINDOWS):
    r_ib0 = dr.target_body_axes(window, 0.0, TARGET_DIR, np.radians(ROLL_DEG))
    rest = tuple(r_ib0 @ np.array([contract_value(RANGE_IDS[1]), 0.0, 0.0]))
    a_ng = tuple(float(NG.iloc[index][f"a_ng_{a}_m_s2"]) for a in "xyz")
    twin = dr.Case(case_id=f"{window.craft}_w{index}_burn_twin", craft=window.craft, window=index, rho0_m=rest, v0_m_s=(0.0, 0.0, 0.0), mass0_kg=MASS0, k_srp=K_SRP, a_ng_target_m_s2=a_ng, family="burn_twin")
    CASES.append(twin)
    CASE_META[twin.case_id] = {"family": "burn_twin", "range_m": contract_value(RANGE_IDS[1]), "speed_m_s": 0.0, "in_envelope": True, "window": index, "craft": window.craft}
    for row in ALLOCATIONS[ALLOCATIONS["feasible"]].itertuples():
        force_i = r_ib0 @ np.asarray(row.force_body_n)
        unit_i = force_i / np.linalg.norm(force_i)
        exact = dr.burn_duration_for(BURN_DV, row.force_n, MASS0, EXHAUST)
        aligned = float(np.ceil(exact / CONTROL_PERIOD_S) * CONTROL_PERIOD_S)
        for kind, burn in (("impulsive", dr.Burn(kind="impulsive", t_on_s=BURN_START_S, duration_s=0.0, delta_v_m_s=tuple(BURN_DV * unit_i))),
                           ("finite_exact", dr.Burn(kind="finite", t_on_s=BURN_START_S, duration_s=exact, force_n=tuple(force_i), exhaust_speed_m_s=EXHAUST)),
                           ("finite_aligned", dr.Burn(kind="finite", t_on_s=BURN_START_S, duration_s=aligned, force_n=tuple(force_i), exhaust_speed_m_s=EXHAUST))):
            case = dataclasses.replace(twin, case_id=f"{window.craft}_w{index}_burn_{kind}_{row.direction}", burn=burn, family=f"burn_{kind}")
            CASES.append(case)
            CASE_META[case.case_id] = {"family": f"burn_{kind}", "range_m": contract_value(RANGE_IDS[1]), "speed_m_s": 0.0, "in_envelope": True, "window": index, "craft": window.craft, "direction": row.direction, "force_n": row.force_n, "duration_s": burn.duration_s, "twin": twin.case_id}
display(ALLOCATIONS.drop(columns=["force_body_n"]))
BURNS = [c for c in CASES if c.burn is not None]
stage.done("MEASURED", feasible=int(ALLOCATIONS["feasible"].sum()), infeasible=int((~ALLOCATIONS["feasible"]).sum()), burn_cases=len(BURNS), max_torque_residual_nm=f"{ALLOCATIONS.loc[ALLOCATIONS['feasible'], 'torque_residual_nm'].max():.2e}")

# %% [markdown]
# ### 5.4 Case Table
#
# Every case with its window, family, initial state in inertial axes about the target's centre of mass, forces, target acceleration and burn, written as the bundle's case table.

# %%
# write the case table
CASE_TABLE = pd.DataFrame([{"case_id": c.case_id, **CASE_META[c.case_id], "epoch_tdb": str(EPOCHS.iloc[c.window]["epoch_tdb"]), **{f"rho0_{a}_m": v for a, v in zip("xyz", c.rho0_m, strict=True)}, **{f"v0_{a}_m_s": v for a, v in zip("xyz", c.v0_m_s, strict=True)},
                            "mass0_kg": c.mass0_kg, "k_srp_m3_s2": c.k_srp, **{f"a_ng_target_{a}_m_s2": v for a, v in zip("xyz", c.a_ng_target_m_s2, strict=True)}, "burn_kind": c.burn.kind if c.burn else "", "burn_t_on_s": c.burn.t_on_s if c.burn else np.nan,
                            "burn_duration_s": c.burn.duration_s if c.burn else np.nan, **{f"burn_force_{a}_n": (c.burn.force_n[i] if c.burn else np.nan) for i, a in enumerate("xyz")}, **{f"burn_delta_v_{a}_m_s": (c.burn.delta_v_m_s[i] if c.burn else np.nan) for i, a in enumerate("xyz")},
                            "exhaust_speed_m_s": c.burn.exhaust_speed_m_s if c.burn else np.nan} for c in CASES])
CASE_CSV = RUN.write_text(RUN.dir("interface") / "fixture_cases.csv", CASE_TABLE.to_csv(index=False), role="interface")
display(CASE_TABLE.groupby(["craft", "family"]).size().rename("cases").to_frame())
print(f"[CASES] total={len(CASES)} free_drift={len(FREE)} burns={len(BURNS)} windows={len(WINDOWS)} csv={CASE_CSV}")

# %% [markdown]
# ## 6. Reference Trajectories
#
# ### 6.1 The Job Set And The Worker Pool
#
# Every case runs at every tolerance of the reference ladder in the closed-form relative formulation. Every free-drift case also runs in three independent formulations (direct differencing in extended precision, the rotating Sun-Earth frame with its Coriolis, centrifugal and Euler terms, and the target and inspector propagated separately about the Sun), on an hourly ephemeris grid, and as the simplified models the budget scores. Jobs are independent, so they run in worker processes sized from the allocation; the effective worker count is read back from the process ids the jobs report.

# %%
# assemble every propagation job
TEL.set_phase("reference")
CONTROLS = {"rtol": RTOL_LADDER[-1], "atol_pos_m": ATOL_POS_M, "atol_vel_m_s": ATOL_VEL_M_S, "max_step_s": MAX_STEP_S}
PAIR_CONTROLS = {"rtol": PAIR_RTOL, "atol_pos_m": PAIR_ATOL_POS_M, "atol_vel_m_s": PAIR_ATOL_VEL_M_S, "max_step_s": MAX_STEP_S}
JOBS = []
for case in CASES:
    for rtol in RTOL_LADDER:
        JOBS.append({"key": f"battin@{rtol:g}|{case.case_id}", "kind": "battin", "window": case.window, "case": case, "t_eval": T_EVAL, "controls": {**CONTROLS, "rtol": rtol}})
VARIANTS = {"srp_off": {"srp": False}, "gravity_off": {"gravity": False}, "forces_off": {"srp": False, "gravity": False}, "cr_alternate": {"k_srp": K_SRP_ALT}}
for case in FREE:
    JOBS.append({"key": f"longdouble|{case.case_id}", "kind": "longdouble", "window": case.window, "case": case, "t_eval": T_EVAL, "controls": CONTROLS})
    JOBS.append({"key": f"linear|{case.case_id}", "kind": "linear", "window": case.window, "case": case, "t_eval": T_EVAL, "controls": CONTROLS})
    JOBS.append({"key": f"rotating|{case.case_id}", "kind": "rotating", "window": case.window, "case": case, "t_eval": T_EVAL, "controls": CONTROLS, "rate_step_s": RATE_STEP_S})
    JOBS.append({"key": f"rotating_no_frame_terms|{case.case_id}", "kind": "rotating_no_frame_terms", "window": case.window, "case": case, "t_eval": T_EVAL, "controls": CONTROLS, "rate_step_s": RATE_STEP_S})
    JOBS.append({"key": f"pair|{case.case_id}", "kind": "pair", "window": case.window, "case": case, "t_eval": T_EVAL, "controls": PAIR_CONTROLS})
    JOBS.append({"key": f"decimated|{case.case_id}", "kind": "battin", "window": case.window, "case": case, "t_eval": T_EVAL, "controls": CONTROLS, "decimate": DECIMATE_EVERY})
    illustrative = NG.iloc[case.window]["illustrative_cannonball_m_s2"]
    outward = WINDOWS[case.window].target_state(0.0)[0] / np.linalg.norm(WINDOWS[case.window].target_state(0.0)[0])
    for label, change in {**VARIANTS, "illustrative_target": {"a_ng_target_m_s2": tuple(illustrative * outward)}}.items():
        JOBS.append({"key": f"{label}|{case.case_id}", "kind": "battin", "window": case.window, "case": dataclasses.replace(case, **change), "t_eval": T_EVAL, "controls": CONTROLS})
WORKERS = WORKERS_REQUESTED or max(1, GRANTED.cpus or os.cpu_count() or 1)
REFERENCE_KEY = cache.cache_key(inputs=WINDOW_FILES, knobs=K.values(), code=CODE_FILES, extra={"step": "reference", "jobs": len(JOBS)})
display(pd.Series([job["key"].split("|")[0] for job in JOBS]).value_counts().rename("jobs").to_frame())
report.defined("JOBS", jobs=len(JOBS), workers_requested=WORKERS_REQUESTED, workers=WORKERS, cpus_granted=GRANTED.cpus, cache_key=REFERENCE_KEY[:16])

# %% [markdown]
# ### 6.2 Run The Jobs
#
# A cache hit reads every job's states back with its age; a miss runs the pool with a progress line per batch of finished jobs.

# %%
# run every propagation job in the worker pool, or read them back from the identity cache
stage = report.start("PROPAGATIONS", jobs=len(JOBS), workers=WORKERS, cache_key=REFERENCE_KEY[:16])
ENTRY = CACHE.lookup(REFERENCE_KEY) if CACHE_ENABLED else None
if ENTRY is not None:
    blob = np.load(ENTRY.path("propagations.npz"), allow_pickle=False)
    RESULTS = {key: blob[key] for key in blob.files}
    JOB_STATS = pd.read_csv(ENTRY.path("job_stats.csv"))
    stage.step(source="cache", jobs=len(RESULTS), age_h=f"{ENTRY.age_s / 3600:.2f}")
else:
    started = time.perf_counter()
    RESULTS, stats = {}, []
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("fork"), initializer=dr._init_worker, initargs=(WINDOWS,)) as pool:
        for done, outcome in enumerate(pool.map(dr.run_job, JOBS, chunksize=max(1, len(JOBS) // (8 * WORKERS))), start=1):
            RESULTS[outcome["key"]] = outcome["states"]
            stats.append({"key": outcome["key"], "kind": outcome["key"].split("|")[0], "elapsed_s": outcome["elapsed_s"], "pid": outcome["pid"]})
            if done % max(1, len(JOBS) // 10) == 0 or done == len(JOBS):
                stage.step(done=done, of=len(JOBS), elapsed_s=f"{time.perf_counter() - started:.1f}", workers_seen=len({s['pid'] for s in stats}))
    JOB_STATS = pd.DataFrame(stats)
    npz = RUN.dir("tables") / "propagations.npz"
    np.savez_compressed(npz, **RESULTS)
    stats_csv = RUN.dir("tables") / "job_stats.csv"
    JOB_STATS.to_csv(stats_csv, index=False)
    if CACHE_ENABLED:
        CACHE.store(REFERENCE_KEY, [npz, stats_csv], meta={"stage": "reference", "jobs": len(JOBS)}, elapsed_s=time.perf_counter() - started)
WORKERS_EFFECTIVE = int(JOB_STATS["pid"].nunique())
display(JOB_STATS.groupby("kind")["elapsed_s"].agg(["count", "median", "max", "sum"]))
stage.done("MEASURED", jobs=len(RESULTS), workers_requested=WORKERS, workers_effective=WORKERS_EFFECTIVE, cpu_s=f"{JOB_STATS['elapsed_s'].sum():.1f}")

# %% [markdown]
# ### 6.3 The Reference And Its Tolerance Ladder
#
# The reference is the tightest rung. The rung before it bounds the reference's own numerical error over the whole sensitivity horizon, case by case.

# %%
# measure the reference against its own tolerance ladder
stage = report.start("REFERENCE LADDER", rungs=RTOL_LADDER, cases=len(CASES))
REF = {c.case_id: RESULTS[f"battin@{RTOL_LADDER[-1]:g}|{c.case_id}"] for c in CASES}
LADDER_ROWS = []
for c in report.track(stage, CASES, every=max(1, len(CASES) // 10)):
    for rtol in RTOL_LADDER[:-1]:
        y = RESULTS[f"battin@{rtol:g}|{c.case_id}"]
        LADDER_ROWS.append({"case_id": c.case_id, "family": CASE_META[c.case_id]["family"], "rtol": rtol, "position_m": float(np.linalg.norm(y[:, :3] - REF[c.case_id][:, :3], axis=1).max()), "velocity_m_s": float(np.linalg.norm(y[:, 3:6] - REF[c.case_id][:, 3:6], axis=1).max())})
REF_LADDER = pd.DataFrame(LADDER_ROWS)
display(REF_LADDER.groupby("rtol")[["position_m", "velocity_m_s"]].max())
CONVERGENCE = REF_LADDER[REF_LADDER["rtol"] == RTOL_LADDER[-2]]
stage.done("MEASURED", next_rung=RTOL_LADDER[-2], position_max_m=f"{CONVERGENCE['position_m'].max():.3e}", velocity_max_m_s=f"{CONVERGENCE['velocity_m_s'].max():.3e}")

# %% [markdown]
# ### 6.4 Independent Formulations
#
# Each independent formulation of the same free-drift motion against the reference, case by case: extended-precision direct differencing tests the closed-form arithmetic, the rotating frame tests the frame-rate terms and both velocity transforms, the sun-centred pair is the obvious method a local origin replaces, and the hourly grid tests the ephemeris interpolation.

# %%
# score every independent formulation against the reference
stage = report.start("FORMULATIONS", kinds="longdouble,rotating,pair,decimated", cases=len(FREE))
FORM_ROWS = []
for c in report.track(stage, FREE, every=max(1, len(FREE) // 10)):
    for kind in ("longdouble", "rotating", "pair", "decimated"):
        y = RESULTS[f"{kind}|{c.case_id}"]
        FORM_ROWS.append({"case_id": c.case_id, "craft": c.craft, "kind": kind, "range_m": CASE_META[c.case_id]["range_m"], "position_m": float(np.linalg.norm(y[:, :3] - REF[c.case_id][:, :3], axis=1).max()), "velocity_m_s": float(np.linalg.norm(y[:, 3:6] - REF[c.case_id][:, 3:6], axis=1).max())})
FORMS = pd.DataFrame(FORM_ROWS)
FORM_SUMMARY = FORMS.groupby("kind")[["position_m", "velocity_m_s"]].max()
display(FORM_SUMMARY)
ULP_HELIO = float(max(np.spacing(np.linalg.norm(w.target_pos, axis=1).max()) for w in WINDOWS))
stage.done("MEASURED", **{f"{k}_m": f"{v:.3e}" for k, v in FORM_SUMMARY["position_m"].items()}, heliocentric_spacing_m=f"{ULP_HELIO:.3e}")

# %% [markdown]
# ### 6.5 Analytic Limits
#
# With every force off the propagator must reproduce straight-line motion, and a state at rest with no forces must stay exactly at rest.

# %%
# check the forces-off limit against the straight line and the zero-input state
stage = report.start("ANALYTIC LIMITS", cases=len(FREE))
LIMIT_ROWS = []
for c in report.track(stage, FREE, every=max(1, len(FREE) // 10)):
    y = RESULTS[f"forces_off|{c.case_id}"]
    line = np.asarray(c.rho0_m)[None] + T_EVAL[:, None] * np.asarray(c.v0_m_s)[None]
    LIMIT_ROWS.append({"case_id": c.case_id, "speed_m_s": CASE_META[c.case_id]["speed_m_s"], "straight_line_m": float(np.abs(y[:, :3] - line).max()), "velocity_drift_m_s": float(np.abs(y[:, 3:6] - np.asarray(c.v0_m_s)[None]).max())})
LIMITS = pd.DataFrame(LIMIT_ROWS)
zero_case = dataclasses.replace(FREE[0], case_id="zero_input", rho0_m=(0.0, 0.0, 0.0), v0_m_s=(0.0, 0.0, 0.0), gravity=False, srp=False)
ZERO = dr.propagate_relative(WINDOWS[0], zero_case, T_EVAL, **CONTROLS)
ZERO_MAX = float(np.abs(ZERO[:, :6]).max())
display(LIMITS.describe().T)
stage.done("MEASURED", straight_line_max_m=f"{LIMITS['straight_line_m'].max():.3e}", velocity_drift_max_m_s=f"{LIMITS['velocity_drift_m_s'].max():.3e}", zero_input_max=ZERO_MAX)

# %% [markdown]
# ### 6.6 The Reference, Seen
#
# How far each reference trajectory departs from the straight line its initial state would follow, by craft and range, over the sensitivity horizon: the whole environmental effect a fast solver must carry.

# %%
# plot the reference's departure from the straight line by craft and range
print(f"[FIGURE reference start] cases={len(FREE)} horizons_s={HORIZONS_S}")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
for ax, craft in zip(axes, ("JWST", "Roman"), strict=True):
    for r in sorted({CASE_META[c.case_id]["range_m"] for c in FREE}):
        picked = [c for c in FREE if c.craft == craft and CASE_META[c.case_id]["range_m"] == r]
        if not picked:
            continue
        dev = np.array([np.linalg.norm(REF[c.case_id][:, :3] - (np.asarray(c.rho0_m)[None] + T_EVAL[:, None] * np.asarray(c.v0_m_s)[None]), axis=1) for c in picked])
        ax.plot(T_EVAL, np.maximum(dev.max(axis=0), 1e-12), lw=1.2, label=f"{r:g} m, worst of {len(picked)}")
    for h in HORIZONS_S:
        ax.axvline(h, color="#3a3a3a", lw=0.8)
    ax.axhline(G3_POS_TARGET, color="#ff6b6b", lw=1, label="G3 position target")
    ax.set_yscale("log")
    ax.set_xlabel("seconds from window epoch")
    ax.set_title(f"{craft}: reference minus straight line, m", fontsize=9)
axes[0].legend(fontsize=7)
FIGURE_REFERENCE = figures.publish(fig, RUN.dir("figures") / "reference_departure.png", subject="departure of every reference trajectory from its straight line, worst case per craft and range", sidecar={"horizons_s": HORIZONS_S, "g3_position_target_m": G3_POS_TARGET, "cases": len(FREE)}, dpi=FIGURE_DPI)
print(f"[FIGURE reference] path={FIGURE_REFERENCE}")

# %% [markdown]
# ## 7. Fixed-Step Ladder On The Device
#
# ### 7.1 Backend Probe
#
# The fixed-step schemes exist twice: a fused CUDA kernel with one thread per case and the time loop inside the launch, and a NumPy twin stepping every case at once. Both run every ladder case at the contract's integration step over the probe horizon; they must agree, and the faster one runs the ladder unless the knob forces a backend.

# %%
# probe both fixed-step backends on every ladder case at the integration step
TEL.set_phase("ladder")
LADDER_CASES = [c for c in CASES if c.burn is None or c.burn.kind == "finite"]
BATCH = dr.Batch.build(WINDOWS, LADDER_CASES)
probe_steps = int(round(LADDER_PROBE_S / DT_INTEGRATION_S))
stage = report.start("BACKEND PROBE", cases=len(LADDER_CASES), dt_s=DT_INTEGRATION_S, steps=probe_steps, backend_knob=LADDER_BACKEND)
PROBE = {}
started = time.perf_counter()
cpu_out = dr.fixed_step_numpy(BATCH, DT_INTEGRATION_S, probe_steps, probe_steps, "rk4")
PROBE["numpy_s"] = time.perf_counter() - started
if DEVICE["visible_gpus"]:
    dr.fixed_step_cuda(BATCH, DT_INTEGRATION_S, 10, 10, "rk4", block=LADDER_BLOCK)
    started = time.perf_counter()
    gpu_out = dr.fixed_step_cuda(BATCH, DT_INTEGRATION_S, probe_steps, probe_steps, "rk4", block=LADDER_BLOCK)
    PROBE["cuda_s"] = time.perf_counter() - started
    PROBE["agreement_m"] = float(np.abs(gpu_out[..., :3] - cpu_out[..., :3]).max())
    PROBE["peak_vram_mib"] = round(cp.get_default_memory_pool().total_bytes() / 2**20, 1)
BACKEND = LADDER_BACKEND if LADDER_BACKEND != "auto" else ("cuda" if PROBE.get("cuda_s", np.inf) < PROBE["numpy_s"] else "numpy")
PROBE.update(backend=BACKEND, case_steps_per_s_numpy=len(LADDER_CASES) * probe_steps / PROBE["numpy_s"], case_steps_per_s_cuda=len(LADDER_CASES) * probe_steps / PROBE["cuda_s"] if "cuda_s" in PROBE else np.nan)
display(pd.DataFrame([PROBE]).T.rename(columns={0: "value"}))
if "agreement_m" in PROBE and PROBE["agreement_m"] > REF_TOL_M * 1e-3:
    raise RuntimeError(f"the CUDA kernel and the NumPy twin disagree by {PROBE['agreement_m']:.3e} m on the probe")
stage.done("MEASURED", **{k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in PROBE.items()})

# %% [markdown]
# ### 7.2 The Ladder
#
# Every rung of both schemes over the whole sensitivity horizon, reported every ladder output step; the run is cached by identity like the references.

# %%
# run every rung of every scheme on the chosen backend, or read the ladder back from the cache
LADDER_KEY = cache.cache_key(inputs=WINDOW_FILES, knobs=K.values(), code=CODE_FILES, extra={"step": "ladder", "backend": BACKEND, "cases": len(LADDER_CASES)})
stage = report.start("LADDER", rungs=LADDER_STEPS_S, schemes=LADDER_SCHEMES, backend=BACKEND, cache_key=LADDER_KEY[:16])
T_LADDER = np.arange(0.0, HORIZON_MAX_S + 0.5 * LADDER_OUTPUT_S, LADDER_OUTPUT_S)
ENTRY = CACHE.lookup(LADDER_KEY) if CACHE_ENABLED else None
if ENTRY is not None:
    blob = np.load(ENTRY.path("ladder.npz"), allow_pickle=False)
    LADDER = {key: blob[key] for key in blob.files}
    LADDER_TIMES = pd.read_csv(ENTRY.path("ladder_times.csv"))
    stage.step(source="cache", rungs=len(LADDER), age_h=f"{ENTRY.age_s / 3600:.2f}")
else:
    started_all = time.perf_counter()
    LADDER, times = {}, []
    for scheme in LADDER_SCHEMES:
        for step in LADDER_STEPS_S:
            n_steps, every = int(round(HORIZON_MAX_S / step)), int(round(LADDER_OUTPUT_S / step))
            started = time.perf_counter()
            fn = dr.fixed_step_cuda if BACKEND == "cuda" else dr.fixed_step_numpy
            LADDER[f"{scheme}@{step:g}"] = fn(BATCH, step, n_steps, every, scheme, **({"block": LADDER_BLOCK} if BACKEND == "cuda" else {}))
            times.append({"scheme": scheme, "dt_s": step, "steps": n_steps, "wall_s": time.perf_counter() - started, "case_steps_per_s": n_steps * len(LADDER_CASES) / (time.perf_counter() - started)})
            stage.step(scheme=scheme, dt_s=step, steps=n_steps, wall_s=f"{times[-1]['wall_s']:.2f}")
    LADDER_TIMES = pd.DataFrame(times)
    npz = RUN.dir("tables") / "ladder.npz"
    np.savez_compressed(npz, **LADDER)
    times_csv = RUN.dir("tables") / "ladder_times.csv"
    LADDER_TIMES.to_csv(times_csv, index=False)
    if CACHE_ENABLED:
        CACHE.store(LADDER_KEY, [npz, times_csv], meta={"stage": "ladder", "backend": BACKEND}, elapsed_s=time.perf_counter() - started_all)
display(LADDER_TIMES)
stage.done("MEASURED", rungs=len(LADDER), wall_s=f"{LADDER_TIMES['wall_s'].sum():.1f}", backend=BACKEND)

# %% [markdown]
# ### 7.3 Ladder Errors And The Edge Bound
#
# Each rung against the reference at the ladder's output times. A smooth environment converges at the scheme's order; a thrust edge inside a step makes any fixed-step scheme first order there, and the measured error must stay inside the first-order bound that edge predicts: the thrust acceleration times the step, carried from the edge to the horizon, plus the scheme's own first-order allowance on the environment.

# %%
# measure every rung against the reference and against its first-order edge bound
stage = report.start("LADDER ERRORS", rungs=len(LADDER), cases=len(LADDER_CASES))
sample = np.searchsorted(T_EVAL, T_LADDER)
ENV_ACC = {}
for c in LADDER_CASES:
    window = WINDOWS[c.window]
    env = max(np.linalg.norm(dr.relative_acceleration(window, c, float(t), REF[c.case_id][k, :3], REF[c.case_id][k, 6])) for k, t in zip(sample[:: max(1, len(sample) // 8)], T_LADDER[:: max(1, len(sample) // 8)], strict=True))
    ENV_ACC[c.case_id] = env
ERR_ROWS = []
for key, out in report.track(stage, list(LADDER.items())):
    scheme, step = key.split("@")
    step = float(step)
    for j, c in enumerate(LADDER_CASES):
        ref = REF[c.case_id][sample]
        err = float(np.linalg.norm(out[:, j, :3] - ref[:, :3], axis=1).max())
        edges = [] if c.burn is None else [c.burn.t_on_s, c.burn.t_off_s]
        aligned = all(abs(e / step - round(e / step)) < 1e-6 for e in edges)
        thrust_acc = 0.0 if c.burn is None else float(np.linalg.norm(c.burn.force_n)) / (c.mass0_kg - c.burn.mass_flow_kg_s * c.burn.duration_s)
        bound = thrust_acc * step * sum(HORIZON_MAX_S - e + step for e in edges) + ENV_ACC[c.case_id] * step * HORIZON_MAX_S
        ERR_ROWS.append({"scheme": scheme, "dt_s": step, "case_id": c.case_id, "family": CASE_META[c.case_id]["family"], "edges_on_steps": aligned, "position_m": err, "velocity_m_s": float(np.linalg.norm(out[:, j, 3:] - ref[:, 3:6], axis=1).max()), "edge_bound_m": bound, "within_bound": err <= bound})
LADDER_ERR = pd.DataFrame(ERR_ROWS)
LADDER_CSV = RUN.write_text(RUN.dir("interface") / "ladder_errors.csv", LADDER_ERR.to_csv(index=False), role="interface")
AT_STEP = LADDER_ERR[(LADDER_ERR["scheme"] == "rk4") & np.isclose(LADDER_ERR["dt_s"], DT_INTEGRATION_S)] if DT_INTEGRATION_S in LADDER_STEPS_S else LADDER_ERR.iloc[0:0]
AT_STEP_SMOOTH = AT_STEP[AT_STEP["edges_on_steps"]]
display(LADDER_ERR.groupby(["scheme", "dt_s", "family"])["position_m"].max().unstack())
stage.done("MEASURED", rows=len(LADDER_ERR), rk4_at_step_aligned_max_m=f"{AT_STEP_SMOOTH['position_m'].max():.3e}" if len(AT_STEP_SMOOTH) else "not run", within_bound=f"{LADDER_ERR['within_bound'].mean():.3f}")

# %% [markdown]
# ### 7.4 Convergence, Seen
#
# The worst error per family against step for both schemes, with the edge bound of the misaligned burns.

# %%
# plot ladder convergence by scheme and family
print(f"[FIGURE ladder start] rungs={len(LADDER)}")
fig, axes = plt.subplots(1, len(LADDER_SCHEMES), figsize=(7 * len(LADDER_SCHEMES), 4.4), sharey=True)
for ax, scheme in zip(np.atleast_1d(axes), LADDER_SCHEMES, strict=True):
    sub = LADDER_ERR[LADDER_ERR["scheme"] == scheme]
    for family, group in sub.groupby("family"):
        worst = group.groupby("dt_s")["position_m"].max()
        ax.plot(worst.index, np.maximum(worst.values, 1e-15), marker="o", label=family)
    bound = sub[sub["family"] == "burn_finite_exact"].groupby("dt_s")["edge_bound_m"].max()
    if len(bound):
        ax.plot(bound.index, bound.values, ls="--", color="#999999", label="edge bound, misaligned burn")
    ax.axvline(DT_INTEGRATION_S, color="#3a3a3a", lw=0.8)
    ax.axvline(CONTROL_PERIOD_S, color="#3a3a3a", lw=0.8, ls=":")
    ax.axhline(G3_POS_TARGET, color="#ff6b6b", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("fixed step, s")
    ax.set_title(f"{scheme}: worst position error over the horizon, m", fontsize=9)
np.atleast_1d(axes)[0].legend(fontsize=7)
FIGURE_LADDER = figures.publish(fig, RUN.dir("figures") / "ladder_convergence.png", subject="fixed-step position error against step by scheme and case family, with the first-order edge bound", sidecar={"backend": BACKEND, "worst": LADDER_ERR.groupby(["scheme", "dt_s", "family"])["position_m"].max().reset_index().to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[FIGURE ladder] path={FIGURE_LADDER}")

# %% [markdown]
# ## 8. Burns & Attitude
#
# ### 8.1 Burns Against The Rocket Equation
#
# Each burn's effect is its trajectory minus its twin's from the same rest state, so the environment cancels to its nonlinearity. An impulse must move the inspector at its speed from the burn on; a finite burn must follow the rocket equation with mass flow at the exhaust speed during the burn, then coast at its final speed.

# %%
# compare every burn's effect with its analytic solution
TEL.set_phase("burns_attitude")
stage = report.start("BURNS ANALYTIC", burns=len(BURNS))
BURN_ROWS = []
for c in report.track(stage, BURNS):
    meta = CASE_META[c.case_id]
    effect = REF[c.case_id][:, :6] - REF[meta["twin"]][:, :6]
    b = c.burn
    if b.kind == "impulsive":
        direction = np.asarray(b.delta_v_m_s) / np.linalg.norm(b.delta_v_m_s)
        speed_a = np.where(b.t_on_s <= T_EVAL, np.linalg.norm(b.delta_v_m_s), 0.0)
        dist_a = np.where(b.t_on_s <= T_EVAL, np.linalg.norm(b.delta_v_m_s) * (T_EVAL - b.t_on_s), 0.0)
        mass_end_a = c.mass0_kg
    else:
        direction = np.asarray(b.force_n) / np.linalg.norm(b.force_n)
        tau = np.clip(T_EVAL - b.t_on_s, 0.0, b.duration_s)
        speed_a, dist_a = dr.tsiolkovsky(float(np.linalg.norm(b.force_n)), c.mass0_kg, b.exhaust_speed_m_s, tau)
        dist_a = dist_a + speed_a * np.clip(T_EVAL - b.t_off_s, 0.0, None)
        mass_end_a = c.mass0_kg - b.mass_flow_kg_s * b.duration_s
    dv_final = float(speed_a[-1])
    BURN_ROWS.append({"case_id": c.case_id, "craft": c.craft, "kind": meta["family"], "direction": meta["direction"], "duration_s": b.duration_s, "delta_v_analytic_m_s": dv_final,
                      "delta_v_error_fraction": float(abs(effect[-1, 3:6] @ direction - dv_final) / dv_final), "position_error_m": float(np.abs(effect[:, :3] @ direction - dist_a).max()),
                      "off_axis_m": float(np.linalg.norm(effect[:, :3] - np.outer(effect[:, :3] @ direction, direction), axis=1).max()), "mass_error_kg": float(abs(REF[c.case_id][-1, 6] - mass_end_a))})
BURN_TABLE = pd.DataFrame(BURN_ROWS)
BURN_CSV = RUN.write_text(RUN.dir("interface") / "burn_fixtures.csv", BURN_TABLE.to_csv(index=False), role="interface")
display(BURN_TABLE.groupby("kind")[["delta_v_analytic_m_s", "delta_v_error_fraction", "position_error_m", "off_axis_m", "mass_error_kg"]].max())
stage.done("MEASURED", burns=len(BURN_TABLE), dv_error_max=f"{BURN_TABLE['delta_v_error_fraction'].max():.3e}", position_error_max_m=f"{BURN_TABLE['position_error_m'].max():.3e}", off_axis_max_m=f"{BURN_TABLE['off_axis_m'].max():.3e}")

# %% [markdown]
# ### 8.2 Torque-Free Rotation Against Its Closed Form
#
# The inspector's published inertia tensor, full off-diagonals included, is integrated with Euler's equations and the quaternion kinematics; its body rates, carried into the principal axes, must follow the Jacobi elliptic closed form on both branches (spin mostly about the largest and mostly about the smallest moment), while kinetic energy and the inertial angular momentum stay constant.

# %%
# integrate torque-free rotation with the published inertia and compare with the closed form
stage = report.start("TORQUE FREE", moments=",".join(f"{m:.3f}" for m in MOMENTS), rates=[ATT_RATE, 2 * ATT_RATE], wobble=WOBBLE)
T_ATT = T_EVAL
ATT_ROWS, ATT_SERIES = [], {}
for rate in (ATT_RATE, 2 * ATT_RATE):
    for branch, w_p in (("major", rate * np.array([WOBBLE, 0.0, np.sqrt(1 - WOBBLE**2)])), ("minor", rate * np.array([np.sqrt(1 - WOBBLE**2), 0.0, WOBBLE]))):
        w_body = PRINCIPAL @ w_p
        y = dr.propagate_attitude(INERTIA, np.array([1.0, 0.0, 0.0, 0.0]), w_body, lambda _t, _q: np.zeros(3), T_ATT, rtol=ATT_RTOL, atol=ATT_ATOL, max_step_s=ATT_MAX_STEP_S)
        w_principal = y[:, 4:] @ PRINCIPAL
        closed = dr.jacobi_torque_free(MOMENTS, w_p, T_ATT)
        energy = np.einsum("ti,ij,tj->t", y[:, 4:], INERTIA, y[:, 4:])
        h_inertial = np.array([flightstate.matrix_from_quat_wxyz(q) @ (INERTIA @ w) for q, w in zip(y[:, :4], y[:, 4:], strict=True)])
        key = f"{branch}_{rate:g}"
        ATT_SERIES[key] = (w_principal, closed)
        ATT_ROWS.append({"fixture": f"torque_free_{key}", "omega_error_rad_s": float(np.abs(w_principal - closed).max()), "energy_drift": float(np.ptp(energy) / energy[0]), "momentum_drift": float(np.linalg.norm(h_inertial - h_inertial[0], axis=1).max() / np.linalg.norm(h_inertial[0])), "angle_error_rad": np.nan})
        stage.step(fixture=key, omega_error=f"{ATT_ROWS[-1]['omega_error_rad_s']:.2e}", energy_drift=f"{ATT_ROWS[-1]['energy_drift']:.1e}")
stage.done("MEASURED", fixtures=len(ATT_ROWS), omega_error_max=f"{max(r['omega_error_rad_s'] for r in ATT_ROWS):.3e}")

# %% [markdown]
# ### 8.3 Constant Torque, Inertial Torque And Kinematics
#
# A constant body torque at the contract's command limit about each principal axis from rest must spin the inspector up linearly and turn it quadratically about that axis; a torque fixed in inertial axes on a tumbling body must change the inertial angular momentum by exactly the torque times the time; a pure spin about a principal axis must follow the closed-form quaternion over the whole horizon.

# %%
# integrate constant-torque, inertial-torque and pure-spin fixtures against their closed forms
stage = report.start("TORQUE FIXTURES", torque_nm=ATT_TORQUE, axes=3)
t_torque = T_EVAL[T_EVAL <= LADDER_OUTPUT_S]
for axis in report.track(stage, range(3)):
    a_body = PRINCIPAL[:, axis]
    y = dr.propagate_attitude(INERTIA, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), lambda _t, _q, a_body=a_body: ATT_TORQUE * a_body, t_torque, rtol=ATT_RTOL, atol=ATT_ATOL, max_step_s=ATT_MAX_STEP_S)
    w_expected = ATT_TORQUE / MOMENTS[axis] * t_torque
    q_expected = np.array([dr.axis_angle_quat(a_body, 0.5 * ATT_TORQUE / MOMENTS[axis] * t**2) for t in t_torque])
    ATT_ROWS.append({"fixture": f"constant_torque_axis{axis + 1}", "omega_error_rad_s": float(np.abs(y[1:, 4:] @ a_body - w_expected[1:]).max()), "omega_change_error_fraction": float(np.abs(y[-1, 4:] @ a_body - w_expected[-1]) / w_expected[-1]),
                     "angle_error_rad": float(max(dr.quat_angle(q, e) for q, e in zip(y[:, :4], q_expected, strict=True))), "energy_drift": np.nan, "momentum_drift": np.nan})
rng = np.random.default_rng(run.PROJECT_SEED)
tau_i = ATT_TORQUE * dr.unit_directions(1, rng)[0]
w0 = PRINCIPAL @ (ATT_RATE * np.array([WOBBLE, np.sqrt(1 - 2 * WOBBLE**2), WOBBLE]))
y = dr.propagate_attitude(INERTIA, np.array([1.0, 0.0, 0.0, 0.0]), w0, lambda _t, q: flightstate.matrix_from_quat_wxyz(q).T @ tau_i, t_torque, rtol=ATT_RTOL, atol=ATT_ATOL, max_step_s=ATT_MAX_STEP_S)
h = np.array([flightstate.matrix_from_quat_wxyz(q) @ (INERTIA @ w) for q, w in zip(y[:, :4], y[:, 4:], strict=True)])
ATT_ROWS.append({"fixture": "inertial_torque_momentum_theorem", "momentum_drift": float(np.linalg.norm(h - (h[0][None] + t_torque[:, None] * tau_i[None]), axis=1).max() / np.linalg.norm(h[-1])), "omega_error_rad_s": np.nan, "energy_drift": np.nan, "angle_error_rad": np.nan})
spin_axis = PRINCIPAL[:, 2]
y = dr.propagate_attitude(INERTIA, np.array([1.0, 0.0, 0.0, 0.0]), ATT_RATE * spin_axis, lambda _t, _q: np.zeros(3), T_EVAL, rtol=ATT_RTOL, atol=ATT_ATOL, max_step_s=ATT_MAX_STEP_S)
ATT_ROWS.append({"fixture": "pure_spin_kinematics", "angle_error_rad": float(max(dr.quat_angle(q, dr.axis_angle_quat(spin_axis, ATT_RATE * t)) for q, t in zip(y[:, :4], T_EVAL, strict=True))), "omega_error_rad_s": float(np.abs(y[:, 4:] - ATT_RATE * spin_axis[None]).max()), "energy_drift": np.nan, "momentum_drift": np.nan})
ATTITUDE = pd.DataFrame(ATT_ROWS)
ATTITUDE_CSV = RUN.write_text(RUN.dir("interface") / "attitude_fixtures.csv", ATTITUDE.to_csv(index=False), role="interface")
display(ATTITUDE)
stage.done("MEASURED", fixtures=len(ATTITUDE), angle_error_max_rad=f"{ATTITUDE['angle_error_rad'].max():.3e}", momentum_drift_max=f"{ATTITUDE['momentum_drift'].max():.3e}")

# %% [markdown]
# ### 8.4 Attitude, Seen
#
# The torque-free body rates against their closed form on both branches, and the residual.

# %%
# plot the torque-free rates and their closed-form residuals
print(f"[FIGURE attitude start] fixtures={len(ATT_SERIES)}")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for key, (w_principal, closed) in ATT_SERIES.items():
    axes[0].plot(T_ATT, w_principal[:, 1], lw=1.2, label=f"{key} integrated, second axis")
    axes[0].plot(T_ATT, closed[:, 1], lw=0.8, ls="--", color="#e8e8e8")
    axes[1].plot(T_ATT, np.maximum(np.abs(w_principal - closed).max(axis=1), 1e-18), lw=1, label=key)
axes[0].set_title("Torque-free body rate on the intermediate axis, rad/s; dashed is the closed form", fontsize=9)
axes[1].axhline(OMEGA_TOL, color="#ff6b6b", lw=1)
axes[1].set_yscale("log")
axes[1].set_title("Integrated minus closed form, rad/s", fontsize=9)
for ax in axes:
    ax.set_xlabel("s")
axes[1].legend(fontsize=7)
FIGURE_ATTITUDE = figures.publish(fig, RUN.dir("figures") / "attitude_fixtures.png", subject="torque-free inspector rates against the Jacobi closed form and the residual", sidecar={"fixtures": ATTITUDE.to_dict(orient="records"), "omega_tol_rad_s": OMEGA_TOL, "moments_kg_m2": MOMENTS.tolist()}, dpi=FIGURE_DPI)
print(f"[FIGURE attitude] path={FIGURE_ATTITUDE}")

# %% [markdown]
# ## 9. Frames & Time
#
# ### 9.1 State Transforms And Round Trips
#
# Every case's initial and final state is carried into the rotating Sun-Earth frame, the target body frame of the constructed attitude and the calibrated asset frame of JWST v2 or Roman v3, each velocity with its frame-rate term, and back; these paths stay about the target's centre of mass and are held to the plan's micrometre bar. The L2-centred rotating frame places the inspector relative to a point a million kilometres away, so its path passes through heliocentric magnitudes and is held, as `frame_reference_v1` FR-02 holds such paths, to a few units in the last place of the heliocentric distance.

# %%
# round-trip every case's initial and final state through every frame
TEL.set_phase("frames_time")
stage = report.start("ROUND TRIPS", cases=len(CASES), frames="rotating,l2,body,asset")
RT_ROWS = []
for c in report.track(stage, CASES, every=max(1, len(CASES) // 10)):
    window, frames = WINDOWS[c.window], FRAMES[c.craft]
    for label, k in (("initial", 0), ("final", -1)):
        RT_ROWS.append({"case_id": c.case_id, "state": label, **dr.state_round_trip(window, frames, float(T_EVAL[k]), REF[c.case_id][k, :3], REF[c.case_id][k, 3:6])})
ROUND_TRIPS = pd.DataFrame(RT_ROWS)
RT_CSV = RUN.write_text(RUN.dir("interface") / "transform_round_trips.csv", ROUND_TRIPS.to_csv(index=False), role="interface")
RT_POS = float(ROUND_TRIPS[["rotating_position_m", "asset_position_m"]].to_numpy().max())
RT_VEL = float(ROUND_TRIPS[["rotating_velocity_m_s", "asset_velocity_m_s", "l2_velocity_m_s"]].to_numpy().max())
RT_L2 = float(ROUND_TRIPS["l2_position_m"].max())
RT_L2_BAR = ULP_FACTOR * float(max(np.spacing(np.linalg.norm(w.target_pos, axis=1).max()) for w in WINDOWS))
display(ROUND_TRIPS.drop(columns=["case_id", "state"]).max().to_frame("max"))
stage.done("MEASURED", rows=len(ROUND_TRIPS), local_position_max_m=f"{RT_POS:.3e}", velocity_max_m_s=f"{RT_VEL:.3e}", l2_position_max_m=f"{RT_L2:.3e}", l2_bar_m=f"{RT_L2_BAR:.3e}")

# %% [markdown]
# ### 9.2 Velocity Transforms Carry The Frame Rate
#
# Every free-drift reference trajectory is carried into the rotating and body frames at every sample; the numerical derivative of the carried positions must equal the carried velocities, which hold the frame-rate term. The same check without that term shows the size of the error an adapter that drops it would make.

# %%
# compare numerical derivatives of carried positions with carried velocities in both rotating frames
stage = report.start("VELOCITY CONSISTENCY", cases=len(FREE), samples=len(T_EVAL))
SERIES = {index: dr.frame_series(window, FRAMES[window.craft], T_EVAL) for index, window in enumerate(WINDOWS)}
VC_ROWS = []
for c in report.track(stage, FREE, every=max(1, len(FREE) // 10)):
    for frame in ("rotating", "body"):
        VC_ROWS.append({"case_id": c.case_id, "frame": frame, "range_m": CASE_META[c.case_id]["range_m"], **dr.velocity_consistency(SERIES[c.window], T_EVAL, REF[c.case_id], frame)})
VELOCITY = pd.DataFrame(VC_ROWS)
display(VELOCITY.groupby("frame")[["with_rate_term_m_s", "without_rate_term_m_s"]].max())
stage.done("MEASURED", with_rate_max_m_s=f"{VELOCITY['with_rate_term_m_s'].max():.3e}", without_rate_max_m_s=f"{VELOCITY['without_rate_term_m_s'].max():.3e}")

# %% [markdown]
# ### 9.3 The Canonical Test State
#
# The H-02 specification test is that the same test state transforms correctly. One state per window, the inspector 25 m along the target's sunward body axis drifting along its body Y at the survey speed, with its body turned a quarter turn about the target boresight and spinning at the command rate, is written in every frame, with the inspector's attitude in inertial and target-body axes and the port navigation camera's optical axis from the published inspector frame graph, so each adapter reproduces one table.

# %%
# write the canonical test state of every window in every frame
stage = report.start("CANONICAL STATE", windows=len(WINDOWS))
camera = next(node for node in INSPECTOR_GRAPH["nodes"] if node["name"].startswith("camera/"))
CANON_ROWS = []
for index, window in report.track(stage, list(enumerate(WINDOWS))):
    frames = FRAMES[window.craft]
    r_ib = dr.target_body_axes(window, 0.0, TARGET_DIR, np.radians(ROLL_DEG))
    rho_i = r_ib @ np.array([contract_value(RANGE_IDS[1]), 0.0, 0.0])
    v_i = r_ib @ np.array([0.0, contract_value(SPEED_IDS[0]), 0.0])
    rep = dr.state_in_frames(window, frames, 0.0, rho_i, v_i)
    q_target_inspector = dr.axis_angle_quat(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    r_i_insp = r_ib @ flightstate.matrix_from_quat_wxyz(q_target_inspector)
    ray = r_i_insp @ np.asarray(camera["optical_axis_body"], float)
    row = {"window": index, "craft": window.craft, "epoch_tdb": str(EPOCHS.iloc[index]["epoch_tdb"]), "target_scene": Path(CALIBRATIONS[window.craft]["scene_package"]).name,
           "q_inertial_from_target_body_wxyz": flightstate.quat_wxyz_from_matrix(r_ib).tolist(), "q_inertial_from_inspector_body_wxyz": flightstate.quat_wxyz_from_matrix(r_i_insp).tolist(),
           "q_target_body_from_inspector_body_wxyz": q_target_inspector.tolist(), "inspector_rate_body_rad_s": [0.0, 0.0, ATT_RATE], "camera": camera["name"], "camera_axis_inertial": ray.tolist(),
           "camera_angle_to_target_deg": float(np.degrees(np.arccos(np.clip(ray @ (-rho_i / np.linalg.norm(rho_i)), -1.0, 1.0))))}
    for name, value in rep.items():
        if not name.startswith("r_"):
            row[name] = np.asarray(value).tolist()
    CANON_ROWS.append(row)
CANON = pd.DataFrame(CANON_ROWS)
CANON_JSON = RUN.write_json(RUN.dir("interface") / "canonical_test_state.json", {"conventions": FRAME_GRAPH["conventions"], "states": CANON_ROWS}, role="interface")
display(CANON[["craft", "epoch_tdb", "rho_body_m", "v_body_m_s", "rho_rotating_m", "camera_angle_to_target_deg"]])
stage.done("MEASURED", windows=len(CANON), json=CANON_JSON.name)

# %% [markdown]
# ### 9.4 Time Scales
#
# Window epochs, the release epochs of both targets, the last leap-second boundary from both sides and the J2000 epoch go from UTC through TAI and TT to TDB by SOFA, and the same offsets come independently from the NAIF leapseconds kernel. The leap-second count must agree, TT minus TAI must be the kernel's constant, and the kernel's TDB minus TT formula must agree with SOFA inside the time a state at the contract's top speed takes to move the depth floor. The draft contract of request 145 wrote the periodic term as applied to UTC; that reading is evaluated beside them.

# %%
# compare SOFA and the NAIF kernel on every time-scale epoch
stage = report.start("TIME SCALES", tolerance_s=TIMESTAMP_TOL_S)
from astropy.time import Time  # noqa: E402  window epochs back to UTC
from astropy.utils import iers  # noqa: E402  offline leap-second table

iers.conf.auto_download = False
WINDOW_TDB = Time(list(EPOCHS["epoch_tdb"].dt.strftime("%Y-%m-%d %H:%M:%S")), scale="tdb", precision=6)
WINDOW_UTC = WINDOW_TDB.utc
window_utc = list(WINDOW_UTC.iso)
release_utc = [str(yaml.safe_load((TEAM_ROOT / "config" / "targets" / t / "target.yaml").read_text(encoding="utf-8"))["knobs"]["EPHEMERIS_EPOCH_UTC"]["value"]).replace("T", " ") for t in ("jwst", "roman")]
TIME_EPOCHS = list(dict.fromkeys([*TIME_FIXTURE_UTC, *window_utc, *release_utc]))
SOFA = dr.sofa_scales(TIME_EPOCHS)
TIME_ROWS = []
for r in report.track(stage, list(SOFA.itertuples())):
    utc = dt.datetime.fromisoformat(r.utc).replace(tzinfo=dt.UTC)
    lsk_tdb_tt = dr.lsk_tdb_minus_tt(LSK, utc)
    # the draft contract of request 145 reads TDB as UTC plus the periodic term alone
    TIME_ROWS.append({"utc": r.utc, "tdb_iso_sofa": r.tdb_iso, "tai_minus_utc_sofa_s": r.tai_minus_utc_s, "tai_minus_utc_lsk_s": dr.lsk_delta_at(LSK, utc), "tt_minus_tai_sofa_s": r.tt_minus_tai_s, "tt_minus_tai_lsk_s": LSK["delta_t_a"],
                      "tdb_minus_tt_sofa_s": r.tdb_minus_tt_s, "tdb_minus_tt_lsk_s": lsk_tdb_tt, "tdb_minus_tt_difference_s": lsk_tdb_tt - r.tdb_minus_tt_s, "tdb_minus_utc_sofa_s": r.tdb_minus_utc_s, "request_145_error_s": lsk_tdb_tt - r.tdb_minus_utc_s})
TIMES = pd.DataFrame(TIME_ROWS)
back = WINDOW_UTC.tdb
TDB_ROUND_TRIP_S = float(np.abs(((back.jd1 - WINDOW_TDB.jd1) + (back.jd2 - WINDOW_TDB.jd2)) * dr.SECONDS_PER_DAY).max())
TIME_CSV = RUN.write_text(RUN.dir("interface") / "time_scales.csv", TIMES.to_csv(index=False), role="interface")
display(TIMES[["utc", "tai_minus_utc_sofa_s", "tai_minus_utc_lsk_s", "tdb_minus_tt_sofa_s", "tdb_minus_tt_difference_s", "request_145_error_s"]])
stage.done("MEASURED", epochs=len(TIMES), leap_mismatch=int((TIMES["tai_minus_utc_sofa_s"].round(6) != TIMES["tai_minus_utc_lsk_s"]).sum()), tdb_tt_max_s=f"{TIMES['tdb_minus_tt_difference_s'].abs().max():.3e}", request_145_error_s=f"{TIMES['request_145_error_s'].abs().max():.3f}", tdb_round_trip_s=f"{TDB_ROUND_TRIP_S:.2e}")

# %% [markdown]
# ## 10. Force Inventory, Controls & Error Budget
#
# ### 10.1 Force Inventory
#
# Every term's acceleration at every window and range, and the displacement it alone would make over each horizon if held: each body's differential gravity, the error of linearising it, the inspector's radiation pressure, the target's measured acceleration, their difference, and the Coriolis, centrifugal and Euler terms a rotating frame carries at the contract's top speed.

# %%
# tabulate every force term's magnitude and its displacement over each horizon
TEL.set_phase("budget")
stage = report.start("FORCE INVENTORY", windows=len(WINDOWS), ranges=RANGES_IN + list(OUT_RANGES_M))
INV_ROWS = []
for index, window in report.track(stage, list(enumerate(WINDOWS))):
    d = window.bodies_from_target(0.0)
    a_t = np.asarray([NG.iloc[index][f"a_ng_{a}_m_s2"] for a in "xyz"])
    w_r, w_dot, _ = dr.frame_rate_and_accel(lambda s, window=window: dr.rotating_axes(window, s), 0.0, RATE_STEP_S)
    for r in RANGES_IN + list(OUT_RANGES_M):
        u = d[window.sun_index] / np.linalg.norm(d[window.sun_index])
        rho = r * u
        terms = {f"gravity_{name}": float(np.linalg.norm(dr.differential_gravity(rho, d[k : k + 1], window.gm[k : k + 1]))) for k, name in enumerate(window.bodies)}
        terms["linearisation_error"] = float(np.linalg.norm(dr.differential_gravity(rho, d, window.gm) - dr.tidal_tensor(d, window.gm) @ rho))
        terms["inspector_radiation"] = float(np.linalg.norm(dr.cannonball(d[window.sun_index] - rho, K_SRP)))
        terms["target_measured"] = float(np.linalg.norm(a_t))
        terms["differential_non_gravitational"] = float(np.linalg.norm(dr.cannonball(d[window.sun_index] - rho, K_SRP) - a_t))
        terms["coriolis_at_top_speed"] = float(2.0 * np.linalg.norm(w_r) * V_MAX)
        terms["centrifugal"] = float(np.linalg.norm(w_r) ** 2 * r)
        terms["euler"] = float(np.linalg.norm(w_dot) * r)
        for term, value in terms.items():
            INV_ROWS.append({"window": index, "craft": window.craft, "range_m": r, "term": term, "acceleration_m_s2": value, **{f"displacement_{h:g}s_m": 0.5 * value * h**2 for h in HORIZONS_S}})
INVENTORY = pd.DataFrame(INV_ROWS)
INV_CSV = RUN.write_text(RUN.dir("interface") / "force_inventory.csv", INVENTORY.to_csv(index=False), role="interface")
display(INVENTORY[INVENTORY["range_m"] == contract_value(RANGE_IDS[1])].groupby(["craft", "term"])[["acceleration_m_s2", f"displacement_{HORIZONS_S[1]:g}s_m"]].max().unstack(0))
stage.done("MEASURED", rows=len(INVENTORY), terms=INVENTORY["term"].nunique())

# %% [markdown]
# ### 10.2 Simplified Models Scored
#
# Each simplified model a fast environment might use is scored against the reference with the bundle's scorer at the three horizons: the straight line, gravity alone, radiation pressure alone, linearised gravity, a rotating frame that drops its frame terms, the illustrative cannonball for the target in place of its measured acceleration, the other inspector coefficient, and the fixed-step schemes at the integration step and at the control period. Out-of-envelope cases are scored apart. These are findings about the environment, not acceptance criteria.

# %%
# score every simplified model against the reference at every horizon
stage = report.start("CONTROLS", horizons_s=HORIZONS_S, target_m=G3_POS_TARGET, target_m_s=G3_VEL_TARGET, percentile=PERCENTILE)


def frame_of(states: dict[str, np.ndarray], cases: list, t: np.ndarray, rows: np.ndarray | None = None) -> pd.DataFrame:
    """Stack per-case states into the scorer's table, optionally at a subset of sample rows."""
    return dr.trajectory_frame([c.case_id for c in cases], t, [states[c.case_id][rows] if rows is not None else states[c.case_id] for c in cases])


STRAIGHT = {c.case_id: np.hstack((np.asarray(c.rho0_m)[None] + T_EVAL[:, None] * np.asarray(c.v0_m_s)[None], np.repeat(np.asarray(c.v0_m_s)[None], len(T_EVAL), axis=0))) for c in FREE}
CONTROL_STATES = {"straight_line": STRAIGHT, **{label: {c.case_id: RESULTS[f"{label}|{c.case_id}"] for c in FREE} for label in ("srp_off", "gravity_off", "linear", "rotating_no_frame_terms", "illustrative_target", "cr_alternate")}}
SCORE_ROWS = []
for envelope in report.track(stage, (True, False)):
    picked = [c for c in FREE if CASE_META[c.case_id]["in_envelope"] == envelope]
    ref_frame = frame_of(REF, picked, T_EVAL)
    for label, states in CONTROL_STATES.items():
        cand = frame_of(states, picked, T_EVAL)
        for h in HORIZONS_S:
            s = dr.score(ref_frame, cand, horizon_s=h, position_target_m=G3_POS_TARGET, velocity_target_m_s=G3_VEL_TARGET, percentile=PERCENTILE)
            SCORE_ROWS.append({"model": label, "in_envelope": envelope, "horizon_s": h, **{k: v for k, v in s.items() if k not in ("per_case", "exceeded_cases")}, "exceeded": len(s["exceeded_cases"])})
    ladder_picked = [c for c in LADDER_CASES if CASE_META[c.case_id]["in_envelope"] == envelope]
    ref_ladder = frame_of(REF, ladder_picked, T_LADDER, sample)
    for scheme, step in (("symplectic_euler", DT_INTEGRATION_S), ("rk4", CONTROL_PERIOD_S), ("rk4", DT_INTEGRATION_S)):
        key = f"{scheme}@{step:g}"
        if key not in LADDER:
            continue
        idx = {c.case_id: j for j, c in enumerate(LADDER_CASES)}
        cand = dr.trajectory_frame([c.case_id for c in ladder_picked], T_LADDER, [LADDER[key][:, idx[c.case_id], :] for c in ladder_picked])
        for h in HORIZONS_S:
            s = dr.score(ref_ladder, cand, horizon_s=h, position_target_m=G3_POS_TARGET, velocity_target_m_s=G3_VEL_TARGET, percentile=PERCENTILE)
            SCORE_ROWS.append({"model": key, "in_envelope": envelope, "horizon_s": h, **{k: v for k, v in s.items() if k not in ("per_case", "exceeded_cases")}, "exceeded": len(s["exceeded_cases"])})
SELF = dr.score(frame_of(REF, FREE, T_EVAL), frame_of(REF, FREE, T_EVAL), horizon_s=HORIZON_MAX_S, position_target_m=G3_POS_TARGET, velocity_target_m_s=G3_VEL_TARGET, percentile=PERCENTILE)
SCORES = pd.DataFrame(SCORE_ROWS)
SCORES_CSV = RUN.write_text(RUN.dir("interface") / "control_scores.csv", SCORES.to_csv(index=False), role="interface")
display(SCORES[SCORES["in_envelope"]].pivot_table(index="model", columns="horizon_s", values="position_percentile_cases_m"))
stage.done("MEASURED", rows=len(SCORES), self_score_max_m=SELF["position_max_m"], failing_in_envelope=",".join(sorted(SCORES[SCORES["in_envelope"] & ~SCORES["passed"]]["model"].unique())))

# %% [markdown]
# ### 10.3 Error Budget
#
# Every line is a measurement of this run with its quantity, its bound where one applies, its kind and its cause.

# %%
# assemble the error budget from this run's measurements
in_env = SCORES[SCORES["in_envelope"]]


def control_at(model: str, horizon: float) -> float:
    """Return a control's percentile of per-case maxima inside the envelope at a horizon."""
    rows = in_env[(in_env["model"] == model) & np.isclose(in_env["horizon_s"], horizon)]
    return float(rows["position_percentile_cases_m"].iloc[0]) if len(rows) else float("nan")


H_NOM = HORIZONS_S[1]
misaligned_at_step = AT_STEP[~AT_STEP["edges_on_steps"]]["position_m"].max() if len(AT_STEP[~AT_STEP["edges_on_steps"]]) else float("nan")
BUDGET = pd.DataFrame([
    {"line": f"reference against its next tolerance rung, rtol {RTOL_LADDER[-2]:g}", "measured": CONVERGENCE["position_m"].max(), "units": "m", "bound": REF_TOL_M, "kind": "reference numerics", "cause": "integration tolerance", "horizon_s": HORIZON_MAX_S},
    {"line": "direct differencing in extended precision against the closed form", "measured": FORM_SUMMARY.loc["longdouble", "position_m"], "units": "m", "bound": REF_TOL_M, "kind": "independent formulation", "cause": "arithmetic of the gravity difference", "horizon_s": HORIZON_MAX_S},
    {"line": "rotating Sun-Earth frame with its frame terms against inertial", "measured": FORM_SUMMARY.loc["rotating", "position_m"], "units": "m", "bound": REF_TOL_M, "kind": "independent formulation", "cause": "frame-rate terms and their finite-difference rates", "horizon_s": HORIZON_MAX_S},
    {"line": "target and inspector propagated separately about the Sun", "measured": FORM_SUMMARY.loc["pair", "position_m"], "units": "m", "bound": PAIR_TOL_M, "kind": "independent formulation", "cause": f"double spacing at the heliocentric distance, {ULP_HELIO:.2e} m per value", "horizon_s": HORIZON_MAX_S},
    {"line": f"ephemeris knots every {DECIMATE_EVERY * WINDOW_STEP_S / 60:g} min in place of {WINDOW_STEP_S / 60:g}", "measured": FORM_SUMMARY.loc["decimated", "position_m"], "units": "m", "bound": REF_TOL_M, "kind": "ephemeris interpolation", "cause": "Hermite interpolation of the body offsets", "horizon_s": HORIZON_MAX_S},
    {"line": "gravity linearised about the target", "measured": control_at("linear", HORIZON_MAX_S), "units": "m", "bound": float("nan"), "kind": "omitted physics", "cause": "second-order tidal terms", "horizon_s": HORIZON_MAX_S},
    {"line": "differential gravity omitted", "measured": control_at("gravity_off", HORIZON_MAX_S), "units": "m", "bound": float("nan"), "kind": "omitted physics", "cause": "Sun, Earth, Moon and planet tidal terms", "horizon_s": HORIZON_MAX_S},
    {"line": "differential radiation pressure omitted, nominal horizon", "measured": control_at("srp_off", H_NOM), "units": "m", "bound": float("nan"), "kind": "omitted physics", "cause": "inspector cannonball minus the target's measured acceleration", "horizon_s": H_NOM},
    {"line": "differential radiation pressure omitted, longest horizon", "measured": control_at("srp_off", HORIZON_MAX_S), "units": "m", "bound": float("nan"), "kind": "omitted physics", "cause": "inspector cannonball minus the target's measured acceleration", "horizon_s": HORIZON_MAX_S},
    {"line": "target's illustrative cannonball in place of its measured acceleration", "measured": control_at("illustrative_target", HORIZON_MAX_S), "units": "m", "bound": float("nan"), "kind": "parameter knowledge", "cause": "target area, reflectivity and attitude unmodelled", "horizon_s": HORIZON_MAX_S},
    {"line": f"inspector coefficient {INSPECTOR_CR_ALTERNATE:g} in place of {INSPECTOR_CR:g}", "measured": control_at("cr_alternate", HORIZON_MAX_S), "units": "m", "bound": float("nan"), "kind": "parameter knowledge", "cause": "no measured optical property of the inspector", "horizon_s": HORIZON_MAX_S},
    {"line": "target measured acceleration spread, p95, held over the longest horizon", "measured": 0.5 * NG["spread_p95_m_s2"].max() * HORIZON_MAX_S**2, "units": "m", "bound": float("nan"), "kind": "parameter knowledge", "cause": "knot-to-knot scatter of the measured acceleration", "horizon_s": HORIZON_MAX_S},
    {"line": "rotating frame without its frame terms, nominal horizon", "measured": control_at("rotating_no_frame_terms", H_NOM), "units": "m", "bound": float("nan"), "kind": "adapter error", "cause": "Coriolis, centrifugal and Euler terms dropped", "horizon_s": H_NOM},
    {"line": "rotating frame without its frame terms, longest horizon", "measured": control_at("rotating_no_frame_terms", HORIZON_MAX_S), "units": "m", "bound": float("nan"), "kind": "adapter error", "cause": "Coriolis, centrifugal and Euler terms dropped", "horizon_s": HORIZON_MAX_S},
    {"line": "RK4 at the integration step, edges on step boundaries", "measured": AT_STEP_SMOOTH["position_m"].max() if len(AT_STEP_SMOOTH) else float("nan"), "units": "m", "bound": REF_TOL_M, "kind": "solver numerics", "cause": "fixed-step truncation and rounding", "horizon_s": HORIZON_MAX_S},
    {"line": "RK4 at the integration step, a burn edge inside a step", "measured": misaligned_at_step, "units": "m", "bound": float("nan"), "kind": "solver numerics", "cause": "thrust edge inside a step, first order", "horizon_s": HORIZON_MAX_S},
    {"line": "RK4 at the control period", "measured": control_at(f"rk4@{CONTROL_PERIOD_S:g}", HORIZON_MAX_S), "units": "m", "bound": float("nan"), "kind": "solver numerics", "cause": "thrust edges inside a step at the control period", "horizon_s": HORIZON_MAX_S},
    {"line": "semi-implicit Euler at the integration step", "measured": control_at(f"symplectic_euler@{DT_INTEGRATION_S:g}", HORIZON_MAX_S), "units": "m", "bound": float("nan"), "kind": "solver numerics", "cause": "first-order scheme", "horizon_s": HORIZON_MAX_S},
    {"line": "state round trip through the rotating, body and asset frames, position", "measured": RT_POS, "units": "m", "bound": TRANSFORM_POS_TOL, "kind": "software consistency", "cause": "rotations and origin shifts about the target", "horizon_s": np.nan},
    {"line": "state round trip through the L2-centred rotating frame, position", "measured": RT_L2, "units": "m", "bound": RT_L2_BAR, "kind": "double-precision floor", "cause": "path through heliocentric magnitudes", "horizon_s": np.nan},
    {"line": "state round trip through every frame, velocity", "measured": RT_VEL, "units": "m/s", "bound": TRANSFORM_VEL_TOL, "kind": "software consistency", "cause": "frame-rate terms", "horizon_s": np.nan},
    {"line": "carried velocity against the derivative of carried position", "measured": VELOCITY["with_rate_term_m_s"].max(), "units": "m/s", "bound": TRANSFORM_VEL_TOL, "kind": "software consistency", "cause": "frame-rate term in the velocity transform", "horizon_s": np.nan},
    {"line": "the same without the frame-rate term", "measured": VELOCITY["without_rate_term_m_s"].max(), "units": "m/s", "bound": float("nan"), "kind": "adapter error", "cause": "frame-rate term dropped", "horizon_s": np.nan},
    {"line": "TDB minus TT, NAIF kernel formula against SOFA", "measured": TIMES["tdb_minus_tt_difference_s"].abs().max(), "units": "s", "bound": TIMESTAMP_TOL_S, "kind": "time scale", "cause": "the kernel's two-term periodic series", "horizon_s": np.nan},
    {"line": "the periodic term applied to UTC, as the draft contract of request 145 wrote it", "measured": TIMES["request_145_error_s"].abs().max(), "units": "s", "bound": TIMESTAMP_TOL_S, "kind": "time scale", "cause": "leap seconds and the TT offset dropped", "horizon_s": np.nan},
    {"line": "torque-free rates against the closed form", "measured": ATTITUDE.loc[ATTITUDE["fixture"].str.startswith("torque_free"), "omega_error_rad_s"].max(), "units": "rad/s", "bound": OMEGA_TOL, "kind": "attitude reference", "cause": "integration tolerance", "horizon_s": HORIZON_MAX_S},
    {"line": "burn speed change against the rocket equation", "measured": BURN_TABLE["delta_v_error_fraction"].max(), "units": "fraction", "bound": FORCE_FIXTURE_TOL, "kind": "burn reference", "cause": "integration tolerance and tidal nonlinearity", "horizon_s": HORIZON_MAX_S},
])
BUDGET["within"] = BUDGET.apply(lambda r: bool(r["measured"] <= r["bound"]) if np.isfinite(r["bound"]) else None, axis=1)
BUDGET_CSV = RUN.write_text(RUN.dir("interface") / "error_budget.csv", BUDGET.to_csv(index=False), role="interface")
display(BUDGET)
print(f"[BUDGET] lines={len(BUDGET)} within={int((BUDGET['within'] == True).sum())} unbounded={int(BUDGET['within'].isna().sum())} csv={BUDGET_CSV}")  # noqa: E712

# %% [markdown]
# ### 10.4 Controls And Budget, Seen
#
# The percentile of per-case maxima of every simplified model inside the envelope against horizon with the G3 target, and every bounded budget line as measured over bound.

# %%
# plot the control scores against horizon and the bounded budget lines
print(f"[FIGURE budget start] models={SCORES['model'].nunique()} lines={len(BUDGET)}")
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for model, group in in_env.groupby("model"):
    axes[0].plot(group["horizon_s"], np.maximum(group["position_percentile_cases_m"], 1e-15), marker="o", label=model)
axes[0].axhline(G3_POS_TARGET, color="#ff6b6b", lw=1, label="G3 position target")
axes[0].set_yscale("log")
axes[0].set_xlabel("horizon, s")
axes[0].set_title(f"Simplified models inside the envelope, p{PERCENTILE:g} of per-case worst position error, m", fontsize=9)
axes[0].legend(fontsize=6)
bounded = BUDGET[np.isfinite(BUDGET["bound"]) & (BUDGET["bound"] > 0)]
ratio = np.maximum(bounded["measured"] / bounded["bound"], 1e-12)
axes[1].barh(bounded["line"], ratio, color=[figures.ACCENT if r <= 1 else "#ff6b6b" for r in ratio])
axes[1].axvline(1.0, color="#e8e8e8", lw=1)
axes[1].set_xscale("log")
axes[1].invert_yaxis()
axes[1].tick_params(axis="y", labelsize=6)
axes[1].set_xlabel("measured over bound")
fig.tight_layout()
FIGURE_BUDGET = figures.publish(fig, RUN.dir("figures") / "controls_and_budget.png", subject="simplified-model scores against horizon and the bounded error budget lines", sidecar={"scores": in_env.to_dict(orient="records"), "budget": BUDGET.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[FIGURE budget] path={FIGURE_BUDGET}")

# %% [markdown]
# ## 11. Acceptance & Close-Out
#
# ### 11.1 Acceptance

# %%
# record every acceptance criterion from this run's measurements
TEL.set_phase("acceptance")
stage = report.start("ACCEPTANCE", criteria=10)
torque_free = ATTITUDE[ATTITUDE["fixture"].str.startswith("torque_free")]
constant = ATTITUDE[ATTITUDE["fixture"].str.startswith("constant_torque")]
fd_pos = FORMS[FORMS["kind"].isin(["longdouble", "rotating", "decimated"])]["position_m"].max()
ACCEPT.record("DR-01", f"Every case's reference agrees with its next tolerance rung over the whole {HORIZON_MAX_S:g} s horizon to the plan's position bar", passed=bool(CONVERGENCE["position_m"].max() <= REF_TOL_M and CONVERGENCE["velocity_m_s"].max() <= REF_TOL_M_S), measured=f"cases={CONVERGENCE['case_id'].nunique()} position_max_m={CONVERGENCE['position_m'].max():.3e} velocity_max_m_s={CONVERGENCE['velocity_m_s'].max():.3e}", evidence=str(CASE_CSV))
ACCEPT.record("DR-02", "Extended-precision differencing, the rotating frame with its terms and the hourly ephemeris grid agree with the reference to the position bar, and the sun-centred pair to one percent of the G3 target", passed=bool(fd_pos <= REF_TOL_M and FORM_SUMMARY.loc["pair", "position_m"] <= PAIR_TOL_M), measured=" ".join(f"{k}_m={v:.3e}" for k, v in FORM_SUMMARY["position_m"].items()) + f" pair_tol_m={PAIR_TOL_M:g}", evidence=str(BUDGET_CSV))
ACCEPT.record("DR-03", "RK4 at the contract's integration step reproduces the reference to the position bar wherever forcing edges fall on steps, and every rung of every scheme stays inside its first-order edge bound", passed=bool(len(AT_STEP_SMOOTH) > 0 and AT_STEP_SMOOTH["position_m"].max() <= REF_TOL_M and LADDER_ERR["within_bound"].all()), measured=f"rk4_at_{DT_INTEGRATION_S:g}s_aligned_max_m={AT_STEP_SMOOTH['position_m'].max() if len(AT_STEP_SMOOTH) else float('nan'):.3e} misaligned_max_m={misaligned_at_step:.3e} rows_within_bound={int(LADDER_ERR['within_bound'].sum())}/{len(LADDER_ERR)} backend={BACKEND}", evidence=str(LADDER_CSV))
ACCEPT.record("DR-04", "With every force off the propagator reproduces the straight line, and a state at rest stays exactly at rest", passed=bool(LIMITS["straight_line_m"].max() <= STRAIGHT_LINE_TOL_M and ZERO_MAX == 0.0), measured=f"straight_line_max_m={LIMITS['straight_line_m'].max():.3e} zero_input_max={ZERO_MAX}", evidence=str(CASE_CSV))
ACCEPT.record("DR-05", "Every burn from the actual lever arms has no torque, and its speed change follows the rocket equation within the plan's one percent fixture bar", passed=bool(len(BURN_TABLE) > 0 and BURN_TABLE["delta_v_error_fraction"].max() <= FORCE_FIXTURE_TOL and ALLOCATIONS.loc[ALLOCATIONS["feasible"], "torque_residual_nm"].max() <= ALLOCATION_TORQUE_TOL), measured=f"burns={len(BURN_TABLE)} dv_error_max={BURN_TABLE['delta_v_error_fraction'].max():.3e} position_error_max_m={BURN_TABLE['position_error_m'].max():.3e} torque_max_nm={ALLOCATIONS.loc[ALLOCATIONS['feasible'], 'torque_residual_nm'].max():.2e} feasible_axes={int(ALLOCATIONS['feasible'].sum())}/{len(ALLOCATIONS)}", evidence=str(BURN_CSV))
ACCEPT.record("DR-06", "Torque-free rotation follows the closed form with energy and momentum conserved, constant torque spins up and turns as analytic within the fixture and rotation bars, inertial torque changes momentum exactly, and a pure spin follows its quaternion", passed=bool(torque_free["omega_error_rad_s"].max() <= OMEGA_TOL and torque_free["energy_drift"].max() <= CONSERVATION_TOL and torque_free["momentum_drift"].max() <= CONSERVATION_TOL and constant["omega_change_error_fraction"].max() <= FORCE_FIXTURE_TOL and constant["angle_error_rad"].max() <= ROTATION_TOL_RAD and ATTITUDE.loc[ATTITUDE["fixture"] == "inertial_torque_momentum_theorem", "momentum_drift"].max() <= CONSERVATION_TOL and ATTITUDE.loc[ATTITUDE["fixture"] == "pure_spin_kinematics", "angle_error_rad"].max() <= ROTATION_TOL_RAD), measured=f"omega_max={torque_free['omega_error_rad_s'].max():.2e} energy_max={torque_free['energy_drift'].max():.1e} momentum_max={ATTITUDE['momentum_drift'].max():.1e} angle_max_rad={ATTITUDE['angle_error_rad'].max():.1e}", evidence=str(ATTITUDE_CSV))
ACCEPT.record("DR-07", "Every state round-trips through the rotating, body and asset frames to the position and velocity bars and through the L2 frame at the heliocentric double floor, and carried velocities equal the derivative of carried positions", passed=bool(RT_POS <= TRANSFORM_POS_TOL and RT_VEL <= TRANSFORM_VEL_TOL and RT_L2 <= RT_L2_BAR and VELOCITY["with_rate_term_m_s"].max() <= TRANSFORM_VEL_TOL), measured=f"round_trip_m={RT_POS:.2e} round_trip_m_s={RT_VEL:.2e} l2_m={RT_L2:.2e} l2_bar_m={RT_L2_BAR:.2e} derivative_m_s={VELOCITY['with_rate_term_m_s'].max():.2e} without_rate_term_m_s={VELOCITY['without_rate_term_m_s'].max():.2e}", evidence=str(RT_CSV))
ACCEPT.record("DR-08", "SOFA and the NAIF kernel agree on every leap-second count and the TT offset, the kernel's TDB formula agrees inside the timestamp tolerance, and window epochs round-trip through UTC", passed=bool((TIMES["tai_minus_utc_sofa_s"].round(6) == TIMES["tai_minus_utc_lsk_s"]).all() and np.allclose(TIMES["tt_minus_tai_sofa_s"], TIMES["tt_minus_tai_lsk_s"], atol=1e-6) and TIMES["tdb_minus_tt_difference_s"].abs().max() <= TIMESTAMP_TOL_S and TDB_ROUND_TRIP_S <= 1e-6), measured=f"epochs={len(TIMES)} tdb_tt_max_s={TIMES['tdb_minus_tt_difference_s'].abs().max():.2e} tolerance_s={TIMESTAMP_TOL_S:g} round_trip_s={TDB_ROUND_TRIP_S:.1e} request_145_error_s={TIMES['request_145_error_s'].abs().max():.3f}", evidence=str(TIME_CSV))
ACCEPT.record("DR-09", "In every window the point-mass model explains the target's measured acceleration to PV-01's fraction, and what is left points away from the Sun inside PV-01's angle and band", passed=bool(NG["fraction_of_gravity_median"].max() <= RESIDUAL_FRACTION_MAX and NG["antisun_angle_median_deg"].max() <= RESIDUAL_ANGLE_MAX_DEG and NG["ratio_to_illustrative"].between(*RESIDUAL_BAND).all()), measured=f"windows={len(NG)} fraction_max={NG['fraction_of_gravity_median'].max():.2e} angle_max_deg={NG['antisun_angle_median_deg'].max():.2f} ratio={NG['ratio_to_illustrative'].min():.2f}..{NG['ratio_to_illustrative'].max():.2f}", evidence=str(NG_CSV))
ACCEPT.record("DR-10", "Every case carries reference samples at the capture cadence over the whole horizon, the scorer returns zero for the reference against itself, and every budget line is measured", passed=bool(all(REF[c.case_id].shape == (len(T_EVAL), 7) and np.isfinite(REF[c.case_id]).all() for c in CASES) and SELF["position_max_m"] == 0.0 and SELF["passed"] and BUDGET["measured"].notna().all()), measured=f"cases={len(CASES)} samples_per_case={len(T_EVAL)} self_score_m={SELF['position_max_m']} budget_lines={len(BUDGET)}", evidence=str(SCORES_CSV))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 11.2 Acceptance Figure

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPT.criteria))
table = ACCEPT.frame()
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(12, max(2.8, 0.62 * len(table))))
ax.barh(table["id"], [1] * len(table), color=[palette[v] for v in table["verdict"]])
for position, (_, row) in enumerate(table.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:96]}", va="center", fontsize=7, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{EXPERIMENT} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every acceptance criterion of this stage", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 11.3 Bundle Interface
#
# The delivered reference carries every case at the capture cadence in inertial, rotating and target-body axes with its mass; the window table carries every knot of every body so a solver rebuilds the same environment; the contract file states the conventions, the columns and the scoring rule. Every interface file is mirrored into the attempt interface tree beside the raw Horizons manifest and verified byte for byte.

# %%
# write the reference trajectories, the window table and the fixture contract, then mirror the interface
stage = report.start("INTERFACE", run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR)
blocks = []
for c in CASES:
    y = REF[c.case_id]
    block = pd.DataFrame(y[:, :6], columns=[f"rho_{a}_m" for a in "xyz"] + [f"v_{a}_m_s" for a in "xyz"])
    rot = dr.carry_series(SERIES[c.window], y, "rotating")
    body = dr.carry_series(SERIES[c.window], y, "body")
    for prefix, values in (("rot", rot), ("body", body)):
        for k, a in enumerate("xyz"):
            block[f"rho_{prefix}_{a}_m"] = values[:, k]
            block[f"v_{prefix}_{a}_m_s"] = values[:, 3 + k]
    block.insert(0, "t_s", T_EVAL)
    block.insert(0, "case_id", c.case_id)
    block["mass_kg"] = y[:, 6]
    blocks.append(block)
REFERENCE_TABLE = pd.concat(blocks, ignore_index=True)
REFERENCE_PARQUET = RUN.dir("interface") / "reference_trajectories.parquet"
REFERENCE_TABLE.to_parquet(REFERENCE_PARQUET, index=False, compression="zstd")
RUN.register(REFERENCE_PARQUET, role="interface")
window_blocks = []
for index, window in enumerate(WINDOWS):
    for k, name in enumerate(window.bodies):
        frame = pd.DataFrame({"window": index, "craft": window.craft, "epoch_tdb": str(EPOCHS.iloc[index]["epoch_tdb"]), "body": name, "gm_m3_s2": window.gm[k], "t_s": window.t_knots_s})
        for j, a in enumerate("xyz"):
            frame[f"{a}_sun_m"] = window.body_pos[k][:, j]
            frame[f"v{a}_sun_m_s"] = window.body_vel[k][:, j]
        window_blocks.append(frame)
    frame = pd.DataFrame({"window": index, "craft": window.craft, "epoch_tdb": str(EPOCHS.iloc[index]["epoch_tdb"]), "body": "target", "gm_m3_s2": 0.0, "t_s": window.t_knots_s})
    for j, a in enumerate("xyz"):
        frame[f"{a}_sun_m"] = window.target_pos[:, j]
        frame[f"v{a}_sun_m_s"] = window.target_vel[:, j]
    window_blocks.append(frame)
WINDOW_PARQUET = RUN.dir("interface") / "window_states.parquet"
pd.concat(window_blocks, ignore_index=True).to_parquet(WINDOW_PARQUET, index=False, compression="zstd")
RUN.register(WINDOW_PARQUET, role="interface")
CONTRACT_DOC = {"schema": "dt-dynamics-reference-v1", "task_card": "G1-22", "handoff": "H-02", "conventions": FRAME_GRAPH["conventions"], "relative_state": "inspector centre of mass about the target's, J2000 mean ecliptic axes unless a column names another frame",
                "frames": {"rot": "rotating Sun-Earth frame, columns radial Sun to Earth, along-track and orbit normal, velocity with the frame-rate term", "body": "target body frame of the constructed attitude, +Z boresight at the fixed target, +X sunward transverse, velocity with the frame-rate term"},
                "time": "seconds from each window epoch, TDB; window epochs in fixture_cases.csv", "force_model": {"gravity": list(WINDOWS[0].bodies), "gravity_form": "closed-form difference -mu (f(q) d + rho) / (|d|^3 (1 + f(q)))", "inspector_radiation": f"cannonball, C_R {INSPECTOR_CR:g}, area {AREA_M2:.4f} m^2, mass {MASS0:.4f} kg", "target_non_gravitational": "the median measured from the target's own Horizons track in each window", "thrust": "held inertially, mass flow at the exhaust speed"},
                "scoring": {"function": "dtlib.dynamicsreference.score", "position_target_m": G3_POS_TARGET, "velocity_target_m_s": G3_VEL_TARGET, "percentile": PERCENTILE, "basis": "percentile of per-case worst errors over the horizon; the percentile over samples, the maxima and every exceeded case are reported beside it", "horizons_s": HORIZONS_S, "in_envelope_ranges_m": RANGES_IN, "out_of_envelope_ranges_m": list(OUT_RANGES_M)},
                "inputs": {name: {"path": str(path), "sha256": INPUT_DIGESTS[name]} for name, path in INPUT_PATHS.items()}, "run": {"run_id": RUN.run_id, "attempt": ATTEMPT["attempt_id"], "code_commit": GIT["commit"]}}
CONTRACT_JSON = RUN.write_json(RUN.dir("interface") / "fixture_contract.json", CONTRACT_DOC, role="interface")
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
PUBLISHED_ROWS = []
for source in report.track(stage, [*sorted(RUN.dir("interface").glob("*")), RAW_MANIFEST, ACCEPTANCE_PATH], total=len(list(RUN.dir("interface").glob("*"))) + 2):
    destination = INTERFACE_DIR / source.name
    destination.write_bytes(source.read_bytes())
    if run.sha256_file(destination) != run.sha256_file(source):
        raise RuntimeError(f"{destination} does not match {source}")
    PUBLISHED_ROWS.append({"artifact": source.name, "bytes": source.stat().st_size, "sha256": run.sha256_file(source)[:16]})
PUBLISHED = pd.DataFrame(PUBLISHED_ROWS)
display(PUBLISHED)
stage.done("MEASURED", files=len(PUBLISHED), reference_rows=len(REFERENCE_TABLE), reference_mib=f"{REFERENCE_PARQUET.stat().st_size / 2**20:.1f}")

# %% [markdown]
# ### 11.4 Run Manifest, Compute & Summary

# %%
# write the artifact manifest, stop sampling, and close the run
stage = report.start("MANIFEST OUT", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), manifest=MANIFEST_OUT.name)
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="the notebook completed inside one sampling interval")
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", perf.phase_table(COMPUTE).to_csv(index=False), role="table")
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()))
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "run_mode": K.run_mode, "attempt": ATTEMPT["attempt_id"], "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "windows": len(WINDOWS), "cases": len(CASES), "jobs": len(JOBS), "workers_effective": WORKERS_EFFECTIVE,
           "ladder_backend": BACKEND, "probe": {k: v for k, v in PROBE.items() if not isinstance(v, np.ndarray)}, "device": DEVICE, "inputs": INPUT_DIGESTS, "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([{k: v for k, v in SUMMARY.items() if not isinstance(v, dict)}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 11.5 Feeds Into
#
# The reference trajectories, window table, case table, ladder errors, burn and attitude fixtures, canonical test state, time scales, force inventory, control scores and error budget are the G1-22 October 2 fixture results for Haibin Zhang's G3-05 solver comparison and Chi Chun Siu's G2-03 sensor fixtures under H-02. A fast solver scores itself with `dtlib.dynamicsreference.score` against `reference_trajectories.parquet` at the three horizons, inside and outside the envelope apart.
