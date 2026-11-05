# %% [markdown]
# # Force Attitude Dynamics V1
#
# Inspector physics study, experiment `force_attitude_dynamics_v1`, protocol `research/studies/inspector_physics/protocols/force_attitude_dynamics_v1.md`.
#
# The flight stages replay Horizons states; this experiment makes the dynamics predictive. Four measured fronts from the physics guide's sections 3, 6, and 11: a heliocentric propagation with Sun, Earth, and Moon gravity plus indirect terms scored against a held-out Horizons arc, with and without radiation pressure; the faceted radiation-pressure force and torque on the labeled massed meshes about the calibrated centre of mass; PhysX attitude gates with the calibrated inertia tensor inside the pinned container; and a wheel-and-slew study whose controller must keep the sun inside the science elongation window while momentum exchange balances exactly.
#
# One section needs a GPU: the PhysX attitude session. Everything else is host-side numerics against published tables and the promoted calibration.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Ephemerides & Initial State](#3-ephemerides--initial-state)
# - [4. Predictive Propagation](#4-predictive-propagation)
# - [5. Faceted Radiation Pressure](#5-faceted-radiation-pressure)
# - [6. PhysX Attitude Suite](#6-physx-attitude-suite)
# - [7. Wheels & Slew](#7-wheels--slew)
# - [8. Acceptance & Close-Out](#8-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

import dtlib
from dtlib import (
    acceptance,
    allocation,
    config,
    container,
    dynamics,
    figures,
    flightstate,
    kitcontract,
    missionframes,
    mlflow_run,
    perf,
    renderstage,
    report,
    run,
    telemetry,
)

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "force_attitude_dynamics_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation, Attempt Binding & Seed

# %%
# read the granted allocation, bind the attempt, and seed
GRANTED = allocation.detect()
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"][:16], "seed": run.PROJECT_SEED, "commit": GIT["commit"][:12]}]).T.rename(columns={0: "value"}))
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], job=GRANTED.job_id or "absent", budget_mib=GRANTED.budget_mib, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()))

# %% [markdown]
# ## 2. Parameters

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
EPHEMERIS_DIR = K("EPHEMERIS_DIR", "/data/shared/raw/jwst_ephemeris", config.as_path)
CALIBRATION_JSON = K("CALIBRATION_JSON_JWST", "data/calibration/mission_frames_jwst.json", PKG_PATH)
FD_FLIGHT_STAGE = K("FD_FLIGHT_STAGE", "/data/shared/assets/digital_twin/flight_stages/versions/v1/flight_stage_jwst_epoch.usda", config.as_path)
SCENE_PACKAGE = K("SCENE_PACKAGE_JWST", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/jwst_inspect_scene_v1_1.usda", config.as_path)

HORIZONS_API_URL = K("HORIZONS_API_URL", "https://ssd.jpl.nasa.gov/api/horizons.api")
HORIZONS_TIMEOUT_S = K("HORIZONS_TIMEOUT_S", 120.0, float, units="s")
MOON_HORIZONS_ID = K("MOON_HORIZONS_ID", "301")
EARTH_CENTER_ID = K("EARTH_CENTER_ID", "500@399")
AU_M = K("AU_M", 149597870700.0, float, units="m", note="IAU 2012 definition")
FD_PROP_START_TDB = K("FD_PROP_START_TDB", "2026-08-01 00:00:00")
FD_PROP_DAYS = K("FD_PROP_DAYS", 30.0, float, units="day", test=K("FD_PROP_DAYS_TEST", 5.0, float))
GM_SUN = K("GM_SUN_M3_S2", 1.32712440041279419e20, float, note="DE440, Park et al. 2021, AJ 161 105")
GM_EARTH = K("GM_EARTH_M3_S2", 3.98600435507e14, float, note="DE440")
GM_MOON = K("GM_MOON_M3_S2", 4.902800118e12, float, note="DE440")
FD_PROP_RTOL = K("FD_PROP_RTOL", 1e-12, float)
FD_PROP_ATOL_POS_M = K("FD_PROP_ATOL_POS_M", 1.0, float, units="m")
FD_PROP_ATOL_VEL_M_S = K("FD_PROP_ATOL_VEL_M_S", 1e-6, float, units="m/s")
FD_PROP_MAX_STEP_S = K("FD_PROP_MAX_STEP_S", 21600.0, float, units="s")
FD_RESIDUAL_MAX_KM = K("FD_RESIDUAL_MAX_KM", 2000.0, float, units="km")
FD_SRP_CR = K("FD_SRP_CR", 1.3, float, note="assumed reflective-spacecraft cannonball coefficient pending a fitted estimate")
FD_SRP_AREA_M2 = K("FD_SRP_AREA_M2", 280.0, float, units="m2", note="illuminated-area scale from the measured shield extent in the mission-frames artifact")
FD_SOLAR_CONSTANT_W_M2 = K("FD_SOLAR_CONSTANT_W_M2", 1361.0, float, units="W/m2", note="IAU 2015 B3")
FD_FACET_SPECULAR = K("FD_FACET_SPECULAR", 0.3, float, units="fraction", note="assumed pending measured momentum coefficients")
FD_FACET_DIFFUSE = K("FD_FACET_DIFFUSE", 0.3, float, units="fraction")
FD_FACET_ACCEL_BAND = (K("FD_FACET_ACCEL_BAND_LOW_M_S2", 1e-8, float, units="m/s2"), K("FD_FACET_ACCEL_BAND_HIGH_M_S2", 1e-6, float, units="m/s2"))
FD_FACET_ANTISUN_MIN = K("FD_FACET_ANTISUN_MIN", 0.9, float)

AT_STEPS = K("AT_STEPS", 600, int, test=K("AT_STEPS_TEST", 120, int))
AT_DT_S = K("AT_DT_S", 1.0 / 60.0, float, units="s")
AT_FORCE_N = K("AT_FORCE_N", 50.0, float, units="N")
AT_COUPLE_FORCE_N = K("AT_COUPLE_FORCE_N", 25.0, float, units="N")
AT_COUPLE_ARM_M = K("AT_COUPLE_ARM_M", 3.0, float, units="m")
AT_OMEGA0_DEG_S = K("AT_OMEGA0_DEG_S", "1.0,0.4,-0.7")
AT_DV_TOL_FRACTION = K("AT_DV_TOL_FRACTION", 1e-3, float, units="fraction")
AT_SPIN_TOL_RAD_S = K("AT_SPIN_TOL_RAD_S", 1e-6, float, units="rad/s")
AT_ALPHA_TOL_FRACTION = K("AT_ALPHA_TOL_FRACTION", 5e-3, float, units="fraction")
AT_MOMENTUM_TOL_FRACTION = K("AT_MOMENTUM_TOL_FRACTION", 1e-3, float, units="fraction")
AT_REQUIRED_MIB = K("AT_REQUIRED_MIB", 11602, int, units="MiB")
AT_TIMEOUT_S = K("AT_TIMEOUT_S", 3600.0, float, units="s")
AT_LADDER_RATES_HZ = [int(v) for v in str(K("AT_LADDER_RATES_HZ", "120,240,480", note="physics rates declared on the session's physics scene, each a rung of the step ladder")).split(",") if v.strip()]
AT_LADDER_WORKERS = K("AT_LADDER_WORKERS", 3, int, note="concurrent PhysX sessions, one per rung")
AT_G123_BAR_FRACTION = K("AT_G123_BAR_FRACTION", 0.01, float, units="fraction", note="G1-23 constant-force and constant-torque fixture bar on the nonzero velocity and angular-velocity change")

WHEEL_INERTIA_KG_M2 = K("WHEEL_INERTIA_KG_M2", 0.15, float, units="kg m2")
WHEEL_MAX_TORQUE_NM = K("WHEEL_MAX_TORQUE_NM", 0.2, float, units="N m")
SLEW_KP = K("SLEW_KP", 80.0, float)
SLEW_KD = K("SLEW_KD", 4000.0, float)
SLEW_DT_S = K("SLEW_DT_S", 0.25, float, units="s")
SLEW_MAX_STEPS = K("SLEW_MAX_STEPS", 40000, int, test=K("SLEW_MAX_STEPS_TEST", 4000, int))
SLEW_POINTING_TOL_DEG = K("SLEW_POINTING_TOL_DEG", 0.05, float, units="deg")
SLEW_RATE_TOL_RAD_S = K("SLEW_RATE_TOL_RAD_S", 1e-5, float, units="rad/s")
SLEW_MOMENTUM_TOL_FRACTION = K("SLEW_MOMENTUM_TOL_FRACTION", 1e-5, float, units="fraction")
SLEW_ELONGATION_MARGIN_DEG = K("SLEW_ELONGATION_MARGIN_DEG", 0.5, float, units="deg")
ELONGATION_WINDOW = (K("JWST_ELONGATION_MIN_DEG", 85.0, float, units="deg"), K("JWST_ELONGATION_MAX_DEG", 135.0, float, units="deg"))
TARGET_RA_DEG = K("TARGET_RA_DEG", 270.0, float, units="deg")
TARGET_DEC_DEG = K("TARGET_DEC_DEG", 66.5607206, float, units="deg", note="north ecliptic pole")
OBLIQUITY_J2000_DEG = K("OBLIQUITY_J2000_DEG", 23.4392794444, float, units="deg", note="IAU 2006 obliquity at J2000")

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
AT_EXPOSURE_TIME_S = K("AT_EXPOSURE_TIME_S", 0.02, float, units="s", note="contract completeness only; the physics session renders nothing")

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %% [markdown]
# ### 2.1 Run Directory, Calibration & Telemetry

# %%
# open the run tree, load the promoted calibration, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("physx", "raw"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
CALIBRATION = json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))
INERTIA = np.array(CALIBRATION["inertia_kg_m2"])
MASS_KG = float(CALIBRATION["mass_kg"])
print(f"calibration {CALIBRATION_JSON.name}: mass {MASS_KG:.1f} kg, inertia diagonal {np.diag(INERTIA).round(0).tolist()} kg m2, produced by {CALIBRATION['produced_by']['run_id']}")
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, mass_kg=MASS_KG, mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Ephemerides & Initial State
#
# ### 3.1 Load The Published Tables & Fetch The Moon
#
# The published JWST tables give the heliocentric spacecraft arc and, by differencing the two centres, the heliocentric Earth; a geocentric Moon fetch completes the perturber set. All three become cubic Hermite interpolants over positions and velocities.

# %%
# load the published tables, fetch the moon, and build the interpolants
TEL.set_phase("ephemerides")
stage = report.start("EPHEMERIDES", directory=EPHEMERIS_DIR)
sun_candidates = sorted(EPHEMERIS_DIR.glob("*sun*.csv"))
earth_candidates = sorted(EPHEMERIS_DIR.glob("*earth*.csv"))
if not sun_candidates or not earth_candidates:
    raise FileNotFoundError(f"expected sun-centered and earth-centered CSVs under {EPHEMERIS_DIR}")
SUN_FRAME = flightstate.load_horizons_csv(sun_candidates[0])
EARTH_FRAME = flightstate.load_horizons_csv(earth_candidates[0])
TIMESTAMPS = SUN_FRAME["datetime_tdb"]
MOON_FRAME = flightstate.fetch_horizons_vectors(
    api_url=HORIZONS_API_URL,
    command=MOON_HORIZONS_ID,
    center=EARTH_CENTER_ID,
    start_tdb=TIMESTAMPS.iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
    stop_tdb=TIMESTAMPS.iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
    step="6h",
    dataset="moon_earth_dynamics",
    out_csv=RUN.dir("raw") / "moon_earth.csv",
    raw_dir=RUN.dir("raw"),
    manifest_csv=RUN.dir("raw") / "manifest.csv",
    timeout_s=HORIZONS_TIMEOUT_S,
)
JD = SUN_FRAME["datetime_jd"].to_numpy()
if not np.allclose(JD, EARTH_FRAME["datetime_jd"].to_numpy(), rtol=0.0, atol=1e-9) or not np.allclose(JD, MOON_FRAME["datetime_jd"].to_numpy(), rtol=0.0, atol=1e-9):
    raise ValueError("ephemeris grids disagree; the tables must share the six-hour TDB grid")
SECONDS = dynamics.SECONDS_PER_DAY
AXES = ["x", "y", "z"]
VAXES = ["vx", "vy", "vz"]
# Heliocentric spacecraft states straight from the sun-centred table; Earth by differencing the two centres; Moon geocentric plus Earth.
SC_POS_M = SUN_FRAME[AXES].to_numpy() * AU_M
SC_VEL_M_S = SUN_FRAME[VAXES].to_numpy() * AU_M / SECONDS
EARTH_POS_M = (SUN_FRAME[AXES].to_numpy() - EARTH_FRAME[AXES].to_numpy()) * AU_M
EARTH_VEL_M_S = (SUN_FRAME[VAXES].to_numpy() - EARTH_FRAME[VAXES].to_numpy()) * AU_M / SECONDS
MOON_POS_M = EARTH_POS_M + MOON_FRAME[AXES].to_numpy() * AU_M
MOON_VEL_M_S = EARTH_VEL_M_S + MOON_FRAME[VAXES].to_numpy() * AU_M / SECONDS
EARTH_EPH = dynamics.HermiteEphemeris(JD, EARTH_POS_M, EARTH_VEL_M_S)
MOON_EPH = dynamics.HermiteEphemeris(JD, MOON_POS_M, MOON_VEL_M_S)
stage.step(rows=len(JD), earth_range_au=float(np.linalg.norm(EARTH_POS_M, axis=1).mean() / AU_M), moon_geocentric_km=float(np.linalg.norm(MOON_FRAME[AXES].to_numpy() * AU_M, axis=1).mean() / 1e3))

# The held-out window starts on the nearest grid row; everything after it is truth only.
offsets_s = (TIMESTAMPS - pd.Timestamp(FD_PROP_START_TDB)).dt.total_seconds().to_numpy()
START_INDEX = int(np.argmin(np.abs(offsets_s)))
if abs(offsets_s[START_INDEX]) > (JD[1] - JD[0]) * SECONDS / 2:
    raise ValueError(f"start epoch {FD_PROP_START_TDB} lies outside the table coverage")
WINDOW_ROWS = int(round(FD_PROP_DAYS / (JD[1] - JD[0])))
if len(JD) <= START_INDEX + WINDOW_ROWS:
    raise ValueError(f"the held-out window {FD_PROP_DAYS} days from row {START_INDEX} runs past the table end {len(JD)}")
T0_S = float((JD[START_INDEX] - JD[0]) * SECONDS)
STATE0 = np.concatenate((SC_POS_M[START_INDEX], SC_VEL_M_S[START_INDEX]))
TRUTH_TIMES_S = (JD[START_INDEX:START_INDEX + WINDOW_ROWS + 1] - JD[0]) * SECONDS
TRUTH_POS_M = SC_POS_M[START_INDEX:START_INDEX + WINDOW_ROWS + 1]
print(f"held-out arc: start {TIMESTAMPS.iloc[START_INDEX]} for {FD_PROP_DAYS} days, {WINDOW_ROWS} grid rows, |r0| = {np.linalg.norm(STATE0[:3]) / AU_M:.6f} au, |v0| = {np.linalg.norm(STATE0[3:]):.1f} m/s")
stage.done("MEASURED", start=str(TIMESTAMPS.iloc[START_INDEX]), rows=WINDOW_ROWS)

# %% [markdown]
# ## 4. Predictive Propagation
#
# ### 4.1 Gravity Alone, Then With Radiation Pressure
#
# DOP853 integrates the heliocentric equations with Earth and Moon indirect terms from the initial state only. The gravity-only residual against the held-out arc is dominated by unmodelled radiation pressure; adding the cannonball term with the documented area and coefficient must measurably shrink it.

# %%
# propagate both force models and score the residuals against the held-out arc
TEL.set_phase("propagation")
stage = report.start("PROPAGATION", days=FD_PROP_DAYS, rtol=FD_PROP_RTOL, max_step_s=FD_PROP_MAX_STEP_S)
PERTURBERS = [(GM_EARTH, EARTH_EPH), (GM_MOON, MOON_EPH)]
MODELS = {
    "gravity_only": dynamics.heliocentric_rhs(GM_SUN, PERTURBERS),
    "gravity_srp": dynamics.heliocentric_rhs(GM_SUN, PERTURBERS, extra_acceleration=dynamics.cannonball_srp(FD_SOLAR_CONSTANT_W_M2, AU_M, FD_SRP_CR * FD_SRP_AREA_M2 / MASS_KG)),
}
RESIDUALS = {}
for label, rhs in MODELS.items():
    started = time.perf_counter()
    states = dynamics.propagate(rhs, STATE0, (float(TRUTH_TIMES_S[0]), float(TRUTH_TIMES_S[-1])), TRUTH_TIMES_S, rtol=FD_PROP_RTOL, atol_pos_m=FD_PROP_ATOL_POS_M, atol_vel_m_s=FD_PROP_ATOL_VEL_M_S, max_step_s=FD_PROP_MAX_STEP_S)
    residual_km = np.linalg.norm(states[:, :3] - TRUTH_POS_M, axis=1) / 1e3
    RESIDUALS[label] = residual_km
    stage.step(model=label, final_residual_km=float(residual_km[-1]), max_residual_km=float(residual_km.max()), elapsed_s=round(time.perf_counter() - started, 1))
RESIDUAL_TABLE = pd.DataFrame({"elapsed_day": (TRUTH_TIMES_S - TRUTH_TIMES_S[0]) / SECONDS, **{label: residual for label, residual in RESIDUALS.items()}})
RESIDUALS_PARQUET = RUN.dir("reports") / "propagation_residuals.parquet"
RESIDUAL_TABLE.to_parquet(RESIDUALS_PARQUET, index=False)
RUN.register(RESIDUALS_PARQUET, role="table")
display(RESIDUAL_TABLE.describe())
GRAVITY_RESIDUAL_KM = float(RESIDUALS["gravity_only"].max())
SRP_RESIDUAL_KM = float(RESIDUALS["gravity_srp"].max())
PROP_OK = GRAVITY_RESIDUAL_KM <= FD_RESIDUAL_MAX_KM
SRP_IMPROVES = SRP_RESIDUAL_KM < GRAVITY_RESIDUAL_KM
stage.done("MEASURED", gravity_max_km=GRAVITY_RESIDUAL_KM, srp_max_km=SRP_RESIDUAL_KM, srp_improves=SRP_IMPROVES)

# %% [markdown]
# ### 4.2 Residual Figure

# %%
# plot both residual curves over the window
stage = report.start("RESIDUAL FIGURE", models=len(RESIDUALS))
fig, ax = plt.subplots(figsize=(9, 4.4))
for label, residual in RESIDUALS.items():
    ax.plot(RESIDUAL_TABLE["elapsed_day"], residual, label=f"{label}: max {residual.max():,.0f} km")
ax.set_xlabel("elapsed time (day)")
ax.set_ylabel("position residual (km)")
ax.set_title(f"Held-out propagation residuals over {FD_PROP_DAYS:.0f} days from {FD_PROP_START_TDB}")
ax.legend(fontsize=8)
figures.publish(
    fig,
    RUN.dir("figures") / "propagation_residuals.png",
    subject="position residuals of the gravity-only and gravity-plus-radiation-pressure propagations against the held-out Horizons arc",
    sidecar={"run_id": RUN.run_id, "gravity_only_max_km": GRAVITY_RESIDUAL_KM, "gravity_srp_max_km": SRP_RESIDUAL_KM, "window_days": FD_PROP_DAYS, "start_tdb": FD_PROP_START_TDB, "cr_area_over_mass_m2_kg": FD_SRP_CR * FD_SRP_AREA_M2 / MASS_KG},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", srp_improves=SRP_IMPROVES)

# %% [markdown]
# ## 5. Faceted Radiation Pressure
#
# ### 5.1 Force & Torque On The Labeled Geometry
#
# The opaque-facet model integrates over every massed triangle at the epoch attitude: the sun direction in the body frame comes from the replayed epoch geometry, mapped into asset coordinates through the calibrated frame. Self-shadowing is unmodelled; the projected-area diagnostics ride beside the result so the overcount stays visible. Optical fractions are knobs documented as assumed.

# %%
# evaluate the faceted force and torque about the calibrated centre of mass
TEL.set_phase("faceted_srp")
stage = report.start("FACETED SRP", scene=SCENE_PACKAGE.name, specular=FD_FACET_SPECULAR, diffuse=FD_FACET_DIFFUSE)
MESHES = missionframes.gather_component_meshes(SCENE_PACKAGE)
TRIANGLES = np.concatenate([mesh.triangle_vertices for mesh in MESHES])
R_BA = np.array(CALIBRATION["r_ba_rows"])
# At the epoch the craft points at the target with the sun in the body x-z plane; the elongation follows from the state at the window start.
sun_dir_ecl = -flightstate.unit(STATE0[:3])
target_dir = flightstate.equatorial_to_ecliptic_matrix(OBLIQUITY_J2000_DEG) @ flightstate.radec_unit(TARGET_RA_DEG, TARGET_DEC_DEG)
elongation_deg = float(np.degrees(np.arccos(np.clip(np.dot(sun_dir_ecl, target_dir), -1, 1))))
s_body = np.array([np.sin(np.radians(elongation_deg)), 0.0, np.cos(np.radians(elongation_deg))])
s_asset = R_BA.T @ s_body
sun_distance_m = float(np.linalg.norm(STATE0[:3]))
pressure_pa = FD_SOLAR_CONSTANT_W_M2 * (AU_M / sun_distance_m) ** 2 / 299792458.0
FACETS = dynamics.faceted_srp(TRIANGLES, s_asset, pressure_pa=pressure_pa, specular=FD_FACET_SPECULAR, diffuse=FD_FACET_DIFFUSE, com_m=np.array(CALIBRATION["com_m"]))
accel = np.linalg.norm(FACETS["force_n"]) / MASS_KG
antisun_cos = float(np.dot(flightstate.unit(FACETS["force_n"]), -s_asset))
FACET_TABLE = pd.DataFrame([{
    "elongation_deg": round(elongation_deg, 2),
    "pressure_upa": round(pressure_pa * 1e6, 3),
    "force_n": np.round(FACETS["force_n"], 6).tolist(),
    "torque_nm": np.round(FACETS["torque_nm"], 5).tolist(),
    "accel_m_s2": accel,
    "antisun_cos": antisun_cos,
    "lit_facets": FACETS["lit_facets"],
    "projected_area_m2": round(FACETS["projected_area_m2"], 1),
    "total_area_m2": round(FACETS["total_area_m2"], 1),
}])
display(FACET_TABLE)
RUN.write_json(RUN.dir("reports") / "faceted_srp.json", {"epoch_tdb": FD_PROP_START_TDB, "sun_dir_asset": s_asset.tolist(), **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in FACETS.items()}, "accel_m_s2": accel, "antisun_cos": antisun_cos, "specular": FD_FACET_SPECULAR, "diffuse": FD_FACET_DIFFUSE, "self_shadowing": "unmodelled; projected area counts every sunward-winding facet"}, role="report")
FACET_OK = bool(FD_FACET_ACCEL_BAND[0] <= accel <= FD_FACET_ACCEL_BAND[1] and antisun_cos >= FD_FACET_ANTISUN_MIN)
stage.done("MEASURED" if FACET_OK else "FAILED", accel_m_s2=f"{accel:.2e}", antisun_cos=round(antisun_cos, 3), lit_facets=FACETS["lit_facets"])

# %% [markdown]
# ## 6. PhysX Attitude Suite
#
# ### 6.1 Run The Container Session
#
# One container job step runs `programs.attitude_suite` on the flight stage with the calibrated mass and principal inertia: centred force, force-couple torque, and torque-free momentum, each against its analytic value. A missing budget blocks with the measured deficit.

# %%
# run the attitude suite as an in-allocation container step, budget gated
TEL.set_phase("physx_attitude")
stage = report.start("ATTITUDE SUITE", scene=FD_FLIGHT_STAGE.name, steps=AT_STEPS, dt_s=AT_DT_S)
AT_BLOCKER = ""
try:
    allocation.require(GRANTED, AT_REQUIRED_MIB, what="the PhysX attitude session")
except allocation.AllocationError as exc:
    AT_BLOCKER = str(exc)
AT_REPORT = {}
if not AT_BLOCKER:
    principal_moments, principal_axes = dynamics.principal_inertia(INERTIA)
    principal_quat = flightstate.quat_wxyz_from_matrix(principal_axes)
    contract = kitcontract.build(exposure=renderstage.exposure_from_knobs(K.values(), exposure_time_s=AT_EXPOSURE_TIME_S), denoiser=bool(RENDER_DENOISER), experience=str(KIT_EXPERIENCE))
    contract_path = RUN.dir("physx") / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    report_path = RUN.dir("physx") / "attitude_report.json"
    argv = [
        container.PYTHON, "-m", "programs.attitude_suite",
        "--scene", str(FD_FLIGHT_STAGE),
        "--contract", str(contract_path),
        "--out-dir", str(RUN.dir("physx")),
        "--report", str(report_path),
        "--steps", str(AT_STEPS),
        "--dt-s", str(AT_DT_S),
        "--mass-kg", str(MASS_KG),
        "--diagonal-inertia", ",".join(str(float(v)) for v in principal_moments),
        "--principal-quat", ",".join(str(float(v)) for v in principal_quat),
        "--force-n", str(AT_FORCE_N),
        "--couple-force-n", str(AT_COUPLE_FORCE_N),
        "--couple-arm-m", str(AT_COUPLE_ARM_M),
        "--omega0-deg-s", AT_OMEGA0_DEG_S,
        "--dv-tolerance-fraction", str(AT_DV_TOL_FRACTION),
        "--spin-tolerance-rad-s", str(AT_SPIN_TOL_RAD_S),
        "--alpha-tolerance-fraction", str(AT_ALPHA_TOL_FRACTION),
        "--momentum-tolerance-fraction", str(AT_MOMENTUM_TOL_FRACTION),
    ]
    step_result = container.run_step(argv, log_path=RUN.dir("logs") / "attitude_suite.log", timeout_s=AT_TIMEOUT_S, env={"DT_KIT_WARMUP_STEPS": str(int(KIT_WARMUP_STEPS))}, check=False, cache_name="attitude_suite")
    if not report_path.exists():
        raise RuntimeError(f"the attitude suite wrote no report; returncode={step_result.returncode} log={step_result.log_path}")
    AT_REPORT = json.loads(report_path.read_text(encoding="utf-8"))
    RUN.register(report_path, role="report")
    if AT_REPORT["status"] != "MEASURED":
        raise RuntimeError(f"attitude suite failed: {AT_REPORT.get('failure', 'unknown')}")
    display(pd.DataFrame([AT_REPORT["gate"]]))
    stage.done("MEASURED", gate_ok=AT_REPORT["gate"]["ok"], suite_elapsed_s=AT_REPORT["elapsed_s"])
else:
    print(f"attitude suite BLOCKED: {AT_BLOCKER}")
    stage.done("BLOCKED", blocker=AT_BLOCKER[:160])

# %% [markdown]
# ### 6.2 Step Ladder
#
# The same three phases run again at each declared physics rate, every rung holding the simulated duration of the base session, so the force and torque errors can be read against the step size. Each rung is its own container session with its own report; the rungs are independent and run concurrently.

# %%
# run the attitude suite at each declared physics rate concurrently over the base session's simulated duration
TEL.set_phase("physx_step_ladder")
LADDER_DURATION_S = AT_STEPS * AT_DT_S
stage = report.start("STEP LADDER", rates_hz=",".join(str(r) for r in AT_LADDER_RATES_HZ), duration_s=round(LADDER_DURATION_S, 6), workers=AT_LADDER_WORKERS)
LADDER_BLOCKER = AT_BLOCKER
LADDER_WORKERS = max(1, min(AT_LADDER_WORKERS, len(AT_LADDER_RATES_HZ)))
if not LADDER_BLOCKER:
    try:
        allocation.require(GRANTED, AT_REQUIRED_MIB * LADDER_WORKERS, what=f"{LADDER_WORKERS} concurrent PhysX attitude sessions")
    except allocation.AllocationError as exc:
        LADDER_BLOCKER = str(exc)


def ladder_rung(rate_hz: int) -> dict:
    """One attitude-suite session at a declared physics rate over the base duration; returns its report."""
    rung_dir = RUN.dir("physx") / f"ladder_{rate_hz}hz"
    rung_dir.mkdir(parents=True, exist_ok=True)
    rung_report = rung_dir / "attitude_report.json"
    steps = int(round(LADDER_DURATION_S * rate_hz))
    argv = [
        container.PYTHON, "-m", "programs.attitude_suite",
        "--scene", str(FD_FLIGHT_STAGE),
        "--contract", str(contract_path),
        "--out-dir", str(rung_dir),
        "--report", str(rung_report),
        "--steps", str(steps),
        "--dt-s", repr(1.0 / rate_hz),
        "--scene-steps-per-second", str(rate_hz),
        "--mass-kg", str(MASS_KG),
        "--diagonal-inertia", ",".join(str(float(v)) for v in principal_moments),
        "--principal-quat", ",".join(str(float(v)) for v in principal_quat),
        "--force-n", str(AT_FORCE_N),
        "--couple-force-n", str(AT_COUPLE_FORCE_N),
        "--couple-arm-m", str(AT_COUPLE_ARM_M),
        "--omega0-deg-s", AT_OMEGA0_DEG_S,
        "--dv-tolerance-fraction", str(AT_DV_TOL_FRACTION),
        "--spin-tolerance-rad-s", str(AT_SPIN_TOL_RAD_S),
        "--alpha-tolerance-fraction", str(AT_ALPHA_TOL_FRACTION),
        "--momentum-tolerance-fraction", str(AT_MOMENTUM_TOL_FRACTION),
        "--trace-every", str(max(steps // 6, 1)),
    ]
    print(f"[STEP LADDER launch] rate_hz={rate_hz} steps={steps} dt_s={1.0 / rate_hz:.6f} out={rung_dir}", flush=True)
    result = container.run_step(argv, log_path=RUN.dir("logs") / f"attitude_suite_{rate_hz}hz.log", timeout_s=AT_TIMEOUT_S, env={"DT_KIT_WARMUP_STEPS": str(int(KIT_WARMUP_STEPS))}, check=False, cache_name=f"attitude_suite_{rate_hz}hz")
    if not rung_report.exists():
        raise RuntimeError(f"the {rate_hz} Hz rung wrote no report; returncode={result.returncode} log={result.log_path}")
    payload = json.loads(rung_report.read_text(encoding="utf-8"))
    RUN.register(rung_report, role="report")
    if payload["status"] != "MEASURED":
        raise RuntimeError(f"the {rate_hz} Hz rung failed: {payload.get('failure', 'unknown')}")
    return payload


def ladder_row(declared_rate_hz: int, dt_s: float, payload: dict) -> dict:
    """One ladder row of the errors a report measured; a declared rate of 0 is the scene's authored rate."""
    return {
        "rate": str(declared_rate_hz) if declared_rate_hz else "as authored",
        "declared_rate_hz": int(declared_rate_hz),
        "dt_s": dt_s,
        "steps": payload["force"]["steps"],
        "dv_error_fraction": payload["force"]["gates"]["dv_error_fraction"],
        "spin_leak_rad_s": payload["force"]["gates"]["spin_leak_rad_s"],
        "alpha_error_fraction": payload["couple"]["gates"]["alpha_error_fraction"],
        "dv_leak_mps": payload["couple"]["gates"]["dv_leak_mps"],
        "momentum_drift_fraction": payload["freespin"]["gates"]["momentum_drift_fraction"],
        "gate_ok": payload["gate"]["ok"],
        "startup_s": payload["startup"]["startup_s"],
        "suite_elapsed_s": payload["elapsed_s"],
    }


LADDER_ROWS = []
if not LADDER_BLOCKER:
    LADDER_ROWS.append(ladder_row(0, AT_DT_S, AT_REPORT))
    with ThreadPoolExecutor(max_workers=LADDER_WORKERS) as pool:
        futures = {pool.submit(ladder_rung, rate): rate for rate in AT_LADDER_RATES_HZ}
        for future in as_completed(futures):
            rate = futures[future]
            row = ladder_row(rate, 1.0 / rate, future.result())
            LADDER_ROWS.append(row)
            stage.step(rate_hz=rate, steps=row["steps"], dv_error=f"{row['dv_error_fraction']:.3e}", alpha_error=f"{row['alpha_error_fraction']:.3e}", momentum_drift=f"{row['momentum_drift_fraction']:.3e}", done=f"{len(LADDER_ROWS) - 1}/{len(AT_LADDER_RATES_HZ)}")
    LADDER = pd.DataFrame(LADDER_ROWS).sort_values("dt_s", ascending=False).reset_index(drop=True)
    finest = LADDER.iloc[-1]
    LADDER["dv_change_from_finest"] = (LADDER["dv_error_fraction"] - finest["dv_error_fraction"]).abs()
    LADDER["alpha_change_from_finest"] = (LADDER["alpha_error_fraction"] - finest["alpha_error_fraction"]).abs()
    LADDER_PARQUET = RUN.dir("reports") / "step_ladder.parquet"
    LADDER.to_parquet(LADDER_PARQUET, index=False)
    RUN.register(LADDER_PARQUET, role="table")
    RUN.write_text(RUN.dir("reports") / "step_ladder.csv", LADDER.to_csv(index=False), role="table")
    display(LADDER)
    LADDER_WITHIN_BAR = bool((LADDER["dv_error_fraction"] <= AT_G123_BAR_FRACTION).all() and (LADDER["alpha_error_fraction"] <= AT_G123_BAR_FRACTION).all())
    LADDER_CONVERGED = bool((LADDER["dv_change_from_finest"] <= AT_G123_BAR_FRACTION).all() and (LADDER["alpha_change_from_finest"] <= AT_G123_BAR_FRACTION).all())
    LADDER_GATES_OK = bool(LADDER["gate_ok"].all())
    stage.done("MEASURED" if LADDER_WITHIN_BAR and LADDER_CONVERGED else "FAILED", rungs=len(LADDER), worst_dv=f"{LADDER['dv_error_fraction'].max():.3e}", worst_alpha=f"{LADDER['alpha_error_fraction'].max():.3e}", within_bar=LADDER_WITHIN_BAR, converged=LADDER_CONVERGED, gates_ok=LADDER_GATES_OK)
else:
    LADDER = pd.DataFrame()
    LADDER_WITHIN_BAR = LADDER_CONVERGED = LADDER_GATES_OK = False
    print(f"step ladder BLOCKED: {LADDER_BLOCKER}")
    stage.done("BLOCKED", blocker=LADDER_BLOCKER[:160])

# %% [markdown]
# ### 6.3 Step Ladder Figure

# %%
# plot the force and torque errors and the momentum drift against the step size, with the G1-23 bar
stage = report.start("STEP LADDER FIGURE", rungs=len(LADDER))
if len(LADDER):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for column, label in (("dv_error_fraction", "centred force: velocity change"), ("alpha_error_fraction", "force couple: angular acceleration"), ("momentum_drift_fraction", "free spin: momentum drift")):
        axes[0].loglog(LADDER["dt_s"], LADDER[column].clip(lower=1e-12), marker="o", label=label)
        stage.step(series=column, worst=f"{LADDER[column].max():.3e}")
    axes[0].axhline(AT_G123_BAR_FRACTION, linestyle="--", linewidth=1, label=f"G1-23 bar {AT_G123_BAR_FRACTION:g}")
    axes[0].set_xlabel("PhysX step (s)")
    axes[0].set_ylabel("relative error")
    axes[0].set_title("Fixture error against step size")
    axes[0].legend(fontsize=7)
    axes[1].semilogx(LADDER["dt_s"], LADDER["suite_elapsed_s"], marker="o", label="suite wall time")
    axes[1].semilogx(LADDER["dt_s"], LADDER["startup_s"], marker="s", label="Kit startup")
    axes[1].set_xlabel("PhysX step (s)")
    axes[1].set_ylabel("seconds")
    axes[1].set_title("Session cost per rung")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"PhysX step ladder over {LADDER_DURATION_S:.2f} s simulated: within bar {LADDER_WITHIN_BAR}, converged {LADDER_CONVERGED}")
    figures.publish(
        fig,
        RUN.dir("figures") / "step_ladder.png",
        subject="PhysX centred-force, force-couple and free-spin errors against the declared physics step, with the G1-23 fixture bar",
        sidecar={"run_id": RUN.run_id, "duration_s": LADDER_DURATION_S, "bar_fraction": AT_G123_BAR_FRACTION, "rows": LADDER[["rate", "declared_rate_hz", "dt_s", "steps", "dv_error_fraction", "alpha_error_fraction", "momentum_drift_fraction"]].to_dict(orient="records")},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", rungs=len(LADDER))
else:
    print("step ladder figure skipped: the ladder did not run")
    stage.done("BLOCKED", reason="no ladder")

# %% [markdown]
# ## 7. Wheels & Slew
#
# ### 7.1 Slew Between Window Attitudes
#
# The coupled wheel-bus equations integrate a proportional-derivative slew from the epoch attitude toward a second target on the other side of the boresight great circle, both inside the science window. The controller is a study controller; the physics gates are exact: total angular momentum through pure wheel actuation, terminal pointing and rate, and the solar elongation along the whole path.

# %%
# integrate the slew and score the momentum, pointing, and window gates
TEL.set_phase("wheels_and_slew")
stage = report.start("WHEELS AND SLEW", dt_s=SLEW_DT_S, max_steps=SLEW_MAX_STEPS, kp=SLEW_KP, kd=SLEW_KD)
WHEEL_AXES = np.eye(3)
WHEEL_INERTIAS = np.full(3, WHEEL_INERTIA_KG_M2)
# Start attitude: identity in the body-aligned frame; end attitude: rotated about the body sun vector, which preserves elongation.
q_start = np.array([1.0, 0.0, 0.0, 0.0])
# Build the end attitude by rotating the start about the body sun vector, which preserves the solar elongation exactly.
half = np.radians(20.0 / 2.0)
axis = flightstate.unit(s_body)
q_delta = np.concatenate(([np.cos(half)], np.sin(half) * axis))
q_end = dynamics.quat_multiply(q_start, q_delta)
controller = dynamics.pd_slew(q_end, kp=SLEW_KP, kd=SLEW_KD, max_torque_nm=WHEEL_MAX_TORQUE_NM)
state = {"q_ib": q_start.copy(), "omega_body": np.zeros(3), "wheel_rates": np.zeros(3)}
h_start = dynamics.total_angular_momentum_inertial(state, inertia=INERTIA, wheel_axes=WHEEL_AXES, wheel_inertias=WHEEL_INERTIAS)
history = []
settled_step = None
for step_index in range(1, SLEW_MAX_STEPS + 1):
    state = dynamics.wheel_bus_step(state, inertia=INERTIA, wheel_axes=WHEEL_AXES, wheel_inertias=WHEEL_INERTIAS, motor_torque_nm=controller(state), external_torque_nm=np.zeros(3), dt_s=SLEW_DT_S)
    if step_index % max(SLEW_MAX_STEPS // 400, 1) == 0 or step_index == 1:
        r_ib = flightstate.matrix_from_quat_wxyz(state["q_ib"])
        s_body_now = r_ib.T @ s_body
        elongation_now = float(np.degrees(np.arccos(np.clip(s_body_now[2], -1, 1))))
        error_deg = float(np.degrees(np.linalg.norm(dynamics.quat_error_vector(state["q_ib"], q_end))))
        h_now = dynamics.total_angular_momentum_inertial(state, inertia=INERTIA, wheel_axes=WHEEL_AXES, wheel_inertias=WHEEL_INERTIAS)
        history.append({"step": step_index, "t_s": step_index * SLEW_DT_S, "error_deg": error_deg, "rate_rad_s": float(np.linalg.norm(state["omega_body"])), "elongation_deg": elongation_now, "wheel_rates": state["wheel_rates"].tolist(), "wheel_momentum_nms": float(np.linalg.norm(WHEEL_INERTIAS * state["wheel_rates"])), "momentum_drift_abs_nms": float(np.linalg.norm(h_now - h_start))})
        if step_index % max(SLEW_MAX_STEPS // 8, 1) == 0:
            stage.step(step=f"{step_index}/{SLEW_MAX_STEPS}", error_deg=round(error_deg, 4), rate_rad_s=f"{np.linalg.norm(state['omega_body']):.2e}", elongation_deg=round(elongation_now, 2))
        if settled_step is None and error_deg <= SLEW_POINTING_TOL_DEG and np.linalg.norm(state["omega_body"]) <= SLEW_RATE_TOL_RAD_S:
            settled_step = step_index
SLEW_TABLE = pd.DataFrame(history)
SLEW_PARQUET = RUN.dir("reports") / "slew_history.parquet"
SLEW_TABLE.to_parquet(SLEW_PARQUET, index=False)
RUN.register(SLEW_PARQUET, role="table")
display(SLEW_TABLE.tail(3))
final_error_deg = float(SLEW_TABLE["error_deg"].iloc[-1])
final_rate = float(SLEW_TABLE["rate_rad_s"].iloc[-1])
# The slew starts from rest, so the drift normalizes against the peak wheel momentum actually exchanged.
peak_wheel_momentum = float(SLEW_TABLE["wheel_momentum_nms"].max())
momentum_drift = float(SLEW_TABLE["momentum_drift_abs_nms"].max()) / max(peak_wheel_momentum, 1e-30)
elongation_low = float(SLEW_TABLE["elongation_deg"].min())
elongation_high = float(SLEW_TABLE["elongation_deg"].max())
SLEW_POINTING_OK = final_error_deg <= SLEW_POINTING_TOL_DEG and final_rate <= SLEW_RATE_TOL_RAD_S
SLEW_MOMENTUM_OK = momentum_drift <= SLEW_MOMENTUM_TOL_FRACTION
SLEW_WINDOW_OK = elongation_low >= ELONGATION_WINDOW[0] - SLEW_ELONGATION_MARGIN_DEG and elongation_high <= ELONGATION_WINDOW[1] + SLEW_ELONGATION_MARGIN_DEG
stage.done("MEASURED" if SLEW_POINTING_OK and SLEW_MOMENTUM_OK and SLEW_WINDOW_OK else "FAILED", settled_step=settled_step, final_error_deg=round(final_error_deg, 4), momentum_drift=f"{momentum_drift:.2e}", elongation_range=f"{elongation_low:.1f}..{elongation_high:.1f}")

# %% [markdown]
# ### 7.2 Slew Figure

# %%
# plot pointing error, rates, wheel speeds, and elongation across the slew
stage = report.start("SLEW FIGURE", rows=len(SLEW_TABLE))
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
axes[0][0].semilogy(SLEW_TABLE["t_s"], SLEW_TABLE["error_deg"].clip(lower=1e-7))
axes[0][0].set_xlabel("time (s)")
axes[0][0].set_ylabel("pointing error (deg)")
axes[0][0].set_title("Slew convergence")
axes[0][1].semilogy(SLEW_TABLE["t_s"], SLEW_TABLE["rate_rad_s"].clip(lower=1e-12))
axes[0][1].set_xlabel("time (s)")
axes[0][1].set_ylabel("body rate (rad/s)")
axes[0][1].set_title("Body rate")
wheel_rates = np.array(SLEW_TABLE["wheel_rates"].tolist())
for axis_index, label in enumerate("xyz"):
    axes[1][0].plot(SLEW_TABLE["t_s"], wheel_rates[:, axis_index], label=f"wheel {label}")
    stage.step(panel=f"wheel_{label}", peak_rate_rad_s=float(np.abs(wheel_rates[:, axis_index]).max()))
axes[1][0].set_xlabel("time (s)")
axes[1][0].set_ylabel("wheel rate (rad/s)")
axes[1][0].set_title("Momentum exchange into the wheels")
axes[1][0].legend(fontsize=7)
axes[1][1].plot(SLEW_TABLE["t_s"], SLEW_TABLE["elongation_deg"])
for bound in ELONGATION_WINDOW:
    axes[1][1].axhline(bound, linestyle="--", linewidth=1)
axes[1][1].set_xlabel("time (s)")
axes[1][1].set_ylabel("solar elongation (deg)")
axes[1][1].set_title("Window compliance along the slew")
fig.suptitle(f"Wheel slew study: settled at step {settled_step}, momentum drift {momentum_drift:.1e}")
figures.publish(
    fig,
    RUN.dir("figures") / "wheel_slew.png",
    subject="pointing error, body rate, wheel speeds, and solar elongation across the proportional-derivative wheel slew",
    sidecar={"run_id": RUN.run_id, "settled_step": settled_step, "final_error_deg": final_error_deg, "final_rate_rad_s": final_rate, "momentum_drift": momentum_drift, "elongation_range_deg": [elongation_low, elongation_high], "window_deg": list(ELONGATION_WINDOW)},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", settled_step=settled_step)

# %% [markdown]
# ## 8. Acceptance & Close-Out
#
# ### 8.1 Acceptance Criteria

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=7)
ACCEPT.record(
    "FD-01",
    "Point-mass gravity with indirect terms propagates the held-out arc inside the residual budget",
    passed=PROP_OK,
    measured=f"gravity_only_max={GRAVITY_RESIDUAL_KM:,.1f}km budget={FD_RESIDUAL_MAX_KM:,.0f}km window={FD_PROP_DAYS:.0f}d",
    evidence=str(RUN.dir("reports") / "propagation_residuals.parquet"),
)
ACCEPT.record(
    "FD-02",
    "Adding the documented cannonball radiation pressure measurably shrinks the residual",
    passed=SRP_IMPROVES,
    measured=f"gravity_only={GRAVITY_RESIDUAL_KM:,.1f}km with_srp={SRP_RESIDUAL_KM:,.1f}km improvement={GRAVITY_RESIDUAL_KM - SRP_RESIDUAL_KM:,.1f}km",
    evidence=str(RUN.dir("figures") / "propagation_residuals.png"),
)
ACCEPT.record(
    "FD-03",
    "The faceted radiation pressure is anti-sunward at the documented order of magnitude",
    passed=FACET_OK,
    measured=f"accel={np.linalg.norm(FACETS['force_n']) / MASS_KG:.3e}m/s2 band={FD_FACET_ACCEL_BAND[0]:.0e}..{FD_FACET_ACCEL_BAND[1]:.0e} antisun_cos={antisun_cos:.3f} min={FD_FACET_ANTISUN_MIN}",
    evidence=str(RUN.dir("reports") / "faceted_srp.json"),
)
ACCEPT.record(
    "FD-04",
    "PhysX reproduces the analytic force and torque responses of the calibrated inertia",
    passed=(AT_REPORT["gate"]["ok"] if AT_REPORT else None),
    measured=(" ".join(f"{k}={v}" for k, v in AT_REPORT["gate"].items()) if AT_REPORT else f"unmeasured: {AT_BLOCKER}"),
    evidence=str(RUN.dir("physx") / "attitude_report.json"),
)
ACCEPT.record(
    "FD-05",
    "The wheel slew settles on target with exact momentum exchange",
    passed=SLEW_POINTING_OK and SLEW_MOMENTUM_OK,
    measured=f"final_error={final_error_deg:.4f}deg tol={SLEW_POINTING_TOL_DEG}deg rate={final_rate:.2e}rad/s momentum_drift={momentum_drift:.2e} tol={SLEW_MOMENTUM_TOL_FRACTION:.0e}",
    evidence=str(RUN.dir("reports") / "slew_history.parquet"),
)
ACCEPT.record(
    "FD-06",
    "The solar elongation stays inside the science window along the whole slew",
    passed=SLEW_WINDOW_OK,
    measured=f"range={elongation_low:.2f}..{elongation_high:.2f}deg window={ELONGATION_WINDOW[0]}..{ELONGATION_WINDOW[1]}deg margin={SLEW_ELONGATION_MARGIN_DEG}deg",
    evidence=str(RUN.dir("figures") / "wheel_slew.png"),
)
ACCEPT.record(
    "FD-07",
    "At every declared physics step the centred-force and force-couple errors lie within the G1-23 bar and change across the ladder by less than the bar",
    passed=(LADDER_WITHIN_BAR and LADDER_CONVERGED) if len(LADDER) else None,
    measured=(f"rungs={len(LADDER)} dt_s={LADDER['dt_s'].max():.5f}..{LADDER['dt_s'].min():.5f} worst_dv={LADDER['dv_error_fraction'].max():.3e} worst_alpha={LADDER['alpha_error_fraction'].max():.3e} max_change_dv={LADDER['dv_change_from_finest'].max():.3e} max_change_alpha={LADDER['alpha_change_from_finest'].max():.3e} bar={AT_G123_BAR_FRACTION:g}" if len(LADDER) else f"unmeasured: {LADDER_BLOCKER}"),
    evidence=str(RUN.dir("reports") / "step_ladder.csv"),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 8.2 Run Manifest, Compute & Summary

# %%
# write the manifest, stop sampling, and close the run
stage = report.start("CLOSE", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
display(MANIFEST_ROWS)
RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if not COMPUTE.empty:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "peak_gpu_mib": TEL.peak_gpu_mib(), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    PHASE_TABLE = perf.phase_table(COMPUTE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "attempt": ATTEMPT["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "gravity_residual_km": GRAVITY_RESIDUAL_KM,
    "srp_residual_km": SRP_RESIDUAL_KM,
    "facet_accel_m_s2": float(np.linalg.norm(FACETS["force_n"]) / MASS_KG),
    "physx_gate": AT_REPORT.get("gate", {}),
    "step_ladder": LADDER.to_dict(orient="records") if len(LADDER) else [],
    "slew_settled_step": settled_step,
    "blocker": AT_BLOCKER or "none",
    "artifacts": len(RUN.artifacts),
    "mlflow": TRACKER.state(),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "gravity_residual_km": GRAVITY_RESIDUAL_KM, "srp_residual_km": SRP_RESIDUAL_KM, "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: str(v)[:70] for k, v in SUMMARY.items()}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 8.3 Feeds Into
#
# The residual budget and the fitted radiation-pressure scale feed the guide's section 13 force-model roadmap; the PhysX gates certify the calibrated inertia for `deployment_mechanisms_v1`; the wheel-and-slew study is the actuation baseline the autonomous team's published interface can consume without waiting on anything unpublished.
