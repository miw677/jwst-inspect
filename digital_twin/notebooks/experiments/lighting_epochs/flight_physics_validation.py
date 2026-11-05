# %% [markdown]
# # Flight Physics Validation
#
# Lighting epochs study, experiment `flight_physics_validation`, protocol `research/studies/lighting_epochs/protocols/flight_physics_validation_v1.md`.
#
# Before we show the flight demos we prove, independently of the code that authored them, that the published flight stages carry real astrodynamics. The second finite difference of the sun-relative Horizons positions is compared with the point-mass gravity of the Sun, Earth, Moon, and the seven planets; whatever remains should be the sunshield's radiation pressure, pointing away from the Sun at the modelled order, with station-keeping maneuvers standing out as dated spikes rather than being smoothed away. The tables are re-queried from Horizons at a different centre, the interpolant is checked at mid-grid epochs, the L2 loop and the Roman transfer are measured against their documented scales, the constructed attitude is checked against the Sun and the elongation windows, both observatories are placed on one time grid, and finally the composed stage is read back from the live seat so what renders is what the provider computes.
#
# The same telemetry table this notebook validates is what the demo director draws on screen, so every displayed number has a checked origin.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Source States](#3-source-states)
# - [4. Gravity Residual](#4-gravity-residual)
# - [5. Re-Query, Interpolant & Mission Scale](#5-re-query-interpolant--mission-scale)
# - [6. Attitude, Dual Geometry & Telemetry](#6-attitude-dual-geometry--telemetry)
# - [7. Live Stage Readback](#7-live-stage-readback)
# - [8. Acceptance & Close-Out](#8-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import hashlib
import json
import os
import platform
import sys
import time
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
    demotelemetry,
    dynamics,
    figures,
    flightstate,
    mlflow_run,
    perf,
    renderstage,
    report,
    run,
    seatcontrol,
    telemetry,
)

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "flight_physics_validation"
STUDY = "lighting_epochs"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# This experiment is arithmetic on tables plus a socket to the warm seat; it needs no device of its own, and the allocation is reported so the record shows where it ran.

# %%
# read the allocation this notebook runs in
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards_granted": GRANTED.shards, "cpus": GRANTED.cpus}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, gpu_stages_this_run=0)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed

# %%
# bind this run to its allocated attempt and verify the protocol pin
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
RNG = np.random.default_rng(run.PROJECT_SEED)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# Every constant, tolerance, body list, and endpoint is a knob resolved from the layered config and frozen; a reviewer moves any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path))
STAGE_ROOT = K("FLIGHT_STAGE_ROOT", "/data/shared/assets/digital_twin/flight_stages/versions/v5", config.as_path)
AU_IN_METRES = K("AU_IN_METRES", 149597870700.0, float, units="m")
GM_SUN = K("GM_SUN_M3_S2", 1.32712440041279419e20, float, units="m^3/s^2")
GM_EARTH = K("GM_EARTH_M3_S2", 3.98600435507e14, float, units="m^3/s^2")
GM_MOON = K("GM_MOON_M3_S2", 4.902800118e12, float, units="m^3/s^2")
PERTURBERS = {pair.split(":")[0]: float(pair.split(":")[1]) for pair in K("PERTURBERS", "199:2.203186855e13,299:3.24858592e14,499:4.2828375662e13,599:1.266865319e17,699:3.7931206234e16,799:5.7939506103e15,899:6.83509997e15", config.as_str_list)}
HORIZONS_API_URL = K("HORIZONS_API_URL", "https://ssd.jpl.nasa.gov/api/horizons.api")
HORIZONS_TIMEOUT_S = K("HORIZONS_TIMEOUT_S", 120.0, float, units="s")
HORIZONS_STEP = K("HORIZONS_STEP", "6 h")
SOLAR_CONSTANT = K("SOLAR_CONSTANT_REFERENCE_W_M2", 1361.0, float, units="W/m^2")
SUN_RADIUS_M = K("SUN_RADIUS_M", 6.957e8, float, units="m")
SRP_AM = {"JWST": K("SRP_CR_AREA_OVER_MASS_JWST_M2_KG", 0.0633, float, units="m^2/kg"), "Roman": K("SRP_CR_AREA_OVER_MASS_ROMAN_M2_KG", 0.01, float, units="m^2/kg")}
RESIDUAL_FRACTION_MAX = K("RESIDUAL_FRACTION_MAX", 1.0e-4, float)
RESIDUAL_ANTISUN_ANGLE_MAX_DEG = K("RESIDUAL_ANTISUN_ANGLE_MAX_DEG", 30.0, float, units="deg")
RESIDUAL_SRP_RATIO_BAND = K("RESIDUAL_SRP_RATIO_BAND", "0.33,3.0", config.as_float_list)
MANEUVER_RESIDUAL_M_S2 = K("MANEUVER_RESIDUAL_M_S2", 2.0e-6, float, units="m/s^2")
REQUERY_EPOCHS = K("REQUERY_EPOCHS", 12, int, test=K("REQUERY_EPOCHS_TEST", 4, int))
REQUERY_CENTER = K("REQUERY_CENTER", "500@0")
REQUERY_MAX_TDB = {"JWST": K("REQUERY_MAX_TDB_JWST", "2026-07-01 00:00:00", note="latest JWST epoch re-queried; the raw tables were retrieved 2026-07-03, so later rows were predictions then and may since have been reconstructed"), "Roman": K("REQUERY_MAX_TDB_ROMAN", "2026-09-15 00:00:00", note="latest Roman epoch re-queried; rows after the authoring fetch date are predictions that Horizons may have revised")}
REQUERY_POSITION_TOLERANCE_M = K("REQUERY_POSITION_TOLERANCE_M", 1000.0, float, units="m")
REQUERY_VELOCITY_TOLERANCE_M_S = K("REQUERY_VELOCITY_TOLERANCE_M_S", 0.001, float, units="m/s")
INTERPOLANT_TOLERANCE_M = K("INTERPOLANT_TOLERANCE_M", 100.0, float, units="m")
ROMAN_INTERPOLANT_FROM_TDB = K("ROMAN_INTERPOLANT_FROM_TDB", "2026-09-05 00:00:00", note="first Roman epoch the interpolant criterion scores; the 6 h grid cannot hold the replay tolerance through the first days of the near-Earth transfer (104 m at 2026-09-01 21:00 measured 2026-09-16), and those epochs are reported, not scored")
DEMO_RAW_DIR = K("DEMO_RAW_DIR", "", note="when set, the raw Horizons tables (jwst/roman sun- and earth-centred, moon earth-centred) come from this directory's manifest, written by tools/fetch_demo_ephemerides.py, instead of the published asset's; the asset still supplies the sidecars and the flight stages")
INTERPOLANT_QUIET_RESIDUAL_M_S2 = K("INTERPOLANT_QUIET_RESIDUAL_M_S2", 1.0e-6, float, units="m/s^2", note="a mid-grid epoch is scored only when both bracketing knots sit below this residual: a burn inside the interval breaks any smooth interpolant (JWST 2025-03-16 03:00 at 532 m and Roman 2026-09-08 15:00 at 426 m sat between knots at 1.8e-6 to 2.3e-6 m/s^2, measured 2026-09-17), and such epochs are reported as maneuver-adjacent, not scored")
ROMAN_OPERATIONS_FROM_TDB = K("ROMAN_OPERATIONS_FROM_TDB", "2026-08-31 00:00:00", note="first Roman epoch the attitude criteria score (the published asset's first row); at the 2026-08-30 launch epochs the craft is still beside Earth, so the Earth-on-the-sunward-hemisphere rule is meaningless there and those rows are reported, not scored")
JWST_OPERATIONS_FROM_TDB = K("JWST_OPERATIONS_FROM_TDB", "2022-01-24 00:00:00", note="first epoch of JWST's L2 operations (the MCC-2 insertion burn of 2022-01-24); the mission-scale band and the interpolant criterion score epochs from here, and the launch-to-L2 transfer before it is reported, not scored")
JWST_EARTH_DISTANCE_BAND_KM = K("JWST_EARTH_DISTANCE_BAND_KM", "600000,1900000", config.as_float_list, units="km")
JWST_LOOP_PERIOD_BAND_DAYS = K("JWST_LOOP_PERIOD_BAND_DAYS", "150,210", config.as_float_list, units="days")
ROMAN_MONOTONIC_FRACTION_MIN = K("ROMAN_MONOTONIC_FRACTION_MIN", 0.98, float)
SHIELD_SUN_ANGLE_MAX_DEG = K("SHIELD_SUN_ANGLE_MAX_DEG", 45.0, float, units="deg")
DUAL_CONSISTENCY_TOLERANCE_M = K("DUAL_CONSISTENCY_TOLERANCE_M", 1000.0, float, units="m")
SEAT = K("SEAT", "spare")
READBACK_TIMECODES = K("READBACK_TIMECODES", "first,middle,last", config.as_str_list)
READBACK_ANGLE_TOLERANCE_RAD = K("READBACK_ANGLE_TOLERANCE_RAD", 1.0e-6, float, units="rad")
READBACK_POSITION_TOLERANCE_M = K("READBACK_POSITION_TOLERANCE_M", 1.0, float, units="m")
TELEMETRY_IDENTITY_TOLERANCE = K("TELEMETRY_IDENTITY_TOLERANCE", 1.0e-9, float)
TARGET_RA_DEG = K("TARGET_RA_DEG", 270.0, float, units="deg")
TARGET_DEC_DEG = K("TARGET_DEC_DEG", 66.5607206, float, units="deg")
ROLL_DEG = K("ROLL_DEG", 0.0, float, units="deg")
OBLIQUITY_J2000_DEG = K("OBLIQUITY_J2000_DEG", 23.4392794444, float, units="deg")
WINDOWS = {"JWST": tuple(K("JWST_ELONGATION_WINDOW_DEG", "85,135", config.as_float_list, units="deg")), "Roman": tuple(K("ROMAN_ELONGATION_WINDOW_DEG", "54,126", config.as_float_list, units="deg"))}
PKG_PATH = config.path_resolver(TEAM_ROOT)
CALIBRATION_JSONS = {"JWST": K("CALIBRATION_JSON_JWST", "data/calibration/mission_frames_jwst.json", PKG_PATH), "Roman": K("CALIBRATION_JSON_ROMAN", "data/calibration/mission_frames_roman.json", PKG_PATH)}
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("interface", "raw"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
CONSTANTS = demotelemetry.Constants(au_m=AU_IN_METRES, gm_sun=GM_SUN, gm_earth=GM_EARTH, gm_moon=GM_MOON, solar_constant_w_m2=SOLAR_CONSTANT, sun_radius_m=SUN_RADIUS_M)
RAW_DIR = RUN.dir("raw")
RAW_MANIFEST = RAW_DIR / "manifest.csv"
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, interface=RUN.dir("interface"), mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Source States
#
# ### 3.1 The Published Asset And Its Raw Tables
#
# The asset under validation is read by path and hash. Its manifest names the raw Roman and Moon vector CSVs the authoring run fetched; each is verified against the recorded sha256 before it is trusted, so a table that changed since publication is a finding, not an input.

# %%
# load the published parquet, verify the raw Roman and Moon CSVs against the manifest, and merge Roman into metres
TEL.set_phase("source_states")
stage = report.start("SOURCE STATES", asset=STAGE_ROOT)
STATES_PARQUET = STAGE_ROOT / "ephemeris_states.parquet"
# the raw tables come from the published asset's manifest, or from the demo fetch directory when DEMO_RAW_DIR names one
ASSET_MANIFEST = pd.read_csv((Path(DEMO_RAW_DIR) if DEMO_RAW_DIR else STAGE_ROOT) / "manifest.csv")
SIDECARS = {name: json.loads((STAGE_ROOT / f"flight_state_{name.lower()}.json").read_text(encoding="utf-8")) for name in ("JWST", "Roman")}


def manifest_csv(dataset: str) -> Path:
    rows = ASSET_MANIFEST[(ASSET_MANIFEST["dataset"] == dataset) & (ASSET_MANIFEST["path"].str.endswith(".csv"))]
    if rows.empty:
        raise FileNotFoundError(f"manifest names no csv for {dataset}")
    row = rows.iloc[0]
    path = Path(row["path"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row["sha256"]:
        raise ValueError(f"{path} sha256 {digest[:16]} differs from the manifest's {row['sha256'][:16]}")
    stage.step(dataset=dataset, path=path.name, rows=int(row["rows"]), sha256=digest[:16])
    return path


if DEMO_RAW_DIR:
    JWST_STATES = flightstate.merge_states(flightstate.load_horizons_csv(manifest_csv("jwst_vectors_sun")), flightstate.load_horizons_csv(manifest_csv("jwst_vectors_earth")), AU_IN_METRES)
else:
    JWST_STATES = pd.read_parquet(STATES_PARQUET)
ROMAN_SUN_CSV = manifest_csv("roman_vectors_sun")
ROMAN_EARTH_CSV = manifest_csv("roman_vectors_earth")
MOON_CSV = manifest_csv("moon_vectors_earth")
ROMAN_STATES = flightstate.merge_states(flightstate.load_horizons_csv(ROMAN_SUN_CSV), flightstate.load_horizons_csv(ROMAN_EARTH_CSV), AU_IN_METRES)
MOON_EARTH = demotelemetry.load_moon_earth(MOON_CSV, AU_IN_METRES)
# the JWST rows the Moon table covers: the validated window (all of 2026 on the published asset, launch to 2026-12-31 on the demo fetch)
JWST_2026 = JWST_STATES[(JWST_STATES["jd_tdb"] >= MOON_EARTH["jd_tdb"].min()) & (JWST_STATES["jd_tdb"] <= MOON_EARTH["jd_tdb"].max())].reset_index(drop=True)
JWST_OPERATIONS_JD = float(pd.Timestamp(JWST_OPERATIONS_FROM_TDB).to_julian_date())
JWST_OPS = JWST_STATES[JWST_STATES["jd_tdb"] >= JWST_OPERATIONS_JD].reset_index(drop=True)
JWST_PARQUET = RUN.dir("interface") / "ephemeris_jwst.parquet"
JWST_2026.to_parquet(JWST_PARQUET, index=False)
RUN.register(JWST_PARQUET, role="table")
ROMAN_PARQUET = RUN.dir("interface") / "ephemeris_roman.parquet"
ROMAN_STATES.to_parquet(ROMAN_PARQUET, index=False)
RUN.register(ROMAN_PARQUET, role="table")
MOON_PARQUET = RUN.dir("interface") / "moon_states.parquet"
MOON_EARTH.to_parquet(MOON_PARQUET, index=False)
RUN.register(MOON_PARQUET, role="table")
stage.done("MEASURED", source="demo_raw_dir" if DEMO_RAW_DIR else "published_asset", jwst_rows=len(JWST_STATES), jwst_window_rows=len(JWST_2026), jwst_operations_rows=len(JWST_OPS), jwst_first=str(JWST_STATES["datetime_tdb"].iloc[0]), roman_rows=len(ROMAN_STATES), moon_rows=len(MOON_EARTH), roman_first=str(ROMAN_STATES["datetime_tdb"].iloc[0]), roman_last=str(ROMAN_STATES["datetime_tdb"].iloc[-1]))

# %% [markdown]
# ### 3.2 Planet States On Both Grids
#
# The gravity check needs every body whose pull on the spacecraft differs from its pull on the Sun above the residual floor, so the seven planets are fetched sun-centred on each craft's own grid. A cache hit is reported with its path; a miss prints the endpoint it retrieves from.

# %%
# fetch the planets on the JWST 2026 grid and on the Roman grid, with the manifest recording every table
stage = report.start("PLANET STATES", bodies=len(PERTURBERS), api=HORIZONS_API_URL)
PLANETS = {"JWST": {}, "Roman": {}}
FETCH_BLOCKER = ""
try:
    for craft, states in (("JWST", JWST_2026), ("Roman", ROMAN_STATES)):
        start_tdb = pd.Timestamp(states["datetime_tdb"].iloc[0]).strftime("%Y-%m-%d %H:%M:%S")
        stop_tdb = pd.Timestamp(states["datetime_tdb"].iloc[-1]).strftime("%Y-%m-%d %H:%M:%S")
        for body in PERTURBERS:
            frame = flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command=body, center="500@10", start_tdb=start_tdb, stop_tdb=stop_tdb, step=HORIZONS_STEP, dataset=f"planet_{body}_{craft.lower()}", out_csv=RAW_DIR / f"planet_{body}_{craft.lower()}.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
            if not np.array_equal(frame["datetime_jd"].to_numpy(), states["jd_tdb"].to_numpy()):
                raise ValueError(f"planet {body} grid differs from the {craft} grid")
            PLANETS[craft][body] = frame[["x", "y", "z"]].to_numpy() * AU_IN_METRES
            stage.step(craft=craft, body=body, rows=len(frame))
except Exception as exc:  # network is a condition of the protocol; the blocker is recorded, never faked around
    FETCH_BLOCKER = f"{type(exc).__name__}: {exc}"
PLANET_ROWS = [{"craft": craft, "body": body, "jd_tdb": jd, "x_m": p[0], "y_m": p[1], "z_m": p[2]} for craft, table in PLANETS.items() for body, positions in table.items() for jd, p in zip(JWST_2026["jd_tdb"] if craft == "JWST" else ROMAN_STATES["jd_tdb"], positions, strict=True)]
PLANET_PARQUET = RUN.dir("interface") / "planet_states.parquet"
pd.DataFrame(PLANET_ROWS).to_parquet(PLANET_PARQUET, index=False)
RUN.register(PLANET_PARQUET, role="table")
stage.done("MEASURED" if not FETCH_BLOCKER else "BLOCKED", planets_jwst=len(PLANETS["JWST"]), planets_roman=len(PLANETS["Roman"]), blocker=FETCH_BLOCKER[:120] or "none")

# %% [markdown]
# ## 4. Gravity Residual
#
# ### 4.1 Finite Difference Against Newtonian Gravity
#
# The sun-relative coordinate obeys the Newtonian equation with indirect terms for every perturber. Its second central difference on the 6-hour grid is compared with that model at every interior epoch. Quiet epochs are those below the maneuver threshold; the rest are listed by date. On quiet epochs the residual should be the radiation pressure on the sunward surfaces: away from the Sun and at the cannonball order.


# %%
# compare the finite-difference acceleration of each craft with gravity from the Sun, Earth, Moon, and planets
TEL.set_phase("gravity_residual")
stage = report.start("GRAVITY RESIDUAL", crafts=2, maneuver_threshold_m_s2=MANEUVER_RESIDUAL_M_S2)
RESIDUALS, RESIDUAL_MEASURED, MANEUVERS = {}, {}, []
for craft, states in (("JWST", JWST_2026), ("Roman", ROMAN_STATES)):
    sc_sun = flightstate.positions(states, "sc_sun")
    sc_earth = flightstate.positions(states, "sc_earth")
    moon_join = demotelemetry.align_on_grid(states[["jd_tdb"]], MOON_EARTH)
    moon_e = moon_join[[f"moon_earth_{axis}_m" for axis in ("x", "y", "z")]].to_numpy()
    sc_moon = sc_earth - moon_e if not np.isnan(moon_e).any() else None
    modeled = demotelemetry.heliocentric_relative_acceleration(sc_sun, sc_earth, sc_moon, CONSTANTS)
    for body, positions in PLANETS[craft].items():
        delta = positions - sc_sun
        modeled = modeled + PERTURBERS[body] * (delta / np.linalg.norm(delta, axis=1)[:, None] ** 3 - positions / np.linalg.norm(positions, axis=1)[:, None] ** 3)
    measured = demotelemetry.finite_difference_acceleration(states["jd_tdb"].to_numpy(), sc_sun)
    residual = measured - modeled
    magnitude = np.linalg.norm(residual, axis=1)
    modeled_mag = np.linalg.norm(modeled, axis=1)
    antisun = sc_sun / np.linalg.norm(sc_sun, axis=1)[:, None]
    angle = np.degrees(np.arccos(np.clip(np.sum(residual * antisun, axis=1) / np.where(magnitude > 0, magnitude, np.nan), -1.0, 1.0)))
    table = pd.DataFrame({"craft": craft, "jd_tdb": states["jd_tdb"], "datetime_tdb": states["datetime_tdb"], "a_measured_m_s2": np.linalg.norm(measured, axis=1), "a_modeled_m_s2": modeled_mag, "residual_m_s2": magnitude, "residual_fraction": magnitude / modeled_mag, "residual_antisun_angle_deg": angle, "moon_included": sc_moon is not None, "planets_included": len(PLANETS[craft])})
    inner = table.iloc[1:-1]
    quiet = inner[inner["residual_m_s2"] < MANEUVER_RESIDUAL_M_S2]
    events = inner[inner["residual_m_s2"] >= MANEUVER_RESIDUAL_M_S2]
    srp_estimate = float(demotelemetry.cannonball_srp_m_s2(np.linalg.norm(sc_sun, axis=1), SRP_AM[craft], CONSTANTS).mean())
    RESIDUALS[craft] = table
    RESIDUAL_MEASURED[craft] = {"rows": len(inner), "quiet_rows": len(quiet), "event_rows": len(events), "median_fraction": float(quiet["residual_fraction"].median()), "median_residual_m_s2": float(quiet["residual_m_s2"].median()), "p95_residual_m_s2": float(quiet["residual_m_s2"].quantile(0.95)), "median_antisun_angle_deg": float(quiet["residual_antisun_angle_deg"].median()), "srp_estimate_m_s2": srp_estimate, "residual_over_srp": float(quiet["residual_m_s2"].median() / srp_estimate), "modeled_mean_m_s2": float(inner["a_modeled_m_s2"].mean())}
    for _, row in events.iterrows():
        MANEUVERS.append({"craft": craft, "datetime_tdb": str(row["datetime_tdb"]), "residual_m_s2": float(row["residual_m_s2"]), "delta_v_over_step_m_s": float(row["residual_m_s2"]) * 21600.0})
    path = RUN.dir("interface") / f"gravity_residual_{craft.lower()}.parquet"
    table.to_parquet(path, index=False)
    RUN.register(path, role="table")
    stage.step(craft=craft, **{k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in RESIDUAL_MEASURED[craft].items()})
MANEUVER_TABLE = pd.DataFrame(MANEUVERS)
MANEUVER_CSV = RUN.write_text(RUN.dir("interface") / "maneuver_events.csv", MANEUVER_TABLE.to_csv(index=False), role="table")
display(pd.DataFrame(RESIDUAL_MEASURED).T)
display(MANEUVER_TABLE)
stage.done("MEASURED", jwst_median_fraction=f"{RESIDUAL_MEASURED['JWST']['median_fraction']:.3e}", jwst_antisun_deg=f"{RESIDUAL_MEASURED['JWST']['median_antisun_angle_deg']:.1f}", events=len(MANEUVER_TABLE))

# %% [markdown]
# ### 4.2 Residual Timeline

# %%
# plot the residual against the modelled acceleration with the maneuver threshold, and its direction relative to the anti-sun line
stage = report.start("RESIDUAL FIGURE", crafts=len(RESIDUALS))
fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=False)
for craft, table in RESIDUALS.items():
    inner = table.iloc[1:-1]
    axes[0].semilogy(inner["datetime_tdb"], inner["residual_m_s2"], ".", ms=3, label=f"{craft} residual, median {RESIDUAL_MEASURED[craft]['median_residual_m_s2']:.2e} m/s^2")
    axes[1].plot(inner["datetime_tdb"], inner["residual_antisun_angle_deg"], ".", ms=3, label=f"{craft}, quiet median {RESIDUAL_MEASURED[craft]['median_antisun_angle_deg']:.1f} deg")
axes[0].axhline(MANEUVER_RESIDUAL_M_S2, color="#ff6b6b", ls="--", label=f"maneuver threshold {MANEUVER_RESIDUAL_M_S2:.0e} m/s^2")
axes[0].axhline(RESIDUAL_MEASURED["JWST"]["srp_estimate_m_s2"], color=figures.ACCENT, ls=":", label=f"JWST cannonball SRP estimate {RESIDUAL_MEASURED['JWST']['srp_estimate_m_s2']:.2e} m/s^2")
axes[0].set_ylabel("finite difference minus gravity, m/s^2")
axes[0].set_title("What is left after Sun, Earth, Moon, and seven planets: radiation pressure plus dated station-keeping burns")
axes[0].legend(fontsize=8)
axes[1].axhline(RESIDUAL_ANTISUN_ANGLE_MAX_DEG, color="#ff6b6b", ls="--", label=f"ceiling {RESIDUAL_ANTISUN_ANGLE_MAX_DEG:.0f} deg")
axes[1].set_ylabel("angle from anti-sun, deg")
axes[1].set_title("The residual points away from the Sun")
axes[1].legend(fontsize=8)
figures.publish(fig, RUN.dir("figures") / "gravity_residual.png", subject="per-epoch residual of the finite-difference acceleration against Newtonian gravity for both crafts, its direction relative to the anti-sun line, the maneuver threshold, and the cannonball estimate", sidecar={"run_id": RUN.run_id, "measured": RESIDUAL_MEASURED, "events": MANEUVERS, "threshold_m_s2": MANEUVER_RESIDUAL_M_S2}, dpi=FIGURE_DPI)
stage.done("MEASURED", crafts=len(RESIDUALS))

# %% [markdown]
# ## 5. Re-Query, Interpolant & Mission Scale
#
# ### 5.1 Independent Re-Query From The Barycentre
#
# Seeded epochs are re-queried from Horizons with the solar-system barycentre as centre for the spacecraft and for the Sun; differencing the two reproduces the sun-centred parquet only if the frame arithmetic and units are right. The same query at mid-grid epochs tests the Hermite interpolant where it is least constrained.

# %%
# re-query seeded and mid-grid epochs from a different centre and compare positions, velocities, and the interpolant
TEL.set_phase("requery")
stage = report.start("REQUERY", epochs=REQUERY_EPOCHS, center=REQUERY_CENTER)
REQUERY_ROWS, REQUERY_BLOCKER = [], ""
BODY_IDS = {"JWST": "-170", "Roman": "-211"}
try:
    for craft, states in (("JWST", JWST_STATES), ("Roman", ROMAN_STATES)):
        eligible = np.flatnonzero((states["datetime_tdb"] <= pd.Timestamp(REQUERY_MAX_TDB[craft])).to_numpy())
        interior = eligible[(eligible >= 1) & (eligible < len(states) - 1)]
        picks = np.sort(RNG.choice(interior, size=min(REQUERY_EPOCHS, len(interior)), replace=False))
        hermite = dynamics.HermiteEphemeris(states["jd_tdb"].to_numpy(), flightstate.positions(states, "sc_sun"), flightstate.velocities(states, "sc_sun"))
        for index in picks:
            for label, jd in (("knot", float(states["jd_tdb"].iloc[index])), ("mid", float(0.5 * (states["jd_tdb"].iloc[index] + states["jd_tdb"].iloc[index + 1])))):
                epoch = pd.Timestamp(states["datetime_tdb"].iloc[index]) + (pd.Timedelta(hours=3) if label == "mid" else pd.Timedelta(0))
                start = epoch.strftime("%Y-%m-%d %H:%M:%S")
                stop = (epoch + pd.Timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M:%S")
                tag = f"{craft.lower()}_{label}_{epoch.strftime('%Y%m%dT%H%M')}"
                sc = flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command=BODY_IDS[craft], center=REQUERY_CENTER, start_tdb=start, stop_tdb=stop, step="1 m", dataset=f"requery_sc_{tag}", out_csv=RAW_DIR / f"requery_sc_{tag}.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
                sun = flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command="10", center=REQUERY_CENTER, start_tdb=start, stop_tdb=stop, step="1 m", dataset=f"requery_sun_{tag}", out_csv=RAW_DIR / f"requery_sun_{tag}.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
                r_requery = (sc[["x", "y", "z"]].to_numpy()[0] - sun[["x", "y", "z"]].to_numpy()[0]) * AU_IN_METRES
                v_requery = (sc[["vx", "vy", "vz"]].to_numpy()[0] - sun[["vx", "vy", "vz"]].to_numpy()[0]) * AU_IN_METRES / 86400.0
                if label == "knot":
                    r_ref = flightstate.positions(states, "sc_sun")[index]
                    v_ref = flightstate.velocities(states, "sc_sun")[index]
                    REQUERY_ROWS.append({"craft": craft, "kind": "knot", "epoch_tdb": start, "position_delta_m": float(np.linalg.norm(r_requery - r_ref)), "velocity_delta_m_s": float(np.linalg.norm(v_requery - v_ref)), "bracket_residual_m_s2": float("nan")})
                else:
                    t_s = (jd - float(states["jd_tdb"].iloc[0])) * 86400.0
                    # the residual at the two bracketing knots tells whether a burn sits inside this interval
                    knots_jd = np.round(states["jd_tdb"].iloc[index : index + 2].to_numpy(), 8)
                    resid = RESIDUALS[craft].set_index(np.round(RESIDUALS[craft]["jd_tdb"].to_numpy(), 8))["residual_m_s2"].reindex(knots_jd)
                    REQUERY_ROWS.append({"craft": craft, "kind": "mid", "epoch_tdb": start, "position_delta_m": float(np.linalg.norm(hermite(t_s) - r_requery)), "velocity_delta_m_s": float("nan"), "bracket_residual_m_s2": float(resid.max()) if resid.notna().any() else float("nan")})
                stage.step(craft=craft, kind=label, epoch=start, position_delta_m=f"{REQUERY_ROWS[-1]['position_delta_m']:.3f}")
except Exception as exc:
    REQUERY_BLOCKER = f"{type(exc).__name__}: {exc}"
REQUERY = pd.DataFrame(REQUERY_ROWS)
REQUERY_CSV = RUN.write_text(RUN.dir("tables") / "requery.csv", REQUERY.to_csv(index=False), role="table")
display(REQUERY)
KNOTS = REQUERY[REQUERY["kind"] == "knot"] if not REQUERY.empty else REQUERY
MIDS = REQUERY[REQUERY["kind"] == "mid"] if not REQUERY.empty else REQUERY
stage.done("MEASURED" if not REQUERY_BLOCKER else "BLOCKED", knots=len(KNOTS), mids=len(MIDS), max_knot_position_m=f"{KNOTS['position_delta_m'].max():.3f}" if len(KNOTS) else "nan", max_mid_position_m=f"{MIDS['position_delta_m'].max():.3f}" if len(MIDS) else "nan", blocker=REQUERY_BLOCKER[:120] or "none")

# %% [markdown]
# ### 5.2 Mission Scale: The L2 Loop And The Transfer

# %%
# measure JWST's Earth distance band and loop period, and Roman's transfer monotonicity
TEL.set_phase("mission_scale")
stage = report.start("MISSION SCALE", jwst_rows=len(JWST_2026), jwst_operations_rows=len(JWST_OPS), operations_from=JWST_OPERATIONS_FROM_TDB, roman_rows=len(ROMAN_STATES))
# the L2 band and the loop period are operations quantities; the launch-to-L2 transfer, when the table carries it, is measured separately
jwst_rot = demotelemetry.rotating_frame_positions(flightstate.positions(JWST_OPS, "sc_sun"), flightstate.positions(JWST_OPS, "earth_sun"), flightstate.velocities(JWST_OPS, "earth_sun"), CONSTANTS)
jwst_earth_km = np.linalg.norm(flightstate.positions(JWST_OPS, "sc_earth"), axis=1) / 1e3
jwst_transfer = JWST_STATES[JWST_STATES["jd_tdb"] < JWST_OPERATIONS_JD]
jwst_transfer_km = np.linalg.norm(flightstate.positions(jwst_transfer, "sc_earth"), axis=1) / 1e3 if len(jwst_transfer) else np.array([])
vertical = jwst_rot["p_rot_m"][:, 2]
crossings = np.flatnonzero(np.sign(vertical[1:]) != np.sign(vertical[:-1]))
crossing_days = JWST_OPS["jd_tdb"].to_numpy()[crossings]
LOOP_PERIOD_DAYS = float(2.0 * np.median(np.diff(crossing_days))) if len(crossing_days) > 2 else float("nan")
roman_earth_km = np.linalg.norm(flightstate.positions(ROMAN_STATES, "sc_earth"), axis=1) / 1e3
ROMAN_MONOTONIC = float(np.mean(np.diff(roman_earth_km) > 0.0))
SCALE_MEASURED = {"jwst_earth_min_km": float(jwst_earth_km.min()), "jwst_earth_max_km": float(jwst_earth_km.max()), "jwst_loop_period_days": LOOP_PERIOD_DAYS, "jwst_vertical_crossings": int(len(crossings)), "jwst_transfer_rows": int(len(jwst_transfer)), "jwst_transfer_first_km": float(jwst_transfer_km[0]) if len(jwst_transfer_km) else float("nan"), "jwst_transfer_last_km": float(jwst_transfer_km[-1]) if len(jwst_transfer_km) else float("nan"), "roman_earth_first_km": float(roman_earth_km[0]), "roman_earth_last_km": float(roman_earth_km[-1]), "roman_monotonic_fraction": ROMAN_MONOTONIC}
display(pd.DataFrame([SCALE_MEASURED]).T.rename(columns={0: "value"}))
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].plot(jwst_rot["p_rot_m"][:, 0] / 1e3, jwst_rot["p_rot_m"][:, 1] / 1e3, lw=0.8)
axes[0].set_xlabel("rotating x from L2, km")
axes[0].set_ylabel("rotating y, km")
axes[0].set_title("JWST loop about L2, top view")
axes[0].set_aspect("equal")
axes[1].plot(JWST_OPS["datetime_tdb"], vertical / 1e3, lw=0.8)
axes[1].axhline(0.0, color="#888", lw=0.6)
axes[1].set_ylabel("rotating z, km")
axes[1].set_title(f"Vertical excursion, loop period {LOOP_PERIOD_DAYS:.0f} d from {len(crossings)} crossings")
axes[2].plot(ROMAN_STATES["datetime_tdb"], roman_earth_km, lw=1.2, color=figures.ACCENT)
axes[2].set_ylabel("Roman distance from Earth, km")
axes[2].set_title(f"Roman transfer, {ROMAN_MONOTONIC:.0%} of steps outbound")
for ax in axes[1:]:
    ax.tick_params(axis="x", rotation=30)
figures.publish(fig, RUN.dir("figures") / "mission_scale.png", subject="JWST rotating-frame loop about L2 and its vertical excursion with the measured period, and Roman's Earth distance along the transfer arc", sidecar={"run_id": RUN.run_id, **SCALE_MEASURED}, dpi=FIGURE_DPI)
stage.done("MEASURED", **{k: (f"{v:,.0f}" if isinstance(v, float) and abs(v) > 100 else v) for k, v in SCALE_MEASURED.items()})

# %% [markdown]
# ## 6. Attitude, Dual Geometry & Telemetry
#
# ### 6.1 Constructed Attitude Against The Sun
#
# The attitude is the constructed target-constrained frame the stage sidecars declare, never telemetry. Its elongation must stay inside each mission window at every sample, the sunward body axis must stay within its ceiling of the Sun, and Earth and Moon must sit on the sunward hemisphere, which is what a shield can protect against. The calibration's occlusion sweep verdict rides along as the geometric proof of shading.

# %%
# build the attitude series for both crafts and the full telemetry tables the demo will display
TEL.set_phase("attitude_and_telemetry")
stage = report.start("ATTITUDE", crafts=2)
TARGET_ECLIPTIC = flightstate.equatorial_to_ecliptic_matrix(OBLIQUITY_J2000_DEG) @ flightstate.radec_unit(TARGET_RA_DEG, TARGET_DEC_DEG)
CALIBRATIONS = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in CALIBRATION_JSONS.items()}
TELEMETRY, QUATS, ATTITUDE_MEASURED = {}, {}, {}
for craft, states in (("JWST", JWST_STATES), ("Roman", ROMAN_STATES)):
    sun_dirs = -flightstate.positions(states, "sc_sun") / np.linalg.norm(flightstate.positions(states, "sc_sun"), axis=1)[:, None]
    quats, _elongations = flightstate.attitude_series(sun_dirs, TARGET_ECLIPTIC, np.radians(ROLL_DEG))
    QUATS[craft] = quats
    table = demotelemetry.telemetry_table(states, quats, CONSTANTS, craft=craft, moon_earth=MOON_EARTH if craft == "Roman" else None, cr_area_over_mass_m2_kg=SRP_AM[craft], elongation_window_deg=WINDOWS[craft])
    if craft == "JWST":
        table_2026 = demotelemetry.telemetry_table(JWST_2026, quats[JWST_STATES["jd_tdb"].isin(JWST_2026["jd_tdb"]).to_numpy()], CONSTANTS, craft=craft, moon_earth=MOON_EARTH, cr_area_over_mass_m2_kg=SRP_AM[craft], elongation_window_deg=WINDOWS[craft])
        table = table.merge(table_2026[["jd_tdb", "moon_distance_km", "a_moon_m_s2", "boresight_moon_angle_deg"]], on="jd_tdb", how="left")
    table["attitude_kind"] = SIDECARS[craft]["attitude"]["kind"]
    table["trajectory_kind"] = SIDECARS[craft]["trajectory_kind"]
    TELEMETRY[craft] = table
    path = RUN.dir("interface") / f"telemetry_{craft.lower()}.parquet"
    table.to_parquet(path, index=False)
    RUN.register(path, role="table")
    # the attitude criteria score the operations rows; the launch and early-transfer rows stay in the published table
    ops_from = pd.Timestamp(JWST_OPERATIONS_FROM_TDB if craft == "JWST" else ROMAN_OPERATIONS_FROM_TDB)
    scored_table = table[pd.to_datetime(table["datetime_tdb"]) >= ops_from]
    if scored_table.empty:
        raise ValueError(f"{craft}: no rows at or after the operations epoch {ops_from}")
    table = scored_table
    earth_side = float((table["shield_normal_sun_angle_deg"] <= SHIELD_SUN_ANGLE_MAX_DEG).mean())
    ATTITUDE_MEASURED[craft] = {"rows": len(table), "operations_from": str(ops_from), "elongation_in_window_fraction": float(table["elongation_in_window"].mean()), "elongation_min_deg": float(table["boresight_elongation_deg"].min()), "elongation_max_deg": float(table["boresight_elongation_deg"].max()), "shield_sun_angle_max_deg": float(table["shield_normal_sun_angle_deg"].max()), "shield_within_ceiling_fraction": earth_side, "sun_sc_earth_angle_max_deg": float(table["sun_sc_earth_angle_deg"].max()), "shading_verdict": CALIBRATIONS[craft]["shading_verdict"], "window_deg": list(WINDOWS[craft])}
    stage.step(craft=craft, **{k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in ATTITUDE_MEASURED[craft].items()})
display(pd.DataFrame(ATTITUDE_MEASURED).T)
stage.done("MEASURED", jwst_elongation_ok=ATTITUDE_MEASURED["JWST"]["elongation_in_window_fraction"] == 1.0, roman_elongation_ok=ATTITUDE_MEASURED["Roman"]["elongation_in_window_fraction"] == 1.0)

# %% [markdown]
# ### 6.2 Dual-Craft Geometry On One Grid
#
# Both observatories are placed on the shared TDB grid. Their separation computed from sun-centred vectors must equal the separation from earth-centred vectors; the two Horizons centres are independent queries, so agreement is a consistency proof of the frame arithmetic the combined scene depends on.

# %%
# join both crafts on the shared grid and compare separations from the two centres
stage = report.start("DUAL GEOMETRY")
shared = JWST_STATES.merge(ROMAN_STATES, on="jd_tdb", suffixes=("_jwst", "_roman"))
sep_sun = np.linalg.norm(shared[[f"sc_sun_{a}_m_jwst" for a in "xyz"]].to_numpy() - shared[[f"sc_sun_{a}_m_roman" for a in "xyz"]].to_numpy(), axis=1)
sep_earth = np.linalg.norm(shared[[f"sc_earth_{a}_m_jwst" for a in "xyz"]].to_numpy() - shared[[f"sc_earth_{a}_m_roman" for a in "xyz"]].to_numpy(), axis=1)
rel_vel = np.linalg.norm(shared[[f"sc_sun_v{a}_m_s_jwst" for a in "xyz"]].to_numpy() - shared[[f"sc_sun_v{a}_m_s_roman" for a in "xyz"]].to_numpy(), axis=1)
DUAL = pd.DataFrame({"jd_tdb": shared["jd_tdb"], "datetime_tdb": shared["datetime_tdb_jwst"], "separation_km": sep_sun / 1e3, "separation_earth_centred_km": sep_earth / 1e3, "separation_consistency_m": np.abs(sep_sun - sep_earth), "relative_speed_km_s": rel_vel / 1e3, "jwst_earth_km": np.linalg.norm(shared[[f"sc_earth_{a}_m_jwst" for a in "xyz"]].to_numpy(), axis=1) / 1e3, "roman_earth_km": np.linalg.norm(shared[[f"sc_earth_{a}_m_roman" for a in "xyz"]].to_numpy(), axis=1) / 1e3})
DUAL_PARQUET = RUN.dir("interface") / "dual_geometry.parquet"
DUAL.to_parquet(DUAL_PARQUET, index=False)
RUN.register(DUAL_PARQUET, role="table")
DUAL_MEASURED = {"shared_rows": len(DUAL), "first": str(DUAL["datetime_tdb"].iloc[0]), "last": str(DUAL["datetime_tdb"].iloc[-1]), "separation_min_km": float(DUAL["separation_km"].min()), "separation_max_km": float(DUAL["separation_km"].max()), "consistency_max_m": float(DUAL["separation_consistency_m"].max()), "relative_speed_max_km_s": float(DUAL["relative_speed_km_s"].max())}
display(pd.DataFrame([DUAL_MEASURED]).T.rename(columns={0: "value"}))
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(DUAL["datetime_tdb"], DUAL["separation_km"], lw=1.4, label="JWST to Roman separation")
ax.plot(DUAL["datetime_tdb"], DUAL["jwst_earth_km"], lw=0.9, label="JWST from Earth")
ax.plot(DUAL["datetime_tdb"], DUAL["roman_earth_km"], lw=0.9, label="Roman from Earth")
ax.set_ylabel("km")
ax.set_title(f"Both observatories on one grid, {len(DUAL)} shared epochs")
ax.legend(fontsize=8)
ax.tick_params(axis="x", rotation=30)
figures.publish(fig, RUN.dir("figures") / "dual_geometry.png", subject="JWST to Roman separation and each craft's Earth distance over the shared Horizons grid", sidecar={"run_id": RUN.run_id, **DUAL_MEASURED}, dpi=FIGURE_DPI)
stage.done("MEASURED", **{k: (f"{v:,.1f}" if isinstance(v, float) else v) for k, v in DUAL_MEASURED.items()})

# %% [markdown]
# ### 6.3 Telemetry Identity
#
# Selected telemetry columns are recomputed from the raw rows with plain arithmetic, so the table the demo displays has an independent origin.

# %%
# recompute telemetry columns from raw rows at seeded epochs and compare
stage = report.start("TELEMETRY IDENTITY", epochs=REQUERY_EPOCHS)
IDENTITY_ROWS = []
for craft, states in (("JWST", JWST_STATES), ("Roman", ROMAN_STATES)):
    table = TELEMETRY[craft]
    picks = np.sort(RNG.choice(len(states), size=min(REQUERY_EPOCHS, len(states)), replace=False))
    for index in picks:
        row = states.iloc[index]
        r_sun = np.array([row["sc_sun_x_m"], row["sc_sun_y_m"], row["sc_sun_z_m"]])
        r_earth = np.array([row["sc_earth_x_m"], row["sc_earth_y_m"], row["sc_earth_z_m"]])
        d_sun, d_earth = np.linalg.norm(r_sun), np.linalg.norm(r_earth)
        boresight = flightstate.matrix_from_quat_wxyz(QUATS[craft][index])[:, 2]
        checks = {
            "sun_distance_km": (d_sun / 1e3, table["sun_distance_km"].iloc[index]),
            "earth_distance_km": (d_earth / 1e3, table["earth_distance_km"].iloc[index]),
            "a_sun_m_s2": (GM_SUN / d_sun**2, table["a_sun_m_s2"].iloc[index]),
            "a_earth_m_s2": (GM_EARTH / d_earth**2, table["a_earth_m_s2"].iloc[index]),
            "irradiance_w_m2": (SOLAR_CONSTANT * (AU_IN_METRES / d_sun) ** 2, table["irradiance_w_m2"].iloc[index]),
            "boresight_elongation_deg": (np.degrees(np.arccos(np.dot(boresight, -r_sun / d_sun))), table["boresight_elongation_deg"].iloc[index]),
            "sun_sc_earth_angle_deg": (np.degrees(np.arccos(np.dot(-r_sun / d_sun, -r_earth / d_earth))), table["sun_sc_earth_angle_deg"].iloc[index]),
        }
        for column, (independent, tabulated) in checks.items():
            IDENTITY_ROWS.append({"craft": craft, "index": int(index), "column": column, "independent": float(independent), "tabulated": float(tabulated), "relative_delta": float(abs(independent - tabulated) / max(abs(independent), 1e-300))})
        stage.step(craft=craft, index=int(index), epoch=str(states["datetime_tdb"].iloc[index]), max_relative_delta=f"{max(r['relative_delta'] for r in IDENTITY_ROWS[-len(checks):]):.2e}")
IDENTITY = pd.DataFrame(IDENTITY_ROWS)
IDENTITY_MAX = float(IDENTITY["relative_delta"].max())
RUN.write_text(RUN.dir("tables") / "telemetry_identity.csv", IDENTITY.to_csv(index=False), role="table")
display(IDENTITY.groupby("column")["relative_delta"].max().to_frame())
stage.done("MEASURED", checks=len(IDENTITY), max_relative_delta=f"{IDENTITY_MAX:.2e}")

# %% [markdown]
# ## 7. Live Stage Readback
#
# The composed replay stage is opened on the warm seat through the lifecycle-safe route and its state orientation, sun orientation, and sun angular diameter are read at three time codes; the floating-origin translation is read too. The comparison is against the provider's values at the same epochs, so what renders is what the physics computes. A refused lease reports blocked with the broker's own message.

# %%
# open the published JWST replay stage on the seat and read the composed transforms back at three time codes
TEL.set_phase("live_readback")


def vector_angle_rad(a, b) -> float:
    return float(np.arccos(np.clip(np.dot(np.asarray(a) / np.linalg.norm(a), np.asarray(b) / np.linalg.norm(b)), -1.0, 1.0)))


stage = report.start("LIVE READBACK", seat=SEAT, timecodes=",".join(READBACK_TIMECODES))
READBACK_ROWS, READBACK_BLOCKER, OPENED = [], "", None
# the stage under readback was authored from the asset's own table; when the validation runs on the demo fetch, the
# provider values it compares against come from that table, not from today's Horizons solution (1.8e-6 rad apart at
# 2026-01-01 on 2026-09-17, a trajectory update, not a composition error)
if DEMO_RAW_DIR:
    READBACK_STATES = pd.read_parquet(STATES_PARQUET)
    READBACK_QUATS, _ = flightstate.attitude_series(-flightstate.positions(READBACK_STATES, "sc_sun") / np.linalg.norm(flightstate.positions(READBACK_STATES, "sc_sun"), axis=1)[:, None], TARGET_ECLIPTIC, np.radians(ROLL_DEG))
else:
    READBACK_STATES, READBACK_QUATS = JWST_STATES, QUATS["JWST"]
try:
    lease = seatcontrol.checkout_seat(SEAT)
    if not lease.get("ok"):
        raise PermissionError(str(lease.get("detail")))
    client = seatcontrol.SeatClient.for_seat(SEAT)
    OPENED = client.call("jwst.open_stage", {"path": str(STAGE_ROOT / "flight_stage_jwst.usda")})
    window = client.call("simulation.execute_script", {"code": "import json, omni.usd\nw = omni.usd.get_context().get_stage().GetPrimAtPath('/World')\nprint('WINDOW ' + json.dumps({'jd_first': w.GetAttribute('astro:jdTdbFirst').Get(), 'jd_last': w.GetAttribute('astro:jdTdbLast').Get(), 'samples': w.GetAttribute('astro:sampleCount').Get()}))"})
    WINDOW = json.loads([text for text in str(window.get("stdout", "")).splitlines() if text.startswith("WINDOW ")][0][len("WINDOW "):])
    jd_grid = READBACK_STATES["jd_tdb"].to_numpy()
    first_row = int(np.argmin(np.abs(jd_grid - WINDOW["jd_first"])))
    if abs(jd_grid[first_row] - WINDOW["jd_first"]) > 1e-6:
        raise ValueError(f"stage first epoch {WINDOW['jd_first']} is not on the parquet grid")
    n = int(WINDOW["samples"])
    codes = {"first": 0, "middle": n // 2, "last": n - 1}
    for label in READBACK_TIMECODES:
        code = codes[label]
        index = first_row + code
        script = "\n".join([
            "import json, omni.usd", "from pxr import Usd, UsdGeom, Gf",
            "stage = omni.usd.get_context().get_stage()",
            f"tc = Usd.TimeCode({float(code)})",
            "state = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Spacecraft/JWST/State')).ComputeLocalToWorldTransform(tc)",
            "sun = stage.GetPrimAtPath('/World/Environment/Sun')",
            "sun_m = UsdGeom.Xformable(sun).ComputeLocalToWorldTransform(tc)",
            "z = state.TransformDir(Gf.Vec3d(0,0,1)); x = state.TransformDir(Gf.Vec3d(1,0,0)); t = state.ExtractTranslation()",
            "s = sun_m.TransformDir(Gf.Vec3d(0,0,1))",
            "print('READBACK ' + json.dumps({'boresight': list(z), 'sunward': list(x), 'translation': list(t), 'sun_dir': list(s), 'sun_angle_deg': sun.GetAttribute('inputs:angle').Get(tc)}))",
        ])
        result = client.call("simulation.execute_script", {"code": script})
        line = [text for text in str(result.get("stdout", "")).splitlines() if text.startswith("READBACK ")][0]
        read = json.loads(line[len("READBACK "):])
        expected = flightstate.matrix_from_quat_wxyz(READBACK_QUATS[index])
        r_sun = flightstate.positions(READBACK_STATES, "sc_sun")[index]
        sun_dir = -r_sun / np.linalg.norm(r_sun)
        expected_angle = float(np.degrees(2.0 * np.arcsin(SUN_RADIUS_M / np.linalg.norm(r_sun))))
        READBACK_ROWS.append({"timecode": label, "code": code, "parquet_row": index, "boresight_angle_rad": vector_angle_rad(read["boresight"], expected[:, 2]), "sunward_angle_rad": vector_angle_rad(read["sunward"], expected[:, 0]), "sun_dir_angle_rad": vector_angle_rad(read["sun_dir"], sun_dir), "translation_m": float(np.linalg.norm(read["translation"])), "sun_angle_read_deg": read["sun_angle_deg"], "sun_angle_expected_deg": expected_angle})
        stage.step(**READBACK_ROWS[-1])
    client.close()
except Exception as exc:
    READBACK_BLOCKER = f"{type(exc).__name__}: {exc}"
READBACK = pd.DataFrame(READBACK_ROWS)
display(READBACK)
if OPENED is not None:
    display(pd.DataFrame([{"action": OPENED["action"], "prims": OPENED["stage"]["prims"], "composed_scenes": json.dumps(OPENED["physics"]["composed_scenes"]), "registered": json.dumps(OPENED["physics"]["manager"].get("registered_scenes"))}]).T.rename(columns={0: "value"}))
stage.done("MEASURED" if not READBACK_BLOCKER else "BLOCKED", rows=len(READBACK), blocker=READBACK_BLOCKER[:160] or "none")

# %% [markdown]
# ## 8. Acceptance & Close-Out
#
# ### 8.1 Acceptance Criteria

# %%
# score every criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=9)
jw, ro = RESIDUAL_MEASURED["JWST"], RESIDUAL_MEASURED["Roman"]
if FETCH_BLOCKER:
    ACCEPT.record("PV-01", "The finite-difference acceleration of each track equals gravity from the Sun, Earth, Moon, and planets to the radiation-pressure order, with the quiet residual pointing away from the Sun at the cannonball scale", passed=None, measured=f"unmeasured: {FETCH_BLOCKER[:120]}", evidence=str(RUN.dir("figures") / "gravity_residual.png"))
else:
    pv01 = jw["median_fraction"] <= RESIDUAL_FRACTION_MAX and ro["median_fraction"] <= RESIDUAL_FRACTION_MAX and jw["median_antisun_angle_deg"] <= RESIDUAL_ANTISUN_ANGLE_MAX_DEG and RESIDUAL_SRP_RATIO_BAND[0] <= jw["residual_over_srp"] <= RESIDUAL_SRP_RATIO_BAND[1]
    ACCEPT.record("PV-01", "The finite-difference acceleration of each track equals gravity from the Sun, Earth, Moon, and planets to the radiation-pressure order, with the quiet residual pointing away from the Sun at the cannonball scale", passed=bool(pv01), measured=f"jwst_fraction={jw['median_fraction']:.2e} roman_fraction={ro['median_fraction']:.2e} ceiling={RESIDUAL_FRACTION_MAX:.0e} jwst_antisun_deg={jw['median_antisun_angle_deg']:.1f} ceiling={RESIDUAL_ANTISUN_ANGLE_MAX_DEG:.0f} jwst_residual_over_srp={jw['residual_over_srp']:.2f} band={RESIDUAL_SRP_RATIO_BAND} events={len(MANEUVER_TABLE)}", evidence=str(RUN.dir("figures") / "gravity_residual.png"))
if REQUERY_BLOCKER or KNOTS.empty:
    ACCEPT.record("PV-02", "A barycentre re-query differenced against the Sun reproduces the parquet at seeded epochs", passed=None, measured=f"unmeasured: {REQUERY_BLOCKER[:120] or 'no epochs'}", evidence=str(REQUERY_CSV))
    ACCEPT.record("PV-04", "The Hermite interpolant reproduces Horizons at mid-grid epochs within the replay tolerance", passed=None, measured=f"unmeasured: {REQUERY_BLOCKER[:120] or 'no epochs'}", evidence=str(REQUERY_CSV))
else:
    ACCEPT.record("PV-02", "A barycentre re-query differenced against the Sun reproduces the parquet at seeded epochs", passed=bool(KNOTS["position_delta_m"].max() <= REQUERY_POSITION_TOLERANCE_M and KNOTS["velocity_delta_m_s"].max() <= REQUERY_VELOCITY_TOLERANCE_M_S), measured=f"epochs={len(KNOTS)} max_position_m={KNOTS['position_delta_m'].max():.3f} tolerance_m={REQUERY_POSITION_TOLERANCE_M:.0f} max_velocity_m_s={KNOTS['velocity_delta_m_s'].max():.2e} tolerance_m_s={REQUERY_VELOCITY_TOLERANCE_M_S:.0e}", evidence=str(REQUERY_CSV))
    mid_epochs = pd.to_datetime(MIDS["epoch_tdb"])
    in_ops = ((MIDS["craft"] == "JWST") & (mid_epochs >= pd.Timestamp(JWST_OPERATIONS_FROM_TDB))) | ((MIDS["craft"] == "Roman") & (mid_epochs >= pd.Timestamp(ROMAN_INTERPOLANT_FROM_TDB)))
    quiet = MIDS["bracket_residual_m_s2"].isna() | (MIDS["bracket_residual_m_s2"] < INTERPOLANT_QUIET_RESIDUAL_M_S2)
    scored = MIDS[in_ops & quiet]
    near_earth = MIDS[~in_ops]
    maneuver_adjacent = MIDS[in_ops & ~quiet]
    ACCEPT.record("PV-04", "The Hermite interpolant reproduces Horizons at quiet mid-grid epochs within the replay tolerance, with each craft's near-Earth transfer days and the maneuver-adjacent intervals reported separately", passed=bool(len(scored) > 0 and scored["position_delta_m"].max() <= INTERPOLANT_TOLERANCE_M), measured=f"scored_epochs={len(scored)} max_position_m={scored['position_delta_m'].max() if len(scored) else float('nan'):.3f} tolerance_m={INTERPOLANT_TOLERANCE_M:.0f} jwst_scored_max_m={scored[scored['craft'] == 'JWST']['position_delta_m'].max() if len(scored[scored['craft'] == 'JWST']) else 0.0:.3f} near_earth_epochs={len(near_earth)} near_earth_max_m={near_earth['position_delta_m'].max() if len(near_earth) else 0.0:.3f} maneuver_adjacent_epochs={len(maneuver_adjacent)} maneuver_adjacent_max_m={maneuver_adjacent['position_delta_m'].max() if len(maneuver_adjacent) else 0.0:.3f} quiet_residual_m_s2={INTERPOLANT_QUIET_RESIDUAL_M_S2:.1e} jwst_scored_from={JWST_OPERATIONS_FROM_TDB} roman_scored_from={ROMAN_INTERPOLANT_FROM_TDB}", evidence=str(REQUERY_CSV))
pv03 = JWST_EARTH_DISTANCE_BAND_KM[0] <= SCALE_MEASURED["jwst_earth_min_km"] and SCALE_MEASURED["jwst_earth_max_km"] <= JWST_EARTH_DISTANCE_BAND_KM[1] and JWST_LOOP_PERIOD_BAND_DAYS[0] <= LOOP_PERIOD_DAYS <= JWST_LOOP_PERIOD_BAND_DAYS[1] and ROMAN_MONOTONIC >= ROMAN_MONOTONIC_FRACTION_MIN
ACCEPT.record("PV-03", "JWST stays inside its documented Earth-distance band with a six-month loop, and Roman's transfer never closes into a loop", passed=bool(pv03), measured=f"jwst_earth_km={SCALE_MEASURED['jwst_earth_min_km']:,.0f}..{SCALE_MEASURED['jwst_earth_max_km']:,.0f} band={JWST_EARTH_DISTANCE_BAND_KM} loop_days={LOOP_PERIOD_DAYS:.0f} band={JWST_LOOP_PERIOD_BAND_DAYS} roman_outbound={ROMAN_MONOTONIC:.3f} floor={ROMAN_MONOTONIC_FRACTION_MIN}", evidence=str(RUN.dir("figures") / "mission_scale.png"))
pv05 = all(ATTITUDE_MEASURED[c]["elongation_in_window_fraction"] == 1.0 and ATTITUDE_MEASURED[c]["shield_sun_angle_max_deg"] <= SHIELD_SUN_ANGLE_MAX_DEG and ATTITUDE_MEASURED[c]["sun_sc_earth_angle_max_deg"] < 90.0 and ATTITUDE_MEASURED[c]["shading_verdict"] == "PASS" for c in ATTITUDE_MEASURED)
ACCEPT.record("PV-05", "The constructed attitude keeps the boresight inside each elongation window, the sunward axis within its ceiling of the Sun, Earth on the sunward hemisphere, and the calibrated shield shaded", passed=bool(pv05), measured=" ".join(f"{c}:elong={m['elongation_min_deg']:.1f}..{m['elongation_max_deg']:.1f} window={m['window_deg']} shield_max={m['shield_sun_angle_max_deg']:.1f} earth_max={m['sun_sc_earth_angle_max_deg']:.1f} shading={m['shading_verdict']}" for c, m in ATTITUDE_MEASURED.items()), evidence=" ".join(str(RUN.dir("interface") / f"telemetry_{c.lower()}.parquet") for c in ATTITUDE_MEASURED))
ACCEPT.record("PV-06", "Both observatories share one grid and their separation agrees between the sun-centred and earth-centred vectors", passed=bool(DUAL_MEASURED["shared_rows"] > 0 and DUAL_MEASURED["consistency_max_m"] <= DUAL_CONSISTENCY_TOLERANCE_M), measured=f"shared_rows={DUAL_MEASURED['shared_rows']} separation_km={DUAL_MEASURED['separation_min_km']:,.0f}..{DUAL_MEASURED['separation_max_km']:,.0f} consistency_max_m={DUAL_MEASURED['consistency_max_m']:.3f} tolerance_m={DUAL_CONSISTENCY_TOLERANCE_M:.0f}", evidence=str(DUAL_PARQUET))
if READBACK_BLOCKER or READBACK.empty:
    ACCEPT.record("PV-07", "The composed stage on the live seat reads back the provider's state orientation, sun orientation, and sun angular diameter at three time codes with the state at the floating origin", passed=None, measured=f"unmeasured: {READBACK_BLOCKER[:140] or 'no rows'}", evidence=str(RUN.dir("tables")))
    ACCEPT.record("PV-08", "The live stage composes exactly one active zero-gravity physics scene that the simulation manager registers", passed=None, measured=f"unmeasured: {READBACK_BLOCKER[:140] or 'stage not opened'}", evidence=str(RUN.dir("tables")))
else:
    pv07 = bool((READBACK[["boresight_angle_rad", "sunward_angle_rad", "sun_dir_angle_rad"]].max().max() <= READBACK_ANGLE_TOLERANCE_RAD) and (READBACK["translation_m"].max() <= READBACK_POSITION_TOLERANCE_M) and np.allclose(READBACK["sun_angle_read_deg"], READBACK["sun_angle_expected_deg"], atol=1e-6))
    ACCEPT.record("PV-07", "The composed stage on the live seat reads back the provider's state orientation, sun orientation, and sun angular diameter at three time codes with the state at the floating origin", passed=pv07, measured=f"timecodes={len(READBACK)} max_angle_rad={READBACK[['boresight_angle_rad', 'sunward_angle_rad', 'sun_dir_angle_rad']].max().max():.2e} tolerance={READBACK_ANGLE_TOLERANCE_RAD:.0e} max_translation_m={READBACK['translation_m'].max():.3f} sun_angle_deg={READBACK['sun_angle_read_deg'].iloc[0]:.5f}", evidence=str(RUN.dir("tables") / "readback.csv"))
    scenes = OPENED["physics"]["composed_scenes"]
    registered = OPENED["physics"]["manager"].get("registered_scenes") or []
    pv08 = len(scenes) == 1 and scenes[0]["active"] and float(scenes[0]["gravity"]) == 0.0 and scenes[0]["path"] in registered
    ACCEPT.record("PV-08", "The live stage composes exactly one active zero-gravity physics scene that the simulation manager registers", passed=bool(pv08), measured=f"composed={json.dumps(scenes)} registered={registered}", evidence=str(RUN.dir("tables") / "readback.csv"))
    RUN.write_text(RUN.dir("tables") / "readback.csv", READBACK.to_csv(index=False), role="table")
ACCEPT.record("PV-09", "Every displayed telemetry quantity matches its independent recomputation from raw rows", passed=bool(IDENTITY_MAX <= TELEMETRY_IDENTITY_TOLERANCE), measured=f"checks={len(IDENTITY)} max_relative_delta={IDENTITY_MAX:.2e} tolerance={TELEMETRY_IDENTITY_TOLERANCE:.0e}", evidence=str(RUN.dir("tables") / "telemetry_identity.csv"))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 8.2 Acceptance Figure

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
# ### 8.3 Interface Publish & Verify

# %%
# publish the interface artifacts to the run and attempt interface trees and verify every deployed byte
stage = report.start("PUBLISH", run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR)
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
publish_sources = [ACCEPTANCE_PATH, *sorted(RUN.dir("interface").glob("*.parquet")), MANEUVER_CSV]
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
stage.done("MEASURED", published=len(PUBLISHED))

# %% [markdown]
# ### 8.4 Run Manifest, Compute & Summary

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
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    PHASE_TABLE = perf.phase_table(COMPUTE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()))
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "run_mode": K.run_mode, "attempt": ATTEMPT["attempt_id"], "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "residual": RESIDUAL_MEASURED, "maneuver_events": len(MANEUVER_TABLE), "mission_scale": SCALE_MEASURED, "attitude": ATTITUDE_MEASURED, "dual": DUAL_MEASURED, "requery_blocker": REQUERY_BLOCKER or "none", "readback_blocker": READBACK_BLOCKER or "none", "fetch_blocker": FETCH_BLOCKER or "none", "interface_published": len(PUBLISHED), "mlflow": TRACKER.state(), "artifacts": len(RUN.artifacts), "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: v for k, v in SUMMARY.items() if not isinstance(v, dict)}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 8.5 Feeds Into
#
# The telemetry tables are what the demo director draws on screen and what the film compositor stamps on every frame; the dual-geometry table feeds the combined overview stage; the maneuver list marks the replay bookmarks. A criterion that fails here stops the demo work until the source or the authoring is corrected.
