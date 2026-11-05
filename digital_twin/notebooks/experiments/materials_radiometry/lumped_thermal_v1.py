# %% [markdown]
# # Lumped Thermal V1
#
# Materials radiometry study, experiment `lumped_thermal_v1`, protocol `research/studies/materials_radiometry/protocols/lumped_thermal_v1.md`, task card G1-26.
#
# This experiment selects the G1-26 thermal model from the derivation note: the heat equation reduced by lumped capacitance to two coupled nodes, the sunshield in sunlight and the telescope in its shadow, joined by one leak conductance and each radiating to the deep-space sink. The sunshield absorptivity and the leak conductance are derived so that the documented hot-side and cold-side temperatures are the exact steady state; because that makes the targets true by construction, the gates are energy balance, timestep convergence against a stiff reference, and two analytic fixtures. The note's explicit Euler step runs as a compiled ordered loop because one causal trajectory must advance in time order; nothing here opens an image, texture, tensor or mesh.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Calibration & Steady State](#3-calibration--steady-state)
# - [4. Analytic Fixtures](#4-analytic-fixtures)
# - [5. Derivation Note Runs](#5-derivation-note-runs)
# - [6. Timestep Convergence](#6-timestep-convergence)
# - [7. Channel Validity](#7-channel-validity)
# - [8. Acceptance & Close-Out](#8-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import json  # attempt and report records
import os  # knob environment
import platform  # interpreter provenance
import sys  # interpreter provenance
import time  # wall-clock bookkeeping
from pathlib import Path  # package paths

import matplotlib.pyplot as plt  # figures
import numba  # compiled Euler loop provenance
import numpy as np  # trajectory arithmetic
import pandas as pd  # tables
import scipy  # reference integrator provenance
import yaml  # mission contract
from IPython.display import display  # notebook tables

import dtlib  # team package root
from dtlib import acceptance, allocation, config, figures, mlflow_run, perf, report, run, telemetry, thermal  # team helpers

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "lumped_thermal_v1"
STUDY = "materials_radiometry"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")
DAY_S = 86400.0

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation, Attempt Binding & Seed
#
# This is a CPU stage: a two-node ordinary differential equation advanced in time order, with tables of a few thousand rows. The allocation is reported for the record and nothing asserts a device budget.

# %%
# report the allocation, bind the attempt, and seed
GRANTED = allocation.detect()
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], job=GRANTED.job_id or "absent", seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12])

# %% [markdown]
# ## 2. Parameters

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
MISSION_CONTRACT_YAML = K("MISSION_CONTRACT_YAML", "interface/v2/mission_contract_v1_1.yaml", PKG_PATH)

LT_SOLAR_FLUX_W_M2 = K("LT_SOLAR_FLUX_W_M2", 1361.0, float, units="W/m2", note="IAU 2015 B3")
LT_SINK_K = K("LT_SINK_K", 2.7, float, units="K")
LT_TARGET_SUNSHIELD_K = K("LT_TARGET_SUNSHIELD_K", 358.15, float, units="K", note="calibration target, not a measurement")
LT_TARGET_TELESCOPE_K = K("LT_TARGET_TELESCOPE_K", 40.15, float, units="K", note="calibration target, not a measurement")
LT_AREA_SUNSHIELD_M2 = K("LT_AREA_SUNSHIELD_M2", 211.0, float, units="m2", note="engineering estimate, labeled")
LT_EMISSIVITY_SUNSHIELD = K("LT_EMISSIVITY_SUNSHIELD", 0.8, float, units="fraction", note="engineering estimate, labeled")
LT_CAPACITY_SUNSHIELD_J_K = K("LT_CAPACITY_SUNSHIELD_J_K", 272500.0, float, units="J/K", note="engineering estimate, labeled")
LT_AREA_TELESCOPE_M2 = K("LT_AREA_TELESCOPE_M2", 25.0, float, units="m2", note="engineering estimate, labeled")
LT_EMISSIVITY_TELESCOPE = K("LT_EMISSIVITY_TELESCOPE", 0.9, float, units="fraction", note="engineering estimate, labeled")
LT_CAPACITY_TELESCOPE_J_K = K("LT_CAPACITY_TELESCOPE_J_K", 3.5e6, float, units="J/K", note="engineering estimate, labeled")
LT_INITIAL_K = K("LT_INITIAL_K", 2.7, float, units="K")

LT_HOT_HORIZON_DAYS = K("LT_HOT_HORIZON_DAYS", 0.125, float, units="day")
LT_HORIZON_DAYS = K("LT_HORIZON_DAYS", 1000.0, float, units="day", test=K("LT_HORIZON_DAYS_TEST", 10.0, float, units="day"))
LT_NOTE_DT_S = K("LT_NOTE_DT_S", 1.0, float, units="s")
LT_DT_LADDER_S = [float(v) for v in K("LT_DT_LADDER_S", "1,4,16,64,256", config.as_str_list)]
LT_RECORD_S = K("LT_RECORD_S", 6400.0, float, units="s")
LT_HOT_RECORD_S = K("LT_HOT_RECORD_S", 1.0, float, units="s")
LT_TRANSIENT_WINDOW_S = K("LT_TRANSIENT_WINDOW_S", 12800.0, float, units="s")
LT_DENSE_RECORD_S = K("LT_DENSE_RECORD_S", 1.0, float, units="s")
LT_RESOLVE_FRACTION = K("LT_RESOLVE_FRACTION", 0.1, float, units="fraction")
LT_WINDOW_TAIL_FRACTION = K("LT_WINDOW_TAIL_FRACTION", 0.01, float, units="fraction")
LT_REF_RTOL = K("LT_REF_RTOL", 1e-10, float)
LT_REF_ATOL_K = K("LT_REF_ATOL_K", 1e-9, float, units="K")

LT_ENERGY_TOL_FRACTION = K("LT_ENERGY_TOL_FRACTION", 0.01, float, units="fraction", note="G1-26 preregistered bar")
LT_ORDER_TOL = K("LT_ORDER_TOL", 0.1, float)
LT_CLOSURE_TOL_FRACTION = K("LT_CLOSURE_TOL_FRACTION", 1e-9, float, units="fraction")
LT_COOLING_T0_K = K("LT_COOLING_T0_K", 300.0, float, units="K")
LT_COOLING_DAYS = K("LT_COOLING_DAYS", 30.0, float, units="day")
LT_COOLING_RTOL = K("LT_COOLING_RTOL", 1e-8, float)
LT_LINEAR_OFFSET_K = K("LT_LINEAR_OFFSET_K", 0.01, float, units="K")
LT_LINEAR_HOURS = K("LT_LINEAR_HOURS", 1.0, float, units="h")
LT_LINEAR_ATOL_K = K("LT_LINEAR_ATOL_K", 1e-6, float, units="K")

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, the acceptance sheet and the compute sampler
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("tables",), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Calibration & Steady State
#
# ### 3.1 Derive Absorptivity & Leak
#
# The telescope node at its target radiates a known power, which the leak must supply across the target temperature difference; the sunshield must then absorb what both nodes radiate. Both unknowns follow in closed form, replacing the note's typed tuned values with a derivation the reader can rerun.

# %%
# derive the two free coefficients from the targets and the estimated areas, emissivities and capacities
TEL.set_phase("calibration")
stage = report.start("CALIBRATION", target_sunshield_k=LT_TARGET_SUNSHIELD_K, target_telescope_k=LT_TARGET_TELESCOPE_K, solar_flux_w_m2=LT_SOLAR_FLUX_W_M2, sink_k=LT_SINK_K)
UNCALIBRATED = thermal.TwoNodeParams(
    solar_flux_w_m2=LT_SOLAR_FLUX_W_M2, sink_k=LT_SINK_K,
    area_sunshield_m2=LT_AREA_SUNSHIELD_M2, emissivity_sunshield=LT_EMISSIVITY_SUNSHIELD, capacity_sunshield_j_k=LT_CAPACITY_SUNSHIELD_J_K, absorptivity_sunshield=0.0,
    area_telescope_m2=LT_AREA_TELESCOPE_M2, emissivity_telescope=LT_EMISSIVITY_TELESCOPE, capacity_telescope_j_k=LT_CAPACITY_TELESCOPE_J_K, leak_w_k=0.0,
)
CAL = thermal.calibrate_two_node(UNCALIBRATED, target_sunshield_k=LT_TARGET_SUNSHIELD_K, target_telescope_k=LT_TARGET_TELESCOPE_K)
PARAMS = CAL["params"]
display(pd.DataFrame([{"coefficient": "absorptivity_sunshield", "derived": CAL["absorptivity_sunshield"], "units": "fraction"}, {"coefficient": "leak_w_k", "derived": CAL["leak_w_k"], "units": "W/K"}]))
stage.done("MEASURED", absorptivity=f"{CAL['absorptivity_sunshield']:.6f}", leak_w_k=f"{CAL['leak_w_k']:.6f}", q_rad_telescope_w=round(CAL["q_rad_telescope_w"], 4))

# %% [markdown]
# ### 3.2 Solve The Steady State
#
# An independent bracketed root solve of both node balances must land on the targets and close absorbed against radiated power; the linearised conductances give each node's time constant and the explicit-Euler stability limit every later step is checked against.

# %%
# solve the steady state, score closure, and read the time constants
stage = report.start("STEADY STATE", sigma=PARAMS.sigma)
STEADY = thermal.two_node_steady_state(PARAMS)
COND = thermal.two_node_conductances(PARAMS, STEADY["t_sunshield_k"], STEADY["t_telescope_k"])
STEADY_TABLE = pd.DataFrame([
    {"node": "sunshield", "steady_k": STEADY["t_sunshield_k"], "steady_c": STEADY["t_sunshield_k"] - 273.15, "target_k": LT_TARGET_SUNSHIELD_K, "tau_s": COND["tau_sunshield_s"], "tau_days": COND["tau_sunshield_s"] / DAY_S},
    {"node": "telescope", "steady_k": STEADY["t_telescope_k"], "steady_c": STEADY["t_telescope_k"] - 273.15, "target_k": LT_TARGET_TELESCOPE_K, "tau_s": COND["tau_telescope_s"], "tau_days": COND["tau_telescope_s"] / DAY_S},
])
display(STEADY_TABLE)
CLOSURE_OK = STEADY["closure_fraction"] <= LT_CLOSURE_TOL_FRACTION
CALIBRATION_JSON = RUN.write_json(RUN.dir("reports") / "calibration.json", {"params": PARAMS.as_dict(), "derived": {"absorptivity_sunshield": CAL["absorptivity_sunshield"], "leak_w_k": CAL["leak_w_k"]}, "steady_state": STEADY, "tau_sunshield_s": COND["tau_sunshield_s"], "tau_telescope_s": COND["tau_telescope_s"], "euler_limit_s": COND["euler_limit_s"], "coefficients_note": "areas, emissivities and capacities are engineering estimates from the derivation note; absorptivity and leak are fits to the documented targets, so the targets are reproduced by construction"}, role="report")
stage.done("MEASURED" if CLOSURE_OK else "FAILED", closure=f"{STEADY['closure_fraction']:.2e}", tau_sunshield_s=round(COND["tau_sunshield_s"], 1), tau_telescope_days=round(COND["tau_telescope_s"] / DAY_S, 1), euler_limit_s=round(COND["euler_limit_s"], 1))

# %% [markdown]
# ### 3.3 Scoring Grid
#
# Euler's error lives in the sunshield transient, which settles within minutes, while the long runs sample hours apart. Every trajectory is therefore recorded at every step through a transient window at the start and at the long cadence after it, and both cadences are refused unless they sit under a fraction of the time constant of the node they must resolve.

# %%
# check both scoring cadences against the time constants and fix the shared reference grid
stage = report.start("SCORING GRID", window_s=LT_TRANSIENT_WINDOW_S, dense_record_s=LT_DENSE_RECORD_S, hot_record_s=LT_HOT_RECORD_S, long_record_s=LT_RECORD_S, resolve_fraction=LT_RESOLVE_FRACTION)
GRID = thermal.scoring_grid_check(PARAMS, dense_record_s=max(LT_DENSE_RECORD_S, LT_HOT_RECORD_S), long_record_s=LT_RECORD_S, resolve_fraction=LT_RESOLVE_FRACTION)
HORIZON_S = LT_HORIZON_DAYS * DAY_S
GRID_KW = dict(horizon_s=HORIZON_S, record_every_s=LT_RECORD_S, dense_until_s=LT_TRANSIENT_WINDOW_S, dense_record_s=LT_DENSE_RECORD_S)
REF_TIMES = np.unique(np.concatenate([thermal.record_times(dt_s=dt, **GRID_KW) for dt in sorted({LT_NOTE_DT_S, *LT_DT_LADDER_S})]))
display(pd.DataFrame([{"cadence": "transient window", "record_s": GRID["dense_record_s"], "limit_s": GRID["dense_limit_s"], "resolves": "sunshield", "tau_s": GRID["tau_sunshield_s"]}, {"cadence": "long horizon", "record_s": GRID["long_record_s"], "limit_s": GRID["long_limit_s"], "resolves": "telescope", "tau_s": GRID["tau_telescope_s"]}]))
stage.done("MEASURED", dense_limit_s=round(GRID["dense_limit_s"], 2), long_limit_s=round(GRID["long_limit_s"]), window_over_tau=round(LT_TRANSIENT_WINDOW_S / COND["tau_sunshield_s"], 1), reference_rows=len(REF_TIMES))

# %% [markdown]
# ## 4. Analytic Fixtures
#
# ### 4.1 Isolated Radiative Cooling
#
# With no sun, no leak and a 0 K sink, one node's cooling has the exact solution T = T0 / (1 + 3 e sigma A T0^3 t / C)^(1/3). The reference integrator must reproduce it on the telescope node's own area, emissivity and capacity.

# %%
# integrate the isolated telescope node and compare it with the closed form
TEL.set_phase("analytic_fixtures")
stage = report.start("COOLING FIXTURE", t0_k=LT_COOLING_T0_K, days=LT_COOLING_DAYS, rtol=LT_COOLING_RTOL)
ISOLATED = thermal.TwoNodeParams(**{**PARAMS.as_dict(), "solar_flux_w_m2": 0.0, "sink_k": 0.0, "leak_w_k": 0.0})
COOL_T = np.linspace(0.0, LT_COOLING_DAYS * DAY_S, int(LT_COOLING_DAYS * 24) + 1)
COOL_REF = thermal.integrate_two_node_reference(ISOLATED, initial_k=(LT_COOLING_T0_K, LT_COOLING_T0_K), horizon_s=COOL_T[-1], sample_time_s=COOL_T, rtol=LT_REF_RTOL, atol_k=LT_REF_ATOL_K)
COOL_EXACT = thermal.radiative_cooling_closed_form(initial_k=LT_COOLING_T0_K, emissivity=PARAMS.emissivity_telescope, area_m2=PARAMS.area_telescope_m2, capacity_j_k=PARAMS.capacity_telescope_j_k, time_s=COOL_T)
COOL_ERR = float(np.max(np.abs(COOL_REF["t_telescope_k"] / COOL_EXACT - 1.0)))
COOLING_OK = COOL_ERR <= LT_COOLING_RTOL
stage.done("MEASURED" if COOLING_OK else "FAILED", max_rel_error=f"{COOL_ERR:.2e}", t_end_k=round(float(COOL_EXACT[-1]), 3))

# %% [markdown]
# ### 4.2 Linearised Small-Signal Response
#
# A small offset from equilibrium decays along the Jacobian's two eigenmodes; the full nonlinear model must follow that exact linear solution to within the quadratic remainder of the offset.

# %%
# offset both nodes from equilibrium and compare the nonlinear decay with the exact linear response
stage = report.start("LINEAR FIXTURE", offset_k=LT_LINEAR_OFFSET_K, hours=LT_LINEAR_HOURS, atol_k=LT_LINEAR_ATOL_K)
EQ = (STEADY["t_sunshield_k"], STEADY["t_telescope_k"])
LIN_T = np.linspace(0.0, LT_LINEAR_HOURS * 3600.0, 61)
LIN_REF = thermal.integrate_two_node_reference(PARAMS, initial_k=(EQ[0] + LT_LINEAR_OFFSET_K, EQ[1] + LT_LINEAR_OFFSET_K), horizon_s=LIN_T[-1], sample_time_s=LIN_T, rtol=LT_REF_RTOL, atol_k=LT_REF_ATOL_K * 1e-3)
LIN_EXACT = thermal.linear_response(PARAMS, equilibrium_k=EQ, offset_k=(LT_LINEAR_OFFSET_K, LT_LINEAR_OFFSET_K), time_s=LIN_T)
LIN_ERR = float(max(np.max(np.abs(LIN_REF["t_sunshield_k"] - LIN_EXACT[:, 0])), np.max(np.abs(LIN_REF["t_telescope_k"] - LIN_EXACT[:, 1]))))
LINEAR_OK = LIN_ERR <= LT_LINEAR_ATOL_K
stage.done("MEASURED" if LINEAR_OK else "FAILED", max_abs_error_k=f"{LIN_ERR:.2e}", eigen_per_s=",".join(f"{v:.3e}" for v in np.linalg.eigvals(COND["jacobian_per_s"]).real))

# %% [markdown]
# ### 4.3 Fixture Figure

# %%
# draw both fixtures against their exact solutions
stage = report.start("FIXTURE FIGURE", panels=2)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
axes[0].plot(COOL_T / DAY_S, COOL_EXACT, lw=3, alpha=0.5, label="closed form")
axes[0].plot(COOL_T / DAY_S, COOL_REF["t_telescope_k"], "--", label="Radau reference")
axes[0].set_xlabel("time (days)")
axes[0].set_ylabel("temperature (K)")
axes[0].set_title(f"isolated node cooling, max relative error {COOL_ERR:.1e}")
axes[0].legend()
axes[1].plot(LIN_T / 60.0, (LIN_REF["t_sunshield_k"] - EQ[0]) * 1e3, label="sunshield, nonlinear")
axes[1].plot(LIN_T / 60.0, (LIN_EXACT[:, 0] - EQ[0]) * 1e3, ":", lw=2, label="sunshield, linear")
axes[1].plot(LIN_T / 60.0, (LIN_REF["t_telescope_k"] - EQ[1]) * 1e3, label="telescope, nonlinear")
axes[1].plot(LIN_T / 60.0, (LIN_EXACT[:, 1] - EQ[1]) * 1e3, ":", lw=2, label="telescope, linear")
axes[1].set_xlabel("time (min)")
axes[1].set_ylabel("offset from equilibrium (mK)")
axes[1].set_title(f"small-signal response, max error {LIN_ERR:.1e} K")
axes[1].legend()
figures.publish(fig, RUN.dir("figures") / "analytic_fixtures.png", subject="the isolated-node radiative cooling fixture and the linearised small-signal fixture against their exact solutions", sidecar={"run_id": RUN.run_id, "cooling_t0_k": LT_COOLING_T0_K, "cooling_max_rel_error": COOL_ERR, "linear_offset_k": LT_LINEAR_OFFSET_K, "linear_max_abs_error_k": LIN_ERR}, dpi=FIGURE_DPI)
stage.done("MEASURED", cooling_ok=COOLING_OK, linear_ok=LINEAR_OK)

# %% [markdown]
# ## 5. Derivation Note Runs
#
# ### 5.1 Hot-Side Run
#
# The note's first run: both nodes start at the sink temperature and Euler advances at the note's step over the hot-side horizon, long enough for the sunshield node to settle. The Radau reference runs on the same sampling grid, which the scoring-grid check holds under the sunshield time constant. Euler's stored energy is scored against the reference's continuously integrated exchange; Euler's own ledger is an identity of its update and is kept as a roundoff check only.

# %%
# run the note's hot-side case with Euler and with the reference, and score the ledger and the departure
TEL.set_phase("note_runs")
HOT_H = LT_HOT_HORIZON_DAYS * DAY_S
stage = report.start("HOT RUN", horizon_s=HOT_H, dt_s=LT_NOTE_DT_S, record_s=LT_HOT_RECORD_S, initial_k=LT_INITIAL_K)
started = time.perf_counter()
HOT_EULER = thermal.integrate_two_node_euler(PARAMS, initial_k=(LT_INITIAL_K, LT_INITIAL_K), dt_s=LT_NOTE_DT_S, horizon_s=HOT_H, record_every_s=LT_HOT_RECORD_S)
stage.step(integrator="euler", steps=HOT_EULER["steps"], stability_limit_s=round(HOT_EULER["stability_limit_s"], 1), integrator_s=round(time.perf_counter() - started, 2))
started = time.perf_counter()
HOT_REF = thermal.integrate_two_node_reference(PARAMS, initial_k=(LT_INITIAL_K, LT_INITIAL_K), horizon_s=HOT_H, sample_time_s=HOT_EULER["time_s"], rtol=LT_REF_RTOL, atol_k=LT_REF_ATOL_K)
stage.step(integrator="radau", evaluations=HOT_REF["evaluations"], integrator_s=round(time.perf_counter() - started, 2))
HOT_LEDGER = thermal.energy_ledger(PARAMS, HOT_EULER)
HOT_PROFILE = thermal.departure_profile(PARAMS, HOT_EULER, HOT_REF)
HOT_ERR = HOT_PROFILE["max_fraction"]
HOT_EXCHANGE = thermal.exchange_residual_fraction(PARAMS, HOT_EULER, HOT_REF)
stage.done("MEASURED", final_sunshield_c=round(float(HOT_EULER["t_sunshield_k"][-1]) - 273.15, 3), final_telescope_c=round(float(HOT_EULER["t_telescope_k"][-1]) - 273.15, 3), rows=len(HOT_EULER["time_s"]), departure=f"{HOT_ERR:.2e}", peak_s=HOT_PROFILE["peak_time_s"], exchange=f"{HOT_EXCHANGE:.2e}", ledger_roundoff=f"{HOT_LEDGER['max_residual_fraction']:.2e}")

# %% [markdown]
# ### 5.2 Cold-Side Run
#
# The note's second run over the horizon its figure shows: the telescope node's time constant is months, so this horizon decides whether the cold side settles and how far from steady state it ends. The reference is integrated once on the union of every rung's recorded times, so each ladder step below is scored against the same solution at its own steps through the transient.

# %%
# run the long case with Euler at the note's step and the reference on the shared grid
stage = report.start("COLD RUN", horizon_days=LT_HORIZON_DAYS, dt_s=LT_NOTE_DT_S, record_s=LT_RECORD_S, window_s=LT_TRANSIENT_WINDOW_S, dense_record_s=LT_DENSE_RECORD_S)
started = time.perf_counter()
LONG_EULER = thermal.integrate_two_node_euler(PARAMS, initial_k=(LT_INITIAL_K, LT_INITIAL_K), dt_s=LT_NOTE_DT_S, **GRID_KW)
stage.step(integrator="euler", steps=LONG_EULER["steps"], rows=len(LONG_EULER["time_s"]), integrator_s=round(time.perf_counter() - started, 2))
started = time.perf_counter()
REF_ALL = thermal.integrate_two_node_reference(PARAMS, initial_k=(LT_INITIAL_K, LT_INITIAL_K), horizon_s=HORIZON_S, sample_time_s=REF_TIMES, rtol=LT_REF_RTOL, atol_k=LT_REF_ATOL_K)
LONG_REF = thermal.sample_at(REF_ALL, LONG_EULER["time_s"])
stage.step(integrator="radau", evaluations=REF_ALL["evaluations"], rows=len(REF_ALL["time_s"]), integrator_s=round(time.perf_counter() - started, 2))
FULL_CHAR_J = thermal.characteristic_energy_j(PARAMS, REF_ALL)
WINDOW_CHAR_J = thermal.characteristic_energy_j(PARAMS, thermal.window(REF_ALL, LT_TRANSIENT_WINDOW_S))
LONG_LEDGER = thermal.energy_ledger(PARAMS, LONG_EULER)
REF_LEDGER = thermal.energy_ledger(PARAMS, LONG_REF)
LONG_PROFILE = thermal.departure_profile(PARAMS, LONG_EULER, LONG_REF, characteristic_j=FULL_CHAR_J)
LONG_ERR = LONG_PROFILE["max_fraction"]
LONG_EXCHANGE = thermal.exchange_residual_fraction(PARAMS, LONG_EULER, LONG_REF, characteristic_j=FULL_CHAR_J)
SETTLE_K = float(abs(LONG_REF["t_telescope_k"][-1] - STEADY["t_telescope_k"]))
TRAJ = pd.DataFrame({"time_s": LONG_EULER["time_s"], "euler_sunshield_k": LONG_EULER["t_sunshield_k"], "euler_telescope_k": LONG_EULER["t_telescope_k"], "ref_sunshield_k": LONG_REF["t_sunshield_k"], "ref_telescope_k": LONG_REF["t_telescope_k"], "euler_net_energy_j": LONG_EULER["energy_net_j"], "ref_net_energy_j": LONG_REF["energy_net_j"], "departure_fraction": LONG_PROFILE["fraction"]})
TRAJ_CSV = RUN.write_text(RUN.dir("tables") / "cold_run_trajectory.csv", TRAJ.to_csv(index=False), role="dataset")
display(TRAJ.iloc[:: max(len(TRAJ) // 8, 1)])
stage.done("MEASURED", final_sunshield_c=round(float(LONG_EULER["t_sunshield_k"][-1]) - 273.15, 3), final_telescope_c=round(float(LONG_EULER["t_telescope_k"][-1]) - 273.15, 3), telescope_from_steady_k=f"{SETTLE_K:.3e}", departure=f"{LONG_ERR:.2e}", peak_s=LONG_PROFILE["peak_time_s"], exchange=f"{LONG_EXCHANGE:.2e}", ledger_roundoff=f"{LONG_LEDGER['max_residual_fraction']:.2e}", ref_ledger=f"{REF_LEDGER['max_residual_fraction']:.2e}", characteristic_j=f"{FULL_CHAR_J:.4e}", window_characteristic_j=f"{WINDOW_CHAR_J:.4e}", rows=len(TRAJ), csv=TRAJ_CSV)

# %% [markdown]
# ### 5.3 Note Figures
#
# The two figures of the derivation note, redrawn from this run with the reference beside Euler and the target lines the calibration imposed.

# %%
# redraw the note's two temperature histories from this run
stage = report.start("NOTE FIGURES", panels=2)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (euler, ref, scale, unit, title) in zip(axes, ((HOT_EULER, HOT_REF, DAY_S, "days", "hot-side run"), (LONG_EULER, LONG_REF, DAY_S, "days", "cold-side run")), strict=True):
    ax.plot(euler["time_s"] / scale, euler["t_sunshield_k"] - 273.15, color="darkorange", lw=2, label="sunshield, Euler")
    ax.plot(euler["time_s"] / scale, euler["t_telescope_k"] - 273.15, color="dodgerblue", lw=2, label="telescope, Euler")
    ax.plot(ref["time_s"] / scale, ref["t_sunshield_k"] - 273.15, ":", color=THEME["text"], lw=1.2, label="Radau reference")
    ax.plot(ref["time_s"] / scale, ref["t_telescope_k"] - 273.15, ":", color=THEME["text"], lw=1.2)
    ax.axhline(LT_TARGET_SUNSHIELD_K - 273.15, color="gray", ls="--", alpha=0.6, label="calibration targets")
    ax.axhline(LT_TARGET_TELESCOPE_K - 273.15, color="gray", ls="--", alpha=0.6)
    ax.set_xlabel(f"time ({unit})")
    ax.set_ylabel("temperature (C)")
    ax.set_title(f"{title}, Euler dt {LT_NOTE_DT_S:g} s over {euler['time_s'][-1] / DAY_S:g} days")
    ax.legend(loc="center right")
figures.publish(fig, RUN.dir("figures") / "note_runs.png", subject="the derivation note's hot-side and cold-side runs, Euler at the note's step beside the Radau reference, with the calibration targets", sidecar={"run_id": RUN.run_id, "dt_s": LT_NOTE_DT_S, "hot_horizon_days": LT_HOT_HORIZON_DAYS, "cold_horizon_days": LT_HORIZON_DAYS, "final_sunshield_k": float(LONG_EULER["t_sunshield_k"][-1]), "final_telescope_k": float(LONG_EULER["t_telescope_k"][-1]), "telescope_from_steady_k": SETTLE_K, "hot_departure_fraction": HOT_ERR, "cold_departure_fraction": LONG_ERR}, dpi=FIGURE_DPI)
stage.done("MEASURED", figures=1)

# %% [markdown]
# ## 6. Timestep Convergence
#
# ### 6.1 Euler Ladder Against The Reference
#
# Each ladder step runs the full cold-side horizon and is scored at every one of its own steps through the transient window and at the long cadence after it, against the shared reference. Departure is reported over two characteristic energies: the full horizon's, which the G1-26 bar is quoted against, and the transient window's own, the scale the hot-side run uses; a rung meets the bar only under both. The departure must fall in proportion to the step between the two finest rungs, the signature of a first-order method in its asymptotic range, and every rung pair reports its local order. The departure on the long cadence alone is kept beside it, because that is what the superseded scoring measured.

# %%
# run the ladder, score departure, exchange and ledger per step on the resolving grid, and fit the observed order
TEL.set_phase("convergence")
stage = report.start("LADDER", steps_s=",".join(f"{v:g}" for v in LT_DT_LADDER_S), horizon_days=LT_HORIZON_DAYS, window_s=LT_TRANSIENT_WINDOW_S)
LADDER_ROWS, PROFILE_ROWS = [], []
LONG_GRID = np.arange(0.0, HORIZON_S + 0.5 * LT_RECORD_S, LT_RECORD_S)
for dt in report.track(stage, LT_DT_LADDER_S, total=len(LT_DT_LADDER_S)):
    started = time.perf_counter()
    rung = thermal.integrate_two_node_euler(PARAMS, initial_k=(LT_INITIAL_K, LT_INITIAL_K), dt_s=dt, **GRID_KW)
    ref = thermal.sample_at(REF_ALL, rung["time_s"])
    full = thermal.departure_profile(PARAMS, rung, ref, characteristic_j=FULL_CHAR_J)
    inside = thermal.departure_profile(PARAMS, thermal.window(rung, LT_TRANSIENT_WINDOW_S), thermal.window(ref, LT_TRANSIENT_WINDOW_S), characteristic_j=WINDOW_CHAR_J)
    sparse = thermal.departure_profile(PARAMS, thermal.sample_at(rung, LONG_GRID), thermal.sample_at(ref, LONG_GRID), characteristic_j=FULL_CHAR_J)
    LADDER_ROWS.append({"dt_s": dt, "steps": rung["steps"], "rows": len(rung["time_s"]), "departure_fraction": full["max_fraction"], "departure_window_fraction": inside["max_fraction"], "peak_time_s": full["peak_time_s"],
                        "window_tail_ratio": float(inside["fraction"][-1] / inside["max_fraction"]), "departure_long_cadence_fraction": sparse["max_fraction"],
                        "exchange_fraction": thermal.exchange_residual_fraction(PARAMS, rung, ref, characteristic_j=FULL_CHAR_J), "ledger_roundoff_fraction": thermal.energy_ledger(PARAMS, rung)["max_residual_fraction"],
                        "step_over_limit": dt / rung["stability_limit_s"], "integrator_s": time.perf_counter() - started})
    LADDER_ROWS[-1]["meets_bar"] = max(LADDER_ROWS[-1]["departure_fraction"], LADDER_ROWS[-1]["departure_window_fraction"], LADDER_ROWS[-1]["exchange_fraction"]) <= LT_ENERGY_TOL_FRACTION
    PROFILE_ROWS.append(pd.DataFrame({"dt_s": dt, "time_s": inside["time_s"], "departure_window_fraction": inside["fraction"]}))
    stage.step(dt_s=dt, departure=f"{full['max_fraction']:.2e}", window=f"{inside['max_fraction']:.2e}", peak_s=full["peak_time_s"], long_cadence=f"{sparse['max_fraction']:.2e}", meets_bar=LADDER_ROWS[-1]["meets_bar"], step_over_limit=round(LADDER_ROWS[-1]["step_over_limit"], 3), integrator_s=round(LADDER_ROWS[-1]["integrator_s"], 2))
LADDER = pd.DataFrame(LADDER_ROWS).sort_values("dt_s", ignore_index=True)
PROFILES = pd.concat(PROFILE_ROWS, ignore_index=True)
PROFILES_CSV = RUN.write_text(RUN.dir("tables") / "transient_departure.csv", PROFILES.to_csv(index=False), role="dataset")
# local order of each rung pair; the gate reads the finest pair, since convergence order is a small-step limit
LADDER["local_order"] = np.concatenate([[np.nan], np.diff(np.log(LADDER["departure_fraction"])) / np.diff(np.log(LADDER["dt_s"]))])
if len(LADDER) < 2:
    raise ValueError(f"the ladder {LT_DT_LADDER_S} needs at least two steps to measure an order")
ORDER = float(LADDER["local_order"].iloc[1])
COARSE_ORDER = float(LADDER["local_order"].iloc[-1])
LADDER_CSV = RUN.write_text(RUN.dir("reports") / "convergence.csv", LADDER.to_csv(index=False), role="table")
display(LADDER)
ORDER_OK = abs(ORDER - 1.0) <= LT_ORDER_TOL
NOTE_ROW = LADDER.loc[np.isclose(LADDER["dt_s"], LT_NOTE_DT_S)]
if NOTE_ROW.empty:
    raise ValueError(f"the ladder {LT_DT_LADDER_S} omits the note's step {LT_NOTE_DT_S} s, which the bar is scored at")
NOTE_DEPARTURE = float(NOTE_ROW["departure_fraction"].iloc[0])
NOTE_WINDOW = float(NOTE_ROW["departure_window_fraction"].iloc[0])
NOTE_EXCHANGE = float(NOTE_ROW["exchange_fraction"].iloc[0])
NOTE_LEDGER = float(NOTE_ROW["ledger_roundoff_fraction"].iloc[0])
NOTE_TAIL = float(NOTE_ROW["window_tail_ratio"].iloc[0])
NOTE_PEAK_S = float(NOTE_ROW["peak_time_s"].iloc[0])
ENERGY_OK = max(NOTE_DEPARTURE, NOTE_WINDOW, NOTE_EXCHANGE, NOTE_LEDGER, HOT_ERR, HOT_EXCHANGE, HOT_LEDGER["max_residual_fraction"]) <= LT_ENERGY_TOL_FRACTION
# the steps a consumer may use: every rung up to the first that misses the bar
FIRST_MISS = next((i for i, ok in enumerate(LADDER["meets_bar"]) if not ok), len(LADDER))
BAR_MAX_DT_S = float(LADDER["dt_s"].iloc[FIRST_MISS - 1]) if FIRST_MISS else float("nan")
FIRST_MISS_DT_S = float(LADDER["dt_s"].iloc[FIRST_MISS]) if FIRST_MISS < len(LADDER) else float("nan")
GRID_OK = bool((LADDER["window_tail_ratio"] <= LT_WINDOW_TAIL_FRACTION).all() and (LADDER["peak_time_s"] <= LT_TRANSIENT_WINDOW_S).all())
stage.done("MEASURED" if ORDER_OK and ENERGY_OK and GRID_OK else "FAILED", observed_order=round(ORDER, 4), coarsest_pair_order=round(COARSE_ORDER, 4), note_departure=f"{NOTE_DEPARTURE:.2e}", note_window=f"{NOTE_WINDOW:.2e}", note_exchange=f"{NOTE_EXCHANGE:.2e}", note_ledger_roundoff=f"{NOTE_LEDGER:.2e}", bar=LT_ENERGY_TOL_FRACTION, bar_max_dt_s=BAR_MAX_DT_S, first_miss_dt_s=FIRST_MISS_DT_S, grid_ok=GRID_OK, csv=LADDER_CSV)

# %% [markdown]
# ### 6.2 Convergence Figure

# %%
# draw resolved departure, exchange residual and ledger roundoff against step size with the first-order slope
stage = report.start("CONVERGENCE FIGURE", rungs=len(LADDER))
fig, ax = plt.subplots(figsize=(8.0, 5.0))
ax.loglog(LADDER["dt_s"], LADDER["departure_fraction"], "o-", label=f"departure, full-horizon energy, finest-pair order {ORDER:.3f}")
ax.loglog(LADDER["dt_s"], LADDER["departure_window_fraction"], "D-", label="departure, transient-window energy")
ax.loglog(LADDER["dt_s"], LADDER["exchange_fraction"], "^:", label="stored energy against the reference exchange")
ax.loglog(LADDER["dt_s"], LADDER["departure_long_cadence_fraction"], "x--", color="gray", label="departure on the long cadence only (superseded scoring)")
ax.loglog(LADDER["dt_s"], LADDER["ledger_roundoff_fraction"], "s--", color="gray", alpha=0.6, label="Euler ledger (identity, roundoff only)")
ax.loglog(LADDER["dt_s"], LADDER["departure_fraction"].iloc[0] * LADDER["dt_s"] / LADDER["dt_s"].iloc[0], ":", color=THEME["text"], label="first-order slope")
ax.axhline(LT_ENERGY_TOL_FRACTION, color="firebrick", ls="--", label="G1-26 bar")
ax.axvline(COND["euler_limit_s"], color="firebrick", ls="-.", label=f"stability limit {COND['euler_limit_s']:.0f} s")
ax.set_xlabel("Euler step (s)")
ax.set_ylabel("fraction of characteristic energy")
ax.set_title(f"Euler convergence over {LT_HORIZON_DAYS:g} days, scored through the transient")
ax.legend(fontsize=7)
figures.publish(fig, RUN.dir("figures") / "convergence.png", subject="explicit-Euler departure from the Radau reference on a grid that resolves the sunshield transient, under both characteristic energies, with the exchange residual, the superseded long-cadence departure, the ledger roundoff, the G1-26 bar and the stability limit", sidecar={"run_id": RUN.run_id, "ladder": LADDER.to_dict(orient="records"), "observed_order": ORDER, "coarsest_pair_order": COARSE_ORDER, "bar": LT_ENERGY_TOL_FRACTION, "bar_max_dt_s": BAR_MAX_DT_S, "euler_limit_s": COND["euler_limit_s"], "characteristic_j": FULL_CHAR_J, "window_characteristic_j": WINDOW_CHAR_J}, dpi=FIGURE_DPI)
stage.done("MEASURED", observed_order=round(ORDER, 4), bar_max_dt_s=BAR_MAX_DT_S)

# %% [markdown]
# ### 6.3 Transient Departure
#
# Where the error lives: each rung's departure through the transient window over the window's own characteristic energy, against the bar, with the sunshield time constant marked.

# %%
# draw each rung's departure through the transient window
stage = report.start("TRANSIENT FIGURE", rungs=len(LADDER), rows=len(PROFILES))
fig, ax = plt.subplots(figsize=(8.0, 4.8))
for dt, part in PROFILES.groupby("dt_s"):
    ax.semilogy(part["time_s"] / 60.0, part["departure_window_fraction"].clip(lower=1e-12), lw=1.4, label=f"dt {dt:g} s")
ax.axhline(LT_ENERGY_TOL_FRACTION, color="firebrick", ls="--", label="G1-26 bar")
ax.axvline(COND["tau_sunshield_s"] / 60.0, color="gray", ls=":", label="sunshield time constant")
ax.set_xlabel("time (min)")
ax.set_ylabel("departure, transient-window energy")
ax.set_title(f"Euler departure through the first {LT_TRANSIENT_WINDOW_S:,.0f} s, every step of each rung")
ax.legend(fontsize=8)
figures.publish(fig, RUN.dir("figures") / "transient_departure.png", subject="each Euler rung's departure from the reference at every one of its steps through the transient window, against the G1-26 bar", sidecar={"run_id": RUN.run_id, "csv": str(PROFILES_CSV), "peaks": LADDER[["dt_s", "peak_time_s", "departure_window_fraction"]].to_dict(orient="records"), "tau_sunshield_s": COND["tau_sunshield_s"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", figures=1)

# %% [markdown]
# ## 7. Channel Validity
#
# ### 7.1 Observation Access Of Each Thermal Quantity
#
# Both node temperatures and every flow are internal to the target. The frozen mission contract's observation-access matrix decides who may read them: outside an experiment that declares a modeled cooperative data link they are truth only, and no inspector-mounted sensor in the frozen specification measures them.

# %%
# classify every quantity this model emits against the contract's access matrix
TEL.set_phase("channels")
stage = report.start("CHANNELS", contract=MISSION_CONTRACT_YAML)
CONTRACT = yaml.safe_load(MISSION_CONTRACT_YAML.read_text(encoding="utf-8"))
ACCESS = CONTRACT["observation_access"]["fields"]
INTERNAL_LEVEL = ACCESS.get("target_internal_telemetry")
if INTERNAL_LEVEL is None:
    raise KeyError(f"{MISSION_CONTRACT_YAML} declares no access level for target_internal_telemetry")
CHANNELS = pd.DataFrame([
    {"channel": name, "units": units, "contract_field": "target_internal_telemetry", "default_access": "truth_only", "cooperative_access": INTERNAL_LEVEL, "inspector_measured": False, "validity": "engineering model, calibrated to documented targets"}
    for name, units in (("t_sunshield_k", "K"), ("t_telescope_k", "K"), ("q_solar_w", "W"), ("q_rad_sunshield_w", "W"), ("q_rad_telescope_w", "W"), ("q_leak_w", "W"))
])
CHANNELS_CSV = RUN.write_text(RUN.dir("reports") / "channels.csv", CHANNELS.to_csv(index=False), role="table")
display(CHANNELS)
CHANNELS_OK = INTERNAL_LEVEL == "cooperative_link"
stage.done("MEASURED" if CHANNELS_OK else "FAILED", internal_level=INTERNAL_LEVEL, channels=len(CHANNELS), csv=CHANNELS_CSV)

# %% [markdown]
# ## 8. Acceptance & Close-Out
#
# ### 8.1 Acceptance Criteria

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=6)
ACCEPT.record("LT-01", "The derived coefficients make the targets a steady state that closes absorbed against radiated power", passed=CLOSURE_OK, measured=f"steady={STEADY['t_sunshield_k']:.4f}K,{STEADY['t_telescope_k']:.4f}K closure={STEADY['closure_fraction']:.2e} tolerance={LT_CLOSURE_TOL_FRACTION:.0e} absorptivity={CAL['absorptivity_sunshield']:.6f} leak={CAL['leak_w_k']:.6f}W/K", evidence=str(CALIBRATION_JSON))
ACCEPT.record("LT-02", "The isolated node reproduces its closed-form radiative cooling", passed=COOLING_OK, measured=f"max_rel_error={COOL_ERR:.2e} tolerance={LT_COOLING_RTOL:.0e}", evidence=str(RUN.dir("figures") / "analytic_fixtures.png"))
ACCEPT.record("LT-03", "A small offset follows the exact linearised response", passed=LINEAR_OK, measured=f"max_abs_error={LIN_ERR:.2e}K tolerance={LT_LINEAR_ATOL_K:.0e}K", evidence=str(RUN.dir("figures") / "analytic_fixtures.png"))
ACCEPT.record("LT-04", "At the note's step, the departure from the reference through the transient and the stored energy against the reference exchange lie within the G1-26 bar, and Euler converges at first order", passed=ENERGY_OK and ORDER_OK, measured=f"cold_departure={NOTE_DEPARTURE:.2e} cold_departure_window={NOTE_WINDOW:.2e} cold_exchange={NOTE_EXCHANGE:.2e} hot_departure={HOT_ERR:.2e} hot_exchange={HOT_EXCHANGE:.2e} ledger_roundoff={max(NOTE_LEDGER, HOT_LEDGER['max_residual_fraction']):.2e} bar={LT_ENERGY_TOL_FRACTION} finest_pair_order={ORDER:.4f} coarsest_pair_order={COARSE_ORDER:.4f} bar_max_dt_s={BAR_MAX_DT_S:g} first_miss_dt_s={FIRST_MISS_DT_S:g}", evidence=str(LADDER_CSV))
ACCEPT.record("LT-05", "Every thermal quantity is classified against the frozen observation-access matrix", passed=CHANNELS_OK, measured=f"target_internal_telemetry={INTERNAL_LEVEL} channels={len(CHANNELS)}", evidence=str(CHANNELS_CSV))
ACCEPT.record("LT-06", "The departure is scored on a grid that resolves the sunshield transient: both cadences sit under their time-constant limits, and every rung's peak falls inside the transient window, which ends after its departure has decayed", passed=GRID_OK, measured=f"dense_record_s={GRID['dense_record_s']:g} dense_limit_s={GRID['dense_limit_s']:.2f} long_record_s={GRID['long_record_s']:g} long_limit_s={GRID['long_limit_s']:.0f} window_s={LT_TRANSIENT_WINDOW_S:g} note_peak_s={NOTE_PEAK_S:g} max_tail_ratio={LADDER['window_tail_ratio'].max():.2e} tail_tolerance={LT_WINDOW_TAIL_FRACTION:g}", evidence=str(PROFILES_CSV))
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
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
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
    "absorptivity_sunshield": CAL["absorptivity_sunshield"],
    "leak_w_k": CAL["leak_w_k"],
    "final_sunshield_k": float(LONG_EULER["t_sunshield_k"][-1]),
    "final_telescope_k": float(LONG_EULER["t_telescope_k"][-1]),
    "telescope_from_steady_k": SETTLE_K,
    "note_departure_fraction": NOTE_DEPARTURE,
    "note_departure_window_fraction": NOTE_WINDOW,
    "note_exchange_fraction": NOTE_EXCHANGE,
    "note_ledger_roundoff_fraction": NOTE_LEDGER,
    "note_peak_time_s": NOTE_PEAK_S,
    "hot_departure_fraction": HOT_ERR,
    "hot_exchange_fraction": HOT_EXCHANGE,
    "bar_max_dt_s": BAR_MAX_DT_S,
    "first_miss_dt_s": FIRST_MISS_DT_S,
    "characteristic_j": FULL_CHAR_J,
    "window_characteristic_j": WINDOW_CHAR_J,
    "observed_order": ORDER,
    "coarsest_pair_order": COARSE_ORDER,
    "artifacts": len(RUN.artifacts),
    "mlflow": TRACKER.state(),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "note_departure_fraction": NOTE_DEPARTURE, "note_departure_window_fraction": NOTE_WINDOW, "note_exchange_fraction": NOTE_EXCHANGE, "observed_order": ORDER, "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: str(v)[:70] for k, v in SUMMARY.items()}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else "FAILED"
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 8.3 Feeds Into
#
# The calibration, trajectories and channel table are the G1-26 model selection: the causal pilot for the thermal fault family builds on this model, the mission contract's thermal row cites this run once sealed, and the coefficients stay labeled estimates and fits until a measured reference replaces them.
