# %% [markdown]
# # Power Validation V1
#
# Inspector physics study, experiment `power_validation_v1`, task cards G1-23 and G1-27. The v2 battery was sized by arithmetic and its encounters record solar power shadowed by celestial bodies only. This notebook re-flies the recorded JWST and Roman survey passes second by second: it rasterizes each target's shadow along the Sun onto the inspector's own array cells, reconstructs the recorded battery as a check on the integrator, and then flies the v3 loads (processor, trackers, cameras and the strobed spots in place of the continuous floods) against the same arrays and battery, with the abort floor as the criterion. It also closes the v3 mass and the heat the new loads add. Protocol `research/studies/inspector_physics/protocols/power_validation_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Traces & Arrays](#3-traces--arrays)
# - [4. Target Shadow On The Arrays](#4-target-shadow-on-the-arrays)
# - [5. Battery Scenarios](#5-battery-scenarios)
# - [6. Mass & Heat](#6-mass--heat)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports, Allocation & Attempt
#
# The pinned kernel, the harness and the raster program that casts the target's shadow on the granted device.

# %%
# imports, grant, attempt and telemetry
import hashlib  # digests
import json  # records
import os  # attempt binding
import platform  # runtime identity
import time  # wall-clock
from pathlib import Path  # paths

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays and the ordered battery integration
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from pxr import Usd, UsdGeom, UsdShade  # array cells and radiators from the published geometry

import dtlib  # package root
from dtlib import acceptance, allocation, config, figures, perf, raster, report, run, telemetry  # harness

try:
    import cupy as cp  # device arrays for the scenario power terms
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "power_validation_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
GRANTED = allocation.detect()
if not (GRANTED.in_allocation and GRANTED.device_uuids) or cp is None:
    raise RuntimeError(f"no granted device or no cupy (in_allocation={GRANTED.in_allocation}, cupy={cp is not None}); run inside a shard grant")
xp = cp
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
SAMPLER = telemetry.Sampler(interval_s=float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5")), device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
report.defined("ENV", experiment=EXPERIMENT, python=platform.python_version(), numpy=np.__version__, cupy=cp.__version__, attempt=ATTEMPT["attempt_id"], device=GRANTED.device_uuids[0], code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# Every input, load and floor, frozen before anything is computed.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
TRACE_DIR = Path(K("P3_TRACE_DIR", "/data/groups/digital_twin/records/runs/inspector_physics/snapshots_20261025/inspector_v3_power/directory"))
TARGETS = {t: {"stage": Path(K(f"P3_STAGE_{t.upper()}", "")), "config": TEAM_ROOT / K(f"P3_ENCOUNTER_{t.upper()}", f"config/observatory/encounter_{t}.json")} for t in K("P3_TARGETS", "jwst,roman").split(",")}
V2_USD = Path(K("P3_V2_USD", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_microsat_v2.usd"))
V2_ENGINEERING = Path(K("P3_V2_ENGINEERING", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/engineering.json"))
V2_DESIGN = Path(K("P3_V2_DESIGN", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/design/inspector_design_v2.json"))
SELECTION_PATH = Path(K("P3_SELECTION", ""))
V3_ENGINEERING = Path(K("P3_V3_ENGINEERING", ""))
POINTS_PER_ARRAY = K("P3_POINTS_PER_ARRAY", 64, int)
COLD_ANGLE_DEG = K("P3_COLD_ANGLE_DEG", 90.0, float, units="deg")
RECONSTRUCTION_TOLERANCE = K("P3_RECONSTRUCTION_TOLERANCE", 0.002, float, units="battery fraction")
RADIATOR_TEMPERATURE_C = K("P3_RADIATOR_TEMPERATURE_C", 40.0, float, units="C")
RADIATOR_EMISSIVITY = K("P3_RADIATOR_EMISSIVITY", 0.88, float)
RADIATOR_VIEW_FACTOR = K("P3_RADIATOR_VIEW_FACTOR", 0.8, float)
TEST_ROWS = K("P3_TEST_ROWS", 2000, int)
FIGURE_DPI = K("P3_FIGURE_DPI", 150, int, units="dpi")
CONFIG_HASH = K.freeze()
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "reports", "shadow", "logs"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
print(f"[PARAMS] mode={RUN_MODE} targets={list(TARGETS)} points_per_array={POINTS_PER_ARRAY} cold_angle_deg={COLD_ANGLE_DEG} reconstruction_tol={RECONSTRUCTION_TOLERANCE} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS heat] radiator_c={RADIATOR_TEMPERATURE_C} emissivity={RADIATOR_EMISSIVITY} view_factor={RADIATOR_VIEW_FACTOR} selection={SELECTION_PATH.name} v3_engineering={V3_ENGINEERING}")

# %% [markdown]
# ## 3. Traces & Arrays
#
# ### 3.1 Recorded Traces
#
# One power trace per recorded pass, each with its manifest, the encounter configuration it was flown with and the target stage that casts its shadow.

# %%
# read the traces and the encounter configurations
SAMPLER.set_phase("inputs")
TRACES, CONFIGS, input_rows = {}, {}, []
trace_stage = report.start("TRACES", targets=len(TARGETS))
for target, spec in report.track(trace_stage, list(TARGETS.items()), total=len(TARGETS)):
    path = TRACE_DIR / f"power_trace_{target}.parquet"
    frame = pd.read_parquet(path)
    TRACES[target] = frame.head(TEST_ROWS).reset_index(drop=True) if RUN_MODE == "test" else frame
    CONFIGS[target] = json.loads(spec["config"].read_text(encoding="utf-8"))["parameters"]
    for p in (path, path.with_name(f"power_trace_{target}.manifest.json"), spec["config"], spec["stage"]):
        input_rows.append({"target": target, "file": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
INPUTS = pd.DataFrame(input_rows + [{"target": "all", "file": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in (V2_USD, V2_ENGINEERING, V2_DESIGN, SELECTION_PATH, V3_ENGINEERING)])
RUN.write_text(RUN.dir("tables") / "inputs.csv", INPUTS.to_csv(index=False), role="table")
display(pd.DataFrame([{"target": t, "rows": len(f), "duration_s": float(f["time_s"].iloc[-1]), "lamp_on_share": float((f["lamp_load_w"] > 0).mean()), "battery_min": float(f["battery_fraction"].min()), "capacity_wh": CONFIGS[t]["battery_capacity_wh"], "avionics_w": CONFIGS[t]["avionics_power_w"]} for t, f in TRACES.items()]))
trace_stage.done("MEASURED", targets=len(TRACES), rows=sum(len(f) for f in TRACES.values()))

# %% [markdown]
# ### 3.2 Array Cells & Wing Hinges
#
# The sample points are the published v2 solar cell mesh points, a bounded number per array, with each wing's hinge at its mount.

# %%
# sample the array cells and the wing hinges from the published geometry
stage = Usd.Stage.Open(str(V2_USD))
cache = UsdGeom.XformCache(Usd.TimeCode.Default())
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
cells = {"left_wing": [], "right_wing": [], "rear_upper": [], "rear_lower": []}
rng = np.random.default_rng(run.PROJECT_SEED)
cell_stage = report.start("CELLS", arrays=len(cells))
meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
for prim in report.track(cell_stage, meshes, total=len(meshes)):
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not material or material.GetPath().name != "SolarCell":
        continue
    m = cache.GetLocalToWorldTransform(prim)
    points = np.asarray([m.Transform(tuple(map(float, q))) for q in np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())])
    path = str(prim.GetPath())
    if "LeftArmPivot" in path:
        cells["left_wing"].append(points)
    elif "RightArmPivot" in path:
        cells["right_wing"].append(points)
    else:
        cells["rear_upper"].append(points[points[:, 2] > 0])
        cells["rear_lower"].append(points[points[:, 2] <= 0])
ARRAYS = {"arrays": {}}
for name, chunks in cells.items():
    pts = np.unique(np.concatenate(chunks).round(5), axis=0)
    pick = pts[rng.choice(len(pts), size=min(POINTS_PER_ARRAY, len(pts)), replace=False)]
    spec = {"points_body_m": pick.tolist(), "points_available": int(len(pts))}
    if name.endswith("wing"):
        mount = bbox.ComputeWorldBound(stage.GetPrimAtPath(f"/World/VeritasH/{'Left' if name.startswith('left') else 'Right'}ArmPivot/Arm/SolarWingMount")).ComputeAlignedRange()
        spec.update({"hinge_body_m": list(mount.GetMidpoint()), "rest_angle_rad": 0.0})
    ARRAYS["arrays"][name] = spec
ARRAYS_PATH = RUN.write_json(RUN.dir("shadow") / "arrays.json", ARRAYS, role="table")
cell_stage.done("MEASURED", arrays={k: v["points_available"] for k, v in ARRAYS["arrays"].items()}, sampled=POINTS_PER_ARRAY)
print(f"[CELLS] {[(k, len(v['points_body_m']), v.get('hinge_body_m')) for k, v in ARRAYS['arrays'].items()]}")

# %% [markdown]
# ## 4. Target Shadow On The Arrays
#
# The raster program rasterizes each target's depth along every Sun direction group and reads it at every array point of every kept step, on the granted device.

# %%
# cast the target shadow on the arrays for every pass
SAMPLER.set_phase("shadow")
SHADOWS, shadow_rows = {}, []
cast_stage = report.start("SHADOW", targets=len(TARGETS), device=GRANTED.device_uuids[0])
for target, spec in report.track(cast_stage, list(TARGETS.items()), total=len(TARGETS)):
    trace_path = RUN.dir("shadow") / f"trace_{target}.npz"
    columns = ["step_id", "time_s", "origin_x_m", "origin_y_m", "origin_z_m", "sun_x", "sun_y", "sun_z", "wing_angle_rad"] + [f"r{i}{j}" for i in range(3) for j in range(3)]
    np.savez(trace_path, **{c: TRACES[target][c].to_numpy() for c in columns})
    out = RUN.dir("shadow") / f"array_shadow_{target}.npz"
    code = raster.run_host_step([raster.NVDR_PYTHON, "-m", "programs.array_shadow", "--stage", str(spec["stage"]), "--trace", str(trace_path), "--arrays", str(ARRAYS_PATH), "--out", str(out)], log_path=RUN.dir("logs") / f"array_shadow_{target}.log", env={"PYTHONPATH": str(TEAM_ROOT / "src"), "PYTHONUNBUFFERED": "1"})
    if code != 0 or not out.exists():
        raise RuntimeError(f"array shadow for {target} failed with code {code}; see {RUN.dir('logs') / f'array_shadow_{target}.log'}")
    SHADOWS[target] = pd.DataFrame(dict(np.load(out)))
    lit = SHADOWS[target]
    shadow_rows.append({"target": target, "rows": len(lit), **{f"{c.replace('_lit_fraction', '')}_lit_mean": float(lit[c].mean()) for c in lit.columns if c.endswith("lit_fraction")}, "steps_any_shadow": int((lit.filter(like="lit_fraction").min(axis=1) < 0.999).sum())})
SHADOW_SUMMARY = pd.DataFrame(shadow_rows)
RUN.write_text(RUN.dir("tables") / "shadow_summary.csv", SHADOW_SUMMARY.to_csv(index=False), role="table")
display(SHADOW_SUMMARY)
cast_stage.done("MEASURED", targets=len(SHADOWS), any_shadow_steps=int(SHADOW_SUMMARY["steps_any_shadow"].sum()))

# %% [markdown]
# ## 5. Battery Scenarios
#
# ### 5.1 Loads
#
# The v2 loads as recorded; the v3 continuous payload from the trade's budgets; the strobed spots during shadow inspection; the floods only where the recording or the cold-side rule switches them on.

# %%
# assemble the per-step power terms of every scenario on the device
SAMPLER.set_phase("scenarios")
SELECTION = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
budget = {row["item"]: row for row in SELECTION["budgets"]}
V3_CONTINUOUS_W = sum(row["power_w"] for k, row in budget.items() if k != "strobed spot heads")
SPOT_AVG_W = budget["strobed spot heads"]["power_w"]
FLOOD_W = 4 * float(json.loads(V2_ENGINEERING.read_text(encoding="utf-8"))["geometry_provenance"]["power"]["floodlights"]["electrical_power_each_w"])
TERMS = {}
term_stage = report.start("TERMS", targets=len(TRACES))
for target, f in report.track(term_stage, list(TRACES.items()), total=len(TRACES)):
    lit = SHADOWS[target]
    wing_share = xp.asarray((f["wing_area_m2"] * f["wing_cosine"].clip(lower=0)).fillna(0).to_numpy())
    rear_share = xp.asarray((f["rear_area_m2"] * f["rear_cosine"].clip(lower=0)).fillna(0).to_numpy())
    total = wing_share + rear_share
    solar = xp.asarray(f["solar_power_w"].to_numpy())
    wing_lit = xp.asarray(((lit["left_wing_lit_fraction"] + lit["right_wing_lit_fraction"]) / 2).to_numpy())
    rear_lit = xp.asarray(((lit["rear_upper_lit_fraction"] + lit["rear_lower_lit_fraction"]) / 2).to_numpy())
    shadowed = xp.where(total > 0, solar * (wing_share * wing_lit + rear_share * rear_lit) / xp.maximum(total, 1e-12), solar)
    offset = f[["origin_x_m", "origin_y_m", "origin_z_m"]].to_numpy()
    sun = f[["sun_x", "sun_y", "sun_z"]].to_numpy()
    cold = np.degrees(np.arccos(np.clip(np.sum(offset * sun, axis=1) / np.linalg.norm(offset, axis=1), -1, 1))) >= COLD_ANGLE_DEG
    recorded_lamps = f["lamp_load_w"].to_numpy() > 0
    schedule = recorded_lamps if recorded_lamps.any() else (cold & (f["phase"].to_numpy() == "survey"))
    # the recorded load already carries the lamps the encounter flew; the base is what remains without them
    base = f["load_power_w"].to_numpy() - f["lamp_load_w"].to_numpy()
    TERMS[target] = {"solar_recorded": cp.asnumpy(solar), "solar_shadowed": cp.asnumpy(shadowed), "schedule": schedule, "recorded_load": f["load_power_w"].to_numpy(),
                     "v2_published_load": base + schedule * FLOOD_W, "v3_strobes_load": base + V3_CONTINUOUS_W + schedule * SPOT_AVG_W, "v3_floods_and_strobes_load": base + V3_CONTINUOUS_W + schedule * (SPOT_AVG_W + FLOOD_W)}
    print(f"[TERMS] {target} solar_mean_w={float(solar.mean()):.1f} shadowed_mean_w={float(shadowed.mean()):.1f} schedule_share={schedule.mean():.4f} schedule_source={'recorded lamps' if recorded_lamps.any() else 'cold-side rule'}")
term_stage.done("MEASURED", v3_continuous_w=V3_CONTINUOUS_W, spot_avg_w=SPOT_AVG_W, flood_w=FLOOD_W)

# %% [markdown]
# ### 5.2 Reconstruction & Scenarios
#
# The battery integrates in time order, clipped at empty and full; this is the one ordered dependency of the notebook. The recorded pass is reconstructed first from its own recorded terms and the pack it flew, read from the trace's energy over its state of charge, as a check on the integrator. The scenarios fly the pack the current encounter configuration declares for the published v2, from the configuration's initial charge.

# %%
# integrate every scenario and compare the reconstruction with the recorded battery


def integrate(t: np.ndarray, solar: np.ndarray, load: np.ndarray, start_j: float, capacity_j: float) -> np.ndarray:
    """Battery energy at every step from the net power, clipped to the pack."""
    energy = np.empty_like(t)
    energy[0] = start_j
    dt = np.diff(t)
    net = (solar - load)[:-1]
    for k in range(len(dt)):
        energy[k + 1] = min(max(energy[k] + net[k] * dt[k], 0.0), capacity_j)
    return energy


SCENARIOS = {"v2_recorded": ("solar_recorded", "recorded_load"), "v2_published_floods_shadow": ("solar_shadowed", "v2_published_load"), "v3_strobes": ("solar_shadowed", "v3_strobes_load"), "v3_floods_and_strobes": ("solar_shadowed", "v3_floods_and_strobes_load")}
BATTERY, rows = {}, []
batt_stage = report.start("BATTERY", targets=len(TRACES), scenarios=len(SCENARIOS))
for target, f in report.track(batt_stage, list(TRACES.items()), total=len(TRACES)):
    charged = f["battery_fraction"].to_numpy() > 0
    flown_j = float(np.median(f["battery_energy_j"].to_numpy()[charged] / f["battery_fraction"].to_numpy()[charged]))
    configured_j = float(CONFIGS[target]["battery_capacity_wh"]) * 3600.0
    print(f"[PACK] {target} flown_wh={flown_j / 3600:.1f} configured_wh={configured_j / 3600:.1f} initial_fraction={CONFIGS[target]['initial_battery_fraction']}")
    t = f["time_s"].to_numpy()
    for name, (solar_key, load_key) in SCENARIOS.items():
        capacity_j = flown_j if name == "v2_recorded" else configured_j
        start = float(f["battery_energy_j"].iloc[0]) if name == "v2_recorded" else float(CONFIGS[target]["initial_battery_fraction"]) * configured_j
        energy = integrate(t, TERMS[target][solar_key], TERMS[target][load_key], start, capacity_j)
        fraction = energy / capacity_j
        BATTERY[(target, name)] = fraction
        rows.append({"target": target, "scenario": name, "min_fraction": float(fraction.min()), "end_fraction": float(fraction[-1]), "abort_fraction": float(CONFIGS[target]["battery_abort_fraction"]), "above_abort": bool(fraction.min() > float(CONFIGS[target]["battery_abort_fraction"])), "mean_solar_w": float(TERMS[target][solar_key].mean()), "mean_load_w": float(TERMS[target][load_key].mean()), "capacity_wh": capacity_j / 3600.0})
    rows[-len(SCENARIOS)]["reconstruction_max_error"] = float(np.max(np.abs(BATTERY[(target, "v2_recorded")] - f["battery_fraction"].to_numpy())))
SCENARIO_TABLE = pd.DataFrame(rows)
RUN.write_text(RUN.dir("tables") / "battery_scenarios.csv", SCENARIO_TABLE.to_csv(index=False), role="table")
display(SCENARIO_TABLE)
batt_stage.done("MEASURED", rows=len(SCENARIO_TABLE), reconstruction_error=float(SCENARIO_TABLE["reconstruction_max_error"].max(skipna=True)))

# %% [markdown]
# ### 5.3 Battery Figure
#
# Battery state through each pass for every scenario, with the abort floor.

# %%
# draw the battery traces
print(f"[FIGURE before] targets={len(TRACES)} scenarios={len(SCENARIOS)}")
fig, axes = plt.subplots(len(TRACES), 1, figsize=(15, 4.5 * len(TRACES)), squeeze=False)
for ax, (target, f) in zip(axes[:, 0], TRACES.items()):
    hours = f["time_s"].to_numpy() / 3600.0
    for name in SCENARIOS:
        ax.plot(hours, BATTERY[(target, name)], label=name, lw=1.2)
    ax.plot(hours, f["battery_fraction"], ls=":", color="k", lw=1.0, label="recorded")
    ax.axhline(float(CONFIGS[target]["battery_abort_fraction"]), color="red", lw=0.8, ls="--", label="abort floor")
    ax.set(title=f"{target}: battery state through the recorded pass", xlabel="hours", ylabel="fraction", ylim=(0, 1.02))
    ax.legend(fontsize=8, ncol=3)
fig.tight_layout()
FIGURE = figures.publish(fig, RUN.dir("figures") / "battery_scenarios.png", subject="battery state of charge through the recorded JWST and Roman passes for v2 as recorded, the published v2 floods with target shadow, v3 with strobes and v3 with floods and strobes", sidecar={"scenarios": SCENARIO_TABLE.to_dict(orient="records"), "v3_continuous_w": V3_CONTINUOUS_W, "spot_avg_w": SPOT_AVG_W, "flood_w": FLOOD_W}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE}")

# %% [markdown]
# ## 6. Mass & Heat
#
# The v3 dry and wet mass from the build's engineering record, and the heat the added loads put on the bus radiator against the radiator plates' rejection at the declared temperature.

# %%
# close the mass and the added heat
SAMPLER.set_phase("mass_heat")
V2_ENG = json.loads(V2_ENGINEERING.read_text(encoding="utf-8"))
V3_ENG = json.loads(V3_ENGINEERING.read_text(encoding="utf-8"))
v2_dry = sum(c["mass_kg"] for c in V2_ENG["dry"]["components"])
v3_dry = float(V3_ENG["dry"]["mass_kg_v3"])
propellant = sum(float(v["initial_kg"]) for v in V2_ENG["stores"].values())
radiator_area = 0.0
rad_stage = report.start("RADIATORS", prims="RadiatorPlate on the bus")
bus_meshes = [p for p in meshes if "CenterBusPivot" in str(p.GetPath())]
for prim in report.track(rad_stage, bus_meshes, total=len(bus_meshes)):
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not material or material.GetPath().name != "RadiatorPlate":
        continue
    m = cache.GetLocalToWorldTransform(prim)
    mesh = UsdGeom.Mesh(prim)
    pts = np.asarray([m.Transform(tuple(map(float, q))) for q in np.asarray(mesh.GetPointsAttr().Get())])
    counts, idx, cursor = np.asarray(mesh.GetFaceVertexCountsAttr().Get()), np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), 0
    for n in counts:
        face = pts[idx[cursor:cursor + n]]
        radiator_area += 0.5 * float(np.linalg.norm(sum(np.cross(face[i], face[(i + 1) % n]) for i in range(n))))
        cursor += n
rad_stage.done("MEASURED", area_m2=round(radiator_area, 4))
rejection_w = RADIATOR_EMISSIVITY * RADIATOR_VIEW_FACTOR * 5.670374419e-8 * (RADIATOR_TEMPERATURE_C + 273.15) ** 4 * radiator_area
HEAT = pd.DataFrame([{"quantity": "v2 dry mass (kg)", "value": v2_dry}, {"quantity": "v3 dry mass (kg)", "value": v3_dry}, {"quantity": "v3 wet mass (kg)", "value": v3_dry + propellant}, {"quantity": "added continuous load (W)", "value": V3_CONTINUOUS_W}, {"quantity": "spot average load (W)", "value": SPOT_AVG_W},
                     {"quantity": "bus radiator plate area (m2)", "value": radiator_area}, {"quantity": f"bus radiator rejection at {RADIATOR_TEMPERATURE_C:g} C (W)", "value": rejection_w}, {"quantity": "added heat over rejection", "value": V3_CONTINUOUS_W / rejection_w if rejection_w else float("nan")}, {"quantity": "spot head radiating area needed (m2)", "value": SELECTION["spot"]["radiating_area_needed_m2"]}])
RUN.write_text(RUN.dir("tables") / "mass_heat.csv", HEAT.to_csv(index=False), role="table")
display(HEAT)
print(f"[MASS HEAT] v2_dry={v2_dry:.3f} v3_dry={v3_dry:.3f} wet={v3_dry + propellant:.3f} added_w={V3_CONTINUOUS_W:.1f} radiator_m2={radiator_area:.4f} rejection_w={rejection_w:.1f}")

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance
#
# The integrator must reproduce the recorded battery, the shadow must cover every kept step, and the v3 strobe operation must keep both passes above the abort floor; the floods-and-strobes case and the heat margin are findings.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
recon = SCENARIO_TABLE["reconstruction_max_error"].dropna()
v3 = SCENARIO_TABLE[SCENARIO_TABLE["scenario"] == "v3_strobes"]
ACCEPT.record("P3-01", "The integrator reproduces each recorded battery from the recorded terms", passed=bool((recon <= RECONSTRUCTION_TOLERANCE).all()), measured=f"max_error={recon.max():.5f} tolerance={RECONSTRUCTION_TOLERANCE}", evidence="tables/battery_scenarios.csv")
ACCEPT.record("P3-02", "The target shadow covers every kept step of every pass", passed=all(len(SHADOWS[t]) == len(TRACES[t]) and SHADOWS[t].filter(like="lit_fraction").notna().all().all() for t in TRACES), measured=f"rows={ {t: len(SHADOWS[t]) for t in TRACES} }", evidence="tables/shadow_summary.csv")
ACCEPT.record("P3-03", "With the strobes in place of the floods the v3 battery stays above the abort floor on both passes", passed=bool(v3["above_abort"].all()), measured=f"min_fraction={v3.set_index('target')['min_fraction'].round(4).to_dict()} floor={v3['abort_fraction'].iloc[0]}", evidence="tables/battery_scenarios.csv")
ACCEPT.record("P3-04", "The v3 dry mass in the engineering record equals the v2 dry mass plus the build's lumps", passed=v3_dry > v2_dry and abs(v3_dry - v2_dry - sum(c["mass_kg"] for c in V3_ENG["dry"]["components"][len(V2_ENG["dry"]["components"]):])) < 1e-9, measured=f"v2={v2_dry:.3f} v3={v3_dry:.3f}", evidence="tables/mass_heat.csv")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 7.2 Compute & Close-Out
#
# Compute across the phases and the headline readings.

# %%
# stop telemetry, plot compute and close the run
SAMPLES = SAMPLER.stop()
SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
HEADLINE = {f"{r.target}_{r.scenario}_min": r.min_fraction for r in SCENARIO_TABLE.itertuples()} | {"v3_dry_kg": v3_dry, "added_continuous_w": V3_CONTINUOUS_W, "radiator_rejection_w": rejection_w, **{f"{r.target}_any_shadow_steps": r.steps_any_shadow for r in SHADOW_SUMMARY.itertuples()}}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "headline": HEADLINE, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}, role="report")
display(pd.DataFrame([HEADLINE]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH} compute={FIGURE_COMPUTE}")
