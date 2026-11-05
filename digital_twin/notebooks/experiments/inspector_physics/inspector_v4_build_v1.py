# %% [markdown]
# # Inspector V4 Build V1
#
# Inspector physics study, experiment `inspector_v4_build_v1`, task cards G1-03 and G1-08. Inspector v3's 28 cold-gas thrusters cannot push away from JWST without their exhaust entering the encounter's protected cone closer than about 31 m from the target's centre, so no attitude can brake onto the 26.7 m standoff ring (D-apmc5-919). Inspector v4 is the same vehicle, cameras, lamps, strobes and sensors unchanged, with one braking port beside each arm-end axial exhaust, canted off the camera axis so its exhaust clears the protected cone down to the encounter's minimum clearance on JWST v4. This build rebuilds the vehicle with the published builder, derives the cant, checks every plume against the vehicle, measures the plume-safe outward force over clearances and attitudes on v3 and v4, compares the v4 record with the published v3 record, renders both vehicles in RTX, and writes the v4 package. Protocol `research/studies/inspector_physics/protocols/inspector_v4_build_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inputs](#3-inputs)
# - [4. Vehicle Build](#4-vehicle-build)
# - [5. Braking Feasibility](#5-braking-feasibility)
# - [6. Record Comparison](#6-record-comparison)
# - [7. Exterior Renders](#7-exterior-renders)
# - [8. Package](#8-package)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the harness, the builder and the braking design module.

# %%
# imports
import json  # records
import math  # angles
import os  # attempt binding
import platform  # runtime identity
import shutil  # package staging
import subprocess  # ECC snapshots and the publication scan
import time  # wall-clock
from pathlib import Path  # paths

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from pxr import Usd, UsdGeom  # composition checks

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, lampfixture, perf, renders, renderstage, report, run, telemetry  # harness
from observatory import braking_design as bd  # plume margins, cant and capacity
from observatory import inspector_asset  # the published builder
from observatory import inspector_payload_v3 as payload  # the showroom stage
from observatory import inspector_v3_documents as documents  # digests and sealed-record lookup

try:
    import cupy as cp  # device arrays for the builder's sweeps
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "inspector_v4_build_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), numpy=np.__version__, cupy=(cp.__version__ if cp else "absent"), usd=Usd.GetVersion(), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation, Attempt & Telemetry
#
# The builder's articulation and plume sweeps run on the granted device and the showroom renders as a container step in this allocation.

# %%
# read the grant, bind the attempt, seed and start telemetry
GRANTED = allocation.detect()
if not (GRANTED.in_allocation and GRANTED.device_uuids) or cp is None:
    raise RuntimeError(f"no granted device or no cupy (in_allocation={GRANTED.in_allocation}, cupy={cp is not None}); run inside a shard grant")
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
cp.random.seed(run.PROJECT_SEED)
GIT = run.git_identity(TEAM_ROOT)
SAMPLER = telemetry.Sampler(interval_s=float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5")), device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], device=GRANTED.device_uuids[0], budget_mib=GRANTED.budget_mib, seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])
ECC_FIELDS = ("uuid", "ecc.mode.current", "ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total", "remapped_rows.uncorrectable", "remapped_rows.pending", "remapped_rows.failure")


def ecc_snapshot(label: str) -> dict:
    """The granted card's ECC mode, volatile error counts and row-remap state, read from nvidia-smi inside the grant."""
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(ECC_FIELDS)}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip().splitlines()
    rows = [dict(zip(ECC_FIELDS, [v.strip() for v in line.split(",")], strict=True)) for line in out]
    mine = [r for r in rows if r["uuid"] == GRANTED.device_uuids[0]]
    if len(mine) != 1:
        raise RuntimeError(f"ECC query saw {[r['uuid'] for r in rows]}, not the granted card {GRANTED.device_uuids[0]}")
    return {"label": label, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **mine[0]}


ECC_START = ecc_snapshot("start")
display(pd.DataFrame([ECC_START]))
if ECC_START["remapped_rows.pending"] not in ("No", "[N/A]"):
    raise RuntimeError(f"the granted card has a pending row remap ({ECC_START}); an administrator reset is needed before a run of record")
print(f"[ECC start] mode={ECC_START['ecc.mode.current']} uncorrected={ECC_START['ecc.errors.uncorrected.volatile.total']} corrected={ECC_START['ecc.errors.corrected.volatile.total']}")

# %% [markdown]
# ## 2. Parameters
#
# Every input, tolerance and capture setting, frozen before anything is built.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
V3 = Path(K("V4_V3_PACKAGE", "/data/shared/assets/digital_twin/inspector_microsat/versions/v3"))
SOURCE = Path(K("V4_SOURCE", "/data/shared/raw/observatory_inputs/veritas/supplied/VERITAS_H_Full_Scene.usdz", note="the supplied VERITAS H model in the shared raw tree; its digest must equal the engineering specification's source digest"))
SPECIFICATION = TEAM_ROOT / K("V4_SPECIFICATION", "config/observatory/veritas_engineering.json")
DESIGN_V2 = TEAM_ROOT / K("V4_DESIGN_V2", "config/observatory/inspector_design_v2.json")
MATERIALS = TEAM_ROOT / K("V4_MATERIALS", "config/observatory/inspector_materials_v2.json")
BRAKING = TEAM_ROOT / K("V4_BRAKING_DESIGN", "config/observatory/inspector_braking_v4.json")
MISSION_SCENE = Path(K("V4_MISSION_SCENE", "/data/shared/assets/digital_twin/mission_scene/versions/v3/mission_scene_v3.usda"))
SUN_PRIM = K("V4_SUN_PRIM", "/World/Environment/Sun")
GAIN_CERTIFICATE = Path(K("V4_GAIN_CERTIFICATE", "/data/shared/assets/digital_twin/rasterized_arm/versions/v2_r1/certificates/jwst_inspect_scene_v3/fixture_certificate.json"))
RECORDS_ROOT = Path(K("V4_RECORDS_ROOT", "/data/groups/digital_twin/records/runs"))
FEASIBILITY_ATTITUDES = K("V4_FEASIBILITY_ATTITUDES", 4000, int, test=K("V4_FEASIBILITY_ATTITUDES_TEST", 400, int, units="attitudes"), units="attitudes")
FEASIBILITY_ANGLES_DEG = [float(v) for v in K("V4_FEASIBILITY_ANGLES_DEG", "40,45,50,52,55,58,60,62,63,64,66,68,70,72,74,76,78,80").split(",")]
RECORD_TOLERANCE = K("V4_RECORD_TOLERANCE", 1e-9, float, units="body m or unit vector")
TARGET_LEVEL = K("V4_TARGET_LEVEL", 0.18, float)
PANEL_ALBEDO = K("V4_PANEL_ALBEDO", 0.5, float)
HERO_SPP = K("V4_HERO_SPP", 256, int, test=K("V4_HERO_SPP_TEST", 64, int, units="samples"), units="samples")
SPP_PER_ITERATION = K("V4_SPP_PER_ITERATION", 128, int, units="samples")
HERO_WIDTH = K("V4_HERO_WIDTH", 1920, int, units="px")
HERO_HEIGHT = K("V4_HERO_HEIGHT", 1080, int, units="px")
HERO_FOCAL_MM = K("V4_HERO_FOCAL_MM", 35.0, float, units="mm")
CLOSE_FOCAL_MM = K("V4_CLOSE_FOCAL_MM", 50.0, float, units="mm")
HERO_APERTURE_MM = K("V4_HERO_APERTURE_MM", 36.0, float, units="mm")
SHOWROOM_SUN_TOWARD = [float(v) for v in K("V4_SHOWROOM_SUN_TOWARD", "-0.45,-0.60,-0.66").split(",")]
HERO_SUN_STOPS = K("V4_HERO_SUN_STOPS", 2.0, float, units="stops")
SHOWROOM_PANEL_M = K("V4_SHOWROOM_PANEL_M", 20.0, float, units="m")
SHOWROOM_PANEL_HALF_M = K("V4_SHOWROOM_PANEL_HALF_M", 4.0, float, units="m")
CLOSE_STANDOFF_M = K("V4_CLOSE_STANDOFF_M", 1.0, float, units="m")
CLOSE_EXPOSURE_STOPS = K("V4_CLOSE_EXPOSURE_STOPS", 2.0, float, units="stops", note="extra exposure on the close views, whose dark anodised arm ends sit far below the panel level the hero exposure is set for")
LAUNCH_SETTINGS = json.loads(K("V4_LAUNCH_SETTINGS", '{"/rtx/pathtracing/fireflyFilter/enabled": false}'))
ANNOTATORS = K("V4_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,HdrColor")
CAPTURE_WORKERS = K("V4_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("V4_REQUIRED_MIB", 6000, int, units="MiB")
CAPTURE_TIMEOUT_S = K("V4_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
CACHE_ENABLED = K("V4_CACHE_ENABLED", True, config.as_bool)
FIGURE_DPI = K("V4_FIGURE_DPI", 150, int, units="dpi")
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
RENDER_DENOISER = K("RENDER_DENOISER", False, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
CONFIG_HASH = K.freeze()
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "stages", "renders", "logs", "build", "package"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
PACKAGE = RUN.dir("package")
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
print(f"[PARAMS] mode={RUN_MODE} v3={V3} braking={BRAKING.name} attitudes={FEASIBILITY_ATTITUDES} angles={len(FEASIBILITY_ANGLES_DEG)} hero_spp={HERO_SPP} frame={HERO_WIDTH}x{HERO_HEIGHT} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")

# %% [markdown]
# ## 3. Inputs
#
# The source model, the engineering specification, the v2 exterior design and materials, the v3 payload design and published record, the braking design, the encounter configuration it reads, and the showroom's Sun and gain are hashed before use.

# %%
# read and hash every input
SAMPLER.set_phase("inputs")
SPEC = json.loads(SPECIFICATION.read_text(encoding="utf-8"))
BRAKING_DESIGN = json.loads(BRAKING.read_text(encoding="utf-8"))
ENCOUNTER_CONFIG = TEAM_ROOT / BRAKING_DESIGN["encounter_configuration"]
ENGINEERING_V3 = json.loads((V3 / "engineering_v3.json").read_text(encoding="utf-8"))
PAYLOAD = {"design": V3 / "design" / "inspector_design_v3.json", "engineering": V3 / "engineering_v3.json", "braking": BRAKING}
INPUT_FILES = [SOURCE, SPECIFICATION, DESIGN_V2, MATERIALS, PAYLOAD["design"], PAYLOAD["engineering"], BRAKING, ENCOUNTER_CONFIG, V3 / "inspector_microsat_v3.usda", MISSION_SCENE, GAIN_CERTIFICATE]
INPUTS = pd.DataFrame([{"file": str(p), "bytes": p.stat().st_size, "sha256": documents.sha256(p)} for p in INPUT_FILES])
RUN.write_text(RUN.dir("tables") / "inputs.csv", INPUTS.to_csv(index=False), role="table")
display(INPUTS)
if documents.sha256(SOURCE) != SPEC["source"]["sha256"]:
    raise RuntimeError(f"source model digest detected={documents.sha256(SOURCE)} configured={SPEC['source']['sha256']}")
print(f"[INPUTS] files={len(INPUTS)} source={SOURCE.name} design_target={BRAKING_DESIGN['design_target']['name']} radius_m={BRAKING_DESIGN['design_target']['radius_m']} encounter={ENCOUNTER_CONFIG.name} margin_deg={BRAKING_DESIGN['cant_margin_deg']['value']}")

# %% [markdown]
# ## 4. Vehicle Build
#
# ### 4.1 Builder Run
#
# The published builder rebuilds the vehicle from the source model and the v2 design, composes the v3 payload from its published record, and adds the braking ports: the cant is solved on the design target at the minimum clearance, re-measured on the finished vehicle, and the plume-safe outward force is held at or above the encounter's braking force over the declared clearances; every braking port and axial exhaust must reach nothing in the strict plume check.

# %%
# build the v4 vehicle with the published builder
SAMPLER.set_phase("build")
BUILD_DIR = RUN.dir("build") / "vehicle"
print(f"[BUILD before] source={SOURCE} destination={BUILD_DIR} payload={ {k: str(v) for k, v in PAYLOAD.items()} }")
started = time.perf_counter()
BUILD = inspector_asset.build_inspector_asset(SOURCE, BUILD_DIR, SPECIFICATION, DESIGN_V2, MATERIALS, PAYLOAD)
ENGINEERING = json.loads(Path(BUILD["engineering"]).read_text(encoding="utf-8"))
MANIFEST_RECORD = json.loads(Path(BUILD["manifest"]).read_text(encoding="utf-8"))
BRAKING_RECORD = ENGINEERING["propulsion"]["braking"]
STAGE = Usd.Stage.Open(BUILD["stage"])
COMPOSITION_ERRORS = [str(e) for e in STAGE.GetCompositionErrors()]
print(f"[BUILD] elapsed_s={time.perf_counter() - started:.1f} stage={BUILD['stage']} meshes={MANIFEST_RECORD['mesh_count']} triangles={MANIFEST_RECORD['triangle_count']} thrusters={len(ENGINEERING['propulsion']['thrusters'])} ports={len(BRAKING_RECORD['ports'])} cant_deg={BRAKING_RECORD['cant_deg']:.4f} composition_errors={len(COMPOSITION_ERRORS)}")

# %% [markdown]
# #### 4.1.1 V3 Baseline Build
#
# The same builder, inputs and payload without the braking design, so the v4 record's mass and thruster changes are read against a vehicle built the same way.

# %%
# build the v3 baseline with the published builder
BASELINE = inspector_asset.build_inspector_asset(SOURCE, RUN.dir("build") / "vehicle_v3", SPECIFICATION, DESIGN_V2, MATERIALS, {k: v for k, v in PAYLOAD.items() if k != "braking"})
ENGINEERING_V3_BUILT = json.loads(Path(BASELINE["engineering"]).read_text(encoding="utf-8"))
print(f"[BASELINE] stage={BASELINE['stage']} thrusters={len(ENGINEERING_V3_BUILT['propulsion']['thrusters'])} dry_kg={ENGINEERING_V3_BUILT['dry']['mass_kg']:.6f} braking={'braking' in ENGINEERING_V3_BUILT['propulsion']}")

# %% [markdown]
# ### 4.2 Braking Ports
#
# Each port's exit, exhaust and margin outside the protected cone at the minimum clearance, with the target centre straight ahead on the camera axis.

# %%
# tabulate each port and its margin at the design distance
ports = [t for t in ENGINEERING["propulsion"]["thrusters"] if t["name"] in BRAKING_RECORD["ports"]]
com = np.asarray(ENGINEERING["initial_wet"]["center_of_mass_body_m"], dtype=float)
axis = np.asarray(ENGINEERING["propulsion"]["braking_axis_body"], dtype=float)
half = math.radians(float(ENGINEERING["propulsion"]["plume_half_angle_deg"]["value"]))
margins = bd.protected_margins(np.array([t["position_body_m"] for t in ports]), np.array([t["exhaust_direction_body"] for t in ports]), com, axis, BRAKING_RECORD["design_target"]["radius_m"], BRAKING_RECORD["design_distance_m"], half)
PORTS = pd.DataFrame([{"port": t["name"], "exit_body_m": np.round(t["position_body_m"], 4).tolist(), "exhaust_body": np.round(t["exhaust_direction_body"], 4).tolist(), "off_camera_axis_deg": math.degrees(math.acos(float(np.dot(t["exhaust_direction_body"], axis)))), "margin_deg": math.degrees(m)} for t, m in zip(ports, margins, strict=True)])
RUN.write_text(RUN.dir("tables") / "braking_ports.csv", PORTS.to_csv(index=False), role="table")
display(PORTS)
print(f"[PORTS] count={len(PORTS)} cant_deg={BRAKING_RECORD['cant_deg']:.4f} worst_margin_deg={PORTS['margin_deg'].min():.4f} configured_margin_deg={BRAKING_RECORD['cant_margin_deg']} design_distance_m={BRAKING_RECORD['design_distance_m']:.4f}")

# %% [markdown]
# ### 4.3 Capacity Ladder
#
# The finished vehicle's plume-safe outward force at each declared clearance against the force the encounter's abort rule assumes it can brake with.

# %%
# show the capacity ladder the builder held
CAPACITY = pd.DataFrame(BRAKING_RECORD["capacity"])
CAPACITY["required_n"] = BRAKING_RECORD["required_outward_force_n"]
CAPACITY["over_required"] = CAPACITY["outward_capacity_n"] / CAPACITY["required_n"]
RUN.write_text(RUN.dir("tables") / "capacity_ladder.csv", CAPACITY.drop(columns=["blocked"]).to_csv(index=False), role="table")
display(CAPACITY.drop(columns=["blocked"]))
print(f"[CAPACITY] clearances={len(CAPACITY)} min_capacity_mn={CAPACITY['outward_capacity_n'].min() * 1e3:.3f} required_mn={BRAKING_RECORD['required_outward_force_n'] * 1e3:.3f} min_over_required={CAPACITY['over_required'].min():.3f}")

# %% [markdown]
# ### 4.4 Plume Clearance
#
# The builder's strict check: every axial exhaust and braking port cone reaches no rest-pose vertex, no wing vertex over its drive and no lamp over its pan and tilt; the source bells' recorded reaches are findings carried from v3.

# %%
# tabulate the plume check
plume = ENGINEERING["geometry_provenance"]["plume_clearance"]
PLUME = pd.DataFrame([{"thruster": n, "strict": n in plume["strict"], "rest_hits": len(r["rest_hits"]), "wing_hits": len(r["wing_hits"]), "lamp_hits": len(r["lamp_hits"])} for n, r in plume["thrusters"].items()])
RUN.write_text(RUN.dir("tables") / "plume_clearance.csv", PLUME.to_csv(index=False), role="table")
display(PLUME[PLUME["strict"]])
LAMP_MARGINS = {k: v["minimum_angular_margin_deg"] for k, v in plume["lamps"].items()}
print(f"[PLUME] passed={plume['passed']} strict={int(PLUME['strict'].sum())} strict_hits={int(PLUME[PLUME['strict']][['rest_hits', 'wing_hits', 'lamp_hits']].to_numpy().sum())} findings={len(plume['findings'])} lamp_margin_deg={ {k: round(v, 3) for k, v in LAMP_MARGINS.items()} }")

# %% [markdown]
# ## 5. Braking Feasibility
#
# ### 5.1 Attitude Sweep
#
# For each protected angle, the largest outward force with no side force or torque, at v3's diagonal maneuver attitude, at v4's declared camera axis and at the best of a Fibonacci set of attitudes, on the v3 and v4 records; the protected angle is the plume half-angle plus the target sphere's apparent radius, so each angle maps to a distance from the design target's centre.

# %%
# sweep attitudes and protected angles on both records
SAMPLER.set_phase("feasibility")


def feasibility(engineering: dict, label: str) -> pd.DataFrame:
    """The capacity rows of one record over the protected angles."""
    rows = engineering["propulsion"]["thrusters"]
    centre = np.asarray(engineering["initial_wet"]["center_of_mass_body_m"], dtype=float)
    exhaust = np.asarray([r["exhaust_direction_body"] for r in rows], dtype=float)
    exhaust /= np.linalg.norm(exhaust, axis=1, keepdims=True)
    torque = np.cross(np.asarray([r["position_body_m"] for r in rows], dtype=float) - centre, -exhaust)
    sphere = bd.fibonacci_directions(FEASIBILITY_ATTITUDES)
    declared = engineering["propulsion"].get("braking_axis_body")
    out = []
    stage = report.start("FEASIBILITY", record=label, angles=len(FEASIBILITY_ANGLES_DEG), attitudes=FEASIBILITY_ATTITUDES)
    for angle in report.track(stage, FEASIBILITY_ANGLES_DEG, total=len(FEASIBILITY_ANGLES_DEG)):
        protected = math.radians(angle)
        caps = np.array([bd.attitude_capacity(-exhaust, torque, exhaust, u, protected) for u in sphere])
        apparent = angle - math.degrees(half)
        out.append({"record": label, "protected_angle_deg": angle, "distance_m": BRAKING_RECORD["design_target"]["radius_m"] / math.sin(math.radians(apparent)) if 0 < apparent < 90 else np.nan,
                    "diagonal_n": bd.attitude_capacity(-exhaust, torque, exhaust, np.ones(3) / math.sqrt(3.0), protected) * ENGINEERING["propulsion"]["nominal_thrust_n"],
                    "declared_n": bd.attitude_capacity(-exhaust, torque, exhaust, np.asarray(declared, float), protected) * ENGINEERING["propulsion"]["nominal_thrust_n"] if declared else np.nan,
                    "best_n": float(caps.max()) * ENGINEERING["propulsion"]["nominal_thrust_n"], "share_with_capacity": float((caps > 1e-9).mean())})
    stage.done("MEASURED", rows=len(out))
    return pd.DataFrame(out)


FEASIBILITY = pd.concat([feasibility(ENGINEERING_V3, "v3"), feasibility(ENGINEERING, "v4")], ignore_index=True)
RUN.write_text(RUN.dir("tables") / "braking_feasibility.csv", FEASIBILITY.to_csv(index=False), role="table")
display(FEASIBILITY.pivot_table(index="protected_angle_deg", columns="record", values=["best_n", "diagonal_n", "declared_n"]))
v3_limit = float(FEASIBILITY[(FEASIBILITY["record"] == "v3") & (FEASIBILITY["best_n"] > 0)]["protected_angle_deg"].max())
v4_limit = float(FEASIBILITY[(FEASIBILITY["record"] == "v4") & (FEASIBILITY["declared_n"] > 0)]["protected_angle_deg"].max())
print(f"[FEASIBILITY] v3_best_last_angle_deg={v3_limit} v4_declared_last_angle_deg={v4_limit} rows={len(FEASIBILITY)}")

# %% [markdown]
# ### 5.2 Feasibility Figure
#
# Capacity against distance from the design target's centre, with the standoff ring, the innermost legal ring and the minimum clearance marked.

# %%
# plot capacity against distance
fig, ax = plt.subplots(figsize=(11, 5.5))
for label, column, style in (("v3 best attitude", ("v3", "best_n"), "C0-"), ("v3 diagonal attitude", ("v3", "diagonal_n"), "C0--"), ("v4 camera axis", ("v4", "declared_n"), "C2-"), ("v4 best attitude", ("v4", "best_n"), "C2:")):
    sub = FEASIBILITY[FEASIBILITY["record"] == column[0]].sort_values("distance_m")
    ax.plot(sub["distance_m"], sub[column[1]] * 1e3, style, marker="o", label=label)
radius, inspector_radius = BRAKING_RECORD["design_target"]["radius_m"], BRAKING_RECORD["inspector_radius_m"]
marks = {"minimum clearance": BRAKING_RECORD["minimum_surface_clearance_m"], **{f"ring at {c:g} m clearance": c for c in BRAKING_DESIGN["capacity_clearances_m"] if c < 10}}
for name, clearance in marks.items():
    ax.axvline(radius + inspector_radius + clearance, color="#888888", lw=0.8)
    ax.text(radius + inspector_radius + clearance, ax.get_ylim()[1] * 0.92, name, rotation=90, fontsize=8, va="top")
ax.axhline(BRAKING_RECORD["required_outward_force_n"] * 1e3, color="C3", lw=1.0, label="encounter braking force")
ax.set(xlabel="distance from the design target's centre, m", ylabel="plume-safe outward force, mN", title="Plume-safe braking on inspector v3 and v4")
ax.legend(fontsize=8)
FIGURE_FEASIBILITY = figures.publish(fig, RUN.dir("figures") / "braking_feasibility.png", subject="plume-safe outward force against distance from JWST's centre for v3 and v4 at the diagonal, camera-axis and best attitudes", sidecar={"rows": FEASIBILITY.to_dict(orient="records"), "required_n": BRAKING_RECORD["required_outward_force_n"], "marks_m": {k: radius + inspector_radius + v for k, v in marks.items()}}, dpi=FIGURE_DPI)
display(FEASIBILITY.pivot_table(index="distance_m", columns="record", values=["best_n", "declared_n"]).tail(8))
print(f"[FIGURE] {FIGURE_FEASIBILITY}")

# %% [markdown]
# ## 6. Record Comparison
#
# The v4 record against the published v3 record: cameras, payload parts, lamps and the 28 v3 thrusters unchanged, four ports added, the dry mass up by the four heads and the body bounds unchanged.

# %%
# compare the v4 record with the published v3 record
SAMPLER.set_phase("compare")
v3_thrusters, v4_thrusters = ENGINEERING_V3["propulsion"]["thrusters"], ENGINEERING["propulsion"]["thrusters"]
moved = [u["name"] for t, u in zip(v3_thrusters, v4_thrusters, strict=False) if t["name"] != u["name"] or max(np.abs(np.subtract(t["position_body_m"], u["position_body_m"])).max(), np.abs(np.subtract(t["exhaust_direction_body"], u["exhaust_direction_body"])).max()) > RECORD_TOLERANCE]


def published_fields_equal(published, built) -> bool:
    """Every field the published record carries holds the same value in the built record, which may carry more."""
    if isinstance(published, dict):
        return isinstance(built, dict) and all(k in built and published_fields_equal(v, built[k]) for k, v in published.items())
    if isinstance(published, list):
        return isinstance(built, list) and len(published) == len(built) and all(published_fields_equal(a, b) for a, b in zip(published, built, strict=True))
    return published == built


PAYLOAD_KEYS = ("cameras", "star_trackers", "spots", "spot_dims", "temperature_points", "spot_power")
payload_parts = {k: published_fields_equal(ENGINEERING_V3["payload_v3"][k], ENGINEERING["payload_v3"][k]) and ENGINEERING_V3_BUILT["payload_v3"][k] == ENGINEERING["payload_v3"][k] for k in PAYLOAD_KEYS}
head = float(SPEC["propulsion"]["head_dry_mass_kg"]["value"])
dry_delta = ENGINEERING["dry"]["mass_kg"] - ENGINEERING_V3_BUILT["dry"]["mass_kg"]
built_moved = [u["name"] for t, u in zip(ENGINEERING_V3_BUILT["propulsion"]["thrusters"], v4_thrusters, strict=False) if t != u]
COMPARISON = {
    "camera_equal": ENGINEERING_V3["camera"] == ENGINEERING["camera"],
    "payload_parts_equal": payload_parts,
    "v3_thrusters_moved": moved,
    "v3_built_thrusters_changed": built_moved,
    "thrusters": {"v3": len(v3_thrusters), "v4": len(v4_thrusters)},
    "body_bounds_equal": ENGINEERING_V3["body_bounds_m"] == ENGINEERING["body_bounds_m"],
    "dry_kg": {"v3_built": ENGINEERING_V3_BUILT["dry"]["mass_kg"], "v4": ENGINEERING["dry"]["mass_kg"], "delta": dry_delta, "four_heads": 4 * head},
    "lamp_centres_equal": ENGINEERING_V3["geometry_provenance"]["floodlights"]["centres"] == ENGINEERING["geometry_provenance"]["floodlights"]["centres"],
}
RUN.write_json(RUN.dir("tables") / "record_comparison.json", COMPARISON, role="table")
display(pd.DataFrame([{"field": k, "value": json.dumps(v)} for k, v in COMPARISON.items()]))
print(f"[COMPARE] camera_equal={COMPARISON['camera_equal']} payload_equal={all(payload_parts.values())} moved={len(moved)} thrusters={COMPARISON['thrusters']} bounds_equal={COMPARISON['body_bounds_equal']} dry_delta_kg={dry_delta:.6f} four_heads_kg={4 * head:.6f}")

# %% [markdown]
# ## 7. Exterior Renders
#
# ### 7.1 Showroom
#
# The published v3 inspector and the built v4 vehicle in the same showroom under the mission Sun, from three quarters, the front and close to the sunlit arm end where a port sits.

# %%
# author the showroom and its views
SAMPLER.set_phase("showroom")
stage = report.start("SHOWROOM", stage=RUN.dir("stages") / "showroom.usda")
SUN_SOURCE = lampfixture.light_source(MISSION_SCENE, SUN_PRIM)
SUN_LUX = float(SUN_SOURCE["attributes"]["inputs:intensity"]["value"])
GAIN_RATIO_PUBLISHED = float(json.loads(GAIN_CERTIFICATE.read_text(encoding="utf-8"))["reference_gain_ratio"])
SHOWROOM = payload.author_showroom(RUN.dir("stages") / "showroom.usda", {"v3": str(V3 / "inspector_microsat_v3.usda"), "v4": BUILD["stage"]}, SUN_SOURCE, tuple(SHOWROOM_SUN_TOWARD), panel_distance_m=SHOWROOM_PANEL_M, panel_half_m=SHOWROOM_PANEL_HALF_M, panel_albedo=PANEL_ALBEDO, label_class=lampfixture.PANEL_CLASS)
sun_exposure = lampfixture.exposure_for_level(TARGET_LEVEL, lampfixture.lambert_radiance(PANEL_ALBEDO, SUN_LUX), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=GAIN_RATIO_PUBLISHED) * 2.0**HERO_SUN_STOPS
# the close views look at the sunlit arm end (the Sun comes from +X, +Y, +Z), from the front and from outboard
right_top = np.asarray(next(t["position_body_m"] for t in ports if t["name"].startswith("RightArmPivot") and "/Top/" in t["name"]))
front_dir, side_dir = np.array([0.45, 0.75, 0.48]), np.array([0.85, 0.25, 0.46])
POSES = {"three_quarter": ([3.2, 4.2, 1.8], [0.0, 0.05, 0.0], HERO_FOCAL_MM), "front": ([0.0, 5.0, 0.5], [0.0, 0.0, 0.0], HERO_FOCAL_MM),
         "right_top_port_front": ((right_top + CLOSE_STANDOFF_M * front_dir / np.linalg.norm(front_dir)).tolist(), right_top.tolist(), CLOSE_FOCAL_MM), "right_top_port_side": ((right_top + CLOSE_STANDOFF_M * side_dir / np.linalg.norm(side_dir)).tolist(), right_top.tolist(), CLOSE_FOCAL_MM)}
HERO_VIEWS = [{"name": f"{asset}__{pose}", "position": list(eye), "look_at": list(look), "up": [0.0, 0.0, 1.0], "exposure_time_s": sun_exposure * (2.0**CLOSE_EXPOSURE_STOPS if pose.endswith(("_front", "_side")) else 1.0), "focal_length_mm": focal, "horizontal_aperture_mm": HERO_APERTURE_MM, "vertical_aperture_mm": HERO_APERTURE_MM * HERO_HEIGHT / HERO_WIDTH, "variant": {"set": "asset", "selection": asset},
               "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": "sun"}], "require_semantic_classes": 1} for pose, (eye, look, focal) in POSES.items() for asset in ("v3", "v4")]
print(f"[SHOWROOM] views={len(HERO_VIEWS)} frame={HERO_WIDTH}x{HERO_HEIGHT} sun_exposure_s={sun_exposure:.4g} sun_lux={SUN_LUX:,.0f} gain={GAIN_RATIO_PUBLISHED:.6f} close_standoff_m={CLOSE_STANDOFF_M}")
stage.done("AUTHORED", views=len(HERO_VIEWS), sun_exposure_s=round(sun_exposure, 6))

# %% [markdown]
# ### 7.2 Capture
#
# One launch renders every view path traced at the hero samples, the firefly filter held off.

# %%
# render the showroom
SAMPLER.set_phase("capture")
print(f"[REQUEST before] views={len(HERO_VIEWS)} spp={HERO_SPP} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib}")
allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what="v3 and v4 showroom captures")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
accumulate = ["--accumulate-total"] if HERO_SPP > SPP_PER_ITERATION else []
REQUESTS = {"showroom": {"name": "showroom", "stage_path": Path(SHOWROOM["path"]), "views": HERO_VIEWS, "out_dir": RUN.dir("renders") / "showroom", "log_path": RUN.dir("logs") / "capture_showroom.log", "width": HERO_WIDTH, "height": HERO_HEIGHT, "total_spp": HERO_SPP, "knobs": dict(K.values()), "exposure_mode": "fixed",
                         "exposure_time_s": float(sun_exposure), "calibration_view": HERO_VIEWS[0]["name"], "annotators": ANNOTATORS, "require_semantic_classes": 1, "timeout_s": CAPTURE_TIMEOUT_S, "launch_settings": LAUNCH_SETTINGS or None, "cache": CACHE, "extra_flags": ["--variant-prim", "/World/Inspector", "--no-fail-on-saturated", *accumulate]}}
RESULTS = renderstage.capture_many(REQUESTS, workers=CAPTURE_WORKERS)
print("[CAPTURE] " + " ".join(f"{name}={result.status}/{result.report.get('views', 0)}/{result.elapsed_s:.1f}s" for name, result in RESULTS.items()))
failed = {n: r.reason for n, r in RESULTS.items() if not r.ok}
if failed:
    raise RuntimeError(f"captures did not complete: {failed}")

# %% [markdown]
# ### 7.3 Exterior Figure
#
# Each pose side by side for v3 and v4; the close views show the ports beside the axial exhausts under the lamps.

# %%
# assemble the exterior figure and read back each frame's renderer and samples
frames = []
fig, axes = plt.subplots(len(POSES), 2, figsize=(16, 4.6 * len(POSES)))
for i, pose in enumerate(POSES):
    for j, asset in enumerate(("v3", "v4")):
        loaded = renders.load_view(RESULTS["showroom"].out_dir, f"{asset}__{pose}")
        axes[i, j].imshow(np.asarray(loaded["arrays"]["rgb"])[..., :3])
        axes[i, j].set(title=f"{asset}: {pose.replace('_', ' ')}", xticks=[], yticks=[])
        side = loaded["sidecar"]
        frames.append({"view": f"{asset}__{pose}", "renderer": side["renderer"], "effective_spp": int(side["accumulation"]["effective_spp"]), "declared_spp": HERO_SPP, "pose_ok": bool(np.allclose(side["position"], POSES[pose][0], atol=1e-6) and np.allclose(side["look_at"], POSES[pose][1], atol=1e-6))})
fig.tight_layout()
FIGURE_EXTERIOR = figures.publish(fig, RUN.dir("figures") / "v3_v4_exterior.png", subject="the published v3 inspector and the v4 vehicle with its braking ports, in sunlight from three quarters, the front and close to a sunlit arm end", sidecar={"poses": {k: {"eye": list(v[0]), "look_at": list(v[1]), "focal_mm": v[2]} for k, v in POSES.items()}, "hero_spp": HERO_SPP, "sun_exposure_s": sun_exposure}, dpi=FIGURE_DPI)
FRAMES = pd.DataFrame(frames)
RUN.write_text(RUN.dir("tables") / "exterior_frames.csv", FRAMES.to_csv(index=False), role="table")
display(FRAMES)
print(f"[FIGURE] {FIGURE_EXTERIOR} frames={len(FRAMES)}")

# %% [markdown]
# ## 8. Package
#
# The flattened v4 stage with its textures, the v4 engineering record, the build manifest, geometry and comparison records, the designs it was built from, the feasibility table and the reproduction record.

# %%
# stage the package
SAMPLER.set_phase("package")
stage = report.start("PACKAGE", package=PACKAGE)
build_dir = Path(BUILD["directory"])
shutil.copy2(build_dir / "veritas_h.usdc", PACKAGE / "inspector_microsat_v4.usdc")
shutil.copytree(build_dir / "textures", PACKAGE / "textures")
for name, target in (("engineering.json", "engineering_v4.json"), ("manifest.json", "build_manifest.json"), ("geometry.json", "geometry_v4.json"), ("engineering_v4_comparison.json", "engineering_baseline_comparison.json")):
    shutil.copy2(build_dir / name, PACKAGE / target)
    stage.step(copied=name, as_=target)
(PACKAGE / "design").mkdir()
for path in (DESIGN_V2, MATERIALS, PAYLOAD["design"], BRAKING):
    shutil.copy2(path, PACKAGE / "design" / path.name)
    stage.step(copied=path.name, as_=f"design/{path.name}")
shutil.copy2(RUN.dir("tables") / "braking_feasibility.csv", PACKAGE / "braking_feasibility.csv")
shutil.copy2(RUN.dir("tables") / "record_comparison.json", PACKAGE / "record_comparison_v3.json")
REPRODUCE = dict(schema="jwst-asset-reproduce-v1", repository="jwst-inspect/jwst_inspect", commit=GIT["commit"], entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {GIT['commit']} && python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} && sbatch --gres=shard:<pool>:<n> --comment=\"$(jwst-gpu-plan comment <plan>)\" sbatch/run_inspector_v4_build_v1.sbatch; the package is outputs/runs/<run>/package",
                 environment="kernel jwst-dt from the shared Miniforge with environment/jwst-dt.requirements.lock at the commit; RTX captures in /data/shared/containers/isaac-sim-6.1.0.sqsh", run_record=f"slurm:{os.environ.get('SLURM_JOB_ID', '')}",
                 inputs=[{"path": row.file, "sha256": row.sha256} for row in INPUTS.itertuples() if not row.file.startswith(str(TEAM_ROOT))])
(PACKAGE / "REPRODUCE.json").write_text(json.dumps(REPRODUCE, indent=2) + "\n", encoding="utf-8")
check = Usd.Stage.Open(str(PACKAGE / "inspector_microsat_v4.usdc"))
PACKAGE_ERRORS = [str(e) for e in check.GetCompositionErrors()]
private = [p.name for p in PACKAGE.rglob("*.json") if any(s in p.read_text(encoding="utf-8") for s in ("/data/scratch/", "/data/scratch2/", "/home/"))]
print(f"[PACKAGE] files={sum(1 for p in PACKAGE.rglob('*') if p.is_file())} stage_errors={len(PACKAGE_ERRORS)} records_naming_private_paths={private} commit={GIT['commit'][:12]}")
stage.done("AUTHORED", files=sum(1 for p in PACKAGE.rglob("*") if p.is_file()), stage_errors=len(PACKAGE_ERRORS), private=private)

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance
#
# The build is accepted when the vehicle composes, every port clears the protected cone by the margin at the minimum clearance, the plume-safe outward force meets the encounter's braking force at every declared clearance, no strict plume reaches the vehicle, the v3 parts and thrusters are unchanged, the mass adds exactly the four heads, every frame is path traced at its samples, the package passes the publication scan, and the card's uncorrected ECC count did not rise.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
drift = float(BRAKING_DESIGN["margin_drift_tolerance_deg"])
ACCEPT.record("IV4-01", "The v4 stage composes with no errors", passed=not COMPOSITION_ERRORS and not PACKAGE_ERRORS, measured=f"build_errors={len(COMPOSITION_ERRORS)} package_errors={len(PACKAGE_ERRORS)}", evidence="package/inspector_microsat_v4.usdc")
ACCEPT.record("IV4-02", "Four braking ports clear the protected cone by the configured margin at the minimum clearance on the design target", passed=len(PORTS) == 4 and float(PORTS["margin_deg"].min()) >= float(BRAKING_DESIGN["cant_margin_deg"]["value"]) - drift, measured=f"ports={len(PORTS)} worst_margin_deg={PORTS['margin_deg'].min():.4f} configured={BRAKING_DESIGN['cant_margin_deg']['value']} drift={drift} cant_deg={BRAKING_RECORD['cant_deg']:.4f}", evidence="tables/braking_ports.csv")
ACCEPT.record("IV4-03", "The plume-safe outward force meets the encounter's braking force at every declared clearance", passed=bool((CAPACITY["over_required"] >= 1.0).all()), measured=f"min_capacity_mn={CAPACITY['outward_capacity_n'].min() * 1e3:.3f} required_mn={BRAKING_RECORD['required_outward_force_n'] * 1e3:.3f}", evidence="tables/capacity_ladder.csv")
strict_hits = int(PLUME[PLUME["strict"]][["rest_hits", "wing_hits", "lamp_hits"]].to_numpy().sum())
ACCEPT.record("IV4-04", "No axial exhaust or braking port cone reaches the vehicle, a wing over its drive or a lamp over its pan and tilt", passed=bool(plume["passed"]) and strict_hits == 0 and int(PLUME["strict"].sum()) == 8, measured=f"strict={int(PLUME['strict'].sum())} strict_hits={strict_hits} lamp_margin_min_deg={min(LAMP_MARGINS.values()):.3f}", evidence="tables/plume_clearance.csv")
ACCEPT.record("IV4-05", "Cameras, payload parts, lamps and the 28 v3 thrusters are unchanged from the published v3 record and the v3 build, and the body bounds hold", passed=COMPARISON["camera_equal"] and all(payload_parts.values()) and not moved and not built_moved and COMPARISON["lamp_centres_equal"] and COMPARISON["body_bounds_equal"] and len(v4_thrusters) == len(v3_thrusters) + 4, measured=f"moved={len(moved)} built_changed={len(built_moved)} payload_equal={all(payload_parts.values())} thrusters={len(v3_thrusters)}->{len(v4_thrusters)}", evidence="tables/record_comparison.json")
ACCEPT.record("IV4-06", "The dry mass adds exactly the four braking heads to the v3 build and the inertia stays positive definite", passed=abs(dry_delta - 4 * head) < 1e-9 and min(np.linalg.eigvalsh(np.asarray(ENGINEERING["dry"]["inertia_com_body_kg_m2"]))) > 0, measured=f"delta_kg={dry_delta:.6f} heads_kg={4 * head:.6f}", evidence="package/engineering_v4.json")
ACCEPT.record("IV4-07", "Every exterior frame is path traced at its declared samples from its declared pose", passed=bool((FRAMES["renderer"] == "PathTracing").all() and (FRAMES["effective_spp"] == FRAMES["declared_spp"]).all() and FRAMES["pose_ok"].all()), measured=f"frames={len(FRAMES)} renderers={sorted(FRAMES['renderer'].astype(str).unique())} spp={sorted(FRAMES['effective_spp'].unique().tolist())}", evidence="tables/exterior_frames.csv")
scan = subprocess.run(["jwst-asset-publish", "scan", str(PACKAGE)], capture_output=True, text=True, check=False)
RUN.write_text(RUN.dir("reports") / "publication_scan.txt", scan.stdout + scan.stderr, role="report")
scan_defects = [line for line in (scan.stdout + scan.stderr).splitlines() if "DEFECT" in line or "no REPRODUCE.json" in line]
print(f"[SCAN] exit={scan.returncode} defects={len(scan_defects)} {scan_defects[:3]}")
ACCEPT.record("IV4-08", "The package passes the publication scan with no defect and names no private path", passed=scan.returncode == 0 and not scan_defects and not private, measured=f"exit={scan.returncode} defects={len(scan_defects)} private={private}", evidence="reports/publication_scan.txt")
ECC_END = ecc_snapshot("end")
ECC = pd.DataFrame([ECC_START, ECC_END])
RUN.write_text(RUN.dir("tables") / "ecc.csv", ECC.to_csv(index=False), role="table")
uncorrected_rise = int(ECC_END["ecc.errors.uncorrected.volatile.total"]) - int(ECC_START["ecc.errors.uncorrected.volatile.total"]) if ECC_START["ecc.errors.uncorrected.volatile.total"].isdigit() and ECC_END["ecc.errors.uncorrected.volatile.total"].isdigit() else None
ACCEPT.record("IV4-09", "The granted card's uncorrected ECC count did not rise during the run", passed=uncorrected_rise == 0, measured=f"start={ECC_START['ecc.errors.uncorrected.volatile.total']} end={ECC_END['ecc.errors.uncorrected.volatile.total']} corrected_end={ECC_END['ecc.errors.corrected.volatile.total']} mode={ECC_END['ecc.mode.current']}", evidence="tables/ecc.csv")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 9.2 Compute & Close-Out
#
# Compute across the phases, the package manifest and the headline readings.

# %%
# stop telemetry, write the package manifest and close the run
SAMPLES = SAMPLER.stop()
SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
MANIFEST = pd.DataFrame([{"path": str(p.relative_to(PACKAGE)), "bytes": p.stat().st_size, "sha256": documents.sha256(p)} for p in sorted(PACKAGE.rglob("*")) if p.is_file()])
RUN.write_text(PACKAGE / "MANIFEST.csv", MANIFEST.to_csv(index=False), role="table")
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
HEADLINE = {"cant_deg": BRAKING_RECORD["cant_deg"], "worst_port_margin_deg": float(PORTS["margin_deg"].min()), "min_capacity_n": float(CAPACITY["outward_capacity_n"].min()), "required_n": BRAKING_RECORD["required_outward_force_n"], "v3_best_last_angle_deg": v3_limit, "v4_declared_last_angle_deg": v4_limit, "dry_kg_v4": ENGINEERING["dry"]["mass_kg"], "dry_delta_kg": dry_delta, "lamp_margin_min_deg": min(LAMP_MARGINS.values())}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "package": str(PACKAGE), "headline": HEADLINE, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "device_uuid": GRANTED.device_uuids[0], "ecc": {"start": ECC_START, "end": ECC_END}, "elapsed_s": round(ELAPSED_S, 1)}, role="report")
display(pd.DataFrame([HEADLINE]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} package_files={len(MANIFEST)} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH} compute={FIGURE_COMPUTE}")
