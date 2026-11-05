# %% [markdown]
# # Lane Fixtures V1
#
# Render fidelity regression study, stage `lane_fixtures_v1`, serving G1-27 and the G1-18 regression suite. Before any appearance difference between render lanes is attributed to rendering, every lane has to see the same geometry through the same published sensor contract. This stage builds the fixtures that decide it and measures every lane against them.
#
# A grid of square targets spans the field of view at every published range, on a backdrop just behind it, lit by the release's own sun, with albedos solved from the published exposure so every edge carries the same contrast. Each lane renders the fixtures twice in separate launches at the sensor's full resolution. The stage measures every edge against the pinhole projection of the target corners, every distance against the plane it hits, and every target's level against the Lambert prediction under the published exposure, and reports the lane's own repeat floor beside the plan's 0.5 pixel and 1 millimetre or 0.1 percent bars. Protocol `research/studies/render_fidelity_regression/protocols/lane_fixtures_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Published Inputs](#3-published-inputs)
# - [4. Fixture Stage](#4-fixture-stage)
# - [5. Lane Captures](#5-lane-captures)
# - [6. Measurement](#6-measurement)
# - [7. Certificate](#7-certificate)
# - [8. Report & Close-Out](#8-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness and the device array module.

# %%
# imports
import dataclasses  # settled-view lane variants
import json  # sidecar and report parsing
import os  # environment knobs and attempt binding
import platform  # runtime identity for the provenance row
import sys  # interpreter identity
import time  # wall-clock for the stage and each phase
from datetime import UTC, datetime  # written-at stamps for reused fixture stages
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # layout, error and radiometry figures
import numpy as np  # buffers read from disk and the edge measurement
import pandas as pd  # evidence tables
import yaml  # the published camera block
from IPython.display import display  # dataframe display
from tqdm.auto import tqdm  # one progress bar over the lane launches

import dtlib  # package root for the checkout location
from dtlib import allocation, cache, config, figures, lanefixtures, lanes, perf, raster, regression, report, run, telemetry  # harness

try:
    import cupy as cp  # device arrays for the per-pixel luminance reductions
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "lane_fixtures_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# Every capture runs as a step inside the allocation reported here, so every lane is measured on one device. A run with no device stops here.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"), "helper_says": allocation.budget_from_helper()}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids and cp is not None):
    raise RuntimeError(f"lane_fixtures_v1 needs a granted device and CuPy: in_allocation={GRANTED.in_allocation} devices={len(GRANTED.device_uuids)} cupy={'present' if cp else 'absent'}")
xp = cp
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
# Every tunable this stage uses, resolved from the common pipeline layer and this experiment's layer, then frozen. The acceptance bars are the plan's section 3.2 values; the repeat count sets the floor the bars are read against.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
RELEASE_STAGE = K("FIXTURE_RELEASE_STAGE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/jwst_inspect_scene_v1_1.usda", config.as_path)
SENSOR_SPEC = K("FIXTURE_SENSOR_SPEC", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_spec.yaml", config.as_path)
RANGE_TABLE = K("FIXTURE_RANGE_TABLE", "interface/v2/pixel_footprint_v1.csv", config.as_path)
CATALOGUE_PATH = K("FIXTURE_LANE_CATALOGUE", "config/lanes/raster_lanes_v1.yaml", config.as_path)
LANE_IDS = K("FIXTURE_LANES", "pt_mdl,rt2,legacy,legacy_dlaa,legacy_unlimited_rr_off_aa0,minimal_m3,storm_preview,nvdiffrast_preview", config.as_str_list, test=K("FIXTURE_LANES_TEST", "pt_mdl,nvdiffrast_preview", config.as_str_list))
TEMPORAL_MODES = K("FIXTURE_TEMPORAL_MODES", "RealTimePathTracing,RaytracedLighting", config.as_str_list)
ANNOTATORS = K("FIXTURE_ANNOTATORS", "rgb,HdrColor,distance_to_camera,semantic_segmentation")
GRID_FRACTION = K("FIXTURE_GRID_FRACTION", 0.8, float)
TARGET_PX = K("FIXTURE_TARGET_PX", 120.0, float, units="px")
BACKSET_M = K("FIXTURE_BACKSET_M", 0.01, float, units="m")
STANDOFF_FACTOR = K("FIXTURE_STANDOFF_FACTOR", 2.0, float)
LATERAL_SPACING_FACTOR = K("FIXTURE_LATERAL_SPACING_FACTOR", 1.5, float)
BACKDROP_MARGIN = K("FIXTURE_BACKDROP_MARGIN", 1.3, float)
TARGET_LINEAR = K("FIXTURE_TARGET_LINEAR", 0.2, float)
BACKDROP_LINEAR = K("FIXTURE_BACKDROP_LINEAR", 0.02, float)
SUBPIXEL_PHASED = K("FIXTURE_SUBPIXEL_PHASED", True, config.as_bool)
EDGE_WINDOW_PX = K("FIXTURE_EDGE_WINDOW_PX", 12, float, units="px")
PROJECTION_TOL_PX = K("FIXTURE_PROJECTION_TOL_PX", 0.5, float, units="px")
DEPTH_TOL_M = K("FIXTURE_DEPTH_TOL_M", 0.001, float, units="m")
DEPTH_TOL_FRACTION = K("FIXTURE_DEPTH_TOL_FRACTION", 0.001, float)
REPEATS = K("FIXTURE_REPEATS", 2, int, test=K("FIXTURE_REPEATS_TEST", 1, int), units="launches")
SETTLE_FRAMES = K("FIXTURE_SETTLE_FRAMES", 16, int, units="frames")
TOTAL_SPP = K("FIXTURE_TOTAL_SPP", 128, int, units="samples")
CLIPPING = tuple(float(v) for v in K("FIXTURE_CLIPPING", "1.0,2000", config.as_str_list))
REQUIRED_MIB = K("FIXTURE_REQUIRED_MIB", 11000, int, units="MiB")
STALL_WINDOW_S = K("FIXTURE_STALL_WINDOW_S", 900.0, float, units="s")
TIMEOUT_S = K("FIXTURE_TIMEOUT_S", 7200.0, float, units="s")
RESUME = K("FIXTURE_RESUME", True, config.as_bool, note="reuse a finished capture of the identical lane, stage, views, frame, program, image and repeat")
EXPOSURE_KNOBS = {name: K(name, default, cast) for name, default, cast in (
    ("EXPOSURE_TONEMAP_OP", 1, int), ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 8.0, float), ("EXPOSURE_RESPONSIVITY", 1.0, float), ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool),
    ("EXPOSURE_LADDER", "2.0,2e-9,1", str), ("EXPOSURE_LADDER_SPP", 32, int), ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float), ("EXPOSURE_TARGET_MEDIAN", 0.2121, float),
    ("EXPOSURE_CLIPPED_MAX", 0.25, float), ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float), ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float), ("EXPOSURE_SETTLE_STEPS", 1, int),
)}
KIT_KNOBS = {"RENDER_DENOISER": K("RENDER_DENOISER", True, config.as_bool), "KIT_EXPERIENCE": K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit"), "KIT_WARMUP_STEPS": K("KIT_WARMUP_STEPS", 2, int, units="steps")}
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} lanes={','.join(LANE_IDS)} repeats={REPEATS} bars=({PROJECTION_TOL_PX} px, max({DEPTH_TOL_M} m, {DEPTH_TOL_FRACTION} of range))")

# %% [markdown]
# ### 2.1 Run Identity & Lanes
#
# The run opens its own directory tree under the attempt, the lanes come from the catalogue, and the stage asserts its memory budget before it renders.

# %%
# open the run, resolve the lanes and assert the budget
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("reports", "figures", "fixture"), resolved_config_yaml=K.to_yaml())
CATALOGUE = lanes.load_catalogue(TEAM_ROOT / CATALOGUE_PATH if not CATALOGUE_PATH.is_absolute() else CATALOGUE_PATH)
LANES = lanes.select(CATALOGUE, LANE_IDS)
REFERENCE_ID = LANES[0].id
if CATALOGUE[REFERENCE_ID].role != "reference":
    raise ValueError(f"the first fixture lane must be the catalogue reference, got {REFERENCE_ID} with role {CATALOGUE[REFERENCE_ID].role}")
if GRANTED.budget_mib < REQUIRED_MIB:
    report.blocked("BUDGET", f"granted {GRANTED.budget_mib} MiB against required {REQUIRED_MIB} MiB", slices=GRANTED.shards)
    raise RuntimeError(f"budget {GRANTED.budget_mib} MiB is below the {REQUIRED_MIB} MiB one launch needs; resubmit with more slices")
display(pd.DataFrame([{"lane": lane.id, "backend": lane.backend, "mode": lane.mode, "material_model": lane.material_model, "temporal": lane.mode in TEMPORAL_MODES, "description": lane.description} for lane in LANES]))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} lanes={len(LANES)} reference={REFERENCE_ID} budget_mib={GRANTED.budget_mib} required_mib={REQUIRED_MIB} resume={RESUME}")

# %% [markdown]
# ## 3. Published Inputs
#
# ### 3.1 Sensor
#
# The intrinsics come from the published inspector camera block, the block the inspector specification adopts when it restates none, checked against every intrinsic it publishes and against the footprint table's instantaneous field of view, so the expectation and the table the ranges come from describe one camera.

# %%
# read the published camera and check it against its own intrinsics and the footprint table
SPEC_SHA = run.sha256_file(SENSOR_SPEC)
CAMERA, CAMERA_SOURCE = lanefixtures.published_camera(SENSOR_SPEC)
SENSOR = lanefixtures.Sensor.from_spec(CAMERA)
RANGES_PATH = TEAM_ROOT / RANGE_TABLE if not RANGE_TABLE.is_absolute() else RANGE_TABLE
RANGES = pd.read_csv(RANGES_PATH)
ifov_mismatch = float((RANGES["ifov_rad"] - 1.0 / SENSOR.fx).abs().max())
if ifov_mismatch > 1e-9:
    raise ValueError(f"footprint table IFOV differs from the camera's 1/fx by {ifov_mismatch:.3g} rad")
EXPOSURE_TIME_S = float(CAMERA["resolved"]["exposure_s"])
if float(CAMERA["resolved"]["f_number"]) != EXPOSURE_KNOBS["EXPOSURE_F_NUMBER"] or float(CAMERA["resolved"]["iso"]) != EXPOSURE_KNOBS["EXPOSURE_FILM_ISO"]:
    raise ValueError(f"the exposure knobs f/{EXPOSURE_KNOBS['EXPOSURE_F_NUMBER']} ISO {EXPOSURE_KNOBS['EXPOSURE_FILM_ISO']} differ from the published camera f/{CAMERA['resolved']['f_number']} ISO {CAMERA['resolved']['iso']}")
display(pd.DataFrame([dataclasses.asdict(SENSOR)]).T.rename(columns={0: "value"}))
display(RANGES)
print(f"[SENSOR] spec={SENSOR_SPEC} sha256={SPEC_SHA[:16]} camera_source={CAMERA_SOURCE['camera_source']} camera_source_sha256={CAMERA_SOURCE['camera_source_sha256'][:16]} px={SENSOR.width}x{SENSOR.height} fx={SENSOR.fx:.3f} ifov_mismatch_rad={ifov_mismatch:.2e} exposure_s={EXPOSURE_TIME_S} ranges={RANGES['range_m'].tolist()} table_sha256={run.sha256_file(RANGES_PATH)[:16]}")

# %% [markdown]
# ### 3.2 Release Sun & Bounds
#
# The light is the release's own distant light, read from the composed release with its world direction and irradiance, and the fixtures are laid out from the release's bounding sphere so they sit clear of the observatory on its sunward side.

# %%
# read the release sun and the scene's bounding sphere
RELEASE_SHA = run.sha256_file(RELEASE_STAGE)
SUN = lanefixtures.release_sun(RELEASE_STAGE)
BOUNDS = lanefixtures.scene_bounds(RELEASE_STAGE)
display(pd.DataFrame([{"quantity": k, "value": json.dumps(v)} for k, v in {**SUN, **{f"bounds_{k}": v for k, v in BOUNDS.items()}}.items()]))
print(f"[SUN] release={RELEASE_STAGE.name} sha256={RELEASE_SHA[:16]} light={SUN['path']} toward={np.round(SUN['toward'], 4).tolist()} irradiance_luma={SUN['irradiance_luma']:,.1f} angle_deg={SUN['angle_deg']} scene_radius_m={BOUNDS['radius']:.3f}")

# %% [markdown]
# ### 3.3 Exposure Gain & Albedos
#
# The albedos put a sun-facing target and its backdrop at declared linear output levels under the exposure-gain model: time times ISO over one hundred over the f-number squared, times responsivity. RTX writes its frame linear in radiance under the Linear tonemap operator, so the levels are linear and sit low enough that a lane several times brighter than the model still stays below its eight-bit ceiling. The radiometry measured below tests the model on every lane, and the reference lane's ratio is the gain the tradeoff stage displays the raster lanes with.

# %%
# solve the target and backdrop albedos under the published exposure
GAIN = lanefixtures.rtx_exposure_gain(EXPOSURE_TIME_S, EXPOSURE_KNOBS["EXPOSURE_FILM_ISO"], EXPOSURE_KNOBS["EXPOSURE_F_NUMBER"], EXPOSURE_KNOBS["EXPOSURE_RESPONSIVITY"])
ALBEDO = lanefixtures.albedos(TARGET_LINEAR, BACKDROP_LINEAR, gain=GAIN, irradiance=SUN["irradiance_luma"])
EXPECTED_LINEAR = {"target": TARGET_LINEAR, "backdrop": BACKDROP_LINEAR}
display(pd.DataFrame([{"surface": k, "albedo": v, "expected_linear": EXPECTED_LINEAR[k], "expected_eight_bit": EXPECTED_LINEAR[k] * 255.0} for k, v in ALBEDO.items()]))
print(f"[ALBEDO] gain={GAIN:.6g} irradiance={SUN['irradiance_luma']:,.1f} target={ALBEDO['target']:.5f} backdrop={ALBEDO['backdrop']:.5f} contrast_linear={EXPECTED_LINEAR['target'] - EXPECTED_LINEAR['backdrop']:.4f}")

# %% [markdown]
# ## 4. Fixture Stage
#
# ### 4.1 Layout
#
# One camera per range on a plane sunward of the observatory, each looking along the sun's direction at nine targets over the declared fraction of the frame. Each target keeps the same pixel side at every range and every expected edge is the pinhole projection of its corners. The nine targets carry nine different sub-pixel phases on each axis, so a lane that samples pixel centres is measured across the pixel rather than at one offset.

# %%
# lay out cameras, target grids and backdrops for every published range
PLAN = lanefixtures.layout(SENSOR, RANGES["range_m"].astype(float).tolist(), sun_toward=np.asarray(SUN["toward"]), scene_centre=np.asarray(BOUNDS["centre"]), scene_radius=BOUNDS["radius"], grid_fraction=GRID_FRACTION, target_px=TARGET_PX, backset_m=BACKSET_M, standoff_factor=STANDOFF_FACTOR, lateral_spacing_factor=LATERAL_SPACING_FACTOR, backdrop_margin=BACKDROP_MARGIN, stage_up=np.array([0.0, 0.0, 1.0]), phased=SUBPIXEL_PHASED)
PLAN_PATH = RUN.write_json(RUN.dir("fixture") / "plan.json", PLAN)
TARGET_TABLE = pd.DataFrame([{"range_m": g["range_m"], "target": t["name"], "grid_x": t["grid"][0], "grid_y": t["grid"][1], "side_m": t["side_m"], "phase_u": (t["subpixel_phase"] or [None, None])[0], "phase_v": (t["subpixel_phase"] or [None, None])[1], **t["expected_px"]} for g in PLAN["groups"] for t in g["targets"]])
display(TARGET_TABLE.head(12))
fig, (ax_plan, ax_image) = plt.subplots(1, 2, figsize=(15, 5.5))
right, forward = np.asarray(PLAN["right"]), np.asarray(PLAN["forward"])
origin = np.asarray(BOUNDS["centre"])
for group in PLAN["groups"]:
    eye = np.asarray(group["eye"]) - origin
    centres = np.asarray([t["centre"] for t in group["targets"]]) - origin
    backdrop = np.asarray(group["backdrop"]["centre"]) - origin
    half = group["backdrop"]["half_width_m"]
    ax_plan.plot([eye @ right, (eye + forward * group["range_m"]) @ right], [eye @ forward, (eye + forward * group["range_m"]) @ forward], color="0.6", lw=0.8)
    ax_plan.plot([backdrop @ right - half, backdrop @ right + half], [backdrop @ forward, backdrop @ forward], color="0.3", lw=2)
    ax_plan.scatter(centres @ right, centres @ forward, s=6)
    ax_plan.annotate(f"{group['range_m']:g} m", (eye @ right, eye @ forward), fontsize=8)
ax_plan.add_patch(plt.Circle((0, 0), BOUNDS["radius"], fill=False, color="tab:red", label="observatory bounding sphere"))
ax_plan.set_xlabel("lateral (m)")
ax_plan.set_ylabel("along the sun direction, away from the sun (m)")
ax_plan.set_aspect("equal")
ax_plan.legend(fontsize=8)
group = PLAN["groups"][0]
for t in group["targets"]:
    e = t["expected_px"]
    ax_image.add_patch(plt.Rectangle((e["u_left"], e["v_top"]), e["u_right"] - e["u_left"], e["v_bottom"] - e["v_top"], fill=False))
ax_image.set_xlim(0, SENSOR.width)
ax_image.set_ylim(SENSOR.height, 0)
ax_image.set_aspect("equal")
ax_image.set_title(f"expected target edges at {group['range_m']:g} m, identical in pixels at every range")
FIGURE_LAYOUT = figures.publish(fig, RUN.dir("figures") / "fixture_layout.png", subject="camera and target layout over the observatory, and the expected target edges in the image", sidecar={"plan": PLAN_PATH.name, "targets": len(TARGET_TABLE), "ranges": RANGES["range_m"].tolist()})
print(f"[LAYOUT] groups={len(PLAN['groups'])} targets={len(TARGET_TABLE)} phases_u={TARGET_TABLE['phase_u'].nunique()} phases_v={TARGET_TABLE['phase_v'].nunique()} camera_plane_m={PLAN['camera_plane_distance_m']:.2f} spacing_m={PLAN['spacing_m']:.2f} figure={FIGURE_LAYOUT}")

# %% [markdown]
# ### 4.2 Author & Validate
#
# The fixture layer sublayers the release and carries its units and up axis. It is reopened and checked: every target present with its class and the no-shadow primvar, every backdrop present, and nothing else authored over the release.

# %%
# author the fixture stage over the release and verify it on reopening
from pxr import Usd, UsdGeom  # noqa: E402 - the USD bindings, needed only from here

# the fixture stage lives in the attempt workspace so a restart's captures resume against the same stage bytes; it is
# reused only when the plan and albedos it was authored from are identical, and rebuilt from nothing otherwise
FIXTURE_DIR = WORKSPACE / "fixture"
FIXTURE_STAGE = FIXTURE_DIR / "fixtures.usda"
FIXTURE_KEY = run.sha256_text(json.dumps({"plan": PLAN, "albedo": ALBEDO, "release_sha256": RELEASE_SHA}, sort_keys=True))
key_path = FIXTURE_DIR / "fixture_key.json"
if FIXTURE_STAGE.exists() and key_path.exists() and json.loads(key_path.read_text(encoding="utf-8")).get("key") == FIXTURE_KEY:
    AUTHORED = json.loads(key_path.read_text(encoding="utf-8"))["authored"]
    print(f"[FIXTURE resume] stage={FIXTURE_STAGE} key={FIXTURE_KEY[:12]} written_utc={datetime.fromtimestamp(FIXTURE_STAGE.stat().st_mtime, tz=UTC).isoformat()}")
else:
    FIXTURE_STAGE.unlink(missing_ok=True)
    AUTHORED = lanefixtures.author(RELEASE_STAGE, FIXTURE_STAGE, PLAN, ALBEDO)
    key_path.write_text(json.dumps({"key": FIXTURE_KEY, "authored": AUTHORED}, indent=2) + "\n", encoding="utf-8")
    print(f"[FIXTURE authored] stage={FIXTURE_STAGE} key={FIXTURE_KEY[:12]}")
check = Usd.Stage.Open(str(FIXTURE_STAGE))
fixture_prims = [p for p in Usd.PrimRange(check.GetPrimAtPath(lanefixtures.FIXTURES_ROOT)) if p.IsA(UsdGeom.Mesh)]
targets_found = [p for p in fixture_prims if p.GetAttribute("semantics:labels:class").Get()[0] == lanefixtures.TARGET_CLASS]
no_shadow = [p for p in targets_found if UsdGeom.PrimvarsAPI(p).GetPrimvar("doNotCastShadows").Get()]
if len(targets_found) != len(TARGET_TABLE) or len(no_shadow) != len(targets_found) or len(fixture_prims) != len(TARGET_TABLE) + len(PLAN["groups"]):
    raise RuntimeError(f"fixture stage holds {len(targets_found)} targets ({len(no_shadow)} without shadows) and {len(fixture_prims)} meshes against {len(TARGET_TABLE)} targets and {len(PLAN['groups'])} backdrops")
FIXTURE_COPY = RUN.dir("fixture") / FIXTURE_STAGE.name
FIXTURE_COPY.write_bytes(FIXTURE_STAGE.read_bytes())
RUN.register(FIXTURE_COPY, role="fixture")
display(pd.DataFrame([AUTHORED]).T.rename(columns={0: "value"}))
print(f"[FIXTURE] stage={FIXTURE_STAGE} sha256={run.sha256_file(FIXTURE_STAGE)[:16]} targets={len(targets_found)} no_shadow={len(no_shadow)} backdrops={len(PLAN['groups'])} meters_per_unit={AUTHORED['meters_per_unit']} up={AUTHORED['up_axis']}")

# %% [markdown]
# ### 4.3 Views
#
# One view per range on the published intrinsics and exposure. Temporal lanes also render each range after the declared settle frames at the same pose, as a second view of the same launch.

# %%
# build the base views and the settled views temporal lanes render
BASE_VIEWS = [{**view, "settle_frames": 0} for view in lanefixtures.views(PLAN, SENSOR, EXPOSURE_TIME_S)]
SETTLED_VIEWS = [{**view, "name": f"{view['name']}_settle{SETTLE_FRAMES:03d}", "settle_frames": SETTLE_FRAMES} for view in BASE_VIEWS]
GROUP_FOR_VIEW = {view["name"]: group for view, group in zip(BASE_VIEWS, PLAN["groups"], strict=True)} | {view["name"]: group for view, group in zip(SETTLED_VIEWS, PLAN["groups"], strict=True)}


def views_for(lane: lanes.Lane) -> list[dict]:
    """The views one lane renders: every range, and every range again after settling when the lane accumulates."""
    return BASE_VIEWS + SETTLED_VIEWS if lane.mode in TEMPORAL_MODES else BASE_VIEWS


display(pd.DataFrame(BASE_VIEWS)[["name", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "exposure_time_s", "settle_frames"]])
print(f"[VIEWS] base={len(BASE_VIEWS)} settled={len(SETTLED_VIEWS)} settle_frames={SETTLE_FRAMES} temporal_lanes={[lane.id for lane in LANES if lane.mode in TEMPORAL_MODES]}")

# %% [markdown]
# ## 5. Lane Captures
#
# ### 5.1 Capture Every Lane Twice
#
# Each lane renders its views in separate launches, one per repeat, at the sensor's full resolution. A repeat never reads another repeat's frames: RTX captures resume from a cache kept per repeat and Storm and nvdiffrast from an identity marker that names the repeat, so a restart resumes finished launches and a first run renders every one. A failed launch is recorded with its log and the run continues; the close-out refuses a run with any launch missing.

# %%
# capture every lane once per repeat, resuming finished launches
SAMPLER.set_phase("captures")
RTX_KNOBS = {**EXPOSURE_KNOBS, **KIT_KNOBS}
CAPTURES: dict[tuple[str, int], raster.ProbeResult] = {}
CAPTURE_STAGE = report.start("FIXTURE CAPTURES", lanes=len(LANES), repeats=REPEATS, px=f"{SENSOR.width}x{SENSOR.height}", views_base=len(BASE_VIEWS))
jobs = [(lane, repeat) for repeat in range(REPEATS) for lane in LANES]
bar = tqdm(jobs, desc="launches", unit="launch")
for lane, repeat in bar:
    out_dir = WORKSPACE / "captures" / f"repeat_{repeat}" / lane.id
    print(f"[CAPTURE start] lane={lane.id} repeat={repeat} views={len(views_for(lane))} out={out_dir}", flush=True)
    result = raster.capture_lane(lane, release=FIXTURE_STAGE, views=views_for(lane), out_dir=out_dir, work_dir=WORKSPACE / "stages", knobs=RTX_KNOBS, width=SENSOR.width, height=SENSOR.height, total_spp=TOTAL_SPP, clipping=CLIPPING, annotators=ANNOTATORS, require_semantic_classes=2, timeout_s=TIMEOUT_S, cache=cache.Cache(WORKSPACE / "cache" / f"repeat_{repeat}", enabled=RESUME), repeat=repeat, resume=RESUME)
    CAPTURES[(lane.id, repeat)] = result
    done = sum(r.ok for r in CAPTURES.values())
    bar.set_postfix_str(f"{lane.id} r{repeat} {result.status} ok={done}/{len(CAPTURES)}")
    print(f"[CAPTURE done] lane={lane.id} repeat={repeat} status={result.status} reason={result.reason or 'none'} elapsed_s={result.elapsed_s:,.1f} ok={done}/{len(CAPTURES)}", flush=True)
bar.close()
CAPTURE_OK = {key: r.ok for key, r in CAPTURES.items()}
CAPTURE_STAGE.done("MEASURED" if all(CAPTURE_OK.values()) else "FAILED", ok=sum(CAPTURE_OK.values()), failed=[f"{k[0]}:r{k[1]}" for k, v in CAPTURE_OK.items() if not v])

# %% [markdown]
# ### 5.2 Readback & Timing
#
# For every launch, the settings the lane held and each view's render time and settle frames, so the certificate is read against the lane as it actually ran.

# %%
# tabulate the readback and timing of every launch
LAUNCH_ROWS = []
LAUNCH_STAGE = report.start("LAUNCHES", launches=len(CAPTURES))
for (lane_id, repeat), result in report.track(LAUNCH_STAGE, list(CAPTURES.items())):
    if not CAPTURE_OK[(lane_id, repeat)]:
        LAUNCH_ROWS.append({"lane": lane_id, "repeat": repeat, "status": result.status, "reason": result.reason})
        continue
    for capture in result.payload.get("captures", []):
        timing = capture.get("timing", {})
        LAUNCH_ROWS.append({"lane": lane_id, "repeat": repeat, "status": result.status, "view": capture["view"], "render_s": timing.get("render_s") or timing.get("median_render_s") or timing.get("median_total_ms", 0) / 1e3, "settle_frames": timing.get("settle_frames"), **{path: (capture.get("renderer_readback") or {}).get(path) for path in lanes.OBSERVED_PATHS[:6]}})
LAUNCHES = pd.DataFrame(LAUNCH_ROWS)
LAUNCH_STAGE.done("MEASURED", rows=len(LAUNCHES))
display(LAUNCHES.head(30))
print(f"[LAUNCHES] rows={len(LAUNCHES)} failed={LAUNCHES.loc[~LAUNCHES['status'].isin(['MEASURED', 'CACHED']), 'lane'].tolist() if not LAUNCHES.empty else []}")

# %% [markdown]
# ## 6. Measurement
#
# ### 6.1 Edges, Depth & Radiance
#
# Every target in every view of every launch is measured from the lane's own buffers. Luminance is read without the eight-bit quantisation wherever the lane offers it: RTX's HdrColor, which equals its rgb frame before the clamp, Storm and nvdiffrast radiance under the exposure gain, and the eight-bit frame only where a lane writes nothing better. RTX's frame is read as linear in radiance, and every RTX view is measured a second time with the sRGB transfer inverted, because an edge measured by its integrated coverage is exact only in the space where coverage mixes linearly: the reading that leaves the targets' widths unbiased is the lane's encoding.

# %%
# measure every target in every view of every launch
SAMPLER.set_phase("measure")


def rtx_readings(frame: dict) -> tuple[dict[str, np.ndarray], str]:
    """An RTX view's frame read as linear and read as sRGB-encoded, on the device, and which buffer it came from."""
    hdr = frame.get("hdr")
    if hdr is not None and float(np.nanmax(hdr[..., :3])) > 0:
        values, source = xp.clip(xp.nan_to_num(xp.asarray(hdr[..., :3], dtype=xp.float64)), 0, None), "HdrColor"
    else:
        values, source = xp.asarray(frame["rgba"][..., :3], dtype=xp.float64) / 255.0, "rgb, eight-bit"
    decoded = xp.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    return {"linear": values, "srgb": decoded}, source


def to_luma(rgb) -> np.ndarray:
    """Rec. 709 luminance of a device array, returned to the host."""
    return xp.asnumpy(rgb @ xp.asarray(regression.LUMA_WEIGHTS, dtype=xp.float64))


MEASURE_ROWS = []
SOURCES = {}
EDGE_COLUMNS = ["measured_u_left", "measured_u_right", "measured_v_top", "measured_v_bottom"]
MEASURE_STAGE = report.start("MEASURE", launches=sum(CAPTURE_OK.values()), targets_per_view=len(PLAN["groups"][0]["targets"]))
for (lane_id, repeat), result in report.track(MEASURE_STAGE, [(k, r) for k, r in CAPTURES.items() if CAPTURE_OK[k]]):
    lane = CATALOGUE[lane_id]
    for view in views_for(lane):
        frame = raster.load_view(lane, result, view["name"], gain=GAIN)
        if lane.backend == "rtx":
            readings, SOURCES[lane_id] = rtx_readings(frame)
        else:
            readings, SOURCES[lane_id] = {"linear": xp.asarray(frame["linear"][..., :3], dtype=xp.float64) * GAIN}, "radiance times gain"
        eight_bit = SOURCES[lane_id].startswith("rgb")
        for reading, rgb in readings.items():
            rows = lanefixtures.measure(to_luma(rgb), frame["distance"], GROUP_FOR_VIEW[view["name"]], SENSOR, window_px=EDGE_WINDOW_PX, expected_linear=EXPECTED_LINEAR)
            base_row = {"lane": lane_id, "repeat": repeat, "view": view["name"], "settled": view["settle_frames"] > 0, "reading": reading}
            # the ceiling is judged on the value the lane wrote, before any transfer is inverted
            written = to_luma(readings["linear"]) if eight_bit else None
            MEASURE_ROWS.extend({**base_row, **row, "target_at_eight_bit_ceiling": bool(eight_bit and np.median(written[int(row["expected_v_top"]):int(row["expected_v_bottom"]), int(row["expected_u_left"]):int(row["expected_u_right"])]) >= 254.5 / 255.0)} for row in rows)
ALL_READINGS = pd.DataFrame(MEASURE_ROWS)
MEASURE_STAGE.done("MEASURED", rows=len(ALL_READINGS), lanes=ALL_READINGS["lane"].nunique() if not ALL_READINGS.empty else 0)
display(ALL_READINGS.groupby(["lane", "reading"])[["worst_edge_error_px", "span_u_error_px", "target_radiometric_ratio"]].median())
print(f"[MEASURE] rows={len(ALL_READINGS)} readings={ALL_READINGS.groupby('lane')['reading'].unique().map(list).to_dict() if not ALL_READINGS.empty else {}} sources={SOURCES}")

# %% [markdown]
# #### 6.1.1 Frame Encoding
#
# Each RTX lane's targets measured both ways: read as linear, and with the sRGB transfer inverted. The level test decides: the target and backdrop albedos are known, so only the right reading puts their level ratio at the albedo ratio. The width test corroborates where it can tell the readings apart, which it can only when the two readings' width biases differ by more than the lane's own launch-to-launch edge floor; a lane whose informative width test contradicts its level test is ambiguous.

# %%
# decide each RTX lane's frame encoding from its level ratios, corroborated by its target widths where they can tell
ALBEDO_RATIO = ALBEDO["target"] / ALBEDO["backdrop"]
ENCODING = ALL_READINGS[ALL_READINGS["lane"].map(lambda lane_id: CATALOGUE[lane_id].backend == "rtx")].assign(target_over_backdrop=lambda f: f["target_linear"] / f["backdrop_linear"])
ENCODING_SUMMARY = (ENCODING.assign(abs_span=ENCODING["span_u_error_px"].abs()).groupby(["lane", "reading"]).agg(span_bias_median_px=("span_u_error_px", "median"), span_bias_abs_max_px=("abs_span", "max"), worst_edge_median_px=("worst_edge_error_px", "median"), level_ratio_median=("target_over_backdrop", "median")).reset_index() if not ENCODING.empty else pd.DataFrame(columns=["lane", "reading", "span_bias_median_px", "span_bias_abs_max_px", "worst_edge_median_px", "level_ratio_median"]))
ENCODING_SUMMARY["level_ratio_over_albedo_ratio"] = ENCODING_SUMMARY["level_ratio_median"] / ALBEDO_RATIO
ENCODING_VERDICT = {}
ENCODING_STAGE = report.start("ENCODING", rows=len(ENCODING), lanes=ENCODING_SUMMARY["lane"].nunique(), albedo_ratio=round(ALBEDO_RATIO, 4))
for lane_id, rows in report.track(ENCODING_STAGE, list(ENCODING_SUMMARY.groupby("lane"))):
    by = rows.set_index("reading")
    ratio_says = (by["level_ratio_over_albedo_ratio"] - 1.0).abs().idxmin()
    # the lane's own launch-to-launch edge change bounds what a width difference between the readings can decide
    lane_rows = ALL_READINGS[(ALL_READINGS["lane"] == lane_id) & (ALL_READINGS["reading"] == ratio_says)]
    repeats = sorted(lane_rows["repeat"].unique())
    if len(repeats) > 1:
        first, second = (lane_rows[lane_rows["repeat"] == r].set_index(["view", "target"]).sort_index()[EDGE_COLUMNS] for r in repeats[:2])
        floor = float((first - second).abs().max().max())
    else:
        floor = 0.0
    width_gap = float(abs(by["span_bias_median_px"].abs().max() - by["span_bias_median_px"].abs().min()))
    width_says = by["span_bias_median_px"].abs().idxmin() if width_gap > floor else "uninformative"
    encoding = ratio_says if width_says in (ratio_says, "uninformative") else "ambiguous"
    ENCODING_VERDICT[lane_id] = {"encoding": encoding, "ratio_says": ratio_says, "width_says": width_says, "width_gap_px": width_gap, "edge_floor_px": floor}
ENCODING_SUMMARY["lane_encoding"] = ENCODING_SUMMARY["lane"].map(lambda lane_id: ENCODING_VERDICT[lane_id]["encoding"])
ENCODING_STAGE.done("MEASURED", lanes=len(ENCODING_VERDICT), linear=sum(v["encoding"] == "linear" for v in ENCODING_VERDICT.values()), srgb=sum(v["encoding"] == "srgb" for v in ENCODING_VERDICT.values()))
display(ENCODING_SUMMARY)
print(f"[ENCODING] verdicts={ENCODING_VERDICT}")
if REFERENCE_ID in ENCODING_VERDICT and ENCODING_VERDICT[REFERENCE_ID]["encoding"] != "linear":
    raise RuntimeError(f"the reference lane's frames do not read as linear ({ENCODING_VERDICT[REFERENCE_ID]}); every edge and level this stage measures assumes they do")

# %% [markdown]
# #### 6.1.2 Measurements In Each Lane's Encoding
#
# Every lane's targets as read in the encoding its own frames carry; an RTX lane whose encoding stays ambiguous is kept in its linear reading and marked, so it cannot pass.

# %%
# keep each lane's rows in the reading its encoding names
chosen = {lane_id: (verdict["encoding"] if verdict["encoding"] in ("linear", "srgb") else "linear") for lane_id, verdict in ENCODING_VERDICT.items()}
MEASURED = ALL_READINGS[ALL_READINGS.apply(lambda row: row["reading"] == chosen.get(row["lane"], "linear"), axis=1)].reset_index(drop=True)
display(MEASURED.groupby(["lane", "settled"])[["worst_edge_error_px", "distance_error_m", "target_radiometric_ratio", "backdrop_side_spread_linear"]].agg(["median", "max"]))
print(f"[MEASURE chosen] rows={len(MEASURED)} readings={chosen} missing_edges={int(MEASURED['missing_edges'].sum()) if not MEASURED.empty else 0} targets_at_eight_bit_ceiling={int(MEASURED['target_at_eight_bit_ceiling'].sum()) if not MEASURED.empty else 0}")

# %% [markdown]
# ### 6.2 Repeat Floor
#
# Each lane's two launches are compared target by target: the largest difference in any edge and in any distance between them is the lane's own measurement floor, and a bar the floor reaches cannot certify that lane.

# %%
# derive each lane's repeat floor from its two launches
FLOOR_ROWS = []
FLOOR_STAGE = report.start("REPEAT FLOOR", lanes=MEASURED["lane"].nunique() if not MEASURED.empty else 0, repeats=REPEATS)
for lane_id, group in report.track(FLOOR_STAGE, list(MEASURED.groupby("lane")) if not MEASURED.empty else []):
    if group["repeat"].nunique() < 2:
        FLOOR_ROWS.append({"lane": lane_id, "repeats": int(group["repeat"].nunique()), "edge_floor_px": float("nan"), "distance_floor_m": float("nan")})
        continue
    first, second = (group[group["repeat"] == r].set_index(["view", "target"]).sort_index() for r in sorted(group["repeat"].unique())[:2])
    FLOOR_ROWS.append({"lane": lane_id, "repeats": int(group["repeat"].nunique()), "edge_floor_px": float((first[EDGE_COLUMNS] - second[EDGE_COLUMNS]).abs().max().max()), "distance_floor_m": float((first["measured_distance_m"] - second["measured_distance_m"]).abs().max()), "identical_edges_fraction": float(((first[EDGE_COLUMNS] - second[EDGE_COLUMNS]).abs() == 0).to_numpy().mean())})
FLOOR = pd.DataFrame(FLOOR_ROWS)
FLOOR_STAGE.done("MEASURED", rows=len(FLOOR))
display(FLOOR)
print(f"[FLOOR] {FLOOR.set_index('lane')[['edge_floor_px', 'distance_floor_m']].round(6).to_dict(orient='index') if not FLOOR.empty else {}}")

# %% [markdown]
# ### 6.3 Lane Agreement
#
# Every lane against the reference on the same target, the same view and the first repeat, so a difference between lanes is read in pixels and metres at the edge that carries it rather than as a frame statistic.

# %%
# compare every lane with the reference target by target
reference = MEASURED[(MEASURED["lane"] == REFERENCE_ID) & (MEASURED["repeat"] == 0) & (~MEASURED["settled"])].set_index(["range_m", "target"])
AGREE_ROWS = []
AGREE_STAGE = report.start("AGREEMENT", lanes=MEASURED["lane"].nunique() - 1 if not MEASURED.empty else 0, reference=REFERENCE_ID)
for (lane_id, settled), group in report.track(AGREE_STAGE, [(k, g) for k, g in MEASURED[MEASURED["repeat"] == 0].groupby(["lane", "settled"]) if k[0] != REFERENCE_ID]):
    joined = group.set_index(["range_m", "target"]).join(reference, rsuffix="_ref", how="inner")
    diff = pd.concat([(joined[c] - joined[f"{c}_ref"]).abs() for c in EDGE_COLUMNS], axis=1).max(axis=1)
    AGREE_ROWS.append({"lane": lane_id, "settled": settled, "targets": int(len(joined)), "edge_vs_reference_max_px": float(diff.max()), "edge_vs_reference_median_px": float(diff.median()), "distance_vs_reference_max_m": float((joined["measured_distance_m"] - joined["measured_distance_m_ref"]).abs().max()), "radiometric_ratio_vs_reference_median": float((joined["target_linear"] / joined["target_linear_ref"]).median())})
AGREEMENT = pd.DataFrame(AGREE_ROWS)
AGREE_STAGE.done("MEASURED", rows=len(AGREEMENT))
display(AGREEMENT)
print(f"[AGREEMENT] rows={len(AGREEMENT)} worst_edge_vs_reference_px={AGREEMENT['edge_vs_reference_max_px'].max() if not AGREEMENT.empty else 'none'}")

# %% [markdown]
# ### 6.4 Errors Against The Bars
#
# Every edge error and every distance error against the plan's bars, per lane and range, with the repeat floor drawn beside the edge bar, and each lane's measured target level against the Lambert prediction under the published exposure.

# %%
# plot edge and depth errors against the bars and the radiometric ratio per lane
base = MEASURED[~MEASURED["settled"]] if not MEASURED.empty else MEASURED
print(f"[ERRORS start] rows={len(base)} lanes={base['lane'].nunique() if not base.empty else 0} bars=({PROJECTION_TOL_PX} px, max({DEPTH_TOL_M} m, {DEPTH_TOL_FRACTION} of range))")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
lane_order = [lane.id for lane in LANES if lane.id in set(base["lane"])]
for i, lane_id in enumerate(lane_order):
    rows = base[base["lane"] == lane_id]
    errors = rows[["error_u_left", "error_u_right", "error_v_top", "error_v_bottom"]].abs().max(axis=1)
    axes[0].scatter(np.full(len(errors), i) + (rows["range_m"].rank(method="dense") - 3) * 0.06, errors, s=8)
    axes[1].scatter(rows["range_m"], rows["distance_error_m"].abs(), s=8, label=lane_id)
    axes[2].scatter(np.full(len(rows), i), rows["target_radiometric_ratio"], s=8)
axes[0].axhline(PROJECTION_TOL_PX, color="tab:red", ls="--", label="plan bar")
axes[0].set_xticks(range(len(lane_order)), lane_order, rotation=45, ha="right", fontsize=8)
axes[0].set_ylabel("worst edge error per target (px)")
axes[0].set_yscale("symlog", linthresh=0.01)
axes[0].legend(fontsize=8)
range_axis = np.linspace(base["range_m"].min(), base["range_m"].max(), 50) if not base.empty else np.array([1.0])
axes[1].plot(range_axis, np.maximum(DEPTH_TOL_M, DEPTH_TOL_FRACTION * range_axis), color="tab:red", ls="--", label="plan bar")
axes[1].set_xlabel("range (m)")
axes[1].set_ylabel("|distance error| at target centre (m)")
axes[1].set_yscale("symlog", linthresh=1e-6)
axes[1].legend(fontsize=7, ncol=2)
axes[2].axhline(1.0, color="tab:red", ls="--")
axes[2].set_xticks(range(len(lane_order)), lane_order, rotation=45, ha="right", fontsize=8)
axes[2].set_ylabel("target level / Lambert prediction")
ERROR_SUMMARY = {lane_id: {f"{column}__{stat}": float(value) for (column, stat), value in row.items()} for lane_id, row in base.groupby("lane")[["worst_edge_error_px", "distance_error_m", "target_radiometric_ratio"]].agg(["median", "max"]).round(6).iterrows()} if not base.empty else {}
FIGURE_ERRORS = figures.publish(fig, RUN.dir("figures") / "fixture_errors.png", subject="edge and distance errors against the plan bars, and the radiometric ratio, per lane", sidecar={"bars": {"projection_px": PROJECTION_TOL_PX, "depth_m": DEPTH_TOL_M, "depth_fraction": DEPTH_TOL_FRACTION}, "summary": ERROR_SUMMARY})
print(f"[ERRORS figure] lanes={len(lane_order)} figure={FIGURE_ERRORS}")

# %% [markdown]
# #### 6.4.1 Error Over The Field
#
# The mean absolute edge error at each of the nine grid positions, per lane, so an error that grows toward the corners of the frame (a distortion, a projection or a reconstruction effect) is told apart from one that is uniform.

# %%
# map each lane's edge error over the nine grid positions
field_lanes = lane_order
print(f"[FIELD start] lanes={len(field_lanes)} grid=3x3 colour_ceiling_px={PROJECTION_TOL_PX}")
fig, axes = plt.subplots(1, max(1, len(field_lanes)), figsize=(3.2 * max(1, len(field_lanes)), 3.2))
FIELD = {}
for ax, lane_id in zip(np.atleast_1d(axes).flat, field_lanes, strict=False):
    rows = base[base["lane"] == lane_id]
    grid = rows.assign(err=rows[["error_u_left", "error_u_right", "error_v_top", "error_v_bottom"]].abs().mean(axis=1)).pivot_table(index="grid_y", columns="grid_x", values="err", aggfunc="mean")
    FIELD[lane_id] = grid.round(5).to_dict()
    image = ax.imshow(grid.to_numpy(), vmin=0, vmax=PROJECTION_TOL_PX, cmap="viridis")
    ax.set_title(lane_id, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(image, ax=list(np.atleast_1d(axes).flat), shrink=0.8, label="mean |edge error| (px)")
FIGURE_FIELD = figures.publish(fig, RUN.dir("figures") / "fixture_error_field.png", subject="mean absolute edge error at each grid position over the field of view, per lane", sidecar={"field": FIELD, "bar_px": PROJECTION_TOL_PX})
print(f"[FIELD figure] lanes={len(FIELD)} figure={FIGURE_FIELD}")

# %% [markdown]
# ## 7. Certificate
#
# ### 7.1 Lane Verdicts
#
# A lane passes when every edge of every target at every range is within the projection bar, every distance is within the depth bar, no edge is missing, and its repeat floor sits below both bars. A lane whose floor reaches a bar, whose targets reach its eight-bit ceiling, or whose frame encoding its own targets leave ambiguous is unmeasurable rather than passing, and a target that fails its own closed form in every lane indicts the fixture, so the run is then not a certificate.

# %%
# certify each lane against the bars and its own floor, and check the fixture itself
SAMPLER.set_phase("certificate")
floors = FLOOR.set_index("lane") if not FLOOR.empty else pd.DataFrame()
CERT_ROWS = []
CERT_STAGE = report.start("CERTIFICATE", lanes=len(lane_order))
for lane_id in report.track(CERT_STAGE, lane_order):
    rows = base[base["lane"] == lane_id]
    depth_bar = np.maximum(DEPTH_TOL_M, DEPTH_TOL_FRACTION * rows["range_m"])
    worst_edge = float(rows["worst_edge_error_px"].max())
    depth_ratio = float((rows["distance_error_m"].abs() / depth_bar).max())
    edge_floor = float(floors.loc[lane_id, "edge_floor_px"]) if lane_id in floors.index else float("nan")
    distance_floor = float(floors.loc[lane_id, "distance_floor_m"]) if lane_id in floors.index else float("nan")
    at_ceiling = int(rows["target_at_eight_bit_ceiling"].sum())
    encoding = ENCODING_VERDICT.get(lane_id, {}).get("encoding", "linear")
    # a clipped target mixes nonlinearly at its edges, and an ambiguous encoding leaves the reading itself in doubt
    measurable = np.isfinite(edge_floor) and edge_floor < PROJECTION_TOL_PX and np.isfinite(distance_floor) and distance_floor < DEPTH_TOL_M and at_ceiling == 0 and encoding in ("linear", "srgb")
    passes = worst_edge <= PROJECTION_TOL_PX and depth_ratio <= 1.0 and int(rows["missing_edges"].sum()) == 0
    CERT_ROWS.append({"lane": lane_id, "targets": int(len(rows)), "worst_edge_error_px": worst_edge, "worst_depth_error_over_bar": depth_ratio, "missing_edges": int(rows["missing_edges"].sum()), "targets_at_eight_bit_ceiling": at_ceiling, "encoding": encoding, "edge_floor_px": edge_floor, "distance_floor_m": distance_floor, "radiometric_ratio_median": float(rows["target_radiometric_ratio"].median()), "backdrop_side_spread_max": float(rows["backdrop_side_spread_linear"].max()), "verdict": ("PASS" if passes else "FAIL") if measurable else "UNMEASURABLE"})
CERTIFICATE = pd.DataFrame(CERT_ROWS)
failing_everywhere = base.groupby(["range_m", "target"]).apply(lambda g: bool((g["worst_edge_error_px"] > PROJECTION_TOL_PX).all()), include_groups=False) if not base.empty else pd.Series(dtype=bool)
FIXTURE_SOUND = not bool(failing_everywhere.any())
CERT_STAGE.done("MEASURED", lanes=len(CERTIFICATE), fixture_sound=FIXTURE_SOUND)
display(CERTIFICATE)
print(f"[CERTIFICATE] fixture_sound={FIXTURE_SOUND} targets_failing_in_every_lane={failing_everywhere[failing_everywhere].index.tolist() if not failing_everywhere.empty else []} verdicts={CERTIFICATE.set_index('lane')['verdict'].to_dict() if not CERTIFICATE.empty else {}}")

# %% [markdown]
# ### 7.2 Settling
#
# For the temporal lanes, the same targets straight after the pose and after the settle frames, so whether a lane's geometry or level is still moving when a single frame is taken from it is measured.

# %%
# compare each temporal lane's settled views with its unsettled ones
SETTLE_ROWS = []
SETTLE_STAGE = report.start("SETTLING", lanes=int(MEASURED.loc[MEASURED["settled"], "lane"].nunique()) if not MEASURED.empty else 0, settle_frames=SETTLE_FRAMES)
for lane_id, group in report.track(SETTLE_STAGE, list(MEASURED[MEASURED["repeat"] == 0].groupby("lane")) if not MEASURED.empty else []):
    if not group["settled"].any():
        continue
    straight = group[~group["settled"]].set_index(["range_m", "target"])
    settled = group[group["settled"]].set_index(["range_m", "target"])
    joined = straight.join(settled, rsuffix="_settled", how="inner")
    SETTLE_ROWS.append({"lane": lane_id, "targets": int(len(joined)), "edge_change_max_px": float(pd.concat([(joined[c] - joined[f"{c}_settled"]).abs() for c in EDGE_COLUMNS], axis=1).max().max()), "level_change_median": float((joined["target_linear_settled"] / joined["target_linear"]).median()), "worst_edge_straight_px": float(joined["worst_edge_error_px"].max()), "worst_edge_settled_px": float(joined["worst_edge_error_px_settled"].max())})
SETTLING = pd.DataFrame(SETTLE_ROWS)
SETTLE_STAGE.done("MEASURED", rows=len(SETTLING))
display(SETTLING)
print(f"[SETTLING] {SETTLING.set_index('lane').round(5).to_dict(orient='index') if not SETTLING.empty else 'no temporal lane measured'}")

# %% [markdown]
# ## 8. Report & Close-Out
#
# ### 8.1 Tables & Certificate
#
# The per-target table, the repeat floor, the lane agreement, the settling comparison and the certificate are written where the G1-18 regression suite and the findings cite them.

# %%
# write the stage's tables and the certificate
SAMPLER.set_phase("report")
TABLES = {"fixture_targets.csv": MEASURED, "repeat_floor.csv": FLOOR, "lane_agreement.csv": AGREEMENT, "settling.csv": SETTLING, "launches.csv": LAUNCHES, "certificate.csv": CERTIFICATE, "expected_targets.csv": TARGET_TABLE, "encoding_check.csv": ENCODING, "encoding_summary.csv": ENCODING_SUMMARY}
TABLE_STAGE = report.start("TABLES", tables=len(TABLES), root=RUN.dir("reports"))
for name, frame in report.track(TABLE_STAGE, list(TABLES.items())):
    path = RUN.dir("reports") / name
    frame.to_csv(path, index=False)
    RUN.register(path, role="report")
    print(f"[TABLE] {name} rows={len(frame)} sha256={run.sha256_file(path)[:16]}")
CERT_JSON = {"bars": {"projection_px": PROJECTION_TOL_PX, "depth_m": DEPTH_TOL_M, "depth_fraction": DEPTH_TOL_FRACTION}, "fixture_sound": FIXTURE_SOUND, "reference": REFERENCE_ID, "sensor": dataclasses.asdict(SENSOR), "sensor_spec": {"path": str(SENSOR_SPEC), "sha256": SPEC_SHA, "camera_source": CAMERA_SOURCE["camera_source"], "camera_source_sha256": CAMERA_SOURCE["camera_source_sha256"]}, "release": {"path": str(RELEASE_STAGE), "sha256": RELEASE_SHA}, "sun": SUN, "gain": GAIN, "albedo": ALBEDO, "luma_sources": SOURCES, "encoding": ENCODING_VERDICT, "reference_gain_ratio": float(CERTIFICATE.set_index("lane").loc[REFERENCE_ID, "radiometric_ratio_median"]) if REFERENCE_ID in set(CERTIFICATE["lane"]) else None, "lanes": CERT_ROWS}
CERT_PATH = RUN.write_json(RUN.dir("reports") / "fixture_certificate.json", CERT_JSON)
TABLE_STAGE.done("MEASURED", tables=len(TABLES) + 1, certificate=str(CERT_PATH))

# %% [markdown]
# ### 8.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across the fixture build, every launch and the measurement.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this stage", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 8.3 Close-Out
#
# The launches measured against the launches asked for, whether the fixture held, each lane's verdict, the sizing record the launcher wrote for this job, and where every table, figure and capture lives.

# %%
# close the run with the certificate, the counts and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SIZING = sorted((WORKSPACE / "reports").glob(f"sizing_{os.environ.get('SLURM_JOB_ID', '')}*.json"))
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "lanes_expected": len(LANES) * REPEATS,
    "lanes_measured": sum(CAPTURE_OK.values()),
    "controls_ok": bool(FIXTURE_SOUND and CAPTURE_OK.get((REFERENCE_ID, 0), False)),
    "fixture_sound": FIXTURE_SOUND,
    "verdicts": CERTIFICATE.set_index("lane")["verdict"].to_dict() if not CERTIFICATE.empty else {},
    "worst_edge_error_px": CERTIFICATE.set_index("lane")["worst_edge_error_px"].round(4).to_dict() if not CERTIFICATE.empty else {},
    "edge_floor_px": CERTIFICATE.set_index("lane")["edge_floor_px"].round(4).to_dict() if not CERTIFICATE.empty else {},
    "certificate": str(CERT_PATH),
    "fixture_stage": str(FIXTURE_STAGE),
    "captures_root": str(WORKSPACE / "captures"),
    "sizing_record": str(SIZING[-1]) if SIZING else "absent",
    "device_uuid": GRANTED.device_uuids[0],
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE] launches={SUMMARY['lanes_measured']}/{SUMMARY['lanes_expected']} fixture_sound={FIXTURE_SOUND} verdicts={SUMMARY['verdicts']} sizing={SUMMARY['sizing_record']}")
print(f"[CLOSE artifacts] certificate={CERT_PATH} figures={FIGURE_LAYOUT},{FIGURE_ERRORS},{FIGURE_FIELD},{FIGURE_COMPUTE} summary={SUMMARY_PATH} captures={WORKSPACE / 'captures'}")
print(f"[{EXPERIMENT} done] status={'MEASURED' if SUMMARY['lanes_measured'] == SUMMARY['lanes_expected'] and FIXTURE_SOUND else 'INCOMPLETE'} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
