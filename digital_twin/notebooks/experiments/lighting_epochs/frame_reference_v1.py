# %% [markdown]
# # Frame Reference V1
#
# Lighting epochs study, experiment `frame_reference_v1` (task card G1-22), protocol `research/studies/lighting_epochs/protocols/frame_reference_v1.md`.
#
# The G1-22 frame and time reference bundle makes a rendered telescope, a measured sensor ray and a propagated inspector describe the same physical event. This notebook states the frame graph and its conventions, runs generated transform cases through the transform functions, checks epoch fixtures against an independent Horizons query from a different centre, scores the Roman arc before the stage interpolant's first scored epoch on a finer grid, tests the constructed attitude against real JWST pointing from MAST, and writes the numerical error budget with every line traced to a measurement of this run.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Frame Graph](#3-frame-graph)
# - [4. Transform Cases](#4-transform-cases)
# - [5. Epoch Fixtures](#5-epoch-fixtures)
# - [6. Roman Arc Before The Scored Epochs](#6-roman-arc-before-the-scored-epochs)
# - [7. Constructed Attitude Against Real Pointing](#7-constructed-attitude-against-real-pointing)
# - [8. Render Origin Precision & Error Budget](#8-render-origin-precision--error-budget)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports, each with its role
import json  # sidecars and graph export
import os  # environment knobs
import platform  # environment record
import sys  # interpreter record
import time  # notebook wall clock
from pathlib import Path  # paths

import matplotlib.pyplot as plt  # figures
import numpy as np  # arithmetic
import pandas as pd  # tables
from astroquery.mast import Observations  # real JWST pointing records
from IPython.display import display  # tables in the notebook

import dtlib  # package root
from dtlib import acceptance, allocation, config, figures, flightstate, perf, report, run, telemetry  # harness and frames
from dtlib import framereference as fr  # the G1-22 frame graph and checks

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "frame_reference_v1"
STUDY = "lighting_epochs"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# This experiment is double-precision arithmetic on ephemeris tables of a few thousand rows plus Horizons and MAST queries; it opens no image, texture, mesh or tensor, so it runs on the CPU partition, and the allocation is reported so the record shows where it ran.

# %%
# read the allocation this notebook runs in
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards_granted": GRANTED.shards, "cpus": GRANTED.cpus}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, gpu_stages_this_run=0)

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
# Every tolerance, endpoint, body id and sample count is a knob resolved from the layered config and frozen; a reviewer moves any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path))
STAGE_ROOT = K("FLIGHT_STAGE_ROOT", "/data/shared/assets/digital_twin/flight_stages/versions/v5", config.as_path)
RAW_TREE_MANIFEST = K("RAW_TREE_MANIFEST", "/data/shared/raw/manifest.csv", config.as_path, note="the shared raw tree manifest; the JWST tables the stage parquet was built from are its jwst_ephemeris rows")
INSPECTOR_GRAPH_PATH = K("INSPECTOR_FRAME_GRAPH", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/frame_graph.json", config.as_path)
CALIBRATION_JSONS = {"JWST": K("CALIBRATION_JSON_JWST", "data/calibration/mission_frames_jwst.json", PKG_PATH), "Roman": K("CALIBRATION_JSON_ROMAN", "data/calibration/mission_frames_roman.json", PKG_PATH)}
AU_IN_METRES = K("AU_IN_METRES", 149597870700.0, float, units="m")
GM_SUN = K("GM_SUN_M3_S2", 1.32712440041279419e20, float, units="m^3/s^2")
GM_EARTH = K("GM_EARTH_M3_S2", 3.98600435507e14, float, units="m^3/s^2")
GM_MOON = K("GM_MOON_M3_S2", 4.902800118e12, float, units="m^3/s^2")
OBLIQUITY_DEG = K("OBLIQUITY_J2000_DEG", 23.4392794444, float, units="deg")
TARGET_RA_DEG = K("TARGET_RA_DEG", 270.0, float, units="deg")
TARGET_DEC_DEG = K("TARGET_DEC_DEG", 66.5607206, float, units="deg")
ROLL_DEG = K("ROLL_DEG", 0.0, float, units="deg")
HORIZONS_API_URL = K("HORIZONS_API_URL", "https://ssd.jpl.nasa.gov/api/horizons.api")
HORIZONS_TIMEOUT_S = K("HORIZONS_TIMEOUT_S", 120.0, float, units="s")
BODY_IDS = dict(pair.split(":") for pair in K("HORIZONS_BODY_IDS", "JWST:-170,Roman:-211", config.as_str_list))
EARTH_CENTER = K("HORIZONS_EARTH_CENTER", "500@399")
SUN_CENTER = K("HORIZONS_SUN_CENTER", "500@10")
TRANSFORM_CASES = K("TRANSFORM_CASES", 120, int, test=K("TRANSFORM_CASES_TEST", 40, int))
POSITION_SCALES_M = tuple(K("TRANSFORM_POSITION_SCALES_M", "0.001,1.0,100.0,1000.0", config.as_float_list, units="m"))
POSITION_TOL_M = K("TRANSFORM_POSITION_TOL_M", 1.0e-6, float, units="m")
ROTATION_TOL_RAD = K("TRANSFORM_ROTATION_TOL_RAD", 1.0e-6, float, units="rad")
ULP_FACTOR = K("ROUND_TRIP_ULP_FACTOR", 8.0, float)
ASSET_FRAME_TOL = K("ASSET_FRAME_TOL", 1.0e-12, float)
HELD_OUT = K("EPOCH_HELD_OUT", 20, int, test=K("EPOCH_HELD_OUT_TEST", 3, int))
SUN_TOL_DEG = K("EPOCH_SUN_TOL_DEG", 0.01, float, units="deg")
SPAN_MARGIN_DAYS = K("OUT_OF_SPAN_MARGIN_DAYS", 1.0, float, units="days")
ROMAN_SPLIT_TDB = K("ROMAN_ARC_SPLIT_TDB", "2026-09-05 00:00:00")
LADDER_START_MIN = K("ROMAN_LADDER_START_MINUTES", 360, int, units="min")
LADDER_POINTS = K("ROMAN_LADDER_POINTS", 4, int, test=K("ROMAN_LADDER_POINTS_TEST", 2, int))
INTERPOLANT_TOL_M = K("INTERPOLANT_TOLERANCE_M", 100.0, float, units="m")
MAST_DAYS = K("MAST_SAMPLE_DAYS", 24, int, test=K("MAST_SAMPLE_DAYS_TEST", 3, int))
MAST_MIN_RECORDS = K("MAST_MIN_RECORDS", 50, int, test=K("MAST_MIN_RECORDS_TEST", 5, int))
JWST_OPS_FROM = K("JWST_OPERATIONS_FROM_TDB", "2022-07-12 00:00:00")
FLOAT32_TOL_M = K("FLOAT32_LOCAL_TOL_M", 1.0e-3, float, units="m")
FLOAT32_OFFSET_MAX_M = K("FLOAT32_OFFSET_MAX_M", 100.0, float, units="m")
FLOAT32_SAMPLES = K("FLOAT32_SAMPLES", 2000, int)
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
MU_RATIO = (GM_EARTH + GM_MOON) / GM_SUN
MINUTE_DAYS = 1.0 / 1440.0
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], mu_ratio=f"{MU_RATIO:.6e}")

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("interface", "raw", "tables"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
RAW_DIR = RUN.dir("raw")
RAW_MANIFEST = RAW_DIR / "manifest.csv"
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, raw=RAW_DIR)

# %% [markdown]
# ## 3. Frame Graph
#
# ### 3.1 Inputs By Path And Hash
#
# The flight stages, the calibrated mission frames and the inspector frame graph are read by path, and the Roman and Moon tables the stage manifest names are verified against their recorded sha256 before they are trusted.

# %%
# load the published states, verify the Roman tables against the stage manifest, and read the calibrations
TEL.set_phase("inputs")
stage = report.start("INPUTS", stage_root=STAGE_ROOT, inspector_graph=INSPECTOR_GRAPH_PATH)
STAGE_MANIFEST = pd.read_csv(STAGE_ROOT / "manifest.csv")


def manifest_csv(dataset: str) -> Path:
    """Return the manifest-named CSV of a dataset after checking its sha256."""
    row = STAGE_MANIFEST[(STAGE_MANIFEST["dataset"] == dataset) & STAGE_MANIFEST["path"].str.endswith(".csv")].iloc[0]
    path = Path(row["path"])
    if run.sha256_file(path) != row["sha256"]:
        raise ValueError(f"{path} differs from the stage manifest's sha256 {row['sha256'][:16]}")
    return path


STATES = {"JWST": pd.read_parquet(STAGE_ROOT / "ephemeris_states.parquet"), "Roman": flightstate.merge_states(flightstate.load_horizons_csv(manifest_csv("roman_vectors_sun")), flightstate.load_horizons_csv(manifest_csv("roman_vectors_earth")), AU_IN_METRES)}
for craft, states in STATES.items():
    for axis in ("x", "y", "z"):
        states[f"earth_sun_{axis}_m"] = states[f"sc_sun_{axis}_m"] - states[f"sc_earth_{axis}_m"]
        states[f"earth_sun_v{axis}_m_s"] = states[f"sc_sun_v{axis}_m_s"] - states[f"sc_earth_v{axis}_m_s"]
    stage.step(craft=craft, rows=len(states), first=str(states["datetime_tdb"].iloc[0]), last=str(states["datetime_tdb"].iloc[-1]))
CALIBRATIONS = {craft: json.loads(Path(path).read_text(encoding="utf-8")) for craft, path in CALIBRATION_JSONS.items()}
RAW_TREE = pd.read_csv(RAW_TREE_MANIFEST)
TABLE_RETRIEVED = {"JWST": pd.Timestamp(RAW_TREE[RAW_TREE["dataset"] == "jwst_ephemeris"]["retrieved_at_utc"].min()).tz_localize(None), "Roman": pd.Timestamp(STAGE_MANIFEST[STAGE_MANIFEST["dataset"] == "roman_vectors_sun"]["retrieved_at_utc"].iloc[0]).tz_localize(None)}
stage.step(table_retrieved={craft: str(value) for craft, value in TABLE_RETRIEVED.items()})
INSPECTOR_GRAPH = fr.load_inspector_graph(INSPECTOR_GRAPH_PATH)
INPUT_DIGESTS = {"ephemeris_states.parquet": run.sha256_file(STAGE_ROOT / "ephemeris_states.parquet"), "inspector_frame_graph": run.sha256_file(INSPECTOR_GRAPH_PATH), **{f"calibration_{craft.lower()}": run.sha256_file(path) for craft, path in CALIBRATION_JSONS.items()}}
display(pd.DataFrame([{"input": name, "sha256": digest[:16]} for name, digest in INPUT_DIGESTS.items()]))
stage.done("MEASURED", crafts=len(STATES), inspector_nodes=len(INSPECTOR_GRAPH.get("nodes", [])), calibrations=len(CALIBRATIONS))

# %% [markdown]
# ### 3.2 The Graph
#
# Every frame names its parent, its origin and axes, whether its transform is fixed or time-varying, and where the transform comes from. The conventions are stated once: scalar-first unit quaternions of active rotations, `R_XY` maps components in frame Y into frame X, metres and TDB.

# %%
# build the frame graph and write it as the bundle's machine-readable graph
FRAMES = fr.mission_frames(OBLIQUITY_DEG, tuple(STATES), INSPECTOR_GRAPH)
FRAME_TABLE = pd.DataFrame([frame.__dict__ for frame in FRAMES])
display(FRAME_TABLE[["name", "parent", "kind", "origin", "axes"]])
GRAPH_DOC = {"schema": "dt-frame-graph-v1", "task_card": "G1-22", "conventions": {"quaternion": "scalar-first (w, x, y, z) unit quaternion of an active rotation", "rotation_matrix": "R_XY maps components in frame Y into frame X", "units": "metres, seconds", "time_scale": "TDB", "inertial": "J2000 mean ecliptic and equinox, sun-centred, as the Horizons tables"}, "frames": FRAME_TABLE.to_dict(orient="records")}
GRAPH_PATH = RUN.write_json(RUN.dir("interface") / "frame_graph.json", GRAPH_DOC, role="interface")
print(f"[GRAPH] frames={len(FRAMES)} roots={int(FRAME_TABLE['parent'].isna().sum())} time_varying={int(FRAME_TABLE['kind'].str.startswith('time').sum())} path={GRAPH_PATH}")

# %% [markdown]
# ### 3.3 The Graph, Drawn
#
# The graph laid out by depth, so a reader follows any frame to the inertial root in one glance.

# %%
# draw the frame graph as a tree laid out by depth
print(f"[FIGURE graph start] frames={len(FRAMES)}")
PLACE, EDGES = fr.graph_layout(FRAMES)
depth_max = max(x for x, _ in PLACE.values())
rows_max = max(-y for _, y in PLACE.values()) + 1
fig, ax = plt.subplots(figsize=(15, 0.36 * rows_max + 2))
for parent, child in EDGES:
    ax.plot([PLACE[parent][0], PLACE[child][0]], [PLACE[parent][1], PLACE[child][1]], color="#3a3a3a", lw=0.8)
for name, (x, y) in PLACE.items():
    ax.text(x, y, name, fontsize=7, ha="left", va="center", color=figures.ACCENT if name.startswith(("ECLIP", "EQ", "SE_")) else "#e8e8e8")
ax.set_xlim(-0.2, depth_max + 1.4)
ax.set_ylim(-rows_max, 1)
ax.axis("off")
ax.set_title("G1-22 frame graph by depth from the inertial root; inspector nodes hang from whichever target body the encounter flies (drawn under the first)")
FIGURE_GRAPH = figures.publish(fig, RUN.dir("figures") / "frame_graph.png", subject="the G1-22 frame graph laid out by depth", sidecar={"frames": FRAME_TABLE.to_dict(orient="records"), "edges": EDGES}, dpi=FIGURE_DPI)
print(f"[FIGURE graph] path={FIGURE_GRAPH} depth_max={depth_max} edges={len(EDGES)}")

# %% [markdown]
# ## 4. Transform Cases
#
# ### 4.1 Generated Cases Through The Transform Functions
#
# Each case is a rotation and an offset: every axis at the sign and edge angles (including within a nanoradian of a half turn), seeded random rotations, and each random rotation's negation. Each case runs quaternion to matrix and back, the matrix against the quaternion sandwich product, the active rotation and its inverse, and the offset round trip about a local origin and about an absolute heliocentric origin.

# %%
# run every generated transform case about the JWST position at the table's interior epoch
TEL.set_phase("transforms")
INTERIOR = len(STATES["JWST"]) // 2
ORIGIN_M = flightstate.positions(STATES["JWST"], "sc_sun")[INTERIOR]
CASES = fr.transform_cases(TRANSFORM_CASES, run.PROJECT_SEED, POSITION_SCALES_M)
stage = report.start("TRANSFORM CASES", cases=len(CASES), origin_norm_m=f"{np.linalg.norm(ORIGIN_M):.6e}", scales=",".join(f"{s:g}" for s in POSITION_SCALES_M))
CASE_ROWS = [fr.run_transform_case(case, ORIGIN_M) for case in report.track(stage, CASES, total=len(CASES), every=max(1, len(CASES) // 6))]
CASE_TABLE = pd.DataFrame(CASE_ROWS)
CASE_CSV = RUN.write_text(RUN.dir("interface") / "transform_cases.csv", CASE_TABLE.to_csv(index=False), role="interface")
ULP_ORIGIN = float(np.spacing(np.linalg.norm(ORIGIN_M)))
display(CASE_TABLE.groupby("family")[["quat_round_trip_rad", "matrix_vs_sandwich_m", "local_round_trip_m", "heliocentric_round_trip_m", "orthonormality"]].max())
stage.done("MEASURED", cases=len(CASE_TABLE), local_max_m=f"{CASE_TABLE['local_round_trip_m'].max():.3e}", quat_max_rad=f"{CASE_TABLE['quat_round_trip_rad'].max():.3e}", heliocentric_max_m=f"{CASE_TABLE['heliocentric_round_trip_m'].max():.3e}", ulp_origin_m=f"{ULP_ORIGIN:.3e}")

# %% [markdown]
# ### 4.2 Residuals By Family
#
# The local path is what the transform functions carry; the heliocentric path shows why they carry it, since a double at the Sun-JWST distance cannot resolve a micrometre.

# %%
# plot each residual per case on a log scale with its bar
print(f"[FIGURE cases start] cases={len(CASE_TABLE)} position_tol_m={POSITION_TOL_M} rotation_tol_rad={ROTATION_TOL_RAD}")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
floor = 1e-18
for ax, (column, bar, label) in zip(axes, (("local_round_trip_m", POSITION_TOL_M, "local offset round trip, m"), ("heliocentric_round_trip_m", ULP_FACTOR * ULP_ORIGIN, "heliocentric round trip, m"), ("quat_round_trip_rad", ROTATION_TOL_RAD, "quaternion round trip, rad")), strict=True):
    for family, group in CASE_TABLE.groupby("family"):
        ax.scatter(group.index, np.maximum(group[column], floor), s=10, label=family)
    ax.axhline(bar, color="#ff6b6b", lw=1)
    ax.set_yscale("log")
    ax.set_title(label, fontsize=9)
    ax.set_xlabel("case")
axes[0].legend(fontsize=7)
fig.tight_layout()
FIGURE_CASES = figures.publish(fig, RUN.dir("figures") / "transform_cases.png", subject="round-trip residual of every transform case by family, with its bar", sidecar={"cases": len(CASE_TABLE), "position_tol_m": POSITION_TOL_M, "rotation_tol_rad": ROTATION_TOL_RAD, "heliocentric_bar_m": ULP_FACTOR * ULP_ORIGIN, "maxima": CASE_TABLE.drop(columns=["family", "label"]).max().to_dict()}, dpi=FIGURE_DPI)
print(f"[FIGURE cases] path={FIGURE_CASES} zero_residual_cases_drawn_at={floor:g}")

# %% [markdown]
# ### 4.3 Rotating Sun-Earth And L2 Frames
#
# Every JWST row is carried into the rotating Sun-Earth frame about the small-mass L2 point and back; the axes must stay orthonormal and the round trip must stay at the double-precision floor of the heliocentric magnitude it passes through.

# %%
# round-trip every JWST row through the rotating L2 frame
stage = report.start("ROTATING FRAME", rows=len(STATES["JWST"]), mu_ratio=f"{MU_RATIO:.6e}")
ROTATING = fr.rotating_round_trip(flightstate.positions(STATES["JWST"], "earth_sun"), flightstate.velocities(STATES["JWST"], "earth_sun"), flightstate.positions(STATES["JWST"], "sc_sun"), MU_RATIO)
ROTATING["ulp_bar_m"] = ULP_FACTOR * float(np.spacing(np.linalg.norm(flightstate.positions(STATES["JWST"], "sc_sun"), axis=1).max()))
display(pd.DataFrame([ROTATING]).T.rename(columns={0: "value"}))
stage.done("MEASURED", **{key: (f"{value:.3e}" if isinstance(value, float) else value) for key, value in ROTATING.items()})

# %% [markdown]
# ### 4.4 Calibrated Asset Frames
#
# Each target's asset-to-body rotation from `mission_frames_v1` must be a proper rotation, its stored quaternion must reproduce it, and its boresight row must be the boresight the calibration records.

# %%
# check each calibrated asset frame for properness and self-consistency
stage = report.start("ASSET FRAMES", crafts=len(CALIBRATIONS), tolerance=ASSET_FRAME_TOL)
ASSET_ROWS = []
for craft, cal in CALIBRATIONS.items():
    r_ba = np.asarray(cal["r_ba_rows"], dtype=np.float64)
    from_quat = flightstate.matrix_from_quat_wxyz(np.asarray(cal["alignment_quat_wxyz"]))
    ASSET_ROWS.append({"craft": craft, "scene_package": Path(cal["scene_package"]).name, "orthonormality": float(np.abs(r_ba @ r_ba.T - np.eye(3)).max()), "determinant_error": float(abs(np.linalg.det(r_ba) - 1.0)), "quat_vs_matrix": float(np.abs(from_quat - r_ba).max()), "boresight_row_error": float(np.abs(r_ba[2] - np.asarray(cal["boresight_asset"])).max()), "attempt": cal["produced_by"]["attempt"]})
    stage.step(craft=craft, orthonormality=f"{ASSET_ROWS[-1]['orthonormality']:.2e}", quat_vs_matrix=f"{ASSET_ROWS[-1]['quat_vs_matrix']:.2e}")
ASSET_TABLE = pd.DataFrame(ASSET_ROWS)
display(ASSET_TABLE)
ASSET_WORST = float(ASSET_TABLE[["orthonormality", "determinant_error", "quat_vs_matrix", "boresight_row_error"]].to_numpy().max())
stage.done("MEASURED", crafts=len(ASSET_TABLE), worst=f"{ASSET_WORST:.2e}")

# %% [markdown]
# ## 5. Epoch Fixtures
#
# ### 5.1 Epochs
#
# Each craft gets its table's first, middle and last knot, where the interpolant equals the table, and held-out epochs on whole minutes strictly between knots, where the interpolant is least constrained.

# %%
# choose the knot and held-out epochs of each craft
TEL.set_phase("epochs")
EPOCHS = []
epoch_stage = report.start("EPOCHS", crafts=len(STATES), held_out=HELD_OUT)
for offset, (craft, states) in enumerate(STATES.items()):
    grid = states["jd_tdb"].to_numpy()
    for label, index in (("first_knot", 0), ("middle_knot", len(grid) // 2), ("last_knot", len(grid) - 1)):
        EPOCHS.append({"craft": craft, "kind": label, "jd_tdb": float(grid[index])})
    EPOCHS.extend({"craft": craft, "kind": "held_out", "jd_tdb": float(jd)} for jd in fr.held_out_epochs(grid, HELD_OUT, run.PROJECT_SEED + offset, MINUTE_DAYS))
    epoch_stage.step(craft=craft, epochs=sum(e["craft"] == craft for e in EPOCHS))
epoch_stage.done("MEASURED", epochs=len(EPOCHS))
EPOCH_TABLE = pd.DataFrame(EPOCHS)
EPOCH_TABLE["epoch_tdb"] = (pd.to_datetime(EPOCH_TABLE["jd_tdb"] - 2440587.5, unit="D")).dt.round("min")
display(EPOCH_TABLE.groupby(["craft", "kind"]).size().rename("epochs").to_frame())
print(f"[EPOCHS] total={len(EPOCH_TABLE)} per_craft={EPOCH_TABLE.groupby('craft').size().to_dict()} held_out_per_craft={HELD_OUT}")

# %% [markdown]
# ### 5.2 Independent Query From The Geocentre
#
# At each epoch the spacecraft and the Sun are queried from the geocentre, a centre the published tables do not use; their difference is the independent Sun direction and heliocentric position. Every table is cached under the run's raw manifest with its URL, retrieval time and sha256. An epoch later than its table's retrieval was a prediction then, and is marked so its position difference reads as drift of the solution rather than as frame error.

# %%
# query the spacecraft and the Sun from the geocentre at every epoch
stage = report.start("GEOCENTRE QUERIES", epochs=len(EPOCH_TABLE), api=HORIZONS_API_URL, center=EARTH_CENTER)
FIXTURE_ROWS = []
for row in report.track(stage, EPOCH_TABLE.itertuples(index=False), total=len(EPOCH_TABLE), every=max(1, len(EPOCH_TABLE) // 8)):
    start = row.epoch_tdb.strftime("%Y-%m-%d %H:%M")
    stop = (row.epoch_tdb + pd.Timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M")
    tag = f"{row.craft.lower()}_{row.epoch_tdb.strftime('%Y%m%dT%H%M')}"
    common = {"api_url": HORIZONS_API_URL, "center": EARTH_CENTER, "start_tdb": start, "stop_tdb": stop, "step": "1 m", "raw_dir": RAW_DIR, "manifest_csv": RAW_MANIFEST, "timeout_s": HORIZONS_TIMEOUT_S}
    sc = fr.single_states(flightstate.fetch_horizons_vectors(command=BODY_IDS[row.craft], dataset=f"geo_sc_{tag}", out_csv=RAW_DIR / f"geo_sc_{tag}.csv", **common), AU_IN_METRES, "p").iloc[0]
    sun = fr.single_states(flightstate.fetch_horizons_vectors(command="10", dataset=f"geo_sun_{tag}", out_csv=RAW_DIR / f"geo_sun_{tag}.csv", **common), AU_IN_METRES, "p").iloc[0]
    independent = np.array([sc[f"p_{a}_m"] - sun[f"p_{a}_m"] for a in "xyz"])
    hermite = fr.interpolant(STATES[row.craft], "sc_sun")
    interpolated = hermite((float(sc["jd_tdb"]) - hermite.jd0) * fr.SECONDS_PER_DAY)
    FIXTURE_ROWS.append({"craft": row.craft, "kind": row.kind, "epoch_tdb": str(row.epoch_tdb), "jd_tdb": float(sc["jd_tdb"]), **{f"sc_sun_{a}_m": float(v) for a, v in zip("xyz", interpolated, strict=True)},
                         **{f"independent_sc_sun_{a}_m": float(v) for a, v in zip("xyz", independent, strict=True)}, "position_delta_m": float(np.linalg.norm(interpolated - independent)),
                         "sun_direction_delta_deg": float(np.degrees(fr.angle_rad(-interpolated, -independent)))})
FIXTURES = pd.DataFrame(FIXTURE_ROWS)
# an epoch later than its table's retrieval was a prediction then; today's solution may since have been revised
FIXTURES["table_state"] = np.where(pd.to_datetime(FIXTURES["epoch_tdb"]) <= FIXTURES["craft"].map(TABLE_RETRIEVED), "reconstructed_at_retrieval", "predicted_at_retrieval")
FIXTURE_CSV = RUN.write_text(RUN.dir("interface") / "epoch_fixtures.csv", FIXTURES.to_csv(index=False), role="interface")
display(FIXTURES.groupby(["craft", "table_state", "kind"])[["position_delta_m", "sun_direction_delta_deg"]].max())
stage.done("MEASURED", fixtures=len(FIXTURES), max_sun_deg=f"{FIXTURES['sun_direction_delta_deg'].max():.3e}", max_position_m=f"{FIXTURES['position_delta_m'].max():.3f}", csv=FIXTURE_CSV.name)

# %% [markdown]
# ### 5.3 Out-Of-Span Requests
#
# The interpolant must refuse an epoch before its first knot and after its last, rather than extrapolate.

# %%
# ask each craft's interpolant for epochs outside its coverage
stage = report.start("OUT OF SPAN", crafts=len(STATES), margin_days=SPAN_MARGIN_DAYS)
SPAN_ROWS = []
for craft, states in STATES.items():
    for side, outcome in fr.out_of_span_refused(fr.interpolant(states, "sc_sun"), SPAN_MARGIN_DAYS).items():
        SPAN_ROWS.append({"craft": craft, "side": side, **outcome})
        stage.step(craft=craft, side=side, refused=outcome["refused"])
SPAN_TABLE = pd.DataFrame(SPAN_ROWS)
display(SPAN_TABLE)
stage.done("MEASURED", requests=len(SPAN_TABLE), refused=int(SPAN_TABLE["refused"].sum()))

# %% [markdown]
# ### 5.4 Fixture Residuals, Seen
#
# The independent Sun direction and position against the interpolated ones at every epoch, knots and held-out apart.

# %%
# plot the fixture residuals per craft and epoch kind
print(f"[FIGURE fixtures start] fixtures={len(FIXTURES)} sun_tol_deg={SUN_TOL_DEG}")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for (craft, kind), group in FIXTURES.groupby(["craft", "kind"]):
    marker = "o" if kind == "held_out" else "s"
    axes[0].scatter(pd.to_datetime(group["epoch_tdb"]), np.maximum(group["sun_direction_delta_deg"], 1e-12), marker=marker, s=18, label=f"{craft} {kind}")
    axes[1].scatter(pd.to_datetime(group["epoch_tdb"]), np.maximum(group["position_delta_m"], 1e-6), marker=marker, s=18, label=f"{craft} {kind}")
axes[0].axhline(SUN_TOL_DEG, color="#ff6b6b", lw=1)
axes[0].set_yscale("log")
axes[0].set_title("Sun direction, interpolated against independent, deg", fontsize=9)
axes[1].set_yscale("log")
axes[1].set_title("heliocentric position, interpolated against independent, m", fontsize=9)
axes[0].legend(fontsize=7)
fig.autofmt_xdate()
FIGURE_FIXTURES = figures.publish(fig, RUN.dir("figures") / "epoch_fixtures.png", subject="Sun direction and position of every epoch fixture against the independent geocentre query", sidecar={"fixtures": len(FIXTURES), "sun_tol_deg": SUN_TOL_DEG, "max_sun_deg": float(FIXTURES["sun_direction_delta_deg"].max()), "max_position_m": float(FIXTURES["position_delta_m"].max())}, dpi=FIGURE_DPI)
print(f"[FIGURE fixtures] path={FIGURE_FIXTURES}")

# %% [markdown]
# ## 6. Roman Arc Before The Scored Epochs
#
# ### 6.1 A Halving Ladder From The Stage Grid
#
# The stage's 6 h grid cannot hold the replay tolerance through the first days of Roman's near-Earth transfer, so `flight_physics_validation` scores Roman only from its split epoch. Here the whole Roman arc is fetched on a halving ladder of steps; each step's samples midway between the previous step's knots are exactly where the previous step's interpolant is least constrained, so each rung scores the rung above it.

# %%
# fetch the whole Roman arc sun-centred at every step of the halving ladder
TEL.set_phase("roman_arc")
LADDER = fr.step_ladder(LADDER_START_MIN, LADDER_POINTS)
ROMAN_FIRST = pd.Timestamp(STATES["Roman"]["datetime_tdb"].iloc[0])
ROMAN_LAST = pd.Timestamp(STATES["Roman"]["datetime_tdb"].iloc[-1])
stage = report.start("ROMAN LADDER", steps_min=",".join(map(str, LADDER)), first=str(ROMAN_FIRST), last=str(ROMAN_LAST), split=ROMAN_SPLIT_TDB)
LADDER_TABLES = {}
for minutes in report.track(stage, LADDER, total=len(LADDER)):
    frame = flightstate.fetch_horizons_vectors(api_url=HORIZONS_API_URL, command=BODY_IDS["Roman"], center=SUN_CENTER, start_tdb=ROMAN_FIRST.strftime("%Y-%m-%d %H:%M"), stop_tdb=ROMAN_LAST.strftime("%Y-%m-%d %H:%M"), step=f"{minutes} m",
                                               dataset=f"roman_sun_{minutes}m", out_csv=RAW_DIR / f"roman_sun_{minutes}m.csv", raw_dir=RAW_DIR, manifest_csv=RAW_MANIFEST, timeout_s=HORIZONS_TIMEOUT_S)
    LADDER_TABLES[minutes] = fr.single_states(frame, AU_IN_METRES, "sc_sun")
    stage.step(step_min=minutes, rows=len(frame))
STAGE_GRID_DELTA_M = float(np.abs(flightstate.positions(LADDER_TABLES[LADDER[0]], "sc_sun") - flightstate.positions(STATES["Roman"], "sc_sun")).max()) if len(LADDER_TABLES[LADDER[0]]) == len(STATES["Roman"]) else float("nan")
stage.done("MEASURED", rungs=len(LADDER_TABLES), rows=",".join(str(len(t)) for t in LADDER_TABLES.values()), stage_grid_refetch_delta_m=f"{STAGE_GRID_DELTA_M:.3f}")

# %% [markdown]
# ### 6.2 Impulsive Events No Step Bridges
#
# Where the Horizons solution changes velocity or position impulsively (a maneuver, or a joint between orbit solutions), a smooth interpolant fails at every step and its error does not shrink as the step halves. Such intervals are found on the finest pair of rungs as mids still above the replay tolerance, widened by that pair's grid step, and listed with the error each rung makes there; `flight_physics_validation` treats maneuver-adjacent intervals the same way, reported and not scored.

# %%
# measure every rung's mid errors, then window the impulsive events on the finest rung pair
stage = report.start("ROMAN EVENTS", rungs=len(LADDER) - 1, tolerance_m=INTERPOLANT_TOL_M)
SPLIT_JD = float(pd.Timestamp(ROMAN_SPLIT_TDB).to_julian_date())
PAIRS = list(zip(LADDER[:-1], LADDER[1:], strict=True))
MIDS = {coarse_min: fr.mid_errors(LADDER_TABLES[coarse_min], LADDER_TABLES[fine_min], "sc_sun") for coarse_min, fine_min in report.track(stage, PAIRS, total=len(PAIRS))}
FINEST = PAIRS[-1][0]
WINDOWS = fr.event_windows(*MIDS[FINEST], FINEST * MINUTE_DAYS, INTERPOLANT_TOL_M)
EVENT_ROWS = []
for lo, hi, peak in WINDOWS:
    at = {f"max_error_m_at_{step}min": float(err[(jd >= lo) & (jd <= hi)].max()) if ((jd >= lo) & (jd <= hi)).any() else float("nan") for step, (jd, err) in MIDS.items()}
    EVENT_ROWS.append({"window_start_tdb": str(pd.to_datetime(lo - 2440587.5, unit="D").round("s")), "window_end_tdb": str(pd.to_datetime(hi - 2440587.5, unit="D").round("s")), "before_split": bool(lo < SPLIT_JD), "peak_error_m_finest": float(peak), **at})
EVENTS = pd.DataFrame(EVENT_ROWS)
EVENT_CSV = RUN.write_text(RUN.dir("interface") / "roman_impulsive_events.csv", EVENTS.to_csv(index=False), role="interface")
# a Roman fixture inside an event window compares an interpolation across the event, so it is flagged beside the others
FIXTURES["in_roman_event_window"] = (FIXTURES["craft"] == "Roman") & ~fr.clear_of(FIXTURES["jd_tdb"].to_numpy(), 0.0, WINDOWS)
FIXTURE_CSV = RUN.write_text(RUN.dir("interface") / "epoch_fixtures.csv", FIXTURES.to_csv(index=False), role="interface")
display(EVENTS)
stage.done("MEASURED", events=len(EVENTS), before_split=int(EVENTS["before_split"].sum()) if len(EVENTS) else 0, finest_step_min=FINEST, csv=EVENT_CSV.name)

# %% [markdown]
# ### 6.3 Interpolant Error By Rung, Clear Of The Events
#
# Each rung's interpolant is scored at the next rung's mid-grid samples, before and after the split epoch, with every mid whose bracketing interval touches an event window left out and counted; the all-mids maxima stay beside them.

# %%
# score each rung clear of the event windows, before and after the split epoch
stage = report.start("ROMAN RUNGS", rungs=len(PAIRS), windows=len(WINDOWS), tolerance_m=INTERPOLANT_TOL_M)
RUNG_ROWS = []
for coarse_min, fine_min in report.track(stage, PAIRS, total=len(PAIRS)):
    jd, errors = MIDS[coarse_min]
    clear = fr.clear_of(jd, coarse_min * MINUTE_DAYS, WINDOWS)
    early, late = clear & (jd < SPLIT_JD), clear & (jd >= SPLIT_JD)
    RUNG_ROWS.append({"grid_step_min": coarse_min, "scored_at_step_min": fine_min, "mids": len(errors), "excluded_mids": int((~clear).sum()), "early_mids": int(early.sum()), "early_max_m": float(errors[early].max()) if early.any() else float("nan"),
                      "late_max_m": float(errors[late].max()) if late.any() else float("nan"), "early_all_mids_max_m": float(errors[jd < SPLIT_JD].max()), "whole_all_mids_max_m": float(errors.max()), "early_holds": bool(early.any() and errors[early].max() <= INTERPOLANT_TOL_M)})
RUNGS = pd.DataFrame(RUNG_ROWS)
RUNG_CSV = RUN.write_text(RUN.dir("interface") / "roman_arc_ladder.csv", RUNGS.to_csv(index=False), role="interface")
HOLDING = RUNGS[RUNGS["early_holds"]]
ADOPTED_STEP_MIN = int(HOLDING["grid_step_min"].max()) if len(HOLDING) else None
display(RUNGS)
stage.done("MEASURED", rungs=len(RUNGS), adopted_step_min=ADOPTED_STEP_MIN or "none", stage_grid_early_max_m=f"{RUNGS['early_max_m'].iloc[0]:.3f}", stage_grid_early_all_mids_m=f"{RUNGS['early_all_mids_max_m'].iloc[0]:.3f}")

# %% [markdown]
# ### 6.4 Convergence, Seen
#
# The largest mid-grid error against grid step, clear of the events and over all mids, before and after the split epoch, with the replay tolerance; an event shows as a line that does not fall.

# %%
# plot the ladder's convergence clear of the events and over all mids
print(f"[FIGURE ladder start] rungs={len(RUNGS)} events={len(EVENTS)} tolerance_m={INTERPOLANT_TOL_M}")
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(RUNGS["grid_step_min"], RUNGS["early_max_m"], marker="o", label=f"before {ROMAN_SPLIT_TDB[:10]}, clear of events")
ax.plot(RUNGS["grid_step_min"], RUNGS["late_max_m"], marker="s", label=f"from {ROMAN_SPLIT_TDB[:10]}, clear of events")
ax.plot(RUNGS["grid_step_min"], RUNGS["early_all_mids_max_m"], marker="o", ls="--", label=f"before {ROMAN_SPLIT_TDB[:10]}, all mids")
ax.plot(RUNGS["grid_step_min"], RUNGS["whole_all_mids_max_m"], marker="s", ls="--", label="whole arc, all mids")
ax.axhline(INTERPOLANT_TOL_M, color="#ff6b6b", lw=1, label="replay tolerance")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.invert_xaxis()
ax.set_xlabel("grid step, minutes")
ax.set_ylabel("largest mid-grid error, m")
ax.legend(fontsize=7)
FIGURE_LADDER = figures.publish(fig, RUN.dir("figures") / "roman_arc_ladder.png", subject="largest Roman mid-grid interpolant error against grid step, clear of the impulsive events and over all mids, before and after the split epoch", sidecar={"rungs": RUNGS.to_dict(orient="records"), "events": EVENTS.to_dict(orient="records"), "tolerance_m": INTERPOLANT_TOL_M, "adopted_step_min": ADOPTED_STEP_MIN}, dpi=FIGURE_DPI)
print(f"[FIGURE ladder] path={FIGURE_LADDER} adopted_step_min={ADOPTED_STEP_MIN}")

# %% [markdown]
# ## 7. Constructed Attitude Against Real Pointing
#
# ### 7.1 Real JWST Pointing From MAST
#
# The flight stages carry a constructed attitude: a fixed target at the ecliptic pole with the sunshield toward the Sun. MAST records where JWST actually pointed for each science observation (target coordinates and exposure start, no roll angle), so on seeded days of science operations the real pointings are read, and each is scored against the constructed field of regard.

# %%
# read the real science pointings on seeded days of JWST operations
TEL.set_phase("pointing")
ops = STATES["JWST"][STATES["JWST"]["datetime_tdb"] >= pd.Timestamp(JWST_OPS_FROM)]
rng = np.random.default_rng(run.PROJECT_SEED)
DAYS = np.sort(rng.choice(ops["jd_tdb"].to_numpy()[:-4], size=MAST_DAYS, replace=False))
stage = report.start("MAST POINTING", days=len(DAYS), collection="JWST", intent="science")
POINT_ROWS = []
for jd in report.track(stage, DAYS, total=len(DAYS), every=max(1, len(DAYS) // 6)):
    mjd = float(jd) - 2400000.5
    table = Observations.query_criteria(obs_collection="JWST", t_min=[mjd, mjd + 1.0], dataproduct_type="image", intentType="science")
    for record in table:
        if any(np.ma.is_masked(record[key]) for key in ("s_ra", "s_dec", "t_min")):
            continue
        POINT_ROWS.append({"obs_id": str(record["obs_id"]), "target_name": str(record["target_name"]), "instrument": str(record["instrument_name"]), "s_ra_deg": float(record["s_ra"]), "s_dec_deg": float(record["s_dec"]), "t_min_mjd": float(record["t_min"])})
POINTINGS = pd.DataFrame(POINT_ROWS).drop_duplicates(subset=["s_ra_deg", "s_dec_deg", "t_min_mjd"]).reset_index(drop=True)
POINTING_COLUMNS = list(table.colnames) if len(DAYS) else []
display(POINTINGS.head(10))
stage.done("MEASURED", records=len(POINT_ROWS), unique_pointings=len(POINTINGS), roll_field_present=any("pa" in c.lower() or "roll" in c.lower() for c in POINTING_COLUMNS))

# %% [markdown]
# ### 7.2 Elongation And Boresight Offset
#
# Each real pointing's solar elongation is computed from the interpolated JWST Sun direction at its exposure start and compared with the constructed window; its angle from the constructed boresight says how far the constructed attitude sits from what JWST really did.

# %%
# score each real pointing against the constructed window and boresight
stage = report.start("POINTING SCORE", pointings=len(POINTINGS), window=CALIBRATIONS["JWST"]["elongation_window_deg"])
ECL_FROM_EQ = flightstate.equatorial_to_ecliptic_matrix(OBLIQUITY_DEG)
CONSTRUCTED = ECL_FROM_EQ @ flightstate.radec_unit(TARGET_RA_DEG, TARGET_DEC_DEG)
JWST_HERMITE = fr.interpolant(STATES["JWST"], "sc_sun")
window = CALIBRATIONS["JWST"]["elongation_window_deg"]
elongations, offsets = [], []
for row in report.track(stage, POINTINGS.itertuples(index=False), total=len(POINTINGS), every=max(1, len(POINTINGS) // 6)):
    sun = fr.sun_direction(JWST_HERMITE, row.t_min_mjd + 2400000.5)
    real = ECL_FROM_EQ @ flightstate.radec_unit(row.s_ra_deg, row.s_dec_deg)
    elongations.append(flightstate.elongation_deg(sun, real))
    offsets.append(float(np.degrees(fr.angle_rad(CONSTRUCTED, real))))
POINTINGS["elongation_deg"] = elongations
POINTINGS["constructed_boresight_offset_deg"] = offsets
POINTINGS["in_window"] = POINTINGS["elongation_deg"].between(window[0], window[1])
POINTING_CSV = RUN.write_text(RUN.dir("interface") / "jwst_real_pointing.csv", POINTINGS.to_csv(index=False), role="interface")
display(POINTINGS[["elongation_deg", "constructed_boresight_offset_deg"]].describe().T)
stage.done("MEASURED", pointings=len(POINTINGS), in_window_fraction=f"{POINTINGS['in_window'].mean():.3f}", elongation_range=f"{POINTINGS['elongation_deg'].min():.2f}..{POINTINGS['elongation_deg'].max():.2f}", offset_median_deg=f"{POINTINGS['constructed_boresight_offset_deg'].median():.1f}")

# %% [markdown]
# ### 7.3 Real Pointing, Seen
#
# The real elongations inside the constructed window, and how far each real pointing sits from the constructed boresight.

# %%
# plot the real elongations and boresight offsets
print(f"[FIGURE pointing start] pointings={len(POINTINGS)} window={window}")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
axes[0].hist(POINTINGS["elongation_deg"], bins=36, color=figures.ACCENT)
for edge in window:
    axes[0].axvline(edge, color="#ff6b6b", lw=1)
axes[0].set_xlabel("solar elongation of the real pointing, deg")
axes[0].set_title("Real JWST science pointings against the constructed window", fontsize=9)
axes[1].hist(POINTINGS["constructed_boresight_offset_deg"], bins=36, color="#999999")
axes[1].set_xlabel("angle from the constructed boresight, deg")
axes[1].set_title("How far the constructed attitude sits from real pointing", fontsize=9)
FIGURE_POINTING = figures.publish(fig, RUN.dir("figures") / "jwst_real_pointing.png", subject="solar elongation of real JWST pointings and their angle from the constructed boresight", sidecar={"pointings": len(POINTINGS), "window_deg": window, "elongation": POINTINGS["elongation_deg"].describe().to_dict(), "offset": POINTINGS["constructed_boresight_offset_deg"].describe().to_dict()}, dpi=FIGURE_DPI)
print(f"[FIGURE pointing] path={FIGURE_POINTING}")

# %% [markdown]
# ## 8. Render Origin Precision & Error Budget
#
# ### 8.1 Float32 At The Heliocentre And At A Local Origin
#
# A renderer stores positions in single precision. Offsets of the encounter's scale around the target are converted twice, as absolute heliocentric coordinates and as offsets from a local origin, and compared with double-precision truth.

# %%
# compare float32 absolute and local coordinates against float64 truth
stage = report.start("FLOAT32 ORIGIN", samples=FLOAT32_SAMPLES, offset_max_m=FLOAT32_OFFSET_MAX_M)
offsets = np.random.default_rng(run.PROJECT_SEED).uniform(-FLOAT32_OFFSET_MAX_M, FLOAT32_OFFSET_MAX_M, size=(FLOAT32_SAMPLES, 3))
FLOAT32 = fr.float32_origin_errors(ORIGIN_M, offsets)
display(pd.DataFrame([FLOAT32]).T.rename(columns={0: "value"}))
stage.done("MEASURED", **{key: f"{value:.3e}" for key, value in FLOAT32.items()})

# %% [markdown]
# ### 8.2 Error Budget
#
# Every line of the budget is a measurement of this run, with the quantity, its bound, and whether it is a software consistency figure or a statement about knowledge of the real spacecraft.

# %%
# assemble the numerical error budget from this run's measurements
EARLY = RUNGS.iloc[0]
BUDGET = pd.DataFrame([
    {"line": "transform round trip about a local origin", "measured": CASE_TABLE["local_round_trip_m"].max(), "units": "m", "bound": POSITION_TOL_M, "kind": "software consistency"},
    {"line": "quaternion to matrix and back", "measured": CASE_TABLE["quat_round_trip_rad"].max(), "units": "rad", "bound": ROTATION_TOL_RAD, "kind": "software consistency"},
    {"line": "transform round trip through the heliocentric origin", "measured": CASE_TABLE["heliocentric_round_trip_m"].max(), "units": "m", "bound": ULP_FACTOR * ULP_ORIGIN, "kind": "double-precision floor"},
    {"line": "rotating L2 frame round trip", "measured": ROTATING["max_round_trip_m"], "units": "m", "bound": ROTATING["ulp_bar_m"], "kind": "double-precision floor"},
    {"line": "calibrated asset frame properness", "measured": ASSET_WORST, "units": "1", "bound": ASSET_FRAME_TOL, "kind": "software consistency"},
    {"line": "Sun direction, interpolated against an independent geocentre query", "measured": FIXTURES["sun_direction_delta_deg"].max(), "units": "deg", "bound": SUN_TOL_DEG, "kind": "ephemeris reproduction"},
    {"line": "heliocentric position at epochs reconstructed when the table was retrieved and clear of Roman's events, against an independent geocentre query", "measured": FIXTURES.loc[(FIXTURES["table_state"] == "reconstructed_at_retrieval") & ~FIXTURES["in_roman_event_window"], "position_delta_m"].max(), "units": "m", "bound": float("nan"), "kind": "ephemeris reproduction"},
    {"line": "heliocentric position at Roman fixtures inside an impulsive-event window", "measured": FIXTURES.loc[FIXTURES["in_roman_event_window"], "position_delta_m"].max() if FIXTURES["in_roman_event_window"].any() else float("nan"), "units": "m", "bound": float("nan"), "kind": "events the interpolant must break at"},
    {"line": "heliocentric position at epochs predicted when the table was retrieved, against today's solution", "measured": FIXTURES.loc[FIXTURES["table_state"] == "predicted_at_retrieval", "position_delta_m"].max() if (FIXTURES["table_state"] == "predicted_at_retrieval").any() else float("nan"), "units": "m", "bound": float("nan"), "kind": "prediction drift since retrieval"},
    {"line": f"Roman interpolant before {ROMAN_SPLIT_TDB[:10]} on the stage grid, clear of events", "measured": EARLY["early_max_m"], "units": "m", "bound": INTERPOLANT_TOL_M, "kind": "interpolation"},
    {"line": "Roman interpolant inside the impulsive-event windows on the finest rung", "measured": float(EVENTS.filter(like="max_error_m_at_").min(axis=1).max()) if len(EVENTS) else 0.0, "units": "m", "bound": float("nan"), "kind": "events the interpolant must break at"},
    {"line": f"Roman interpolant before {ROMAN_SPLIT_TDB[:10]} on the adopted grid", "measured": float(HOLDING["early_max_m"].iloc[0]) if len(HOLDING) else float("nan"), "units": "m", "bound": INTERPOLANT_TOL_M, "kind": "interpolation"},
    {"line": "float32 positions given absolute heliocentric coordinates", "measured": FLOAT32["absolute_float32_max_m"], "units": "m", "bound": FLOAT32_TOL_M, "kind": "render precision"},
    {"line": "float32 positions given offsets from a local origin", "measured": FLOAT32["local_float32_max_m"], "units": "m", "bound": FLOAT32_TOL_M, "kind": "render precision"},
    {"line": "constructed boresight against real JWST pointing, median", "measured": float(POINTINGS["constructed_boresight_offset_deg"].median()), "units": "deg", "bound": float("nan"), "kind": "knowledge of the real attitude"},
    {"line": "real JWST pointings outside the constructed elongation window", "measured": float((~POINTINGS["in_window"]).mean()), "units": "fraction", "bound": 0.0, "kind": "knowledge of the real attitude"},
])
BUDGET["within"] = BUDGET.apply(lambda r: bool(r["measured"] <= r["bound"]) if np.isfinite(r["bound"]) else None, axis=1)
BUDGET_CSV = RUN.write_text(RUN.dir("interface") / "error_budget.csv", BUDGET.to_csv(index=False), role="interface")
display(BUDGET)
print(f"[BUDGET] lines={len(BUDGET)} within={int((BUDGET['within'] == True).sum())} unbounded={int(BUDGET['within'].isna().sum())} csv={BUDGET_CSV}")  # noqa: E712

# %% [markdown]
# ### 8.3 The Budget, Seen
#
# Each bounded line as its measurement over its bound, so every line inside its bound sits left of one.

# %%
# plot each bounded budget line as measured over bound
print(f"[FIGURE budget start] lines={len(BUDGET)}")
bounded = BUDGET[np.isfinite(BUDGET["bound"]) & (BUDGET["bound"] > 0)]
ratio = np.maximum(bounded["measured"] / bounded["bound"], 1e-12)
fig, ax = plt.subplots(figsize=(11, 0.5 * len(bounded) + 1.5))
ax.barh(bounded["line"], ratio, color=[figures.ACCENT if r <= 1 else "#ff6b6b" for r in ratio])
ax.axvline(1.0, color="#e8e8e8", lw=1)
ax.set_xscale("log")
ax.invert_yaxis()
ax.set_xlabel("measured over bound")
ax.tick_params(axis="y", labelsize=7)
FIGURE_BUDGET = figures.publish(fig, RUN.dir("figures") / "error_budget.png", subject="each bounded line of the G1-22 error budget as measured over bound", sidecar={"budget": BUDGET.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[FIGURE budget] path={FIGURE_BUDGET} bounded={len(bounded)}")

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance

# %%
# record every acceptance criterion from this run's measurements
TEL.set_phase("acceptance")
stage = report.start("ACCEPTANCE", criteria=8)
per_craft = FIXTURES.groupby("craft")["kind"].value_counts().unstack(fill_value=0)
ACCEPT.record("FR-01", "At least 100 generated transform cases hold the position round trip about a local origin to 1 um and the rotation round trip to 1e-6 rad", passed=bool(len(CASE_TABLE) >= 100 and CASE_TABLE["local_round_trip_m"].max() <= POSITION_TOL_M and CASE_TABLE["quat_round_trip_rad"].max() <= ROTATION_TOL_RAD), measured=f"cases={len(CASE_TABLE)} local_max_m={CASE_TABLE['local_round_trip_m'].max():.3e} quat_max_rad={CASE_TABLE['quat_round_trip_rad'].max():.3e} heliocentric_max_m={CASE_TABLE['heliocentric_round_trip_m'].max():.3e}", evidence=str(CASE_CSV))
ACCEPT.record("FR-02", "Paths through an absolute heliocentric origin stay at the double-precision floor, and the rotating L2 axes stay orthonormal", passed=bool(CASE_TABLE["heliocentric_round_trip_m"].max() <= ULP_FACTOR * ULP_ORIGIN and ROTATING["max_round_trip_m"] <= ROTATING["ulp_bar_m"] and ROTATING["axes_orthonormality"] <= ASSET_FRAME_TOL), measured=f"heliocentric_max_m={CASE_TABLE['heliocentric_round_trip_m'].max():.3e} rotating_max_m={ROTATING['max_round_trip_m']:.3e} bar_m={ROTATING['ulp_bar_m']:.3e} axes={ROTATING['axes_orthonormality']:.2e}", evidence=str(CASE_CSV))
ACCEPT.record("FR-03", "Each calibrated asset frame is a proper rotation its quaternion reproduces, with its boresight row as recorded", passed=bool(ASSET_WORST <= ASSET_FRAME_TOL), measured=f"crafts={len(ASSET_TABLE)} worst={ASSET_WORST:.2e} tolerance={ASSET_FRAME_TOL:.0e}", evidence=str(CALIBRATION_JSONS["JWST"]))
ACCEPT.record("FR-04", "The Sun direction at three knots including the endpoints and at the held-out epochs of each craft agrees with an independent geocentre query to 0.01 deg", passed=bool((per_craft.get("held_out", 0) >= HELD_OUT).all() and (per_craft[["first_knot", "middle_knot", "last_knot"]] >= 1).all().all() and FIXTURES["sun_direction_delta_deg"].max() <= SUN_TOL_DEG), measured=f"fixtures={len(FIXTURES)} max_deg={FIXTURES['sun_direction_delta_deg'].max():.3e} max_position_m={FIXTURES['position_delta_m'].max():.3f}", evidence=str(FIXTURE_CSV))
ACCEPT.record("FR-05", "Each interpolant refuses an epoch before and after its coverage", passed=bool(SPAN_TABLE["refused"].all()), measured=f"requests={len(SPAN_TABLE)} refused={int(SPAN_TABLE['refused'].sum())}", evidence=str(FIXTURE_CSV))
ACCEPT.record("FR-06", f"Clear of the impulsive events no step bridges, which are listed with their epochs, a grid step on the halving ladder holds the replay tolerance over the Roman arc before {ROMAN_SPLIT_TDB[:10]}", passed=bool(ADOPTED_STEP_MIN), measured=f"stage_grid_early_max_m={EARLY['early_max_m']:.3f} all_mids_m={EARLY['early_all_mids_max_m']:.1f} adopted_step_min={ADOPTED_STEP_MIN} events={len(EVENTS)} events_before_split={int(EVENTS['before_split'].sum()) if len(EVENTS) else 0} tolerance_m={INTERPOLANT_TOL_M:.0f}", evidence=str(EVENT_CSV))
ACCEPT.record("FR-07", "Real JWST science pointings from MAST, enough of them, all lie inside the constructed elongation window", passed=bool(len(POINTINGS) >= MAST_MIN_RECORDS and POINTINGS["in_window"].all()), measured=f"pointings={len(POINTINGS)} floor={MAST_MIN_RECORDS} in_window={POINTINGS['in_window'].mean():.3f} offset_median_deg={POINTINGS['constructed_boresight_offset_deg'].median():.1f} roll=unrecorded by MAST", evidence=str(POINTING_CSV))
ACCEPT.record("FR-08", "A float32 renderer given offsets from a local origin keeps the depth bar's millimetre floor", passed=bool(FLOAT32["local_float32_max_m"] <= FLOAT32_TOL_M), measured=f"local_max_m={FLOAT32['local_float32_max_m']:.3e} absolute_max_m={FLOAT32['absolute_float32_max_m']:.3e} tolerance_m={FLOAT32_TOL_M:.0e}", evidence=str(BUDGET_CSV))
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.2 Acceptance Figure

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPT.criteria))
table = ACCEPT.frame()
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(11, max(2.8, 0.62 * len(table))))
ax.barh(table["id"], [1] * len(table), color=[palette[v] for v in table["verdict"]])
for position, (_, row) in enumerate(table.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:80]}", va="center", fontsize=8, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{EXPERIMENT} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every acceptance criterion of this stage", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.3 Bundle Interface
#
# The bundle's interface files are copied into the attempt interface tree beside the raw Horizons manifest, each with its sha256, so the publication stages from one place.

# %%
# mirror the interface files and the raw manifest into the attempt interface tree and verify every byte
stage = report.start("INTERFACE", run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR)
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
stage.done("MEASURED", files=len(PUBLISHED))

# %% [markdown]
# ### 9.4 Run Manifest, Compute & Summary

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
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", perf.phase_table(COMPUTE).to_csv(index=False), role="table")
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()))
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "run_mode": K.run_mode, "attempt": ATTEMPT["attempt_id"], "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "transform_cases": len(CASE_TABLE), "fixtures": len(FIXTURES), "roman_adopted_step_min": ADOPTED_STEP_MIN, "real_pointings": len(POINTINGS), "inputs": INPUT_DIGESTS, "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([{k: v for k, v in SUMMARY.items() if not isinstance(v, dict)}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 9.5 Feeds Into
#
# The frame graph, transform cases, epoch fixtures and error budget are the G1-22 reference bundle for Haibin Zhang's G3-05 solver comparison and Chi Chun Siu's G2-03 sensor fixtures. The Roman ladder says which grid a stage needs to replay the early arc at the replay tolerance, which is the evidence a flight-stages revision under G1-10S would rest on.
