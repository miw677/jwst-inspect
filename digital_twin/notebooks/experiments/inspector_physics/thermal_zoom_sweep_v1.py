# %% [markdown]
# # Thermal Zoom Sweep V1
#
# Inspector physics study, experiment `thermal_zoom_sweep_v1`, task cards G1-23, G1-24 and G1-27. In damage_detection_v1 the v3 inspector confirmed no sunshield tear and three of nine perforations in the visible band, while the fault pack records that a tear lays open film the thermal camera sees and that each perforation exposes a hot spot on the layer behind it. This notebook flies the inspector to fixed ranges from every mapped site, runs the pack's own LWIR chain through every Boson VGA lens from the 14 mm v3 carries to the 72.8 mm, measures the coarsest thermal pixel each site needs, and selects the lens and site range by the rule fixed in `research/studies/inspector_physics/protocols/thermal_zoom_sweep_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Truth & Distances](#3-truth--distances)
# - [4. Poses](#4-poses)
# - [5. Lenses](#5-lenses)
# - [6. Thermal Sweep](#6-thermal-sweep)
# - [7. Selection](#7-selection)
# - [8. Figures](#8-figures)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness, the fault pack's LWIR scene, the pose rule and the sweep's figures.

# %%
# imports
import ast  # list values of the catalog facts table
import dataclasses  # one lens and focus per rung on the pack's camera configuration
import hashlib  # file digests
import json  # records and sidecars
import math  # angles and window sizes
import os  # environment knobs and attempt binding
import platform  # runtime identity
import subprocess  # the ECC query
import sys  # interpreter identity
import time  # wall-clock
from pathlib import Path  # every path in this run

import numpy as np  # host arrays
import pandas as pd  # tables
import warp as wp  # NVIDIA Warp ray casting for the lines of sight and the LWIR chain
import yaml  # the contract and the inspector sheet
from IPython.display import display  # dataframe display
from pxr import Usd  # the healthy scene for the line-of-sight mesh

import dtlib  # package root
from dtlib import acceptance, allocation, config, figures, lwir_scene, perf, report, run, telemetry  # harness
from observatory import damage_poses  # truth check, sphere poses and fixed-range poses
from observatory import thermal_zoom_figures as tzf  # the sweep's figures

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "thermal_zoom_sweep_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, warp=wp.config.version, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation & Memory Integrity
#
# The line-of-sight casts and the LWIR chain run on the granted device. The card's ECC state is read now and again at the close-out; a rise in its uncorrected count would void the run.

# %%
# read the granted allocation and the card's ECC state
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids):
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}); run inside a shard grant")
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
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0], ecc_mode=ECC_START["ecc.mode.current"], uncorrected=ECC_START["ecc.errors.uncorrected.volatile.total"])

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt allocated for this experiment and seeds every library from the project seed.

# %%
# bind the run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler bound to the granted device
SAMPLER = telemetry.Sampler(interval_s=float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5")), device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every input and tunable, frozen before anything is traced.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
FAULT_SCENE = Path(K("TZ_FAULT_SCENE", "/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3/combined/combined_full"))
DAMAGE_LABELS = Path(K("TZ_DAMAGE_LABELS", "/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3/labels/damage_labels.csv"))
PACK_REPRODUCE = Path(K("TZ_PACK_REPRODUCE", "/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3/REPRODUCE.json"))
COMBINED_CONFIG = TEAM_ROOT / K("TZ_PACK_COMBINED_CONFIG", "config/targets/jwst/anomaly_scene_combined_v1.yaml")
THERMAL_CONFIG = TEAM_ROOT / K("TZ_THERMAL_CONFIG", "config/thermal/sunshield_thermal_v1.yaml")
CONTRACT_PATH = TEAM_ROOT / K("TZ_CONTRACT", "interface/v2/label_zone_contract_v1.yaml")
V3_SHEET = Path(K("TZ_V3_SHEET", ""))
LENS_FACTS = Path(K("TZ_LENS_FACTS", ""))
V1_POSES = Path(K("TZ_V1_POSES", ""))
SURVEY_POSES = Path(K("TZ_SURVEY_POSES", ""))
CONTROL_SIZE_M = K("TZ_CONTROL_SIZE_M", 1e-5, float, units="m")
AZIMUTH_STEP_DEG = K("TZ_AZIMUTH_STEP_DEG", 15.0, float, units="deg")
MIN_OFF_SPECULAR_DEG = K("TZ_MIN_OFF_SPECULAR_DEG", 6.0, float, units="deg")
LOS_TOLERANCE_M = K("TZ_LOS_TOLERANCE_M", 0.05, float, units="m")
LOS_IGNORE = tuple(c for c in K("TZ_LOS_IGNORE", "approach_corridor,keep_out_shell,standoff_shell,mirror_survey_zone,sunshield_survey_zone,inspector_body").split(",") if c)
POSE_REPRODUCE_TOL_M = K("TZ_POSE_REPRODUCE_TOL_M", 1e-6, float, units="m")
FEASIBILITY_LADDER = np.arange(K("TZ_FEASIBILITY_START_M", 15.0, float, units="m"), K("TZ_FEASIBILITY_STOP_M", 45.0, float, units="m") + 1e-9, K("TZ_FEASIBILITY_STEP_M", 0.5, float, units="m")).round(6).tolist()
LENSES = [s for s in K("TZ_LENSES", "20640A032,20640A024,20640A018,20640A012,20640A008,20640A006").split(",") if s]
RANGES_M = [float(s) for s in K("TZ_RANGES_M", "18,19,20,21,22,23,24,25,26,27,28,30,33,36").split(",") if s]
TEST_SITES = [s for s in K("TZ_TEST_SITES", "A0509,A0517").split(",") if s]
TEST_LENSES = [s for s in K("TZ_TEST_LENSES", "20640A032,20640A006").split(",") if s]
TEST_RANGES_M = [float(s) for s in K("TZ_TEST_RANGES_M", "24,28").split(",") if s]
WINDOW_MARGIN_PX = K("TZ_WINDOW_MARGIN_PX", 6, int, units="px")
WINDOW_HALF_WIDTH_M = K("TZ_WINDOW_HALF_WIDTH_M", 0.1, float, units="m")
WINDOW_SITES = [s for s in K("TZ_WINDOW_SITES", "A0509,A0513,A0514,A0515,A0512,A0516,A0519").split(",") if s]
WINDOW_ROWS = K("TZ_WINDOW_ROWS", 4, int, units="rows")
FIGURE_DPI = K("TZ_FIGURE_DPI", 150, int, units="dpi")
if RUN_MODE == "test":
    LENSES, RANGES_M = TEST_LENSES, TEST_RANGES_M
CONFIG_HASH = K.freeze()
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "stages", "windows", "logs"), resolved_config_yaml=K.to_yaml())
CACHE_DIR = WORKSPACE / "cache" / CONFIG_HASH[:16]
CACHE_DIR.mkdir(parents=True, exist_ok=True)
ACCEPT = acceptance.Sheet(EXPERIMENT)
print(f"[PARAMS] mode={RUN_MODE} lenses={LENSES} ranges_m={RANGES_M} feasibility={FEASIBILITY_LADDER[0]}..{FEASIBILITY_LADDER[-1]} m in {len(FEASIBILITY_LADDER)} rungs azimuth_step_deg={AZIMUTH_STEP_DEG} off_specular_deg={MIN_OFF_SPECULAR_DEG} config_hash={CONFIG_HASH[:12]} run={RUN.run_id} cache={CACHE_DIR}")
print(f"[PARAMS] fault_scene={FAULT_SCENE} damage_labels={DAMAGE_LABELS.name} contract={CONTRACT_PATH.name} window_sites={WINDOW_SITES} window_half_width_m={WINDOW_HALF_WIDTH_M} control_size_m={CONTROL_SIZE_M} los_tolerance_m={LOS_TOLERANCE_M}")

# %% [markdown]
# ## 3. Truth & Distances
#
# ### 3.1 Inputs
#
# Every input file is hashed before use: the fault pack's scene, truth, labels, views and release record, the pack's combined and thermal configuration, the contract, the v3 sheet, the sealed lens facts and damage_detection_v1's sealed poses.

# %%
# hash every input
SAMPLER.set_phase("inputs")
SURVEY_MANIFEST = SURVEY_POSES.with_name(SURVEY_POSES.stem + ".manifest.json")
HEALTHY_ROOT, DAMAGED_ROOT = FAULT_SCENE / "healthy_scene.usda", FAULT_SCENE / "anomaly_scene_labeled.usda"
INPUT_FILES = [HEALTHY_ROOT, DAMAGED_ROOT, FAULT_SCENE / "anomaly_scene.usda", FAULT_SCENE / "truth" / "simulator_truth.json", FAULT_SCENE / "views.json", DAMAGE_LABELS, PACK_REPRODUCE, COMBINED_CONFIG, THERMAL_CONFIG, CONTRACT_PATH, V3_SHEET, LENS_FACTS, V1_POSES, SURVEY_POSES, SURVEY_MANIFEST]
hash_stage = report.start("INPUTS", files=len(INPUT_FILES))
INPUTS = pd.DataFrame([{"file": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in report.track(hash_stage, INPUT_FILES, total=len(INPUT_FILES))])
RUN.write_text(RUN.dir("tables") / "inputs.csv", INPUTS.to_csv(index=False), role="table")
hash_stage.done("MEASURED", files=len(INPUTS), bytes=int(INPUTS["bytes"].sum()))
display(INPUTS)

# %% [markdown]
# ### 3.2 Truth Check
#
# Every drawn truth record of the flagship scene is checked against its row of the pack's label table; sites below the control size are the negative controls.

# %%
# load and check the truth, then mark the controls
TRUTH_DOC = json.loads((FAULT_SCENE / "truth" / "simulator_truth.json").read_text(encoding="utf-8"))
TRUTH, TRUTH_CHECK = damage_poses.load_truth(FAULT_SCENE, DAMAGE_LABELS, position_tol_m=1e-9, size_rtol=1e-9)
TRUTH_CHECK["control"] = TRUTH_CHECK["characteristic_size_m"] < CONTROL_SIZE_M
if RUN_MODE == "test":
    TRUTH_CHECK = TRUTH_CHECK[TRUTH_CHECK["anomaly_key"].isin(TEST_SITES)].reset_index(drop=True)
SITES = TRUTH_CHECK["anomaly_key"].tolist()
RUN.write_text(RUN.dir("tables") / "truth_check.csv", TRUTH_CHECK.to_csv(index=False), role="table")
display(TRUTH_CHECK[["anomaly_key", "family_class", "characteristic_size_m", "control", "position_offset_m", "size_ratio", "matches"]])
print(f"[TRUTH] sites={len(SITES)} families={TRUTH_CHECK['family_class'].value_counts().to_dict()} controls={TRUTH_CHECK.loc[TRUTH_CHECK['control'], 'anomaly_key'].tolist()}")

# %% [markdown]
# ### 3.3 Distances
#
# The keep-out shell bounds every pose; damage_detection_v1's two spheres, the survey ring and the contract standoff shell, are read again so its poses can be reproduced.

# %%
# read the keep-out shell and damage_detection_v1's two spheres
CONTRACT = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))["zones"]
CONTRACT_CENTRE = np.asarray(CONTRACT["centre_m"], dtype=float)
KEEP_OUT_M = float(CONTRACT["entries"]["keep_out_shell"]["radius_m"])
STANDOFF_M = float(CONTRACT["entries"]["standoff_shell"]["radius_m"])
RECORDED = pd.read_csv(SURVEY_POSES)
SURVEY_CENTRE = np.asarray(json.loads(SURVEY_MANIFEST.read_text(encoding="utf-8"))["target_centre"], dtype=float)
SURVEY_M = float(RECORDED["range_m"].mean())
V1_SPHERES = {"survey": (SURVEY_CENTRE, SURVEY_M), "standoff": (CONTRACT_CENTRE, STANDOFF_M)}
print(f"[DISTANCES] keep_out_m={KEEP_OUT_M:.3f} standoff_m={STANDOFF_M:.3f} survey_m={SURVEY_M:.3f} centre={np.round(CONTRACT_CENTRE, 4).tolist()}")
print(f"[DISTANCES] survey_poses={len(RECORDED)} survey_centre={np.round(SURVEY_CENTRE, 4).tolist()} contract={CONTRACT_PATH.name}")

# %% [markdown]
# ## 4. Poses
#
# ### 4.1 Line-Of-Sight Mesh
#
# The healthy scene's visible surface becomes one Warp mesh on the device; zone volumes and the inspector never block a line of sight.

# %%
# build the line-of-sight mesh on the device
SAMPLER.set_phase("poses")
wp.init()
if not wp.is_cuda_available():
    raise RuntimeError(f"Warp sees no CUDA device in this grant (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
WARP_DEVICE = "cuda:0"
PACK_VIEWS = {v["name"]: v for v in json.loads((FAULT_SCENE / "views.json").read_text(encoding="utf-8"))}
mesh_stage = report.start("LOS MESH", root=str(HEALTHY_ROOT), device=wp.get_device(WARP_DEVICE).name)
LOS_MESH, LOS_TRIS, LOS_OWNERS, LOS_CLASSES = damage_poses.warp_mesh(Usd.Stage.Open(str(HEALTHY_ROOT)), "/World", (), LOS_IGNORE, WARP_DEVICE)
mesh_stage.done("MEASURED", triangles=len(LOS_TRIS), classes=len(LOS_CLASSES))
RULE = {"min_off_specular_rad": math.radians(MIN_OFF_SPECULAR_DEG), "azimuth_step_rad": math.radians(AZIMUTH_STEP_DEG), "tolerance_m": LOS_TOLERANCE_M, "device": WARP_DEVICE}

# %% [markdown]
# ### 4.2 Reproduction Of Damage Detection V1 Poses
#
# The sphere pose rule now shares its candidate directions with the fixed-range rule. Every damage_detection_v1 pose is placed again and compared with the sealed `poses.csv` (TZ-01).

# %%
# place every damage_detection_v1 pose again and compare with the sealed table
V1 = pd.read_csv(V1_POSES).set_index("pose")
repro_rows = []
repro_stage = report.start("V1 POSES", sites=len(SITES), spheres=len(V1_SPHERES))
for key in report.track(repro_stage, SITES, total=len(SITES)):
    for dist, (centre, radius) in V1_SPHERES.items():
        pose = damage_poses.site_pose(LOS_MESH, LOS_OWNERS, LOS_CLASSES, TRUTH[key], PACK_VIEWS[f"{key}_survey"]["position"], centre, radius, CONTRACT_CENTRE, KEEP_OUT_M, **RULE)
        sealed = V1.loc[f"{key}__{dist}", ["x_m", "y_m", "z_m"]].to_numpy(dtype=float)
        repro_rows.append({"pose": f"{key}__{dist}", "offset_m": float(np.linalg.norm(np.asarray(pose["position"]) - sealed)), "range_to_site_m": pose["range_to_site_m"], "sealed_range_to_site_m": float(V1.loc[f"{key}__{dist}", "range_to_site_m"])})
REPRO = pd.DataFrame(repro_rows)
RUN.write_text(RUN.dir("tables") / "pose_reproduction.csv", REPRO.to_csv(index=False), role="table")
repro_stage.done("MEASURED", poses=len(REPRO), worst_offset_m=float(REPRO["offset_m"].max()), tolerance_m=POSE_REPRODUCE_TOL_M)
display(REPRO.describe().T[["count", "mean", "max"]])

# %% [markdown]
# ### 4.3 Minimum Feasible Range
#
# Each site's shortest range on the ladder at which a fixed-range pose lies outside the keep-out shell with a clear segment to the site. A common range at or beyond every site's minimum is admissible.

# %%
# read each site's minimum feasible range on the ladder
feas_rows = []
feas_stage = report.start("FEASIBILITY", sites=len(SITES), ladder=len(FEASIBILITY_LADDER))
for key in report.track(feas_stage, SITES, total=len(SITES)):
    pose = damage_poses.minimum_feasible_range(LOS_MESH, LOS_OWNERS, LOS_CLASSES, TRUTH[key], PACK_VIEWS[f"{key}_survey"]["position"], FEASIBILITY_LADDER, CONTRACT_CENTRE, KEEP_OUT_M, **RULE)
    feas_rows.append({"anomaly_key": key, "family_class": TRUTH[key]["family_class"], "feasible": pose["feasible"], "minimum_range_m": pose["range_to_site_m"] if pose["feasible"] else math.nan, "keep_out_distance_m": pose["keep_out_distance_m"],
                      "azimuth_deg": pose["azimuth_deg"], "tilt_applied_deg": pose["tilt_applied_deg"], "clear_candidates": pose["clear_candidates"], "outside_keep_out_candidates": pose["outside_keep_out_candidates"]})
FEASIBILITY = pd.DataFrame(feas_rows)
RUN.write_text(RUN.dir("tables") / "feasibility.csv", FEASIBILITY.to_csv(index=False), role="table")
if not FEASIBILITY["feasible"].all():
    raise RuntimeError(f"sites with no feasible fixed-range pose on the ladder: {FEASIBILITY.loc[~FEASIBILITY['feasible']].to_dict(orient='records')}")
ADMISSIBLE_FROM_M = float(FEASIBILITY["minimum_range_m"].max())
feas_stage.done("MEASURED", admissible_from_m=ADMISSIBLE_FROM_M, binding_site=FEASIBILITY.loc[FEASIBILITY["minimum_range_m"].idxmax(), "anomaly_key"])
display(FEASIBILITY.round(3))

# %% [markdown]
# ### 4.4 Site-Range Poses
#
# Every site at every candidate common range from the ladder that is at or beyond the admissible minimum. A range at which any site loses its pose is not admissible.

# %%
# place every site at every candidate common range
CANDIDATE_RANGES = [r for r in RANGES_M if r >= ADMISSIBLE_FROM_M]
if not CANDIDATE_RANGES:
    raise RuntimeError(f"no candidate range in {RANGES_M} reaches the admissible minimum {ADMISSIBLE_FROM_M} m; extend TZ_RANGES_M")
range_rows = []
range_stage = report.start("SITE-RANGE POSES", sites=len(SITES), ranges=len(CANDIDATE_RANGES))
for range_m in report.track(range_stage, CANDIDATE_RANGES, total=len(CANDIDATE_RANGES)):
    for key in SITES:
        pose = damage_poses.range_pose(LOS_MESH, LOS_OWNERS, LOS_CLASSES, TRUTH[key], PACK_VIEWS[f"{key}_survey"]["position"], range_m, CONTRACT_CENTRE, KEEP_OUT_M, **RULE)
        range_rows.append({"pose": f"{key}__r{range_m:g}", **pose})
SITE_POSES = pd.DataFrame(range_rows)
RUN.write_text(RUN.dir("stages") / "site_range_poses.csv", SITE_POSES.to_csv(index=False), role="table")
ADMISSIBLE_RANGES = [r for r in CANDIDATE_RANGES if SITE_POSES[np.isclose(SITE_POSES["range_to_site_m"], r)]["feasible"].all()]
POSE_OF = {(row.anomaly_key, float(row.range_to_site_m)): row._asdict() for row in SITE_POSES.itertuples()}
range_stage.done("MEASURED", poses=len(SITE_POSES), admissible_ranges=ADMISSIBLE_RANGES, keep_out_min_m=round(float(SITE_POSES.loc[SITE_POSES["feasible"], "keep_out_distance_m"].min()), 3))
if not ADMISSIBLE_RANGES:
    raise RuntimeError(f"every candidate range loses a site's pose: {SITE_POSES.loc[~SITE_POSES['feasible'], ['anomaly_key', 'range_to_site_m']].to_dict(orient='records')}")
display(SITE_POSES.groupby("range_to_site_m", as_index=False).agg(feasible=("feasible", "sum"), keep_out_min_m=("keep_out_distance_m", "min"), tilted=("tilt_applied_deg", lambda s: int((s > 0).sum()))))

# %% [markdown]
# ## 5. Lenses
#
# ### 5.1 Lens Table
#
# Every lens row comes from the Boson datasheet's Table 11, read from the sealed catalog facts table: focal length, f-number, transmission, on-axis MTF at Nyquist and the near focus after refocus (TZ-03).

# %%
# read every lens of the ladder from the sealed catalog facts
FACTS = pd.read_csv(LENS_FACTS)
FACTS = FACTS[FACTS["source_id"] == "flir_boson_datasheet"].set_index("fact")
SHEET = yaml.safe_load(V3_SHEET.read_text(encoding="utf-8"))
PITCH_M = float(SHEET["sensors"]["thermal_camera"]["pixel_pitch_m"]["value"])
lens_rows = []
lens_stage = report.start("LENSES", lenses=len(LENSES), source="flir_boson_datasheet")
for lens in report.track(lens_stage, LENSES, total=len(LENSES)):
    values = ast.literal_eval(FACTS.loc[f"lens_640_{lens[-4:].lower()}", "values"])
    hfov, vfov, _diag, f_number, focal_mm, near_shipped, near_refocused, transmission_pct, mtf_pct = (float(v) for v in values)
    lens_rows.append({"lens": lens, "focal_length_m": focal_mm * 1e-3, "f_number": f_number, "transmission": transmission_pct / 100.0, "mtf_nyquist": mtf_pct / 100.0, "hfov_deg": hfov, "vfov_deg": vfov,
                      "near_focus_as_shipped_m": near_shipped, "near_focus_refocused_m": near_refocused, "ifov_rad": PITCH_M / (focal_mm * 1e-3), "fact": f"lens_640_{lens[-4:].lower()}"})
LENS_TABLE = pd.DataFrame(lens_rows)
RUN.write_text(RUN.dir("tables") / "lenses.csv", LENS_TABLE.to_csv(index=False), role="table")
display(LENS_TABLE.round(5))
lens_stage.done(lenses=len(LENS_TABLE))
print(f"[LENSES] lenses={len(LENS_TABLE)} focal_mm={(LENS_TABLE['focal_length_m'] * 1e3).round(1).tolist()} pitch_um={PITCH_M * 1e6:g}")

# %% [markdown]
# ### 5.2 Check Against The Sheet
#
# The lenses the v3 sheet already carries must read the same from the new catalog run as from the run the sheet pins.

# %%
# compare every lens the sheet carries with the new catalog reading
sheet_lenses = SHEET["sensors"]["thermal_camera"]["lens"]["candidates"]
check_rows = []
check_stage = report.start("LENS CHECK", lenses=len(LENS_TABLE), sheet_lenses=len(sheet_lenses))
for row in report.track(check_stage, list(LENS_TABLE.itertuples()), total=len(LENS_TABLE)):
    if row.lens in sheet_lenses:
        body = sheet_lenses[row.lens]
        for field, ours in (("focal_length_m", row.focal_length_m), ("f_number", row.f_number), ("transmission", row.transmission), ("mtf_nyquist_on_axis", row.mtf_nyquist), ("near_focus_refocused_m", row.near_focus_refocused_m)):
            theirs = float(body[field]["value"])
            check_rows.append({"lens": row.lens, "field": field, "catalog": ours, "sheet": theirs, "equal": math.isclose(ours, theirs, rel_tol=1e-9, abs_tol=1e-12)})
LENS_CHECK = pd.DataFrame(check_rows)
check_stage.done(compared=len(LENS_CHECK))
display(LENS_CHECK)
print(f"[LENS CHECK] compared={len(LENS_CHECK)} equal={int(LENS_CHECK['equal'].sum()) if len(LENS_CHECK) else 0} sheet_lenses={sorted(sheet_lenses)}")

# %% [markdown]
# ## 6. Thermal Sweep
#
# ### 6.1 The Pack's LWIR Scene
#
# The fault pack's LWIR scene is rebuilt from its release record, exactly as damage_detection_v1 rebuilt it, with the v3 sheet's Boson 640 core. Only the lens and the focus change per rung.

# %%
# rebuild the pack's LWIR scene with the v3 sheet's camera core
SAMPLER.set_phase("lwir")
LWIR_RECORD = json.loads(PACK_REPRODUCE.read_text(encoding="utf-8"))["lwir"]
CP3_ROOT = Path(LWIR_RECORD["cp3_record"]) / "attempt"
case_doc = {"case": LWIR_RECORD["boundary_case"], "boundaries": LWIR_RECORD["boundaries"], "bracket_sha256": hashlib.sha256((CP3_ROOT / "outputs" / "tables" / "bracket.csv").read_bytes()).hexdigest()}
boundaries = lwir_scene.recorded_boundaries(case_doc, CP3_ROOT, THERMAL_CONFIG)
print(f"[LWIR before] cp3={CP3_ROOT} rule={LWIR_RECORD['rule_of_record']} case={LWIR_RECORD['boundary_case']} sheet={V3_SHEET.name} detect_sigma={lwir_scene.DETECT_SIGMA}")
LWIR = lwir_scene.LwirScene(FAULT_SCENE, TRUTH_DOC, CP3_ROOT, THERMAL_CONFIG, V3_SHEET, COMBINED_CONFIG, LWIR_RECORD["rule_of_record"], run_mode=RUN_MODE, boundaries=boundaries)
BASE_CFG = LWIR.cfg
print(f"[LWIR] core={BASE_CFG.width}x{BASE_CFG.height} pitch_m={BASE_CFG.pixel_pitch_m} sheet_lens={BASE_CFG.lens} focal_m={BASE_CFG.focal_length_m} netd_f1_k={BASE_CFG.netd_f1_k} grade={BASE_CFG.netd_grade} hot_spots={len(LWIR.spots)}")
if not math.isclose(BASE_CFG.pixel_pitch_m, PITCH_M):
    raise RuntimeError(f"the LWIR scene's pitch {BASE_CFG.pixel_pitch_m} differs from the sheet's {PITCH_M}")


def camera_up(direction: np.ndarray) -> np.ndarray:
    """The scene's up axis made square to the line of sight, the membrane stack normal when the line runs along it."""
    d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    squared = (candidate - (candidate @ d) * d for candidate in (np.asarray(LWIR.up, dtype=float), np.asarray(LWIR.stack_normal, dtype=float)))
    up = next((u for u in squared if np.linalg.norm(u) > 0.1), None)
    if up is None:
        raise RuntimeError(f"no up vector square to {d}")
    return up / np.linalg.norm(up)

# %% [markdown]
# ### 6.2 Sweep
#
# Every site through every admissible lens at every admissible common range: the camera at the site-range pose looking at the site, the lens focused at that range, both states rendered through the pack's chain and judged by its rule. Each rung's result is cached under the configuration hash, so a restart resumes where it stopped.

# %%
# run every rung of the sweep, resuming from the cache when a rung is already done
rungs = [(lens, r) for lens in LENS_TABLE["lens"] for r in ADMISSIBLE_RANGES if float(LENS_TABLE.set_index("lens").loc[lens, "near_focus_refocused_m"]) <= r]
sweep_rows, hits = [], 0
sweep_stage = report.start("SWEEP", rungs=len(rungs), sites=len(SITES), verdicts=len(rungs) * len(SITES))
for lens, range_m in report.track(sweep_stage, rungs, total=len(rungs)):
    cached = CACHE_DIR / f"{lens}__r{range_m:g}.csv"
    if cached.exists():
        part = pd.read_csv(cached)
        hits += 1
        print(f"[SWEEP cache] hit lens={lens} range_m={range_m:g} rows={len(part)} path={cached} age_s={run.file_age_s(cached):.0f}")
        sweep_rows.extend(part.to_dict(orient="records"))
        continue
    spec = LENS_TABLE.set_index("lens").loc[lens]
    LWIR.cfg = dataclasses.replace(BASE_CFG, lens=lens, focal_length_m=float(spec["focal_length_m"]), f_number=float(spec["f_number"]), transmission=float(spec["transmission"]), mtf_nyquist=float(spec["mtf_nyquist"]), focus_distance_m=float(range_m))
    cfg = LWIR.cfg
    part, started = [], time.perf_counter()
    for key in SITES:
        pose = POSE_OF[(key, float(range_m))]
        eye, site = np.asarray(pose["position"], dtype=float), np.asarray(pose["look_at"], dtype=float)
        up = camera_up(site - eye)
        block = LWIR.site_block(key, eye, site, up, cfg.width, cfg.height, cfg.focal_length_m, cfg.pixel_pitch_m, range_m, cfg.defocus_blur_px(range_m), LWIR.settings["psf_radius_px"])
        frames = {s: LWIR.sensor_frames(s, eye, site, up, range_m, [block]) for s in ("healthy", "combined")}
        verdict = LWIR.verdict(frames, block)
        keep = max(int(math.ceil(block["radius_px"])) + WINDOW_MARGIN_PX, int(math.ceil(WINDOW_HALF_WIDTH_M / block["pixel_m"])))
        r0, c0 = max(0, int(round(block["row"])) - keep), max(0, int(round(block["col"])) - keep)
        r1, c1 = min(cfg.height, int(round(block["row"])) + keep + 1), min(cfg.width, int(round(block["col"])) + keep + 1)
        healthy = np.asarray(frames["healthy"]["clean"]["apparent_k"]).reshape(cfg.height, cfg.width)[r0:r1, c0:c1]
        combined = np.asarray(frames["combined"]["clean"]["apparent_k"]).reshape(cfg.height, cfg.width)[r0:r1, c0:c1]
        window_file = f"{key}__{lens}__r{range_m:g}.npz"
        np.savez_compressed(RUN.dir("windows") / window_file, healthy=healthy, combined=combined, centre_px=np.array([block["row"] - r0, block["col"] - c0]), pixel_m=block["pixel_m"])
        threshold = verdict["threshold_k"]
        part.append({"anomaly_key": key, "family_class": TRUTH[key]["family_class"], "control": bool(TRUTH_CHECK.set_index("anomaly_key").loc[key, "control"]), "lens": lens, "focal_length_m": cfg.focal_length_m, "range_m": float(range_m),
                     "pixel_m": verdict["pixel_footprint_m"], "footprint_px": verdict["footprint_px"], "in_frame": verdict["in_frame"], "contrast_k": verdict["contrast_k"], "threshold_k": threshold, "measured_noise_k": verdict["measured_noise_k"],
                     "margin": verdict["contrast_k"] / threshold if threshold and np.isfinite(threshold) and threshold > 0 else math.nan, "status": verdict["status"], "observable": verdict["observable"],
                     "samples_per_side": verdict["samples_per_side"], "samples_required": verdict["samples_required"], "window_file": window_file})
    frame = pd.DataFrame(part)
    frame.to_csv(cached.with_suffix(".tmp"), index=False)
    cached.with_suffix(".tmp").replace(cached)
    sweep_rows.extend(part)
    sweep_stage.step(lens=lens, range_m=range_m, confirmed=int(frame.loc[~frame["control"], "observable"].sum()), of=int((~frame["control"]).sum()), elapsed_s=round(time.perf_counter() - started, 1))
LWIR.cfg = BASE_CFG
SWEEP = pd.DataFrame(sweep_rows)
RUN.write_text(RUN.dir("tables") / "sweep.csv", SWEEP.to_csv(index=False), role="table")
sweep_stage.done("MEASURED", verdicts=len(SWEEP), cache_hits=hits, confirmed=int(SWEEP.loc[~SWEEP["control"], "observable"].sum()), statuses=SWEEP["status"].value_counts().to_dict())
display(SWEEP.pivot_table(index="anomaly_key", columns=["lens"], values="observable", aggfunc="sum"))

# %% [markdown]
# ### 6.3 Required Pixel Scale
#
# For each site and range, the coarsest admissible thermal pixel that still confirms it, its lens, and the best margin any lens reached.

# %%
# read the coarsest confirming pixel of every site at every range
req_rows = []
required_stage = report.start("REQUIRED", groups=int(SWEEP.groupby(["anomaly_key", "range_m"]).ngroups))
for (key, range_m), group in report.track(required_stage, list(SWEEP.groupby(["anomaly_key", "range_m"])), total=int(SWEEP.groupby(["anomaly_key", "range_m"]).ngroups)):
    found = group[group["observable"]].sort_values("focal_length_m")
    best = group.loc[group["margin"].fillna(-1).idxmax()]
    req_rows.append({"anomaly_key": key, "family_class": group["family_class"].iloc[0], "control": bool(group["control"].iloc[0]), "range_m": range_m, "confirmed_by_any": len(found) > 0,
                     "coarsest_lens": found["lens"].iloc[0] if len(found) else "", "coarsest_pixel_m": float(found["pixel_m"].iloc[0]) if len(found) else math.nan,
                     "best_lens": best["lens"], "best_margin": float(best["margin"]) if np.isfinite(best["margin"]) else math.nan, "best_pixel_m": float(best["pixel_m"])})
REQUIRED = pd.DataFrame(req_rows)
RUN.write_text(RUN.dir("tables") / "required.csv", REQUIRED.to_csv(index=False), role="table")
required_stage.done(rows=len(REQUIRED))
display(REQUIRED[REQUIRED["range_m"] == REQUIRED["range_m"].min()].round(4))
print(f"[REQUIRED] rows={len(REQUIRED)} confirmed_somewhere={int(REQUIRED.groupby('anomaly_key')['confirmed_by_any'].any().sum())} of {REQUIRED['anomaly_key'].nunique()}")

# %% [markdown]
# ## 7. Selection
#
# ### 7.1 Pre-Registered Rule
#
# Among admissible pairs, the one confirming the most non-control sites; ties to the shorter focal length, then the longer range.

# %%
# apply the pre-registered selection rule
pairs = SWEEP[~SWEEP["control"]].groupby(["lens", "range_m"], as_index=False).agg(confirmed=("observable", "sum"), focal_length_m=("focal_length_m", "first"))
pairs = pairs.sort_values(["confirmed", "focal_length_m", "range_m"], ascending=[False, True, False]).reset_index(drop=True)
SELECTED = pairs.iloc[0].to_dict()
at_selected = SWEEP[(SWEEP["lens"] == SELECTED["lens"]) & np.isclose(SWEEP["range_m"], SELECTED["range_m"]) & ~SWEEP["control"]]
FAMILY_COUNTS = at_selected.groupby("family_class", as_index=False).agg(sites=("anomaly_key", "count"), confirmed=("observable", "sum"))
never = REQUIRED[~REQUIRED["control"]].groupby("anomaly_key").agg(any_confirmed=("confirmed_by_any", "any"), best_margin=("best_margin", "max"), finest_pixel_m=("best_pixel_m", "min"))
UNCONFIRMED = never[~never["any_confirmed"]].reset_index()
SELECTED = {"lens": str(SELECTED["lens"]), "range_m": float(SELECTED["range_m"]), "confirmed": int(SELECTED["confirmed"]), "focal_length_m": float(SELECTED["focal_length_m"])}
records = lambda frame: json.loads(frame.to_json(orient="records"))  # noqa: E731
SELECTION = {"rule": "most confirmed non-control sites; ties to the shorter focal length, then the longer range", "selected": SELECTED,
             "family_counts": records(FAMILY_COUNTS), "unconfirmed_anywhere": records(UNCONFIRMED), "admissible_ranges_m": [float(r) for r in ADMISSIBLE_RANGES], "admissible_from_m": ADMISSIBLE_FROM_M,
             "lens": records(LENS_TABLE[LENS_TABLE["lens"] == SELECTED["lens"]])[0], "pairs_ranked": records(pairs.head(12))}
RUN.write_text(RUN.dir("tables") / "selection.csv", pairs.to_csv(index=False), role="table")
SELECTION_PATH = RUN.write_json(RUN.dir("reports") / "selection.json", SELECTION, role="report")
display(pairs.head(12))
display(FAMILY_COUNTS)
print(f"[SELECTION] lens={SELECTED['lens']} focal_mm={SELECTED['focal_length_m'] * 1e3:.1f} range_m={SELECTED['range_m']:g} confirmed={int(SELECTED['confirmed'])} of {at_selected['anomaly_key'].nunique()} unconfirmed_anywhere={UNCONFIRMED['anomaly_key'].tolist()} path={SELECTION_PATH}")

# %% [markdown]
# ## 8. Figures
#
# ### 8.1 Margin Matrix
#
# Every site through every lens at the selected range, coloured by margin over the pack's threshold, confirmed cells outlined.

# %%
# draw the margin matrix at the selected range
SAMPLER.set_phase("figures")
SITE_META = TRUTH_CHECK[["anomaly_key", "family_class", "characteristic_size_m", "control"]]
fig, side = tzf.margin_matrix(SWEEP, SITE_META, LENS_TABLE[LENS_TABLE["lens"].isin(SWEEP["lens"].unique())], float(SELECTED["range_m"]))
FIGURE_MATRIX = figures.publish(fig, RUN.dir("figures") / "margin_matrix.png", subject="every site against every Boson lens at the selected range, coloured by thermal change over the pack's threshold", sidecar=side, dpi=FIGURE_DPI)
print(f"[MATRIX FIGURE] {FIGURE_MATRIX}")

# %% [markdown]
# ### 8.2 Margin Against Pixel Scale
#
# The reverse engineering in one view: for the perforations and tears, how the margin grows as the thermal pixel shrinks at the selected range.

# %%
# draw margin against pixel scale for the perforations and tears
families = tuple(f for f in ("film_perforation", "membrane_or_panel_tear") if f in set(SWEEP["family_class"]))
fig, side = tzf.margin_by_pixel(SWEEP, SITE_META, float(SELECTED["range_m"]), families)
FIGURE_MARGIN = figures.publish(fig, RUN.dir("figures") / "margin_by_pixel.png", subject="thermal margin against pixel scale per perforation and tear at the selected range", sidecar=side, dpi=FIGURE_DPI)
print(f"[MARGIN FIGURE] {FIGURE_MARGIN} families={families}")

# %% [markdown]
# ### 8.3 Confirmations Against Range
#
# Confirmed sites against the common range for each lens, with the selected pair marked.

# %%
# draw confirmed counts against range per lens
fig, side = tzf.found_by_range(SWEEP, LENS_TABLE[LENS_TABLE["lens"].isin(SWEEP["lens"].unique())], ADMISSIBLE_FROM_M, {"lens": SELECTED["lens"], "range_m": float(SELECTED["range_m"]), "confirmed": int(SELECTED["confirmed"]), "focal_length_m": float(SELECTED["focal_length_m"])})
FIGURE_RANGE = figures.publish(fig, RUN.dir("figures") / "found_by_range.png", subject="confirmed sites against the common range for every lens with the selected pair", sidecar=side, dpi=FIGURE_DPI)
print(f"[RANGE FIGURE] {FIGURE_RANGE}")

# %% [markdown]
# ### 8.4 Thermal Windows
#
# The listed sites through v3's 14 mm lens and through the selected zoom at the selected range, damaged apparent temperature and change from healthy, over the same physical half-width.

# %%
# draw the wide lens beside the zoom for the listed sites
wide_lens = BASE_CFG.lens if BASE_CFG.lens in set(SWEEP["lens"]) else LENS_TABLE.sort_values("focal_length_m")["lens"].iloc[0]
sel_r = float(SELECTED["range_m"])
listed = [k for k in WINDOW_SITES if k in set(SWEEP["anomaly_key"])]
rows = []
window_stage = report.start("WINDOW FIGURES", sites=len(listed), wide=wide_lens, zoom=SELECTED["lens"], range_m=sel_r)
for key in report.track(window_stage, listed, total=len(listed)):
    pick = {name: SWEEP[(SWEEP["anomaly_key"] == key) & (SWEEP["lens"] == lens) & np.isclose(SWEEP["range_m"], sel_r)].iloc[0] for name, lens in (("wide", wide_lens), ("zoom", SELECTED["lens"]))}
    rows.append({"anomaly_key": key, "family_class": TRUTH[key]["family_class"], "characteristic_size_m": float(TRUTH[key]["characteristic_size_m"]),
                 **{name: {"file": r["window_file"], "lens": r["lens"], "focal_length_m": float(r["focal_length_m"]), "range_m": float(r["range_m"]), "margin": float(r["margin"]), "observable": bool(r["observable"])} for name, r in pick.items()}})
FIGURE_WINDOWS = []
for n in range(0, len(rows), WINDOW_ROWS):
    fig, side = tzf.thermal_windows(RUN.dir("windows"), rows[n:n + WINDOW_ROWS], WINDOW_HALF_WIDTH_M)
    FIGURE_WINDOWS.append(figures.publish(fig, RUN.dir("figures") / f"thermal_windows_{n // WINDOW_ROWS + 1}.png", subject="the wide thermal lens beside the zoom at the selected range for the listed sites", sidecar=side, dpi=FIGURE_DPI))
print(f"[WINDOW FIGURES] {FIGURE_WINDOWS} sites={listed} wide={wide_lens} zoom={SELECTED['lens']}")
window_stage.done(figures=len(FIGURE_WINDOWS))

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance
#
# The run is accepted when damage_detection_v1's poses reproduce, every site has a feasible range and every selected-range pose clears the keep-out shell, every lens row equals its catalog fact, every site has a verdict at every rung, no control is confirmed and the card's memory stayed clean. The counts and the selection are findings.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
ECC_END = ecc_snapshot("end")
ECC = pd.DataFrame([ECC_START, ECC_END])
RUN.write_text(RUN.dir("tables") / "ecc.csv", ECC.to_csv(index=False), role="table")
uncorrected_rise = int(ECC_END["ecc.errors.uncorrected.volatile.total"]) - int(ECC_START["ecc.errors.uncorrected.volatile.total"]) if ECC_START["ecc.errors.uncorrected.volatile.total"].isdigit() and ECC_END["ecc.errors.uncorrected.volatile.total"].isdigit() else None
selected_poses = SITE_POSES[np.isclose(SITE_POSES["range_to_site_m"], float(SELECTED["range_m"]))]
facts_equal = all(math.isclose(float(ast.literal_eval(FACTS.loc[r.fact, "values"])[4]) * 1e-3, r.focal_length_m) for r in LENS_TABLE.itertuples()) and (len(LENS_CHECK) == 0 or bool(LENS_CHECK["equal"].all()))
ACCEPT.record("TZ-01", "The refactored sphere pose rule reproduces every damage_detection_v1 pose", passed=bool((REPRO["offset_m"] <= POSE_REPRODUCE_TOL_M).all()) and len(REPRO) == len(SITES) * len(V1_SPHERES), measured=f"poses={len(REPRO)} worst_offset_m={REPRO['offset_m'].max():.3e} tolerance_m={POSE_REPRODUCE_TOL_M}", evidence="tables/pose_reproduction.csv")
ACCEPT.record("TZ-02", "Every site has a feasible range; every selected-range pose clears the keep-out shell with a clear line of sight", passed=bool(FEASIBILITY["feasible"].all() and selected_poses["feasible"].all() and (selected_poses["keep_out_distance_m"] > KEEP_OUT_M).all()), measured=f"admissible_from_m={ADMISSIBLE_FROM_M} selected_range_m={SELECTED['range_m']} keep_out_min_m={selected_poses['keep_out_distance_m'].min():.3f} keep_out_m={KEEP_OUT_M:.3f}", evidence="tables/feasibility.csv, stages/site_range_poses.csv")
ACCEPT.record("TZ-03", "Every lens row equals its sealed catalog fact and the sheet's lenses read the same", passed=bool(facts_equal), measured=f"lenses={len(LENS_TABLE)} sheet_compared={len(LENS_CHECK)}", evidence="tables/lenses.csv")
ACCEPT.record("TZ-04", "Every site has a verdict at every admissible rung", passed=len(SWEEP) == len(rungs) * len(SITES) and bool(SWEEP["status"].notna().all()) and bool(SWEEP["in_frame"].all()), measured=f"verdicts={len(SWEEP)} rungs={len(rungs)} sites={len(SITES)} statuses={SWEEP['status'].value_counts().to_dict()}", evidence="tables/sweep.csv")
ACCEPT.record("TZ-05", "No negative control is confirmed at any rung", passed=not bool(SWEEP.loc[SWEEP["control"], "observable"].any()), measured=f"control_verdicts={int(SWEEP['control'].sum())} confirmed={int(SWEEP.loc[SWEEP['control'], 'observable'].sum())}", evidence="tables/sweep.csv")
ACCEPT.record("TZ-06", "The granted card's uncorrected ECC count did not rise during the run", passed=uncorrected_rise == 0, measured=f"start={ECC_START['ecc.errors.uncorrected.volatile.total']} end={ECC_END['ecc.errors.uncorrected.volatile.total']} corrected_end={ECC_END['ecc.errors.corrected.volatile.total']} mode={ECC_END['ecc.mode.current']}", evidence="tables/ecc.csv")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 9.2 Compute
#
# Compute across the phases, from the sampler.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 9.3 Close-Out
#
# The selection, the counts per family, the sites no admissible pair confirms, the card's ECC state and the artifact paths a reviewer needs.

# %%
# close the run with the selection and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "verdicts": len(SWEEP), "rungs": len(rungs), "cache_hits": hits, "selection": SELECTION["selected"], "family_counts": SELECTION["family_counts"],
           "unconfirmed_anywhere": SELECTION["unconfirmed_anywhere"], "admissible_from_m": ADMISSIBLE_FROM_M, "admissible_ranges_m": ADMISSIBLE_RANGES, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts,
           "ecc": {"start": ECC_START, "end": ECC_END}, "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(FAMILY_COUNTS)
display(ECC)
print(f"[{EXPERIMENT} done] green={ACCEPT.green} lens={SELECTED['lens']} range_m={SELECTED['range_m']:g} confirmed={int(SELECTED['confirmed'])} verdicts={len(SWEEP)} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH} figures={[FIGURE_MATRIX, FIGURE_MARGIN, FIGURE_RANGE, *FIGURE_WINDOWS]}")
