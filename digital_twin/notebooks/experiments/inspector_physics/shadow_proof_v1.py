# %% [markdown]
# # Shadow Proof V1
#
# Inspector physics study, experiment `shadow_proof_v1`, task cards G1-23, G1-14 and G1-27. On the recorded shadow-side survey poses of JWST and Roman, the published v2 inspector (floods off, floods on and aimed, and under Group 3's L0 lighting state) and the v3 payload (telephoto with strobed spots, and its HDR bracket) image the same surface, the region inside the telephoto frustum. The conditions, metrics and comparisons were fixed before rendering in `research/studies/inspector_physics/protocols/shadow_proof_v1.md`. A descriptive section survey, added by the protocol's Section 7 amendment and outside the proof rule, then views each labelled part of both targets through every camera and lighting state.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Poses, Candidates & Exposures](#3-poses-candidates--exposures)
# - [4. Rendering](#4-rendering)
# - [5. Readback & Region](#5-readback--region)
# - [6. Metrics](#6-metrics)
# - [7. Paired Comparisons](#7-paired-comparisons)
# - [8. Section Survey](#8-section-survey)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness, the capture library and the inspector aiming and exposure modules.

# %%
# imports
import hashlib  # file and lighting-state digests
import json  # records and sidecars
import os  # environment knobs and attempt binding
import platform  # runtime identity
import subprocess  # the aim candidate writer
import sys  # interpreter identity
import time  # wall-clock
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays and the bootstrap
import pandas as pd  # tables
import warp as wp  # NVIDIA Warp ray casting for the section viewpoints
import yaml  # pinned datasheet values and the inspector sheet
from IPython.display import display  # dataframe display
from pxr import Usd, UsdGeom, UsdLux  # lighting-state hashes from the composed candidates

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, lampfixture, perf, renders, renderstage, report, run, telemetry  # harness
from observatory import inspector_exposure  # capture modes and the HDR merge
from observatory import section_views  # labelled triangles and section viewpoints

try:
    import cupy as cp  # device arrays for per-pixel measurements
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "shadow_proof_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The captures run as container steps inside this allocation and every per-pixel reduction runs on the same granted device.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids):
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}); run inside a shard grant")
if cp is None:
    raise RuntimeError("cupy is absent from this kernel; the per-pixel measurements of this run belong on the granted device")
xp = cp
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0], array_module=xp.__name__)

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
cp.random.seed(run.PROJECT_SEED)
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
# Every input and tunable, frozen before anything renders.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
MISSION_SCENE = Path(K("SP_MISSION_SCENE", "/data/shared/assets/digital_twin/mission_scene/versions/v3/mission_scene_v3.usda"))
V2_ENGINEERING = Path(K("SP_V2_ENGINEERING", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/engineering.json"))
V2_DESIGN = Path(K("SP_V2_DESIGN", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/design/inspector_design_v2.json"))
V3_PACKAGE = Path(K("SP_V3_PACKAGE", ""))
SELECTION_PATH = Path(K("SP_SELECTION", ""))
CANDIDATES_PATH = TEAM_ROOT / K("SP_CANDIDATES", "config/observatory/inspector_payload_candidates_v3.yaml")
SENSOR = K("SP_SENSOR", "alvium_1800_u507")
POSE_FILES = [Path(p) for p in K("SP_POSES", "").split(",") if p]
ANOMALIES_PATH = Path(K("SP_ANOMALIES", "/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3/ANOMALIES.csv"))
ANOMALY_SCENE = K("SP_ANOMALY_SCENE", "combined_full")
JWST_SCENARIO = K("SP_JWST_SCENARIO", "anomaly_v3_combined_full")
JWST_SCENARIO_USD = Path(K("SP_JWST_SCENARIO_USD", ""))
LOOK_FAMILIES = K("SP_LOOK_FAMILIES", "micrometeoroid_crater").split(",")
LOOK_MIN_SIZE_M = K("SP_LOOK_MIN_SIZE_M", 1e-4, float, units="m")
VISIBILITY_RUN = Path(K("SP_VISIBILITY_RUN", ""))
VISIBILITY_VIEW = K("SP_VISIBILITY_VIEW", "off__daylight")
G3_SCENE, G3_PROFILE, G3_LIGHTING = Path(K("SP_G3_SCENE", "")), Path(K("SP_G3_PROFILE", "")), Path(K("SP_G3_LIGHTING", ""))
NAV_MOUNT = K("SP_NAV_MOUNT", "PortNavigation")
TELE_MOUNT = K("SP_TELE_MOUNT", "PortTelephoto")
SUN_PRIM = K("SP_SUN_PRIM", "/World/Environment/Sun")
RESOLUTION_SCALE = K("SP_RESOLUTION_SCALE", 0.5, float)
TOTAL_SPP = K("SP_TOTAL_SPP", 128, int, units="samples")
SPP_PER_ITERATION = K("SP_SPP_PER_ITERATION", 128, int, units="samples")
HDR_STEP_STOPS = K("SP_HDR_STEP_STOPS", 2.0, float, units="stops")
DARK_QUANTA = K("SP_DARK_QUANTA", 1.0, float, units="quanta")
CLIP_QUANTA = K("SP_CLIP_QUANTA", 254.5, float, units="quanta")
REQUIRED_SNR = K("SP_REQUIRED_SNR", 10.0, float)
DEPTH_TOL_M = K("SP_DEPTH_TOL_M", 0.05, float, units="m")
DEPTH_TOL_FRAC = K("SP_DEPTH_TOL_FRAC", 0.01, float)
SITE_WINDOW_PX = K("SP_SITE_WINDOW_PX", 1, int, units="px")
TARGET_DARK_REDUCTION = K("SP_TARGET_DARK_REDUCTION", 0.10, float, units="fraction")
TARGET_RESOLVABLE_GAIN = K("SP_TARGET_RESOLVABLE_GAIN", 1.0, float, units="sites per pose")
BOOTSTRAP_DRAWS = K("SP_BOOTSTRAP_DRAWS", 10000, int, units="draws")
CI_LEVEL = K("SP_CI_LEVEL", 0.95, float)
SPOT_SIGNAL_MIN = K("SP_SPOT_SIGNAL_MIN", 0.01, float, units="fraction")
INSPECTOR_ROOT = K("SP_INSPECTOR_ROOT", "/World/Inspector")
ANNOTATORS = K("SP_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation,HdrColor")
CAPTURE_WORKERS = K("SP_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("SP_REQUIRED_MIB", 9000, int, units="MiB")
CAPTURE_TIMEOUT_S = K("SP_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
CACHE_ENABLED = K("SP_CACHE_ENABLED", True, config.as_bool)
THUMBNAIL_STRIDE = K("SP_THUMBNAIL_STRIDE", 2, int, units="px")
FIGURE_DPI = K("SP_FIGURE_DPI", 150, int, units="dpi")
TEST_POSES_PER_TARGET = K("SP_TEST_POSES_PER_TARGET", 1, int)
SECTIONS = {t: [c for c in K(f"SP_SECTIONS_{t.upper()}", "").split(",") if c] for t in ("jwst", "roman")}
SECTION_IGNORE = tuple(c for c in K("SP_SECTION_IGNORE", "approach_corridor,keep_out_shell,standoff_shell,mirror_survey_zone,sunshield_survey_zone,inspector_body").split(",") if c)
SECTION_SAMPLES = K("SP_SECTION_SAMPLES", 512, int, units="points")
SECTION_TEST_COUNT = K("SP_SECTION_TEST_COUNT", 1, int, units="sections per target")
SECTION_CONDITIONS = [c for c in K("SP_SECTION_CONDITIONS", "A,B,Z,C,D").split(",") if c]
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
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "stages", "renders", "gallery", "sections", "logs"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)


def srgb_to_linear(code):
    """Linear frame value of an sRGB-encoded value in [0, 1]."""
    return xp.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4)


DARK_LEVEL = DARK_QUANTA / 255.0
CLIP_LEVEL = CLIP_QUANTA / 255.0
CLIP_LINEAR = float(srgb_to_linear(xp.asarray(CLIP_LEVEL)))
DARK_LINEAR = float(srgb_to_linear(xp.asarray(DARK_LEVEL)))
print(f"[PARAMS] mode={RUN_MODE} spp={TOTAL_SPP} scale={RESOLUTION_SCALE} nav={NAV_MOUNT} tele={TELE_MOUNT} scenario={JWST_SCENARIO} launch_f_number={EXPOSURE_F_NUMBER} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS thresholds] dark_level={DARK_LEVEL:.5f} (linear {DARK_LINEAR:.6f}) clip_level={CLIP_LEVEL:.5f} (linear {CLIP_LINEAR:.5f}) required_snr={REQUIRED_SNR} depth_tol={DEPTH_TOL_M}+{DEPTH_TOL_FRAC}*range bootstrap={BOOTSTRAP_DRAWS} ci={CI_LEVEL} hdr_step_stops={HDR_STEP_STOPS} required_mib={REQUIRED_MIB}")

# %% [markdown]
# ## 3. Poses, Candidates & Exposures
#
# ### 3.1 Inputs
#
# Every input file is hashed before use: the poses with their manifests, the scene, both inspector records, the payload selection, the pinned sensor values, the damage table and Group 3's three files.

# %%
# hash every input and read the poses, the sensor and the damage sites
SAMPLER.set_phase("inputs")
manifests = [p.with_name(p.stem + ".manifest.json") for p in POSE_FILES]
V3_ENGINEERING_PATH, V3_ASSET, V3_SHEET = V3_PACKAGE / "engineering_v3.json", V3_PACKAGE / "inspector_microsat_v3.usda", V3_PACKAGE / "inspector_spec_v1_2.yaml"
VISIBILITY_FILES = sorted((VISIBILITY_RUN / "jwst").glob(f"*__{VISIBILITY_VIEW}.sidecar.json")) + sorted((VISIBILITY_RUN / "jwst").glob(f"*__{VISIBILITY_VIEW}__distance_to_camera.npy"))
INPUT_FILES = [MISSION_SCENE, JWST_SCENARIO_USD, *VISIBILITY_FILES, V2_ENGINEERING, V2_DESIGN, V3_ENGINEERING_PATH, V3_ASSET, V3_SHEET, SELECTION_PATH, CANDIDATES_PATH, ANOMALIES_PATH, G3_SCENE, G3_PROFILE, G3_LIGHTING, *POSE_FILES, *manifests]
INPUTS = pd.DataFrame([{"file": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in INPUT_FILES])
RUN.write_text(RUN.dir("tables") / "inputs.csv", INPUTS.to_csv(index=False), role="table")
POSES = pd.concat([pd.read_csv(p) for p in POSE_FILES], ignore_index=True)
if RUN_MODE == "test":
    POSES = POSES.groupby("target", group_keys=False).head(TEST_POSES_PER_TARGET).reset_index(drop=True)
POSE_MANIFESTS = {json.loads(m.read_text(encoding="utf-8"))["target"]: json.loads(m.read_text(encoding="utf-8")) for m in manifests}
SENSOR_VALUES = yaml.safe_load(CANDIDATES_PATH.read_text(encoding="utf-8"))["documents"][SENSOR]["values"]
FULL_WELL_E, DARK_NOISE_E = float(SENSOR_VALUES["full_well_e"]["value"]), float(SENSOR_VALUES["dark_noise_e"]["value"])
RESOLVABLE_PX = float(yaml.safe_load(V3_SHEET.read_text(encoding="utf-8"))["observability"]["resolvable_pixels"]["value"])
SITES = pd.read_csv(ANOMALIES_PATH)
SITES = SITES[(SITES["scene"] == ANOMALY_SCENE)].copy()
site_stage = report.start("SITE COLUMNS", columns=4)
for c in report.track(site_stage, ["x_m", "y_m", "z_m", "characteristic_size_m"], total=4):
    SITES[c] = pd.to_numeric(SITES[c], errors="coerce")
site_stage.done("MEASURED", rows=len(SITES))
SITES = SITES.dropna(subset=["x_m", "y_m", "z_m", "characteristic_size_m"]).reset_index(drop=True)
display(INPUTS)
display(SITES[["anomaly_key", "family_class", "location", "characteristic_size_m", "x_m", "y_m", "z_m"]])
print(f"[INPUTS] files={len(INPUTS)} poses={len(POSES)} targets={sorted(POSES['target'].unique())} sites_with_coordinates={len(SITES)} families={SITES['family_class'].value_counts().to_dict()} full_well_e={FULL_WELL_E} dark_noise_e={DARK_NOISE_E} resolvable_px={RESOLVABLE_PX}")

# %% [markdown]
# ### 3.2 Pointing
#
# Each JWST pose points at the centroid of the authored sites of the declared families above the size floor that the navigation frame of the same pose in the v2 baseline run sees, inside its frame and at its depth, so the damage the pose can see sits inside the telephoto field; a pose that sees none, and every Roman pose, keeps the bound centre.

# %%
# set each pose's look-at point from the sites its baseline navigation frame sees
look_sites = SITES[SITES["family_class"].isin(LOOK_FAMILIES) & (SITES["characteristic_size_m"] >= LOOK_MIN_SIZE_M)].reset_index(drop=True)
if look_sites.empty:
    raise RuntimeError(f"no {LOOK_FAMILIES} site of {ANOMALY_SCENE} is at least {LOOK_MIN_SIZE_M} m")
pointing_rows = []
pointing_stage = report.start("POINTING", poses=int((POSES["target"] == "jwst").sum()), sites=len(look_sites), run=VISIBILITY_RUN)
for i in report.track(pointing_stage, list(POSES.index[POSES["target"] == "jwst"]), total=int((POSES["target"] == "jwst").sum())):
    pose = POSES.at[i, "pose"]
    base = renders.load_view(VISIBILITY_RUN / "jwst", f"{pose}__{VISIBILITY_VIEW}")
    m, k = np.asarray(base["sidecar"]["camera_to_world"], dtype=float), base["sidecar"]["camera_intrinsics"]
    depth = np.asarray(base["arrays"]["distance_to_camera"], dtype=float)
    points = look_sites[["x_m", "y_m", "z_m"]].to_numpy(dtype=float)
    local = (points - m[3, :3]) @ m[:3, :3].T
    z = np.where(local[:, 2] < 0, -local[:, 2], np.nan)
    u, v = k["cx"] + k["fx"] * local[:, 0] / z, k["cy"] - k["fy"] * local[:, 1] / z
    rng = np.linalg.norm(points - m[3, :3], axis=1)
    inside = np.isfinite(z) & (u >= 0) & (u < k["width"]) & (v >= 0) & (v < k["height"])
    seen = np.zeros(len(points), dtype=bool)
    seen[inside] = np.abs(depth[v[inside].astype(int), u[inside].astype(int)] - rng[inside]) <= DEPTH_TOL_M + DEPTH_TOL_FRAC * rng[inside]
    if seen.any():
        POSES.loc[i, ["look_x_m", "look_y_m", "look_z_m"]] = points[seen].mean(axis=0)
    pointing_rows.append({"pose": pose, "sites_seen": ";".join(look_sites.loc[seen, "anomaly_key"]), "count": int(seen.sum()), "look_at": [round(float(c), 4) for c in POSES.loc[i, ["look_x_m", "look_y_m", "look_z_m"]]], "basis": "centroid of seen sites" if seen.any() else "bound centre"})
POINTING = pd.DataFrame(pointing_rows)
RUN.write_text(RUN.dir("tables") / "pointing.csv", POINTING.to_csv(index=False), role="table")
pointing_stage.done("MEASURED", poses_on_damage=int((POINTING["count"] > 0).sum()), sites_seen=int(POINTING["count"].sum()))
display(POINTING)
POSES["range_to_look_m"] = np.linalg.norm(POSES[["x_m", "y_m", "z_m"]].to_numpy() - POSES[["look_x_m", "look_y_m", "look_z_m"]].to_numpy(), axis=1)
pose_subset = RUN.dir("stages") / "poses_rendered.csv"
POSES.to_csv(pose_subset, index=False)
display(POSES[["pose", "target", "preset", "time_s", "range_m", "range_to_look_m", "sun_angle_deg", "look_x_m", "look_y_m", "look_z_m"]])
print(f"[POINTING] poses={len(POSES)} on_damage={int((POINTING['count'] > 0).sum())} range_to_look_m={POSES['range_to_look_m'].round(2).tolist()}")

# %% [markdown]
# ### 3.3 Aim Candidates
#
# The v2 candidate puts the navigation camera on the look-at point and carries Group 3's L0 lighting state as a variant; the v3 candidate references the v3 build and puts the port telephoto on the same point. Both are verified on the composed stage.

# %%
# write both aim candidates and read their receipts
CANDIDATES, RECEIPTS = {}, {}
aim_stage = report.start("AIM", candidates=2, poses=len(POSES))
specs = {"v2": ["--engineering", str(V2_ENGINEERING), "--camera-mount", NAV_MOUNT, "--group3-scene", str(G3_SCENE), "--group3-profile", str(G3_PROFILE), "--group3-lighting", str(G3_LIGHTING)],
         "v3": ["--engineering", str(V3_ENGINEERING_PATH), "--camera-mount", TELE_MOUNT, "--inspector-asset", str(V3_ASSET)]}
for name, extra in report.track(aim_stage, list(specs.items()), total=len(specs)):
    CANDIDATES[name] = RUN.dir("stages") / f"mission_scene_v3_{name}_candidate.usda"
    receipt_path = RUN.dir("stages") / f"aim_{name}_receipt.json"
    command = [sys.executable, str(TEAM_ROOT / "tools" / "observatory" / "mission_scene_aim_candidate.py"), "--mission-scene", str(MISSION_SCENE), "--scenario", f"{JWST_SCENARIO}={JWST_SCENARIO_USD}", *extra, "--poses", str(pose_subset), "--out", str(CANDIDATES[name]), "--receipt", str(receipt_path)]
    completed = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(TEAM_ROOT / "src")}, check=False)
    print(f"[AIM {name}] {completed.stdout.strip().splitlines()[-1] if completed.stdout else ''}")
    if completed.returncode != 0:
        raise RuntimeError(f"aim candidate {name} refused: {completed.stderr.strip()[-2000:]}")
    RECEIPTS[name] = json.loads(receipt_path.read_text(encoding="utf-8"))
    RUN.register(CANDIDATES[name], role="usd")
    RUN.register(receipt_path, role="report")
aim_stage.done("MEASURED", worst_error_deg={k: v["worst_error_deg"] for k, v in RECEIPTS.items()}, spots=len(RECEIPTS["v3"]["spot_lights"]), group3_fills=RECEIPTS["v2"]["group3_l0"]["fills"], group3_lamp_lm=RECEIPTS["v2"]["group3_l0"]["lamp_power_lm"])
display(pd.DataFrame([{"candidate": k, "pose": r["pose"], "camera_error_deg": r["camera"]["boresight_error_deg"], "lamp_error_max_deg": max(l["error_deg"] for l in r["lamps"]), "range_m": r["camera"]["range_m"]} for k, v in RECEIPTS.items() for r in v["records"]]))

# %% [markdown]
# ### 3.4 Exposures
#
# The navigation daylight and shadow settings come from the v2 camera record and floodlight requirement; the telephoto's shadow exposure is the strobe pulse at its widest aperture, its daylight exposure the navigation daylight's exposure value at that aperture, and the bracket spans the two in equal steps no wider than the declared spacing.

# %%
# derive every capture setting and its equivalent time at the launch f-number
ENG_V2 = json.loads(V2_ENGINEERING.read_text(encoding="utf-8"))
ENG_V3 = json.loads(V3_ENGINEERING_PATH.read_text(encoding="utf-8"))
SELECTION = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
TELE = next(c for c in ENG_V3["payload_v3"]["cameras"] if c["name"] == TELE_MOUNT)
SCENE_STAGE = Usd.Stage.Open(str(MISSION_SCENE))
SUN_LUX = float(SCENE_STAGE.GetPrimAtPath(SUN_PRIM).GetAttribute("inputs:intensity").Get())
MODES = inspector_exposure.capture_modes(ENG_V2["camera"], json.loads(V2_DESIGN.read_text(encoding="utf-8")), SUN_LUX, hdr_step_stops=HDR_STEP_STOPS)
tele_f = float(TELE["f_number"])
tele_shadow_s = float(SELECTION["spot"]["pulse_s"])
tele_day_s = inspector_exposure.equivalent_time(MODES["daylight"]["exposure_s"], MODES["daylight"]["f_number"], tele_f)
span = np.log2(tele_shadow_s / tele_day_s)
steps = max(1, int(np.ceil(span / HDR_STEP_STOPS)))
BRACKET = [tele_day_s * 2.0 ** (span * k / steps) for k in range(steps + 1)]
SETTINGS = {"nav_daylight": (MODES["daylight"]["exposure_s"], MODES["daylight"]["f_number"]), "nav_shadow": (MODES["shadow"]["exposure_s"], MODES["shadow"]["f_number"]), "tele_strobe": (tele_shadow_s, tele_f), **{f"tele_bracket_{k}": (t, tele_f) for k, t in enumerate(BRACKET[:-1])}}
EXPOSURES = pd.DataFrame([{"setting": k, "exposure_s": t, "f_number": f, "ev": inspector_exposure.exposure_value(t, f, MODES["daylight"]["iso"]), "equivalent_s_at_launch": inspector_exposure.equivalent_time(t, f, EXPOSURE_F_NUMBER)} for k, (t, f) in SETTINGS.items()])
EQ = EXPOSURES.set_index("setting")["equivalent_s_at_launch"].to_dict()
RUN.write_text(RUN.dir("tables") / "exposures.csv", EXPOSURES.to_csv(index=False), role="table")
display(EXPOSURES)
print(f"[EXPOSURES] sun_lux={SUN_LUX:.1f} tele_f={tele_f} strobe_s={tele_shadow_s:.5f} tele_daylight_s={tele_day_s:.5f} bracket_stops={span:.3f} bracket_frames={len(BRACKET)} step_stops={span / steps:.3f}")

# %% [markdown]
# ### 3.5 Views
#
# Each target renders two launches, one per candidate. Each launch leads with a sunlit reference from the Sun's side on the navigation optics, so the exposure probe reads a lit frame; then every pose renders its conditions: A, B and F on the v2 candidate; C and the bracket frames of D on the v3 candidate.

# %%
# lay out the views of every launch
WIDTH = int(round(ENG_V2["camera"]["resolution_pixels"][0] * RESOLUTION_SCALE))
HEIGHT = int(round(ENG_V2["camera"]["resolution_pixels"][1] * RESOLUTION_SCALE))
CLEARANCE_M = float(ENG_V2["camera"]["entrance_pupil_clearance_m"]["value"])
OPTICS = {"v2": {"focal_mm": ENG_V2["camera"]["focal_length_m"] * 1e3, "pitch_m": ENG_V2["camera"]["pixel_pitch_m"], "px": ENG_V2["camera"]["resolution_pixels"]},
          "v3": {"focal_mm": TELE["focal_length_m"] * 1e3, "pitch_m": TELE["pixel_pitch_m"], "px": TELE["resolution_pixels"]}}
for o in OPTICS.values():
    o.update({"aperture_h_mm": o["px"][0] * o["pitch_m"] * 1e3, "aperture_v_mm": o["px"][1] * o["pitch_m"] * 1e3, "ifov_native_rad": o["pitch_m"] / (o["focal_mm"] * 1e-3), "ifov_render_rad": o["pitch_m"] / RESOLUTION_SCALE / (o["focal_mm"] * 1e-3)})
CONDITIONS = {"A": ("v2", {"lamps": "off", "lighting_state": "published"}, "nav_daylight"), "B": ("v2", {"lamps": "on", "lighting_state": "published"}, "nav_shadow"), "F": ("v2", {"lamps": "group3_l0", "lighting_state": "group3_l0"}, "nav_daylight"),
              "C": ("v3", {"lamps": "off", "spots": "on"}, "tele_strobe"), **{f"D{k}": ("v3", {"lamps": "off", "spots": "on"}, f"tele_bracket_{k}") for k in range(len(BRACKET) - 1)}}
POSE_OF = {name: {r["pose"]: r for r in RECEIPTS[name]["records"]} for name in RECEIPTS}


def selections(target: str, preset: str, name: str, chosen: dict) -> list:
    """Auxiliary variant selections of one view, nested sets after the set that introduces them."""
    aux = [{"prim": "/World", "set": "target", "selection": target}]
    if target == "jwst":
        aux.append({"prim": "/World", "set": "scenario", "selection": JWST_SCENARIO})
    aux.append({"prim": "/World/Environment", "set": "lighting", "selection": preset})
    if name == "v2":
        aux.append({"prim": "/World/Environment", "set": "lighting_state", "selection": chosen.get("lighting_state", "published")})
    aux.append({"prim": INSPECTOR_ROOT, "set": "lamps", "selection": chosen["lamps"]})
    if name == "v3":
        aux.append({"prim": INSPECTOR_ROOT, "set": "spots", "selection": chosen.get("spots", "off")})
    return aux


VIEWS = {}
views_stage = report.start("VIEWS", poses=len(POSES), conditions=len(CONDITIONS))
for target in POSES["target"].unique():
    manifest = POSE_MANIFESTS[target]
    centre, toward = np.asarray(manifest["target_centre"]), np.asarray(manifest["toward_sun"])
    reach = float(POSES[POSES["target"] == target]["range_m"].mean())
    preset = POSES[POSES["target"] == target]["preset"].iloc[0]
    for name in ("v2", "v3"):
        VIEWS[f"{target}_{name}"] = [{"name": f"{target}__sunlit_reference_{name}", "position": (centre + reach * toward).tolist(), "look_at": centre.tolist(), "up": [1.0, 0.0, 0.0] if abs(toward[2]) > 0.9 else [0.0, 0.0, 1.0], "exposure_time_s": EQ["nav_daylight"],
                                      "focal_length_mm": OPTICS["v2"]["focal_mm"], "horizontal_aperture_mm": OPTICS["v2"]["aperture_h_mm"], "vertical_aperture_mm": OPTICS["v2"]["aperture_v_mm"], "variant": {"set": "inspector_pose", "selection": RECEIPTS[name]["default_variant"]},
                                      "auxiliary_variants": selections(target, preset, name, {"lamps": "off"}), "require_semantic_classes": 1}]
for row in report.track(views_stage, list(POSES.itertuples()), total=len(POSES)):
    for cond, (name, chosen, setting) in CONDITIONS.items():
        record = POSE_OF[name][row.pose]
        eye = np.asarray(record["camera"]["eye"]) + CLEARANCE_M * np.asarray(record["camera"]["boresight"])
        VIEWS[f"{row.target}_{name}"].append({"name": f"{row.pose}__{cond}", "position": eye.tolist(), "look_at": record["look_at"], "up": record["camera"]["up"], "exposure_time_s": EQ[setting], "focal_length_mm": OPTICS[name]["focal_mm"],
                                               "horizontal_aperture_mm": OPTICS[name]["aperture_h_mm"], "vertical_aperture_mm": OPTICS[name]["aperture_v_mm"], "variant": {"set": "inspector_pose", "selection": row.pose},
                                               "auxiliary_variants": selections(row.target, row.preset, name, chosen), "require_semantic_classes": 1})
VIEW_PLAN = pd.DataFrame([{"launch": t, "view": v["name"], "exposure_time_s": v["exposure_time_s"], "focal_mm": v["focal_length_mm"], "selections": {a["set"]: a["selection"] for a in v["auxiliary_variants"]}} for t, vs in VIEWS.items() for v in vs])
RUN.write_text(RUN.dir("tables") / "view_plan.csv", VIEW_PLAN.to_csv(index=False), role="table")
views_stage.done("MEASURED", views=len(VIEW_PLAN), launches=len(VIEWS), frame=f"{WIDTH}x{HEIGHT}")
print(f"[VIEWS] views={len(VIEW_PLAN)} per_launch={ {k: len(v) for k, v in VIEWS.items()} } clearance_m={CLEARANCE_M} optics={ {k: (v['focal_mm'], round(v['ifov_native_rad'] * 1e6, 2)) for k, v in OPTICS.items()} }")

# %% [markdown]
# ### 3.6 Lighting States
#
# Every view's composed lights are hashed on the candidate it renders: visibility, intensity, photometric power, exposure, colour and world transform of every light. The hash separates the condition lighting states and travels with each frame.

# %%
# hash the composed lighting state of every view
LIGHT_ATTRS = ("inputs:intensity", "photometric:power", "inputs:exposure", "inputs:color", "inputs:angle", "inputs:shaping:cone:angle", "inputs:shaping:cone:softness")
hash_rows = []
hash_stage = report.start("LIGHTS", views=len(VIEW_PLAN))
stages = {name: Usd.Stage.Open(str(path)) for name, path in CANDIDATES.items()}
for stage_ in stages.values():
    stage_.SetEditTarget(stage_.GetSessionLayer())
for launch, views in VIEWS.items():
    name = launch.rsplit("_", 1)[1]
    stage_ = stages[name]
    for view in report.track(hash_stage, views, total=len(views)):
        stage_.GetPrimAtPath(INSPECTOR_ROOT).GetVariantSet("inspector_pose").SetVariantSelection(view["variant"]["selection"])
        for aux in view["auxiliary_variants"]:
            stage_.GetPrimAtPath(aux["prim"]).GetVariantSet(aux["set"]).SetVariantSelection(aux["selection"])
        cache_ = UsdGeom.XformCache()
        lights = []
        for prim in stage_.Traverse():
            if not prim.HasAPI(UsdLux.LightAPI):
                continue
            visible = UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
            values = [str(prim.GetAttribute(a).Get()) if prim.GetAttribute(a) else "absent" for a in LIGHT_ATTRS]
            matrix = np.asarray(cache_.GetLocalToWorldTransform(prim)).round(6).tolist()
            lights.append([str(prim.GetPath()), visible, values, matrix])
        digest = hashlib.sha256(json.dumps(lights, sort_keys=True).encode()).hexdigest()
        hash_rows.append({"launch": launch, "view": view["name"], "lights": len(lights), "visible_lights": sum(1 for l in lights if l[1]), "lighting_state_sha256": digest})
LIGHT_HASH = pd.DataFrame(hash_rows)
RUN.write_text(RUN.dir("tables") / "lighting_state.csv", LIGHT_HASH.to_csv(index=False), role="table")
hash_stage.done("MEASURED", views=len(LIGHT_HASH), distinct=LIGHT_HASH["lighting_state_sha256"].nunique())
display(LIGHT_HASH.head(12))

# %% [markdown]
# ## 4. Rendering
#
# ### 4.1 Admission & Requests
#
# One Kit launch per target and candidate renders every view of it; the denoiser stays off and the sample count is the published validation contract.

# %%
# assert the grant and build one capture request per launch
print(f"[REQUEST before] launches={len(VIEWS)} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib} cache={CACHE_ENABLED}")
allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} mission-scene captures at {WIDTH}x{HEIGHT}")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
accumulate = ["--accumulate-total"] if TOTAL_SPP > SPP_PER_ITERATION else []
REQUESTS = {}
request_stage = report.start("REQUESTS", launches=len(VIEWS))
for launch, views in report.track(request_stage, list(VIEWS.items()), total=len(VIEWS)):
    REQUESTS[launch] = {"name": f"shadow_proof_{launch}", "stage_path": CANDIDATES[launch.rsplit("_", 1)[1]], "views": views, "out_dir": RUN.dir("renders") / launch, "log_path": RUN.dir("logs") / f"capture_{launch}.log",
                        "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": dict(K.values()), "exposure_mode": "fixed", "exposure_time_s": float(views[0]["exposure_time_s"]), "calibration_view": views[0]["name"],
                        "annotators": ANNOTATORS, "require_semantic_classes": 1, "timeout_s": CAPTURE_TIMEOUT_S, "cache": CACHE, "extra_flags": ["--variant-prim", INSPECTOR_ROOT, "--no-fail-on-saturated", *accumulate]}
request_stage.done("MEASURED", launches=len(REQUESTS))
print(f"[REQUEST] launches={len(REQUESTS)} views={sum(len(r['views']) for r in REQUESTS.values())} spp={TOTAL_SPP} accumulate={bool(accumulate)}")

# %% [markdown]
# ### 4.2 Path-Traced Captures
#
# The launches run as in-allocation container steps, as many at once as the measured worker count.

# %%
# render every launch
SAMPLER.set_phase("capture")
CAPTURE_STARTED = time.perf_counter()
RESULTS = renderstage.capture_many(REQUESTS, workers=CAPTURE_WORKERS)
CAPTURE_ELAPSED_S = time.perf_counter() - CAPTURE_STARTED
LAUNCH = pd.DataFrame([{"launch": t, "status": r.status, "views": r.report.get("views", 0), "seconds": round(r.elapsed_s, 1), "cache_key": r.cache_key[:16]} for t, r in RESULTS.items()])
display(LAUNCH)
print(f"[CAPTURE] launches={len(RESULTS)} ok={sum(r.ok for r in RESULTS.values())} elapsed_s={CAPTURE_ELAPSED_S:.1f}")
failed = {t: r.reason for t, r in RESULTS.items() if not r.ok}
if failed:
    raise RuntimeError(f"captures did not complete: {failed}")

# %% [markdown]
# ## 5. Readback & Region
#
# ### 5.1 Frames
#
# Every frame is read back with its sidecar; the linear frame value, the labelled target surface without the inspector's own pixels, and the depth stay on the device.

# %%
# read every frame onto the device
SAMPLER.set_phase("readback")
LUMA_W = xp.asarray(np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))


def read_view(out_dir: Path, view: dict, launch: str) -> tuple[dict, dict]:
    """One frame on the device (luma code, linear value, colour, depth, labelled target surface without the inspector, semantic classes) and its readback row."""
    loaded = renders.load_view(out_dir, view["name"])
    side = loaded["sidecar"]
    labels = (loaded["labels"] or {}).get("annotators") or {}
    code = xp.asarray(loaded["arrays"]["rgb"])[..., :3].astype(xp.float32) / 255.0
    depth = xp.asarray(loaded["arrays"]["distance_to_camera"]).astype(xp.float64)
    classes = {int(i): e.get("class", "") for i, e in labels["semantic_segmentation"]["idToLabels"].items()}
    background = [i for i, c in classes.items() if c in ("BACKGROUND", "UNLABELLED")]
    own = [int(i) for i, p in labels["instance_segmentation"]["idToLabels"].items() if str(p).startswith(INSPECTOR_ROOT)]
    inspector = xp.isin(xp.asarray(loaded["arrays"]["instance_segmentation"]), xp.asarray(own)) if own else xp.zeros(depth.shape, dtype=bool)
    semantic = xp.asarray(loaded["arrays"]["semantic_segmentation"])
    subject = ~xp.isin(semantic, xp.asarray(background)) & xp.isfinite(depth) & (depth > 0) & ~inspector
    frame = {"code": code @ LUMA_W, "linear": srgb_to_linear(code) @ LUMA_W, "rgb": code, "depth": depth, "subject": subject, "semantic": semantic, "classes": classes, "c2w": np.asarray(side["camera_to_world"], dtype=np.float64), "intr": side["camera_intrinsics"], "exposure_s": float(side["exposure"]["exposure_time_s"])}
    aux = {a["prim"] + ":" + a["set"]: a["selection"] for a in side.get("auxiliary_variants", [])}
    row = {"launch": launch, "view": view["name"], "renderer": side["renderer"], "effective_spp": int(side["accumulation"]["effective_spp"]), "exposure_time_s": float(side["exposure"]["exposure_time_s"]), "focal_mm": float(side["focal_length_mm"]),
           "pose_ok": bool(np.allclose(side.get("position"), view["position"], atol=1e-6) and np.allclose(side.get("look_at"), view["look_at"], atol=1e-6)), "variants_ok": side.get("variant") == view["variant"] and aux == {a["prim"] + ":" + a["set"]: a["selection"] for a in view["auxiliary_variants"]},
           "subject_fraction": float(subject.mean()), "inspector_fraction": float(inspector.mean()), "render_s": float(side["timing"]["render_s"])}
    return frame, row


FRAMES, rows = {}, []
stage = report.start("READBACK", views=len(VIEW_PLAN), device=GRANTED.device_uuids[0])
for launch, views in VIEWS.items():
    for view in report.track(stage, views, total=len(views)):
        FRAMES[view["name"]], row = read_view(RESULTS[launch].out_dir, view, launch)
        rows.append(row)
    stage.step(launch=launch, frames=sum(1 for r in rows if r["launch"] == launch))
ALL_FRAMES = pd.DataFrame(rows).merge(LIGHT_HASH[["view", "lighting_state_sha256"]], on="view", how="left")
RUN.write_text(RUN.dir("tables") / "frames.csv", ALL_FRAMES.to_csv(index=False), role="table")
stage.done("MEASURED", frames=len(ALL_FRAMES), path_traced=int((ALL_FRAMES["renderer"] == "PathTracing").sum()), spp=sorted(ALL_FRAMES["effective_spp"].unique().tolist()))
display(ALL_FRAMES.groupby("launch", as_index=False).agg(frames=("view", "count"), subject_min=("subject_fraction", "min"), inspector_max=("inspector_fraction", "max"), render_s=("render_s", "sum")))

# %% [markdown]
# ### 5.2 Telephoto Region
#
# On each pose the navigation frame's labelled points are projected into the telephoto camera; the region is the points inside its frame whose range agrees with the telephoto's own depth there.


# %%
# project the navigation surface into the telephoto camera on the device
def project(points, c2w, intr):
    """Pixel coordinates, range and in-front flag of world points in a sidecar camera (row-vector camera-to-world)."""
    m = xp.asarray(c2w)
    local = (points - m[3, :3]) @ m[:3, :3].T
    front = local[..., 2] < 0
    z = xp.where(front, -local[..., 2], 1.0)
    u = intr["cx"] + intr["fx"] * local[..., 0] / z
    v = intr["cy"] - intr["fy"] * local[..., 1] / z
    return u, v, xp.linalg.norm(points - m[3, :3], axis=-1), front


def inside_and_visible(u, v, rng, front, frame):
    """Pixels inside a frame whose depth buffer agrees with the given range."""
    h, w = frame["depth"].shape
    ui, vi = xp.floor(u).astype(xp.int64), xp.floor(v).astype(xp.int64)
    inside = front & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    uc, vc = xp.clip(ui, 0, w - 1), xp.clip(vi, 0, h - 1)
    agree = xp.abs(frame["depth"][vc, uc] - rng) <= DEPTH_TOL_M + DEPTH_TOL_FRAC * rng
    return inside & agree & frame["subject"][vc, uc], uc, vc


REGION, region_rows = {}, []
region_stage = report.start("REGION", poses=len(POSES))
for row in report.track(region_stage, list(POSES.itertuples()), total=len(POSES)):
    nav, tele = FRAMES[f"{row.pose}__A"], FRAMES[f"{row.pose}__C"]
    points = lampfixture.backproject(nav["depth"], nav["c2w"], nav["intr"], xp=xp)
    u, v, rng, front = project(points, tele["c2w"], tele["intr"])
    shared, _, _ = inside_and_visible(u, v, rng, front, tele)
    REGION[row.pose] = {"nav": nav["subject"] & shared, "tele": tele["subject"]}
    n_nav, n_tele = int(REGION[row.pose]["nav"].sum()), int(REGION[row.pose]["tele"].sum())
    region_rows.append({"target": row.target, "pose": row.pose, "nav_region_px": n_nav, "tele_region_px": n_tele, "nav_subject_px": int(nav["subject"].sum()), "tele_px_per_nav_px": n_tele / max(n_nav, 1)})
REGIONS = pd.DataFrame(region_rows)
RUN.write_text(RUN.dir("tables") / "regions.csv", REGIONS.to_csv(index=False), role="table")
display(REGIONS)
region_stage.done("MEASURED", nav_region_px_min=int(REGIONS["nav_region_px"].min()), tele_region_px_min=int(REGIONS["tele_region_px"].min()), tele_px_per_nav_px_median=float(REGIONS["tele_px_per_nav_px"].median()))

# %% [markdown]
# ## 6. Metrics
#
# ### 6.1 Dark Fraction, SNR & GSD
#
# Per pose and condition over the region. The SNR takes the linear frame value as a share of the full well, with shot noise and the datasheet's temporal dark noise; D's dark pixels are those no bracket frame measures, and its SNR per pixel is the best unclipped frame's.


# %%
# score every condition of every pose on its region
def snr_of(linear):
    """Shot- and dark-noise SNR of a linear frame value taken as a share of the full well."""
    signal = xp.clip(linear, 0.0, None) * FULL_WELL_E
    return signal / xp.sqrt(signal + DARK_NOISE_E**2)


def d_stack(pose):
    """The bracket frames of D with C last, in exposure order."""
    names = [f"{pose}__D{k}" for k in range(len(BRACKET) - 1)] + [f"{pose}__C"]
    return [FRAMES[n] for n in names]


def condition_maps(pose, cond, conditions=None):
    """Lit mask, SNR map and camera of one condition."""
    if cond == "D":
        stack = d_stack(pose)
        lit = xp.zeros_like(stack[0]["code"], dtype=bool)
        best = xp.zeros_like(stack[0]["linear"])
        for frame in stack:
            lit |= frame["code"] >= DARK_LEVEL
            best = xp.where(frame["linear"] < CLIP_LINEAR, xp.maximum(best, snr_of(frame["linear"])), best)
        return lit, best, "v3"
    frame = FRAMES[f"{pose}__{cond}"]
    return frame["code"] >= DARK_LEVEL, snr_of(frame["linear"]), (conditions or CONDITIONS)[cond][0]


SCORED_CONDITIONS = ["A", "B", "F", "C", "D"]
metric_rows = []
metric_stage = report.start("METRICS", poses=len(POSES), conditions=len(SCORED_CONDITIONS))
for row in report.track(metric_stage, list(POSES.itertuples()), total=len(POSES)):
    for cond in SCORED_CONDITIONS:
        lit, snr, camera = condition_maps(row.pose, cond)
        mask = REGION[row.pose]["nav" if camera == "v2" else "tele"]
        frame = FRAMES[f"{row.pose}__{'A' if camera == 'v2' else 'C'}"]
        gsd = frame["depth"][mask] * OPTICS[camera]["ifov_native_rad"]
        clipped = ((d_stack(row.pose)[0]["code"] >= CLIP_LEVEL) if cond == "D" else (FRAMES[f"{row.pose}__{cond}"]["code"] >= CLIP_LEVEL))[mask]
        metric_rows.append({"target": row.target, "pose": row.pose, "condition": cond, "camera": camera, "region_px": int(mask.sum()), "dark_fraction": float((~lit[mask]).mean()), "snr_median": float(xp.median(snr[mask])),
                            "snr_ok_fraction": float((snr[mask] >= REQUIRED_SNR).mean()), "gsd_median_mm": float(xp.median(gsd)) * 1e3, "clipped_fraction": float(clipped.mean())})
METRICS = pd.DataFrame(metric_rows)
RUN.write_text(RUN.dir("tables") / "metrics.csv", METRICS.to_csv(index=False), role="table")
metric_stage.done("MEASURED", rows=len(METRICS))
display(METRICS.groupby(["target", "condition"], as_index=False)[["dark_fraction", "snr_median", "snr_ok_fraction", "gsd_median_mm", "clipped_fraction"]].mean())

# %% [markdown]
# ### 6.2 Damage Resolvability
#
# Every authored JWST site with coordinates and a size is scored on every pose and condition: inside the frame, at the depth buffer, lit with the SNR floor met in its window, and at least the sheet's resolvable pixel count across at the native GSD. The longest range at which each camera resolves each site follows from its size alone.

# %%
# score the authored damage sites on the JWST frames
site_rows = []
jwst_poses = POSES[POSES["target"] == "jwst"]
site_points = xp.asarray(SITES[["x_m", "y_m", "z_m"]].to_numpy(dtype=np.float64))
sizes = xp.asarray(SITES["characteristic_size_m"].to_numpy(dtype=np.float64))
site_stage = report.start("SITES", poses=len(jwst_poses), sites=len(SITES))
for row in report.track(site_stage, list(jwst_poses.itertuples()), total=len(jwst_poses)):
    for cond in SCORED_CONDITIONS:
        lit, snr, camera = condition_maps(row.pose, cond)
        frame = FRAMES[f"{row.pose}__{'A' if camera == 'v2' else 'C'}"]
        u, v, rng, front = project(site_points, frame["c2w"], frame["intr"])
        visible, uc, vc = inside_and_visible(u, v, rng, front, frame)
        h, w = lit.shape
        lit_ok = xp.zeros(len(SITES), dtype=bool)
        for du in range(-SITE_WINDOW_PX, SITE_WINDOW_PX + 1):
            for dv in range(-SITE_WINDOW_PX, SITE_WINDOW_PX + 1):
                uu, vv = xp.clip(uc + du, 0, w - 1), xp.clip(vc + dv, 0, h - 1)
                lit_ok |= lit[vv, uu] & (snr[vv, uu] >= REQUIRED_SNR)
        resolved = cp.asnumpy(sizes >= RESOLVABLE_PX * rng * OPTICS[camera]["ifov_native_rad"])
        inside = cp.asnumpy(front & (u >= 0) & (u < w) & (v >= 0) & (v < h))
        visible, lit_ok, rng = cp.asnumpy(visible), cp.asnumpy(lit_ok), cp.asnumpy(rng)
        for i, site in SITES.iterrows():
            site_rows.append({"pose": row.pose, "condition": cond, "anomaly_key": site["anomaly_key"], "family": site["family_class"], "size_m": site["characteristic_size_m"], "range_m": float(rng[i]), "in_frame": bool(inside[i]), "visible": bool(visible[i]),
                              "lit_snr_ok": bool(visible[i] & lit_ok[i]), "resolved_size": bool(resolved[i]), "resolvable": bool(visible[i] & lit_ok[i] & resolved[i])})
SITE_SCORES = pd.DataFrame(site_rows)
RUN.write_text(RUN.dir("tables") / "site_scores.csv", SITE_SCORES.to_csv(index=False), role="table")
REACH = pd.DataFrame([{"anomaly_key": s["anomaly_key"], "family": s["family_class"], "size_m": s["characteristic_size_m"], **{f"{cam}_max_range_m": s["characteristic_size_m"] / (RESOLVABLE_PX * OPTICS[cam]["ifov_native_rad"]) for cam in OPTICS}} for _, s in SITES.iterrows()])
RUN.write_text(RUN.dir("tables") / "site_reach.csv", REACH.to_csv(index=False), role="table")
SITE_SUMMARY = SITE_SCORES.groupby(["condition"], as_index=False)[["in_frame", "visible", "lit_snr_ok", "resolved_size", "resolvable"]].sum() if len(SITE_SCORES) else pd.DataFrame()
site_stage.done("MEASURED", rows=len(SITE_SCORES), resolvable_by_condition=SITE_SUMMARY.set_index("condition")["resolvable"].to_dict() if len(SITE_SUMMARY) else {})
display(SITE_SUMMARY)
display(REACH)

# %% [markdown]
# ### 6.3 Coverage Cost
#
# Telephoto frames needed to cover the solid angle of target surface one navigation frame sees from the same pose.

# %%
# compute the telephoto coverage cost per pose
cost_rows = []
for row in POSES.itertuples():
    nav_sr = float(FRAMES[f"{row.pose}__A"]["subject"].sum()) * OPTICS["v2"]["ifov_render_rad"] ** 2
    tele_sr = WIDTH * HEIGHT * OPTICS["v3"]["ifov_render_rad"] ** 2
    cost_rows.append({"target": row.target, "pose": row.pose, "nav_target_sr": nav_sr, "tele_frame_sr": tele_sr, "tele_frames_per_nav_frame": nav_sr / tele_sr})
COVERAGE = pd.DataFrame(cost_rows)
RUN.write_text(RUN.dir("tables") / "coverage_cost.csv", COVERAGE.to_csv(index=False), role="table")
display(COVERAGE)
print(f"[COVERAGE] tele_frames_per_nav_frame={COVERAGE.groupby('target')['tele_frames_per_nav_frame'].mean().round(1).to_dict()}")

# %% [markdown]
# ### 6.4 Condition E
#
# The flash lidar was rejected in the trade and the LWIR channel is not rendered in this run; the record states what the v3 sheet carries for it.

# %%
# record condition E's status from the v3 sheet and the selection
SHEET_V3 = yaml.safe_load(V3_SHEET.read_text(encoding="utf-8"))
CONDITION_E = {"lidar": {"selected": SELECTION.get("flash_lidar"), "decision": "D-apmc5-656"}, "lwir": {"cameras": SELECTION.get("lwir_count"), "selection": SELECTION.get("lwir"), "sheet_block": "sensors.thermal_camera_redundant" if "thermal_camera_redundant" in SHEET_V3.get("sensors", {}) else "absent", "rendered": False}}
RUN.write_json(RUN.dir("tables") / "condition_e.json", CONDITION_E, role="table")
print(f"[CONDITION E] lidar_selected={bool(CONDITION_E['lidar']['selected'])} lwir_cameras={CONDITION_E['lwir']['cameras']} sheet_block={CONDITION_E['lwir']['sheet_block']} rendered=False")

# %% [markdown]
# ## 7. Paired Comparisons
#
# ### 7.1 Paired Intervals
#
# Paired bootstrap over poses within each target, seeded with the project seed: C, D, B and F against A, and C and D against B.

# %%
# bootstrap the paired differences per target
RNG = np.random.default_rng(run.PROJECT_SEED)
alpha = (1.0 - CI_LEVEL) / 2.0
PAIRS = [("C", "A"), ("D", "A"), ("B", "A"), ("F", "A"), ("C", "B"), ("D", "B")]
wide = METRICS.pivot_table(index=["target", "pose"], columns="condition", values=["dark_fraction", "snr_median", "snr_ok_fraction"])
if len(SITE_SCORES):
    resolv = SITE_SCORES.groupby(["pose", "condition"])["resolvable"].sum().unstack("condition")
interval_rows = []
boot_stage = report.start("BOOTSTRAP", targets=METRICS["target"].nunique(), pairs=len(PAIRS), draws=BOOTSTRAP_DRAWS)
for target in report.track(boot_stage, sorted(METRICS["target"].unique()), total=METRICS["target"].nunique()):
    part = wide.loc[target]
    for metric in ("dark_fraction", "snr_median", "snr_ok_fraction", "resolvable_sites"):
        for a, b in PAIRS:
            if metric == "resolvable_sites":
                if target != "jwst" or not len(SITE_SCORES):
                    continue
                values = (resolv[a] - resolv[b]).to_numpy(dtype=float)
            else:
                values = (part[(metric, a)] - part[(metric, b)]).to_numpy(dtype=float)
            draws = RNG.choice(values, size=(BOOTSTRAP_DRAWS, len(values)), replace=True).mean(axis=1)
            interval_rows.append({"target": target, "metric": metric, "contrast": f"{a}-{b}", "poses": len(values), "mean": float(values.mean()), "ci_low": float(np.quantile(draws, alpha)), "ci_high": float(np.quantile(draws, 1.0 - alpha))})
INTERVALS = pd.DataFrame(interval_rows)
RUN.write_text(RUN.dir("tables") / "paired_intervals.csv", INTERVALS.to_csv(index=False), role="table")
boot_stage.done("MEASURED", rows=len(INTERVALS))
display(INTERVALS)

# %% [markdown]
# ### 7.2 Proof Verdicts
#
# The pre-registered rule: the paired interval of C or D minus A excludes zero in the improving direction and its mean meets the target, for the dark fraction on both targets and for resolvable sites on JWST. A failed target is reported as failed.

# %%
# apply the pre-registered proof rule to the paired intervals
verdict_rows = []
proof_rows = list(INTERVALS[INTERVALS["contrast"].isin(["C-A", "D-A"]) & INTERVALS["metric"].isin(["dark_fraction", "resolvable_sites"])].itertuples())
verdict_stage = report.start("VERDICTS", rows=len(proof_rows))
for r in report.track(verdict_stage, proof_rows, total=len(proof_rows)):
    if r.metric == "dark_fraction":
        passed = r.ci_high < 0 and -r.mean >= TARGET_DARK_REDUCTION
        target = f"drop >= {TARGET_DARK_REDUCTION}"
    else:
        passed = r.ci_low > 0 and r.mean >= TARGET_RESOLVABLE_GAIN
        target = f"gain >= {TARGET_RESOLVABLE_GAIN}"
    verdict_rows.append({"target": r.target, "metric": r.metric, "contrast": r.contrast, "mean": r.mean, "ci_low": r.ci_low, "ci_high": r.ci_high, "rule": target, "verdict": "PASS" if passed else "FAIL"})
VERDICTS = pd.DataFrame(verdict_rows)
verdict_stage.done("MEASURED", rows=len(VERDICTS))
RUN.write_text(RUN.dir("tables") / "proof_verdicts.csv", VERDICTS.to_csv(index=False), role="table")
display(VERDICTS)
print(f"[PROOF] verdicts={VERDICTS['verdict'].value_counts().to_dict()} dark_target={TARGET_DARK_REDUCTION} resolvable_target={TARGET_RESOLVABLE_GAIN}")

# %% [markdown]
# ### 7.3 Gallery
#
# The first pose of each target in every condition: the navigation frames cropped to the telephoto region's bounds, the telephoto frames whole, and D's merged radiance tone-mapped for display. Each image is written with its sidecar for the report.

# %%
# write the before-and-after gallery
gallery = {}
print(f"[GALLERY before] targets={POSES['target'].nunique()} conditions={SCORED_CONDITIONS}")
for target in POSES["target"].unique():
    first = POSES[POSES["target"] == target]["pose"].iloc[0]
    mask = cp.asnumpy(REGION[first]["nav"])
    rows_, cols_ = np.where(mask)
    box = (rows_.min(), rows_.max() + 1, cols_.min(), cols_.max() + 1) if len(rows_) else (0, HEIGHT, 0, WIDTH)
    for cond in SCORED_CONDITIONS:
        if cond == "D":
            stack = d_stack(first)
            merged = inspector_exposure.hdr_merge([f["linear"] for f in stack], [f["exposure_s"] / stack[-1]["exposure_s"] for f in stack], clip=CLIP_LINEAR, floor=DARK_LINEAR, xp=xp)
            merged = xp.nan_to_num(merged, nan=0.0)
            scale = float(xp.quantile(merged[REGION[first]["tele"]], 0.99)) if int(REGION[first]["tele"].sum()) else 1.0
            image = cp.asnumpy(xp.clip(merged / max(scale, 1e-12), 0, 1) ** (1 / 2.2))
        else:
            image = cp.asnumpy(FRAMES[f"{first}__{cond}"]["rgb"])
            if CONDITIONS[cond][0] == "v2":
                image = image[box[0]:box[1], box[2]:box[3]]
        path = RUN.dir("gallery") / f"{target}_{cond}.png"
        plt.imsave(path, np.clip(image, 0, 1), cmap="gray" if image.ndim == 2 else None)
        RUN.register(path, role="figure")
        gallery[f"{target}_{cond}"] = {"path": str(path), "pose": first, "crop_rows_cols": [int(b) for b in box] if CONDITIONS.get(cond, ("v3",))[0] == "v2" else None, **METRICS[(METRICS["pose"] == first) & (METRICS["condition"] == cond)].iloc[0][["dark_fraction", "snr_median", "gsd_median_mm"]].to_dict()}
RUN.write_json(RUN.dir("gallery") / "gallery.sidecar.json", gallery, role="report")
print(f"[GALLERY] images={len(gallery)} dir={RUN.dir('gallery')}")

# %% [markdown]
# ### 7.4 Proof Figure
#
# Every condition of each target's first pose on the shared region, and the dark fraction and median SNR by condition across all poses.

# %%
# draw the proof figure
targets = list(POSES["target"].unique())
print(f"[FIGURE before] targets={targets} conditions={SCORED_CONDITIONS} gallery_images={len(gallery)}")
fig = plt.figure(figsize=(22, 4.8 * len(targets) + 4.5))
grid = fig.add_gridspec(len(targets) + 1, len(SCORED_CONDITIONS))
for i, target in enumerate(targets):
    for j, cond in enumerate(SCORED_CONDITIONS):
        entry = gallery[f"{target}_{cond}"]
        ax = fig.add_subplot(grid[i, j])
        ax.imshow(plt.imread(entry["path"]), cmap="gray")
        ax.set(title=f"{target} {cond}: dark {entry['dark_fraction']:.3f}, SNR {entry['snr_median']:.1f}, GSD {entry['gsd_median_mm']:.2f} mm", xticks=[], yticks=[])
means = METRICS.groupby(["target", "condition"], as_index=False)[["dark_fraction", "snr_median"]].mean()
for k, metric in enumerate(("dark_fraction", "snr_median")):
    ax = fig.add_subplot(grid[len(targets), 2 * k:2 * k + 2])
    for o, target in enumerate(targets):
        part = means[means["target"] == target].set_index("condition").reindex(SCORED_CONDITIONS)
        ax.bar(np.arange(len(SCORED_CONDITIONS)) + 0.4 * o, part[metric], width=0.4, label=target)
    ax.set(xticks=np.arange(len(SCORED_CONDITIONS)) + 0.2, xticklabels=SCORED_CONDITIONS, title=f"mean {metric.replace('_', ' ')} on the telephoto region", yscale="log" if metric == "snr_median" else "linear")
    ax.legend()
fig.tight_layout()
FIGURE = figures.publish(fig, RUN.dir("figures") / "shadow_proof.png", subject="the v2 inspector, Group 3's L0 lighting on v2 and the v3 telephoto with strobed spots and its HDR bracket on the same shadowed region of JWST and Roman", sidecar={"means": means.to_dict(orient="records"), "intervals": INTERVALS.to_dict(orient="records"), "verdicts": VERDICTS.to_dict(orient="records"), "gallery": gallery}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE}")

# %% [markdown]
# ## 8. Section Survey
#
# Descriptive, outside the proof rule (protocol Section 7): each labelled part of each target through the navigation camera with and without its floods, the telephoto without and with its strobes, and the telephoto's HDR bracket.
#
# ### 8.1 Sections & Viewpoints
#
# For each declared section the inspector sits at its target's mean survey range from the section's bound centre, along whichever of the six axes and eight diagonals sees the largest projected share of the section. Rays from every candidate eye to area-weighted points on the section run on the device with Warp; a point counts when its ray reaches it unoccluded, weighted by how squarely the ray meets its face. The camera aims at the seen point nearest the line of sight through the bound centre.

# %%
# choose each section's viewpoint by ray casting on the device
SAMPLER.set_phase("section_viewpoints")
wp.init()
if wp.get_cuda_device_count() < 1:
    raise RuntimeError(f"Warp sees no CUDA device in this grant (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
WARP_DEVICE = "cuda:0"
ALL_POSES = pd.concat([pd.read_csv(p) for p in POSE_FILES], ignore_index=True)
SURVEY_RANGE, MIN_RANGE = ALL_POSES.groupby("target")["range_m"].mean().to_dict(), ALL_POSES.groupby("target")["range_m"].min().to_dict()
CHOSEN_SECTIONS = {t: (v[:SECTION_TEST_COUNT] if RUN_MODE == "test" else v) for t, v in SECTIONS.items() if t in set(POSES["target"])}
geometry = Usd.Stage.Open(str(MISSION_SCENE))
geometry.GetPrimAtPath(INSPECTOR_ROOT).SetActive(False)
section_rows = []
viewpoint_stage = report.start("SECTION VIEWPOINTS", targets=len(CHOSEN_SECTIONS), sections=sum(len(v) for v in CHOSEN_SECTIONS.values()), device=wp.get_device(WARP_DEVICE).name, samples=SECTION_SAMPLES)
for target, classes in CHOSEN_SECTIONS.items():
    geometry.GetPrimAtPath("/World").GetVariantSet("target").SetVariantSelection(target)
    tris, owners, names = section_views.labelled_triangles(geometry, "/World", (INSPECTOR_ROOT, "/World/Environment"), SECTION_IGNORE)
    missing = [c for c in classes if c not in names]
    if missing:
        raise RuntimeError(f"{target}: sections {missing} carry no visible surface; labelled classes are {names}")
    mesh = wp.Mesh(points=wp.array(tris.reshape(-1, 3), dtype=wp.vec3, device=WARP_DEVICE), indices=wp.array(np.arange(len(tris) * 3, dtype=np.int32), dtype=wp.int32, device=WARP_DEVICE))
    print(f"[SECTIONS {target}] triangles={len(tris):,} classes={len(names)} range_m={SURVEY_RANGE[target]:.2f} sections={classes}")
    centre = np.asarray(POSE_MANIFESTS[target]["target_centre"])
    preset = POSES[POSES["target"] == target]["preset"].iloc[0]
    for cls in report.track(viewpoint_stage, classes, total=len(classes)):
        best = section_views.best_view(mesh, tris, owners, names.index(cls), SURVEY_RANGE[target], SECTION_SAMPLES, DEPTH_TOL_M, run.PROJECT_SEED, WARP_DEVICE)
        eye = np.asarray(best["centre"]) + SURVEY_RANGE[target] * np.asarray(best["direction"])
        section_rows.append({"target": target, "section": cls, "pose": f"{target}_{cls}", "preset": preset, "x_m": eye[0], "y_m": eye[1], "z_m": eye[2], "look_x_m": best["aim"][0], "look_y_m": best["aim"][1], "look_z_m": best["aim"][2], "direction": [round(v, 4) for v in best["direction"]],
                             "projected_share": best["projected_share"], "seen_samples": best["seen_samples"], "triangles": best["triangles"], "area_m2": best["area_m2"], "range_to_aim_m": float(np.linalg.norm(eye - np.asarray(best["aim"]))), "eye_to_target_centre_m": float(np.linalg.norm(eye - centre)), "min_survey_range_m": MIN_RANGE[target]})
SECTION_POSES = pd.DataFrame(section_rows)
section_pose_csv = RUN.dir("stages") / "section_poses.csv"
SECTION_POSES[["pose", "target", "preset", "x_m", "y_m", "z_m", "look_x_m", "look_y_m", "look_z_m"]].to_csv(section_pose_csv, index=False)
RUN.write_text(RUN.dir("tables") / "section_viewpoints.csv", SECTION_POSES.to_csv(index=False), role="table")
viewpoint_stage.done("MEASURED", sections=len(SECTION_POSES), least_share=round(float(SECTION_POSES["projected_share"].min()), 4), nearest_to_centre_m=round(float(SECTION_POSES["eye_to_target_centre_m"].min()), 2))
display(SECTION_POSES[["target", "section", "direction", "projected_share", "seen_samples", "area_m2", "range_to_aim_m", "eye_to_target_centre_m", "min_survey_range_m"]])

# %% [markdown]
# ### 8.2 Section Candidates & Views
#
# The same two candidate writers place the v2 navigation camera and the v3 port telephoto on each section's aim point. Each section renders A and B on v2, and Z, the bracket frames of D and C on v3; each launch again leads with its sunlit reference.

# %%
# write both section candidates and lay out the section views
SECTION_CONDS = {"A": CONDITIONS["A"], "B": CONDITIONS["B"], "Z": ("v3", {"lamps": "off", "spots": "off"}, "tele_bracket_0"), "C": CONDITIONS["C"], **{k: v for k, v in CONDITIONS.items() if k.startswith("D")}}
rendered_conds = [c for c in SECTION_CONDS if c in SECTION_CONDITIONS or (c.startswith("D") and "D" in SECTION_CONDITIONS) or (c == "C" and "D" in SECTION_CONDITIONS)]
SECTION_CANDIDATES, SECTION_RECEIPTS = {}, {}
sec_aim_stage = report.start("SECTION AIM", candidates=len(specs), sections=len(SECTION_POSES))
for name, extra in report.track(sec_aim_stage, list(specs.items()), total=len(specs)):
    SECTION_CANDIDATES[name] = RUN.dir("stages") / f"mission_scene_v3_{name}_sections_candidate.usda"
    receipt_path = RUN.dir("stages") / f"aim_{name}_sections_receipt.json"
    command = [sys.executable, str(TEAM_ROOT / "tools" / "observatory" / "mission_scene_aim_candidate.py"), "--mission-scene", str(MISSION_SCENE), "--scenario", f"{JWST_SCENARIO}={JWST_SCENARIO_USD}", *extra, "--poses", str(section_pose_csv), "--out", str(SECTION_CANDIDATES[name]), "--receipt", str(receipt_path)]
    completed = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(TEAM_ROOT / "src")}, check=False)
    print(f"[SECTION AIM {name}] {completed.stdout.strip().splitlines()[-1] if completed.stdout else ''}")
    if completed.returncode != 0:
        raise RuntimeError(f"section candidate {name} refused: {completed.stderr.strip()[-2000:]}")
    SECTION_RECEIPTS[name] = json.loads(receipt_path.read_text(encoding="utf-8"))
    RUN.register(SECTION_CANDIDATES[name], role="usd")
    RUN.register(receipt_path, role="report")
sec_aim_stage.done("MEASURED", worst_error_deg={k: v["worst_error_deg"] for k, v in SECTION_RECEIPTS.items()})
SECTION_POSE_OF = {name: {r["pose"]: r for r in SECTION_RECEIPTS[name]["records"]} for name in SECTION_RECEIPTS}
SECTION_VIEWS = {}
for launch, views in VIEWS.items():
    target, name = launch.rsplit("_", 1)
    if target in CHOSEN_SECTIONS:
        SECTION_VIEWS[f"{target}_sec_{name}"] = [{**views[0], "variant": {"set": "inspector_pose", "selection": SECTION_RECEIPTS[name]["default_variant"]}}]
sec_view_stage = report.start("SECTION VIEWS", sections=len(SECTION_POSES), conditions=len(rendered_conds))
for row in report.track(sec_view_stage, list(SECTION_POSES.itertuples()), total=len(SECTION_POSES)):
    for cond in rendered_conds:
        name, chosen, setting = SECTION_CONDS[cond]
        record = SECTION_POSE_OF[name][row.pose]
        eye = np.asarray(record["camera"]["eye"]) + CLEARANCE_M * np.asarray(record["camera"]["boresight"])
        SECTION_VIEWS[f"{row.target}_sec_{name}"].append({"name": f"{row.pose}__{cond}", "position": eye.tolist(), "look_at": record["look_at"], "up": record["camera"]["up"], "exposure_time_s": EQ[setting], "focal_length_mm": OPTICS[name]["focal_mm"], "horizontal_aperture_mm": OPTICS[name]["aperture_h_mm"], "vertical_aperture_mm": OPTICS[name]["aperture_v_mm"],
                                                          "variant": {"set": "inspector_pose", "selection": row.pose}, "auxiliary_variants": selections(row.target, row.preset, name, chosen), "require_semantic_classes": 1})
SECTION_VIEW_PLAN = pd.DataFrame([{"launch": t, "view": v["name"], "exposure_time_s": v["exposure_time_s"], "focal_mm": v["focal_length_mm"]} for t, vs in SECTION_VIEWS.items() for v in vs])
RUN.write_text(RUN.dir("tables") / "section_view_plan.csv", SECTION_VIEW_PLAN.to_csv(index=False), role="table")
sec_view_stage.done("MEASURED", views=len(SECTION_VIEW_PLAN), launches=len(SECTION_VIEWS))
print(f"[SECTION VIEWS] conditions={rendered_conds} per_launch={ {k: len(v) for k, v in SECTION_VIEWS.items()} }")

# %% [markdown]
# ### 8.3 Section Captures
#
# The proof's frames are released from the device first, so the two Kit workers and this kernel stay inside the grant; then the section launches render as in-allocation container steps.

# %%
# release the proof frames and render the section launches
SAMPLER.set_phase("section_capture")
released = len(FRAMES)
FRAMES.clear()
REGION.clear()
cp.get_default_memory_pool().free_all_blocks()
free_b, total_b = cp.cuda.runtime.memGetInfo()
print(f"[SECTION REQUEST before] released_frames={released} device_free_mib={free_b / 2**20:,.0f} of {total_b / 2**20:,.0f} launches={len(SECTION_VIEWS)} workers={CAPTURE_WORKERS}")
SECTION_REQUESTS = {}
sec_req_stage = report.start("SECTION REQUESTS", launches=len(SECTION_VIEWS))
for launch, views in report.track(sec_req_stage, list(SECTION_VIEWS.items()), total=len(SECTION_VIEWS)):
    SECTION_REQUESTS[launch] = {**REQUESTS[launch.replace("_sec_", "_")], "name": f"shadow_proof_{launch}", "stage_path": SECTION_CANDIDATES[launch.rsplit("_", 1)[1]], "views": views, "out_dir": RUN.dir("renders") / launch, "log_path": RUN.dir("logs") / f"capture_{launch}.log", "calibration_view": views[0]["name"], "exposure_time_s": float(views[0]["exposure_time_s"])}
sec_req_stage.done("MEASURED", launches=len(SECTION_REQUESTS), views=sum(len(r["views"]) for r in SECTION_REQUESTS.values()))
SECTION_STARTED = time.perf_counter()
SECTION_RESULTS = renderstage.capture_many(SECTION_REQUESTS, workers=CAPTURE_WORKERS)
SECTION_CAPTURE_S = time.perf_counter() - SECTION_STARTED
display(pd.DataFrame([{"launch": t, "status": r.status, "views": r.report.get("views", 0), "seconds": round(r.elapsed_s, 1), "cache_key": r.cache_key[:16]} for t, r in SECTION_RESULTS.items()]))
print(f"[SECTION CAPTURE] launches={len(SECTION_RESULTS)} ok={sum(r.ok for r in SECTION_RESULTS.values())} elapsed_s={SECTION_CAPTURE_S:.1f}")
failed = {t: r.reason for t, r in SECTION_RESULTS.items() if not r.ok}
if failed:
    raise RuntimeError(f"section captures did not complete: {failed}")

# %% [markdown]
# ### 8.4 Section Readback & Measures
#
# Each frame is read as in Section 5.1; on each, the section's own labelled pixels without the inspector carry the dark fraction, SNR, GSD and clipped share of Section 6.1.

# %%
# read the section frames and measure each section in every condition
SAMPLER.set_phase("section_metrics")
sec_rows = []
sec_read = report.start("SECTION READBACK", views=len(SECTION_VIEW_PLAN))
for launch, views in SECTION_VIEWS.items():
    for view in report.track(sec_read, views, total=len(views)):
        FRAMES[view["name"]], row = read_view(SECTION_RESULTS[launch].out_dir, view, launch)
        sec_rows.append(row)
SECTION_FRAMES = pd.DataFrame(sec_rows)
RUN.write_text(RUN.dir("tables") / "section_frames.csv", SECTION_FRAMES.to_csv(index=False), role="table")
sec_read.done("MEASURED", frames=len(SECTION_FRAMES), spp=sorted(SECTION_FRAMES["effective_spp"].unique().tolist()))
SECTION_MASK, sm_rows = {}, []
sec_metric = report.start("SECTION METRICS", sections=len(SECTION_POSES), conditions=len(SECTION_CONDITIONS))
for row in report.track(sec_metric, list(SECTION_POSES.itertuples()), total=len(SECTION_POSES)):
    for cond in SECTION_CONDITIONS:
        lit, snr, camera = condition_maps(row.pose, cond, SECTION_CONDS)
        ref = FRAMES[f"{row.pose}__{'C' if cond == 'D' else cond}"]
        ids = [i for i, c in ref["classes"].items() if c == row.section]
        mask = (xp.isin(ref["semantic"], xp.asarray(ids)) & ref["subject"]) if ids else xp.zeros(ref["subject"].shape, dtype=bool)
        SECTION_MASK[f"{row.pose}__{cond}"] = mask
        n = int(mask.sum())
        clipped = (d_stack(row.pose)[0]["code"] >= CLIP_LEVEL) if cond == "D" else (ref["code"] >= CLIP_LEVEL)
        sm_rows.append({"target": row.target, "section": row.section, "condition": cond, "camera": camera, "section_px": n, "frame_share": n / mask.size, "dark_fraction": float((~lit[mask]).mean()) if n else float("nan"), "snr_median": float(xp.median(snr[mask])) if n else float("nan"),
                        "snr_ok_fraction": float((snr[mask] >= REQUIRED_SNR).mean()) if n else float("nan"), "gsd_median_mm": float(xp.median(ref["depth"][mask])) * OPTICS[camera]["ifov_native_rad"] * 1e3 if n else float("nan"), "clipped_fraction": float(clipped[mask].mean()) if n else float("nan")})
SECTION_METRICS = pd.DataFrame(sm_rows)
RUN.write_text(RUN.dir("tables") / "section_metrics.csv", SECTION_METRICS.to_csv(index=False), role="table")
sec_metric.done("MEASURED", rows=len(SECTION_METRICS), empty=int((SECTION_METRICS["section_px"] == 0).sum()))
display(SECTION_METRICS.pivot_table(index=["target", "section"], columns="condition", values=["dark_fraction", "snr_median", "gsd_median_mm"]).round(3))

# %% [markdown]
# ### 8.5 Section Figures
#
# One figure per target, a row per section: the navigation frame without and with its floods, with the telephoto field at the aim range drawn on it and the section outlined; the telephoto without its own light, under the strobes, and its merged bracket. Every panel is also written alone with its sidecar for the report.

# %%
# draw one row per section and write every panel with its sidecar
COND_LABEL = {"A": "navigation, floods off", "B": "navigation, floods aimed", "Z": "telephoto, no light of its own", "C": "telephoto under its strobes", "D": "telephoto HDR bracket"}
camera_of = {c: ("v3" if c == "D" else SECTION_CONDS[c][0]) for c in SECTION_CONDITIONS}
section_gallery, SECTION_FIGURES = {}, {}


def tele_field(row) -> np.ndarray:
    """The telephoto frame's corners at the aim range, as pixels in the navigation frame."""
    tele, nav_f = FRAMES[f"{row.pose}__C"], FRAMES[f"{row.pose}__A"]
    k, m = tele["intr"], tele["c2w"]
    rng = float(np.linalg.norm(np.array([row.look_x_m, row.look_y_m, row.look_z_m]) - m[3, :3]))
    corners = np.array([[0, 0], [k["width"], 0], [k["width"], k["height"]], [0, k["height"]], [0, 0]], dtype=float)
    local = np.stack([(corners[:, 0] - k["cx"]) / k["fx"], -(corners[:, 1] - k["cy"]) / k["fy"], -np.ones(len(corners))], axis=1)
    world = m[3, :3] + rng * (local / np.linalg.norm(local, axis=1, keepdims=True)) @ m[:3, :3]
    u, v, _, _ = project(xp.asarray(world), nav_f["c2w"], nav_f["intr"])
    return np.stack([cp.asnumpy(u), cp.asnumpy(v)], axis=1)


sec_fig_stage = report.start("SECTION FIGURES", targets=SECTION_POSES["target"].nunique(), panels=len(SECTION_POSES) * len(SECTION_CONDITIONS))
for target in report.track(sec_fig_stage, list(SECTION_POSES["target"].unique()), total=SECTION_POSES["target"].nunique()):
    part = SECTION_POSES[SECTION_POSES["target"] == target]
    fig, axes = plt.subplots(len(part), len(SECTION_CONDITIONS), figsize=(4.4 * len(SECTION_CONDITIONS), 3.9 * len(part)), squeeze=False)
    for i, row in enumerate(part.itertuples()):
        box = tele_field(row)
        for j, cond in enumerate(SECTION_CONDITIONS):
            mask = SECTION_MASK[f"{row.pose}__{cond}"]
            if cond == "D":
                stack = d_stack(row.pose)
                merged = xp.nan_to_num(inspector_exposure.hdr_merge([f["linear"] for f in stack], [f["exposure_s"] / stack[-1]["exposure_s"] for f in stack], clip=CLIP_LINEAR, floor=DARK_LINEAR, xp=xp), nan=0.0)
                # a pixel every bracket frame clips carries no merged value; it is drawn at full scale, as saturated
                saturated = xp.all(xp.stack([f["linear"] >= CLIP_LINEAR for f in stack]), axis=0)
                measured = mask & ~saturated
                scale = float(xp.quantile(merged[measured], 0.99)) if int(measured.sum()) else float(xp.quantile(merged[~saturated], 0.99)) if int((~saturated).sum()) else 1.0
                image = cp.asnumpy(xp.where(saturated, 1.0, xp.clip(merged / max(scale, 1e-12), 0, 1) ** (1 / 2.2)))
            else:
                image = cp.asnumpy(FRAMES[f"{row.pose}__{cond}"]["rgb"])
            ax = axes[i, j]
            ax.imshow(np.clip(image, 0, 1), cmap="gray" if image.ndim == 2 else None)
            if camera_of[cond] == "v2":
                ax.plot(box[:, 0], box[:, 1], color="#76b900", lw=1.2)
                ax.contour(cp.asnumpy(mask).astype(float), levels=[0.5], colors="#e8e8e8", linewidths=0.4)
            m = SECTION_METRICS[(SECTION_METRICS["target"] == target) & (SECTION_METRICS["section"] == row.section) & (SECTION_METRICS["condition"] == cond)].iloc[0]
            ax.set(title=f"{row.section.replace('_', ' ')}, {cond}: {COND_LABEL[cond]}\ndark {m['dark_fraction']:.3f}, SNR {m['snr_median']:.1f}, GSD {m['gsd_median_mm']:.2f} mm", xticks=[], yticks=[])
            ax.title.set_fontsize(8)
            path = RUN.dir("sections") / f"{row.pose}__{cond}.png"
            plt.imsave(path, np.clip(image, 0, 1), cmap="gray" if image.ndim == 2 else None)
            RUN.register(path, role="figure")
            section_gallery[f"{row.pose}__{cond}"] = {"path": str(path), "target": target, "section": row.section, "condition": cond, "label": COND_LABEL[cond], "telephoto_field_px": box.round(1).tolist() if camera_of[cond] == "v2" else None, **{k: (None if pd.isna(m[k]) else float(m[k])) for k in ("section_px", "dark_fraction", "snr_median", "snr_ok_fraction", "gsd_median_mm", "clipped_fraction")}}
    fig.tight_layout()
    SECTION_FIGURES[target] = figures.publish(fig, RUN.dir("figures") / f"sections_{target}.png", subject=f"each labelled section of {target} through the navigation camera without and with its floods and the telephoto without and with its strobes", sidecar={"sections": part.drop(columns=["direction"]).to_dict(orient="records"), "metrics": SECTION_METRICS[SECTION_METRICS["target"] == target].to_dict(orient="records")}, dpi=FIGURE_DPI)
RUN.write_json(RUN.dir("sections") / "sections.sidecar.json", section_gallery, role="report")
sec_fig_stage.done("MEASURED", panels=len(section_gallery), figures=list(SECTION_FIGURES.values()))

# %% [markdown]
# ### 8.6 Section Summary
#
# Median SNR and GSD of every section in every condition, on a log scale.

# %%
# chart the section measures by condition
print(f"[SECTION SUMMARY before] rows={len(SECTION_METRICS)}")
fig, axes = plt.subplots(2, SECTION_POSES["target"].nunique(), figsize=(9 * SECTION_POSES["target"].nunique(), 9), squeeze=False)
for j, target in enumerate(SECTION_POSES["target"].unique()):
    part = SECTION_METRICS[SECTION_METRICS["target"] == target]
    for i, metric in enumerate(("snr_median", "gsd_median_mm")):
        wide_ = part.pivot_table(index="section", columns="condition", values=metric).reindex(columns=SECTION_CONDITIONS)
        wide_.plot.bar(ax=axes[i, j], logy=True, width=0.8)
        axes[i, j].set(title=f"{target}: median {'SNR' if metric == 'snr_median' else 'GSD mm'} by section and condition", xlabel="")
        axes[i, j].tick_params(axis="x", labelrotation=30)
fig.tight_layout()
snr_wide = SECTION_METRICS.pivot_table(index=["target", "section"], columns="condition", values="snr_median")
FIGURE_SECTION_SUMMARY = figures.publish(fig, RUN.dir("figures") / "sections_summary.png", subject="median SNR and GSD of every section in every condition", sidecar={"metrics": SECTION_METRICS.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[SECTION SUMMARY] {FIGURE_SECTION_SUMMARY} snr_C_minus_A={(snr_wide['C'] - snr_wide['A']).round(2).to_dict()}")

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance
#
# The run is accepted when every frame rendered as declared, both candidates held their aim, every pose has a region, the spots emit in C, every condition has its readings with distinct lighting states, and every section survey frame rendered as declared with each section in view. The comparisons are findings.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
c_rows = METRICS[METRICS["condition"] == "C"]
state_of = ALL_FRAMES.assign(pose=ALL_FRAMES["view"].str.split("__").str[0], cond=ALL_FRAMES["view"].str.split("__").str[-1]).query("cond in ['A', 'B', 'F', 'C']")
distinct = bool((state_of.groupby("pose")["lighting_state_sha256"].nunique() == 4).all())
ACCEPT.record("SP-01", "Every frame rendered path traced at the declared samples", passed=bool((ALL_FRAMES["renderer"] == "PathTracing").all()) and bool((ALL_FRAMES["effective_spp"] == TOTAL_SPP).all()) and len(ALL_FRAMES) == len(VIEW_PLAN), measured=f"frames={len(ALL_FRAMES)} of {len(VIEW_PLAN)} spp={sorted(ALL_FRAMES['effective_spp'].unique().tolist())}", evidence="tables/frames.csv")
ACCEPT.record("SP-02", "Both aim candidates hold the camera and lamp aim within tolerance for every pose", passed=all(r["worst_error_deg"] <= r["tolerance_deg"] for r in RECEIPTS.values()), measured=f"worst={ {k: r['worst_error_deg'] for k, r in RECEIPTS.items()} }", evidence="stages/aim_*_receipt.json")
ACCEPT.record("SP-03", "Every frame matches its declared pose and variant selections", passed=bool(ALL_FRAMES["pose_ok"].all()) and bool(ALL_FRAMES["variants_ok"].all()), measured=f"pose_ok={int(ALL_FRAMES['pose_ok'].sum())} variants_ok={int(ALL_FRAMES['variants_ok'].sum())} of {len(ALL_FRAMES)}", evidence="tables/frames.csv")
ACCEPT.record("SP-04", "Every pose has a non-empty region on the navigation and telephoto frames", passed=bool((REGIONS["nav_region_px"] > 0).all() and (REGIONS["tele_region_px"] > 0).all()), measured=f"nav_min={int(REGIONS['nav_region_px'].min())} tele_min={int(REGIONS['tele_region_px'].min())}", evidence="tables/regions.csv")
ACCEPT.record("SP-05", "The spots light the telephoto region in C with the floods off", passed=bool(((1.0 - c_rows["dark_fraction"]) >= SPOT_SIGNAL_MIN).all()), measured=f"lit_share_min={float((1.0 - c_rows['dark_fraction']).min()):.4f} floor={SPOT_SIGNAL_MIN}", evidence="tables/metrics.csv")
ACCEPT.record("SP-06", "Every condition of every pose has its readings and the condition lighting states are distinct", passed=bool(METRICS[["dark_fraction", "snr_median", "gsd_median_mm"]].notna().all().all()) and len(METRICS) == len(SCORED_CONDITIONS) * len(POSES) and distinct, measured=f"rows={len(METRICS)} expected={len(SCORED_CONDITIONS) * len(POSES)} distinct_states={distinct}", evidence="tables/metrics.csv, tables/lighting_state.csv")
nav_px = SECTION_METRICS[SECTION_METRICS["condition"] == "A"]["section_px"]
tele_px = SECTION_METRICS[SECTION_METRICS["condition"] == "Z"]["section_px"] if "Z" in SECTION_CONDITIONS else SECTION_METRICS[SECTION_METRICS["condition"] == "C"]["section_px"]
ACCEPT.record("SP-07", "Every section survey frame rendered path traced at the declared samples from its declared pose and variants, and both section candidates hold their aim", passed=bool((SECTION_FRAMES["renderer"] == "PathTracing").all() and (SECTION_FRAMES["effective_spp"] == TOTAL_SPP).all() and SECTION_FRAMES["pose_ok"].all() and SECTION_FRAMES["variants_ok"].all()) and len(SECTION_FRAMES) == len(SECTION_VIEW_PLAN) and all(r["worst_error_deg"] <= r["tolerance_deg"] for r in SECTION_RECEIPTS.values()),
              measured=f"frames={len(SECTION_FRAMES)} of {len(SECTION_VIEW_PLAN)} worst_aim_deg={ {k: r['worst_error_deg'] for k, r in SECTION_RECEIPTS.items()} }", evidence="tables/section_frames.csv, stages/aim_*_sections_receipt.json")
ACCEPT.record("SP-08", "Every declared section is seen in its own navigation and telephoto frames", passed=bool((nav_px > 0).all() and (tele_px > 0).all()) and len(nav_px) == len(SECTION_POSES), measured=f"sections={len(SECTION_POSES)} nav_px_min={int(nav_px.min())} tele_px_min={int(tele_px.min())}", evidence="tables/section_metrics.csv")
print(f"[ACCEPTANCE inputs] frames={len(ALL_FRAMES)} metric_rows={len(METRICS)} regions={len(REGIONS)} c_lit_min={float((1.0 - c_rows['dark_fraction']).min()):.4f} distinct_states={distinct}")
print(f"[ACCEPTANCE aim] {[(k, r['worst_error_deg']) for k, r in RECEIPTS.items()]}")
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
# The headline readings and the artifact paths a reviewer needs.

# %%
# close the run with the headline readings and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
HEADLINE = {**{f"{r.target}_{r.condition}_{m}": float(getattr(r, m)) for r in METRICS.groupby(["target", "condition"], as_index=False)[["dark_fraction", "snr_median", "gsd_median_mm"]].mean().itertuples() for m in ("dark_fraction", "snr_median", "gsd_median_mm")},
            **({f"jwst_{r.condition}_resolvable_sites": int(r.resolvable) for r in SITE_SUMMARY.itertuples()} if len(SITE_SUMMARY) else {}), "coverage_tele_frames_per_nav_frame": COVERAGE.groupby("target")["tele_frames_per_nav_frame"].mean().to_dict(), "proof_verdicts": {f"{r.target}_{r.metric}_{r.contrast}": r.verdict for r in VERDICTS.itertuples()}, "section_frames": len(SECTION_FRAMES), "sections": len(SECTION_POSES)}
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "candidates": {k: str(v) for k, v in CANDIDATES.items()}, "frames": len(ALL_FRAMES), "section_candidates": {k: str(v) for k, v in SECTION_CANDIDATES.items()}, "headline": HEADLINE, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "capture_elapsed_s": round(CAPTURE_ELAPSED_S, 1), "section_capture_elapsed_s": round(SECTION_CAPTURE_S, 1), "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([{k: v for k, v in HEADLINE.items() if not isinstance(v, dict)}]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} frames={len(ALL_FRAMES)} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH}")
