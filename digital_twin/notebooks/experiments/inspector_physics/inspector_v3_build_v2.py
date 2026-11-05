# %% [markdown]
# # Inspector V3 Build V2
#
# Inspector physics study, experiment `inspector_v3_build_v2`, task cards G1-23, G1-08, G1-24 and G1-27. Revision V2 adds the thermal zoom thermal_zoom_sweep_v1 selected (D-apmc5-678): one Boson 640 core behind the selected long lens, focused once for the site range and toed in to the port telephoto's boresight there; everything else is the V1 build. The v3 inspector is the published v2 VERITAS H body referenced unchanged with the payload the trade selected added beside it: camera prims for the navigation pair, a 150 mm telephoto pair and an LWIR pair drawn at their datasheet lens sizes, two star trackers, temperature points and four fixed, toed-in strobed spot heads. This build authors the asset, checks its composition, cameras, clearance, beam coverage and mass properties, measures the spot cone in RTX to set the heads' authored power, renders the v2 and v3 exteriors, shows each addition up close and the four strobes on a panel at three ranges with the sensor geometry drawn from the record, and writes the engineering record, measurement sheet v1.2, mission contract v1.4 draft and fault families. Protocol `research/studies/inspector_physics/protocols/inspector_v3_build_v2.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inputs](#3-inputs)
# - [4. Asset & Structural Checks](#4-asset--structural-checks)
# - [5. Mass & Records](#5-mass--records)
# - [6. Spot Photometry](#6-spot-photometry)
# - [7. Exterior Renders](#7-exterior-renders)
# - [8. Payload Demonstrations](#8-payload-demonstrations)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the harness, the fixture and the v3 payload modules.

# %%
# imports
import copy  # the augmented selection
import json  # records
import math  # photometry
import os  # attempt binding
import platform  # runtime identity
import shutil  # package staging
import subprocess  # the publication scan
import time  # wall-clock
from pathlib import Path  # paths

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import yaml  # sheet and contract records
from IPython.display import display  # dataframe display
from pxr import Usd, UsdGeom, UsdLux  # composition checks and the demonstration lights

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, container, figures, lampfixture, perf, renders, renderstage, report, run, telemetry  # harness
from observatory import inspector_aim  # floodlight records on the asset
from observatory import inspector_payload_v3 as payload  # v3 overlay authoring
from observatory import inspector_v3_documents as documents  # v3 records

try:
    import cupy as cp  # device arrays for per-pixel photometry
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "inspector_v3_build_v2"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), numpy=np.__version__, cupy=(cp.__version__ if cp else "absent"), usd=Usd.GetVersion(), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation, Attempt & Telemetry
#
# The captures run as container steps in this allocation and the per-pixel photometry runs on its device.

# %%
# read the grant, bind the attempt, seed and start telemetry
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
# Every input, tolerance and capture setting, frozen before anything is authored.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
DESIGN_PATH = TEAM_ROOT / K("V3_DESIGN", "config/observatory/inspector_design_v3.json")
SELECTION_PATH = Path(K("V3_SELECTION", ""))
ZOOM_SELECTION_PATH = Path(K("V3_ZOOM_SELECTION", ""))
ZOOM_CANDIDATES_PATH = TEAM_ROOT / K("V3_ZOOM_CANDIDATES", "config/observatory/inspector_payload_candidates_v3.yaml")
ZOOM_MASS_MARGIN = K("V3_ZOOM_MASS_MARGIN", 0.10, float, units="fraction")
ZOOM_CONVERGENCE_TOL_M = K("V3_ZOOM_CONVERGENCE_TOL_M", 1e-6, float, units="m")
V2 = Path(K("V3_V2_PACKAGE", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"))
MISSION_SCENE = Path(K("V3_MISSION_SCENE", "/data/shared/assets/digital_twin/mission_scene/versions/v3/mission_scene_v3.usda"))
SUN_PRIM = K("V3_SUN_PRIM", "/World/Environment/Sun")
LAMP_CALIBRATION = Path(K("V3_LAMP_CALIBRATION", "/data/groups/digital_twin/records/runs/inspector_physics/snapshots_20261025/inspector_v3_calibration/directory/rtx_spot_calibration_v2lamp.json"))
RECORDS_ROOT = Path(K("V3_RECORDS_ROOT", "/data/groups/digital_twin/records/runs"))
PUBLICATION = K("V3_PUBLICATION", "/data/shared/assets/digital_twin/inspector_microsat/versions/v3")
GAIN_CERTIFICATE = Path(K("V3_GAIN_CERTIFICATE", "/data/shared/assets/digital_twin/rasterized_arm/versions/v1/certificates/jwst_inspect_scene_v2/fixture_certificate.json"))
SHEET_PATH = K("V3_SHEET", "interface/v2/inspector_spec_v1_1.yaml")
CONTRACT_PATH = K("V3_CONTRACT", "interface/v2/mission_contract_v1_3.yaml")
CLEARANCE_MARGIN_M = K("V3_CLEARANCE_MARGIN_M", 0.0005, float, units="m")
COVERAGE_RANGES = [float(v) for v in K("V3_COVERAGE_RANGES", "20,30,44").split(",")]
COVERAGE_MIN = K("V3_COVERAGE_MIN", 0.9, float)
COVERAGE_SAMPLES = K("V3_COVERAGE_SAMPLES", 41, int)
SPOT_DISTANCES = [float(v) for v in K("V3_SPOT_DISTANCES", "20,44").split(",")]
PROFILE_FOCAL_MM = K("V3_PROFILE_FOCAL_MM", 16.0, float, units="mm")
PROFILE_BIN_DEG = K("V3_PROFILE_BIN_DEG", 0.1, float, units="deg")
PROFILE_MAX_DEG = K("V3_PROFILE_MAX_DEG", 6.0, float, units="deg")
PANEL_ALBEDO = K("V3_PANEL_ALBEDO", 0.5, float)
PANEL_HALF_M = K("V3_PANEL_HALF_M", 60.0, float, units="m")
TARGET_LEVEL = K("V3_TARGET_LEVEL", 0.18, float)
PATCH_FRACTION = K("V3_PATCH_FRACTION", 0.01, float)
CAMERA_OFFSET_M = K("V3_CAMERA_OFFSET_M", 0.5, float, units="m")
DISTANT_HEIGHT_M = K("V3_DISTANT_HEIGHT_M", 20.0, float, units="m")
INTENSITY_TOLERANCE = K("V3_INTENSITY_TOLERANCE", 0.03, float)
GAIN_TOLERANCE = K("V3_GAIN_TOLERANCE", 0.03, float)
FIXTURE_SPP = K("V3_FIXTURE_SPP", 512, int, test=K("V3_FIXTURE_SPP_TEST", 128, int, units="samples"), units="samples")
HERO_SPP = K("V3_HERO_SPP", 256, int, test=K("V3_HERO_SPP_TEST", 128, int, units="samples"), units="samples")
SPP_PER_ITERATION = K("V3_SPP_PER_ITERATION", 128, int, units="samples")
RESOLUTION_SCALE = K("V3_RESOLUTION_SCALE", 0.5, float)
HERO_WIDTH = K("V3_HERO_WIDTH", 1920, int, units="px")
HERO_HEIGHT = K("V3_HERO_HEIGHT", 1080, int, units="px")
HERO_FOCAL_MM = K("V3_HERO_FOCAL_MM", 35.0, float, units="mm")
HERO_APERTURE_MM = K("V3_HERO_APERTURE_MM", 36.0, float, units="mm")
SHOWROOM_SUN_TOWARD = [float(v) for v in K("V3_SHOWROOM_SUN_TOWARD", "-0.45,-0.60,-0.66").split(",")]
HERO_SUN_STOPS = K("V3_HERO_SUN_STOPS", 2.0, float, units="stops")
SHOWROOM_PANEL_M = K("V3_SHOWROOM_PANEL_M", 20.0, float, units="m")
SHOWROOM_PANEL_HALF_M = K("V3_SHOWROOM_PANEL_HALF_M", 4.0, float, units="m")
DEMO_RANGES = [float(v) for v in K("V3_DEMO_RANGES", "10,20,44").split(",")]
DEMO_PANEL_HALF_M = K("V3_DEMO_PANEL_HALF_M", 8.0, float, units="m")
CLOSEUP_FOCAL_MM = K("V3_CLOSEUP_FOCAL_MM", 50.0, float, units="mm")
CLOSEUP_FILL = K("V3_CLOSEUP_FILL", 1.8, float)
CLOSEUP_SIDE = K("V3_CLOSEUP_SIDE", 0.45, float)
CLOSEUP_LIFT = K("V3_CLOSEUP_LIFT", 0.35, float)
CLOSEUP_NEAR_MARGIN = K("V3_CLOSEUP_NEAR_MARGIN", 1.5, float)
CLOSEUP_SUN_TOWARD = [float(v) for v in K("V3_CLOSEUP_SUN_TOWARD", "-0.25,-0.92,-0.30").split(",")]
BEAM_LEVEL_FRACTION = K("V3_BEAM_LEVEL_FRACTION", 0.5, float, units="fraction")
BEAM_ILLUMINANCE_TOLERANCE = K("V3_BEAM_ILLUMINANCE_TOLERANCE", 0.05, float, units="fraction")
SCHEMATIC_NEAR_M = K("V3_SCHEMATIC_NEAR_M", 1.2, float, units="m")
SCHEMATIC_FAR_M = K("V3_SCHEMATIC_FAR_M", 50.0, float, units="m")
STROBE_PERIODS = K("V3_STROBE_PERIODS", 3, int, units="periods")
LAUNCH_SETTINGS = json.loads(K("V3_LAUNCH_SETTINGS", '{"/rtx/pathtracing/fireflyFilter/enabled": false}'))
ANNOTATORS = K("V3_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,HdrColor")
CAPTURE_WORKERS = K("V3_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("V3_REQUIRED_MIB", 6000, int, units="MiB")
CAPTURE_TIMEOUT_S = K("V3_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
CACHE_ENABLED = K("V3_CACHE_ENABLED", True, config.as_bool)
FIGURE_DPI = K("V3_FIGURE_DPI", 150, int, units="dpi")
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
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "stages", "renders", "logs", "package"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
PACKAGE = RUN.dir("package")
print(f"[PARAMS] mode={RUN_MODE} design={DESIGN_PATH.name} selection={SELECTION_PATH} fixture_spp={FIXTURE_SPP} hero_spp={HERO_SPP} coverage_ranges={COVERAGE_RANGES} coverage_min={COVERAGE_MIN} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS tolerances] clearance_margin_m={CLEARANCE_MARGIN_M} intensity_tol={INTENSITY_TOLERANCE} gain_tol={GAIN_TOLERANCE} spot_distances={SPOT_DISTANCES} profile_bin_deg={PROFILE_BIN_DEG} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB}")
print(f"[PARAMS demonstrations] ranges_m={DEMO_RANGES} panel_half_m={DEMO_PANEL_HALF_M} closeup_focal_mm={CLOSEUP_FOCAL_MM} fill={CLOSEUP_FILL} beam_level={BEAM_LEVEL_FRACTION} beam_tolerance={BEAM_ILLUMINANCE_TOLERANCE} schematic_m={SCHEMATIC_NEAR_M}/{SCHEMATIC_FAR_M}")

# %% [markdown]
# ## 3. Inputs
#
# The design delta, the trade selection, the v2 package, the frozen sheet and contract, and the calibrations are hashed before use.

# %%
# read and hash every input
SAMPLER.set_phase("inputs")
DESIGN = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
SELECTION = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
ENGINEERING_V2 = json.loads((V2 / "engineering.json").read_text(encoding="utf-8"))
SHEET = yaml.safe_load((TEAM_ROOT / SHEET_PATH).read_text(encoding="utf-8"))
CONTRACT = yaml.safe_load((TEAM_ROOT / CONTRACT_PATH).read_text(encoding="utf-8"))
CERTIFICATE = json.loads(GAIN_CERTIFICATE.read_text(encoding="utf-8"))
GAIN_RATIO_PUBLISHED = float(CERTIFICATE["reference_gain_ratio"])
INPUT_FILES = [DESIGN_PATH, SELECTION_PATH, ZOOM_SELECTION_PATH, ZOOM_CANDIDATES_PATH, V2 / "engineering.json", V2 / "inspector_microsat_v2.usd", TEAM_ROOT / SHEET_PATH, TEAM_ROOT / CONTRACT_PATH, MISSION_SCENE, LAMP_CALIBRATION, GAIN_CERTIFICATE]
INPUTS = pd.DataFrame([{"file": str(p), "bytes": p.stat().st_size, "sha256": documents.sha256(p)} for p in INPUT_FILES])
RUN.write_text(RUN.dir("tables") / "inputs.csv", INPUTS.to_csv(index=False), role="table")
display(INPUTS)
print(f"[INPUTS] files={len(INPUTS)} telephoto={SELECTION['telephoto']['option']} lwir={SELECTION['lwir']['option']} spot_cd={SELECTION['spot']['on_axis_cd']:,.0f} spot_half_deg={SELECTION['spot']['beam_half_angle_deg']:.3f} gain_published={GAIN_RATIO_PUBLISHED:.6f}")

# %% [markdown]
# ### 3.1 Thermal Zoom & Augmented Selection
#
# The zoom's lens and site range come from thermal_zoom_sweep_v1's selection, its optics from the sealed catalog facts the sweep read, its camera weight, lens diameter and camera length from the datasheet Table 12 quote and its power from the Boson core's quoted maximum. The zoom joins the trade's selection as one more budget item with the trade's mass margin.

# %%
# resolve the zoom from the sweep's selection and the datasheet quotes, then augment the selection
ZOOM_SELECTION = json.loads(ZOOM_SELECTION_PATH.read_text(encoding="utf-8"))
CANDIDATES = yaml.safe_load(ZOOM_CANDIDATES_PATH.read_text(encoding="utf-8"))
lens_row, picked = ZOOM_SELECTION["lens"], ZOOM_SELECTION["selected"]
boson = CANDIDATES["documents"]["flir_boson_engineering"]["values"]
key = f"lens_{int(round(lens_row['hfov_deg']))}deg"
if f"{key}_mass_kg" not in boson:
    raise RuntimeError(f"the selected lens {picked['lens']} has no Table 12 quote {key}_mass_kg in {ZOOM_CANDIDATES_PATH}")
row12 = boson[f"{key}_mass_kg"]["quote"].split()
if row12[1] != picked["lens"][-4:]:
    raise RuntimeError(f"the Table 12 quote {boson[f'{key}_mass_kg']['quote']!r} is not the selected lens {picked['lens']}")
ZOOM = {"option": f"FLIR Boson 640 with the {lens_row['focal_length_m'] * 1e3:.1f} mm {picked['lens']} lens", "lens": picked["lens"], "focal_m": float(lens_row["focal_length_m"]), "f_number": float(lens_row["f_number"]),
        "transmission": float(lens_row["transmission"]), "mtf_nyquist": float(lens_row["mtf_nyquist"]), "near_focus_refocused_m": float(lens_row["near_focus_refocused_m"]), "hfov_deg": float(lens_row["hfov_deg"]), "vfov_deg": float(lens_row["vfov_deg"]),
        "px": SELECTION["lwir"]["px"], "pitch_m": SELECTION["lwir"]["pitch_m"], "focus_distance_m": float(picked["range_m"]), "converge_on": DESIGN["cameras"]["thermal_zoom"]["converge_on"],
        "mass_kg": float(boson[f"{key}_mass_kg"]["value"]), "power_w": float(boson["power_w_max"]["value"]), "diameter_m": float(row12[3]) * 1e-3, "camera_length_m": float(row12[4]) * 1e-3,
        "lens_source": f"{lens_row['fact']} in the sealed catalog facts table thermal_zoom_sweep_v1 read", "selection_source": documents.sealed(ZOOM_SELECTION_PATH, RECORDS_ROOT), "mass_power_source": f"{ZOOM_CANDIDATES_PATH.relative_to(TEAM_ROOT)}#flir_boson_engineering ({key}_mass_kg, power_w_max)"}
zoom_body = DESIGN["cameras"]["thermal_zoom"]["body"]
ZOOM_CHECKS = {"pitch_equal": abs(ZOOM["pitch_m"] - float(SELECTION["lwir"]["pitch_m"])) < 1e-15, "focus_beyond_refocus_near": ZOOM["focus_distance_m"] >= ZOOM["near_focus_refocused_m"],
               "body_diameter_quote": abs(float(zoom_body["diameter_m"]) - ZOOM["diameter_m"]) < 1e-12, "body_length_quote": abs(float(zoom_body["length_m"]) - ZOOM["camera_length_m"]) < 1e-12,
               "mass_equals_quote": abs(ZOOM["mass_kg"] - float(row12[5]) * 1e-3) < 1e-12}
if not all(ZOOM_CHECKS.values()):
    raise RuntimeError(f"the zoom disagrees with its quotes or the design: {ZOOM_CHECKS}; update cameras.thermal_zoom.body in {DESIGN_PATH.name} to the selected lens")
TRADE_SELECTION = SELECTION
SELECTION = copy.deepcopy(TRADE_SELECTION)
SELECTION["thermal_zoom"] = {k: ZOOM[k] for k in ("option", "lens", "focal_m", "f_number", "transmission", "mtf_nyquist", "near_focus_refocused_m", "hfov_deg", "vfov_deg", "px", "pitch_m", "focus_distance_m", "mass_kg", "power_w", "diameter_m", "camera_length_m", "selection_source", "mass_power_source")}
SELECTION["budgets"] = list(TRADE_SELECTION["budgets"]) + [{"item": "thermal zoom camera", "count": 1, "mass_kg": ZOOM["mass_kg"], "power_w": ZOOM["power_w"], "basis": f"{ZOOM['option']}: Table 12 camera weight and the Boson core's quoted maximum power"}]
added = ZOOM["mass_kg"] * (1 + ZOOM_MASS_MARGIN)
totals = dict(TRADE_SELECTION["totals"])
totals.update({"added_kg_with_margin": totals["added_kg_with_margin"] + added, "v3_dry_kg": totals["v3_dry_kg"] + added, "added_power_w": totals["added_power_w"] + ZOOM["power_w"]})
totals["added_fraction"] = totals["added_kg_with_margin"] / totals["v2_dry_kg"]
totals["thermal_zoom_note"] = f"the trade's totals plus the thermal zoom: {ZOOM['mass_kg']:.3f} kg with the trade's {ZOOM_MASS_MARGIN:.0%} mass margin and {ZOOM['power_w']:.2f} W"
SELECTION["totals"] = totals
SELECTION["augmented_from"] = {"trade": documents.sealed(SELECTION_PATH, RECORDS_ROOT), "zoom": ZOOM["selection_source"], "mass_margin": ZOOM_MASS_MARGIN}
display(pd.DataFrame([ZOOM]).T.rename(columns={0: "value"}))
display(pd.DataFrame([{"total": k, "trade": TRADE_SELECTION["totals"].get(k), "with_zoom": v} for k, v in totals.items() if isinstance(v, int | float)]))
print(f"[ZOOM] lens={ZOOM['lens']} focal_mm={ZOOM['focal_m'] * 1e3:.1f} f/{ZOOM['f_number']} focus_m={ZOOM['focus_distance_m']:g} mass_kg={ZOOM['mass_kg']} power_w={ZOOM['power_w']} body_mm={ZOOM['diameter_m'] * 1e3:.1f}x{ZOOM['camera_length_m'] * 1e3:.0f} checks={ZOOM_CHECKS}")
print(f"[SELECTION augmented] added_power_w {TRADE_SELECTION['totals']['added_power_w']:.3f} -> {totals['added_power_w']:.3f} added_kg_with_margin {TRADE_SELECTION['totals']['added_kg_with_margin']:.4f} -> {totals['added_kg_with_margin']:.4f}")

# %% [markdown]
# ## 4. Asset & Structural Checks
#
# ### 4.1 Provisional Asset
#
# The overlay is authored with the spot heads at the hard-cone flux of their target intensity; Section 6 measures the RTX cone and re-authors the heads at their final power.

# %%
# author the provisional v3 asset
SAMPLER.set_phase("author")
ASSET = PACKAGE / "inspector_microsat_v3.usda"
spot = SELECTION["spot"]
PROVISIONAL_LM = lampfixture.hard_cone_intensity(1.0, spot["beam_half_angle_deg"]) ** -1 * spot["on_axis_cd"]
print(f"[AUTHOR before] asset={ASSET} provisional_lm={PROVISIONAL_LM:,.1f} heads={len(DESIGN['spots']['heads'])} cameras={2 + len(DESIGN['cameras']['telephoto']['mounts']) + len(DESIGN['cameras']['lwir']['mounts']) + len(DESIGN['cameras']['thermal_zoom']['mounts'])}")
if ASSET.exists():
    ASSET.unlink()
BUILD = payload.build_overlay(ASSET, DESIGN, ENGINEERING_V2, SELECTION, spot_power_lm=PROVISIONAL_LM, zoom=ZOOM)
STAGE = Usd.Stage.Open(str(ASSET))
COMPOSITION_ERRORS = [str(e) for e in STAGE.GetCompositionErrors()]
print(f"[AUTHOR] prims={sum(1 for _ in STAGE.Traverse())} composition_errors={len(COMPOSITION_ERRORS)} cameras={len(BUILD['cameras'])} spots={len(BUILD['spots'])} trackers={len(BUILD['trackers'])} temperature_points={len(BUILD['temperature_points'])} spot_dims={ {k: round(v, 4) for k, v in BUILD['spot_dims'].items()} }")

# %% [markdown]
# ### 4.2 Cameras
#
# Every camera prim is read back: its world pose against the mount record, focal length and apertures against the datasheet sensor and lens.

# %%
# read every camera back
camera_rows = []
cam_stage = report.start("CAMERAS", cameras=len(BUILD["cameras"]))
for c in report.track(cam_stage, BUILD["cameras"], total=len(BUILD["cameras"])):
    cam = UsdGeom.Camera(STAGE.GetPrimAtPath(c["path"]))
    m = cam.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    axis = np.asarray(m.TransformDir((0.0, 0.0, -1.0)))
    up = np.asarray(m.TransformDir((0.0, 1.0, 0.0)))
    camera_rows.append({"camera": c["name"], "role": c["role"], "position_error_m": float(np.linalg.norm(np.asarray(m.ExtractTranslation()) - np.asarray(c["position_body_m"]))), "axis_error_deg": math.degrees(math.acos(min(1.0, float(axis @ np.asarray(c["optical_axis_body"]) / np.linalg.norm(axis))))),
                        "up_error_deg": math.degrees(math.acos(min(1.0, float(up @ np.asarray(c["up_body"]) / np.linalg.norm(up))))), "focal_mm": cam.GetFocalLengthAttr().Get(), "focal_expected_mm": c["focal_length_m"] * 1e3, "aperture_h_mm": cam.GetHorizontalApertureAttr().Get(), "aperture_h_expected_mm": c["resolution_pixels"][0] * c["pixel_pitch_m"] * 1e3})
CAMERAS = pd.DataFrame(camera_rows)
RUN.write_text(RUN.dir("tables") / "cameras.csv", CAMERAS.to_csv(index=False), role="table")
display(CAMERAS)
cam_stage.done("MEASURED", worst_position_m=float(CAMERAS["position_error_m"].max()), worst_axis_deg=float(CAMERAS["axis_error_deg"].max()))

# %% [markdown]
# #### 4.2.1 Visible Lenses
#
# The telephoto and LWIR lenses are drawn at their datasheet diameter and length inside the v2 barrel and housings, and the thermal zoom on the bus panel; every corner of every lens part must sit behind its camera prim along the optical axis, so no camera sees its own lens.

# %%
# measure how far each visible lens reaches toward its camera's view
body_bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
body_rows = []
bodies = [c for c in BUILD["cameras"] if c.get("body_path")]
body_stage = report.start("LENS BODIES", bodies=len(bodies))
for c in report.track(body_stage, bodies, total=len(bodies)):
    axis = np.asarray(c["optical_axis_body"], dtype=float)
    reach, parts = -np.inf, 0
    for p in Usd.PrimRange(STAGE.GetPrimAtPath(c["body_path"])):
        if not p.IsA(UsdGeom.Gprim):
            continue
        box = body_bbox.ComputeWorldBound(p)
        corners = np.array([np.asarray(box.GetRange().GetCorner(k)) for k in range(8)]) @ np.asarray(box.GetMatrix())[:3, :3] + np.asarray(box.GetMatrix())[3, :3]
        reach, parts = max(reach, float(((corners - np.asarray(c["position_body_m"])) @ axis).max())), parts + 1
    body_rows.append({"camera": c["name"], "role": c["role"], "parts": parts, "front_reach_m": reach, "diameter_m": DESIGN["cameras"][{"inspection_telephoto": "telephoto", "thermal": "lwir", "thermal_zoom": "thermal_zoom"}[c["role"]]]["body"]["diameter_m"], "body": c["body_path"]})
LENS_BODIES = pd.DataFrame(body_rows)
RUN.write_text(RUN.dir("tables") / "lens_bodies.csv", LENS_BODIES.to_csv(index=False), role="table")
display(LENS_BODIES)
body_stage.done("MEASURED", bodies=len(LENS_BODIES), worst_reach_m=float(LENS_BODIES["front_reach_m"].max()))

# %% [markdown]
# ### 4.3 Clearance & Beam Coverage
#
# Every new head and tracker must clear every v2 mesh and every floodlight keep sphere; every spot beam must cover the telephoto frame at the declared ranges.

# %%
# test clearance against the v2 geometry and the floodlight keep spheres, and the beams' frame coverage
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
group = BUILD["group"]
v2_boxes = [(str(p.GetPath()), bbox.ComputeWorldBound(p).ComputeAlignedRange()) for p in STAGE.Traverse() if p.IsA(UsdGeom.Mesh) and not str(p.GetPath()).startswith(group)]
new_parts = [(s["name"], s["path"]) for s in BUILD["spots"]] + [(t["name"], t["path"]) for t in BUILD["trackers"]] + [(c["name"] + "Body", c["body_path"]) for c in BUILD["cameras"] if c["role"] == "thermal_zoom"]
KEEP_RADIUS_M = float(json.loads((V2 / "design" / "inspector_design_v2.json").read_text(encoding="utf-8"))["floodlights"]["keep_radius_m"])
centres = ENGINEERING_V2["geometry_provenance"]["floodlights"]["centres"]
clear_rows = []
clear_stage = report.start("CLEARANCE", parts=len(new_parts), v2_meshes=len(v2_boxes))
for name, path in report.track(clear_stage, new_parts, total=len(new_parts)):
    gprims = [p for p in Usd.PrimRange(STAGE.GetPrimAtPath(path)) if p.IsA(UsdGeom.Gprim)]
    lo = np.min([np.asarray(bbox.ComputeWorldBound(p).ComputeAlignedRange().GetMin()) for p in gprims], axis=0)
    hi = np.max([np.asarray(bbox.ComputeWorldBound(p).ComputeAlignedRange().GetMax()) for p in gprims], axis=0)
    hits = [m for m, r in v2_boxes if np.all(lo - CLEARANCE_MARGIN_M < np.asarray(r.GetMax())) and np.all(hi + CLEARANCE_MARGIN_M > np.asarray(r.GetMin()))]
    sphere_gap = min(float(np.linalg.norm(np.clip(np.asarray(c["gimbal_centre_body_m"]), lo, hi) - np.asarray(c["gimbal_centre_body_m"]))) - KEEP_RADIUS_M for c in centres.values())
    clear_rows.append({"part": name, "lo": lo.round(4).tolist(), "hi": hi.round(4).tolist(), "v2_meshes_overlapped": len(hits), "first_overlap": hits[0] if hits else "", "keep_sphere_gap_m": sphere_gap})
CLEARANCE = pd.DataFrame(clear_rows)
tele = [c for c in BUILD["cameras"] if c["role"] == "inspection_telephoto"][0]
tele_rotation = payload.frame_from_axis(np.asarray(tele["optical_axis_body"]), np.asarray(tele["up_body"]))
half = (math.radians(SELECTION["telephoto"]["hfov_deg"]) / 2, math.radians(SELECTION["telephoto"]["vfov_deg"]) / 2)
coverage_rows = [{"spot": s["name"], "range_m": r, "frame_coverage": payload.frame_coverage(np.asarray(s["position_body_m"]), np.asarray(s["beam_body"]), np.asarray(tele["position_body_m"]), tele_rotation, half, spot["beam_half_angle_deg"], r, COVERAGE_SAMPLES)} for s in BUILD["spots"] for r in COVERAGE_RANGES]
COVERAGE = pd.DataFrame(coverage_rows)
RUN.write_text(RUN.dir("tables") / "clearance.csv", CLEARANCE.to_csv(index=False), role="table")
RUN.write_text(RUN.dir("tables") / "beam_coverage.csv", COVERAGE.to_csv(index=False), role="table")
display(CLEARANCE)
display(COVERAGE.pivot_table(index="spot", columns="range_m", values="frame_coverage"))
clear_stage.done("MEASURED", overlapping_parts=int((CLEARANCE["v2_meshes_overlapped"] > 0).sum()), min_keep_gap_m=float(CLEARANCE["keep_sphere_gap_m"].min()), min_coverage=float(COVERAGE["frame_coverage"].min()))

# %% [markdown]
# #### 4.3.1 Thermal Zoom Clearance & Convergence
#
# The zoom's lens body must clear every other payload part as well as the v2 vehicle, and its axis must cross the port telephoto's boresight at the site range it is focused for.

# %%
# check the zoom body against every other payload part and its axis against the telephoto boresight
zoom_cam = next(c for c in BUILD["cameras"] if c["role"] == "thermal_zoom")
tele_ref = next(c for c in BUILD["cameras"] if c["name"] == ZOOM["converge_on"])
zoom_gprims = [p for p in Usd.PrimRange(STAGE.GetPrimAtPath(zoom_cam["body_path"])) if p.IsA(UsdGeom.Gprim)]
z_lo = np.min([np.asarray(bbox.ComputeWorldBound(p).ComputeAlignedRange().GetMin()) for p in zoom_gprims], axis=0)
z_hi = np.max([np.asarray(bbox.ComputeWorldBound(p).ComputeAlignedRange().GetMax()) for p in zoom_gprims], axis=0)
payload_boxes = [(str(p.GetPath()), bbox.ComputeWorldBound(p).ComputeAlignedRange()) for p in STAGE.Traverse() if p.IsA(UsdGeom.Gprim) and str(p.GetPath()).startswith(group) and not str(p.GetPath()).startswith(zoom_cam["body_path"])]
zoom_payload_hits = [m for m, r in payload_boxes if np.all(z_lo - CLEARANCE_MARGIN_M < np.asarray(r.GetMax())) and np.all(z_hi + CLEARANCE_MARGIN_M > np.asarray(r.GetMin()))]
crossing = np.asarray(tele_ref["position_body_m"]) + ZOOM["focus_distance_m"] * np.asarray(tele_ref["optical_axis_body"]) / np.linalg.norm(tele_ref["optical_axis_body"])
zoom_axis = np.asarray(zoom_cam["optical_axis_body"]) / np.linalg.norm(zoom_cam["optical_axis_body"])
offset = crossing - np.asarray(zoom_cam["position_body_m"])
ZOOM_MISS_M = float(np.linalg.norm(offset - (offset @ zoom_axis) * zoom_axis))
ZOOM_TOE_IN_DEG = math.degrees(math.acos(float(np.clip(zoom_axis @ np.asarray(tele_ref["optical_axis_body"]) / np.linalg.norm(tele_ref["optical_axis_body"]), -1, 1))))
ZOOM_CLEARANCE = {"camera": zoom_cam["name"], "body_lo": z_lo.round(4).tolist(), "body_hi": z_hi.round(4).tolist(), "payload_parts_checked": len(payload_boxes), "payload_parts_overlapped": len(zoom_payload_hits), "first_payload_overlap": zoom_payload_hits[0] if zoom_payload_hits else "",
                  "convergence_miss_m": ZOOM_MISS_M, "toe_in_deg": ZOOM_TOE_IN_DEG, "focus_distance_m": ZOOM["focus_distance_m"], "camera_focus_m": float(UsdGeom.Camera(STAGE.GetPrimAtPath(zoom_cam["path"])).GetFocusDistanceAttr().Get())}
RUN.write_json(RUN.dir("tables") / "zoom_clearance.json", ZOOM_CLEARANCE, role="table")
display(pd.DataFrame([ZOOM_CLEARANCE]).T.rename(columns={0: "value"}))
print(f"[ZOOM CHECK] payload_overlaps={len(zoom_payload_hits)} of {len(payload_boxes)} convergence_miss_m={ZOOM_MISS_M:.2e} toe_in_deg={ZOOM_TOE_IN_DEG:.4f} focus_m={ZOOM_CLEARANCE['camera_focus_m']:g}")

# %% [markdown]
# ## 5. Mass & Records
#
# ### 5.1 Mass Properties
#
# The added parts enter the dry mass as lumps at their body positions; the centre of mass and inertia follow by the parallel-axis theorem.

# %%
# compose the v3 dry mass properties
sel_budget = {row["item"]: row for row in SELECTION["budgets"]}
LUMPS = []
lump_stage = report.start("LUMPS", items=len(sel_budget))
payload_cameras = [c for c in BUILD["cameras"] if c["role"] not in ("navigation", "thermal_zoom")]
for c in report.track(lump_stage, payload_cameras, total=len(payload_cameras)):
    per = (sel_budget["telephoto cameras"]["mass_kg"] / 2) if c["role"] == "inspection_telephoto" else (sel_budget["lwir cameras"]["mass_kg"] / 2)
    LUMPS.append({"name": f"PayloadV3/{c['name']}", "mass_kg": per, "center_m": [c["position_body_m"][0], c["position_body_m"][1] - 0.05, c["position_body_m"][2]], "size_m": [0.045, 0.1, 0.045], "basis": "datasheet mass of body and lens (payload_trade_v1), box behind the pupil"})
for c in [c for c in BUILD["cameras"] if c["role"] == "thermal_zoom"]:
    back = float(zoom_body["pupil_gap_m"]) + float(zoom_body["element_m"]) + ZOOM["camera_length_m"] / 2
    LUMPS.append({"name": f"PayloadV3/{c['name']}", "mass_kg": ZOOM["mass_kg"], "center_m": (np.asarray(c["position_body_m"]) - back * np.asarray(c["optical_axis_body"])).tolist(), "size_m": [ZOOM["diameter_m"], ZOOM["camera_length_m"], ZOOM["diameter_m"]], "basis": f"{ZOOM['option']}: Boson datasheet Table 12 camera weight, a cylinder-bounding box behind the pupil"})
for t in BUILD["trackers"]:
    LUMPS.append({"name": f"PayloadV3/{t['name']}", "mass_kg": sel_budget["star trackers"]["mass_kg"] / len(BUILD["trackers"]), "center_m": t["position_body_m"], "size_m": DESIGN["star_trackers"]["size_m"], "basis": "Sagitta datasheet mass"})
for s in BUILD["spots"]:
    LUMPS.append({"name": f"PayloadV3/{s['name']}", "mass_kg": float(DESIGN["spots"]["head_mass_kg"]), "center_m": s["position_body_m"], "size_m": [2 * BUILD["spot_dims"]["housing_radius_m"], BUILD["spot_dims"]["housing_length_m"], 2 * BUILD["spot_dims"]["housing_radius_m"]], "basis": DESIGN["spots"]["head_mass_basis"]})
LUMPS.append({"name": "PayloadV3/Processor", "mass_kg": sel_budget["processor"]["mass_kg"], "center_m": DESIGN["processor"]["center_body_m"], "size_m": DESIGN["processor"]["size_m"], "basis": "S-A2300 datasheet mass bound and dimensions"})
for lump in LUMPS:
    a, b, c = lump["size_m"]
    lump["inertia_com_kg_m2"] = np.diag([lump["mass_kg"] * (b * b + c * c) / 12, lump["mass_kg"] * (a * a + c * c) / 12, lump["mass_kg"] * (a * a + b * b) / 12]).tolist()
MASS = payload.compose_mass(ENGINEERING_V2["dry"], LUMPS)
MASS_V2 = payload.compose_mass(ENGINEERING_V2["dry"], [])
lump_stage.done("MEASURED", lumps=len(LUMPS), dry_kg=round(MASS["mass_kg"], 3))
display(pd.DataFrame([{"record": "v2", "mass_kg": MASS_V2["mass_kg"], "com_y_m": MASS_V2["center_of_mass_body_m"][1], "eigen_min": min(MASS_V2["eigenvalues"])}, {"record": "v3", "mass_kg": MASS["mass_kg"], "com_y_m": MASS["center_of_mass_body_m"][1], "eigen_min": min(MASS["eigenvalues"])}]))
print(f"[MASS] v2_dry_kg={MASS_V2['mass_kg']:.3f} v3_dry_kg={MASS['mass_kg']:.3f} added_kg={MASS['mass_kg'] - MASS_V2['mass_kg']:.3f} com={np.round(MASS['center_of_mass_body_m'], 4).tolist()} eigen={np.round(MASS['eigenvalues'], 3).tolist()}")

# %% [markdown]
# ## 6. Spot Photometry
#
# ### 6.1 Fixture Of The Provisional Head
#
# One spot head's light is cloned from the asset onto the Lambert fixture at two ranges, beside the mission Sun for the in-run camera gain; a wide view at the nearer range reads the beam profile.

# %%
# author the provisional fixture and its views
SAMPLER.set_phase("fixture")
SUN_SOURCE = lampfixture.light_source(MISSION_SCENE, SUN_PRIM)
SPOT_LIGHT = BUILD["spots"][0]["light"]
SPOT_SOURCE = lampfixture.light_source(ASSET, SPOT_LIGHT)
SUN_LUX = float(SUN_SOURCE["attributes"]["inputs:intensity"]["value"])
CAMERA = ENGINEERING_V2["camera"]
WIDTH, HEIGHT = int(round(CAMERA["resolution_pixels"][0] * RESOLUTION_SCALE)), int(round(CAMERA["resolution_pixels"][1] * RESOLUTION_SCALE))
APERTURE_H_MM, APERTURE_V_MM = CAMERA["resolution_pixels"][0] * CAMERA["pixel_pitch_m"] * 1e3, CAMERA["resolution_pixels"][1] * CAMERA["pixel_pitch_m"] * 1e3


def fixture_cases(source: dict, power_lm: float, tag: str) -> list[dict]:
    """The Sun case and one spot case per range at the given authored power."""
    cases = [{"name": "sun_mission", "source": SUN_SOURCE, "light_position": (0.0, 0.0, DISTANT_HEIGHT_M), "emit_toward": (0.0, 0.0, -1.0), "expected_lux": SUN_LUX}]
    case_stage = report.start("FIXTURE CASES", tag=tag, distances=len(SPOT_DISTANCES))
    for d in report.track(case_stage, SPOT_DISTANCES, total=len(SPOT_DISTANCES)):
        cases.append({"name": f"{tag}_d{int(d):02d}", "source": source, "overrides": {"photometric:power": float(power_lm)}, "light_position": (0.0, 0.0, d), "emit_toward": (0.0, 0.0, -1.0), "distance_m": d, "expected_lux": spot["on_axis_cd"] / d**2})
    case_stage.done("MEASURED", cases=len(cases))
    return cases


def fixture_views(cases: list[dict], *, profile_case: str | None) -> list[dict]:
    """A downward view of each case's target, exposed for its expected panel radiance, plus an optional wide profile view."""
    views = []
    view_stage = report.start("FIXTURE VIEWS", cases=len(cases))
    for case in report.track(view_stage, cases, total=len(cases)):
        lx, ly, lz = case["light_position"]
        eye = (lx + CAMERA_OFFSET_M, ly, lz) if case.get("distance_m") else (lx, ly, lz)
        exposure = lampfixture.exposure_for_level(TARGET_LEVEL, lampfixture.lambert_radiance(PANEL_ALBEDO, case["expected_lux"]), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=GAIN_RATIO_PUBLISHED)
        base = {"position": list(eye), "look_at": [eye[0], eye[1], 0.0], "up": [0.0, 1.0, 0.0], "exposure_time_s": exposure, "horizontal_aperture_mm": APERTURE_H_MM, "vertical_aperture_mm": APERTURE_V_MM, "variant": {"set": lampfixture.VARIANT_SET, "selection": case["name"]}, "require_semantic_classes": 1}
        views.append({**base, "name": case["name"], "focal_length_mm": CAMERA["focal_length_m"] * 1e3})
        if case["name"] == profile_case:
            views.append({**base, "name": f"{case['name']}__profile", "focal_length_mm": PROFILE_FOCAL_MM})
    view_stage.done("MEASURED", views=len(views))
    return views


CASES_A = fixture_cases(SPOT_SOURCE, PROVISIONAL_LM, "spot_provisional")
FIXTURE_A = lampfixture.author(RUN.dir("stages") / "spot_fixture_provisional.usda", CASES_A, panel_albedo=PANEL_ALBEDO, panel_half_m=PANEL_HALF_M, mirror_centre=(400.0, 0.0, 0.0), mirror_half_m=1.0, mirror_colour=(1.0, 0.766, 0.336), mirror_roughness=0.1)
VIEWS_A = fixture_views(CASES_A, profile_case=CASES_A[1]["name"])
display(pd.DataFrame(FIXTURE_A["cases"])[["case", "lights", "photometric:power", "inputs:shaping:cone:angle", "inputs:shaping:cone:softness"]])
print(f"[FIXTURE A] cases={len(CASES_A)} views={len(VIEWS_A)} frame={WIDTH}x{HEIGHT} provisional_lm={PROVISIONAL_LM:,.1f} spot_light={SPOT_LIGHT}")

# %% [markdown]
# ### 6.2 Provisional Capture
#
# One launch renders the fixture; the denoiser stays off and the firefly filter is held off for unbiased radiance.

# %%
# render the provisional fixture
SAMPLER.set_phase("capture_fixture")
print(f"[REQUEST before] views={len(VIEWS_A)} spp={FIXTURE_SPP} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib}")
allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what="spot fixture and exterior captures")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)


def request(name: str, stage_path: Path, views: list[dict], *, spp: int, width: int, height: int, variant_prim: str) -> dict:
    """One capture request on the shared knobs."""
    accumulate = ["--accumulate-total"] if spp > SPP_PER_ITERATION else []
    return {"name": name, "stage_path": stage_path, "views": views, "out_dir": RUN.dir("renders") / name, "log_path": RUN.dir("logs") / f"capture_{name}.log", "width": width, "height": height, "total_spp": spp, "knobs": dict(K.values()), "exposure_mode": "fixed",
            "exposure_time_s": float(views[0]["exposure_time_s"]), "calibration_view": views[0]["name"], "annotators": ANNOTATORS, "require_semantic_classes": 1, "timeout_s": CAPTURE_TIMEOUT_S, "launch_settings": LAUNCH_SETTINGS or None, "cache": CACHE, "extra_flags": ["--variant-prim", variant_prim, "--no-fail-on-saturated", *accumulate]}


RESULT_A = renderstage.capture_many({"fixture_provisional": request("fixture_provisional", Path(FIXTURE_A["path"]), VIEWS_A, spp=FIXTURE_SPP, width=WIDTH, height=HEIGHT, variant_prim=lampfixture.FIXTURE_ROOT)}, workers=CAPTURE_WORKERS)["fixture_provisional"]
print(f"[CAPTURE A] status={RESULT_A.status} views={RESULT_A.report.get('views', 0)} seconds={RESULT_A.elapsed_s:.1f}")
if not RESULT_A.ok:
    raise RuntimeError(f"provisional fixture did not complete: {RESULT_A.reason}")

# %% [markdown]
# ### 6.3 Gain, On-Axis Intensity & Profile
#
# The Sun panel fixes the in-run gain; each spot case's on-axis intensity follows from its panel radiance; the wide view gives intensity against angle from the beam axis.

# %%
# measure the gain, the on-axis intensities and the beam profile on the device
LUMA_W = xp.asarray(lampfixture.LUMA)


def read_case(result, view: dict, distance: float | None) -> dict:
    """Patch luma, its gain hypothesis and the panel's world points for one view."""
    loaded = renders.load_view(result.out_dir, view["name"])
    side = loaded["sidecar"]
    hdr = xp.asarray(loaded["arrays"]["HdrColor"])[..., :3].astype(xp.float64) @ LUMA_W
    depth = xp.asarray(loaded["arrays"]["distance_to_camera"]).astype(xp.float64)
    labels = loaded["labels"]["annotators"]["semantic_segmentation"]["idToLabels"]
    panel_ids = [int(i) for i, e in labels.items() if e.get("class", "") == lampfixture.PANEL_CLASS]
    panel = xp.isin(xp.asarray(loaded["arrays"]["semantic_segmentation"]), xp.asarray(panel_ids)) & xp.isfinite(depth) & (depth > 0)
    world = lampfixture.backproject(xp.where(panel, depth, 0.0), side["camera_to_world"], side["camera_intrinsics"], xp=xp)
    radius = PATCH_FRACTION * (distance or DISTANT_HEIGHT_M)
    patch = panel & (xp.linalg.norm(world[..., :2], axis=-1) <= radius)
    gain = lampfixture.camera_level(1.0, exposure_time_s=float(side["exposure"]["exposure_time_s"]), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=1.0)
    rgb_patch = (xp.asarray(loaded["arrays"]["HdrColor"])[..., :3].astype(xp.float64))[patch].mean(axis=0)
    return {"hdr": hdr, "panel": panel, "world": world, "gain": gain, "patch_mean": float(hdr[patch].mean()), "patch_px": int(patch.sum()), "rgb": cp.asnumpy(rgb_patch / (rgb_patch @ LUMA_W)), "renderer": side["renderer"], "spp": int(side["accumulation"]["effective_spp"])}


def measure(result, cases: list[dict], views: list[dict]) -> tuple[pd.DataFrame, float, dict]:
    """In-run gain from the Sun case and on-axis intensity of every spot case."""
    by_name = {v["name"]: v for v in views}
    sun = read_case(result, by_name["sun_mission"], None)
    gain_ratio = sun["patch_mean"] / (sun["gain"] * lampfixture.lambert_radiance(PANEL_ALBEDO, SUN_LUX))
    rows, frames = [], {}
    for case in cases[1:]:
        f = read_case(result, by_name[case["name"]], case["distance_m"])
        lux = math.pi * f["patch_mean"] / (f["gain"] * gain_ratio) / PANEL_ALBEDO
        rows.append({"case": case["name"], "distance_m": case["distance_m"], "authored_lm": case["overrides"]["photometric:power"], "patch_px": f["patch_px"], "lux": lux, "on_axis_cd": lux * case["distance_m"] ** 2, "cd_per_lm": lux * case["distance_m"] ** 2 / case["overrides"]["photometric:power"], "renderer": f["renderer"], "spp": f["spp"], "rgb": f["rgb"].round(4).tolist()})
        frames[case["name"]] = f
    return pd.DataFrame(rows), gain_ratio, frames


SPOT_A, GAIN_A, FRAMES_A = measure(RESULT_A, CASES_A, VIEWS_A)
K_SPOT = float(SPOT_A["cd_per_lm"].mean())
SPREAD_A = float((SPOT_A["cd_per_lm"].max() - SPOT_A["cd_per_lm"].min()) / K_SPOT)
profile = read_case(RESULT_A, next(v for v in VIEWS_A if v["name"].endswith("__profile")), SPOT_DISTANCES[0])
light = xp.asarray([0.0, 0.0, SPOT_DISTANCES[0]])
rel = profile["world"] - light
dist = xp.linalg.norm(rel, axis=-1)
theta = xp.degrees(xp.arccos(xp.clip(-rel[..., 2] / dist, -1.0, 1.0)))
lux_px = math.pi * profile["hdr"] / (profile["gain"] * GAIN_A) / PANEL_ALBEDO
cd_px = lux_px * dist**2 / xp.cos(xp.radians(theta))
edges = np.arange(0.0, PROFILE_MAX_DEG + PROFILE_BIN_DEG, PROFILE_BIN_DEG)
profile_rows = []
profile_stage = report.start("PROFILE", bins=len(edges) - 1)
for lo, hi in report.track(profile_stage, list(zip(edges[:-1], edges[1:])), total=len(edges) - 1):
    sel = profile["panel"] & (theta >= lo) & (theta < hi)
    n = int(sel.sum())
    profile_rows.append({"theta_lo_deg": lo, "theta_hi_deg": hi, "pixels": n, "intensity_cd": float(cd_px[sel].mean()) if n else float("nan")})
PROFILE = pd.DataFrame(profile_rows)
profile_stage.done("MEASURED", bins=int(PROFILE["intensity_cd"].notna().sum()))
RUN.write_text(RUN.dir("tables") / "spot_provisional.csv", SPOT_A.to_csv(index=False), role="table")
RUN.write_text(RUN.dir("tables") / "spot_profile.csv", PROFILE.to_csv(index=False), role="table")
display(SPOT_A)
print(f"[SPOT A] gain_ratio={GAIN_A:.6f} published={GAIN_RATIO_PUBLISHED:.6f} cd_per_lm={K_SPOT:.4f} spread={SPREAD_A:.5f} hard_cone_cd_per_lm={lampfixture.hard_cone_intensity(1.0, spot['beam_half_angle_deg']):.3f} profile_bins={int(PROFILE['intensity_cd'].notna().sum())}")

# %% [markdown]
# ### 6.4 Final Power & Calibration Record
#
# Intensity is linear in authored power in RTX (lamp_photometry_v1 measured the 4x lamp at 3.996 times the v2 lamp), so the final power is the target intensity over the measured candela per lumen; the heads are re-authored and the raster lane's calibration record gains the spot cone.

# %%
# re-author the heads at their final power and write the calibration record
FINAL_LM = spot["on_axis_cd"] / K_SPOT
STAGE = Usd.Stage.Open(str(ASSET))
power_stage = report.start("FINAL POWER", heads=len(BUILD["spots"]))
for s in report.track(power_stage, BUILD["spots"], total=len(BUILD["spots"])):
    STAGE.GetPrimAtPath(s["light"]).GetAttribute("photometric:power").Set(float(FINAL_LM))
power_stage.done("MEASURED", final_lm=round(FINAL_LM, 1))
STAGE.GetRootLayer().Save()
SPOT_POWER = {"provisional_lm": PROVISIONAL_LM, "final_lm": FINAL_LM, "cd_per_lm": K_SPOT, "spread": SPREAD_A, "target_cd": spot["on_axis_cd"], "basis": "RTX cd per authored lm measured on the provisional head (tables/spot_provisional.csv)"}
v2_cal = json.loads(LAMP_CALIBRATION.read_text(encoding="utf-8"))
on_axis_profile = float(PROFILE["intensity_cd"].iloc[0])
spot_entry = {"cone_deg": float(SPOT_SOURCE["attributes"]["inputs:shaping:cone:angle"]["value"]), "softness": float(SPOT_SOURCE["attributes"]["inputs:shaping:cone:softness"]["value"]), "color_temperature_k": float(SPOT_SOURCE["attributes"]["inputs:colorTemperature"]["value"]), "authored_color": [1.0, 1.0, 1.0],
              "rendered_rgb": [float(v) for v in np.mean([r for r in SPOT_A["rgb"]], axis=0)], "cd_per_lm": K_SPOT, "cd_per_lm_spread": SPREAD_A, "cases": SPOT_A[["case", "authored_lm", "on_axis_cd", "cd_per_lm"]].to_dict(orient="records"),
              "profile_deg": [0.0] + [float((r.theta_lo_deg + r.theta_hi_deg) / 2) for r in PROFILE.itertuples() if np.isfinite(r.intensity_cd)], "profile_rel": [1.0] + [float(r.intensity_cd / on_axis_profile) for r in PROFILE.itertuples() if np.isfinite(r.intensity_cd)]}
CALIBRATION = {"schema": "rtx-spot-calibration-v1", "written_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "source_run": documents.sealed(RUN.root, RECORDS_ROOT), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "meaning": v2_cal["meaning"], "entries": [*v2_cal["entries"], spot_entry],
               "inherits": {"record": "tools/observatory/spot_calibration_record.py over the lamp_photometry_v1 run", "source_run": documents.sealed(v2_cal["source_run"], RECORDS_ROOT), "slurm_job_id": v2_cal.get("slurm_job_id"), "sha256": documents.sha256(LAMP_CALIBRATION)}}
CALIBRATION_PATH = RUN.write_json(PACKAGE / "calibration" / "rtx_spot_calibration_v3.json", CALIBRATION, role="report")
display(pd.DataFrame([SPOT_POWER]).T.rename(columns={0: "value"}))
print(f"[FINAL] final_lm={FINAL_LM:,.1f} provisional_lm={PROVISIONAL_LM:,.1f} ratio={FINAL_LM / PROVISIONAL_LM:.4f} calibration={CALIBRATION_PATH} entries={len(CALIBRATION['entries'])}")

# %% [markdown]
# ### 6.5 Records
#
# The engineering record, measurement sheet v1.2, mission contract v1.4 draft and fault families, each from its frozen predecessor plus this build's values.

# %%
# write the v3 records into the package
print(f"[RECORDS before] package={PACKAGE} sheet={SHEET_PATH} contract={CONTRACT_PATH}")
SELECTION_CITED = documents.sealed(SELECTION_PATH, RECORDS_ROOT)
SOURCES = {"design": f"{DESIGN_PATH.relative_to(TEAM_ROOT)}@{documents.sha256(DESIGN_PATH)[:16]}", "selection": f"{SELECTION_CITED}@{documents.sha256(SELECTION_PATH)[:16]}", "zoom_selection": f"{ZOOM['selection_source']}@{documents.sha256(ZOOM_SELECTION_PATH)[:16]}", "augmented_selection": "payload_selection_v3.json", "calibration": documents.sealed(CALIBRATION_PATH, RECORDS_ROOT, PACKAGE)}
ENGINEERING_V3 = documents.engineering_v3(ENGINEERING_V2, MASS, LUMPS, SELECTION, BUILD, SPOT_POWER, SOURCES)
RUN.write_json(PACKAGE / "engineering_v3.json", ENGINEERING_V3, role="report")
RUN.write_json(PACKAGE / "payload_selection_v3.json", SELECTION, role="report")
CANDIDATE_PACKAGE = PUBLICATION
SHEET_V1_2 = documents.sheet_v1_2(SHEET, SHEET_PATH, BUILD, SELECTION, SPOT_POWER, CANDIDATE_PACKAGE, str(DESIGN_PATH.relative_to(TEAM_ROOT)))
ZOOM_BLOCKS = documents.zoom_sheet_blocks(BUILD, ZOOM, str(DESIGN_PATH.relative_to(TEAM_ROOT)), CANDIDATE_PACKAGE)
SHEET_V1_2["mounts"]["thermal_zoom"] = ZOOM_BLOCKS["mount"]
SHEET_V1_2["sensors"]["thermal_zoom"] = ZOOM_BLOCKS["sensor"]
SHEET_V1_2["change_from_v1_1"] += "; adds mounts.thermal_zoom and sensors.thermal_zoom, the long-lens thermal camera thermal_zoom_sweep_v1 selected"
RUN.write_text(PACKAGE / "inspector_spec_v1_2.yaml", "# Inspector measurement sheet v1.2 draft, written by notebooks/experiments/inspector_physics/inspector_v3_build_v2.py; regenerate it, never edit it by hand.\n" + yaml.safe_dump(SHEET_V1_2, sort_keys=False, width=200), role="report")
QUANTITIES = [
    {"id": "inspector_dry_mass_v3", "quantity": "inspector dry mass with the v3 payload", "value": round(MASS["mass_kg"], 6), "units": "kg", "frame": "inspector body", "time_context": "constant", "classification": "engineering_assumption", "source": f"{CANDIDATE_PACKAGE}/engineering_v3.json#dry.mass_kg_v3"},
    {"id": "telephoto_focal_length", "quantity": "inspection telephoto focal length", "value": SELECTION["telephoto"]["focal_m"], "units": "m", "frame": "camera", "time_context": "constant", "classification": "real_reference", "source": "config/observatory/inspector_payload_candidates_v3.yaml#va_lcm_150mm_f4.focal_length_m"},
    {"id": "spot_on_axis_intensity", "quantity": "strobed spot head on-axis intensity", "value": spot["on_axis_cd"], "units": "cd", "frame": "spot head", "time_context": "during a strobe pulse", "classification": "engineering_assumption", "source": f"{SELECTION_CITED}#spot.on_axis_cd"},
    {"id": "spot_duty", "quantity": "strobe duty cycle during shadow inspection", "value": spot["duty"], "units": "fraction", "frame": "not applicable", "time_context": "shadow inspection", "classification": "configuration", "source": f"{SELECTION_CITED}#spot.duty"},
    {"id": "thermal_zoom_focal_length", "quantity": "thermal zoom focal length", "value": ZOOM["focal_m"], "units": "m", "frame": "camera", "time_context": "constant", "classification": "real_reference", "source": ZOOM["lens_source"]},
    {"id": "thermal_zoom_site_range", "quantity": "range the inspector holds from a mapped damage site for the thermal zoom", "value": ZOOM["focus_distance_m"], "units": "m", "frame": "site", "time_context": "site inspection", "classification": "configuration", "source": ZOOM["selection_source"]},
    {"id": "processor_power", "quantity": "onboard processor power in its default mode", "value": sel_budget["processor"]["power_w"], "units": "W", "frame": "not applicable", "time_context": "while powered", "classification": "real_reference", "source": "config/observatory/inspector_payload_candidates_v3.yaml#aitech_s_a2300.power_w_default"},
]
CONTRACT_V1_4 = documents.contract_v1_4_draft(CONTRACT, CONTRACT_PATH, CANDIDATE_PACKAGE, "interface/v2/inspector_spec_v1_2.yaml", QUANTITIES)
RUN.write_text(PACKAGE / "mission_contract_v1_4.yaml", "# Mission contract v1.4 draft, written by notebooks/experiments/inspector_physics/inspector_v3_build_v2.py; it freezes only through the adoption gate.\n" + yaml.safe_dump(CONTRACT_V1_4, sort_keys=False, width=200), role="report")
FAULTS = documents.fault_families_v3(BUILD, SELECTION)
RUN.write_text(PACKAGE / "inspector_faults_v3.yaml", yaml.safe_dump(FAULTS, sort_keys=False, width=200), role="report")
(PACKAGE / "design").mkdir(exist_ok=True)
shutil.copy2(DESIGN_PATH, PACKAGE / "design" / DESIGN_PATH.name)
fault_prims_ok = all(STAGE.GetPrimAtPath(p).IsValid() for f in FAULTS["families"] for p in f["acts_on"])
REPRODUCE = dict(schema="jwst-asset-reproduce-v1", repository="jwst-inspect/jwst_inspect", commit=GIT["commit"],
                 entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {GIT['commit']} && python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} && sbatch --gres=shard:user:3 --comment=\"$(jwst-gpu-plan comment <plan>)\" sbatch/run_{EXPERIMENT}.sbatch; the package is outputs/runs/<run>/package",
                 environment=f"kernel jwst-dt from the shared Miniforge with environment/jwst-dt.requirements.lock at the commit; RTX captures in {container.DEFAULT_IMAGE}",
                 run_record=documents.sealed(ATTEMPT_ROOT, RECORDS_ROOT), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                 inputs=[{"path": str(p), "sha256": documents.sha256(p)} for p in (V2 / "inspector_microsat_v2.usd", V2 / "engineering.json", V2 / "PUBLICATION_MANIFEST.csv")],
                 upstream_runs=[{"experiment": "payload_trade_v1", "consumed": SELECTION_CITED, "sha256": documents.sha256(SELECTION_PATH)}, {"experiment": "thermal_zoom_sweep_v1", "consumed": ZOOM["selection_source"], "sha256": documents.sha256(ZOOM_SELECTION_PATH)}, {"experiment": "lamp_photometry_v1", "consumed": CALIBRATION["inherits"]["source_run"], "record": CALIBRATION["inherits"]["record"], "sha256": CALIBRATION["inherits"]["sha256"]}],
                 deliverable="digital_twin/inspector_microsat", version=Path(PUBLICATION).name, task_cards=["G1-08", "G1-23", "G1-14", "G1-27", "G1-24"])
RUN.write_json(PACKAGE / "REPRODUCE.json", REPRODUCE, role="report")
print(f"[REPRODUCE] commit={REPRODUCE['commit'][:12]} run_record={REPRODUCE['run_record']} inputs={len(REPRODUCE['inputs'])}")
print(f"[RECORDS] engineering_dry_kg={ENGINEERING_V3['dry']['mass_kg_v3']:.3f} sheet_keys_added={sorted(set(SHEET_V1_2) - set(SHEET))} contract_quantities_added={len(QUANTITIES)} fault_families={len(FAULTS['families'])} fault_prims_valid={fault_prims_ok}")

# %% [markdown]
# ## 7. Exterior Renders
#
# ### 7.1 Showroom & Verification Fixture
#
# The showroom holds the inspector once with a variant per asset, lit by the mission Sun or left dark with a Lambert panel ahead at the inspection standoff; the verification fixture clones the final head.

# %%
# author the showroom and the final-power verification fixture
SAMPLER.set_phase("showroom")
print(f"[SHOWROOM before] assets=v2,v3 panel_m={SHOWROOM_PANEL_M} sun_toward={SHOWROOM_SUN_TOWARD}")
SHOWROOM = payload.author_showroom(RUN.dir("stages") / "showroom.usda", {"v2": str(V2 / "inspector_microsat_v2.usd"), "v3": str(ASSET)}, SUN_SOURCE, tuple(SHOWROOM_SUN_TOWARD), panel_distance_m=SHOWROOM_PANEL_M, panel_half_m=SHOWROOM_PANEL_HALF_M, panel_albedo=PANEL_ALBEDO, label_class=lampfixture.PANEL_CLASS)
sun_exposure = lampfixture.exposure_for_level(TARGET_LEVEL, lampfixture.lambert_radiance(PANEL_ALBEDO, SUN_LUX), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=GAIN_RATIO_PUBLISHED) * 2.0**HERO_SUN_STOPS
dark_lux = len(BUILD["spots"]) * spot["on_axis_cd"] / SHOWROOM_PANEL_M**2
dark_exposure = lampfixture.exposure_for_level(TARGET_LEVEL, lampfixture.lambert_radiance(PANEL_ALBEDO, dark_lux), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=GAIN_RATIO_PUBLISHED)
POSES = {"three_quarter": ([3.2, 4.2, 1.8], [0.0, 0.05, 0.0], "sun", sun_exposure), "front": ([0.0, 5.0, 0.5], [0.0, 0.0, 0.0], "sun", sun_exposure), "top": ([1.6, 2.4, 4.2], [0.0, 0.0, 0.0], "sun", sun_exposure), "payload_closeup": ([1.1, 2.0, 0.9], [0.0, 0.35, 0.0], "sun", sun_exposure), "dark_panel": ([2.6, -4.0, 1.6], [0.0, SHOWROOM_PANEL_M / 2, 0.0], "dark", dark_exposure)}
HERO_VIEWS = [{"name": f"{asset}__{pose}", "position": eye, "look_at": look, "up": [0.0, 0.0, 1.0], "exposure_time_s": exposure, "focal_length_mm": HERO_FOCAL_MM, "horizontal_aperture_mm": HERO_APERTURE_MM, "vertical_aperture_mm": HERO_APERTURE_MM * HERO_HEIGHT / HERO_WIDTH, "variant": {"set": "asset", "selection": asset},
               "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": lighting}], "require_semantic_classes": 1} for pose, (eye, look, lighting, exposure) in POSES.items() for asset in ("v2", "v3")]
FINAL_SOURCE = lampfixture.light_source(ASSET, SPOT_LIGHT)
CASES_C = fixture_cases(FINAL_SOURCE, FINAL_LM, "spot_final")
FIXTURE_C = lampfixture.author(RUN.dir("stages") / "spot_fixture_final.usda", CASES_C, panel_albedo=PANEL_ALBEDO, panel_half_m=PANEL_HALF_M, mirror_centre=(400.0, 0.0, 0.0), mirror_half_m=1.0, mirror_colour=(1.0, 0.766, 0.336), mirror_roughness=0.1)
VIEWS_C = fixture_views(CASES_C, profile_case=None)
print(f"[SHOWROOM] views={len(HERO_VIEWS)} frame={HERO_WIDTH}x{HERO_HEIGHT} sun_exposure_s={sun_exposure:.4g} dark_lux={dark_lux:,.0f} dark_exposure_s={dark_exposure:.4g} final_fixture_cases={len(CASES_C)} final_source_lm={FINAL_SOURCE['attributes']['photometric:power']['value']:.1f}")

# %% [markdown]
# ### 7.2 Exterior & Verification Captures
#
# Two launches in sequence: the showroom at the hero size, then the verification fixture at the fixture size.

# %%
# render the showroom and the final-power fixture
SAMPLER.set_phase("capture_final")
REQUESTS_B = {"showroom": request("showroom", Path(SHOWROOM["path"]), HERO_VIEWS, spp=HERO_SPP, width=HERO_WIDTH, height=HERO_HEIGHT, variant_prim="/World/Inspector"),
              "fixture_final": request("fixture_final", Path(FIXTURE_C["path"]), VIEWS_C, spp=FIXTURE_SPP, width=WIDTH, height=HEIGHT, variant_prim=lampfixture.FIXTURE_ROOT)}
RESULTS_B = renderstage.capture_many(REQUESTS_B, workers=CAPTURE_WORKERS)
print("[CAPTURE B] " + " ".join(f"{name}={result.status}/{result.report.get('views', 0)}/{result.elapsed_s:.1f}s" for name, result in RESULTS_B.items()))
failed = {n: r.reason for n, r in RESULTS_B.items() if not r.ok}
if failed:
    raise RuntimeError(f"captures did not complete: {failed}")
SPOT_C, GAIN_C, _ = measure(RESULTS_B["fixture_final"], CASES_C, VIEWS_C)
SPOT_C["over_target"] = SPOT_C["on_axis_cd"] / spot["on_axis_cd"]
RUN.write_text(RUN.dir("tables") / "spot_final.csv", SPOT_C.to_csv(index=False), role="table")
display(SPOT_C)
print(f"[SPOT C] gain_ratio={GAIN_C:.6f} over_target={SPOT_C['over_target'].round(4).tolist()}")

# %% [markdown]
# ### 7.3 Exterior Figure
#
# The v2 and v3 inspectors side by side in sunlight from three angles and a close view of the payload face, and from behind in darkness lighting the panel at the inspection standoff.

# %%
# assemble the exterior comparison figure
print(f"[FIGURE before] poses={len(POSES)} assets=2")
fig, axes = plt.subplots(len(POSES), 2, figsize=(16, 4.6 * len(POSES)))
panel_levels = {}
for i, pose in enumerate(POSES):
    for j, asset in enumerate(("v2", "v3")):
        loaded = renders.load_view(RESULTS_B["showroom"].out_dir, f"{asset}__{pose}")
        rgb = np.asarray(loaded["arrays"]["rgb"])[..., :3]
        axes[i, j].imshow(rgb)
        axes[i, j].set(title=f"{asset}: {pose.replace('_', ' ')}", xticks=[], yticks=[])
        if pose == "dark_panel":
            hdr = np.asarray(loaded["arrays"]["HdrColor"])[..., :3] @ lampfixture.LUMA
            labels = loaded["labels"]["annotators"]["semantic_segmentation"]["idToLabels"]
            ids = [int(k) for k, e in labels.items() if e.get("class", "") == lampfixture.PANEL_CLASS]
            mask = np.isin(np.asarray(loaded["arrays"]["semantic_segmentation"]), ids)
            panel_levels[asset] = float(np.median(hdr[mask])) if mask.any() else float("nan")
fig.tight_layout()
FIGURE = figures.publish(fig, RUN.dir("figures") / "v2_v3_exterior.png", subject="the v2 and v3 inspectors in sunlight from three angles and a payload close view, and in darkness lighting a panel at the inspection standoff", sidecar={"poses": {k: {"eye": v[0], "look_at": v[1], "lighting": v[2], "exposure_s": v[3]} for k, v in POSES.items()}, "panel_median_level": panel_levels, "hero_spp": HERO_SPP, "spot_final_lm": FINAL_LM}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE} dark_panel_median_level={panel_levels}")

# %% [markdown]
# ## 8. Payload Demonstrations
#
# ### 8.1 Demonstration Stage
#
# The v3 inspector alone at the origin, lit by the mission Sun for close views of each addition, from over the three-quarter camera's shoulder or from nearly straight ahead so the Sun reaches into the telescope barrel and the housings, or dark with its floodlights off and a Lambert panel ahead at each demonstration range, so the four strobed spot heads are the only light on the panel.

# %%
# author the demonstration stage
SAMPLER.set_phase("demonstration")
FLOOD_LIGHTS = [g["light"] for g in inspector_aim.lamp_gimbals(Usd.Stage.Open(str(ASSET)), payload.ROOT)]
print(f"[DEMO before] ranges_m={DEMO_RANGES} panel_half_m={DEMO_PANEL_HALF_M} flood_lights={len(FLOOD_LIGHTS)} spots={len(BUILD['spots'])}")
DEMO = payload.author_demo_stage(RUN.dir("stages") / "demonstration.usda", str(ASSET), SUN_SOURCE, {"studio": tuple(SHOWROOM_SUN_TOWARD), "studio_axial": tuple(CLOSEUP_SUN_TOWARD)}, panel_ranges_m=DEMO_RANGES, panel_half_m=DEMO_PANEL_HALF_M, panel_albedo=PANEL_ALBEDO, label_class=lampfixture.PANEL_CLASS, flood_lights=FLOOD_LIGHTS)
demo_stage = Usd.Stage.Open(DEMO["path"])
demo_stage.SetEditTarget(demo_stage.GetSessionLayer())
demo_lights = {}
lights_stage = report.start("DEMO LIGHTING", variants=len(DEMO["lighting"]))
for lighting in report.track(lights_stage, DEMO["lighting"], total=len(DEMO["lighting"])):
    demo_stage.GetPrimAtPath("/World/Environment").GetVariantSet("lighting").SetVariantSelection(lighting)
    demo_stage.GetPrimAtPath("/World/Inspector").GetVariantSet("floods").SetVariantSelection("off")
    demo_lights[lighting] = sorted(str(p.GetPath()).rsplit("/", 2)[-2] for p in demo_stage.Traverse() if p.HasAPI(UsdLux.LightAPI) and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible)
lights_stage.done("MEASURED", visible={k: len(v) for k, v in demo_lights.items()})
display(pd.DataFrame([{"lighting": k, "visible_lights": len(v), "lights": ", ".join(v)} for k, v in demo_lights.items()]))
print(f"[DEMO] stage={DEMO['path']} lighting={DEMO['lighting']} floods={DEMO['floods']} visible_per_lighting={ {k: len(v) for k, v in demo_lights.items()} }")

# %% [markdown]
# ### 8.2 Close Views Of Each Addition
#
# Each addition is framed from in front of and above its own axis, at a distance that fits its bounds in a 50 mm view, or beyond the capture camera's near plane with a longer lens where that distance falls inside it: the telephoto pair in the bore of the v2 barrel, the LWIR pair in the former multispectral housings, the thermal zoom on the bus panel, one spot head on its bracket, the star tracker pair on the upper deck, and the whole payload face.

# %%
# lay out one sunlit close view per addition
closeup_bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
by_role = {role: [c for c in BUILD["cameras"] if c["role"] == role] for role in ("inspection_telephoto", "thermal", "thermal_zoom")}
GROUPS = {"telephoto_pair": {"paths": [c["body_path"] for c in by_role["inspection_telephoto"]], "axis": by_role["inspection_telephoto"][0]["optical_axis_body"], "up": [0.0, 0.0, 1.0], "label": f"{SELECTION['telephoto']['option']} pair, {SELECTION['telephoto']['hfov_deg']:.2f} by {SELECTION['telephoto']['vfov_deg']:.2f} deg", "lighting": "studio_axial"},
          "lwir_pair": {"paths": [c["body_path"] for c in by_role["thermal"]], "axis": by_role["thermal"][0]["optical_axis_body"], "up": [0.0, 0.0, 1.0], "label": f"{SELECTION['lwir']['option']} pair, {SELECTION['lwir']['hfov_deg']:.1f} by {SELECTION['lwir']['vfov_deg']:.1f} deg", "lighting": "studio_axial"},
          "thermal_zoom": {"paths": [c["body_path"] for c in by_role["thermal_zoom"]], "axis": by_role["thermal_zoom"][0]["optical_axis_body"], "up": [0.0, 0.0, 1.0], "label": f"Boson 640, {ZOOM['focal_m'] * 1e3:.1f} mm lens, {ZOOM['hfov_deg']:.1f} by {ZOOM['vfov_deg']:.1f} deg, focused at {ZOOM['focus_distance_m']:g} m", "lighting": "studio_axial"},
          "spot_head": {"paths": [BUILD["spots"][0]["path"], BUILD["spots"][0]["bracket"]], "axis": BUILD["spots"][0]["beam_body"], "up": [0.0, 0.0, 1.0], "label": f"strobed spot head, {SELECTION['spot']['on_axis_cd'] / 1e6:.2f} Mcd on axis, {SELECTION['spot']['beam_half_angle_deg']:.2f} deg half angle", "lighting": "studio_axial"},
          "star_trackers": {"paths": [t["path"] for t in BUILD["trackers"]], "axis": np.mean([t["boresight_body"] for t in BUILD["trackers"]], axis=0).tolist(), "up": [0.0, 1.0, 0.0], "label": f"Sagitta star tracker pair, boresights {math.degrees(math.acos(BUILD['trackers'][0]['boresight_body'][2])):.0f} deg off zenith", "lighting": "studio"},
          "payload_face": {"paths": [f"{BUILD['group']}/Cameras", f"{BUILD['group']}/Spots", f"{BUILD['group']}/StarTrackers"], "axis": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0], "label": "the v3 payload face", "lighting": "studio_axial"}}
hfov = 2 * math.atan(HERO_APERTURE_MM / 2 / CLOSEUP_FOCAL_MM)
near_probe_stage = Usd.Stage.CreateInMemory()
NEAR_PLANE_M = float(UsdGeom.Camera.Define(near_probe_stage, "/NearPlane").GetClippingRangeAttr().Get()[0])
print(f"[CLOSE VIEWS before] near_plane_m={NEAR_PLANE_M} (the capture camera's USD default clipping range) margin={CLOSEUP_NEAR_MARGIN} base_focal_mm={CLOSEUP_FOCAL_MM} fill={CLOSEUP_FILL}")
# the launch's exposure probe reads its first view, so a sunlit three-quarter view of the whole vehicle leads; the close views are mostly dark anodised and optical black
reference_eye, reference_look = POSES["three_quarter"][0], POSES["three_quarter"][1]
CLOSEUP_REFERENCE = {"name": "closeup__reference", "position": reference_eye, "look_at": reference_look, "up": [0.0, 0.0, 1.0], "exposure_time_s": sun_exposure, "focal_length_mm": HERO_FOCAL_MM, "horizontal_aperture_mm": HERO_APERTURE_MM, "vertical_aperture_mm": HERO_APERTURE_MM * HERO_HEIGHT / HERO_WIDTH,
                     "variant": {"set": "floods", "selection": "off"}, "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": "studio"}], "require_semantic_classes": 1}
CLOSEUP_VIEWS, closeup_rows = [], []


def world_bounds(path: str) -> tuple[np.ndarray, np.ndarray]:
    """World bounds of an asset prim as composed on the demonstration stage."""
    box = closeup_bbox.ComputeWorldBound(demo_stage.GetPrimAtPath(path.replace(payload.ROOT, "/World/Inspector"))).ComputeAlignedRange()
    return np.asarray(box.GetMin()), np.asarray(box.GetMax())


group_stage = report.start("CLOSE VIEWS", groups=len(GROUPS))
for name, g in report.track(group_stage, list(GROUPS.items()), total=len(GROUPS)):
    part_bounds = {p.rsplit("/", 1)[-1].replace("Body", ""): world_bounds(p) for p in g["paths"]}
    lo, hi = np.min([b[0] for b in part_bounds.values()], axis=0), np.max([b[1] for b in part_bounds.values()], axis=0)
    centre, diag = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    axis, up = np.asarray(g["axis"], dtype=float) / np.linalg.norm(g["axis"]), np.asarray(g["up"], dtype=float)
    side = np.cross(axis, up) / np.linalg.norm(np.cross(axis, up))
    direction = axis + CLOSEUP_SIDE * side + CLOSEUP_LIFT * up
    # a view nearer than the capture camera's near plane would clip its subject, so the view stands back and the focal length grows to keep the framing
    distance = max(CLOSEUP_FILL * diag / (2 * math.tan(hfov / 2)), CLOSEUP_NEAR_MARGIN * NEAR_PLANE_M)
    focal_mm = HERO_APERTURE_MM * distance / (CLOSEUP_FILL * diag)
    eye = centre + distance * direction / np.linalg.norm(direction)
    CLOSEUP_VIEWS.append({"name": f"closeup__{name}", "position": eye.tolist(), "look_at": centre.tolist(), "up": up.tolist(), "exposure_time_s": sun_exposure, "focal_length_mm": focal_mm, "horizontal_aperture_mm": HERO_APERTURE_MM, "vertical_aperture_mm": HERO_APERTURE_MM * HERO_HEIGHT / HERO_WIDTH,
                          "variant": {"set": "floods", "selection": "off"}, "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": g["lighting"]}], "require_semantic_classes": 1})
    closeup_rows.append({"group": name, "parts": len(g["paths"]), "centre": centre.round(4).tolist(), "bound_diagonal_m": diag, "distance_m": distance, "focal_mm": focal_mm, "lighting": g["lighting"], "label": g["label"], "parts_world": {} if name == "payload_face" else {k: ((b[0] + b[1]) / 2).round(4).tolist() for k, b in part_bounds.items()}})
CLOSEUPS = pd.DataFrame(closeup_rows)
RUN.write_text(RUN.dir("tables") / "closeup_views.csv", CLOSEUPS.to_csv(index=False), role="table")
group_stage.done("MEASURED", views=len(CLOSEUP_VIEWS), nearest_m=round(float(CLOSEUPS["distance_m"].min()), 3))
display(CLOSEUPS)

# %% [markdown]
# ### 8.3 Beam Views
#
# At each range the panel is seen in darkness from the port telephoto, which is what the zoom camera images under its own strobes, and from the port navigation camera, which shows where the four beams land against the wide field. Each pair is exposed for the illuminance the measured spot profile predicts at the telephoto boresight, so the frames compare in shape, not brightness.

# %%
# predict the boresight illuminance of the four heads from the measured profile and lay out the beam views
nav = next(c for c in BUILD["cameras"] if c["role"] == "navigation")
tele_port = by_role["inspection_telephoto"][0]
profile_deg = np.array([0.0] + [float((r.theta_lo_deg + r.theta_hi_deg) / 2) for r in PROFILE.itertuples() if np.isfinite(r.intensity_cd)])
profile_cd = np.array([on_axis_profile] + [float(r.intensity_cd) for r in PROFILE.itertuples() if np.isfinite(r.intensity_cd)]) * FINAL_LM / PROVISIONAL_LM


def predicted_lux(point: np.ndarray) -> tuple[float, list[float]]:
    """Illuminance on the panel (normal along -Y) at a world point from every head, its intensity read off the measured profile at the off-axis angle."""
    total, angles = 0.0, []
    for s in BUILD["spots"]:
        ray = point - np.asarray(s["position_body_m"])
        d = float(np.linalg.norm(ray))
        theta = math.degrees(math.acos(min(1.0, float(ray @ np.asarray(s["beam_body"])) / d)))
        angles.append(theta)
        total += float(np.interp(theta, profile_deg, profile_cd, right=0.0)) * abs(ray[1]) / d / d**2
    return total, angles


BEAM_VIEWS, beam_rows = [], []
beam_stage = report.start("BEAM VIEWS", ranges=len(DEMO_RANGES))
for r in report.track(beam_stage, DEMO_RANGES, total=len(DEMO_RANGES)):
    origin = np.asarray(tele_port["position_body_m"], dtype=float)
    boresight = origin + (r - origin[1]) / tele_port["optical_axis_body"][1] * np.asarray(tele_port["optical_axis_body"], dtype=float)
    lux, angles = predicted_lux(boresight)
    exposure = lampfixture.exposure_for_level(TARGET_LEVEL, lampfixture.lambert_radiance(PANEL_ALBEDO, lux), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=GAIN_RATIO_PUBLISHED)
    for cam in (tele_port, nav):
        # each camera looks along its own axis to where it meets the panel, which also sets the capture's background cut beyond the panel
        cam_origin, cam_axis = np.asarray(cam["position_body_m"], dtype=float), np.asarray(cam["optical_axis_body"], dtype=float)
        BEAM_VIEWS.append({"name": f"beam_{r:g}m__{cam['name']}", "position": cam["position_body_m"], "look_at": (cam_origin + (r - cam_origin[1]) / cam_axis[1] * cam_axis).tolist(), "up": cam["up_body"], "exposure_time_s": exposure, "focal_length_mm": cam["focal_length_m"] * 1e3,
                           "horizontal_aperture_mm": cam["resolution_pixels"][0] * cam["pixel_pitch_m"] * 1e3, "vertical_aperture_mm": cam["resolution_pixels"][1] * cam["pixel_pitch_m"] * 1e3, "variant": {"set": "floods", "selection": "off"},
                           "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": f"dark_{r:g}m"}], "require_semantic_classes": 1})
    beam_rows.append({"range_m": r, "boresight": boresight.round(4).tolist(), "predicted_lux": lux, "off_axis_deg": [round(a, 3) for a in angles], "exposure_s": exposure})
BEAM_PLAN = pd.DataFrame(beam_rows)
RUN.write_text(RUN.dir("tables") / "beam_plan.csv", BEAM_PLAN.to_csv(index=False), role="table")
beam_stage.done("MEASURED", views=len(BEAM_VIEWS), predicted_lux=[round(v, 1) for v in BEAM_PLAN["predicted_lux"]])
display(BEAM_PLAN)

# %% [markdown]
# ### 8.4 Demonstration Captures
#
# Two launches in sequence on the demonstration stage: the close views at the hero size and samples, led by a sunlit three-quarter view of the vehicle so the launch's exposure probe reads a lit frame, and the beam views at the camera frame size and the fixture samples.

# %%
# render the close views and the beam views
SAMPLER.set_phase("capture_demonstration")
REQUESTS_D = {"demo_closeups": request("demo_closeups", Path(DEMO["path"]), [CLOSEUP_REFERENCE, *CLOSEUP_VIEWS], spp=HERO_SPP, width=HERO_WIDTH, height=HERO_HEIGHT, variant_prim="/World/Inspector"),
              "demo_beams": request("demo_beams", Path(DEMO["path"]), BEAM_VIEWS, spp=FIXTURE_SPP, width=WIDTH, height=HEIGHT, variant_prim="/World/Inspector")}
RESULTS_D = renderstage.capture_many(REQUESTS_D, workers=CAPTURE_WORKERS)
print("[CAPTURE D] " + " ".join(f"{name}={result.status}/{result.report.get('views', 0)}/{result.elapsed_s:.1f}s" for name, result in RESULTS_D.items()))
failed = {n: r.reason for n, r in RESULTS_D.items() if not r.ok}
if failed:
    raise RuntimeError(f"demonstration captures did not complete: {failed}")
frame_rows = []
frame_stage = report.start("DEMO FRAMES", views=sum(len(r["views"]) for r in REQUESTS_D.values()))
for launch, req in REQUESTS_D.items():
    for v in report.track(frame_stage, req["views"], total=len(req["views"])):
        side = renders.load_view(RESULTS_D[launch].out_dir, v["name"])["sidecar"]
        frame_rows.append({"launch": launch, "view": v["name"], "renderer": side["renderer"], "effective_spp": int(side["accumulation"]["effective_spp"]), "declared_spp": req["total_spp"], "pose_ok": bool(np.allclose(side["position"], v["position"], atol=1e-6) and np.allclose(side["look_at"], v["look_at"], atol=1e-6))})
DEMO_FRAMES = pd.DataFrame(frame_rows)
RUN.write_text(RUN.dir("tables") / "demonstration_frames.csv", DEMO_FRAMES.to_csv(index=False), role="table")
display(DEMO_FRAMES)

# %% [markdown]
# ### 8.5 Close Views Figure
#
# Every addition in sunlight with its record beside it.

# %%
# assemble the close views figure
print(f"[FIGURE before] close views={len(CLOSEUP_VIEWS)}")
cols = 2
rows_n = math.ceil(len(CLOSEUP_VIEWS) / cols)
fig, axes = plt.subplots(rows_n, cols, figsize=(16, 4.8 * rows_n))


def to_pixels(points: np.ndarray, c2w: np.ndarray, intr: dict) -> np.ndarray:
    """Pixel coordinates of world points in a frame from its sidecar camera."""
    local = (points - c2w[3, :3]) @ c2w[:3, :3].T
    return np.stack([intr["cx"] + intr["fx"] * local[:, 0] / -local[:, 2], intr["cy"] - intr["fy"] * local[:, 1] / -local[:, 2]], axis=1)


callouts = {}
for ax, view, row in zip(axes.flat, CLOSEUP_VIEWS, closeup_rows):
    loaded = renders.load_view(RESULTS_D["demo_closeups"].out_dir, view["name"])
    ax.imshow(np.asarray(loaded["arrays"]["rgb"])[..., :3])
    ax.set(title=f"{row['group'].replace('_', ' ')}: {row['label']}", xticks=[], yticks=[])
    # each new part is ringed and named where its bound centre projects in this frame
    for part, centre in row["parts_world"].items():
        u, v = to_pixels(np.asarray([centre]), np.asarray(loaded["sidecar"]["camera_to_world"]), loaded["sidecar"]["camera_intrinsics"])[0]
        ax.scatter([u], [v], s=260, facecolors="none", edgecolors="#76b900", linewidths=1.4)
        ax.annotate(part, (u, v), xytext=(10, 14), textcoords="offset points", color="#76b900", fontsize=8, weight="bold")
        callouts.setdefault(row["group"], {})[part] = [round(float(u), 1), round(float(v), 1)]
for ax in list(axes.flat)[len(CLOSEUP_VIEWS):]:
    ax.axis("off")
fig.tight_layout()
FIGURE_CLOSEUPS = figures.publish(fig, RUN.dir("figures") / "v3_additions_closeups.png", subject="each v3 addition in sunlight from in front of and above its axis", sidecar={"views": [{**r, "eye": v["position"], "look_at": v["look_at"], "exposure_s": v["exposure_time_s"]} for r, v in zip(closeup_rows, CLOSEUP_VIEWS)], "callouts_px": callouts, "near_plane_m": NEAR_PLANE_M, "spp": HERO_SPP}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE_CLOSEUPS}")

# %% [markdown]
# ### 8.6 Beam Footprints
#
# On every beam frame the panel's illuminance follows from its radiance through the in-run gain; the boresight reading is checked against the profile prediction, and the telephoto frame's share above the declared fraction of its boresight illuminance shows how evenly the four strobes fill the zoom field.

# %%
# measure the beam footprints on the device
footprint_rows, FOOT = [], {}
foot_stage = report.start("FOOTPRINTS", ranges=len(DEMO_RANGES))
for plan in report.track(foot_stage, beam_rows, total=len(beam_rows)):
    r, boresight = plan["range_m"], np.asarray(plan["boresight"])
    for cam in (tele_port, nav):
        name = f"beam_{r:g}m__{cam['name']}"
        loaded = renders.load_view(RESULTS_D["demo_beams"].out_dir, name)
        side = loaded["sidecar"]
        hdr = xp.asarray(loaded["arrays"]["HdrColor"])[..., :3].astype(xp.float64) @ LUMA_W
        depth = xp.asarray(loaded["arrays"]["distance_to_camera"]).astype(xp.float64)
        labels = loaded["labels"]["annotators"]["semantic_segmentation"]["idToLabels"]
        panel_ids = [int(i) for i, e in labels.items() if e.get("class", "") == lampfixture.PANEL_CLASS]
        panel = xp.isin(xp.asarray(loaded["arrays"]["semantic_segmentation"]), xp.asarray(panel_ids)) & xp.isfinite(depth) & (depth > 0)
        world = lampfixture.backproject(xp.where(panel, depth, 0.0), side["camera_to_world"], side["camera_intrinsics"], xp=xp)
        gain = lampfixture.camera_level(1.0, exposure_time_s=float(side["exposure"]["exposure_time_s"]), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=1.0)
        lux = xp.where(panel, math.pi * hdr / (gain * GAIN_C) / PANEL_ALBEDO, 0.0)
        offset = world - xp.asarray(boresight)
        near = panel & (xp.sqrt(offset[..., 0] ** 2 + offset[..., 2] ** 2) <= PATCH_FRACTION * r)
        centre_lux = float(lux[near].mean())
        tele_half = (r * math.tan(math.radians(SELECTION["telephoto"]["hfov_deg"]) / 2), r * math.tan(math.radians(SELECTION["telephoto"]["vfov_deg"]) / 2))
        in_frame = panel & (xp.abs(offset[..., 0]) <= tele_half[0]) & (xp.abs(offset[..., 2]) <= tele_half[1])
        FOOT[name] = {"lux": cp.asnumpy(lux), "panel": cp.asnumpy(panel), "rgb": np.asarray(loaded["arrays"]["rgb"])[..., :3], "c2w": np.asarray(side["camera_to_world"]), "intr": side["camera_intrinsics"]}
        footprint_rows.append({"range_m": r, "camera": cam["name"], "boresight_lux": centre_lux, "predicted_lux": plan["predicted_lux"], "over_prediction": centre_lux / plan["predicted_lux"], "frame_share_above": float((lux[in_frame] >= BEAM_LEVEL_FRACTION * centre_lux).mean()),
                               "frame_min_over_centre": float(xp.quantile(lux[in_frame], 0.01) / centre_lux), "panel_lux_p99": float(xp.quantile(lux[panel], 0.99)), "patch_px": int(near.sum()), "frame_px": int(in_frame.sum()), "spp": int(side["accumulation"]["effective_spp"])})
FOOTPRINTS = pd.DataFrame(footprint_rows)
RUN.write_text(RUN.dir("tables") / "beam_footprints.csv", FOOTPRINTS.to_csv(index=False), role="table")
foot_stage.done("MEASURED", worst_over_prediction=round(float((FOOTPRINTS["over_prediction"] - 1).abs().max()), 4), min_frame_share=round(float(FOOTPRINTS["frame_share_above"].min()), 4))
display(FOOTPRINTS)

# %% [markdown]
# #### 8.6.1 Beam Figure
#
# Each range shows the telephoto frame under the strobes and the navigation frame with the telephoto field and the four beam axes marked, both scaled for display so the boresight sits at mid grey, and the panel's illuminance across the navigation frame, which carries the measurement.

# %%
# assemble the beam figure
print(f"[FIGURE before] ranges={len(DEMO_RANGES)}")
fig, axes = plt.subplots(len(DEMO_RANGES), 3, figsize=(18, 4.6 * len(DEMO_RANGES)))
axes = np.atleast_2d(axes)


def stretch(rgb: np.ndarray, level: float) -> np.ndarray:
    """An eight-bit frame scaled so the given code value lands at mid grey, for display only."""
    return np.clip(rgb.astype(float) / max(2.0 * level, 1.0), 0.0, 1.0)


for i, plan in enumerate(beam_rows):
    r, boresight = plan["range_m"], np.asarray(plan["boresight"])
    t, n = FOOT[f"beam_{r:g}m__{tele_port['name']}"], FOOT[f"beam_{r:g}m__{nav['name']}"]
    row = FOOTPRINTS[(FOOTPRINTS["range_m"] == r) & (FOOTPRINTS["camera"] == tele_port["name"])].iloc[0]
    # display only: each frame is stretched to its own 99.5th percentile; the illuminance panel carries the measurement
    boresight_code = float(np.median(t["rgb"]))
    axes[i, 0].imshow(stretch(t["rgb"], boresight_code))
    axes[i, 0].set(title=f"{r:g} m telephoto: {row['frame_share_above']:.0%} of frame at {BEAM_LEVEL_FRACTION:.0%} of boresight", xticks=[], yticks=[])
    axes[i, 1].imshow(stretch(n["rgb"], boresight_code))
    hx, hz = r * math.tan(math.radians(SELECTION["telephoto"]["hfov_deg"]) / 2), r * math.tan(math.radians(SELECTION["telephoto"]["vfov_deg"]) / 2)
    box = to_pixels(np.array([boresight + [sx * hx, 0.0, sz * hz] for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]), n["c2w"], n["intr"])
    hits = to_pixels(np.array([np.asarray(s["position_body_m"]) + (r - s["position_body_m"][1]) / s["beam_body"][1] * np.asarray(s["beam_body"]) for s in BUILD["spots"]]), n["c2w"], n["intr"])
    axes[i, 1].plot(box[:, 0], box[:, 1], color="#76b900", lw=1.5, label="telephoto field")
    axes[i, 1].scatter(hits[:, 0], hits[:, 1], marker="x", s=40, color="#ff7b54", label="beam axes")
    axes[i, 1].set(title=f"{r:g} m, navigation frame", xticks=[], yticks=[])
    axes[i, 1].legend(loc="lower right", fontsize=8)
    axes[i, 2].set_facecolor("black")
    shown = axes[i, 2].imshow(np.where(n["panel"], n["lux"], np.nan), cmap="inferno", vmin=0.0, vmax=float(np.quantile(n["lux"][n["panel"]], 0.995)))
    axes[i, 2].plot(box[:, 0], box[:, 1], color="#76b900", lw=1.2)
    fig.colorbar(shown, ax=axes[i, 2], fraction=0.035, label="lux")
    nrow = FOOTPRINTS[(FOOTPRINTS["range_m"] == r) & (FOOTPRINTS["camera"] == nav["name"])].iloc[0]
    axes[i, 2].set(title=f"{r:g} m illuminance: {nrow['boresight_lux']:,.0f} lx at boresight, {plan['predicted_lux']:,.0f} predicted", xticks=[], yticks=[])
fig.tight_layout()
FIGURE_BEAMS = figures.publish(fig, RUN.dir("figures") / "v3_beam_footprints.png", subject="the four strobed spot heads on a panel at each demonstration range, seen by the telephoto and the navigation camera, with the panel illuminance", sidecar={"ranges_m": DEMO_RANGES, "footprints": FOOTPRINTS.to_dict(orient="records"), "plan": beam_rows, "panel_albedo": PANEL_ALBEDO, "spp": FIXTURE_SPP}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE_BEAMS}")

# %% [markdown]
# ### 8.7 Sensor Geometry & Strobe Timing
#
# The fields of view drawn from the engineering record: near the vehicle, every camera's field from its mount and the star trackers' boresights with their Sun exclusion cones; out to the survey ring, the navigation and telephoto fields with the four beam cones crossing on the telephoto boresight at the convergence range; and one strobe cycle, the pulse inside the telephoto exposure against the floodlights' continuous draw.

# %%
# draw the sensor geometry and the strobe timing from the records
print(f"[GEOMETRY before] cameras={len(BUILD['cameras'])} trackers={len(BUILD['trackers'])} spots={len(BUILD['spots'])} near_m={SCHEMATIC_NEAR_M} far_m={SCHEMATIC_FAR_M}")
TRACKER_EXCLUSION_DEG = float(yaml.safe_load((TEAM_ROOT / "config" / "observatory" / "inspector_payload_candidates_v3.yaml").read_text(encoding="utf-8"))["documents"]["arcsec_sagitta"]["values"]["sun_exclusion_deg"]["value"])
FLOOD_EACH_W = float(ENGINEERING_V2["geometry_provenance"]["power"]["floodlights"]["electrical_power_each_w"])
colours = {"navigation": "#9ecbff", "inspection_telephoto": "#76b900", "thermal": "#ff7b54", "thermal_zoom": "#d63384", "spot": "#ffd84d", "tracker": "#c39bff"}
lo_b, hi_b = (np.asarray(v, dtype=float) for v in ENGINEERING_V3["body_bounds_m"])
convergence = float(DESIGN["spots"]["convergence_range_m"])
fig = plt.figure(figsize=(18, 11))
grid = fig.add_gridspec(2, 3)
ax_top, ax_front, ax_far, ax_time = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 2]), fig.add_subplot(grid[1, :])
ax_top.add_patch(plt.Rectangle((lo_b[0], lo_b[1]), hi_b[0] - lo_b[0], hi_b[1] - lo_b[1], fill=False, ec="#a0a0a0", lw=1.0))
fields_stage = report.start("FIELDS", cameras=len(BUILD["cameras"]))
for c in report.track(fields_stage, BUILD["cameras"], total=len(BUILD["cameras"])):
    p, a = np.asarray(c["position_body_m"]), np.asarray(c["optical_axis_body"])
    half = math.atan(c["resolution_pixels"][0] * c["pixel_pitch_m"] / 2 / c["focal_length_m"])
    side = np.cross(a, np.asarray(c["up_body"]))
    for sgn in (-1, 1):
        edge = (a * math.cos(half) + sgn * side * math.sin(half)) * SCHEMATIC_NEAR_M
        ax_top.plot([p[0], p[0] + edge[0]], [p[1], p[1] + edge[1]], color=colours[c["role"]], lw=1.0)
    ax_top.scatter(p[0], p[1], s=14, color=colours[c["role"]])
fields_stage.done("MEASURED", cameras=len(BUILD["cameras"]))
for s in BUILD["spots"]:
    p, a = np.asarray(s["position_body_m"]), np.asarray(s["beam_body"])
    ax_top.plot([p[0], p[0] + a[0] * SCHEMATIC_NEAR_M], [p[1], p[1] + a[1] * SCHEMATIC_NEAR_M], color=colours["spot"], lw=0.8, ls="--")
for role, label in (("navigation", f"navigation, {nav['focal_length_m'] * 1e3:.0f} mm"), ("inspection_telephoto", f"telephoto, {tele_port['focal_length_m'] * 1e3:.0f} mm"), ("thermal", f"LWIR, {by_role['thermal'][0]['focal_length_m'] * 1e3:.0f} mm"), ("thermal_zoom", f"thermal zoom, {by_role['thermal_zoom'][0]['focal_length_m'] * 1e3:.1f} mm")):
    ax_top.plot([], [], color=colours[role], label=label)
ax_top.plot([], [], color=colours["spot"], ls="--", label="spot beam axes")
ax_top.set(title=f"Top view: horizontal fields to {SCHEMATIC_NEAR_M:g} m", xlabel="x m", ylabel="y m", aspect="equal")
ax_top.legend(fontsize=8, loc="lower left")
ax_front.add_patch(plt.Rectangle((lo_b[0], lo_b[2]), hi_b[0] - lo_b[0], hi_b[2] - lo_b[2], fill=False, ec="#a0a0a0", lw=1.0))
for c in BUILD["cameras"]:
    radius = DESIGN["cameras"][{"inspection_telephoto": "telephoto", "thermal": "lwir", "thermal_zoom": "thermal_zoom"}[c["role"]]]["body"]["diameter_m"] / 2 if c.get("body_path") else 0.02
    ax_front.add_patch(plt.Circle((c["position_body_m"][0], c["position_body_m"][2]), radius, color=colours[c["role"]], alpha=0.8))
for s in BUILD["spots"]:
    ax_front.add_patch(plt.Circle((s["position_body_m"][0], s["position_body_m"][2]), BUILD["spot_dims"]["housing_radius_m"], color=colours["spot"], alpha=0.6))
cone = math.radians(TRACKER_EXCLUSION_DEG)
for t in BUILD["trackers"]:
    p, a = np.asarray(t["position_body_m"]), np.asarray(t["boresight_body"])
    tilt = math.atan2(a[0], a[2])
    ax_front.plot([p[0], p[0] + math.sin(tilt) * SCHEMATIC_NEAR_M], [p[2], p[2] + math.cos(tilt) * SCHEMATIC_NEAR_M], color=colours["tracker"], lw=1.4)
    wedge = np.array([[p[0], p[2]]] + [[p[0] + math.sin(tilt + d) * SCHEMATIC_NEAR_M, p[2] + math.cos(tilt + d) * SCHEMATIC_NEAR_M] for d in np.linspace(-cone, cone, 30)])
    ax_front.add_patch(plt.Polygon(wedge, color=colours["tracker"], alpha=0.12))
tracker_off_zenith = [math.degrees(math.acos(t["boresight_body"][2] / np.linalg.norm(t["boresight_body"]))) for t in BUILD["trackers"]]
ax_front.set(title=f"Front view: lenses, spot heads, trackers {tracker_off_zenith[0]:.0f} deg off zenith", xlabel="x m", ylabel="z m", aspect="equal")
ax_front.text(0.02, 0.02, f"shaded: Sun excluded within {TRACKER_EXCLUSION_DEG:.0f} deg of each tracker boresight", transform=ax_front.transAxes, fontsize=7, color="#7a5cc0")
for c, label in ((nav, "navigation field"), (tele_port, "telephoto field")):
    half = math.atan(c["resolution_pixels"][0] * c["pixel_pitch_m"] / 2 / c["focal_length_m"])
    ax_far.plot([0, SCHEMATIC_FAR_M, SCHEMATIC_FAR_M, 0], [0, SCHEMATIC_FAR_M * math.tan(half), -SCHEMATIC_FAR_M * math.tan(half), 0], color=colours[c["role"]], lw=1.2, label=f"{label}, {math.degrees(2 * half):.2f} deg")
for s in BUILD["spots"]:
    p, a = np.asarray(s["position_body_m"]), np.asarray(s["beam_body"])
    ys = np.linspace(p[1], SCHEMATIC_FAR_M, 50)
    xs = p[0] + (ys - p[1]) / a[1] * a[0]
    spread = (ys - p[1]) * math.tan(math.radians(SELECTION["spot"]["beam_half_angle_deg"]))
    ax_far.fill_between(ys, xs - spread, xs + spread, color=colours["spot"], alpha=0.12)
    ax_far.plot(ys, xs, color=colours["spot"], lw=0.8, ls="--")
far_half = SCHEMATIC_FAR_M * math.tan(math.atan(nav["resolution_pixels"][0] * nav["pixel_pitch_m"] / 2 / nav["focal_length_m"]))
ax_far.set(title=f"To {SCHEMATIC_FAR_M:g} m: beams cross the boresight at {convergence:g} m", xlabel="y m", ylabel="x m", ylim=(-far_half * 1.05, far_half * 1.05))
for r in DEMO_RANGES:
    ax_far.axvline(r, color="#3a3a3a", lw=0.8)
    ax_far.text(r, far_half * 0.92, f" {r:g} m", fontsize=7, color="#a0a0a0")
ax_far.axvline(convergence, color=colours["spot"], lw=0.8, ls=":")
ax_far.legend(fontsize=8, loc="lower left")
spot = SELECTION["spot"]
period = spot["pulse_s"] / spot["duty"]
t_axis = np.linspace(0.0, STROBE_PERIODS * period, 4000)
on = (t_axis % period) < spot["pulse_s"]
floods_w = FLOOD_EACH_W * len(FLOOD_LIGHTS)
ax_time.fill_between(t_axis * 1e3, 0.0, np.where(on, spot["peak_w"] * spot["heads"], 0.0), step="pre", color=colours["spot"], alpha=0.6, label=f"four spot heads: {spot['peak_w'] * spot['heads']:.0f} W for {spot['pulse_s'] * 1e3:.1f} ms every {period * 1e3:.0f} ms, {spot['average_w'] * spot['heads']:.1f} W average")
ax_time.fill_between(t_axis * 1e3, 0.0, np.where(on, -0.05 * floods_w, 0.0), step="pre", color=colours["inspection_telephoto"], alpha=0.6, label=f"telephoto exposure, {spot['pulse_s'] * 1e3:.1f} ms at f/{tele_port['f_number']:g}, inside each pulse")
ax_time.axhline(floods_w, color=colours["navigation"], lw=1.5, label=f"v2 floodlights on continuously: {floods_w:.0f} W")
ax_time.set(title="strobe cycles", xlabel="time ms", ylabel="electrical power W", ylim=(-0.1 * floods_w, max(floods_w, spot["peak_w"] * spot["heads"]) * 1.2))
ax_time.legend(fontsize=8, loc="upper right")
fig.tight_layout()
GEOMETRY_SIDECAR = {"cameras": [{k: c[k] for k in ("name", "role", "position_body_m", "optical_axis_body", "focal_length_m", "resolution_pixels", "pixel_pitch_m")} for c in BUILD["cameras"]], "spots": [{k: s[k] for k in ("name", "position_body_m", "beam_body")} for s in BUILD["spots"]], "trackers": BUILD["trackers"], "tracker_off_zenith_deg": tracker_off_zenith,
                    "tracker_sun_exclusion_deg": TRACKER_EXCLUSION_DEG, "convergence_range_m": convergence, "beam_half_angle_deg": spot["beam_half_angle_deg"], "strobe": {"pulse_s": spot["pulse_s"], "duty": spot["duty"], "period_s": period, "peak_w_per_head": spot["peak_w"], "average_w_per_head": spot["average_w"], "heads": spot["heads"]}, "floodlights_w": floods_w, "body_bounds_m": ENGINEERING_V3["body_bounds_m"]}
FIGURE_GEOMETRY = figures.publish(fig, RUN.dir("figures") / "v3_sensor_geometry.png", subject="the v3 fields of view, beam geometry, tracker boresights and strobe cycles, drawn from the engineering record", sidecar=GEOMETRY_SIDECAR, dpi=FIGURE_DPI)
print(f"[GEOMETRY] {FIGURE_GEOMETRY} strobe_period_ms={period * 1e3:.1f} pulse_ms={spot['pulse_s'] * 1e3:.2f} spots_peak_w={spot['peak_w'] * spot['heads']:.1f} spots_average_w={spot['average_w'] * spot['heads']:.2f} floods_w={floods_w:.1f} tracker_off_zenith_deg={[round(v, 2) for v in tracker_off_zenith]} tracker_exclusion_deg={TRACKER_EXCLUSION_DEG}")

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance
#
# The build is accepted when the asset composes, every camera and spot sits where its record says, no lens enters its camera's view, the new parts clear the v2 vehicle, the beams cover the telephoto frame and light the panel as the measured profile predicts, the mass properties are admissible, the final heads render at their target intensity and every record is written.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
ACCEPT.record("IV3-01", "The v3 asset composes with no errors over the published v2 body", passed=not COMPOSITION_ERRORS, measured=f"errors={len(COMPOSITION_ERRORS)}", evidence="package/inspector_microsat_v3.usda")
ACCEPT.record("IV3-02", "Every camera prim matches its mount pose, focal length and sensor aperture", passed=bool((CAMERAS["position_error_m"] < 1e-9).all() and (CAMERAS["axis_error_deg"] < 1e-6).all() and (CAMERAS["up_error_deg"] < 1e-6).all() and np.allclose(CAMERAS["focal_mm"], CAMERAS["focal_expected_mm"]) and np.allclose(CAMERAS["aperture_h_mm"], CAMERAS["aperture_h_expected_mm"])), measured=f"cameras={len(CAMERAS)} worst_axis_deg={CAMERAS['axis_error_deg'].max():.2e}", evidence="tables/cameras.csv")
ACCEPT.record("IV3-03", "Every spot emits along its toe-in axis and every new part clears the v2 meshes and floodlight keep spheres", passed=max(s["emission_error_deg"] for s in BUILD["spots"]) < 1e-6 and bool((CLEARANCE["v2_meshes_overlapped"] == 0).all()) and bool((CLEARANCE["keep_sphere_gap_m"] > 0).all()), measured=f"overlaps={int(CLEARANCE['v2_meshes_overlapped'].sum())} min_keep_gap_m={CLEARANCE['keep_sphere_gap_m'].min():.3f}", evidence="tables/clearance.csv")
ACCEPT.record("IV3-04", "Every spot beam covers the declared share of the telephoto frame at every declared range", passed=bool((COVERAGE["frame_coverage"] >= COVERAGE_MIN).all()), measured=f"min={COVERAGE['frame_coverage'].min():.3f} floor={COVERAGE_MIN}", evidence="tables/beam_coverage.csv")
ACCEPT.record("IV3-05", "The v3 inertia is symmetric and positive definite and the dry mass adds exactly the lumps", passed=min(MASS["eigenvalues"]) > 0 and abs(MASS["mass_kg"] - MASS_V2["mass_kg"] - sum(l["mass_kg"] for l in LUMPS)) < 1e-9, measured=f"dry_kg={MASS['mass_kg']:.3f} eigen_min={min(MASS['eigenvalues']):.3f}", evidence="package/engineering_v3.json")
ACCEPT.record("IV3-06", "The in-run camera gain reproduces the published gain in both launches", passed=abs(GAIN_A / GAIN_RATIO_PUBLISHED - 1) <= GAIN_TOLERANCE and abs(GAIN_C / GAIN_RATIO_PUBLISHED - 1) <= GAIN_TOLERANCE, measured=f"A={GAIN_A:.5f} C={GAIN_C:.5f} published={GAIN_RATIO_PUBLISHED:.5f}", evidence="tables/spot_provisional.csv")
ACCEPT.record("IV3-07", "The final spot heads render at their target on-axis intensity at every range", passed=bool((SPOT_C["over_target"].sub(1).abs() <= INTENSITY_TOLERANCE).all()), measured=f"over_target={SPOT_C['over_target'].round(4).tolist()} tolerance={INTENSITY_TOLERANCE}", evidence="tables/spot_final.csv")
ACCEPT.record("IV3-08", "Every capture is path traced at its declared samples", passed=bool((SPOT_A["renderer"] == "PathTracing").all() and (SPOT_C["renderer"] == "PathTracing").all() and (SPOT_A["spp"] == FIXTURE_SPP).all() and (SPOT_C["spp"] == FIXTURE_SPP).all()), measured=f"fixture_spp={sorted(set(SPOT_A['spp']) | set(SPOT_C['spp']))}", evidence="tables/spot_final.csv")
ACCEPT.record("IV3-09", "The sheet v1.2 keeps every v1.1 key unchanged and the fault families name existing prims", passed=all(SHEET_V1_2[k] == SHEET[k] for k in SHEET if k not in ("schema", "status", "supersedes", "frozen_on", "mounts", "sensors", "gaps")) and all(SHEET_V1_2["mounts"][k] == v for k, v in SHEET["mounts"].items()) and all(SHEET_V1_2["sensors"][k] == v for k, v in SHEET["sensors"].items()) and fault_prims_ok, measured=f"added={sorted(set(SHEET_V1_2) - set(SHEET))} fault_prims_valid={fault_prims_ok}", evidence="package/inspector_spec_v1_2.yaml")
scan = subprocess.run(["jwst-asset-publish", "scan", str(PACKAGE)], capture_output=True, text=True, check=False)
RUN.write_text(RUN.dir("reports") / "publication_scan.txt", scan.stdout + scan.stderr, role="report")
scan_defects = [line for line in (scan.stdout + scan.stderr).splitlines() if "DEFECT" in line or "no REPRODUCE.json" in line]
print(f"[SCAN] exit={scan.returncode} defects={len(scan_defects)} {scan_defects[:3]}")
ACCEPT.record("IV3-11", "Every visible lens sits behind its camera prim along the optical axis", passed=bool(len(LENS_BODIES) == len([c for c in BUILD["cameras"] if c.get("body_path")]) == 5 and (LENS_BODIES["front_reach_m"] < 0).all()), measured=f"bodies={len(LENS_BODIES)} worst_reach_m={LENS_BODIES['front_reach_m'].max():.4f}", evidence="tables/lens_bodies.csv")
ACCEPT.record("IV3-12", "The strobes' boresight illuminance on the panel matches the measured profile's prediction at every demonstration range", passed=bool(((FOOTPRINTS["over_prediction"] - 1).abs() <= BEAM_ILLUMINANCE_TOLERANCE).all()), measured=f"over_prediction={FOOTPRINTS['over_prediction'].round(4).tolist()} tolerance={BEAM_ILLUMINANCE_TOLERANCE}", evidence="tables/beam_footprints.csv")
ACCEPT.record("IV3-13", "Every demonstration frame is path traced at its declared samples from its declared pose", passed=bool((DEMO_FRAMES["renderer"] == "PathTracing").all() and (DEMO_FRAMES["effective_spp"] == DEMO_FRAMES["declared_spp"]).all() and DEMO_FRAMES["pose_ok"].all()), measured=f"frames={len(DEMO_FRAMES)} spp={sorted(DEMO_FRAMES['effective_spp'].unique().tolist())}", evidence="tables/demonstration_frames.csv")
ACCEPT.record("IV3-10", "The package passes the publication scan with no defect and carries its reproduction record", passed=scan.returncode == 0 and not scan_defects, measured=f"exit={scan.returncode} defects={len(scan_defects)}", evidence="reports/publication_scan.txt")
zoom_row = CAMERAS[CAMERAS["role"] == "thermal_zoom"]
ACCEPT.record("IV3-14", "The zoom camera matches its record, crosses the port telephoto boresight at the site range and is focused there", passed=len(zoom_row) == 1 and bool((zoom_row["axis_error_deg"] < 1e-6).all()) and ZOOM_MISS_M <= ZOOM_CONVERGENCE_TOL_M and abs(ZOOM_CLEARANCE["camera_focus_m"] - ZOOM["focus_distance_m"]) < 1e-6, measured=f"miss_m={ZOOM_MISS_M:.2e} toe_in_deg={ZOOM_TOE_IN_DEG:.4f} focus_m={ZOOM_CLEARANCE['camera_focus_m']:g} site_range_m={ZOOM['focus_distance_m']:g}", evidence="tables/zoom_clearance.json, tables/cameras.csv")
zoom_clear = CLEARANCE[CLEARANCE["part"] == zoom_cam["name"] + "Body"]
ACCEPT.record("IV3-15", "The zoom body clears every v2 mesh, every other payload part and every floodlight keep sphere, and sits behind its camera prim", passed=len(zoom_clear) == 1 and int(zoom_clear["v2_meshes_overlapped"].iloc[0]) == 0 and float(zoom_clear["keep_sphere_gap_m"].iloc[0]) > 0 and not zoom_payload_hits and bool((LENS_BODIES[LENS_BODIES["role"] == "thermal_zoom"]["front_reach_m"] < 0).all()), measured=f"v2_overlaps={int(zoom_clear['v2_meshes_overlapped'].sum())} payload_overlaps={len(zoom_payload_hits)} keep_gap_m={float(zoom_clear['keep_sphere_gap_m'].min()):.3f}", evidence="tables/clearance.csv, tables/zoom_clearance.json, tables/lens_bodies.csv")
zoom_lump = next(lump for lump in LUMPS if lump["name"].endswith(zoom_cam["name"]))
ACCEPT.record("IV3-16", "The zoom mass, power and optics equal their quotes and facts, and the augmented totals add the zoom with the trade's margin", passed=all(ZOOM_CHECKS.values()) and abs(zoom_lump["mass_kg"] - ZOOM["mass_kg"]) < 1e-12 and abs(SELECTION["totals"]["added_power_w"] - TRADE_SELECTION["totals"]["added_power_w"] - ZOOM["power_w"]) < 1e-9 and abs(SELECTION["totals"]["added_kg_with_margin"] - TRADE_SELECTION["totals"]["added_kg_with_margin"] - ZOOM["mass_kg"] * (1 + ZOOM_MASS_MARGIN)) < 1e-9, measured=f"mass_kg={ZOOM['mass_kg']} power_w={ZOOM['power_w']} checks={ZOOM_CHECKS}", evidence="package/payload_selection_v3.json, package/engineering_v3.json")
ECC_END = ecc_snapshot("end")
ECC = pd.DataFrame([ECC_START, ECC_END])
RUN.write_text(RUN.dir("tables") / "ecc.csv", ECC.to_csv(index=False), role="table")
uncorrected_rise = int(ECC_END["ecc.errors.uncorrected.volatile.total"]) - int(ECC_START["ecc.errors.uncorrected.volatile.total"]) if ECC_START["ecc.errors.uncorrected.volatile.total"].isdigit() and ECC_END["ecc.errors.uncorrected.volatile.total"].isdigit() else None
ACCEPT.record("IV3-17", "The granted card's uncorrected ECC count did not rise during the run", passed=uncorrected_rise == 0, measured=f"start={ECC_START['ecc.errors.uncorrected.volatile.total']} end={ECC_END['ecc.errors.uncorrected.volatile.total']} corrected_end={ECC_END['ecc.errors.corrected.volatile.total']} mode={ECC_END['ecc.mode.current']}", evidence="tables/ecc.csv")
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
HEADLINE = {"v3_dry_kg": MASS["mass_kg"], "added_kg": MASS["mass_kg"] - MASS_V2["mass_kg"], "spot_cd_per_lm": K_SPOT, "spot_final_lm": FINAL_LM, "spot_over_target": SPOT_C["over_target"].round(4).tolist(), "min_frame_coverage": float(COVERAGE["frame_coverage"].min()), "gain_A": GAIN_A, "gain_C": GAIN_C, "dark_panel_level_v2": panel_levels.get("v2"), "dark_panel_level_v3": panel_levels.get("v3"), "beam_over_prediction": FOOTPRINTS["over_prediction"].round(4).tolist(), "beam_frame_share_above": FOOTPRINTS[FOOTPRINTS["camera"] == tele_port["name"]]["frame_share_above"].round(4).tolist(), "lens_worst_reach_m": float(LENS_BODIES["front_reach_m"].max()), "zoom_lens": ZOOM["lens"], "zoom_focal_m": ZOOM["focal_m"], "zoom_site_range_m": ZOOM["focus_distance_m"], "zoom_mass_kg": ZOOM["mass_kg"], "zoom_power_w": ZOOM["power_w"], "added_power_w": SELECTION["totals"]["added_power_w"], "zoom_toe_in_deg": ZOOM_TOE_IN_DEG}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "package": str(PACKAGE), "headline": HEADLINE, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "device_uuid": GRANTED.device_uuids[0], "ecc": {"start": ECC_START, "end": ECC_END}, "elapsed_s": round(ELAPSED_S, 1)}, role="report")
display(pd.DataFrame([HEADLINE]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} package_files={len(MANIFEST)} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH} compute={FIGURE_COMPUTE}")
