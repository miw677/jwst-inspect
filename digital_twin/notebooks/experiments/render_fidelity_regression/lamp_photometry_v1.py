# %% [markdown]
# # Lamp Photometry V1
#
# Render fidelity and regression study, experiment `lamp_photometry_v1`, task cards G1-14, G1-08, G1-23 and G1-27. The inspector's floodlights make no visible difference in the mission renders, an open decision (D-mmaciejewski-019) reports them about eleven stops brighter than their rating, and Group 3 flies with a halved Sun, six fill lights and a 4x lamp it calibrated against its own raster fit. This fixture settles the photometry before any inspector-exposure claim: one Lambert panel and one gold-mirror panel, lit by one light per variant cloned from its published prim, read in the unclipped HdrColor buffer. Protocol `research/studies/render_fidelity_regression/protocols/lamp_photometry_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Sources & Fixture](#3-sources--fixture)
# - [4. Rendering](#4-rendering)
# - [5. Readback](#5-readback)
# - [6. Calibration](#6-calibration)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness, the capture library and the fixture module.

# %%
# imports
import hashlib  # file digests
import json  # records and sidecars
import math  # photometric arithmetic
import os  # environment knobs and attempt binding
import platform  # runtime identity
import sys  # interpreter identity
import time  # wall-clock
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
from IPython.display import display  # dataframe display

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, lampfixture, perf, renders, renderstage, report, run, telemetry  # harness

try:
    import cupy as cp  # device arrays for per-pixel photometry
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "lamp_photometry_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The capture runs as a container step inside this allocation and every per-pixel reduction runs on the same granted device.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids):
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}); run inside a shard grant")
if cp is None:
    raise RuntimeError("cupy is absent from this kernel; the per-pixel photometry of this run belongs on the granted device")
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
MISSION_SCENE = Path(K("LP_MISSION_SCENE", "/data/shared/assets/digital_twin/mission_scene/versions/v3/mission_scene_v3.usda"))
SUN_PRIM = K("LP_SUN_PRIM", "/World/Environment/Sun")
INSPECTOR_USD = Path(K("LP_INSPECTOR_USD", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_microsat_v2.usd"))
LAMP_PRIM = K("LP_LAMP_PRIM", "/World/VeritasH/LeftArmPivot/Arm/Floodlights/Top/Pan/Tilt/Light")
ENGINEERING = Path(K("LP_INSPECTOR_ENGINEERING", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/engineering.json"))
PHOTOMETRIC_UNITS = TEAM_ROOT / K("LP_PHOTOMETRIC_UNITS", "config/observatory/photometric_units.json")
GROUP3_SCENE = Path(K("LP_GROUP3_SCENE", "/data/groups/autonomous/source/src/jwst_code/interface/group1/group1_scene/jwst_scene.usda"))
GROUP3_FILL_PRIM = K("LP_GROUP3_FILL_PRIM", "/World/Environment/InspectionFillNegativeX")
GROUP3_SUN_PRIM = K("LP_GROUP3_SUN_PRIM", "/World/Environment/Sun")
GROUP3_PROFILE = Path(K("LP_GROUP3_PROFILE", "/data/groups/autonomous/source/src/jwst_code/interface/group1/group1_scene/inspector_profile.json"))
GROUP3_RASTER_LAMP_CD = K("LP_GROUP3_RASTER_LAMP_CD", 82342.0, float, units="cd")
GROUP3_FILL_FACTOR = K("LP_GROUP3_FILL_FACTOR", 0.854, float)
GAIN_CERTIFICATE = Path(K("LP_GAIN_CERTIFICATE", "/data/shared/assets/digital_twin/rasterized_arm/versions/v1/certificates/jwst_inspect_scene_v2/fixture_certificate.json"))
MATERIAL_LIBRARY = Path(K("LP_MATERIAL_LIBRARY", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/material_library_v1.json"))
MIRROR_MATERIAL = K("LP_MIRROR_MATERIAL", "gold_overcoated")
MIRROR_CHROMA = [float(v) for v in K("LP_MIRROR_CHROMA", "1.0,0.766,0.336").split(",")]
PANEL_ALBEDO = K("LP_PANEL_ALBEDO", 0.5, float)
PANEL_HALF_M = K("LP_PANEL_HALF_M", 60.0, float, units="m")
MIRROR_CENTRE = [float(v) for v in K("LP_MIRROR_CENTRE", "400,0,0").split(",")]
MIRROR_HALF_M = K("LP_MIRROR_HALF_M", 40.0, float, units="m")
LAMP_DISTANCES = [float(v) for v in K("LP_LAMP_DISTANCES", "5,10,25").split(",")]
GROUP3_LAMP_DISTANCE = K("LP_GROUP3_LAMP_DISTANCE", 25.0, float, units="m")
MIRROR_DISTANCE = K("LP_MIRROR_DISTANCE", 25.0, float, units="m")
PROFILE_DISTANCE = K("LP_PROFILE_DISTANCE", 10.0, float, units="m")
PROFILE_FOCAL_MM = K("LP_PROFILE_FOCAL_MM", 4.5, float, units="mm")
CAMERA_OFFSET_M = K("LP_CAMERA_OFFSET_M", 0.5, float, units="m")
DISTANT_HEIGHT_M = K("LP_DISTANT_HEIGHT_M", 20.0, float, units="m")
RESOLUTION_SCALE = K("LP_RESOLUTION_SCALE", 0.5, float)
TARGET_LEVEL = K("LP_TARGET_LEVEL", 0.18, float)
EXPOSURE_REPEAT_FACTOR = K("LP_EXPOSURE_REPEAT_FACTOR", 4.0, float)
TOTAL_SPP = K("LP_TOTAL_SPP", 512, int, test=K("LP_TOTAL_SPP_TEST", 128, int, units="samples"), units="samples")
SPP_PER_ITERATION = K("LP_SPP_PER_ITERATION", 128, int, units="samples")
LAUNCH_SETTINGS = json.loads(K("LP_LAUNCH_SETTINGS", '{"/rtx/pathtracing/fireflyFilter/enabled": false}'))
ANNOTATORS = K("LP_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,HdrColor")
PATCH_RADIUS_FRACTION = K("LP_PATCH_RADIUS_FRACTION", 0.02, float)
PROFILE_BIN_DEG = K("LP_PROFILE_BIN_DEG", 0.5, float, units="deg")
PROFILE_MAX_DEG = K("LP_PROFILE_MAX_DEG", 40.0, float, units="deg")
GAIN_TOLERANCE = K("LP_GAIN_TOLERANCE", 0.03, float)
INVERSE_SQUARE_TOLERANCE = K("LP_INVERSE_SQUARE_TOLERANCE", 0.03, float)
DARK_MAX_LEVEL = K("LP_DARK_MAX_LEVEL", 1e-4, float)
CAPTURE_WORKERS = K("LP_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("LP_REQUIRED_MIB", 4000, int, units="MiB")
CAPTURE_TIMEOUT_S = K("LP_CAPTURE_TIMEOUT_S", 3600.0, float, units="s")
CACHE_ENABLED = K("LP_CACHE_ENABLED", True, config.as_bool)
FIGURE_DPI = K("LP_FIGURE_DPI", 150, int, units="dpi")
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
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "stages", "renders", "logs"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
print(f"[PARAMS] mode={RUN_MODE} spp={TOTAL_SPP} per_iteration={SPP_PER_ITERATION} distances_m={LAMP_DISTANCES} profile_m={PROFILE_DISTANCE} albedo={PANEL_ALBEDO} target_level={TARGET_LEVEL} f_number={EXPOSURE_F_NUMBER} denoiser={RENDER_DENOISER} launch={LAUNCH_SETTINGS} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS thresholds] gain_tolerance={GAIN_TOLERANCE} inverse_square_tolerance={INVERSE_SQUARE_TOLERANCE} dark_max={DARK_MAX_LEVEL} patch_fraction={PATCH_RADIUS_FRACTION} profile_bin_deg={PROFILE_BIN_DEG} group3_fill_factor={GROUP3_FILL_FACTOR} group3_raster_lamp_cd={GROUP3_RASTER_LAMP_CD}")

# %% [markdown]
# ## 3. Sources & Fixture
#
# ### 3.1 Published Light Sources
#
# Each light is read from its published prim with its applied schemas and every authored input; each source file is hashed.

# %%
# read the light sources and the expectations they are tested against
SAMPLER.set_phase("sources")
SOURCES = {
    "mission_sun": lampfixture.light_source(MISSION_SCENE, SUN_PRIM),
    "v2_lamp": lampfixture.light_source(INSPECTOR_USD, LAMP_PRIM),
    "group3_fill": lampfixture.layer_light_spec(GROUP3_SCENE, GROUP3_FILL_PRIM),
    "group3_sun_over": lampfixture.layer_light_spec(GROUP3_SCENE, GROUP3_SUN_PRIM),
}
GROUP3 = json.loads(GROUP3_PROFILE.read_text(encoding="utf-8"))
GROUP3_LAMP_POWER = float(GROUP3["lamps"][0]["inputs"]["photometric:power"])
GROUP3_LAMP_INPUTS = {k: v for k, v in GROUP3["lamps"][0]["inputs"].items() if k != "photometric:power"}
V2_LAMP_INPUTS = {k: SOURCES["v2_lamp"]["attributes"][k]["value"] for k in GROUP3_LAMP_INPUTS if k in SOURCES["v2_lamp"]["attributes"]}
ENGINEERING_RECORD = json.loads(ENGINEERING.read_text(encoding="utf-8"))
PHOTOMETRY = ENGINEERING_RECORD["geometry_provenance"]["floodlights"]["photometry"]
CONE_DEG = float(SOURCES["v2_lamp"]["attributes"]["inputs:shaping:cone:angle"]["value"])
UNITS = json.loads(PHOTOMETRIC_UNITS.read_text(encoding="utf-8"))
PROFILE_FACTOR_CLAIMED = float(UNITS["point_lights"]["profile_factor_at_design_cone"])
HARD_CONE_CD = lampfixture.hard_cone_intensity(float(PHOTOMETRY["beam_flux_lm"]), CONE_DEG)
V2_ON_AXIS_CLAIMED_CD = PROFILE_FACTOR_CLAIMED * HARD_CONE_CD
CERTIFICATE = json.loads(GAIN_CERTIFICATE.read_text(encoding="utf-8"))
GAIN_RATIO_PUBLISHED = float(CERTIFICATE["reference_gain_ratio"])
LIBRARY = json.loads(MATERIAL_LIBRARY.read_text(encoding="utf-8"))
MIRROR_ROW = next(row for row in LIBRARY["materials"] if row["material"] == MIRROR_MATERIAL)
chroma = np.asarray(MIRROR_CHROMA, dtype=float)
MIRROR_COLOUR = tuple(float(v) for v in chroma * float(MIRROR_ROW["reflectance"]) / float(chroma @ lampfixture.LUMA))
SOURCE_FILES = [MISSION_SCENE, INSPECTOR_USD, GROUP3_SCENE, GROUP3_PROFILE, ENGINEERING, PHOTOMETRIC_UNITS, GAIN_CERTIFICATE, MATERIAL_LIBRARY]
SOURCE_TABLE = pd.DataFrame([{"file": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in SOURCE_FILES])
RUN.write_text(RUN.dir("tables") / "sources.csv", SOURCE_TABLE.to_csv(index=False), role="table")
display(SOURCE_TABLE)
print(f"[SOURCES] v2 beam_flux_lm={PHOTOMETRY['beam_flux_lm']:.1f} cone_deg={CONE_DEG} hard_cone_cd={HARD_CONE_CD:.0f} profile_factor_claimed={PROFILE_FACTOR_CLAIMED:.4f} v2_on_axis_claimed_cd={V2_ON_AXIS_CLAIMED_CD:.0f} group3_lamp_lm={GROUP3_LAMP_POWER:.1f} ratio={GROUP3_LAMP_POWER / float(PHOTOMETRY['beam_flux_lm']):.4f}")
print(f"[SOURCES] group3 lamp inputs equal v2 apart from power: {all(np.isclose(float(V2_LAMP_INPUTS[k]), float(v)) if isinstance(v, int | float) and not isinstance(v, bool) else V2_LAMP_INPUTS[k] == v for k, v in GROUP3_LAMP_INPUTS.items() if k in V2_LAMP_INPUTS)} gain_ratio_published={GAIN_RATIO_PUBLISHED:.6f} mirror={MIRROR_MATERIAL} reflectance={MIRROR_ROW['reflectance']:.4f} roughness={MIRROR_ROW['roughness']:.3f} colour={[round(c, 4) for c in MIRROR_COLOUR]}")

# %% [markdown]
# ### 3.2 Light Cases
#
# Every case holds one light; lamps hang above the Lambert panel on its normal, distant lights shine straight down, and the mirror case puts the lamp beside the camera over the gold mirror.

# %%
# declare the light cases and their analytic panel illuminance
sun_lux = float(SOURCES["mission_sun"]["attributes"]["inputs:intensity"]["value"])
group3_sun_lux = float(SOURCES["group3_sun_over"]["attributes"]["inputs:intensity"]["value"])
fill_intensity = float(SOURCES["group3_fill"]["attributes"]["inputs:intensity"]["value"])
down = (0.0, 0.0, -1.0)
CASES = [
    {"name": "sun_mission", "source": SOURCES["mission_sun"], "light_position": (0.0, 0.0, DISTANT_HEIGHT_M), "emit_toward": down, "expected_lux": sun_lux, "basis": "mission Sun intensity, a normalized distant light at normal incidence"},
    {"name": "sun_group3", "source": SOURCES["mission_sun"], "overrides": {"inputs:intensity": group3_sun_lux}, "light_position": (0.0, 0.0, DISTANT_HEIGHT_M), "emit_toward": down, "expected_lux": group3_sun_lux, "basis": "Group 3's over on the release Sun"},
    {"name": "fill_group3", "source": SOURCES["group3_fill"], "light_position": (0.0, 0.0, DISTANT_HEIGHT_M), "emit_toward": down, "expected_lux": fill_intensity * GROUP3_FILL_FACTOR, "basis": "Group 3's raster conversion, intensity times the reported factor"},
    {"name": "fill_group3_normalized", "source": SOURCES["group3_fill"], "overrides": {"inputs:normalize": True}, "light_position": (0.0, 0.0, DISTANT_HEIGHT_M), "emit_toward": down, "expected_lux": fill_intensity, "basis": "the same fill normalized, the control"},
    *[{"name": f"lamp_v2_d{int(d):02d}", "source": SOURCES["v2_lamp"], "light_position": (0.0, 0.0, d), "emit_toward": down, "distance_m": d, "expected_lux": V2_ON_AXIS_CLAIMED_CD / d**2, "basis": "Group 1's claimed on-axis intensity (hard cone times the profile factor) over distance squared"} for d in LAMP_DISTANCES],
    {"name": f"lamp_group3_d{int(GROUP3_LAMP_DISTANCE):02d}", "source": SOURCES["v2_lamp"], "overrides": {"photometric:power": GROUP3_LAMP_POWER}, "light_position": (0.0, 0.0, GROUP3_LAMP_DISTANCE), "emit_toward": down, "distance_m": GROUP3_LAMP_DISTANCE, "expected_lux": GROUP3_RASTER_LAMP_CD / GROUP3_LAMP_DISTANCE**2, "basis": "Group 3's raster fit of the 4x lamp"},
    {"name": f"mirror_v2_d{int(MIRROR_DISTANCE):02d}", "source": SOURCES["v2_lamp"], "light_position": (MIRROR_CENTRE[0], MIRROR_CENTRE[1], MIRROR_CENTRE[2] + MIRROR_DISTANCE), "emit_toward": down, "distance_m": MIRROR_DISTANCE, "expected_lux": V2_ON_AXIS_CLAIMED_CD / MIRROR_DISTANCE**2, "basis": "the Lambert expectation D-mmaciejewski-019 applied, read on a specular mirror"},
    {"name": "dark", "source": None, "expected_lux": 0.0, "basis": "no light"},
]
CASE_TABLE = pd.DataFrame([{"case": c["name"], "light": c["source"]["type"] if c["source"] else "none", "expected_lux": c["expected_lux"], "distance_m": c.get("distance_m"), "basis": c["basis"]} for c in CASES])
display(CASE_TABLE)
print(f"[CASES] cases={len(CASES)} sun_lux={sun_lux:.1f} group3_sun_lux={group3_sun_lux:.1f} fill_intensity={fill_intensity:.0f}")

# %% [markdown]
# ### 3.3 Fixture Stage
#
# The stage holds both panels and a variant set with one variant per case; it is reopened and every variant's light is checked.

# %%
# author the fixture stage and verify every variant's light
FIXTURE_STAGE = RUN.dir("stages") / "lamp_photometry_fixture.usda"
stage_report = report.start("FIXTURE", cases=len(CASES), albedo=PANEL_ALBEDO, mirror=MIRROR_MATERIAL)
FIXTURE = lampfixture.author(FIXTURE_STAGE, CASES, panel_albedo=PANEL_ALBEDO, panel_half_m=PANEL_HALF_M, mirror_centre=tuple(MIRROR_CENTRE), mirror_half_m=MIRROR_HALF_M, mirror_colour=MIRROR_COLOUR, mirror_roughness=float(MIRROR_ROW["roughness"]))
RUN.register(FIXTURE_STAGE, role="usd")
FIXTURE_TABLE = pd.DataFrame(FIXTURE["cases"])
RUN.write_text(RUN.dir("tables") / "fixture_cases.csv", FIXTURE_TABLE.to_csv(index=False), role="table")
display(FIXTURE_TABLE)
stage_report.done("MEASURED", cases=len(FIXTURE_TABLE), stage=FIXTURE_STAGE.name, meters_per_unit=FIXTURE["meters_per_unit"], up=FIXTURE["up_axis"])

# %% [markdown]
# ### 3.4 Views & Exposures
#
# Each view looks straight down at its target point on the inspector's own sensor and lens; its exposure puts the expected panel radiance at the target level through Group 1's published camera gain.

# %%
# lay out the views and their exposures
SPEC_CAMERA = ENGINEERING_RECORD["camera"]
WIDTH = int(round(SPEC_CAMERA["resolution_pixels"][0] * RESOLUTION_SCALE))
HEIGHT = int(round(SPEC_CAMERA["resolution_pixels"][1] * RESOLUTION_SCALE))
APERTURE_H_MM = SPEC_CAMERA["resolution_pixels"][0] * SPEC_CAMERA["pixel_pitch_m"] * 1e3
APERTURE_V_MM = SPEC_CAMERA["resolution_pixels"][1] * SPEC_CAMERA["pixel_pitch_m"] * 1e3
FOCAL_MM = SPEC_CAMERA["focal_length_m"] * 1e3


def view_for(case: dict, *, name: str, focal_mm: float, level_scale: float = 1.0) -> dict:
    """A downward view of the case's target point beside its light, exposed for the expected panel radiance."""
    if case["source"] is None or case["source"]["type"] == "DistantLight":
        target = (0.0, 0.0, 0.0)
        eye = (0.0, 0.0, DISTANT_HEIGHT_M)
    else:
        lx, ly, lz = case["light_position"]
        target = (lx, ly, lz - case["distance_m"])
        eye = (lx + CAMERA_OFFSET_M, ly, lz)
    expected = case["expected_lux"] if case["expected_lux"] > 0 else sun_lux
    exposure = lampfixture.exposure_for_level(TARGET_LEVEL * level_scale, lampfixture.lambert_radiance(PANEL_ALBEDO, expected), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=GAIN_RATIO_PUBLISHED)
    return {"name": name, "position": list(eye), "look_at": [eye[0], eye[1], target[2]], "up": [0.0, 1.0, 0.0], "exposure_time_s": exposure, "focal_length_mm": focal_mm, "horizontal_aperture_mm": APERTURE_H_MM, "vertical_aperture_mm": APERTURE_V_MM, "variant": {"set": lampfixture.VARIANT_SET, "selection": case["name"]}, "require_semantic_classes": 1}


VIEWS, TARGETS = [], {}
views_stage = report.start("VIEWS", cases=len(CASES))
for case in report.track(views_stage, CASES, total=len(CASES)):
    VIEWS.append(view_for(case, name=case["name"], focal_mm=FOCAL_MM))
    lx, ly, lz = case.get("light_position", (0.0, 0.0, DISTANT_HEIGHT_M))
    TARGETS[case["name"]] = (lx, ly, lz - case["distance_m"]) if case.get("distance_m") else (0.0, 0.0, 0.0)
sun_case = CASES[0]
VIEWS.append(view_for(sun_case, name="sun_mission__exposure_repeat", focal_mm=FOCAL_MM, level_scale=EXPOSURE_REPEAT_FACTOR))
TARGETS["sun_mission__exposure_repeat"] = TARGETS["sun_mission"]
profile_case = next(c for c in CASES if c.get("distance_m") == PROFILE_DISTANCE and c["name"].startswith("lamp_v2"))
VIEWS.append(view_for(profile_case, name=f"{profile_case['name']}__profile", focal_mm=PROFILE_FOCAL_MM))
TARGETS[f"{profile_case['name']}__profile"] = TARGETS[profile_case["name"]]
CASE_OF_VIEW = {v["name"]: v["variant"]["selection"] for v in VIEWS}
VIEW_TABLE_PLAN = pd.DataFrame([{"view": v["name"], "case": v["variant"]["selection"], "eye": v["position"], "focal_mm": v["focal_length_mm"], "exposure_time_s": v["exposure_time_s"]} for v in VIEWS])
RUN.write_text(RUN.dir("tables") / "view_plan.csv", VIEW_TABLE_PLAN.to_csv(index=False), role="table")
display(VIEW_TABLE_PLAN)
views_stage.done("MEASURED", views=len(VIEWS))
print(f"[VIEWS] views={len(VIEWS)} frame={WIDTH}x{HEIGHT} focal_mm={FOCAL_MM} aperture_mm={APERTURE_H_MM:.4f}x{APERTURE_V_MM:.4f} exposure_range_s=[{VIEW_TABLE_PLAN['exposure_time_s'].min():.3g}, {VIEW_TABLE_PLAN['exposure_time_s'].max():.3g}]")

# %% [markdown]
# ## 4. Rendering
#
# ### 4.1 Admission & Request
#
# One launch renders every view; the firefly filter and the denoiser are off and frames above one iteration accumulate to the declared sample count.

# %%
# assert the grant and build the capture request
print(f"[REQUEST before] views={len(VIEWS)} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib} cache={CACHE_ENABLED}")
allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} capture of the fixture at {WIDTH}x{HEIGHT}")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
accumulate = ["--accumulate-total"] if TOTAL_SPP > SPP_PER_ITERATION else []
REQUEST = {
    "name": "lamp_photometry", "stage_path": FIXTURE_STAGE, "views": VIEWS, "out_dir": RUN.dir("renders") / "fixture", "log_path": RUN.dir("logs") / "capture_fixture.log",
    "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": dict(K.values()), "exposure_mode": "fixed", "exposure_time_s": float(VIEWS[0]["exposure_time_s"]), "calibration_view": VIEWS[0]["name"],
    "annotators": ANNOTATORS, "require_semantic_classes": 1, "timeout_s": CAPTURE_TIMEOUT_S, "launch_settings": LAUNCH_SETTINGS or None, "cache": CACHE,
    "extra_flags": ["--variant-prim", lampfixture.FIXTURE_ROOT, "--no-fail-on-saturated", *accumulate],
}
print(f"[REQUEST] views={len(VIEWS)} spp={TOTAL_SPP} accumulate={bool(accumulate)} denoiser={RENDER_DENOISER} launch_settings={LAUNCH_SETTINGS} required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib}")

# %% [markdown]
# ### 4.2 Path-Traced Capture
#
# The launch runs as an in-allocation container step; its settings are read back after the stage opens.

# %%
# render the fixture
SAMPLER.set_phase("capture")
CAPTURE_STARTED = time.perf_counter()
RESULT = renderstage.capture_many({"fixture": REQUEST}, workers=CAPTURE_WORKERS)["fixture"]
CAPTURE_ELAPSED_S = time.perf_counter() - CAPTURE_STARTED
held = RESULT.report.get("launch_settings_after_open") or {}
readback = (RESULT.report.get("kit") or {}).get("settings_readback") or {}
LAUNCH = {"status": RESULT.status, "views": RESULT.report.get("views", 0), "seconds": round(RESULT.elapsed_s, 1), "settings_held": json.dumps(held), "settings_ok": all(held.get(p) == v for p, v in LAUNCH_SETTINGS.items()), "denoiser_readback": readback.get("/rtx/pathtracing/optixDenoiser/enabled"), "cache_key": RESULT.cache_key[:16]}
display(pd.DataFrame([LAUNCH]).T.rename(columns={0: "value"}))
print(f"[CAPTURE] status={RESULT.status} views={LAUNCH['views']} elapsed_s={CAPTURE_ELAPSED_S:.1f} settings_ok={LAUNCH['settings_ok']} denoiser_readback={LAUNCH['denoiser_readback']}")
if not RESULT.ok:
    raise RuntimeError(f"fixture capture did not complete: {RESULT.reason}")

# %% [markdown]
# ## 5. Readback
#
# Every view is read back with its sidecar; HdrColor luma, the labelled panel mask and the world position of every pixel stay on the device.

# %%
# read every view back and measure its target patch on the device
SAMPLER.set_phase("readback")
LUMA_W = xp.asarray(lampfixture.LUMA)
FRAMES, rows = {}, []
stage_report = report.start("READBACK", views=len(VIEWS))
for view in report.track(stage_report, VIEWS, total=len(VIEWS)):
    loaded = renders.load_view(RESULT.out_dir, view["name"])
    side = loaded["sidecar"]
    hdr = xp.asarray(loaded["arrays"]["HdrColor"])[..., :3].astype(xp.float64)
    rgb = xp.asarray(loaded["arrays"]["rgb"])[..., :3].astype(xp.float64) / 255.0
    depth = xp.asarray(loaded["arrays"]["distance_to_camera"]).astype(xp.float64)
    labels = loaded["labels"]["annotators"]["semantic_segmentation"]["idToLabels"]
    panel_ids = [int(i) for i, e in labels.items() if e.get("class", "") in (lampfixture.PANEL_CLASS, lampfixture.MIRROR_CLASS)]
    panel = xp.isin(xp.asarray(loaded["arrays"]["semantic_segmentation"]), xp.asarray(panel_ids)) & xp.isfinite(depth) & (depth > 0)
    world = lampfixture.backproject(xp.where(panel, depth, 0.0), side["camera_to_world"], side["camera_intrinsics"], xp=xp)
    target = xp.asarray(TARGETS[view["name"]], dtype=xp.float64)
    case = next(c for c in CASES if c["name"] == CASE_OF_VIEW[view["name"]])
    radius = PATCH_RADIUS_FRACTION * (case.get("distance_m") or DISTANT_HEIGHT_M)
    patch = panel & (xp.linalg.norm(world[..., :2] - target[:2], axis=-1) <= radius)
    luma_hdr = hdr @ LUMA_W
    luma_rgb = rgb @ LUMA_W
    unclipped = patch & (rgb.max(axis=-1) < 254.5 / 255.0)
    gain = lampfixture.camera_level(1.0, exposure_time_s=float(side["exposure"]["exposure_time_s"]), film_iso=EXPOSURE_FILM_ISO, f_number=EXPOSURE_F_NUMBER, responsivity=EXPOSURE_RESPONSIVITY, gain_ratio=1.0)
    FRAMES[view["name"]] = {"hdr": luma_hdr, "panel": panel, "world": world, "gain": gain, "case": case}
    rows.append({"view": view["name"], "case": case["name"], "renderer": side["renderer"], "effective_spp": int(side["accumulation"]["effective_spp"]), "exposure_time_s": float(side["exposure"]["exposure_time_s"]), "gain_hypothesis": gain,
                 "panel_fraction": float(panel.mean()), "patch_pixels": int(patch.sum()), "patch_hdr_mean": float(luma_hdr[patch].mean()) if bool(patch.any()) else float("nan"), "patch_hdr_std": float(luma_hdr[patch].std()) if bool(patch.any()) else float("nan"),
                 "patch_rgb_mean": float(luma_rgb[unclipped].mean()) if bool(unclipped.any()) else float("nan"), "patch_rgb_clipped_fraction": float(1.0 - unclipped.sum() / max(int(patch.sum()), 1)), "frame_hdr_max": float(luma_hdr.max()), "frame_hdr_p999": float(xp.percentile(luma_hdr[panel], 99.9)) if bool(panel.any()) else float("nan")})
READBACK = pd.DataFrame(rows)
RUN.write_text(RUN.dir("tables") / "readback.csv", READBACK.to_csv(index=False), role="table")
display(READBACK)
stage_report.done("MEASURED", views=len(READBACK), path_traced=int((READBACK["renderer"] == "PathTracing").sum()), spp_min=int(READBACK["effective_spp"].min()))

# %% [markdown]
# ## 6. Calibration
#
# ### 6.1 Camera Gain & HdrColor Scale
#
# The Sun panel fixes the renderer's gain against the camera law; the repeat at a longer exposure shows whether HdrColor follows the exposure.

# %%
# measure the camera gain ratio on the Sun panel and the HdrColor response to exposure
sun_row = READBACK.set_index("view").loc["sun_mission"]
repeat_row = READBACK.set_index("view").loc["sun_mission__exposure_repeat"]
SUN_RADIANCE = lampfixture.lambert_radiance(PANEL_ALBEDO, sun_lux)
GAIN_RATIO_MEASURED = float(sun_row["patch_hdr_mean"]) / (float(sun_row["gain_hypothesis"]) * SUN_RADIANCE)
HDR_EXPOSURE_RESPONSE = (float(repeat_row["patch_hdr_mean"]) / float(sun_row["patch_hdr_mean"])) / (float(repeat_row["exposure_time_s"]) / float(sun_row["exposure_time_s"]))
RGB_TO_HDR = float(sun_row["patch_rgb_mean"]) / float(sun_row["patch_hdr_mean"])
GAIN_TABLE = pd.DataFrame([{"gain_ratio_measured": GAIN_RATIO_MEASURED, "gain_ratio_published": GAIN_RATIO_PUBLISHED, "relative_difference": GAIN_RATIO_MEASURED / GAIN_RATIO_PUBLISHED - 1.0, "hdr_exposure_response": HDR_EXPOSURE_RESPONSE, "rgb_over_hdr": RGB_TO_HDR}])
display(GAIN_TABLE)
print(f"[GAIN] measured={GAIN_RATIO_MEASURED:.6f} published={GAIN_RATIO_PUBLISHED:.6f} rel={GAIN_RATIO_MEASURED / GAIN_RATIO_PUBLISHED - 1:+.4f} hdr_follows_exposure={HDR_EXPOSURE_RESPONSE:.4f} rgb_over_hdr={RGB_TO_HDR:.4f}")

# %% [markdown]
# ### 6.2 Illuminance Of Every Light
#
# Each panel reading becomes the illuminance that would produce it, through the measured gain; the ratio to each light's expectation is the finding.

# %%
# convert every patch reading to illuminance and compare it with its expectation


def measured_lux(row: pd.Series) -> float:
    """The panel illuminance a patch reading implies under the measured gain."""
    return float(row["patch_hdr_mean"]) / (float(row["gain_hypothesis"]) * GAIN_RATIO_MEASURED) * math.pi / PANEL_ALBEDO


LUX = READBACK[~READBACK["view"].str.contains("__")].copy()
LUX["expected_lux"] = [next(c for c in CASES if c["name"] == name)["expected_lux"] for name in LUX["case"]]
LUX["measured_lux"] = LUX.apply(measured_lux, axis=1)
LUX["measured_over_expected"] = LUX["measured_lux"] / LUX["expected_lux"].where(LUX["expected_lux"] > 0)
LUX["stops_from_expected"] = np.log2(LUX["measured_over_expected"])
LUX["stops_below_mission_sun"] = np.log2(sun_lux / LUX["measured_lux"].where(LUX["measured_lux"] > 0))
LUX["distance_m"] = [next(c for c in CASES if c["name"] == name).get("distance_m") for name in LUX["case"]]
LUX["on_axis_cd"] = LUX["measured_lux"] * LUX["distance_m"] ** 2
RUN.write_text(RUN.dir("tables") / "illuminance.csv", LUX.to_csv(index=False), role="table")
display(LUX[["case", "expected_lux", "measured_lux", "measured_over_expected", "stops_from_expected", "stops_below_mission_sun", "on_axis_cd"]])
print(f"[LUX] cases={len(LUX)} " + " ".join(f"{r.case}={r.measured_lux:.4g}lx({r.measured_over_expected:.4f}x)" for r in LUX.itertuples()))

# %% [markdown]
# ### 6.3 Floodlight Intensity, Inverse Square & Flux
#
# The v2 lamp's on-axis intensity at every range, its spread, Group 3's 4x lamp against its raster fit, and the four lamps against the Sun at the survey standoff.

# %%
# reduce the lamp readings to on-axis intensity and compare them with every claim
lamps = LUX[LUX["case"].str.startswith("lamp_v2")]
V2_ON_AXIS_CD = float(lamps["on_axis_cd"].mean())
INVERSE_SQUARE_SPREAD = float((lamps["on_axis_cd"].max() - lamps["on_axis_cd"].min()) / lamps["on_axis_cd"].mean())
group3_row = LUX[LUX["case"].str.startswith("lamp_group3")].iloc[0]
GROUP3_ON_AXIS_CD = float(group3_row["on_axis_cd"])
standoff = max(LAMP_DISTANCES)
FOUR_LAMP_LUX = 4 * V2_ON_AXIS_CD / standoff**2
LAMP_FINDINGS = pd.DataFrame([
    {"quantity": "v2 on-axis intensity, measured (cd)", "value": V2_ON_AXIS_CD},
    {"quantity": "v2 on-axis intensity, Group 1 claim (cd)", "value": V2_ON_AXIS_CLAIMED_CD},
    {"quantity": "v2 hard-cone intensity (cd)", "value": HARD_CONE_CD},
    {"quantity": "measured profile factor", "value": V2_ON_AXIS_CD / HARD_CONE_CD},
    {"quantity": "inverse-square spread over the ranges", "value": INVERSE_SQUARE_SPREAD},
    {"quantity": "Group 3 4x lamp on-axis, measured (cd)", "value": GROUP3_ON_AXIS_CD},
    {"quantity": "Group 3 4x lamp, raster fit (cd)", "value": GROUP3_RASTER_LAMP_CD},
    {"quantity": "Group 3 measured over its raster fit", "value": GROUP3_ON_AXIS_CD / GROUP3_RASTER_LAMP_CD},
    {"quantity": "Group 3 lamp over v2 lamp", "value": GROUP3_ON_AXIS_CD / V2_ON_AXIS_CD},
    {"quantity": f"four v2 lamps at {standoff:g} m (lx)", "value": FOUR_LAMP_LUX},
    {"quantity": f"four v2 lamps at {standoff:g} m, stops below the mission Sun", "value": lampfixture.stops(sun_lux / FOUR_LAMP_LUX)},
])
RUN.write_text(RUN.dir("tables") / "lamp_findings.csv", LAMP_FINDINGS.to_csv(index=False), role="table")
display(LAMP_FINDINGS)
print(f"[LAMP] v2_on_axis_cd={V2_ON_AXIS_CD:.0f} claimed={V2_ON_AXIS_CLAIMED_CD:.0f} ratio={V2_ON_AXIS_CD / V2_ON_AXIS_CLAIMED_CD:.4f} spread={INVERSE_SQUARE_SPREAD:.4f} group3_cd={GROUP3_ON_AXIS_CD:.0f} group3_over_fit={GROUP3_ON_AXIS_CD / GROUP3_RASTER_LAMP_CD:.3f} four_lamps_lux={FOUR_LAMP_LUX:.1f}")

# %% [markdown]
# ### 6.4 Beam Profile & Flux
#
# The wide view at the profile distance gives the intensity in every direction of the cone, from each panel pixel's illuminance, range and incidence; integrating it gives the flux the renderer actually emits.

# %%
# measure the beam profile and integrate the emitted flux on the device
frame = FRAMES[f"{profile_case['name']}__profile"]
lamp_position = xp.asarray(profile_case["light_position"], dtype=xp.float64)
vec = frame["world"] - lamp_position
rng = xp.linalg.norm(vec, axis=-1)
theta = xp.degrees(xp.arccos(xp.clip(-vec[..., 2] / xp.maximum(rng, 1e-9), -1.0, 1.0)))
cos_incidence = xp.clip((lamp_position[2] - frame["world"][..., 2]) / xp.maximum(rng, 1e-9), 0.0, 1.0)
lux_map = frame["hdr"] / (frame["gain"] * GAIN_RATIO_MEASURED) * math.pi / PANEL_ALBEDO
intensity = lux_map * rng**2 / xp.maximum(cos_incidence, 1e-9)
valid = frame["panel"] & (cos_incidence > 0)
edges = np.arange(0.0, PROFILE_MAX_DEG + PROFILE_BIN_DEG, PROFILE_BIN_DEG)
bins = xp.digitize(theta[valid], xp.asarray(edges)) - 1
values = intensity[valid]
profile_rows = []
profile_stage = report.start("PROFILE", bins=len(edges) - 1, bin_deg=PROFILE_BIN_DEG, pixels=int(valid.sum()))
for b in report.track(profile_stage, range(len(edges) - 1), total=len(edges) - 1):
    sel = bins == b
    count = int(sel.sum())
    profile_rows.append({"theta_lo_deg": edges[b], "theta_hi_deg": edges[b + 1], "pixels": count, "intensity_cd": float(xp.median(values[sel])) if count else float("nan")})
PROFILE = pd.DataFrame(profile_rows)
profile_stage.done("MEASURED", bins=len(PROFILE), filled=int(PROFILE["intensity_cd"].notna().sum()))
covered = PROFILE.dropna(subset=["intensity_cd"])
solid = 2 * np.pi * (np.cos(np.radians(covered["theta_lo_deg"])) - np.cos(np.radians(covered["theta_hi_deg"])))
FLUX_MEASURED_LM = float((covered["intensity_cd"] * solid).sum())
FLUX_COVERED_TO_DEG = float(covered["theta_hi_deg"].max())
RUN.write_text(RUN.dir("tables") / "beam_profile.csv", PROFILE.to_csv(index=False), role="table")
display(PROFILE.iloc[:: max(1, len(PROFILE) // 20)])
print(f"[PROFILE] bins={len(PROFILE)} covered_to_deg={FLUX_COVERED_TO_DEG:.1f} flux_measured_lm={FLUX_MEASURED_LM:.0f} declared_lm={float(SOURCES['v2_lamp']['attributes']['photometric:power']['value']):.0f} ratio={FLUX_MEASURED_LM / float(SOURCES['v2_lamp']['attributes']['photometric:power']['value']):.4f} on_axis_bin_cd={PROFILE['intensity_cd'].iloc[0]:.0f}")

# %% [markdown]
# ### 6.5 Mirror Glint
#
# The gold mirror under the same lamp shows the specular glint; its peak against the Lambert level of the same exposure is what a Lambert expectation misses.

# %%
# compare the mirror's glint with the Lambert panel at the same lamp and range
mirror_view = f"mirror_v2_d{int(MIRROR_DISTANCE):02d}"
lambert_view = f"lamp_v2_d{int(MIRROR_DISTANCE):02d}"
mirror_frame = FRAMES[mirror_view]
lambert_level = float(READBACK.set_index("view").loc[lambert_view, "patch_hdr_mean"]) / float(FRAMES[lambert_view]["gain"]) * float(mirror_frame["gain"])
glint_peak = float(mirror_frame["hdr"][mirror_frame["panel"]].max())
glint_p999 = float(xp.percentile(mirror_frame["hdr"][mirror_frame["panel"]], 99.9))
glint_area_px = int((mirror_frame["hdr"][mirror_frame["panel"]] > 1.0).sum())
GLINT = pd.DataFrame([{"lambert_level_at_mirror_exposure": lambert_level, "glint_peak_level": glint_peak, "glint_p999_level": glint_p999, "peak_stops_above_lambert": lampfixture.stops(glint_peak / lambert_level), "p999_stops_above_lambert": lampfixture.stops(glint_p999 / lambert_level), "pixels_above_clip": glint_area_px}])
RUN.write_text(RUN.dir("tables") / "mirror_glint.csv", GLINT.to_csv(index=False), role="table")
display(GLINT)
print(f"[GLINT] lambert_level={lambert_level:.4g} peak={glint_peak:.4g} peak_stops={lampfixture.stops(glint_peak / lambert_level):.2f} p999_stops={lampfixture.stops(glint_p999 / lambert_level):.2f} clipped_px={glint_area_px}")

# %% [markdown]
# ### 6.6 Calibration Figure
#
# The measured beam profile against the hard cone and Group 1's claimed on-axis value, every light's illuminance against its expectation, and the glint frame.

# %%
# draw the profile, the illuminance ratios and the glint
print(f"[FIGURE before] profile_bins={len(PROFILE)} cases={len(LUX)}")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(PROFILE["theta_lo_deg"] + PROFILE_BIN_DEG / 2, PROFILE["intensity_cd"], label="measured (RTX path traced)")
axes[0].axhline(HARD_CONE_CD, color="grey", ls="--", label=f"hard cone {HARD_CONE_CD:,.0f} cd")
axes[0].axhline(V2_ON_AXIS_CLAIMED_CD, color="tab:orange", ls=":", label=f"Group 1 claim {V2_ON_AXIS_CLAIMED_CD:,.0f} cd")
axes[0].axvline(CONE_DEG, color="k", lw=0.8)
axes[0].set(title="v2 floodlight beam profile", xlabel="angle from beam axis (deg)", ylabel="intensity (cd)")
axes[0].legend(fontsize=8)
ratio = LUX[LUX["expected_lux"] > 0]
axes[1].barh(ratio["case"], ratio["measured_over_expected"])
axes[1].axvline(1.0, color="k", lw=0.8)
axes[1].set(title="measured over expected illuminance", xlabel="ratio")
glint_img = cp.asnumpy(mirror_frame["hdr"])
axes[2].imshow(np.log2(np.maximum(glint_img / lambert_level, 2**-6)), cmap="magma")
axes[2].set(title="mirror frame, log2 of level over the Lambert level", xticks=[], yticks=[])
fig.tight_layout()
FIGURE = figures.publish(fig, RUN.dir("figures") / "lamp_photometry.png", subject="v2 floodlight beam profile, measured over expected illuminance for every light, and the gold-mirror glint", sidecar={"lamp_findings": LAMP_FINDINGS.to_dict(orient="records"), "illuminance": LUX[["case", "expected_lux", "measured_lux", "measured_over_expected"]].to_dict(orient="records"), "glint": GLINT.to_dict(orient="records")[0]}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE}")

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance
#
# The fixture is accepted when it rendered as declared, reproduces the published camera gain, holds the inverse square and reads dark with no light. The lamp, fill and Sun ratios are findings, not criteria.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
dark_level = float(READBACK.set_index("view").loc["dark", "patch_hdr_mean"])
ACCEPT.record("LP-01", "The launch rendered every view path traced at the declared samples with the firefly filter and denoiser off as declared", passed=RESULT.ok and bool(LAUNCH["settings_ok"]) and LAUNCH["denoiser_readback"] == RENDER_DENOISER and bool((READBACK["renderer"] == "PathTracing").all()) and bool((READBACK["effective_spp"] == TOTAL_SPP).all()), measured=f"views={len(READBACK)} spp={sorted(READBACK['effective_spp'].unique().tolist())} settings_ok={LAUNCH['settings_ok']} denoiser={LAUNCH['denoiser_readback']}", evidence="tables/readback.csv")
ACCEPT.record("LP-02", "The Sun panel reproduces the published camera gain ratio within tolerance", passed=abs(GAIN_RATIO_MEASURED / GAIN_RATIO_PUBLISHED - 1.0) <= GAIN_TOLERANCE, measured=f"measured={GAIN_RATIO_MEASURED:.6f} published={GAIN_RATIO_PUBLISHED:.6f} tolerance={GAIN_TOLERANCE}", evidence="tables/readback.csv")
ACCEPT.record("LP-03", "The v2 lamp's on-axis intensity agrees at every range (inverse square)", passed=INVERSE_SQUARE_SPREAD <= INVERSE_SQUARE_TOLERANCE, measured=f"spread={INVERSE_SQUARE_SPREAD:.4f} tolerance={INVERSE_SQUARE_TOLERANCE} on_axis_cd={lamps['on_axis_cd'].round(0).tolist()}", evidence="tables/illuminance.csv")
ACCEPT.record("LP-04", "The panel reads dark with no light", passed=dark_level <= DARK_MAX_LEVEL, measured=f"dark_level={dark_level:.3e} ceiling={DARK_MAX_LEVEL}", evidence="tables/readback.csv")
ACCEPT.record("LP-05", "Every case, the profile and the glint have a reading", passed=bool(LUX["measured_lux"].notna().all()) and bool(PROFILE["intensity_cd"].notna().any()) and math.isfinite(glint_peak), measured=f"cases={len(LUX)} profile_bins={int(PROFILE['intensity_cd'].notna().sum())} glint_peak={glint_peak:.4g}", evidence="tables/illuminance.csv")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 7.2 Compute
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
# ### 7.3 Close-Out
#
# The headline readings and the artifact paths a reviewer needs.

# %%
# close the run with the headline readings and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
HEADLINE = {
    "gain_ratio_measured": GAIN_RATIO_MEASURED, "v2_on_axis_cd": V2_ON_AXIS_CD, "v2_on_axis_claimed_cd": V2_ON_AXIS_CLAIMED_CD, "profile_factor_measured": V2_ON_AXIS_CD / HARD_CONE_CD, "beam_flux_measured_lm": FLUX_MEASURED_LM,
    "beam_flux_declared_lm": float(SOURCES["v2_lamp"]["attributes"]["photometric:power"]["value"]), "group3_on_axis_cd": GROUP3_ON_AXIS_CD, "group3_over_raster_fit": GROUP3_ON_AXIS_CD / GROUP3_RASTER_LAMP_CD,
    "four_lamps_lux_at_standoff": FOUR_LAMP_LUX, "four_lamps_stops_below_sun": lampfixture.stops(sun_lux / FOUR_LAMP_LUX), "glint_peak_stops_above_lambert": lampfixture.stops(glint_peak / lambert_level),
    **{f"{r.case}_measured_over_expected": float(r.measured_over_expected) for r in LUX.itertuples() if np.isfinite(r.measured_over_expected)},
}
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "fixture_stage": str(FIXTURE_STAGE), "views": len(READBACK), "headline": HEADLINE, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "capture_elapsed_s": round(CAPTURE_ELAPSED_S, 1), "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([HEADLINE]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} views={len(READBACK)} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH}")
