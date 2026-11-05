# %% [markdown]
# # Calibrated Environment V1
#
# Lighting epochs study, stage `calibrated_environment_v1`, the first stage of the pipeline chain, with no upstream stage.
#
# This stage produces the measured lighting basis every downstream render inherits: the sun vector at the configured ephemeris epoch derived from the JPL Horizons states, the environment layer carrying a background-only star-map dome and a normalised sun at the illuminance integrated from the TSIS-1 spectrum, the Lambertian calibration gate that proves the renderer reproduces that illuminance within tolerance, and the named lighting presets authored as a USD variant set with per-preset sun geometry. The method is the proven weeks 2, 3 and 5 pipeline, reorganised under this experiment's identity; the frozen originals stay pinned under `archive/m2_weeks_01_06/` and the protocol is `research/studies/lighting_epochs/protocols/calibrated_environment_v1.md`.
#
# One stage needs a GPU: the calibration render. It runs as a container job step inside the allocation this notebook already holds, and where the granted budget cannot carry it the gate reports blocked with the measured deficit rather than rendering something smaller. Preset renders and the sidecar reproduction check belong to `validation_renders_v1`, not to this stage.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Ephemeris & Sun Vector](#3-ephemeris--sun-vector)
# - [4. Environment Layer](#4-environment-layer)
# - [5. Lambertian Calibration Gate](#5-lambertian-calibration-gate)
# - [6. Lighting Presets](#6-lighting-presets)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The same harness and the same pinned kernel as the frozen weeks, so a reviewer who can re-run one stage can re-run any of them.

# %%
# imports
import getpass
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

import dtlib
from dtlib import acceptance, allocation, cache, config, figures, mlflow_run, perf, renderstage, report, run, spectral, telemetry

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "calibrated_environment_v1"
STUDY = "lighting_epochs"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
PROGRAMS = TEAM_ROOT / "src" / "programs"
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# This notebook submits no job. The calibration render in section 5 runs as a job step inside the allocation reported here, so these slices are the ceiling every stage in the run works within.

# %%
# read the granted allocation and the live slice size from the site knobs
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()
display(pd.DataFrame([{
    "job_id": GRANTED.job_id or "absent",
    "source": GRANTED.source,
    "shards_granted": GRANTED.shards,
    "slice_mib": GRANTED.slice_mib,
    "budget_mib": GRANTED.budget_mib,
    "cpus": GRANTED.cpus,
    "site_shard_count": int(SHARD_ENV.get("GPU_SHARD_COUNT", 0)),
    "site_max_per_job": int(SHARD_ENV.get("GPU_SHARD_MAX_PER_JOB", 0)),
    "helper_says": allocation.budget_from_helper(),
}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, gpu_stages_this_run=1)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt root `tools/allocate_attempt.py` allocated for this experiment, verifying the protocol pin, and every library that takes a seed is seeded from the project seed.

# %%
# bind this run to its allocated attempt and verify the protocol pin
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] not in (EXPERIMENT, "target_build_v1"):
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], experiment=ATTEMPT["experiment"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses, resolved from the layered config (common pipeline, target, experiment) and frozen. The ephemeris epoch and stride, the render band, the star-map selection, the calibration plate and its tolerance, the exposure contract the gate render declares, and the preset source file are all parameters, so a reviewer changes any of them by setting a `DT_<NAME>` variable and re-running.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", WORKSPACE / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", WORKSPACE / "interface_test", config.as_path), note="test mode publishes its own tree so a pre-check never poses as full evidence")
CACHE_ROOT = K("CACHE_ROOT", Path(f"/data/scratch/{getpass.getuser()}/digital_twin/cache"), config.as_path, note="identity-keyed cache shared across attempts; a hit is validated file by file")
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)

DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
EPHEMERIS_DIR = K("EPHEMERIS_DIR", DATA_ROOT / "jwst_ephemeris", config.as_path)
EPHEMERIS_EPOCH_UTC = K("EPHEMERIS_EPOCH_UTC", "2026-07-27 00:00:00")
EPHEMERIS_SAMPLE_STRIDE = K("EPHEMERIS_SAMPLE_STRIDE", 1, int, test=K("EPHEMERIS_SAMPLE_STRIDE_TEST", 12, int), units="rows")
AU_IN_METRES = K("AU_IN_METRES", 149597870700.0, float, units="m")
SOLAR_CONSTANT_REFERENCE_W_M2 = K("SOLAR_CONSTANT_REFERENCE_W_M2", 1361.0, float, units="W/m^2")

SOLAR_SPECTRUM_CSV = K("SOLAR_SPECTRUM_CSV", DATA_ROOT / "env_lighting/solar/tsis1_hsrs.csv", config.as_path)
STARMAP_DIR = K("STARMAP_DIR", DATA_ROOT / "env_lighting/starmaps", config.as_path)
STARMAP_SELECTION = K("STARMAP_SELECTION", "starmap_2020_16k")
DOME_INTENSITY_SCALE = K("DOME_INTENSITY_SCALE", 1.0, float, units="multiplier")
SUN_ANGULAR_DIAMETER_DEG = K("SUN_ANGULAR_DIAMETER_DEG", 0.53, float, units="deg")
ENVIRONMENT_BAND_NM = (K("ENVIRONMENT_BAND_NM_LOW", 400.0, float, units="nm"), K("ENVIRONMENT_BAND_NM_HIGH", 700.0, float, units="nm"))
TEAM_DATA_DIR = K("TEAM_DATA_DIR", TEAM_ROOT / "data", config.as_path)
CIE_CMF_URL = K("CIE_CMF_URL", "https://files.cie.co.at/CIE_xyz_1931_2deg.csv")
CIE_ILLUMINANT_URL = K("CIE_ILLUMINANT_URL", "https://files.cie.co.at/CIE_std_illum_D65.csv")

CAL_TARGET_REFLECTANCE = K("CAL_TARGET_REFLECTANCE", 0.18, float, units="fraction")
CAL_TARGET_SIZE_M = K("CAL_TARGET_SIZE_M", 1.0, float, units="m")
CAL_CAMERA_DISTANCE_M = K("CAL_CAMERA_DISTANCE_M", 3.0, float, units="m")
CAL_TOLERANCE = K("CAL_TOLERANCE", 0.10, float, units="fraction")
CAL_RENDER_WIDTH = K("CAL_RENDER_WIDTH", 512, int, units="px")
CAL_RENDER_HEIGHT = K("CAL_RENDER_HEIGHT", 512, int, units="px")
CAL_RENDER_SPP = K("CAL_RENDER_SPP", 256, int, test=K("CAL_RENDER_SPP_TEST", 64, int), units="samples")
CAL_REQUIRED_MIB = K("CAL_REQUIRED_MIB", 11602, int, units="MiB")
CAL_TIMEOUT_S = K("CAL_TIMEOUT_S", 3600.0, float, units="s")
CAL_TONEMAP_OP = K("CAL_TONEMAP_OP", 0, int)
CAL_EXPOSURE_TIME_S = K("CAL_EXPOSURE_TIME_S", 0.02, float, units="s")
CAL_EXPOSURE_CONSTANT = K("CAL_EXPOSURE_CONSTANT", 31.831, float)

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
EXPOSURE_LADDER = K("EXPOSURE_LADDER", "2.0,2e-9,1", test=K("EXPOSURE_LADDER_TEST", "2.0,2e-9,4"))
EXPOSURE_LADDER_SPP = K("EXPOSURE_LADDER_SPP", 32, int, units="samples")
EXPOSURE_BAND_LOW = K("EXPOSURE_BAND_LOW", 0.05, float, units="fraction")
EXPOSURE_BAND_HIGH = K("EXPOSURE_BAND_HIGH", 0.90, float, units="fraction")
EXPOSURE_TARGET_MEDIAN = K("EXPOSURE_TARGET_MEDIAN", 0.2121, float, units="fraction")
EXPOSURE_CLIPPED_MAX = K("EXPOSURE_CLIPPED_MAX", 0.25, float, units="fraction")
EXPOSURE_SUBJECT_MIN_FRACTION = K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float, units="fraction")
EXPOSURE_DEPTH_BACKGROUND_FACTOR = K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float)
EXPOSURE_PROBE_STOPS = K("EXPOSURE_PROBE_STOPS", 2.0, float, units="stops")
EXPOSURE_SETTLE_STEPS = K("EXPOSURE_SETTLE_STEPS", 1, int, units="steps")
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")

LIGHTING_PRESETS = K("LIGHTING_PRESETS", f"config/targets/{TARGET}/lighting_presets.yaml", PKG_PATH)
CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 2.1 Run Directory, Cache & Telemetry

# %%
# open the run tree, the cache, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "interface", "renders"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, usd=RUN.dir("usd"), interface=RUN.dir("interface"), cache=CACHE_ROOT, cache_enabled=CACHE_ENABLED, mlflow=TRACKER.reason, experiment=TRACKER.experiment)

# %% [markdown]
# ## 3. Ephemeris & Sun Vector
#
# ### 3.1 Ephemeris Loader
#
# The sun is placed from the real trajectory rather than from an arbitrary direction. Load the Horizons states, convert to metres, and derive the sun direction and distance at the configured epoch. The loader is the deliverable; the epoch is a parameter, and the environment layer in section 4 authors the sun this vector's epoch describes.

# %%
# load the Horizons states and derive the sun vector at the configured epoch
TEL.set_phase("ephemeris_and_sun_vector")
stage = report.start("EPHEMERIS", directory=EPHEMERIS_DIR, epoch=EPHEMERIS_EPOCH_UTC, stride=EPHEMERIS_SAMPLE_STRIDE)
sun_files = sorted(EPHEMERIS_DIR.glob("*sun*.csv"))
if not sun_files:
    raise FileNotFoundError(f"no sun-centred ephemeris under {EPHEMERIS_DIR}")
EPHEMERIS = pd.read_csv(sun_files[0])
EPHEMERIS = EPHEMERIS.iloc[::EPHEMERIS_SAMPLE_STRIDE].reset_index(drop=True)
EPHEMERIS["datetime"] = pd.to_datetime(EPHEMERIS["datetime_str"].str.replace("A.D. ", "", regex=False), format="%Y-%b-%d %H:%M:%S.%f", utc=True)
stage.step(states=len(EPHEMERIS), first=str(EPHEMERIS["datetime"].min()), last=str(EPHEMERIS["datetime"].max()))

# Horizons vectors are the spacecraft relative to the sun, so the sun direction from the spacecraft is the negated unit position.
positions_m = EPHEMERIS[["x", "y", "z"]].to_numpy() * AU_IN_METRES
distances_m = np.linalg.norm(positions_m, axis=1)
sun_directions = -positions_m / distances_m[:, None]

epoch = pd.Timestamp(EPHEMERIS_EPOCH_UTC, tz="UTC")
nearest = int((EPHEMERIS["datetime"] - epoch).abs().argmin())
EPOCH_STATE = {
    "requested_epoch": str(epoch),
    "nearest_state_utc": str(EPHEMERIS.loc[nearest, "datetime"]),
    "offset_hours": float((EPHEMERIS.loc[nearest, "datetime"] - epoch).total_seconds() / 3600),
    "sun_direction": [float(v) for v in sun_directions[nearest]],
    "sun_distance_m": float(distances_m[nearest]),
    "sun_distance_au": float(distances_m[nearest] / AU_IN_METRES),
    "light_time_s": float(EPHEMERIS.loc[nearest, "lighttime"] * 86400),
}
display(pd.DataFrame([EPOCH_STATE]).T.rename(columns={0: "value"}))
EPHEMERIS_PATH = RUN.write_json(RUN.dir("interface") / "sun_vector_at_epoch.json", EPOCH_STATE, role="interface")
stage.done("MEASURED", states=len(EPHEMERIS), epoch_offset_hours=EPOCH_STATE["offset_hours"], sun_distance_au=EPOCH_STATE["sun_distance_au"], light_time_s=EPOCH_STATE["light_time_s"])

# %% [markdown]
# ### 3.2 Trajectory Plotted
#
# The L2 halo orbit and the sun distance over the mission, with the configured epoch marked. The distance variation is what makes the epoch a parameter rather than a constant: solar irradiance follows the inverse square of this curve.

# %%
# plot the trajectory and the sun distance with the configured epoch marked
stage = report.start("EPHEMERIS FIGURE", states=len(EPHEMERIS))
fig = plt.figure(figsize=(14, 5.0))
ax3d = fig.add_subplot(1, 3, 1, projection="3d")
au = positions_m / AU_IN_METRES
ax3d.plot(au[:, 0], au[:, 1], au[:, 2], linewidth=0.6)
ax3d.scatter([au[nearest, 0]], [au[nearest, 1]], [au[nearest, 2]], s=40, color=figures.ACCENT, label="epoch")
ax3d.scatter([0], [0], [0], s=60, color="#e5c07b", label="sun")
ax3d.set_xlabel("x (AU)")
ax3d.set_ylabel("y (AU)")
ax3d.set_zlabel("z (AU)")
ax3d.set_title("Sun-centred trajectory")
ax3d.legend(fontsize=7)

ax = fig.add_subplot(1, 3, 2)
ax.plot(EPHEMERIS["datetime"], distances_m / AU_IN_METRES, linewidth=0.9)
ax.axvline(EPHEMERIS.loc[nearest, "datetime"], linestyle="--", color=figures.ACCENT, label="configured epoch")
ax.set_xlabel("date")
ax.set_ylabel("sun distance (AU)")
ax.set_title("Distance over the mission")
ax.tick_params(axis="x", rotation=30)
ax.legend(fontsize=7)

ax2 = fig.add_subplot(1, 3, 3)
irradiance = SOLAR_CONSTANT_REFERENCE_W_M2 / (distances_m / AU_IN_METRES) ** 2
ax2.plot(EPHEMERIS["datetime"], irradiance, linewidth=0.9)
ax2.axvline(EPHEMERIS.loc[nearest, "datetime"], linestyle="--", color=figures.ACCENT)
ax2.set_xlabel("date")
ax2.set_ylabel("irradiance (W/m^2)")
ax2.set_title("Inverse-square irradiance at the spacecraft")
ax2.tick_params(axis="x", rotation=30)

fig.suptitle(f"Ephemeris loader over {len(EPHEMERIS):,} Horizons states, epoch {EPOCH_STATE['nearest_state_utc']}")
figures.publish(
    fig,
    RUN.dir("figures") / "ephemeris.png",
    subject="the L2 trajectory, sun distance and derived irradiance across the mission with the configured epoch marked",
    sidecar={"run_id": RUN.run_id, "states": len(EPHEMERIS), "epoch": EPOCH_STATE, "distance_au_min": float(distances_m.min() / AU_IN_METRES), "distance_au_max": float(distances_m.max() / AU_IN_METRES), "irradiance_w_m2_at_epoch": float(irradiance[nearest])},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", states=len(EPHEMERIS), distance_span_au=float((distances_m.max() - distances_m.min()) / AU_IN_METRES), irradiance_at_epoch=float(irradiance[nearest]))

# %% [markdown]
# ## 4. Environment Layer
#
# ### 4.1 CIE Colour Data
#
# Turning a measured spectrum into a renderable quantity needs the CIE 1931 2-degree colour matching functions and a reference illuminant, so fetch both published tables from the CIE file service into the team data cache with a manifest before any light is authored. The ybar column of the matching functions is the photopic luminous efficiency function, which is what converts the measured solar irradiance into the photometric illuminance the renderer's lights are authored in below.

# %%
# fetch the CIE colour matching functions and the D65 illuminant into the team cache and audit them
TEL.set_phase("cie_data")
stage = report.start("CIE DATA", cmf=Path(CIE_CMF_URL).name, illuminant=Path(CIE_ILLUMINANT_URL).name, cache=TEAM_DATA_DIR / "cie")
CIE_DIR = TEAM_DATA_DIR / "cie"
CIE_MANIFEST = CIE_DIR / "manifest.json"
CMF_ENTRY = spectral.fetch(CIE_CMF_URL, CIE_DIR / Path(CIE_CMF_URL).name, CIE_MANIFEST)
ILLUMINANT_ENTRY = spectral.fetch(CIE_ILLUMINANT_URL, CIE_DIR / Path(CIE_ILLUMINANT_URL).name, CIE_MANIFEST)
CMF = spectral.load_cmf(CIE_DIR / Path(CIE_CMF_URL).name)
ILLUMINANT = spectral.load_illuminant(CIE_DIR / Path(CIE_ILLUMINANT_URL).name)
# Audit the raw tables: strictly increasing wavelengths and no duplicates, or the integration grid is invalid.
for label, frame in (("cmf", CMF), ("illuminant", ILLUMINANT)):
    duplicates = int(frame["wavelength_nm"].duplicated().sum())
    if duplicates or not frame["wavelength_nm"].is_monotonic_increasing:
        raise ValueError(f"{label} table has {duplicates} duplicate wavelengths or a non-monotonic grid")
    stage.step(table=label, rows=len(frame), low_nm=float(frame["wavelength_nm"].min()), high_nm=float(frame["wavelength_nm"].max()), duplicates=duplicates)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for column, colour in (("xbar", "#e06c75"), ("ybar", figures.ACCENT), ("zbar", "#61afef")):
    axes[0].plot(CMF["wavelength_nm"], CMF[column], color=colour, label=column)
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("tristimulus weight")
axes[0].set_title("CIE 1931 2-degree colour matching functions")
axes[0].legend(fontsize=8)
axes[1].plot(ILLUMINANT["wavelength_nm"], ILLUMINANT["power"], color="#e5c07b")
axes[1].axvspan(*ENVIRONMENT_BAND_NM, alpha=0.15, color=figures.ACCENT)
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel("relative spectral power")
axes[1].set_title(f"{Path(CIE_ILLUMINANT_URL).stem} illuminant with the render band marked")
fig.suptitle("Reference colour data fetched for spectral integration")
figures.publish(
    fig,
    RUN.dir("figures") / "cie_reference_data.png",
    subject="the CIE colour matching functions and the reference illuminant used to integrate measured spectra to photometric and colour values",
    sidecar={"run_id": RUN.run_id, "cmf": CMF_ENTRY, "illuminant": ILLUMINANT_ENTRY, "cmf_rows": len(CMF), "illuminant_rows": len(ILLUMINANT)},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", cmf_rows=len(CMF), illuminant_rows=len(ILLUMINANT), cmf_sha=CMF_ENTRY["sha256"][:16], illuminant_sha=ILLUMINANT_ENTRY["sha256"][:16])

# %% [markdown]
# ### 4.2 Sun Illuminance From The Measured Spectrum
#
# The sun's intensity is derived from the TSIS-1 spectrum over the render band rather than chosen to look right. A normalised UsdLux distant light reads its intensity as the illuminance in lux it delivers to a facing surface, so the spectrum is integrated against the photopic luminous efficiency function to lux and against all three matching functions to the light's linear colour, replacing a blackbody colour temperature with the measured spectrum itself. The angular diameter sets how soft the shadows are, which on a segmented mirror is the difference between eighteen crisp shadow lines and a smear.

# %%
# integrate the measured spectrum to the photometric illuminance and colour the light is authored with
TEL.set_phase("environment_layer")
stage = report.start("SUN", spectrum=SOLAR_SPECTRUM_CSV.name, band_nm=f"{ENVIRONMENT_BAND_NM[0]:.0f}-{ENVIRONMENT_BAND_NM[1]:.0f}", angular_deg=SUN_ANGULAR_DIAMETER_DEG)
SPECTRUM = pd.read_csv(SOLAR_SPECTRUM_CSV)
SPECTRUM.columns = ["wavelength_nm", "irradiance_w_m2_nm", "uncertainty_w_m2_nm"]
in_band = SPECTRUM[(SPECTRUM["wavelength_nm"] >= ENVIRONMENT_BAND_NM[0]) & (SPECTRUM["wavelength_nm"] <= ENVIRONMENT_BAND_NM[1])]
BAND_IRRADIANCE_W_M2 = float(np.trapezoid(in_band["irradiance_w_m2_nm"], in_band["wavelength_nm"]))
TOTAL_IRRADIANCE_W_M2 = float(np.trapezoid(SPECTRUM["irradiance_w_m2_nm"], SPECTRUM["wavelength_nm"]))
BAND_FRACTION = BAND_IRRADIANCE_W_M2 / TOTAL_IRRADIANCE_W_M2

# Photometric conversion: ybar weights the spectrum to lux, all three bars give the colour the light carries at luma one.
SUN_PHOTOMETRY = spectral.irradiance_to_illuminance(SPECTRUM, CMF, band_nm=ENVIRONMENT_BAND_NM)
SUN_ILLUMINANCE_LUX = SUN_PHOTOMETRY["illuminance_lux"]
SUN_RGB_LUMA1 = SUN_PHOTOMETRY["rgb_linear_luma1"]

# The radiometric diagnostic kept beside the photometric value: the radiance a cone of the sun's angular size implies.
half_angle_rad = np.radians(SUN_ANGULAR_DIAMETER_DEG / 2)
SUN_SOLID_ANGLE_SR = float(2 * np.pi * (1 - np.cos(half_angle_rad)))
SUN_RADIANCE_W_M2_SR = BAND_IRRADIANCE_W_M2 / SUN_SOLID_ANGLE_SR

display(pd.DataFrame([{
    "band_irradiance_w_m2": BAND_IRRADIANCE_W_M2,
    "total_irradiance_w_m2": TOTAL_IRRADIANCE_W_M2,
    "band_fraction_of_total": BAND_FRACTION,
    "illuminance_lux": SUN_ILLUMINANCE_LUX,
    "rgb_linear_luma1": ", ".join(f"{v:.4f}" for v in SUN_RGB_LUMA1),
    "chromaticity_xy": ", ".join(f"{v:.4f}" for v in SUN_PHOTOMETRY["chromaticity_xy"]),
    "angular_diameter_deg": SUN_ANGULAR_DIAMETER_DEG,
    "solid_angle_sr": SUN_SOLID_ANGLE_SR,
    "derived_radiance_w_m2_sr": SUN_RADIANCE_W_M2_SR,
}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", band_irradiance_w_m2=BAND_IRRADIANCE_W_M2, band_fraction=BAND_FRACTION, illuminance_lux=SUN_ILLUMINANCE_LUX, solid_angle_sr=SUN_SOLID_ANGLE_SR, radiance_w_m2_sr=SUN_RADIANCE_W_M2_SR)

# %% [markdown]
# ### 4.3 Authoring The Environment
#
# One layer carrying the star-map dome as a camera-visible background and a normalised distant light whose intensity is the derived illuminance in lux. The star map has no established absolute radiometric scale, so the dome's diffuse and specular contributions are zeroed: it stays in every frame as the background but illuminates nothing, which is what lets the calibration target below measure the sun alone. Every value written onto the lights also carries the quantity it came from, so a later reader can trace the number without re-deriving it.

# %%
# author the background dome and the photometric sun with their derived values and provenance attached
stage = report.start("ENVIRONMENT", starmap=STARMAP_SELECTION, dome_scale=DOME_INTENSITY_SCALE, sun_lux=f"{SUN_ILLUMINANCE_LUX:,.0f}")
starmap_path = STARMAP_DIR / f"{STARMAP_SELECTION}.exr"
if not starmap_path.exists():
    raise FileNotFoundError(f"selected star map absent: {starmap_path}")

ENVIRONMENT_LAYER = RUN.dir("usd") / "environment_epoch.usda"
env_stage = Usd.Stage.CreateNew(str(ENVIRONMENT_LAYER))
UsdGeom.SetStageUpAxis(env_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(env_stage, CONTRACT_METERS_PER_UNIT)
env_world = UsdGeom.Xform.Define(env_stage, "/World")
env_stage.SetDefaultPrim(env_world.GetPrim())
UsdGeom.Xform.Define(env_stage, "/World/Environment")

dome = UsdLux.DomeLight.Define(env_stage, "/World/Environment/StarDome")
dome.CreateTextureFileAttr().Set(Sdf.AssetPath(str(starmap_path)))
dome.CreateIntensityAttr().Set(float(DOME_INTENSITY_SCALE))
dome.CreateDiffuseAttr().Set(0.0)
dome.CreateSpecularAttr().Set(0.0)
dome.GetPrim().CreateAttribute("environment:starmapSource", Sdf.ValueTypeNames.String).Set(str(starmap_path))
dome.GetPrim().CreateAttribute("environment:domeRole", Sdf.ValueTypeNames.String).Set("background_only")
dome.GetPrim().CreateAttribute("environment:domeRationale", Sdf.ValueTypeNames.String).Set("the star map has no established absolute radiometric scale, so it stays camera-visible but contributes no illumination")

sun = UsdLux.DistantLight.Define(env_stage, "/World/Environment/Sun")
sun.CreateAngleAttr().Set(float(SUN_ANGULAR_DIAMETER_DEG))
sun.CreateIntensityAttr().Set(float(SUN_ILLUMINANCE_LUX))
sun.CreateNormalizeAttr().Set(True)
sun.CreateColorAttr().Set(Gf.Vec3f(*[float(v) for v in SUN_RGB_LUMA1]))
sun.CreateEnableColorTemperatureAttr().Set(False)
sun_prim = sun.GetPrim()
sun_prim.CreateAttribute("sun:bandIrradianceWattsPerSquareMetre", Sdf.ValueTypeNames.Float).Set(float(BAND_IRRADIANCE_W_M2))
sun_prim.CreateAttribute("sun:illuminanceLux", Sdf.ValueTypeNames.Float).Set(float(SUN_ILLUMINANCE_LUX))
sun_prim.CreateAttribute("sun:solidAngleSteradians", Sdf.ValueTypeNames.Float).Set(float(SUN_SOLID_ANGLE_SR))
sun_prim.CreateAttribute("sun:epochUtc", Sdf.ValueTypeNames.String).Set(EPOCH_STATE["nearest_state_utc"])
sun_prim.CreateAttribute("sun:derivedFrom", Sdf.ValueTypeNames.String).Set(f"TSIS-1 spectrum integrated against the CIE 1931 ybar over {ENVIRONMENT_BAND_NM[0]:.0f}-{ENVIRONMENT_BAND_NM[1]:.0f} nm at {spectral.LUMINOUS_EFFICACY_LM_PER_W} lm/W")
sun_prim.CreateAttribute("sun:colourDerivation", Sdf.ValueTypeNames.String).Set("spectrum integrated against the CIE 1931 matching functions to luma-normalised linear Rec.709")
env_stage.GetRootLayer().Save()
RUN.register(ENVIRONMENT_LAYER, role="usd")

ENVIRONMENT_TABLE = pd.DataFrame([
    {"light": "StarDome", "type": "DomeLight", "intensity": DOME_INTENSITY_SCALE, "role": "background only, no illumination", "source": starmap_path.name},
    {"light": "Sun", "type": "DistantLight", "intensity": SUN_ILLUMINANCE_LUX, "role": "sole illuminant, normalised lux", "source": f"angle {SUN_ANGULAR_DIAMETER_DEG} deg, TSIS-1 spectrum colour"},
])
display(ENVIRONMENT_TABLE)
stage.done("AUTHORED", lights=2, layer=ENVIRONMENT_LAYER.name, sun_illuminance_lux=SUN_ILLUMINANCE_LUX, dome_texture=starmap_path.name, kib=ENVIRONMENT_LAYER.stat().st_size / 1024)

# %% [markdown]
# ### 4.4 Lighting Evidence
#
# The lighting claim itself is tested by the calibration gate below and rendered by `validation_renders_v1`. What can be shown host-side is the basis: how much of the sun's power the render band carries, the radiance the angular size implies, and how the angular diameter maps to shadow softness.

# %%
# plot the radiometric basis of the authored lighting
stage = report.start("ENVIRONMENT FIGURE", band_nm=f"{ENVIRONMENT_BAND_NM[0]:.0f}-{ENVIRONMENT_BAND_NM[1]:.0f}")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

bins = np.linspace(SPECTRUM["wavelength_nm"].min(), 2500, 1200)
binned = SPECTRUM.groupby(np.digitize(SPECTRUM["wavelength_nm"], bins))["irradiance_w_m2_nm"].mean()
centres = bins[np.clip(binned.index.values - 1, 0, len(bins) - 1)]
axes[0].plot(centres, binned.values, linewidth=0.8)
axes[0].axvspan(*ENVIRONMENT_BAND_NM, alpha=0.18, color=figures.ACCENT, label=f"render band, {BAND_FRACTION:.1%} of total")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("irradiance (W/m^2/nm)")
axes[0].set_title("Spectrum behind the sun intensity")
axes[0].legend(fontsize=8)

angles = np.linspace(0.05, 2.0, 200)
solid = 2 * np.pi * (1 - np.cos(np.radians(angles / 2)))
axes[1].plot(angles, BAND_IRRADIANCE_W_M2 / solid, linewidth=1.2)
axes[1].axvline(SUN_ANGULAR_DIAMETER_DEG, linestyle="--", color=figures.ACCENT, label=f"sun {SUN_ANGULAR_DIAMETER_DEG} deg")
axes[1].set_yscale("log")
axes[1].set_xlabel("angular diameter (deg)")
axes[1].set_ylabel("radiance (W/m^2/sr, log)")
axes[1].set_title("Radiance depends on the angular size")
axes[1].legend(fontsize=8)

penumbra = np.tan(np.radians(angles / 2)) * 2 * np.array([1.0, 5.0, 20.0])[:, None]
for distance, curve in zip((1.0, 5.0, 20.0), penumbra, strict=True):
    axes[2].plot(angles, curve, label=f"{distance:.0f} m from the occluder")
axes[2].axvline(SUN_ANGULAR_DIAMETER_DEG, linestyle="--", color=figures.ACCENT)
axes[2].set_xlabel("angular diameter (deg)")
axes[2].set_ylabel("penumbra width (m)")
axes[2].set_title("Shadow softness the angle implies")
axes[2].legend(fontsize=7)

fig.suptitle(f"Basis of the environment layer, sun illuminance {SUN_ILLUMINANCE_LUX:,.0f} lux")
figures.publish(
    fig,
    RUN.dir("figures") / "environment_radiometry.png",
    subject="the measured spectrum behind the sun illuminance, the radiance the angular size implies, and the shadow softness that follows",
    sidecar={"run_id": RUN.run_id, "band_irradiance_w_m2": BAND_IRRADIANCE_W_M2, "band_fraction": BAND_FRACTION, "illuminance_lux": SUN_ILLUMINANCE_LUX, "rgb_linear_luma1": list(SUN_RGB_LUMA1), "solid_angle_sr": SUN_SOLID_ANGLE_SR, "radiance_w_m2_sr": SUN_RADIANCE_W_M2_SR, "angular_diameter_deg": SUN_ANGULAR_DIAMETER_DEG},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", band_fraction=BAND_FRACTION, illuminance_lux=SUN_ILLUMINANCE_LUX, penumbra_at_5m=float(np.tan(np.radians(SUN_ANGULAR_DIAMETER_DEG / 2)) * 2 * 5))

# %% [markdown]
# ## 5. Lambertian Calibration Gate
#
# ### 5.1 The Calibration Target
#
# The authored illuminance is a claim about what the renderer will do with it, so a gate measures it before anything builds on the light. A one-metre Lambertian plate of known reflectance faces the sun in an otherwise empty copy of the environment; under an illuminance E its luminance is exactly reflectance times E over pi, and the dome contributes nothing by construction. The plate is self-authored, so this gate depends on no other pipeline stage.

# %%
# author the calibration layer: the environment plus a Lambertian plate of known reflectance facing the sun
TEL.set_phase("lambertian_calibration_gate")
stage = report.start("CALIBRATION TARGET", reflectance=CAL_TARGET_REFLECTANCE, size_m=CAL_TARGET_SIZE_M, camera_m=CAL_CAMERA_DISTANCE_M)
EXPECTED_LUMINANCE_NITS = float(CAL_TARGET_REFLECTANCE * SUN_ILLUMINANCE_LUX / np.pi)
CALIBRATION_LAYER = RUN.dir("usd") / "calibration_target.usda"
cal_usd = Usd.Stage.CreateNew(str(CALIBRATION_LAYER))
UsdGeom.SetStageUpAxis(cal_usd, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(cal_usd, CONTRACT_METERS_PER_UNIT)
cal_world = UsdGeom.Xform.Define(cal_usd, "/World")
cal_usd.SetDefaultPrim(cal_world.GetPrim())
cal_usd.GetRootLayer().subLayerPaths = [str(ENVIRONMENT_LAYER)]

# The plate: a single quad at the origin, normal along +Z into the default distant-light direction.
half_size = CAL_TARGET_SIZE_M / 2
plate = UsdGeom.Mesh.Define(cal_usd, "/World/CalibrationTarget")
plate.CreatePointsAttr([(-half_size, -half_size, 0.0), (half_size, -half_size, 0.0), (half_size, half_size, 0.0), (-half_size, half_size, 0.0)])
plate.CreateFaceVertexCountsAttr([4])
plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
plate.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
plate.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
plate.CreateExtentAttr([(-half_size, -half_size, 0.0), (half_size, half_size, 0.0)])

# A pure Lambertian response: flat grey diffuse at the configured reflectance, no specular lobe at all.
lambert = UsdShade.Material.Define(cal_usd, "/World/Looks/CalibrationLambert")
lambert_shader = UsdShade.Shader.Define(cal_usd, "/World/Looks/CalibrationLambert/Preview")
lambert_shader.CreateIdAttr("UsdPreviewSurface")
lambert_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*([float(CAL_TARGET_REFLECTANCE)] * 3)))
lambert_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
lambert_shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
lambert_shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
lambert_shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
lambert.CreateSurfaceOutput().ConnectToSource(lambert_shader.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(lambert)
plate.GetPrim().CreateAttribute("calibration:reflectance", Sdf.ValueTypeNames.Float).Set(float(CAL_TARGET_REFLECTANCE))
plate.GetPrim().CreateAttribute("calibration:expectedLuminanceNits", Sdf.ValueTypeNames.Float).Set(EXPECTED_LUMINANCE_NITS)
cal_usd.GetRootLayer().Save()
RUN.register(CALIBRATION_LAYER, role="usd")
print(f"calibration layer {CALIBRATION_LAYER.name}: plate {CAL_TARGET_SIZE_M} m at reflectance {CAL_TARGET_REFLECTANCE}, expected luminance {EXPECTED_LUMINANCE_NITS:,.1f} nit under {SUN_ILLUMINANCE_LUX:,.0f} lux")
stage.done("AUTHORED", layer=CALIBRATION_LAYER.name, expected_nits=EXPECTED_LUMINANCE_NITS, kib=CALIBRATION_LAYER.stat().st_size / 1024)

# %% [markdown]
# ### 5.2 Rendering & Scoring The Plate
#
# Render the plate through the same capture path every pipeline render uses, in fixed exposure mode with the Clamp tonemap operator and the ladder probe off, so the exposure factor is exactly the declared settings and nothing auto-tunes it. The light-response probe, whose verdict is pinned in the team data tree and referenced by the exposure-constant knob, established that the HdrColor buffer is post-exposure under every tonemap operator and measured the camera response constant the gate divides out. Read the HDR buffer back, select the plate's pixels by depth, divide the buffer by the exposure factor to recover scene-referred luminance, and gate that against the analytic expectation inside the configured tolerance, so a renderer update that shifts the response fails the gate instead of silently rescaling the scene. A missing budget blocks the gate with its measured deficit; it never shrinks the render to fit.

# %%
# render the calibration plate under fixed exposure, undo the measured camera response, and gate the recovered luminance against the photometric expectation
stage = report.start("CALIBRATION GATE", expected_nits=f"{EXPECTED_LUMINANCE_NITS:,.1f}", tolerance=CAL_TOLERANCE, px=f"{CAL_RENDER_WIDTH}x{CAL_RENDER_HEIGHT}", spp=CAL_RENDER_SPP, tonemap_op=int(CAL_TONEMAP_OP), exposure_constant=float(CAL_EXPOSURE_CONSTANT))
CAL_DIR = RUN.dir("renders") / "calibration"
LIGHT_RESPONSE_VERDICT = TEAM_DATA_DIR / "calibration" / "light_response_verdict.json"
# buffer = luminance * time * iso * responsivity / (fnumber^2 * constant), measured by the light-response probe
CAL_EXPOSURE_FACTOR = float(CAL_EXPOSURE_TIME_S) * float(EXPOSURE_FILM_ISO) * float(EXPOSURE_RESPONSIVITY) / (float(EXPOSURE_F_NUMBER) ** 2 * float(CAL_EXPOSURE_CONSTANT))
print(f"exposure factor {CAL_EXPOSURE_FACTOR:.6e} from time {float(CAL_EXPOSURE_TIME_S)} s, iso {float(EXPOSURE_FILM_ISO)}, responsivity {float(EXPOSURE_RESPONSIVITY)}, f/{float(EXPOSURE_F_NUMBER)}, constant {float(CAL_EXPOSURE_CONSTANT)}")
CAL_BLOCKER = ""
try:
    allocation.require(GRANTED, CAL_REQUIRED_MIB, what="the Lambertian calibration render")
except allocation.AllocationError as exc:
    CAL_BLOCKER = str(exc)
CAL_VERDICT, CAL_MEASURED_NITS, CAL_RATIO, CAL_SPREAD_NITS, CAL_TARGET_PIXELS, CAL_BUFFER_MEAN = "BLOCKED", None, None, None, 0, None
if not CAL_BLOCKER:
    cal_views = [{"name": "calibration_target", "position": [0.0, 0.0, float(CAL_CAMERA_DISTANCE_M)], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]}]
    # Clamp overrides the pipeline's Linear operator for this one capture; the probe is off because Clamp skips the exposure the probe varies.
    cal_knobs = {**K.values(), "EXPOSURE_TONEMAP_OP": int(CAL_TONEMAP_OP)}
    cal_result = renderstage.capture(
        name="calibration",
        render_category="mission_physics",
        stage_path=CALIBRATION_LAYER,
        views=cal_views,
        out_dir=CAL_DIR,
        log_path=RUN.dir("logs") / "calibration_capture.log",
        width=CAL_RENDER_WIDTH,
        height=CAL_RENDER_HEIGHT,
        total_spp=CAL_RENDER_SPP,
        knobs=cal_knobs,
        exposure_mode="fixed",
        exposure_time_s=float(CAL_EXPOSURE_TIME_S),
        annotators="rgb,distance_to_camera,HdrColor",
        require_semantic_classes=0,
        max_unlabelled_fraction=1.0,
        timeout_s=CAL_TIMEOUT_S,
        cache=CACHE,
        extra_flags=["--no-exposure-probe"],
    )
    if not cal_result.ok:
        raise RuntimeError(f"calibration capture failed: {cal_result.reason}")
    hdr = np.load(CAL_DIR / "calibration_target__HdrColor.npy").astype(np.float64)
    plate_depth = np.load(CAL_DIR / "calibration_target__distance_to_camera.npy")
    on_plate = np.isfinite(plate_depth) & (plate_depth < CAL_CAMERA_DISTANCE_M * EXPOSURE_DEPTH_BACKGROUND_FACTOR)
    CAL_TARGET_PIXELS = int(on_plate.sum())
    if CAL_TARGET_PIXELS == 0:
        raise RuntimeError(f"no plate pixels below {CAL_CAMERA_DISTANCE_M * EXPOSURE_DEPTH_BACKGROUND_FACTOR:.1f} m in the depth buffer; the calibration camera missed the plate")
    cal_buffer = hdr[..., :3] @ spectral.REC709_LUMA_WEIGHTS
    CAL_BUFFER_MEAN = float(cal_buffer[on_plate].mean())
    # divide the post-exposure buffer by the exposure factor to recover scene-referred luminance in nits
    cal_luminance = cal_buffer / CAL_EXPOSURE_FACTOR
    CAL_MEASURED_NITS = float(cal_luminance[on_plate].mean())
    CAL_SPREAD_NITS = float(cal_luminance[on_plate].std())
    CAL_RATIO = CAL_MEASURED_NITS / EXPECTED_LUMINANCE_NITS
    CAL_VERDICT = "PASS" if abs(CAL_RATIO - 1.0) <= CAL_TOLERANCE else "FAIL"
    print(f"calibration buffer mean {CAL_BUFFER_MEAN:.4f} recovers {CAL_MEASURED_NITS:,.1f} nit against expected {EXPECTED_LUMINANCE_NITS:,.1f} nit, ratio {CAL_RATIO:.4f}, spread {CAL_SPREAD_NITS:,.2f} nit over {CAL_TARGET_PIXELS} plate pixels, verdict {CAL_VERDICT}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].imshow(plt.imread(CAL_DIR / "calibration_target__rgb.png"))
    axes[0].set_title("Rendered plate (clamped LDR)")
    axes[0].axis("off")
    shown = axes[1].imshow(cal_luminance, cmap="magma")
    fig.colorbar(shown, ax=axes[1], label="luminance (nit)")
    axes[1].set_title(f"Recovered luminance, plate mean {CAL_MEASURED_NITS:,.0f} nit")
    axes[1].axis("off")
    fig.suptitle(f"Lambertian calibration: measured/expected = {CAL_RATIO:.4f}, tolerance {CAL_TOLERANCE:.0%}, {CAL_VERDICT}")
    figures.publish(
        fig,
        RUN.dir("figures") / "lighting_calibration.png",
        subject="the rendered Lambertian plate and the scene-referred luminance recovered through the measured camera response against the analytic expectation from the authored illuminance",
        sidecar={"run_id": RUN.run_id, "expected_nits": EXPECTED_LUMINANCE_NITS, "measured_nits": CAL_MEASURED_NITS, "buffer_mean": CAL_BUFFER_MEAN, "exposure_factor": CAL_EXPOSURE_FACTOR, "exposure_constant": float(CAL_EXPOSURE_CONSTANT), "ratio": CAL_RATIO, "spread_nits": CAL_SPREAD_NITS, "target_pixels": CAL_TARGET_PIXELS, "tolerance": CAL_TOLERANCE, "verdict": CAL_VERDICT},
        dpi=FIGURE_DPI,
    )
else:
    print(f"calibration BLOCKED: {CAL_BLOCKER}")
CAL_REPORT_PATH = RUN.write_json(RUN.dir("reports") / "lighting_calibration_v1.json", {
    "verdict": CAL_VERDICT,
    "expected_luminance_nits": EXPECTED_LUMINANCE_NITS,
    "measured_luminance_nits": CAL_MEASURED_NITS,
    "buffer_mean": CAL_BUFFER_MEAN,
    "exposure_factor": CAL_EXPOSURE_FACTOR,
    "exposure_constant": float(CAL_EXPOSURE_CONSTANT),
    "exposure_time_s": float(CAL_EXPOSURE_TIME_S),
    "film_iso": float(EXPOSURE_FILM_ISO),
    "f_number": float(EXPOSURE_F_NUMBER),
    "responsivity": float(EXPOSURE_RESPONSIVITY),
    "ratio": CAL_RATIO,
    "spread_nits": CAL_SPREAD_NITS,
    "target_pixels": CAL_TARGET_PIXELS,
    "tolerance": CAL_TOLERANCE,
    "reflectance": CAL_TARGET_REFLECTANCE,
    "sun_illuminance_lux": SUN_ILLUMINANCE_LUX,
    "tonemap_op": int(CAL_TONEMAP_OP),
    "exposure_mode": "fixed",
    "probe_evidence": str(LIGHT_RESPONSE_VERDICT),
    "layer": str(CALIBRATION_LAYER),
    "blocker": CAL_BLOCKER or "none",
}, role="report")
stage.done({"PASS": "VALIDATED", "FAIL": "FAILED", "BLOCKED": "BLOCKED"}[CAL_VERDICT], verdict=CAL_VERDICT, measured_nits=CAL_MEASURED_NITS, expected_nits=EXPECTED_LUMINANCE_NITS, ratio=CAL_RATIO, report=CAL_REPORT_PATH.name, blocker=CAL_BLOCKER or "none")

# %% [markdown]
# ## 6. Lighting Presets
#
# ### 6.1 Named Presets As A Variant Set
#
# A preset is a named lighting condition a release can be re-rendered under, so it belongs in the scene as a variant set rather than in a script that produced one image once. The sun's photometric illuminance, angular diameter and spectrum-derived colour stay as sections 4 and 5 derived and gated them; a preset chooses only where the sun is. The photometric sun is read back from the authored environment layer rather than from the variables above, so the variants carry what the layer holds. Preset renders, the calibrated exposure written onto each variant, and the sidecar reproduction check belong to `validation_renders_v1`, which reads the calibration verdict this run publishes.

# %%
# author the lighting presets as a variant set over the environment layer, carrying the photometric sun
TEL.set_phase("lighting_presets")
stage = report.start("PRESETS", path=LIGHTING_PRESETS.name, calibration_verdict=CAL_VERDICT)
PRESETS = yaml.safe_load(LIGHTING_PRESETS.read_text(encoding="utf-8"))["presets"]
environment_readback = Usd.Stage.Open(str(ENVIRONMENT_LAYER))
sun_source = UsdLux.DistantLight(environment_readback.GetPrimAtPath("/World/Environment/Sun"))
SUN_INTENSITY = float(sun_source.GetIntensityAttr().Get())
SUN_ANGLE_DEG = float(sun_source.GetAngleAttr().Get())
SUN_COLOR = Gf.Vec3f(sun_source.GetColorAttr().Get())
if not bool(sun_source.GetNormalizeAttr().Get()):
    raise RuntimeError(f"the authored sun at {ENVIRONMENT_LAYER} is not normalized, so its intensity is not the photometric illuminance this stage derived")

PRESET_LAYER = RUN.dir("usd") / "lighting_presets_v1.usda"
preset_stage = Usd.Stage.CreateNew(str(PRESET_LAYER)) if not PRESET_LAYER.exists() else Usd.Stage.Open(str(PRESET_LAYER))
preset_stage.GetRootLayer().Clear()
UsdGeom.SetStageUpAxis(preset_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(preset_stage, CONTRACT_METERS_PER_UNIT)
preset_world = UsdGeom.Xform.Define(preset_stage, "/World")
preset_stage.SetDefaultPrim(preset_world.GetPrim())
environment_prim = UsdGeom.Xform.Define(preset_stage, "/World/Environment").GetPrim()
variants = environment_prim.GetVariantSets().AddVariantSet("lighting")
for name, spec in PRESETS.items():
    stage.step(preset=name, azimuth_deg=spec["sun_azimuth_deg"], elevation_deg=spec["sun_elevation_deg"], dome_scale=spec["dome_intensity_scale"])
    azimuth, elevation = np.radians(spec["sun_azimuth_deg"]), np.radians(spec["sun_elevation_deg"])
    direction = Gf.Vec3d(float(np.cos(elevation) * np.cos(azimuth)), float(np.cos(elevation) * np.sin(azimuth)), float(np.sin(elevation)))
    variants.AddVariant(name)
    variants.SetVariantSelection(name)
    with variants.GetVariantEditContext():
        preset_sun = UsdLux.DistantLight.Define(preset_stage, "/World/Environment/Sun")
        preset_sun.CreateIntensityAttr().Set(SUN_INTENSITY)
        preset_sun.CreateAngleAttr().Set(SUN_ANGLE_DEG)
        preset_sun.CreateColorAttr().Set(SUN_COLOR)
        preset_sun.CreateNormalizeAttr().Set(True)
        preset_sun.CreateEnableColorTemperatureAttr().Set(False)
        sun_xform = UsdGeom.Xformable(preset_sun.GetPrim())
        sun_xform.ClearXformOpOrder()
        sun_xform.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), direction).GetQuat()))
        preset_dome = UsdLux.DomeLight.Define(preset_stage, "/World/Environment/StarDome")
        preset_dome.CreateIntensityAttr().Set(float(spec["dome_intensity_scale"]))
        environment_prim.CreateAttribute("lighting:presetName", Sdf.ValueTypeNames.String).Set(name)
        environment_prim.CreateAttribute("lighting:sunDirection", Sdf.ValueTypeNames.Double3).Set(direction)
variants.SetVariantSelection(next(iter(PRESETS)))
preset_stage.GetRootLayer().Save()
RUN.register(PRESET_LAYER, role="usd")
PRESET_TABLE = pd.DataFrame([{"preset": name, "azimuth_deg": spec["sun_azimuth_deg"], "elevation_deg": spec["sun_elevation_deg"], "dome_scale": spec["dome_intensity_scale"], "note": spec.get("note", "")} for name, spec in PRESETS.items()])
display(PRESET_TABLE)
readback = Usd.Stage.Open(str(PRESET_LAYER))
AUTHORED_VARIANTS = readback.GetPrimAtPath("/World/Environment").GetVariantSet("lighting").GetVariantNames()
stage.done("AUTHORED", presets=len(PRESET_TABLE), variants_readback=len(AUTHORED_VARIANTS), sun_intensity=SUN_INTENSITY, layer=PRESET_LAYER.name)

# %% [markdown]
# ### 6.2 Preset Sun Geometry
#
# The renders that show what each preset looks like belong to `validation_renders_v1`, so the host-side evidence here is the geometry itself: each preset's sun direction as authored on its variant, in the observatory frame the presets file defines.

# %%
# plot the authored sun direction of every preset in the observatory frame
stage = report.start("PRESET FIGURE", presets=len(PRESET_TABLE))
fig = plt.figure(figsize=(7.5, 6.2))
ax3d = fig.add_subplot(projection="3d")
for name, spec in PRESETS.items():
    azimuth, elevation = np.radians(float(spec["sun_azimuth_deg"])), np.radians(float(spec["sun_elevation_deg"]))
    direction = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    ax3d.quiver(0, 0, 0, *direction, length=1.0, normalize=True, linewidth=2)
    ax3d.text(*(direction * 1.15), name, fontsize=8)
ax3d.scatter([0], [0], [0], s=60, color="#e5c07b", label="target")
ax3d.set_xlim(-1.2, 1.2)
ax3d.set_ylim(-1.2, 1.2)
ax3d.set_zlim(-1.2, 1.2)
ax3d.set_xlabel("x")
ax3d.set_ylabel("y")
ax3d.set_zlabel("z")
ax3d.set_title(f"Authored sun direction per lighting preset, {len(PRESET_TABLE)} variants")
ax3d.legend(fontsize=8)
figures.publish(
    fig,
    RUN.dir("figures") / "preset_sun_geometry.png",
    subject="the unit sun direction each lighting preset authors on its variant, in the observatory frame",
    sidecar={"run_id": RUN.run_id, "presets": PRESET_TABLE.to_dict(orient="records"), "variants_readback": list(AUTHORED_VARIANTS)},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", presets=len(PRESET_TABLE), variants=len(AUTHORED_VARIANTS))

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance Criteria
#
# The protocol names four measurable outcomes for this stage, each scored from a measurement above. The calibration criterion is blocked rather than failed when no device was reachable, because a gate that could not run has not failed at anything.

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=4)
ACCEPT.record(
    "ENV-01",
    "The sun vector at the configured epoch derives from the loaded Horizons states and is written with its epoch",
    passed=EPHEMERIS_PATH.exists() and len(EPHEMERIS) > 0,
    measured=f"states={len(EPHEMERIS)} epoch_offset_hours={EPOCH_STATE['offset_hours']:.2f} sun_distance_au={EPOCH_STATE['sun_distance_au']:.6f}",
    evidence=str(EPHEMERIS_PATH),
)
ACCEPT.record(
    "ENV-02",
    "The environment layer carries a background-only star-map dome and a normalised sun at the illuminance integrated from the measured spectrum",
    passed=ENVIRONMENT_LAYER.exists() and SUN_ILLUMINANCE_LUX > 0,
    measured=f"illuminance={SUN_ILLUMINANCE_LUX:,.0f} lux angle={SUN_ANGULAR_DIAMETER_DEG} deg band_fraction={BAND_FRACTION:.3f} dome=background_only",
    evidence=str(ENVIRONMENT_LAYER),
)
ACCEPT.record(
    "ENV-03",
    "A rendered Lambertian plate measures the authored illuminance within tolerance in the linear HDR buffer",
    passed=(CAL_VERDICT == "PASS" if CAL_VERDICT != "BLOCKED" else None),
    measured=(f"measured={CAL_MEASURED_NITS:,.1f} nit expected={EXPECTED_LUMINANCE_NITS:,.1f} nit ratio={CAL_RATIO:.4f} tolerance={CAL_TOLERANCE:.0%} pixels={CAL_TARGET_PIXELS}" if CAL_VERDICT != "BLOCKED" else f"unmeasured: {CAL_BLOCKER}"),
    evidence=str(CAL_REPORT_PATH),
)
ACCEPT.record(
    "ENV-04",
    "The named lighting presets author as a variant set with per-preset sun geometry carrying the photometric sun",
    passed=len(AUTHORED_VARIANTS) == len(PRESETS) and len(PRESETS) > 0,
    measured=f"presets={len(PRESETS)} variants_readback={len(AUTHORED_VARIANTS)} sun_intensity_lux={SUN_INTENSITY:,.0f} normalized=True",
    evidence=str(PRESET_LAYER),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 7.2 Acceptance Figure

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
# ### 7.3 Interface Publish & Verify
#
# The stage's products install under this run's `interface/` subtree, which is the path downstream stages consume through the run lookup, and into the attempt interface tree, with every deployed byte verified against the run copy. The historical artifact names are kept exactly as the frozen weeks published them.

# %%
# publish the interface artifacts to the run and attempt interface trees and verify every deployed byte
stage = report.start("PUBLISH", run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR, artifacts=4)
INTERFACE_DIR.mkdir(parents=True, exist_ok=True)
published_rows = []
for source in (EPHEMERIS_PATH, ENVIRONMENT_LAYER, PRESET_LAYER, CAL_REPORT_PATH):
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
stage.done("MEASURED", published=len(PUBLISHED), run_interface=RUN.dir("interface"), attempt_interface=INTERFACE_DIR)

# %% [markdown]
# ### 7.4 Run Manifest & Compute

# %%
# write the artifact manifest
stage = report.start("MANIFEST OUT", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
display(MANIFEST_ROWS)
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), total_kib=MANIFEST_ROWS["bytes"].sum() / 1024, manifest=MANIFEST_OUT.name)

# %% [markdown]
# #### Compute Across The Run

# %%
# stop sampling and plot what the run consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="nothing to show: the notebook completed inside one sampling interval", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(
        fig,
        RUN.dir("figures") / "compute_usage.png",
        subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase",
        sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "interval_s": TELEMETRY_INTERVAL_S, "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mib": TEL.peak_gpu_mib(), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()), peak_gpu_mib=TEL.peak_gpu_mib())

# %% [markdown]
# #### Per-Stage Timing, VRAM & NVTX Ranges
#
# The plot shows the shape of the run; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM. The NVTX table combines the named range statistics the calibration container step measured on its own clock, so stage load, render, readback and encode carry counts and spread whether or not a profiler was attached.

# %%
# aggregate telemetry by phase and collect the NVTX range statistics from every container report under this run
stage = report.start("PERF TABLES", run_root=RUN.root)
PHASE_ROWS, NVTX_ROWS = 0, 0
if not COMPUTE.empty:
    PHASE_TABLE = perf.phase_table(COMPUTE)
    PHASE_ROWS = len(PHASE_TABLE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
NVTX_REPORTS = perf.find_nvtx_reports(RUN.root)
if NVTX_REPORTS:
    NVTX_TABLE = perf.nvtx_table(NVTX_REPORTS, run_root=RUN.root)
    NVTX_ROWS = len(NVTX_TABLE)
    RUN.write_text(RUN.dir("reports") / "nvtx_ranges.csv", NVTX_TABLE.to_csv(index=False), role="table")
    display(perf.nvtx_rollup(NVTX_TABLE))
stage.done("MEASURED" if PHASE_ROWS or NVTX_ROWS else "SKIPPED", phases=PHASE_ROWS, nvtx_rows=NVTX_ROWS, nvtx_reports=len(NVTX_REPORTS), reason="none" if PHASE_ROWS or NVTX_ROWS else "no telemetry samples and no container render report exist under this run")

# %% [markdown]
# ### 7.5 Run Summary

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "target": TARGET,
    "attempt": ATTEMPT["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "ephemeris_states": len(EPHEMERIS),
    "epoch_offset_hours": EPOCH_STATE["offset_hours"],
    "sun_distance_au": EPOCH_STATE["sun_distance_au"],
    "sun_illuminance_lux": SUN_ILLUMINANCE_LUX,
    "sun_radiance_w_m2_sr": SUN_RADIANCE_W_M2_SR,
    "band_fraction": BAND_FRACTION,
    "lighting_calibration": CAL_VERDICT,
    "calibration_ratio": CAL_RATIO,
    "calibration_blocker": CAL_BLOCKER or "none",
    "presets_authored": len(PRESETS),
    "variants_readback": len(AUTHORED_VARIANTS),
    "interface_published": len(PUBLISHED),
    "mlflow": TRACKER.state(),
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 7.6 Feeds Into
#
# `geometry_rebuild_v1` consumes `interface/sun_vector_at_epoch.json` from this run. `validation_renders_v1` consumes the environment layer, the calibration verdict and the preset variant layer to render every named preset under a calibrated exposure and to reproduce one render from its sidecar alone. Downstream stages read these products through the run lookup on this experiment id, never through a shared path.
