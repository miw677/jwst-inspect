# %% [markdown]
# # Thermal Optics V1
#
# Materials radiometry study, experiment `thermal_optics_v1`, protocol `research/studies/materials_radiometry/protocols/thermal_optics_v1.md`.
#
# This experiment couples the thermal picture to the optical one along the physics guide's sections 7 and 12: a steady-state radiative network across the five-layer sunshield with an energy-closure gate and documented temperature bands, a first-order thermal-distortion pointing coupling gated on linearity, instrument point-spread functions from the pinned STPSF library gated on flux normalization, diffraction scale, and jitter quadrature, and a GalSim Roman stamp whose seeded detector noise must match its Poisson and read-noise prediction. Every thermal coefficient is a knob labeled an engineering estimate; the gates test physics the estimates cannot fake. No section needs a GPU.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Shield Thermal Network](#3-shield-thermal-network)
# - [4. Pointing Coupling](#4-pointing-coupling)
# - [5. Point-Spread Functions](#5-point-spread-functions)
# - [6. Detector Noise](#6-detector-noise)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

import dtlib
from dtlib import acceptance, allocation, config, figures, mlflow_run, perf, report, run, telemetry, thermal

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "thermal_optics_v1"
STUDY = "materials_radiometry"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation, Attempt Binding & Seed
#
# This is a CPU stage; the allocation is reported for the record and nothing asserts a device budget.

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
STPSF_DATA_DIR = K("STPSF_DATA_DIR", "/data/shared/raw/stpsf_data/stpsf-data", config.as_path)
CALIBRATION_JSON = K("CALIBRATION_JSON_JWST", "data/calibration/mission_frames_jwst.json", PKG_PATH)

TO_SOLAR_FLUX_W_M2 = K("TO_SOLAR_FLUX_W_M2", 1361.0, float, units="W/m2", note="IAU 2015 B3")
TO_SHIELD_ABSORPTIVITY = K("TO_SHIELD_ABSORPTIVITY", 0.35, float, units="fraction", note="engineering estimate, labeled")
TO_LAYER_EMISSIVITY = K("TO_LAYER_EMISSIVITY", 0.45, float, units="fraction", note="engineering estimate for the exposed end faces, labeled")
TO_INNER_EMISSIVITY = K("TO_INNER_EMISSIVITY", 0.02, float, units="fraction", note="aluminised inner faces, an engineering estimate, labeled")
TO_VENT_FRACTION = K("TO_VENT_FRACTION", 0.35, float, units="fraction", note="V-groove edge venting to space, an engineering estimate, labeled")
TO_COLD_SINK_K = K("TO_COLD_SINK_K", 3.0, float, units="K")
TO_LAYERS = K("TO_LAYERS", 5, int, note="five-layer sunshield stack")
TO_CLOSURE_TOL_FRACTION = K("TO_CLOSURE_TOL_FRACTION", 1e-6, float, units="fraction")
TO_HOT_BAND_K = tuple(float(v) for v in K("TO_HOT_BAND_K", "300,400", config.as_str_list))
TO_COLD_BAND_K = tuple(float(v) for v in K("TO_COLD_BAND_K", "20,80", config.as_str_list))
TO_CTE_PER_K = K("TO_CTE_PER_K", 2e-8, float, units="1/K", note="assumed coupling scale, labeled")
TO_LEVER_M = K("TO_LEVER_M", 2.0, float, units="m")
TO_DT_STEPS_K = np.array([float(v) for v in K("TO_DT_STEPS_K", "0.5,1.0,2.0,4.0", config.as_str_list)])
TO_LINEARITY_TOL_FRACTION = K("TO_LINEARITY_TOL_FRACTION", 1e-6, float, units="fraction")

TO_PSF_FILTER = K("TO_PSF_FILTER", "F200W")
TO_PSF_FOV_ARCSEC = K("TO_PSF_FOV_ARCSEC", 4.0, float, units="arcsec")
TO_PSF_OVERSAMPLE = K("TO_PSF_OVERSAMPLE", 4, int)
TO_PRIMARY_DIAMETER_M = K("TO_PRIMARY_DIAMETER_M", 6.5, float, units="m")
TO_FWHM_BAND_FRACTION = K("TO_FWHM_BAND_FRACTION", 0.25, float, units="fraction")
TO_FLUX_TOL = K("TO_FLUX_TOL", 0.02, float, units="fraction")
TO_JITTER_SIGMA_MAS = K("TO_JITTER_SIGMA_MAS", 30.0, float, units="mas")
TO_JITTER_TOL_FRACTION = K("TO_JITTER_TOL_FRACTION", 0.15, float, units="fraction")

TO_ROMAN_SCA = K("TO_ROMAN_SCA", 8, int)
TO_ROMAN_BANDPASS = K("TO_ROMAN_BANDPASS", "H158")
TO_STAMP_PIXELS = K("TO_STAMP_PIXELS", 64, int, units="px")
TO_SKY_LEVEL_E = K("TO_SKY_LEVEL_E", 400.0, float, units="electron")
TO_READ_NOISE_E = K("TO_READ_NOISE_E", 8.5, float, units="electron")
TO_NOISE_STAMPS = K("TO_NOISE_STAMPS", 200, int, test=K("TO_NOISE_STAMPS_TEST", 40, int))
TO_NOISE_TOL_FRACTION = K("TO_NOISE_TOL_FRACTION", 0.05, float, units="fraction")

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %% [markdown]
# ### 2.1 Run Directory, Optics Libraries & Telemetry
#
# The STPSF data path resolves before the library imports, and both libraries print their pinned versions for the record.

# %%
# open the run tree, bind the STPSF data package, and import the optics libraries
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("psf",), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
if not STPSF_DATA_DIR.is_dir():
    raise FileNotFoundError(f"STPSF data package missing at {STPSF_DATA_DIR}; the cache carries its sha256 and retrieval note")
os.environ["STPSF_PATH"] = str(STPSF_DATA_DIR)
import galsim  # Roman stamps and detector noise
import galsim.roman as galsim_roman  # Roman mission library
import stpsf  # JWST point-spread functions

print(f"stpsf {stpsf.__version__} data={STPSF_DATA_DIR} | galsim {galsim.__version__} | run {RUN.run_id}")
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, stpsf=stpsf.__version__, galsim=galsim.__version__, mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Shield Thermal Network
#
# ### 3.1 Solve The Stack
#
# Radiative balance across the five layers: the sun side absorbs, adjacent layers exchange through the low-emissivity aluminised inner faces, both end faces radiate to deep space, and every layer vents a knob fraction of its emission from the open V-groove edges, which is the design mechanism that cools the real stack to tens of kelvin. The solver must close the energy budget to machine precision whatever the estimated coefficients are, order the layers monotonically, and land inside the documented hot-side and cold-side bands.

# %%
# solve the steady-state stack and score closure, ordering, and the documented bands
TEL.set_phase("thermal_network")
stage = report.start("THERMAL STACK", layers=TO_LAYERS, absorptivity=TO_SHIELD_ABSORPTIVITY, inner_emissivity=TO_INNER_EMISSIVITY, vent_fraction=TO_VENT_FRACTION)
STACK = thermal.solve_shield_stack(absorbed_flux_w_m2=TO_SHIELD_ABSORPTIVITY * TO_SOLAR_FLUX_W_M2, layers=TO_LAYERS, emissivity=TO_LAYER_EMISSIVITY, sink_k=TO_COLD_SINK_K, inner_emissivity=TO_INNER_EMISSIVITY, vent_fraction=TO_VENT_FRACTION)
STACK_TABLE = pd.DataFrame({"layer": [f"L{i + 1}" for i in range(TO_LAYERS)], "temperature_k": STACK["temperatures_k"].round(2)})
display(STACK_TABLE)
CLOSURE_OK = STACK["closure_fraction"] <= TO_CLOSURE_TOL_FRACTION
ORDER_OK = bool((np.diff(STACK["temperatures_k"]) < 0).all())
HOT_OK = TO_HOT_BAND_K[0] <= STACK["temperatures_k"][0] <= TO_HOT_BAND_K[1]
COLD_OK = TO_COLD_BAND_K[0] <= STACK["temperatures_k"][-1] <= TO_COLD_BAND_K[1]
THERMAL_JSON = RUN.write_json(RUN.dir("reports") / "thermal_network.json", {"absorbed_flux_w_m2": TO_SHIELD_ABSORPTIVITY * TO_SOLAR_FLUX_W_M2, "temperatures_k": STACK["temperatures_k"].tolist(), "closure_fraction": STACK["closure_fraction"], "interlayer_flux_w_m2": STACK["interlayer_flux_w_m2"], "vented_w_m2": STACK["vented_w_m2"], "coefficients_note": "absorptivity, emissivities, and the vent fraction are engineering estimates; closure, ordering, and the documented bands are the gates"}, role="report")
stage.done("MEASURED" if CLOSURE_OK and ORDER_OK and HOT_OK and COLD_OK else "FAILED", hot_k=round(float(STACK["temperatures_k"][0]), 1), cold_k=round(float(STACK["temperatures_k"][-1]), 1), closure=f"{STACK['closure_fraction']:.2e}")

# %% [markdown]
# ## 4. Pointing Coupling
#
# ### 4.1 Linearity Of The First-Order Model
#
# The coupling maps a backplane temperature step to a boresight tilt through an assumed expansion coefficient and the measured mirror scale. A first-order model must respond linearly to machine precision; its absolute scale stays labeled an estimate.

# %%
# evaluate the coupling across the temperature steps and gate its linearity
TEL.set_phase("pointing_coupling")
stage = report.start("POINTING COUPLING", steps=len(TO_DT_STEPS_K), cte_per_k=TO_CTE_PER_K, lever_m=TO_LEVER_M)
CALIBRATION = json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))
BASELINE_M = float(CALIBRATION["mirror_span_m"])
SHIFTS_RAD = thermal.pointing_shift_rad(delta_t_k=TO_DT_STEPS_K, cte_per_k=TO_CTE_PER_K, lever_m=TO_LEVER_M, baseline_m=BASELINE_M)
ratios = SHIFTS_RAD / TO_DT_STEPS_K
LINEARITY = float(np.max(np.abs(ratios / ratios[0] - 1.0)))
COUPLING_TABLE = pd.DataFrame({"delta_t_k": TO_DT_STEPS_K, "shift_urad": SHIFTS_RAD * 1e6, "shift_mas": np.degrees(SHIFTS_RAD) * 3.6e6})
display(COUPLING_TABLE)
LINEARITY_OK = LINEARITY <= TO_LINEARITY_TOL_FRACTION
stage.done("MEASURED" if LINEARITY_OK else "FAILED", baseline_m=BASELINE_M, linearity=f"{LINEARITY:.2e}", shift_mas_at_1k=round(float(np.degrees(SHIFTS_RAD[1]) * 3.6e6), 4))

# %% [markdown]
# ## 5. Point-Spread Functions
#
# ### 5.1 STPSF Diffraction & Jitter
#
# The pinned library computes the NIRCam point-spread function at the knob filter. Gates: total flux inside the computed field near unity, the measured full width at half maximum against the wavelength-over-diameter expectation, and Gaussian jitter broadening the width in quadrature.

# %%
# compute the sharp and jittered point-spread functions and score the optical gates
TEL.set_phase("point_spread_functions")
stage = report.start("STPSF", filter=TO_PSF_FILTER, fov_arcsec=TO_PSF_FOV_ARCSEC, oversample=TO_PSF_OVERSAMPLE)
nircam = stpsf.NIRCam()
nircam.filter = TO_PSF_FILTER
started = time.perf_counter()
psf_sharp = nircam.calc_psf(fov_arcsec=TO_PSF_FOV_ARCSEC, oversample=TO_PSF_OVERSAMPLE)
stage.step(product="sharp", elapsed_s=round(time.perf_counter() - started, 1))
nircam.options["jitter"] = "gaussian"
nircam.options["jitter_sigma"] = TO_JITTER_SIGMA_MAS / 1000.0
started = time.perf_counter()
psf_jitter = nircam.calc_psf(fov_arcsec=TO_PSF_FOV_ARCSEC, oversample=TO_PSF_OVERSAMPLE)
stage.step(product="jittered", jitter_mas=TO_JITTER_SIGMA_MAS, elapsed_s=round(time.perf_counter() - started, 1))

def measured_fwhm_arcsec(hdulist) -> float:
    """Full width at half maximum of the oversampled PSF via the half-power area."""
    data = hdulist[0].data
    scale = float(hdulist[0].header["PIXELSCL"])
    half = data.max() / 2.0
    area = float((data >= half).sum()) * scale**2
    return 2.0 * np.sqrt(area / np.pi)

wavelength_m = float(psf_sharp[0].header["WAVELEN"])
expected_fwhm = 1.025 * np.degrees(wavelength_m / TO_PRIMARY_DIAMETER_M) * 3600.0
fwhm_sharp = measured_fwhm_arcsec(psf_sharp)
fwhm_jitter = measured_fwhm_arcsec(psf_jitter)
flux_sharp = float(psf_sharp[0].data.sum())
jitter_sigma_arcsec = TO_JITTER_SIGMA_MAS / 1000.0
expected_jitter_fwhm = float(np.sqrt(fwhm_sharp**2 + (2.354820045 * jitter_sigma_arcsec) ** 2))
PSF_TABLE = pd.DataFrame([
    {"product": "sharp", "fwhm_arcsec": round(fwhm_sharp, 4), "expected_arcsec": round(expected_fwhm, 4), "flux": round(flux_sharp, 4)},
    {"product": "jittered", "fwhm_arcsec": round(fwhm_jitter, 4), "expected_arcsec": round(expected_jitter_fwhm, 4), "flux": round(float(psf_jitter[0].data.sum()), 4)},
])
display(PSF_TABLE)
FWHM_OK = abs(fwhm_sharp - expected_fwhm) / expected_fwhm <= TO_FWHM_BAND_FRACTION
FLUX_OK = abs(flux_sharp - 1.0) <= TO_FLUX_TOL
JITTER_OK = abs(fwhm_jitter - expected_jitter_fwhm) / expected_jitter_fwhm <= TO_JITTER_TOL_FRACTION
psf_path = RUN.dir("psf") / f"nircam_{TO_PSF_FILTER.lower()}_psf.fits"
psf_sharp.writeto(psf_path, overwrite=True)
RUN.register(psf_path, role="dataset")
stage.done("MEASURED" if FWHM_OK and FLUX_OK and JITTER_OK else "FAILED", wavelength_um=round(wavelength_m * 1e6, 3), fwhm_ok=FWHM_OK, flux_ok=FLUX_OK, jitter_ok=JITTER_OK)

# %% [markdown]
# ### 5.2 PSF Figure

# %%
# draw both point-spread functions with their measured widths
stage = report.start("PSF FIGURE", products=2)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (label, hdulist, fwhm) in zip(axes, (("sharp", psf_sharp, fwhm_sharp), (f"jitter {TO_JITTER_SIGMA_MAS:.0f} mas", psf_jitter, fwhm_jitter)), strict=True):
    data = hdulist[0].data
    scale = float(hdulist[0].header["PIXELSCL"])
    extent = np.array([-1, 1, -1, 1]) * data.shape[0] * scale / 2
    ax.imshow(np.log10(np.maximum(data, data.max() * 1e-7)), extent=extent, cmap="magma")
    ax.set_title(f"{label}: FWHM {fwhm:.4f} arcsec")
    ax.set_xlabel("arcsec")
    ax.set_ylabel("arcsec")
fig.suptitle(f"NIRCam {TO_PSF_FILTER} point-spread function, wavelength {wavelength_m * 1e6:.2f} um, expectation {expected_fwhm:.4f} arcsec")
figures.publish(
    fig,
    RUN.dir("figures") / "stpsf_psf.png",
    subject="the computed sharp and jitter-convolved NIRCam point-spread functions with measured widths against the diffraction expectation",
    sidecar={"run_id": RUN.run_id, "filter": TO_PSF_FILTER, "wavelength_um": wavelength_m * 1e6, "fwhm_sharp_arcsec": fwhm_sharp, "fwhm_jitter_arcsec": fwhm_jitter, "expected_fwhm_arcsec": expected_fwhm, "expected_jitter_fwhm_arcsec": expected_jitter_fwhm, "flux_sharp": flux_sharp},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", fwhm_sharp=round(fwhm_sharp, 4), fwhm_jitter=round(fwhm_jitter, 4))

# %% [markdown]
# ## 6. Detector Noise
#
# ### 6.1 Roman Stamp & Noise Statistics
#
# A GalSim Roman point source renders through the mission point-spread function onto a stamp at the instrument pixel scale; repeated seeded realizations of sky plus Poisson plus read noise must reproduce the predicted per-pixel variance in the source-free region.

# %%
# draw the Roman stamp and measure the noise statistics over seeded realizations
TEL.set_phase("detector_noise")
stage = report.start("ROMAN NOISE", sca=TO_ROMAN_SCA, bandpass=TO_ROMAN_BANDPASS, stamps=TO_NOISE_STAMPS)
bandpasses = galsim_roman.getBandpasses()
bandpass = bandpasses[TO_ROMAN_BANDPASS]
roman_psf = galsim_roman.getPSF(TO_ROMAN_SCA, TO_ROMAN_BANDPASS, wavelength=bandpass.effective_wavelength)
star = galsim.DeltaFunction(flux=5.0e4)
profile = galsim.Convolve(star, roman_psf)
stamp = profile.drawImage(nx=TO_STAMP_PIXELS, ny=TO_STAMP_PIXELS, scale=galsim_roman.pixel_scale)
stage.step(pixel_scale=galsim_roman.pixel_scale, stamp_flux=float(stamp.array.sum()))
variances = []
for index in range(TO_NOISE_STAMPS):
    rng = galsim.BaseDeviate(run.PROJECT_SEED + index)
    noisy = stamp.copy()
    noisy.array[:, :] += TO_SKY_LEVEL_E
    noisy.addNoise(galsim.PoissonNoise(rng))
    noisy.addNoise(galsim.GaussianNoise(rng, sigma=TO_READ_NOISE_E))
    corner = noisy.array[: TO_STAMP_PIXELS // 4, : TO_STAMP_PIXELS // 4]
    variances.append(float(np.var(corner)))
    if (index + 1) % max(TO_NOISE_STAMPS // 4, 1) == 0:
        stage.step(stamps=f"{index + 1}/{TO_NOISE_STAMPS}", running_variance=round(float(np.mean(variances)), 1))
MEASURED_VARIANCE = float(np.mean(variances))
sky_in_corner = TO_SKY_LEVEL_E + float(stamp.array[: TO_STAMP_PIXELS // 4, : TO_STAMP_PIXELS // 4].mean())
EXPECTED_VARIANCE = sky_in_corner + TO_READ_NOISE_E**2
NOISE_ERROR = abs(MEASURED_VARIANCE - EXPECTED_VARIANCE) / EXPECTED_VARIANCE
NOISE_OK = NOISE_ERROR <= TO_NOISE_TOL_FRACTION
NOISE_TABLE = pd.DataFrame([{"expected_variance_e2": round(EXPECTED_VARIANCE, 2), "measured_variance_e2": round(MEASURED_VARIANCE, 2), "error_fraction": round(NOISE_ERROR, 4), "stamps": TO_NOISE_STAMPS}])
display(NOISE_TABLE)
RUN.write_json(RUN.dir("reports") / "psf_products.json", {"nircam": {"filter": TO_PSF_FILTER, "wavelength_um": wavelength_m * 1e6, "fwhm_sharp_arcsec": fwhm_sharp, "fwhm_jitter_arcsec": fwhm_jitter, "flux": flux_sharp}, "roman": {"sca": TO_ROMAN_SCA, "bandpass": TO_ROMAN_BANDPASS, "pixel_scale_arcsec": galsim_roman.pixel_scale, "stamp_flux_e": float(stamp.array.sum()), "measured_variance_e2": MEASURED_VARIANCE, "expected_variance_e2": EXPECTED_VARIANCE}}, role="report")
stage.done("MEASURED" if NOISE_OK else "FAILED", measured=round(MEASURED_VARIANCE, 1), expected=round(EXPECTED_VARIANCE, 1), error=f"{NOISE_ERROR:.3f}")

# %% [markdown]
# ### 6.2 Stamp Figure

# %%
# draw the clean and noisy Roman stamps
stage = report.start("STAMP FIGURE", stamps=2)
rng = galsim.BaseDeviate(run.PROJECT_SEED)
noisy = stamp.copy()
noisy.array[:, :] += TO_SKY_LEVEL_E
noisy.addNoise(galsim.PoissonNoise(rng))
noisy.addNoise(galsim.GaussianNoise(rng, sigma=TO_READ_NOISE_E))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
axes[0].imshow(np.log10(np.maximum(stamp.array, stamp.array.max() * 1e-6)), cmap="magma")
axes[0].set_title(f"Roman {TO_ROMAN_BANDPASS} SCA {TO_ROMAN_SCA}: clean stamp")
axes[1].imshow(noisy.array, cmap="magma")
axes[1].set_title(f"with sky {TO_SKY_LEVEL_E:.0f} e, Poisson and {TO_READ_NOISE_E} e read noise")
for ax in axes:
    ax.axis("off")
figures.publish(
    fig,
    RUN.dir("figures") / "roman_stamp.png",
    subject="the clean GalSim Roman point-source stamp and one seeded noisy realization with sky, Poisson, and read noise",
    sidecar={"run_id": RUN.run_id, "sca": TO_ROMAN_SCA, "bandpass": TO_ROMAN_BANDPASS, "sky_level_e": TO_SKY_LEVEL_E, "read_noise_e": TO_READ_NOISE_E, "measured_variance_e2": MEASURED_VARIANCE, "expected_variance_e2": EXPECTED_VARIANCE},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", stamps=2)

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance Criteria

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=5)
ACCEPT.record(
    "TO-01",
    "The shield stack closes its energy budget, orders monotonically, and lands in the documented bands",
    passed=CLOSURE_OK and ORDER_OK and HOT_OK and COLD_OK,
    measured=f"hot={STACK['temperatures_k'][0]:.1f}K band={TO_HOT_BAND_K} cold={STACK['temperatures_k'][-1]:.1f}K band={TO_COLD_BAND_K} closure={STACK['closure_fraction']:.2e}",
    evidence=str(THERMAL_JSON),
)
ACCEPT.record(
    "TO-02",
    "The thermal-distortion pointing coupling responds linearly",
    passed=LINEARITY_OK,
    measured=f"linearity={LINEARITY:.2e} tolerance={TO_LINEARITY_TOL_FRACTION:.0e} shift_at_1K={np.degrees(SHIFTS_RAD[1]) * 3.6e6:.4f}mas",
    evidence=str(RUN.dir("reports") / "thermal_network.json"),
)
ACCEPT.record(
    "TO-03",
    "The computed point-spread function is unit-normalized at the diffraction scale of the real primary",
    passed=FWHM_OK and FLUX_OK,
    measured=f"fwhm={fwhm_sharp:.4f}arcsec expected={expected_fwhm:.4f}arcsec band={TO_FWHM_BAND_FRACTION:.0%} flux={flux_sharp:.4f}",
    evidence=str(RUN.dir("figures") / "stpsf_psf.png"),
)
ACCEPT.record(
    "TO-04",
    "Gaussian jitter broadens the point-spread function in quadrature",
    passed=JITTER_OK,
    measured=f"fwhm_jitter={fwhm_jitter:.4f}arcsec expected={expected_jitter_fwhm:.4f}arcsec tolerance={TO_JITTER_TOL_FRACTION:.0%}",
    evidence=str(RUN.dir("figures") / "stpsf_psf.png"),
)
ACCEPT.record(
    "TO-05",
    "Measured detector-noise variance matches the Poisson plus read-noise prediction",
    passed=NOISE_OK,
    measured=f"measured={MEASURED_VARIANCE:.1f}e2 expected={EXPECTED_VARIANCE:.1f}e2 error={NOISE_ERROR:.3f} tolerance={TO_NOISE_TOL_FRACTION}",
    evidence=str(RUN.dir("figures") / "roman_stamp.png"),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 7.2 Run Manifest, Compute & Summary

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
    "hot_side_k": float(STACK["temperatures_k"][0]),
    "cold_side_k": float(STACK["temperatures_k"][-1]),
    "fwhm_sharp_arcsec": fwhm_sharp,
    "noise_error_fraction": NOISE_ERROR,
    "artifacts": len(RUN.artifacts),
    "mlflow": TRACKER.state(),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "hot_side_k": float(STACK["temperatures_k"][0]), "cold_side_k": float(STACK["temperatures_k"][-1]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: str(v)[:70] for k, v in SUMMARY.items()}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else "FAILED"
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 7.3 Feeds Into
#
# The stack temperatures anchor the guide's section 7 thermal narrative; the point-spread products are the reference for any future sensor-model stage; nothing here makes an astronomy claim, per the mission brief's out-of-scope list.
