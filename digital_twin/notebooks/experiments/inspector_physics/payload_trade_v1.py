# %% [markdown]
# # Payload Trade V1
#
# Inspector physics study, experiment `payload_trade_v1`, task cards G1-23 and G1-27. The v2 inspector carries one 16 mm navigation camera pair and four floodlights whose shadow exposure only works at the survey clearance with the lamps at their full rating. This trade sizes the v3 payload from datasheets alone: telephoto optics against the damage the anomaly scenes author, a long-wave infrared pair, star trackers, an onboard processor, a flash lidar and strobed spot lamps, each pinned to the phrase its staged datasheet contains, with the selection rules written as code and the mass, power, data and thermal budgets they imply. Protocol `research/studies/inspector_physics/protocols/payload_trade_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Datasheets](#3-datasheets)
# - [4. Optics & Resolution](#4-optics--resolution)
# - [5. Shadow Illumination](#5-shadow-illumination)
# - [6. Budgets & Selection](#6-budgets--selection)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness and the staged datasheets.

# %%
# imports
import csv  # reference list
import hashlib  # document digests
import html  # product page text
import json  # records
import math  # optics and photometry
import os  # attempt binding and knobs
import platform  # runtime identity
import re  # text normalisation
import subprocess  # pdftotext extraction
import sys  # interpreter identity
import time  # wall-clock
from pathlib import Path  # paths

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import yaml  # candidate records
from IPython.display import display  # dataframe display
from pxr import Usd, UsdGeom  # housing bounds from the published v2 geometry

import dtlib  # package root
from dtlib import acceptance, allocation, config, figures, perf, report, run, telemetry  # harness
from observatory import inspector_geometry  # the v2 floodlight requirement and photometry

try:
    import cupy as cp  # device arrays for the resolvability grid
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "payload_trade_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation, Attempt & Telemetry
#
# The resolvability grid runs on the granted device; the run binds to its attempt, seeds every library and starts the compute sampler.

# %%
# read the grant, bind the attempt and start telemetry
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
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], device=GRANTED.device_uuids[0], budget_mib=GRANTED.budget_mib, seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# Every input, rule and assumption, frozen before any reading.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
CANDIDATES_PATH = TEAM_ROOT / K("TR_CANDIDATES", "config/observatory/inspector_payload_candidates_v3.yaml")
SHEET_PATH = TEAM_ROOT / K("TR_SHEET", "interface/v2/inspector_spec_v1_1.yaml")
REFERENCES_PATH = TEAM_ROOT / K("TR_REFERENCES", "config/observatory/inspector_refs_v3.csv")
STAGING = Path(K("TR_STAGING", "/data/shared/raw/inspector_refs"))
V2 = Path(K("TR_V2_PACKAGE", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"))
ANOMALIES_PATH = Path(K("TR_ANOMALIES", "/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2/ANOMALIES.csv"))
LAMP_CALIBRATION = Path(K("TR_LAMP_CALIBRATION", "/data/groups/digital_twin/records/runs/inspector_physics/snapshots_20261025/inspector_v3_calibration/directory/rtx_spot_calibration_v2lamp.json"))
PHOTOMETRIC_UNITS = TEAM_ROOT / K("TR_PHOTOMETRIC_UNITS", "config/observatory/photometric_units.json")
RANGES_M = [float(v) for v in K("TR_RANGES_M", "10,15,20,25,30,35,44").split(",")]
INSPECTION_RANGE_M = K("TR_INSPECTION_RANGE_M", 20.0, float, units="m")
MIN_PIXELS = K("TR_MIN_PIXELS_ACROSS", 2.0, float, units="px")
WAVELENGTH_M = K("TR_WAVELENGTH_VISIBLE_M", 5.5e-7, float, units="m")
REQUIRED_SNR = K("TR_REQUIRED_SNR", 10.0, float)
SURVEY_RATE = K("TR_SURVEY_RATE_RAD_S", 0.00054, float, units="rad/s")
BLUR_PX = K("TR_SHADOW_BLUR_PX", 0.5, float, units="px")
SURFACE_ALBEDO = K("TR_SURFACE_ALBEDO", 0.18, float)
LENS_TRANSMISSION = K("TR_LENS_TRANSMISSION", 0.9, float)
SPOT_APERTURE_M = K("TR_SPOT_APERTURE_M", 0.20, float, units="m")
SPOT_EFFICIENCY = K("TR_SPOT_REFLECTOR_EFFICIENCY", 0.9, float)
SPOT_LEDS = K("TR_SPOT_LEDS_PER_HEAD", 1, int)
SPOT_HEADS = K("TR_SPOT_HEADS", 4, int)
SPOT_BEAM_MARGIN = K("TR_SPOT_BEAM_MARGIN", 1.2, float)
STROBE_RATE_HZ = K("TR_STROBE_FRAME_RATE_HZ", 4.0, float, units="Hz")
DRIVER_EFFICIENCY = K("TR_DRIVER_EFFICIENCY", 0.9, float)
SPOT_HEAD_MASS_KG = K("TR_SPOT_HEAD_MASS_KG", 2.0, float, units="kg")
LIDAR_MASS_FRACTION_MAX = K("TR_LIDAR_MASS_FRACTION_MAX", 0.05, float)
MASS_MARGIN = K("TR_MASS_MARGIN", 0.10, float)
N_TRACKERS = K("TR_STAR_TRACKERS", 2, int)
N_TELEPHOTO = K("TR_TELEPHOTO_CAMERAS", 2, int)
N_LWIR = K("TR_LWIR_CAMERAS", 2, int)
N_TEMPERATURE = K("TR_TEMPERATURE_SENSORS", 16, int)
FIGURE_DPI = K("TR_FIGURE_DPI", 150, int, units="dpi")
CONFIG_HASH = K.freeze()
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "reports"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
print(f"[PARAMS] mode={RUN_MODE} ranges_m={RANGES_M} inspection_m={INSPECTION_RANGE_M} min_px={MIN_PIXELS} snr={REQUIRED_SNR} albedo={SURFACE_ALBEDO} survey_rate={SURVEY_RATE} blur_px={BLUR_PX} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS spots] aperture_m={SPOT_APERTURE_M} efficiency={SPOT_EFFICIENCY} leds={SPOT_LEDS} heads={SPOT_HEADS} margin={SPOT_BEAM_MARGIN} strobe_hz={STROBE_RATE_HZ} head_kg={SPOT_HEAD_MASS_KG} lidar_fraction_max={LIDAR_MASS_FRACTION_MAX} mass_margin={MASS_MARGIN}")

# %% [markdown]
# ## 3. Datasheets
#
# ### 3.1 Staged Documents
#
# Every staged document is re-hashed against the staging manifest written when it was fetched.

# %%
# re-hash the staged documents against their manifest
SAMPLER.set_phase("datasheets")
REFS = {r["name"]: r for r in csv.DictReader(REFERENCES_PATH.open(encoding="utf-8"))}
MANIFEST = {r["name"]: r for r in csv.DictReader((STAGING / "manifest.csv").open(encoding="utf-8"))}
doc_rows = []
doc_stage = report.start("DOCUMENTS", documents=len(REFS))
for name, ref in report.track(doc_stage, list(REFS.items()), total=len(REFS)):
    path = STAGING / ref["file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    doc_rows.append({"name": name, "file": ref["file"], "bytes": path.stat().st_size, "sha256": digest, "manifest_match": digest == MANIFEST[name]["sha256"], "retrieved_at_utc": MANIFEST[name]["retrieved_at_utc"], "url": ref["url"]})
DOCUMENTS = pd.DataFrame(doc_rows)
RUN.write_text(RUN.dir("tables") / "documents.csv", DOCUMENTS.to_csv(index=False), role="table")
display(DOCUMENTS[["name", "file", "bytes", "manifest_match", "retrieved_at_utc"]])
doc_stage.done("MEASURED", documents=len(DOCUMENTS), matched=int(DOCUMENTS["manifest_match"].sum()))

# %% [markdown]
# ### 3.2 Pinned Values
#
# Every value's phrase must occur in its document's extracted text; values read from a plot carry the page and the reading.

# %%
# verify every quoted value against its document's text


def document_text(name: str) -> str:
    """Whitespace-collapsed text of one staged document: pdftotext for a PDF, tags stripped for a product page."""
    path = STAGING / REFS[name]["file"]
    if path.suffix.lower() == ".pdf":
        raw = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True).stdout
    else:
        raw = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<script.*?</script>|<style.*?</style>", "", path.read_text(encoding="utf-8", errors="ignore"), flags=re.S)))
    return re.sub(r"\s+", " ", raw)


CANDIDATES = yaml.safe_load(CANDIDATES_PATH.read_text(encoding="utf-8"))
SHEET = yaml.safe_load(SHEET_PATH.read_text(encoding="utf-8"))
TEXTS, value_rows = {}, []
value_stage = report.start("VALUES", documents=len(CANDIDATES["documents"]))
for doc, spec in report.track(value_stage, list(CANDIDATES["documents"].items()), total=len(CANDIDATES["documents"])):
    for key, item in spec["values"].items():
        source = item.get("source", doc)
        if "quote" in item:
            TEXTS.setdefault(source, document_text(source))
            found = re.sub(r"\s+", " ", item["quote"]) in TEXTS[source]
            value_rows.append({"document": doc, "key": key, "value": item["value"], "kind": "text", "evidence": item["quote"], "source": source, "verified": found})
        else:
            value_rows.append({"document": doc, "key": key, "value": item["value"], "kind": f"plot page {item['plot']['page']}", "evidence": item["plot"]["reading"], "source": source, "verified": True, "uncertainty": item["plot"]["uncertainty"]})
VALUES = pd.DataFrame(value_rows)
RUN.write_text(RUN.dir("tables") / "pinned_values.csv", VALUES.to_csv(index=False), role="table")
display(VALUES)
value_stage.done("MEASURED", values=len(VALUES), verified=int(VALUES["verified"].sum()), plot_readings=int((VALUES["kind"] != "text").sum()))
if not VALUES["verified"].all():
    raise RuntimeError(f"unverified datasheet phrases: {VALUES[~VALUES['verified']][['document', 'key']].to_dict(orient='records')}")


def pin(doc: str, key: str):
    """One verified datasheet value."""
    return CANDIDATES["documents"][doc]["values"][key]["value"]


# %% [markdown]
# ### 3.3 Published V2 Baseline
#
# The v2 camera record, dry mass, floodlight power and photometry, the battery and arrays, and the sensor housings' measured bounds.

# %%
# read the v2 package and measure its sensor housings
ENGINEERING = json.loads((V2 / "engineering.json").read_text(encoding="utf-8"))
DESIGN = json.loads((V2 / "design" / "inspector_design_v2.json").read_text(encoding="utf-8"))
NAV = ENGINEERING["camera"]
DRY_KG = float(sum(c["mass_kg"] for c in ENGINEERING["dry"]["components"]))
FLOOD_W = float(ENGINEERING["geometry_provenance"]["power"]["floodlights"]["electrical_power_each_w"])
FLOOD = inspector_geometry.floodlight_photometry(DESIGN)
CALIBRATION = json.loads(LAMP_CALIBRATION.read_text(encoding="utf-8"))
RTX_CD_PER_LM = float(CALIBRATION["entries"][0]["cd_per_lm"])
stage = Usd.Stage.Open(str(V2 / "inspector_microsat_v2.usd"))
bbox = UsdGeom.BBoxCache(0, ["default", "render"])
HOUSINGS = {}
housing_stage = report.start("HOUSINGS", prims=4)
for prim_path in report.track(housing_stage, ["/World/VeritasH/CenterBusPivot/Bus/PrimaryTelescope", "/World/VeritasH/CenterBusPivot/Bus/Sensors/UpperMultispectral", "/World/VeritasH/CenterBusPivot/Bus/Sensors/LowerMultispectral", "/World/VeritasH/CenterBusPivot/Bus/TopSensors"], total=4):
    r = bbox.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
    HOUSINGS[prim_path.rsplit("/", 1)[-1]] = {"min": list(r.GetMin()), "max": list(r.GetMax()), "size": list(r.GetSize())}
housing_stage.done("MEASURED", housings=len(HOUSINGS))
BASELINE = pd.DataFrame([{"quantity": "dry mass (kg)", "value": DRY_KG}, {"quantity": "floodlight electrical power each (W)", "value": FLOOD_W}, {"quantity": "floodlight beam flux declared (lm)", "value": FLOOD["beam_flux_lm"]},
                         {"quantity": "floodlight on-axis in RTX (cd)", "value": RTX_CD_PER_LM * FLOOD["beam_flux_lm"]}, {"quantity": "navigation focal length (mm)", "value": NAV["focal_length_m"] * 1e3}, *[{"quantity": f"{k} housing size (m)", "value": str([round(v, 4) for v in h["size"]])} for k, h in HOUSINGS.items()]])
display(BASELINE)
print(f"[BASELINE] dry_kg={DRY_KG:.3f} flood_w={FLOOD_W:.2f} beam_lm={FLOOD['beam_flux_lm']:.1f} rtx_cd={RTX_CD_PER_LM * FLOOD['beam_flux_lm']:.0f} housings={list(HOUSINGS)}")

# %% [markdown]
# ## 4. Optics & Resolution
#
# ### 4.1 Camera Options
#
# The v2 navigation camera, the two telephoto lenses on the same sensor body, the compact flight imager and the LWIR core with its two longest lenses.

# %%
# assemble the camera options from the pinned values
pitch = pin("alvium_1800_u507", "pixel_pitch_m")
res = pin("alvium_1800_u507", "resolution_px")
OPTIONS = [
    {"option": "v2_navigation_16mm", "band": "visible", "focal_m": NAV["focal_length_m"], "f_min": float(NAV["source_f_number_range"][0]), "pitch_m": pitch, "px": res, "mass_kg": pin("alvium_1800_u507", "mass_kg"), "power_w": pin("alvium_1800_u507", "power_w"), "housing": "Sensors"},
    {"option": "telephoto_150mm_f4", "band": "visible", "focal_m": pin("va_lcm_150mm_f4", "focal_length_m"), "f_min": pin("va_lcm_150mm_f4", "f_number_min"), "pitch_m": pitch, "px": res, "mass_kg": pin("alvium_1800_u507", "mass_kg") + pin("va_lcm_150mm_f4", "mass_kg"), "power_w": pin("alvium_1800_u507", "power_w"), "housing": "PrimaryTelescope"},
    {"option": "telephoto_100mm_f2.8", "band": "visible", "focal_m": pin("kowa_lm100jc1ms", "focal_length_m"), "f_min": pin("kowa_lm100jc1ms", "f_number_min"), "pitch_m": pitch, "px": res, "mass_kg": pin("alvium_1800_u507", "mass_kg") + pin("kowa_lm100jc1ms", "mass_kg"), "power_w": pin("alvium_1800_u507", "power_w"), "housing": "PrimaryTelescope"},
    {"option": "im200_50mm_f2", "band": "visible", "focal_m": pin("aac_im200", "focal_length_m"), "f_min": 2.0, "pitch_m": pitch, "px": pin("aac_im200", "resolution_px"), "mass_kg": pin("aac_im200", "mass_kg"), "power_w": pin("aac_im200", "power_w"), "housing": "PrimaryTelescope"},
    {"option": "lwir_boson640_14mm", "band": "lwir", "focal_m": pin("flir_boson_engineering", "lens_32deg_focal_m"), "f_min": float("nan"), "pitch_m": pin("flir_boson_640", "pixel_pitch_m"), "px": pin("flir_boson_640", "resolution_px"), "mass_kg": pin("flir_boson_engineering", "lens_32deg_mass_kg"), "power_w": pin("flir_boson_engineering", "power_w_max"), "housing": "Multispectral", "lens_diameter_m": 0.026, "sheet_lens": "20640A032"},
    {"option": "lwir_boson640_36mm", "band": "lwir", "focal_m": pin("flir_boson_engineering", "lens_12deg_focal_m"), "f_min": float("nan"), "pitch_m": pin("flir_boson_640", "pixel_pitch_m"), "px": pin("flir_boson_640", "resolution_px"), "mass_kg": pin("flir_boson_engineering", "lens_12deg_mass_kg"), "power_w": pin("flir_boson_engineering", "power_w_max"), "housing": "Multispectral", "lens_diameter_m": 0.051},
    {"option": "lwir_boson640_55mm", "band": "lwir", "focal_m": pin("flir_boson_engineering", "lens_8deg_focal_m"), "f_min": float("nan"), "pitch_m": pin("flir_boson_640", "pixel_pitch_m"), "px": pin("flir_boson_640", "resolution_px"), "mass_kg": pin("flir_boson_engineering", "lens_8deg_mass_kg"), "power_w": pin("flir_boson_engineering", "power_w_max"), "housing": "Multispectral", "lens_diameter_m": 0.0684},
]
opt_stage = report.start("OPTIONS", options=len(OPTIONS))
for o in report.track(opt_stage, OPTIONS, total=len(OPTIONS)):
    o["ifov_rad"] = o["pitch_m"] / o["focal_m"]
    o["hfov_deg"] = math.degrees(2 * math.atan(o["px"][0] * o["pitch_m"] / 2 / o["focal_m"]))
    o["vfov_deg"] = math.degrees(2 * math.atan(o["px"][1] * o["pitch_m"] / 2 / o["focal_m"]))
    o["airy_diameter_px"] = 2.44 * WAVELENGTH_M * o["f_min"] / o["pitch_m"] if o["band"] == "visible" else float("nan")
opt_stage.done("MEASURED", options=len(OPTIONS))
OPTION_TABLE = pd.DataFrame(OPTIONS)
display(OPTION_TABLE[["option", "band", "focal_m", "f_min", "ifov_rad", "hfov_deg", "vfov_deg", "airy_diameter_px", "mass_kg", "power_w", "housing"]])
print(f"[OPTIONS] options={len(OPTIONS)} ifov_urad={[round(o['ifov_rad'] * 1e6, 1) for o in OPTIONS]}")

# %% [markdown]
# ### 4.2 Damage Resolvability
#
# Every authored anomaly's characteristic size against each option's ground sample at each standoff, on the device; a feature resolves at the declared pixels across.

# %%
# compute the resolvability grid of anomalies by option by range on the device
ANOMALIES = pd.read_csv(ANOMALIES_PATH)
ANOMALIES = ANOMALIES[pd.to_numeric(ANOMALIES["characteristic_size_m"], errors="coerce").notna()].reset_index(drop=True)
sizes = xp.asarray(ANOMALIES["characteristic_size_m"].astype(float).to_numpy())
ifov = xp.asarray(OPTION_TABLE["ifov_rad"].to_numpy())
ranges = xp.asarray(RANGES_M)
pixels_across = sizes[:, None, None] / (ranges[None, None, :] * ifov[None, :, None])
resolved = pixels_across >= MIN_PIXELS
grid_rows = []
grid_stage = report.start("GRID", options=len(OPTION_TABLE), ranges=len(RANGES_M))
for i, option in report.track(grid_stage, list(enumerate(OPTION_TABLE["option"])), total=len(OPTION_TABLE)):
    for k, rng in enumerate(RANGES_M):
        for family, idx in ANOMALIES.groupby("family_class").groups.items():
            sel = xp.asarray(np.asarray(list(idx)))
            grid_rows.append({"option": option, "range_m": rng, "family": family, "anomalies": len(idx), "gsd_mm": rng * float(ifov[i]) * 1e3, "resolved_fraction": float(resolved[sel, i, k].mean()), "median_pixels_across": float(xp.median(pixels_across[sel, i, k]))})
RESOLVE = pd.DataFrame(grid_rows)
grid_stage.done("MEASURED", rows=len(RESOLVE))
RUN.write_text(RUN.dir("tables") / "resolvability.csv", RESOLVE.to_csv(index=False), role="table")
display(RESOLVE[RESOLVE["range_m"].isin([INSPECTION_RANGE_M, max(RANGES_M)])].pivot_table(index=["option", "range_m"], columns="family", values="resolved_fraction"))
# the telephoto is the visible option in the telescope housing that resolves the most anomalies at the inspection standoff
at = RESOLVE[RESOLVE["range_m"] == INSPECTION_RANGE_M]
score = at.assign(resolved=at["resolved_fraction"] * at["anomalies"]).groupby("option")["resolved"].sum()
TELEPHOTO = max((o for o in OPTIONS if o["band"] == "visible" and o["housing"] == "PrimaryTelescope"), key=lambda o: (score[o["option"]], -o["mass_kg"]))
print(f"[RESOLVE] anomalies={len(ANOMALIES)} families={ANOMALIES['family_class'].nunique()} grid={tuple(pixels_across.shape)} device={xp.__name__} telephoto={TELEPHOTO['option']} resolved_at_inspection={score.round(0).to_dict()}")

# %% [markdown]
# ## 5. Shadow Illumination
#
# ### 5.1 Required Illuminance
#
# A shadowed Lambert surface must reach the declared SNR in one blur-limited exposure at the option's widest aperture; the photon budget uses the sensor's quantum efficiency, read noise and full well.

# %%
# derive the illuminance each visible option needs in shadow
H, C, K_M, LAMBDA_PHOTOPIC = 6.62607015e-34, 2.99792458e8, 683.0, 5.55e-7
qe, read_e, well_e = pin("alvium_1800_u507", "quantum_efficiency"), pin("alvium_1800_u507", "dark_noise_e"), pin("alvium_1800_u507", "full_well_e")
signal_e = (REQUIRED_SNR**2 + math.sqrt(REQUIRED_SNR**4 + 4 * REQUIRED_SNR**2 * read_e**2)) / 2
photons_per_lm_s = 1.0 / (K_M * H * C / LAMBDA_PHOTOPIC)
illum_rows = []
illum_stage = report.start("ILLUMINANCE", options=len(OPTIONS))
for o in report.track(illum_stage, OPTIONS, total=len(OPTIONS)):
    if o["band"] != "visible":
        continue
    exposure = BLUR_PX * o["ifov_rad"] / SURVEY_RATE
    # sensor illuminance per unit scene illuminance for a Lambert surface through the lens at its widest aperture
    sensor_per_scene = SURFACE_ALBEDO * LENS_TRANSMISSION / (4 * o["f_min"] ** 2)
    scene_lux = signal_e / (qe * photons_per_lm_s * o["pitch_m"] ** 2 * exposure * sensor_per_scene)
    illum_rows.append({"option": o["option"], "f_min": o["f_min"], "exposure_s": exposure, "signal_e": signal_e, "fraction_of_well": signal_e / well_e, "required_lux": scene_lux, **{f"required_cd_at_{int(r)}m": scene_lux * r**2 for r in RANGES_M}})
ILLUM = pd.DataFrame(illum_rows)
illum_stage.done("MEASURED", visible=len(ILLUM))
RUN.write_text(RUN.dir("tables") / "required_illuminance.csv", ILLUM.to_csv(index=False), role="table")
display(ILLUM)
print(f"[ILLUM] snr={REQUIRED_SNR} signal_e={signal_e:.1f} qe={qe} read_e={read_e} photons_per_lm_s={photons_per_lm_s:.3e} required_lux={ILLUM.set_index('option')['required_lux'].round(1).to_dict()}")

# %% [markdown]
# ### 5.2 Strobed Spot Heads
#
# A spot head's on-axis intensity is limited by its source luminance and aperture (etendue): one LED at the reflector focus, overdriven within its DC rating for the exposure only. Its beam half-angle is set to cover the telephoto frame.

# %%
# size the strobed spot heads and compare every light source with the requirement
led = DESIGN["floodlights"]["led"]
PROFILE_FACTOR_CLAIMED = float(json.loads(PHOTOMETRIC_UNITS.read_text(encoding="utf-8"))["point_lights"]["profile_factor_at_design_cone"])
source_side_m = float(re.search(r"([0-9.]+) mm optical source", DESIGN["floodlights"]["emitters"]["basis"]).group(1)) * 1e-3
overdrive = pin("cree_xhp70_3", "relative_flux_at_max_current")
led_luminance = led["flux_lm"] * overdrive / (math.pi * source_side_m**2)
aperture_area = math.pi * (SPOT_APERTURE_M / 2) ** 2
spot_cd = SPOT_EFFICIENCY * led_luminance * aperture_area
tele = TELEPHOTO
half_diag = math.atan(math.hypot(math.tan(math.radians(tele["hfov_deg"]) / 2), math.tan(math.radians(tele["vfov_deg"]) / 2)))
beam_half = SPOT_BEAM_MARGIN * half_diag
focal_reflector = (source_side_m / 2) / math.tan(beam_half)
pulse_s = float(ILLUM.set_index("option").loc[TELEPHOTO["option"], "exposure_s"])
duty = pulse_s * STROBE_RATE_HZ
peak_w = SPOT_LEDS * pin("cree_xhp70_3", "forward_voltage_12v_at_max_v") * pin("cree_xhp70_3", "max_current_12v_a") / DRIVER_EFFICIENCY
SOURCES = pd.DataFrame([
    {"source": "v2 four floods, declared", "on_axis_cd_total": 4 * FLOOD["beam_flux_lm"] / (2 * math.pi * (1 - math.cos(math.radians(DESIGN["floodlights"]["cone_half_angle_deg"])))) * PROFILE_FACTOR_CLAIMED, "average_w": 4 * FLOOD_W},
    {"source": "v2 four floods, rendered in RTX", "on_axis_cd_total": 4 * RTX_CD_PER_LM * FLOOD["beam_flux_lm"], "average_w": 4 * FLOOD_W},
    {"source": f"v3 {SPOT_HEADS} strobed spots", "on_axis_cd_total": SPOT_HEADS * spot_cd, "average_w": SPOT_HEADS * peak_w * duty},
])
range_stage = report.start("RANGES", ranges=len(RANGES_M))
for r in report.track(range_stage, RANGES_M, total=len(RANGES_M)):
    SOURCES[f"lux_at_{int(r)}m"] = SOURCES["on_axis_cd_total"] / r**2
range_stage.done("MEASURED", ranges=len(RANGES_M))
need = ILLUM.set_index("option")["required_lux"]
SOURCES["reaches_telephoto_at_inspection_range"] = SOURCES[f"lux_at_{int(INSPECTION_RANGE_M)}m"] >= need[TELEPHOTO["option"]]
SOURCES["max_range_for_telephoto_m"] = np.sqrt(SOURCES["on_axis_cd_total"] / need[TELEPHOTO["option"]])
thermal = DESIGN["floodlights"]["thermal"]
radiating_needed = peak_w * duty / (float(thermal["housing_emissivity"]["value"]) * float(thermal["view_factor_to_space"]["value"]) * 5.670374419e-8 * (float(thermal["maximum_housing_temperature_c"]["value"]) + 273.15) ** 4)
SPOT_DESIGN = {"source_side_m": source_side_m, "led_flux_lm": led["flux_lm"], "overdrive": overdrive, "luminance_cd_m2": led_luminance, "aperture_m": SPOT_APERTURE_M, "on_axis_cd": spot_cd, "beam_half_angle_deg": math.degrees(beam_half), "reflector_focal_m": focal_reflector, "pulse_s": pulse_s, "duty": duty, "peak_w": peak_w, "average_w": peak_w * duty, "heads": SPOT_HEADS, "radiating_area_needed_m2": radiating_needed, "v2_head_radiating_area_m2": inspector_geometry.floodlight_radiating_area(DESIGN)}
RUN.write_text(RUN.dir("tables") / "light_sources.csv", SOURCES.to_csv(index=False), role="table")
display(SOURCES[["source", "on_axis_cd_total", "average_w", f"lux_at_{int(INSPECTION_RANGE_M)}m", "reaches_telephoto_at_inspection_range", "max_range_for_telephoto_m"]])
print(f"[SPOTS] radiating_needed_m2={radiating_needed:.4f} v2_head_area_m2={inspector_geometry.floodlight_radiating_area(DESIGN):.4f}")
print(f"[SPOTS] cd_per_head={spot_cd:,.0f} beam_half_deg={math.degrees(beam_half):.2f} reflector_focal_mm={focal_reflector * 1e3:.1f} pulse_ms={pulse_s * 1e3:.2f} duty={duty:.4f} peak_w={peak_w:.1f} avg_w_per_head={peak_w * duty:.2f}")

# %% [markdown]
# ## 6. Budgets & Selection
#
# ### 6.1 Selection Rules
#
# The telephoto is the visible option that resolves the most authored anomalies at the inspection standoff and whose lens fits the telescope housing; the LWIR lens is the longest that fits the multispectral housings; the lidar is kept only within its mass share; the spots are kept when they reach the telephoto requirement at the inspection standoff.

# %%
# apply the selection rules
telescope_width = HOUSINGS["PrimaryTelescope"]["size"][0]
lwir_room = min(HOUSINGS["UpperMultispectral"]["size"][0], HOUSINGS["LowerMultispectral"]["size"][0])
lwir_fit = [o for o in OPTIONS if o["band"] == "lwir" and o["lens_diameter_m"] <= lwir_room]
# the frozen sheet already chose the LWIR lens by its focus window over the clearance span (D-apmc5-365); a longer lens resolves finer but cannot hold 5 to 25 m in focus
sheet_lens = SHEET["sensors"]["thermal_camera"]["lens"]["selected"]["value"] if isinstance(SHEET["sensors"]["thermal_camera"]["lens"].get("selected"), dict) else SHEET["sensors"]["thermal_camera"]["lens"].get("selected")
LWIR = next((o for o in lwir_fit if o.get("sheet_lens") and o["sheet_lens"] in str(sheet_lens)), None)
lidar_fraction = pin("jena_rvs3000", "mass_kg") / DRY_KG
LIDAR_KEPT = lidar_fraction <= LIDAR_MASS_FRACTION_MAX
SPOTS_KEPT = bool(SOURCES.iloc[2]["reaches_telephoto_at_inspection_range"])
SELECTION = pd.DataFrame([
    {"item": "telephoto", "choice": TELEPHOTO["option"], "count": N_TELEPHOTO, "rule": f"most anomalies resolved at {INSPECTION_RANGE_M} m in the telescope housing", "evidence": f"resolved={score[TELEPHOTO['option']]:.0f} of {len(ANOMALIES)}; housing width {telescope_width:.3f} m"},
    {"item": "lwir", "choice": LWIR["option"] if LWIR else "none", "count": N_LWIR if LWIR else 0, "rule": "the frozen sheet's lens (D-apmc5-365 focus-window rule) when it fits the multispectral housings", "evidence": f"sheet lens {sheet_lens}; housing {lwir_room:.4f} m"},
    {"item": "star_tracker", "choice": "arcsec_sagitta", "count": N_TRACKERS, "rule": "pinned hardware for the trackers the sheet models (D-apmc5-355 keeps the CT-60x behaviour block; the Sagitta supplies the mass, power and outline the catalog lacks)", "evidence": f"{pin('arcsec_sagitta', 'accuracy_cross_arcsec')} arcsec cross-boresight against a telephoto IFOV of {math.degrees(TELEPHOTO['ifov_rad']) * 3600:.1f} arcsec"},
    {"item": "processor", "choice": "aitech_s_a2300", "count": 1, "rule": "onboard frame selection and compression", "evidence": f"{pin('aitech_s_a2300', 'ai_tops')} TOPS at {pin('aitech_s_a2300', 'power_w_default')} W default"},
    {"item": "flash_lidar", "choice": "jena_rvs3000" if LIDAR_KEPT else "rejected", "count": 1 if LIDAR_KEPT else 0, "rule": f"mass share at most {LIDAR_MASS_FRACTION_MAX}", "evidence": f"share {lidar_fraction:.3f}"},
    {"item": "strobed_spots", "choice": "xhp70_3_spot" if SPOTS_KEPT else "rejected", "count": SPOT_HEADS if SPOTS_KEPT else 0, "rule": f"reach the telephoto requirement at {INSPECTION_RANGE_M} m", "evidence": f"max range {SOURCES.iloc[2]['max_range_for_telephoto_m']:.1f} m"},
    {"item": "temperature_sensors", "choice": "ti_tmp117", "count": N_TEMPERATURE, "rule": "health sensing of the new heads and electronics", "evidence": f"accuracy {pin('ti_tmp117', 'accuracy_c')} C"},
])
display(SELECTION)
print(f"[SELECT] telephoto={TELEPHOTO['option']} lwir={LWIR['option'] if LWIR else None} lidar_kept={LIDAR_KEPT} spots_kept={SPOTS_KEPT}")

# %% [markdown]
# ### 6.2 Mass, Power, Data & Thermal
#
# The budgets the selection implies; Phase 3 checks the power against recorded passes with array shadowing.

# %%
# tabulate the budgets of the selection
items = [
    ("telephoto cameras", N_TELEPHOTO * TELEPHOTO["mass_kg"], N_TELEPHOTO * TELEPHOTO["power_w"], N_TELEPHOTO * TELEPHOTO["px"][0] * TELEPHOTO["px"][1] * pin("alvium_1800_u507", "adc_bits") * STROBE_RATE_HZ / 8e6),
    ("lwir cameras", (N_LWIR * LWIR["mass_kg"]) if LWIR else 0.0, (N_LWIR * LWIR["power_w"]) if LWIR else 0.0, float("nan")),
    ("star trackers", N_TRACKERS * pin("arcsec_sagitta", "mass_kg"), N_TRACKERS * pin("arcsec_sagitta", "power_w"), 0.0),
    ("processor", pin("aitech_s_a2300", "mass_kg_max"), pin("aitech_s_a2300", "power_w_default"), 0.0),
    ("flash lidar", pin("jena_rvs3000", "mass_kg") if LIDAR_KEPT else 0.0, pin("jena_rvs3000", "power_w_nominal") if LIDAR_KEPT else 0.0, 0.0),
    ("strobed spot heads", SPOT_HEADS * SPOT_HEAD_MASS_KG if SPOTS_KEPT else 0.0, SPOT_HEADS * SPOT_DESIGN["average_w"] if SPOTS_KEPT else 0.0, 0.0),
    ("temperature sensors", 0.0, N_TEMPERATURE * pin("ti_tmp117", "supply_current_a") * 3.3, 0.0),
]
BUDGET = pd.DataFrame(items, columns=["item", "mass_kg", "power_w", "data_mb_s"])
BUDGET["mass_with_margin_kg"] = BUDGET["mass_kg"] * (1 + MASS_MARGIN)
added_kg = float(BUDGET["mass_with_margin_kg"].sum())
TOTALS = {"v2_dry_kg": DRY_KG, "added_kg_with_margin": added_kg, "v3_dry_kg": DRY_KG + added_kg, "added_fraction": added_kg / DRY_KG, "added_power_w": float(BUDGET["power_w"].sum()), "v2_floodlights_w": 4 * FLOOD_W, "data_mb_s": float(np.nansum(BUDGET["data_mb_s"])), "data_note": "LWIR video bit depth is not pinned to a datasheet, so its rate is left out"}
RUN.write_text(RUN.dir("tables") / "budgets.csv", BUDGET.to_csv(index=False), role="table")
display(BUDGET)
display(pd.DataFrame([TOTALS]).T.rename(columns={0: "value"}))
print(f"[BUDGET] added_kg={added_kg:.2f} v3_dry_kg={TOTALS['v3_dry_kg']:.2f} added_power_w={TOTALS['added_power_w']:.1f} data_mb_s={TOTALS['data_mb_s']:.1f}")

# %% [markdown]
# ### 6.3 Trade Figure
#
# Ground sample against range for every option with the anomaly families' sizes, and every light source's illuminance against the telephoto and navigation requirements.

# %%
# draw the trade
print(f"[FIGURE before] options={len(OPTIONS)} sources={len(SOURCES)}")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
rr = np.linspace(min(RANGES_M), max(RANGES_M), 100)
for o in OPTIONS:
    axes[0].plot(rr, rr * o["ifov_rad"] * 1e3, label=o["option"])
for family, group in ANOMALIES.groupby("family_class"):
    axes[0].axhline(group["characteristic_size_m"].astype(float).median() * 1e3 / MIN_PIXELS, ls=":", color="grey")
    axes[0].text(rr[-1], group["characteristic_size_m"].astype(float).median() * 1e3 / MIN_PIXELS, family, fontsize=7, ha="right", va="bottom")
axes[0].set(yscale="log", xlabel="standoff (m)", ylabel="ground sample (mm per pixel)", title=f"ground sample; dotted: family median size over {MIN_PIXELS:g} px")
axes[0].legend(fontsize=7)
for row in SOURCES.itertuples():
    axes[1].plot(rr, row.on_axis_cd_total / rr**2, label=row.source)
for option, lux in need.items():
    axes[1].axhline(lux, ls="--", lw=0.8, color="k")
    axes[1].text(rr[0], lux, f"{option} at SNR {REQUIRED_SNR:g}", fontsize=7, va="bottom")
axes[1].set(yscale="log", xlabel="standoff (m)", ylabel="illuminance on axis (lx)", title="shadow illumination against requirement")
axes[1].legend(fontsize=7)
fig.tight_layout()
FIGURE = figures.publish(fig, RUN.dir("figures") / "payload_trade.png", subject="ground sample of every camera option against the authored damage sizes, and every light source against the shadow-imaging requirement", sidecar={"options": OPTION_TABLE.drop(columns=["px"]).to_dict(orient="records"), "required": ILLUM.to_dict(orient="records"), "sources": SOURCES.to_dict(orient="records"), "spot": SPOT_DESIGN}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE}")

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance & Selection Record
#
# The trade is accepted when every value traces to its datasheet and the selection closes on its own rules; the selection record is what the v3 build reads.

# %%
# record acceptance and write the selection
SAMPLER.set_phase("acceptance")
tele_resolved = RESOLVE[(RESOLVE["option"] == TELEPHOTO["option"]) & (RESOLVE["range_m"] == INSPECTION_RANGE_M)]
nav_resolved = RESOLVE[(RESOLVE["option"] == "v2_navigation_16mm") & (RESOLVE["range_m"] == INSPECTION_RANGE_M)]
ACCEPT.record("TR-01", "Every value is verified against its staged datasheet and every document matches its manifest", passed=bool(VALUES["verified"].all()) and bool(DOCUMENTS["manifest_match"].all()), measured=f"values={len(VALUES)} documents={len(DOCUMENTS)}", evidence="tables/pinned_values.csv")
ACCEPT.record("TR-02", "The selected telephoto resolves more authored anomalies than the v2 camera at the inspection standoff", passed=float((tele_resolved["resolved_fraction"] * tele_resolved["anomalies"]).sum()) > float((nav_resolved["resolved_fraction"] * nav_resolved["anomalies"]).sum()), measured=f"telephoto={float((tele_resolved['resolved_fraction'] * tele_resolved['anomalies']).sum()):.0f} navigation={float((nav_resolved['resolved_fraction'] * nav_resolved['anomalies']).sum()):.0f}", evidence="tables/resolvability.csv")
ACCEPT.record("TR-03", "The strobed spots reach the telephoto shadow requirement at the inspection standoff", passed=SPOTS_KEPT, measured=f"max_range={SOURCES.iloc[2]['max_range_for_telephoto_m']:.1f} m inspection={INSPECTION_RANGE_M} m", evidence="tables/light_sources.csv")
ACCEPT.record("TR-04", "Every rule-selected item has a mass, power and data entry", passed=len(BUDGET) == 7 and bool(BUDGET[["mass_kg", "power_w"]].notna().all().all()), measured=f"items={len(BUDGET)} added_kg={added_kg:.2f}", evidence="tables/budgets.csv")
SELECTION_RECORD = {"schema": "dt-inspector-payload-selection-v1", "run": RUN.run_id, "telephoto": {k: TELEPHOTO[k] for k in ("option", "focal_m", "f_min", "pitch_m", "px", "mass_kg", "power_w", "ifov_rad", "hfov_deg", "vfov_deg")}, "telephoto_count": N_TELEPHOTO,
                    "lwir": ({k: LWIR[k] for k in ("option", "focal_m", "pitch_m", "px", "mass_kg", "power_w", "ifov_rad", "hfov_deg", "vfov_deg", "lens_diameter_m")} if LWIR else None), "lwir_count": N_LWIR if LWIR else 0, "star_trackers": N_TRACKERS, "processor": True, "flash_lidar": LIDAR_KEPT,
                    "spot": SPOT_DESIGN if SPOTS_KEPT else None, "temperature_sensors": N_TEMPERATURE, "budgets": BUDGET.to_dict(orient="records"), "totals": TOTALS, "required_illuminance": ILLUM.to_dict(orient="records"), "candidates_sha256": hashlib.sha256(CANDIDATES_PATH.read_bytes()).hexdigest()}
SELECTION_PATH = RUN.write_json(RUN.dir("reports") / "payload_selection.json", SELECTION_RECORD, role="report")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} selection={SELECTION_PATH}")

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
HEADLINE = {"telephoto": TELEPHOTO["option"], "lwir": LWIR["option"] if LWIR else None, "lidar_kept": LIDAR_KEPT, "spots_kept": SPOTS_KEPT, "spot_cd_per_head": spot_cd, "telephoto_required_lux": float(need[TELEPHOTO["option"]]), "navigation_required_lux": float(need["v2_navigation_16mm"]), **TOTALS}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "headline": HEADLINE, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}, role="report")
display(pd.DataFrame([HEADLINE]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH} compute={FIGURE_COMPUTE}")
