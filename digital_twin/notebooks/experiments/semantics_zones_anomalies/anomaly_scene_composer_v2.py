# %% [markdown]
# # 1. Anomaly Scene Composer
# Turn a physics damage field into an isolated, true-scale damage layer over the pinned published target, shade every damage class with a layered MDL material whose angle-dependent reflectance comes from measured n,k by the Fresnel equations, compose the scene with its truth, cameras and confounder lighting presets, render healthy and damaged with RTX path tracing at the inspector's ranges, pass the frames through the inspector's camera and range models, and measure per capture and per channel what can be observed.
#
# ## Contents
# - [1. Anomaly Scene Composer](#1-anomaly-scene-composer)
# - [2. Setup & Pins](#2-setup--pins)
# - [3. Physics Damage Fields](#3-physics-damage-fields)
# - [4. Host, Site & Damage Layer](#4-host-site--damage-layer)
# - [5. Scene Composition](#5-scene-composition)
# - [6. Target Swap Records](#6-target-swap-records)
# - [7. Validation Renders](#7-validation-renders)
# - [8. Observability](#8-observability)
# - [9. Packaging](#9-packaging)
# - [10. Results & Compute](#10-results--compute)
#
# **Goal:** the second composer for `digital_twin/jwst_anomaly_scenes` (cards G1-24 and G1-12S), exercised on the approved CP1b crater under decisions D-apmc5-346 to D-apmc5-349.
# **Deliverables:** one JWST single-anomaly scene with its damage layer, layered MDL materials and their flat-patch Fresnel proof, truth with per-capture and per-channel observability and the sunshield extent deviation, confounder lighting renders, camera-model and range-channel captures, a rim-ripple diagnosis, `REPRODUCE.json` and manifest; a micrometre writer exercise; Roman host-resolution and not-applicable records.
# **Acceptance:** the rebuilt damage field matches the CP1b table, the damage layer and its material layer change nothing outside the damage subtree except the declared host holes, the rendered flat patches follow the Fresnel reflectance of the same n,k at normal and grazing incidence, every truth record validates, every capture pair is matched, observability is measured from each capture, and the scene folder names no private path.
#
# The crater in this run is CP1b test content, not pack content: production scenes wait for the gated crater ladder, CP2, the MLI gate and the owner's CP4 and CP5b approvals.

# %% [markdown]
# ## 2. Setup & Pins
# Load the libraries, read every knob with its default, assert the scheduled GPU and resolve each published input by its pinned `versions/<version>` path.

# %% [markdown]
# ### 2.1 Imports
# Load the libraries this experiment uses, each with its role.

# %%
# Load the libraries this experiment uses, each with its role.
import csv  # raw manifest and footprint rows
import hashlib  # input digests
import importlib.metadata  # installed package versions
import json  # records and capture sidecars
import os  # documented run parameters
import shutil  # copy measured masks into the scene folder
import subprocess  # git identity, device query and the background GPU probe
import sys  # interpreter version
import time  # stamps and elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU arrays for the damage fields, site search and capture measurement
import jsonschema  # truth record validation
import matplotlib.pyplot as plt  # field, profile, pair and compute figures
import numpy as np  # host bridging of USD arrays
import pandas as pd  # tables
import psutil  # host resources
import yaml  # configuration files
from IPython.display import display  # tables in the executed notebook
from pxr import Sdf, Usd, UsdGeom  # composition and layer inspection
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
import dtlib  # the package this notebook runs from
from dtlib import abeles_ref  # independent characteristic-matrix reflectance the flat-patch proof is scored against
from dtlib import anomaly_scene as scene_lib  # scene pins, host resolution, cameras, roots, truth and packaging
from dtlib import coating_mdl  # oblique Fresnel curves, the layered MDL module, its material layer and the flat-patch proof
from dtlib import container  # Kit capture steps inside this allocation
from dtlib import relief_filter  # kernel-scale low-pass of the SPH relief
from dtlib import review_panel  # CP4 render-settings check, cited references, panel and observability table
from dtlib import ripple_check  # rim-ripple diagnosis against shells and map cells
from dtlib import sensor_model  # inspector camera noise and range channel
from dtlib import thinfilm  # complex indices and CIE integration
from dtlib import damage_layer as dl  # damage fields, micro-mesh layers and isolation checks
from dtlib import fault_registry  # registry validation
from dtlib import spectral  # CIE tables
from dtlib import sph_crater as sc  # CP1b material lists and laboratory inputs
from dtlib import telemetry  # background compute sampler
from programs.anomaly_surface import world_triangles  # scene triangles for line of sight
from programs.anomaly_visibility import measure_pair  # matched-pair observability
from programs.fault_inject import bound_material_name, selected_meshes  # host material family names and meshes by semantic class

print(f"[composer imports] python={sys.version.split()[0]} numpy={np.__version__} cupy={cp.__version__} pandas={pd.__version__} jsonschema={importlib.metadata.version('jsonschema')}", flush=True)
print(f"[composer imports] dtlib={Path(dtlib.__file__).parent} damage_layer={dl.__file__} anomaly_scene={scene_lib.__file__} usd_layer_api={Sdf.Layer.__module__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob comes from the environment with its documented default; the seed is the project seed, and each anomaly draws from the seed plus its global anomaly id.

# %%
# Resolve the run parameters, assert the GPU and start the compute sampler.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent
STUDY, EXPERIMENT = "semantics_zones_anomalies", "anomaly_scene_composer_v2"
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
TARGET = os.environ.get("DT_TARGET", "jwst")
SWAP_TARGET = os.environ.get("DT_SCENES_SWAP_TARGET", "roman")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
CP1B_ATTEMPT = Path(os.environ["DT_CP1B_ATTEMPT"]).resolve()
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"]).resolve()
MATERIALS_ATTEMPT = Path(os.environ["DT_SPH_MATERIALS_ATTEMPT"]).resolve()
ASSETS_ROOT = Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets"))
CURRENT_CSV = ASSETS_ROOT / "CURRENT.csv"
RAW_MANIFEST = Path(os.environ.get("DT_RAW_MANIFEST", "/data/shared/raw/manifest.csv"))
CIE_DIR = Path(os.environ.get("DT_CIE_DIR", str(PACKAGE_ROOT / "data/cie")))
CIE_CMF = CIE_DIR / os.environ.get("DT_CIE_CMF", "CIE_xyz_1931_2deg.csv")
CIE_ILLUMINANT = CIE_DIR / os.environ.get("DT_CIE_ILLUMINANT", "CIE_std_illum_D65.csv")
RENDER_PRESETS = os.environ.get("DT_SCENES_RENDER_PRESETS", "confounders" if RUN_MODE == "test" else "all")
ANGLE_SAMPLES = int(os.environ.get("DT_SCENES_MDL_ANGLE_SAMPLES", "91"))  # curve samples over 0 to 90 degrees; 91 puts one per degree
MDL_MODULE = os.environ.get("DT_SCENES_MDL_MODULE", "damage_classes_v2")
FRESNEL_ANGLES_DEG = [float(v) for v in os.environ.get("DT_FRESNEL_VIEW_ANGLES_DEG", "0,45,60,75,80,85").split(",")]
FRESNEL_DISTANCE_M = float(os.environ.get("DT_FRESNEL_DISTANCE_M", "40"))
FRESNEL_TILE_M = float(os.environ.get("DT_FRESNEL_TILE_M", "1.0"))
FRESNEL_GAP_M = float(os.environ.get("DT_FRESNEL_GAP_M", "0.2"))
FRESNEL_DOME_INTENSITY = float(os.environ.get("DT_FRESNEL_DOME_INTENSITY", "1.0"))
FRESNEL_ROI_PX = int(os.environ.get("DT_FRESNEL_ROI_PX", "4"))
FRESNEL_TOLERANCE = float(os.environ.get("DT_FRESNEL_TOLERANCE", "0.02"))  # absolute reflectance per channel; design acceptance for the CP4 proof
RIPPLE_CELL_FACTORS = [float(v) for v in os.environ.get("DT_RIPPLE_CELL_FACTORS", "0.5,0.75,1,1.5,2").split(",")]
RELIEF_FILTER = os.environ.get("DT_RELIEF_FILTER", "off")  # off, on, or auto (apply when the ripple keeps its wavelength in metres as the map cell changes)
RIPPLE_REFERENCE_RENDER = os.environ.get("DT_RIPPLE_REFERENCE_RENDER", "")  # an earlier attempt's render folder whose diagnostic view shows the unfiltered rim
RIPPLE_MESH_VARIANTS = [(float(f), int(o)) for f, o in (pair.split(":") for pair in os.environ.get("DT_RIPPLE_MESH_VARIANTS", "1.0:1,0.5:1,1.0:3").split(","))]  # mesh cell fraction : map spline order
RIPPLE_DISTANCE_MULTIPLES = [float(v) for v in os.environ.get("DT_RIPPLE_DISTANCE_MULTIPLES", "1.5,3.0").split(",")]  # diagnostic ranges over the near plane, one lens, so the pixel footprint scales with range
RIPPLE_CONVERGENCE_KIND = os.environ.get("DT_RIPPLE_CONVERGENCE_KIND", "test")  # CP1b scenario kind whose resolutions form the convergence set
RIPPLE_CONV_TREND_H = [float(v) for v in os.environ.get("DT_RIPPLE_CONV_TREND_H", "2,6").split(",")]  # trend widths in smoothing lengths: the diagnosis trend and the wide band-check trend
RIPPLE_CONV_CUTOFF_TREND_H = float(os.environ.get("DT_RIPPLE_CONV_CUTOFF_TREND_H", "2"))  # the trend whose fixed-metre frame sets the relief cutoff, the same width the diagnosis uses
RIPPLE_CONV_BANDS = int(os.environ.get("DT_RIPPLE_CONV_BANDS", "4"))  # log-spaced bands across the common band of each resolution pair
RIPPLE_CONV_TOP = int(os.environ.get("DT_RIPPLE_CONV_TOP", "3"))  # periodogram peaks listed per resolution and frame
RIPPLE_CONV_AMP_TOL = os.environ.get("DT_RIPPLE_CONV_AMP_TOL", "rim_height")  # band agreement tolerance: a fraction, or rim_height for the rim-height change between the two finest runs
RIPPLE_BAND_TREND_H = [float(v) for v in os.environ.get("DT_RIPPLE_BAND_TREND_H", "2,6").split(",")]  # trend widths for the rendered band-edge check
EXPOSURE_STOPS = [float(v) for v in os.environ.get("DT_SCENES_EXPOSURE_STOPS", "-1,0,1").split(",")]  # design assumption: one stop either side of the sheet exposure, inside the 1/34 s frame period
RANGE_SAMPLES = int(os.environ.get("DT_RANGE_SAMPLES", "1"))  # range returns per capture
RANGE_DETECT_SIGMA = float(os.environ.get("DT_RANGE_DETECT_SIGMA", "3"))  # design assumption: a change is observable beyond three standard errors
SUNSHIELD_CLASS = os.environ.get("DT_SUNSHIELD_CLASS", "sunshield_membrane")
LWIR_INPUT = os.environ.get("DT_SCENES_LWIR_INPUT", "")  # D-apmc5-349 hook: lane L7 supplies the LWIR frames; recorded, not consumed
DIAGNOSTIC_NEAR_MULTIPLE = float(os.environ.get("DT_SCENES_DIAGNOSTIC_NEAR_MULTIPLE", "1.5"))
DIAGNOSTIC_TARGET_PX = float(os.environ.get("DT_SCENES_DIAGNOSTIC_TARGET_PX", "256"))
OCCLUSION_TOLERANCE_M = float(os.environ.get("DT_SCENES_OCCLUSION_TOLERANCE_M", "0.01"))
PROBE_S = float(os.environ.get("DT_SCENES_PROBE_S", "120"))
MEMBER_ID = os.environ.get("DT_COMPOSER_MEMBER_ID", "")  # global id composed as the single scene member; empty keeps the config scene_member flags
CAPTURE_HEARTBEAT_S = float(os.environ.get("DT_SCENES_CAPTURE_HEARTBEAT_S", "30"))
FIGURE_CROP_PX = int(os.environ.get("DT_SCENES_FIGURE_CROP_PX", "48"))
POLL_S = float(os.environ.get("DT_SCENES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_SCENES_EXPECTED_GPUS", "1"))
CP4_VIEWS = os.environ.get("DT_CP4_VIEWS", "closeup,survey").split(",")  # inspector-range views the CP4 panel shows
CP4_REFERENCE_IMAGES = os.environ.get("DT_CP4_REFERENCE_IMAGES", "heaney_2010__sem_latex_iron.png,heaney_2010__spm_iron.png,jdox_maz__c3_wavefront.png").split(",")  # images of the sources attempt shown beside the renders
CP4_CROP_PX = int(os.environ.get("DT_CP4_CROP_PX", "16"))  # half-width of each CP4 render crop, small enough that single pixels read
CP4_FIGURE_DPI = int(os.environ.get("DT_CP4_FIGURE_DPI", "110"))
CONVERTER = PACKAGE_ROOT / "tools/miluph_h5_to_npz.py"
if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
if RENDER_PRESETS not in {"family", "confounders", "all"}:
    raise ValueError(f"DT_SCENES_RENDER_PRESETS must be family, confounders or all, received {RENDER_PRESETS!r}")
if RELIEF_FILTER not in {"off", "on", "auto"}:
    raise ValueError(f"DT_RELIEF_FILTER must be off, on or auto, received {RELIEF_FILTER!r}")
if 0.0 not in EXPOSURE_STOPS:
    raise ValueError(f"DT_SCENES_EXPOSURE_STOPS must include the sheet exposure 0, received {EXPOSURE_STOPS}")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("geometry, capture and measurement require the notebook kernel inside a Slurm GPU allocation")
if not str(Path(dl.__file__).resolve()).startswith(str(PACKAGE_ROOT)):
    raise RuntimeError(f"damage_layer resolves outside the package root {PACKAGE_ROOT}: {dl.__file__}")
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"detected {devices} CUDA devices, expected DT_SCENES_EXPECTED_GPUS={EXPECTED_GPUS}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
GPU_UUID = smi.split(",")[0].strip()
budget = subprocess.run(["jwst-gpu-budget"], capture_output=True, text=True).stdout.strip()
print(f"[composer GPU] job={os.environ['SLURM_JOB_ID']} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
print(f"[composer GPU budget] {' | '.join(budget.splitlines())}", flush=True)
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
SCENES, WRITER, SWAP, TABLES, FIGURES, PROBE, FRESNEL = (OUTPUT_ROOT / name for name in ("scenes", "writer_exercise", "swap", "tables", "figures", "probe", "fresnel_check"))
for folder in tqdm((SCENES, WRITER, SWAP, TABLES, FIGURES, PROBE, FRESNEL), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
sampler = telemetry.Sampler(interval_s=POLL_S, device_uuid=GPU_UUID).start()
sampler.set_phase("pins")
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "."], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
print(f"[composer params] mode={RUN_MODE} target={TARGET} swap={SWAP_TARGET} seed={SEED} render_presets={RENDER_PRESETS} attempt={ATTEMPT_ROOT.name} commit={commit} dirty={bool(dirty)}", flush=True)
print(f"[composer params] cp1b={CP1B_ATTEMPT.name} sources={SOURCES_ATTEMPT.name} materials={MATERIALS_ATTEMPT.name} diagnostic_near_multiple={DIAGNOSTIC_NEAR_MULTIPLE} diagnostic_px={DIAGNOSTIC_TARGET_PX} cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)
print(f"[composer params cp4] views={CP4_VIEWS} references={CP4_REFERENCE_IMAGES} crop_px={CP4_CROP_PX} dpi={CP4_FIGURE_DPI}", flush=True)
print(f"[composer params v2] mdl_module={MDL_MODULE} angle_samples={ANGLE_SAMPLES} fresnel_angles_deg={FRESNEL_ANGLES_DEG} fresnel_distance_m={FRESNEL_DISTANCE_M} fresnel_tolerance={FRESNEL_TOLERANCE} ripple_cell_factors={RIPPLE_CELL_FACTORS} relief_filter={RELIEF_FILTER} exposure_stops={EXPOSURE_STOPS} range_samples={RANGE_SAMPLES} range_detect_sigma={RANGE_DETECT_SIGMA} lwir_input={LWIR_INPUT or 'none'} ripple_mesh_variants={RIPPLE_MESH_VARIANTS} ripple_distance_multiples={RIPPLE_DISTANCE_MULTIPLES}", flush=True)

# %% [markdown]
# ### 2.3 Configuration & Registry
# Load the target configuration and validate its fault registry; the registry supplies the host family, substrate, capture view, lighting preset and confounders.

# %%
# Load the target configuration and validate the target registry.
def sha256_file(path: Path) -> str:
    """Digest of one input file."""
    return scene_lib.sha256_file(path)


config = scene_lib.load_target_config(PACKAGE_ROOT, TARGET)
REGISTRY_PATH = PACKAGE_ROOT / config["fault_registry"]
registry = fault_registry.load(REGISTRY_PATH)
report = fault_registry.validate(registry, PACKAGE_ROOT)
for problem in tqdm(report["problems"], desc='anomaly_scene_composer_v2: Load the target configuration and', leave=False):
    print(f"[composer registry problem] {problem}", flush=True)
if report["problems"]:
    raise RuntimeError(f"fault registry {REGISTRY_PATH} has {len(report['problems'])} problems")
truth_schema = json.loads((PACKAGE_ROOT / config["truth_schema"]).read_text(encoding="utf-8"))
print(f"[composer config] path={config['_path']} sha256={config['_sha256'][:12]} records={len(config['test_records'])} publishes={config['publishes']}", flush=True)
print(f"[composer registry] target={registry['target']} status={registry['status']} visual={list(registry['families']['visual'])} registry_scene={registry['target_scene']} truth_field={registry['truth_access']['register_field']}", flush=True)

# %% [markdown]
# ### 2.4 Pinned Scene, Camera & Ranges
# Resolve the scene and the inspector camera at their `versions/<version>` paths with their manifest digests, read the camera model and the inspector ranges, and report whether each pin is still the published current version.

# %%
# Resolve the pins, the camera model, the ranges and the family's published capture preset.
scene_pin = scene_lib.resolve_pin(config["scene_pin"], ASSETS_ROOT, CURRENT_CSV)
camera_pin = scene_lib.resolve_pin(config["inspector_camera"], ASSETS_ROOT, CURRENT_CSV)
for pin in tqdm((scene_pin, camera_pin), desc='anomaly_scene_composer_v2: Resolve the pins, the camera mode', leave=False):
    print(f"[composer pin] {pin['deliverable']}@{pin['version']} path={pin['versions_path']} manifest_sha256={pin['manifest_sha256'][:12]} current={pin['current_version']} pin_is_current={pin['pin_is_current']} file_sha256={pin['file_sha256'][:12]}", flush=True)
if registry["target_scene"]["version"] != scene_pin["version"]:
    print(f"[composer pin] the registry pins {registry['target_scene']} while the scene configuration pins {scene_pin['version']}; the composer uses the configuration pin", flush=True)
TARGET_STAGE = Path(scene_pin["file"])
model = scene_lib.camera_model(Path(camera_pin["file"]))
ranges = scene_lib.footprint_ranges(PACKAGE_ROOT / config["footprint_table"], config["ranges"])
spec = yaml.safe_load((PACKAGE_ROOT / config["inspector_spec"]).read_text(encoding="utf-8"))
RESOLVABLE_PX = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", str(spec["observability"]["resolvable_pixels"]["value"])))
footprint_rows = list(csv.DictReader((PACKAGE_ROOT / config["footprint_table"]).open(encoding="utf-8", newline="")))
if abs(model["ifov_rad"] - float(footprint_rows[0]["ifov_rad"])) > 1e-12:
    raise RuntimeError(f"camera IFOV {model['ifov_rad']} differs from the footprint table {footprint_rows[0]['ifov_rad']}")
print(f"[composer camera] {model['width']}x{model['height']} pitch_m={model['pixel_pitch_m']} focal_mm={model['focal_length_mm']} fx_px={model['fx_px']:.2f} ifov_rad={model['ifov_rad']:.6g} resolvable_px={RESOLVABLE_PX}", flush=True)
for role, row in ranges.items():
    print(f"[composer range] role={role} quantity={row['quantity']} range_m={row['range_m']} resolvable_m={row['resolvable_m']}", flush=True)
display(pd.DataFrame([{"role": role, **{k: row[k] for k in ("quantity", "range_m", "footprint_m", "resolvable_m")}} for role, row in ranges.items()]))

# %% [markdown]
# ### 2.5 Measured Inputs
# Check every optical-constant table against the shared raw manifest and the CIE tables against the team cache manifest before any material is derived from them.

# %%
# Verify the measured tables and CIE inputs by digest.
raw_rows = {row["relpath"]: row for row in csv.DictReader(RAW_MANIFEST.open(encoding="utf-8", newline=""))}


def checked_table(path: Path) -> dict:
    """The raw-manifest row of one optical-constant table after its digest is verified."""
    row = raw_rows.get(str(Path(path).relative_to(RAW_MANIFEST.parent)))
    digest = sha256_file(path)
    if row is None or row["sha256"] != digest:
        raise RuntimeError(f"optical constants differ from {RAW_MANIFEST}: {path}")
    print(f"[composer measured input] table={Path(path).name} url={row['source_url']} retrieved={row['retrieved_at_utc']} sha256={digest[:12]}", flush=True)
    return {"table": Path(path).name, "sha256": digest, "source_url": row["source_url"], "retrieved_at_utc": row["retrieved_at_utc"]}


cie_manifest = json.loads((CIE_DIR / "manifest.json").read_text(encoding="utf-8"))
for cie_path in (CIE_CMF, CIE_ILLUMINANT):
    if cie_manifest.get(cie_path.name, {}).get("sha256") != sha256_file(cie_path):
        raise RuntimeError(f"CIE table differs from {CIE_DIR / 'manifest.json'}: {cie_path}")
cmf, illuminant = spectral.load_cmf(CIE_CMF), spectral.load_illuminant(CIE_ILLUMINANT)
print(f"[composer CIE] cmf={CIE_CMF.name} illuminant={CIE_ILLUMINANT.name} rows={len(cmf)},{len(illuminant)}", flush=True)
cp4_references = review_panel.reference_rows(SOURCES_ATTEMPT, CP4_REFERENCE_IMAGES)
cp4_envelope = review_panel.laboratory_energy_envelope(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
for ref in tqdm(cp4_references, desc='anomaly_scene_composer_v2: Verify the measured tables and CI', leave=False):
    print(f"[composer cp4 reference] image={ref['image']} source={ref['source_id']} page={ref['page']} licence={ref['licence']} sha256={ref['sha256'][:12]}", flush=True)
print(f"[composer cp4 laboratory envelope] source={cp4_envelope['source_id']} energy_j={cp4_envelope['energy_min_j']:.3g}..{cp4_envelope['energy_max_j']:.3g} facts={[f['fact'] for f in cp4_envelope['facts']]}", flush=True)

# %% [markdown]
# ## 3. Physics Damage Fields
# Rebuild each record's surface displacement map from the CP1b run's first and last dumps with the run's own functions, check it against the run's metrics table within one map cell, and classify every cell into a damage layer. Each metric reports whether it reproduces exactly; one that does not is a finding about the table, not a tuned tolerance.

# %% [markdown]
# ### 3.1 Run Of Record
# Read the CP1b attempt record and its scenario and metrics tables; the attempt is named by the run, never by configuration.

# %%
# Load the CP1b attempt and the tables the records name.
cp1b = json.loads((CP1B_ATTEMPT / "attempt.json").read_text(encoding="utf-8"))
if cp1b["experiment"] != "sph_crater_cp1b":
    raise RuntimeError(f"{CP1B_ATTEMPT} is a {cp1b['experiment']} attempt, not sph_crater_cp1b")
SEALED_CP1B = Path("/data/groups/digital_twin/records/runs") / STUDY / cp1b["attempt_id"]
cp1b_summary = json.loads((CP1B_ATTEMPT / "outputs/run_summary.json").read_text(encoding="utf-8"))
physics_records = [record for record in config["test_records"] if record.get("physics")]
if MEMBER_ID:
    physics_records = [{**record, "scene_member": record["global_anomaly_id"] == int(MEMBER_ID)} for record in physics_records]
print(f"[composer members] member_id={MEMBER_ID or 'config'} records={[(r['global_anomaly_id'], r['physics']['case'], r['scene_member']) for r in physics_records]}", flush=True)
tables = {}
for record in tqdm(physics_records, desc="physics tables"):
    physics = record["physics"]
    for key in ("metrics_table", "scenarios_table"):
        path = CP1B_ATTEMPT / physics[key]
        tables[str(path)] = {"frame": pd.read_csv(path), "sha256": sha256_file(path)}
print(f"[composer CP1b] attempt={cp1b['attempt_id']} commit={cp1b['source']['commit'][:12]} gates={cp1b_summary['gates_passed']}/{cp1b_summary['gates']} sealed={(SEALED_CP1B / 'seal.json').is_file()} records={[r['physics']['case'] for r in physics_records]}", flush=True)

# %% [markdown]
# ### 3.2 Field Reconstruction
# A coated run classifies each cell by the particle forming its surface and that particle's displacement against the laboratory film thickness. The bare C3 run classifies by excavation against the flight film thickness the target configuration cites.

# %%
# Rebuild and classify every damage field on the GPU.
sampler.set_phase("fields")
coating_cfg = config["coating_thickness"]
optics_v2 = yaml.safe_load((PACKAGE_ROOT / coating_cfg["path"]).read_text(encoding="utf-8"))
flight_thickness_m = float(optics_v2["families"][coating_cfg["family"]][coating_cfg["key"]]["value"]) * {"nm": 1e-9}[coating_cfg["unit"]]
crater_profile = sc.crater_profile(SOURCES_ATTEMPT, MATERIALS_ATTEMPT)
lab, flight, steinberg = sc.read_crater_inputs(SOURCES_ATTEMPT, MATERIALS_ATTEMPT, crater_profile)
lab_thickness_m = (lab["oxide_nm"] + lab["gold_nm"]) * 1e-9
print(f"[composer fields] flight coating {flight_thickness_m:.3g} m from {coating_cfg['path']}; laboratory stack {lab_thickness_m:.3g} m (oxide {lab['oxide_nm']} nm, gold {lab['gold_nm']} nm)", flush=True)
material_lists = {"test": crater_profile["test_materials"], "c3": crater_profile["flight_materials"]}
print(f"[composer fields] {crater_profile['target']} damage profile materials test={material_lists['test']} c3={material_lists['c3']}", flush=True)
fields, field_rows = {}, []
for record in tqdm(physics_records, desc="damage fields"):
    physics = record["physics"]
    scenarios = tables[str(CP1B_ATTEMPT / physics["scenarios_table"])]["frame"]
    metrics = tables[str(CP1B_ATTEMPT / physics["metrics_table"])]["frame"]
    scenario = scenarios.loc[scenarios.name == physics["case"]].iloc[0].to_dict()
    metrics_row = metrics.loc[metrics.name == physics["case"]].iloc[0].to_dict()
    thickness = lab_thickness_m if physics["rule"] == "coating_particles" else flight_thickness_m
    case_started = time.perf_counter()
    print(f"[composer field start] id={record['global_anomaly_id']} case={physics['case']} kind={scenario['kind']} rule={physics['rule']} thickness_m={thickness:.3g} extent_m={metrics_row['extent']:.4g} cell_m={metrics_row['cell']:.4g}", flush=True)
    field = dl.field_from_sph(CP1B_ATTEMPT / "outputs/runs" / physics["case"], CONVERTER, scenario, metrics_row, material_lists[scenario["kind"]], physics["substrate"], physics["coating"], thickness, physics["rule"])
    field.provenance.update(attempt_id=cp1b["attempt_id"], case=physics["case"], scenario=scenario, metrics_table=physics["metrics_table"], metrics_table_sha256=tables[str(CP1B_ATTEMPT / physics["metrics_table"])]["sha256"])
    fields[record["global_anomaly_id"]] = field
    worst = max(row["relative_error"] for row in field.metrics["repro_check"].values())
    worst_cells = max(abs(row["difference_cells"]) for row in field.metrics["repro_check"].values())
    exact = sorted(key for key, row in field.metrics["repro_check"].items() if row["exact"])
    field_rows.append({"global_anomaly_id": record["global_anomaly_id"], "case": physics["case"], "rule": physics["rule"], "map_cells": field.size, "cell_m": field.cell_m, "extent_m": field.extent_m,
                       "depth_m": field.metrics["depth"], "level_diameter_m": field.metrics["diameter_at_level"], "relief_diameter_m": field.metrics["relief_diameter_m"], "damage_diameter_m": field.metrics["damage_diameter_m"],
                       "outer_level_m": field.metrics["outer_level_m"], "repro_max_relative_error": worst, "repro_max_cells": worst_cells, "repro_exact": ",".join(exact), **{f"cells_{k}": v for k, v in field.metrics["class_cells"].items()}})
    print(f"[composer field done] id={record['global_anomaly_id']} case={physics['case']} repro_max_relative_error={worst:.2e} repro_max_cells={worst_cells:.3f} exact={exact} damage_d_m={field.metrics['damage_diameter_m']:.4g} elapsed_s={time.perf_counter() - case_started:.1f}", flush=True)
field_table = pd.DataFrame(field_rows)
field_table.to_csv(TABLES / "damage_fields.csv", index=False)
display(field_table)

# %% [markdown]
# ### 3.3 Field Views
# Show each field's displacement map, layer class map and radial profile. The figure's sidecar carries the numbers it shows.

# %%
# Draw the damage fields with a sidecar.
print(f"[composer figure] damage fields for {len(fields)} records", flush=True)
palette = np.array([[0.85, 0.65, 0.13], [0.95, 0.85, 0.4], [0.55, 0.55, 0.6], [0.8, 0.2, 0.2], [0.3, 0.5, 0.9], [0.0, 0.0, 0.0]])
figure, axes = plt.subplots(len(fields), 3, figsize=(15, 4.6 * len(fields)), squeeze=False)
for (gid, field), (ax_h, ax_c, ax_p) in zip(fields.items(), axes, strict=True):
    scale, unit = (1e3, "mm") if field.extent_m > 1e-4 else (1e6, "um")
    ext = field.extent_m * scale
    image = ax_h.imshow(field.height_m.T * scale, origin="lower", extent=(-ext, ext, -ext, ext), cmap="viridis")
    figure.colorbar(image, ax=ax_h, label=f"displacement {unit}")
    ax_h.set_title(f"{field.case} displacement ({unit})")
    ax_c.imshow(palette[np.where(field.layer_class < 0, 5, field.layer_class)].transpose(1, 0, 2), origin="lower", extent=(-ext, ext, -ext, ext))
    ax_c.set_title(f"{field.case} layer classes")
    ax_c.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=palette[i]) for i in range(len(dl.LAYERS))], labels=list(dl.LAYERS), fontsize=7, loc="lower left")
    ax_p.plot(np.asarray(field.metrics["profile_r_m"]) * scale, np.asarray(field.metrics["profile_m"]) * scale, color="#76b900")
    ax_p.axhline(0, color="black", lw=0.6)
    ax_p.axvline(field.metrics["damage_diameter_m"] / 2 * scale, color="#3a3a3a", ls=":", lw=0.8)
    ax_p.set_xlabel(f"radius {unit} (dotted: damage radius)")
    ax_p.set_ylabel(f"mean displacement {unit}")
figure.tight_layout()
figure.savefig(FIGURES / "damage_fields.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "damage_fields.sidecar.json", {"rows": field_table.to_dict(orient="records"), "attempt": cp1b["attempt_id"], "run_id": ATTEMPT_ROOT.name, "classes": list(dl.LAYERS)})
plt.show()
print(f"[composer figure] saved {FIGURES / 'damage_fields.png'} with sidecar", flush=True)

# %% [markdown]
# ### 3.4 Rim-Ripple Diagnosis
# Rebuild the scene member's displacement map from the same dumps at several map cells and fold its radial residual on the shell phase of the graded target. A ripple whose wavelength scales with the cell is a map artefact; one that keeps its wavelength in metres and locks to the shell phase is the particle lattice the target was built from. The initial surface, before any impact, is folded the same way as the lattice-only control.

# %%
# Diagnose the rim ripple of the scene member on the GPU.
sampler.set_phase("ripple")
ripple_started = time.perf_counter()
ripple_record = next(record for record in physics_records if record["scene_member"])
ripple_gid = ripple_record["global_anomaly_id"]
ripple_field = fields[ripple_gid]
ripple_scenario = ripple_field.provenance["scenario"]
ripple_metrics_row = tables[str(CP1B_ATTEMPT / ripple_record["physics"]["metrics_table"])]["frame"].set_index("name").loc[ripple_record["physics"]["case"]].to_dict()
if "rim_diameter" not in ripple_field.metrics:
    raise RuntimeError(f"field {ripple_field.case} carries no rim_diameter metric to centre the rim window on")
rim_radius_m = 0.5 * float(ripple_field.metrics["rim_diameter"])
print(f"[composer ripple start] case={ripple_field.case} dx_m={ripple_scenario['dx']:.4g} r_fine_m={ripple_scenario['r_fine']:.4g} map_extent_m={ripple_field.extent_m:.4g} cell_m={ripple_field.cell_m:.4g} rim_radius_m={rim_radius_m:.4g} factors={RIPPLE_CELL_FACTORS}", flush=True)
ripple = ripple_check.diagnose(CP1B_ATTEMPT / "outputs/runs" / ripple_field.case, CONVERTER, ripple_scenario, ripple_metrics_row, material_lists[ripple_scenario["kind"]], ripple_record["physics"]["substrate"],
                               ripple_record["physics"]["coating"], RIPPLE_CELL_FACTORS, rim_radius_m)
for row in tqdm(ripple["rows"], desc='anomaly_scene_composer_v2: Diagnose the rim ripple of the sc', leave=False):
    print(f"[composer ripple] field={row['field']} cell_factor={row['cell_factor']:g} cell_m={row['cell_m']:.4g} empty={row['empty_cells']} dominant_lambda_m={row['dominant_wavelength_m']:.4g} amp_m={row['dominant_amplitude_m']:.3g} rms_m={row['residual_rms_m']:.3g} rim_shell_amp_m={row['shell_amplitude_rim_m']:.3g} rim_coherence={row['shell_coherence_rim']:.3f}", flush=True)
print(f"[composer ripple] map_inside_uniform_region={ripple['map_inside_uniform_region']} shells_inside_map={ripple['shells_inside_map']} shell_spacing_m={ripple['shell_centroid_spacing_m']:.4g} misfit_follows_cells={ripple['misfit_follows_cells']:.3f} misfit_fixed_in_metres={ripple['misfit_fixed_in_metres']:.3f} rim_corr_initial_lattice={ripple['rim_corr_with_initial_lattice']:.3f} verdict={ripple['verdict']} elapsed_s={time.perf_counter() - ripple_started:.1f}", flush=True)
ripple_table = pd.DataFrame(ripple["rows"])
ripple_table.to_csv(TABLES / "ripple_diagnosis.csv", index=False)
scene_lib.write_json_atomic(TABLES / "ripple_diagnosis.json", {k: v for k, v in ripple.items() if k != "profiles"})
display(ripple_table)

# %% [markdown]
# #### 3.4.1 Resolution Convergence
# Rebuild the relief of the CP1b crater at every resolution of the convergence kind and read its radial residual spectrum in two frames: one scaled with each run's dx and smoothing length h, one fixed in metres with the finest bin and the widest kernel of the set. Numerical content keeps its wavelength in units of dx and does not converge; physical texture keeps its wavelength in metres and its amplitude converges as dx shrinks.

# %%
# Read the relief spectrum of each resolution on the GPU.
sampler.set_phase("ripple_convergence")
conv_started = time.perf_counter()
conv_record = next((r for r in physics_records if fields[r["global_anomaly_id"]].provenance["scenario"]["kind"] == RIPPLE_CONVERGENCE_KIND), None)
if conv_record is None:
    raise RuntimeError(f"no physics record of kind {RIPPLE_CONVERGENCE_KIND!r} names the substrate and coating of the convergence runs")
conv_scenarios = tables[str(CP1B_ATTEMPT / conv_record["physics"]["scenarios_table"])]["frame"]
conv_metrics = tables[str(CP1B_ATTEMPT / conv_record["physics"]["metrics_table"])]["frame"].set_index("name")
conv_rows = conv_scenarios[conv_scenarios.kind == RIPPLE_CONVERGENCE_KIND].sort_values("dx", ascending=False).to_dict(orient="records")
if len(conv_rows) < 3:
    raise RuntimeError(f"the convergence test needs three resolutions of kind {RIPPLE_CONVERGENCE_KIND!r}, the scenarios table holds {len(conv_rows)}")
conv_cases = [{"run_dir": CP1B_ATTEMPT / "outputs/runs" / row["name"], "scenario": row, "metrics_row": conv_metrics.loc[row["name"]].to_dict(), "materials": material_lists[RIPPLE_CONVERGENCE_KIND],
               "substrate": conv_record["physics"]["substrate"], "coating": conv_record["physics"]["coating"]} for row in conv_rows]
print(f"[composer ripple convergence start] kind={RIPPLE_CONVERGENCE_KIND} cases={[c['scenario']['name'] for c in conv_cases]} dx_m={[c['scenario']['dx'] for c in conv_cases]} trend_h={RIPPLE_CONV_TREND_H} top={RIPPLE_CONV_TOP}", flush=True)
convergence = ripple_check.convergence(conv_cases, CONVERTER, RIPPLE_CONV_TREND_H, RIPPLE_CONV_TOP, xp=cp)
for case in tqdm(convergence["cases"], desc='anomaly_scene_composer_v2: Read the relief spectrum of each ', leave=False):
    print(f"[composer ripple convergence h] case={case['case']} dx_m={case['dx_m']:.4g} sml_factor={case['sml_factor']:g} h_nominal_m={case['h_nominal_m']:.4g} h_final_median_m={case['h_final_median_m']:.4g} h_final_p05_p95_m={case['h_final_p05_m']:.4g},{case['h_final_p95_m']:.4g} h_initial_median_m={case['h_initial_median_m']:.4g} depth_m={case['depth_m']:.4g} rim_height_m={case['rim_height_m']:.4g} empty={case['empty_cells']}", flush=True)
for conv_row in convergence["rows"]:
    print(f"[composer ripple convergence peak] case={conv_row['case']} frame={conv_row['frame']} rank={conv_row['rank']} lambda_m={conv_row['wavelength_m']:.4g} lambda_over_dx={conv_row['lambda_over_dx']:.2f} lambda_over_h={conv_row['lambda_over_h']:.3f} amp_m={conv_row['amplitude_m']:.3g} prominence={conv_row['prominence_top_over_next']:.3f} edge_max={conv_row['edge_max']}", flush=True)
for frame, fit in convergence["fits"].items():
    print(f"[composer ripple convergence fit] frame={frame} {json.dumps(fit)}", flush=True)
conv_table = pd.DataFrame(convergence["rows"])
conv_table.to_csv(TABLES / "ripple_convergence.csv", index=False)
scene_lib.write_json_atomic(TABLES / "ripple_convergence.json", {"fits": convergence["fits"], "cases": [{k: v for k, v in c.items() if k != "frames"} for c in convergence["cases"]], "cp1b_attempt": cp1b["attempt_id"]})
print(f"[composer ripple convergence done] rows={len(conv_table)} table={TABLES / 'ripple_convergence.csv'} elapsed_s={time.perf_counter() - conv_started:.1f}", flush=True)
display(conv_table[conv_table["rank"] == 1])

# %% [markdown]
# #### 3.4.2 Convergence Spectra
# Plot each resolution's amplitude spectrum in the fixed-metre frames against wavelength in metres and against wavelength in units of dx, with the smoothing length of each run marked; the axis on which the curves fall together names the content.

# %%
# Draw the convergence spectra on both axes.
print('[anomaly_scene_composer_v2] Draw the convergence spectra on both axes', flush=True)
figure, axes = plt.subplots(2, len(RIPPLE_CONV_TREND_H), figsize=(6 * len(RIPPLE_CONV_TREND_H), 7), squeeze=False)
for col, t in enumerate(RIPPLE_CONV_TREND_H):
    frame = f"physical_t{t:g}"
    for case in convergence["cases"]:
        conv_spec = case["frames"][frame]
        line, = axes[0, col].loglog(conv_spec["lambda_m"] * 1e9, conv_spec["amplitude_m"] * 1e9, lw=0.9, label=case["case"])
        axes[0, col].axvline(case["h_nominal_m"] * 1e9, color=line.get_color(), lw=0.6, ls=":")
        axes[1, col].loglog(conv_spec["lambda_m"] / case["dx_m"], conv_spec["amplitude_m"] * 1e9, lw=0.9, color=line.get_color(), label=case["case"])
    axes[1, col].axvline(convergence["cases"][0]["sml_factor"], color="#3a3a3a", lw=0.6, ls=":")
    axes[0, col].set_title(f"{frame}: collapse corr metres {convergence['fits'][frame]['collapse']['corr_axis_metres']:.2f}, dx {convergence['fits'][frame]['collapse']['corr_axis_dx']:.2f}")
    axes[0, col].set_xlabel("wavelength nm (dotted: h of each run)")
    axes[1, col].set_xlabel("wavelength / dx (dotted: h)")
    for axis in axes[:, col]:
        axis.set_ylabel("residual amplitude nm")
        axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "ripple_convergence.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "ripple_convergence.sidecar.json", {"fits": convergence["fits"], "rows": convergence["rows"], "run_id": ATTEMPT_ROOT.name, "cp1b_attempt": cp1b["attempt_id"]})
plt.show()
print(f"[composer figure] saved {FIGURES / 'ripple_convergence.png'} with sidecar", flush=True)

# %% [markdown]
# #### 3.4.3 Convergence Cutoff
# Split each pair of neighbouring resolutions into log-spaced bands of their common band in metres and find the shortest wavelength above which every band's residual rms agrees within the tolerance; read in smoothing lengths of the coarser run, that edge is the resolution limit the relief filter removes below. The scene member's ripple is numerical when its wavelength sits below that edge.

# %%
# Derive the resolution limit from band agreement between neighbouring resolutions.
by_dx = sorted(convergence["cases"], key=lambda c: c["dx_m"])
finest, second = by_dx[0], by_dx[1]
amp_tol = abs(finest["rim_height_m"] - second["rim_height_m"]) / abs(finest["rim_height_m"]) if RIPPLE_CONV_AMP_TOL == "rim_height" else float(RIPPLE_CONV_AMP_TOL)
depth_tol = abs(finest["depth_m"] - second["depth_m"]) / abs(second["depth_m"])
cut_frame = f"physical_t{RIPPLE_CONV_CUTOFF_TREND_H:g}"
pairs, band_rows = [], []
for coarse, fine in tqdm(zip(by_dx[:0:-1], by_dx[-2::-1], strict=True), desc='anomaly_scene_composer_v2: Derive the resolution limit from ', leave=False):
    bc = ripple_check.band_convergence(coarse["frames"][cut_frame], fine["frames"][cut_frame], amp_tol, RIPPLE_CONV_BANDS)
    pairs.append({"coarse": coarse["case"], "fine": fine["case"], "h_coarse_m": coarse["h_nominal_m"], "converged_above_m": bc["converged_above_m"], "converged_above_h_coarse": bc["converged_above_m"] / coarse["h_nominal_m"]})
    for b in bc["bands"]:
        band_rows.append({"coarse": coarse["case"], "fine": fine["case"], **b, "band_lo_over_h_coarse": b["band_lo_m"] / coarse["h_nominal_m"], "band_hi_over_h_coarse": b["band_hi_m"] / coarse["h_nominal_m"]})
        print(f"[composer ripple band] {coarse['case']}->{fine['case']} band_m={b['band_lo_m']:.4g}-{b['band_hi_m']:.4g} over_h={b['band_lo_m'] / coarse['h_nominal_m']:.2f}-{b['band_hi_m'] / coarse['h_nominal_m']:.2f} rms_coarse_m={b['rms_coarse_m']:.3g} rms_fine_m={b['rms_fine_m']:.3g} ratio={b['ratio_fine_over_coarse']:.3f} agrees={b['agrees']}", flush=True)
finest_pair = pairs[-1]
if not np.isfinite(finest_pair["converged_above_m"]):
    raise RuntimeError(f"no band of {cut_frame} agrees between {finest_pair['coarse']} and {finest_pair['fine']} within {amp_tol:.3f}; the convergence set cannot set a resolution limit")
derived_cutoff_h = finest_pair["converged_above_h_coarse"]
configured_cutoff_h = relief_filter.cutoff_h()
# the edge is only known to one band, so the configured default is judged against the band step at the edge
band_width = derived_cutoff_h * (bc["bands"][1]["band_lo_m"] / bc["bands"][0]["band_lo_m"] - 1.0)
scene_ripple_over_h = ripple["wavelength_fixed_fit_m"] / ripple["h_m"]
ripple_numerical = scene_ripple_over_h < derived_cutoff_h
conv_verdict = {"amp_tolerance": amp_tol, "amp_tolerance_source": RIPPLE_CONV_AMP_TOL, "depth_convergence_frac": depth_tol, "frame": cut_frame, "pairs": pairs, "derived_cutoff_h": derived_cutoff_h,
                "configured_cutoff_h": configured_cutoff_h, "band_step_h": band_width, "configured_within_band_step": bool(abs(configured_cutoff_h - derived_cutoff_h) <= band_width),
                "scene_ripple_over_h": scene_ripple_over_h, "scene_ripple_numerical": bool(ripple_numerical), "fits": convergence["fits"]}
pd.DataFrame(band_rows).to_csv(TABLES / "ripple_band_convergence.csv", index=False)
scene_lib.write_json_atomic(TABLES / "ripple_convergence_verdict.json", conv_verdict)
print(f"[composer ripple convergence verdict] amp_tol={amp_tol:.4f} ({RIPPLE_CONV_AMP_TOL}) depth_conv={depth_tol:.4f} derived_cutoff_h={derived_cutoff_h:.3f} configured_cutoff_h={configured_cutoff_h:g} band_step_h={band_width:.3f} within_step={conv_verdict['configured_within_band_step']} scene_ripple_over_h={scene_ripple_over_h:.3f} numerical={ripple_numerical}", flush=True)
display(pd.DataFrame(pairs))

# %% [markdown]
# #### 3.4.4 Ripple Profiles & Relief Filter
# Plot the radial residual of the displacement and of the initial surface at the native cell with the shell boundaries marked, then apply the resolution-limit relief filter when the knob asks for it or, under auto, when the convergence test places the scene ripple below the band edge; the filter must leave the crater depth inside the CP1b depth convergence.

# %%
# Draw the residual profiles and apply the relief filter by the knob's rule.
figure, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
native = min(RIPPLE_CELL_FACTORS, key=lambda f: abs(f - 1.0))
for axis, name in zip(axes, ("displacement", "initial_surface"), strict=True):
    prof = ripple["profiles"][f"{name}@{native:g}"]
    r_um = np.asarray(prof["r_m"]) * 1e6
    axis.plot(r_um, np.asarray(prof["residual_m"]) * 1e6, color="#76b900", lw=0.8)
    shells, _ = ripple_check.shell_radii(ripple_scenario)
    for b in shells[(shells > (rim_radius_m - ripple["rim_half_width_m"])) & (shells < (rim_radius_m + ripple["rim_half_width_m"]))]:
        axis.axvline(b * 1e6, color="#3a3a3a", lw=0.4, alpha=0.6)
    axis.axvspan((rim_radius_m - ripple["rim_half_width_m"]) * 1e6, (rim_radius_m + ripple["rim_half_width_m"]) * 1e6, color="#76b900", alpha=0.08)
    axis.set_ylabel(f"{name} residual um")
axes[-1].set_xlabel("radius um (grey lines: shell boundaries in the rim window)")
axes[0].set_title(f"{ripple_field.case}: radial residual at cell {native:g} x {ripple_field.cell_m * 1e6:.3g} um, verdict {ripple['verdict']}")
figure.tight_layout()
figure.savefig(FIGURES / "ripple_profiles.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "ripple_profiles.sidecar.json", {"rows": ripple["rows"], "verdict": ripple["verdict"], "rim_radius_m": rim_radius_m, "run_id": ATTEMPT_ROOT.name})
plt.show()
# the convergence set resolves nothing below its band edge, so auto filters when the scene ripple sits below that edge in smoothing lengths
kernel_cutoff_m = relief_filter.cutoff_h() * ripple["h_m"]
below_kernel = ripple["wavelength_fixed_fit_m"] <= kernel_cutoff_m
apply_filter = RELIEF_FILTER == "on" or (RELIEF_FILTER == "auto" and conv_verdict["scene_ripple_numerical"] and below_kernel)
relief_filter_record = {"knob": RELIEF_FILTER, "applied": apply_filter, "verdict": ripple["verdict"], "convergence_verdict": "numerical" if conv_verdict["scene_ripple_numerical"] else "not_shown_numerical",
                        "ripple_wavelength_m": ripple["wavelength_fixed_fit_m"], "kernel_cutoff_m": kernel_cutoff_m, "below_kernel_cutoff": bool(below_kernel), "derived_cutoff_h": derived_cutoff_h,
                        "configured_cutoff_h": relief_filter.cutoff_h(), "convergence_table": "attempt outputs/tables/ripple_convergence_verdict.json"}
print(f"[composer relief filter] verdict={ripple['verdict']} convergence={relief_filter_record['convergence_verdict']} ripple_lambda_m={ripple['wavelength_fixed_fit_m']:.4g} lambda_over_h={scene_ripple_over_h:.3f} kernel_cutoff_m={kernel_cutoff_m:.4g} below_cutoff={below_kernel} apply={apply_filter}", flush=True)
if apply_filter:
    fields[ripple_gid], filter_record = relief_filter.apply_relief_filter(ripple_field, ripple_scenario)
    effect = relief_filter.relief_effect(ripple_field.height_m, fields[ripple_gid].height_m, ripple_field.extent_m, ripple_field.cell_m)
    filter_record["effect"] = effect
    filter_record["depth_change_within_cp1b_convergence"] = bool(abs(effect["depth_change_frac"]) <= depth_tol)
    relief_filter_record.update(filter_record)
    print(f"[composer relief filter] applied case={ripple_field.case} cutoff_m={filter_record['cutoff_m']:.4g} removed_rms_m={filter_record['removed_rms_m']:.3g} removed_peak_m={filter_record['removed_peak_m']:.3g} highpass_rms_before_m={filter_record['highpass_rms_before_m']:.3g} after_m={filter_record['highpass_rms_after_m']:.3g}", flush=True)
    print(f"[composer relief filter effect] depth_m={effect['before']['depth']:.5g}->{effect['after']['depth']:.5g} ({effect['depth_change_frac']:+.4%}) rim_height_m={effect['before']['rim_height']:.5g}->{effect['after']['rim_height']:.5g} ({effect['rim_height_change_frac']:+.4%}) rim_diameter_change={effect['rim_diameter_change_frac']:+.4%} cp1b_depth_convergence={depth_tol:.4%} within={filter_record['depth_change_within_cp1b_convergence']}", flush=True)
    if not filter_record["depth_change_within_cp1b_convergence"]:
        raise RuntimeError(f"the relief filter moved the crater depth by {effect['depth_change_frac']:+.4%}, beyond the CP1b depth convergence {depth_tol:.4%}")
else:
    print(f"[composer relief filter] not applied knob={RELIEF_FILTER} verdict={ripple['verdict']} map_extent_m={ripple['extent_m']:.4g} r_fine_m={ripple['r_fine_m']:.4g} map_inside_uniform_region={ripple['map_inside_uniform_region']}", flush=True)

# %% [markdown]
# ## 4. Host, Site & Damage Layer
# Resolve each record's host from the registry family of its class, draw a seeded site on it, and write one isolated damage layer per anomaly.

# %% [markdown]
# ### 4.1 Pinned Scene & Host
# Open the pinned stage, resolve the host meshes and gather the scene's world triangles on the GPU for the line-of-sight test.

# %%
# Open the pinned stage, resolve hosts and gather scene triangles.
sampler.set_phase("host")
source_stage = Usd.Stage.Open(str(TARGET_STAGE))
if not source_stage:
    raise RuntimeError(f"could not open the pinned stage {TARGET_STAGE}")
METERS_PER_UNIT = float(UsdGeom.GetStageMetersPerUnit(source_stage))
UP_AXIS = str(UsdGeom.GetStageUpAxis(source_stage))
hosts = {}
for record in tqdm(physics_records, desc="hosts"):
    hosts[record["global_anomaly_id"]] = scene_lib.resolve_host(source_stage, record, registry, PACKAGE_ROOT)
    host = hosts[record["global_anomaly_id"]]
    print(f"[composer host] id={record['global_anomaly_id']} status={host['status']} family={host.get('registry_family')} class={host.get('semantic_class')} meshes={host['meshes']} prims={host['prims'][:2]} constraint={host.get('site_constraint', {}).get('segment')}", flush=True)
    if host["status"] != "resolved":
        raise RuntimeError(f"record {record['global_anomaly_id']} has no host on {TARGET}: {host['status']}")
cache, blocks, prims_per_triangle = UsdGeom.XformCache(), [], []
for prim in tqdm([p for p in source_stage.Traverse() if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible], desc="scene triangles"):
    block = world_triangles(prim, cache)
    blocks.append(block)
    prims_per_triangle.extend([str(prim.GetPath())] * len(block))
scene_triangles = np.concatenate(blocks)
prims_per_triangle = np.asarray(prims_per_triangle, dtype=object)
print(f"[composer stage] stage={TARGET_STAGE.name} meters_per_unit={METERS_PER_UNIT} up={UP_AXIS} triangles={len(scene_triangles)} meshes={len(blocks)}", flush=True)

# %% [markdown]
# ### 4.2 Site Selection
# Draw a host face from the anomaly's own generator that faces the family's published reference camera and lies clear of borders, holes, material changes and creases, and grow the host patch until it holds the whole physics map disc.

# %%
# Draw the seeded site of every record.
print('[anomaly_scene_composer_v2] Draw the seeded site of every record', flush=True)
family_id, family = scene_lib.registry_family(registry, "micrometeoroid_crater")
preset = family["capture"]["lighting_preset"]
PRESET_ROOT = Path(scene_pin["versions_path"]) / "validation_renders" / preset
reference_views = {view["name"]: view for view in json.loads((PRESET_ROOT / "views.json").read_text(encoding="utf-8"))}
reference = reference_views[family["capture"]["reference_view"]]
reference_sidecar = json.loads((PRESET_ROOT / f"{reference['name']}.sidecar.json").read_text(encoding="utf-8"))
facing_point = np.asarray(reference["position"], dtype=np.float64)
sites = {}
for record in tqdm(physics_records, desc="sites"):
    gid, field = record["global_anomaly_id"], fields[record["global_anomaly_id"]]
    rng = scene_lib.seeded_rng(SEED, gid)
    faces, seed_face, frame, patch, evaluation, attempt = scene_lib.choose_site(source_stage, hosts[gid]["prims"], 2 * field.extent_m, facing_point, rng)
    sites[gid] = {"faces": faces, "seed_face": seed_face, "frame": frame, "patch": patch, "evaluation": evaluation, "attempt": attempt, "rng_seed": SEED + gid}
    center_m = np.asarray(frame[0]) * METERS_PER_UNIT
    print(f"[composer site] id={gid} rng_seed={SEED + gid} prim={faces.prim.GetPath()} face={seed_face} attempt={attempt} patch_faces={len(patch)} inscribed_m={evaluation['inscribed_radius'] * METERS_PER_UNIT:.4g} disc_m={2 * field.extent_m:.4g} centre_m={np.round(center_m, 6).tolist()}", flush=True)

# %% [markdown]
# ### 4.3 Layer Materials
# Resolve one measured material per damage class: the registry family's substrate for exposed substrate and spall, the coating's measured table for delaminated coating, and the impactor's measured table for residue. Intact cells keep the host's material.

# %%
# Resolve and verify the measured material of every damage class.
substrate = family["substrate"]
substrate_spec = {"table": Path(substrate["optical_constants"]), "metallic": float(substrate["metallic"]), "roughness": float(substrate["roughness"]), "roughness_basis": substrate.get("roughness_basis"),
                  "formula_samples": substrate.get("formula_samples"), "source": substrate.get("source")}
family_cfg = config["families"]["micrometeoroid_crater"]
coat_ref = family_cfg["delaminated_coating"]["table_from"]
coat_table = Path(substrate["optical_constants"]).parent / f"{optics_v2['families'][coat_ref['family']][coat_ref['key']]['value']}.yml"
host_materials = {}
for gid, site in sites.items():
    material = site["faces"].material(next(iter(site["patch"])))
    shader, _, _ = material.ComputeSurfaceSource("mdl")
    if not shader or not shader.GetInput("metallic_constant") or not shader.GetInput("reflection_roughness_constant"):
        raise RuntimeError(f"host material {material.GetPath()} has no MDL surface with metallic and roughness inputs to carry onto a delaminated film")
    host_materials[gid] = {"path": str(material.GetPath()), "shader": str(shader.GetPath()), "metallic": shader.GetInput("metallic_constant").Get(), "roughness": shader.GetInput("reflection_roughness_constant").Get()}
    print(f"[composer host material] id={gid} material={material.GetPath()} family={bound_material_name(site['faces'].prim)} metallic={host_materials[gid]['metallic']} roughness={host_materials[gid]['roughness']}", flush=True)
layer_specs, table_rows = {}, {}
for record in tqdm(physics_records, desc="layer materials"):
    gid = record["global_anomaly_id"]
    projectile = fields[gid].provenance["scenario"]["projectile"]
    impactor = family_cfg["impactor_optics"].get(projectile)
    specs = {"exposed_substrate": substrate_spec, "spall": substrate_spec,
             "delaminated_coating": {"table": coat_table, "metallic": float(host_materials[gid]["metallic"]), "roughness": float(host_materials[gid]["roughness"]), "roughness_basis": "the host material's shader value"}}
    if impactor:
        specs["impactor_residue"] = {"table": Path(impactor["table"]), "metallic": float(impactor["metallic"]), "roughness": float(impactor["roughness"]), "roughness_basis": impactor["roughness_basis"], "formula_samples": impactor.get("formula_samples")}
    for name, spec_row in specs.items():
        table_rows[str(spec_row["table"])] = checked_table(spec_row["table"])
    layer_specs[gid] = specs
    print(f"[composer layer materials] id={gid} projectile={projectile} classes={sorted(specs)} unsourced={record.get('unsourced_classes', [])}", flush=True)

# %% [markdown]
# ### 4.4 Damage Layers
# Write each record's damage layer: scene members into the scene folder, the micrometre writer exercise into its own folder. Each layer's opinions are checked against its subtree before it is used.

# %%
# Write the damage layers and check each one's isolation.
sampler.set_phase("layers")
scene_name = f"{TARGET}_crater_single"
SCENE_ROOT = SCENES / scene_name
LAYER_ROOT = SCENE_ROOT / "layers"
layers, layer_dirs, isolation_rows = {}, {}, []
for record in tqdm(physics_records, desc="damage layers"):
    gid, site, field = record["global_anomaly_id"], sites[record["global_anomaly_id"]], fields[record["global_anomaly_id"]]
    key = f"A{gid:04d}"
    out = LAYER_ROOT if record["scene_member"] else WRITER / key
    layer_dirs[gid] = out
    layer_started = time.perf_counter()
    print(f"[composer layer start] id={gid} key={key} case={field.case} out={out} scene_member={record['scene_member']}", flush=True)
    written = dl.write_damage_layer(out / f"damage_{key}.usda", TARGET_STAGE, field, site["faces"], site["frame"], site["patch"], site["evaluation"], key, record["family_class"], layer_specs[gid], cmf, illuminant,
                                    allow_unsourced=tuple(record.get("unsourced_classes", [])), custom_data={"content_label": record["content_label"], "physics_attempt": cp1b["attempt_id"], "physics_case": field.case})
    isolation = dl.layer_isolation(out / f"damage_{key}.usda", written["subtree_root"], written["host_prim"])
    written["isolation"] = isolation
    layers[gid] = written
    isolation_rows.append({"global_anomaly_id": gid, "check": "layer opinions", "status": isolation["status"], "specs_inside": isolation["specs_inside"], "specs_outside": len(isolation["specs_outside"]), "violations": len(isolation["violations"])})
    scene_lib.write_json_atomic(out / f"isolation_{key}.json", isolation)
    print(f"[composer layer done] id={gid} key={key} status={isolation['status']} outside={isolation['specs_outside']} vertices={written['vertices']} faces={written['faces']} float32_step_m={written['float32_step_at_local_extent_m']:.3g} elapsed_s={time.perf_counter() - layer_started:.1f}", flush=True)
    if isolation["status"] != "PASS":
        raise RuntimeError(f"damage layer {key} carries opinions outside its subtree: {isolation['violations'][:3]}")
display(pd.DataFrame([{"global_anomaly_id": gid, **{k: v for k, v in rec.items() if k in ("layer", "subtree_root", "vertices", "faces", "vertex_spacing_m", "max_displacement_m", "min_displacement_m", "local_extent_m", "float32_step_at_local_extent_m")}, **{f"faces_{k}": v for k, v in rec["faces_per_class"].items()}} for gid, rec in layers.items()]))

# %% [markdown]
# ### 4.5 Micro-Mesh Against Physics
# Read the written patch back through composition and compare its displacement along the site normal with the physics map's radial profile, so the true-scale relief is shown to survive authoring.

# %%
# Compare the written micro-mesh relief with the physics profile.
figure, axes = plt.subplots(1, len(layers), figsize=(7 * len(layers), 4.2), squeeze=False)
mesh_rows = []
for (gid, written), axis in zip(layers.items(), axes[0], strict=True):
    field, site = fields[gid], sites[gid]
    root = Sdf.Layer.CreateAnonymous("readback")
    root.subLayerPaths = [str(layer_dirs[gid] / written["layer"]), str(TARGET_STAGE)]
    readback = Usd.Stage.Open(root)
    patch_prim = readback.GetPrimAtPath(written["patch_prim"])
    local = np.asarray(UsdGeom.Mesh(patch_prim).GetPointsAttr().Get(), dtype=np.float64)
    world = (np.c_[local, np.ones(len(local))] @ np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(patch_prim), dtype=np.float64))[:, :3]
    center, tangent, bitangent, normal = (np.asarray(v) for v in site["frame"])
    offset = world - center
    radius_m = np.hypot(offset @ tangent, offset @ bitangent) * METERS_PER_UNIT
    height_m = (offset @ normal) * METERS_PER_UNIT
    inside = radius_m <= field.extent_m
    scale, unit = (1e3, "mm") if field.extent_m > 1e-4 else (1e6, "um")
    axis.plot(radius_m[inside] * scale, height_m[inside] * scale, ",", color="#3a3a3a", alpha=0.4, label="written patch vertices")
    axis.plot(np.asarray(field.metrics["profile_r_m"]) * scale, np.asarray(field.metrics["profile_m"]) * scale, color="#76b900", label="physics radial mean")
    axis.set_xlabel(f"radius {unit}")
    axis.set_ylabel(f"displacement along site normal {unit}")
    axis.set_title(f"{written['layer']} relief read back through composition")
    axis.legend(fontsize=7)
    mesh_rows.append({"global_anomaly_id": gid, "min_height_m": float(height_m.min()), "physics_min_m": float(field.height_m.min()), "max_height_m": float(height_m.max()), "physics_max_m": float(field.height_m.max()),
                      "min_height_relative_error": abs(float(height_m.min()) - float(field.height_m.min())) / abs(float(field.height_m.min()))})
    print(f"[composer mesh check] id={gid} written_min_m={height_m.min():.4g} physics_min_m={field.height_m.min():.4g} written_max_m={height_m.max():.4g} physics_max_m={field.height_m.max():.4g}", flush=True)
figure.tight_layout()
figure.savefig(FIGURES / "micro_mesh_profile.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "micro_mesh_profile.sidecar.json", {"rows": mesh_rows, "run_id": ATTEMPT_ROOT.name})
plt.show()
display(pd.DataFrame(mesh_rows))

# %% [markdown]
# ### 4.6 Layered MDL Materials
# Replace each damage class's normal-incidence OmniPBR colour with a measured-curve MDL material (D-apmc5-347): the unpolarised reflectance of the class's measured n,k is solved by the oblique Fresnel recursion at every sampled angle, averaged over each Rec.709 channel band (the D65-weighted primary sensitivity over its principal positive lobe) so the channel stays an absolute reflectance inside the spectrum's range instead of a colorimetric value clipped at the gamut edge, and handed to `df::measured_curve_factor` over a GGX lobe at the class roughness. The delaminated film keeps the scene's SiO2 overcoat over gold, so its curve is the two-interface layered solution; bare substrate, spall and residue are single interfaces.

# %% [markdown]
# #### 4.6.1 Angle Curves & Closed-Form Checks
# Solve every class over angle and check the solver against the closed forms it must reproduce: the normal-incidence film formula, s equal to p at normal incidence, the bare Fresnel formula, a zero-thickness film equal to the bare metal, and unit reflectance at grazing incidence.

# %%
# Solve the class curves and their closed-form residuals.
sampler.set_phase("mdl")
scene_gid = ripple_gid
grid_nm = thinfilm.integration_grid(cmf, illuminant)
coat_family = optics_v2["families"][coat_ref["family"]]
overcoat_url = coat_family["overcoat_table_url"]["value"]
overcoat_rel = [rel for rel, row in raw_rows.items() if row["source_url"] == overcoat_url]
if len(overcoat_rel) != 1:
    raise RuntimeError(f"the overcoat table {overcoat_url} matches {len(overcoat_rel)} rows of {RAW_MANIFEST}; exactly one is required")
overcoat_table = RAW_MANIFEST.parent / overcoat_rel[0]
table_rows[str(overcoat_table)] = checked_table(overcoat_table)
OVERCOAT_NM = float(coat_family["overcoat_thickness_nm"]["value"])
mdl_specs_by_gid = {}
for gid in tqdm(layers, desc='anomaly_scene_composer_v2: Solve the class curves and their ', leave=False):
    mdl_specs_by_gid[gid] = {}
    for cls, spec_row in layer_specs[gid].items():
        entry = {"table": spec_row["table"], "roughness": float(spec_row["roughness"]), "metallic": float(spec_row["metallic"]), "roughness_basis": spec_row.get("roughness_basis")}
        if cls == "delaminated_coating":
            entry.update(film_table=overcoat_table, film_thickness_nm=OVERCOAT_NM, film_thickness_basis=coat_family["overcoat_thickness_nm"]["basis"])
        mdl_specs_by_gid[gid][cls] = entry
        print(f"[composer mdl class] id={gid} class={cls} table={Path(entry['table']).name} film={Path(entry['film_table']).name if entry.get('film_table') else 'none'} film_nm={entry.get('film_thickness_nm', 0.0)} roughness={entry['roughness']} grid_nm={grid_nm[0]:g}..{grid_nm[-1]:g} samples={ANGLE_SAMPLES}", flush=True)
mdl_specs = mdl_specs_by_gid[scene_gid]
curves = coating_mdl.class_curves(mdl_specs, grid_nm, cmf, illuminant, samples=ANGLE_SAMPLES)
check_rows = []
for cls, entry in curves.items():
    omnipbr = layers[scene_gid]["materials"].get(cls, {}).get("rgb_linear")
    row = {"class": cls, **{k: v for k, v in entry["check"].items() if k != "rows"}, "max_clipped": entry["max_clipped"], "outside_fraction": entry["outside_fraction"],
           "normal_rgb": entry["normal_rgb"], "grazing_rgb": entry["curve"][-1], "v1_omnipbr_rgb": omnipbr,
           "normal_minus_v1_max": float(np.max(np.abs(np.asarray(entry["normal_rgb"]) - np.asarray(omnipbr)))) if omnipbr else None}
    check_rows.append(row)
    print(f"[composer mdl check] class={cls} normal_vs_closed_form={row['max_abs_normal_vs_closed_form']:.2e} s_minus_p_normal={row['max_abs_s_minus_p_at_normal']:.2e} bare_vs_bulk={row['max_abs_bare_vs_bulk_fresnel']:.2e} zero_film_vs_bare_60={row['max_abs_zero_thickness_vs_bare_at_60deg']:.2e} grazing_minus_one={row['max_abs_grazing_minus_one']:.2e} normal_rgb={np.round(entry['normal_rgb'], 4).tolist()} v1_rgb={np.round(omnipbr, 4).tolist() if omnipbr else None}", flush=True)
mdl_check = pd.DataFrame(check_rows)
mdl_check.to_csv(TABLES / "mdl_closed_form_checks.csv", index=False)
display(mdl_check)

# %% [markdown]
# #### 4.6.2 MDL Module & Material Layer
# Write the MDL module into the scene folder and a material layer that defines the class materials inside the damage subtree and rebinds each class's face subset to them; the layer's opinions are checked against the subtree like the damage layer's.

# %%
# Write the MDL module and the material layer, then check the layer's isolation.
print("[anomaly_scene_composer_v2] Write the MDL module and the material layer, then check the layer's isolation", flush=True)
MDL_DIR = SCENE_ROOT / "materials"
MDL_DIR.mkdir(parents=True, exist_ok=True)
mdl_path = MDL_DIR / f"{MDL_MODULE}.mdl"
scene_key = f"A{scene_gid:04d}"
mdl_materials = {coating_mdl.title_case(cls): {"curve": entry["curve"], "roughness": mdl_specs[cls]["roughness"],
                                               "description": f"{cls} from {Path(mdl_specs[cls]['table']).stem}" + (f" under {mdl_specs[cls]['film_thickness_nm']:g} nm {Path(mdl_specs[cls]['film_table']).stem}" if mdl_specs[cls].get("film_table") else "")}
                 for cls, entry in curves.items()}
mdl_path.write_text(coating_mdl.mdl_source(MDL_MODULE, mdl_materials), encoding="utf-8")
material_layer_path = LAYER_ROOT / f"materials_{scene_key}.usda"
material_layer = coating_mdl.write_override_layer(material_layer_path, mdl_path, layers[scene_gid],
                                                  {cls: {"curve": entry["curve"], "roughness": mdl_specs[cls]["roughness"], "metallic": mdl_specs[cls]["metallic"], "mdl_name": coating_mdl.title_case(cls)} for cls, entry in curves.items()},
                                                  [str(layer_dirs[scene_gid] / layers[scene_gid]["layer"]), str(TARGET_STAGE)])
material_isolation = dl.layer_isolation(material_layer_path, layers[scene_gid]["subtree_root"], layers[scene_gid]["host_prim"])
isolation_rows.append({"global_anomaly_id": scene_gid, "check": "material layer opinions", "status": material_isolation["status"], "specs_inside": material_isolation["specs_inside"], "specs_outside": len(material_isolation["specs_outside"]), "violations": len(material_isolation["violations"])})
print(f"[composer mdl] module={mdl_path} sha256={sha256_file(mdl_path)[:12]} materials={len(mdl_materials)} smooth_twins={len(mdl_materials)} layer={material_layer_path.name} bound={sorted(material_layer['bound'])} isolation={material_isolation['status']}", flush=True)
if material_isolation["status"] != "PASS":
    raise RuntimeError(f"material layer carries opinions outside the damage subtree: {material_isolation['violations'][:3]}")
figure, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.6), squeeze=False)
for axis, (cls, entry) in zip(axes[0], curves.items(), strict=True):
    theta = np.degrees(entry["theta_rad"])
    for ch, colour in enumerate(("#d62728", "#76b900", "#1f77b4")):
        axis.plot(theta, np.asarray(entry["curve"])[:, ch], color=colour, lw=1.2)
    axis.set_title(cls, fontsize=9)
    axis.set_xlabel("incidence deg")
    axis.set_ylim(0, 1.02)
axes[0][0].set_ylabel("linear RGB reflectance")
figure.tight_layout()
figure.savefig(FIGURES / "class_angle_curves.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "class_angle_curves.sidecar.json", {"classes": {cls: {"theta_rad": e["theta_rad"], "rgb_linear": e["curve"]} for cls, e in curves.items()}, "mdl": mdl_path.name, "run_id": ATTEMPT_ROOT.name})
plt.show()

# %% [markdown]
# #### 4.6.3 Writer Exercise Materials
# Give every writer-exercise layer the same layered MDL path as the scene: its own module solved from its classes' measured n,k beside the layer, and a material layer that rebinds its class faces, checked for isolation like the scene's.

# %%
# Write the layered MDL module and material layer of each writer-exercise record.
writer_materials = {}
for gid, written_x in tqdm(layers.items(), desc='anomaly_scene_composer_v2: Write the layered MDL module and ', leave=False):
    if gid == scene_gid:
        continue
    key_x = f"A{gid:04d}"
    specs_x = mdl_specs_by_gid[gid]
    curves_x = coating_mdl.class_curves(specs_x, grid_nm, cmf, illuminant, samples=ANGLE_SAMPLES)
    mdl_x = layer_dirs[gid] / "materials" / f"{MDL_MODULE}.mdl"
    mdl_x.parent.mkdir(parents=True, exist_ok=True)
    mdl_x.write_text(coating_mdl.mdl_source(MDL_MODULE, {coating_mdl.title_case(cls): {"curve": e["curve"], "roughness": specs_x[cls]["roughness"], "description": f"{cls} from {Path(specs_x[cls]['table']).stem}"} for cls, e in curves_x.items()}, smooth_variants=False), encoding="utf-8")
    layer_x = layer_dirs[gid] / f"materials_{key_x}.usda"
    bound_x = coating_mdl.write_override_layer(layer_x, mdl_x, written_x, {cls: {"curve": e["curve"], "roughness": specs_x[cls]["roughness"], "metallic": specs_x[cls]["metallic"], "mdl_name": coating_mdl.title_case(cls)} for cls, e in curves_x.items()},
                                              [str(layer_dirs[gid] / written_x["layer"]), str(TARGET_STAGE)])
    iso_x = dl.layer_isolation(layer_x, written_x["subtree_root"], written_x["host_prim"])
    isolation_rows.append({"global_anomaly_id": gid, "check": "material layer opinions", "status": iso_x["status"], "specs_inside": iso_x["specs_inside"], "specs_outside": len(iso_x["specs_outside"]), "violations": len(iso_x["violations"])})
    unbound = sorted(set(written_x["materials"]) - set(bound_x["bound"]) - {"intact_coating"})
    writer_materials[gid] = {"mdl": str(mdl_x), "mdl_sha256": sha256_file(mdl_x), "layer": str(layer_x), "bound": sorted(bound_x["bound"]), "unbound": unbound, "isolation": iso_x["status"],
                             "normal_rgb": {cls: e["normal_rgb"] for cls, e in curves_x.items()}}
    print(f"[composer writer mdl] id={gid} module={mdl_x} sha256={writer_materials[gid]['mdl_sha256'][:12]} layer={layer_x.name} bound={writer_materials[gid]['bound']} unbound={unbound} isolation={iso_x['status']}", flush=True)
    if iso_x["status"] != "PASS" or unbound:
        raise RuntimeError(f"writer exercise {key_x} material layer failed: isolation={iso_x['status']} unbound={unbound} violations={iso_x['violations'][:3]}")
display(pd.DataFrame([{"global_anomaly_id": gid, **{k: v for k, v in rec.items() if k != "normal_rgb"}} for gid, rec in writer_materials.items()]))

# %% [markdown]
# ### 4.7 Flat-Patch Fresnel Proof
# Render one smooth tile per class twin and one unit-curve mirror side by side under a uniform dome, from incidence angles between normal and grazing, with the same Kit contract, sample count and exposure as the scene captures. A smooth tile reflects the dome times its reflectance, so its linear HdrColor over the unit mirror's, both read at the tile centre's projection, is the rendered reflectance; it is compared with the Fresnel reflectance of the same n,k at the exact incidence angle of that tile centre.

# %% [markdown]
# #### 4.7.1 Patch Stage & Launch
# Author the patch stage and its views, then render it as one step of this allocation.

# %%
# Build the flat-patch stage and render it.
sampler.set_phase("fresnel")
job_id, visible = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not job_id or not visible:
    raise RuntimeError("the flat-patch proof renders inside an active Slurm GPU allocation")
spp = int(reference_sidecar["total_spp"])
exposure = reference_sidecar["exposure"]
contract = PRESET_ROOT / "kit_contract.json"
twin_names = [f"{name}Smooth" for name in mdl_materials]
patch = coating_mdl.fresnel_patch_stage(FRESNEL / "fresnel_patch.usda", mdl_path, twin_names, tile_m=FRESNEL_TILE_M, gap_m=FRESNEL_GAP_M, max_angle_deg=max(FRESNEL_ANGLES_DEG), dome_intensity=FRESNEL_DOME_INTENSITY)
patch_views = coating_mdl.patch_views(FRESNEL_ANGLES_DEG, FRESNEL_DISTANCE_M, (len(twin_names) + 1) * (FRESNEL_TILE_M + FRESNEL_GAP_M), model)
patch_out = FRESNEL / "renders"
patch_out.mkdir(parents=True, exist_ok=True)
scene_lib.write_json_atomic(FRESNEL / "views.json", patch_views)
patch_command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(FRESNEL / "fresnel_patch.usda"), "--out-dir", str(patch_out), "--views", str(FRESNEL / "views.json"), "--width", str(model["width"]), "--height", str(model["height"]),
                 "--total-spp", str(spp), "--report", str(FRESNEL / "capture_report.json"), "--contract", str(contract), "--exposure-mode", "fixed", "--no-exposure-probe", "--png", "container",
                 "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
                 "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma", "--annotators", "rgb,HdrColor,distance_to_camera,instance_id_segmentation",
                 "--require-semantic-classes", "0", "--max-unlabelled-fraction", "1.0", "--no-fail-on-saturated"]
patch_started = time.perf_counter()
print(f"[composer fresnel start] stage={FRESNEL / 'fresnel_patch.usda'} tiles={list(patch['tiles'])} tile_length_m={patch['tile_length_m']:.3g} views={[v['name'] for v in patch_views]} spp={spp} exposure_s={exposure['exposure_time_s']} tonemap_op={exposure['tonemap_op']} log={FRESNEL / 'capture.log'}", flush=True)
container.run_step(patch_command, log_path=FRESNEL / "capture.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                   env={"DT_KIT_CONTRACT": str(contract), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=True)
patch_report = json.loads((FRESNEL / "capture_report.json").read_text(encoding="utf-8"))
print(f"[composer fresnel done] status={patch_report.get('status')} views={patch_report.get('views')} elapsed_s={time.perf_counter() - patch_started:.1f}", flush=True)
if patch_report.get("status") != "MEASURED":
    raise RuntimeError(f"flat-patch capture did not pass: {patch_report.get('status')} {patch_report.get('failure')}")

# %% [markdown]
# #### 4.7.2 Independent Absolute Reflectance
# Score the proof against a reference that shares only the raw tables with the curve writer: its own n,k parsing, a characteristic-matrix solver instead of the Airy recursion, and the same channel-band definition applied in its own code. The red-band row checks the channel against the plain spectral mean over a fixed red window at normal and grazing incidence, alongside the clipped colorimetric value the v2 curve carried.

# %%
# Build the independent reference for every class and the red-band check.
RED_BAND_NM = tuple(float(v) for v in os.environ.get("DT_RED_BAND_NM", "600,700").split(","))
ref_bands = abeles_ref.band_weights(CIE_CMF, CIE_ILLUMINANT, grid_nm)
ref_layers = {}
for cls, spec_ref in mdl_specs.items():
    sub = abeles_ref.load_nk(Path(spec_ref["table"]), grid_nm)
    stack = [(abeles_ref.load_nk(Path(spec_ref["film_table"]), grid_nm), float(spec_ref["film_thickness_nm"]))] if spec_ref.get("film_table") else []
    ref_layers[cls] = (stack, sub)


def reference_rgb(cls: str, theta_rad: float) -> np.ndarray:
    """Independent absolute band reflectance of one class at one incidence angle."""
    stack, sub = ref_layers[cls]
    return abeles_ref.band_reflectance(abeles_ref.abeles_reflectance(stack, sub, grid_nm, theta_rad), ref_bands)


red_window = (grid_nm >= RED_BAND_NM[0]) & (grid_nm <= RED_BAND_NM[1])
red_rows = []
for cls in tqdm(curves, desc='anomaly_scene_composer_v2: Build the independent reference f', leave=False):
    for theta_deg in (0.0, 90.0):
        stack, sub = ref_layers[cls]
        spectrum = abeles_ref.abeles_reflectance(stack, sub, grid_nm, np.deg2rad(theta_deg))
        unclipped = abeles_ref.colorimetric_unclipped(spectrum, CIE_CMF, CIE_ILLUMINANT, grid_nm)["rgb"]
        curve_at = [float(np.interp(np.deg2rad(theta_deg), curves[cls]["theta_rad"], np.asarray(curves[cls]["curve"])[:, ch])) for ch in range(3)]
        band = reference_rgb(cls, np.deg2rad(theta_deg))
        red_rows.append({"class": cls, "theta_deg": theta_deg, "red_window_nm": f"{RED_BAND_NM[0]:g}-{RED_BAND_NM[1]:g}", "spectral_mean_red_window": float(spectrum[red_window].mean()),
                         "spectral_min_red_window": float(spectrum[red_window].min()), "reference_band_r": float(band[0]), "curve_r": curve_at[0], "colorimetric_unclipped_r": float(unclipped[0]),
                         "curve_minus_reference_max": float(np.max(np.abs(np.asarray(curve_at) - band)))})
        print(f"[composer red band] class={cls} theta_deg={theta_deg:g} spectral_mean_{RED_BAND_NM[0]:g}_{RED_BAND_NM[1]:g}={red_rows[-1]['spectral_mean_red_window']:.4f} reference_band_r={band[0]:.4f} curve_r={curve_at[0]:.4f} colorimetric_unclipped_r={unclipped[0]:.4f} curve_vs_reference_max={red_rows[-1]['curve_minus_reference_max']:.2e}", flush=True)
red_band = pd.DataFrame(red_rows)
red_band.to_csv(TABLES / "red_band_check.csv", index=False)
display(red_band)

# %% [markdown]
# #### 4.7.3 Rendered Against Independent Reflectance
# Read every tile at its centre's projection, divide by the unit mirror and compare with the independent reference at that tile's exact angle and with the MDL curve interpolated there, which separates the renderer from the curve sampling.

# %%
# Measure the rendered reflectance of every tile and its residual against the independent reference.
fresnel_rows = []
twin_class = {f"{coating_mdl.title_case(cls)}Smooth": cls for cls in curves}
for view in tqdm(patch_views, desc="patch views"):
    measured = coating_mdl.patch_measure(patch_out, view, patch["tiles"], FRESNEL_ROI_PX)
    unit = measured["rows"]["UnitMirror"]
    if not unit["pixels"] or unit["hdr_mean"] is None:
        raise RuntimeError(f"the unit mirror is not at its projection in {view['name']}: {unit}")
    for name, row in measured["rows"].items():
        if name == "UnitMirror":
            continue
        if not row["pixels"]:
            raise RuntimeError(f"tile {name} is not at its projection in {view['name']}: {row}")
        cls = twin_class[name]
        rendered = np.asarray(row["hdr_mean"]) / np.asarray(unit["hdr_mean"])
        analytic = reference_rgb(cls, np.deg2rad(row["theta_deg"]))
        curve = np.asarray([np.interp(np.deg2rad(row["theta_deg"]), curves[cls]["theta_rad"], np.asarray(curves[cls]["curve"])[:, ch]) for ch in range(3)])
        fresnel_rows.append({"view": view["name"], "class": cls, "theta_deg": row["theta_deg"], "pixels": row["pixels"], **{f"rendered_{c}": float(v) for c, v in zip("rgb", rendered)},
                             **{f"analytic_{c}": float(v) for c, v in zip("rgb", analytic)}, "max_abs_residual": float(np.max(np.abs(rendered - analytic))),
                             "max_abs_residual_vs_curve": float(np.max(np.abs(rendered - curve))), "unit_hdr_mean": float(np.mean(unit["hdr_mean"])), "tile_hdr_std": float(np.mean(row["hdr_std"])),
                             "denoiser": measured["denoiser"], "renderer": measured["renderer"], "total_spp": measured["total_spp"]})
        print(f"[composer fresnel] view={view['name']} class={cls} theta_deg={row['theta_deg']:.3f} rendered={np.round(rendered, 4).tolist()} analytic={np.round(analytic, 4).tolist()} residual={fresnel_rows[-1]['max_abs_residual']:.4f} vs_curve={fresnel_rows[-1]['max_abs_residual_vs_curve']:.4f} denoiser={measured['denoiser']}", flush=True)
fresnel = pd.DataFrame(fresnel_rows)
fresnel.to_csv(TABLES / "fresnel_patch.csv", index=False)
fresnel_worst = float(fresnel.max_abs_residual.max())
fresnel_verdict = "PASS" if fresnel_worst <= FRESNEL_TOLERANCE else "FAIL"
print(f"[composer fresnel verdict] worst_residual={fresnel_worst:.4f} configured_tolerance={FRESNEL_TOLERANCE} verdict={fresnel_verdict} normal={fresnel[fresnel.theta_deg < 1].max_abs_residual.max():.4f} grazing={fresnel[fresnel.theta_deg == fresnel.theta_deg.max()].max_abs_residual.max():.4f}", flush=True)
figure, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.6), squeeze=False)
for axis, cls in zip(axes[0], curves, strict=True):
    theta = np.degrees(curves[cls]["theta_rad"])
    sub = fresnel[fresnel["class"] == cls]
    independent_curve = np.asarray([reference_rgb(cls, t) for t in curves[cls]["theta_rad"]])
    for ch, (c, colour) in enumerate(zip("rgb", ("#d62728", "#76b900", "#1f77b4"))):
        axis.plot(theta, np.asarray(curves[cls]["curve"])[:, ch], color=colour, lw=1.0)
        axis.plot(theta, independent_curve[:, ch], color=colour, lw=1.0, ls="--")
        axis.plot(sub.theta_deg, sub[f"rendered_{c}"], "o", color=colour, ms=4)
    axis.set_ylim(0, 1.02)
    axis.set_title(f"{cls}: line MDL curve, dashed independent, dots RTX", fontsize=8)
    axis.set_xlabel("incidence deg")
axes[0][0].set_ylabel("linear RGB reflectance")
figure.tight_layout()
figure.savefig(FIGURES / "fresnel_patch.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "fresnel_patch.sidecar.json", {"rows": fresnel_rows, "verdict": fresnel_verdict, "tolerance": FRESNEL_TOLERANCE, "run_id": ATTEMPT_ROOT.name})
plt.show()
display(fresnel)

# %% [markdown]
# ## 5. Scene Composition
# Place the camera presets, record the lighting presets with their confounder roles, compose the healthy and damaged roots, check the composed isolation and write the truth records.

# %% [markdown]
# ### 5.1 Cameras & Lighting
# Put the close-up and survey presets on the line from the site toward the family's published reference camera at the inspector ranges, add the geometry diagnostic view and the published reference view that calibrates exposure, and test each line of sight on the GPU.

# %%
# Build the camera presets, check line of sight and record the lighting presets.
sampler.set_phase("compose")
scene_records = [record for record in physics_records if record["scene_member"]]
if len(scene_records) != 1:
    raise RuntimeError(f"a single-anomaly scene needs one scene member, found {len(scene_records)}")
scene_gid = scene_records[0]["global_anomaly_id"]
site, field, written = sites[scene_gid], fields[scene_gid], layers[scene_gid]
site_m = np.asarray(site["frame"][0]) * METERS_PER_UNIT
near_m = float(reference_sidecar["camera_params"]["cameraNearFar"][0]) * METERS_PER_UNIT
views = scene_lib.camera_presets(site_m, facing_point * METERS_PER_UNIT, ranges, model, preset, METERS_PER_UNIT, config["require_semantic_classes"])
views.append(scene_lib.diagnostic_preset(site_m, facing_point * METERS_PER_UNIT, near_m, DIAGNOSTIC_NEAR_MULTIPLE, DIAGNOSTIC_TARGET_PX, field.metrics["damage_diameter_m"], model, preset, METERS_PER_UNIT))
sight = scene_lib.line_of_sight(scene_triangles, prims_per_triangle, site_m, written["host_prim"], views, METERS_PER_UNIT, OCCLUSION_TOLERANCE_M)
lighting = scene_lib.lighting_presets(source_stage, registry, preset)
render_presets = {"family": [preset], "confounders": [row["preset"] for row in lighting if row["role"] in ("family_capture", "confounder")], "all": [row["preset"] for row in lighting]}[RENDER_PRESETS]
camera_confounders = [c for c in registry.get("confounders", []) if "lighting_presets" not in c.get("source", "")]
print(f"[composer confounders] lighting={[(row['preset'], row.get('confounder_id')) for row in lighting if row['role'] != 'available']} camera_model={[c['id'] for c in camera_confounders]} exposure_stops={EXPOSURE_STOPS}", flush=True)
for view in tqdm(views, desc='anomaly_scene_composer_v2: Build the camera presets, check l', leave=False):
    print(f"[composer camera] view={view['name']} range_m={view['range_m']:.4g} quantity={view['range_quantity']} focal_mm={view['focal_length_mm']:.4g} damage_px={scene_lib.projected_size_px(field.metrics['damage_diameter_m'], view['range_m'], {**model, 'fx_px': view['focal_length_mm'] / 1e3 / model['pixel_pitch_m']}):.3g} clear={sight[view['name']]['clear']}", flush=True)
for row in lighting:
    print(f"[composer lighting] preset={row['preset']} role={row['role']} confounder={row.get('confounder_id')} rendered={row['preset'] in render_presets}", flush=True)
blocked = [name for name, row in sight.items() if not row["clear"]]
if blocked:
    raise RuntimeError(f"camera presets {blocked} see the site through other geometry: {[sight[name] for name in blocked]}")
display(pd.DataFrame([{k: v for k, v in view.items() if k not in ("auxiliary_variants",)} for view in views]))

# %% [markdown]
# ### 5.2 Root Layers
# Write the camera layer, then the healthy root (cameras over the pinned stage) and the damaged root (the damage layer over the same two). Both roots only sublayer; the pinned stage is named by its published `versions/<version>` path.

# %%
# Compose the healthy and damaged roots.
print('[anomaly_scene_composer_v2] Compose the healthy and damaged roots', flush=True)
SCENE_ROOT.mkdir(parents=True, exist_ok=True)
camera_layer = scene_lib.write_camera_layer(SCENE_ROOT / "cameras.usda", views, tuple(float(v) for v in reference_sidecar["camera_params"]["cameraNearFar"]), METERS_PER_UNIT, UP_AXIS)
root_data = {"scene": scene_name, "target": TARGET, "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "scene_manifest_sha256": scene_pin["manifest_sha256"], "content_label": scene_records[0]["content_label"]}
healthy_root = scene_lib.compose_root(SCENE_ROOT / "healthy_scene.usda", ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "healthy"})
damaged_root = scene_lib.compose_root(SCENE_ROOT / "anomaly_scene.usda", [f"./layers/{material_layer_path.name}", f"./layers/{written['layer']}", "./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS,
                                      {**root_data, "state": "damaged", "anomalies": written["layer"], "materials": material_layer_path.name, "mdl": f"materials/{mdl_path.name}"})
for path in tqdm((camera_layer, healthy_root, damaged_root), desc='anomaly_scene_composer_v2: Compose the healthy and damaged r', leave=False):
    opened = Sdf.Layer.FindOrOpen(str(path))
    print(f"[composer root] {path.name} sublayers={list(opened.subLayerPaths)} sha256={sha256_file(path)[:12]}", flush=True)

# %% [markdown]
# ### 5.3 Composed Isolation
# Compare every prim, attribute value and relationship of the healthy and damaged compositions; only the damage subtree may be new, only the declared host holes may change, and every semantic label must be unchanged.

# %%
# Diff the healthy and damaged compositions.
diff_started = time.perf_counter()
print(f"[composer diff start] healthy={healthy_root.name} damaged={damaged_root.name} subtree={written['subtree_root']} host={written['host_prim']} declared_hole_faces={len(written['host_hole_faces'])}", flush=True)
composed = dl.composed_diff(healthy_root, damaged_root, [written["subtree_root"]], {written["host_prim"]: written["host_hole_faces"]})
written["composed_isolation"] = composed
scene_lib.write_json_atomic(SCENE_ROOT / "isolation.json", {"layer": written["isolation"], "composed": composed})
isolation_rows.append({"global_anomaly_id": scene_gid, "check": "composed diff", "status": composed["status"], "specs_inside": composed["added_prims"], "specs_outside": len(composed["added_outside_subtrees"]), "violations": len(composed["changed_outside_declared"]) + len(composed["missing_prims"])})
pd.DataFrame(isolation_rows).to_csv(TABLES / "isolation.csv", index=False)
print(f"[composer diff done] status={composed['status']} healthy_prims={composed['healthy_prims']} damaged_prims={composed['damaged_prims']} added={composed['added_prims']} attributes={composed['attributes_compared']} label_prims={composed['label_prims_compared']} changed={composed['changed_outside_declared'][:3]} elapsed_s={time.perf_counter() - diff_started:.1f}", flush=True)
display(pd.DataFrame(isolation_rows))
if composed["status"] != "PASS":
    raise RuntimeError(f"the damaged composition changes the scene outside its declared subtree and holes: {composed['changed_outside_declared'][:5]}")

# %% [markdown]
# ### 5.4 Truth Records
# Write one truth record per anomaly, validated against the shared schema and carried only under `simulator_truth.damage_labels`; observability joins after the captures. Every record carries the pinned stage's sunshield in-plane extent against the published figure (D-apmc5-348), the observability rule (D-apmc5-346), the relief-filter state and the LWIR input hook (D-apmc5-349); the scene member also carries its MDL materials and their flat-patch proof (D-apmc5-347).

# %%
# Build and validate the truth records.
def truth_record(record: dict) -> dict:
    """The truth record of one authored anomaly."""
    gid = record["global_anomaly_id"]
    field, site, written, host = fields[gid], sites[gid], layers[gid], hosts[gid]
    center, tangent, bitangent, normal = (np.asarray(v, dtype=np.float64) for v in site["frame"])
    size = field.metrics["damage_diameter_m"]
    return {"schema": "anomaly_scene_truth_v1", "status": "authored", "target": TARGET, "global_anomaly_id": gid, "anomaly_key": f"A{gid:04d}", "family_class": record["family_class"], "registry_family": host["registry_family"], "family": host["registry_family"],
            "content_label": record["content_label"], "seed": SEED, "rng_seed": site["rng_seed"], "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")},
            "host": {k: v for k, v in host.items() if k != "prims"}, "prim": written["host_prim"], "anomaly_prim": written["patch_prim"], "semantic_class": host["semantic_class"],
            "centroid_world_m": (center * METERS_PER_UNIT).tolist(), "surface_normal_world": normal.tolist(), "surface_tangent_world": tangent.tolist(), "surface_bitangent_world": bitangent.tolist(),
            "characteristic_size_m": size, "characteristic_size_meaning": "diameter enclosing the damaged cells (coating lost or delaminated, spall, residue) at the configured percentile",
            "physical": {"damage_diameter_m": size, "relief_diameter_m": field.metrics["relief_diameter_m"], "relief_footprint_m": 2 * field.extent_m, "relief_footprint_meaning": "diameter of the physics-resolved displacement map disc; the relief continues past it at the map edge level", "level_diameter_m": field.metrics["diameter_at_level"], "depth_m": field.metrics["depth"], "rim_height_m": field.metrics["rim_height"],
                         "outer_level_m": field.metrics["outer_level_m"], "class_cells": field.metrics["class_cells"], "map_cell_m": field.cell_m, "map_extent_m": field.extent_m},
            "physics": {"run_of_record": record["physics"]["run_of_record"], "attempt_id": cp1b["attempt_id"], "attempt_commit": cp1b["source"]["commit"], "sealed_record": str(SEALED_CP1B), "sealed": (SEALED_CP1B / "seal.json").is_file(),
                        "case": field.case, "rule": field.rule, "coating_thickness_m": field.metrics["coating_thickness_m"], "tension_floor_pa": field.metrics["tension_floor_pa"], "metrics_table": field.provenance["metrics_table"],
                        "metrics_table_sha256": field.provenance["metrics_table_sha256"], "first_dump": field.provenance["first_dump"], "last_dump": field.provenance["last_dump"], "time_s": field.provenance["time_s"],
                        "reproduction_check": field.metrics["repro_check"], "note": record["physics"].get("note")},
            "damage_layer": {k: written[k] for k in ("layer", "layer_sha256", "subtree_root", "patch_prim", "host_hole_faces", "vertices", "faces", "vertex_spacing_m", "faces_per_class", "faces_without_measured_optics", "ramp", "points_precision", "float32_step_at_local_extent_m")}
                            | {"isolation": written["isolation"]["status"], "composed_isolation": written.get("composed_isolation", {}).get("status", "not_composed")},
            "materials": written["materials"], "material_tables": {name: table_rows[str(spec_row["table"])] for name, spec_row in layer_specs[gid].items()},
            "site": {"seed_face": site["seed_face"], "patch_faces": len(site["patch"]), "patch_attempt": site["attempt"], "inscribed_radius_m": site["evaluation"]["inscribed_radius"] * METERS_PER_UNIT, "facing_reference_view": reference["name"]},
            "resolvable_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if size >= float(r["resolvable_m"])], "below_resolution_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if size < float(r["resolvable_m"])],
            "truth_access": registry["truth_access"]["register_field"], "authored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def find_key(node, key: str):
    """The first value under a key anywhere in a nested configuration."""
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = find_key(value, key)
            if found is not None:
                return found
    return None


# D-apmc5-348: the pinned stage's sunshield in-plane extent against the published figure, measured on the GPU
reference_dimensions = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/reference_dimensions.yaml").read_text(encoding="utf-8"))
published = find_key(reference_dimensions, "sunshield_length_m")
membrane_rows = []
for prim in tqdm(list(selected_meshes(source_stage, {"semantic_classes": [SUNSHIELD_CLASS]})), desc="sunshield layers"):
    local = cp.asarray(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64))
    matrix = cp.asarray(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=np.float64))
    world_pts = (cp.concatenate([local, cp.ones((local.shape[0], 1))], axis=1) @ matrix)[:, :3] * METERS_PER_UNIT
    centred = world_pts - world_pts.mean(axis=0)
    _, _, axes_pca = cp.linalg.svd(centred, full_matrices=False)
    along = centred @ axes_pca.T
    membrane_rows.append({"prim": str(prim.GetPath()), "points": int(local.shape[0]), "extent_a_m": float(along[:, 0].max() - along[:, 0].min()), "extent_b_m": float(along[:, 1].max() - along[:, 1].min()),
                          "axis_x_extent_m": float(world_pts[:, 0].max() - world_pts[:, 0].min())})
if not membrane_rows or published is None:
    raise RuntimeError(f"sunshield deviation needs {SUNSHIELD_CLASS} meshes ({len(membrane_rows)}) and sunshield_length_m in reference_dimensions.yaml ({published is not None})")
model_extent = max(row["extent_a_m"] for row in membrane_rows)
scene_deviation = {"decision": "D-apmc5-348", "quantity": "sunshield in-plane extent (largest principal-axis extent over the membrane layers)", "semantic_class": SUNSHIELD_CLASS,
                   "model_m": model_extent, "model_axis_x_m": max(row["axis_x_extent_m"] for row in membrane_rows), "published_m": float(published["value"]), "published_source_url": published.get("source_url"),
                   "deviation_m": model_extent - float(published["value"]), "deviation_fraction": (model_extent - float(published["value"])) / float(published["value"]), "per_layer": membrane_rows,
                   "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}"}
print(f"[composer sunshield] layers={len(membrane_rows)} model_extent_m={model_extent:.4f} axis_x_m={scene_deviation['model_axis_x_m']:.4f} published_m={published['value']} deviation_m={scene_deviation['deviation_m']:.4f} fraction={scene_deviation['deviation_fraction']:.4f}", flush=True)
display(pd.DataFrame(membrane_rows))
truths = {record["global_anomaly_id"]: truth_record(record) for record in tqdm(physics_records, desc="truth records")}
for gid, truth in truths.items():
    truth["scene_deviation"] = scene_deviation
    truth["observability_rule"] = {"decision": "D-apmc5-346", "rule": "truth keeps both footprints, coating loss and relief; each capture's observable flag is the contrast measured in that capture, per footprint and channel, while status keeps the resolution precedence"}
    truth["lwir"] = {"decision": "D-apmc5-349", "status": "input_hook_only", "owner": "lane L7", "input": LWIR_INPUT or None, "input_sha256": sha256_file(Path(LWIR_INPUT)) if LWIR_INPUT else None}
    truth["relief_filter"] = relief_filter_record if gid == ripple_gid else {"applied": False, "reason": "not the scene member"}
truths[scene_gid]["materials_v2"] = {"decision": "D-apmc5-347", "mdl": f"materials/{mdl_path.name}", "mdl_sha256": sha256_file(mdl_path), "material_layer": f"layers/{material_layer_path.name}", "material_layer_sha256": sha256_file(material_layer_path),
                                     "isolation": material_isolation["status"], "bound": material_layer["bound"], "model": "df::measured_curve_factor over df::microfacet_ggx_smith_bsdf, curve sampled uniformly in incidence angle",
                                     "classes": {cls: {"table": Path(mdl_specs[cls]["table"]).name, "film_table": Path(mdl_specs[cls]["film_table"]).name if mdl_specs[cls].get("film_table") else None,
                                                       "film_thickness_nm": mdl_specs[cls].get("film_thickness_nm"), "film_thickness_basis": mdl_specs[cls].get("film_thickness_basis"), "roughness": mdl_specs[cls]["roughness"],
                                                       "roughness_basis": mdl_specs[cls].get("roughness_basis"), "normal_rgb": curves[cls]["normal_rgb"], "grazing_rgb": curves[cls]["curve"][-1]} for cls in curves},
                                     "channel_rule": "band reflectance: the spectral mean over each Rec.709 primary's principal positive sensitivity lobe under D65, not clipped colorimetric RGB",
                                     "fresnel_proof": {"verdict": fresnel_verdict, "worst_abs_residual": fresnel_worst, "tolerance": FRESNEL_TOLERANCE, "angles_deg": FRESNEL_ANGLES_DEG, "reference": "dtlib.abeles_ref characteristic-matrix solver",
                                                       "table": "attempt outputs/tables/fresnel_patch.csv", "red_band_table": "attempt outputs/tables/red_band_check.csv"}}
truths[scene_gid]["material_tables"]["delaminated_coating_overcoat"] = table_rows[str(overcoat_table)]
for gid, rec in writer_materials.items():
    truths[gid]["materials_v2"] = {"decision": "D-apmc5-347", "mdl": Path(rec["mdl"]).relative_to(layer_dirs[gid]).as_posix(), "mdl_sha256": rec["mdl_sha256"], "material_layer": Path(rec["layer"]).name,
                                   "material_layer_sha256": sha256_file(Path(rec["layer"])), "isolation": rec["isolation"], "bound": rec["bound"], "normal_rgb": rec["normal_rgb"]}
    if "delaminated_coating" in mdl_specs_by_gid[gid]:
        truths[gid]["material_tables"]["delaminated_coating_overcoat"] = table_rows[str(overcoat_table)]
for gid, truth in truths.items():
    jsonschema.validate(truth, truth_schema)
    print(f"[composer truth] id={gid} key={truth['anomaly_key']} size_m={truth['characteristic_size_m']:.4g} resolvable_at={truth['resolvable_at_ranges_m']} below_at={truth['below_resolution_at_ranges_m']} schema=PASS", flush=True)
scene_truth = [truths[scene_gid]]
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document(scene_truth, [], registry["truth_access"]["rule"]))
scene_lib.write_json_atomic(WRITER / "writer_exercise_truth.json", scene_lib.truth_document([truths[r["global_anomaly_id"]] for r in physics_records if not r["scene_member"]], [], registry["truth_access"]["rule"]))
print(f"[composer truth] scene={SCENE_ROOT / 'truth/simulator_truth.json'} writer_exercise={WRITER / 'writer_exercise_truth.json'}", flush=True)

# %% [markdown]
# ## 6. Target Swap Records
# Run the same composer inputs for the swap target from its configuration alone: resolve each record's host on the swap target's pinned scene and write the explicit not-applicable record its configuration gives.

# %%
# Resolve hosts and not-applicable records on the swap target.
sampler.set_phase("swap")
swap_config = scene_lib.load_target_config(PACKAGE_ROOT, SWAP_TARGET)
swap_registry = fault_registry.load(PACKAGE_ROOT / swap_config["fault_registry"])
swap_report = fault_registry.validate(swap_registry, PACKAGE_ROOT)
if swap_report["problems"]:
    raise RuntimeError(f"{SWAP_TARGET} registry has problems: {swap_report['problems'][:3]}")
swap_pin = scene_lib.resolve_pin(swap_config["scene_pin"], ASSETS_ROOT, CURRENT_CSV)
swap_stage = Usd.Stage.Open(swap_pin["file"])
swap_records = []
for record in tqdm(swap_config["test_records"], desc=f"{SWAP_TARGET} records"):
    host = scene_lib.resolve_host(swap_stage, record, swap_registry, PACKAGE_ROOT)
    if record.get("not_applicable"):
        row = scene_lib.not_applicable(record, SWAP_TARGET, host, record["not_applicable"])
    else:
        raise RuntimeError(f"{SWAP_TARGET} record {record['global_anomaly_id']} names physics; the swap target has no gated physics in this run")
    row["scene_pin"] = {k: swap_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256", "pin_is_current")}
    row["rng_seed"] = SEED + int(record["global_anomaly_id"])
    swap_records.append(row)
    print(f"[composer swap] target={SWAP_TARGET} id={record['global_anomaly_id']} class={record['family_class']} host_status={host['status']} family={host.get('registry_family')} host_class={host.get('semantic_class')} meshes={host['meshes']} status={row['status']}", flush=True)
scene_lib.write_json_atomic(SWAP / f"{SWAP_TARGET}_records.json", {"schema": "anomaly_scene_swap_records_v1", "target": SWAP_TARGET, "config": swap_config["_path"].replace(str(PACKAGE_ROOT) + "/", ""), "config_sha256": swap_config["_sha256"],
                                                                  "scene_pin": swap_records[0]["scene_pin"] if swap_records else None, "records": swap_records, "same_composer_as": TARGET})
display(pd.DataFrame([{"global_anomaly_id": r["global_anomaly_id"], "family_class": r["family_class"], "host_status": r["host_resolution"].get("status"), "host_family": r["host_resolution"].get("registry_family"),
                       "host_class": r["host_resolution"].get("semantic_class"), "host_meshes": r["host_resolution"].get("meshes"), "status": r["status"]} for r in swap_records]))

# %% [markdown]
# ## 7. Validation Renders
# Render the healthy and damaged roots with RTX path tracing from the same views, exposure, resolution and sample count, with the family preset's published Kit contract; the published reference view calibrates the renderer response in both launches.

# %% [markdown]
# ### 7.1 Capture Views
# Name each view by state, lighting preset and role so the two launches, one per state, write every preset into one folder without collisions; the lighting variant switches per view.

# %%
# Build the matched capture views of both states.
print('[anomaly_scene_composer_v2] Build the matched capture views of both states', flush=True)
calibration = {"name": "calibration", "position": reference["position"], "look_at": reference["look_at"], "focal_length_mm": reference["focal_length_mm"], "horizontal_aperture_mm": reference["horizontal_aperture_mm"],
               "tag": f"published {reference['name']}", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": preset}]}
CAPTURE_KEYS = ("position", "look_at", "up", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "tag", "require_semantic_classes")
# one launch per state carries every preset, switching the lighting variant per view so Kit starts twice rather than twice per preset
capture_views = {}
for state in tqdm(("healthy", "damaged"), desc='anomaly_scene_composer_v2: Build the matched capture views o', leave=False):
    rows = [{**{k: v for k, v in calibration.items() if k in CAPTURE_KEYS}, "name": f"{state}__calibration", "auxiliary_variants": calibration["auxiliary_variants"]}]
    for render_preset in render_presets:
        for view in views:
            row = {k: v for k, v in view.items() if k in CAPTURE_KEYS}
            row.update(name=f"{state}__{render_preset}__{view['name']}", auxiliary_variants=[{"prim": "/World/Environment", "set": "lighting", "selection": render_preset}])
            rows.append(row)
    capture_views[state] = rows
print(f"[composer views] presets={render_presets} views_per_state={len(capture_views['healthy'])} resolution={model['width']}x{model['height']} spp={spp} exposure_s={exposure['exposure_time_s']} contract={contract.name}", flush=True)
scene_lib.write_json_atomic(SCENE_ROOT / "views.json", views)
scene_lib.write_json_atomic(SCENE_ROOT / "lighting_presets.json", {"owner": "/World/Environment", "variant_set": "lighting", "presets": lighting, "rendered": render_presets})

# %% [markdown]
# ### 7.2 Capture Launches
# Launch the pinned Isaac Sim container as a step of this allocation once per state and preset; the damaged launch runs beside the device probe, which samples the granted GPU for its window and writes its summary. A launch whose report passed on identical stage, layer and view digests is reused, with a cache line naming its age.

# %%
# Run the healthy and damaged captures with the device probe beside the damaged launch.
sampler.set_phase("render")
job_id, visible = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not job_id or not visible:
    raise RuntimeError("labelled renders require an active Slurm GPU allocation")
capture_reports, probe_paths = {}, {}
# captures stay in the attempt: their reports name the run folder, so they join the scene folder only from the sealed record
RENDER_ROOT = OUTPUT_ROOT / "renders"
for state, rows in tqdm(list(capture_views.items()), desc="capture launches"):
    out = RENDER_ROOT
    out.mkdir(parents=True, exist_ok=True)
    views_path = out / f"views_{state}.json"
    scene_lib.write_json_atomic(views_path, rows)
    stage_path = healthy_root if state == "healthy" else damaged_root
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(stage_path), "--out-dir", str(out), "--views", str(views_path), "--width", str(model["width"]), "--height", str(model["height"]),
               "--total-spp", str(spp), "--report", str(out / f"capture_report_{state}.json"), "--contract", str(contract), "--exposure-mode", "fixed", "--exposure-calibration-view", f"{state}__calibration",
               "--png", "container", "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
               "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma",
               "--annotators", "rgb,HdrColor,distance_to_camera,normals,semantic_segmentation,instance_segmentation,instance_id_segmentation", "--semantic-types", "class",
               "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")]
    stage_digest = hashlib.sha256("".join(sha256_file(p) for p in (stage_path, camera_layer, *([LAYER_ROOT / written["layer"], material_layer_path, mdl_path] if state == "damaged" else []))).encode() + views_path.read_bytes()).hexdigest()
    stamp = out / f"capture_{state}.inputs_sha256"
    previous = out / f"capture_report_{state}.json"
    if stamp.is_file() and stamp.read_text().strip() == stage_digest and previous.is_file() and json.loads(previous.read_text(encoding="utf-8")).get("status") == "MEASURED":
        capture_reports[state] = json.loads(previous.read_text(encoding="utf-8"))
        age_s = file_age_s(previous)
        print(f"[composer capture cache hit] presets={render_presets} state={state} inputs_sha256={stage_digest[:12]} report={previous} age_s={age_s:.0f} saved_s={capture_reports[state].get('elapsed_s')}", flush=True)
        continue
    print(f"[composer capture cache miss] presets={render_presets} state={state} inputs_sha256={stage_digest[:12]} previous_report={previous.is_file()}", flush=True)
    probe = None
    if state == "damaged":
        probe_paths[state] = PROBE / f"gpu_probe_{state}.json"
        probe = subprocess.Popen(["jwst-gpu-preflight", "probe", "--seconds", str(PROBE_S), "--uuid", GPU_UUID, "--out", str(probe_paths[state])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f"[composer probe start] pid={probe.pid} seconds={PROBE_S} uuid={GPU_UUID} out={probe_paths[state]}", flush=True)
    launch_started = time.perf_counter()
    print(f"[composer capture start] presets={render_presets} state={state} stage={stage_path.name} views={len(rows)} image={container.DEFAULT_IMAGE} log={out / f'capture_{state}.log'}", flush=True)
    container.run_step(command, log_path=out / f"capture_{state}.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                       env={"DT_KIT_CONTRACT": str(contract), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=True)
    if probe is not None:
        output, _ = probe.communicate()
        print(f"[composer probe done] returncode={probe.returncode} out={probe_paths[state]} tail={output.strip().splitlines()[-3:] if output else []}", flush=True)
    capture_reports[state] = json.loads((out / f"capture_report_{state}.json").read_text(encoding="utf-8"))
    report_row = capture_reports[state]
    if report_row.get("status") != "MEASURED":
        raise RuntimeError(f"capture did not pass: presets={render_presets} state={state} status={report_row.get('status')} failure={report_row.get('failure')}")
    stamp.write_text(stage_digest + "\n", encoding="utf-8")
    print(f"[composer capture done] presets={render_presets} state={state} views={report_row.get('views')} peak_device_mib={report_row.get('memory_peak', {}).get('peak_device_used_mib')} elapsed_s={time.perf_counter() - launch_started:.1f}", flush=True)

# %% [markdown]
# ### 7.3 Capture Cost
# Tabulate the render time of every view and the peak device memory of every launch from the capture reports and sidecars, with the device probe's summary.

# %%
# Tabulate GPU time and memory per view and launch.
cost_rows = []
for state, rows in tqdm(capture_views.items(), desc='anomaly_scene_composer_v2: Tabulate GPU time and memory per ', leave=False):
    out = RENDER_ROOT
    report_row = capture_reports[state]
    for row in rows:
        sidecar = json.loads((out / f"{row['name']}.sidecar.json").read_text(encoding="utf-8"))
        cost_rows.append({"preset": row["auxiliary_variants"][0]["selection"], "state": state, "view": row["name"], "render_s": sidecar["timing"]["render_s"], "view_total_s": sidecar["timing"]["view_total_s"], "spp": sidecar.get("total_spp"), "width": sidecar.get("width"), "height": sidecar.get("height"),
                          "launch_elapsed_s": report_row.get("elapsed_s"), "launch_peak_device_mib": report_row.get("memory_peak", {}).get("peak_device_used_mib"),
                          "launch_peak_process_mib": report_row.get("memory_peak", {}).get("peak_process_mib"), "memory_attribution": report_row.get("memory_peak", {}).get("attribution"), "memory_measured": report_row.get("memory_peak", {}).get("measured")})
cost = pd.DataFrame(cost_rows)
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
probes = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in probe_paths.items() if path.is_file()}
render_probe = {"job": job_id, "gpu_uuid": GPU_UUID, "counters_scope": "nvidia-smi and NVML report the whole shared card, so SM and memory include co-tenant jobs; per-view render time and the capture's own memory probe are this job's cost", "gres": os.environ.get("SLURM_JOB_GRES") or os.environ.get("SLURM_GRES"), "budget": budget, "views_per_launch": len(capture_views["healthy"]),
                "render_s_median": float(cost.render_s.median()), "render_s_max": float(cost.render_s.max()), "launch_elapsed_s": cost.groupby("state").launch_elapsed_s.first().to_dict(),
                "launch_peak_device_mib": cost.groupby("state").launch_peak_device_mib.first().to_dict(), "launch_peak_process_mib": cost.groupby("state").launch_peak_process_mib.first().to_dict(),
                "fresnel_launch_elapsed_s": patch_report.get("elapsed_s"), "fresnel_launch_peak_device_mib": patch_report.get("memory_peak", {}).get("peak_device_used_mib"),
                "budget_mib": float(subprocess.run(["jwst-gpu-budget", "--mib"], capture_output=True, text=True).stdout.strip() or "nan"), "device_probe": probes}
scene_lib.write_json_atomic(PROBE / "render_probe.json", {k: (v if not isinstance(v, dict) else {str(kk): vv for kk, vv in v.items()}) for k, v in render_probe.items()})
print(f"[composer cost] render_s median={render_probe['render_s_median']:.1f} max={render_probe['render_s_max']:.1f} launches={render_probe['launch_elapsed_s']} card_peak_mib={render_probe['launch_peak_device_mib']} kit_process_peak_mib={render_probe['launch_peak_process_mib']} budget_mib={render_probe['budget_mib']} probe={PROBE / 'render_probe.json'}", flush=True)
display(cost)

# %% [markdown]
# ## 8. Observability
# Measure each matched pair from its buffers: damage pixels inside the anomaly's physical footprint on the patch instance, contrast above the same-prim surround quantile, and the projected footprint against the resolvable pixel count. Below resolution outranks every other state.

# %% [markdown]
# ### 8.1 Matched Pair Measurement
# Measure every role of every rendered preset twice: on the coating-loss disc the truth names, and on the whole physics-resolved relief disc, whose surround band lies outside every displaced cell. Record the site's largest change beside the rest of the frame, so a sub-pixel feature that still changes a pixel is visible in the numbers. Copy every mask into the scene folder.

# %%
# Measure observability of every matched pair.
sampler.set_phase("observability")
truth = truths[scene_gid]
CHANGE_MIN = float(os.environ.get("G1_12S_RGB_CHANGE_MIN", str(1 / 255)))


def contrast_observable(measured: dict) -> bool:
    """D-apmc5-346: a footprint is observable in a capture when its pixels stand out from the same-prim surround of that capture, whatever its projected size."""
    return bool(measured["contrast_threshold"] is not None and measured["damage_pixels"] and measured["contrast_pixels"] >= measured["resolvable_threshold_px"]
                and measured["contrast_fraction"] >= measured["contrast_fraction_required"])


obs_rows = []
(SCENE_ROOT / "masks").mkdir(parents=True, exist_ok=True)
for render_preset in tqdm(render_presets, desc="presets"):
    out = RENDER_ROOT
    for view in views:
        tag = f"{render_preset}__{view['name']}"
        pair = {"id": f"{truth['anomaly_key']}__{tag}", "healthy_view": f"healthy__{tag}", "damaged_view": f"damaged__{tag}"}
        measured = measure_pair(out, pair, truth)
        # the coating-loss disc leaves the uplifted rim in the surround band, so a second footprint covers the whole physics-resolved relief disc
        relief = measure_pair(out, {**pair, "id": f"{pair['id']}__relief"}, {**truth, "characteristic_size_m": truth["physical"]["relief_footprint_m"]})
        site_stats = scene_lib.site_change(out, pair["healthy_view"], pair["damaged_view"], measured["projected_center_px"], relief["projected_footprint_px"] / 2 + RESOLVABLE_PX, CHANGE_MIN)
        for row in (measured, relief):
            shutil.copy2(out / row["mask"], SCENE_ROOT / "masks" / row["mask"])
        truth.setdefault("observability", {})[f"{render_preset}/{view['name']}"] = {**measured, "range_m": view["range_m"], "range_quantity": view["range_quantity"], "preset": render_preset,
                                                                                   "mask": f"masks/{measured['mask']}", "render_root": "attempt outputs/renders, joins the scene from the sealed record",
                                                                                   "relief_footprint": {**relief, "mask": f"masks/{relief['mask']}"}, "site_change": site_stats,
                                                                                   "channels": {"render_rgb": {"coating_loss_observable": contrast_observable(measured), "relief_observable": contrast_observable(relief), "denoiser": json.loads((out / f"{pair['damaged_view']}.sidecar.json").read_text(encoding="utf-8")).get("denoiser")}}}
        obs_rows.append({"channel": "render_rgb", "preset": render_preset, "view": view["name"], "coating_loss_observable": contrast_observable(measured), "relief_observable": contrast_observable(relief), "range_m": view["range_m"], "quantity": view["range_quantity"], "status": measured["status"], "footprint_px": measured["projected_footprint_px"],
                         "resolvable_px": measured["resolvable_threshold_px"], "damage_pixels": measured["damage_pixels"], "contrast_pixels": measured["contrast_pixels"], "rgb_mae_damage": measured["rgb_mae_damage"],
                         "rgb_mae_band": measured["rgb_mae_band"], "contrast_threshold": measured["contrast_threshold"], "patch_instance_pixels": measured["replacement_instance_pixels"], "host_pixels": measured["healthy_target_pixels"],
                         "pixel_footprint_m": measured["pixel_footprint_m"], "relief_status": relief["status"], "relief_footprint_px": relief["projected_footprint_px"], "relief_damage_pixels": relief["damage_pixels"],
                         "relief_contrast_pixels": relief["contrast_pixels"], "relief_rgb_mae": relief["rgb_mae_damage"], "relief_rgb_mae_band": relief["rgb_mae_band"], "site_radius_px": site_stats["radius_px"],
                         "site_max_rgb8": site_stats["site_max_rgb8"], "site_pixels_changed": site_stats["site_pixels_changed"], "outside_p99_rgb8": site_stats["outside_p99_rgb8"], "outside_max_rgb8": site_stats["outside_max_rgb8"]})
        print(f"[composer observability] preset={render_preset} view={view['name']} range_m={view['range_m']:.4g} status={measured['status']} footprint_px={measured['projected_footprint_px']:.3g} damage_px={measured['damage_pixels']} contrast_px={measured['contrast_pixels']} rgb_mae={measured['rgb_mae_damage']}", flush=True)
        print(f"[composer observability] preset={render_preset} view={view['name']} relief_status={relief['status']} relief_px={relief['projected_footprint_px']:.3g} relief_damage_px={relief['damage_pixels']} relief_contrast_px={relief['contrast_pixels']} site_max_rgb8={site_stats['site_max_rgb8']:.0f} site_changed_px={site_stats['site_pixels_changed']} outside_p99_rgb8={site_stats['outside_p99_rgb8']:.1f} outside_max_rgb8={site_stats['outside_max_rgb8']:.0f}", flush=True)
observability = pd.DataFrame(obs_rows)
observability.to_csv(TABLES / "observability.csv", index=False)
display(observability)

# %% [markdown]
# ### 8.2 Inspector Camera & Range Channels
# Pass every matched capture through the inspector camera model of `interface/v2/inspector_spec_v1.yaml` (Poisson signal electrons, Gaussian temporal dark noise, saturation, 12-bit ADC, display encoding) at the sheet exposure and at the exposure-change confounder's stops, each frame with its own seeded draw, and measure both footprints again on the noisy pair. The frames enter the camera model after the renderer's denoiser, whose state each record carries. The range channel reads the boresight return of the healthy and damaged captures, adds the sheet's error and its dropout on the mirror classes, and tests the change against that error.

# %%
# Measure observability through the camera model at every exposure stop and through the range channel.
sampler.set_phase("sensor")
cam_model = sensor_model.camera_model(spec)
rng_model = sensor_model.range_model(spec)
target_config = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/target.yaml").read_text(encoding="utf-8"))
specular_classes = {c.strip() for c in str(find_key(target_config, "GLARE_NUMERATOR_CLASSES")["value"]).split(",")}
host_specular = truth["semantic_class"] in specular_classes
print(f"[composer sensor] camera={ {k: cam_model[k] for k in ('quantum_efficiency', 'temporal_dark_noise_e', 'saturation_capacity_e', 'adc_bits', 'exposure_s')} } range={ {k: rng_model[k] for k in ('sigma_floor_m', 'sigma_fraction_of_range', 'dropout', 'maximum_range_m')} } host_class={truth['semantic_class']} specular_classes={sorted(specular_classes)} dropout_applies={host_specular}", flush=True)
SENSOR_ROOT = RENDER_ROOT / "sensor"
sensor_rows = []
for render_preset, view, stops in tqdm([(p, v, s) for p in render_presets for v in views for s in EXPOSURE_STOPS], desc="camera model"):
    tag = f"{render_preset}__{view['name']}"
    dst = SENSOR_ROOT / f"ev{stops:+g}"
    draws = {state: sensor_model.sensor_view(RENDER_ROOT, dst, f"{state}__{tag}", cam_model, 2.0 ** stops, sensor_model.draw_seed(SEED, scene_gid, render_preset, view["name"], state, f"ev{stops:+g}")) for state in ("healthy", "damaged")}
    pair = {"id": f"{truth['anomaly_key']}__{tag}__ev{stops:+g}", "healthy_view": f"healthy__{tag}", "damaged_view": f"damaged__{tag}"}
    loss = measure_pair(dst, pair, truth)
    relief = measure_pair(dst, {**pair, "id": f"{pair['id']}__relief"}, {**truth, "characteristic_size_m": truth["physical"]["relief_footprint_m"]})
    channel = f"camera_ev{stops:+g}"
    record = {"exposure_s": cam_model["exposure_s"] * 2.0 ** stops, "exposure_stops": stops, "coating_loss": {k: loss[k] for k in ("status", "damage_pixels", "contrast_pixels", "contrast_threshold", "rgb_mae_damage", "rgb_mae_band")},
              "relief": {k: relief[k] for k in ("status", "damage_pixels", "contrast_pixels", "contrast_threshold", "rgb_mae_damage", "rgb_mae_band")}, "coating_loss_observable": contrast_observable(loss),
              "relief_observable": contrast_observable(relief), "draws": draws, "denoiser_before_sensor": draws["damaged"]["denoiser_before_sensor"]}
    truth["observability"][f"{render_preset}/{view['name']}"]["channels"][channel] = record
    sensor_rows.append({"channel": channel, "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": loss["status"], "coating_loss_observable": record["coating_loss_observable"],
                        "relief_status": relief["status"], "relief_observable": record["relief_observable"], "contrast_pixels": loss["contrast_pixels"], "relief_contrast_pixels": relief["contrast_pixels"],
                        "contrast_threshold": loss["contrast_threshold"], "mean_signal_e": draws["damaged"]["mean_signal_e"], "saturated_fraction": draws["damaged"]["saturated_fraction"]})
    print(f"[composer camera model] preset={render_preset} view={view['name']} ev={stops:+g} exposure_s={record['exposure_s']:.4g} loss={loss['status']} loss_obs={record['coating_loss_observable']} relief={relief['status']} relief_obs={record['relief_observable']} contrast_px={loss['contrast_pixels']}/{relief['contrast_pixels']} mean_e={draws['damaged']['mean_signal_e']:.0f} sat={draws['damaged']['saturated_fraction']:.4f}", flush=True)
for render_preset, view in tqdm([(p, v) for p in render_presets for v in views], desc="range channel"):
    tag = f"{render_preset}__{view['name']}"
    ranged = sensor_model.range_pair(RENDER_ROOT, f"healthy__{tag}", f"damaged__{tag}", rng_model, host_specular, RANGE_SAMPLES, sensor_model.draw_seed(SEED, scene_gid, render_preset, view["name"], "range"), RANGE_DETECT_SIGMA)
    truth["observability"][f"{render_preset}/{view['name']}"]["channels"]["range"] = ranged
    sensor_rows.append({"channel": "range", "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": "measured" if ranged["valid_pairs"] else "dropout",
                        "coating_loss_observable": ranged["observable"], "relief_observable": ranged["observable"], "true_delta_m": ranged["true_delta_m"], "sigma_m": ranged["sigma_m"], "snr_single_sample": ranged["snr_single_sample"]})
    print(f"[composer range] preset={render_preset} view={view['name']} boresight_m={ranged['healthy_range_m']:.4f} true_delta_m={ranged['true_delta_m']:.3g} sigma_m={ranged['sigma_m']:.3g} snr={ranged['snr_single_sample']:.3g} valid={ranged['valid_pairs']}/{ranged['samples']} dropout_p={ranged['dropout_probability']} observable={ranged['observable']}", flush=True)
for key in truth["observability"]:
    truth["observability"][key]["channels"]["lwir"] = {"status": "input_hook_only", "decision": "D-apmc5-349", "input": LWIR_INPUT or None}
channel_table = pd.concat([observability.assign(channel="render_rgb"), pd.DataFrame(sensor_rows)], ignore_index=True)
channel_table.to_csv(TABLES / "observability_channels.csv", index=False)
scene_lib.write_json_atomic(TABLES / "sensor_models.json", {"camera": cam_model, "range": rng_model, "specular_classes": sorted(specular_classes), "host_specular": host_specular})
display(channel_table.pivot_table(index=["preset", "view"], columns="channel", values="coating_loss_observable", aggfunc="first"))
display(channel_table.pivot_table(index=["preset", "view"], columns="channel", values="relief_observable", aggfunc="first"))
jsonschema.validate(truth, truth_schema)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document([truth], [], registry["truth_access"]["rule"]))
display(observability)

# %% [markdown]
# ### 8.3 Healthy, Damaged & Mask
# Show each view's healthy and damaged captures cropped around the projected damage centre, the healthy-to-damaged difference, and the coating-loss mask (red) over the relief mask (green). The figure's sidecar carries the measured numbers.

# %%
# Draw the matched captures with their masks.
print('[anomaly_scene_composer_v2] Draw the matched captures with their masks', flush=True)
rows_shown = [(render_preset, view) for render_preset in render_presets for view in views]
figure, axes = plt.subplots(len(rows_shown), 4, figsize=(16, 4.2 * len(rows_shown)), squeeze=False)
sidecar_rows = []
for (render_preset, view), (ax_h, ax_d, ax_x, ax_m) in zip(rows_shown, axes, strict=True):
    out = RENDER_ROOT
    measured = truth["observability"][f"{render_preset}/{view['name']}"]
    images = {}
    for state in tqdm(("healthy", "damaged"), desc='anomaly_scene_composer_v2: Draw the matched captures with th', leave=False):
        sidecar = json.loads((out / f"{state}__{render_preset}__{view['name']}.sidecar.json").read_text(encoding="utf-8"))
        images[state] = np.load(out / sidecar["buffers"]["rgb"]["path"])[..., :3]
    mask = np.load(SCENE_ROOT / measured["mask"])
    relief_mask = np.load(SCENE_ROOT / measured["relief_footprint"]["mask"])
    u, v = (int(round(c)) for c in measured["projected_center_px"])
    half = max(FIGURE_CROP_PX, int(measured["projected_footprint_px"]))
    window = (slice(max(v - half, 0), v + half), slice(max(u - half, 0), u + half))
    difference = np.abs(images["damaged"].astype(np.float32) - images["healthy"].astype(np.float32)).max(axis=2)
    for axis, image, title in ((ax_h, images["healthy"][window], "healthy"), (ax_d, images["damaged"][window], "damaged")):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(f"{view['name']} {view['range_m']:.3g} m {title}")
    shown = ax_x.imshow(difference[window], cmap="magma", interpolation="nearest")
    figure.colorbar(shown, ax=ax_x, label="max channel change (RGB8)")
    ax_x.set_title("difference")
    ax_m.imshow(np.stack((mask[window], relief_mask[window], np.zeros_like(mask[window])), axis=-1).astype(np.float32), interpolation="nearest")
    ax_m.set_title(f"loss {measured['status']} {measured['projected_footprint_px']:.2g} px; relief {measured['relief_footprint']['status']} {measured['relief_footprint']['projected_footprint_px']:.2g} px", fontsize=8)
    for axis in (ax_h, ax_d, ax_x, ax_m):
        axis.axis("off")
    sidecar_rows.append({"preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": measured["status"], "relief_status": measured["relief_footprint"]["status"], "site_max_rgb8": measured["site_change"]["site_max_rgb8"],
                         "footprint_px": measured["projected_footprint_px"], "damage_pixels": measured["damage_pixels"],
                         "contrast_pixels": measured["contrast_pixels"], "crop_window_px": [int(window[1].start), int(window[0].start), 2 * half], "difference_max": float(difference[window].max())})
figure.tight_layout()
figure.savefig(FIGURES / "healthy_damaged_mask.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "healthy_damaged_mask.sidecar.json", {"rows": sidecar_rows, "scene": scene_name, "content_label": truth["content_label"], "run_id": ATTEMPT_ROOT.name})
plt.show()
print(f"[composer figure] saved {FIGURES / 'healthy_damaged_mask.png'} rows={len(sidecar_rows)}", flush=True)

# %% [markdown]
# ### 8.4 Rim Ripple In The Diagnostic View
# Read the diagnostic view's patch pixels against their radius on the surface, from the distance buffer and the truth's tangent frame, and measure the residual's wavelength and its shell-phase harmonic in the rim window; the earlier unfiltered render named by the knob is measured the same way.

# %%
# Measure the rim ripple in the rendered diagnostic views.
print('[anomaly_scene_composer_v2] Measure the rim ripple in the rendered diagnostic views', flush=True)
shells, _ = ripple_check.shell_radii(ripple_scenario)
rim_window = (rim_radius_m - ripple["rim_half_width_m"], rim_radius_m + ripple["rim_half_width_m"])
render_ripple = {}
render_ripple["this_run"] = ripple_check.render_profile(RENDER_ROOT, f"damaged__{preset}__diagnostic", truth, ripple["bin_m"], ripple["trend_sigma_m"], fields[scene_gid].extent_m, shells, rim_window)
if RIPPLE_REFERENCE_RENDER:
    reference_root = Path(RIPPLE_REFERENCE_RENDER)
    reference_truth = json.loads((reference_root.parents[1] / "scenes" / scene_name / "truth/simulator_truth.json").read_text(encoding="utf-8"))[scene_lib.TRUTH_FIELD[0]][scene_lib.TRUTH_FIELD[1]][0]
    render_ripple["reference_render"] = ripple_check.render_profile(reference_root, "damaged__diagnostic", reference_truth, ripple["bin_m"], ripple["trend_sigma_m"], fields[scene_gid].extent_m, shells, rim_window)
for name, prof in tqdm(render_ripple.items(), desc='anomaly_scene_composer_v2: Measure the rim ripple in the ren', leave=False):
    print(f"[composer render ripple] render={name} buffer={prof['buffer']} pixels={prof['pixels']} pixel_footprint_m={prof['pixel_footprint_m']:.3g} dominant_lambda_m={prof['dominant']['wavelength_m']:.4g} lambda_over_dx={prof['dominant']['wavelength_m'] / ripple['dx_m']:.3f} amp={prof['dominant']['amplitude_m']:.3g} rim_shell_coherence={prof['rim_shell_harmonic']['coherence']:.3f} rim_shell_amp={prof['rim_shell_harmonic']['amplitude_m']:.3g}", flush=True)
scene_lib.write_json_atomic(TABLES / "ripple_render.json", {name: {k: v for k, v in prof.items() if k not in ("r_m", "residual")} for name, prof in render_ripple.items()})
truth["rim_ripple"] = {"map": {k: ripple[k] for k in ("verdict", "wavelength_fixed_fit_m", "wavelength_over_cell_fit", "misfit_follows_cells", "misfit_fixed_in_metres", "rim_corr_with_initial_lattice", "map_inside_uniform_region", "dx_m", "h_m")},
                       "render": {name: {"dominant": prof["dominant"], "rim_shell_harmonic": prof["rim_shell_harmonic"]} for name, prof in render_ripple.items()}, "relief_filter": relief_filter_record}
jsonschema.validate(truth, truth_schema)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document([truth], [], registry["truth_access"]["rule"]))
figure, axis = plt.subplots(figsize=(12, 3.6))
for (name, prof), colour in zip(render_ripple.items(), ("#76b900", "#3a3a3a"), strict=False):
    resid = np.asarray(prof["residual"], dtype=float)
    scale = np.nanstd(resid) or 1.0
    axis.plot(np.asarray(prof["r_m"]) * 1e6, resid / scale, color=colour, lw=0.8, label=f"{name} ({prof['buffer']})")
axis.axvspan(rim_window[0] * 1e6, rim_window[1] * 1e6, color="#76b900", alpha=0.08)
axis.set_xlabel("surface radius um")
axis.set_ylabel("luminance residual / std")
axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "ripple_render.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "ripple_render.sidecar.json", {name: {k: v for k, v in prof.items() if k not in ("r_m", "residual")} for name, prof in render_ripple.items()} | {"run_id": ATTEMPT_ROOT.name})
plt.show()

# %% [markdown]
# ### 8.5 Ripple Resolution Matrix
# Separate the numerical candidates for the rendered ripple from the physics. Rewrite the scene member's micro-mesh at each mesh cell fraction and map spline order, read each mesh back and measure its height and normal-tilt residual, then render the diagnostic view of each at two ranges through one lens. A wavelength that follows the mesh spacing or the spline order is the writer's; one that scales with range follows the pixel footprint; one that holds in metres across all of them is in the relief.

# %% [markdown]
# #### 8.5.1 Variant Meshes
# Write one damage layer and material layer per variant beside the scene and measure each mesh without the renderer.

# %%
# Write the variant meshes and measure their residuals on the host.
sampler.set_phase("ripple_matrix")
RIPPLE_DIR = OUTPUT_ROOT / "ripple_matrix"
RIPPLE_DIR.mkdir(parents=True, exist_ok=True)
scene_key = f"A{scene_gid:04d}"
variant_rows, variant_roots = [], {}
for fraction, order in tqdm(RIPPLE_MESH_VARIANTS, desc="ripple variants"):
    tag = f"mesh{fraction:g}_order{order}"
    vdir = RIPPLE_DIR / tag
    (vdir / "layers").mkdir(parents=True, exist_ok=True)
    print(f"[composer ripple matrix layer start] variant={tag} mesh_cell_fraction={fraction} map_order={order} out={vdir}", flush=True)
    vwritten = dl.write_damage_layer(vdir / "layers" / f"damage_{scene_key}.usda", TARGET_STAGE, fields[scene_gid], sites[scene_gid]["faces"], sites[scene_gid]["frame"], sites[scene_gid]["patch"], sites[scene_gid]["evaluation"],
                                     scene_key, scene_records[0]["family_class"], layer_specs[scene_gid], cmf, illuminant, allow_unsourced=tuple(scene_records[0].get("unsourced_classes", [])),
                                     custom_data={"content_label": scene_records[0]["content_label"], "ripple_variant": tag}, mesh_cell_fraction=fraction, map_order=order)
    if vwritten["subtree_root"] != written["subtree_root"] or vwritten["patch_prim"] != written["patch_prim"]:
        raise RuntimeError(f"variant {tag} authored its patch at {vwritten['patch_prim']}, not the scene's {written['patch_prim']}")
    vmaterial = vdir / "layers" / f"materials_{scene_key}.usda"
    coating_mdl.write_override_layer(vmaterial, mdl_path, vwritten, {cls: {"curve": entry["curve"], "roughness": mdl_specs[cls]["roughness"], "metallic": mdl_specs[cls]["metallic"], "mdl_name": coating_mdl.title_case(cls)} for cls, entry in curves.items()},
                                     [str(vdir / "layers" / vwritten["layer"]), str(TARGET_STAGE)])
    variant_roots[tag] = scene_lib.compose_root(vdir / "anomaly_scene.usda", [f"./layers/{vmaterial.name}", f"./layers/{vwritten['layer']}", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "damaged", "ripple_variant": tag})
    mesh = ripple_check.mesh_profile([str(vdir / "layers" / vwritten["layer"]), str(TARGET_STAGE)], vwritten["patch_prim"], sites[scene_gid]["frame"], METERS_PER_UNIT, ripple["bin_m"], ripple["trend_sigma_m"], fields[scene_gid].extent_m, vwritten["vertex_spacing_m"])
    variant_rows.append({"variant": tag, "mesh_cell_fraction": fraction, "map_order": order, "vertex_spacing_m": vwritten["vertex_spacing_m"], "vertices": vwritten["vertices"], "faces": vwritten["faces"],
                         "mesh_height_lambda_m": mesh["height"]["dominant"]["wavelength_m"], "mesh_height_amp_m": mesh["height"]["dominant"]["amplitude_m"],
                         "mesh_tilt_lambda_m": mesh["normal_tilt"]["dominant"]["wavelength_m"], "mesh_tilt_amp": mesh["normal_tilt"]["dominant"]["amplitude_m"]})
    print(f"[composer ripple matrix mesh] variant={tag} spacing_m={vwritten['vertex_spacing_m']:.4g} vertices={vwritten['vertices']} height_lambda_m={variant_rows[-1]['mesh_height_lambda_m']:.4g} height_amp_m={variant_rows[-1]['mesh_height_amp_m']:.3g} tilt_lambda_m={variant_rows[-1]['mesh_tilt_lambda_m']:.4g} tilt_amp={variant_rows[-1]['mesh_tilt_amp']:.3g}", flush=True)
display(pd.DataFrame(variant_rows))

# %% [markdown]
# #### 8.5.2 Variant Renders
# Render every variant's diagnostic view at each range with the focal length held fixed, so the pixel footprint on the surface scales with range, then fold each render on the surface radius as in 8.4.

# %%
# Render the variants at both ranges and measure each ripple.
job_id, visible = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not job_id or not visible:
    raise RuntimeError("the ripple matrix renders inside an active Slurm GPU allocation")
matrix_views = []
for multiple in RIPPLE_DISTANCE_MULTIPLES:
    # one lens for every range: the footprint target scales inversely with range
    v = scene_lib.diagnostic_preset(site_m, facing_point * METERS_PER_UNIT, near_m, multiple, DIAGNOSTIC_TARGET_PX * DIAGNOSTIC_NEAR_MULTIPLE / multiple, fields[scene_gid].metrics["damage_diameter_m"], model, preset, METERS_PER_UNIT)
    row = {k: val for k, val in v.items() if k in CAPTURE_KEYS}
    row.update(name=f"ripple__x{multiple:g}", auxiliary_variants=[{"prim": "/World/Environment", "set": "lighting", "selection": preset}])
    matrix_views.append(row)
    print(f"[composer ripple matrix view] name={row['name']} range_m={v['range_m']:.4g} focal_mm={v['focal_length_mm']:.4g}", flush=True)
for tag, root_path in tqdm(variant_roots.items(), desc="ripple renders"):
    out = RIPPLE_DIR / tag / "renders"
    out.mkdir(parents=True, exist_ok=True)
    scene_lib.write_json_atomic(out / "views.json", matrix_views)
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(root_path), "--out-dir", str(out), "--views", str(out / "views.json"), "--width", str(model["width"]), "--height", str(model["height"]),
               "--total-spp", str(spp), "--report", str(out / "capture_report.json"), "--contract", str(contract), "--exposure-mode", "fixed", "--no-exposure-probe", "--png", "container",
               "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
               "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma", "--annotators", "rgb,HdrColor,distance_to_camera,instance_id_segmentation",
               "--require-semantic-classes", "0", "--max-unlabelled-fraction", "1.0", "--no-fail-on-saturated", "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")]
    render_started = time.perf_counter()
    print(f"[composer ripple matrix render start] variant={tag} stage={root_path} views={[v['name'] for v in matrix_views]} log={out / 'capture.log'}", flush=True)
    container.run_step(command, log_path=out / "capture.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                       env={"DT_KIT_CONTRACT": str(contract), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=True)
    report = json.loads((out / "capture_report.json").read_text(encoding="utf-8"))
    if report.get("status") != "MEASURED":
        raise RuntimeError(f"ripple matrix capture {tag} did not pass: {report.get('status')} {report.get('failure')}")
    for view in matrix_views:
        prof = ripple_check.render_profile(out, view["name"], truth, ripple["bin_m"], ripple["trend_sigma_m"], fields[scene_gid].extent_m, shells, rim_window)
        vrow = next(r for r in variant_rows if r["variant"] == tag)
        vrow[f"{view['name']}_footprint_m"] = prof["pixel_footprint_m"]
        vrow[f"{view['name']}_lambda_m"] = prof["dominant"]["wavelength_m"]
        vrow[f"{view['name']}_amp"] = prof["dominant"]["amplitude_m"]
        vrow[f"{view['name']}_rim_shell_coherence"] = prof["rim_shell_harmonic"]["coherence"]
        print(f"[composer ripple matrix render] variant={tag} view={view['name']} footprint_m={prof['pixel_footprint_m']:.3g} lambda_m={prof['dominant']['wavelength_m']:.4g} lambda_over_dx={prof['dominant']['wavelength_m'] / ripple['dx_m']:.3f} lambda_over_px={prof['dominant']['wavelength_m'] / prof['pixel_footprint_m']:.2f} lambda_over_spacing={prof['dominant']['wavelength_m'] / vrow['vertex_spacing_m']:.2f} amp={prof['dominant']['amplitude_m']:.3g} elapsed_s={time.perf_counter() - render_started:.1f}", flush=True)
ripple_matrix = pd.DataFrame(variant_rows)
ripple_matrix.to_csv(TABLES / "ripple_matrix.csv", index=False)
display(ripple_matrix)

# %% [markdown]
# #### 8.5.3 Ripple Attribution
# Compare each wavelength's spread across the three axes with the spread its candidate cause predicts, and plot the rendered wavelength against mesh spacing and pixel footprint.

# %%
# Attribute the rendered ripple to mesh, spline order, pixel footprint or relief.
print('[anomaly_scene_composer_v2] Attribute the rendered ripple to mesh, spline order, pixel footprint or relief', flush=True)
base = ripple_matrix.iloc[0]
near_key, far_key = f"ripple__x{RIPPLE_DISTANCE_MULTIPLES[0]:g}", f"ripple__x{RIPPLE_DISTANCE_MULTIPLES[-1]:g}"
lam = ripple_matrix[[f"{near_key}_lambda_m", f"{far_key}_lambda_m"]].to_numpy()
attribution = {"lambda_rel_spread_all": float((lam.max() - lam.min()) / lam.mean()),
               "lambda_ratio_far_over_near": [float(v) for v in lam[:, 1] / lam[:, 0]], "footprint_ratio_far_over_near": float(base[f"{far_key}_footprint_m"] / base[f"{near_key}_footprint_m"]),
               "lambda_ratio_by_variant_near": [float(v) for v in lam[:, 0] / lam[0, 0]], "spacing_ratio_by_variant": [float(v) for v in ripple_matrix.vertex_spacing_m / base.vertex_spacing_m],
               "dx_m": ripple["dx_m"], "h_m": ripple["h_m"], "map_cell_m": fields[scene_gid].cell_m}
print(f"[composer ripple attribution] {json.dumps(attribution)}", flush=True)
scene_lib.write_json_atomic(TABLES / "ripple_attribution.json", attribution)
figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for i, key in enumerate((near_key, far_key)):
    axes[0].plot(ripple_matrix.vertex_spacing_m * 1e6, ripple_matrix[f"{key}_lambda_m"] * 1e6, "o", label=f"render {key}")
    axes[1].plot(ripple_matrix[f"{key}_footprint_m"] * 1e6, ripple_matrix[f"{key}_lambda_m"] * 1e6, "o", label=f"render {key}")
axes[0].plot(ripple_matrix.vertex_spacing_m * 1e6, ripple_matrix.mesh_tilt_lambda_m * 1e6, "s", color="#3a3a3a", label="mesh normal tilt")
axes[0].set_xlabel("mesh vertex spacing um")
axes[1].set_xlabel("pixel footprint um")
for axis in axes:
    axis.axhline(ripple["dx_m"] * 1e6, color="#76b900", lw=0.8, ls="--", label="SPH dx")
    axis.set_ylabel("dominant residual wavelength um")
    axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "ripple_matrix.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "ripple_matrix.sidecar.json", {"rows": variant_rows, "attribution": attribution, "run_id": ATTEMPT_ROOT.name})
plt.show()

# %% [markdown]
# #### 8.5.4 Band-Edge Check
# Re-fold every matrix render with each band-check trend width and list the interior periodogram maxima, so a maximum that sits on the band edge is never read as a ripple; each peak is also read in units of dx and h of the scene member.

# %%
# List the interior periodogram peaks of every matrix render at each trend width.
band_started = time.perf_counter()
print(f"[composer band check start] trend_h={RIPPLE_BAND_TREND_H} variants={list(variant_roots)} views={[v['name'] for v in matrix_views]} top={RIPPLE_CONV_TOP}", flush=True)
check_rows = []
for trend_h in tqdm(RIPPLE_BAND_TREND_H, desc='anomaly_scene_composer_v2: List the interior periodogram pea', leave=False):
    sigma = trend_h * ripple["h_m"]
    for tag in variant_roots:
        for view in matrix_views:
            prof = ripple_check.render_profile(RIPPLE_DIR / tag / "renders", view["name"], truth, ripple["bin_m"], sigma, fields[scene_gid].extent_m, shells, rim_window)
            band = (max(2.0 * ripple["bin_m"], 2.0 * prof["pixel_footprint_m"]), sigma)
            peak_spec = ripple_check.spectrum_peaks(np.asarray(prof["r_m"]), np.asarray(prof["residual"], dtype=float), band, (0.0, fields[scene_gid].extent_m), RIPPLE_CONV_TOP)
            for rank, peak in enumerate(peak_spec["peaks"], start=1):
                check_rows.append({"trend_h": trend_h, "variant": tag, "view": view["name"], "footprint_m": prof["pixel_footprint_m"], "band_lo_m": band[0], "band_hi_m": band[1], "edge_max": peak_spec["edge_max"], "rank": rank,
                                   "wavelength_m": peak["wavelength_m"], "lambda_over_dx": peak["wavelength_m"] / ripple["dx_m"], "lambda_over_h": peak["wavelength_m"] / ripple["h_m"], "amplitude": peak["amplitude_m"],
                                   "prominence_top_over_next": peak_spec["prominence"], "below_relief_cutoff": bool(peak["wavelength_m"] < relief_filter.cutoff_h() * ripple["h_m"])})
            top_peak = peak_spec["peaks"][0]
            print(f"[composer band check] trend_h={trend_h:g} variant={tag} view={view['name']} band_m={band[0]:.3g}-{band[1]:.3g} edge_max={peak_spec['edge_max']} top_lambda_m={top_peak['wavelength_m']:.4g} over_dx={top_peak['wavelength_m'] / ripple['dx_m']:.2f} over_h={top_peak['wavelength_m'] / ripple['h_m']:.3f} prominence={peak_spec['prominence']:.3f}", flush=True)
band_check = pd.DataFrame(check_rows)
band_check.to_csv(TABLES / "ripple_band_check.csv", index=False)
print(f"[composer band check done] rows={len(band_check)} edge_max_cases={int(band_check.drop_duplicates(['trend_h', 'variant', 'view']).edge_max.sum())} table={TABLES / 'ripple_band_check.csv'} elapsed_s={time.perf_counter() - band_started:.1f}", flush=True)
display(band_check[band_check["rank"] == 1])

# %% [markdown]
# ### 8.6 CP4 Review Panel
# Put the true-scale crater renders at the inspector ranges beside the crater's height map, its cross-section and cited reference imagery, and tabulate what each preset, range and exposure measured.

# %% [markdown]
# #### 8.6.1 Production Render Settings
# Check every capture's sidecar against the camera-model resolution and the published preset's sample count, so the evidence cannot rest on reduced settings.

# %%
# Check the capture settings against the production values.
sampler.set_phase("cp4")
cp4_settings = review_panel.render_settings(cost, model["width"], model["height"], spp, f"{PRESET_ROOT.name}/{reference['name']}.sidecar.json total_spp")
print(f"[composer cp4 render settings] mode={RUN_MODE} captures={cp4_settings['captures']} resolution={cp4_settings['width'][0]}x{cp4_settings['height'][0]} spp={cp4_settings['spp'][0]} spp_source={cp4_settings['spp_source']} exposure_s={exposure['exposure_time_s']} presets={render_presets} status=PASS", flush=True)

# %% [markdown]
# #### 8.6.2 Crater Cross-Section
# Write the scene member's height along both map axes through the centre, after the relief filter state the run recorded.

# %%
# Write the cross-section table of the scene crater.
cp4_field = fields[scene_gid]
cp4_energy_j = float(cp4_field.provenance["scenario"]["energy_j"])
review_panel.write_cross_section(TABLES / "cp4_cross_section.csv", cp4_field.height_m, cp4_field.cell_m)
print(f"[composer cp4 crater] case={cp4_field.case} energy_j={cp4_energy_j:.3g} cell_m={cp4_field.cell_m:.4g} extent_m={cp4_field.extent_m:.4g} relief_filter_applied={relief_filter_record['applied']} table={TABLES / 'cp4_cross_section.csv'}", flush=True)

# %% [markdown]
# #### 8.6.3 Panel Figure
# Crop each healthy and damaged capture around the projected crater centre at the close-up and survey ranges under every rendered preset, draw both projected footprints, and place the height map, the cross-section at true aspect and the reference images beside them. The laboratory craters are compared in morphology, not scale.

# %%
# Draw the CP4 panel with its sidecar.
cp4_roles = {row["preset"]: row.get("confounder_id") or row["role"] for row in lighting}
cp4_presets = [(name, f"{name} ({cp4_roles[name]})") for name in render_presets]
print(f"[composer cp4 panel start] presets={cp4_presets} views={CP4_VIEWS} crop_px={CP4_CROP_PX} references={len(cp4_references)}", flush=True)
cp4_record = review_panel.panel(FIGURES / "cp4_panel.png", RENDER_ROOT, truth, views, cp4_presets, CP4_VIEWS, CP4_CROP_PX, cp4_field.height_m, cp4_field.extent_m, cp4_field.cell_m, cp4_field.metrics["damage_diameter_m"], cp4_references, cp4_envelope, cp4_energy_j, cp4_field.case, CP4_FIGURE_DPI)
scene_lib.write_json_atomic(FIGURES / "cp4_panel.sidecar.json", {**review_panel.sidecar_payload(cp4_record), "render_settings": cp4_settings, "relief_filter": {k: relief_filter_record[k] for k in ("knob", "applied", "verdict")},
                                                                 "cross_section_table": "tables/cp4_cross_section.csv", "scene": scene_name, "content_label": truth["content_label"], "run_id": ATTEMPT_ROOT.name})
plt.show()
print(f"[composer cp4 panel] saved {FIGURES / 'cp4_panel.png'} crops={len(cp4_record['renders'])} depth_m={cp4_record['cross_section']['depth_m']:.4g} pixel_footprint_m={cp4_record['cross_section']['pixel_footprint_m']} sidecar={FIGURES / 'cp4_panel.sidecar.json'}", flush=True)

# %% [markdown]
# #### 8.6.4 Observability Table
# List both footprints in pixels, their contrast pixels and the verdict for every preset, range and exposure channel, with the range channel's change against its error.

# %%
# Build and save the CP4 observability table.
cp4_table = review_panel.observability_table(channel_table, cp4_roles, exposure["exposure_time_s"], cam_model["exposure_s"])
cp4_table.to_csv(TABLES / "cp4_observability.csv", index=False)
for (verdict_l, verdict_r), group in cp4_table.groupby(["coating_loss_verdict", "relief_verdict"]):
    print(f"[composer cp4 observability] coating_loss={verdict_l} relief={verdict_r} rows={len(group)} channels={sorted(set(group.channel))}", flush=True)
display(cp4_table)
print(f"[composer cp4 observability] rows={len(cp4_table)} observable_rows={int(((cp4_table.coating_loss_verdict == 'observable') | (cp4_table.relief_verdict == 'observable')).sum())} table={TABLES / 'cp4_observability.csv'}", flush=True)

# %% [markdown]
# ## 9. Packaging
# Write the Group 2 README, `REPRODUCE.json` and the manifest, then scan the scene folder for private paths. In test mode the record says why the scene is not yet publishable.

# %%
# Write the README, REPRODUCE.json and manifest and scan for private paths.
sampler.set_phase("package")
readme = (
    f"""# {TARGET.upper()} Anomaly Scene: {scene_name}

"""
    f"""## Contents

- [1. Layout](#1-layout)
- [2. Truth Access](#2-truth-access)
- [3. Status](#3-status)

"""
    f"""## 1. Layout

- **Damaged root:** `anomaly_scene.usda` sublayers `layers/{material_layer_path.name}`, `layers/{written['layer']}` and `cameras.usda` over the pinned `{scene_pin['deliverable']}/versions/{scene_pin['version']}` stage.
- **Materials:** `materials/{mdl_path.name}` holds one measured-curve MDL material per damage class, its reflectance solved over angle from measured n,k by the Fresnel equations; `layers/{material_layer_path.name}` defines them inside the damage subtree and rebinds each class's faces.
- **Truth fields:** every label carries both footprints with a per-capture, per-channel observable flag (render, camera model at each exposure stop, range), the sunshield extent deviation of the pinned stage, the relief-filter state and the LWIR input hook.
- **Healthy root:** `healthy_scene.usda` sublayers `cameras.usda` over the same pinned stage.
- **Damage subtree:** `{written['subtree_root']}`; the only opinion outside it is `holeIndices` on `{written['host_prim']}` (see `isolation.json`).
- **Cameras:** `cameras.usda` and `views.json`, at the inspector ranges the footprint table cites, plus one geometry diagnostic view that is not an inspector range.
- **Lighting:** the pinned scene's `/World/Environment` lighting variants with their confounder roles in `lighting_presets.json`.
- **Validation renders:** the matched captures with sidecars and capture reports stay in the run's attempt until it is sealed, then join this folder as `validation_renders/<preset>/`; damage masks are in `masks/`.

"""
    f"""## 2. Truth Access

- **Field:** `truth/simulator_truth.json` carries every damage label under `simulator_truth.damage_labels`, for supervision and evaluation only; no label reaches a sensor-conditioned input.

"""
    f"""## 3. Status

- **Content:** {truth['content_label']}. Not published; publication waits for the owner's CP5b approval.
"""
)
(SCENE_ROOT / "README.md").write_text(readme, encoding="utf-8")


def dump_cache(dump: str, fields_read: tuple[str, ...]) -> str:
    """Name of the archive sph_crater.read_h5 caches beside a dump for one field list."""
    return f"{Path(dump).stem}.full.{hashlib.sha1(','.join(fields_read).encode()).hexdigest()[:8]}.npz"


reproduce = scene_lib.reproduce_record(
    "jwst-inspect/jwst_inspect", commit,
    entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:<n> --cpus-per-task=<c> --mem=<m> --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE={RUN_MODE},DT_CP1B_ATTEMPT=<sealed sph_crater_cp1b attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<sealed sources attempt>,DT_SPH_MATERIALS_ATTEMPT=<sealed materials attempt> sbatch/run_anomaly_scene_composer_v2.sbatch",
    environment=f"kernel jwst-dt from the shared Miniforge with environment/jwst-dt.requirements.lock at the commit; Isaac Sim container {container.DEFAULT_IMAGE}; Python {sys.version.split()[0]}",
    inputs=[TARGET_STAGE, Path(camera_pin["file"]), *sorted({Path(spec_row["table"]) for specs in layer_specs.values() for spec_row in specs.values()} | {overcoat_table})], run_record=f"slurm:{job_id}",
    extra={"run_mode": RUN_MODE, "attempt_id": ATTEMPT_ROOT.name, "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")},
     "camera_pin": {k: camera_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")},
     "physics_inputs": [{"attempt_id": cp1b["attempt_id"], "sealed_record": str(SEALED_CP1B), "sealed": (SEALED_CP1B / "seal.json").is_file(), "case": fields[scene_gid].case,
                         "files": [{"name": name, "sha256": sha256_file(CP1B_ATTEMPT / "outputs/runs" / fields[scene_gid].case / name)} for name in (dump_cache(fields[scene_gid].provenance["first_dump"], dl.FIRST_DUMP_FIELDS), dump_cache(fields[scene_gid].provenance["last_dump"], dl.LAST_DUMP_FIELDS))]
                         + [{"name": fields[scene_gid].provenance["metrics_table"], "sha256": fields[scene_gid].provenance["metrics_table_sha256"]}]}],
     "commit_state": "topic branch, unmerged" if not dirty else "dirty working tree", "publishable": False,
     "not_publishable_because": [*(["test mode"] if RUN_MODE == "test" else []), "CP1b test content, not pack content", "the physics attempt is not sealed" if not (SEALED_CP1B / "seal.json").is_file() else "physics sealed", "commit not on canonical main", "CP4 and CP5b approvals pending"]})
scene_lib.write_json_atomic(SCENE_ROOT / "REPRODUCE.json", reproduce)
leaks = scene_lib.private_path_scan(SCENE_ROOT)
render_leaks = scene_lib.private_path_scan(RENDER_ROOT)
print(f"[composer private path] capture files naming the run folder (they stay in the attempt until sealed): {len(render_leaks)} of {sum(1 for p in RENDER_ROOT.rglob('*') if p.suffix in scene_lib.TEXT_SUFFIXES)}", flush=True)
manifest = scene_lib.write_manifest(SCENE_ROOT)
print(f"[composer package] readme={SCENE_ROOT / 'README.md'} reproduce={SCENE_ROOT / 'REPRODUCE.json'} inputs={len(reproduce['inputs'])} private_path_files={len(leaks)} manifest={manifest['manifest']} files={manifest['files']} bytes={manifest['total_bytes']} manifest_sha256={manifest['manifest_sha256'][:12]}", flush=True)
for name, found in tqdm(leaks.items(), desc='anomaly_scene_composer_v2: Write the README, REPRODUCE.json ', leave=False):
    print(f"[composer private path] file={name} paths={found}", flush=True)
if leaks:
    raise RuntimeError(f"the scene folder names private paths in {sorted(leaks)}")

# %% [markdown]
# ## 10. Results & Compute
# Summarise the run with the numbers it measured, plot compute across phases, and name the scene, truth, layer and render paths a restart or a reviewer opens first.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
series = (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB"))
for axis, (column, label) in zip(axes, series, strict=True):
    axis.plot(compute.minutes, compute[column], color="#76b900")
    axis.set_ylabel(label)
    for name, group in compute.groupby("phase", sort=False):
        axis.axvspan(group.minutes.min(), group.minutes.max(), alpha=0.08, color="#3a3a3a")
        if column == "cpu_pct":
            axis.text(group.minutes.min(), axis.get_ylim()[1] * 0.9, name, fontsize=7)
axes[-1].set_xlabel("minutes (device counters are card-wide on a shared card)")
figure.tight_layout()
figure.savefig(FIGURES / "compute_usage.png", dpi=110)
phase_cost = compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_peak_mib=("gpu_mem_mib", "max")).reset_index()
scene_lib.write_json_atomic(FIGURES / "compute_usage.sidecar.json", {"phases": phase_cost.to_dict(orient="records"), "run_id": ATTEMPT_ROOT.name})
display(phase_cost)
summary = {"run_mode": RUN_MODE, "target": TARGET, "scene": str(SCENE_ROOT), "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "scene_manifest_sha256": scene_pin["manifest_sha256"],
           "fields": field_table.to_dict(orient="records"), "isolation": pd.DataFrame(isolation_rows).to_dict(orient="records"), "observability": observability.to_dict(orient="records"),
           "swap": [{"id": r["global_anomaly_id"], "class": r["family_class"], "host": r["host_resolution"].get("status"), "status": r["status"]} for r in swap_records],
           "channels": channel_table.to_dict(orient="records"), "fresnel": {"verdict": fresnel_verdict, "worst_abs_residual": fresnel_worst, "tolerance": FRESNEL_TOLERANCE, "rows": fresnel_rows},
           "mdl_closed_form": mdl_check.to_dict(orient="records"), "ripple": {k: v for k, v in ripple.items() if k != "profiles"}, "render_ripple": {name: {"dominant": p["dominant"], "rim_shell_harmonic": p["rim_shell_harmonic"]} for name, p in render_ripple.items()},
           "relief_filter": relief_filter_record, "ripple_convergence": {k: v for k, v in conv_verdict.items() if k != "fits"}, "scene_deviation": scene_deviation,
           "render_probe": str(PROBE / "render_probe.json"), "scene_manifest_sha256_out": manifest["manifest_sha256"], "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "commit": commit}
scene_lib.write_json_atomic(OUTPUT_ROOT / "run_summary.json", summary)
plt.show()
print(f"[composer paths] scene={SCENE_ROOT} damaged_root={damaged_root} truth={SCENE_ROOT / 'truth/simulator_truth.json'} layer={LAYER_ROOT / written['layer']} renders={RENDER_ROOT} writer_exercise={WRITER} swap={SWAP}", flush=True)
print(f"[anomaly_scene_composer_v2 done] fresnel={fresnel_verdict} worst_residual={fresnel_worst:.4f} ripple={ripple['verdict']} mode={RUN_MODE} statuses={sorted(set(observability.status))} isolation={sorted(set(r['status'] for r in isolation_rows))} elapsed_s={summary['elapsed_s']}", flush=True)
