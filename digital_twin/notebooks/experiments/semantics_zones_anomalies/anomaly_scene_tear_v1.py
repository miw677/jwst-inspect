# %% [markdown]
# # 1. Sunshield Tear Anomaly Scene
# Compose one JWST scene with a tear through sunshield layer 1 whose length and opening come from the pd_tear_v1 peridynamic film: the largest recorded deployment tear held at the design tension, and a snagged tear arrested at a rip-stop strip of the bracket's middle width. Cut the tear through both layer-1 meshes, the film and its Si-coated copy, as one physical film, render healthy and torn states with RTX path tracing at the inspector's ranges, pass the frames through the inspector camera and range models, and measure per capture whether the opening is observable and whether the layer behind shows through it.
#
# ## Contents
# - [1. Sunshield Tear Anomaly Scene](#1-sunshield-tear-anomaly-scene)
# - [2. Setup & Pins](#2-setup--pins)
# - [3. Tear Solve](#3-tear-solve)
# - [4. Host, Site & Cut](#4-host-site--cut)
# - [5. Scene Composition](#5-scene-composition)
# - [6. Validation Renders](#6-validation-renders)
# - [7. Observability](#7-observability)
# - [8. Packaging](#8-packaging)
# - [9. Results & Compute](#9-results--compute)
#
# **Goal:** a Group 2 sunshield tear scene for `digital_twin/jwst_anomaly_scenes` (cards G1-24 and G1-12S), under decisions D-apmc5-346, D-apmc5-347, D-apmc5-348 and D-apmc5-386.
# **Deliverables:** one scene folder with a healthy root and one damaged root per tear state, isolated cut layers for both layer-1 meshes, truth with the tear geometry, its source attempt and per-capture, per-channel observability, matched captures, camera-model and range-channel measurements, a see-through measurement, `REPRODUCE.json` and a manifest.
# **Acceptance:** the re-solved tear reproduces the pd_tear_v1 tables, every cut layer and composed state changes nothing outside its subtrees except the declared host holes, the opening read back through composition matches the solved opening, every truth record validates, every capture pair is matched, and observability is measured from each capture.
#
# Every output of this run carries the tear model's CP2 status: the owner approved the tear for scene production (D-apmc5-390), and each truth record's run of record names the pd_tear_v1 attempt that D-apmc5-334 adopted. Test-mode outputs remain test content.

# %% [markdown]
# ## 2. Setup & Pins
# Load the libraries, read every knob with its default, assert the scheduled GPU and resolve each published input by its pinned `versions/<version>` path.

# %% [markdown]
# ### 2.1 Imports
# Load the libraries this experiment uses, each with its role.

# %%
# Load the libraries this experiment uses, each with its role.
import ast  # matched fact values
import csv  # footprint rows
import hashlib  # capture input digests
import importlib.metadata  # installed package versions
import json  # records and capture sidecars
import math  # angles
import os  # documented run parameters
import shutil  # copy measured masks into the scene folder
import subprocess  # git identity, device query and the background GPU probe
import sys  # interpreter version
import time  # stamps and elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU arrays for the ray casts and capture measurement
import jsonschema  # truth record validation
import matplotlib.pyplot as plt  # solve, mesh, pair and compute figures
import numpy as np  # host bridging of USD arrays
import pandas as pd  # tables
import psutil  # host resources
import warp as wp  # the peridynamic film kernels
import yaml  # configuration files
from IPython.display import display  # tables in the executed notebook
from pxr import Sdf, Usd, UsdGeom, UsdShade  # composition and layer inspection
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
import dtlib  # the package this notebook runs from
from dtlib import anomaly_scene as scene_lib  # scene pins, host resolution, cameras, roots, truth and packaging
from dtlib import container  # Kit capture steps inside this allocation
from dtlib import combined_scene as cs  # realized host holes
from dtlib import damage_layer as dl  # layer and composed isolation checks
from dtlib import damage_sources as ds  # fact numbers
from dtlib import fault_registry  # registry validation
from dtlib import pd_membrane as pm  # the pd_tear_v1 peridynamic film
from dtlib import sensor_model  # inspector camera noise and range channel
from dtlib import tear_scene as tsc  # tear re-solve, cut, cut layers, copy site, camera line and see-through
from dtlib import telemetry  # background compute sampler
from programs.anomaly_surface import MeshFaces, world_triangles  # host faces and scene triangles
from programs.anomaly_visibility import measure_pair  # matched-pair observability

print(f"[tear imports] python={sys.version.split()[0]} numpy={np.__version__} cupy={cp.__version__} warp={wp.__version__} pandas={pd.__version__} jsonschema={importlib.metadata.version('jsonschema')}", flush=True)
print(f"[tear imports] dtlib={Path(dtlib.__file__).parent} tear_scene={tsc.__file__} pd_membrane={pm.__file__} damage_layer={dl.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob comes from the environment with its documented default; the seed is the project seed, and each anomaly draws from the seed plus its global anomaly id. The peridynamic knobs are read under the pd_tear_v1 names with the defaults of the mode its run of record used, and the reproduction check in section 3 proves the values match.

# %%
# Resolve the run parameters, assert the GPU and start the compute sampler.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent
STUDY, EXPERIMENT = "semantics_zones_anomalies", "anomaly_scene_tear_v1"
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
TARGET = os.environ.get("DT_TARGET", "jwst")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
TEAR_ATTEMPT = Path(os.environ["DT_TEAR_ATTEMPT"]).resolve()
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"]).resolve()
MATERIALS_ATTEMPT = Path(os.environ["DT_SPH_MATERIALS_ATTEMPT"]).resolve()


def attempt_id(path: Path) -> str:
    """The attempt id of an attempt root, whether a working attempt or the attempt folder of its sealed record."""
    return path.parent.name if path.name == "attempt" else path.name


ASSETS_ROOT = Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets"))
CURRENT_CSV = ASSETS_ROOT / "CURRENT.csv"
CP2_DECISION = os.environ.get("DT_TEAR_CP2_DECISION", "D-apmc5-390")  # the owner's CP2 tear approval; empty marks the tear pending approval
RUN_OF_RECORD_DECISION = os.environ.get("DT_TEAR_RUN_OF_RECORD_DECISION", "D-apmc5-334")  # the decision that adopted the pd_tear_v1 attempt as the tear model
CP2_STATUS = f"approved by the owner under CP2 ({CP2_DECISION})" if CP2_DECISION else "pending owner CP2 tear approval"
CONTENT_LABEL = f"{CP2_STATUS}; {RUN_MODE} mode" + ("" if CP2_DECISION and RUN_MODE == "full" else ", not pack content")
TEAR_IDS = [int(v) for v in os.environ.get("DT_TEAR_GLOBAL_IDS", "3,4").split(",")]  # recorded and arrested tear, after the composer's records 1 and 2
LAYER1_PRIMS = os.environ.get("DT_TEAR_LAYER1_PRIMS", "/World/Sunshield/Layer_000/Geom,/World/Sunshield/Layer_001/Geom").split(",")  # layer-1 film and its Si-coated copy in the pinned stage
LIGHTING_PRESET = os.environ.get("DT_TEAR_LIGHTING_PRESET", "sunshield_backlit")  # the published preset that puts the sun on layer 1's side
RING_MARGIN_HORIZONS = float(os.environ.get("DT_TEAR_RING_MARGIN_HORIZONS", "4"))  # elliptic rings resolve this many peridynamic horizons beyond each tip
SITE_DRAWS = int(os.environ.get("DT_TEAR_SITE_DRAWS", "8"))  # seeded sites tried before the camera line is refused
SEE_FRACTIONS = int(os.environ.get("DT_TEAR_SEE_FRACTIONS", "5"))  # samples across each facing pair of opening vertices in the see-through cast
INSPECTOR_SPEC = PACKAGE_ROOT / os.environ.get("DT_SCENES_INSPECTOR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")  # the sheet registry v3 names for the visible channel
RENDER_PRESETS = os.environ.get("DT_SCENES_RENDER_PRESETS", "confounders" if RUN_MODE == "test" else "all")
EXPOSURE_STOPS = [float(v) for v in os.environ.get("DT_SCENES_EXPOSURE_STOPS", "-1,0,1").split(",")]  # design assumption: one stop either side of the sheet exposure
RANGE_SAMPLES = int(os.environ.get("DT_RANGE_SAMPLES", "1"))  # range returns per capture
RANGE_DETECT_SIGMA = float(os.environ.get("DT_RANGE_DETECT_SIGMA", "3"))  # design assumption: a change is observable beyond three standard errors
SUNSHIELD_CLASS = os.environ.get("DT_SUNSHIELD_CLASS", "sunshield_membrane")
DIAGNOSTIC_TARGET_PX = float(os.environ.get("DT_SCENES_DIAGNOSTIC_TARGET_PX", "256"))
OCCLUSION_TOLERANCE_M = float(os.environ.get("DT_SCENES_OCCLUSION_TOLERANCE_M", "0.01"))
PROBE_S = float(os.environ.get("DT_SCENES_PROBE_S", "120"))
CAPTURE_HEARTBEAT_S = float(os.environ.get("DT_SCENES_CAPTURE_HEARTBEAT_S", "30"))
FIGURE_CROP_PX = int(os.environ.get("DT_SCENES_FIGURE_CROP_PX", "48"))
POLL_S = float(os.environ.get("DT_SCENES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_SCENES_EXPECTED_GPUS", "1"))
if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
if RENDER_PRESETS not in {"family", "confounders", "all"}:
    raise ValueError(f"DT_SCENES_RENDER_PRESETS must be family, confounders or all, received {RENDER_PRESETS!r}")
if 0.0 not in EXPOSURE_STOPS or len(TEAR_IDS) != 2 or len(LAYER1_PRIMS) != 2:
    raise ValueError(f"exposure stops must include 0 ({EXPOSURE_STOPS}), two tear ids ({TEAR_IDS}) and two layer-1 prims ({LAYER1_PRIMS})")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("the solve, geometry, capture and measurement require the notebook kernel inside a Slurm GPU allocation")
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"detected {devices} CUDA devices, expected DT_SCENES_EXPECTED_GPUS={EXPECTED_GPUS}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
GPU_UUID = smi.split(",")[0].strip()
budget = subprocess.run(["jwst-gpu-budget"], capture_output=True, text=True).stdout.strip()
print(f"[tear GPU] job={os.environ['SLURM_JOB_ID']} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
print(f"[tear GPU budget] {' | '.join(budget.splitlines())}", flush=True)
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
SCENES, TABLES, FIGURES, PROBE = (OUTPUT_ROOT / name for name in ("scenes", "tables", "figures", "probe"))
for folder in tqdm((SCENES, TABLES, FIGURES, PROBE), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
sampler = telemetry.Sampler(interval_s=POLL_S, device_uuid=GPU_UUID).start()
sampler.set_phase("pins")
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "notebooks", "config"], cwd=PACKAGE_ROOT, capture_output=True, text=True).stdout.strip()
print(f"[tear params] mode={RUN_MODE} target={TARGET} seed={SEED} ids={TEAR_IDS} preset={LIGHTING_PRESET} render_presets={RENDER_PRESETS} ring_margin_horizons={RING_MARGIN_HORIZONS} site_draws={SITE_DRAWS} see_fractions={SEE_FRACTIONS} attempt={ATTEMPT_ROOT.name} commit={commit} dirty={bool(dirty)}", flush=True)
print(f"[tear params] tear_attempt={attempt_id(TEAR_ATTEMPT)} sources={attempt_id(SOURCES_ATTEMPT)} materials={attempt_id(MATERIALS_ATTEMPT)} inspector_spec={INSPECTOR_SPEC.relative_to(PACKAGE_ROOT)} cp2_status='{CP2_STATUS}' cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ### 2.3 Configuration & Registry
# Load the target configuration and validate its fault registry, which gives the sunshield tear family its host class and reference view; registry v3 records the tear family's physics run and its seal state.

# %%
# Load the target configuration, the target registry and the registry v3 tear entry.
config = scene_lib.load_target_config(PACKAGE_ROOT, TARGET)
REGISTRY_PATH = PACKAGE_ROOT / config["fault_registry"]
registry = fault_registry.load(REGISTRY_PATH)
report = fault_registry.validate(registry, PACKAGE_ROOT)
for problem in tqdm(report["problems"], desc='anomaly_scene_tear_v1: Load the target configuration, the ta', leave=False):
    print(f"[tear registry problem] {problem}", flush=True)
if report["problems"]:
    raise RuntimeError(f"fault registry {REGISTRY_PATH} has {len(report['problems'])} problems")
FAMILY_CLASS = "membrane_or_panel_tear"
family_id, family = scene_lib.registry_family(registry, FAMILY_CLASS)
registry_v3 = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/fault_registry_v3.yaml").read_text(encoding="utf-8"))
v3_family = next(f for group in registry_v3["families"].values() if isinstance(group, dict) for f in group.values() if isinstance(f, dict) and f.get("family_class") == FAMILY_CLASS)
v3_run = next(r for r in v3_family["physics_runs"] if attempt_id(Path(r["attempt"])) == attempt_id(TEAR_ATTEMPT))
truth_schema = json.loads((PACKAGE_ROOT / config["truth_schema"]).read_text(encoding="utf-8"))
print(f"[tear config] path={config['_path']} sha256={config['_sha256'][:12]} registry={REGISTRY_PATH.name} family={family_id} host_class={family['semantic_class']} reference_view={family['capture']['reference_view']}", flush=True)
print(f"[tear registry v3] family_class={FAMILY_CLASS} physics_run={v3_run['experiment']} status={v3_run['status']} role={v3_run['role']} profile_gaps={v3_family.get('profile_gaps')}", flush=True)

# %% [markdown]
# ### 2.4 Pinned Scene, Camera & Ranges
# Resolve the scene and the inspector camera at their `versions/<version>` paths with their manifest digests, read the camera model, the inspector ranges and the lighting preset's calibration view and Kit contract.

# %%
# Resolve the pins, the camera model, the ranges and the preset's calibration.
scene_pin = scene_lib.resolve_pin(config["scene_pin"], ASSETS_ROOT, CURRENT_CSV)
camera_pin = scene_lib.resolve_pin(config["inspector_camera"], ASSETS_ROOT, CURRENT_CSV)
for pin in tqdm((scene_pin, camera_pin), desc='anomaly_scene_tear_v1: Resolve the pins, the camera model, t', leave=False):
    print(f"[tear pin] {pin['deliverable']}@{pin['version']} path={pin['versions_path']} manifest_sha256={pin['manifest_sha256'][:12]} current={pin['current_version']} pin_is_current={pin['pin_is_current']}", flush=True)
TARGET_STAGE = Path(scene_pin["file"])
model = scene_lib.camera_model(Path(camera_pin["file"]))
ranges = scene_lib.footprint_ranges(PACKAGE_ROOT / config["footprint_table"], config["ranges"])
spec = yaml.safe_load(INSPECTOR_SPEC.read_text(encoding="utf-8"))
RESOLVABLE_PX = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", str(spec["observability"]["resolvable_pixels"]["value"])))
footprint_rows = list(csv.DictReader((PACKAGE_ROOT / config["footprint_table"]).open(encoding="utf-8", newline="")))
PRESET_ROOT = Path(scene_pin["versions_path"]) / "validation_renders" / LIGHTING_PRESET
reference_views = {view["name"]: view for view in json.loads((PRESET_ROOT / "views.json").read_text(encoding="utf-8"))}
exposure_record = json.loads((Path(scene_pin["versions_path"]) / "lighting_exposure_v1.json").read_text(encoding="utf-8"))
CALIBRATION_VIEW = exposure_record["presets"][LIGHTING_PRESET]["calibration_view"]
calibration_view = reference_views[CALIBRATION_VIEW]
reference_sidecar = json.loads((PRESET_ROOT / f"{CALIBRATION_VIEW}.sidecar.json").read_text(encoding="utf-8"))
spp, exposure, contract = int(reference_sidecar["total_spp"]), reference_sidecar["exposure"], PRESET_ROOT / "kit_contract.json"
print(f"[tear camera] {model['width']}x{model['height']} pitch_m={model['pixel_pitch_m']} focal_mm={model['focal_length_mm']} fx_px={model['fx_px']:.2f} ifov_rad={model['ifov_rad']:.6g} resolvable_px={RESOLVABLE_PX}", flush=True)
print(f"[tear preset] preset={LIGHTING_PRESET} calibration_view={CALIBRATION_VIEW} spp={spp} exposure_s={exposure['exposure_time_s']} contract={contract.name} reference_views={len(reference_views)}", flush=True)
display(pd.DataFrame([{"role": role, **{k: row[k] for k in ("quantity", "range_m", "footprint_m", "resolvable_m")}} for role, row in ranges.items()]))

# %% [markdown]
# ### 2.5 Tear Run Of Record
# Check the pd_tear_v1 attempt: its execution report, every gate, and the tables the scene reads. The arrested tear uses the middle width of the rip-stop bracket, because no source gives the strip width. Read the film facts the solve used from the same sources and materials attempts.

# %%
# Read the tear attempt, its gates and tables, and the film facts.
tear_record = json.loads((TEAR_ATTEMPT / "attempt.json").read_text(encoding="utf-8"))
tear_report = json.loads(next((TEAR_ATTEMPT / "outputs/runs").glob("*/reports/run_summary.json")).read_text(encoding="utf-8"))
tear_tables = TEAR_ATTEMPT / "outputs/tables"
gates = pd.read_csv(tear_tables / "gates.csv")
design_table, arrest_table, conditions = (pd.read_csv(tear_tables / f"{n}.csv") for n in ("design_tension", "arrest", "conditions"))
passed = int(gates["pass"].astype(str).str.lower().eq("true").sum())
if not tear_report["execution_passed"] or passed != len(gates):
    raise RuntimeError(f"the tear attempt did not pass: execution={tear_report['execution_passed']} gates {passed}/{len(gates)}")
PD_MODE = tear_report["run_mode"]
PD_KNOBS = pm.pd_knobs(PD_MODE)
CASE_SPACING = float(os.environ.get("DT_PD_CASE_SPACING_MM", "2.5" if PD_MODE == "full" else "5")) * 1e-3
STRIP_X = float(os.environ.get("DT_PD_STRIP_X_M", "0.15"))
SNAG_MAX = float(os.environ.get("DT_PD_SNAG_MAX_N", "200"))
SNAG_RAMP, SNAG_HOLD = float(os.environ.get("DT_PD_SNAG_RAMP_CROSSINGS", "10")), float(os.environ.get("DT_PD_SNAG_HOLD_CROSSINGS", "80" if PD_MODE == "full" else "30"))
bracket = sorted(w for w in arrest_table.strip_width_m if w > 0)
STRIP_W = bracket[len(bracket) // 2]
arrest_row = arrest_table[np.isclose(arrest_table.strip_width_m, STRIP_W)].iloc[0]
facts = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/facts.csv")


def fact(source, name):
    """Numeric values of one matched fact."""
    return [ds.number(v) for v in ast.literal_eval(facts[(facts.source_id == source) & (facts.fact == name)]["values"].iloc[0])]


def fact_row(source, name):
    """The full row of one matched fact."""
    return facts[(facts.source_id == source) & (facts.fact == name)].iloc[0].to_dict()


elmendorf_n = fact("dupont_kapton_summary", "elmendorf_25um_n")[0]
e_hn = fact("dupont_kapton_summary", "modulus_gpa")[0] * 1e9
e_cold, e_hot = fact("ngst_films_2001", "kapton_e_cold")[1] * 1e6, fact("ngst_films_2001", "kapton_e_hot")[1] * 1e6
thickness = fact("nasa_sunshield", "layers25_mm")[0] * 1e-3
layer1_thickness = fact("nasa_sunshield", "layer1_mm")[0] * 1e-3
sigma_design = fact("fellini_2008", "average_stress")[1] * 1e3
a_recorded = fact("spacenews_2018", "largest_tear_cm")[0] * 1e-2 / 2
rho = json.loads((MATERIALS_ATTEMPT / "outputs/materials.json").read_text(encoding="utf-8"))["polyimide"]["rho0_kgm3"]
g_ambient = 2 * elmendorf_n / thickness
strain_design = sigma_design * (1 - 1 / 3) / e_hn
SIDE = PD_KNOBS["width_over_a"] * a_recorded
HORIZON = PD_KNOBS["horizon_m"] * CASE_SPACING
RING_MARGIN = RING_MARGIN_HORIZONS * HORIZON
tear_sources = {"largest_tear": fact_row("spacenews_2018", "largest_tear_cm"), "deployment_tears": fact_row("webb_irb_2018", "deployment_tears"), "layer1_thickness": fact_row("nasa_sunshield", "layer1_mm"),
                "solved_thickness": fact_row("nasa_sunshield", "layers25_mm"), "design_stress": fact_row("fellini_2008", "average_stress")}
print(f"[tear attempt] id={tear_record['attempt_id']} commit={tear_record['source']['commit'][:12]} job={tear_report['slurm_job_id']} mode={PD_MODE} gates={passed}/{len(gates)} cp2='{CP2_STATUS}' registry_v3_status={v3_run['status']}", flush=True)
print(f"[tear facts] largest tear {2 * a_recorded * 100:g} cm (spacenews_2018; webb_irb_2018: '{tear_sources['deployment_tears']['values']}'); E {e_hn / 1e9:g} GPa (cold {e_cold / 1e9:.3g}, hot {e_hot / 1e9:.3g}); solved film {thickness * 1e6:.0f} um against layer 1 {layer1_thickness * 1e6:.0f} um; design stress {sigma_design / 1e3:.1f} kPa; G {g_ambient:.0f} J/m2; rho {rho:.0f} kg/m3", flush=True)
print(f"[tear knobs] spacing_m={CASE_SPACING} side_m={SIDE} horizon_m={HORIZON} strip_x_m={STRIP_X} strip_bracket_m={bracket} strip_w_m={STRIP_W} snag_max_n={SNAG_MAX} snag_ramp={SNAG_RAMP} snag_hold={SNAG_HOLD} ring_margin_m={RING_MARGIN}", flush=True)
display(arrest_table)

# %% [markdown]
# ## 3. Tear Solve
# Re-run the pd_tear_v1 film on the GPU with the same code, knobs and inputs, keeping the displacement field the tables do not store. The opening is the displacement the tear adds to the healthy film, so each torn state is paired with an uncracked sheet under the same load.

# %% [markdown]
# ### 3.1 Healthy Reference Sheets
# Solve the uncracked plain sheet and the uncracked sheet with the two strips under the design tension; their settled displacement is the healthy film each torn state is measured against.

# %%
# Solve the two uncracked reference sheets.
sampler.set_phase("solve")
strips = ((STRIP_X, STRIP_W), (-STRIP_X, STRIP_W))
solve_rows = []
references = {}
for name, strip_set in tqdm([("plain", ()), ("strips", strips)], desc="reference sheets"):
    t0 = time.perf_counter()
    print(f"[tear reference start] sheet={name} side_m={SIDE} spacing_m={CASE_SPACING} strips={strip_set} stress_pa={sigma_design}", flush=True)
    sheet = pm.Sheet(SIDE, CASE_SPACING, PD_KNOBS["horizon_m"], -1.0, strips=strip_set, loading="traction")
    references[name] = tsc.static_run(sheet, e_hn, rho, thickness, g_ambient, strain_design, PD_KNOBS)
    solve_rows.append({"sheet": f"healthy_{name}", "nodes": references[name]["info"]["nodes"], "steps": references[name]["info"]["steps"], "wall_s": time.perf_counter() - t0, "broken_bonds": int(sheet.broken.numpy().sum())})
    print(f"[tear reference done] sheet={name} nodes={solve_rows[-1]['nodes']} steps={solve_rows[-1]['steps']} broken={solve_rows[-1]['broken_bonds']} max_u_m={np.abs(references[name]['u']).max():.4g} wall_s={solve_rows[-1]['wall_s']:.1f}", flush=True)
display(pd.DataFrame(solve_rows))

# %% [markdown]
# ### 3.2 Recorded Tear At Design Tension
# Hold the largest recorded tear under the design membrane stress as the pd_tear_v1 design case does, at the ambient condition, and keep its settled displacement.

# %%
# Solve the recorded tear at the design tension.
t0 = time.perf_counter()
print(f"[tear recorded start] half_m={a_recorded} condition=ambient E={e_hn:.4g} Pa G={g_ambient:.0f} J/m2", flush=True)
recorded_sheet = pm.Sheet(SIDE, CASE_SPACING, PD_KNOBS["horizon_m"], a_recorded, loading="traction")
recorded = tsc.static_run(recorded_sheet, e_hn, rho, thickness, g_ambient, strain_design, PD_KNOBS)
solve_rows.append({"sheet": "recorded", "nodes": recorded["info"]["nodes"], "steps": recorded["info"]["steps"], "wall_s": time.perf_counter() - t0, "broken_bonds": int(recorded_sheet.broken.numpy().sum())})
print(f"[tear recorded done] half {recorded['rows'][0]['crack_half_m']:.5f} -> {recorded['rows'][-1]['crack_half_m']:.5f} m steps={recorded['info']['steps']} wall_s={solve_rows[-1]['wall_s']:.1f}", flush=True)

# %% [markdown]
# ### 3.3 Arrested Tear At A Rip-Stop Strip
# Run the pd_tear_v1 snag case with the middle-width strips step for step until the tear passes the strip's near edge, the force the arrest table names; hold the snag there, release it to zero and let the film settle under the design tension alone, so the scene carries the tear the strip stopped.

# %%
# Solve the snag run to the strip, then hold, release and settle.
t0 = time.perf_counter()
arrest_log = []


def log_arrest(row):
    """Print every tenth arrest record and keep them all."""
    arrest_log.append(row)
    if len(arrest_log) % 10 == 1:
        print(f"[tear arrest progress] phase={row['phase']} step={row['step']} snag_n={row['snag_n']:.2f} half_m={row['crack_half_m']:.5f}", flush=True)


print(f"[tear arrest start] strip_w_m={STRIP_W} strip_x_m={STRIP_X} stop_half_m={STRIP_X - STRIP_W / 2} snag_max_n={SNAG_MAX} ramp={SNAG_RAMP} hold={SNAG_HOLD} crossings", flush=True)
arrested_sheet = pm.Sheet(SIDE, CASE_SPACING, PD_KNOBS["horizon_m"], a_recorded, strips=strips, loading="traction")
arrest = tsc.arrest_run(arrested_sheet, e_hn, rho, thickness, g_ambient, strain_design, PD_KNOBS, {**PD_KNOBS, "ramp_crossings": SNAG_RAMP, "hold_crossings": SNAG_HOLD}, SNAG_MAX, STRIP_X - STRIP_W / 2, log=log_arrest)
arrested_u = arrested_sheet.u.numpy().astype(np.float64)
arrest_rows = pd.DataFrame(arrest["rows"])
arrest_rows.to_csv(TABLES / "arrest_history.csv", index=False)
solve_rows.append({"sheet": "arrested", "nodes": len(arrested_sheet.x0), "steps": arrest["steps"], "wall_s": time.perf_counter() - t0, "broken_bonds": int(arrested_sheet.broken.numpy().sum())})
print(f"[tear arrest done] arrest_step={arrest['arrest']['step']} snag_n={arrest['arrest']['snag_n']:.4f} final_half_m={arrest_rows.crack_half_m.iloc[-1]:.5f} steps={arrest['steps']} wall_s={solve_rows[-1]['wall_s']:.1f}", flush=True)
display(pd.DataFrame(solve_rows))

# %% [markdown]
# ### 3.4 Reproduction Of The Run Of Record
# The re-solve uses the same code, knobs and inputs, so the numbers the tables store must come back: the recorded tear's half-length after the design hold, and the snag forces at which the strip case starts and reaches the strip.

# %%
# Compare the re-solve with the pd_tear_v1 tables.
REPRO_RTOL = dl.REPRO_RTOL
ambient = design_table[design_table.condition.str.startswith("ambient")].iloc[0]
start_row = next(row for row in arrest["rows"] if row["crack_half_m"] > a_recorded + 1e-9)
repro = pd.DataFrame([
    {"quantity": "recorded tear final half-length m", "table": float(ambient.final_half_m), "resolved": float(recorded["rows"][-1]["crack_half_m"])},
    {"quantity": f"snag force to start, strip {STRIP_W * 100:g} cm N", "table": float(arrest_row.snag_start_n), "resolved": float(start_row["snag_n"])},
    {"quantity": f"snag force to reach the strip, strip {STRIP_W * 100:g} cm N", "table": float(arrest_row.snag_to_strip_n), "resolved": float(arrest["arrest"]["snag_n"])}])
repro["rel_error"] = (repro.resolved / repro.table - 1).abs()
repro["status"] = np.where(repro.rel_error <= REPRO_RTOL, "PASS", "FAIL")
repro.to_csv(TABLES / "reproduction.csv", index=False)
for row in tqdm(repro.itertuples(), desc='anomaly_scene_tear_v1: Compare the re-solve with the pd_tear', leave=False):
    print(f"[tear reproduction] {row.quantity}: table {row.table:.10g} resolved {row.resolved:.10g} rel_error {row.rel_error:.3g} tolerance {REPRO_RTOL} {row.status}", flush=True)
display(repro)
if (repro.status != "PASS").any():
    raise RuntimeError("the re-solve does not reproduce the pd_tear_v1 tables; the knobs or inputs differ from the run of record")

# %% [markdown]
# ### 3.5 Cut & Opening
# Read each tear's extent from where its broken bonds cross the slit plane and its opening from the displacement it adds to the healthy film, taken between the nearest node rows outside every bond broken off the slit plane, so a crack that wanders between rows is measured whole. The snag-held state of the arrested tear is kept beside its settled state as a bracket, and the opening at the cold and hot film moduli follows from the linear solve by the modulus ratio.

# %%
# Extract the cut extent and opening of each tear state.
cuts = {"recorded": tsc.cut_from_bonds(recorded_sheet, recorded["u"] - references["plain"]["u"]),
        "arrested": tsc.cut_from_bonds(arrested_sheet, arrested_u - references["strips"]["u"]),
        "arrested_snag_held": tsc.cut_from_bonds(arrested_sheet, arrest["u_snag_held"] - references["strips"]["u"])}
fields = {"recorded": tsc.TearField(recorded_sheet, recorded["u"] - references["plain"]["u"], cuts["recorded"]),
          "arrested": tsc.TearField(arrested_sheet, arrested_u - references["strips"]["u"], cuts["arrested"])}
cut_rows = []
for name, cut in tqdm(cuts.items(), desc='anomaly_scene_tear_v1: Extract the cut extent and opening of', leave=False):
    cod = cut["cod_m"][cut["columns"]]
    cut_rows.append({"state": name, "length_m": 2 * cut["half_m"], "x_min_m": cut["x_min_m"], "x_max_m": cut["x_max_m"], "crossings": cut["crossings"], "contiguous": cut["contiguous"], "largest_crossing_gap_m": cut["largest_crossing_gap_m"],
                     "cod_max_m": float(cod.max()), "cod_min_m": float(cod.min()), "off_plane_broken_bonds": cut["off_plane_broken_bonds"], "off_plane_reach_m": cut["off_plane_reach_m"], "face_rows_y_m": cut["face_rows_y_m"],
                     "cod_max_cold_m": float(cod.max()) * e_hn / e_cold, "cod_max_hot_m": float(cod.max()) * e_hn / e_hot})
    print(f"[tear cut] state={name} length_m={2 * cut['half_m']:.5f} x=[{cut['x_min_m']:.5f}, {cut['x_max_m']:.5f}] contiguous={cut['contiguous']} cod_max_m={cod.max():.4g} cod_min_m={cod.min():.4g} off_plane_bonds={cut['off_plane_broken_bonds']} reach_m={cut['off_plane_reach_m']:.4g}", flush=True)
cut_table = pd.DataFrame(cut_rows)
cut_table.to_csv(TABLES / "tear_cuts.csv", index=False)
strip_edges = (STRIP_X - STRIP_W / 2, STRIP_X + STRIP_W / 2)
arrest_check = {"strip_inner_m": strip_edges[0], "strip_outer_m": strip_edges[1], "right_tip_m": cuts["arrested"]["x_max_m"], "left_tip_m": cuts["arrested"]["x_min_m"],
                "passed_strip": bool(cuts["arrested"]["x_max_m"] >= strip_edges[1] or -cuts["arrested"]["x_min_m"] >= strip_edges[1]), "into_strip_right_m": cuts["arrested"]["x_max_m"] - strip_edges[0], "into_strip_left_m": -cuts["arrested"]["x_min_m"] - strip_edges[0]}
print(f"[tear arrest check] {arrest_check}", flush=True)
if arrest_check["passed_strip"] or not all(c["contiguous"] for c in cuts.values()):
    raise RuntimeError(f"the settled tear is not a single cut stopped at the strip: {arrest_check}, contiguous={[c['contiguous'] for c in cuts.values()]}")
display(cut_table)

# %% [markdown]
# ### 3.6 Opening Profiles & Damage
# Plot the opening along each tear and the broken-bond fraction around it, so the cut and the opening the scene carries can be read against the solve.

# %%
# Draw the opening profiles and the damage maps.
print('[anomaly_scene_tear_v1] Draw the opening profiles and the damage maps', flush=True)
figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for name, cut in cuts.items():
    x = cut["x"][cut["columns"]] - cut["centre_m"]
    scale = 1e3 if name == "arrested_snag_held" else 1e6
    axis = axes[1] if name == "arrested_snag_held" else axes[0]
    axis.plot(x * 100, cut["cod_m"][cut["columns"]] * scale, label=name)
axes[0].set_xlabel("position along the tear cm")
axes[0].set_ylabel("opening um")
axes[0].legend(fontsize=8)
axes[0].set_title("settled under the design tension")
axes[1].set_xlabel("position along the tear cm")
axes[1].set_ylabel("opening mm")
axes[1].set_title(f"arrested tear with the snag held at {arrest['arrest']['snag_n']:.1f} N")
half = SIDE / 2
dmg = arrested_sheet.damage()
axes[2].imshow(dmg, origin="lower", extent=[-half, half, -half, half], cmap="magma", vmin=0, vmax=0.6)
for xs in (STRIP_X, -STRIP_X):
    axes[2].axvspan(xs - STRIP_W / 2, xs + STRIP_W / 2, color="#76b900", alpha=0.3)
axes[2].set_xlim(-0.2, 0.2)
axes[2].set_ylim(-0.05, 0.05)
axes[2].set_title("arrested tear broken-bond fraction, strips shaded")
figure.tight_layout()
figure.savefig(FIGURES / "tear_solve.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "tear_solve.sidecar.json", {"cuts": cut_table.to_dict(orient="records"), "reproduction": repro.to_dict(orient="records"), "arrest_check": arrest_check, "run_id": ATTEMPT_ROOT.name, "cp2_status": CP2_STATUS})
print(f"[tear figure] wrote {FIGURES / 'tear_solve.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 4. Host, Site & Cut
# Resolve the layer-1 film and its Si-coated copy, choose a seeded site whose camera line is clear from the sun side, carry the site onto the copy along the film normal, and write one isolated cut layer per mesh and tear state.

# %% [markdown]
# ### 4.1 Pinned Scene & Layer-1 Meshes
# Open the pinned stage, check that the two layer-1 meshes are one film (same topology, a rigid offset and the aluminised and Si-coated materials), and gather the scene's world triangles for the line-of-sight and see-through tests.

# %%
# Open the stage, check the layer-1 pair and gather scene triangles.
sampler.set_phase("host")
source_stage = Usd.Stage.Open(str(TARGET_STAGE))
METERS_PER_UNIT = float(UsdGeom.GetStageMetersPerUnit(source_stage))
UP_AXIS = str(UsdGeom.GetStageUpAxis(source_stage))
film_prim, copy_prim = (source_stage.GetPrimAtPath(p) for p in LAYER1_PRIMS)
xcache = UsdGeom.XformCache()
pair_world = []
for prim in (film_prim, copy_prim):
    mesh = UsdGeom.Mesh(prim)
    local = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    pair_world.append((np.c_[local, np.ones(len(local))] @ np.asarray(xcache.GetLocalToWorldTransform(prim), dtype=np.float64))[:, :3])
same_topology = list(UsdGeom.Mesh(film_prim).GetFaceVertexIndicesAttr().Get()) == list(UsdGeom.Mesh(copy_prim).GetFaceVertexIndicesAttr().Get())
offset = pair_world[1] - pair_world[0]
materials = [str(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath()) for p in (film_prim, copy_prim)]
classes = [p.GetAttribute("semantic:class").Get() for p in (film_prim, copy_prim)]
pair_check = {"film": LAYER1_PRIMS[0], "copy": LAYER1_PRIMS[1], "same_topology": same_topology, "offset_m": (offset.mean(axis=0) * METERS_PER_UNIT).tolist(), "offset_spread_m": float(np.linalg.norm(offset - offset.mean(axis=0), axis=1).max() * METERS_PER_UNIT),
              "float32_step_m": float(np.spacing(np.float32(np.abs(pair_world[0]).max())) * METERS_PER_UNIT), "materials": materials, "semantic_classes": classes}
print(f"[tear layer-1 pair] {pair_check}", flush=True)
if not (same_topology and pair_check["offset_spread_m"] <= pair_check["float32_step_m"] and "aluminised" in materials[0] and "si_coated" in materials[1] and set(classes) == {family["semantic_class"]}):
    raise RuntimeError(f"the layer-1 prims are not one aluminised film and its Si-coated copy: {pair_check}")
blocks, prims_per_triangle = [], []
for prim in tqdm([p for p in source_stage.Traverse() if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible], desc="scene triangles"):
    block = world_triangles(prim, xcache)
    blocks.append(block)
    prims_per_triangle.extend([str(prim.GetPath())] * len(block))
scene_triangles = np.concatenate(blocks)
prims_per_triangle = np.asarray(prims_per_triangle, dtype=object)
not_copy = prims_per_triangle != LAYER1_PRIMS[1]
behind_mask = ~np.isin(prims_per_triangle, LAYER1_PRIMS)
copy_faces = MeshFaces(copy_prim, xcache)
stage_diagonal_m = float(np.linalg.norm(scene_triangles.reshape(-1, 3).max(axis=0) - scene_triangles.reshape(-1, 3).min(axis=0)) * METERS_PER_UNIT)
print(f"[tear stage] stage={TARGET_STAGE.name} meters_per_unit={METERS_PER_UNIT} up={UP_AXIS} triangles={len(scene_triangles)} meshes={len(blocks)} copy_faces={len(copy_faces.counts)} diagonal_m={stage_diagonal_m:.2f}", flush=True)

# %% [markdown]
# ### 4.2 Site & Camera Line
# Draw a seeded film face that faces the family's published reference view and grow a patch that holds the longer tear and its rings; carry it onto the copy along the film normal. The camera line runs toward a published sun-side view of the preset: candidates are taken by elevation below layer 1, and the first whose close-up, survey and diagnostic positions are clear of other geometry and of the host film itself is used. A site with no clear candidate is replaced by the next seeded draw.

# %%
# Choose the site, the copy site and the camera line.
host = scene_lib.resolve_host(source_stage, {"family_class": FAMILY_CLASS}, registry, PACKAGE_ROOT)
if host["status"] != "resolved" or LAYER1_PRIMS[0] not in host["prims"] or LAYER1_PRIMS[1] not in host["prims"]:
    raise RuntimeError(f"the registry family {family_id} does not resolve both layer-1 meshes: {host['status']} {host['prims'][:4]}")
facing_point = np.asarray(reference_views[family["capture"]["reference_view"]]["position"], dtype=np.float64)
DISC_M = 2 * (max(cuts["recorded"]["half_m"], cuts["arrested"]["half_m"]) + RING_MARGIN)
rng = scene_lib.seeded_rng(SEED, TEAR_IDS[0])
selection_rows, chosen = [], None
for draw in tqdm(range(SITE_DRAWS), desc='anomaly_scene_tear_v1: Choose the site, the copy site and th', leave=False):
    faces, seed_face, frame, patch, evaluation, attempt = scene_lib.choose_site(source_stage, [LAYER1_PRIMS[0]], DISC_M, facing_point, rng)
    site_point, stack_normal = np.asarray(frame[0]), np.asarray(frame[3])
    site_m = site_point * METERS_PER_UNIT
    copy = tsc.copy_site(copy_faces, frame, DISC_M, scene_lib.MAX_PATCH_FACES)
    sun_side = sorted((v for v in reference_views.values() if float(stack_normal @ (np.asarray(v["position"]) - site_point)) < 0),
                      key=lambda v: float(-stack_normal @ (np.asarray(v["position"]) - site_point) / np.linalg.norm(np.asarray(v["position"]) - site_point)), reverse=True)
    for candidate in sun_side:
        toward = np.asarray(candidate["position"], dtype=np.float64) * METERS_PER_UNIT
        trial = scene_lib.camera_presets(site_m, toward, ranges, model, LIGHTING_PRESET, METERS_PER_UNIT, config["require_semantic_classes"])
        trial.append(scene_lib.diagnostic_preset(site_m, toward, ranges["closeup"]["range_m"], 1.0, DIAGNOSTIC_TARGET_PX, 2 * cuts["recorded"]["half_m"], model, LIGHTING_PRESET, METERS_PER_UNIT))
        sight = scene_lib.line_of_sight(scene_triangles[not_copy], prims_per_triangle[not_copy], site_m, LAYER1_PRIMS[0], trial, METERS_PER_UNIT, OCCLUSION_TOLERANCE_M)
        own = {v["name"]: tsc.self_clear([faces, copy_faces], site_point, v["position"], OCCLUSION_TOLERANCE_M / METERS_PER_UNIT) for v in trial}
        elevation = math.degrees(math.asin(float(-stack_normal @ (toward / METERS_PER_UNIT - site_point) / np.linalg.norm(toward / METERS_PER_UNIT - site_point))))
        clear = all(row["clear"] for row in sight.values()) and all(ok for ok, _ in own.values())
        selection_rows.append({"draw": draw, "face": seed_face, "candidate": candidate["name"], "elevation_deg": elevation, "clear": clear, "blocked_by_other": [n for n, r in sight.items() if not r["clear"]],
                               "blocked_by_host": [n for n, (ok, _) in own.items() if not ok], "first_host_crossing_units": {n: c for n, (_, c) in own.items()}})
        print(f"[tear view rule] draw={draw} face={seed_face} candidate={candidate['name']} elevation_deg={elevation:.2f} clear={clear} blocked_other={selection_rows[-1]['blocked_by_other']} blocked_host={selection_rows[-1]['blocked_by_host']}", flush=True)
        if clear:
            chosen = {"draw": draw, "faces": faces, "seed_face": seed_face, "frame": frame, "patch": patch, "evaluation": evaluation, "attempt": attempt, "copy": copy, "views": trial, "sight": sight, "own": own, "camera_line": candidate}
            break
    if chosen:
        break
pd.DataFrame(selection_rows).to_csv(TABLES / "view_selection.csv", index=False)
if chosen is None:
    raise RuntimeError(f"no seeded site in {SITE_DRAWS} draws has a sun-side camera line clear at every range")
site, copy, views = chosen, chosen["copy"], chosen["views"]
site_point, site_m = np.asarray(site["frame"][0]), np.asarray(site["frame"][0]) * METERS_PER_UNIT
print(f"[tear site] draw={site['draw']} rng_seed={SEED + TEAR_IDS[0]} face={site['seed_face']} patch_faces={len(site['patch'])} inscribed_m={site['evaluation']['inscribed_radius'] * METERS_PER_UNIT:.4g} disc_m={DISC_M:.4g} centre_m={np.round(site_m, 5).tolist()} normal={np.round(site['frame'][3], 4).tolist()}", flush=True)
print(f"[tear copy site] face={copy['seed_face']} patch_faces={len(copy['patch'])} offset_along_normal_m={copy['offset_along_normal_m']:.5g} normal_dot={copy['normal_dot']:.6f} camera_line={site['camera_line']['name']}", flush=True)
display(pd.DataFrame(selection_rows))

# %% [markdown]
# ### 4.3 Cut Meshes
# Build each tear's cut micro-mesh on both layer-1 patches in the same tear frame: elliptic rings around the opening sampled from the solved field, joined to the patch boundary, with the opening's two faces moved by their solved displacement. The ring spacing is the solve's lattice spacing, so the mesh carries the field at the resolution it was solved.

# %%
# Build the cut meshes of both tear states on both layer-1 patches.
sampler.set_phase("layers")
HOSTS = {"film": {"faces": site["faces"], "frame": site["frame"], "patch": site["patch"], "evaluation": site["evaluation"]},
         "coated": {"faces": copy["faces"], "frame": copy["frame"], "patch": copy["patch"], "evaluation": copy["evaluation"]}}
VARIANTS = {"recorded": TEAR_IDS[0], "arrested": TEAR_IDS[1]}
meshes, mesh_rows = {}, []
for variant, host_key in tqdm([(v, h) for v in VARIANTS for h in HOSTS], desc="cut meshes"):
    hst = HOSTS[host_key]
    meshes[(variant, host_key)] = tsc.cut_mesh(cuts[variant], fields[variant], hst["faces"], hst["frame"], hst["evaluation"], RING_MARGIN, CASE_SPACING)
    m = meshes[(variant, host_key)]
    mesh_rows.append({"variant": variant, "host": host_key, "vertices": m["vertices"], "faces": m["faces_count"], "n_nu": m["n_nu"], "n_rings": m["n_rings"], "boundary_vertices": m["boundary_vertices"], "length_m": 2 * m["half_m"],
                      "opening_area_m2": m["opening_area_m2"], "cod_max_m": m["cod_max_m"], "area_rel_error": m["area_rel_error"], "displacement_max_m": m["displacement_max_m"], "boundary_displacement_dropped_max_m": m["boundary_displacement_dropped_max_m"]})
    print(f"[tear mesh] variant={variant} host={host_key} vertices={m['vertices']} faces={m['faces_count']} n_nu={m['n_nu']} rings={m['n_rings']} opening_m2={m['opening_area_m2']:.4g} cod_max_m={m['cod_max_m']:.4g} area_rel_error={m['area_rel_error']:.3g} dropped_m={m['boundary_displacement_dropped_max_m']}", flush=True)
display(pd.DataFrame(mesh_rows))

# %% [markdown]
# ### 4.4 Cut Layers
# Write one isolated layer per tear state and mesh. Each layer's opinions are checked against its subtree before it is used.

# %%
# Write the cut layers and check each one's isolation.
scene_name = f"{TARGET}_sunshield_tear_single"
SCENE_ROOT = SCENES / scene_name
LAYER_ROOT = SCENE_ROOT / "layers"
layers, isolation_rows = {}, []
for (variant, host_key), mesh in tqdm(list(meshes.items()), desc="cut layers"):
    key = f"A{VARIANTS[variant]:04d}"
    hst = HOSTS[host_key]
    path = LAYER_ROOT / f"tear_{key}_{host_key}.usda"
    written = tsc.write_cut_layer(path, TARGET_STAGE, hst["faces"], hst["frame"], hst["patch"], mesh, key, family_id,
                                  {"content_label": CONTENT_LABEL, "cp2_status": CP2_STATUS, "physics_attempt": tear_record["attempt_id"], "tear_state": variant, "layer1_mesh": host_key})
    isolation = dl.layer_isolation(path, written["subtree_root"], written["host_prim"])
    written["isolation"] = isolation
    layers[(variant, host_key)] = written
    isolation_rows.append({"variant": variant, "host": host_key, "check": "layer opinions", "status": isolation["status"], "specs_inside": isolation["specs_inside"], "specs_outside": len(isolation["specs_outside"]), "violations": len(isolation["violations"])})
    scene_lib.write_json_atomic(LAYER_ROOT / f"isolation_{key}_{host_key}.json", isolation)
    print(f"[tear layer done] variant={variant} host={host_key} key={key} status={isolation['status']} outside={isolation['specs_outside']} float32_step_m={written['float32_step_at_local_extent_m']:.3g}", flush=True)
    if isolation["status"] != "PASS":
        raise RuntimeError(f"cut layer {path.name} carries opinions outside its subtree: {isolation['violations'][:3]}")
display(pd.DataFrame(isolation_rows))

# %% [markdown]
# ### 4.5 Opening Read Back Through Composition
# Compose each tear state's two layers over the pinned stage, read the written opening ring back in float32 under its double-precision translate, and compare its length and opening with the solved values.

# %%
# Read the written openings back and compare them with the solve.
readback_rows, readback = [], {}
for variant in tqdm(VARIANTS, desc='anomaly_scene_tear_v1: Read the written openings back and co', leave=False):
    session = Sdf.Layer.CreateAnonymous(f"readback_{variant}")
    session.subLayerPaths = [str(LAYER_ROOT / layers[(variant, h)]["layer"]) for h in HOSTS] + [str(TARGET_STAGE)]
    stage = Usd.Stage.Open(session)
    for host_key, hst in HOSTS.items():
        world, triangles = tsc.readback_triangles(stage, layers[(variant, host_key)]["patch_prim"])
        mesh = meshes[(variant, host_key)]
        lo, hi = mesh["opening_ring"]
        ring = world[lo:hi]
        n = len(ring)
        centre, tangent, bitangent, normal = (np.asarray(v, dtype=np.float64) for v in hst["frame"])
        across = ((ring[1:n // 2] - ring[n - 1:n // 2:-1]) @ bitangent) * METERS_PER_UNIT
        length = float(np.linalg.norm(ring[0] - ring[n // 2]) * METERS_PER_UNIT)
        readback[(variant, host_key)] = {"world": world, "triangles": triangles, "ring": ring}
        err = np.abs(across - mesh["opening_cod_m"])
        readback_rows.append({"variant": variant, "host": host_key, "length_read_m": length, "length_solved_m": 2 * mesh["half_m"], "cod_max_read_m": float(across.max()), "cod_max_solved_m": mesh["cod_max_m"],
                              "cod_abs_error_max_m": float(err.max()), "cod_rel_error_at_max": float(err[np.argmax(mesh["opening_cod_m"])] / mesh["cod_max_m"]), "triangles": len(triangles)})
        print(f"[tear readback] variant={variant} host={host_key} length_m={length:.6f} solved={2 * mesh['half_m']:.6f} cod_max_m={across.max():.5g} solved={mesh['cod_max_m']:.5g} abs_error_max_m={err.max():.3g}", flush=True)
readback_table = pd.DataFrame(readback_rows)
readback_table.to_csv(TABLES / "opening_readback.csv", index=False)
figure, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for variant in VARIANTS:
    mesh = meshes[(variant, "film")]
    axes[0].plot(mesh["opening_x_m"] * 100, mesh["opening_cod_m"] * 1e6, label=f"{variant} solved")
    ring = readback[(variant, "film")]["ring"]
    n = len(ring)
    axes[0].plot(mesh["opening_x_m"] * 100, ((ring[1:n // 2] - ring[n - 1:n // 2:-1]) @ np.asarray(HOSTS["film"]["frame"][2])) * METERS_PER_UNIT * 1e6, ".", ms=3, label=f"{variant} read back")
axes[0].set_xlabel("position along the tear cm")
axes[0].set_ylabel("opening um")
axes[0].legend(fontsize=8)
mesh = meshes[("arrested", "film")]
xy = mesh["xy_m"]
tri = mesh["faces"]
near = np.abs(xy[tri].mean(axis=1)[:, 0] - mesh["half_m"]) < 4 * CASE_SPACING
axes[1].triplot(xy[:, 0] * 100, xy[:, 1] * 100, tri[near], lw=0.3, color="#3a3a3a")
axes[1].set_xlim((mesh["half_m"] - 3 * CASE_SPACING) * 100, (mesh["half_m"] + 3 * CASE_SPACING) * 100)
axes[1].set_ylim(-2 * CASE_SPACING * 100, 2 * CASE_SPACING * 100)
axes[1].set_xlabel("tangent cm")
axes[1].set_ylabel("bitangent cm")
axes[1].set_title("arrested tear cut mesh at its right tip")
figure.tight_layout()
figure.savefig(FIGURES / "cut_mesh.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "cut_mesh.sidecar.json", {"readback": readback_rows, "meshes": mesh_rows, "run_id": ATTEMPT_ROOT.name, "cp2_status": CP2_STATUS})
print(f"[tear figure] wrote {FIGURES / 'cut_mesh.png'}", flush=True)
plt.show()
display(readback_table)

# %% [markdown]
# ## 5. Scene Composition
# Record the cameras and lighting presets, compose the healthy root and one damaged root per tear state, check the composed isolation and write the truth records.

# %% [markdown]
# ### 5.1 Cameras & Lighting
# The close-up, survey and diagnostic views come from the camera line chosen in 4.2. Record the lighting presets with their confounder roles and the presets this mode renders.

# %%
# Record the cameras and the lighting presets.
sampler.set_phase("compose")
lighting = scene_lib.lighting_presets(source_stage, registry, LIGHTING_PRESET)
render_presets = {"family": [LIGHTING_PRESET], "confounders": [row["preset"] for row in lighting if row["role"] in ("family_capture", "confounder")], "all": [row["preset"] for row in lighting]}[RENDER_PRESETS]
visible_host = {}
for view in tqdm(views, desc='anomaly_scene_tear_v1: Record the cameras and the lighting p', leave=False):
    ok, crossings = site["own"][view["name"]]
    visible_host[view["name"]] = "film" if crossings[1] is None or (crossings[0] is not None and crossings[0] <= crossings[1]) else "coated"
    print(f"[tear camera] view={view['name']} range_m={view['range_m']:.4g} quantity={view['range_quantity']} focal_mm={view['focal_length_mm']:.4g} recorded_px={scene_lib.projected_size_px(2 * cuts['recorded']['half_m'], view['range_m'], {**model, 'fx_px': view['focal_length_mm'] / 1e3 / model['pixel_pitch_m']}):.3g} first_layer1_mesh={visible_host[view['name']]} host_crossings_units={crossings}", flush=True)
for row in lighting:
    print(f"[tear lighting] preset={row['preset']} role={row['role']} confounder={row.get('confounder_id')} rendered={row['preset'] in render_presets}", flush=True)
display(pd.DataFrame([{k: v for k, v in view.items() if k != "auxiliary_variants"} for view in views]))

# %% [markdown]
# ### 5.2 Root Layers
# Write the camera layer, the healthy root (cameras over the pinned stage) and one damaged root per tear state: a realized-holes layer strongest, then its two cut layers over the same two. The realized layer removes the patch faces from both hosts' topology instead of listing them as holes, because a hole list let light through the film in some launches and not others. Every root only sublayers, and the pinned stage is named by its published `versions/<version>` path.

# %%
# Compose the healthy and damaged roots.
print('[anomaly_scene_tear_v1] Compose the healthy and damaged roots', flush=True)
camera_layer = scene_lib.write_camera_layer(SCENE_ROOT / "cameras.usda", views, tuple(float(v) for v in reference_sidecar["camera_params"]["cameraNearFar"]), METERS_PER_UNIT, UP_AXIS)
root_data = {"scene": scene_name, "target": TARGET, "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "scene_manifest_sha256": scene_pin["manifest_sha256"], "content_label": CONTENT_LABEL, "cp2_status": CP2_STATUS}
roots = {"healthy": scene_lib.compose_root(SCENE_ROOT / "healthy_scene.usda", ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "healthy"})}
HOLES_LAYERS, DECLARED_HOLES, realized_checks = {}, {}, {}
for variant in tqdm(VARIANTS, desc='anomaly_scene_tear_v1: Compose the healthy and damaged roots', leave=False):
    names = [layers[(variant, h)]["layer"] for h in HOSTS]
    DECLARED_HOLES[variant] = {layers[(variant, h)]["host_prim"]: sorted(set(layers[(variant, h)]["host_hole_faces"])) for h in HOSTS}
    HOLES_LAYERS[variant] = f"{cs.REALIZED_HOLES_PREFIX}_{variant}.usda"
    cs.write_realized_holes_layer(LAYER_ROOT / HOLES_LAYERS[variant], DECLARED_HOLES[variant], source_stage, {"scene": scene_name, "state": f"torn_{variant}", "rule": "every declared hole face removed from its host's topology, primvars and face subsets carried onto the kept faces, hole lists cleared", "hosts": ",".join(sorted(DECLARED_HOLES[variant]))})
    roots[variant] = scene_lib.compose_root(SCENE_ROOT / f"anomaly_scene_{variant}.usda", [f"./layers/{HOLES_LAYERS[variant]}"] + [f"./layers/{n}" for n in names] + ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS,
                                            {**root_data, "state": f"torn_{variant}", "anomalies": ",".join(names)})
    realized_checks[variant] = cs.realized_holes_check(roots[variant], DECLARED_HOLES[variant], source_stage)
    print(f"[tear holes] variant={variant} layer={HOLES_LAYERS[variant]} hosts={realized_checks[variant]['hosts']} meshes_with_hole_indices={len(realized_checks[variant]['meshes_with_hole_indices'])} mismatched={realized_checks[variant]['mismatched']} status={realized_checks[variant]['status']}", flush=True)
    if realized_checks[variant]["status"] != "PASS":
        raise RuntimeError(f"the {variant} root does not realize exactly its declared hole faces: {realized_checks[variant]}")
for name, path in [("cameras", camera_layer), *roots.items()]:
    opened = Sdf.Layer.FindOrOpen(str(path))
    print(f"[tear root] {name}={path.name} sublayers={list(opened.subLayerPaths)} sha256={scene_lib.sha256_file(path)[:12]}", flush=True)

# %% [markdown]
# ### 5.3 Composed Isolation
# Compare every prim, attribute value and relationship of the healthy and each damaged composition; only the two cut subtrees may be new, only the declared host holes may change, and every semantic label must be unchanged.

# %%
# Diff the healthy composition against each damaged one.
composed = {}
for variant in tqdm(VARIANTS, desc="composed diffs"):
    t0 = time.perf_counter()
    subtrees = [layers[(variant, h)]["subtree_root"] for h in HOSTS]
    holes = {layers[(variant, h)]["host_prim"]: layers[(variant, h)]["host_hole_faces"] for h in HOSTS}
    print(f"[tear diff start] variant={variant} subtrees={subtrees} declared_hole_faces={ {k: len(v) for k, v in holes.items()} }", flush=True)
    composed[variant] = dl.composed_diff(roots["healthy"], roots[variant], subtrees, holes)
    c = composed[variant]
    isolation_rows.append({"variant": variant, "host": "both", "check": "composed diff", "status": c["status"], "specs_inside": c["added_prims"], "specs_outside": len(c["added_outside_subtrees"]), "violations": len(c["changed_outside_declared"]) + len(c["missing_prims"])})
    isolation_rows.append({"variant": variant, "host": "both", "check": "realized holes", "status": realized_checks[variant]["status"], "specs_inside": 0, "specs_outside": 0, "violations": len(realized_checks[variant]["meshes_with_hole_indices"]) + len(realized_checks[variant]["mismatched"])})
    scene_lib.write_json_atomic(SCENE_ROOT / f"isolation_{variant}.json", {"layers": {h: layers[(variant, h)]["isolation"] for h in HOSTS}, "composed": c, "realized_holes": realized_checks[variant]})
    print(f"[tear diff done] variant={variant} status={c['status']} healthy_prims={c['healthy_prims']} damaged_prims={c['damaged_prims']} added={c['added_prims']} attributes={c['attributes_compared']} label_prims={c['label_prims_compared']} changed={c['changed_outside_declared'][:3]} elapsed_s={time.perf_counter() - t0:.1f}", flush=True)
    if c["status"] != "PASS":
        raise RuntimeError(f"the {variant} composition changes the scene outside its subtrees and holes: {c['changed_outside_declared'][:5]}")
pd.DataFrame(isolation_rows).to_csv(TABLES / "isolation.csv", index=False)
display(pd.DataFrame(isolation_rows))

# %% [markdown]
# ### 5.4 Truth Records
# Write one truth record per tear state, validated against the shared schema and carried only under `simulator_truth.damage_labels`; observability joins after the captures. The opening footprint takes the place of the coating-loss footprint, since the film and both coatings are gone inside it, while the relief footprint does not apply: the membrane solve is in plane and the cut changes no surface height. Every record carries the pinned stage's sunshield extent deviation (D-apmc5-348) and the CP2 status.

# %%
# Build and validate the truth records.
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


published = find_key(yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/reference_dimensions.yaml").read_text(encoding="utf-8")), "sunshield_length_m")
membrane_rows = []
for prim in tqdm([p for p in source_stage.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetAttribute("semantic:class").Get() == SUNSHIELD_CLASS], desc="sunshield layers"):
    local = cp.asarray(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64))
    matrix = cp.asarray(np.asarray(xcache.GetLocalToWorldTransform(prim), dtype=np.float64))
    world_pts = (cp.concatenate([local, cp.ones((local.shape[0], 1))], axis=1) @ matrix)[:, :3] * METERS_PER_UNIT
    centred = world_pts - world_pts.mean(axis=0)
    _, _, axes_pca = cp.linalg.svd(centred, full_matrices=False)
    along = centred @ axes_pca.T
    membrane_rows.append({"prim": str(prim.GetPath()), "points": int(local.shape[0]), "extent_a_m": float(along[:, 0].max() - along[:, 0].min()), "extent_b_m": float(along[:, 1].max() - along[:, 1].min())})
model_extent = max(row["extent_a_m"] for row in membrane_rows)
scene_deviation = {"decision": "D-apmc5-348", "quantity": "sunshield in-plane extent (largest principal-axis extent over the membrane layers)", "semantic_class": SUNSHIELD_CLASS, "model_m": model_extent,
                   "published_m": float(published["value"]), "published_source_url": published.get("source_url"), "deviation_m": model_extent - float(published["value"]),
                   "deviation_fraction": (model_extent - float(published["value"])) / float(published["value"]), "per_layer": membrane_rows, "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}"}
print(f"[tear sunshield] layers={len(membrane_rows)} model_extent_m={model_extent:.4f} published_m={published['value']} deviation_m={scene_deviation['deviation_m']:.4f}", flush=True)
host_record = {k: v for k, v in host.items() if k != "prims"}


def host_view(variant: str, host_key: str) -> dict:
    """The truth fields measure_pair reads, for one tear state on one layer-1 mesh."""
    hst, mesh = HOSTS[host_key], meshes[(variant, host_key)]
    centre, tangent, bitangent, normal = (np.asarray(v, dtype=np.float64) for v in hst["frame"])
    return {"prim": layers[(variant, host_key)]["host_prim"], "anomaly_prim": layers[(variant, host_key)]["patch_prim"], "centroid_world_m": (centre * METERS_PER_UNIT).tolist(), "surface_normal_world": normal.tolist(),
            "surface_tangent_world": tangent.tolist(), "surface_bitangent_world": bitangent.tolist(), "characteristic_size_m": 2 * mesh["half_m"], "tear_width_ratio_assumption": mesh["cod_max_m"] / (2 * mesh["half_m"])}


def truth_record(variant: str) -> dict:
    """The truth record of one tear state."""
    gid, cut, mesh = VARIANTS[variant], cuts[variant], meshes[(variant, "film")]
    length = 2 * cut["half_m"]
    ring = readback[(variant, "film")]["ring"]
    n = len(ring)
    solve_case = "design_tension_ambient" if variant == "recorded" else f"arrest_strip_{STRIP_W * 100:g}cm_settled"
    record = {"schema": "anomaly_scene_truth_v1", "status": "authored", "target": TARGET, "global_anomaly_id": gid, "anomaly_key": f"A{gid:04d}", "family_class": FAMILY_CLASS, "registry_family": family_id, "family": family_id,
              "registry_v3_family": "membrane_tear", "content_label": CONTENT_LABEL, "cp2_status": CP2_STATUS, "seed": SEED, "rng_seed": SEED + TEAR_IDS[0],
              "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")}, "host": host_record, "semantic_class": family["semantic_class"],
              **host_view(variant, "film"), "layer1_meshes": {h: host_view(variant, h) for h in HOSTS}, **tsc.layer1_prims({h: host_view(variant, h) for h in HOSTS}),
              "characteristic_size_meaning": "tear length: the span between the outermost points where broken bonds cross the slit plane in the solved film",
              "tear_width_ratio_basis": "largest solved opening over the tear length, so measure_pair's tear footprint is the opening itself",
              "tear_length_m": length, "tear_endpoints_world_m": [(ring[0] * METERS_PER_UNIT).tolist(), (ring[n // 2] * METERS_PER_UNIT).tolist()],
              "physical": {"damage_diameter_m": length, "relief_diameter_m": None, "depth_m": None, "relief": "not_applicable: the membrane solve is in plane and the cut changes no surface height",
                           "opening_footprint": {"meaning": "the opening between the cut faces, where the film and both coatings are gone", "max_m": mesh["cod_max_m"], "area_m2": mesh["opening_area_m2"],
                                                 "profile_x_m": mesh["opening_x_m"].tolist(), "profile_m": mesh["opening_cod_m"].tolist(),
                                                 "bracket_by_modulus": {"cold_m": mesh["cod_max_m"] * e_hn / e_cold, "hot_m": mesh["cod_max_m"] * e_hn / e_hot, "rule": "the linear solve's opening scaled by the ambient over the NGST Kapton E modulus at each extreme"}},
                           "solved_film_thickness_m": thickness, "layer1_thickness_m": layer1_thickness,
                           "thickness_note": "the solve used the 25 um film of layers 2 to 5; at a given membrane stress the linear opening does not depend on thickness, while the snag forces scale with it"},
              "physics": {"run_of_record": {"experiment": "pd_tear_v1", "attempt_id": tear_record["attempt_id"], "slurm_job": tear_report["slurm_job_id"], "decision": RUN_OF_RECORD_DECISION, "cp2_approval": CP2_DECISION}
                                           if CP2_DECISION else f"none: {CP2_STATUS}", "experiment": "pd_tear_v1", "attempt_id": tear_record["attempt_id"], "attempt_commit": tear_record["source"]["commit"], "slurm_job": tear_report["slurm_job_id"],
                          "registry_v3_status": v3_run["status"], "case": solve_case, "rule": "pd_tear_v1 re-solved with its code, knobs and inputs; cut from the broken bonds across the slit plane, opening from the face rows of the displacement added to the healthy film",
                          "reproduction_check": repro.to_dict(orient="records"), "cut": {k: v for k, v in cut.items() if k in ("x_min_m", "x_max_m", "crossings", "contiguous", "largest_crossing_gap_m", "off_plane_broken_bonds", "off_plane_reach_m", "half_rule", "face_rows_y_m", "face_rule")},
                          "sources": {k: {kk: v[kk] for kk in ("source_id", "fact", "values", "unit", "page")} for k, v in tear_sources.items()}},
              "damage_layer": {"layer": layers[(variant, "film")]["layer"], "layer_sha256": layers[(variant, "film")]["layer_sha256"], "subtree_root": layers[(variant, "film")]["subtree_root"], "isolation": layers[(variant, "film")]["isolation"]["status"],
                               "composed_isolation": composed[variant]["status"], "rule": "D-apmc5-386: the cut goes through both layer-1 meshes, the film and its Si-coated copy, as one physical film",
                               "leaves": {h: {k: layers[(variant, h)][k] for k in ("layer", "layer_sha256", "subtree_root", "patch_prim", "host_prim", "host_hole_faces", "vertices", "faces", "opening_area_m2", "cod_max_m", "float32_step_at_local_extent_m")}
                                          | {"isolation": layers[(variant, h)]["isolation"]["status"], "readback": next(r for r in readback_rows if r["variant"] == variant and r["host"] == h)} for h in HOSTS},
                               "boundary_displacement_dropped_max_m": mesh["boundary_displacement_dropped_max_m"]},
              "materials": {"rule": "the cut faces keep each host's bound measured material; a tear exposes no new material class, so no damage-class MDL material is written (D-apmc5-347)", "film": layers[(variant, "film")]["host_material"], "coated": layers[(variant, "coated")]["host_material"]},
              "site": {"seed_face": site["seed_face"], "patch_faces": len(site["patch"]), "site_draw": site["draw"], "patch_attempt": site["attempt"], "inscribed_radius_m": site["evaluation"]["inscribed_radius"] * METERS_PER_UNIT,
                       "facing_reference_view": family["capture"]["reference_view"], "camera_line_view": site["camera_line"]["name"], "copy_offset_along_normal_m": copy["offset_along_normal_m"],
                       "camera_line_rule": "first published sun-side view of the preset, by elevation below layer 1, clear of other geometry and of the host film at every range"},
              "resolvable_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if length >= float(r["resolvable_m"])], "below_resolution_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if length < float(r["resolvable_m"])],
              "opening_resolvable_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if mesh["cod_max_m"] >= float(r["resolvable_m"])],
              "scene_deviation": scene_deviation, "observability_rule": {"decision": "D-apmc5-346", "rule": "each capture's observable flag is the contrast measured in that capture, per footprint and channel"},
              "lwir": {"status": "not_run", "reason": "this lane captures the visible camera and the range channel"}, "truth_access": registry["truth_access"]["register_field"], "authored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if variant == "arrested":
        record["physics"]["arrest"] = {"strip_width_m": STRIP_W, "strip_width_basis": "middle of the pd_tear_v1 bracket; no source gives the rip-stop strip width", "strip_centre_from_tear_m": STRIP_X, "snag_at_strip_n": arrest["arrest"]["snag_n"],
                                       "check": arrest_check, "snag_held_opening_max_m": float(cuts["arrested_snag_held"]["cod_m"][cuts["arrested_snag_held"]["columns"]].max()),
                                       "strip_geometry": "not authored: the pinned stage carries no rip-stop strips, so the strip band is recorded in the tear frame only"}
    return record


truths = {variant: truth_record(variant) for variant in VARIANTS}
for variant, truth in truths.items():
    jsonschema.validate(truth, truth_schema)
    print(f"[tear truth] variant={variant} key={truth['anomaly_key']} length_m={truth['tear_length_m']:.5f} opening_max_m={truth['physical']['opening_footprint']['max_m']:.4g} resolvable_at={truth['resolvable_at_ranges_m']} opening_resolvable_at={truth['opening_resolvable_at_ranges_m']} schema=PASS", flush=True)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document(list(truths.values()), [], registry["truth_access"]["rule"]))
print(f"[tear truth] wrote {SCENE_ROOT / 'truth/simulator_truth.json'}", flush=True)

# %% [markdown]
# ## 6. Validation Renders
# Render the healthy root and each damaged root with RTX path tracing from the same views, exposure, resolution and sample count, with the preset's published Kit contract; the preset's calibration view calibrates the renderer response in every launch.

# %% [markdown]
# ### 6.1 Capture Views
# Name each view by state, lighting preset and role so every launch writes its presets into one folder without collisions; the lighting variant switches per view.

# %%
# Build the matched capture views of every state.
print('[anomaly_scene_tear_v1] Build the matched capture views of every state', flush=True)
sampler.set_phase("render")
CAPTURE_KEYS = ("position", "look_at", "up", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "tag", "require_semantic_classes")
calibration = {"position": calibration_view["position"], "look_at": calibration_view["look_at"], "focal_length_mm": calibration_view["focal_length_mm"], "horizontal_aperture_mm": calibration_view["horizontal_aperture_mm"], "tag": f"published {CALIBRATION_VIEW}"}
STATES = ["healthy", *VARIANTS]
capture_views = {}
for state in tqdm(STATES, desc='anomaly_scene_tear_v1: Build the matched capture views of ev', leave=False):
    rows = [{**{k: v for k, v in calibration.items() if k in CAPTURE_KEYS}, "name": f"{state}__calibration", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": LIGHTING_PRESET}]}]
    for render_preset in render_presets:
        for view in views:
            row = {k: v for k, v in view.items() if k in CAPTURE_KEYS}
            row.update(name=f"{state}__{render_preset}__{view['name']}", auxiliary_variants=[{"prim": "/World/Environment", "set": "lighting", "selection": render_preset}])
            rows.append(row)
    capture_views[state] = rows
print(f"[tear views] states={STATES} presets={render_presets} views_per_state={len(capture_views['healthy'])} resolution={model['width']}x{model['height']} spp={spp} exposure_s={exposure['exposure_time_s']} contract={contract.name}", flush=True)
scene_lib.write_json_atomic(SCENE_ROOT / "views.json", views)
scene_lib.write_json_atomic(SCENE_ROOT / "lighting_presets.json", {"owner": "/World/Environment", "variant_set": "lighting", "presets": lighting, "rendered": render_presets})

# %% [markdown]
# ### 6.2 Capture Launches
# Launch the pinned Isaac Sim container as a step of this allocation once per state; the first torn launch runs beside the device probe. A launch whose report passed on identical stage, layer and view digests is reused, with a cache line naming its age.

# %%
# Run the healthy and torn captures with the device probe beside the first torn launch.
job_id, visible = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not job_id or not visible:
    raise RuntimeError("labelled renders require an active Slurm GPU allocation")
RENDER_ROOT = OUTPUT_ROOT / "renders"
RENDER_ROOT.mkdir(parents=True, exist_ok=True)
capture_reports, probe_paths = {}, {}
for state, rows in tqdm(list(capture_views.items()), desc="capture launches"):
    views_path = RENDER_ROOT / f"views_{state}.json"
    scene_lib.write_json_atomic(views_path, rows)
    stage_path = roots[state]
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(stage_path), "--out-dir", str(RENDER_ROOT), "--views", str(views_path), "--width", str(model["width"]), "--height", str(model["height"]),
               "--total-spp", str(spp), "--report", str(RENDER_ROOT / f"capture_report_{state}.json"), "--contract", str(contract), "--exposure-mode", "fixed", "--exposure-calibration-view", f"{state}__calibration",
               "--png", "container", "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
               "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma",
               "--annotators", "rgb,HdrColor,distance_to_camera,normals,semantic_segmentation,instance_segmentation,instance_id_segmentation", "--semantic-types", "class",
               "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")]
    inputs = [stage_path, camera_layer, *([LAYER_ROOT / HOLES_LAYERS[state], *[LAYER_ROOT / layers[(state, h)]["layer"] for h in HOSTS]] if state != "healthy" else [])]
    stage_digest = hashlib.sha256("".join(scene_lib.sha256_file(p) for p in inputs).encode() + views_path.read_bytes()).hexdigest()
    stamp, previous = RENDER_ROOT / f"capture_{state}.inputs_sha256", RENDER_ROOT / f"capture_report_{state}.json"
    if stamp.is_file() and stamp.read_text().strip() == stage_digest and previous.is_file() and json.loads(previous.read_text(encoding="utf-8")).get("status") == "MEASURED":
        capture_reports[state] = json.loads(previous.read_text(encoding="utf-8"))
        print(f"[tear capture cache hit] state={state} inputs_sha256={stage_digest[:12]} report={previous} age_s={file_age_s(previous):.0f} saved_s={capture_reports[state].get('elapsed_s')}", flush=True)
        continue
    print(f"[tear capture cache miss] state={state} inputs_sha256={stage_digest[:12]} previous_report={previous.is_file()}", flush=True)
    probe = None
    if state == "recorded":
        probe_paths[state] = PROBE / f"gpu_probe_{state}.json"
        probe = subprocess.Popen(["jwst-gpu-preflight", "probe", "--seconds", str(PROBE_S), "--uuid", GPU_UUID, "--out", str(probe_paths[state])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f"[tear probe start] pid={probe.pid} seconds={PROBE_S} uuid={GPU_UUID} out={probe_paths[state]}", flush=True)
    launch_started = time.perf_counter()
    print(f"[tear capture start] state={state} stage={stage_path.name} views={len(rows)} image={container.DEFAULT_IMAGE} log={RENDER_ROOT / f'capture_{state}.log'}", flush=True)
    container.run_step(command, log_path=RENDER_ROOT / f"capture_{state}.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                       env={"DT_KIT_CONTRACT": str(contract), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=True)
    if probe is not None:
        output, _ = probe.communicate()
        print(f"[tear probe done] returncode={probe.returncode} out={probe_paths[state]} tail={output.strip().splitlines()[-3:] if output else []}", flush=True)
    capture_reports[state] = json.loads(previous.read_text(encoding="utf-8"))
    if capture_reports[state].get("status") != "MEASURED":
        raise RuntimeError(f"capture did not pass: state={state} status={capture_reports[state].get('status')} failure={capture_reports[state].get('failure')}")
    stamp.write_text(stage_digest + "\n", encoding="utf-8")
    print(f"[tear capture done] state={state} views={capture_reports[state].get('views')} peak_device_mib={capture_reports[state].get('memory_peak', {}).get('peak_device_used_mib')} elapsed_s={time.perf_counter() - launch_started:.1f}", flush=True)

# %% [markdown]
# ### 6.3 Capture Cost
# Tabulate the render time of every view and the peak device memory of every launch from the capture reports and sidecars, with the device probe's summary.

# %%
# Tabulate GPU time and memory per view and launch.
cost_rows = []
for state, rows in tqdm(capture_views.items(), desc='anomaly_scene_tear_v1: Tabulate GPU time and memory per view', leave=False):
    report_row = capture_reports[state]
    for row in rows:
        sidecar = json.loads((RENDER_ROOT / f"{row['name']}.sidecar.json").read_text(encoding="utf-8"))
        cost_rows.append({"preset": row["auxiliary_variants"][0]["selection"], "state": state, "view": row["name"], "render_s": sidecar["timing"]["render_s"], "view_total_s": sidecar["timing"]["view_total_s"], "spp": sidecar.get("total_spp"),
                          "launch_elapsed_s": report_row.get("elapsed_s"), "launch_peak_device_mib": report_row.get("memory_peak", {}).get("peak_device_used_mib"), "launch_peak_process_mib": report_row.get("memory_peak", {}).get("peak_process_mib")})
cost = pd.DataFrame(cost_rows)
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
probes = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in probe_paths.items() if path.is_file()}
render_probe = {"job": job_id, "gpu_uuid": GPU_UUID, "counters_scope": "nvidia-smi and NVML report the whole shared card, so SM and memory include co-tenant jobs; per-view render time and the capture's own memory probe are this job's cost",
                "gres": os.environ.get("SLURM_JOB_GRES") or os.environ.get("SLURM_GRES"), "budget": budget, "views_per_launch": len(capture_views["healthy"]), "render_s_total": float(cost.render_s.sum()),
                "render_s_median": float(cost.render_s.median()), "render_s_max": float(cost.render_s.max()), "launch_elapsed_s": cost.groupby("state").launch_elapsed_s.first().to_dict(),
                "launch_peak_device_mib": cost.groupby("state").launch_peak_device_mib.first().to_dict(), "launch_peak_process_mib": cost.groupby("state").launch_peak_process_mib.first().to_dict(),
                "solve_wall_s": float(pd.DataFrame(solve_rows).wall_s.sum()), "budget_mib": float(subprocess.run(["jwst-gpu-budget", "--mib"], capture_output=True, text=True).stdout.strip() or "nan"), "device_probe": probes}
scene_lib.write_json_atomic(PROBE / "render_probe.json", render_probe)
print(f"[tear cost] render_s total={render_probe['render_s_total']:.1f} median={render_probe['render_s_median']:.1f} max={render_probe['render_s_max']:.1f} launches={render_probe['launch_elapsed_s']} kit_process_peak_mib={render_probe['launch_peak_process_mib']} solve_s={render_probe['solve_wall_s']:.1f} budget_mib={render_probe['budget_mib']}", flush=True)
display(cost)

# %% [markdown]
# ## 7. Observability
# Measure each matched pair from its buffers over both layer-1 meshes the cut goes through, each in its own frame, so whichever mesh the camera meets first at a pixel carries the opening: opening pixels inside the tear footprint on the cut instances, contrast above the same-prim surround quantile, and the projected footprint against the resolvable pixel count. Below resolution outranks every other state.

# %% [markdown]
# ### 7.1 Matched Pair Measurement
# Measure every role of every rendered preset for both tear states on the opening footprint, and record the site's largest change beside the rest of the frame, so a sub-pixel opening that still changes a pixel is visible in the numbers. Copy every mask into the scene folder.

# %%
# Measure observability of every matched pair.
sampler.set_phase("observability")
CHANGE_MIN = float(os.environ.get("G1_12S_RGB_CHANGE_MIN", str(1 / 255)))


def contrast_observable(measured: dict) -> bool:
    """D-apmc5-346: a footprint is observable in a capture when its pixels stand out from the same-prim surround of that capture, whatever its projected size."""
    return bool(measured["contrast_threshold"] is not None and measured["damage_pixels"] and measured["contrast_pixels"] >= measured["resolvable_threshold_px"]
                and measured["contrast_fraction"] >= measured["contrast_fraction_required"])


obs_rows = []
(SCENE_ROOT / "masks").mkdir(parents=True, exist_ok=True)
for variant, render_preset, view in tqdm([(v, p, w) for v in VARIANTS for p in render_presets for w in views], desc="matched pairs"):
    truth = truths[variant]
    tag = f"{render_preset}__{view['name']}"
    measured_truth = {**truth, **host_view(variant, visible_host[view["name"]])}
    pair = {"id": f"{truth['anomaly_key']}__{tag}", "healthy_view": f"healthy__{tag}", "damaged_view": f"{variant}__{tag}"}
    measured = measure_pair(RENDER_ROOT, pair, measured_truth)
    stats = scene_lib.site_change(RENDER_ROOT, pair["healthy_view"], pair["damaged_view"], measured["projected_center_px"], measured["projected_footprint_px"] / 2 + RESOLVABLE_PX, CHANGE_MIN)
    shutil.copy2(RENDER_ROOT / measured["mask"], SCENE_ROOT / "masks" / measured["mask"])
    truth.setdefault("observability", {})[f"{render_preset}/{view['name']}"] = {**measured, "range_m": view["range_m"], "range_quantity": view["range_quantity"], "preset": render_preset, "measured_mesh": visible_host[view["name"]],
                                                                              "mask": f"masks/{measured['mask']}", "render_root": "attempt outputs/renders, joins the scene from the sealed record", "site_change": stats,
                                                                              "relief_footprint": "not_applicable", "channels": {"render_rgb": {"opening_observable": contrast_observable(measured), "relief_observable": None,
                                                                                                                                                   "denoiser": json.loads((RENDER_ROOT / f"{pair['damaged_view']}.sidecar.json").read_text(encoding="utf-8")).get("denoiser")}}}
    obs_rows.append({"variant": variant, "channel": "render_rgb", "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "mesh": visible_host[view["name"]], "status": measured["status"], "opening_observable": contrast_observable(measured),
                     "footprint_px": measured["projected_footprint_px"], "pixel_footprint_m": measured["pixel_footprint_m"], "damage_pixels": measured["damage_pixels"], "contrast_pixels": measured["contrast_pixels"],
                     "patch_instance_pixels": measured["replacement_instance_pixels"], "rgb_mae_damage": measured["rgb_mae_damage"], "site_max_rgb8": stats["site_max_rgb8"], "site_pixels_changed": stats["site_pixels_changed"],
                     "outside_p99_rgb8": stats["outside_p99_rgb8"], "outside_max_rgb8": stats["outside_max_rgb8"]})
    print(f"[tear observability] variant={variant} preset={render_preset} view={view['name']} range_m={view['range_m']:.4g} mesh={visible_host[view['name']]} status={measured['status']} footprint_px={measured['projected_footprint_px']:.3g} pixel_m={measured['pixel_footprint_m']:.3g} opening_px={measured['damage_pixels']} contrast_px={measured['contrast_pixels']} patch_px={measured['replacement_instance_pixels']} site_max_rgb8={stats['site_max_rgb8']:.0f} site_changed={stats['site_pixels_changed']} outside_p99={stats['outside_p99_rgb8']:.1f}", flush=True)
observability = pd.DataFrame(obs_rows)
observability.to_csv(TABLES / "observability.csv", index=False)
display(observability)

# %% [markdown]
# ### 7.2 Inspector Camera & Range Channels
# Pass every matched capture through the inspector camera model of the visible-channel sheet (Poisson signal electrons, Gaussian temporal dark noise, saturation, 12-bit ADC, display encoding) at the sheet exposure and at the exposure-change confounder's stops, each frame with its own seeded draw, and measure the opening footprint again on the noisy pair. The range channel reads the boresight return of the healthy and torn captures, adds the sheet's error and tests the change against it.

# %%
# Measure observability through the camera model at every exposure stop and through the range channel.
sampler.set_phase("sensor")
cam_model, rng_model = sensor_model.camera_model(spec), sensor_model.range_model(spec)
target_config = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/target.yaml").read_text(encoding="utf-8"))
specular_classes = {c.strip() for c in str(find_key(target_config, "GLARE_NUMERATOR_CLASSES")["value"]).split(",")}
host_specular = family["semantic_class"] in specular_classes
print(f"[tear sensor] spec={INSPECTOR_SPEC.name} camera={ {k: cam_model[k] for k in ('quantum_efficiency', 'temporal_dark_noise_e', 'saturation_capacity_e', 'adc_bits', 'exposure_s')} } range={ {k: rng_model[k] for k in ('sigma_floor_m', 'sigma_fraction_of_range', 'dropout', 'maximum_range_m')} } dropout_applies={host_specular}", flush=True)
SENSOR_ROOT = RENDER_ROOT / "sensor"
sensor_rows = []
for render_preset, view, stops in tqdm([(p, v, s) for p in render_presets for v in views for s in EXPOSURE_STOPS], desc="camera model"):
    tag = f"{render_preset}__{view['name']}"
    dst = SENSOR_ROOT / f"ev{stops:+g}"
    # the healthy frame is shared by both tear states, so it draws under global id 0
    draws = {state: sensor_model.sensor_view(RENDER_ROOT, dst, f"{state}__{tag}", cam_model, 2.0 ** stops, sensor_model.draw_seed(SEED, VARIANTS.get(state, 0), render_preset, view["name"], state, f"ev{stops:+g}")) for state in STATES}
    for variant in VARIANTS:
        truth = truths[variant]
        pair = {"id": f"{truth['anomaly_key']}__{tag}__ev{stops:+g}", "healthy_view": f"healthy__{tag}", "damaged_view": f"{variant}__{tag}"}
        loss = measure_pair(dst, pair, {**truth, **host_view(variant, visible_host[view["name"]])})
        record = {"exposure_s": cam_model["exposure_s"] * 2.0 ** stops, "exposure_stops": stops, "opening": {k: loss[k] for k in ("status", "damage_pixels", "contrast_pixels", "contrast_threshold", "rgb_mae_damage", "rgb_mae_band")},
                  "opening_observable": contrast_observable(loss), "relief_observable": None, "draws": {"healthy": draws["healthy"], variant: draws[variant]}, "denoiser_before_sensor": draws[variant]["denoiser_before_sensor"]}
        truth["observability"][f"{render_preset}/{view['name']}"]["channels"][f"camera_ev{stops:+g}"] = record
        sensor_rows.append({"variant": variant, "channel": f"camera_ev{stops:+g}", "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": loss["status"], "opening_observable": record["opening_observable"],
                            "contrast_pixels": loss["contrast_pixels"], "contrast_threshold": loss["contrast_threshold"], "mean_signal_e": draws[variant]["mean_signal_e"], "saturated_fraction": draws[variant]["saturated_fraction"]})
        print(f"[tear camera model] variant={variant} preset={render_preset} view={view['name']} ev={stops:+g} status={loss['status']} observable={record['opening_observable']} contrast_px={loss['contrast_pixels']} mean_e={draws[variant]['mean_signal_e']:.0f} sat={draws[variant]['saturated_fraction']:.4f}", flush=True)
for variant, render_preset, view in tqdm([(v, p, w) for v in VARIANTS for p in render_presets for w in views], desc="range channel"):
    tag = f"{render_preset}__{view['name']}"
    ranged = sensor_model.range_pair(RENDER_ROOT, f"healthy__{tag}", f"{variant}__{tag}", rng_model, host_specular, RANGE_SAMPLES, sensor_model.draw_seed(SEED, VARIANTS[variant], render_preset, view["name"], "range"), RANGE_DETECT_SIGMA)
    truths[variant]["observability"][f"{render_preset}/{view['name']}"]["channels"]["range"] = ranged
    sensor_rows.append({"variant": variant, "channel": "range", "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": "measured" if ranged["valid_pairs"] else "dropout", "opening_observable": ranged["observable"],
                        "true_delta_m": ranged["true_delta_m"], "sigma_m": ranged["sigma_m"], "snr_single_sample": ranged["snr_single_sample"]})
    print(f"[tear range] variant={variant} preset={render_preset} view={view['name']} boresight_m={ranged['healthy_range_m']:.4f} true_delta_m={ranged['true_delta_m']:.3g} sigma_m={ranged['sigma_m']:.3g} snr={ranged['snr_single_sample']:.3g} observable={ranged['observable']}", flush=True)
channel_table = pd.concat([observability, pd.DataFrame(sensor_rows)], ignore_index=True)
channel_table.to_csv(TABLES / "observability_channels.csv", index=False)
scene_lib.write_json_atomic(TABLES / "sensor_models.json", {"camera": cam_model, "range": rng_model, "specular_classes": sorted(specular_classes), "host_specular": host_specular, "spec": str(INSPECTOR_SPEC.relative_to(PACKAGE_ROOT))})
display(channel_table.pivot_table(index=["variant", "preset", "view"], columns="channel", values="opening_observable", aggfunc="first"))

# %% [markdown]
# ### 7.3 Layer Behind Through The Opening
# Follow camera rays from each view through points spread over the written film opening: a ray that meets either cut layer-1 mesh is blocked, since the Si-coated copy sits sunward of the film, and a clear ray reports the first surface behind layer 1. The same cast against the film alone stands for the physical film without the scene's coated-copy offset. The clear area projected onto the image, spread over the pixels the tear crosses, is the mean share of each crossed pixel the layer behind can fill; the raw instance buffers count the pixels near the tear whose first surface is behind layer 1 in the healthy and torn captures.

# %%
# Cast the see-through rays and count the pixels behind layer 1 in the captures.
see_rows = []
behind_triangles, behind_names = scene_triangles[behind_mask], prims_per_triangle[behind_mask]
behind_prims = sorted({p for p in behind_names if p.startswith("/World/Sunshield")})
print(f"[tear see-through start] behind_triangles={len(behind_triangles)} sunshield_prims_behind={behind_prims} fractions={SEE_FRACTIONS} reach_m={stage_diagonal_m:.2f}", flush=True)
for variant, view in tqdm([(v, w) for v in VARIANTS for w in views], desc="see-through"):
    points, weights = tsc.opening_samples(readback[(variant, "film")]["ring"], SEE_FRACTIONS)
    weights = weights * METERS_PER_UNIT**2
    layer1 = np.concatenate([readback[(variant, h)]["triangles"] for h in HOSTS])
    result = tsc.see_through(np.asarray(view["position"]), points, weights, layer1, behind_triangles, behind_names, stage_diagonal_m / METERS_PER_UNIT)
    # the film alone stands for the physical film without the scene's 1.76 mm coated-copy offset, an upper bound on what the opening can show
    film_only = tsc.see_through(np.asarray(view["position"]), points, weights, readback[(variant, "film")]["triangles"], behind_triangles, behind_names, stage_diagonal_m / METERS_PER_UNIT)
    direction = site_point - np.asarray(view["position"])
    cos_incidence = abs(float(direction @ np.asarray(site["frame"][3]) / np.linalg.norm(direction)))
    fx = view["focal_length_mm"] / 1e3 / model["pixel_pitch_m"]
    pixel_m = np.linalg.norm(direction) * METERS_PER_UNIT / fx
    # the tear crosses about its projected length in pixels; the clear area projected onto the image, spread over those pixels, is the mean share of each one the layer behind can fill
    unit = direction / np.linalg.norm(direction)
    crossed_px = 2 * cuts[variant]["half_m"] * math.sqrt(max(0.0, 1 - float(unit @ np.asarray(site["frame"][1])) ** 2)) / pixel_m
    fill = result["clear_area_m2"] * cos_incidence / pixel_m**2 / crossed_px
    row = {"variant": variant, "view": view["name"], "range_m": view["range_m"], "incidence_deg": math.degrees(math.acos(min(1.0, cos_incidence))), "samples": result["samples"], "clear_samples": result["clear_samples"],
           "opening_area_m2": result["opening_area_m2"], "clear_area_m2": result["clear_area_m2"], "clear_fraction": result["clear_fraction"], "pixel_footprint_m": pixel_m, "crossed_pixels": crossed_px, "pixel_fill_fraction": fill,
           "film_only_clear_fraction": film_only["clear_fraction"], "film_only_pixel_fill_fraction": film_only["clear_area_m2"] * cos_incidence / pixel_m**2 / crossed_px, "behind": json.dumps(result["behind_area_m2"]), "behind_film_only": json.dumps(film_only["behind_area_m2"])}
    for render_preset in render_presets:
        tag = f"{render_preset}__{view['name']}"
        entry = truths[variant]["observability"][f"{render_preset}/{view['name']}"]
        radius = entry["projected_footprint_px"] / 2 + RESOLVABLE_PX
        counts = {state: tsc.behind_pixels(RENDER_ROOT, f"{state}__{tag}", behind_prims, entry["projected_center_px"], radius) for state in ("healthy", variant)}
        entry["channels"]["see_through"] = {**{k: row[k] for k in ("clear_fraction", "clear_area_m2", "opening_area_m2", "pixel_footprint_m", "crossed_pixels", "pixel_fill_fraction", "incidence_deg", "film_only_clear_fraction", "film_only_pixel_fill_fraction")},
                                            "pixel_fill_meaning": "clear opening area projected onto the image over the pixels the tear crosses: the mean share of each crossed pixel the layer behind can fill",
                                            "behind_area_m2": result["behind_area_m2"], "behind_film_only_area_m2": film_only["behind_area_m2"],
                                            "behind_pixels_healthy": counts["healthy"]["behind_pixels"], "behind_pixels_torn": counts[variant]["behind_pixels"], "disc_px": counts[variant]["disc_pixels"],
                                            "layer_behind_visible": bool(result["clear_samples"] and counts[variant]["behind_pixels"] > counts["healthy"]["behind_pixels"])}
        row[f"behind_px_healthy__{render_preset}"], row[f"behind_px_torn__{render_preset}"] = counts["healthy"]["behind_pixels"], counts[variant]["behind_pixels"]
    see_rows.append(row)
    print(f"[tear see-through] variant={variant} view={view['name']} incidence_deg={row['incidence_deg']:.1f} clear={result['clear_samples']}/{result['samples']} clear_m2={result['clear_area_m2']:.3g} of {result['opening_area_m2']:.3g} pixel_m={pixel_m:.3g} fill={fill:.3g} behind={result['behind_area_m2']} film_only_clear={film_only['clear_fraction']:.3f} film_only_fill={row['film_only_pixel_fill_fraction']:.3g} behind_film_only={film_only['behind_area_m2']}", flush=True)
see_table = pd.DataFrame(see_rows)
see_table.to_csv(TABLES / "see_through.csv", index=False)
for variant, truth in truths.items():
    jsonschema.validate(truth, truth_schema)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document(list(truths.values()), [], registry["truth_access"]["rule"]))
print(f"[tear truth] observability joined and revalidated: {SCENE_ROOT / 'truth/simulator_truth.json'}", flush=True)
display(see_table)

# %% [markdown]
# ### 7.4 Healthy, Torn & Difference
# Show each view's healthy and torn captures cropped around the projected tear centre for the family preset, with the healthy-to-torn difference. The figure's sidecar carries the measured numbers.

# %%
# Draw the matched captures and their differences.
print('[anomaly_scene_tear_v1] Draw the matched captures and their differences', flush=True)
rows_shown = [(variant, view) for variant in VARIANTS for view in views]
figure, axes = plt.subplots(len(rows_shown), 3, figsize=(13, 4.2 * len(rows_shown)), squeeze=False)
sidecar_rows = []
for (variant, view), (ax_h, ax_d, ax_x) in zip(rows_shown, axes, strict=True):
    tag = f"{LIGHTING_PRESET}__{view['name']}"
    entry = truths[variant]["observability"][f"{LIGHTING_PRESET}/{view['name']}"]
    images = {}
    for state in tqdm(("healthy", variant), desc='anomaly_scene_tear_v1: Draw the matched captures and their d', leave=False):
        sidecar = json.loads((RENDER_ROOT / f"{state}__{tag}.sidecar.json").read_text(encoding="utf-8"))
        images[state] = np.load(RENDER_ROOT / sidecar["buffers"]["rgb"]["path"])[..., :3]
    u, v = (int(round(c)) for c in entry["projected_center_px"])
    half = max(FIGURE_CROP_PX, int(entry["projected_footprint_px"]))
    window = (slice(max(v - half, 0), v + half), slice(max(u - half, 0), u + half))
    difference = np.abs(images[variant].astype(np.float32) - images["healthy"].astype(np.float32)).max(axis=2)
    for axis, image, title in ((ax_h, images["healthy"][window], "healthy"), (ax_d, images[variant][window], variant)):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(f"{view['name']} {view['range_m']:.3g} m {title}")
    shown = ax_x.imshow(difference[window], cmap="magma", interpolation="nearest")
    figure.colorbar(shown, ax=ax_x, label="max channel change (RGB8)")
    ax_x.set_title(f"difference; {entry['status']}, tear {entry['projected_footprint_px']:.3g} px", fontsize=9)
    for axis in (ax_h, ax_d, ax_x):
        axis.axis("off")
    sidecar_rows.append({"variant": variant, "preset": LIGHTING_PRESET, "view": view["name"], "range_m": view["range_m"], "status": entry["status"], "footprint_px": entry["projected_footprint_px"], "difference_max": float(difference[window].max()),
                         "site_max_rgb8": entry["site_change"]["site_max_rgb8"], "crop_window_px": [int(window[1].start), int(window[0].start), 2 * half]})
figure.tight_layout()
figure.savefig(FIGURES / "healthy_torn_difference.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "healthy_torn_difference.sidecar.json", {"rows": sidecar_rows, "scene": scene_name, "content_label": CONTENT_LABEL, "run_id": ATTEMPT_ROOT.name})
print(f"[tear figure] wrote {FIGURES / 'healthy_torn_difference.png'} rows={len(sidecar_rows)}", flush=True)
plt.show()

# %% [markdown]
# ## 8. Packaging
# Write the Group 2 README, `REPRODUCE.json` and the manifest, then scan the scene folder for private paths. The record says why the scene is not publishable.

# %%
# Write the README, REPRODUCE.json and manifest and scan for private paths.
sampler.set_phase("package")
readme = f"""# {TARGET.upper()} Sunshield Tear Scene: {scene_name}

## Contents

- [1. Layout](#1-layout)
- [2. Truth Access](#2-truth-access)
- [3. Status](#3-status)

## 1. Layout

- **Damaged roots:** `anomaly_scene_recorded.usda` and `anomaly_scene_arrested.usda` each sublayer its realized-holes layer `layers/{cs.REALIZED_HOLES_PREFIX}_<state>.usda`, the tear's two cut layers in `layers/` and `cameras.usda` over the pinned `{scene_pin['deliverable']}/versions/{scene_pin['version']}` stage.
- **Cut layers:** one per tear state and layer-1 mesh; the tear goes through the film and its Si-coated copy as one physical film, and the only opinion outside each subtree is `holeIndices` on its host (see `isolation_<state>.json`).
- **Healthy root:** `healthy_scene.usda` sublayers `cameras.usda` over the same pinned stage.
- **Cameras:** `cameras.usda` and `views.json`, on a sun-side camera line at the inspector ranges the footprint table cites, plus one geometry diagnostic view that is not an inspector range.
- **Lighting:** the pinned scene's `/World/Environment` lighting variants with their confounder roles in `lighting_presets.json`.
- **Validation renders:** the matched captures stay in the run's attempt until it is sealed; opening masks are in `masks/`.

## 2. Truth Access

- **Field:** `truth/simulator_truth.json` carries both tear states under `simulator_truth.damage_labels`, for supervision and evaluation only; no label reaches a sensor-conditioned input.
- **Fields carried:** tear length and endpoints, the solved opening profile and its modulus bracket, the source attempt and its reproduction check, per-capture and per-channel observability, the see-through measurement and the sunshield extent deviation.

## 3. Status

- **Content:** {CONTENT_LABEL}. {f"The tear model's run of record is pd_tear_v1 attempt {tear_record['attempt_id']} (job {tear_report['slurm_job_id']}, {RUN_OF_RECORD_DECISION}); the scene enters a pack once its records are sealed and its commit is on canonical main." if CP2_DECISION else "The tear model's CP2 approval is not recorded; this scene enters no pack and no registry run-of-record field."}
"""
(SCENE_ROOT / "README.md").write_text(readme, encoding="utf-8")
reproduce = scene_lib.reproduce_record(
    "jwst-inspect/jwst_inspect", commit,
    entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:4 --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE={RUN_MODE},DT_TEAR_ATTEMPT=<pd_tear_v1 attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<sources attempt>,DT_SPH_MATERIALS_ATTEMPT=<materials attempt> sbatch/run_anomaly_scene_tear_v1.sbatch",
    environment=f"kernel jwst-dt from the shared Miniforge; Warp {wp.__version__}; Isaac Sim container {container.DEFAULT_IMAGE}; Python {sys.version.split()[0]}",
    inputs=[TARGET_STAGE, Path(camera_pin["file"])], run_record=f"slurm:{job_id}",
    extra={"run_mode": RUN_MODE, "attempt_id": ATTEMPT_ROOT.name, "cp2_status": CP2_STATUS, "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")},
     "physics_inputs": [{"experiment": "pd_tear_v1", "attempt_id": tear_record["attempt_id"], "commit": tear_record["source"]["commit"], "job": tear_report["slurm_job_id"], "registry_v3_status": v3_run["status"], "sealed": False,
                         "files": [{"name": f"outputs/tables/{n}.csv", "sha256": scene_lib.sha256_file(tear_tables / f"{n}.csv")} for n in ("arrest", "design_tension", "gates")]},
                        {"experiment": "damage_sources_v1", "attempt_id": attempt_id(SOURCES_ATTEMPT), "files": [{"name": "outputs/tables/facts.csv", "sha256": scene_lib.sha256_file(SOURCES_ATTEMPT / "outputs/tables/facts.csv")}]},
                        {"experiment": "sph_materials_v1", "attempt_id": attempt_id(MATERIALS_ATTEMPT), "files": [{"name": "outputs/materials.json", "sha256": scene_lib.sha256_file(MATERIALS_ATTEMPT / "outputs/materials.json")}]}],
     "commit_state": "topic branch, unmerged" if not dirty else "dirty working tree", "publishable": False,
     "not_publishable_because": ([] if CP2_DECISION else [CP2_STATUS]) + ([] if RUN_MODE == "full" else [f"{RUN_MODE} mode"]) + ["the tear attempt is not sealed", "commit not on canonical main"]})
scene_lib.write_json_atomic(SCENE_ROOT / "REPRODUCE.json", reproduce)
leaks = scene_lib.private_path_scan(SCENE_ROOT)
render_leaks = scene_lib.private_path_scan(RENDER_ROOT)
print(f"[tear private path] capture files naming the run folder (they stay in the attempt until sealed): {len(render_leaks)}", flush=True)
for name, found in tqdm(leaks.items(), desc='anomaly_scene_tear_v1: Write the README, REPRODUCE.json and ', leave=False):
    print(f"[tear private path] file={name} paths={found}", flush=True)
manifest = scene_lib.write_manifest(SCENE_ROOT)
print(f"[tear package] readme={SCENE_ROOT / 'README.md'} reproduce={SCENE_ROOT / 'REPRODUCE.json'} private_path_files={len(leaks)} manifest={manifest['manifest']} files={manifest['files']} bytes={manifest['total_bytes']} manifest_sha256={manifest['manifest_sha256'][:12]}", flush=True)

# %% [markdown]
# ## 9. Results & Compute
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
summary = {"run_mode": RUN_MODE, "cp2_status": CP2_STATUS, "target": TARGET, "scene": str(SCENE_ROOT), "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "tear_attempt": tear_record["attempt_id"],
           "reproduction": repro.to_dict(orient="records"), "cuts": cut_table.to_dict(orient="records"), "arrest_check": arrest_check, "meshes": mesh_rows, "readback": readback_rows,
           "isolation": pd.DataFrame(isolation_rows).to_dict(orient="records"), "observability": channel_table.to_dict(orient="records"), "see_through": see_table.to_dict(orient="records"),
           "site": {"draw": site["draw"], "face": site["seed_face"], "camera_line": site["camera_line"]["name"], "centre_m": site_m.tolist()}, "scene_deviation": {k: v for k, v in scene_deviation.items() if k != "per_layer"},
           "render_probe": str(PROBE / "render_probe.json"), "scene_manifest_sha256": manifest["manifest_sha256"], "private_path_files": sorted(leaks), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "commit": commit}
scene_lib.write_json_atomic(OUTPUT_ROOT / "run_summary.json", summary)
plt.show()
print(f"[tear paths] scene={SCENE_ROOT} roots={ {k: v.name for k, v in roots.items()} } truth={SCENE_ROOT / 'truth/simulator_truth.json'} layers={LAYER_ROOT} renders={RENDER_ROOT} summary={OUTPUT_ROOT / 'run_summary.json'}", flush=True)
print(f"[anomaly_scene_tear_v1 done] mode={RUN_MODE} cp2='{CP2_STATUS}' reproduction={sorted(set(repro.status))} isolation={sorted(set(r['status'] for r in isolation_rows))} statuses={sorted(set(observability.status))} elapsed_s={summary['elapsed_s']}", flush=True)
if leaks:
    raise RuntimeError(f"the scene folder names private paths in {sorted(leaks)}")
