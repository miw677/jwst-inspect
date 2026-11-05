# %% [markdown]
# # 1. Anomaly Scene Composer
# Turn a physics damage field into an isolated, true-scale damage layer over the pinned published target, compose the anomaly scene with its truth, cameras and lighting presets, render healthy and damaged with RTX path tracing at the inspector's ranges, and measure what the captures can observe.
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
# **Goal:** the composer and damage-layer writer behind `digital_twin/jwst_anomaly_scenes` v1 (cards G1-24 and G1-12S, plan sections 6a to 6c), exercised on the approved CP1b crater.
# **Deliverables:** one JWST single-anomaly scene with its damage layer, truth, masks, cameras, lighting presets, validation renders, `REPRODUCE.json` and manifest; a micrometre writer exercise; Roman host-resolution and not-applicable records.
# **Acceptance:** the rebuilt damage field matches the CP1b table, the damage layer changes nothing outside its subtree except the declared host holes, every truth record validates, every capture pair is matched, observability is measured from the captures, and the scene folder names no private path.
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
from dtlib import anomaly_scene as scene_lib  # scene pins, host resolution, cameras, roots, truth and packaging
from dtlib import container  # Kit capture steps inside this allocation
from dtlib import damage_layer as dl  # damage fields, micro-mesh layers and isolation checks
from dtlib import fault_registry  # registry validation
from dtlib import spectral  # CIE tables
from dtlib import sph_crater as sc  # CP1b material lists and laboratory inputs
from dtlib import telemetry  # background compute sampler
from programs.anomaly_surface import world_triangles  # scene triangles for line of sight
from programs.anomaly_visibility import measure_pair  # matched-pair observability
from programs.fault_inject import bound_material_name  # host material family names

print(f"[composer imports] python={sys.version.split()[0]} numpy={np.__version__} cupy={cp.__version__} pandas={pd.__version__} jsonschema={importlib.metadata.version('jsonschema')}", flush=True)
print(f"[composer imports] dtlib={Path(dtlib.__file__).parent} damage_layer={dl.__file__} anomaly_scene={scene_lib.__file__} usd_layer_api={Sdf.Layer.__module__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob comes from the environment with its documented default; the seed is the project seed, and each anomaly draws from the seed plus its global anomaly id.

# %%
# Resolve the run parameters, assert the GPU and start the compute sampler.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent
STUDY, EXPERIMENT = "semantics_zones_anomalies", "anomaly_scene_composer_v1"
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
RENDER_PRESETS = os.environ.get("DT_SCENES_RENDER_PRESETS", "family" if RUN_MODE == "test" else "all")
DIAGNOSTIC_NEAR_MULTIPLE = float(os.environ.get("DT_SCENES_DIAGNOSTIC_NEAR_MULTIPLE", "1.5"))
DIAGNOSTIC_TARGET_PX = float(os.environ.get("DT_SCENES_DIAGNOSTIC_TARGET_PX", "256"))
OCCLUSION_TOLERANCE_M = float(os.environ.get("DT_SCENES_OCCLUSION_TOLERANCE_M", "0.01"))
PROBE_S = float(os.environ.get("DT_SCENES_PROBE_S", "120"))
CAPTURE_HEARTBEAT_S = float(os.environ.get("DT_SCENES_CAPTURE_HEARTBEAT_S", "30"))
FIGURE_CROP_PX = int(os.environ.get("DT_SCENES_FIGURE_CROP_PX", "48"))
POLL_S = float(os.environ.get("DT_SCENES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_SCENES_EXPECTED_GPUS", "1"))
CONVERTER = PACKAGE_ROOT / "tools/miluph_h5_to_npz.py"
if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
if RENDER_PRESETS not in {"family", "all"}:
    raise ValueError(f"DT_SCENES_RENDER_PRESETS must be family or all, received {RENDER_PRESETS!r}")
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
SCENES, WRITER, SWAP, TABLES, FIGURES, PROBE = (OUTPUT_ROOT / name for name in ("scenes", "writer_exercise", "swap", "tables", "figures", "probe"))
for folder in tqdm((SCENES, WRITER, SWAP, TABLES, FIGURES, PROBE), desc="folders"):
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
for problem in tqdm(report["problems"], desc='anomaly_scene_composer_v1: Load the target configuration and', leave=False):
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
for pin in tqdm((scene_pin, camera_pin), desc='anomaly_scene_composer_v1: Resolve the pins, the camera mode', leave=False):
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

# %% [markdown]
# ## 3. Physics Damage Fields
# Rebuild each record's surface displacement map from the CP1b run's first and last dumps with the run's own functions, check it against the run's metrics table within one map cell, and classify every cell into a damage layer. Each metric reports whether it reproduces exactly; one that does not is a finding about the table, not a tuned tolerance.

# %% [markdown]
# ### 3.1 Run Of Record
# Read the CP1b attempt record and its scenario and metrics tables; the attempt is named by the run, never by configuration.

# %%
# Load the CP1b attempt and the tables the records name.
print('[anomaly_scene_composer_v1] Load the CP1b attempt and the tables the records name', flush=True)
cp1b = json.loads((CP1B_ATTEMPT / "attempt.json").read_text(encoding="utf-8"))
if cp1b["experiment"] != "sph_crater_cp1b":
    raise RuntimeError(f"{CP1B_ATTEMPT} is a {cp1b['experiment']} attempt, not sph_crater_cp1b")
SEALED_CP1B = Path("/data/groups/digital_twin/records/runs") / STUDY / cp1b["attempt_id"]
cp1b_summary = json.loads((CP1B_ATTEMPT / "outputs/run_summary.json").read_text(encoding="utf-8"))
physics_records = [record for record in config["test_records"] if record.get("physics")]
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
print('[anomaly_scene_composer_v1] Draw the seeded site of every record', flush=True)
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
render_presets = [preset] if RENDER_PRESETS == "family" else [row["preset"] for row in lighting]
for view in tqdm(views, desc='anomaly_scene_composer_v1: Build the camera presets, check l', leave=False):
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
print('[anomaly_scene_composer_v1] Compose the healthy and damaged roots', flush=True)
SCENE_ROOT.mkdir(parents=True, exist_ok=True)
camera_layer = scene_lib.write_camera_layer(SCENE_ROOT / "cameras.usda", views, tuple(float(v) for v in reference_sidecar["camera_params"]["cameraNearFar"]), METERS_PER_UNIT, UP_AXIS)
root_data = {"scene": scene_name, "target": TARGET, "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "scene_manifest_sha256": scene_pin["manifest_sha256"], "content_label": scene_records[0]["content_label"]}
healthy_root = scene_lib.compose_root(SCENE_ROOT / "healthy_scene.usda", ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "healthy"})
damaged_root = scene_lib.compose_root(SCENE_ROOT / "anomaly_scene.usda", [f"./layers/{written['layer']}", "./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "damaged", "anomalies": written["layer"]})
for path in (camera_layer, healthy_root, damaged_root):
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
# Write one truth record per anomaly, validated against the shared schema and carried only under `simulator_truth.damage_labels`; observability joins after the captures.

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


truths = {record["global_anomaly_id"]: truth_record(record) for record in tqdm(physics_records, desc="truth records")}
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
# Name each view by state and role so both launches write into one folder per preset without collisions.

# %%
# Build the matched capture views of both states.
print('[anomaly_scene_composer_v1] Build the matched capture views of both states', flush=True)
spp = int(reference_sidecar["total_spp"])
exposure = reference_sidecar["exposure"]
contract = PRESET_ROOT / "kit_contract.json"
calibration = {"name": "calibration", "position": reference["position"], "look_at": reference["look_at"], "focal_length_mm": reference["focal_length_mm"], "horizontal_aperture_mm": reference["horizontal_aperture_mm"],
               "tag": f"published {reference['name']}", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": preset}]}
CAPTURE_KEYS = ("position", "look_at", "up", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "tag", "require_semantic_classes")
capture_views = {}
for render_preset in tqdm(render_presets, desc='anomaly_scene_composer_v1: Build the matched capture views o', leave=False):
    for state in ("healthy", "damaged"):
        rows = []
        for view in [calibration, *views]:
            row = {k: v for k, v in view.items() if k in CAPTURE_KEYS}
            row.update(name=f"{state}__{view['name']}", auxiliary_variants=[{"prim": "/World/Environment", "set": "lighting", "selection": render_preset}])
            rows.append(row)
        capture_views[(render_preset, state)] = rows
print(f"[composer views] presets={render_presets} views_per_state={len(views) + 1} resolution={model['width']}x{model['height']} spp={spp} exposure_s={exposure['exposure_time_s']} contract={contract.name}", flush=True)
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
for (render_preset, state), rows in tqdm(list(capture_views.items()), desc="capture launches"):
    out = RENDER_ROOT / render_preset
    out.mkdir(parents=True, exist_ok=True)
    views_path = out / f"views_{state}.json"
    scene_lib.write_json_atomic(views_path, rows)
    stage_path = healthy_root if state == "healthy" else damaged_root
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(stage_path), "--out-dir", str(out), "--views", str(views_path), "--width", str(model["width"]), "--height", str(model["height"]),
               "--total-spp", str(spp), "--report", str(out / f"capture_report_{state}.json"), "--contract", str(contract), "--exposure-mode", "fixed", "--exposure-calibration-view", f"{state}__calibration",
               "--png", "container", "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
               "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma",
               "--annotators", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation,instance_id_segmentation", "--semantic-types", "class",
               "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")]
    stage_digest = hashlib.sha256("".join(sha256_file(p) for p in (stage_path, camera_layer, *( [LAYER_ROOT / written["layer"]] if state == "damaged" else []))).encode() + views_path.read_bytes()).hexdigest()
    stamp = out / f"capture_{state}.inputs_sha256"
    previous = out / f"capture_report_{state}.json"
    if stamp.is_file() and stamp.read_text().strip() == stage_digest and previous.is_file() and json.loads(previous.read_text(encoding="utf-8")).get("status") == "MEASURED":
        capture_reports[(render_preset, state)] = json.loads(previous.read_text(encoding="utf-8"))
        age_s = file_age_s(previous)
        print(f"[composer capture cache hit] preset={render_preset} state={state} inputs_sha256={stage_digest[:12]} report={previous} age_s={age_s:.0f} saved_s={capture_reports[(render_preset, state)].get('elapsed_s')}", flush=True)
        continue
    print(f"[composer capture cache miss] preset={render_preset} state={state} inputs_sha256={stage_digest[:12]} previous_report={previous.is_file()}", flush=True)
    probe = None
    if state == "damaged":
        probe_paths[render_preset] = PROBE / f"gpu_probe_{render_preset}.json"
        probe = subprocess.Popen(["jwst-gpu-preflight", "probe", "--seconds", str(PROBE_S), "--uuid", GPU_UUID, "--out", str(probe_paths[render_preset])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f"[composer probe start] pid={probe.pid} seconds={PROBE_S} uuid={GPU_UUID} out={probe_paths[render_preset]}", flush=True)
    launch_started = time.perf_counter()
    print(f"[composer capture start] preset={render_preset} state={state} stage={stage_path.name} views={len(rows)} image={container.DEFAULT_IMAGE} log={out / f'capture_{state}.log'}", flush=True)
    container.run_step(command, log_path=out / f"capture_{state}.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                       env={"DT_KIT_CONTRACT": str(contract), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=True)
    if probe is not None:
        output, _ = probe.communicate()
        print(f"[composer probe done] returncode={probe.returncode} out={probe_paths[render_preset]} tail={output.strip().splitlines()[-3:] if output else []}", flush=True)
    capture_reports[(render_preset, state)] = json.loads((out / f"capture_report_{state}.json").read_text(encoding="utf-8"))
    report_row = capture_reports[(render_preset, state)]
    if report_row.get("status") != "MEASURED":
        raise RuntimeError(f"capture did not pass: preset={render_preset} state={state} status={report_row.get('status')} failure={report_row.get('failure')}")
    stamp.write_text(stage_digest + "\n", encoding="utf-8")
    print(f"[composer capture done] preset={render_preset} state={state} views={report_row.get('views')} peak_device_mib={report_row.get('memory_peak', {}).get('peak_device_used_mib')} elapsed_s={time.perf_counter() - launch_started:.1f}", flush=True)

# %% [markdown]
# ### 7.3 Capture Cost
# Tabulate the render time of every view and the peak device memory of every launch from the capture reports and sidecars, with the device probe's summary.

# %%
# Tabulate GPU time and memory per view and launch.
cost_rows = []
for (render_preset, state), rows in tqdm(capture_views.items(), desc='anomaly_scene_composer_v1: Tabulate GPU time and memory per ', leave=False):
    out = RENDER_ROOT / render_preset
    report_row = capture_reports[(render_preset, state)]
    for row in rows:
        sidecar = json.loads((out / f"{row['name']}.sidecar.json").read_text(encoding="utf-8"))
        cost_rows.append({"preset": render_preset, "state": state, "view": row["name"], "render_s": sidecar["timing"]["render_s"], "view_total_s": sidecar["timing"]["view_total_s"], "spp": sidecar.get("total_spp"), "width": sidecar.get("width"), "height": sidecar.get("height"),
                          "launch_elapsed_s": report_row.get("elapsed_s"), "launch_peak_device_mib": report_row.get("memory_peak", {}).get("peak_device_used_mib"),
                          "launch_peak_process_mib": report_row.get("memory_peak", {}).get("peak_process_mib"), "memory_attribution": report_row.get("memory_peak", {}).get("attribution"), "memory_measured": report_row.get("memory_peak", {}).get("measured")})
cost = pd.DataFrame(cost_rows)
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
probes = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in probe_paths.items() if path.is_file()}
render_probe = {"job": job_id, "gpu_uuid": GPU_UUID, "counters_scope": "nvidia-smi and NVML report the whole shared card, so SM and memory include co-tenant jobs; per-view render time and the capture's own memory probe are this job's cost", "gres": os.environ.get("SLURM_JOB_GRES") or os.environ.get("SLURM_GRES"), "budget": budget, "views_per_launch": len(views) + 1,
                "render_s_median": float(cost.render_s.median()), "render_s_max": float(cost.render_s.max()), "launch_elapsed_s": cost.groupby(["preset", "state"]).launch_elapsed_s.first().to_dict(),
                "launch_peak_device_mib": cost.groupby(["preset", "state"]).launch_peak_device_mib.first().to_dict(), "launch_peak_process_mib": cost.groupby(["preset", "state"]).launch_peak_process_mib.first().to_dict(),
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
obs_rows = []
(SCENE_ROOT / "masks").mkdir(parents=True, exist_ok=True)
for render_preset in tqdm(render_presets, desc="presets"):
    out = RENDER_ROOT / render_preset
    for view in views:
        pair = {"id": f"{truth['anomaly_key']}__{view['name']}", "healthy_view": f"healthy__{view['name']}", "damaged_view": f"damaged__{view['name']}"}
        measured = measure_pair(out, pair, truth)
        # the coating-loss disc leaves the uplifted rim in the surround band, so a second footprint covers the whole physics-resolved relief disc
        relief = measure_pair(out, {**pair, "id": f"{pair['id']}__relief"}, {**truth, "characteristic_size_m": truth["physical"]["relief_footprint_m"]})
        site_stats = scene_lib.site_change(out, pair["healthy_view"], pair["damaged_view"], measured["projected_center_px"], relief["projected_footprint_px"] / 2 + RESOLVABLE_PX, CHANGE_MIN)
        for row in (measured, relief):
            shutil.copy2(out / row["mask"], SCENE_ROOT / "masks" / f"{render_preset}__{row['mask']}")
        truth.setdefault("observability", {})[f"{render_preset}/{view['name']}"] = {**measured, "range_m": view["range_m"], "range_quantity": view["range_quantity"], "preset": render_preset,
                                                                                   "mask": f"masks/{render_preset}__{measured['mask']}", "render_root": f"attempt outputs/renders/{render_preset}, joins the scene from the sealed record",
                                                                                   "relief_footprint": {**relief, "mask": f"masks/{render_preset}__{relief['mask']}"}, "site_change": site_stats}
        obs_rows.append({"preset": render_preset, "view": view["name"], "range_m": view["range_m"], "quantity": view["range_quantity"], "status": measured["status"], "footprint_px": measured["projected_footprint_px"],
                         "resolvable_px": measured["resolvable_threshold_px"], "damage_pixels": measured["damage_pixels"], "contrast_pixels": measured["contrast_pixels"], "rgb_mae_damage": measured["rgb_mae_damage"],
                         "rgb_mae_band": measured["rgb_mae_band"], "contrast_threshold": measured["contrast_threshold"], "patch_instance_pixels": measured["replacement_instance_pixels"], "host_pixels": measured["healthy_target_pixels"],
                         "pixel_footprint_m": measured["pixel_footprint_m"], "relief_status": relief["status"], "relief_footprint_px": relief["projected_footprint_px"], "relief_damage_pixels": relief["damage_pixels"],
                         "relief_contrast_pixels": relief["contrast_pixels"], "relief_rgb_mae": relief["rgb_mae_damage"], "relief_rgb_mae_band": relief["rgb_mae_band"], "site_radius_px": site_stats["radius_px"],
                         "site_max_rgb8": site_stats["site_max_rgb8"], "site_pixels_changed": site_stats["site_pixels_changed"], "outside_p99_rgb8": site_stats["outside_p99_rgb8"], "outside_max_rgb8": site_stats["outside_max_rgb8"]})
        print(f"[composer observability] preset={render_preset} view={view['name']} range_m={view['range_m']:.4g} status={measured['status']} footprint_px={measured['projected_footprint_px']:.3g} damage_px={measured['damage_pixels']} contrast_px={measured['contrast_pixels']} rgb_mae={measured['rgb_mae_damage']}", flush=True)
        print(f"[composer observability] preset={render_preset} view={view['name']} relief_status={relief['status']} relief_px={relief['projected_footprint_px']:.3g} relief_damage_px={relief['damage_pixels']} relief_contrast_px={relief['contrast_pixels']} site_max_rgb8={site_stats['site_max_rgb8']:.0f} site_changed_px={site_stats['site_pixels_changed']} outside_p99_rgb8={site_stats['outside_p99_rgb8']:.1f} outside_max_rgb8={site_stats['outside_max_rgb8']:.0f}", flush=True)
observability = pd.DataFrame(obs_rows)
observability.to_csv(TABLES / "observability.csv", index=False)
jsonschema.validate(truth, truth_schema)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document([truth], [], registry["truth_access"]["rule"]))
display(observability)

# %% [markdown]
# ### 8.2 Healthy, Damaged & Mask
# Show each view's healthy and damaged captures cropped around the projected damage centre, the healthy-to-damaged difference, and the coating-loss mask (red) over the relief mask (green). The figure's sidecar carries the measured numbers.

# %%
# Draw the matched captures with their masks.
print('[anomaly_scene_composer_v1] Draw the matched captures with their masks', flush=True)
rows_shown = [(render_preset, view) for render_preset in render_presets for view in views]
figure, axes = plt.subplots(len(rows_shown), 4, figsize=(16, 4.2 * len(rows_shown)), squeeze=False)
sidecar_rows = []
for (render_preset, view), (ax_h, ax_d, ax_x, ax_m) in zip(rows_shown, axes, strict=True):
    out = RENDER_ROOT / render_preset
    measured = truth["observability"][f"{render_preset}/{view['name']}"]
    images = {}
    for state in tqdm(("healthy", "damaged"), desc='anomaly_scene_composer_v1: Draw the matched captures with th', leave=False):
        sidecar = json.loads((out / f"{state}__{view['name']}.sidecar.json").read_text(encoding="utf-8"))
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
# ## 9. Packaging
# Write the Group 2 README, `REPRODUCE.json` and the manifest, then scan the scene folder for private paths. In test mode the record says why the scene is not yet publishable.

# %%
# Write the README, REPRODUCE.json and manifest and scan for private paths.
sampler.set_phase("package")
readme = f"""# {TARGET.upper()} Anomaly Scene: {scene_name}

## Contents

- [1. Layout](#1-layout)
- [2. Truth Access](#2-truth-access)
- [3. Status](#3-status)

## 1. Layout

- **Damaged root:** `anomaly_scene.usda` sublayers `layers/{written['layer']}` and `cameras.usda` over the pinned `{scene_pin['deliverable']}/versions/{scene_pin['version']}` stage.
- **Healthy root:** `healthy_scene.usda` sublayers `cameras.usda` over the same pinned stage.
- **Damage subtree:** `{written['subtree_root']}`; the only opinion outside it is `holeIndices` on `{written['host_prim']}` (see `isolation.json`).
- **Cameras:** `cameras.usda` and `views.json`, at the inspector ranges the footprint table cites, plus one geometry diagnostic view that is not an inspector range.
- **Lighting:** the pinned scene's `/World/Environment` lighting variants with their confounder roles in `lighting_presets.json`.
- **Validation renders:** the matched captures with sidecars and capture reports stay in the run's attempt until it is sealed, then join this folder as `validation_renders/<preset>/`; damage masks are in `masks/`.

## 2. Truth Access

- **Field:** `truth/simulator_truth.json` carries every damage label under `simulator_truth.damage_labels`, for supervision and evaluation only; no label reaches a sensor-conditioned input.

## 3. Status

- **Content:** {truth['content_label']}. Not published; publication waits for the owner's CP5b approval.
"""
(SCENE_ROOT / "README.md").write_text(readme, encoding="utf-8")


def dump_cache(dump: str, fields_read: tuple[str, ...]) -> str:
    """Name of the archive sph_crater.read_h5 caches beside a dump for one field list."""
    return f"{Path(dump).stem}.full.{hashlib.sha1(','.join(fields_read).encode()).hexdigest()[:8]}.npz"


reproduce = scene_lib.reproduce_record(
    "jwst-inspect/jwst_inspect", commit,
    entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:<n> --cpus-per-task=<c> --mem=<m> --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE={RUN_MODE},DT_CP1B_ATTEMPT=<sealed sph_crater_cp1b attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<sealed sources attempt>,DT_SPH_MATERIALS_ATTEMPT=<sealed materials attempt> sbatch/run_anomaly_scene_composer_v1.sbatch",
    environment=f"kernel jwst-dt from the shared Miniforge with environment/jwst-dt.requirements.lock at the commit; Isaac Sim container {container.DEFAULT_IMAGE}; Python {sys.version.split()[0]}",
    inputs=[TARGET_STAGE, Path(camera_pin["file"]), *sorted({Path(spec_row["table"]) for specs in layer_specs.values() for spec_row in specs.values()})], run_record=f"slurm:{job_id}",
    extra={"run_mode": RUN_MODE, "attempt_id": ATTEMPT_ROOT.name, "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")},
     "camera_pin": {k: camera_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")},
     "physics_inputs": [{"attempt_id": cp1b["attempt_id"], "sealed_record": str(SEALED_CP1B), "sealed": (SEALED_CP1B / "seal.json").is_file(), "case": fields[scene_gid].case,
                         "files": [{"name": name, "sha256": sha256_file(CP1B_ATTEMPT / "outputs/runs" / fields[scene_gid].case / name)} for name in (dump_cache(fields[scene_gid].provenance["first_dump"], dl.FIRST_DUMP_FIELDS), dump_cache(fields[scene_gid].provenance["last_dump"], dl.LAST_DUMP_FIELDS))]
                         + [{"name": fields[scene_gid].provenance["metrics_table"], "sha256": fields[scene_gid].provenance["metrics_table_sha256"]}]}],
     "commit_state": "topic branch, unmerged" if not dirty else "dirty working tree", "publishable": False,
     "not_publishable_because": ["test mode", "CP1b test content, not pack content", "the physics attempt is not sealed" if not (SEALED_CP1B / "seal.json").is_file() else "physics sealed", "commit not on canonical main", "CP4 and CP5b approvals pending"]})
scene_lib.write_json_atomic(SCENE_ROOT / "REPRODUCE.json", reproduce)
leaks = scene_lib.private_path_scan(SCENE_ROOT)
render_leaks = scene_lib.private_path_scan(RENDER_ROOT)
print(f"[composer private path] capture files naming the run folder (they stay in the attempt until sealed): {len(render_leaks)} of {sum(1 for p in RENDER_ROOT.rglob('*') if p.suffix in scene_lib.TEXT_SUFFIXES)}", flush=True)
manifest = scene_lib.write_manifest(SCENE_ROOT)
print(f"[composer package] readme={SCENE_ROOT / 'README.md'} reproduce={SCENE_ROOT / 'REPRODUCE.json'} inputs={len(reproduce['inputs'])} private_path_files={len(leaks)} manifest={manifest['manifest']} files={manifest['files']} bytes={manifest['total_bytes']} manifest_sha256={manifest['manifest_sha256'][:12]}", flush=True)
for name, found in tqdm(leaks.items(), desc='anomaly_scene_composer_v1: Write the README, REPRODUCE.json ', leave=False):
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
           "render_probe": str(PROBE / "render_probe.json"), "scene_manifest_sha256_out": manifest["manifest_sha256"], "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "commit": commit}
scene_lib.write_json_atomic(OUTPUT_ROOT / "run_summary.json", summary)
plt.show()
print(f"[composer paths] scene={SCENE_ROOT} damaged_root={damaged_root} truth={SCENE_ROOT / 'truth/simulator_truth.json'} layer={LAYER_ROOT / written['layer']} renders={RENDER_ROOT} writer_exercise={WRITER} swap={SWAP}", flush=True)
print(f"[anomaly_scene_composer_v1 done] mode={RUN_MODE} statuses={sorted(set(observability.status))} isolation={sorted(set(r['status'] for r in isolation_rows))} elapsed_s={summary['elapsed_s']}", flush=True)
