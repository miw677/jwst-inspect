# %% [markdown]
# # 1. Sunshield Perforation Scene
# Compose one JWST scene with a sunshield perforation through layer 1 and its debris-spray deposit on layer 2, from an impactor drawn from a fault registry v3 severity band, the CP2 perforation run (D-apmc5-367) and the CP3 hot spot (D-apmc5-368). Capture RGB and range at the inspector ranges with the composer v2 chain, render the LWIR channel with `lwir.render` through `lwir_sensor.camera_frame` (D-apmc5-376), and measure observability per capture and channel (D-apmc5-346). Test content for cards G1-24, G1-12S and G1-26; nothing here is published before the owner's CP4 and CP5b reviews.

# %% [markdown]
# ## Contents
# - [2. Setup & Pins](#2-setup--pins)
# - [3. Impactor, Hole & Spray](#3-impactor-hole--spray)
# - [4. Host Sites & Damage Layers](#4-host-sites--damage-layers)
# - [5. Scene Composition](#5-scene-composition)
# - [6. Validation Renders](#6-validation-renders)
# - [7. RGB & Range Observability](#7-rgb--range-observability)
# - [8. LWIR Channel](#8-lwir-channel)
# - [9. Packaging](#9-packaging)
# - [10. Results & Compute](#10-results--compute)

# %% [markdown]
# ## 2. Setup & Pins

# %% [markdown]
# ### 2.1 Imports
# Load the libraries this experiment uses, each with its role.

# %%
# Load the libraries this experiment uses, each with its role.
print('[anomaly_scene_perforation_v1] Load the libraries this experiment uses, each with its role', flush=True)
import csv  # footprint rows and raw manifest
import hashlib  # capture input digests
import json  # records and sidecars
import math  # geometry
import os  # documented run parameters
import shutil  # copy masks into the scene folder
import subprocess  # git identity, device query and the GPU probe
import sys  # interpreter version
import time  # stamps and elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # device checks
import jsonschema  # truth validation
import matplotlib.pyplot as plt  # figures
import numpy as np  # geometry and frames
import pandas as pd  # tables
import psutil  # host resources
import warp as wp  # GPU ray tracing of the LWIR scene
import yaml  # configuration files
from IPython.display import display  # tables in the executed notebook
from pxr import Sdf, Usd, UsdGeom  # composition and layer inspection
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
import dtlib  # the package this notebook runs from
from dtlib import anomaly_scene as scene_lib  # pins, cameras, roots, truth and packaging
from dtlib import container  # Kit capture steps inside this allocation
from dtlib import damage_layer as dl  # micro-mesh damage layers and isolation checks
from dtlib import fault_registry  # registry validation
from dtlib import film_spot as fs  # CP3 spot knobs
from dtlib import lwir  # LWIR scene render (session A, D-apmc5-376)
from dtlib import lwir_sensor as ls  # LWIR camera chain from the inspector specification v1.1
from dtlib import perforation as pf  # impactor draw, CP2 hole and spray rules, CP3 spot and cell temperatures
from dtlib import sensor_model  # inspector camera noise and range channel
from dtlib import spectral  # CIE tables
from dtlib import telemetry  # background compute sampler
from programs.anomaly_surface import MeshFaces, world_triangles  # host faces and scene triangles
from programs.anomaly_visibility import measure_pair  # matched-pair observability
from programs.fault_inject import selected_meshes  # meshes by semantic class

print(f"[perforation imports] python={sys.version.split()[0]} numpy={np.__version__} cupy={cp.__version__} warp={wp.config.version} pandas={pd.__version__} dtlib={Path(dtlib.__file__).parent}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob comes from the environment with its documented default; the seed is the project seed and the anomaly draws from the seed plus its global anomaly id, impactor first and site second.

# %%
# Resolve the run parameters, assert the GPU and start the compute sampler.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent
STUDY, EXPERIMENT = "semantics_zones_anomalies", "anomaly_scene_perforation_v1"
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
TARGET = os.environ.get("DT_TARGET", "jwst")
SEED = int(os.environ.get("DT_SEED", "50"))
GID = int(os.environ.get("DT_PERF_GLOBAL_ANOMALY_ID", "1"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
CP3_ATTEMPT = Path(os.environ["DT_CP3_ATTEMPT"]).resolve()
CP2_ATTEMPT_ENV = os.environ.get("DT_CP2_ATTEMPT", "")  # empty reads the registry's --cp2-attempt run
REGISTRY_V3 = PACKAGE_ROOT / os.environ.get("DT_PERF_REGISTRY", "config/targets/jwst/fault_registry_v3.yaml")
FAMILY_ID = os.environ.get("DT_PERF_FAMILY", "film_perforation_spray")
SEVERITY_BAND = os.environ.get("DT_PERF_SEVERITY_BAND", "once_per_1_years")
THERMAL_CONFIG = PACKAGE_ROOT / os.environ.get("DT_THERMAL_CONFIG", "config/thermal/sunshield_thermal_v1.yaml")
LWIR_SPEC = PACKAGE_ROOT / os.environ.get("DT_PERF_LWIR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")
REFERENCE_VIEW = os.environ.get("DT_PERF_REFERENCE_VIEW", "sunshield_backlit")  # published view on the sun side of layer 1
LIGHTING_PRESET = os.environ.get("DT_PERF_LIGHTING_PRESET", "sunshield_backlit")  # the preset that puts the sun on layer 1's side
ASSETS_ROOT = Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets"))
CURRENT_CSV = ASSETS_ROOT / "CURRENT.csv"
RAW_MANIFEST = Path(os.environ.get("DT_RAW_MANIFEST", "/data/shared/raw/manifest.csv"))
CIE_DIR = Path(os.environ.get("DT_CIE_DIR", str(PACKAGE_ROOT / "data/cie")))
CIE_CMF = CIE_DIR / os.environ.get("DT_CIE_CMF", "CIE_xyz_1931_2deg.csv")
CIE_ILLUMINANT = CIE_DIR / os.environ.get("DT_CIE_ILLUMINANT", "CIE_std_illum_D65.csv")
RENDER_PRESETS = os.environ.get("DT_SCENES_RENDER_PRESETS", "confounders" if RUN_MODE == "test" else "all")
HOLE_MAP_RADII = int(os.environ.get("DT_PERF_HOLE_MAP_RADII", "3"))  # hole micro-mesh disc radius in hole radii
HOLE_RINGS = int(os.environ.get("DT_PERF_HOLE_RINGS", "16"))  # micro-mesh rings inside the hole radius
DEPOSIT_MAP_RADII = float(os.environ.get("DT_PERF_DEPOSIT_MAP_RADII", "2"))  # deposit disc radius in r90, raised to the spot's tenth-rise radius when that is larger
DEPOSIT_RINGS = int(os.environ.get("DT_PERF_DEPOSIT_RINGS", "8"))  # micro-mesh rings inside r90
SPOT_MODE = os.environ.get("DT_PERF_SPOT_MODE", "full")  # CP3's run mode, so the reference spot reproduces
SPOT_REPRO_RTOL = float(os.environ.get("DT_PERF_SPOT_REPRO_RTOL", "1e-3"))  # relative peak agreement that reproduces the CP3 reference spot
CELL_AREA_RTOL = float(os.environ.get("DT_PERF_CELL_AREA_RTOL", "1e-9"))  # patch-area agreement that proves the CP3 frame and numbering
EXPOSURE_STOPS = [float(v) for v in os.environ.get("DT_SCENES_EXPOSURE_STOPS", "-1,0,1").split(",")]  # composer v2 design assumption
RANGE_SAMPLES = int(os.environ.get("DT_RANGE_SAMPLES", "1"))
RANGE_DETECT_SIGMA = float(os.environ.get("DT_RANGE_DETECT_SIGMA", "3"))  # composer v2 design assumption: observable beyond three standard errors
LWIR_DETECT_SIGMA = float(os.environ.get("DT_LWIR_DETECT_SIGMA", str(RANGE_DETECT_SIGMA)))  # same rule for the thermal channel: contrast beyond this many lens-referred NETD
DIAGNOSTIC_ROLE = os.environ.get("DT_PERF_DIAGNOSTIC_ROLE", "closeup")  # inspector range whose camera line carries the geometry diagnostic view
DIAGNOSTIC_TARGET_PX = float(os.environ.get("DT_SCENES_DIAGNOSTIC_TARGET_PX", "256"))
OCCLUSION_TOLERANCE_M = float(os.environ.get("DT_SCENES_OCCLUSION_TOLERANCE_M", "0.01"))
PROBE_S = float(os.environ.get("DT_SCENES_PROBE_S", "120"))
CAPTURE_HEARTBEAT_S = float(os.environ.get("DT_SCENES_CAPTURE_HEARTBEAT_S", "30"))
FIGURE_CROP_PX = int(os.environ.get("DT_SCENES_FIGURE_CROP_PX", "48"))
LWIR_CROP_PX = int(os.environ.get("DT_PERF_LWIR_CROP_PX", "32"))
LWIR_RAYS_ACROSS_HOLE = float(os.environ.get("DT_PERF_LWIR_RAYS_ACROSS_HOLE", "4"))  # supersampling density: rays across the hole's projected diameter inside the window block
LWIR_SURROUND_PX = int(os.environ.get("G1_12S_CONTRAST_BAND_PX", "24"))  # surround annulus width, the RGB contrast band of programs/anomaly_visibility.py
POLL_S = float(os.environ.get("DT_SCENES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_SCENES_EXPECTED_GPUS", "1"))
SUNSHIELD_CLASS = os.environ.get("DT_SUNSHIELD_CLASS", "sunshield_membrane")
if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
if RENDER_PRESETS not in {"family", "confounders", "all"}:
    raise ValueError(f"DT_SCENES_RENDER_PRESETS must be family, confounders or all, received {RENDER_PRESETS!r}")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("geometry, capture and measurement require the notebook kernel inside a Slurm GPU allocation")
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"detected {devices} CUDA devices, expected DT_SCENES_EXPECTED_GPUS={EXPECTED_GPUS}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
GPU_UUID = smi.split(",")[0].strip()
budget = subprocess.run(["jwst-gpu-budget"], capture_output=True, text=True).stdout.strip()
print(f"[perforation GPU] job={os.environ['SLURM_JOB_ID']} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
print(f"[perforation GPU budget] {' | '.join(budget.splitlines())}", flush=True)
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
SCENES, TABLES, FIGURES, PROBE, LWIR_ROOT = (OUTPUT_ROOT / name for name in ("scenes", "tables", "figures", "probe", "lwir"))
for folder in tqdm((SCENES, TABLES, FIGURES, PROBE, LWIR_ROOT), desc='anomaly_scene_perforation_v1: Resolve the run parameters, as', leave=False):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
wp.init()
sampler = telemetry.Sampler(interval_s=POLL_S, device_uuid=GPU_UUID).start()
sampler.set_phase("pins")
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "notebooks", "config"], cwd=PACKAGE_ROOT, capture_output=True, text=True).stdout.strip()
print(f"[perforation params] mode={RUN_MODE} target={TARGET} seed={SEED} gid={GID} band={SEVERITY_BAND} family={FAMILY_ID} reference_view={REFERENCE_VIEW} lighting={LIGHTING_PRESET} render_presets={RENDER_PRESETS} attempt={ATTEMPT_ROOT.name} commit={commit} dirty={bool(dirty)}", flush=True)
print(f"[perforation params] hole_map_radii={HOLE_MAP_RADII} hole_rings={HOLE_RINGS} deposit_map_radii={DEPOSIT_MAP_RADII} deposit_rings={DEPOSIT_RINGS} spot_mode={SPOT_MODE} exposure_stops={EXPOSURE_STOPS} range_sigma={RANGE_DETECT_SIGMA} lwir_sigma={LWIR_DETECT_SIGMA} cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ### 2.3 Configuration & Registry
# Load the target configuration for its pins and footprint table, validate fault registry v3 for the family's severity bands and physics runs, and read the CP3 thermal configuration for the sunshield layer order.

# %%
# Load the configuration, registry v3 and the CP3 layer order.
sha256_file = scene_lib.sha256_file
config = scene_lib.load_target_config(PACKAGE_ROOT, TARGET)
registry = fault_registry.load(REGISTRY_V3)
problems = fault_registry.validate(registry, PACKAGE_ROOT)["problems"]
for problem in tqdm(problems, desc='anomaly_scene_perforation_v1: Load the configuration, regist', leave=False):
    print(f"[perforation registry problem] {problem}", flush=True)
if problems:
    raise RuntimeError(f"{REGISTRY_V3} has {len(problems)} problems")
family = registry["families"]["visual"][FAMILY_ID]
band = next((b for b in family["severity"]["bands"] if b["id"] == SEVERITY_BAND), None)
if band is None:
    raise RuntimeError(f"band {SEVERITY_BAND} is not a severity band of {FAMILY_ID}: {[b['id'] for b in family['severity']['bands']]}")
cp2_run = next(r for r in family["physics_runs"] if "cp2" in r["role"])
CP2_ATTEMPT = Path(CP2_ATTEMPT_ENV or cp2_run["attempt"]).resolve()
IMPACT_ATTEMPT = Path(family["severity"]["attempt"]).resolve()
severity_doc = yaml.safe_load((PACKAGE_ROOT / registry["impact_severity"]["source"].split("#")[0]).read_text(encoding="utf-8"))
thermal_cfg = yaml.safe_load(THERMAL_CONFIG.read_text(encoding="utf-8"))
MEMBRANES, COPIES = thermal_cfg["membranes"]["prims"], thermal_cfg["membranes"]["coated_copies"]
L1_FACE_ROOT, L1_FILM_ROOT, L2_FACE_ROOT, L2_FILM_ROOT = COPIES[0], MEMBRANES[0], COPIES[1], MEMBRANES[1]
LAYER_OF = {prim: i + 1 for i, prim in enumerate(MEMBRANES)} | {COPIES[0]: 1, COPIES[1]: 2}  # layer roots; every mesh beneath a root, damage subtrees included, belongs to its layer
truth_schema = json.loads((PACKAGE_ROOT / config["truth_schema"]).read_text(encoding="utf-8"))
print(f"[perforation registry] {REGISTRY_V3.name} status={registry['status']} family={FAMILY_ID} class={family['family_class']} hosts={family['host_classes']} band={band['id']} energy_j={band['energy_j']:.4g} interval_j={band['energy_k_interval_j']}", flush=True)
print(f"[perforation inputs] cp2={CP2_ATTEMPT.name} impact={IMPACT_ATTEMPT.name} cp3={CP3_ATTEMPT.name} attitude={severity_doc['attitude']} thermal_config={THERMAL_CONFIG.name}", flush=True)
print(f"[perforation layers] layer1 face={L1_FACE_ROOT} film={L1_FILM_ROOT}; layer2 face={L2_FACE_ROOT} film={L2_FILM_ROOT}; basis: {thermal_cfg['scene']['note']}", flush=True)

# %% [markdown]
# ### 2.4 Pinned Scene, Camera & Ranges
# Resolve the scene and inspector camera at their `versions/<version>` paths, read the camera model and the inspector ranges, and load the published reference view on the sun side of layer 1.

# %%
# Resolve the pins, camera model, ranges and the sun-side reference view.
scene_pin = scene_lib.resolve_pin(config["scene_pin"], ASSETS_ROOT, CURRENT_CSV)
camera_pin = scene_lib.resolve_pin(config["inspector_camera"], ASSETS_ROOT, CURRENT_CSV)
for pin in tqdm((scene_pin, camera_pin), desc='anomaly_scene_perforation_v1: Resolve the pins, camera model', leave=False):
    print(f"[perforation pin] {pin['deliverable']}@{pin['version']} path={pin['versions_path']} manifest_sha256={pin['manifest_sha256'][:12]} current={pin['current_version']} pin_is_current={pin['pin_is_current']}", flush=True)
if Path(registry["target_stage"]).resolve() != Path(scene_pin["file"]).resolve():
    raise RuntimeError(f"registry v3 target stage {registry['target_stage']} differs from the configuration pin {scene_pin['file']}")
TARGET_STAGE = Path(scene_pin["file"])
model = scene_lib.camera_model(Path(camera_pin["file"]))
ranges = scene_lib.footprint_ranges(PACKAGE_ROOT / config["footprint_table"], config["ranges"])
spec = yaml.safe_load((PACKAGE_ROOT / config["inspector_spec"]).read_text(encoding="utf-8"))
RESOLVABLE_PX = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", str(spec["observability"]["resolvable_pixels"]["value"])))
footprint_rows = list(csv.DictReader((PACKAGE_ROOT / config["footprint_table"]).open(encoding="utf-8", newline="")))
PRESET_ROOT = Path(scene_pin["versions_path"]) / "validation_renders" / LIGHTING_PRESET
reference_views = {view["name"]: view for view in json.loads((PRESET_ROOT / "views.json").read_text(encoding="utf-8"))}
reference = reference_views[REFERENCE_VIEW]
reference_sidecar = json.loads((PRESET_ROOT / f"{REFERENCE_VIEW}.sidecar.json").read_text(encoding="utf-8"))
facing_point = np.asarray(reference["position"], dtype=np.float64)
spp, exposure, contract = int(reference_sidecar["total_spp"]), reference_sidecar["exposure"], PRESET_ROOT / "kit_contract.json"
cmf, illuminant = spectral.load_cmf(CIE_CMF), spectral.load_illuminant(CIE_ILLUMINANT)
print(f"[perforation camera] {model['width']}x{model['height']} focal_mm={model['focal_length_mm']} ifov_rad={model['ifov_rad']:.6g} resolvable_px={RESOLVABLE_PX} reference={REFERENCE_VIEW} position={np.round(facing_point, 3).tolist()} spp={spp}", flush=True)
display(pd.DataFrame([{"role": role, **{k: row[k] for k in ("quantity", "range_m", "footprint_m", "resolvable_m")}} for role, row in ranges.items()]))

# %% [markdown]
# ## 3. Impactor, Hole & Spray
# Draw one impactor from the band's energy interval out of the impact-environment samples, size its hole on layer 1 from the CP2 simulated ladder, and prepare the CP2 spray rule, checked against the CP2 footprint table.

# %% [markdown]
# ### 3.1 Severity Band Impactor
# The draw is uniform over the samples whose energy lies inside the band's k interval, so speed, density and diameter come from the same environment model that defines the band.

# %%
# Draw the band impactor.
sampler.set_phase("impactor")
samples_path = IMPACT_ATTEMPT / "outputs/samples" / f"{TARGET}__{severity_doc['attitude'].replace(' ', '_')}.parquet"
samples = pd.read_parquet(samples_path)
rng = scene_lib.seeded_rng(SEED, GID)
impactor = pf.band_impactor(samples, band, rng)
cp3_tables = CP3_ATTEMPT / "outputs/tables"
spot_in = pf.cp3_spot_inputs(cp3_tables)
dp_over_t = impactor["diameter_m"] / spot_in["t_perf_m"]
print(f"[perforation impactor] samples={samples_path.name} rows={len(samples)} pool={impactor['pool']} drawn global_id={impactor['global_id']} energy_j={impactor['energy_j']:.4g} speed_kms={impactor['speed_ms'] / 1e3:.3f} density_kgm3={impactor['density_kgm3']:.0f} diameter_um={impactor['diameter_m'] * 1e6:.1f} incidence_deg={impactor['incidence_deg']:.1f}", flush=True)
print(f"[perforation impactor] pool diameter p05/p50/p95 um={np.round(impactor['pool_diameter_um_p05_p50_p95'], 1).tolist()} layer1_film_m={spot_in['t_perf_m']} dp_over_t={dp_over_t:.3f}", flush=True)
display(pd.DataFrame([{k: v for k, v in impactor.items() if not isinstance(v, list)}]))

# %% [markdown]
# ### 3.2 CP2 Hole Size
# Read the simulated dh/dp against projectile-to-film ratio from the CP2 refinement run and every run-of-record attempt, and size the hole by the refinement run; a ratio outside the ladder is held at the end value and flagged.

# %%
# Size the hole from the CP2 ladders.
holes_cp2 = pd.read_csv(CP2_ATTEMPT / "outputs/tables/hole_comparison.csv")
ladder = pf.hole_ladder(holes_cp2)
hole = pf.hole_diameter(ladder, dp_over_t, impactor["diameter_m"])
hole_rows = []
for attempt in tqdm(sorted(CP2_ATTEMPT.parent.glob("sph_perforation_v1__*")), desc='anomaly_scene_perforation_v1: Size the hole from the CP2 lad', leave=False):
    table = attempt / "outputs/tables/hole_comparison.csv"
    if not table.is_file():
        continue
    gates = pd.read_csv(attempt / "outputs/tables/gates.csv")
    row = pf.hole_diameter(pf.hole_ladder(pd.read_csv(table)), dp_over_t, impactor["diameter_m"])
    hole_rows.append({"attempt": attempt.name, "role": "refinement (scene)" if attempt == CP2_ATTEMPT else "run of record", "gates_passed": int(gates["pass"].sum()), "gates": len(gates),
                      "ladder_max_dp_over_t": row["ladder_range"][1], "nearest_case": row["nearest_case"], "dh_over_dp": row["dh_over_dp"], "dh_um": row["dh_m"] * 1e6, "outside_ladder": row["outside_ladder"]})
hole_table = pd.DataFrame(hole_rows)
hole_table.to_csv(TABLES / "hole_sources.csv", index=False)
HOLE_D = hole["dh_m"]
print(f"[perforation hole] dp_over_t={dp_over_t:.3f} ladder={hole['ladder_range']} outside={hole['outside_ladder']} nearest={hole['nearest_case']} dh_over_dp={hole['dh_over_dp']:.4f} dh_um={HOLE_D * 1e6:.1f}; {hole['nearest_laboratory']} laboratory dh_um={hole['laboratory_dh_m_at_nearest'] * 1e6:.1f} (CP2 rel error {hole['nearest_rel_error']:+.3f})", flush=True)
display(ladder[["name", "layers", "dp_over_t", "dh_over_dp", "laboratory", "laboratory_dh_over_dp", "rel_error"]])
display(hole_table)

# %% [markdown]
# ### 3.3 CP2 Spray Rule
# Rebuild the areal density of every CP2 footprint row from its spray mass and tabulated r90; the scene's r90 is interpolated linearly in gap between the run's own rows, so the rule is used only if the areal rebuild reproduces the table. The departure of r90 from proportionality to the gap is reported beside it.

# %%
# Check the CP2 footprint rule and pick the spray case.
spray_cp2 = pd.read_csv(CP2_ATTEMPT / "outputs/tables/debris_spray.csv")
footprint_cp2 = pd.read_csv(CP2_ATTEMPT / "outputs/tables/debris_footprint.csv")
fp_check = pf.footprint_check(spray_cp2, footprint_cp2)
fp_check["rows"].to_csv(TABLES / "spray_footprint_check.csv", index=False)
spray_row = pf.spray_case(spray_cp2, dp_over_t)
print(f"[perforation spray rule] rows={len(fp_check['rows'])} areal_worst_rel_error={fp_check['worst_rel_error']:.2e} tolerance={fp_check['tolerance']} reproduced={fp_check['reproduced']} r90_over_gap_spread={fp_check['r90_over_gap_spread_max']:.4f} case={spray_row['name']} case_dp_over_t={spray_row['dp_over_t']:.3f} angle_p90_deg={spray_row['angle_p90_deg']:.3f} speed_p50_ms={spray_row['speed_p50_ms']:.0f}", flush=True)
if not fp_check["reproduced"]:
    raise RuntimeError(f"the footprint rule does not reproduce the CP2 table: worst relative error {fp_check['worst_rel_error']:.3g}")
display(fp_check["rows"])

# %% [markdown]
# ### 3.4 CP3 Spot Reproduction
# Re-solve the CP3 reference spot with the CP3 functions and the inputs the CP3 run recorded, and compare its peak with the CP3 table before the same solve is applied at the scene's hole.

# %%
# Reproduce the CP3 reference spot.
print('[anomaly_scene_perforation_v1] Reproduce the CP3 reference spot', flush=True)
SPOT = fs.spot_knobs(SPOT_MODE)
spot_sidecar = json.loads((CP3_ATTEMPT / "outputs/figures/spot_profiles.sidecar.json").read_text(encoding="utf-8"))
ref = spot_sidecar["reference"]
r_domain = pf.spot_domain(spot_in, SPOT)
ref_film = next(f for f in spot_in["films"] if f["film"] == ref["film"])
t0 = time.perf_counter()
ref_spot = pf.spot_profile(spot_in, ref["hole_mm"] * 1e-3, ref["gap_in"] * pf.INCH_M, ref["alpha_si"], ref_film, ref["background_k"], SPOT, r_domain)
spot_repro = {"peak_rise_k": ref_spot["peak_rise_k"], "cp3_peak_rise_k": ref["peak_rise_k"], "rel_error": abs(ref_spot["peak_rise_k"] / ref["peak_rise_k"] - 1), "tolerance": SPOT_REPRO_RTOL, "cells": ref_spot["cells"], "rays": SPOT["rays"], "seconds": time.perf_counter() - t0}
print(f"[perforation spot repro] hole_mm={ref['hole_mm']:.4f} gap_in={ref['gap_in']} alpha={ref['alpha_si']} film={ref['film']} bg_k={ref['background_k']:.3f} domain_mm={r_domain * 1e3:.1f} peak_k={ref_spot['peak_rise_k']:.6f} cp3_k={ref['peak_rise_k']:.6f} rel_error={spot_repro['rel_error']:.2e} tolerance={SPOT_REPRO_RTOL} seconds={spot_repro['seconds']:.2f}", flush=True)
if spot_repro["rel_error"] > SPOT_REPRO_RTOL:
    raise RuntimeError(f"the CP3 reference spot does not reproduce: {ref_spot['peak_rise_k']} K against {ref['peak_rise_k']} K")

# %% [markdown]
# ## 4. Host Sites & Damage Layers
# Draw a seeded site on layer 1's sun face, carry it along the stack normal to layer 1's film and layer 2's sun face, measure the scene's own layer spacing there, and write the through-hole and deposit layers.

# %% [markdown]
# ### 4.1 Pinned Stage & CP3 Frame
# Open the pinned stage, gather its triangles for the line-of-sight test, and rebuild the CP3 stack frame and patch numbering, proven by the patch areas of the CP3 temperature table.

# %%
# Open the stage and rebuild the CP3 frame.
sampler.set_phase("host")
source_stage = Usd.Stage.Open(str(TARGET_STAGE))
METERS_PER_UNIT = float(UsdGeom.GetStageMetersPerUnit(source_stage))
UP_AXIS = str(UsdGeom.GetStageUpAxis(source_stage))
UP = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[UP_AXIS]]
cache, blocks, prims_per_triangle = UsdGeom.XformCache(), [], []
for prim in tqdm([p for p in source_stage.Traverse() if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible], desc="scene triangles"):
    block = world_triangles(prim, cache)
    blocks.append(block)
    prims_per_triangle.extend([str(prim.GetPath())] * len(block))
scene_triangles = np.concatenate(blocks)
prims_per_triangle = np.asarray(prims_per_triangle, dtype=object)
sunshield_meshes = {str(p.GetPath()) for p in selected_meshes(source_stage, {"semantic_classes": [SUNSHIELD_CLASS], "material_families": []})}


def single_mesh(root_path: str) -> str:
    """The one mesh beneath a layer root."""
    found = [str(q.GetPath()) for q in Usd.PrimRange(source_stage.GetPrimAtPath(root_path)) if q.IsA(UsdGeom.Mesh)]
    if len(found) != 1:
        raise RuntimeError(f"layer root {root_path} holds {len(found)} meshes, expected one: {found[:4]}")
    return found[0]


L1_FACE, L1_FILM, L2_FACE, L2_FILM = (single_mesh(p) for p in (L1_FACE_ROOT, L1_FILM_ROOT, L2_FACE_ROOT, L2_FILM_ROOT))
missing = [p for p in (L1_FACE, L1_FILM, L2_FACE, L2_FILM) if p not in sunshield_meshes]
print(f"[perforation hosts] layer1 face mesh={L1_FACE} film mesh={L1_FILM}; layer2 face mesh={L2_FACE} film mesh={L2_FILM}", flush=True)
if missing:
    raise RuntimeError(f"layer prims {missing} carry no {SUNSHIELD_CLASS} label in the pinned stage")
patch_m = json.loads((CP3_ATTEMPT / "outputs/figures/layer_maps.sidecar.json").read_text(encoding="utf-8"))["patch_m"]
cells = pf.CellTemperatures(str(TARGET_STAGE), MEMBRANES, pd.read_parquet(cp3_tables / "reference_temperatures.parquet"), patch_m)
STACK_NORMAL = np.asarray(cells.frame[3])
print(f"[perforation stage] meters_per_unit={METERS_PER_UNIT} up={UP_AXIS} triangles={len(scene_triangles)} meshes={len(blocks)} sunshield_meshes={len(sunshield_meshes)}", flush=True)
print(f"[perforation CP3 frame] patch_m={patch_m} patches={cells.check['patches']} table={cells.check['table_patches']} area_max_rel_error={cells.check['area_max_rel_error']:.2e} normal_away_from_sun={np.round(STACK_NORMAL, 5).tolist()}", flush=True)
if cells.check["patches"] != cells.check["table_patches"] or cells.check["area_max_rel_error"] > CELL_AREA_RTOL:
    raise RuntimeError(f"the CP3 patch numbering does not reproduce: {cells.check}")
if float(STACK_NORMAL @ (facing_point - cells.frame[0])) >= 0:
    raise RuntimeError(f"reference view {REFERENCE_VIEW} is not on the sun side of layer 1")

# %% [markdown]
# ### 4.2 Sites, Spacing, Spray & Spot
# Each attempt draws a layer-1 face site, crosses the stack along its normal, measures the film-to-film spacing to layer 2 (the CP3 convention), sizes the spray and the hot spot at that spacing, and grows the layer-1 film and layer-2 face patches; a site whose patches cannot hold their discs is replaced by the next draw.

# %%
# Draw the site and size the spray and spot at the scene's own spacing.
hole_extent = HOLE_MAP_RADII * HOLE_D / 2
hole_cell = pf.ring_aligned_cell(hole_extent, HOLE_D / 2, HOLE_RINGS)
alpha_ref = max(spot_in["si_alpha"])
film_ref = min(spot_in["films"], key=lambda f: float(fs.sheet_conductance(ref["background_k"], f["r_warm"], f["rrr"], spot_in["lorenz"], spot_in["sides"], spot_in["kapton_k"], spot_in["t_spot_m"])))
mesh_faces = {path: MeshFaces(source_stage.GetPrimAtPath(path)) for path in (L1_FILM, L2_FACE, L2_FILM)}
site, reasons = None, []
for attempt in tqdm(range(scene_lib.SITE_ATTEMPTS), desc='anomaly_scene_perforation_v1: Draw the site and size the spr', leave=False):
    faces, seed_face, frame, patch, evaluation, tries = scene_lib.choose_site(source_stage, [L1_FACE], 2 * hole_extent, facing_point, rng)
    point = np.asarray(frame[0])
    crossings = {path: pf.ray_hit(mesh_faces[path], point, STACK_NORMAL) for path in mesh_faces}
    if any(c is None for c in crossings.values()):
        reasons.append(f"attempt {attempt}: the stack normal misses {[p for p, c in crossings.items() if c is None]}")
        continue
    gap_m = abs(crossings[L2_FILM]["t"] - crossings[L1_FILM]["t"]) * METERS_PER_UNIT
    try:
        spray = pf.spray_footprint(spray_row, footprint_cp2, impactor["mass_kg"], gap_m)
    except RuntimeError as error:
        reasons.append(f"attempt {attempt}: {error}")
        continue
    bg_l2 = float(cells.lookup(2, crossings[L2_FACE]["point"][None])[0][0])
    if not np.isfinite(bg_l2):
        reasons.append(f"attempt {attempt}: no CP3 layer 2 patch holds the deposit point")
        continue
    spot = pf.spot_profile(spot_in, HOLE_D, gap_m, alpha_ref, film_ref, bg_l2, SPOT, r_domain)
    deposit_extent = max(DEPOSIT_MAP_RADII * spray["r90_m"], spot["r_tenth_m"])
    try:
        film_site = pf.site_at_point(mesh_faces[L1_FILM], point, STACK_NORMAL, 2 * hole_extent, scene_lib.MAX_PATCH_FACES)
        deposit_site = pf.site_at_point(mesh_faces[L2_FACE], point, STACK_NORMAL, 2 * deposit_extent, scene_lib.MAX_PATCH_FACES)
    except RuntimeError as error:
        reasons.append(f"attempt {attempt}: {error}")
        print(f"[perforation site] attempt={attempt} refused={error}", flush=True)
        continue
    site = {"faces": faces, "seed_face": seed_face, "frame": frame, "patch": patch, "evaluation": evaluation, "choose_tries": tries, "attempt": attempt}
    break
if site is None:
    raise RuntimeError(f"no site holds the hole and deposit discs in {scene_lib.SITE_ATTEMPTS} attempts: {reasons[-3:]}")
site_m = np.asarray(site["frame"][0]) * METERS_PER_UNIT
deposit_m = np.asarray(deposit_site["frame"][0]) * METERS_PER_UNIT
print(f"[perforation site] attempt={site['attempt']} prim={L1_FACE} face={site['seed_face']} centre_m={np.round(site_m, 5).tolist()} patch_faces={len(site['patch'])} inscribed_m={site['evaluation']['inscribed_radius'] * METERS_PER_UNIT:.4g}", flush=True)
print(f"[perforation spacing] crossings_m={ {p: round(c['t'] * METERS_PER_UNIT, 5) for p, c in crossings.items()} } layer1_to_layer2_film_gap_m={gap_m:.5f} ({gap_m / pf.INCH_M:.3f} in); CP3 scene centre median {pd.read_csv(cp3_tables / 'scene_gaps.csv').iloc[0]['centre_median_in']:.3f} in", flush=True)
print(f"[perforation spray] case={spray['case']} debris_kg={spray['debris_mass_kg']:.4g} speed_p50_ms={spray['speed_p50_ms']:.0f} cone_p50/p90_deg={spray['angle_p50_deg']:.2f}/{spray['angle_p90_deg']:.2f} r90_mm={spray['r90_m'] * 1e3:.3f} from table gaps {spray['table_gaps_m']} areal_kg_m2={spray['areal_kg_m2']:.4g} equivalent_thickness_nm={spray['areal_kg_m2'] / impactor['density_kgm3'] * 1e9:.2f}", flush=True)
print(f"[perforation spot] alpha={alpha_ref} film={film_ref['film']} bg_l2_k={bg_l2:.2f} peak_rise_k={spot['peak_rise_k']:.4f} r_half_mm={spot['r_half_m'] * 1e3:.3f} r_tenth_mm={spot['r_tenth_m'] * 1e3:.2f} layer2_frac={spot['trace'].get('lower')} deposit_extent_mm={deposit_extent * 1e3:.2f}", flush=True)

# %% [markdown]
# ### 4.3 Residue Material
# The deposit takes the impactor residue material the target configuration names for the JWST impactor, checked against the shared raw manifest; every other face keeps its host's bound material.

# %%
# Resolve the residue material.
print('[anomaly_scene_perforation_v1] Resolve the residue material', flush=True)
raw_rows = {row["relpath"]: row for row in csv.DictReader(RAW_MANIFEST.open(encoding="utf-8", newline=""))}
impactor_optics = config["families"]["micrometeoroid_crater"]["impactor_optics"]
residue_name, residue = next(iter(impactor_optics.items()))
residue_table = Path(residue["table"])
raw_row = raw_rows.get(str(residue_table.relative_to(RAW_MANIFEST.parent)))
if raw_row is None or raw_row["sha256"] != sha256_file(residue_table):
    raise RuntimeError(f"residue optical constants differ from {RAW_MANIFEST}: {residue_table}")
residue_spec = {"table": residue_table, "metallic": float(residue["metallic"]), "roughness": float(residue["roughness"]), "roughness_basis": residue["roughness_basis"], "formula_samples": residue.get("formula_samples")}
print(f"[perforation residue] material={residue_name} table={residue_table.name} url={raw_row['source_url']} retrieved={raw_row['retrieved_at_utc']} metallic={residue_spec['metallic']} roughness={residue_spec['roughness']}", flush=True)

# %% [markdown]
# ### 4.4 Damage Layers
# Write one leaf layer per host: the through-hole on layer 1's sun face and on its film, and the deposit on layer 2's sun face. Each is checked to carry opinions only under its own subtree and on its host's hole list.

# %%
# Write and isolate the three leaf layers.
sampler.set_phase("layers")
KEY = f"A{GID:04d}"
scene_name = f"{TARGET}_perforation_single"
SCENE_ROOT = SCENES / scene_name
LAYER_ROOT = SCENE_ROOT / "layers"
hole_field = pf.uniform_field(f"{spray['case']}_hole", hole_extent, hole_cell)
deposit_field = pf.uniform_field(f"{spray['case']}_deposit", deposit_extent, spray["r90_m"] / DEPOSIT_RINGS / dl.MESH_CELL_FRACTION, spray["r90_m"])
custom = {"content_label": "fault pack v2 test content, not pack content", "physics_attempt": CP2_ATTEMPT.name, "thermal_attempt": CP3_ATTEMPT.name, "severity_band": band["id"]}
leaves = {"hole_face": (L1_FACE, site, hole_field, {}, HOLE_D / 2, "damage_{key}_hole_face.usda", "HoleFace"),
          "hole_film": (L1_FILM, film_site, hole_field, {}, HOLE_D / 2, "damage_{key}_hole_film.usda", "HoleFilm"),
          "deposit": (L2_FACE, deposit_site, deposit_field, {"impactor_residue": residue_spec}, 0.0, "damage_{key}_deposit.usdc", "Deposit")}
written, isolation_rows = {}, []
for name, (host_path, where, field, specs, cut, filename, suffix) in tqdm(leaves.items(), desc="damage layers"):
    t0 = time.perf_counter()
    path = LAYER_ROOT / filename.format(key=KEY)
    record = dl.write_damage_layer(path, TARGET_STAGE, field, where["faces"], where["frame"], where["patch"], where["evaluation"], KEY, family["family_class"], specs, cmf, illuminant,
                                   custom_data={**custom, "leaf": name}, cut_radius_m=cut, subtree_name=f"Damage_{KEY}_{suffix}")
    record["isolation"] = dl.layer_isolation(path, record["subtree_root"], record["host_prim"])
    written[name] = record
    isolation_rows.append({"leaf": name, "check": "layer opinions", "status": record["isolation"]["status"], "specs_inside": record["isolation"]["specs_inside"], "specs_outside": len(record["isolation"]["specs_outside"]), "violations": len(record["isolation"]["violations"])})
    print(f"[perforation layer] leaf={name} file={path.name} host={host_path} subtree={record['subtree_root']} vertices={record['vertices']} faces={record['faces']} cut_faces={record['cut_faces']} spacing_um={record['vertex_spacing_m'] * 1e6:.2f} classes={ {k: v for k, v in record['faces_per_class'].items() if v} } isolation={record['isolation']['status']} elapsed_s={time.perf_counter() - t0:.1f}", flush=True)
    if record["isolation"]["status"] != "PASS":
        raise RuntimeError(f"leaf {name} carries opinions outside its subtree: {record['isolation']['violations'][:3]}")
display(pd.DataFrame(isolation_rows))

# %% [markdown]
# ### 4.5 Through-Hole Read-Back
# Read each hole leaf back through composition and measure the innermost referenced vertex radius against the CP2 hole radius, so the hole is shown to survive authoring.

# %%
# Read the hole back through composition.
readback_rows = []
for name in tqdm(("hole_face", "hole_film"), desc='anomaly_scene_perforation_v1: Read the hole back through com', leave=False):
    rec, where = written[name], leaves[name][1]
    root = Sdf.Layer.CreateAnonymous("readback")
    root.subLayerPaths = [str(LAYER_ROOT / rec["layer"]), str(TARGET_STAGE)]
    readback = Usd.Stage.Open(root)
    mesh = UsdGeom.Mesh(readback.GetPrimAtPath(rec["patch_prim"]))
    local = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    used = np.unique(np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64))
    world = (np.c_[local, np.ones(len(local))] @ np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()), dtype=np.float64))[:, :3]
    centre, tangent, bitangent, _ = (np.asarray(v) for v in where["frame"])
    radius = np.hypot((world[used] - centre) @ tangent, (world[used] - centre) @ bitangent) * METERS_PER_UNIT
    readback_rows.append({"leaf": name, "inner_radius_m": float(radius.min()), "hole_radius_m": HOLE_D / 2, "rel_error": abs(float(radius.min()) / (HOLE_D / 2) - 1), "faces": rec["faces"], "cut_faces": rec["cut_faces"]})
    print(f"[perforation readback] leaf={name} inner_radius_um={radius.min() * 1e6:.3f} hole_radius_um={HOLE_D / 2 * 1e6:.3f} rel_error={readback_rows[-1]['rel_error']:.2e}", flush=True)
readback_table = pd.DataFrame(readback_rows)
readback_table.to_csv(TABLES / "hole_readback.csv", index=False)
display(readback_table)

# %% [markdown]
# ## 5. Scene Composition

# %% [markdown]
# ### 5.1 Cameras & Lighting
# The camera line runs from the site toward a published sun-side view of the family preset. The composer's line-of-sight test skips the host's own triangles, and a curved film can hide the site from a grazing line, so each candidate line is also tested against the host itself. Candidates are taken in order of elevation above layer 1 and the first clear at every range is used; the diagnostic view, sized on the hole, sits on the close-up line at its range.

# %%
# Choose the camera line, build the presets and record the lighting presets.
sampler.set_phase("compose")
near_m = float(reference_sidecar["camera_params"]["cameraNearFar"][0]) * METERS_PER_UNIT
site_point = np.asarray(site["frame"][0])


def self_clear(position) -> tuple[bool, float | None]:
    """Whether the host film itself leaves the site visible from a camera position, with the first host crossing's distance in metres."""
    origin = np.asarray(position, dtype=np.float64)
    distance = float(np.linalg.norm(site_point - origin))
    hit = pf.ray_hit(site["faces"], origin, (site_point - origin) / distance, forward_only=True)
    return hit is None or hit["t"] >= distance - OCCLUSION_TOLERANCE_M / METERS_PER_UNIT, None if hit is None else hit["t"] * METERS_PER_UNIT


selection_rows, views = [], None
candidates = sorted((v for v in reference_views.values() if float(STACK_NORMAL @ (np.asarray(v["position"]) - site_point)) < 0),
                    key=lambda v: float(-STACK_NORMAL @ (np.asarray(v["position"]) - site_point) / np.linalg.norm(np.asarray(v["position"]) - site_point)), reverse=True)
for candidate in tqdm(candidates, desc='anomaly_scene_perforation_v1: Choose the camera line, build ', leave=False):
    toward = np.asarray(candidate["position"], dtype=np.float64) * METERS_PER_UNIT
    trial = scene_lib.camera_presets(site_m, toward, ranges, model, LIGHTING_PRESET, METERS_PER_UNIT, config["require_semantic_classes"])
    trial.append(scene_lib.diagnostic_preset(site_m, toward, ranges[DIAGNOSTIC_ROLE]["range_m"], 1.0, DIAGNOSTIC_TARGET_PX, HOLE_D, model, LIGHTING_PRESET, METERS_PER_UNIT))
    sight_trial = scene_lib.line_of_sight(scene_triangles, prims_per_triangle, site_m, L1_FACE, trial, METERS_PER_UNIT, OCCLUSION_TOLERANCE_M)
    own = {v["name"]: self_clear(v["position"]) for v in trial}
    elevation = math.degrees(math.asin(float(-STACK_NORMAL @ (toward / METERS_PER_UNIT - site_point) / np.linalg.norm(toward / METERS_PER_UNIT - site_point))))
    clear = all(row["clear"] for row in sight_trial.values()) and all(ok for ok, _ in own.values())
    selection_rows.append({"candidate": candidate["name"], "elevation_deg": elevation, "clear": clear, "blocked_by_other": [n for n, r in sight_trial.items() if not r["clear"]],
                           "blocked_by_host": [n for n, (ok, _) in own.items() if not ok], "host_first_crossing_m": {n: t for n, (_, t) in own.items()}})
    print(f"[perforation view rule] candidate={candidate['name']} elevation_deg={elevation:.2f} clear={clear} blocked_other={selection_rows[-1]['blocked_by_other']} blocked_host={selection_rows[-1]['blocked_by_host']}", flush=True)
    if clear:
        views, sight, camera_line = trial, sight_trial, candidate
        break
pd.DataFrame(selection_rows).to_csv(TABLES / "view_selection.csv", index=False)
if views is None:
    raise RuntimeError(f"no published sun-side view of {LIGHTING_PRESET} sees the site at every range: {selection_rows}")
print(f"[perforation diagnostic] role={DIAGNOSTIC_ROLE} range_m={ranges[DIAGNOSTIC_ROLE]['range_m']} capture_near_m={near_m} target_px={DIAGNOSTIC_TARGET_PX} size_m={HOLE_D:.4g} camera_line={camera_line['name']}", flush=True)
lighting = scene_lib.lighting_presets(source_stage, registry, LIGHTING_PRESET)
render_presets = {"family": [LIGHTING_PRESET], "confounders": [row["preset"] for row in lighting if row["role"] in ("family_capture", "confounder")], "all": [row["preset"] for row in lighting]}[RENDER_PRESETS]
for view in views:
    print(f"[perforation camera] view={view['name']} range_m={view['range_m']:.4g} quantity={view['range_quantity']} focal_mm={view['focal_length_mm']:.4g} hole_px={scene_lib.projected_size_px(HOLE_D, view['range_m'], {**model, 'fx_px': view['focal_length_mm'] / 1e3 / model['pixel_pitch_m']}):.3g} clear={sight[view['name']]['clear']}", flush=True)
for row in lighting:
    print(f"[perforation lighting] preset={row['preset']} role={row['role']} confounder={row.get('confounder_id')} rendered={row['preset'] in render_presets}", flush=True)
blocked = [name for name, row in sight.items() if not row["clear"]]
if blocked:
    raise RuntimeError(f"camera presets {blocked} see the site through other geometry: {[sight[name] for name in blocked]}")
display(pd.DataFrame([{k: v for k, v in view.items() if k != "auxiliary_variants"} for view in views]))

# %% [markdown]
# ### 5.2 Root Layers & Composed Isolation
# The healthy root holds the cameras over the pinned stage; the damaged root adds the three leaves. Only the three subtrees may be new and only the three hosts' hole lists may change.

# %%
# Compose the roots and diff them.
SCENE_ROOT.mkdir(parents=True, exist_ok=True)
camera_layer = scene_lib.write_camera_layer(SCENE_ROOT / "cameras.usda", views, tuple(float(v) for v in reference_sidecar["camera_params"]["cameraNearFar"]), METERS_PER_UNIT, UP_AXIS)
root_data = {"scene": scene_name, "target": TARGET, "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "scene_manifest_sha256": scene_pin["manifest_sha256"], "content_label": custom["content_label"]}
healthy_root = scene_lib.compose_root(SCENE_ROOT / "healthy_scene.usda", ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "healthy"})
damaged_root = scene_lib.compose_root(SCENE_ROOT / "anomaly_scene.usda", [f"./layers/{rec['layer']}" for rec in written.values()] + ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS,
                                      {**root_data, "state": "damaged", "anomalies": ",".join(rec["layer"] for rec in written.values())})
t0 = time.perf_counter()
composed = dl.composed_diff(healthy_root, damaged_root, [rec["subtree_root"] for rec in written.values()], {rec["host_prim"]: rec["host_hole_faces"] for rec in written.values()})
isolation_rows.append({"leaf": "all", "check": "composed diff", "status": composed["status"], "specs_inside": composed["added_prims"], "specs_outside": len(composed["added_outside_subtrees"]), "violations": len(composed["changed_outside_declared"]) + len(composed["missing_prims"])})
pd.DataFrame(isolation_rows).to_csv(TABLES / "isolation.csv", index=False)
scene_lib.write_json_atomic(SCENE_ROOT / "isolation.json", {"leaves": {k: v["isolation"] for k, v in written.items()}, "composed": composed})
print(f"[perforation diff] status={composed['status']} healthy_prims={composed['healthy_prims']} damaged_prims={composed['damaged_prims']} added={composed['added_prims']} attributes={composed['attributes_compared']} label_prims={composed['label_prims_compared']} changed={composed['changed_outside_declared'][:3]} elapsed_s={time.perf_counter() - t0:.1f}", flush=True)
display(pd.DataFrame(isolation_rows))
if composed["status"] != "PASS":
    raise RuntimeError(f"the damaged composition changes the scene outside its declared subtrees and holes: {composed['changed_outside_declared'][:5]}")

# %% [markdown]
# ### 5.3 Truth Record
# One truth record carries the hole as its primary footprint and the deposit as its second, each with its prim, frame and size, plus the severity fields registry v3 names, the CP2 and CP3 provenance and the sunshield extent deviation of the pinned stage (D-apmc5-348).

# %%
# Build and validate the truth record.
print('[anomaly_scene_perforation_v1] Build and validate the truth record', flush=True)
reference_dimensions = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/reference_dimensions.yaml").read_text(encoding="utf-8"))


def find_key(node, key: str):
    """The first value under a key anywhere in a nested configuration."""
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in tqdm(node.values(), desc='anomaly_scene_perforation_v1: Build and validate the truth r', leave=False):
            found = find_key(value, key)
            if found is not None:
                return found
    return None


published = find_key(reference_dimensions, "sunshield_length_m")
membrane_rows = []
for prim in selected_meshes(source_stage, {"semantic_classes": [SUNSHIELD_CLASS], "material_families": []}):
    local = cp.asarray(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64))
    matrix = cp.asarray(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=np.float64))
    pts = (cp.concatenate([local, cp.ones((local.shape[0], 1))], axis=1) @ matrix)[:, :3] * METERS_PER_UNIT
    centred = pts - pts.mean(axis=0)
    _, _, axes_pca = cp.linalg.svd(centred, full_matrices=False)
    along = centred @ axes_pca.T
    membrane_rows.append({"prim": str(prim.GetPath()), "extent_a_m": float(along[:, 0].max() - along[:, 0].min()), "extent_b_m": float(along[:, 1].max() - along[:, 1].min())})
model_extent = max(row["extent_a_m"] for row in membrane_rows)
scene_deviation = {"decision": "D-apmc5-348", "quantity": "sunshield in-plane extent (largest principal-axis extent over the membrane layers)", "model_m": model_extent, "published_m": float(published["value"]),
                   "published_source_url": published.get("source_url"), "deviation_m": model_extent - float(published["value"]), "deviation_fraction": (model_extent - float(published["value"])) / float(published["value"]), "per_layer": membrane_rows}


def frame_fields(frame) -> dict:
    """Centroid and tangent frame of one footprint in metres and unit vectors."""
    centre, tangent, bitangent, normal = (np.asarray(v, dtype=np.float64) for v in frame)
    return {"centroid_world_m": (centre * METERS_PER_UNIT).tolist(), "surface_normal_world": normal.tolist(), "surface_tangent_world": tangent.tolist(), "surface_bitangent_world": bitangent.tolist()}


footprints = {"hole": {"prim": L1_FACE, "anomaly_prim": written["hole_face"]["patch_prim"], "characteristic_size_m": HOLE_D, "footprint_shape": "disc", "through_hole": True, **frame_fields(site["frame"]),
                       "meaning": "through-hole of the CP2 diameter in layer 1 (both its sun face and its film)"},
              "deposit": {"prim": L2_FACE, "anomaly_prim": written["deposit"]["patch_prim"], "characteristic_size_m": 2 * spray["r90_m"], "footprint_shape": "disc", "through_hole": False, **frame_fields(deposit_site["frame"]),
                          "meaning": f"debris deposit on layer 2's sun face inside the r{spray['mass_percentile']:.0f} footprint"}}
host_record = {"status": "resolved", "registry_family": FAMILY_ID, "family_class": family["family_class"], "semantic_class": SUNSHIELD_CLASS, "meshes": 3, "prims": [L1_FACE, L1_FILM, L2_FACE],
               "site_selector": {"layer_order": str(THERMAL_CONFIG.relative_to(PACKAGE_ROOT)), "basis": "CP3 layer order with the Si-coated copies as the films' sun faces (D-apmc5-337)"}}
truth = {"schema": "anomaly_scene_truth_v1", "status": "authored", "target": TARGET, "global_anomaly_id": GID, "anomaly_key": KEY, "family_class": family["family_class"], "registry_family": FAMILY_ID, "family": FAMILY_ID,
         "content_label": custom["content_label"], "seed": SEED, "rng_seed": SEED + GID, "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")}, "host": host_record,
         **{k: v for k, v in footprints["hole"].items() if k != "meaning"}, "semantic_class": SUNSHIELD_CLASS,
         "characteristic_size_meaning": footprints["hole"]["meaning"], "footprints": footprints,
         "severity_band": band["id"], "impact_energy_j": impactor["energy_j"], "severity_achieved": bool(band["energy_k_interval_j"][0] <= impactor["energy_j"] <= band["energy_k_interval_j"][1]), "impactor": impactor,
         "physical": {"damage_diameter_m": HOLE_D, "relief_diameter_m": HOLE_D, "relief_meaning": "a flat film carries no relief; the hole edge is the only geometry change on layer 1", "depth_m": spot_in["t_perf_m"],
                      "depth_meaning": "through the layer 1 film", "hole": hole, "spray": spray, "layer_gap_m": gap_m, "deposit_equivalent_thickness_m_at_impactor_density": spray["areal_kg_m2"] / impactor["density_kgm3"]},
         "physics": {"run_of_record": "sph_perforation_v1", "attempt_id": CP2_ATTEMPT.name, "case": hole["nearest_case"], "spray_case": spray["case"], "rule": hole["rule"], "reproduction_check": {"spray_footprint": {k: v for k, v in fp_check.items() if k != "rows"}, "hole_readback": readback_rows},
                     "run_of_record_attempts": hole_rows, "decision": "D-apmc5-367"},
         "thermal": {"decision": "D-apmc5-368", "attempt_id": CP3_ATTEMPT.name, "spot": {k: v for k, v in spot.items() if k not in ("rc_m", "rise_k")}, "reference_reproduction": spot_repro, "profile": "outputs/lwir/spot_profile.csv"},
         "damage_layer": {"layer": written["hole_face"]["layer"], "layer_sha256": written["hole_face"]["layer_sha256"], "subtree_root": written["hole_face"]["subtree_root"], "isolation": written["hole_face"]["isolation"]["status"],
                          "composed_isolation": composed["status"], "leaves": {k: {kk: v[kk] for kk in ("layer", "layer_sha256", "subtree_root", "patch_prim", "host_prim", "host_hole_faces", "vertices", "faces", "cut_faces", "cut_radius_m", "faces_per_class")} | {"isolation": v["isolation"]["status"]} for k, v in written.items()}},
         "materials": {k: v["materials"] for k, v in written.items()}, "material_tables": {"impactor_residue": {"table": residue_table.name, "sha256": raw_row["sha256"], "source_url": raw_row["source_url"]}},
         "site": {"seed_face": site["seed_face"], "patch_faces": len(site["patch"]), "site_attempt": site["attempt"], "inscribed_radius_m": site["evaluation"]["inscribed_radius"] * METERS_PER_UNIT, "facing_reference_view": REFERENCE_VIEW,
                  "camera_line_view": camera_line["name"], "camera_line_rule": "first published sun-side view of the preset, by elevation above layer 1, clear of other geometry and of the host film at every range", "view_selection": selection_rows},
         "resolvable_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if HOLE_D >= float(r["resolvable_m"])], "below_resolution_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if HOLE_D < float(r["resolvable_m"])],
         "scene_deviation": scene_deviation, "observability_rule": {"decision": "D-apmc5-346", "rule": "each capture's observable flag is the contrast measured in that capture, per footprint and channel"},
         "truth_access": registry["truth_access"]["register_field"], "authored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
jsonschema.validate(truth, truth_schema)
pd.DataFrame({"r_m": spot["rc_m"], "rise_k": spot["rise_k"]}).to_csv(LWIR_ROOT / "spot_profile.csv", index=False)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document([truth], [], registry["truth_access"]["rule"]))
print(f"[perforation truth] key={KEY} hole_um={HOLE_D * 1e6:.1f} deposit_d_mm={2 * spray['r90_m'] * 1e3:.3f} severity={band['id']} achieved={truth['severity_achieved']} resolvable_at={truth['resolvable_at_ranges_m']} sunshield_extent_m={model_extent:.3f} published_m={published['value']} deviation={scene_deviation['deviation_fraction']:+.4f} schema=PASS", flush=True)

# %% [markdown]
# ## 6. Validation Renders
# Render the healthy and damaged roots with RTX path tracing from the same views, exposure, resolution and sample count, with the family preset's published Kit contract.

# %% [markdown]
# ### 6.1 Capture Views & Launches
# One launch per state carries every preset, switching the lighting variant per view; the damaged launch runs beside the device probe. A launch whose report passed on identical inputs is reused with a cache line.

# %%
# Build the matched views and run the captures.
sampler.set_phase("render")
CAPTURE_KEYS = ("position", "look_at", "up", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "tag", "require_semantic_classes")
# exposure is calibrated on the view the published preset itself probed, where the subject fills enough of the frame to respond
probe_view = reference_views[reference_sidecar["exposure"]["probe"]["view"]]
calibration = {"position": probe_view["position"], "look_at": probe_view["look_at"], "focal_length_mm": probe_view["focal_length_mm"], "horizontal_aperture_mm": probe_view["horizontal_aperture_mm"], "tag": f"published {probe_view['name']}"}
print(f"[perforation calibration] preset={LIGHTING_PRESET} probe_view={probe_view['name']} published_probe_medians={reference_sidecar['exposure']['probe']['median_a']:.4f},{reference_sidecar['exposure']['probe']['median_b']:.4f}", flush=True)
capture_views = {}
for state in ("healthy", "damaged"):
    rows = [{**{k: v for k, v in calibration.items() if k in CAPTURE_KEYS}, "name": f"{state}__calibration", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": LIGHTING_PRESET}]}]
    for render_preset in render_presets:
        for view in views:
            rows.append({**{k: v for k, v in view.items() if k in CAPTURE_KEYS}, "name": f"{state}__{render_preset}__{view['name']}", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": render_preset}]})
    capture_views[state] = rows
scene_lib.write_json_atomic(SCENE_ROOT / "views.json", views)
scene_lib.write_json_atomic(SCENE_ROOT / "lighting_presets.json", {"owner": "/World/Environment", "variant_set": "lighting", "presets": lighting, "rendered": render_presets})
job_id, visible = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not job_id or not visible:
    raise RuntimeError("labelled renders require an active Slurm GPU allocation")
RENDER_ROOT = OUTPUT_ROOT / "renders"
RENDER_ROOT.mkdir(parents=True, exist_ok=True)
capture_reports, probe_paths = {}, {}
for state, rows in tqdm(list(capture_views.items()), desc="capture launches"):
    views_path = RENDER_ROOT / f"views_{state}.json"
    scene_lib.write_json_atomic(views_path, rows)
    stage_path = healthy_root if state == "healthy" else damaged_root
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(stage_path), "--out-dir", str(RENDER_ROOT), "--views", str(views_path), "--width", str(model["width"]), "--height", str(model["height"]),
               "--total-spp", str(spp), "--report", str(RENDER_ROOT / f"capture_report_{state}.json"), "--contract", str(contract), "--exposure-mode", "fixed", "--exposure-calibration-view", f"{state}__calibration",
               "--png", "container", "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
               "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma",
               "--annotators", "rgb,HdrColor,distance_to_camera,normals,semantic_segmentation,instance_segmentation,instance_id_segmentation", "--semantic-types", "class",
               "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")]
    digest_inputs = (stage_path, camera_layer, *([LAYER_ROOT / rec["layer"] for rec in written.values()] if state == "damaged" else []))
    stage_digest = hashlib.sha256("".join(sha256_file(p) for p in digest_inputs).encode() + views_path.read_bytes()).hexdigest()
    stamp, previous = RENDER_ROOT / f"capture_{state}.inputs_sha256", RENDER_ROOT / f"capture_report_{state}.json"
    if stamp.is_file() and stamp.read_text().strip() == stage_digest and previous.is_file() and json.loads(previous.read_text(encoding="utf-8")).get("status") == "MEASURED":
        capture_reports[state] = json.loads(previous.read_text(encoding="utf-8"))
        print(f"[perforation capture cache hit] state={state} inputs_sha256={stage_digest[:12]} report={previous} age_s={file_age_s(previous):.0f} saved_s={capture_reports[state].get('elapsed_s')}", flush=True)
        continue
    print(f"[perforation capture cache miss] state={state} inputs_sha256={stage_digest[:12]} previous_report={previous.is_file()}", flush=True)
    probe = None
    if state == "damaged":
        probe_paths[state] = PROBE / f"gpu_probe_{state}.json"
        probe = subprocess.Popen(["jwst-gpu-preflight", "probe", "--seconds", str(PROBE_S), "--uuid", GPU_UUID, "--out", str(probe_paths[state])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f"[perforation probe start] pid={probe.pid} seconds={PROBE_S} uuid={GPU_UUID} out={probe_paths[state]}", flush=True)
    t0 = time.perf_counter()
    print(f"[perforation capture start] state={state} stage={stage_path.name} views={len(rows)} image={container.DEFAULT_IMAGE} log={RENDER_ROOT / f'capture_{state}.log'}", flush=True)
    step = container.run_step(command, log_path=RENDER_ROOT / f"capture_{state}.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                              env={"DT_KIT_CONTRACT": str(contract), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=False)
    if probe is not None:
        output, _ = probe.communicate()
        print(f"[perforation probe done] returncode={probe.returncode} out={probe_paths[state]} tail={output.strip().splitlines()[-3:] if output else []}", flush=True)
    capture_reports[state] = json.loads(previous.read_text(encoding="utf-8")) if previous.is_file() else {"status": "NO_REPORT"}
    log_text = (RENDER_ROOT / f"capture_{state}.log").read_text(encoding="utf-8", errors="replace")
    # capture_suite writes its report before Kit closes and kills a close that outlives its limit; the report is then the verdict
    close_after_report = log_text.rfind("[KIT close] start") > log_text.rfind("[CAPTURE report]") >= 0
    capture_reports[state].update(step_returncode=step.returncode, kit_close_after_report=close_after_report)
    print(f"[perforation capture exit] state={state} returncode={step.returncode} report_status={capture_reports[state].get('status')} kit_close_after_report={close_after_report}", flush=True)
    if capture_reports[state].get("status") != "MEASURED" or (step.returncode != 0 and not close_after_report):
        raise RuntimeError(f"capture did not pass: state={state} returncode={step.returncode} status={capture_reports[state].get('status')} failure={capture_reports[state].get('failure')}")
    stamp.write_text(stage_digest + "\n", encoding="utf-8")
    print(f"[perforation capture done] state={state} views={capture_reports[state].get('views')} peak_device_mib={capture_reports[state].get('memory_peak', {}).get('peak_device_used_mib')} elapsed_s={time.perf_counter() - t0:.1f}", flush=True)

# %% [markdown]
# ### 6.2 Capture Cost
# Tabulate the render time of every view and the peak memory of every launch, with the device probe's summary.

# %%
# Tabulate GPU time and memory per view and launch.
cost_rows = []
for state, rows in tqdm(capture_views.items(), desc='anomaly_scene_perforation_v1: Tabulate GPU time and memory p', leave=False):
    report_row = capture_reports[state]
    for row in rows:
        sidecar = json.loads((RENDER_ROOT / f"{row['name']}.sidecar.json").read_text(encoding="utf-8"))
        cost_rows.append({"preset": row["auxiliary_variants"][0]["selection"], "state": state, "view": row["name"], "render_s": sidecar["timing"]["render_s"], "spp": sidecar.get("total_spp"),
                          "launch_elapsed_s": report_row.get("elapsed_s"), "launch_peak_device_mib": report_row.get("memory_peak", {}).get("peak_device_used_mib"), "launch_peak_process_mib": report_row.get("memory_peak", {}).get("peak_process_mib")})
cost = pd.DataFrame(cost_rows)
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
probes = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in probe_paths.items() if path.is_file()}
render_probe = {"job": job_id, "gpu_uuid": GPU_UUID, "counters_scope": "card-wide counters on a shared card; per-view render time and the capture's process memory are this job's cost", "budget": budget,
                "views_per_launch": len(capture_views["healthy"]), "render_s_median": float(cost.render_s.median()), "render_s_max": float(cost.render_s.max()),
                "launch_elapsed_s": {k: float(v) for k, v in cost.groupby("state").launch_elapsed_s.first().items()}, "launch_peak_process_mib": {k: float(v) for k, v in cost.groupby("state").launch_peak_process_mib.first().items()},
                "budget_mib": float(subprocess.run(["jwst-gpu-budget", "--mib"], capture_output=True, text=True).stdout.strip() or "nan"), "device_probe": probes}
scene_lib.write_json_atomic(PROBE / "render_probe.json", render_probe)
print(f"[perforation cost] render_s median={render_probe['render_s_median']:.1f} max={render_probe['render_s_max']:.1f} launches_s={render_probe['launch_elapsed_s']} kit_process_peak_mib={render_probe['launch_peak_process_mib']} budget_mib={render_probe['budget_mib']}", flush=True)
display(cost)

# %% [markdown]
# ## 7. RGB & Range Observability
# Measure each matched pair on both footprints: the hole on layer 1's sun face, counting pixels that see through it, and the deposit on layer 2's sun face. Below resolution outranks every other state; observable means contrast above the same-prim surround of that capture (D-apmc5-346).

# %% [markdown]
# ### 7.1 Matched Pair Measurement

# %%
# Measure the render observability of both footprints.
sampler.set_phase("observability")
CHANGE_MIN = float(os.environ.get("G1_12S_RGB_CHANGE_MIN", str(1 / 255)))


def contrast_observable(measured: dict) -> bool:
    """D-apmc5-346: a footprint is observable when its pixels stand out from the same-prim surround of that capture."""
    return bool(measured["contrast_threshold"] is not None and measured["damage_pixels"] and measured["contrast_pixels"] >= measured["resolvable_threshold_px"] and measured["contrast_fraction"] >= measured["contrast_fraction_required"])


def footprint_truth(name: str) -> dict:
    """The truth record seen through one footprint, for the matched-pair measurement."""
    return {**truth, **{k: v for k, v in footprints[name].items() if k != "meaning"}}


obs_rows = []
(SCENE_ROOT / "masks").mkdir(parents=True, exist_ok=True)
truth["observability"] = {}
for render_preset in tqdm(render_presets, desc="presets"):
    for view in views:
        tag = f"{render_preset}__{view['name']}"
        pair = {"healthy_view": f"healthy__{tag}", "damaged_view": f"damaged__{tag}"}
        entry = {"range_m": view["range_m"], "range_quantity": view["range_quantity"], "preset": render_preset, "footprints": {}, "channels": {"render_rgb": {}}}
        for name in footprints:
            measured = measure_pair(RENDER_ROOT, {**pair, "id": f"{KEY}__{name}__{tag}"}, footprint_truth(name))
            shutil.copy2(RENDER_ROOT / measured["mask"], SCENE_ROOT / "masks" / measured["mask"])
            entry["footprints"][name] = {**measured, "mask": f"masks/{measured['mask']}"}
            entry["channels"]["render_rgb"][f"{name}_observable"] = contrast_observable(measured)
            obs_rows.append({"channel": "render_rgb", "footprint": name, "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": measured["status"], "observable": contrast_observable(measured),
                             "footprint_px": measured["projected_footprint_px"], "damage_pixels": measured["damage_pixels"], "contrast_pixels": measured["contrast_pixels"], "contrast_threshold": measured["contrast_threshold"],
                             "rgb_mae_damage": measured["rgb_mae_damage"], "pixel_footprint_m": measured["pixel_footprint_m"]})
            print(f"[perforation observability] preset={render_preset} view={view['name']} footprint={name} range_m={view['range_m']:.4g} status={measured['status']} footprint_px={measured['projected_footprint_px']:.3g} damage_px={measured['damage_pixels']} contrast_px={measured['contrast_pixels']} observable={obs_rows[-1]['observable']}", flush=True)
        hole_m = entry["footprints"]["hole"]
        entry["site_change"] = scene_lib.site_change(RENDER_ROOT, pair["healthy_view"], pair["damaged_view"], hole_m["projected_center_px"], hole_m["projected_footprint_px"] / 2 + RESOLVABLE_PX, CHANGE_MIN)
        truth["observability"][f"{render_preset}/{view['name']}"] = entry
observability = pd.DataFrame(obs_rows)
observability.to_csv(TABLES / "observability.csv", index=False)
display(observability)

# %% [markdown]
# ### 7.2 Inspector Camera & Range Channels
# Pass every matched capture through the inspector camera model at the sheet exposure and the exposure-change stops, each frame with its own seeded draw, and measure both footprints again; the range channel reads the boresight return of both captures and tests the change against the sheet's error.

# %%
# Measure through the camera model and the range channel.
sampler.set_phase("sensor")
cam_model, rng_model = sensor_model.camera_model(spec), sensor_model.range_model(spec)
target_config = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/target.yaml").read_text(encoding="utf-8"))
specular_classes = {c.strip() for c in str(find_key(target_config, "GLARE_NUMERATOR_CLASSES")["value"]).split(",")}
host_specular = SUNSHIELD_CLASS in specular_classes
SENSOR_ROOT = RENDER_ROOT / "sensor"
sensor_rows = []
for render_preset, view, stops in tqdm([(p, v, s) for p in render_presets for v in views for s in EXPOSURE_STOPS], desc="camera model"):
    tag = f"{render_preset}__{view['name']}"
    dst = SENSOR_ROOT / f"ev{stops:+g}"
    draws = {state: sensor_model.sensor_view(RENDER_ROOT, dst, f"{state}__{tag}", cam_model, 2.0 ** stops, sensor_model.draw_seed(SEED, GID, render_preset, view["name"], state, f"ev{stops:+g}")) for state in ("healthy", "damaged")}
    channel = f"camera_ev{stops:+g}"
    record = {"exposure_s": cam_model["exposure_s"] * 2.0 ** stops, "draws": draws}
    for name in footprints:
        measured = measure_pair(dst, {"id": f"{KEY}__{name}__{tag}__ev{stops:+g}", "healthy_view": f"healthy__{tag}", "damaged_view": f"damaged__{tag}"}, footprint_truth(name))
        record[f"{name}_observable"] = contrast_observable(measured)
        record[name] = {k: measured[k] for k in ("status", "damage_pixels", "contrast_pixels", "contrast_threshold", "rgb_mae_damage")}
        sensor_rows.append({"channel": channel, "footprint": name, "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": measured["status"], "observable": record[f"{name}_observable"],
                            "contrast_pixels": measured["contrast_pixels"], "mean_signal_e": draws["damaged"]["mean_signal_e"], "saturated_fraction": draws["damaged"]["saturated_fraction"]})
    truth["observability"][f"{render_preset}/{view['name']}"]["channels"][channel] = record
    print(f"[perforation camera model] preset={render_preset} view={view['name']} ev={stops:+g} hole={record['hole']['status']}/{record['hole_observable']} deposit={record['deposit']['status']}/{record['deposit_observable']} mean_e={draws['damaged']['mean_signal_e']:.0f} sat={draws['damaged']['saturated_fraction']:.4f}", flush=True)
for render_preset, view in tqdm([(p, v) for p in render_presets for v in views], desc="range channel"):
    tag = f"{render_preset}__{view['name']}"
    ranged = sensor_model.range_pair(RENDER_ROOT, f"healthy__{tag}", f"damaged__{tag}", rng_model, host_specular, RANGE_SAMPLES, sensor_model.draw_seed(SEED, GID, render_preset, view["name"], "range"), RANGE_DETECT_SIGMA)
    truth["observability"][f"{render_preset}/{view['name']}"]["channels"]["range"] = ranged
    sensor_rows.append({"channel": "range", "footprint": "boresight", "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": "measured" if ranged["valid_pairs"] else "dropout", "observable": ranged["observable"],
                        "true_delta_m": ranged["true_delta_m"], "sigma_m": ranged["sigma_m"], "snr_single_sample": ranged["snr_single_sample"]})
    print(f"[perforation range] preset={render_preset} view={view['name']} boresight_m={ranged['healthy_range_m']:.4f} true_delta_m={ranged['true_delta_m']:.3g} sigma_m={ranged['sigma_m']:.3g} snr={ranged['snr_single_sample']:.3g} valid={ranged['valid_pairs']}/{ranged['samples']} observable={ranged['observable']}", flush=True)
channel_table = pd.concat([observability, pd.DataFrame(sensor_rows)], ignore_index=True)
channel_table.to_csv(TABLES / "observability_channels.csv", index=False)
display(channel_table.pivot_table(index=["preset", "view", "footprint"], columns="channel", values="observable", aggfunc="first"))

# %% [markdown]
# ### 7.3 Healthy, Damaged & Mask
# Show the family preset's captures cropped around the hole, their difference, and the hole mask (red) over the deposit mask (green). The figure's sidecar carries the measured numbers.

# %%
# Draw the matched captures with their masks.
print('[anomaly_scene_perforation_v1] Draw the matched captures with their masks', flush=True)
figure, axes = plt.subplots(len(views), 4, figsize=(16, 4.2 * len(views)), squeeze=False)
sidecar_rows = []
for view, (ax_h, ax_d, ax_x, ax_m) in zip(views, axes, strict=True):
    entry = truth["observability"][f"{LIGHTING_PRESET}/{view['name']}"]
    images = {state: np.load(RENDER_ROOT / json.loads((RENDER_ROOT / f"{state}__{LIGHTING_PRESET}__{view['name']}.sidecar.json").read_text(encoding="utf-8"))["buffers"]["rgb"]["path"])[..., :3] for state in ("healthy", "damaged")}
    hole_mask, deposit_mask = (np.load(SCENE_ROOT / entry["footprints"][n]["mask"]) for n in ("hole", "deposit"))
    u, v = (int(round(c)) for c in entry["footprints"]["hole"]["projected_center_px"])
    half = max(FIGURE_CROP_PX, int(entry["footprints"]["deposit"]["projected_footprint_px"]))
    window = (slice(max(v - half, 0), v + half), slice(max(u - half, 0), u + half))
    difference = np.abs(images["damaged"].astype(np.float32) - images["healthy"].astype(np.float32)).max(axis=2)
    for axis, image, title in ((ax_h, images["healthy"][window], "healthy"), (ax_d, images["damaged"][window], "damaged")):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(f"{view['name']} {view['range_m']:.3g} m {title}")
    shown = ax_x.imshow(difference[window], cmap="magma", interpolation="nearest")
    figure.colorbar(shown, ax=ax_x, label="max channel change (RGB8)")
    ax_x.set_title("difference")
    ax_m.imshow(np.stack((hole_mask[window], deposit_mask[window], np.zeros_like(hole_mask[window])), axis=-1).astype(np.float32), interpolation="nearest")
    ax_m.set_title(f"hole {entry['footprints']['hole']['status']} {entry['footprints']['hole']['projected_footprint_px']:.2g} px; deposit {entry['footprints']['deposit']['status']}", fontsize=8)
    for axis in (ax_h, ax_d, ax_x, ax_m):
        axis.axis("off")
    sidecar_rows.append({"view": view["name"], "range_m": view["range_m"], "hole_status": entry["footprints"]["hole"]["status"], "deposit_status": entry["footprints"]["deposit"]["status"], "hole_px": entry["footprints"]["hole"]["projected_footprint_px"],
                         "site_max_rgb8": entry["site_change"]["site_max_rgb8"], "crop_window_px": [int(window[1].start), int(window[0].start), 2 * half], "difference_max": float(difference[window].max())})
figure.tight_layout()
figure.savefig(FIGURES / "healthy_damaged_mask.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "healthy_damaged_mask.sidecar.json", {"rows": sidecar_rows, "preset": LIGHTING_PRESET, "scene": scene_name, "run_id": ATTEMPT_ROOT.name})
plt.show()
print(f"[perforation figure] saved {FIGURES / 'healthy_damaged_mask.png'} rows={len(sidecar_rows)}", flush=True)

# %% [markdown]
# ## 8. LWIR Channel
# Build the LWIR scene from the healthy and damaged compositions: every sunshield face takes its CP3 patch temperature, layer 2 adds the re-solved hot spot around the hole's axis in the damaged state, and every other body is an unsourced temperature whose share is reported. Render the band radiance with `lwir.render`, pass it through `lwir_sensor.camera_frame` configured from the inspector specification v1.1 at each inspector range, and test the thermal contrast against the lens-referred NETD.

# %% [markdown]
# ### 8.1 LWIR Scene Faces
# Classify every triangle by layer and coating side: the Si-coated sun faces of layers 1 and 2 and the VDA faces, with the emittances the CP3 run recorded; bodies outside the sunshield are opaque and unknown.

# %%
# Build the LWIR face tables of both states.
sampler.set_phase("lwir")
lwir_cfg = ls.LwirConfig.from_spec(LWIR_SPEC)
lwir_settings = ls.knobs()
render_knobs = lwir.lwir_knobs(RUN_MODE)
EPS_SUN = [spot_in["si_emittance"], spot_in["vda_emittance"], 1.0]  # slots: Si-faced layers 1-2, VDA layers 3-5, unsourced bodies
EPS_SPACE = [spot_in["vda_emittance"], spot_in["vda_emittance"], 1.0]
spot_centre_uv = cells.uv(np.asarray(deposit_site["frame"][0])[None])[0]


def lwir_faces(root: Path, damaged: bool) -> dict:
    """Triangles, slots, sun sides and band radiance of one composed state."""
    stage = Usd.Stage.Open(str(root))
    xcache, tris, owners = UsdGeom.XformCache(), [], []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
            block = world_triangles(prim, xcache)
            tris.append(block)
            owners.extend([str(prim.GetPath())] * len(block))
    tris, owners = np.concatenate(tris), np.asarray(owners, dtype=object)
    layer = np.zeros(len(tris), dtype=np.int64)
    owner_text = owners.astype(str)
    for root_path, value in LAYER_OF.items():
        layer[np.char.startswith(owner_text, root_path + "/")] = value
    centroid = tris.mean(axis=1)
    temp, known = np.full(len(tris), np.nan), np.zeros(len(tris), dtype=np.int32)
    for value in range(1, len(MEMBRANES) + 1):
        m = layer == value
        t, found = cells.lookup(value, centroid[m])
        temp[m], known[m] = t, found.astype(np.int32)
    if damaged:
        # CP3 holds one temperature per scene triangle, so each micro-triangle takes the temperature of the replaced host triangle beneath it
        for name, rec in tqdm(written.items(), desc='anomaly_scene_perforation_v1: Build the LWIR face tables of ', leave=False):
            where = leaves[name][1]
            m = np.char.startswith(owner_text, rec["subtree_root"] + "/")
            replaced = np.isin(where["faces"].tri_face, rec["host_hole_faces"])
            host_tri = where["faces"].tri_world[replaced]
            c0, t1, t2, _ = (np.asarray(v) for v in where["frame"])
            plane = np.stack((t1, t2), axis=1)
            idx = pf.containing_triangle((centroid[m] - c0) @ plane, (host_tri - c0) @ plane)
            if np.any(idx < 0):
                raise RuntimeError(f"{int((idx < 0).sum())} micro-triangles of leaf {name} lie over no replaced host triangle")
            t, found = cells.lookup(int(np.max(layer[m])), host_tri.mean(axis=1)[idx])
            temp[m], known[m] = t, found.astype(np.int32)
    rise = np.zeros(len(tris))
    if damaged:
        m = layer == 2
        r = np.linalg.norm(cells.uv(centroid[m]) - spot_centre_uv, axis=1) * METERS_PER_UNIT
        rise[m] = np.interp(r, spot["rc_m"], spot["rise_k"], right=0.0)
        temp = temp + rise
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    slot = np.where(layer == 0, 2, np.where(layer <= 2, 0, 1)).astype(np.int32)
    radiance = np.where(known == 1, pf.planck_band(np.nan_to_num(temp, nan=1.0), lwir_cfg, lwir_settings["band_nodes"]), 0.0)
    return {"tris": tris * METERS_PER_UNIT, "normal": normal, "slot": slot, "sunward": (normal @ -STACK_NORMAL > 0).astype(np.int32), "known": known, "radiance": radiance, "temperature": temp, "rise": rise, "layer": layer}


lwir_states = {state: lwir_faces(root, state == "damaged") for state, root in (("healthy", healthy_root), ("damaged", damaged_root))}
for state, faces_l in lwir_states.items():
    print(f"[perforation lwir faces] state={state} triangles={len(faces_l['tris'])} known={int(faces_l['known'].sum())} per_layer={ {int(k): int((faces_l['layer'] == k).sum()) for k in range(len(MEMBRANES) + 1)} } layer2_rise_max_k={faces_l['rise'].max():.4f}", flush=True)
print(f"[perforation lwir camera] {ls.LwirSensor(lwir_cfg, settings=lwir_settings).describe()}", flush=True)

# %% [markdown]
# ### 8.2 Render & Camera Frames
# Render each state from each inspector range's viewpoint with the LWIR camera's own lens and array at one ray per pixel, then supersample a block around the hole with enough rays per pixel to put several across its projected diameter and box-average them to native pixels, so a sub-pixel hole contributes its area share. Pass the radiance through `camera_frame` noise-free for the contrast and with noise for the frame shown and the local NETD; every frame starts its own sensor so no lag carries between states.

# %%
# Render the LWIR frames of both states at each inspector range.
lwir_views = [view for view in views if view["range_quantity"] != "diagnostic_not_inspector"]
lwir_rows, lwir_frames, lwir_geometry = [], {}, {}
meshes = {state: (wp.Mesh(points=wp.array(f["tris"].reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device="cuda:0"), indices=wp.array(np.arange(len(f["tris"]) * 3, dtype=np.int32), dtype=wp.int32, device="cuda:0")),
                  wp.array(f["normal"].astype(np.float32), dtype=wp.vec3, device="cuda:0"), wp.array(f["sunward"], dtype=wp.int32, device="cuda:0"), wp.array(f["slot"], dtype=wp.int32, device="cuda:0"))
          for state, f in lwir_states.items()}
for view in tqdm(lwir_views, desc="lwir ranges"):
    position, look_at = np.asarray(view["position"]) * METERS_PER_UNIT, np.asarray(view["look_at"]) * METERS_PER_UNIT
    origins, dirs = lwir.camera_rays(position, look_at - position, UP, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height)
    col, row = pf.project(position, look_at, UP, site_m, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height)
    pixel_m = view["range_m"] * lwir_cfg.pixel_pitch_m / lwir_cfg.focal_length_m
    radius_px = max(spot["r_tenth_m"], HOLE_D / 2) / pixel_m + lwir_settings["psf_radius_px"] + math.ceil(lwir_cfg.defocus_blur_px(view["range_m"]) / 2) + 1
    samples = max(1, math.ceil(LWIR_RAYS_ACROSS_HOLE * pixel_m / HOLE_D))
    rows = np.arange(max(0, math.floor(row - radius_px)), min(lwir_cfg.height - 1, math.ceil(row + radius_px)) + 1)
    cols = np.arange(max(0, math.floor(col - radius_px)), min(lwir_cfg.width - 1, math.ceil(col + radius_px)) + 1)
    sub_o, sub_d = pf.subpixel_rays(position, look_at, UP, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height, rows, cols, samples)
    lwir_geometry[view["name"]] = {"col": col, "row": row, "pixel_m": pixel_m, "radius_px": radius_px, "samples_per_side": samples, "block_rows": [int(rows[0]), int(rows[-1])], "block_cols": [int(cols[0]), int(cols[-1])], "block_rays": len(sub_d)}
    print(f"[perforation lwir sampling] view={view['name']} pixel_mm={pixel_m * 1e3:.3f} hole_px={HOLE_D / pixel_m:.4f} samples_per_side={samples} block={len(rows)}x{len(cols)} block_rays={len(sub_d)} window_radius_px={radius_px:.2f}", flush=True)
    frames = {}
    for state, f in lwir_states.items():
        t0 = time.perf_counter()
        mesh, tri_n, sunward, slot = meshes[state]
        native = lwir.render(mesh, tri_n, sunward, slot, EPS_SUN, EPS_SPACE, f["radiance"], f["known"], origins, dirs, render_knobs)
        block = lwir.render(mesh, tri_n, sunward, slot, EPS_SUN, EPS_SPACE, f["radiance"], f["known"], sub_o, sub_d, render_knobs)
        radiance = native[0].reshape(lwir_cfg.height, lwir_cfg.width).copy()
        unknown = native[2].reshape(lwir_cfg.height, lwir_cfg.width).copy()
        radiance[np.ix_(rows, cols)] = block[0].reshape(len(rows), len(cols), -1).mean(axis=2)
        unknown[np.ix_(rows, cols)] = block[2].reshape(len(rows), len(cols), -1).mean(axis=2)
        block_layers = f["layer"][block[1][block[1] >= 0]]
        rendered = (radiance.ravel(), native[1], unknown.ravel())
        clean = ls.camera_frame(ls.LwirSensor(lwir_cfg, settings=lwir_settings), rendered, view["range_m"], noise=False)
        noisy = ls.camera_frame(ls.LwirSensor(lwir_cfg, settings=lwir_settings), rendered, view["range_m"], noise=True)
        frames[state] = {"clean": clean, "noisy": noisy, "first_face": native[1].reshape(lwir_cfg.height, lwir_cfg.width), "seconds": time.perf_counter() - t0,
                         "block_first_layer_rays": {int(k): int((block_layers == k).sum()) for k in np.unique(block_layers)}, "block_missed_rays": int((block[1] < 0).sum())}
        print(f"[perforation lwir render] view={view['name']} state={state} range_m={view['range_m']:.4g} apparent_k {clean['apparent_k'].min():.2f} to {clean['apparent_k'].max():.2f} unknown_pixels={clean['unknown_pixels']} defocus_px={clean['defocus_blur_px']:.3f} block_first_layer_rays={frames[state]['block_first_layer_rays']} block_missed={frames[state]['block_missed_rays']} seconds={frames[state]['seconds']:.2f}", flush=True)
    lwir_frames[view["name"]] = frames
    np.savez_compressed(LWIR_ROOT / f"lwir_{view['name']}.npz", **{f"{s}_{k}": frames[s][k]["apparent_k"] for s in frames for k in ("clean", "noisy")}, **{f"{s}_unknown": frames[s]["clean"]["unknown_fraction"] for s in frames})

# %% [markdown]
# ### 8.3 Thermal Contrast Against NETD
# Take the largest noise-free apparent-temperature change inside a window around the projected hole that covers the spot's tenth-rise radius, the camera's blur kernel and the range defocus. The NETD is measured at the scene's own temperature, as the spread of the noisy minus noise-free frame over the sourced pixels of a surround annulus, because the datasheet value holds at its 300 K reference; the footprint is observable when the change exceeds the detection multiple of that local NETD. The datasheet NETD through the lens is reported beside it.

# %%
# Measure the thermal contrast per range.
for view in tqdm(lwir_views, desc='anomaly_scene_perforation_v1: Measure the thermal contrast p', leave=False):
    frames, geo = lwir_frames[view["name"]], lwir_geometry[view["name"]]
    col, row, pixel_m, radius_px = geo["col"], geo["row"], geo["pixel_m"], geo["radius_px"]
    yy, xx = np.ogrid[:lwir_cfg.height, :lwir_cfg.width]
    r2 = (xx - col) ** 2 + (yy - row) ** 2
    window, annulus = r2 <= radius_px**2, (r2 > radius_px**2) & (r2 <= (radius_px + LWIR_SURROUND_PX) ** 2)
    delta = frames["damaged"]["clean"]["apparent_k"] - frames["healthy"]["clean"]["apparent_k"]
    peak = int(np.argmax(np.where(window, np.abs(delta), -1.0)))
    contrast = float(np.abs(delta).ravel()[peak])
    first = frames["damaged"]["first_face"]
    sourced = (first >= 0) & (lwir_states["damaged"]["known"][np.clip(first, 0, None)] == 1)
    noise_pixels = sourced & annulus
    noise_k = float((frames["damaged"]["noisy"]["apparent_k"] - frames["damaged"]["clean"]["apparent_k"])[noise_pixels].std()) if noise_pixels.any() else float("nan")
    threshold = LWIR_DETECT_SIGMA * noise_k
    row_out = {"channel": "lwir", "footprint": "hole_and_spot", "view": view["name"], "range_m": view["range_m"], "pixel_footprint_m": pixel_m, "hole_px": HOLE_D / pixel_m, "spot_r_half_px": spot["r_half_m"] / pixel_m,
               "window_radius_px": radius_px, "projected_px": [col, row], "in_frame": bool(0 <= col < lwir_cfg.width and 0 <= row < lwir_cfg.height), "contrast_k": contrast, "signed_contrast_k": float(delta.ravel()[peak]),
               "samples_per_side": geo["samples_per_side"], "block_rays": geo["block_rays"], "damaged_block_first_layer_rays": frames["damaged"]["block_first_layer_rays"], "healthy_block_first_layer_rays": frames["healthy"]["block_first_layer_rays"],
               "surround_apparent_k_median": float(np.median(frames["damaged"]["clean"]["apparent_k"][noise_pixels])) if noise_pixels.any() else float("nan"),
               "surround_unknown_median": float(np.median(frames["damaged"]["clean"]["unknown_fraction"][noise_pixels])) if noise_pixels.any() else float("nan"),
               "netd_lens_k": lwir_cfg.netd_lens_k, "netd_reference_k": lwir_cfg.reference_temperature_k, "detect_sigma": LWIR_DETECT_SIGMA, "threshold_k": threshold, "measured_noise_k": noise_k, "noise_pixels": int(noise_pixels.sum()),
               "observable": bool(np.isfinite(threshold) and contrast >= threshold),
               "window_first_face_layers": sorted({int(v) for v in lwir_states["damaged"]["layer"][first[window][first[window] >= 0]]}), "window_missed_rays": int((first[window] < 0).sum()),
               "window_unknown_max": float(frames["damaged"]["clean"]["unknown_fraction"][window].max()), "window_first_faces": int(np.unique(frames["damaged"]["first_face"][window]).size), "peak_rise_k_on_layer2": spot["peak_rise_k"]}
    lwir_rows.append(row_out)
    for preset_name in render_presets:
        truth["observability"][f"{preset_name}/{view['name']}"]["channels"]["lwir"] = {**row_out, "decision": "D-apmc5-376", "spec": str(LWIR_SPEC.relative_to(PACKAGE_ROOT)), "lighting_independent": True}
    print(f"[perforation lwir contrast] view={view['name']} range_m={view['range_m']:.4g} pixel_mm={pixel_m * 1e3:.2f} hole_px={row_out['hole_px']:.3g} spot_r_half_px={row_out['spot_r_half_px']:.3g} contrast_k={contrast:.5f} signed_k={row_out['signed_contrast_k']:+.5f} threshold_k={threshold:.4f} netd_lens_k={lwir_cfg.netd_lens_k:.4f} noise_k={noise_k:.4f} unknown_max={row_out['window_unknown_max']:.3f} observable={row_out['observable']}", flush=True)
lwir_table = pd.DataFrame(lwir_rows)
lwir_table.to_csv(TABLES / "observability_lwir.csv", index=False)
channel_table = pd.concat([channel_table, lwir_table], ignore_index=True)
channel_table.to_csv(TABLES / "observability_channels.csv", index=False)
jsonschema.validate(truth, truth_schema)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document([truth], [], registry["truth_access"]["rule"]))
display(lwir_table)

# %% [markdown]
# ### 8.4 LWIR Frames
# Show each range's healthy noise-free frame, damaged noisy frame and noise-free difference around the hole, with the spot profile the damaged state carries.

# %%
# Draw the LWIR frames and the spot profile.
print('[anomaly_scene_perforation_v1] Draw the LWIR frames and the spot profile', flush=True)
figure, axes = plt.subplots(len(lwir_views) + 1, 3, figsize=(15, 4.4 * (len(lwir_views) + 1)), squeeze=False)
lwir_sidecar = []
for view, (ax_h, ax_n, ax_d), row_out in zip(lwir_views, axes[:-1], lwir_rows, strict=True):
    frames = lwir_frames[view["name"]]
    col, rw = (int(round(v)) for v in row_out["projected_px"])
    half = max(LWIR_CROP_PX, int(row_out["window_radius_px"]) * 2)
    win = (slice(max(rw - half, 0), rw + half), slice(max(col - half, 0), col + half))
    for axis, image, title in ((ax_h, frames["healthy"]["clean"]["apparent_k"], "healthy noise-free"), (ax_n, frames["damaged"]["noisy"]["apparent_k"], "damaged with noise")):
        shown = axis.imshow(image[win], cmap="inferno", interpolation="nearest")
        figure.colorbar(shown, ax=axis, label="apparent K")
        axis.set_title(f"{view['name']} {view['range_m']:.3g} m {title}")
    delta = frames["damaged"]["clean"]["apparent_k"] - frames["healthy"]["clean"]["apparent_k"]
    shown = ax_d.imshow(delta[win], cmap="coolwarm", interpolation="nearest")
    figure.colorbar(shown, ax=ax_d, label="damaged minus healthy K")
    ax_d.set_title(f"contrast {row_out['contrast_k']:.4f} K vs threshold {row_out['threshold_k']:.3f} K")
    lwir_sidecar.append({k: row_out[k] for k in ("view", "range_m", "contrast_k", "signed_contrast_k", "threshold_k", "netd_lens_k", "observable", "window_radius_px")} | {"crop": [int(win[1].start), int(win[0].start), 2 * half]})
ax = axes[-1][0]
ax.plot(spot["rc_m"] * 1e3, spot["rise_k"], color="#76b900")
ax.set_xscale("log")
ax.set_xlabel("radius on layer 2 (mm)")
ax.set_ylabel("rise K")
ax.set_title(f"hot spot at the scene hole: peak {spot['peak_rise_k']:.3f} K")
for axis in axes[-1][1:]:
    axis.axis("off")
figure.tight_layout()
figure.savefig(FIGURES / "lwir_frames.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "lwir_frames.sidecar.json", {"rows": lwir_sidecar, "spot": {k: v for k, v in spot.items() if k not in ("rc_m", "rise_k")}, "camera": {"lens": lwir_cfg.lens, "netd_lens_k": lwir_cfg.netd_lens_k}, "run_id": ATTEMPT_ROOT.name})
plt.show()
print(f"[perforation figure] saved {FIGURES / 'lwir_frames.png'}", flush=True)

# %% [markdown]
# ## 9. Packaging
# Write the README, `REPRODUCE.json` and manifest, then scan the scene folder for private paths. The record says why the scene is not yet publishable.

# %%
# Write the README, REPRODUCE.json and manifest, and scan for private paths.
sampler.set_phase("package")
readme = f"""# {TARGET.upper()} Anomaly Scene: {scene_name}

## Contents

- [1. Layout](#1-layout)
- [2. Truth Access](#2-truth-access)
- [3. Status](#3-status)

## 1. Layout

- **Damaged root:** `anomaly_scene.usda` sublayers {', '.join(f'`layers/{rec["layer"]}`' for rec in written.values())} and `cameras.usda` over the pinned `{scene_pin['deliverable']}/versions/{scene_pin['version']}` stage.
- **Damage subtrees:** {', '.join(f'`{rec["subtree_root"]}`' for rec in written.values())}; the only opinions outside them are `holeIndices` on their hosts (see `isolation.json`).
- **Healthy root:** `healthy_scene.usda` sublayers `cameras.usda` over the same pinned stage.
- **Truth fields:** both footprints (hole and deposit), severity band and impact energy, CP2 and CP3 provenance, per-capture observability for the render, the camera model at each exposure stop, range and LWIR, and the sunshield extent deviation of the pinned stage.
- **Cameras and lighting:** `cameras.usda`, `views.json` and `lighting_presets.json`; renders stay in the run's attempt until it is sealed; masks are in `masks/`.

## 2. Truth Access

- **Field:** `truth/simulator_truth.json` carries the label under `simulator_truth.damage_labels`, for supervision and evaluation only.

## 3. Status

- **Content:** {custom['content_label']}. Not published; publication waits for the owner's CP4 and CP5b reviews.
"""
(SCENE_ROOT / "README.md").write_text(readme, encoding="utf-8")
inputs = [TARGET_STAGE, Path(camera_pin["file"]), residue_table, samples_path, *(CP2_ATTEMPT / "outputs/tables" / n for n in ("hole_comparison.csv", "debris_spray.csv", "debris_footprint.csv")),
          *(cp3_tables / n for n in ("spot_inputs.csv", "inputs.csv", "spot_bracket.csv", "reference_temperatures.parquet"))]
reproduce = scene_lib.reproduce_record(
    "jwst-inspect/jwst_inspect", commit,
    entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:<n> --cpus-per-task=<c> --mem=<m> --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE={RUN_MODE},DT_CP3_ATTEMPT=<sealed sunshield_thermal_v1 attempt> sbatch/run_anomaly_scene_perforation_v1.sbatch",
    environment=f"kernel jwst-dt from the shared Miniforge; Isaac Sim container {container.DEFAULT_IMAGE}; Python {sys.version.split()[0]}", inputs=inputs, run_record=f"slurm:{job_id}",
    extra={"run_mode": RUN_MODE, "attempt_id": ATTEMPT_ROOT.name, "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")}, "publishable": False,
     "not_publishable_because": ["test mode", "fault pack v2 test content", "CP2, CP3 and impact attempts are unsealed scratch runs", "commit not on canonical main", "CP4 and CP5b reviews pending"]})
scene_lib.write_json_atomic(SCENE_ROOT / "REPRODUCE.json", reproduce)
leaks = scene_lib.private_path_scan(SCENE_ROOT)
manifest = scene_lib.write_manifest(SCENE_ROOT)
print(f"[perforation package] readme={SCENE_ROOT / 'README.md'} inputs={len(reproduce['inputs'])} private_path_files={len(leaks)} manifest_files={manifest['files']} bytes={manifest['total_bytes']} manifest_sha256={manifest['manifest_sha256'][:12]}", flush=True)
for name, found in tqdm(leaks.items(), desc='anomaly_scene_perforation_v1: Write the README, REPRODUCE.js', leave=False):
    print(f"[perforation private path] file={name} paths={found}", flush=True)

# %% [markdown]
# ## 10. Results & Compute
# Summarise the run with the numbers it measured, plot compute across phases, and name the scene, truth, layer and render paths a restart or reviewer opens first.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
for axis, (column, label) in zip(axes, (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB")), strict=True):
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
summary = {"run_mode": RUN_MODE, "target": TARGET, "scene": str(SCENE_ROOT), "impactor": impactor, "hole": hole, "hole_sources": hole_rows, "spray": spray, "layer_gap_m": gap_m, "spot": {k: v for k, v in spot.items() if k not in ("rc_m", "rise_k")},
           "spot_reproduction": spot_repro, "spray_rule_check": {k: v for k, v in fp_check.items() if k != "rows"}, "cell_check": cells.check, "isolation": isolation_rows, "readback": readback_rows,
           "channels": channel_table.to_dict(orient="records"), "scene_deviation": scene_deviation, "render_probe": str(PROBE / "render_probe.json"), "private_path_files": sorted(leaks),
           "manifest_sha256": manifest["manifest_sha256"], "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "commit": commit}
scene_lib.write_json_atomic(OUTPUT_ROOT / "run_summary.json", summary)
plt.show()
print(f"[perforation paths] scene={SCENE_ROOT} damaged_root={damaged_root} truth={SCENE_ROOT / 'truth/simulator_truth.json'} layers={[rec['layer'] for rec in written.values()]} renders={RENDER_ROOT} lwir={LWIR_ROOT}", flush=True)
print(f"[anomaly_scene_perforation_v1 done] mode={RUN_MODE} hole_um={HOLE_D * 1e6:.1f} r90_mm={spray['r90_m'] * 1e3:.3f} gap_m={gap_m:.4f} spot_peak_k={spot['peak_rise_k']:.3f} isolation={sorted(set(r['status'] for r in isolation_rows))} lwir_observable={lwir_table.observable.tolist()} elapsed_s={summary['elapsed_s']}", flush=True)
